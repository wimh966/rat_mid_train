from causal_conv1d import causal_conv1d_fn
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ..util import segsum, apply_rotary_pos_emb


@layer_registry.register("mamba2_custom")
class Mamba2Custom(Base):  # there can be some minor adjustment after reading other papers

    def __init__(
        self,
        d_model,
        expand=2, # expand_v
        num_head=8,
        shared_qk=False,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        act_fn="silu", # silu, identity
        extra_shortcut=False, # extra shortcut as in SSM
        extra_norm=False, # extra norm False
        rope=False, # whether to use rope for B and C, seems that this is useless for the learnable B and C
        init=None,
        conv_init=None,
        chunk_size=256,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        self.chunk_size = chunk_size
        self.d_model = d_model
        self.d_v = d_model * expand
        self.num_head = num_head
        assert self.d_model % self.num_head == 0
        self.d_head_qk = self.d_model // self.num_head
        self.d_head_v = self.d_v // self.num_head
        self.d_qk = self.d_model if not shared_qk else self.d_head_qk
        self.d_conv = d_conv
        self.conv = conv
        self.out_gating = out_gating
        self.extra_shortcut = extra_shortcut
        self.rope = rope

        self.init = init
        self.conv_init = conv_init

        # in_proj first
        xbc_proj = self.d_v + 2 * self.d_qk
        in_proj = xbc_proj + (self.d_v if self.out_gating else 0) + self.num_head
        self.prepare_gating(**factory_kwargs)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_bias = torch.nn.Parameter(torch.empty(xbc_proj, **factory_kwargs))
            self.conv_weight = torch.nn.Parameter(torch.empty(xbc_proj, self.d_conv, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        # outputs and norm
        self.input_norm = norm_registry["rmsnorm"](self.d_model, **factory_kwargs)
        self.extra_norm = norm_registry["mh_rmsnorm"](self.num_head, self.d_v, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)

    def prepare_gating(self, **factory_kwargs):
        A_range = (1, 16)
        log_A = torch.log(
            torch.empty(self.num_head, **factory_kwargs).uniform_(*A_range)
        )
        self.log_A = nn.Parameter(log_A)

        dt_range = (0.001, 0.1)
        # Initialize log dt bias, dt
        dt_max = dt_range[1]
        dt_min = dt_range[0]
        dt_init_floor = 1e-4
        dt = torch.exp(torch.rand(self.num_head, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = torch.clamp(dt, min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        # Just to be explicit. Without this we already don't put wd on dt_bias because of the check
        # name.endswith("bias") in param_grouping.py
        self.dt_bias._no_weight_decay = True

    def apply_rope(self, q, k, **kwargs):
        cos, sin= kwargs.get("rotary_pos_emb", None)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin) # (b a l h)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def conv_bias_act_split(self, xBC):
        if self.conv:
            xBC = causal_conv1d_fn(xBC.transpose(-1, -2), self.conv_weight, self.conv_bias).transpose(-1, -2)
        xBC = self.act_fn(xBC)
        x, B, C = torch.split(xBC, [self.d_v, self.d_qk, self.d_qk], dim=-1)
        return x, B, C

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        seq_len = hidden_states.shape[-2]
        num_chunk = seq_len // self.chunk_size
        zxBCg = self.in_proj(hidden_states)
        z, xBC, g = torch.split(zxBCg, [self.d_v if self.out_gating else 0, self.d_v + 2 * self.d_qk, self.num_head], dim=-1)
        x, B, C = self.conv_bias_act_split(xBC)
        x, B, C = [rearrange(m, "b l (a h) -> b a l h", a=head) for m, head in zip((x, B, C), (self.num_head, self.d_qk // self.d_head_qk, self.d_qk // self.d_head_qk))]  # head format
        shortcut = x
        if self.rope:
            C, B = self.apply_rope(C, B, **kwargs)
        x, B, C = [rearrange(m, "b a (c l) h -> b a c l h", c=num_chunk) for m in (x, B, C)]  # head format

        dt = nn.functional.softplus(g + self.dt_bias) # (b l a)
        dt = rearrange(dt, "b (c l) a -> b a c l", c=num_chunk)
        score = dt * (-torch.exp(self.log_A).unsqueeze(-1).unsqueeze(-1))
        self_score = dt

        x = x * self_score.unsqueeze(-1)  # (b a c l h)
        score_segsum_intra = torch.exp(segsum(score))
        score_cumsum = torch.cumsum(score, dim=-1) # (b a c l)
        quad_qk = torch.einsum("baclh,bacth,baclt->baclt", C, B, score_segsum_intra) # (b, a, c, l, t)
        quad_out = torch.einsum("baclt,bacth -> baclh", quad_qk, x)

        # inter-chunk
        score_segsum_chunkend = score_cumsum[..., -1:] - torch.cumsum(score, dim=-1) # (b a c l)
        lin_kv_chunk = torch.einsum("baclh,bacl,baclp -> bachp", B, torch.exp(score_segsum_chunkend), x) # (b a c h p)
        lin_kv_chunk = F.pad(lin_kv_chunk, (0, 0, 0, 0, 1, 0)) 
        score_segsum_inter = segsum(F.pad(score_cumsum[..., -1], (1, 0)))
        lin_kv = torch.einsum("bazc,bachp->bazhp", torch.exp(score_segsum_inter), lin_kv_chunk)
        lin_out = torch.einsum("baclh,bacl,bachp -> baclp", C, torch.exp(score_cumsum), lin_kv[:, :, :-1])
        out = rearrange(quad_out + lin_out, "b a c l p -> b a (c l) p")
        out = out + shortcut if self.extra_shortcut else out
        out = self.extra_norm(out) if self.extra_norm is not None else rearrange(out, "b a l p -> b l (a p)")
        out = F.silu(z) * out if self.out_gating else out
        final_out = self.out_proj(out) + block_shortcut
        return final_out, None

    def nflops(self, bs, seq_len):
        return 0

    @property
    def nparams(
        self,
    ):
        return sum([w.numel() for w in self.parameters()])

    @staticmethod
    def get_ckpt_name(model_config):
        return (
            model_config._name_
            + "d"
            + f"{model_config.d_model}"
            + "s"
            + f"{model_config.num_head}"
            + "e"
            + f"{model_config.expand}"
            + "conv"
            + f"{model_config.conv}"
        )