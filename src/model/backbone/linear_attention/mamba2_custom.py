from causal_conv1d import causal_conv1d_fn
import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from .linear_attention_base import LinearAttentionBase
from ....utils.registry import layer_registry
from ..util import apply_rotary_pos_emb, segsum, OffsetScale


@layer_registry.register("mamba2_custom")
class Mamba2Custom(LinearAttentionBase):  # there can be some minor adjustment after reading other papers

    def __init__(
        self,
        d_model,
        expand_qk=1.0,
        expand_v=1.0,
        num_head=8,
        num_head_qk=8,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        extra_norm=False,
        act_fn="silu", # silu, identity
        rope=False,
        init=None,
        conv_init=None,
        shift_tokens=False,
        extra_shortcut=False,
        chunk_size=256,
        use_offsetscale=False,
        **kwargs,
    ):
        super().__init__(d_model=d_model,
                         expand_qk=expand_qk,
                         expand_v=expand_v,
                         num_head=num_head,
                         num_head_qk=num_head_qk,
                         bias=bias,
                         conv=conv,
                         d_conv=d_conv,
                         out_gating=out_gating,
                         extra_norm=extra_norm,
                         act_fn=act_fn,
                         rope=rope,
                         init=init,
                         conv_init=conv_init,
                         shift_tokens=shift_tokens,
                         use_offsetscale=use_offsetscale,
                         **kwargs)
        self.chunk_size = chunk_size
        self.extra_shortcut = extra_shortcut
        device = kwargs.get("device", "cuda")
        dtype = kwargs.get("dtype", torch.float32)
        self.gate_proj = nn.Linear(self.d_model, self.num_head, bias=False, device=device, dtype=dtype)
        dt_range = (0.001, 0.1)
        A_range = (1, 16)
        log_A = torch.log(
            torch.empty(self.num_head, device=device, dtype=dtype).uniform_(*A_range)
        )
        self.log_A = nn.Parameter(log_A)
        # Initialize log dt bias, dt
        dt_max = dt_range[1]
        dt_min = dt_range[0]
        dt_init_floor = 1e-4
        dt = torch.exp(torch.rand(self.num_head, device=device, dtype=dtype) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = torch.clamp(dt, min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        # Just to be explicit. Without this we already don't put wd on dt_bias because of the check
        # name.endswith("bias") in param_grouping.py
        self.dt_bias._no_weight_decay = True

        if self.num_head_qk != self.num_head and self.use_offsetscale:
            self.offset_q = OffsetScale(self.d_qk, self.num_head // self.num_head_qk)
            self.offset_k = OffsetScale(self.d_qk, self.num_head // self.num_head_qk)

        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        seq_len = hidden_states.shape[-2]
        num_chunk = seq_len // self.chunk_size
        z, x, B, C = self.prepare_input(hidden_states, **kwargs)
        shortcut = x
        x, B, C = [rearrange(m, "b a (c l) h -> b a c l h", c=num_chunk) for m in (x, B, C)]  # head format

        dt = nn.functional.softplus(self.gate_proj(hidden_states) + self.dt_bias) # (b l a)
        dt = rearrange(dt, "b (c l) a -> b a c l", c=num_chunk)
        score = dt * (-torch.exp(self.log_A).unsqueeze(-1).unsqueeze(-1))
        self_score = dt
        x = x * self_score.unsqueeze(-1)
        quad_score_segsum = torch.exp(segsum(score)) # (b a c l t)
        score_cumsum = torch.cumsum(score, dim=-1) # (b a c l)
        quad_qk = torch.einsum("baclh,bacth,baclt->baclt", C, B, quad_score_segsum) # (b, a, c, l, t)
        quad_out = torch.einsum("baclt,bacth -> baclh", quad_qk, x)

        # inter-chunk
        lin_score_segsum_chunk = score_cumsum[..., -1:] - torch.cumsum(score, dim=-1) # (b a c l)
        lin_kv_chunk = torch.einsum("baclh,bacl,baclp -> bachp", B, torch.exp(lin_score_segsum_chunk), x) # (b a c h p)
        lin_kv_chunk = F.pad(lin_kv_chunk, (0, 0, 0, 0, 1, 0)) 
        lin_score_segsum = segsum(F.pad(score_cumsum[..., -1], (1, 0)))
        lin_kv = torch.einsum("bazc,bachp->bazhp", torch.exp(lin_score_segsum), lin_kv_chunk)
        lin_out = torch.einsum("baclh,bacl,bachp -> baclp", C, torch.exp(score_cumsum), lin_kv[:, :, :-1])
        out = rearrange(quad_out + lin_out, "b a c l p -> b a (c l) p")
        out = out + shortcut if self.extra_shortcut else out

        final_out = self.prepare_output(out, z) + block_shortcut
        return final_out, None
