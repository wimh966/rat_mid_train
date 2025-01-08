from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
from causal_conv1d import causal_conv1d_fn
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, draw_registry, activation_registry
from ....utils import config as util_config
from ...base import Base


def segsum(x: torch.Tensor):  # produce sum in the manner (]
    T = x.shape[-1]
    x = repeat(x, "... t -> ... t e", e=T)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
    return x_segsum


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin): # cos and sin has been taken out based on the position ids
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# remove conv
@layer_registry.register("torchmamba_minimal_attn")
class TorchMambaMinimalAttn(Base):  # attention + ln + residual connection

    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        expand=2,
        d_head=64,
        bias=False,
        conv=False,
        xbc_bias_type="plus1", # plus1, learnable, no, kernel
        out_gating=False,
        ssm_shortcut=False, # normal, ssm
        act_fn="tanh", # tanh, silu, relu
        extra_norm=False, # extra normalization
        gating_design="rnn",
        chunk_size=256,
        init=None,
        conv_init=None,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        self.d_model = d_model
        self.d_state = d_state
        self.d_head = d_head
        self.d_inner = d_model * expand
        self.d_conv = d_conv
        self.chunk_size = chunk_size
        self.bias = bias
        self.conv = conv
        self.xbc_bias_type = xbc_bias_type
        self.out_gating = out_gating
        self.ssm_shortcut = ssm_shortcut
        assert self.d_inner % self.d_head == 0
        self.num_head = self.d_inner // self.d_head
        self.init = init
        self.conv_init = conv_init
        self.gating_design = gating_design
        assert self.gating_design == "attention"
        # in_proj first
        xbc_proj = self.d_inner + 2 * self.d_state + self.d_head
        in_proj = xbc_proj + (self.d_inner if self.out_gating else 0)
        self.prepare_gating(**factory_kwargs)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        self.conv_bias = torch.nn.Parameter(torch.empty(xbc_proj, **factory_kwargs)) if self.xbc_bias_type == "learnable" else None
        self.conv_weight = torch.nn.Parameter(torch.empty(xbc_proj, self.d_conv, **factory_kwargs)) if self.conv else None
        self.act_fn = activation_registry[act_fn]

        # outputs and norm
        self.input_norm = RMSNormGated(self.d_model, eps=1.0e-9, norm_before_gate=False, group_size=self.d_model, **factory_kwargs)
        self.extra_norm = RMSNormGated(self.d_inner, eps=1.0e-9, norm_before_gate=False, group_size=self.d_inner, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv_bias is not None:
            nn.init.uniform_(self.conv_bias, -0.5, 0.5)
        if self.conv_weight is not None:
            nn.init.uniform_(self.conv_weight, -0.5, 0.5)

    def prepare_gating(self, **factory_kwargs):
        if self.gating_design == "mamba2":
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
        elif self.gating_design in ["attention", "rnn"]:
            pass
        else:
            raise NotImplementedError

    def apply_rope(self, q, x, **kwargs):
        cos, sin= kwargs.get("rotary_pos_emb", None)
        cos = rearrange(cos, "b a (c l) h -> b a c l h", c=q.shape[-3])
        sin = rearrange(sin, "b a (c l) h -> b a c l h", c=q.shape[-3])
        q_rope, x_rope = apply_rotary_pos_emb(q, x, cos, sin) # (b a l h)
        return q_rope.to(x.dtype), x_rope.to(x.dtype)

    def get_score(self, x: torch.Tensor, q: torch.Tensor, **kwargs): # (b a c l p)
        q_rope, x_rope = self.apply_rope(q, x, **kwargs)
        self_score = torch.einsum("baclp,baclp->bacl", q_rope, x_rope)
        last_score = torch.einsum("baclp,baclp->bacl", q_rope, torch.roll(x_rope, shifts=1, dims=-2)).index_fill(-1, torch.tensor([0]).cuda(), -torch.inf)
        # intra_score
        stacked_score = torch.stack([last_score, self_score], dim=-1)
        intra_score = F.softmax(stacked_score, dim=-1, dtype=torch.float32).to(x.dtype)
        return intra_score[..., 0], intra_score[..., 1]

    def conv_bias_act_split(self, xBCq):
        if self.conv:
            xBCq = causal_conv1d_fn(xBCq.transpose(-1, -2), self.conv_weight, None, None).transpose(-1, -2)
        if self.xbc_bias_type == "learnable":
            xBCq = xBCq + self.conv_bias
        elif self.xbc_bias_type == "plus1":
            xBCq = xBCq + 1.0
        elif self.xbc_bias_type == "no": # TODO: not sure about the act fn here
            pass
        else:
            raise NotImplementedError
        x, B, C, q = torch.split(self.act_fn(xBCq), [self.d_inner, self.d_state, self.d_state, self.d_head], dim=-1)
        return x, B, C, q

    def forward_woBC(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        seq_len = hidden_states.shape[-2]
        num_chunk = seq_len // self.chunk_size
        zxBCq = self.in_proj(hidden_states)
        z, xBCq = torch.split(zxBCq, [self.d_inner if self.out_gating else 0, self.d_inner + 2 * self.d_state + self.d_head], dim=-1)
        x, B, C, q = self.conv_bias_act_split(xBCq)
        shortcut = x
        # ssm
        x, B, C, q = [rearrange(m, "b (c l) (a h) -> b a c l h", a=head, c=num_chunk) for m, head in zip((x, B, C, q), (self.num_head, 1, 1, 1))]  # head format
        score, self_score = self.get_score(x, q, **kwargs)
        score = torch.log(score + 1e-9)
        x = x * self_score.unsqueeze(-1)  # (b a c l h)
        score_segsum_intra = torch.exp(segsum(score))
        score_cumsum = torch.cumsum(score, dim=-1) # (b a c l)
        intra_out = torch.einsum("baclt,bactp -> baclp", score_segsum_intra, x)
        # inter-chunk
        state_intra = intra_out[..., -1, :] # (b a c p)
        state_intra = F.pad(state_intra, (0, 0, 1, 0)) 
        score_segsum_inter = segsum(F.pad(score_cumsum[..., -1], (1, 0)))
        all_state = torch.einsum("bazc,bacp->bazp", torch.exp(score_segsum_inter), state_intra)
        state = all_state[:, :, :-1]  # (b a z p)
        final_state = all_state[:, :, -1]
        inter_out = torch.einsum("bacl,bacp -> baclp", torch.exp(score_cumsum), state)
        out = intra_out + inter_out
        out = rearrange(out, "b a c l p -> b (c l) (a p)")
        out = out + shortcut if self.ssm_shortcut else out
        norm_out = self.extra_norm(out, z if self.out_gating else None) if self.extra_norm is not None else out
        final_out = self.out_proj(norm_out) + block_shortcut
        return final_out, None

    def forward(self, hidden_states, return_state=False, **kwargs):
        if self.d_state == 0:
            return self.forward_woBC(hidden_states, return_state, **kwargs)
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        seq_len = hidden_states.shape[-2]
        num_chunk = seq_len // self.chunk_size
        zxBCq = self.in_proj(hidden_states)
        z, xBCq = torch.split(zxBCq, [self.d_inner if self.out_gating else 0, self.d_inner + 2 * self.d_state + self.d_head], dim=-1)
        x, B, C, q = self.conv_bias_act_split(xBCq)
        shortcut = x
        # ssm
        x, B, C, q = [rearrange(m, "b (c l) (a h) -> b a c l h", a=head, c=num_chunk) for m, head in zip((x, B, C, q), (self.num_head, 1, 1, 1))]  # head format
        score, self_score = self.get_score(x, q, **kwargs)
        score = torch.log(score + 1e-9)
        x = x * self_score.unsqueeze(-1)  # (b a c l h)
        score_segsum_intra = torch.exp(segsum(score))
        score_cumsum = torch.cumsum(score, dim=-1) # (b a c l)
        # intra-chunk
        attn_map = torch.einsum("baclh,bacth,baclt->baclt", C, B, score_segsum_intra) # (b, a, c, l, t)
        intra_out = torch.einsum("baclt,bacth -> baclh", attn_map, x)
        # inter-chunk
        score_segsum_chunkend = score_cumsum[..., -1:] - torch.cumsum(score, dim=-1) # (b a c l)
        state_intra = torch.einsum("baclh,bacl,baclp -> bachp", B, torch.exp(score_segsum_chunkend), x) # (b a c h p)
        state_intra = F.pad(state_intra, (0, 0, 0, 0, 1, 0)) 
        score_segsum_inter = segsum(F.pad(score_cumsum[..., -1], (1, 0)))
        all_state = torch.einsum("bazc,bachp->bazhp", torch.exp(score_segsum_inter), state_intra)
        state = all_state[:, :, :-1]  # (b a z h p)
        final_state = all_state[:, :, -1]
        inter_out = torch.einsum("baclh,bacl,bachp -> baclp", C, torch.exp(score_cumsum), state)
        out = intra_out + inter_out
        out = rearrange(out, "b a c l p -> b (c l) (a p)")
        out = out + shortcut if self.ssm_shortcut else out
        norm_out = self.extra_norm(out, z if self.out_gating else None) if self.extra_norm is not None else out
        final_out = self.out_proj(norm_out) + block_shortcut
        return final_out, None

    def step(self, hidden_states, state=None, **kwargs):
        pass

    def nflops(self, bs, seq_len): #TODO: check here, in fact. I'm not very sure
        num_chunks = math.ceil(seq_len, self.chunk_size)
        d_in_proj = 2 * self.d_inner + 2 * self.d_state + self.num_head # zxbcdt
        proj_flops = 2 * bs * seq_len * self.d_model * d_in_proj + 2 * bs * seq_len * self.d_inner * self.d_model # input + output
        ssd_flops = 2 * bs * (
            num_chunks * (self.chunk_size * self.chunk_size * (self.d_state + self.d_inner)) + # intra chunks
            num_chunks * (self.d_inner * self.chunk_size * self.d_state * 2) + # inter chunks
            num_chunks * num_chunks * self.d_state * self.d_inner # decay chunk
        )
        return ssd_flops + proj_flops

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
            + f"{model_config.d_state}"
            + "c"
            + f"{model_config.chunk_size}"
            + "e"
            + f"{model_config.expand}"
        )