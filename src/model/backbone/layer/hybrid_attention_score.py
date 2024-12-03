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


@layer_registry.register("hybrid_attention_score")
class HybridAttentionScore(Base):  # attention + ln + residual connection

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
        # in_proj first
        xbc_proj = self.d_inner * 2 + 2 * self.d_state + self.d_head
        in_proj = xbc_proj + (self.d_inner if self.out_gating else 0)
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

    def apply_rope(self, q, x, **kwargs):
        cos, sin= kwargs.get("rotary_pos_emb", None)
        cos = rearrange(cos, "b a (c l) h -> b a c l h", c=q.shape[-3])
        sin = rearrange(sin, "b a (c l) h -> b a c l h", c=q.shape[-3])
        q_rope, x_rope = apply_rotary_pos_emb(q, x, cos, sin) # (b a l h)
        return q_rope.to(x.dtype), x_rope.to(x.dtype)

    def get_score(self, x: torch.Tensor, q: torch.Tensor, **kwargs): # (b a c l p)
        num_chunk = x.shape[-3]
        q_rope, x_rope = self.apply_rope(q, x, **kwargs)
        self_score = torch.einsum("baclp,baclp->bacl", q_rope, x_rope)
        last_score = torch.einsum("baclp,baclp->bacl", q_rope, torch.roll(x_rope, shifts=1, dims=-2)).index_fill(-1, torch.tensor([0]).cuda(), -torch.inf)
        mask = torch.tril(torch.ones(num_chunk, num_chunk, dtype=torch.bool, device="cuda"), diagonal=-1)
        inter_score = torch.einsum("bazlp,bacp->bazlc", q_rope, x_rope[..., -1, :]).transpose(-2, -3).masked_fill(~mask, -torch.inf).transpose(-2, -3) # (b a z l c)
        # intra_score
        stacked_score = torch.stack([last_score, self_score], dim=-1)
        intra_score = F.softmax(stacked_score, dim=-1, dtype=torch.float32).to(x.dtype)
        inter_score = F.softmax(torch.cat([inter_score, stacked_score], dim=-1), dim=-1, dtype=torch.float32).to(x.dtype) # (b a z l c+1)
        return (intra_score[..., 0], intra_score[..., 1]), (inter_score[..., : -2], inter_score[..., -2], inter_score[..., -1])

    def conv_bias_act_split(self, xBCkq):
        if self.conv:
            xBCkq = causal_conv1d_fn(xBCkq.transpose(-1, -2), self.conv_weight, None, None).transpose(-1, -2)
        if self.xbc_bias_type == "learnable":
            xBCkq = xBCkq + self.conv_bias
        elif self.xbc_bias_type == "plus1":
            xBCkq = xBCkq + 1.0
        elif self.xbc_bias_type == "no":
            pass
        else:
            raise NotImplementedError
        x, B, C, k, q = torch.split(self.act_fn(xBCkq), [self.d_inner, self.d_state, self.d_state, self.d_inner, self.d_head], dim=-1)
        return x, B, C, k, q

    def forward_woBC(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        seq_len = hidden_states.shape[-2]
        num_chunk = seq_len // self.chunk_size
        zxBCkq = self.in_proj(hidden_states)
        z, xBCkq = torch.split(zxBCkq, [self.d_inner if self.out_gating else 0, self.d_inner * 2 + 2 * self.d_state + self.d_head], dim=-1)
        x, B, C, k, q = self.conv_bias_act_split(xBCkq)
        shortcut = x
        # ssm
        x, B, C, k, q = [rearrange(m, "b (c l) (a h) -> b a c l h", a=head, c=num_chunk) for m, head in zip((x, B, C, k, q), (self.num_head, 1, 1, self.num_head, 1))]  # head format
        intra_score, inter_score = self.get_score(k, q, **kwargs)
        x = x * intra_score[1].unsqueeze(-1)  # (b a c l h)
        score = torch.log(intra_score[0] + 1e-9)
        score_segsum_intra = torch.exp(segsum(score))
        intra_out = torch.einsum("baclt,bactp -> baclp", score_segsum_intra, x)
        state_intra = intra_out[..., -1, :] # (b a c p)
        # score
        inter_out = torch.einsum("bazlc,bacp -> bazlp", inter_score[0], state_intra)
        self_out = x
        intra_out = (intra_out - self_out) * (inter_score[1] / (intra_score[0] + 1e-9)).unsqueeze(-1)  + self_out * (inter_score[2] / (intra_score[1] + 1e-9)).unsqueeze(-1)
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
        x, B, C, q = [rearrange(m, "b (c l) (a p) -> b a c l p", a=head, c=num_chunk) for m, head in zip((x, B, C, q), (self.num_head, 1, 1, 1))]  # head format
        intra_score, inter_score = self.get_score(x, q, **kwargs)
        # ssm
        x = x * intra_score[1].unsqueeze(-1)  # (b a c l h)
        score = torch.log(intra_score[0] + 1e-9)
        score_segsum_intra = torch.exp(segsum(score))
        score_cumsum = torch.cumsum(score, dim=-1) # (b a c l)
        # intra_out
        attn_map = torch.einsum("baclh,bacth,baclt->baclt", C, B, score_segsum_intra) # (b, a, c, l, t)
        intra_out = torch.einsum("baclt,bacth -> baclh", attn_map, x)
        # intra_state
        score_segsum_chunkend = score_cumsum[..., -1:] - torch.cumsum(score, dim=-1) # (b a c l)
        state_intra = torch.einsum("baclh,bacl,baclp -> bachp", B, torch.exp(score_segsum_chunkend), x) # (b a c h p)
        # score
        inter_out = torch.einsum("bazlh,bazlc,bachp -> bazlp", C, inter_score[0], state_intra)
        self_out = torch.einsum("bazlh,bazlh,bazlp -> bazlp", C, B, x)
        intra_out = (intra_out - self_out) * (inter_score[1] / (intra_score[0] + 1e-9)).unsqueeze(-1)  + self_out * (inter_score[2] / (intra_score[1] + 1e-9)).unsqueeze(-1)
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