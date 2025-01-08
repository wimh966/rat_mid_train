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


@layer_registry.register("minimal_hybrid")
class MinimalHybrid(Base):  # attention + ln + residual connection

    def __init__(
        self,
        d_model,
        d_qk=64,
        d_state=128,
        d_conv=4,
        expand=2,
        d_head=64,
        bias=False,
        conv=False,
        out_gating=False,
        ssm_shortcut=False, # normal, ssm
        act_fn="tanh", # tanh, silu, relu
        extra_norm=False, # extra normalization
        gating_design="rnn", 
        k_design="gating",
        chunk_size=256,
        init=None,
        conv_init=None,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": kwargs.get("device", "cuda"), "dtype": kwargs.get("dtype", torch.float32)}
        self.d_model = d_model
        self.d_state = d_state
        self.d_qk = d_qk
        self.d_head = d_head
        self.d_inner = d_model * expand
        self.d_conv = d_conv
        self.chunk_size = chunk_size
        self.bias = bias
        self.conv = conv
        self.out_gating = out_gating
        self.ssm_shortcut = ssm_shortcut
        self.k_design = k_design
        assert self.d_inner % self.d_head == 0
        self.num_head = self.d_inner // self.d_head
        self.init = init
        self.conv_init = conv_init
        self.gating_design = gating_design
        assert self.gating_design == "rnn"
        assert self.k_design == "gating"
        # in_proj first
        xqk_proj = self.d_inner + (self.num_head + 1) * self.d_qk
        in_proj = xqk_proj + (self.d_inner if self.out_gating else 0) + 2 * self.num_head # k gating, x gating
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_bias = torch.nn.Parameter(torch.empty(xqk_proj, **factory_kwargs))
            self.conv_weight = torch.nn.Parameter(torch.empty(xqk_proj, self.d_conv, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        # output and norm
        self.input_norm = RMSNormGated(self.d_model, eps=1.0e-9, norm_before_gate=False, group_size=self.d_model, **factory_kwargs)
        self.extra_norm = RMSNormGated(self.d_inner, eps=1.0e-9, norm_before_gate=False, group_size=self.d_inner, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)

    def update_xk_gating(self, g: torch.Tensor, xk: torch.Tensor):
        score = rearrange(torch.sigmoid(g), "b (c l) a -> b a c l", c=xk.shape[-3])  # num_chunk
        self_score = 1.0 - score
        self_score[..., 0] = 1.0
        score = torch.log(score + 1.0e-9)
        xk = xk * self_score.unsqueeze(-1)
        score_segsum_intra = torch.exp(segsum(score)) # a dimension (b a c l)
        return torch.einsum("baclt, bactp -> baclp", score_segsum_intra, xk)

    def conv_bias_act_split(self, xqk):
        if self.conv:
            xqk = causal_conv1d_fn(xqk.transpose(-1, -2), self.conv_weight, self.conv_bias).transpose(-1, -2)
        x, q, k = torch.split(self.act_fn(xqk), [self.d_inner, self.d_qk, self.d_qk * self.num_head], dim=-1)
        return x, q, k

    def apply_rope(self, q, k, **kwargs):
        cos, sin= kwargs.get("rotary_pos_emb", None)
        cos = rearrange(cos, "b a (c l) h -> b a c l h", c=q.shape[-3])
        sin = rearrange(sin, "b a (c l) h -> b a c l h", c=q.shape[-3])
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin) # (b a l h)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def forward_woBC(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        seq_len = hidden_states.shape[-2]
        num_chunk = seq_len // self.chunk_size
        zxqkg = self.in_proj(hidden_states)
        z, xqk, g = torch.split(zxqkg, [self.d_inner if self.out_gating else 0, self.d_inner + (self.num_head + 1) * self.d_qk, 2 * self.num_head], dim=-1)
        x, q, k = self.conv_bias_act_split(xqk)
        shortcut = x
        x, k, q = [rearrange(m, "b (c l) (a h) -> b a c l h", a=head, c=num_chunk) for m, head in zip((x, k, q), (self.num_head, self.num_head, 1))]  # head format
        q_rope, k_rope = self.apply_rope(q, k, **kwargs)
        intra_out_k_rope = self.update_xk_gating(g, torch.cat([x, k_rope], dim=1))
        intra_out = intra_out_k_rope[:, :self.num_head]  # (b a c l p)
        k_rope = intra_out_k_rope[:,self.num_head:] # (b a c l h)
        mask = torch.tril(torch.ones(num_chunk, num_chunk, dtype=torch.bool, device="cuda"), diagonal=-1)
        inter_chunk_score = torch.einsum("bazlh,bach->bazlc", q_rope, k_rope[..., -1, :]).transpose(-2, -3).masked_fill(~mask, -torch.inf).transpose(-2, -3) # (b a z l c)
        inter_self_score = torch.einsum("bazlh,bazlh->bazl", q_rope, k_rope) # self block
        inter_score = F.softmax(torch.cat([inter_chunk_score, inter_self_score.unsqueeze(-1)], dim=-1), dim=-1, dtype=torch.float32).to(k.dtype) # (b a z l c+1)
        inter_out = torch.einsum("bazlc,bacp -> bazlp", inter_score[..., :-1], intra_out[..., -1, :])
        out = inter_out + intra_out * inter_score[..., -1].unsqueeze(-1)
        out = rearrange(out, "b a c l p -> b (c l) (a p)")
        out = out + shortcut if self.ssm_shortcut else out
        norm_out = self.extra_norm(out, z if self.out_gating else None) if self.extra_norm is not None else out
        final_out = self.out_proj(norm_out) + block_shortcut
        return final_out, None

    def forward(self, hidden_states, return_state=False, **kwargs):
        if self.d_state == 0:
            return self.forward_woBC(hidden_states, return_state, **kwargs)
        raise NotImplementedError
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        seq_len = hidden_states.shape[-2]
        num_chunk = seq_len // self.chunk_size
        zxBCgbq = self.in_proj(hidden_states)
        z, xBC, g, bq = torch.split(zxBCgbq, [self.d_inner if self.out_gating else 0, self.d_inner + 2 * self.d_state, self.num_head if self.gating_design != "attention" else self.d_head, self.d_head], dim=-1)
        x, B, C = self.conv_bias_act_split(xBC)
        x, B, C, bq = [rearrange(m, "b (c l) (a h) -> b a c l h", a=head, c=num_chunk) for m, head in zip((x, B, C, bq), (self.num_head, 1, 1, 1))]  # head format
        score, self_score = self.get_gating_score_chunk(g, num_chunk, x)
        shortcut = x  # (b a c l p)
        # ssm
        x = x * self_score.unsqueeze(-1)  # (b a c l h)
        score_segsum_intra = torch.exp(segsum(score))
        # for each chunk/ block
        attn_map = torch.einsum("baclh,bacth,baclt->baclt", C, B, score_segsum_intra)
        intra_out = torch.einsum("baclt,bacth -> baclh", attn_map, x)
        out = intra_out + shortcut if self.ssm_shortcut else intra_out
        norm_out = self.extra_norm(out, z if self.out_gating else None) if self.extra_norm is not None else out

        bq_rope, x_rope = self.apply_rope(bq, x, **kwargs)
        bk = torch.einsum("baclt, bactp -> baclp", score_segsum_intra, x_rope)
        chunk_score = torch.einsum("bazlp, bacp -> bazlc", bq_rope, bk[..., -1, :])
        mask = torch.tril(torch.ones(num_chunk, num_chunk, dtype=torch.bool, device="cuda"), diagonal=-1)
        chunk_score = chunk_score.transpose(-2, -3).masked_fill(~mask, -torch.inf).transpose(-2, -3) # (b a z l c)
        chunk_score = torch.cat([chunk_score, torch.einsum("bazlp, bazlp -> bazl", bq_rope, bk).unsqueeze(-1)], dim=-1)
        chunk_score = F.softmax(chunk_score, dim=-1, dtype=torch.float32).to(x.dtype) # (b a z l c+1)
        # note that norm out is not right here. You should correct it.
        chunk_inter_out = torch.einsum("bazlc, bacp -> bazlp", chunk_score[..., :-1], norm_out[..., -1, :])
        out = chunk_inter_out + chunk_score[..., -1].unsqueeze(-1) * norm_out # (b a z l p)
        out = rearrange(out, "b a z l p -> b (z l) (a p)")
        final_out = self.out_proj(out) + block_shortcut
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