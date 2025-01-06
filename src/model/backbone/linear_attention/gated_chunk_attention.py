from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry
from ....utils import config as util_config
from ...base import Base


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin): # cos and sin has been taken out based on the position ids
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class OffsetScale(nn.Module):
    def __init__(self, dim, num_head=1):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(num_head, dim))
        self.beta = nn.Parameter(torch.zeros(num_head, dim))
        nn.init.normal_(self.gamma, std = 0.02)

    def forward(self, x) -> torch.Tensor:
        out = torch.einsum('b l h, a h -> b l a h', x, self.gamma) + self.beta
        return rearrange(out, "b l a h -> b a l h")


class ReLUSquared(nn.Module):
    def forward(self, x, *args, **kwargs):
        return F.relu(x) ** 2


@layer_registry.register("gated_chunk_attention")
class GatedChunkAttention(Base): # output gate and chunk-wise computation, refer to the paper "transformer quality in linear time"

    def __init__(
        self,
        d_model,
        chunk_size=64,
        expand=2, # expand_v
        num_head=8,
        reduced_qk=False,
        linear_qk="new", # "new", "reduced", "same"
        attn_fn="softmax",
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        act_fn="silu", # silu, identity
        init=None,
        conv_init=None,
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
        self.d_head_v = self.d_v // self.num_head
        self.reduced_qk = reduced_qk
        self.linear_qk = linear_qk

        if reduced_qk:
            self.d_head_qk = self.d_qk = 64
        else:
            self.d_head_qk = self.d_model // self.num_head
            self.d_qk = self.d_model
        self.d_qk = self.d_qk * 2 if self.linear_qk == "new" else self.d_qk

        self.expand_head = self.num_head if self.reduced_qk else 1
        self.expand_head = 2 * self.expand_head if self.linear_qk == "reduced" else self.expand_head
        if self.expand_head != 1:
            self.offset_q = OffsetScale(self.d_qk, self.expand_head)
            self.offset_k = OffsetScale(self.d_qk, self.expand_head)

        self.bias = bias
        self.d_conv = d_conv
        self.conv = conv
        self.out_gating = out_gating

        self.init = init
        self.conv_init = conv_init

        # in_proj first
        xbc_proj = self.d_v + 2 * self.d_qk
        in_proj = xbc_proj + (self.d_v if self.out_gating else 0)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_bias = torch.nn.Parameter(torch.empty(xbc_proj, **factory_kwargs))
            self.conv_weight = torch.nn.Parameter(torch.empty(xbc_proj, self.d_conv, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        # output and norm
        self.input_norm = RMSNormGated(self.d_model, eps=1.0e-9, norm_before_gate=False, group_size=self.d_model, **factory_kwargs)
        self.attn_fn = ReLUSquared() if attn_fn == "relusquared" else F.softmax
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)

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
        seq_len = hidden_states.shape[-2]
        assert seq_len % self.chunk_size == 0, "not support such seq len"
        num_chunk = seq_len // self.chunk_size
        hidden_states = self.input_norm(hidden_states)
        zxBC = self.in_proj(hidden_states)
        z, xBC = torch.split(zxBC, [self.d_v if self.out_gating else 0, self.d_v + 2 * self.d_qk], dim=-1)
        x, B, C = self.conv_bias_act_split(xBC)
        B_quad = C_quad = B_lin = C_lin = None
        x = rearrange(x, "b (c l) (a h) -> b a c l h", a=self.num_head, c=num_chunk)
        if self.expand_head != 1:
            B = self.offset_k(B)
            C = self.offset_q(C)
        if self.linear_qk == "new":
            B_quad, B_lin = B[..., :self.d_qk // 2], B[..., self.d_qk // 2:]
            C_quad, C_lin = C[..., :self.d_qk // 2], C[..., self.d_qk // 2:]
        elif self.linear_qk == "reduced":
            B_quad, B_lin = B[:, :self.expand_head // 2], B[:, self.expand_head // 2:]
            C_quad, C_lin = C[:, :self.expand_head // 2], C[:, self.expand_head // 2:]
        else:
            B_quad, B_lin, C_quad, C_lin = B, B, C, C

        if not self.reduced_qk:
            if B_quad.shape[1] == 1:
                B_quad, B_lin, C_quad, C_lin = map(lambda m: m.squeeze(dim=1), (B_quad, B_lin, C_quad, C_lin))
            B_quad, B_lin, C_quad, C_lin = map(lambda m: rearrange(m, "b l (a h)  -> b a l h", a=self.num_head),
                                               (B_quad, B_lin, C_quad, C_lin))
        C_quad, B_quad = self.apply_rope(C_quad, B_quad, **kwargs)
        C_lin, B_lin = self.apply_rope(C_lin, B_lin, **kwargs)
        B_quad, B_lin, C_quad, C_lin = map(lambda m: rearrange(m, "b a (c l) h  -> b a c l h", c=num_chunk),
                                            (B_quad, B_lin, C_quad, C_lin))
        # inner chunk
        mask = torch.tril(torch.ones(self.chunk_size, self.chunk_size, dtype=torch.bool, device="cuda"), diagonal=0)
        quad_qk = torch.einsum("baclh, bacth -> baclt", C_quad, B_quad).masked_fill(~mask, -torch.inf)  # (b, a, c, l, t)
        quad_qk = self.attn_fn(quad_qk / self.chunk_size, dim=-1, dtype=torch.float32).to(C_quad.dtype)
        quad_out = torch.einsum("baclt, bactp -> baclp", quad_qk, x)
        # inter chunk
        lin_kv = torch.einsum("baclh, baclp -> bachp", B_lin, x) / self.chunk_size
        lin_kv = F.pad(lin_kv.cumsum(dim=2), (0, 0, 0, 0, 1, -1), value = 0.)
        lin_out = torch.einsum("baclh, bachp -> baclp", C_lin, lin_kv)
        out = rearrange(quad_out + lin_out, "b a c l p -> b (c l) (a p)")
        gate_out = out * F.silu(z) if self.out_gating else out
        final_out = self.out_proj(gate_out) + block_shortcut
        return final_out, None

    def step(self, hidden_states, state=None, **kwargs):
        pass

    def nflops(self, bs, seq_len): #TODO: check here, in fact. I'm not very sure
        pass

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