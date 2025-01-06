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

    def forward(self, x):
        out = torch.einsum('b l h, a h -> b l a h', x, self.gamma) + self.beta
        return rearrange(out, "b l a h -> b a l h")


class ReLUSquared(nn.Module):
    def forward(self, x, *args, **kwargs):
        return F.relu(x) ** 2


@layer_registry.register("gated_attention")
class GatedAttention(Base): # output gate, refer to the paper "transformer quality in linear time"

    def __init__(
        self,
        d_model,
        expand=2, # expand_v
        num_head=8,
        reduced_qk=False,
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
        self.d_model = d_model
        self.d_v = d_model * expand
        self.num_head = num_head
        assert self.d_model % self.num_head == 0
        self.d_head_v = self.d_v // self.num_head
        self.reduced_qk = reduced_qk
        if reduced_qk:
            self.d_head_qk = self.d_qk = 64
            self.offset_q = OffsetScale(self.d_head_qk, num_head)
            self.offset_k = OffsetScale(self.d_head_qk, num_head)
        else:
            self.d_qk = self.d_model
            self.d_head_qk = self.d_model // self.num_head
        self.bias = bias

        self.d_conv = d_conv
        self.conv = conv
        self.out_gating = out_gating

        self.init = init
        self.conv_init = conv_init

        # in_proj first
        xbc_proj = self.d_v + 2 * self.d_qk
        in_proj = xbc_proj + (self.d_v if self.out_gating else 0)
        self.prepare_gating(**factory_kwargs)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_bias = torch.nn.Parameter(torch.empty(xbc_proj, **factory_kwargs))
            self.conv_weight = torch.nn.Parameter(torch.empty(xbc_proj, self.d_conv, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        # outputs and norm
        self.input_norm = RMSNormGated(self.d_model, eps=1.0e-9, norm_before_gate=False, group_size=self.d_model, **factory_kwargs)
        if attn_fn == "softmax":
            self.attn_fn = F.softmax
        elif attn_fn == "relusquared":
            self.attn_fn = ReLUSquared()
        else:
            raise NotImplementedError
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)

    def prepare_gating(self, **factory_kwargs):
        self.register_buffer("g", torch.tensor(0.0))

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
        hidden_states = self.input_norm(hidden_states)
        zxBC = self.in_proj(hidden_states)
        z, xBC = torch.split(zxBC, [self.d_v if self.out_gating else 0, self.d_v + 2 * self.d_qk], dim=-1)
        x, B, C = self.conv_bias_act_split(xBC)
        if self.reduced_qk:
            x = rearrange(x, "b l (a h) -> b a l h", a=self.num_head)
            B = self.offset_k(B)
            C = self.offset_q(C)
        else:
            x, B, C = [rearrange(m, "b l (a h) -> b a l h", a=self.num_head) for m in (x, B, C)]
        C, B = self.apply_rope(C, B, **kwargs)
        C = C * self.d_head_qk ** -0.5
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device="cuda"), diagonal=0)
        attn_map = torch.einsum("balh,bath->balt", C, B).masked_fill(~mask, -torch.inf)  # (b, a, l, t)
        attn_map = self.attn_fn(attn_map, dim=-1, dtype=torch.float32).to(C.dtype)
        out = torch.einsum("balt, batp -> balp", attn_map, x)
        out = rearrange(out, "b a l p -> b l (a p)")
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