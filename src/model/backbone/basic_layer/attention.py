import torch.nn as nn
import torch
from causal_conv1d import causal_conv1d_fn
from einops import rearrange
from typing import Tuple
import torch.nn.functional as F
from ....utils.registry import layer_registry, init_registry, draw_registry, activation_registry, norm_registry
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

    def __init__(self, dim, heads = 1):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(heads, dim))
        nn.init.normal_(self.gamma, std = 0.02)

    def forward(self, x):
        out = torch.einsum('b l h, a h -> b a l h', x, self.gamma)
        return out

class InferenceParams:

    def __init__(
        self,
        num_layers,
        max_batch_size,
        max_sequence_length,
        num_heads,
        head_dim,
        num_states=2,
        **kwargs,
    ):
        self.max_sequence_length = max_sequence_length
        self.num_states = num_states
        self.max_batch_size = max_batch_size
        self.num_layers = num_layers
        self.batch_size_offset = 0
        self.sequence_len_offset = 0
        self.state = torch.empty(
            (
                self.num_layers,
                self.num_states,
                self.max_batch_size,
                self.max_sequence_length,
                num_heads,
                head_dim,
            ),
            device=kwargs.get("device", "cuda"),
            dtype=kwargs.get("dtype", torch.float32),
        )

    def dump(self, new_state: Tuple[torch.Tensor, torch.Tensor] = None):
        B, T, *dim = new_state[0, 0].shape
        batch_start = self.batch_size_offset
        batch_end = batch_start + B
        assert batch_end <= self.max_batch_size
        sequence_start = self.sequence_len_offset
        sequence_end = sequence_start + T
        assert sequence_end <= self.max_sequence_length
        self.state[:, :, batch_start:batch_end, sequence_start:sequence_end, ...] = (
            new_state
        )


@layer_registry.register("attention")
class Attention(Base):  # use rmsnorm directly

    def __init__(
        self,
        d_model,
        d_fake_qk, # all dimension 
        d_fake_v,  # all dimension
        num_head, # shared number of heads
        shared_list=[], # default: not shared any of q, k, v
        bias=False,
        conv=False,
        extra_norm=False,
        out_gating=False,
        ln="identity",
        act_fn="silu", # identity, silu, tanh
        attn_drop=0.0,
        init: dict = None,
        conv_init: dict=None,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_head = num_head
        self.shared_list = shared_list
        self.d_fake_v = d_fake_v
        self.d_fake_qk = d_fake_qk
        self.d_real_q = d_fake_qk if "q" not in self.shared_list else d_fake_qk // self.num_head
        self.num_qhead = self.num_head if "q" not in self.shared_list else 1
        self.d_real_k = d_fake_qk if "k" not in self.shared_list else d_fake_qk // self.num_head
        self.num_khead = self.num_head if "k" not in self.shared_list else 1
        if "q" in self.shared_list and "k" in self.shared_list and self.num_head != 1: # single head gives you bad performance. we deal with this by some tricks
            self.offsetscale_q = OffsetScale(self.d_real_q, heads=self.num_head)
            self.offsetscale_k = OffsetScale(self.d_real_k, heads=self.num_head)
        self.d_real_v = d_fake_v if "v" not in self.shared_list else d_fake_v // self.num_head
        self.num_vhead = self.num_head if "v" not in self.shared_list else 1

        self.conv = conv
        self.out_gating = out_gating
        self.init = init
        self.conv_init = conv_init
        factory_kwargs = {"device": kwargs.get("device", "cuda"), "dtype": kwargs.get("dtype", torch.float32)}
        qkv_proj = self.d_real_q + self.d_real_k + self.d_real_v
        in_proj = qkv_proj + (d_fake_v if self.out_gating else 0)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        self.scaling = (max(self.d_real_k, self.d_real_q) // self.num_head) ** (-0.5)

        if self.conv:
            self.conv_bias = torch.nn.Parameter(torch.empty(qkv_proj, **factory_kwargs))
            self.conv_weight = torch.nn.Parameter(torch.empty(qkv_proj, 4, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        self.extra_norm = norm_registry[ln](self.d_fake_v) if extra_norm else None
        self.o_linear = nn.Linear(d_fake_v, self.d_model, bias=bias, **factory_kwargs)
        self.ln = norm_registry[ln](self.d_model)  # only support pre-normalization here
        self.dropout = nn.Dropout(attn_drop)
        self.apply(lambda module: self._init_weights(module=module, init_config=init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)

    def forward(
        self,
        hidden_states,
        return_state=False,
        **kwargs,
    ):  # return necessary state
        hidden_states = hidden_states.contiguous()
        bs, seq_len, _ = hidden_states.shape
        shortcut = hidden_states
        ln_out = self.ln(hidden_states)
        zqkv = self.in_proj(ln_out)
        z, qkv = torch.split(zqkv, [self.d_fake_v if self.out_gating else 0, self.d_real_q + self.d_real_k + self.d_real_v], dim=-1) # (blp)
        qkv = causal_conv1d_fn(qkv.transpose(-1, -2), self.conv_weight, self.conv_bias, activation="silu").transpose(-1, -2) if self.conv else qkv
        qkv = self.act_fn(qkv)
        q_out, k_out, v_out = torch.split(qkv, [self.d_real_q, self.d_real_k, self.d_real_v], dim=-1)
        if "q" in self.shared_list and "k" in self.shared_list and self.num_head != 1:
            q_out = self.offsetscale_q(q_out)
            k_out = self.offsetscale_k(k_out)
            v_out = rearrange(v_out, "b l (a h) -> b a l h", a=self.num_head)
        else:
            q_out, k_out, v_out = [rearrange(m, "b l (a h) -> b a l h", a=head) for m, head in zip((q_out, k_out, v_out), (self.num_qhead, self.num_khead, self.num_vhead))]  # head format
        rotary_pos_emb = kwargs.get("rotary_pos_emb", None)
        if rotary_pos_emb is not None:
            cos, sin = rotary_pos_emb
            q_out, k_out = apply_rotary_pos_emb(q_out, k_out, cos, sin)
            q_out = q_out.to(v_out.dtype)
            k_out = k_out.to(v_out.dtype)
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device="cuda"), diagonal=0)
        qk_out = torch.einsum("balp, batp -> balt", q_out, k_out * self.scaling).masked_fill(~mask, -torch.inf)
        qk_out = F.softmax(qk_out, dim=-1, dtype=torch.float32).to(q_out.dtype)
        attention_out = rearrange(torch.einsum("balt, batp -> balp", qk_out, v_out), "b a l p -> b l (a p)")
        attention_out = attention_out * torch.sigmoid(z) if self.out_gating else attention_out
        norm_out = self.extra_norm(attention_out) if self.extra_norm is not None else attention_out
        attention_out = self.o_linear(norm_out)
        hidden_states = self.dropout(attention_out) + shortcut
        return hidden_states, None

    def step(
        self, hidden_states, state=None, **kwargs
    ):  # return the state of the current step [num_states, B, 1, ...]
        pass

    def nflops(self, bs, seq_len):
        attn_qo = 2 * bs * seq_len * self.d_attn * self.d_model
        attn_kv = (
            2
            * bs
            * seq_len
            * (self.d_attn // self.num_q_heads)
            * self.num_kv_heads
            * self.d_model
        )
        sdp = 2 * bs * seq_len * seq_len * self.d_attn
        return 2 * (attn_qo + attn_kv + sdp)

    @property
    def nparams(
        self,
    ):
        attn_qo = 2 * self.d_attn * self.d_model
        attn_kv = (
            2 * (self.d_attn // self.num_q_heads) * self.num_kv_heads * self.d_model
        )
        return attn_qo + attn_kv

    @staticmethod
    def get_ckpt_name(model_config):
        return (
            model_config._name_
            + "a"
            + f"{model_config.num_head}"
            + "nq"
            + f"{model_config.d_fake_qk}"
            + "nkv"
            + f"{model_config.d_fake_v}"
        )
