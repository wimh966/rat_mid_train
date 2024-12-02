import torch.nn as nn
import torch
from causal_conv1d import causal_conv1d_fn
from einops import rearrange, repeat
from typing import Tuple
from flash_attn import flash_attn_func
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
        d_attn,
        num_q_heads,
        num_kv_heads,
        bias=False,
        conv=False, 
        out_gating=False,
        ln="identity",
        attn_drop=0.0,
        init: dict = None,
        conv_init: dict=None,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_attn = d_attn
        self.num_q_heads = num_q_heads
        assert self.d_attn % self.num_q_heads == 0
        self.head_dim = self.d_attn // self.num_q_heads
        self.num_kv_heads = num_kv_heads
        self.conv = conv
        self.out_gating = out_gating
        self.init = init
        self.conv_init = conv_init
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        qkv_proj = (self.num_q_heads + self.num_kv_heads * 2) * self.head_dim
        in_proj = qkv_proj + (self.d_attn if self.out_gating else 0)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_bias = torch.nn.Parameter(torch.empty(qkv_proj, **factory_kwargs))
            self.conv_weight = torch.nn.Parameter(torch.empty(qkv_proj, 4, **factory_kwargs))

        self.o_linear = nn.Linear(self.d_attn, self.d_model, bias=bias, **factory_kwargs)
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
        ln_out = self.ln(shortcut)
        zqkv = self.in_proj(hidden_states)
        z, qkv = torch.split(zqkv, [self.d_attn if self.out_gating else 0, (self.num_q_heads + 2 * self.num_kv_heads) * self.head_dim], dim=-1) # (blp)
        qkv = causal_conv1d_fn(qkv.transpose(-1, -2), self.conv_weight, self.conv_bias, activation="silu").transpose(-1, -2) if self.conv else qkv
        q_out, k_out, v_out = torch.split(qkv, [self.num_q_heads * self.head_dim, self.num_kv_heads * self.head_dim, self.num_kv_heads * self.head_dim], dim=-1)
        q_out, k_out, v_out = [rearrange(m, "b l (a h) -> b a l h", a=head) for m, head in zip((q_out, k_out, v_out), (self.num_q_heads, self.num_kv_heads, self.num_kv_heads))]  # head format
        rotary_pos_emb = kwargs.get("rotary_pos_emb", None)
        if rotary_pos_emb is not None:
            cos, sin = rotary_pos_emb
            q_out, k_out = apply_rotary_pos_emb(q_out, k_out, cos, sin)
            q_out = q_out.to(v_out.dtype)
            k_out = k_out.to(v_out.dtype)
        if return_state:
            kv_state = torch.stack(
                [k_out.clone().detach(), v_out.clone().detach()]
            )  # (num_of_states, B, L, kv_heads, head_dim)

        attention_out = flash_attn_func(q_out, k_out, v_out, causal=True).reshape(bs, seq_len, self.d_attn)
        attention_out = attention_out * torch.sigmoid(z) if self.out_gating else attention_out
        attention_out = self.o_linear(attention_out)
        hidden_states = self.dropout(attention_out) + shortcut
        return hidden_states, kv_state if return_state else None

    def step(
        self, hidden_states, state=None, **kwargs
    ):  # return the state of the current step [num_states, B, 1, ...]
        hidden_states = hidden_states.contiguous()
        bs, seq_len, _ = hidden_states.shape
        shortcut = hidden_states
        ln_out = self.ln(hidden_states)
        if self.qk_conv is not None:
            qk_conv_out = self.qk_conv(ln_out.transpose(-1, -2))[
                ..., :seq_len
            ].transpose(-1, -2)
            qk_out = self.qk_linear(self.qk_conv_silu(qk_conv_out))
            q_out = qk_out[..., : (self.num_q_heads * self.head_dim)]
            k_out = qk_out[..., (self.num_q_heads * self.head_dim) :]
            v_out = self.v_linear(ln_out)
        else:
            qkv_out = self.qkv_linear(ln_out)
            q_out = qkv_out[..., : (self.num_q_heads * self.head_dim)]
            kv_out = qkv_out[..., (self.num_q_heads * self.head_dim) :]
            k_out, v_out = kv_out.chunk(2, -1)

        q_out = q_out.reshape(bs, seq_len, self.num_q_heads, self.head_dim)
        k_out = k_out.reshape(bs, seq_len, self.num_kv_heads, self.head_dim)
        v_out = v_out.reshape(bs, seq_len, self.num_kv_heads, self.head_dim)

        rotary_pos_emb = kwargs.get("rotary_pos_emb", None)
        if rotary_pos_emb is not None:
            cos, sin = rotary_pos_emb
            q_out, k_out = apply_rotary_pos_emb(q_out, k_out, cos, sin)
        new_state = torch.stack(
            [k_out.clone().detach(), v_out.clone().detach()]
        )  # (num_of_states, B, L, kv_heads, head_dim)
        if state is not None:
            k_out = torch.cat([state[0], k_out], dim=1)
            v_out = torch.cat([state[1], v_out], dim=1)

        attention_out = flash_attn_func(q_out, k_out, v_out, causal=True).reshape(
            bs, seq_len, self.d_attn
        )  # not using kv cache function should be enough here, might be slow compared to doing updating, rotary, ... all in one step

        if self.o_gate is not None:
            output_gate = torch.sigmoid(self.o_gate(ln_out))
            attention_out = attention_out * output_gate

        # TODO: fuse updating, rotary for generation phase into one operation (flash_attn_kv_cache_func) to be faster
        attention_out = self.o_linear(attention_out)
        hidden_states = self.dropout(attention_out) + shortcut
        return hidden_states, new_state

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
            + f"{model_config.d_attn}"
            + "nq"
            + f"{model_config.num_q_heads}"
            + "nkv"
            + f"{model_config.num_kv_heads}"
        )
