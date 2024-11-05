import torch.nn as nn
import torch
from typing import Tuple
from flash_attn import flash_attn_func
from ....utils.registry import layer_registry, norm_registry, residual_registry
from ...base import Base


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, q_pos_emb, k_pos_emb): # cos and sin has been taken out based on the position ids
    q_embed = (q * q_pos_emb[0]) + (rotate_half(q) * q_pos_emb[1])
    k_embed = (k * k_pos_emb[0]) + (rotate_half(k) * k_pos_emb[1])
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
class Attention(Base):  # attention + ln + residual connection

    def __init__(
        self,
        d_model,
        d_attn,
        num_q_heads,
        num_kv_heads,
        bias=True,
        ln="identity",
        residual="identity",
        attn_drop=0.0,
        init: dict = None,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_attn = d_attn
        self.num_q_heads = num_q_heads
        assert self.d_attn % self.num_q_heads == 0
        self.head_dim = self.d_attn // self.num_q_heads
        self.num_kv_heads = num_kv_heads
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        if kwargs.get("qk_conv", False):
            self.qk_conv = nn.Conv1d(
                self.d_model,
                self.d_model,
                kernel_size=kwargs["kernel_size"],
                padding=kwargs["kernel_size"] - 1,
                groups=self.d_model,
            )
            self.qk_conv_silu = nn.SiLU()
            self.qk_linear = nn.Linear(
                self.d_model,
                (self.num_q_heads + self.num_kv_heads) * self.head_dim,
                bias=bias,
                **factory_kwargs,
            )
            self.v_linear = nn.Linear(
                self.d_model,
                self.num_kv_heads * self.head_dim,
                bias=bias,
                **factory_kwargs,
            )
        else:
            self.qk_conv = None
            self.qkv_linear = nn.Linear(
                self.d_model,
                (self.num_q_heads + 2 * self.num_kv_heads) * self.head_dim,
                bias=bias,
                **factory_kwargs,
            )
        if kwargs.get("o_gate", False):
            self.o_gate = nn.Linear(
                self.d_model, self.d_attn, bias=bias, **factory_kwargs
            )
        else:
            self.o_gate = None
        self.o_linear = nn.Linear(
            self.d_attn, self.d_model, bias=bias, **factory_kwargs
        )
        self.ln = norm_registry[ln](self.d_model)  # only support pre-normalization here
        assert residual in ["identity", "residual"]  # either identity or residual
        self.dropout = nn.Dropout(attn_drop)
        self.residual = residual_registry[residual]()
        self.apply(lambda module: self._init_weights(module=module, init_config=init))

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
        if return_state:
            kv_state = torch.stack(
                [k_out.clone().detach(), v_out.clone().detach()]
            )  # (num_of_states, B, L, kv_heads, head_dim)
        # apply rotary embedding
        rotary_pos_emb = kwargs.get("rotary_pos_emb", None)
        if rotary_pos_emb is not None:
            assert isinstance(rotary_pos_emb, Tuple)
            q_pos_emb, k_pos_emb = rotary_pos_emb
            q_out = apply_rotary_pos_emb(q_out, q_pos_emb)
            k_out = apply_rotary_pos_emb(k_out, k_pos_emb)
        attention_out = flash_attn_func(q_out, k_out, v_out, causal=True).reshape(
            bs, seq_len, self.d_attn
        )
        if self.o_gate is not None:
            output_gate = torch.sigmoid(self.o_gate(ln_out))
            attention_out = attention_out * output_gate
        attention_out = self.o_linear(attention_out)
        hidden_states = self.residual(self.dropout(attention_out), shortcut)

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
        # let position embedding deal with the right p
        new_state = torch.stack(
            [k_out.clone().detach(), v_out.clone().detach()]
        )  # (num_of_states, B, L, kv_heads, head_dim)
        if state is not None:
            k_out = torch.cat([state[0], k_out], dim=1)
            v_out = torch.cat([state[1], v_out], dim=1)

        rotary_pos_emb = kwargs.get("rotary_pos_emb", None)
        if rotary_pos_emb is not None:
            assert isinstance(rotary_pos_emb, Tuple)
            q_pos_emb, k_pos_emb = rotary_pos_emb
            q_out = apply_rotary_pos_emb(q_out, q_pos_emb)
            k_out = apply_rotary_pos_emb(k_out, k_pos_emb)

        attention_out = flash_attn_func(q_out, k_out, v_out, causal=True).reshape(
            bs, seq_len, self.d_attn
        )  # not using kv cache function should be enough here, might be slow compared to doing updating, rotary, ... all in one step

        if self.o_gate is not None:
            output_gate = torch.sigmoid(self.o_gate(ln_out))
            attention_out = attention_out * output_gate

        # TODO: fuse updating, rotary for generation phase into one operation (flash_attn_kv_cache_func) to be faster
        attention_out = self.o_linear(attention_out)
        hidden_states = self.residual(self.dropout(attention_out), shortcut)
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
