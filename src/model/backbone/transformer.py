"""A fast version of transformer with flash attention and transformer engine"""

"""Backbone should have d_input and d_output (to be defined)"""
"""I didn't put all the componenets of the model on cuda and in right type. But finally, after constructing the whole model, we will make them in the right dtype and device"""
import torch.nn as nn
import torch
import torch.nn.functional as F
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from transformer_engine.pytorch.jit import (
    set_jit_fusion_options,
)
from flash_attn import flash_attn_func, flash_attn_with_kvcache
from .layer import CustomLinear  # send the bias later
from .layer import FusedMLP
from ..op import bias_dropout_add_impl, apply_rotary_pos_emb
from .basebackbone import BaseBackbone, backbone_registry
from ...utils.registry import norm_registry


class InferenceParams:

    def __init__(
        self,
        num_layers,
        max_batch_size,
        max_sequence_length,
        num_heads,
        heads_dim,
        **kwargs,
    ):
        self.max_sequence_length = max_sequence_length
        self.max_batch_size = max_batch_size
        self.num_layers = num_layers
        self.batch_size_offset = 0
        self.sequence_len_offset = 0
        self.k_states = torch.empty(
            (
                self.num_layers,
                self.max_batch_size,
                self.max_sequence_length,
                num_heads,
                heads_dim,
            ),
            device=kwargs.get("device", "cuda"),
            dtype=kwargs.get("dtype", torch.float32),
        )
        self.v_states = torch.empty(
            (
                self.num_layers,
                self.max_batch_size,
                self.max_sequence_length,
                num_heads,
                heads_dim,
            ),
            device=kwargs.get("device", "cuda"),
            dtype=kwargs.get("dtype", torch.float32),
        )

    def dump(self, kv_states: Tuple[torch.Tensor, torch.Tensor] = None):
        # dump kv_states in memory
        k_states, v_states = kv_states
        (
            B,
            T,
            *dim,
        ) = k_states[0].shape
        batch_start = self.batch_size_offset
        batch_end = batch_start + B
        assert batch_end <= self.k_states.size(1)
        sequence_start = self.sequence_len_offset
        sequence_end = sequence_start + T
        assert sequence_end <= self.k_states.size(2)
        self.k_states = k_states[
            :, batch_start:batch_end, sequence_start:sequence_end, ...
        ]
        self.v_states = v_states[
            :, batch_start:batch_end, sequence_start:sequence_end, ...
        ]


class TransformerBlock(nn.Module):

    def __init__(
        self,
        i_layer,
        d_model,
        d_attn,
        d_ffn,
        num_q_heads,
        num_kv_heads,
        hidden_drop=0.1,
        ln="layernorm",
        bias=True,
        act_fn="gelu",
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_attn = d_attn
        self.d_ffn = d_ffn
        self.num_q_heads = num_q_heads
        assert self.d_attn % self.num_q_heads == 0
        self.head_dim = self.d_attn // self.num_q_heads
        self.num_kv_heads = num_kv_heads
        self.layer_number = i_layer
        self.hidden_dropout = hidden_drop
        device = kwargs.get("device", "cuda")
        dtype = kwargs.get("dtype", torch.float32)

        set_jit_fusion_options()
        self.ln1 = norm_registry[ln](self.d_model).to(device).to(dtype)
        self.qkv_linear = nn.Linear(
            self.d_model,
            (self.num_q_heads + 2 * self.num_kv_heads) * self.head_dim,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.o_linear = CustomLinear(
            self.d_attn,
            self.d_model,
            bias=bias,
            return_bias=True,
            device=device,
            dtype=dtype,
        )
        self.ln2 = norm_registry[ln](self.d_model).to(device).to(dtype)
        self.mlp = FusedMLP(
            self.d_model,
            self.d_ffn,
            bias=bias,
            act_fn=act_fn,
            device=device,
            dtype=dtype,
        )

    def _bias_dropout_add(self, hidden_state, bias, residual):
        bias_dropout_add_func = bias_dropout_add_impl(self.training)
        output = bias_dropout_add_func(
            (hidden_state, bias), residual, self.hidden_dropout
        )
        return output

    def forward(
        self,
        hidden_states,
        return_state=False,
        **kwargs,
    ):

        hidden_states = hidden_states.contiguous()
        bs, seq_len, _ = hidden_states.shape
        qkv_out = self.qkv_linear(self.ln1(hidden_states))
        q_out = qkv_out[..., : (self.num_q_heads * self.head_dim)]
        kv_out = qkv_out[..., (self.num_q_heads * self.head_dim) :]
        k_out, v_out = kv_out.chunk(2, -1)
        q_out = q_out.reshape(bs, seq_len, self.num_q_heads, self.head_dim)
        k_out = k_out.reshape(bs, seq_len, self.num_kv_heads, self.head_dim)
        v_out = v_out.reshape(bs, seq_len, self.num_kv_heads, self.head_dim)
        kv_state = (k_out.clone().detach(), v_out.clone().detach())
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

        attention_out, attention_bias = self.o_linear(attention_out)
        hidden_states = self._bias_dropout_add(
            attention_out, attention_bias, hidden_states
        )
        ln2_out = self.ln2(hidden_states)
        fc2_out, fc2_bias = self.mlp(ln2_out)
        hidden_states = self._bias_dropout_add(fc2_out, fc2_bias, hidden_states)
        return hidden_states, kv_state if return_state else None

    def step(self, hidden_states, state=None, **kwargs):
        hidden_states = hidden_states.contiguous()
        bs, seq_len, _ = (
            hidden_states.shape
        )  # hidden states shape -> [B, T, D], even that T=1
        qkv_out = self.qkv_linear(self.ln1(hidden_states))
        q_out = qkv_out[..., : (self.num_q_heads * self.head_dim)]
        kv_out = qkv_out[..., (self.num_q_heads * self.head_dim) :]
        k_out, v_out = kv_out.chunk(2, -1)
        q_out = q_out.reshape(bs, seq_len, self.num_q_heads, self.head_dim)
        k_out = k_out.reshape(bs, seq_len, self.num_kv_heads, self.head_dim)
        v_out = v_out.reshape(bs, seq_len, self.num_kv_heads, self.head_dim)
        # let position embedding deal with the right p
        new_state = (k_out.clone().detach(), v_out.clone().detach())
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
        # TODO: fuse updating, rotary for generation phase into one operation (flash_attn_kv_cache_func) to be faster
        attention_out, attention_bias = self.o_linear(attention_out)
        hidden_states = self._bias_dropout_add(
            attention_out, attention_bias, hidden_states
        )
        ln2_out = self.ln2(hidden_states)
        fc2_out, fc2_bias = self.mlp(ln2_out)
        hidden_states = self._bias_dropout_add(fc2_out, fc2_bias, hidden_states)
        return hidden_states, new_state


@backbone_registry.register("transformer")
class TransformerBackbone(BaseBackbone):

    def __init__(
        self,
        num_layers,
        d_model,
        d_attn,
        d_ffn,
        num_q_heads,
        num_kv_heads,
        hidden_drop=0.1,
        ln="layernorm",
        bias=True,
        act_fn="gelu",
        init: dict = None,
        **kwargs,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.d_model = d_model
        self.d_attn = d_attn
        self.d_ffn = d_ffn
        self.num_q_heads = num_q_heads
        assert self.d_attn % self.num_q_heads == 0
        self.head_dim = self.d_attn // self.num_q_heads
        self.num_kv_heads = num_kv_heads
        self.hidden_dropout = hidden_drop
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    i,
                    d_model,
                    d_attn,
                    d_ffn,
                    num_q_heads,
                    num_kv_heads,
                    hidden_drop,
                    ln,
                    bias,
                    act_fn,
                    **kwargs,
                )
                for i in range(num_layers)
            ]
        )
        self.ln_f = (
            norm_registry[ln](self.d_model)
            .to(kwargs.get("dtype", torch.float32))
            .to(kwargs.get("device", "cuda"))
        )
        self.apply(
            lambda module: self._init_weights(module=module, init_config=init)
        )

    @torch.no_grad()
    def _init_weights(self, module, init_config):
        try:
            super()._init_weights(module, init_config)
        except NotImplementedError:
            # define specific initialization here
            raise NotImplementedError

    def forward(
        self,
        hidden_states,
        return_state=False,  # whether to return kv cache, should be set as True in the prefill phase of generation
        **kwargs,  # check whether rotary_embedding is here, also contains device and dtype
    ):
        k_states = [] if return_state else None
        v_states = [] if return_state else None
        for layer in self.layers:
            hidden_states, kv_state = layer(
                hidden_states, return_state=return_state, **kwargs
            )
            if return_state:
                k_states.append(kv_state[0])
                v_states.append(kv_state[1])
        hidden_states = self.ln_f(hidden_states)
        return hidden_states, (torch.stack(k_states, dim=0), torch.stack(v_states, dim=0)) if return_state else None

    def step(self, hidden_states, states=None, **kwargs):
        new_k_states = []  #
        new_v_states = []
        for i, layer in enumerate(self.layers):
            hidden_states, kv_state = layer.step(hidden_states, states[i], **kwargs)
            new_k_states.append(kv_state[0])
            new_v_states.append(kv_state[1])
        hidden_states = self.ln_f(hidden_states)
        return (
            hidden_states,
            (torch.stack(new_k_states, dim=0), torch.stack(new_v_states, dim=0)),
        )

    @property
    def d_input(self):
        return self.d_model

    @property
    def d_output(self):
        return self.d_model

    @staticmethod
    def get_ckpt_name(model_config):
        return (
            "h"
            + f"{model_config.d_model}"
            + "a"
            + f"{model_config.d_attn}"
            + "f"
            + f"{model_config.d_ffn}"
            + "nkv"
            + f"{model_config.num_kv_heads}"
            + f"{model_config.act_fn}"
            + f"{model_config.ln}"
        )

    @property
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
        return 2 * self.num_layers * (attn_qo + attn_kv + sdp) + self.mlp_nflops(
            bs, seq_len
        )
        # + 2 * bs * seq_len * self.vocab_size * self.d_model # turns out to be the inputs and final logits

    @property
    def nparams(
        self,
    ):
        attn_qo = 2 * self.d_attn * self.d_model
        attn_kv = (
            2 * (self.d_attn // self.num_q_heads) * self.num_kv_heads * self.d_model
        )
        return self.num_layers * (attn_qo + attn_kv) + self.mlp_nparams()
        # + self.vocab_size * self.d_model # calculate in the embedding part

    @property
    def mlp_nflops(self, bs, seq):
        # as they're all linear layers. The flops just scales with the parameters
        mlp = 0
        for layer in self.model.layers:
            for para in layer.mlp.parameters():
                if len(para.shape) != 1:
                    mlp += para.numel()
        return 2 * mlp * bs * seq

    @property
    def mlp_nparams(
        self,
    ):
        mlp = 0
        for layer in self.model.layers:
            for para in layer.mlp.parameters():
                if len(para.shape) != 1:
                    mlp += para.numel()
        return mlp
