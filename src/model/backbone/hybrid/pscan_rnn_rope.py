from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ..util import apply_rotary_pos_emb
from ...op import pscan
# shared fgating, small q and k, out gating, x, out_proj
# RNN-based parameter distributed


@layer_registry.register("hybrid_pscan_rnn_rope")
class HybridPscanRNNRope(Base):

    def __init__(
        self,
        d_model,
        expand_v=1.0,
        num_head=8,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        extra_norm=False,
        act_fn="silu", # silu, identity
        init=None,
        conv_init=None,
        chunk_size=64,
        rope=False,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": kwargs.get("device", "cuda"),
                          "dtype": kwargs.get("dtype", torch.float32)}
        self.chunk_size = chunk_size
        self.d_model = d_model
        self.d_v = int(d_model * expand_v)
        self.num_head = num_head
        assert self.d_model % self.num_head == 0
        assert bias is False
        assert extra_norm is False
        assert conv is False

        self.d_head_v = self.d_v // self.num_head
        self.d_conv = d_conv
        self.conv = conv
        self.out_gating = out_gating
        self.chunk_size = chunk_size
        self.rope = rope
        self.num_head_k = self.num_head if not self.out_gating else 1
        self.in_proj = nn.Linear(d_model, (3 * self.d_v + 2 * self.d_head_v) if self.out_gating else (3 * self.d_v + self.d_head_v), bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_weight = nn.Parameter(torch.empty(self.d_v, self.d_conv, **factory_kwargs))
        self.gate_bias = nn.Parameter(torch.empty(self.d_v, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        self.input_norm = norm_registry["rmsnorm"](self.d_model, **factory_kwargs)
        self.extra_norm = norm_registry["rmsnorm"](self.d_v, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.init = init
        self.conv_init = conv_init

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight)
        if self.chunk_size != 1:
            torch.nn.init.uniform_(self.gate_bias, 1, self.chunk_size - 1)
            self.gate_bias.data = torch.log(self.gate_bias.data)

    def conv_bias_act_split(self, x):
        if self.conv:
            x = causal_conv1d_fn(x.transpose(-1, -2), self.conv_weight, activation="silu").transpose(-1, -2)
        return x

    def apply_rope(self, q, k, num_chunk, **kwargs):
        cos, sin = kwargs.get("rotary_pos_emb", None)
        if self.rope:
            cos, sin = cos[:, :, :self.chunk_size].unsqueeze(2), sin[:, :, :self.chunk_size].unsqueeze(2)
        else:
            cos, sin = rearrange(cos, "b a (c l) p -> b a c l p", c=num_chunk), rearrange(sin, "b a (c l) p -> b a c l p", c=num_chunk)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_input(self, hidden_states, num_chunk, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # hidden_states: (b a c l p)
        zxgkq = self.in_proj(hidden_states)
        z, x, g, k, q = torch.split(zxgkq, [self.d_v if self.out_gating else 0, self.d_v, self.d_v, self.d_head_v if self.out_gating else self.d_v, self.d_head_v], dim=-1)
        q = q.unsqueeze(1)
        k = rearrange(k, "b c l (a p) -> b a c l p", a=self.num_head_k)
        q, k = self.apply_rope(q, k, num_chunk, **kwargs)
        return torch.sigmoid(z), self.conv_bias_act_split(x), torch.sigmoid(g + self.gate_bias), q, k

    def prepare_output(self, out, z=None): # (out: b l p) 
        out = z * out if self.out_gating else out
        return self.out_proj(out)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        seq_len = hidden_states.shape[-2]
        assert seq_len % self.chunk_size == 0
        num_chunk = seq_len // self.chunk_size
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        hidden_states = rearrange(hidden_states, 'b (c l) p -> b c l p', c=num_chunk)
        z, x, g, q, k = self.prepare_input(hidden_states, num_chunk, **kwargs)
        q = q * self.d_head_v ** -0.5
        z = rearrange(z, "b c l p -> b (c l) p")
        k = rearrange(k, "b a c l p -> (b c) l (a p)").repeat(1, 1, self.num_head // self.num_head_k)
        g = rearrange(g, "b c l p -> (b c) l p").repeat(1, 1, 2)
        x = rearrange(x, "b c l p -> (b c) l p")
        intra_xk = pscan(g.unsqueeze(-1), ((1.0 - g) * torch.cat([x, k], dim=-1)).unsqueeze(-1)).squeeze(-1)
        intra_xk = rearrange(intra_xk, "(b c) l (a p) -> b a c l p", c=num_chunk, a=2*self.num_head)
        intra_x, intra_k = intra_xk[:, :self.num_head], intra_xk[:, self.num_head:]

        intra_qk = torch.einsum("baclh,baclh->bacl", q, intra_k)
        mask = torch.tril(torch.ones(num_chunk, num_chunk, dtype=torch.bool, device="cuda"), diagonal=-1)
        inter_qk = torch.einsum("baclh,bazh->baclz", q, intra_k[..., -1, :]).transpose(-2, -3).masked_fill(~mask, -torch.inf).transpose(-2, -3)
        attn_score = F.softmax(torch.cat([inter_qk, intra_qk.unsqueeze(-1)], dim=-1), dim=-1, dtype=torch.float32).to(k.dtype) # (b a c l z+1)
        inter_out = torch.einsum("baclz, bazp -> baclp", attn_score[..., :-1], intra_x[..., -1, :])
        out = inter_out + attn_score[..., -1:] * intra_x # b a c l p
        out = rearrange(out, "b a c l p -> b (c l) (a p)")
        final_out = self.prepare_output(out, z) + block_shortcut
        return final_out, None

    def nflops(self, bs, seq_len):
        pass

    @property
    def nparams(self,):
        return sum([w.numel() for w in self.parameters()])

    @staticmethod
    def get_ckpt_name(model_config):
        return (
            model_config._name_
            + "c" + f"{model_config.chunk_size}"
            + "rope" + f"{model_config.rope}"
            + "gate" + f"{model_config.out_gating}" 
        )