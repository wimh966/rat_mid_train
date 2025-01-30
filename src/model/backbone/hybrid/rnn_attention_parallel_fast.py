from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ..util import apply_rotary_pos_emb, Expand, Reduce
from ...op import pscan

# parallel scan for speed
@layer_registry.register("rnn_attention_parallel_fast")
class RNNAttentionParallelFast(Base):

    def __init__(
        self,
        d_model,
        expand_qk=1.0, # made for the cross-chunk
        expand_v=1.0,
        num_head=8,
        num_head_qk=8,
        d_head_bc=1,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        extra_norm=False,
        act_fn="silu", # silu, identity
        rope=False,
        init=None,
        conv_init=None,
        gate_bias=False,
        fgate_fn="sigmoid", # exp, sigmoid, igate: exp, fgate: sigmoid
        igate_fn="sigmoid", # exp, sigmoid, bind
        ogate_fn="sigmoid", # silu, sigmoid
        extra_shortcut=False, # extra shortcut as in SSM
        chunk_size=32,
        expand_shared_g=False,
        expand_shared_bc=False,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": kwargs.get("device", "cuda"),
                          "dtype": kwargs.get("dtype", torch.float32)}
        self.chunk_size = chunk_size
        self.d_model = d_model
        self.d_v = int(d_model * expand_v)
        self.d_qk = int(d_model * expand_qk)
        self.num_head = num_head
        self.num_head_qk = num_head_qk
        assert self.d_model % self.num_head == 0
        assert self.d_qk % self.num_head_qk == 0
        assert self.num_head_qk == self.num_head

        self.d_head_qk = self.d_qk // self.num_head_qk
        self.d_head_v = self.d_v // self.num_head
        self.d_head_bc = d_head_bc

        self.d_conv = d_conv
        self.conv = conv
        self.rope = rope
        self.out_gating = out_gating

        # in_proj first, this is for outer-product
        xbc_proj = self.d_v + 2 * self.d_qk
        in_proj = xbc_proj + (self.d_v if self.out_gating else 0)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_bias = torch.nn.Parameter(torch.empty(xbc_proj, **factory_kwargs))
            self.conv_weight = torch.nn.Parameter(torch.empty(xbc_proj, self.d_conv, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        # gate proj
        self.gate_proj = nn.Linear(self.d_model, 2 * self.d_v + 2 * self.d_qk, bias=False, **factory_kwargs)

        self.extra_shortcut = extra_shortcut
        self.act_fn = activation_registry.get(act_fn, act_fn)
        self.fgate_fn = activation_registry.get(fgate_fn, fgate_fn)
        self.igate_fn = activation_registry.get(igate_fn, igate_fn)
        self.ogate_fn = activation_registry.get(ogate_fn, ogate_fn)

        self.input_norm = norm_registry["rmsnorm"](self.d_model, eps=1.0e-6, **factory_kwargs)
        # group norm per head
        self.extra_norm = norm_registry["rmsnorm"](self.d_v, eps=1.0e-6, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.init = init
        self.conv_init = conv_init

        self.C_module = Reduce(self.d_v, self.d_head_bc, shared=expand_shared_bc)
        self.B_module = Expand(self.d_v, self.d_head_bc, shared=expand_shared_bc)
        self.fgate_module = Expand(self.d_v, self.d_head_bc, bias=True, shared=expand_shared_g)
        self.igate_module = Expand(self.d_v, self.d_head_bc, bias=True, shared=expand_shared_g)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)
        # if getattr(self.gate_proj, "bias", None) is not None and self.chunk_size != 1:
            # torch.nn.init.uniform_(self.gate_proj.bias.data[:self.d_v + self.d_qk], 1, self.chunk_size - 1)
            # self.gate_proj.bias.data[:self.d_v + self.d_qk] = torch.log(self.gate_proj.bias.data[:self.d_v + self.d_qk])
            # self.gate_proj.bias.data[self.d_v + self.d_qk:] = -self.gate_proj.bias.data[:self.d_v + self.d_qk]

        if self.chunk_size != 1:
            torch.nn.init.uniform_(self.fgate_module.beta.data, 1, self.chunk_size - 1)
            self.fgate_module.beta.data = torch.log(self.fgate_module.beta.data)
            self.igate_module.beta.data = -self.fgate_module.beta.data

    def conv_bias_act_split(self, xQK):
        if self.conv:
            xQK = causal_conv1d_fn(xQK.transpose(-1, -2), self.conv_weight, self.conv_bias).transpose(-1, -2)
            xQK = self.act_fn(xQK)
        x, Q, K = torch.split(xQK, [self.d_v, self.d_qk, self.d_qk], dim=-1)
        return x, Q, K

    def apply_rope(self, q, k, **kwargs):
        cos, sin = kwargs.get("rotary_pos_emb", None)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin) # (b a l h)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_pscan_gate(self, hidden_states) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gates = self.gate_proj(hidden_states)
        f_gate, i_gate = gates[..., :self.d_v + self.d_qk], gates[..., self.d_v + self.d_qk:]
        f_gate_bx, i_gate_bx = self.fgate_module(f_gate[..., :self.d_v]), self.igate_module(i_gate[..., :self.d_v])
        f_gate_k, i_gate_k = f_gate[..., self.d_v:], i_gate[..., self.d_v:]
        return self.fgate_fn(f_gate_bx), self.igate_fn(i_gate_bx), self.fgate_fn(f_gate_k), self.igate_fn(i_gate_k)

    def prepare_input(self, hidden_states, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zxQK = self.in_proj(hidden_states)
        z, xQK = torch.split(zxQK, [self.d_v if self.out_gating else 0, self.d_v + 2 * self.d_qk], dim=-1)
        x, Q, K = self.conv_bias_act_split(xQK)
        Q = rearrange(Q, "b l (a h) -> b a l h", a=self.num_head_qk)
        K = rearrange(K, "b l (a h) -> b a l h", a=self.num_head_qk)
        Q, K = self.apply_rope(Q, K, **kwargs)
        return z, x, Q, K

    def prepare_output(self, out, z=None): # (out: b l p) 
        # out = self.extra_norm(out) if self.extra_norm is not None else out
        out = self.ogate_fn(z) * out if self.out_gating else out
        return self.out_proj(out)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        seq_len = hidden_states.shape[-1]
        assert seq_len % self.chunk_size == 0
        num_chunk = seq_len // self.chunk_size
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        z, x, Q, K = self.prepare_input(hidden_states, **kwargs)
        shortcut = x
        Q = Q * self.d_head_qk ** -0.5
        Q = rearrange(Q, "b a (c l) h -> b a c l h", c=num_chunk)
        K = rearrange(K, "b a (c l) h -> (b c) l (a h)", c=num_chunk)

        f_gate_bx, i_gate_bx, f_gate_k, i_gate_k = self.prepare_pscan_gate(hidden_states) # (b l p)
        f_gate_bx, i_gate_bx, f_gate_k, i_gate_k = [rearrange(m, "b (c l) ... -> (b c) l ...", c=num_chunk)
                                                    for m in (f_gate_bx, i_gate_bx, f_gate_k, i_gate_k)]
        bx = i_gate_bx * rearrange(self.B_module(x), "b (c l) p h -> (b c) l p h", c=num_chunk) # (b c l p h)
        intra_bx = pscan(f_gate_bx, bx)
        intra_cbx = self.C_module(intra_bx)
        intra_cbx = self.extra_norm(intra_cbx)
        intra_cbx = rearrange(intra_cbx, "(b c) l (a p) -> b a c l p", c=num_chunk, a=self.num_head)

        intra_k = pscan(f_gate_k.unsqueeze(-1), (i_gate_k * K).unsqueeze(-1))
        intra_k = rearrange(intra_k.squeeze(-1), "(b c) l (a h) -> b a c l h", c=num_chunk, a=self.num_head_qk)
        intra_qk = torch.einsum("baclh,baclh->bacl", Q, intra_k)
        mask = torch.tril(torch.ones(num_chunk, num_chunk, dtype=torch.bool, device="cuda"), diagonal=-1)
        inter_qk = torch.einsum("baclh,bazh->baclz", Q, intra_k[..., -1, :]).transpose(-2, -3).masked_fill(~mask, -torch.inf).transpose(-2, -3)
        attn_score = F.softmax(torch.cat([inter_qk, intra_qk.unsqueeze(-1)], dim=-1), dim=-1, dtype=torch.float32).to(K.dtype)  # (b a c l z+1)
        inter_out = torch.einsum("baclz, bazp -> baclp", attn_score[..., :-1], intra_cbx[..., -1, :])
        out = inter_out + attn_score[..., -1:] * intra_cbx # b a c l p
        out = rearrange(out, "b a c l p -> b (c l) (a p)")
        out = out + shortcut if self.extra_shortcut else out
        final_out = self.prepare_output(out, z) + block_shortcut
        return final_out, None

    def nflops(self, bs, seq_len):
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
            + "conv"
            + f"{model_config.conv}"
            + "outgating"
            + f"{model_config.out_gating}"
        )