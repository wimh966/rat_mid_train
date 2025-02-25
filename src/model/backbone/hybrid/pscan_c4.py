from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from einops import rearrange
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ..util import apply_rotary_pos_emb, Expand
from ...op import pscan
# no k gating, just k last. no out gating. q,k=0.5, shared gating or no?
# 56. (very bad results. may because of the lack of rope? 
# no gating and just k last here) Or might be caused by the bad conv?
# change k to the full, change q to minimal. remove gating. doesn't work
# I guess it's because of the kgating
# now: xg expand_module, shared together with kg, and then q shared across heads
# it seems that expand (let's say shared k and v will largely affect the performance.)
# Anyway, don't share anything about K and V!


@layer_registry.register("hybrid_pscan_c4")
class HybridPscanC4(Base):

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
        assert out_gating is True
        assert extra_norm is False

        self.d_head_v = self.d_v // self.num_head
        self.d_conv = d_conv
        self.conv = conv
        self.out_gating = out_gating
        self.chunk_size = chunk_size

        zxgq_proj = 3 * self.d_v + self.d_head_v # z, x, one gating
        self.in_proj = nn.Linear(d_model, zxgq_proj, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_weight = nn.Parameter(torch.empty(self.d_v, self.d_conv, **factory_kwargs))
        self.gate_bias = nn.Parameter(torch.empty(2 * self.d_v, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        self.input_norm = norm_registry["rmsnorm"](self.d_model, **factory_kwargs)
        self.extra_norm = norm_registry["rmsnorm"](self.d_v, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.expand_xg = Expand(2 * self.d_v, 2, bias=bias, shared=False)
        self.init = init
        self.conv_init = conv_init
        self.rope = rope

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, None)
        if self.chunk_size != 1:
            torch.nn.init.uniform_(self.gate_bias, 1, self.chunk_size - 1)
            self.gate_bias.data = torch.log(self.gate_bias.data)

    def conv_bias_act_split(self, x):
        if self.conv:
            x = causal_conv1d_fn(x.transpose(-1, -2), self.conv_weight).transpose(-1, -2)
            return self.act_fn(x)
        return x

    def prepare_input(self, hidden_states, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zxgq = self.in_proj(hidden_states)
        z, xg, q = torch.split(zxgq, [self.d_v, 2 * self.d_v, self.d_head_v], dim=-1)
        xg = self.expand_xg(xg)
        x, g_x, k, g_k = xg[..., :self.d_v, 0], xg[..., self.d_v:, 0], xg[..., :self.d_v, 1], xg[..., self.d_v:, 1] 
        x = self.conv_bias_act_split(x)
        q = q.unsqueeze(1)
        k = rearrange(k, "b l (a p) -> b a l p", a=self.num_head)
        if self.rope:
            q, k = self.apply_rope(q, k, **kwargs)
        return torch.sigmoid(z), x, torch.sigmoid(torch.cat([g_x, g_k], dim=-1) + self.gate_bias), q, k

    def prepare_output(self, out, z=None): # (out: b l p) 
        out = z * out if self.out_gating else out
        return self.out_proj(out)

    def apply_rope(self, q, k, **kwargs):
        cos, sin = kwargs.get("rotary_pos_emb", None)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin) # (b a l h)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        shortcut = hidden_states
        num_chunk = hidden_states.shape[-2] // self.chunk_size
        hidden_states = self.input_norm(hidden_states)
        z, x, g, q, k = self.prepare_input(hidden_states, **kwargs)
        g, x = [rearrange(m, "b (c l) ... -> (b c) l ...", c=num_chunk) for m in (g, x)]
        q = rearrange(q * (self.d_head_v ** -0.5), "b a (c l) p -> b a c l p", c=num_chunk)
        k = rearrange(k, "b a (c l) p -> (b c) l (a p)", c=num_chunk)
        intra_xk = pscan(g.unsqueeze(-1), ((1.0 - g) * torch.cat([x, k], dim=-1)).unsqueeze(-1)).squeeze(-1)
        intra_xk = rearrange(intra_xk, "(b c) l (a p) -> b a c l p", c=num_chunk, a=2 * self.num_head)
        intra_x = intra_xk[:, :self.num_head]
        intra_k = intra_xk[:, self.num_head:]

        intra_qk = torch.einsum("baclh,baclh->bacl", q, intra_k)
        mask = torch.tril(torch.ones(num_chunk, num_chunk, dtype=torch.bool, device="cuda"), diagonal=-1)
        inter_qk = torch.einsum("baclh,bazh->baclz", q, intra_k[..., -1, :]).transpose(-2, -3).masked_fill(~mask, -torch.inf).transpose(-2, -3)
        attn_score = F.softmax(torch.cat([inter_qk, intra_qk.unsqueeze(-1)], dim=-1), dim=-1, dtype=torch.float32).to(k.dtype) # (b a c l z+1)
        inter_out = torch.einsum("baclz, bazp -> baclp", attn_score[..., :-1], intra_x[..., -1, :])
        out = inter_out + attn_score[..., -1:] * intra_x # b a c l p
        out = rearrange(out, "b a c l p -> b (c l) (a p)")
        final_out = self.prepare_output(out, z) + shortcut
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
            + "d"
            + f"{model_config.d_model}"
            + "conv"
            + f"{model_config.conv}"
            + "outgating"
            + f"{model_config.out_gating}"
        )