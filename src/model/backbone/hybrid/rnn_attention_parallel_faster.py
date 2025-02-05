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
# matrix multiplication for expansion but the parameters are shared across heads, aggregate x and K


# parallel scan for speed
@layer_registry.register("rnn_attention_parallel_faster")
class RNNAttentionParallelFaster(Base):

    def __init__(
        self,
        d_model,
        expand_qk=1.0, # made for the cross-chunk
        expand_v=1.0,
        num_head=8,
        num_head_qk=8,
        d_head_bc=1,
        bias=False,
        out_gating=False,
        extra_norm=False,
        act_fn="silu", # silu, identity
        init=None,
        chunk_size=32,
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
        self.out_gating = out_gating

        # q, k, kg, x, xg, z
        in_proj = 3 * self.d_qk + 2 * self.d_v + (self.d_v if self.out_gating else 0)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)

        self.expandx_para = nn.Parameter(torch.empty(self.d_head_v, self.d_head_v * self.d_head_bc, **factory_kwargs))
        self.expandxg_para = nn.Parameter(torch.empty(self.d_head_v, self.d_head_v * self.d_head_bc, **factory_kwargs))
        self.reducex_para = nn.Parameter(torch.empty(self.d_head_v * self.d_head_bc, self.d_head_v, **factory_kwargs))
        self.gate_bias = nn.Parameter(torch.zeros(self.d_v, **factory_kwargs))
        self.act_fn = activation_registry.get(act_fn, act_fn)

        self.input_norm = norm_registry["rmsnorm"](self.d_model, **factory_kwargs)
        # group norm per head
        self.extra_norm = norm_registry["rmsnorm"](self.d_v, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.init = init

        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.chunk_size != 1:
            torch.nn.init.uniform_(self.gate_bias.data, 1, self.chunk_size - 1)
            self.gate_bias.data = torch.log(self.gate_bias.data)
        self.expandx_para.data = torch.eye(self.d_head_v, self.d_head_v * self.d_head_bc)
        self.expandxg_para.data = torch.eye(self.d_head_v, self.d_head_v * self.d_head_bc)
        self.reducex_para.data = torch.eye(self.d_head_v * self.d_head_bc, self.d_head_v)

    def apply_rope(self, q, k, **kwargs):
        cos, sin = kwargs.get("rotary_pos_emb", None)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin) # (b a l h)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_input(self, hidden_states, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, kg, x, xg, z = torch.split(self.in_proj(hidden_states),
                                         [self.d_qk, self.d_qk, self.d_qk, self.d_v, self.d_v, self.d_v if self.out_gating else 0], dim=-1)
        q, k, x = self.act_fn(q), self.act_fn(k), self.act_fn(x)
        kg, xg, z = torch.sigmoid(kg), torch.sigmoid(xg + self.gate_bias), torch.sigmoid(z)
        q, k, kg, x, xg = [rearrange(m, "b l (a p) -> b a l p", a=self.num_head) for m in (q, k, kg, x, xg)]
        x = torch.einsum("balp,pe -> bale", x, self.expandx_para)
        xg = torch.einsum("balp,pe -> bale", xg, self.expandxg_para)
        q, k = self.apply_rope(q, k, **kwargs)
        return q, k, x, kg, xg, z 

    def prepare_output(self, out, z=None): # (out: b l p) 
        out = self.extra_norm(out) if self.extra_norm is not None else out
        out = z * out if self.out_gating else out
        return self.out_proj(out)

    def pscan_pre(self, x, y):
        return pscan(x.unsqueeze(-1), y.unsqueeze(-1)).squeeze(-1)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        seq_len = hidden_states.shape[-2]
        assert seq_len % self.chunk_size == 0
        num_chunk = seq_len // self.chunk_size
        hidden_states = self.input_norm(hidden_states)
        q, k, x, kg, xg, z = self.prepare_input(hidden_states, **kwargs)
        q = rearrange(q * self.d_head_qk ** -0.5, "b a (c l) p -> b a c l p", c=num_chunk)
        k, kg, x, xg = [rearrange(m, "b a (c l) p -> (b c) l (a p)", c=num_chunk) for m in (k, kg, x, xg)]
        intra_bx = rearrange(self.pscan_pre(xg, (1.0 - xg) * x), "(b c) l (a e) -> b a c l e", c=num_chunk, a=self.num_head)
        intra_cbx = torch.einsum("bacle,ep -> baclp", intra_bx, self.reducex_para)
        intra_cbk = rearrange(self.pscan_pre(kg, (1.0 - kg) * k), "(b c) l (a p) -> b a c l p", c=num_chunk, a=self.num_head)

        intra_qk = torch.einsum("baclp,baclp->bacl", q, intra_cbk)
        mask = torch.tril(torch.ones(num_chunk, num_chunk, dtype=torch.bool, device="cuda"), diagonal=-1)
        inter_qk = torch.einsum("baclp,bazh->baclz", q, intra_cbk[..., -1, :]).transpose(-2, -3).masked_fill(~mask, -torch.inf).transpose(-2, -3)
        attn_score = F.softmax(torch.cat([inter_qk, intra_qk.unsqueeze(-1)], dim=-1), dim=-1, dtype=torch.float32).to(k.dtype)  # (b a c l z+1)
        inter_out = torch.einsum("baclz, bazp -> baclp", attn_score[..., :-1], intra_cbx[..., -1, :])
        out = inter_out + attn_score[..., -1:] * intra_cbx # b a c l p
        out = rearrange(out, "b a c l p -> b (c l) (a p)")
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
            + "a"
            + f"{model_config.num_head}"
            + "outgating"
            + f"{model_config.out_gating}"
        )