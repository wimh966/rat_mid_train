from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ..util import apply_rotary_pos_emb, segsum
# Design based on attention, x, k, shared q, shared g, small b and c, out gating, out_proj
# Using both the extra_norm + shortcut can be better. whether to use conv and act_fn


@layer_registry.register("hybrid_linear_c1")
class HybridLinearC1(Base):

    def __init__(
        self,
        d_model,
        expand_v=1.0,
        num_head=8,
        d_head_bc=1,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        extra_norm=False,
        init=None,
        ln="rmsnorm",
        conv_init=None,
        chunk_size=64,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": kwargs.get("device", "cuda"),
                          "dtype": kwargs.get("dtype", torch.float32)}
        self.chunk_size = chunk_size
        self.d_model = d_model
        self.d_v = int(d_model * expand_v)
        self.num_head = num_head
        assert out_gating is True
        assert bias is False

        self.d_head_v = self.d_v // self.num_head
        self.d_head_bc = d_head_bc
        self.out_gating = out_gating
        # q, k, x, z
        xbc_proj = 2 * self.d_head_bc + self.d_v
        in_proj = xbc_proj + 2 * self.d_v + self.d_head_v
        self.in_proj = nn.Linear(self.d_model, in_proj, bias=bias, **factory_kwargs)
        self.gate_proj = nn.Linear(self.d_model, 2 * self.num_head, bias=True, **factory_kwargs)

        self.conv_init = conv_init
        self.conv = conv
        if conv:
            self.conv_weight = torch.nn.Parameter(torch.empty(xbc_proj, d_conv, **factory_kwargs))

        self.input_norm = norm_registry[ln](self.d_model, **factory_kwargs)
        self.extra_norm = norm_registry["mh_rmsnorm"](self.num_head, self.d_v, keep_shape=True, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.init = init

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight)
        if self.chunk_size != 1:
            torch.nn.init.uniform_(self.gate_proj.bias.data[:self.num_head], 1, self.chunk_size - 1)
            self.gate_proj.bias.data[: self.num_head] = torch.log(self.gate_proj.bias.data[: self.num_head])
            self.gate_proj.bias.data[self.num_head:] = -self.gate_proj.bias.data[: self.num_head]

    def apply_rope(self, q, k, **kwargs):
        cos, sin = kwargs.get("rotary_pos_emb", None)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin) # (b a l h)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def conv_bias_act_split(self, xbc):
        if self.conv:
            xbc = causal_conv1d_fn(xbc.transpose(-1, -2), self.conv_weight, activation="silu").transpose(-1, -2)
        return xbc[..., :self.d_v], xbc[..., self.d_v: self.d_v + self.d_head_bc], xbc[..., -self.d_head_bc:]

    def prepare_input(self, hidden_states, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zxbcqk = self.in_proj(hidden_states)
        z, xbc, q, k = torch.split(zxbcqk, [self.d_v, 2 * self.d_head_bc + self.d_v, self.d_head_v, self.d_v], dim=-1)
        x, b, c = self.conv_bias_act_split(xbc)
        q = q.unsqueeze(1)
        k = rearrange(k, "b l (a p) -> b a l p", a=self.num_head)
        q, k = self.apply_rope(q, k, **kwargs)
        return z, x, b, c, q, k

    def prepare_output(self, out, z=None): # (out: b l p) 
        out = torch.sigmoid(z) * out if self.out_gating else out
        return self.out_proj(out)

    def prepare_gate(self, hidden_states):
        gates = self.gate_proj(hidden_states)
        f_gate, i_gate = map(lambda m: rearrange(m, "b l a -> b a l"), (gates[..., :self.num_head], gates[..., self.num_head:]))
        return F.logsigmoid(f_gate), F.logsigmoid(i_gate)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        seq_len = hidden_states.shape[-2]
        assert seq_len % self.chunk_size == 0
        num_chunk = seq_len // self.chunk_size
        hidden_states = self.input_norm(hidden_states)
        z, x, b, c, q, k = self.prepare_input(hidden_states, **kwargs)
        f_gate, i_gate = self.prepare_gate(hidden_states) # (b a l)
        q, k, f_gate, i_gate = [rearrange(m, "b a (c l) ... -> b a c l ...", c=num_chunk) for m in (q, k, f_gate, i_gate)]
        x, b, c = [rearrange(m, "b (c l) (a p) -> b a c l p", c=num_chunk, a=head) for m, head in zip((x, b, c), (self.num_head, 1, 1))]
        q = q * self.d_head_v ** -0.5
        shortcut = x
        log_score_segsum = segsum(f_gate, i_gate)
        score_segsum_intra = torch.exp(log_score_segsum) # a dimension (b a c l)
        intra_cb = torch.einsum("baclh,bacth,baclt -> baclt", c, b, score_segsum_intra) 
        # TLP
        intra_cbx = torch.einsum('baclt,bactp -> baclp', intra_cb, x)
        intra_cbx = self.extra_norm(intra_cbx + shortcut) if self.extra_norm is not None else intra_cbx
        # TLP
        intra_cbk = torch.einsum("baclt,bacth -> baclh", score_segsum_intra, k)
        intra_qk = torch.einsum("baclp,baclp->bacl", q, intra_cbk)
        mask = torch.tril(torch.ones(num_chunk, num_chunk, dtype=torch.bool, device="cuda"), diagonal=-1)
        inter_qk = torch.einsum("baclp,bazp->baclz", q, intra_cbk[..., -1, :]).transpose(-2, -3).masked_fill(~mask, -torch.inf).transpose(-2, -3)
        attn_score = F.softmax(torch.cat([inter_qk, intra_qk.unsqueeze(-1)], dim=-1), dim=-1, dtype=torch.float32).to(k.dtype)  # (b a c l z+1)
        inter_out = torch.einsum("baclz, bazp -> baclp", attn_score[..., :-1], intra_cbx[..., -1, :])
        out = inter_out + attn_score[..., -1:] * intra_cbx # b a c l p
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
            + "d"
            + f"{model_config.d_model}"
            + "a"
            + f"{model_config.num_head}"
            + "outgating"
            + f"{model_config.out_gating}"
        )