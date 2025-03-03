# based linear attention, and we hide q, k, and g
# should try expanded k as well, and also different learning methods on this
# please back to the original gating!!!! no shared gating here! I mean it can be a bit weird that you use non-shared gating here. It can be!!1
from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ..util import segsum, apply_rotary_pos_emb


@layer_registry.register("hybrid_linear_c3")
class HybridLinearC3(Base):

    def __init__(
        self,
        d_model,
        num_head=8,
        num_head_qk=1,
        d_head=64,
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
        self.d_model = d_model
        self.num_head = num_head
        self.out_gating = out_gating
        self.d_head = d_head
        self.chunk_size = chunk_size
        self.num_head_qk = num_head_qk

        assert self.d_model % self.num_head == 0 and self.d_model // self.num_head == self.d_head
        assert out_gating is True
        assert bias is False
        assert self.d_model % 2 == 0
        assert self.num_head % self.num_head_qk == 0
        self.in_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=bias, **factory_kwargs)
        self.gate_proj = nn.Linear(self.d_model, 2 * self.num_head, bias=True, **factory_kwargs)
        self.qk_proj = nn.Linear(self.d_model, 2 * self.num_head_qk * self.d_head, bias=bias, **factory_kwargs)
        self.conv_init = conv_init
        self.conv = conv
        if conv:
            self.conv_weight = torch.nn.Parameter(torch.empty(2 * self.d_model, d_conv, **factory_kwargs))

        self.input_norm = norm_registry[ln](self.d_model, **factory_kwargs)
        self.extra_norm = norm_registry["mh_rmsnorm"](self.num_head, self.d_model, keep_shape=True, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=bias, **factory_kwargs)
        self.init = init

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight)
        if getattr(self.gate_proj, "bias", None) is not None and self.chunk_size != 1:
            torch.nn.init.uniform_(self.gate_proj.bias.data[:self.num_head], 1, self.chunk_size - 1)
            self.gate_proj.bias.data[:self.num_head] = torch.log(self.gate_proj.bias.data[:self.num_head])
            self.gate_proj.bias.data[self.num_head:] = -self.gate_proj.bias.data[:self.num_head]

    def conv_bias_act_split(self, xbc):
        if self.conv:
            xbc = causal_conv1d_fn(xbc.transpose(-1, -2), self.conv_weight, activation="silu").transpose(-1, -2)
        x, b, c = torch.split(xbc, [self.d_model, self.d_model // 2, self.d_model // 2], dim=-1)
        b = b + 1.0
        c = c + 1.0
        return x, b, c

    def apply_rope(self, q, k, **kwargs):
        cos, sin = kwargs.get("rotary_pos_emb", None)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin) # (b a l h)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_input(self, hidden_states, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xbcz = self.in_proj(hidden_states)
        z = xbcz[..., -self.d_model:]
        x, b, c = self.conv_bias_act_split(xbcz[..., : 2 * self.d_model])
        qk = self.qk_proj(hidden_states)
        x, b, c = [rearrange(m, "b l (a p) -> b a l p", a=self.num_head) for m in (x, b, c)]
        q = rearrange(qk[..., :self.num_head_qk * self.d_head], "b l (a p) -> b a l p", a=self.num_head_qk).repeat(1, self.num_head // self.num_head_qk, 1, 1)
        k = rearrange(qk[..., self.num_head_qk * self.d_head:], "b l (a p) -> b a l p", a=self.num_head_qk).repeat(1, self.num_head // self.num_head_qk, 1, 1)
        q, k = self.apply_rope(q, k, **kwargs)
        return x, b, c, z, q, k

    def prepare_output(self, out, z=None):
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
        x, b, c, z, q, k = self.prepare_input(hidden_states, **kwargs)
        f_gate, i_gate = self.prepare_gate(hidden_states)
        q, k, x, b, c, f_gate, i_gate = [rearrange(m, "b a (c l) ... -> b a c l ...", c=num_chunk) for m in (q, k, x, b, c, f_gate, i_gate)]

        shortcut = x
        log_score_segsum = segsum(f_gate, i_gate)
        score_segsum_intra = torch.exp(log_score_segsum) # a dimension (b a c l)
        intra_cb = torch.einsum("baclh,bacth,baclt -> baclt", c, b, score_segsum_intra) 
        intra_cbx = torch.einsum("baclt,bactp -> baclp", intra_cb, x)
        intra_cbx = self.extra_norm(intra_cbx + shortcut) if self.extra_norm is not None else intra_cbx
        intra_cbk = torch.einsum("baclt,bacth->baclh", score_segsum_intra, k)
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