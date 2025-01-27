from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ..util import segsum, apply_rotary_pos_emb, MultiHeadExpandReduce


@layer_registry.register("rnn_attention_nolearn")
class RNNAttentionNoLearn(Base):

    def __init__(
        self,
        d_model,
        expand_qk=1.0, # made for the cross-chunk
        expand_v=1.0,
        expand_bc=1.0,
        num_head=8,
        num_head_qk=8,
        num_head_bc=8,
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
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": kwargs.get("device", "cuda"),
                          "dtype": kwargs.get("dtype", torch.float32)}
        self.chunk_size = chunk_size
        self.d_model = d_model
        self.d_v = int(d_model * expand_v)
        self.d_qk = int(d_model * expand_qk)
        self.d_bc = int(d_model * expand_bc)
        self.num_head = num_head
        self.num_head_qk = num_head_qk
        self.num_head_bc = num_head_bc
        assert self.d_model % self.num_head == 0
        assert self.d_qk % self.num_head_qk == 0
        assert self.d_bc % self.num_head_bc == 0
        assert self.num_head_bc == self.num_head_qk, "to make things easy"

        self.d_head_qk = self.d_qk // self.num_head_qk
        self.d_head_v = self.d_v // self.num_head
        self.d_head_bc = self.d_bc // self.num_head_bc

        self.d_conv = d_conv
        self.conv = conv
        self.rope = rope
        if self.rope:
            assert self.d_head_bc == self.d_head_qk
        self.out_gating = out_gating

        # in_proj first, this is for outer-product
        xbc_proj = self.d_v + 2 * self.d_qk + 2 * self.d_bc
        in_proj = xbc_proj + (self.d_v if self.out_gating else 0)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_bias = torch.nn.Parameter(torch.empty(xbc_proj, **factory_kwargs))
            self.conv_weight = torch.nn.Parameter(torch.empty(xbc_proj, self.d_conv, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        # gate proj
        self.gate_proj = nn.Linear(self.d_model, 4 * self.num_head, bias=gate_bias, **factory_kwargs)

        self.extra_shortcut = extra_shortcut
        self.act_fn = activation_registry.get(act_fn, act_fn)
        self.fgate_fn = activation_registry.get(fgate_fn, fgate_fn)
        self.igate_fn = activation_registry.get(igate_fn, igate_fn)
        self.ogate_fn = activation_registry.get(ogate_fn, ogate_fn)
        assert self.num_head_qk == self.num_head
        assert self.num_head % self.num_head_qk == 0
        assert self.num_head % self.num_head_bc == 0
        self.input_norm = norm_registry["rmsnorm"](self.d_model, eps=1.0e-6, **factory_kwargs)
        # group norm per head
        self.extra_norm = norm_registry["mh_rmsnorm"](self.num_head, self.d_v, eps=1.0e-6, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.init = init
        self.conv_init = conv_init
        self.C_para = MultiHeadExpandReduce(self.num_head, self.d_head_v, self.d_head_bc)
        self.B_para = MultiHeadExpandReduce(self.num_head, self.d_head_v, self.d_head_bc)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)
        if getattr(self.gate_proj, "bias", None) is not None and self.chunk_size != 1:
            torch.nn.init.uniform_(self.gate_proj.bias.data[:2 * self.num_head], 1, self.chunk_size - 1)
            self.gate_proj.bias.data[:2 * self.num_head] = torch.log(self.gate_proj.bias.data[:2 * self.num_head])
            self.gate_proj.bias.data[2 * self.num_head:] = -self.gate_proj.bias.data[: 2 * self.num_head]

    def conv_bias_act_split(self, xBCQK):
        if self.conv:
            xBCQK = causal_conv1d_fn(xBCQK.transpose(-1, -2), self.conv_weight, self.conv_bias).transpose(-1, -2)
        xBCQK = self.act_fn(xBCQK)
        x, B, C, Q, K = torch.split(xBCQK, [self.d_v, self.d_bc, self.d_bc, self.d_qk, self.d_qk], dim=-1)
        return x, B, C, Q, K

    def apply_rope(self, q, k, **kwargs):
        cos, sin = kwargs.get("rotary_pos_emb", None)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin) # (b a l h)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_gate(self, hidden_states):
        gates = self.gate_proj(hidden_states) # (b l a)
        f_gate, i_gate = map(lambda m: rearrange(m, "b l a -> b a l"), (gates[..., :2 * self.num_head], gates[..., 2 * self.num_head:]))
        def apply_gate_fn(x, gate_fn):
            if gate_fn == torch.sigmoid:
                return F.logsigmoid(x)
            elif gate_fn == torch.exp:
                return x
            else:
                return torch.log(gate_fn(x) + 1.0e-10)
        return apply_gate_fn(f_gate, self.fgate_fn), apply_gate_fn(i_gate, self.igate_fn)

    def prepare_input(self, hidden_states, **kwargs):
        zxBCQK = self.in_proj(hidden_states)
        z, xBCQK = torch.split(zxBCQK, [self.d_v if self.out_gating else 0, self.d_v + 2 * self.d_bc + 2 * self.d_qk], dim=-1)
        x, B, C, Q, K = self.conv_bias_act_split(xBCQK)
        x, B, C, Q, K = [rearrange(m, "b l (a h) -> b a l h", a=head)
                         for m, head in zip((x, B, C, Q, K), (self.num_head, self.num_head_bc, self.num_head_bc, self.num_head_qk, self.num_head_qk))]
        Q, K = self.apply_rope(Q, K, **kwargs)
        if self.rope:
            C, B = self.apply_rope(C, B, **kwargs)
        return z, x, B, C, Q, K

    def prepare_output(self, out, z=None): # (out: b a l p) 
        out = self.extra_norm(out) if self.extra_norm is not None else rearrange(out, "b a l p-> b l (a p)")
        out = self.ogate_fn(z) * out if self.out_gating else out
        return self.out_proj(out)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        seq_len = hidden_states.shape[-1]
        assert seq_len % self.chunk_size == 0
        num_chunk = seq_len // self.chunk_size
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        z, x, B, C, Q, K = self.prepare_input(hidden_states, **kwargs)
        shortcut = x
        Q = Q * self.d_head_qk ** -0.5

        f_gate, i_gate = self.prepare_gate(hidden_states) # (b a l)
        x, B, C, Q, K = [rearrange(m, "b a (c l) h -> b a c l h", c=num_chunk) for m in (x, B, C, Q, K)]
        f_gate, i_gate = [rearrange(m, "b a (c l) -> b a c l", c=num_chunk) for m in (f_gate, i_gate)]
        log_score_segsum = segsum(f_gate, i_gate)
        score_segsum_intra = torch.exp(log_score_segsum) # a dimension (b a c l)
        L_score = score_segsum_intra[:, :self.num_head]
        M_score = score_segsum_intra[:, self.num_head:]

        intra_cb = torch.einsum("ah,ah,baclt->baclt", self.C_para.gamma, self.B_para.gamma, L_score)
        intra_cbx = torch.einsum("baclt,bactp -> baclp", intra_cb, x)

        intra_qk = torch.einsum("baclh,bacth,baclt->bacl", Q, K, M_score)
        intra_bx_end = torch.einsum("ah,bacl,baclp -> bachp", self.B_para.gamma, L_score[..., -1, :], x) # (b a c h p)
        intra_k_end = torch.einsum("baclh,bacl->bach", K, M_score[..., -1, :])
        mask = torch.tril(torch.ones(num_chunk, num_chunk, dtype=torch.bool, device="cuda"), diagonal=-1)
        inter_qk = torch.einsum("baclh,bazh->baclz", Q, intra_k_end).transpose(-2, -3).masked_fill(~mask, -torch.inf).transpose(-2, -3)
        attn_score = F.softmax(torch.cat([inter_qk, intra_qk.unsqueeze(-1)], dim=-1), dim=-1, dtype=torch.float32).to(K.dtype) # (b a c l z+1)
        inter_cbx = torch.einsum("ah,baclz,bazhp -> baclp", self.C_para.gamma, attn_score[..., :-1], intra_bx_end)
        out = inter_cbx + attn_score[..., -1:] * intra_cbx
        out = rearrange(out, "b a c l p -> b a (c l) p")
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