from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ..util import segsum, apply_rotary_pos_emb


# inner: very simple rnn with a scalar gating per-head, outer: attention
@layer_registry.register("hybrid_base")
class HybridBase(Base):

    def __init__(
        self,
        d_model,
        expand_qk=1.0, # made for the cross-chunk
        expand_v=1.0,
        num_head=8,
        num_head_qk=8,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        extra_norm=False,
        act_fn="silu", # silu, identity
        init=None,
        conv_init=None,
        chunk_size=32, # 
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
        self.d_head_qk = self.d_qk // self.num_head_qk
        self.d_head_v = self.d_v // self.num_head

        self.d_conv = d_conv
        self.conv = conv
        self.out_gating = out_gating

        # in_proj first, this is for outer-product
        xqk_proj = self.d_v + 2 * self.d_qk
        in_proj = xqk_proj + (self.d_v if self.out_gating else 0)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_bias = torch.nn.Parameter(torch.empty(xqk_proj, **factory_kwargs))
            self.conv_weight = torch.nn.Parameter(torch.empty(xqk_proj, self.d_conv, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        # gate proj
        self.gate_proj = nn.Linear(self.d_model, 4 * self.num_head, bias=True, **factory_kwargs)

        self.input_norm = norm_registry["rmsnorm"](self.d_model, eps=1.0e-6, **factory_kwargs)
        # group norm per head
        self.extra_norm = norm_registry["mh_rmsnorm"](self.num_head, self.d_v, eps=1.0e-6, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.init = init
        self.conv_init = conv_init
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)
        if getattr(self.gate_proj, "bias", None) is not None and self.chunk_size != 1:
            torch.nn.init.uniform_(self.gate_proj.bias.data[:2 * self.num_head], 1, self.chunk_size - 1)
            self.gate_proj.bias.data[:2 * self.num_head] = torch.log(self.gate_proj.bias.data[: 2 * self.num_head])
            self.gate_proj.bias.data[2 * self.num_head:] = -self.gate_proj.bias.data[: 2* self.num_head]

    def conv_bias_act_split(self, xqk):
        if self.conv:
            xqk = causal_conv1d_fn(xqk.transpose(-1, -2), self.conv_weight, self.conv_bias).transpose(-1, -2)
        xqk = self.act_fn(xqk)
        x, q, k = torch.split(xqk, [self.d_v, self.d_qk, self.d_qk], dim=-1)
        return x, q, k

    def apply_rope(self, q, k, **kwargs):
        cos, sin = kwargs.get("rotary_pos_emb", None)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin) # (b a l h)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_gate(self, hidden_states):
        gates = self.gate_proj(hidden_states)
        f_gate, i_gate = map(lambda m: rearrange(m, "b l a -> b a l"), (gates[..., :2 * self.num_head], gates[..., 2 * self.num_head:]))
        return F.logsigmoid(f_gate), F.logsigmoid(i_gate)

    def prepare_input(self, hidden_states, **kwargs):
        zxqk = self.in_proj(hidden_states)
        z, xqk = torch.split(zxqk, [self.d_v if self.out_gating else 0, self.d_v + 2 * self.d_qk], dim=-1)
        x, q, k = self.conv_bias_act_split(xqk)
        x, q, k = [rearrange(m, "b l (a h) -> b a l h", a=self.num_head) for m in (x, q, k)]
        q, k = self.apply_rope(q, k, **kwargs)
        return z, x, q, k

    def prepare_output(self, out, z=None): # (out: b a l p) 
        out = self.extra_norm(out) if self.extra_norm is not None else rearrange(out, "b a l p-> b l (a p)")
        out = F.silu(z) * out if self.out_gating else out
        return self.out_proj(out)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        seq_len = hidden_states.shape[-2]
        assert seq_len % self.chunk_size == 0
        num_chunk = seq_len // self.chunk_size
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        z, x, q, k = self.prepare_input(hidden_states, **kwargs)
        q = q * self.d_head_qk ** -0.5

        f_gate, i_gate = self.prepare_gate(hidden_states) # (b a l)
        x, q, k, f_gate, i_gate = [rearrange(m, "b a (c l) ... -> b a c l ...", c=num_chunk) for m in (x, q, k, f_gate, i_gate)]
        log_score_segsum = segsum(f_gate, i_gate)
        score_segsum_intra = torch.exp(log_score_segsum) # a dimension (b a c l t)
        intra_x = torch.einsum("baclt, bactp -> baclp", score_segsum_intra[:, :self.num_head], x)
        intra_k = torch.einsum("baclt, bacth -> baclh", score_segsum_intra[:, self.num_head:], k)

        mask = torch.tril(torch.ones(num_chunk, num_chunk, dtype=torch.bool, device="cuda"), diagonal=-1)
        inter_qk = torch.einsum("baclh,bazh->baclz", q, intra_k[..., -1, :]).transpose(-2, -3).masked_fill(~mask, -torch.inf).transpose(-2, -3) # (b a z l c)
        intra_qk = torch.einsum("baclh,baclh->bacl", q, intra_k)
        attn_score = F.softmax(torch.cat([inter_qk, intra_qk.unsqueeze(-1)], dim=-1), dim=-1, dtype=torch.float32).to(k.dtype) # (b a z l c+1)
        inter_out = torch.einsum("baclz,bazp->baclp", attn_score[..., :-1], intra_x[..., -1, :])
        out = inter_out + intra_x * attn_score[..., -1:]
        out = rearrange(out, "b a c l p -> b a (c l) p")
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
            + "conv"
            + f"{model_config.conv}"
            + "outgating"
            + f"{model_config.out_gating}"
        )