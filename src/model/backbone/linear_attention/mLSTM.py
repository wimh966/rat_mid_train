from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ..util import apply_rotary_pos_emb, segsum
# TODO:  only support parallel attention mode


# exp gating & numeric stablization, special bias for gating, norm out, forget and input gate
@layer_registry.register("mlstm")
class mLSTM(Base):

    def __init__(
        self,
        d_model,
        expand=2, # expand_v
        num_head=8,
        shared_qk=False,
        gate_bias=False,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        act_fn="silu", # silu, identity
        fgate_fn="sigmoid", # exp, sigmoid, igate: exp, fgate: sigmoid
        igate_fn="exp", # exp, sigmoid, bind
        outgate_fn="sigmoid", # silu, sigmoid
        ifgate_cap=None,
        shift_tokens=False,
        extra_shortcut=False, # extra shortcut as in SSM
        extra_norm=True, # extra norm False
        rope=False, # whether to use rope for B and C, seems that this is useless for the learnable B and C
        init=None,
        conv_init=None,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        self.d_model = d_model
        self.d_v = d_model * expand
        self.num_head = num_head
        assert self.d_model % self.num_head == 0
        self.d_head_qk = self.d_model // self.num_head
        self.d_head_v = self.d_v // self.num_head
        self.d_qk = self.d_model if not shared_qk else self.d_head_qk
        self.d_conv = d_conv
        self.conv = conv
        self.out_gating = out_gating
        self.extra_shortcut = extra_shortcut
        self.rope = rope

        self.init = init
        self.conv_init = conv_init

        # in_proj first
        xbc_proj = self.d_v + 2 * self.d_qk
        in_proj = xbc_proj + (self.d_v if self.out_gating else 0)
        self.prepare_gating(gate_bias, **factory_kwargs)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_bias = torch.nn.Parameter(torch.empty(xbc_proj, **factory_kwargs))
            self.conv_weight = torch.nn.Parameter(torch.empty(xbc_proj, self.d_conv, **factory_kwargs))

        self.act_fn = activation_registry.get(act_fn, act_fn)
        self.fgate_fn = activation_registry.get(fgate_fn, fgate_fn)
        self.igate_fn = activation_registry.get(igate_fn, igate_fn)
        self.outgate_fn = activation_registry.get(outgate_fn, outgate_fn)
        self.ifgate_cap = ifgate_cap
        self.shift_tokens = shift_tokens
        # outputs and norm
        self.input_norm = norm_registry["rmsnorm"](self.d_model, **factory_kwargs)
        self.extra_norm = norm_registry["mh_rmsnorm"](self.num_head, self.d_v, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)

    def prepare_gating(self, gate_bias=False, **factory_kwargs):
        self.gate_proj = nn.Linear(self.d_model, 2 * self.num_head, bias=gate_bias, **factory_kwargs)

    def apply_rope(self, q, k, **kwargs):
        cos, sin= kwargs.get("rotary_pos_emb", None)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin) # (b a l h)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def conv_bias_act_split(self, xBC):
        if self.conv:
            xBC = causal_conv1d_fn(xBC.transpose(-1, -2), self.conv_weight, self.conv_bias).transpose(-1, -2)
        xBC = self.act_fn(xBC)
        x, B, C = torch.split(xBC, [self.d_v, self.d_qk, self.d_qk], dim=-1)
        return x, B, C

    def forward_gate(self, gates):
        gates = self.soft_cap(gates, cap_value=self.ifgate_cap)
        f_gate, i_gate = map(lambda m: rearrange(m, "b l a -> b a l"), (gates[..., :self.num_head], gates[..., self.num_head:]))
        def apply_gate_fn(x, gate_fn):
            if gate_fn == torch.sigmoid:
                return F.logsigmoid(x)
            elif gate_fn == torch.exp:
                return x
            else:
                return torch.log(gate_fn(x) + 1.0e-10)
        if self.igate_fn == "bind":
            assert self.fgate_fn == torch.sigmoid, "bind requires the gate to be sigmoid"
            f_gate = self.fgate_fn(f_gate)
            i_gate = 1.0 - f_gate
            return torch.log(f_gate + 1.0e-10), torch.log(i_gate + 1.0e-10)
        else:
            return apply_gate_fn(f_gate, self.fgate_fn), apply_gate_fn(i_gate, self.igate_fn)

    def soft_cap(self, x: torch.Tensor, cap_value: float | None) -> torch.Tensor:
        if cap_value is None:
            return x
        return cap_value * torch.tanh(x / cap_value)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        if self.shift_tokens:
            hidden_shift, hidden_pass = hidden_states.chunk(2, dim=-1)
            hidden_shift = F.pad(hidden_shift, (0, 0, 1, -1), value=0.)
            hidden_states = torch.cat((hidden_shift, hidden_pass), dim=-1)
        zxBC = self.in_proj(hidden_states)
        gates = self.gate_proj(hidden_states)
        f_gate, i_gate = self.forward_gate(gates) # (b a l)
        z, xBC = torch.split(zxBC, [self.d_v if self.out_gating else 0, self.d_v + 2 * self.d_qk], dim=-1)
        x, B, C = self.conv_bias_act_split(xBC)
        x, B, C = [rearrange(m, "b l (a h) -> b a l h", a=head)
                      for m, head in zip((x, B, C), (self.num_head, self.d_qk // self.d_head_qk, self.d_qk // self.d_head_qk))]  # head format
        shortcut = x
        if self.rope:
            C, B = self.apply_rope(C, B, **kwargs)
        B = B * self.d_head_qk ** -0.5
        log_score_segsum_intra = segsum(f_gate, i_gate)
        max_log_score_perrow = torch.max(log_score_segsum_intra, dim=-1, keepdim=True).values
        score_segsum_intra = torch.exp(log_score_segsum_intra - max_log_score_perrow)
        attn_map = torch.einsum("balh,bath,balt->balt", C, B, score_segsum_intra) # (b, a, l, t)
        cum_out = torch.max(attn_map.sum(dim=-1, keepdim=True).abs(), torch.exp(-max_log_score_perrow))
        attn_map = attn_map / (cum_out + 1e-10)
        out = torch.einsum("balt, batp -> balp", attn_map, x)
        out = out + shortcut if self.extra_shortcut else out
        out = self.extra_norm(out) if self.extra_norm is not None else rearrange(out, "b a l p -> b l (a p)")
        out = self.outgate_fn(z) * out if self.out_gating else out
        final_out = self.out_proj(out) + block_shortcut
        return final_out, None

    def step(self, hidden_states, state=None, **kwargs):
        pass

    def nflops(self, bs, seq_len): #TODO: check here, in fact. I'm not very sure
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
            + "e"
            + f"{model_config.expand}"
            + "conv"
            + f"{model_config.conv}"
        )