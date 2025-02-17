from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from .linear_attention_base import LinearAttentionBase
from ....utils.registry import layer_registry, activation_registry, init_registry
from ....utils import config as util_config
from ..util import apply_rotary_pos_emb, segsum, OffsetScale
# TODO: support special gate bias


@layer_registry.register("mlstm")
class mLSTM(LinearAttentionBase):

    def __init__(
        self,
        d_model,
        expand_qk=1.0,
        expand_v=1.0,
        num_head=8,
        num_head_qk=8,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        extra_norm=False,
        act_fn="silu", # silu, identity
        rope=False,
        init=None,
        conv_init=None,
        shift_tokens=False,
        gate_bias=False,
        fgate_fn="sigmoid", # exp, sigmoid, igate: exp, fgate: sigmoid
        igate_fn="exp", # exp, sigmoid, bind
        ogate_fn="sigmoid", # silu, sigmoid
        ifgate_cap=None,
        extra_shortcut=False, # extra shortcut as in SSM
        use_offsetscale=False,
        **kwargs,
    ):
        super().__init__(d_model=d_model,
                         expand_qk=expand_qk,
                         expand_v=expand_v,
                         num_head=num_head,
                         num_head_qk=num_head_qk,
                         bias=bias,
                         conv=conv,
                         d_conv=d_conv,
                         out_gating=out_gating,
                         extra_norm=extra_norm,
                         act_fn=act_fn,
                         rope=rope,
                         init=init,
                         conv_init=conv_init,
                         shift_tokens=shift_tokens,
                         use_offsetscale=use_offsetscale,
                         **kwargs)
        device = kwargs.get("device", "cuda")
        dtype = kwargs.get("dtype", torch.float32)
        self.gate_proj = nn.Linear(self.d_model, 2 * self.num_head, bias=gate_bias, device=device, dtype=dtype)

        self.extra_shortcut = extra_shortcut
        self.act_fn = activation_registry.get(act_fn, act_fn)
        self.fgate_fn = activation_registry.get(fgate_fn, fgate_fn)
        self.igate_fn = activation_registry.get(igate_fn, igate_fn)
        self.ogate_fn = activation_registry.get(ogate_fn, ogate_fn)
        if self.fgate_fn == "sigmoid_double":
            assert self.igate_fn == "bind"
            self.gate_proj = nn.Linear(2 * self.d_model, self.num_head, bias=gate_bias, device=device, dtype=dtype)
        if self.igate_fn == "bind":
            assert self.fgate_fn in [torch.sigmoid, "sigmoid_double"], "bind requires the gate to be sigmoid"
        self.ifgate_cap = ifgate_cap
        if self.num_head_qk != self.num_head and self.use_offsetscale:
            self.offset_q = OffsetScale(self.d_qk, self.num_head // self.num_head_qk)
            self.offset_k = OffsetScale(self.d_qk, self.num_head // self.num_head_qk)

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)
        if getattr(self.gate_proj, "bias", None) is not None:
            torch.nn.init.zeros_(self.gate_proj.weight)
            self.gate_proj.bias.data[: self.num_head] = torch.linspace(3, 6, self.num_head)
            torch.nn.init.normal_(self.gate_proj.bias[self.num_head:], mean=0.0, std=0.1)

    def prepare_gate(self, hidden_states):
        if self.fgate_fn == "sigmoid_double":
            hidden_shift = F.pad(hidden_states, (0, 0, 1, -1), value=0.)
            gates = self.gate_proj(torch.cat([hidden_states, hidden_shift], dim=-1)).transpose(-1, -2)
            f_gate = torch.sigmoid(gates)
            i_gate = 1.0 - f_gate
            return torch.log(f_gate + 1.0e-10), torch.log(i_gate + 1.0e-10)

        gates = self.gate_proj(hidden_states)
        # gates = self.soft_cap(gates, cap_value=self.ifgate_cap)
        f_gate, i_gate = map(lambda m: rearrange(m, "b l a -> b a l"), (gates[..., :self.num_head], gates[..., self.num_head:]))
        def apply_gate_fn(x, gate_fn):
            if gate_fn == torch.sigmoid:
                return F.logsigmoid(x)
            elif gate_fn == torch.exp:
                return x
            else:
                return torch.log(gate_fn(x) + 1.0e-10)
        if self.igate_fn == "bind":
            f_gate = self.fgate_fn(f_gate)
            i_gate = 1.0 - f_gate
            return torch.log(f_gate + 1.0e-10), torch.log(i_gate + 1.0e-10)
        else:
            return apply_gate_fn(f_gate, self.fgate_fn), apply_gate_fn(i_gate, self.igate_fn)

    def soft_cap(self, x: torch.Tensor, cap_value: float | None) -> torch.Tensor:
        if cap_value is None:
            return x
        return cap_value * torch.tanh(x / cap_value)

    def prepare_output(self, out, z=None): # (out: b a l p) 
        out = self.extra_norm(out) if self.extra_norm is not None else rearrange(out, "b a l p-> b l (a p)")
        out = self.ogate_fn(z) * out if self.out_gating else out
        return self.out_proj(out)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        z, x, B, C = self.prepare_input(hidden_states, **kwargs)
        C = C * self.d_head_qk ** -0.5
        shortcut = x

        f_gate, i_gate = self.prepare_gate(hidden_states) # (b a l)
        log_score_segsum = segsum(f_gate, i_gate)
        max_log_score_perrow = torch.max(log_score_segsum, dim=-1, keepdim=True).values
        score_segsum = torch.exp(log_score_segsum - max_log_score_perrow)

        quad_qk = torch.einsum("balh,bath,balt->balt", C, B, score_segsum) # (b, a, l, t)
        cum_out = torch.max(quad_qk.sum(dim=-1, keepdim=True).abs(), torch.exp(-max_log_score_perrow))
        quad_qk = quad_qk / (cum_out + 1e-10)
        quad_out = torch.einsum("balt, batp -> balp", quad_qk, x)
        quad_out = quad_out + shortcut if self.extra_shortcut else quad_out
        final_out = self.prepare_output(quad_out, z) + block_shortcut
        return final_out, None