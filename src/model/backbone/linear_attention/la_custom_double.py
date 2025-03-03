from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ..util import segsum
# linear attention custom double, with 3/4 FFN


@layer_registry.register("linear_attention_custom_double")
class LinearAttentionCustomDouble(Base):

    def __init__(
        self,
        d_model,
        num_head=8,
        d_head=64,
        d_head_bc=32,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        extra_norm=False,
        init=None,
        ln="rmsnorm",
        conv_init=None,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": kwargs.get("device", "cuda"),
                          "dtype": kwargs.get("dtype", torch.float32)}
        self.d_model = d_model
        self.num_head = num_head
        self.out_gating = out_gating
        self.d_head = d_head
        self.d_head_bc = d_head_bc # begins with ngroups=1
        self.d_v = 2 * self.d_model

        assert self.d_v % self.num_head == 0
        assert out_gating is True
        assert bias is False

        self.in_proj = nn.Linear(self.d_model, 2 * self.d_v + 2 * self.d_head_bc, bias=bias, **factory_kwargs)
        self.gate_proj = nn.Linear(self.d_model, 2 * self.num_head, bias=True, **factory_kwargs)

        self.conv_init = conv_init
        self.conv = conv
        if conv:
            self.conv_weight = torch.nn.Parameter(torch.empty(self.d_v + 2 * self.d_head_bc, d_conv, **factory_kwargs))

        self.input_norm = norm_registry[ln](self.d_model, **factory_kwargs)
        self.extra_norm = norm_registry["mh_rmsnorm"](self.num_head, self.d_v, keep_shape=True, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.init = init

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight)
        torch.nn.init.uniform_(self.gate_proj.bias.data[:self.num_head], 1, 2047)
        self.gate_proj.bias.data[: self.num_head] = torch.log(self.gate_proj.bias.data[: self.num_head])
        self.gate_proj.bias.data[self.num_head:] = -self.gate_proj.bias.data[: self.num_head]

    def conv_bias_act_split(self, xbc):
        if self.conv:
            xbc = causal_conv1d_fn(xbc.transpose(-1, -2), self.conv_weight, activation="silu").transpose(-1, -2)
        x, b, c = torch.split(xbc, [self.d_v, self.d_head_bc, self.d_head_bc], dim=-1)
        return x, b, c

    def prepare_input(self, hidden_states) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xbcz = self.in_proj(hidden_states)
        z = xbcz[..., -self.d_v:]
        x, b, c = self.conv_bias_act_split(xbcz[..., :self.d_v + 2 * self.d_head_bc])
        x, b, c = [rearrange(m, "b l (a p) -> b a l p", a=head) for m, head in zip((x, b, c), (self.num_head, 1, 1))]
        return x, b, c, z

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
        hidden_states = self.input_norm(hidden_states)
        x, b, c, z = self.prepare_input(hidden_states)
        f_gate, i_gate = self.prepare_gate(hidden_states)
        shortcut = x
        log_score_segsum = segsum(f_gate, i_gate)
        score_segsum_intra = torch.exp(log_score_segsum) # a dimension (b a c l)
        # T^2H, 2T^2P
        intra_cb = torch.einsum("balh,bath,balt -> balt", c, b, score_segsum_intra) 
        intra_cbx = torch.einsum("balt,batp -> balp", intra_cb, x)
        intra_cbx = self.extra_norm(intra_cbx + shortcut) if self.extra_norm is not None else intra_cbx
        out = rearrange(intra_cbx, "b a l p -> b l (a p)")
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