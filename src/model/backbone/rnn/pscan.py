from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ...op import pscan


@layer_registry.register("rnn_pscan")
class RNNPscan(Base):

    def __init__(
        self,
        d_model,
        expand_v=1.0,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        extra_norm=False,
        act_fn="silu", # silu, identity
        init=None,
        conv_init=None,
        seq_len=1024,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": kwargs.get("device", "cuda"),
                          "dtype": kwargs.get("dtype", torch.float32)}
        self.d_model = d_model
        self.d_v = int(d_model * expand_v)
        assert bias is False
        assert out_gating is True
        self.d_conv = d_conv
        self.conv = conv
        self.out_gating = out_gating

        in_proj = 3 * self.d_v
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if conv:
            self.conv_weight = nn.Parameter(torch.empty(self.d_v, self.d_conv, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        self.gate_bias = nn.Parameter(torch.empty(self.d_v, **factory_kwargs)) # for the forget gate
        self.input_norm = norm_registry["rmsnorm"](self.d_model, **factory_kwargs)
        self.extra_norm = norm_registry["rmsnorm"](self.d_v, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.init = init
        self.conv_init = conv_init
        self.seq_len = seq_len

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, None)
        torch.nn.init.uniform_(self.gate_bias, 1, self.seq_len - 1)
        self.gate_bias.data = torch.log(self.gate_bias.data)

    def conv_bias_act_split(self, x):
        if self.conv:
            x = causal_conv1d_fn(x.transpose(-1, -2), self.conv_weight, activation="silu").transpose(-1, -2)
        return x

    def prepare_input(self, hidden_states, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zxg = self.in_proj(hidden_states)
        z = torch.sigmoid(zxg[..., :self.d_v])
        g = torch.sigmoid(zxg[..., 2 * self.d_v:] + self.gate_bias)
        x = self.conv_bias_act_split(zxg[..., self.d_v: 2 * self.d_v])
        return z, x, g

    def prepare_output(self, out, z=None): # (out: b l p) 
        # out = self.extra_norm(out) if self.extra_norm is not None else out
        out = z * out
        return self.out_proj(out)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        z, x, g = self.prepare_input(hidden_states, **kwargs)
        intra_x = pscan(g.unsqueeze(-1), ((1.0 - g) * x).unsqueeze(-1)).squeeze(-1)
        final_out = self.prepare_output(intra_x, z) + shortcut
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