import torch.nn as nn
import torch
from ....utils.registry import (
    layer_registry,
    activation_registry,
    norm_registry,
)
from ...base import Base


@layer_registry.register("olmo_ffn")
class OlmoFFN(Base):

    def __init__(
        self,
        d_model,
        d_ffn,
        bias=True,
        act_fn="silu",
        ln="identity",
        init: dict = None,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.act_func = activation_registry.get(act_fn)
        self.gate_up_proj = nn.Linear(self.d_model, 2 * self.d_ffn, bias=bias, **factory_kwargs)
        self.down_proj = nn.Linear(self.d_ffn, self.d_model, bias=bias, **factory_kwargs)
        self.output_norm = norm_registry[ln](self.d_model, eps=1.0e-6)  # only support pre-normalization here

    def forward(self, input):
        shortcut = input
        gate, up = torch.split(self.gate_up_proj(input), [self.d_ffn, self.d_ffn], dim=-1)
        out = self.down_proj(self.act_func(gate) * up)
        return self.output_norm(out) + shortcut

    def nflops(self, bs):
        return 2 * bs * self.nparams

    @property
    def nparams(self,):
        return sum([w.numel() for w in self.fc1.parameters()]) + sum(
            [w.numel() for w in self.fc2.parameters()])

    @staticmethod
    def get_ckpt_name(model_config):
        return model_config._name_
