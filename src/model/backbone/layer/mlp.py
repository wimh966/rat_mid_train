import torch.nn as nn
import torch
from transformer_engine.pytorch.jit import set_jit_fusion_options
from ....utils.registry import activation_registry
from . import CustomLinear


class FusedBasicMLP(nn.Module):
    def __init__(
        self,
        hidden_dim,
        ffn_dim,
        bias,
        act_fn="gelu",
        device="cuda",
        dtype=torch.float32,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        # fuse bias and gelu
        set_jit_fusion_options()
        self.fc1 = None
        self.fc2 = None
        self.act_func = activation_registry.get(act_fn)
        if act_fn in ["swiglu"]:
            self.ffn_dim *= 2

    def forward(self, input):
        fc1_outs = self.fc1(input)
        gelu_out = self.act_func(*fc1_outs)
        fc2_outs = self.fc2(gelu_out)
        return fc2_outs


class FusedMLP(FusedBasicMLP):
    def __init__(
        self,
        hidden_dim,
        ffn_dim,
        bias,
        act_fn="gelu",
        device="cuda",
        dtype=torch.float32,
    ):
        super().__init__(hidden_dim, ffn_dim, bias, act_fn, device, dtype)
        self.fc1 = CustomLinear(
            hidden_dim,
            self.ffn_dim,
            bias=bias,
            return_bias=True,
            device=device,
            dtype=dtype,
        )
        self.fc2 = CustomLinear(
            ffn_dim, hidden_dim, bias=bias, return_bias=True, device=device, dtype=dtype
        )
