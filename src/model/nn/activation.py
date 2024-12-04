import torch
import torch.nn as nn
import torch.nn.functional as F
from ..base import Identity
from ..op import bias_gelu_impl, bias_swiglu_impl
from ...utils.registry import activation_registry as registry


class SwiGLU(nn.Module):

    def forward(self, x):
        x, gate = x.chunk(2, dim=-1)
        return F.silu(gate) * x


# no _name_ here, all functions here
registry.register("tanh", torch.tanh)
registry.register("silu", torch.nn.SiLU())
registry.register("relu", torch.relu)
registry.register("gelu", torch.nn.GELU())
registry.register("swiglu", SwiGLU())
registry.register("identity", Identity())
registry.register("bias_gelu", bias_gelu_impl)
registry.register("bias_swiglu", bias_swiglu_impl)
