import torch
from ..op import bias_gelu_impl, bias_swiglu_impl
from ...utils.registry import activation_registry as registry


registry.register("tanh", torch.tanh)
registry.register("relu", torch.relu)
registry.register("gelu", bias_gelu_impl)
registry.register("swiglu", bias_swiglu_impl)
