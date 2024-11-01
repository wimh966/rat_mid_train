import torch
from ..base import Identity
from ...utils.registry import norm_registry as registry

# get class
registry.register("layernorm", torch.nn.LayerNorm)
# registry.register("rmsnorm", torch.nn.RMSNorm)
registry.register("identity", Identity)
