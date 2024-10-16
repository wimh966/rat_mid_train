import transformer_engine.pytorch as te
from ..base import Identity
from ...utils.registry import norm_registry as registry

# no _name_ here, just get function for the dict
registry.register("layernorm", te.LayerNorm)
registry.register("rmsnorm", te.LayerNorm)
registry.register("identity", Identity)
