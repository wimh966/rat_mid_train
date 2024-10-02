import transformer_engine.pytorch as te
from ...utils.registry import norm_registry as registry

registry.register("layernorm", te.LayerNorm)
registry.register("rmsnorm", te.LayerNorm)
