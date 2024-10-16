from torch import nn
from ...utils.registry import residual_registry as registry
from ..base import Base, Identity


@registry.register("residual")
class Residual(Base):
    def __init__(self, ):
        super().__init__()

    def forward(self, x, y):
        return x + y

registry.register("identity", Identity)
