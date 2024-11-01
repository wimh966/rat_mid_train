import torch
from torch import nn
from ...utils.registry import residual_registry as registry
from ..base import Base, Identity


@registry.register("residual")
class Residual(Base):
    def __init__(
        self,
    ):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        return x + y

# get class
registry.register("identity", Identity)