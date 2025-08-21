"""Implementations of general metric functions."""
from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import MulticlassAccuracy
from torchmetrics.text import Perplexity
from ..utils.registry import metric_registry


@metric_registry.register("acc")
class Accuracy(MulticlassAccuracy):
    """Subclass of `torchmetrics.classification.MulticlassAccuracy` that flattens inputs."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds_flat = preds.view(-1, preds.size(-1))
        preds_flat = preds_flat.argmax(axis=-1)
        target = target.view(-1)
        super().update(preds=preds_flat, target=target)


# metric_registry.register("cross_entropy", nn.CrossEntropyLoss)
@metric_registry.register("cross_entropy")
class CrossEntropyLoss(nn.Module):
    def __init__(self, ignore_index=-100, reduction="mean", compute_z_loss=False, z_loss_multiplier=1.0e-5):
        super().__init__()
        self.ignore_index = ignore_index
        self.compute_z_loss = compute_z_loss
        self.z_loss_multiplier = z_loss_multiplier
        assert reduction == "mean"

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        loss = F.cross_entropy(preds, target, ignore_index=self.ignore_index)
        if not self.compute_z_loss:
            return loss, None
        z_squared = preds.logsumexp(-1).pow(2)
        z_squared = (z_squared * (target != self.ignore_index)).mean()

        z_loss = self.z_loss_multiplier * z_squared

        return loss, z_loss


metric_registry.register("ppl", Perplexity) # ignore_index