"""Implementations of general metric functions."""
from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import MulticlassAccuracy
from torchmetrics.text import Perplexity
from ..utils.registry import metric_registry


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
        preds = preds.view(-1, preds.shape[-1])
        target = target.view(-1)
        loss = F.cross_entropy(preds, target, ignore_index=self.ignore_index)
        if not self.compute_z_loss:
            return loss, None
        z_squared = preds.logsumexp(-1).pow(2)
        z_squared = (z_squared * (target != self.ignore_index)).mean()

        z_loss = self.z_loss_multiplier * z_squared

        return loss, z_loss


@metric_registry.register("ce_kd")
class CEKDLoss(nn.Module):
    def __init__(self, ignore_index=-100, reduction="mean", compute_kd_loss=False, kd_loss_multiplier=1.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.compute_kd_loss = compute_kd_loss
        self.kd_loss_multiplier = kd_loss_multiplier
        assert reduction == "mean"

    def forward(self, preds_tuple: Tuple[torch.Tensor, torch.Tensor], target: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        preds, teacher_preds = preds_tuple
        preds = preds.view(-1, preds.shape[-1])
        target = target.view(-1)
        loss = F.cross_entropy(preds, target, ignore_index=self.ignore_index)
        if not self.compute_kd_loss:
            return loss, None
        teacher_preds = teacher_preds.view(-1, teacher_preds.shape[-1])
        teacher_probs = F.softmax(teacher_preds, dim=-1, dtype=torch.float32)
        inf_mask = torch.isinf(preds)
        student_logprobs = F.log_softmax(preds, dim=-1, dtype=torch.float32)
        prod_probs = torch.masked_fill(teacher_probs * student_logprobs, inf_mask, 0)
        x = torch.sum(prod_probs, dim=-1)
        mask = (target != self.ignore_index).int().view(-1)
        distil_loss = -torch.sum(x * mask, dim=0) / torch.sum(mask, dim=0)
        distil_loss = self.kd_loss_multiplier * distil_loss

        # teacher_logprobs = F.log_softmax(teacher_preds, dim=-1, dtype=torch.float32)
        # prod_probs_teacher = torch.masked_fill(teacher_probs * teacher_logprobs, inf_mask, 0)
        # y = torch.sum(prod_probs_teacher, dim=-1)
        # true_distill_loss = self.kd_loss_multiplier * torch.sum(y * mask, dim=0) / torch.sum(mask, dim=0) + distil_loss
        # print("loss: {:.4f}, true_distill_loss: {:.4f}".format(loss, true_distill_loss))
        return loss, distil_loss


@metric_registry.register("ce_rkd")
class CERKDLoss(nn.Module):
    def __init__(self, ignore_index=-100, reduction="mean", compute_kd_loss=False, kd_loss_multiplier=1.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.compute_kd_loss = compute_kd_loss
        self.kd_loss_multiplier = kd_loss_multiplier
        assert reduction == "mean"

    def forward(self, preds_tuple: Tuple[torch.Tensor, torch.Tensor], target: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        preds, teacher_preds = preds_tuple
        preds = preds.view(-1, preds.shape[-1])
        target = target.view(-1)
        loss = F.cross_entropy(preds, target, ignore_index=self.ignore_index)
        if not self.compute_kd_loss:
            return loss, None
        teacher_preds = teacher_preds.view(-1, teacher_preds.shape[-1])
        student_probs = F.softmax(preds, dim=-1, dtype=torch.float32)
        student_logprobs = F.log_softmax(preds, dim=-1, dtype=torch.float32)
        teacher_logprobs = F.log_softmax(teacher_preds, dim=-1, dtype=torch.float32)
        inf_mask = torch.isinf(teacher_preds) | torch.isinf(preds)
        prod_probs = torch.masked_fill(student_probs * teacher_logprobs, inf_mask, 0)
        prod_probs -= torch.masked_fill(student_probs * student_logprobs, inf_mask, 0)
        x = torch.sum(prod_probs, dim=-1).view(-1)
        mask = (target != self.ignore_index).int().view(-1)
        distil_loss = -torch.sum(x * mask, dim=0) / torch.sum(mask, dim=0)
        distil_loss = self.kd_loss_multiplier * distil_loss
        return loss, distil_loss


metric_registry.register("ppl", Perplexity) # ignore_index
metric_registry.register("mse", torch.nn.MSELoss)