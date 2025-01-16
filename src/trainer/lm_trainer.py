import math
import numpy as np
import time
from tqdm import tqdm
import torch
from collections import defaultdict
from typing import Union
import torch.distributed as dist
from . import trainer
from ..data.lm_dataloader import LMOrderedDataloader, LMRandomDataloader
from ..data.synthetics import ICLDataloader
from ..utils import config as util_config
from ..utils.registry import (
    data_registry,
    task_registry,
    lr_scheduler_registry,
    optimizer_registry,
)
from ..task.task import LMTask


class LMTrainer(trainer.Trainer):
    task: LMTask
    train_loader: Union[LMOrderedDataloader, LMRandomDataloader, ICLDataloader]
    val_loader: LMOrderedDataloader

    def __init__(self, config):
        super().__init__(config)
        assert self.config.task._name_ == "lm"

    def forward(self, input_ids, labels):
        with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
            preds, *args = self.task_wrapper(input_ids=input_ids, seq_start=0, return_state=False)
            loss = self.task.get_loss(preds, labels)
        return loss, preds

    @torch.no_grad()
    def validate(self):
        self.task_wrapper.eval()
        ddp_loss = torch.tensor(0.0).to(self.device)
        ddp_samples = torch.tensor(0.0).to(self.device)
        self.task.metric.reset()
        for i, (inputs, labels, *extra_args) in enumerate(self.val_loader):
            inputs = inputs.to("cuda", non_blocking=True)
            labels = labels.to("cuda", non_blocking=True)
            loss, preds = self.forward(inputs, labels)
            ddp_loss += loss * inputs.shape[0]
            ddp_samples += inputs.shape[0]
            self.task.metric(preds, labels)

        dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)
        val_loss = (ddp_loss / ddp_samples).item()
        val_metric = self.task.metric.compute()
        return val_loss, val_metric.item()

    def print_info(self, type="init"):
        if self.gpu_id not in [-1, 0]:
            return
        if type == "train":
            super().print_info(type)
            print("Num Examples = {}".format(self.train_loader.nsamples))
            print("Num Tokens = {}".format(self.train_loader.nsamples * self.config.data.seq_len))
        else:
            super().print_info(type)
