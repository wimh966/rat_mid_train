import math
import numpy as np
import time
from tqdm import tqdm
import torch
from collections import defaultdict
from typing import Union
import torch.distributed as dist
from torchmetrics.text import Perplexity
from . import shard_trainer
from ..data.lm_dataloader import LMOrderedDataloader, LMRandomDataloader
from ..utils import config as util_config
from ..utils.registry import (
    data_registry,
    task_registry,
    lr_scheduler_registry,
    optimizer_registry,
)
from ..task.task import LMTask


class LMShardTrainer(shard_trainer.ShardTrainer):
    task: LMTask

    def __init__(self, config):
        super().__init__(config)
        assert self.config.task._name_ == "lm"
        assert self.config.task.metric._name_ == "ppl", "don't support only dp reduce for other metrics"

    def forward(self, input_ids, labels):
        with torch.amp.autocast("cuda", enabled=True, dtype=self.train_dtype):
            preds = self.task_wrapper(input_ids=input_ids, seq_start=0, cache=None)
        loss = self.task.get_loss(preds, labels)
        return loss, preds

    @torch.no_grad()
    def validate(self):
        self.task_wrapper.eval()
        ddp_loss = torch.tensor(0.0).to(self.device)
        ddp_samples = torch.tensor(0.0).to(self.device)
        for i, (inputs, labels, *extra_args) in enumerate(self.val_loader):
            inputs = inputs.to("cuda", non_blocking=True)
            labels = labels.to("cuda", non_blocking=True)
            loss, preds = self.forward(inputs, labels)
            cnt = (labels != self.config.task.ignore_index).sum().item()
            ddp_loss += loss.detach() * cnt
            ddp_samples += cnt
        if self.parallel_dims.dp_enabled:
            dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM, group=self.world_mesh["dp"].get_group())
            dist.all_reduce(ddp_samples, op=dist.ReduceOp.SUM, group=self.world_mesh["dp"].get_group())

        val_loss = (ddp_loss / ddp_samples).item()
        val_metric = math.exp(val_loss)
        return val_loss, val_metric

    def print_info(self, type="init"):
        if self.gpu_id not in [-1, 0]:
            return
        if type == "train":
            super().print_info(type)
            print("Num Examples = {}".format(self.train_loader.nsamples))
            print("Num Tokens = {}".format(self.train_loader.nsamples * self.config.data.seq_len))
        else:
            super().print_info(type)
