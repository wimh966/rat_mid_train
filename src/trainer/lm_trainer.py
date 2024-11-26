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
        assert (
            len(self.config.task.metric_names) == 1
            and self.config.task.metric_names[0] in ["ppl", "acc"]
        )
    def build_dataloader(
        self,
    ):
        if self.config.data._name_ == "icl_synthetics":
            loader = util_config.instantiate(registry=data_registry, config=self.config.data)
            loader: ICLDataloader
            self.train_loader = loader.train_dataloader()
            self.val_loader = loader.val_dataloader()
            assert self.gpu_id == 0 # no support for multi-gpu
        elif self.config.data._name_ in ["wt103", "refinedweb"]:
            self.train_loader = util_config.instantiate(
                registry=data_registry,
                config=self.config.data.train,
                gradient_accumulation_steps=self.gradient_accumulation_steps,
            )
            self.val_loader = util_config.instantiate(
                registry=data_registry, config=self.config.data.val
            )

    def forward(self, input_ids, labels):
        with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
            output = self.task_wrapper(input_ids=input_ids, seq_start=0, return_state=False)
            loss = self.task.get_loss(output[0], labels)
            metrics = self.task.get_metrics(loss, output[0], labels)
        return loss, metrics

    @torch.no_grad()
    def validate(self):
        self.task_wrapper.eval()
        ddp_loss = torch.tensor(0.0).to(self.device)
        ddp_samples = torch.tensor(0.0).to(self.device)
        ddp_metrics = defaultdict(lambda: torch.tensor(0.0, device=self.device))

        for i, (inputs, labels, *extra_args) in enumerate(self.val_loader):
            loss, metrics = self.forward(inputs, labels)
            ddp_loss += loss * inputs.shape[0]
            ddp_samples += inputs.shape[0]
            for metric_name, metric_value in metrics.items():
                ddp_metrics[metric_name] += metric_value * inputs.size(0)

        dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(ddp_samples, op=dist.ReduceOp.SUM)
        val_loss = (ddp_loss / ddp_samples).item()
        for m in ddp_metrics:
            dist.all_reduce(ddp_metrics[m], op=dist.ReduceOp.SUM)
            ddp_metrics[m] = (ddp_metrics[m] / ddp_samples).item()
            if m in ["ppl"]:
                ddp_metrics['ppl'] = math.exp(val_loss)
        return val_loss, ddp_metrics

    def print_info(self, type="init"):
        if self.gpu_id not in [-1, 0]:
            return
        if type == "train":
            super().print_info(type)
            print("Num Examples = {}".format(self.train_loader.nsamples))
            print(
                "Num Tokens = {}".format(
                    self.train_loader.nsamples * self.config.data.seq_len
                )
            )
        else:
            super().print_info(type)
