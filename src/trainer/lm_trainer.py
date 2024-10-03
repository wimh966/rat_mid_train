import math
import numpy as np
import time
from tqdm import tqdm
import torch
from typing import Union
import torch.distributed as dist
from . import trainer
from ..data.lm_dataloader import LMOrderedDataloader, LMRandomDataloader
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
    train_loader: Union[LMOrderedDataloader, LMRandomDataloader]
    val_loader: LMOrderedDataloader

    def __init__(self, config):
        super().__init__(config)
        assert self.config.task._name_ == "lm"
        assert (
            len(self.config.task.metric_names) == 1
            and self.config.task.metric_names[0] == "ppl"
        )

    def build_dataloader(
        self,
    ):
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
        return loss

    @torch.no_grad()
    def validate(self):
        self.task_wrapper.eval()
        ddp_loss = torch.tensor(0.0).to(self.device)
        ddp_samples = torch.tensor(0.0).to(self.device)
        for i, (inputs, labels, *extra_args) in enumerate(self.val_loader):
            loss = self.forward(inputs, labels)
            if i % 100 == 0 and self.gpu_id in [-1, 0]:
                print("the loss at batch {} is {}".format(i, loss.item()))
            ddp_loss += loss * inputs.shape[0]
            ddp_samples += inputs.shape[0]

        print("The samples on rank {} is {}".format(self.gpu_id, ddp_samples))
        dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(ddp_samples, op=dist.ReduceOp.SUM)
        val_loss = (ddp_loss / ddp_samples).item()
        # TODO: turn it into metric calculation, and thus could move it into the global trainer
        val_ppl = math.exp(val_loss)
        return val_loss, val_ppl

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
