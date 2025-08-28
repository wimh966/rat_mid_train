import random
import os
import glob
import time
from tqdm import tqdm
import wandb
from contextlib import nullcontext
import shutil
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from easydict import EasyDict
from omegaconf import OmegaConf
import torch.distributed as dist
import torch.profiler as tp
from ..utils import config as util_config
from ..utils import convert_load_ckpt
from ..utils.registry import (
    data_registry,
    task_registry,
    lr_scheduler_registry,
    optimizer_registry,
    metric_registry
)
from ..task.task import BaseTask
name2torchdtype = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


class WandbLog:

    def __init__(self, config, metric, x_axis="epoch"):
        self.config = config
        for k, v in metric.items():
            if k == x_axis:
                wandb.define_metric(x_axis)
            else:
                wandb.define_metric(k, step_metric=x_axis)

    def record(self, item):
        wandb.log(item)



class StopForwardException(Exception):
    """
    Used to throw and catch an exception to stop traversing the graph
    """
    pass



class DataSaverHook:
    """
    Forward hook that stores the input and output of a layer/block
    """
    def __init__(self, store_input=False, store_output=False, stop_forward=False):
        self.store_input = store_input
        self.store_output = store_output
        self.stop_forward = stop_forward

        self.input_store = None
        self.output_store = None

    def __call__(self, module, input_batch, input_kwargs, output_batch):
        if self.store_input:
            self.input_store = input_batch
            self.input_kwargs = input_kwargs
        if self.store_output:
            self.output_store = output_batch
        if self.stop_forward:
            raise StopForwardException


class ReconTrainer:

    task: BaseTask

    def __init__(self, config):
        # configs
        self.config = EasyDict(OmegaConf.to_container(config, resolve=True, throw_on_missing=True))
        self.train_dtype = name2torchdtype.get(self.config.trainer.dtype)
        # gpus
        self.gpu_id = int(os.getenv("RANK", -1))  # gpu_id means global rank
        assert self.gpu_id != -1, "we only support torchrun in job submission"
        self.local_rank = int(os.getenv("LOCAL_RANK", -1))
        self.device = (torch.device("cuda", self.local_rank) if self.local_rank != -1 else torch.device("cuda"))
        self.ngpus = dist.get_world_size() if self.gpu_id != -1 else 1
        print("The device is {} out of {}".format(self.gpu_id, self.ngpus))
        # set seed
        self.set_seed(config.trainer.seed)
        self.step = -1
        self.max_epoch = self.config.trainer.max_epoch
        self.global_batch_size = self.config.trainer.global_batch_size
        assert (self.global_batch_size % (self.ngpus * self.config.data.batch_size) == 0)
        self.gradient_accumulation_steps = self.global_batch_size // (self.ngpus * self.config.data.batch_size)
        self.build_dataloader()
        self.max_step = self.max_epoch * len(self.train_loader) // self.gradient_accumulation_steps # before optimizers
        self.set_load_save()
        self.build_task()
        self.set_logging()
        self.print_info()

    def set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def set_logging(self,):
        # set logging
        self.log_interval = getattr(self.config.trainer, "log_interval", False)
        self.logging_metrics = {"train_loss": 0.0, "val_loss": 0.0, "step": 0, "lr": 0.0, "fwd+bwd": 0.0}
        self.logging_metrics[f"val_{self.config.task.metric._name_}"] = 0.0

        # set wandb
        if self.config.wandb_use and self.gpu_id in [-1, 0]:
            if not os.path.exists(self.config.wandb.dir):
                os.makedirs(self.config.wandb.dir)
            wandb.init(
                config=self.config,
                entity=self.config.wandb.entity,
                project=self.config.wandb.project,
                resume=None,
                anonymous=self.config.wandb.anonymous,
                mode=self.config.wandb.mode,
                dir=self.config.wandb.dir,
            )
            self.wandblog = WandbLog(self.config.wandb, self.logging_metrics, x_axis="step")

    def set_load_save(self,):
        self.is_save_checkpoint = getattr(self.config.trainer, "save_checkpoint", False)
        self.is_load_checkpoint = getattr(self.config.trainer, "load_checkpoint", False)
        task_long_name = task_registry.get(self.config.task._name_).get_ckpt_name(self.config.task, self.config.model)
        data_long_name = self.config.data._name_ + str(self.config.data.seq_len)
        self.save_dir = os.path.join(self.config.trainer.save_dir, data_long_name + "-" + task_long_name,
                                     str(self.config.optim.optimizer.lr).replace(".", "x") + "_" + str(self.config.data.global_batch_size) + "_" + str(self.config.trainer.max_epoch))
        if not os.path.exists(self.save_dir) and self.is_save_checkpoint and self.gpu_id == 0:
            os.makedirs(self.save_dir)

    def build_dataloader(self):
        self.train_loader = util_config.instantiate(registry=data_registry, config=self.config.data.train)
        self.val_loader = util_config.instantiate(registry=data_registry, config=self.config.data.val)

    def build_task(self,):
        self.task = (util_config.instantiate(task_registry,
                                             config=self.config.task,
                                             model_config=self.config.model,
                                             device=self.device,
                                             dtype=torch.float32))
        self.orig_task = (util_config.instantiate(task_registry,
                                                  config=self.config.task,
                                                  model_config=self.config.orig_model,
                                                  device=self.device,
                                                  dtype=torch.float32))
        if self.config.trainer.pretrained_path is not None:
            convert_load_ckpt.convert(self.task, self.config.trainer.pretrained_path)
            convert_load_ckpt.convert(self.orig_task, self.config.trainer.pretrained_path)
        self.task = self.task.to(self.device).to(torch.float32)
        self.orig_task = self.orig_task.to(self.device).to(torch.float32)
        self.task = torch.compile(self.task)
        self.orig_task = torch.compile(self.orig_task)
        self.task_layer_wrapper = None

    def build_optimizers(self,):
        param_lr_dict = {1: []}
        for p in self.task_layer_wrapper.parameters():
            if hasattr(p, "_lr_mult") and p._lr_mult not in param_lr_dict:
                param_lr_dict[p._lr_mult] = [p]
            elif hasattr(p, "_lr_mult") and p._lr_mult in param_lr_dict:
                param_lr_dict[p._lr_mult].append(p)
            else:
                param_lr_dict[1].append(p)
        param_groups = []
        for k, v in param_lr_dict.items():
            param_groups.append({"params": v, "lr": self.config.optim.optimizer.lr * k})

        self.optimizer = util_config.instantiate(optimizer_registry, self.config.optim.optimizer, param_groups)
        if self.config.optim.lr_scheduler._name_ in ["cosine", "constant"]:
            self.config.optim.lr_scheduler.T_max = self.max_step
        print("max step is {}".format(self.max_step))
        self.lr_scheduler = util_config.instantiate(lr_scheduler_registry, self.config.optim.lr_scheduler, optimizer=self.optimizer) if self.max_step != 0 else None
        self.gradient_clipping = getattr(self.config.trainer, "gradient_clipping", False)

    def print_info(self, type="init"):
        if self.gpu_id not in [-1, 0]:
            return
        if type == "init":
            print("the model size is {:.2f}M".format(sum([w.numel() for w in self.task.parameters()]) / 10 ** 6))
            print("the config is {}".format(self.config))
            print("train loader: length {}, examples {}".format(len(self.train_loader), self.train_loader.nsamples))
            print("val loader: length {}, examples {}".format(len(self.val_loader), self.val_loader.nsamples))
            print("the task is {}".format(self.task))
        elif type == "train":
            print("***** Running training *****")
            print("Global batch size = {}".format(self.global_batch_size))
            print("Gradient Accumulation steps = {}".format(self.gradient_accumulation_steps))
            print("Resume from step {} in total {} step".format(self.step, self.max_step))
        elif type == "validate":
            pass
        else:
            raise NotImplementedError

    def save_checkpoint(self,):
        # save checkpoint by step
        if not self.is_save_checkpoint:
            return
        if self.gpu_id in [-1, 0]:
            ckpt_path = os.path.join(self.save_dir, f"{self.max_step}_{self.config.trainer.recon_hidden}.pth")
            ckpt = {
                "task": self.task.state_dict(),
                "config": self.config,
                "max_step": self.max_step,
            }
            torch.save(ckpt, ckpt_path)
        dist.barrier()

    def forward(self,):
        pass

    def validate(self, ):
        pass

    @torch.no_grad()
    def save_inp_oup_data(self, model, module: torch.nn.Module, inps: torch.LongTensor, store_inp=False, store_oup=False) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        data_saver = DataSaverHook(store_input=store_inp, store_output=store_oup, stop_forward=True)
        handle = module.register_forward_hook(data_saver, with_kwargs=True)
        layer_inp = None
        layer_kwargs = None
        layer_oup = None
        try:
            with torch.amp.autocast("cuda", enabled=True, dtype=self.train_dtype):
                _ = model(inps)
        except StopForwardException:
            pass
        if store_inp:
            layer_inp = data_saver.input_store[0].detach()
            layer_kwargs = data_saver.input_kwargs
        if store_oup:
            layer_oup = data_saver.output_store.detach()
        handle.remove()
        torch.cuda.empty_cache()
        return layer_inp, layer_kwargs, layer_oup

    def train(self, ):
        print("Begin Training!")
        from ..model.backbone.olmo.olmo_rat import OlmoRAT
        from ..model.backbone.olmo.olmo_attention import OlmoAttention
        from ..model.backbone.sequence import SequenceBackbone, SequenceBlock
        backbone: SequenceBackbone = self.task.backbone
        self.step = -1
        for i, block in enumerate(backbone.layers):
            block: SequenceBlock
            assert isinstance(block.seq_layer, OlmoRAT)
            self.task_layer = block.seq_layer
            self.orig_task_layer = self.orig_task.backbone.layers[i].seq_layer
            print("Reconstruction on layer {} and module {}".format(i, self.task_layer))
            self.layer_recon()
            if self.config.trainer.recon_hidden:
                self.task_layer = block.hidden_layer
                self.orig_task_layer = self.orig_task.backbone.layers[i].hidden_layer
                print("Reconstruction on layer {} and module {}".format(i, self.task_layer))
                self.layer_recon()
        self.save_checkpoint()

    def layer_recon(self, ):
        self.task_layer_wrapper = torch.nn.parallel.DistributedDataParallel(
                self.task_layer, device_ids=[self.local_rank], output_device=self.local_rank,
                find_unused_parameters=False) 
        self.build_dataloader()
        self.build_optimizers()
        train_iterator = tqdm(range(0, self.max_step), desc="Steps", disable=self.gpu_id not in [-1, 0])
        trainloader_iter = iter(self.train_loader)
        for i in train_iterator:
            torch.cuda.synchronize()
            t0 = time.time()
            train_loss = 0
            for micro_step in range(self.gradient_accumulation_steps):
                inputs, labels, *extra_args = next(trainloader_iter)
                inputs = inputs.to("cuda", non_blocking=True)
                store_inp, inp_kwargs, _ = self.save_inp_oup_data(self.task, self.task_layer, inputs, store_inp=True, store_oup=False)
                _, _, orig_store_oup = self.save_inp_oup_data(self.orig_task, self.orig_task_layer, inputs, store_inp=False, store_oup=True)
                ctx_fn = self.task_layer_wrapper.no_sync if micro_step < self.gradient_accumulation_steps - 1 else nullcontext
                with ctx_fn():
                    loss = self.forward(store_inp, inp_kwargs, orig_store_oup)
                    loss = loss / self.gradient_accumulation_steps
                    train_loss = train_loss + loss.item()
                    loss.backward()
            # finish the step
            if self.gradient_clipping is not False:
                torch.nn.utils.clip_grad_norm_(self.task.parameters(), self.gradient_clipping)

            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad()
            torch.cuda.synchronize()
            t2 = time.time()
            self.step += 1
            if (self.step + 1) % self.log_interval == 0:
                val_loss, val_metric = (self.validate() if self.config.trainer.eval_when_log else (0.0, 0.0))
                train_loss = torch.tensor(train_loss, device="cuda")
                dist.all_reduce(train_loss, op=dist.ReduceOp.SUM)
                self.logging_metrics.update({
                    "train_loss": round(train_loss.item() / self.ngpus, 4),
                    "val_loss": round(val_loss, 4),
                    f"val_{self.config.task.metric._name_}": val_metric,
                    "step": self.step,
                    "lr": self.optimizer.param_groups[0]["lr"],
                    "fwd+bwd": (t2 - t0),
                    }
                )
                if self.gpu_id in [-1, 0]:
                    self.wandblog.record(self.logging_metrics) if self.config.wandb_use else print(self.logging_metrics)
                self.task_layer_wrapper.train()
