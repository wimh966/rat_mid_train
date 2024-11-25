import random
import os
import glob
import time
from tqdm import tqdm
import wandb
import shutil
import numpy as np
import torch
import torch.nn as nn
from easydict import EasyDict
from omegaconf import OmegaConf
import torch.distributed as dist
from ..utils import config as util_config
from ..utils.registry import (
    data_registry,
    task_registry,
    lr_scheduler_registry,
    optimizer_registry,
    draw_registry
)
from ..utils.draw import DrawData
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


class Trainer:

    task: BaseTask

    def __init__(self, config):
        # set gpu
        self.gpu_id = int(os.getenv("RANK", -1))  # gpu_id means global rank
        assert self.gpu_id != -1, "we only support torchrun in job submission"
        self.local_rank = int(os.getenv("LOCAL_RANK", -1))
        self.device = (
            torch.device("cuda", self.local_rank)
            if self.local_rank != -1
            else torch.device("cuda")
        )
        self.draw = True if getattr(config, "draw") is not None else False
        self.ngpus = dist.get_world_size() if self.gpu_id != -1 else 1
        print("The device is {} out of {}".format(self.gpu_id, self.ngpus))
        # set seed
        self.set_seed(config.trainer.seed)

        # dataloader, epoch, step
        self.config = EasyDict(
            OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
        )
        self.step = -1
        self.max_epoch = getattr(self.config.trainer, "max_epoch", 1)
        self.global_batch_size = getattr(
            self.config.trainer,
            "global_batch_size",
            self.ngpus * self.config.data.train.batch_size,
        )
        assert (
            self.global_batch_size % (self.ngpus * self.config.data.train.batch_size)
            == 0
        )
        self.gradient_accumulation_steps = self.global_batch_size // (
            self.ngpus * self.config.data.train.batch_size
        )
        self.build_dataloader()
        self.max_step = self.max_epoch * len(self.train_loader) // self.gradient_accumulation_steps # before optimizers
        self.set_load_save()
        self.build_task()
        self.build_optimizers()
        # load checkpoint and consider ddp
        self.resume_kwargs = self.load_checkpoint()
        if self.gpu_id != -1:
            self.task_wrapper = torch.nn.parallel.DistributedDataParallel(
                self.task, device_ids=[self.local_rank], output_device=self.local_rank,
                find_unused_parameters=True)  # we use self.task to show information, but task_wrapper for training and inference
        self.set_logging()
        self.print_info()

    def set_seed(self, seed):
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def set_logging(
        self,
    ):
        # set logging
        self.log_interval = getattr(self.config.trainer, "log_interval", False)
        self.logging_metrics = {
            "train_loss": 0.0,
            "val_loss": 0.0,
            "step": 0,
            "lr": 0.0,
            "fwd+bwd": 0.0,
        }
        for metric in self.config.task.metric_names:
            self.logging_metrics[f"val_{metric}"] = 0.0
        if self.config.trainer.check_gradient_norm:
            self.logging_metrics["gradient_norm"] = 0.0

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
            self.wandblog = WandbLog(
                self.config.wandb, self.logging_metrics, x_axis="step"
            )

    def set_load_save(
        self,
    ):
        self.is_save_checkpoint = getattr(self.config.trainer, "save_checkpoint", False)
        self.is_load_checkpoint = getattr(self.config.trainer, "load_checkpoint", False)
        self.save_interval = int(
            self.max_step * getattr(self.config.trainer, "save_interval", 0.1)
        )
        long_name = task_registry.get(self.config.task._name_).get_ckpt_name(
            self.config.task, self.config.model
        )  # task+embedding+backbone+head
        self.save_dir = os.path.join(
            self.config.trainer.save_dir,
            long_name,
            str(self.config.optimization.optimizer.lr).replace(".", "x"),
        )
        print(
            "plan to save or load checkpoint in {} for each {} step".format(
                self.save_dir, self.save_interval
            )
        )
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

    def build_dataloader(self):
        self.train_loader = util_config.instantiate(
            registry=data_registry, config=self.config.data.train
        )
        self.val_loader = util_config.instantiate(
            registry=data_registry, config=self.config.data.val
        )

    def build_task(
        self,
    ):
        dtype = name2torchdtype.get(self.config.trainer.dtype)
        self.task = (
            util_config.instantiate(
                task_registry,
                config=self.config.task,
                model_config=self.config.model,
                device=self.device,
                dtype=name2torchdtype.get(self.config.trainer.dtype),
            )
            .to(self.device)
            .to(dtype)
        )

    def build_optimizers(
        self,
    ):
        # Normal parameters
        all_params = list(self.task.parameters())
        params = [
            p for p in all_params if not hasattr(p, "_optim")
        ]  # use _optim to specify special parameters
        self.optimizer = util_config.instantiate(
            optimizer_registry, self.config.optimization.optimizer, params
        )

        # TODO: Add parameters with special hyperparameters and also print out for debugging
        # Configure scheduler
        if getattr(self.config.optimization, "lr_scheduler", None) is not None:
            if self.config.optimization.lr_scheduler._name_ == "cosine":
                self.config.optimization.lr_scheduler.T_max = self.max_step

            self.lr_scheduler = util_config.instantiate(
                lr_scheduler_registry,
                self.config.optimization.lr_scheduler,
                optimizer=self.optimizer,
            )
        self.gradient_clipping = getattr(
            self.config.trainer, "gradient_clipping", False
        )

    def print_info(self, type="init"):
        if self.gpu_id not in [-1, 0]:
            return
        if type == "init":
            print("the model size is {:.2f}M".format(sum([w.numel() for w in self.task.parameters()]) / 10 ** 6))
            print("the config is {}".format(self.config))
            print("the length of train loader is {}".format(len(self.train_loader)))
            print("the length of val loader is {}".format(len(self.val_loader)))
            print("the task is {}".format(self.task))
            # TODO: add task information (static method)
        elif type == "train":
            print("***** Running training *****")
            print("Global batch size = {}".format(self.global_batch_size))
            print(
                "Gradient Accumulation steps = {}".format(
                    self.gradient_accumulation_steps
                )
            )
            print(
                "Resume from step {} in total {} step".format(self.step, self.max_step)
            )
        elif type == "validate":
            pass
        else:
            raise NotImplementedError

    def save_checkpoint(self, **resume_kwargs):
        # save checkpoint by epoch
        if not self.is_save_checkpoint or self.gpu_id not in [-1, 0]:
            return
        if (self.step + 1) % self.save_interval == 0 or self.step + 1 == self.max_step:
            ckpt_path = os.path.join(
                self.save_dir,
                f"{self.step}.pth",
            )
            ckpt = {
                "task": self.task.state_dict(),
                "config": self.config,
                "params": self.task.nparams,
                "step": self.step,
                "optimizer": self.optimizer.state_dict(),
                "lr_scheduler": (
                    self.lr_scheduler.state_dict()
                    if getattr(self, "lr_scheduler", None) is not None
                    else None
                ),
                "resume_kwargs": resume_kwargs,
            }
            torch.save(ckpt, ckpt_path)

    def load_checkpoint(self):
        if not self.is_load_checkpoint:
            return {}

        def find_latest_checkpoint():
            checkpoint_files = glob.glob(
                os.path.join(
                    self.save_dir,
                    f"*.pth",
                )
            )
            if not checkpoint_files:
                return None

            latest_checkpoint_file = max(checkpoint_files, key=os.path.getctime)
            return latest_checkpoint_file

        latest_checkpoint = find_latest_checkpoint()
        if latest_checkpoint is not None:
            print("load checkpoint from {}".format(latest_checkpoint))
            ckpt = torch.load(latest_checkpoint, map_location=self.device)
            self.task.load_state_dict(ckpt["task"])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            if getattr(self, "lr_scheduler", None) is not None:
                self.lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
            self.step = ckpt["step"]
            return ckpt["resume_kwargs"]
        return {}

    def prepare_draw(self, ):
        os.environ["draw"] = "true"
        for draw_name in self.config.draw.draw_list:
            draw_registry.register(draw_name, DrawData(self.task.backbone.num_layers, self.config.draw.max_step, self.config.draw.step_gap))

        def hook_fn(module, grad_input, grad_output):
            if os.environ["draw"] == "true":
                draw_registry.get("out_grad").add_data(grad_output[0].data)

        def hook_fn_input(module, grad_input, grad_output):
            if os.environ["draw"] == "true":
                draw_registry.get("CABx_grad").add_data(grad_input[0].data)

        from src.model.backbone.layer.torchmamba_minimal import TorchMambaMinimal, RMSNormGated
        for name, module in self.task.named_modules():
            if isinstance(module, TorchMambaMinimal):
                module.register_full_backward_hook(hook_fn)
            if isinstance(module, RMSNormGated):
                module.register_full_backward_hook(hook_fn_input)

    def finish_draw(self, ):
        for name in draw_registry:
            draw_registry.get(name).draw_mean_std_range(draw_shape=self.config.draw.draw_shape, figsize=self.config.draw.figsize, save_path=os.path.join(self.config.draw.path, f"mean_std_range_{name}.png"))
            draw_registry.get(name).draw_dead_values(draw_shape=self.config.draw.draw_shape, figsize=self.config.draw.figsize, save_path=os.path.join(self.config.draw.path, f"dead_{name}.png"))
            # draw_registry.get(name).draw_norm(draw_shape=self.config.draw.draw_shape, figsize=self.config.draw.figsize, save_path=os.path.join(self.config.draw.path, f"norm_{name}.png"))


    def forward(
        self,
    ):
        pass

    def validate(self, ):
        pass

    def train(
        self,
    ):
        if self.draw:
            self.prepare_draw()
            self.max_step = self.config.draw.max_step
        if self.step >= self.max_step - 1:
            return
        self.print_info("train")
        self.task_wrapper.train()
        self.optimizer.zero_grad()
        train_iterator = tqdm(
            range(self.step + 1, self.max_step),
            desc="Steps",
            disable=self.gpu_id not in [-1, 0],
        )
        trainloader_iter = iter(self.train_loader)
        for i in range(0, self.step + 1):
            for j in range(self.gradient_accumulation_steps):
                try:
                    # Get the next batch
                    next(trainloader_iter)
                except StopIteration:
                    # Reinitialize the iterator if exhausted
                    trainloader_iter = iter(self.train_loader)
                    next(trainloader_iter)  # Fetch the next batch from the new iterator

        for i in train_iterator:
            torch.cuda.synchronize()
            t0 = time.time()  # TODO: Put the timing in callbacks
            train_loss = 0.0
            if self.draw:
                os.environ["draw"] = "true"
            for micro_step in range(self.gradient_accumulation_steps):
                try:
                    # Get the next batch
                    inputs, labels, *extra_args = next(trainloader_iter)
                except StopIteration:
                    # Reinitialize the iterator if exhausted
                    trainloader_iter = iter(self.train_loader)
                    inputs, labels, *extra_args = next(trainloader_iter)
                forward_output = self.forward(inputs, labels)
                loss = forward_output["loss"]
                loss = loss / self.gradient_accumulation_steps
                train_loss += loss.item()
                loss.backward()
                if micro_step == 0:
                    os.environ["draw"] = "false"
            # finish the step
            if self.gradient_clipping is not False:
                torch.nn.utils.clip_grad_norm_(
                    self.task.parameters(), self.gradient_clipping
                )

            if self.draw:
                with torch.no_grad():
                    from src.model.backbone.layer.torchmamba_minimal import TorchMambaMinimal
                    for name, module in self.task.named_modules():
                        if isinstance(module, TorchMambaMinimal):
                            d_inner = module.d_inner
                            d_state = module.d_state
                            draw_registry.get("x_wgrad").add_data(module.in_proj.weight.grad.data[: d_inner])
                            draw_registry.get("B_wgrad").add_data(module.in_proj.weight.grad.data[d_inner: d_inner + d_state])
                            draw_registry.get("C_wgrad").add_data(module.in_proj.weight.grad.data[-d_state-module.num_head: -module.num_head])
                            draw_registry.get("g_wgrad").add_data(module.in_proj.weight.grad.data[-module.num_head: ])
                            draw_registry.get("g_wgrad_head0").add_data(module.in_proj.weight.grad.data[-module.num_head])
                            draw_registry.get("out_wgrad").add_data(module.out_proj.weight.grad.data)

                            if self.config.model.backbone.seq_cell.xbc_bias_type == "learnable":
                                draw_registry.get("x_bias").add_data(module.conv_bias.data[: d_inner])
                                draw_registry.get("B_bias").add_data(module.conv_bias.data[d_inner: d_inner + d_state])
                                draw_registry.get("C_bias").add_data(module.conv_bias.data[-d_state-module.num_head:])

            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad()
            torch.cuda.synchronize()
            t2 = time.time()
            self.step += 1
            if (self.step + 1) % self.log_interval == 0:
                if self.config.trainer.eval_when_log:
                    validate_out = self.validate()
                    self.task_wrapper.train()
                else:
                    val_loss = 0.0
                self.logging_metrics.update(
                    {
                        "train_loss": train_loss,
                        "val_loss": validate_out["loss"],
                        "step": self.step,
                        "lr": self.optimizer.param_groups[0]["lr"],
                        "fwd+bwd": (t2 - t0),
                    }
                )
                for metric in self.config.task.metric_names:
                    self.logging_metrics[f"val_{metric}"] = validate_out[f"{metric}"]
                if self.gpu_id in [-1, 0]:
                # TODO: add train metrics and val metrics here
                    (
                        self.wandblog.record(self.logging_metrics)
                        if self.config.wandb_use
                        else print(self.logging_metrics)
                    )

            self.save_checkpoint(**{"resume_step": self.step})

        if self.draw and self.gpu_id == 0:
            self.finish_draw()
