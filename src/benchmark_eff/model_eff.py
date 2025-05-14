import os
import sys
import hydra
import wandb
import math
import torch
import random
import time
import numpy as np
from easydict import EasyDict
from triton.testing import do_bench
import torch.distributed as dist
from omegaconf import OmegaConf
from omegaconf.listconfig import ListConfig
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(project_root)
sys.path.insert(0, project_root)
from src.trainer.lm_trainer import LMTrainer
from src.trainer.lm_fsdp_trainer import LMFSDPTrainer
from src.utils.registry import get_all_registries
registries = get_all_registries()
import src.model
import src.task
from src.task.task import LMTask
import src.optim
import src.data  # to load all the things into registries
for registry in registries:
    registry._is_register = False
from src.utils import config as util_config
from src.model.backbone.cache import AttentionCache, LocalAttentionCache, RNNCache, RATCache
from src.utils.registry import (
    data_registry,
    task_registry,
    lr_scheduler_registry,
    optimizer_registry,
    metric_registry
)
import src.utils.gen as gen_util


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def bench_train(inps, labels, task: LMTask):
    task.train()
    def train():
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            preds = task(inps, seq_start=0, cache=None).to(torch.float32)
        loss = task.get_loss(preds, labels)
        loss.backward()
    return do_bench(train)


@torch.no_grad()
def bench_context(inps, cache, task: LMTask):
    task.eval()
    cache.reset_cache()
    @torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16)
    def context():
        task(inps, seq_start=0, cache=cache)
    return do_bench(context)


@torch.no_grad()
@torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16)
def bench_gen(inps, seq_len, config, task: LMTask):
    task.eval()
    cache = gen_util.get_cache(config)
    if isinstance(cache, tuple):
        cache[0].reset_cache()
        cache[1].reset_cache()
    else:
        cache.reset_cache()
    # warmup
    for i in range(10):
        task.step(inps, seq_start=0, cache=cache)

    if isinstance(cache, tuple) and isinstance(cache[0], LocalAttentionCache):
        cache[0].seq_start = -1
    elif isinstance(cache, tuple) and isinstance(cache[1], LocalAttentionCache):
        cache[1].seq_start = -1
    elif isinstance(cache, LocalAttentionCache):
        cache.seq_start = -1

    torch.cuda.synchronize()
    start_time = time.time()

    for i in range(seq_len):
        cache.set_seq(i)
        task.step(inps, seq_start=i, cache=cache)
    torch.cuda.synchronize()
    end_time = time.time()
    total_time = end_time - start_time
    return total_time


@torch.no_grad()
@torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16)
def check_mx_bs(task: LMTask, config, seq_end):
    for batch_size in range(256, 512, 16):
        torch._dynamo.reset()
        try:
            config.data.batch_size = batch_size
            cache = gen_util.get_cache(config)
            cur_inp = torch.ones(batch_size, seq_end, dtype=torch.long).cuda()
            out = task(input_ids=cur_inp, seq_start=0, cache=cache, seq_end=seq_end)[:, seq_end - 1: seq_end]
            out = torch.argmax(out, dim=-1)
            print(out.shape)
            del cache
            torch.cuda.empty_cache()
        except RuntimeError as e:
            torch.cuda.empty_cache()
            print("the batch size is {}".format(batch_size - 16))
            raise e

@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="config",
)
def main(config):
    print(config)
    set_seed(1005)
    config = EasyDict(OmegaConf.to_container(config, resolve=True, throw_on_missing=True))
    task = (util_config.instantiate(task_registry,
                                    config=config.task,
                                    model_config=config.model,
                                    device="cuda",
                                    dtype=torch.float32))
    print(task)
    task = task.to("cuda").to(torch.bfloat16)
    torch._dynamo.reset()
    task = torch.compile(task)
    check_mx_bs(task, config, 2048)
    # gen_ms = bench_gen(inputs[:, 0:1], config.data.seq_len, config, task)
    # print("the context is {:.2f}ms, and the gen is {:.2f}s".format(context_ms, gen_ms))
    # print("the gen is {:.2f}s".format(gen_ms))


if __name__ == "__main__":
    OmegaConf.register_new_resolver("eval", eval)
    OmegaConf.register_new_resolver("int", int)
    gpu_id = int(os.getenv("RANK", -1))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", -1))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", world_size=world_size, rank=gpu_id, init_method="env://")
    main()
    dist.destroy_process_group()
