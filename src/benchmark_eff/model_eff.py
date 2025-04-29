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
def bench_context_interleave(inps, cache, task: LMTask):
    task.eval()
    cache[0].reset_cache()
    cache[1].reset_cache()
    @torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16)
    def context():
        task(inps, seq_start=0, cache=cache)
    return do_bench(context)


@torch.no_grad()
def bench_gen(inps, seq_len, cache, task: LMTask):
    task.eval()
    with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
        cache.reset_cache()
        # warmup for 10 steps
        for i in range(10):
            task.step(inps, seq_start=0, cache=cache)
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
def bench_gen_interleave(inps, seq_len, cache, task: LMTask):
    task.eval()
    # benchmark the whole sequence there
    @torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16)
    def gen():
        cache[0].reset_cache()
        cache[1].reset_cache()
        for i in range(seq_len - 1, seq_len):
            cache[0].set_seq(i)
            cache[1].set_seq(i)
            task.step(inps, seq_start=i, cache=cache)
    return do_bench(gen)


def get_attention_cache(bs, seq_len, num_layers, seq_cell):
    cache = AttentionCache(bs, seq_len, seq_cell.num_head, seq_cell.d_head, num_layers, dtype=torch.bfloat16, device="cuda")
    return cache


def get_rnn_cache(bs, seq_len, num_layers, seq_cell):
    cache = RNNCache(bs, seq_cell.d_model, num_layers, dtype=torch.bfloat16, device="cuda")
    return cache


def get_rat_cache(bs, seq_len, num_layers, seq_cell):
    max_num_chunk = math.ceil(seq_len / seq_cell.chunk_size)
    cache = RATCache(bs, max_num_chunk, seq_cell.chunk_size, seq_cell.num_head, seq_cell.d_head, seq_cell.d_model, num_layers, dtype=torch.bfloat16, device="cuda")
    return cache


def get_local_attention_cache(bs, seq_len, num_layers, seq_cell):
    cache = LocalAttentionCache(bs, seq_cell.window_size, seq_cell.num_head, seq_cell.d_head, num_layers, dtype=torch.bfloat16, device="cuda")
    return cache


cache_factory = {
    "attention": get_attention_cache,
    "rnn": get_rnn_cache,
    "rat": get_rat_cache,
    "local_attention": get_local_attention_cache,
}


def get_cache(config):
    cache_fn = cache_factory[config.model.backbone.seq_cell._name_]
    cache = cache_fn(config.data.batch_size, config.data.seq_len, config.model.backbone.num_layers, config.model.backbone.seq_cell)
    return cache


def get_cache_interleave(config):
    num_seq_cell1 = config.model.backbone.num_layers // config.model.backbone.interleave_step
    cache_fn = cache_factory[config.model.backbone.seq_cell._name_]
    cache_0 = cache_fn(config.data.batch_size, config.data.seq_len, config.model.backbone.num_layers - num_seq_cell1, config.model.backbone.seq_cell)
    cache_fn = cache_factory[config.model.backbone.seq_cell1._name_]
    cache_1 = cache_fn(config.data.batch_size, config.data.seq_len, num_seq_cell1, config.model.backbone.seq_cell)
    return (cache_0, cache_1)


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="config",
)
def main(config):
    print(config)
    set_seed(1005)
    config = EasyDict(OmegaConf.to_container(config, resolve=True, throw_on_missing=True))
    val_loader = util_config.instantiate(registry=data_registry, config=config.data.val)
    val_loader_iter = iter(val_loader)
    inputs, labels, *extra_args = next(val_loader_iter)
    inputs = inputs.to("cuda", non_blocking=True)
    labels = labels.to("cuda", non_blocking=True)
    task = (util_config.instantiate(task_registry,
                                    config=config.task,
                                    model_config=config.model,
                                    device="cuda",
                                    dtype=torch.float32))
    print(task)
    task = task.to("cuda").to(torch.float32)
    torch._dynamo.reset()
    task = torch.compile(task)
    # train_ms = bench_train(inputs, labels, task)
    if config.model.backbone._name_ == "interleave":
        cache = get_cache_interleave(config)
        # context_ms = bench_context_interleave(inputs, cache, task)
        gen_ms = bench_gen_interleave(inputs[:, 0:1], config.data.seq_len, cache, task)
    else:
        cache = get_cache(config)
        # context_ms = bench_context(inputs, cache, task)
        gen_ms = bench_gen(inputs[:, 0:1], config.data.seq_len, cache, task)
    # print("the context is {:.2f}ms, and the gen is {:.2f}s".format(context_ms, gen_ms))
    print("the gen is {:.2f}s".format(gen_ms))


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
