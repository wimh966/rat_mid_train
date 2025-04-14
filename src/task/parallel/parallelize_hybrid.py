# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# This file applies the PT-D parallelisms (except pipeline parallelism) and various
# training techniques (e.g. activation checkpointing and compile) to the Llama model.

import torch
import torch.nn as nn
from torch.distributed._composable.replicate import replicate


from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    parallelize_module,
    PrepareModuleInput,
    PrepareModuleOutput,
    RowwiseParallel,
    SequenceParallel,
)
from .parallel_dims import ParallelDims
from ...utils.registry import paralleltask_registry


@paralleltask_registry.register("parallelize_hybrid")
def parallelize_attention(
    model: nn.Module,
    world_mesh: DeviceMesh,
    parallel_dims: ParallelDims,
    job_config, # distributed config in self.cofig.trainer
):
    """
    Apply tensor parallelism, activation checkpointing, torch.compile, and data
    parallelism to the model.

    NOTE: The passed-in model preferably should be on meta device. Otherwise,
    the model must fit on GPU or CPU memory.
    """

    if parallel_dims.tp_enabled:
        apply_tp(
            model,
            world_mesh["tp"],
            loss_parallel=parallel_dims.loss_parallel_enabled,
        )

    # turn on per-TransformerBlock compile after AC wrapping and before FSDP
    if job_config.torch_compile:
        apply_compile(model)

    if parallel_dims.dp_shard_enabled:
        if parallel_dims.dp_replicate_enabled:
            dp_mesh_dim_names = ("dp_replicate", "dp_shard")
        else:
            dp_mesh_dim_names = ("dp_shard",)

        apply_fsdp(
            model,
            world_mesh[tuple(dp_mesh_dim_names)],
            cpu_offload=job_config.enable_cpu_offload, # False
            reshard_after_forward_policy=job_config.fsdp_reshard_after_forward,
        )

        if parallel_dims.dp_replicate_enabled:
            print("Applied HSDP to the model")
        else:
            print("Applied FSDP to the model")

    elif parallel_dims.dp_replicate_enabled:
        if world_mesh.ndim > 1:
            raise RuntimeError("DDP has not supported > 1D parallelism")
        apply_ddp(
            model,
            world_mesh,
            enable_compile=job_config.torch_compile,
            enable_compiled_autograd=job_config.enable_compiled_autograd,
        )

    return model


def apply_tp(
    model: nn.Module,
    tp_mesh: DeviceMesh,
    loss_parallel: bool,
):
    """Apply tensor parallelism."""
    # 1. Parallelize the embedding and shard its outputs (which are the first
    # transformer block's inputs)
    # 2. Parallelize the root norm layer over the sequence dim
    # 3. Parallelize the final linear output layer
    parallelize_module(
        model,
        tp_mesh,
        {
            "embedding.wte": RowwiseParallel(
                input_layouts=Replicate(),
                output_layouts=Shard(1),
            ),
            "backbone.ln": SequenceParallel(),
            "head.lm_head": ColwiseParallel(
                input_layouts=Shard(1),
                output_layouts=Replicate(),
            ),
            "embedding.wpe.ab_wpe": RowwiseParallel(
                input_layouts=Replicate(),
                output_layouts=Shard(0),
            )
        },
    )
    model.head.lm_head.weight = model.embedding.wte.weight
    rowwise_parallel, colwise_parallel, prepare_module_input = (
        RowwiseParallel,
        ColwiseParallel,
        PrepareModuleInput,
    )

    # Apply tensor + sequence parallelism to every transformer block
    # NOTE: At the cost of model code change, we can accelerate Sequence Parallel
    #       by folding (and unfolding) the batch dimension and the sequence dimension.
    #       Examples can be found at https://github.com/pytorch/torchtitan/pull/437
    for layer_id, transformer_block in model.backbone.layers.named_children():
        layer_plan = {
            "seq_norm": SequenceParallel(),
            "seq_layer": prepare_module_input(
                input_layouts=(Shard(1), None),
                desired_input_layouts=(Replicate(), None),
            ),
            "seq_layer.x_proj": colwise_parallel(),
            "seq_layer.fgate_proj": colwise_parallel(),
            "seq_layer.ogate_proj": colwise_parallel(),
            "seq_layer.qk_proj": colwise_parallel(input_layouts=Replicate(), output_layouts=Replicate()),
            "seq_layer.out_proj": rowwise_parallel(output_layouts=Shard(1)),
            "hidden_norm": SequenceParallel(),
            "hidden_layer": prepare_module_input(
                input_layouts=(Shard(1),),
                desired_input_layouts=(Replicate(),),
            ),
            "hidden_layer.fc1": colwise_parallel(),
            "hidden_layer.fc2": rowwise_parallel(output_layouts=Shard(1)),
        }
        parallelize_module(
            module=transformer_block,
            device_mesh=tp_mesh,
            parallelize_plan=layer_plan,
        )
    print(f"Applied Tensor Parallelism to the model")


def apply_compile(model: nn.Module):
    # """
    # Apply torch.compile to each TransformerBlock, which makes compilation efficient due to
    # repeated structure. Alternatively one can compile the whole model (after applying DP).
    # """
    # for layer_id, transformer_block in model.backbone.layers.named_children():
    #     transformer_block = torch.compile(transformer_block)
    #     model.backbone.layers.register_module(layer_id, transformer_block)

    # print("Compiling each TransformerBlock with torch.compile")
    return torch.compile(model)


def apply_fsdp(
    model: nn.Module,
    dp_mesh: DeviceMesh,
    cpu_offload: bool = False,
    reshard_after_forward_policy: str = "default",
):
    """
    Apply data parallelism (via FSDP2) to the model.

    Args:
        model (nn.Module): The model to apply data parallelism to.
        dp_mesh (DeviceMesh): The device mesh to use for data parallelism.
        # param_dtype (torch.dtype): The data type to use for model parameters.
        # reduce_dtype (torch.dtype): The data type to use for reduction operations.
        # pp_enabled (bool): Whether pipeline parallelism is enabled.
        cpu_offload (bool, optional): Whether to offload model parameters to CPU. Defaults to False.
        reshard_after_forward_policy (str, optional): The policy to use for resharding after forward pass. Defaults to "default".
            Other options: "never", "always".
            - "default" applies default resharding behavior, implementing "smart defaults" for known optimal scenarios.
            - "always" will enable `reshard_after_forward` for all forward passes.
            - "never" will disable `reshard_after_forward` for all forward passes.

    """
    fsdp_config = {"mesh": dp_mesh}
    if cpu_offload:
        fsdp_config["offload_policy"] = CPUOffloadPolicy()

    for layer_id, transformer_block in model.backbone.layers.named_children():
        if reshard_after_forward_policy == "always":
            reshard_after_forward = True
        elif reshard_after_forward_policy == "never":
            reshard_after_forward = False
        elif reshard_after_forward_policy == "default":
            # As an optimization, do not reshard after forward for the last
            # transformer block since FSDP would prefetch it immediately
            reshard_after_forward = int(layer_id) < len(model.backbone.layers) - 1
        else:
            raise ValueError(f"Invalid reshard_after_forward_policy: {reshard_after_forward_policy}.")
        fully_shard(
            transformer_block,
            **fsdp_config,
            reshard_after_forward=reshard_after_forward,
        )
    fully_shard(model, **fsdp_config, reshard_after_forward=True)


def apply_ddp(
    model: nn.Module,
    dp_mesh: DeviceMesh,
    enable_compile: bool,
    enable_compiled_autograd: bool,
):
    if enable_compile:
        if enable_compiled_autograd:
            torch._dynamo.config.optimize_ddp = (
                "python_reducer_without_compiled_forward"
            )
        else:
            torch._dynamo.config.optimize_ddp = "ddp_optimizer"

    replicate(model, device_mesh=dp_mesh, bucket_cap_mb=100)

    print("Applied DDP to the model")