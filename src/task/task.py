"""Implements Task interface, which consists of embedding + backbone + head, and loss/metrics."""

import torch
from typing import Optional, List, Tuple
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from omegaconf import ListConfig
from ..utils import config as util_config
from ..utils.registry import (
    task_registry,
    backbone_registry,
    head_registry,
    embedding_registry,
    metric_registry,
)
from ..model.embedding.embedding import BaseEmbedding
from ..model.backbone.basebackbone import BaseBackbone
from ..model.head.head import BaseHead


@task_registry.register("base")
class BaseTask(nn.Module):
    """Abstract class for all task.

    This class takes care of:
    - loss function
    - arbitrary metrics
    - (optional) encoder module that interfaces with dataset (inputs) and model
    - (optional) decoder module that interfaces with dataset (targets) and model
    """

    embedding: BaseEmbedding
    head: BaseHead
    backbone: BaseBackbone

    def __init__(
        self,
        model_config=None,
        loss=None,
        metric_names=[],
        **kwargs,  # device and dtype
    ):
        super().__init__()
        self.model_config = model_config
        self.loss = util_config.instantiate(
            metric_registry, loss, partial=True
        )  # just a function here without any invokation
        self.metric_funcs = [
            util_config.instantiate(metric_registry, m, partial=True)
            for m in metric_names
        ]
        self.embedding = util_config.instantiate(
            embedding_registry, self.model_config.embedding, **kwargs
        )
        self.backbone = util_config.instantiate(
            backbone_registry, self.model_config.backbone, **kwargs
        )
        self.head = util_config.instantiate(
            head_registry, self.model_config.head, **kwargs
        )

    @property
    def nparams(
        self,
    ):
        return self.embedding.nparams
        # + self.backbone.nparams + self.head.nparams

    def nflops(
        self,
    ):
        return self.embedding.nflops() + self.backbone.nflops() + self.head.nflops()

    # TODO: only tested cross_entropy
    def get_loss(self, prediction=None, labels=None):
        return self.loss(prediction, labels)

    # TODO: support get_metrics

    def forward(self, inputs, **kwargs):
        pass

    @staticmethod
    def get_ckpt_name(task_config, model_config):
        embedding_name = model_config.embedding._name_
        backbone_name = model_config.backbone._name_
        head_name = model_config.head._name_
        return (
            f"task{task_config._name_}"
            + "-"
            + embedding_name
            + embedding_registry.get(embedding_name).get_ckpt_name(
                model_config.embedding
            )
            + "-"
            + backbone_name
            + backbone_registry.get(backbone_name).get_ckpt_name(model_config.backbone)
            + "-"
            + head_name
            + head_registry.get(head_name).get_ckpt_name(model_config.head)
        )

    def print_info(
        self,
    ):
        pass


@task_registry.register("lm")
class LMTask(BaseTask):

    def __init__(
        self,
        model_config=None,
        loss=None,
        metric_names=[],
        **kwargs,  # might be something like device and dtype to initialize model
    ):
        super().__init__(model_config, loss, metric_names, **kwargs)
        self.tie_embedding = kwargs.get("tie_embedding", False)
        if self.tie_embedding:
            assert hasattr(self.head, "vocab_head") and hasattr(
                self.embedding, "vocab_embedding"
            )
            assert self.head.d_output == self.embedding.d_input
            self.head.vocab_head.weight = self.embedding.vocab_embedding.weight

    def forward(
        self, input_ids: torch.LongTensor = None, seq_start=0, return_state=False
    ):
        embedding_out, kwargs = self.embedding(
            input_ids, seq_start
        )  # transfer something like rotary embedding
        backbone_out, states = self.backbone(
            embedding_out, return_state=return_state, **kwargs
        )
        final_out = self.head(backbone_out)
        return final_out, states

    @property
    def nparams(
        self,
    ):
        if self.tie_embedding:
            return (
                self.embedding.nparams
                + self.backbone.nparams
                + self.head.nparams
                - self.head.vocab_head.weight.numel()
            )
        return self.embedding.nparams + self.backbone.nparams + self.head.nparams

    def nflops(self, bs, seq_len):
        return self.embedding.nflops(bs, seq_len) + self.backbone.nflops(bs, seq_len) + self.head.nflops(bs, seq_len)

    def step(
        self,
        input_ids: torch.LongTensor = None,
        states: torch.Tensor = None,
        seq_start=0,
    ):  # TODO: constrain the shape of input_ids?
        embedding_out, *kwargs = self.embedding.step(input_ids, seq_start)
        backbone_out, states = self.backbone.step(embedding_out, states=states, **kwargs)
        final_out = self.head(backbone_out)
        return final_out, states
