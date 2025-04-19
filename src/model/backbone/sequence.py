import torch.nn as nn
import torch
import torch.nn.functional as F
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import copy
from ...utils.registry import norm_registry, backbone_registry, layer_registry
from ...utils import config as util_config
from .basic_layer.attention import Attention
from .hybrid.pscan_rnn_full_interrope import HybridPscanRNNFullInterRoPE
from ..base import Base


# we save states as (num_layers, (state_1, state_2, state_3, ... num_of_states), B, T, D)
class SequenceBlock(nn.Module):

    def __init__(
        self,
        seq_cell,
        hidden_cell,
        **kwargs,
    ):
        super().__init__()
        if seq_cell._name_ == "interleave":
            layer_id = kwargs.get("layer_id", 0)
            if layer_id % 2 == 0:
                self.seq_layer = Attention(seq_cell.d_model, seq_cell.num_head, seq_cell.bias, seq_cell.init, seq_cell.ln, layer_id=layer_id)
            else:
                self.seq_layer = HybridPscanRNNFullInterRoPE(seq_cell.d_model, seq_cell.num_head, seq_cell.bias, seq_cell.chunk_size,
                                                             seq_cell.ngroups, seq_cell.init, layer_id=layer_id)
        elif seq_cell._name_ == "half":
            layer_id = kwargs.get("layer_id", 0)
            if layer_id < kwargs.get("num_layers", 0) // 2:
                self.seq_layer = Attention(seq_cell.d_model, seq_cell.num_head, seq_cell.bias, seq_cell.init, seq_cell.ln, layer_id=layer_id)
            else:
                self.seq_layer = HybridPscanRNNFullInterRoPE(seq_cell.d_model, seq_cell.num_head, seq_cell.bias, seq_cell.chunk_size,
                                                             seq_cell.ngroups, seq_cell.init, layer_id=layer_id)
        else: 
            self.seq_layer = util_config.instantiate(layer_registry, seq_cell, **kwargs)
        self.hidden_layer = util_config.instantiate(layer_registry, hidden_cell, **kwargs)

    def forward(self, hidden_states, cache=None, **kwargs):
        hidden_states = self.seq_layer(hidden_states, cache, **kwargs)
        hidden_states = self.hidden_layer(hidden_states)
        return hidden_states

    def step(self, hidden_states, cache=None, **kwargs):
        hidden_states = self.seq_layer.step(hidden_states, cache, **kwargs)
        hidden_states = self.hidden_layer.step(hidden_states)
        return hidden_states


@backbone_registry.register("sequence")
class SequenceBackbone(Base):

    def __init__(
        self,
        num_layers,
        d_model,
        seq_cell: dict = None,
        hidden_cell: dict = None,
        ln: str = "layernorm",
        bias: bool = False,
        dropout = 0.0,
        init: dict = None,
        **kwargs,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.d_model = d_model
        self.init = init
        self.layers = nn.ModuleList(
            [SequenceBlock(seq_cell, hidden_cell, layer_id=i, num_layers=num_layers, **kwargs) for i in range(num_layers)]
        )
        self.ln = norm_registry[ln](d_model, eps=1.0e-6)
        self.init_weights(init)

    def init_weights(self, init_config):
        for l in self.layers:
            l.seq_layer.init_weights(init_config)
            l.hidden_layer.init_weights(init_config)
        self._init_weights(self.ln)

    def forward(self, hidden_states, cache=None, **kwargs):
        for i, layer in enumerate(self.layers):
            hidden_states = layer(hidden_states, cache, **kwargs)
        hidden_states = self.ln(hidden_states)
        return hidden_states

    def step(self, hidden_states, cache=None, **kwargs):
        for i, layer in enumerate(self.layers):
            hidden_states = layer.step(hidden_states, cache, **kwargs)
        hidden_states = self.ln(hidden_states)
        return hidden_states

    def get_fsdp_policy(self, ): # fsdp1
        return {SequenceBlock}

    @property
    def d_input(self):
        return self.d_model

    @property
    def d_output(self):
        return self.d_model

    @staticmethod
    def get_ckpt_name(model_config):
        seq_cell_name = model_config.seq_cell._name_ if model_config.seq_cell._name_ not in ["interleave", "half"] else "hybrid_pscan_rnn_full_interrope"
        return (
            model_config._name_
            + "d"
            + f"{model_config.d_model}"
            + "l"
            + f"{model_config.num_layers}"
            + "-"
            + layer_registry.get(seq_cell_name).get_ckpt_name(model_config.seq_cell)
            + "-"
            + layer_registry.get(model_config.hidden_cell._name_).get_ckpt_name(model_config.hidden_cell)
        )

    def nflops(self, bs, seq_len):
        return (self.layers[0].seq_layer.nflops(bs, seq_len) + self.layers[0].hidden_layer.nflops(bs * seq_len)) * self.num_layers

    @property
    def nparams(self):
        return (self.layers[0].seq_layer.nparams + self.layers[0].hidden_layer.nparams) * self.num_layers
