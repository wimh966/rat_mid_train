"""A fast version of transformer with flash attention and transformer engine"""

"""Backbone should have d_input and d_output (to be defined)"""
"""I didn't put all the componenets of the model on cuda and in right type. But finally, after constructing the whole model, we will make them in the right dtype and device"""
import torch.nn as nn
import torch
import torch.nn.functional as F
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from .layer import layer_registry
from ...utils.registry import norm_registry, backbone_registry
from ...utils import config as util_config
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
        self.seq_layer = util_config.instantiate(layer_registry, seq_cell, **kwargs)
        self.hidden_layer = util_config.instantiate(
            layer_registry, hidden_cell, **kwargs
        )

    def forward(
        self,
        hidden_states,
        return_state=False,
        **kwargs,  # rotary pos embedding
    ):
        hidden_states, state = self.seq_layer(hidden_states, return_state, **kwargs)
        hidden_states = self.hidden_layer(hidden_states)
        return hidden_states, state if return_state else None

    def step(self, hidden_states, state=None, **kwargs):
        hidden_states, new_state = self.seq_layer.step(hidden_states, state, **kwargs)
        hidden_states = self.hidden_layer(hidden_states)
        return hidden_states, new_state


@backbone_registry.register("sequence")
class SequenceBackbone(Base):

    def __init__(
        self,
        num_layers,
        d_model,
        seq_cell: dict = None,
        hidden_cell: dict = None,
        bias=True,
        residual: str = "residual",
        ln: str = "layernorm",
        init: dict = None,
        dropout=0.0,
        **kwargs,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.d_model = d_model
        self.init = init
        self.layers = nn.ModuleList(
            [SequenceBlock(seq_cell, hidden_cell, **kwargs) for i in range(num_layers)]
        )
        self.ln_f = norm_registry[ln](d_model)
        self._init_weights(self.ln_f, init)

    def forward(
        self,
        hidden_states,
        return_state=False,
        **kwargs,
    ):
        state_list = []
        for layer in self.layers:
            hidden_states, state = layer(hidden_states, return_state=return_state, **kwargs)
            if return_state:
                state_list.append(state)
        hidden_states = self.ln_f(hidden_states)
        return hidden_states, torch.stack(state_list) if return_state else None

    def step(self, hidden_states, state=None, **kwargs):
        new_state_list = []
        for i, layer in enumerate(self.layers):
            hidden_states, new_state = layer.step(hidden_states, state[i], **kwargs)
            new_state_list.append(new_state)
        hidden_states = self.ln_f(hidden_states)
        return hidden_states, torch.stack(new_state_list)

    @property
    def d_input(self):
        return self.d_model

    @property
    def d_output(self):
        return self.d_model

    @staticmethod
    def get_ckpt_name(model_config):
        return (
            model_config._name_
            + "d"
            + f"{model_config.d_model}"
            + "l"
            + f"{model_config.num_layers}"
            + "-"
            + layer_registry.get(model_config.seq_cell._name_).get_ckpt_name(
                model_config.seq_cell
            )
            + "-"
            + layer_registry.get(model_config.hidden_cell._name_).get_ckpt_name(
                model_config.hidden_cell
            )
        )

    def nflops(self, bs, seq_len):
        return (
            self.layers[0].seq_layer.nflops(bs, seq_len)
            + self.layers[0].hidden_layer.nflops(bs * seq_len)
        ) * self.num_layers

    @property
    def nparams(
        self,
    ):
        return (
            self.layers[0].seq_layer.nparams + self.layers[0].hidden_layer.nparams
        ) * self.num_layers
