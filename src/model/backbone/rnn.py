import torch
import torch.nn as nn
from typing import Tuple, Optional, Union, List
from .layer import layer_registry
from .basebackbone import BaseBackbone
from ...utils.registry import backbone_registry
from ...utils import config as util_config


name2module = {
    "rnn": torch.nn.RNN,
    "gru": torch.nn.GRU,
    "lstm": torch.nn.LSTM
}

# class RNNBlock(nn.Module):
#     # composed of a rnn cell or hidden layer
#     # there is no residual connection here
#     def __init__(
#         self,
#         i_layer,
#         rnn_cell,
#         hidden_cell, # TODO: to consider layer norm here
#         residual, # TODO: support dropout
#         **kwargs 
#     ):
#         self.rnn_cell = util_config.instantiate(layer_registry, rnn_cell, **kwargs)
#         self.hidden_cell = util_config.instantiate(layer_registry, hidden_cell, **kwargs)
#         self.residual = util_config.instantiate(residual_registry, residual, **kwargs)

#     def forward(self, input, state: Optional[Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]] = None):
#         seq_out, seq_hidden = self.rnn_cell(input, state)
#         hidden_out = self.hidden_cell(seq_out)
#         return hidden_out, seq_hidden

#     def step(
#         self,
#         input,
#         state: Optional[Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
#     ):  # state should be tensor or tuple of tensors
#         seq_out, seq_hidden = self.sequence_layer(input, state)
#         hidden_out = self.hidden_layer(seq_out)
#         return hidden_out, seq_hidden


@backbone_registry.register("torchrnn")
class TorchRNNModel(BaseBackbone):

    def __init__(self, 
                 cell_type,
                 d_model,
                 num_layers,
                 batch_first=True,
                 bias=True,
                 hidden_drop=0.0,
                 init: dict=None,
                 **kwargs):
        super().__init__()
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        self.num_layers = num_layers
        self.d_model = d_model
        self.init = init
        self.rnn = name2module.get(cell_type)(input_size=d_model, hidden_size=d_model, num_layers=num_layers,
                                              bias=bias, batch_first=batch_first, dropout=hidden_drop,
                                              bidirectional=False, **factory_kwargs)

        self.apply(
            lambda module: self._init_weights(module=module, init_config=init)
        )

    @torch.no_grad()
    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)

    def forward(
        self, input, return_state=False, **kwargs,
    ):
        output, state = self.rnn(input, state) 
        return output, state if return_state else None

    def step(
        self,
        input,
        state: Union[List[Tuple[torch.Tensor, torch.Tensor]], List[torch.Tensor]],
    ):  # state should be tensor or tuple of tensors, defined already
        output, new_state = self.rnn(input, state)
        return output, new_state

    @property
    def d_input(self):
        return self.d_model

    @property
    def d_output(self):
        return self.d_model

    @property
    def nparams(
        self,
    ):
        return sum([w.numel() for w in self.parameters()])

    # flops shouldn't be marked as a property
    def nflops(
        self, bs, seq
    ):
        2 * bs * seq * self.nparams

    @staticmethod
    def get_ckpt_name(model_config):
        return (
            "h"
            + f"{model_config.d_model}"
            + "cell" + f"{model_config.cell_type}"
            + "l" + f"{model_config.num_layers}"
        )
