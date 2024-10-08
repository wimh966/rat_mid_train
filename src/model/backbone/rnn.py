import torch
import torch.nn as nn
from typing import Tuple, Optional, Union, List
from .layer import layer_registry
from ...utils.registry import residual_registry
from ...utils import config as util_config


class RNNBlock(nn.Module):
    # composed of a rnn cell or hidden layer
    # there is no residual connection here
    def __init__(
        self,
        i_layer,
        rnn_cell,
        hidden_cell, # TODO: to consider layer norm here
        residual, # TODO: support dropout
        **kwargs 
    ):
        self.rnn_cell = util_config.instantiate(layer_registry, rnn_cell, **kwargs)
        self.hidden_cell = util_config.instantiate(layer_registry, hidden_cell, **kwargs)
        self.residual = util_config.instantiate(residual_registry, residual, **kwargs)

    def forward(self, input, state: Optional[Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]] = None):
        seq_out, seq_hidden = self.rnn_cell(input, state)
        hidden_out = self.hidden_cell(seq_out)
        return hidden_out, seq_hidden

    def step(
        self,
        input,
        state: Optional[Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    ):  # state should be tensor or tuple of tensors
        seq_out, seq_hidden = self.sequence_layer(input, state)
        hidden_out = self.hidden_layer(seq_out)
        return hidden_out, seq_hidden


class RNNModel(nn.Module):

    def __init__(self, config: dict = None, device: str = "cuda", dtype=torch.float32):
        """
        config:
            dropout_for_rnn: #TODO: dropout for RNN cells, requires specific consideration
            sequence_layer: lstm, gru, rnn
            hidden_layer: ffn, just simple linear layers
            return_output: if False, only returns the state
            dropout:
            init:
                post_init:
        """
        super().__init__()
        self.config = config
        self.num_blocks = self.config.num_blocks
        self.blocks = nn.ModuleList(
            [
                BasicRNNBlock(i, config, device=device, dtype=dtype)
                for i in range(self.num_layers)
            ]
        )

    def forward(
        self, inputs, states=None
    ):  # TODO: support additional kwargs in forward function
        """
        cell.forward : (input, state) -> (output, state)
        inputs : [n_batch, l_seq, d]
        """
        if states is None or len(states) != self.num_blocks:
            states = []
            for i in range(self.num_blocks):
                seq_layer = self.blocks[i].sequence_layer
                states.append(
                    seq_layer.default_state(inputs.size(0), seq_layer.d_state)
                    .to(inputs.device)
                    .to(inputs.dtype)
                )

        outputs = []
        for input in torch.unbind(inputs, dim=-2):
            output, state = self.step(input, state)
            if self.config.return_output:
                outputs.append(output)
        outputs = (
            torch.stack(outputs, dim=-2) if self.return_output else None
        )  # (B, T, H)
        return outputs, state

    def step(
        self,
        input,
        states: Union[List[Tuple[torch.Tensor, torch.Tensor]], List[torch.Tensor]],
    ):  # state should be tensor or tuple of tensors, defined already
        for i, block in enumerate(self.blocks):
            input, states[i] = block(input, states[i])
        return input, states  # return outputs, states

    # TODO: default state
    # def default_state(self, *args, **kwargs):
    #     return self.cell.default_state(*args, **kwargs)

    # @property
    # def d_state(self):
    #     """Size after converting state to a single tensor."""
    #     return self.cell.d_state

    # @property
    # def d_output(self):
    #     """Size of output."""
    #     return self.cell.d_output
