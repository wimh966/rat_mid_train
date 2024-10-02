import torch
import torch.nn as nn
from typing import Tuple, Optional, Union, List
from ..layer import layer_registry
from ..norm import norm_registry
from ..residual import residual_registry


class BasicRNNBlock(nn.Module):
    # composed of a sequence layer + hidden layer + residual connection
    def __init__(
        self, i_layer=-1, config: dict = None, device: str = "cuda", dtype=torch.float32
    ):
        self.config = config
        self.sequence_layer = layer_registry.get(self.config.sequence_layer.name)(
            **self.config.sequence_layer.kwargs, device=device, dtype=dtype
        )
        self.hidden_layer = layer_registry.get(self.config.hidden_layer.name)(
            **self.config.sequence_layer.kwargs, device=device, dtype=dtype
        )
        self.residual = (
            residual_registry.get(self.config.residual.name)(
                i_layer,
                self.sequence_layer.d_input,
                self.sequence_layer.d_output,
                **self.config.residual.kwargs
            )
            .to(device)
            .to(dtype)
        )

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

    def _check_args(
        self,
    ):
        assert self.config.sequence_layer.name in ["gru", "lstm", "rnn"]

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
