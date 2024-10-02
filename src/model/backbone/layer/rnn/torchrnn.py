import torch
import torch.nn as nn
from torch.nn import RNNCell as TorchRNNCell
from torch.nn import GRUCell as TorchGRUCell
from torch.nn import LSTMCell as TorchLSTMCell
from . import RNNCellBase


# torch cell version has fixed implementation
class WrapTorchRNNCell(TorchRNNCell, RNNCellBase):

    def __init__(
        self,
        d_input: int,
        d_model: int,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(
            input_size=d_input,
            hidden_size=d_model,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def default_state(self, *batch_shape, d_model):
        return torch.zeros(*batch_shape, d_model)

    def forward(self, input, state):
        hidden = super().forward(input, state)
        return hidden, hidden

    @property
    def d_state(
        self,
    ):
        return self.hidden_size

    @property
    def d_input(
        self,
    ):
        return self.input_size

    @property
    def d_output(
        self,
    ):
        return self.hidden_size


class WrapTorchGRUCell(TorchGRUCell, RNNCellBase):
    def __init__(
        self,
        d_input: int,
        d_model: int,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(
            input_size=d_input,
            hidden_size=d_model,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def default_state(self, *batch_shape, d_model):
        return torch.zeros(*batch_shape, d_model)

    def forward(self, input, state):
        hidden = super().forward(input, state)
        return hidden, hidden

    @property
    def d_state(
        self,
    ):
        return self.hidden_size

    @property
    def d_input(
        self,
    ):
        return self.input_size

    @property
    def d_output(
        self,
    ):
        return self.hidden_size


class WrapTorchLSTMCell(TorchLSTMCell, RNNCellBase):

    def __init__(
        self,
        d_input: int,
        d_model: int,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(
            input_size=d_input,
            hidden_size=d_model,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def default_state(self, *batch_shape, d_model):
        return torch.zeros(*batch_shape, d_model), torch.zeros(*batch_shape, d_model)

    def forward(self, input, state):
        hidden, cell = super().forward(input, state)
        return hidden, (hidden, cell)

    @property
    def d_state(
        self,
    ):
        return self.hidden_size

    @property
    def d_input(
        self,
    ):
        return self.input_size

    @property
    def d_output(
        self,
    ):
        return self.hidden_size
