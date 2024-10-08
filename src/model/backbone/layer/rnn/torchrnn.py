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
        d_input, 
        d_model,
        bias=True,
        num_chunks=1,
        act_fn = "tanh",
        init: dict = None,
        **kwargs,
    ) -> None:
        device = kwargs.get("device", "cuda")
        dtype = kwargs.get("dtype", torch.float32)
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(input_size=d_input, hidden_size=d_model, bias=bias, **factory_kwargs)

    def forward(self, input, state):
        hidden = super().forward(input, state)
        return hidden, hidden

    def step(self, input, state):
        return self.forward(input, state)

    def nflops(self, bs):
        return 2 * bs * self.nparams

    @property
    def nparams(
        self,
    ):
        return sum([w.numel() for w in self.parameters()])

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
        d_input, 
        d_model,
        bias=True,
        num_chunks=1,
        act_fn = "tanh",
        init: dict = None,
        **kwargs,
    ) -> None:
        device = kwargs.get("device", "cuda")
        dtype = kwargs.get("dtype", torch.float32)
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(input_size=d_input, hidden_size=d_model, bias=bias, **factory_kwargs)

    def forward(self, input, state):
        hidden = super().forward(input, state)
        return hidden, hidden

    def step(self, input, state):
        return self.forward(input, state)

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
        d_input, 
        d_model,
        bias=True,
        num_chunks=1,
        act_fn = "tanh",
        init: dict = None,
        **kwargs,
    ) -> None:
        device = kwargs.get("device", "cuda")
        dtype = kwargs.get("dtype", torch.float32)
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(input_size=d_input, hidden_size=d_model, bias=bias, **factory_kwargs)

    def forward(self, input, state):
        hidden, cell = super().forward(input, state)
        return hidden, (hidden, cell)

    def step(self, input, state):
        return self.forward(input, state)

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
