import torch
from torch import Tensor
from torch import nn
from typing import List, Tuple, Optional
import math
from . import RNNCellBase
from .....utils.registry import activation_registry


class RNNCell(RNNCellBase):

    def __init__(
        self,
        d_input, 
        d_model,
        bias=True,
        num_chunks=1,
        act_fn = "tanh",
        init: dict = None,
        **kwargs,
    ):
        super().__init__()
        device = kwargs.get("device", "cuda")
        dtype = kwargs.get("dtype", torch.float32)
        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_input = d_input
        self.d_model = d_model
        self.num_chunks = num_chunks
        self.ih_linear = nn.Linear(self.d_input, num_chunks * self.d_model, bias, **factory_kwargs)
        self.hh_linear = nn.Linear(self.d_model, num_chunks * self.d_model, bias, **factory_kwargs)
        self.act_fn = activation_registry.get(act_fn)
        self._init_weights(init)

    @torch.no_grad()
    def _init_weights(self, init_config) -> None:
        """initialize the weight"""
        if init_config._name_ == "xavier":
            stdv = 1.0 / math.sqrt(self.d_model)
            for weight in self.parameters(): # both weight and bias 
                nn.init.uniform_(weight, -stdv, stdv)
        else:
            raise NotImplementedError

    def forward(self, input: Tensor, state: Optional[Tensor] = None):
        if state is None:
            state = torch.zeros(input.size(0), self.d_model).to(input.device).to(input.dtype)
        h_t = self.act_fn(self.ih_linear(input) + self.hh_linear(state))
        return h_t, h_t

    def forward(self, input: Tensor, state: Optional[Tensor] = None):
        if state is None:
            state = torch.zeros(input.size(0), self.d_model).to(input.device).to(input.dtype)
        h_t = self.act_fn(self.ih_linear(input) + self.hh_linear(state))
        return h_t, h_t # return output and hidden state

    def step(self, input: Tensor, state: Optional[Tensor] = None):
        return self.forward(input, state)

    def nflops(self, bs):
        return 2 * bs * self.d_input * self.num_chunks * self.d_model + 2 * bs * self.d_model * self.num_chunks * self.d_model

    @property
    def nparams(
        self,
    ):
        return self.d_input * self.num_chunks * self.d_model + self.d_model * self.num_chunks * self.d_model

    @property
    def d_state(
        self,
    ):
        return self.d_model

    @property
    def d_input(
        self,
    ):
        return self.d_input

    @property
    def d_output(
        self,
    ):
        return self.d_model


class GRUCell(RNNCell):

    def __init__(
        self,
        **kwargs
    ):
        super().__init__(**kwargs)

    def forward(self, input: Tensor, state: Optional[Tensor] = None):
        if state is None:
            state = torch.zeros(input.size(0), self.d_model).to(input.device).to(input.dtype)
        ih, ir_gate, if_gate = self.ih_linear(input).chunk(self.num_chunks, -1)
        hh, hr_gate, hf_gate = self.hh_linear(state).chunk(self.num_chunks, -1)

        r_gate = torch.sigmoid(ir_gate + hr_gate)
        f_gate = torch.sigmoid(if_gate + hf_gate)
        h_t = self.act_fn(ih + r_gate * hh)
        h_t = f_gate * state + (1 - f_gate) * h_t
        return h_t, h_t


    def step(self, input: Tensor, state: Optional[Tensor] = None):
        return self.forward(input, state)


class LSTMCell(RNNCell):

    def __init__(
        self,
        **kwargs
    ):
        super().__init__(**kwargs)

    def forward(self, input: Tensor, state: Optional[Tuple[Tensor, Tensor]] = None):
        if state is None:
            pre_h = torch.zeros(input.size(0), self.d_model).to(input.device).to(input.dtype)
            pre_c = torch.zeros(input.size(0), self.d_model).to(input.device).to(input.dtype)
        else:
            pre_h, pre_c = state
        ih, iu_gate, if_gate, io_gate = self.ih_linear(input).chunk(self.num_chunks, -1)
        hh, hu_gate, hf_gate, ho_gate = self.hh_linear(pre_h).chunk(self.num_chunks, -1)
        u_gate = torch.sigmoid(iu_gate + hu_gate)
        f_gate = torch.sigmoid(if_gate + hf_gate)
        o_gate = torch.sigmoid(io_gate + ho_gate)
        c_t = u_gate * self.act_fn(hh + ih) + f_gate * pre_c
        h_t = o_gate * self.act_fn(c_t)
        return h_t, (h_t, c_t) # output, and state

    def step(self, input: Tensor, state: Optional[Tuple[Tensor, Tensor]] = None):
        return self.forward(input, state)