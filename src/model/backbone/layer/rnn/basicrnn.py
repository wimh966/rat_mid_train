import torch
from torch import Tensor
from torch import nn
from typing import List, Tuple, Optional
import math
from einops import rearrange
from . import RNNCellBase
from ...activation import activation_registry


class RNNCell(nn.Module, RNNCellBase):

    def __init__(
        self,
        d_input: int = 256,
        config: dict = None,
        device="cuda",
        dtype=torch.float32,
        num_chunks: int = 1,
    ):
        super().__init__()
        # always allow batch dimension first
        # d_input, d_model -> input and weight size
        # device and dtype
        self.config = config
        self.init_config = config.init
        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_input = d_input
        self.d_model = getattr(self.config, "d_model", 256)
        self._check_impl()
        self.act_fn = activation_registry.get(self.config.act_fn)
        self.num_chunks = num_chunks
        self.weight_ih = nn.Parameter(
            torch.empty((num_chunks * self.d_model, self.d_input), **factory_kwargs)
        )
        self.weight_hh = nn.Parameter(
            torch.empty((num_chunks * self.d_model, self.d_model), **factory_kwargs)
        )
        if getattr(config, "bias", None):
            self.bias_ih = nn.Parameter(
                torch.empty(num_chunks * self.d_model, **factory_kwargs)
            )
            self.bias_hh = nn.Parameter(
                torch.empty(num_chunks * self.d_model, **factory_kwargs)
            )
        else:
            self.register_parameter("bias_ih", None)
            self.register_parameter("bias_hh", None)
        self._init_weights(self.init_config)

    @torch.no_grad()
    def _check_impl(
        self,
    ):
        self.init_config.weight_init = getattr(
            self.init_config, "weight_init", "xavier"
        )
        assert self.init_config.weight_init == "xavier", NotImplementedError
        self.config.act_fn = getattr(self.config, "act_fn", "tanh")
        assert self.config.act_fn in activation_registry.keys(), NotImplementedError

    @torch.no_grad()
    def _init_weights(self, init_config) -> None:
        """initialize the weight"""
        if init_config.weight_init == "xavier":
            stdv = 1.0 / math.sqrt(self.d_model)
            for weight in self.parameters():
                nn.init.uniform_(weight, -stdv, stdv)
        else:
            raise NotImplementedError

    def default_state(self, *batch_shape, d_model):
        return torch.zeros(*batch_shape, d_model)

    def forward(self, input: Tensor, h_t_minus_1: Optional[Tensor] = None):
        if h_t_minus_1 is None:
            h_t_minus_1 = (
                self.default_state(input.size(0), self.d_model)
                .to(input.device)
                .to(input.dtype)
            )
        if getattr(self.config, "bias", False):
            h_t = self.act_fn(
                input @ self.weight_ih.T
                + h_t_minus_1 @ self.weight_hh.T
                + self.bias_hh
                + self.bias_ih
            )
        else:
            h_t = self.act_fn(input @ self.weight_ih.T + h_t_minus_1 @ self.weight_hh.T)
        return h_t, h_t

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
        d_input: int = 256,
        config: dict = None,
        device="cuda",
        dtype=torch.float32,
        num_chunks: int = 3,  # shouldn't rewrite num_chunks here as they have defined gating mechanism
    ):
        super().__init__(d_input, config, device, dtype, num_chunks)

    def default_state(self, *batch_shape, d_model):
        return torch.zeros(*batch_shape, d_model)

    def forward(self, input: Tensor, h_t_minus_1: Optional[Tensor] = None):
        if h_t_minus_1 is None:
            h_t_minus_1 = (
                self.default_state(input.size(0), self.d_model)
                .to(input.device)
                .to(input.dtype)
            )
        tmp_ih = (
            (input @ self.weight_ih.T + self.bias_ih)
            if getattr(self.config, "bias", False)
            else (input @ self.weight_ih.T)
        )
        tmp_hh = (
            (h_t_minus_1 @ self.weight_hh.T + self.bias_hh)
            if getattr(self.config, "bias", False)
            else (h_t_minus_1 @ self.weight_hh.T)
        )
        tmp_ih = tmp_ih.chunk(
            self.num_chunks, -1
        )  # hidden, relevance gate, udpate gate
        r_gate = torch.sigmoid(tmp_ih[1] + tmp_hh[1])
        u_gate = torch.sigmoid(tmp_hh[2] + tmp_hh[2])
        h_t = self.act_fn(tmp_ih[0] + r_gate * tmp_hh[0])
        h_t = (1 - u_gate) * h_t + u_gate * h_t_minus_1
        return h_t


class LSTMCell(RNNCell):

    def __init__(
        self,
        d_input: int = 256,
        config: dict = None,
        device="cuda",
        dtype=torch.float32,
        num_chunks: int = 4,  # shouldn't rewrite num_chunks here as they have defined gating mechanism
    ):
        super().__init__(d_input, config, device, dtype, num_chunks)

    def default_state(self, *batch_shape, d_model):
        return torch.zeros(*batch_shape, d_model), torch.zeros(*batch_shape, d_model)

    def forward(self, input: Tensor, states: Optional[Tuple[Tensor, Tensor]] = None):
        if states is None:
            h_t_minus_1, c_t_minus_1 = self.default_state(input.size(0), self.d_model)
            h_t_minus_1 = h_t_minus_1.to(input.device).to(input.dtype)
            c_t_minus_1 = c_t_minus_1.to(input.device).to(input.dtype)
        else:
            h_t_minus_1, c_t_minus_1 = states
        if getattr(self.config, "bias", False):
            tmp = (
                input @ self.weight_ih.T
                + self.bias_ih
                + h_t_minus_1 @ self.weight_hh.T
                + self.bias_hh
            )
        else:
            tmp = input @ self.weight_ih.T + h_t_minus_1 @ self.weight_hh.T
        tmp = tmp.chunk(
            self.num_chunks, -1
        )  # hidden, udpate gate, forget gate, output gate
        u_gate = torch.sigmoid(tmp[1])
        f_gate = torch.sigmoid(tmp[2])
        o_gate = torch.sigmoid(tmp[3])
        c_t = (
            u_gate * tmp[0] + f_gate * c_t_minus_1
        )  # I think keeping only one of the forget and output gates should be enough
        h_t = o_gate * self.act_fn(c_t)  # no relevance gate but output gate
        return h_t, (h_t, c_t)
