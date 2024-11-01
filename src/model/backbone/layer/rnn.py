import torch.nn as nn
import torch
from typing import Union, List, Tuple
from ....utils.registry import layer_registry, norm_registry, residual_registry
from ...base import Base

name2module = {
    "rnn": torch.nn.RNN,
    "gru": torch.nn.GRU,
    "lstm": torch.nn.LSTM,
}


@layer_registry.register("torchrnn")
class TorchRNN(Base):

    torch_rnn: Union[torch.nn.RNN, torch.nn.GRU, torch.nn.LSTM]

    def __init__(
        self,
        cell_type,
        d_model,
        bias,
        rnn_drop=0.0,
        ln: str = "layernorm",
        residual="identity",
        init: dict = None,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        self.torch_rnn = name2module.get(cell_type)(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=1,
            bias=bias,
            batch_first=True,
            dropout=rnn_drop,
            bidirectional=False,
            **factory_kwargs,
        )

        self.ln = norm_registry[ln](d_model)  # only support pre-normalization here
        assert residual in ["identity", "residual"]  # either identity or residual
        self.residual = residual_registry[residual]()
        self.apply(lambda module: self._init_weights(module=module, init_config=init))

    def forward(self, input: torch.Tensor, return_state=False, **kwargs):
        shortcut = input
        input = self.ln(input)
        input, state = self.torch_rnn(input)
        return self.residual(input, shortcut), self.postprocess_state(state) if return_state else None

    def preprocess_state(self, state): # (num_states, ...), make it into ((1, ...),)
        state = torch.unbind(state, dim=0)
        if len(state) == 1:
            rnn_state = state[0].unsqueeze(0)
        else:
            rnn_state = [x.unsqueeze(0) for x in state]
        return rnn_state

    def postprocess_state(self, rnn_state): # ((1, ...), ) make it into (num_states, ...)
        if isinstance(rnn_state, Tuple):
            state = [x.squeeze(0) for x in rnn_state]
        else:
            state = [rnn_state.squeeze(0)]
        return torch.stack(state)

    def step(
        self,
        input: torch.Tensor,  # (B, 1, D)
        state: torch.Tensor,
    ):
        shortcut = input
        input = self.ln(input)
        rnn_state = self.preprocess_state(state)
        input, new_rnn_state = self.torch_rnn(input, rnn_state)
        new_state = self.postprocess_state(new_rnn_state)
        return self.residual(input, shortcut), new_state

    @property
    def nparams(
        self,
    ):
        return sum([w.numel() for w in self.torch_rnn.parameters()])

    def nflops(self, bs):
        return 2 * bs * self.nparams

    @staticmethod
    def get_ckpt_name(model_config):
        return model_config._name_ + f"{model_config.cell_type}"
