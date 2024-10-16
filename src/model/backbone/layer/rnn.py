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
class TorchRNN(Base): # TODO: dropout in the output?

    torch_rnn: Union[torch.nn.RNN, torch.nn.GRU, torch.nn.LSTM]
    def __init__(self, cell_type, d_model, bias, rnn_drop, ln: str="layernorm", residual="identity", init: dict=None, **kwargs):
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        self.torch_rnn = name2module.get(cell_type)(input_size=d_model, hidden_size=d_model, num_layers=1,
                                                  bias=bias, batch_first=True, dropout=rnn_drop,
                                                  bidirectional=False, **factory_kwargs)

        self.ln = norm_registry[ln](d_model) # only support pre-normalization here
        assert residual in ["identity", "residual"] # either identity or residual
        self.residual = residual_registry[residual] 
        self.apply(
            lambda module: self._init_weights(module=module, init_config=init)
        )

    def forward(self, input, return_state=False, **kwargs):
        shortcut = input
        input = self.ln(input)
        input, state = self.torch_rnn(input) # torch rnn here returns you $
        if not isinstance(state, Tuple):
            state = [state]
        return self.residual(input, shortcut), torch.stack(state) if return_state is True else None

    def step(self,
             input: torch.Tensor, # (B, 1, D)
             state: Union[List[Tuple[torch.Tensor, torch.Tensor]], List[torch.Tensor]]):
        shortcut = input
        input = self.ln(input)
        state = torch.unbind(state, dim=0)
        if len(state) == 1:
            state = state[0]
        input, new_state = self.torch_rnn(input, state)
        if not isinstance(state, Tuple):
            new_state = [new_state]
        return self.residual(input, shortcut), torch.stack(new_state)

    @property
    def nparams(self, ):
        return sum([w.numel() for w in self.torch_rnn.parameters()])

    def nflops(self, bs):
        return 2 * bs * self.nparams

    @staticmethod
    def get_ckpt_name(model_config):
        return (
            model_config._name_
            + f"{model_config.cell_type}"
            )