import torch.nn as nn
# from .rnn.basicrnn import RNNCell, LSTMCell, GRUCell
# from .rnn.torchrnn import WrapTorchRNNCell, WrapTorchGRUCell, WrapTorchLSTMCell
from .linear.customlinear import CustomLinear
from .mlp import FusedMLP


class DummyLayer:
    def __init__(self, *args, **kwargs):
        pass

    def forward(self, *args, **kwargs):
        return args, kwargs


# layer_registry = {
#     "rnn": RNNCell,
#     "gru": GRUCell,
#     "lstm": LSTMCell,
#     "torchrnn": WrapTorchRNNCell,
#     "torchgru": WrapTorchGRUCell,
#     "torchlstm": WrapTorchLSTMCell,
#     "linear": CustomLinear,
#     "mlp": FusedMLP,
#     "dummy": DummyLayer,
# }
