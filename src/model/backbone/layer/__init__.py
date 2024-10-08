import torch.nn as nn
from .rnn.basicrnn import RNNCell, LSTMCell, GRUCell
from .rnn.torchrnn import WrapTorchRNNCell, WrapTorchGRUCell, WrapTorchLSTMCell
from .linear.customlinear import CustomLinear
from .mlp import FusedMLP


layer_registry = {
    "rnn": RNNCell,
    "gru": GRUCell,
    "lstm": LSTMCell,
    "torchrnn": WrapTorchRNNCell,
    "torchgru": WrapTorchGRUCell,
    "torchlstm": WrapTorchLSTMCell,
    "linear": CustomLinear,
    "mlp": FusedMLP,
    "empty": nn.Identity
}
