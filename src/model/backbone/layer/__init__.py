from .attention import Attention
from .mlp import FFN
from .rnn import TorchRNN
from ...base import Identity
from ....utils.registry import layer_registry
layer_registry.register("identity", Identity)