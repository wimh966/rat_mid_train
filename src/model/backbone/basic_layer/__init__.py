from .mlp import FFN
from .attention import Attention
from .mlp_tp import FFNTP
from .attention_tp import AttentionTP
from .attention_mid import AttentionMid
from .attention_mid2 import AttentionMid2
from ...base import Identity
from ....utils.registry import layer_registry
layer_registry.register("identity", Identity)