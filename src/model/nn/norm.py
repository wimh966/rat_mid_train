import torch
import torch.nn as nn
from einops import rearrange
from ..base import Identity
from ...utils.registry import norm_registry as registry


class RMSNorm(nn.LayerNorm):
    """Root mean square normalization layer implementation similar
    to https://pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html. 

    It normalizes the input tensor by the root mean square of the last dimension.

    Args:
        num_features: The number of features in the input tensor.
        eps: A small value to avoid division by zero.
        use_weight: Whether to use a learnable weight.
        use_bias: Whether to use a learnable bias.
        force_float32_reductions: Whether to force float32 reductions.
    """
    def __init__(self, normalized_shape, eps=1e-5, bias=False, device=None, dtype=None):
        super().__init__(normalized_shape, eps=eps, bias=bias, device=device, dtype=dtype)

    def reset_parameters(self) -> None:
        if self.elementwise_affine:
            nn.init.ones_(self.weight)

    def _rms_normalize(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, ..., S,..., D)
        # apply rms norm over the last dimension, i.e. D dimension
        in_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x.to(in_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, ..., S,..., D)
        x = self._rms_normalize(x)
        x = x * self.weight
        return x


class MultiHeadRMSNorm(RMSNorm):

    def __init__(self, num_head: int, normalized_shape, eps=1e-5, bias=False, device=None, dtype=None, keep_shape=False):
        super().__init__(normalized_shape, eps=eps, bias=bias, device=device, dtype=dtype)
        self.num_head = num_head
        assert len(self.normalized_shape) == 1, "We don't support complicated case"
        assert normalized_shape % num_head == 0
        self.keep_shape = keep_shape
        if self.keep_shape:
            self.weight = torch.nn.Parameter(self.weight.reshape(self.num_head, normalized_shape // self.num_head))

    def forward(self, x: torch.Tensor) -> torch.Tensor: # (B, S, NH * DH)
        num_head = x.shape[1]
        head_dim = x.shape[-1]
        assert num_head == self.num_head and head_dim * num_head == self.normalized_shape[0], "Wrong shape of the input"
        x = self._rms_normalize(x)
        if not self.keep_shape:
            x = rearrange(x, "b a ... h -> b ... (a h)") * self.weight
        else:
            x = torch.einsum("b a ... h, ah -> b a ... h", x, self.weight)
        return x


# get class
registry.register("layernorm", torch.nn.LayerNorm)
registry.register("identity", Identity)
registry.register("rmsnorm", RMSNorm)
registry.register("mh_rmsnorm", MultiHeadRMSNorm)
