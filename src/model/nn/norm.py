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
    """Multi-head version of the RMSNorm layer.
    It normalizes the last dimension of the input tensor by the root mean square.

    The input is assumed to have the shape (B, Nh, S, DH), where:
    B: batch size
    S: sequence length
    NH: number of heads
    DH: head dimension

    The normalization is applied over the last dimension (DH) of the input tensor.
    Weights and biases are applied after the normalization.

    Args:
        num_heads: The number of heads.
        head_dim: The head dimension.
        eps: A small value to avoid division by zero.
    Returns:
        The normalized tensor with the shape (B, S, NH * DH).    
    """
    def __init__(
        self, num_head: int, normalized_shape, eps=1e-5, bias=False, device=None, dtype=None):
        super().__init__(normalized_shape, eps=eps, bias=bias, device=device, dtype=dtype)
        self.num_head = num_head

    def forward(
        self,
        x: torch.Tensor, # (B, S, NH, DH)
    ) -> torch.Tensor: # (B, S, NH * DH)
        num_head = x.shape[1]
        head_dim = x.shape[-1]
        assert num_head == self.num_head and head_dim * num_head == self.weight.shape[-1], "Wrong shape of the input"
        x = self._rms_normalize(x)
        x = rearrange(x, "b a l h -> b l (a h)") * self.weight
        return x


# get class
registry.register("layernorm", torch.nn.LayerNorm)
# registry.register("rmsnorm", torch.nn.RMSNorm)
registry.register("identity", Identity)
registry.register("rmsnorm", RMSNorm)
registry.register("mh_rmsnorm", MultiHeadRMSNorm)
