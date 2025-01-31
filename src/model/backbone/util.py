import torch
import torch.nn as nn
from einops import repeat, rearrange


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin): # cos and sin has been taken out based on the position ids
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def segsum(x: torch.Tensor, y: torch.Tensor=None):  # produce sum in the manner (], the first axis indicates the end point!
    T = x.shape[-1]
    x = repeat(x, "... t -> ... t e", e=T)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    if y is not None: # used in mLSTM
        x_segsum = x_segsum + y.unsqueeze(dim=-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
    return x_segsum


class OffsetScale(nn.Module):

    def __init__(self, dim, expand_head=1):
        super().__init__()
        self.dim = dim
        self.expand_head = expand_head
        self.gamma = nn.Parameter(torch.ones(expand_head, dim))
        self.beta = nn.Parameter(torch.zeros(expand_head, dim))
        nn.init.normal_(self.gamma, std=0.02)

    def __repr__(self):
        return f"{self.__class__.__name__}(dim={self.dim}, expand_head={self.expand_head}, gamma={self.gamma.shape}, beta={self.beta.shape})"

    def forward(self, x) -> torch.Tensor: # (b l h)
        out = torch.einsum("b l h, a h -> b l a h", x, self.gamma) + self.beta
        return rearrange(out, "b l a h -> b a l h")


class MultiHeadExpand(nn.Module):

    def __init__(self, num_head=1, dim=1, expand_dim=1, shared=True):
        super().__init__()
        self.dim = dim
        self.expand_dim = expand_dim
        self.shared = shared
        if self.shared:
            self.gamma = nn.Parameter(torch.ones(num_head, expand_dim))
        else:
            self.gamma = nn.Parameter(torch.ones(num_head, expand_dim, dim))
        #self.beta = nn.Parameter(torch.zeros(num_head, expand_dim))
        nn.init.normal_(self.gamma, std=0.02)

    def __repr__(self):
        return f"{self.__class__.__name__}(dim={self.dim}, expand_head={self.expand_dim}, gamma={self.gamma.shape})"

    def forward(self, x) -> torch.Tensor: # (b a c l h)
        if self.shared:
            out = torch.einsum("b a c l p, a h -> b a c l h p", x, self.gamma) # + self.beta.unsqueeze(2).unsqueeze(3).unsqueeze(-1)
        else:
            out = torch.einsum("b a c l p, a h p -> b a c l h p", x, self.gamma)
        return out


class MultiHeadReduce(nn.Module):

    def __init__(self, num_head=1, dim=1, expand_dim=1, shared=True):
        super().__init__()
        self.dim = dim
        self.expand_dim = expand_dim
        self.shared = shared
        if self.shared:
            self.gamma = nn.Parameter(torch.ones(num_head, expand_dim))
        else:
            self.gamma = nn.Parameter(torch.ones(num_head, expand_dim, dim))
        # self.beta = nn.Parameter(torch.zeros(num_head, expand_dim))
        nn.init.normal_(self.gamma, std=0.02)

    def __repr__(self):
        return f"{self.__class__.__name__}(dim={self.dim}, expand_head={self.expand_dim}, gamma={self.gamma.shape})"

    def forward(self, x) -> torch.Tensor: # (b a c l h p)
        if self.shared:
            out = torch.einsum("b a c l h p, a h -> b a c l p", x, self.gamma) # + self.beta.unsqueeze(2).unsqueeze(3).unsqueeze(-1)
        else:
            out = torch.einsum("b a c l h p, a h p -> b a c l p", x, self.gamma)
        return out


class Expand(nn.Module):

    def __init__(self, dim=1, expand_dim=1, bias=False, shared=True):
        super().__init__()
        self.dim = dim
        self.expand_dim = expand_dim
        self.shared = shared
        if self.shared:
            self.gamma = nn.Parameter(torch.ones(expand_dim))
        else:
            self.gamma = nn.Parameter(torch.ones(dim, expand_dim))
        self.mask = torch.ones_like(self.gamma).cuda()
        self.beta = (nn.Parameter(torch.zeros(expand_dim)) if bias else None)
        self.cnt = 0

    def __repr__(self):
        return f"{self.__class__.__name__}(dim={self.dim}, expand_head={self.expand_dim}, gamma={self.gamma.shape})"

    def forward(self, x) -> torch.Tensor: # (b a c l h)
        self.cnt += 1
        if self.cnt <= 1000:
            gamma = self.mask
        elif self.cnt <= 2000:
            gamma = torch.cat([self.gamma[..., :2], self.mask[..., 2:]], dim=-1)
        elif self.cnt <= 4000:
            gamma = torch.cat([self.gamma[..., :4], self.mask[..., 4:]], dim=-1)
        else:
            gamma = self.gamma

        if self.shared:
            out = torch.einsum("... p, h -> ... p h", x, gamma) + (self.beta if self.beta is not None else 0)
        else:
            out = torch.einsum("... p, p h -> ... p h", x, gamma) + (self.beta if self.beta is not None else 0)
        return out


class Reduce(nn.Module):

    def __init__(self, dim=1, expand_dim=1, bias=False, shared=True):
        super().__init__()
        self.dim = dim
        self.expand_dim = expand_dim
        self.shared = shared
        if self.shared:
            self.gamma = nn.Parameter(torch.ones(expand_dim))
        else:
            self.gamma = nn.Parameter(torch.ones(dim, expand_dim))
        self.beta = (nn.Parameter(torch.zeros(expand_dim)) if bias else None)
        self.mask = torch.ones_like(self.gamma).cuda()
        self.cnt = 0

    def __repr__(self):
        return f"{self.__class__.__name__}(dim={self.dim}, expand_head={self.expand_dim}, gamma={self.gamma.shape})"

    def forward(self, x) -> torch.Tensor: # (b a c l h)
        self.cnt += 1
        if self.cnt <= 1000:
            gamma = self.mask
        elif self.cnt <= 2000:
            gamma = torch.cat([self.gamma[..., :2], self.mask[..., 2:]], dim=-1)
        elif self.cnt <= 4000:
            gamma = torch.cat([self.gamma[..., :4], self.mask[..., 4:]], dim=-1)
        else:
            gamma = self.gamma
        if self.shared:
            out = torch.einsum("... p h, h -> ... p", x, gamma) + (self.beta if self.beta is not None else 0)
        else:
            out = torch.einsum("... p h, p h -> ... p", x, gamma) + (self.beta if self.beta is not None else 0)
        return out
