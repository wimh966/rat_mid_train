import math
import torch
import torch.nn as nn
from ...utils.registry import pe_registry


@pe_registry.register("empty")
class Empty(nn.Module):

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, seq_start, seq_end, device, dtype):
        return None, {}

    def step(self, seq_start, seq_end, device, dtype):
        return None, {}


@pe_registry.register("intraab")
class IntraAb(nn.Module):

    def __init__(self, dim, max_chunk_size, chunk_size, base=10000, device=None, **kwargs):
        super().__init__()
        self.dim = dim
        self.max_chunk_size = max_chunk_size
        self.chunk_size = chunk_size
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device=device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.ab_wpe = nn.Embedding(self.max_chunk_size, self.dim)

    def forward(self, seq_start, seq_end, device, dtype): # [seq_start, seq_end)
        start_id = seq_start // self.chunk_size
        end_id = (seq_end - 1) // self.chunk_size
        st = seq_start % self.chunk_size

        ids = torch.arange(0, self.chunk_size, dtype=torch.long, device=device)
        pe = self.ab_wpe(ids)
        return pe.repeat(end_id - start_id + 1, 1).to(device=device, dtype=dtype)[st: st + seq_end - seq_start], None

    def step(self, seq_start, seq_end, device, dtype):
        pe = self.ab_wpe(torch.tensor([seq_start % self.chunk_size], dtype=torch.long, device=device))
        return pe.to(device=device, dtype=dtype)
