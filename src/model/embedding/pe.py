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


@pe_registry.register("intraab_interalibi")
class IntraAbInterAlibi(nn.Module):
    # ab learned inside chunk, rope across chunks
    def __init__(self, dim, num_head, max_chunk_size, chunk_size, device=None, **kwargs):
        super().__init__()
        self.dim = dim
        self.max_chunk_size = max_chunk_size
        self.chunk_size = chunk_size
        self.num_head = num_head
        self.ab_wpe = nn.Embedding(self.max_chunk_size, self.dim)
        self.register_buffer("alibi_slopes", torch.tensor(get_alibi_slopes(num_head), device=device, dtype=torch.float32))

    def forward(self, seq_start, seq_end, device, dtype):
        start_id = seq_start // self.chunk_size
        end_id = (seq_end - 1) // self.chunk_size
        st = seq_start % self.chunk_size

        ids = torch.arange(0, self.chunk_size, dtype=torch.long, device=device)
        pe = self.ab_wpe(ids)
        return pe.repeat(end_id - start_id + 1, 1).to(device=device, dtype=dtype)[st: st + seq_end - seq_start], \
            {"alibi_slopes": self.alibi_slopes.to(device=device, dtype=dtype)}


@pe_registry.register("alibi")  # inter or intra doesn't change alibi.
class Alibi(nn.Module):

    def __init__(self, num_head, device="cuda", **kwargs):
        super().__init__()
        self.num_head = num_head
        self.register_buffer("alibi_slopes", torch.tensor(get_alibi_slopes(num_head), device=device, dtype=torch.float32))

    def forward(self, seq_start, seq_end, device, dtype): # [seq_start, seq_end)
        return None, {"alibi_slopes": self.alibi_slopes.to(device=device, dtype=dtype)}



def get_alibi_slopes(num_head):

    def get_slopes_power_of_2(num_heads):
        start = 2 ** (-(2 ** -(math.log2(num_heads) - 3)))
        ratio = start
        return [start * ratio**i for i in range(num_heads)]

    if math.log2(num_head).is_integer():
        return get_slopes_power_of_2(num_head)
    else:
        # maybe warning here
        closest_power_of_2 = 2 ** math.floor(math.log2(num_head))
        return (
            get_slopes_power_of_2(closest_power_of_2)
            + get_alibi_slopes(2 * closest_power_of_2)[0::2][: num_head - closest_power_of_2]
        )