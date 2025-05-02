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


@pe_registry.register("intraab_interrope")
class IntraAbInterRoPE(nn.Module):
    # ab learned inside chunk, rope across chunks
    def __init__(self, dim, rope_dim, max_chunk_size, chunk_size, max_num_chunk, base=10000, device=None, **kwargs):
        super().__init__()
        self.dim = dim
        self.rope_dim = rope_dim
        self.max_chunk_size = max_chunk_size
        self.chunk_size = chunk_size
        self.max_num_chunk = max_num_chunk
        self.base = base
        inv_freq_rope = 1.0 / (self.base ** (torch.arange(0, self.rope_dim, 2).float().to(device) / self.rope_dim))
        self.register_buffer("inv_freq_rope", inv_freq_rope, persistent=False)
        self._set_cos_sin_cache_rope(num_chunk=max_num_chunk, device=inv_freq_rope.device, dtype=inv_freq_rope.dtype)
        self.ab_wpe = nn.Embedding(self.max_chunk_size, self.dim).to(device)

    def _set_cos_sin_cache_rope(self, num_chunk, device, dtype):
        t = torch.arange(num_chunk, device=device, dtype=dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq_rope)
        rope_emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", rope_emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", rope_emb.sin().to(dtype), persistent=False)

    def forward(self, seq_start, seq_end, device, dtype):
        start_id = seq_start // self.chunk_size
        end_id = (seq_end - 1) // self.chunk_size
        st = seq_start % self.chunk_size
        if end_id >= self.max_num_chunk:
            self.max_num_chunk = end_id + 1
            self._set_cos_sin_cache_rope(self.max_num_chunk, device, dtype)
        ids = torch.arange(0, self.chunk_size, dtype=torch.long, device=device)
        ids = ids.repeat(end_id - start_id + 1)[st: st + seq_end - seq_start]
        pe = self.ab_wpe(ids)
        cos = self.cos_cached.unsqueeze(-2).repeat(1, self.chunk_size, 1).flatten(0, 1)
        sin = self.sin_cached.unsqueeze(-2).repeat(1, self.chunk_size, 1).flatten(0, 1)
        return pe, \
            {f"interrope_{self.chunk_size}": (cos[seq_start: seq_end], sin[seq_start: seq_end])}

    def step(self, seq_start, seq_end, device, dtype):
        end_id = (seq_end - 1) // self.chunk_size
        if end_id >= self.max_num_chunk:
            self.max_num_chunk = end_id + 1
            self._set_cos_sin_cache_rope(self.max_num_chunk, device, dtype)

        pe = self.ab_wpe(torch.tensor([seq_start % self.chunk_size], device=device, dtype=torch.long))
        return pe, {f"interrope_{self.chunk_size}": (self.cos_cached[end_id: end_id + 1].to(device=device, dtype=dtype),
                                       self.sin_cached[end_id: end_id + 1].to(device=device, dtype=dtype))}


@pe_registry.register("intrarope")
class IntraRoPE(nn.Module):

    def __init__(self, dim, max_chunk_size, chunk_size, base=10000, device=None, **kwargs):
        super().__init__()
        self.dim = dim
        self.max_chunk_size = max_chunk_size
        self.chunk_size = chunk_size
        self.base = base
        inv_freq_rope = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
        self.register_buffer("inv_freq_rope", inv_freq_rope, persistent=False)
        self._set_cos_sin_cache_rope(chunk_size=max_chunk_size, device=inv_freq_rope.device, dtype=inv_freq_rope.dtype)

    def _set_cos_sin_cache_rope(self, chunk_size, device, dtype):
        t = torch.arange(chunk_size, device=device, dtype=dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq_rope)
        rope_emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", rope_emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", rope_emb.sin().to(dtype), persistent=False)

    def forward(self, seq_start, seq_end, device, dtype):
        # intra rope also needs to be adjusted in the code itself
        start_id = seq_start // self.chunk_size
        end_id = (seq_end - 1) // self.chunk_size
        st = seq_start % self.chunk_size
        cos = self.cos_cached[: self.chunk_size].repeat(end_id - start_id + 1)[st: st + seq_end - seq_start]
        sin = self.sin_cached[: self.chunk_size].repeat(end_id - start_id + 1)[st: st + seq_end - seq_start]
        return None, \
            {f"intrarope_{self.chunk_size}": (cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype))}

    def step(self, seq_start, seq_end, device, dtype):
        st = seq_start % self.chunk_size
        return None, \
            {f"intrarope_{self.chunk_size}": (self.cos_cached[st: st + 1].to(device=device, dtype=dtype),
                                self.sin_cached[st: st + 1].to(device=device, dtype=dtype))}


@pe_registry.register("interrope")
class InterRoPE(nn.Module):
    # rope across chunks
    def __init__(self, dim, max_num_chunk, chunk_size, base=10000, device=None, **kwargs):
        super().__init__()
        self.dim = dim
        self.max_num_chunk = max_num_chunk
        self.chunk_size = chunk_size
        self.base = base
        inv_freq_rope = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
        self.register_buffer("inv_freq_rope", inv_freq_rope, persistent=False)
        self._set_cos_sin_cache_rope(num_chunk=max_num_chunk, device=inv_freq_rope.device, dtype=inv_freq_rope.dtype)

    def _set_cos_sin_cache_rope(self, num_chunk, device, dtype):
        t = torch.arange(num_chunk, device=device, dtype=dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq_rope)
        rope_emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", rope_emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", rope_emb.sin().to(dtype), persistent=False)

    def forward(self, seq_start, seq_end, device, dtype):
        end_id = (seq_end - 1) // self.chunk_size
        if end_id >= self.max_num_chunk:
            self.max_num_chunk = end_id + 1
            self._set_cos_sin_cache_rope(self.max_num_chunk, device, dtype)
        cos = self.cos_cached.unsqueeze(-2).repeat(1, self.chunk_size, 1).flatten(0, 1)
        sin = self.sin_cached.unsqueeze(-2).repeat(1, self.chunk_size, 1).flatten(0, 1)
        return None, {f"interrope_{self.chunk_size}": (cos[seq_start: seq_end], sin[seq_start: seq_end])}

    def step(self, seq_start, seq_end, device, dtype):
        end_id = (seq_end - 1) // self.chunk_size
        if end_id >= self.max_num_chunk:
            self.max_num_chunk = end_id + 1
            self._set_cos_sin_cache_rope(self.max_num_chunk, device, dtype)
        return None, {f"interrope_{self.chunk_size}": (self.cos_cached[end_id: end_id + 1].to(device=device, dtype=dtype),
                                         self.sin_cached[end_id: end_id + 1].to(device=device, dtype=dtype))}


@pe_registry.register("rope_interrope")
class RoPEInterRoPE(nn.Module):
    # rope across chunks
    def __init__(self, dim, max_num_chunk, max_seq_len, chunk_size, base=10000, device=None, **kwargs):
        super().__init__()
        self.rope = RoPE(dim, max_seq_len=max_seq_len, base=base, device=device, **kwargs)
        self.interrope = InterRoPE(dim, max_num_chunk, chunk_size, base, device=device, **kwargs)

    def forward(self, seq_start, seq_end, device, dtype):
        _, rope_emb = self.rope(seq_start, seq_end, device, dtype)
        _, interrope_emb = self.interrope(seq_start, seq_end, device, dtype)
        return None, {"rope": rope_emb["rope"], f"interrope_{self.interrope.chunk_size}": interrope_emb[f"interrope_{self.interrope.chunk_size}"]}

    def step(self, seq_start, seq_end, device, dtype):
        _, rope_emb = self.rope.step(seq_start, seq_end, device, dtype)
        _, interrope_emb = self.interrope.step(seq_start, seq_end, device, dtype)
        return None, {"rope": rope_emb["rope"], f"interrope_{self.interrope.chunk_size}": interrope_emb[f"interrope_{self.interrope.chunk_size}"]}


@pe_registry.register("interrope_interrope")
class InterRoPEInterRoPE(nn.Module): # for mixed model

    def __init__(self, dim, max_num_chunk, chunk_size, max_num_chunk1, chunk_size1, base=10000, device=None, **kwargs):
        super().__init__()
        self.interrope = InterRoPE(dim, max_num_chunk, chunk_size, base, device=device, **kwargs)
        self.interrope1 = InterRoPE(dim, max_num_chunk1, chunk_size1, base, device=device, **kwargs)

    def forward(self, seq_start, seq_end, device, dtype):
        _, interrope_emb = self.interrope(seq_start, seq_end, device, dtype)
        _, interrope_emb1 = self.interrope1(seq_start, seq_end, device, dtype)
        return None, {f"interrope_{self.interrope.chunk_size}": interrope_emb[f"interrope_{self.interrope.chunk_size}"],
                      f"interrope_{self.interrope1.chunk_size}": interrope_emb1[f"interrope_{self.interrope1.chunk_size}"]}

    def step(self, seq_start, seq_end, device, dtype):
        raise NotImplementedError


@pe_registry.register("rope")
class RoPE(nn.Module):

    def __init__(self, dim, max_seq_len=2048, base=10000, device="cuda", **kwargs):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device=device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._set_cos_sin_cache(seq_len=self.max_seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        t = torch.arange(seq_len, device=device, dtype=dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, seq_start, seq_end, device, dtype): # [seq_start, seq_end)
        if seq_end > self.max_seq_len:
            self.max_seq_len = seq_end
            self._set_cos_sin_cache(self.max_seq_len, device, dtype)
        return None, \
            {"rope": (self.cos_cached[seq_start: seq_end].to(device=device, dtype=dtype),
                                self.sin_cached[seq_start: seq_end].to(device=device, dtype=dtype))}

    def step(self, seq_start, seq_end, device, dtype):
        return self.forward(seq_start, seq_end, device, dtype)