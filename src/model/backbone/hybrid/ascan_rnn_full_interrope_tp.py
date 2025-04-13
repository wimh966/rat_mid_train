import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from torch.nn.attention import flex_attention as fla
from ....utils.registry import layer_registry, norm_registry
from ...base import Base
from ..util import apply_rotary_pos_emb
from ...op import ascan, pscan, merge_last_token_naive
from ..cache import HybridRNNCache
# v, out_proj, ogate, fgate (k, q shared)  Full for RNN ngroups=2 1024 * 64 * 4


@layer_registry.register("hybrid_ascan_rnn_full_interrope_tp")
class HybridAscanRNNFullInterRoPETP(Base):

    def __init__(
        self,
        d_model,
        num_head=8,
        bias=False,
        chunk_size=64,
        ngroups=2,
        init=None,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": kwargs.get("device", "cuda"),
                          "dtype": kwargs.get("dtype", torch.float32)}
        self.layer_id = kwargs.get("layer_id", 0)
        self.chunk_size = chunk_size
        self.d_model = d_model
        self.num_head = num_head
        assert self.d_model % self.num_head == 0
        assert bias is False
        self.d_head = self.d_model // self.num_head
        self.chunk_size = chunk_size
        self.ngroups = ngroups
        self.softmax_scale = self.d_head ** -0.5

        self.fgate_proj = nn.Linear(d_model, d_model, bias=True, **factory_kwargs)
        self.ogate_proj = nn.Linear(d_model, d_model, bias=bias, **factory_kwargs)
        self.x_proj = nn.Linear(d_model, d_model, bias=bias, **factory_kwargs)
        self.qk_proj = nn.Linear(d_model, 2 * ngroups * self.d_head, bias=bias, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=bias, **factory_kwargs)
        self.init = init

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.chunk_size != 1:
            torch.nn.init.uniform_(self.fgate_proj.bias.data, 1, self.chunk_size - 1)
            self.fgate_proj.bias.data = torch.log(self.fgate_proj.bias.data)

    def apply_rope(self, q, k, **kwargs):
        rotary_pos_emb = kwargs.get("rotary_pos_emb", None) # (b a l p)
        if rotary_pos_emb is None:
            return q, k
        cos, sin = rotary_pos_emb
        cos, sin = cos[None, None, :, :], sin[None, None, :, :]
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_input(self, hidden_states) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.ogate_proj(hidden_states)
        x = self.x_proj(hidden_states)
        g = self.fgate_proj(hidden_states)
        qk = self.qk_proj(hidden_states)
        q, k = torch.split(qk, [self.ngroups * self.d_head, self.ngroups * self.d_head], dim=-1)
        return torch.sigmoid(z), x, torch.sigmoid(g.to(torch.float32)), q, k

    def prepare_output(self, out, z=None): # (out: b l p) 
        out = z * out
        return self.out_proj(out)

    def block_causal_mask(self, b, h, q_idx, kv_idx):
        return q_idx // self.chunk_size > kv_idx

    def forward(self, hidden_states, cache: HybridRNNCache=None, **kwargs):
        bs, seq_len, _ = hidden_states.shape
        assert seq_len % self.chunk_size == 0
        num_chunk = seq_len // self.chunk_size
        z, x, g, q, k = self.prepare_input(hidden_states)
        local_dim = x.shape[-1]
        k = k.repeat(1, 1, local_dim // k.shape[-1])
        q = q.repeat(1, 1, local_dim // q.shape[-1]).reshape(bs, seq_len, -1, self.d_head).transpose(1, 2)
        x = x.reshape(bs, num_chunk, self.chunk_size, -1).transpose(1, 2)
        g = g.reshape(bs, num_chunk, self.chunk_size, -1).transpose(1, 2)
        k = k.reshape(bs, num_chunk, self.chunk_size, -1).transpose(1, 2)
        g = g.repeat(1, 1, 1, 2) # (b l c d)
        intra_xk = pscan(g, ((1.0 - g) * torch.cat([x, k], dim=-1))).transpose(1, 2)
        # intra_x = ascan(g, (1.0 - g) * x).reshape(bs, seq_len, -1, self.d_head).transpose(1, 2)
        # intra_k = ascan(g, (1.0 - g) * k).reshape(bs, seq_len, -1, self.d_head).transpose(1, 2)
        intra_x = intra_xk[..., :local_dim].reshape(bs, seq_len, -1, self.d_head).transpose(1, 2)
        intra_k = intra_xk[..., local_dim:].reshape(bs, seq_len, -1, self.d_head).transpose(1, 2)
        q, intra_k = self.apply_rope(q, intra_k, **kwargs)
        chunk_intra_k = intra_k[..., self.chunk_size - 1: : self.chunk_size, :]
        chunk_intra_x = intra_x[..., self.chunk_size - 1: : self.chunk_size, :]

        if cache is not None:
            cache.cache[self.layer_id][0][cache.bs_start: cache.bs_start + bs, :, cache.chunk_start: cache.chunk_start + num_chunk].copy_(chunk_intra_k)
            cache.cache[self.layer_id][1][cache.bs_start: cache.bs_start + bs, :, cache.chunk_start: cache.chunk_start + num_chunk].copy_(chunk_intra_x)
            # TODO: consider the case when seq_len is not multiple of chunks, then also saves the last token value here

        block_mask = fla.create_block_mask(self.block_causal_mask, 1, 1, q.shape[2], num_chunk, device="cuda")
        inter_out, inter_lse = fla.flex_attention(q, chunk_intra_k, chunk_intra_x, scale=self.softmax_scale, block_mask=block_mask, return_lse=True)
        intra_lse = (torch.einsum("balp,balp->bal", q, intra_k) * self.softmax_scale).to(torch.float32)
        out = merge_last_token_naive(inter_out, intra_x, inter_lse, intra_lse).transpose(1, 2).reshape(bs, seq_len, -1)
        final_out = self.prepare_output(out, z)
        return final_out

    def step(self, hidden_states, cache: HybridRNNCache=None, **kwargs): # (b, 1, d)
        bs, seq_len, _ = hidden_states.shape
        kcache, vcache = cache.cache[self.layer_id][0][cache.bs_start: cache.bs_start + bs], cache.cache[self.layer_id][1][cache.bs_start: cache.bs_start + bs]
        lastkcache, lastvcache = cache.cache[self.layer_id][2][cache.bs_start: cache.bs_start + bs], cache.cache[self.layer_id][3][cache.bs_start: cache.bs_start + bs]
        z, x, g, q, k = self.prepare_input(hidden_states)
        k = k.repeat(1, 1, x.shape[-1] // k.shape[-1])
        q = q.repeat(1, 1, x.shape[-1] // q.shape[-1])
        if cache.seq_start % self.chunk_size == 0:
            new_k = (1.0 - g) * k
            new_x = (1.0 - g) * x
        else:
            new_k = g * lastkcache + (1.0 - g) * k
            new_x = g * lastvcache + (1.0 - g) * x
        lastkcache.copy_(new_k)
        lastvcache.copy_(new_x)
        q, new_k, new_x = map(lambda m: m.reshape(bs, seq_len, -1 , self.d_head).transpose(1, 2), (q, new_k, new_x))
        q, new_k = self.apply_rope(q, new_k, **kwargs)
        kcache[:, :, cache.chunk_start: cache.chunk_start + 1].copy_(new_k)
        vcache[:, :, cache.chunk_start: cache.chunk_start + 1].copy_(new_x)
        attn_out = F.scaled_dot_product_attention(q,
                                                  kcache[:, :, :cache.chunk_start + 1],
                                                  vcache[:, :, :cache.chunk_start + 1],
                                                  is_causal=False).transpose(1, 2).reshape(bs, seq_len, -1)
        final_out = self.prepare_output(attn_out, z)
        return final_out

    def nflops(self, bs, seq_len):
        pass

    @property
    def nparams(self,):
        return sum([w.numel() for w in self.parameters()])

    @staticmethod
    def get_ckpt_name(model_config):
        return (
            model_config._name_
            + "l"
            + f"{model_config.chunk_size}" + "flexnew"
        )