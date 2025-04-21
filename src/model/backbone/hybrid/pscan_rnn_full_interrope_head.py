import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from torch.nn.attention import flex_attention as fla
from ....utils.registry import layer_registry, norm_registry
from ...base import Base
from ..util import apply_rotary_pos_emb
from ...op import pscan, merge_last_token_naive, ascan
from ..cache import HybridRNNCache
# v, out_proj, ogate, fgate (k, q shared)  Full for RNN ngroups=2 1024 * 64 * 4
# half heads for chunk_size, another for chunk_size1, might be some better eff impl here


@layer_registry.register("hybrid_pscan_rnn_full_interrope_head")
class HybridPscanRNNFullInterRoPEHead(Base):

    def __init__(
        self,
        d_model,
        num_head=8,
        bias=False,
        chunk_size=16,
        chunk_size1=64,
        ngroups=2,
        init=None,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": kwargs.get("device", "cuda"),
                          "dtype": kwargs.get("dtype", torch.float32)}
        self.layer_id = kwargs.get("layer_id", 0)
        self.chunk_size = chunk_size
        self.chunk_size1 = chunk_size1
        self.d_model = d_model
        self.num_head = num_head
        assert self.d_model % self.num_head == 0
        assert bias is False
        self.d_head = self.d_model // self.num_head
        self.chunk_size = chunk_size
        self.ngroups = ngroups
        self.softmax_scale = self.d_head ** -0.5
        self.in_proj = nn.Linear(d_model, 3 * self.d_model + 2 * ngroups * self.d_head, bias=bias, **factory_kwargs)
        self.gate_bias = nn.Parameter(torch.empty(self.d_model, **factory_kwargs))
        self.input_norm = norm_registry["rmsnorm"](self.d_model, eps=1.0e-6, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=bias, **factory_kwargs)
        self.init = init

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.chunk_size != 1:
            torch.nn.init.uniform_(self.gate_bias[..., :self.d_model // 2], 1, self.chunk_size - 1)
            self.gate_bias.data[..., :self.d_model // 2] = torch.log(self.gate_bias.data[..., :self.d_model // 2])
        if self.chunk_size1 != 1:
            torch.nn.init.uniform_(self.gate_bias[..., self.d_model // 2 :], 1, self.chunk_size1 - 1)
            self.gate_bias.data[..., self.d_model // 2 :] = torch.log(self.gate_bias.data[..., self.d_model // 2 :])

    def apply_rope(self, q, k, rotary_pos_emb):
        if rotary_pos_emb is None:
            raise NotImplementedError
        cos, sin = rotary_pos_emb
        cos, sin = cos[None, None, :, :], sin[None, None, :, :]
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_input(self, hidden_states) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        inp = self.in_proj(hidden_states)
        z, x, g, q, k = torch.split(inp, [self.d_model, self.d_model, self.d_model, self.ngroups * self.d_head, self.ngroups * self.d_head], dim=-1)
        return torch.sigmoid(z), x, torch.sigmoid((g + self.gate_bias).to(torch.float32)), q, k

    def prepare_output(self, out, z=None): # (out: b l p) 
        out = z * out
        return self.out_proj(out)

    def block_causal_mask(self, b, h, q_idx, kv_idx):
        return q_idx // self.chunk_size > kv_idx

    def forward_half(self, x_half, g_half, k_half, q_half, shape, **kwargs):
        bs, num_chunk, chunk_size, num_head, d_head = shape
        seq_len = num_chunk * chunk_size
        dim = num_head * d_head
        x_half, g_half, k_half = map(lambda m: m.reshape(bs, num_chunk, chunk_size, -1).transpose(1, 2), (x_half, g_half, k_half))
        g_half = g_half.repeat(1, 1, 1, 2)
        # intra_xk_half = ascan(g_half, ((1.0 - g_half) * torch.cat([x_half, k_half], dim=-1)))
        intra_xk_half = pscan(g_half, ((1.0 - g_half) * torch.cat([x_half, k_half], dim=-1))).to(torch.bfloat16).transpose(1, 2)
        intra_x_half = intra_xk_half[..., :dim].reshape(bs, seq_len, num_head, d_head).transpose(1, 2)
        intra_k_half = intra_xk_half[..., dim:].reshape(bs, seq_len, num_head, d_head).transpose(1, 2)
        q_half, intra_k_half = self.apply_rope(q_half, intra_k_half, kwargs.get(f"interrope_{chunk_size}", None))

        chunk_intra_k_half = intra_k_half[..., chunk_size - 1: : chunk_size, :]
        chunk_intra_x_half = intra_x_half[..., chunk_size - 1: : chunk_size, :]
        block_mask = fla.create_block_mask(self.block_causal_mask, 1, 1, q_half.shape[2], num_chunk, device="cuda")
        inter_out_half, inter_lse_half = fla.flex_attention(q_half, chunk_intra_k_half, chunk_intra_x_half, scale=self.softmax_scale, block_mask=block_mask, return_lse=True)
        intra_lse_half = (torch.einsum("balp,balp->bal", q_half, intra_k_half) * self.softmax_scale).to(torch.float32)
        out_half = merge_last_token_naive(inter_out_half, intra_x_half, inter_lse_half, intra_lse_half).transpose(1, 2).reshape(bs, seq_len, dim)
        return out_half

    def forward(self, hidden_states, cache: HybridRNNCache=None, **kwargs):
        bs, seq_len, _ = hidden_states.shape
        assert seq_len % self.chunk_size == 0 and seq_len % self.chunk_size1 == 0 and cache is None
        num_chunk = seq_len // self.chunk_size
        num_chunk1 = seq_len // self.chunk_size1
        shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        z, x, g, q, k = self.prepare_input(hidden_states)
        k = k.repeat(1, 1, self.num_head // self.ngroups)
        q = q.repeat(1, 1, self.num_head // self.ngroups).reshape(bs, seq_len, self.num_head, self.d_head).transpose(1, 2)

        out_half = self.forward_half(x[..., :self.d_model // 2], g[..., :self.d_model // 2], k[..., :self.d_model // 2],
                          q[:, :self.num_head // 2], (bs, num_chunk, self.chunk_size, self.num_head // 2, self.d_head), **kwargs)
        out_half1 = self.forward_half(x[..., self.d_model // 2:], g[..., self.d_model // 2:], k[..., self.d_model // 2:],
                          q[:, self.num_head // 2:], (bs, num_chunk1, self.chunk_size1, self.num_head // 2, self.d_head), **kwargs)
        final_out = self.prepare_output(torch.cat([out_half, out_half1], dim=-1), z) + shortcut
        return final_out

    def step(self, hidden_states, cache: HybridRNNCache=None, **kwargs): # (b, 1, d)
        raise NotImplementedError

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