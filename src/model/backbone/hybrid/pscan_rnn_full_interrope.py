import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from torch.nn.attention import flex_attention as fla
from einops import rearrange, repeat
from ....utils.registry import layer_registry, norm_registry
from ...base import Base
from ..util import apply_rotary_pos_emb
from ...op import pscan
# v, out_proj, ogate, fgate (k, q shared)  Full for RNN ngroups=2 1024 * 64 * 4


@layer_registry.register("hybrid_pscan_rnn_full_interrope")
class HybridPscanRNNFullInterRoPE(Base):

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
        self.chunk_size = chunk_size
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
        self.input_norm = norm_registry["rmsnorm"](self.d_model, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=bias, **factory_kwargs)
        self.init = init

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.chunk_size != 1:
            torch.nn.init.uniform_(self.gate_bias, 1, self.chunk_size - 1)
            self.gate_bias.data = torch.log(self.gate_bias.data)

    def apply_rope(self, q, k, **kwargs):
        rotary_pos_emb = kwargs.get("rotary_pos_emb", None) # (b a l p)
        if rotary_pos_emb is None:
            return q, k
        cos, sin = rotary_pos_emb
        cos, sin = cos[None, None, :, :], sin[None, None, :, :]
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_input(self, hidden_states) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # (b c l p)
        inp = self.in_proj(hidden_states)
        z, x, g, q, k = torch.split(inp, [self.d_model, self.d_model, self.d_model, self.ngroups * self.d_head, self.ngroups * self.d_head], dim=-1)
        return torch.sigmoid(z), x, torch.sigmoid(g + self.gate_bias), q, k

    def prepare_output(self, out, z=None): # (out: b l p) 
        out = z * out
        return self.out_proj(out)

    def block_causal_mask(self, b, h, q_idx, kv_idx):
        return q_idx // self.chunk_size > kv_idx

    def update_lse(self, lse, cur_lse):
        max_lse = torch.max(lse, cur_lse)
        lse_exp = torch.exp(lse - max_lse)
        cur_lse_exp = torch.exp(cur_lse - max_lse)
        return lse_exp, cur_lse_exp

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        seq_len = hidden_states.shape[-2]
        assert seq_len % self.chunk_size == 0
        num_chunk = seq_len // self.chunk_size
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        z, x, g, q, k = self.prepare_input(hidden_states)
        x, g, k = map(lambda m: rearrange(m, "b (c l) p -> (b c) l p", c=num_chunk), (x, g, k))
        k = k.repeat(1, 1, self.num_head // self.ngroups)
        g = g.repeat(1, 1, 2)
        intra_xk = pscan(g.unsqueeze(-1), ((1.0 - g) * torch.cat([x, k], dim=-1)).unsqueeze(-1)).squeeze(-1)
        intra_xk = rearrange(intra_xk, "(b c) l (a p) -> b a (c l) p", c=num_chunk, a=2*self.num_head)
        intra_x, intra_k = intra_xk[:, :self.num_head], intra_xk[:, self.num_head:]
        q = rearrange(q.repeat(1, 1, self.num_head // self.ngroups), "b l (a p) -> b a l p", a=self.num_head)
        q, intra_k = self.apply_rope(q, intra_k, **kwargs)
        block_mask = fla.create_block_mask(self.block_causal_mask, 1, 1, q.shape[2], num_chunk, device="cuda") # block size is indeed something in the kernel level, no?
        inter_out, lse = fla.flex_attention(q, intra_k[..., self.chunk_size - 1: : self.chunk_size, :],
                                            intra_x[..., self.chunk_size - 1: : self.chunk_size, :],
                                            scale=self.softmax_scale, block_mask=block_mask, return_lse=True)
        cur_lse = (torch.einsum("balp,balp->bal", q, intra_k) * self.softmax_scale).to(torch.float32)
        lse_exp, cur_lse_exp = self.update_lse(lse, cur_lse)
        score_adjust = (cur_lse_exp / (lse_exp + cur_lse_exp)).to(intra_x.dtype).unsqueeze(-1)
        out = inter_out * (1.0 - score_adjust) + score_adjust * intra_x
        out = rearrange(out, "b a l p -> b l (a p)")
        final_out = self.prepare_output(out, z) + block_shortcut
        return final_out, None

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
            + f"{model_config.chunk_size}" + "flex"
        )