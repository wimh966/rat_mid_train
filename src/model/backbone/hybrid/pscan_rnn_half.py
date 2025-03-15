from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ..util import apply_rotary_pos_emb
from ...op import pscan
# k, v, out_proj, fgate/ogate (fgate/ogate lowrank q shared) 1024 * 64 * 2 + 1024 * 64 * 2  


@layer_registry.register("hybrid_pscan_rnn_half")
class HybridPscanRNNHalf(Base):

    def __init__(
        self,
        d_model,
        num_head=8,
        bias=False,
        chunk_size=64,
        rope=False,
        ngroups=2, # omit q
        small_proj="fgate", # fgate or ogate 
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
        self.rope = rope
        self.ngroups = ngroups
        self.small_proj = small_proj

        self.in_proj = nn.Linear(d_model, 3 * self.d_model + ngroups * self.d_head + self.d_head, bias=bias, **factory_kwargs)
        self.gateup_proj = nn.Linear(self.d_head, self.d_model, bias=bias, **factory_kwargs)
        self.gate_bias = nn.Parameter(torch.empty(self.d_model, **factory_kwargs))
        self.input_norm = norm_registry["rmsnorm"](self.d_model, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=bias, **factory_kwargs)
        self.init = init

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.chunk_size != 1:
            torch.nn.init.uniform_(self.gate_bias, 1, self.chunk_size - 1)
            self.gate_bias.data = torch.log(self.gate_bias.data)

    def apply_rope(self, q, k, num_chunk, **kwargs):
        cos, sin = kwargs.get("rotary_pos_emb", None) # (b a c l p)
        if self.rope:
            cos, sin = cos[:self.chunk_size][None, None, None, :, :], sin[:self.chunk_size][None, None, None, :, :]
        else:
            cos, sin = cos.reshape(num_chunk, self.chunk_size, self.d_head)[None, None, ...], sin.reshape(num_chunk, self.chunk_size, self.d_head)[None, None, ...]
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_input(self, hidden_states, num_chunk, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # (b c l p)
        inp = self.in_proj(hidden_states)
        if self.small_proj == "fgate":
            x, k, z, q, g = torch.split(inp, [self.d_model, self.d_model, self.d_model, self.ngroups * self.d_head, self.d_head], dim=-1)
        elif self.small_proj == "ogate":
            x, k, g, q, z = torch.split(inp, [self.d_model, self.d_model, self.d_model, self.ngroups * self.d_head, self.d_head], dim=-1)
        else:
            raise NotImplementedError
        q = rearrange(q.repeat(1, 1, 1, self.num_head // self.ngroups), "b c l (a p) -> b a c l p", a=self.num_head)
        k = rearrange(k, "b c l (a p) -> b a c l p", a=self.num_head)
        q, k = self.apply_rope(q, k, num_chunk, **kwargs)
        return torch.sigmoid(self.gateup_proj(z) if self.small_proj == "ogate" else z), x, \
            torch.sigmoid((self.gateup_proj(g) if self.small_proj == "fgate" else g) + self.gate_bias), q, k

    def prepare_output(self, out, z=None): # (out: b l p) 
        out = z * out
        return self.out_proj(out)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        seq_len = hidden_states.shape[-2]
        assert seq_len % self.chunk_size == 0
        num_chunk = seq_len // self.chunk_size
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        hidden_states = rearrange(hidden_states, 'b (c l) p -> b c l p', c=num_chunk)
        z, x, g, q, k = self.prepare_input(hidden_states, num_chunk, **kwargs)
        q = (q * self.d_head ** -0.5)
        z = rearrange(z, "b c l p -> b (c l) p")
        k = rearrange(k, "b a c l p -> (b c) l (a p)")
        g = rearrange(g, "b c l p -> (b c) l p").repeat(1, 1, 2)
        x = rearrange(x, "b c l p -> (b c) l p")
        intra_xk = pscan(g.unsqueeze(-1), ((1.0 - g) * torch.cat([x, k], dim=-1)).unsqueeze(-1)).squeeze(-1)
        intra_xk = rearrange(intra_xk, "(b c) l (a p) -> b a c l p", c=num_chunk, a=2*self.num_head)
        intra_x, intra_k = intra_xk[:, :self.num_head], intra_xk[:, self.num_head:]

        intra_qk = torch.einsum("baclh,baclh->bacl", q, intra_k)
        mask = torch.tril(torch.ones(num_chunk, num_chunk, dtype=torch.bool, device="cuda"), diagonal=-1)
        inter_qk = torch.einsum("baclh,bazh->baclz", q, intra_k[..., -1, :]).transpose(-2, -3).masked_fill(~mask, -torch.inf).transpose(-2, -3)
        attn_score = F.softmax(torch.cat([inter_qk, intra_qk.unsqueeze(-1)], dim=-1), dim=-1, dtype=torch.float32).to(k.dtype) # (b a c l z+1)
        inter_out = torch.einsum("baclz, bazp -> baclp", attn_score[..., :-1], intra_x[..., -1, :])
        out = inter_out + attn_score[..., -1:] * intra_x # b a c l p
        out = rearrange(out, "b a c l p -> b (c l) (a p)")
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
            + f"{model_config.chunk_size}"
            + "r"
            + f"{model_config.rope}"
        )