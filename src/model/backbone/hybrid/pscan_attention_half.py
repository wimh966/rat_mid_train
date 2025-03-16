from causal_conv1d import causal_conv1d_fn
from flash_attn import flash_attn_func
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


@layer_registry.register("hybrid_pscan_attention_half")
class HybridPscanAttentionHalf(Base):

    def __init__(
        self,
        d_model,
        num_head=8,
        bias=False,
        chunk_size=64,
        rope=False,
        seq_len=1024,
        ngroups=2,
        small_proj="ogate",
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
        self.seq_len = seq_len
        self.ngroups = ngroups
        self.small_proj = small_proj

        self.in_proj = nn.Linear(d_model, 3 * self.d_model + self.ngroups * self.d_head + self.d_head, bias=bias, **factory_kwargs)
        self.gateup_proj = nn.Linear(self.d_head, self.d_model, bias=bias, **factory_kwargs)
        self.gate_bias = nn.Parameter(torch.empty(self.d_model, **factory_kwargs))
        self.input_norm = norm_registry["rmsnorm"](self.d_model, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=bias, **factory_kwargs)
        self.init = init

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.seq_len != self.chunk_size:
            num_chunk = self.seq_len // self.chunk_size
            torch.nn.init.uniform_(self.gate_bias, 1, num_chunk - 1)
            self.gate_bias.data = torch.log(self.gate_bias.data)

    def apply_rope(self, q, k, num_chunk, **kwargs):
        cos, sin = kwargs.get("rotary_pos_emb", None) # (b c l a p)
        if self.rope:
            cos, sin = cos[:self.chunk_size][None, None, :, None, :], sin[:self.chunk_size][None, None, :, None, :]
        else:
            cos, sin = cos.reshape(num_chunk, self.chunk_size, self.d_head)[None, ..., None, :], sin.reshape(num_chunk, self.chunk_size, self.d_head)[None, ..., None, :]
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
        q = rearrange(q.repeat(1, 1, 1, self.num_head // self.ngroups), "b c l (a p) -> b c l a p", a=self.num_head)
        k = rearrange(k, "b c l (a p)-> b c l a p", a=self.num_head)
        q, k = self.apply_rope(q, k, num_chunk, **kwargs)
        return torch.sigmoid(self.gateup_proj(z) if self.small_proj == "ogate" else z), x, torch.sigmoid((self.gateup_proj(g) if self.small_proj == "fgate" else g) + self.gate_bias), q, k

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
        z = rearrange(z, "b c l p -> b (c l) p")
        q, k = [rearrange(m, "b c l a p -> (b c) l a p") for m in (q, k)]
        x = rearrange(x, "b c l (a p) -> (b c) l a p", a=self.num_head)
        # efficiency problem when chunk_size == 1
        intra_x = flash_attn_func(q, k, x, causal=True) if self.chunk_size != 1 else x
        intra_x = rearrange(intra_x, "(b c) l a p -> b c l (a p)", c=num_chunk)
        # rnn part
        intra_x_end = intra_x[:, :, -1].unsqueeze(-1) # (b c p 1)
        intra_g_end = g[:, :, -1].unsqueeze(-1)
        inter_x_end = pscan(intra_g_end, ((1.0 - intra_g_end) * intra_x_end)).squeeze(-1) # (b c p)
        inter_x_end = F.pad(inter_x_end, (0, 0, 1, -1, 0, 0)).unsqueeze(-2) # (b c 1 p)
        inter_x = g * inter_x_end + (1.0 - g) * intra_x

        out = rearrange(inter_x, "b c l p -> b (c l) p")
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