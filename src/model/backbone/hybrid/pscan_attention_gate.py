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
# no sharing here
# fgate value small q and bit k, x, out_proj
# Attention-based parameter distributed
# low-rank gates on fgate or outputgate, and also rope design


@layer_registry.register("hybrid_pscan_attention_gate")
class HybridPscanAttentionGate(Base):

    def __init__(
        self,
        d_model,
        expand_v=1.0,
        num_head=8,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        extra_norm=False,
        act_fn="silu", # silu, identity
        init=None,
        conv_init=None,
        chunk_size=64,
        rope=False,
        seq_len=1024,
        small_proj="fgate", # 'k', 'fgate', 'ogate'
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": kwargs.get("device", "cuda"),
                          "dtype": kwargs.get("dtype", torch.float32)}
        self.chunk_size = chunk_size
        self.d_model = d_model
        self.d_v = int(d_model * expand_v)
        self.num_head = num_head
        self.seq_len = seq_len
        assert self.d_model % self.num_head == 0
        assert bias is False
        assert extra_norm is False
        assert self.seq_len >= chunk_size

        self.d_head_v = self.d_v // self.num_head
        self.d_conv = d_conv
        self.conv = conv
        self.out_gating = out_gating
        self.chunk_size = chunk_size
        self.rope = rope
        self.num_head_k = self.num_head if small_proj != "k" else 1
        self.small_proj = small_proj
        self.in_proj = nn.Linear(d_model, 3 * self.d_v + 2 * self.d_head_v, bias=bias, **factory_kwargs)
        self.gate_bias = nn.Parameter(torch.empty(self.d_v, **factory_kwargs))
        if self.small_proj != "k":
            self.gateup_proj = nn.Linear(self.d_head_v, self.d_v, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_weight = nn.Parameter(torch.empty(self.d_v, self.d_conv, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        self.input_norm = norm_registry["rmsnorm"](self.d_model, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.init = init
        self.conv_init = conv_init

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight)
        if self.seq_len != self.chunk_size:
            num_chunk = self.seq_len // self.chunk_size
            torch.nn.init.uniform_(self.gate_bias, 1, num_chunk - 1)
            self.gate_bias.data = torch.log(self.gate_bias.data)

    def conv_bias_act_split(self, x):
        if self.conv:
            x = causal_conv1d_fn(x.transpose(-1, -2), self.conv_weight, activation="silu").transpose(-1, -2)
        return x

    def apply_rope(self, q, k, num_chunk, **kwargs):
        cos, sin = kwargs.get("rotary_pos_emb", None)
        if self.rope:
            cos, sin = cos[:, :, :self.chunk_size].unsqueeze(2), sin[:, :, :self.chunk_size].unsqueeze(2)
        else:
            cos, sin = rearrange(cos, "b a (c l) p -> b a c l p", c=num_chunk), rearrange(sin, "b a (c l) p -> b a c l p", c=num_chunk)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_input(self, hidden_states, num_chunk, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zxgkq = self.in_proj(hidden_states)
        z, x, g, k, q = torch.split(zxgkq, [self.d_v if self.small_proj != "ogate" else self.d_head_v, 
                                            self.d_v,
                                            self.d_v if self.small_proj != "fgate" else self.d_head_v,
                                            self.d_v if self.small_proj != "k" else self.d_head_v,
                                            self.d_head_v], dim=-1)
        q = q.unsqueeze(1) # (b a c l p)
        k = rearrange(k, "b c l (a p) -> b a c l p", a=self.num_head_k)
        q, k = self.apply_rope(q, k, num_chunk, **kwargs)

        g = torch.sigmoid(self.gateup_proj(g) + self.gate_bias) if self.small_proj == "fgate" else torch.sigmoid(g + self.gate_bias)
        z = torch.sigmoid(self.gateup_proj(z)) if self.small_proj == "ogate" else torch.sigmoid(z)
        return q, k, self.conv_bias_act_split(x), z, g

    def prepare_output(self, out, z): # (out: b l p) 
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
        q, k, x, z, g = self.prepare_input(hidden_states, num_chunk, **kwargs)
        q = rearrange(q, "b a c l p -> (b c) l a p").repeat(1, 1, self.num_head, 1)
        q = q * self.d_head_v ** -0.5
        k = rearrange(k, "b a c l p -> (b c) l a p").repeat(1, 1, self.num_head // self.num_head_k, 1)
        x = rearrange(x, "b c l (a p) -> (b c) l a p", a=self.num_head)
        z = rearrange(z, "b c l p -> b (c l) p")

        if self.chunk_size != 1:
            intra_x = flash_attn_func(q, k, x, causal=True)
        else:
            intra_x = x
        intra_x = rearrange(intra_x, "(b c) l a p -> b c l (a p)", c=num_chunk)
        # rnn part
        intra_x_end = intra_x[:, :, -1].unsqueeze(-1) # (b c p 1)
        intra_g_end = g[:, :, -1].unsqueeze(-1)
        inter_x_end = pscan(intra_g_end, ((1.0 - intra_g_end) * intra_x_end)).squeeze(-1) # (b c p)
        inter_x_end = F.pad(inter_x_end, (0, 0, 1, -1, 0, 0)).unsqueeze(-2) # (b c 1 p)
        inter_x = g * inter_x_end + (1.0 - g) * intra_x # (b c l p)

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
            + "c"
            + f"{model_config.chunk_size}"
        )