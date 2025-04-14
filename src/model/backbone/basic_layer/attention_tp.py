import torch
import torch.nn as nn
import torch.nn.functional as F
from ....utils.registry import layer_registry
from ....utils import config as util_config
from ...base import Base
from ..cache import AttentionCache
from ..util import apply_rotary_pos_emb


@layer_registry.register("attention_tp")
class AttentionTP(Base):

    def __init__(
        self,
        d_model,
        num_head=8,
        bias=False,
        init=None,
        ln="rmsnorm",
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        self.d_model = d_model
        self.num_head = num_head
        self.layer_id = kwargs.get("layer_id", 0)
        assert self.d_model % self.num_head == 0
        self.d_head = self.d_model // self.num_head
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=bias, **factory_kwargs)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=bias, **factory_kwargs)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=bias, **factory_kwargs)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias, **factory_kwargs)
        self.init = init

    def init_weights(self, init_config):
        super().init_weights(init_config)

    def apply_rope(self, q, k, **kwargs): # (b a l p)
        rotary_pos_emb = kwargs.get("rotary_pos_emb", None)
        if rotary_pos_emb is None:
            return NotImplementedError
        cos, sin = rotary_pos_emb
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos[None, None, :, :], sin[None, None, :, :])
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_input(self, hidden_states):
        bs, seq_len, _ = hidden_states.shape
        x = self.v_proj(hidden_states).reshape(bs, seq_len, -1, self.d_head).transpose(1, 2)
        q = self.q_proj(hidden_states).reshape(bs, seq_len, -1, self.d_head).transpose(1, 2)
        k = self.k_proj(hidden_states).reshape(bs, seq_len, -1, self.d_head).transpose(1, 2)
        return x, q, k

    def forward(self, hidden_states, cache: AttentionCache=None, **kwargs):
        bs, seq_len, _ = hidden_states.shape # (b l p)
        x, q, k = self.prepare_input(hidden_states)
        q, k = self.apply_rope(q, k, **kwargs)
        if cache is not None: # (b a l p)
            cache.cache[self.layer_id][0][cache.bs_start: cache.bs_start + bs, :, cache.seq_start: cache.seq_start + seq_len].copy_(k)
            cache.cache[self.layer_id][1][cache.bs_start: cache.bs_start + bs, :, cache.seq_start: cache.seq_start + seq_len].copy_(x)
        attn_out = F.scaled_dot_product_attention(q, k, x, is_causal=True).transpose(1, 2).reshape(bs, seq_len, -1)
        final_out = self.out_proj(attn_out)
        return final_out

    def step(self, hidden_states, cache: AttentionCache=None, **kwargs): # hidden_states: (b 1 p)
        bs, seq_len, _ = hidden_states.shape
        x, q, k = self.prepare_input(hidden_states)
        q, k = self.apply_rope(q, k, **kwargs)
        kcache, vcache = cache.cache[self.layer_id][0][cache.bs_start: cache.bs_start + bs], cache.cache[self.layer_id][1][cache.bs_start: cache.bs_start + bs]
        kcache[:, :, cache.seq_start: cache.seq_start + seq_len].copy_(k)
        vcache[:, :, cache.seq_start: cache.seq_start + seq_len].copy_(x)
        attn_out = F.scaled_dot_product_attention(q,
                                                  kcache[:, :, :cache.seq_start + seq_len],
                                                  vcache[:, :, :cache.seq_start + seq_len],
                                                  is_causal=False).transpose(1, 2).reshape(bs, seq_len, -1)
        final_out = self.out_proj(attn_out)
        return final_out

    def nflops(self, bs, seq_len):
        pass

    @property
    def nparams(self):
        return sum([w.numel() for w in self.parameters()])

    @staticmethod
    def get_ckpt_name(model_config):
        return model_config._name_