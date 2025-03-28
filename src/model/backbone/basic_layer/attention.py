from flash_attn import flash_attn_func
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from ....utils.registry import layer_registry, activation_registry, norm_registry, init_registry
from ....utils import config as util_config
from ...base import Base
from ..util import apply_rotary_pos_emb


@layer_registry.register("attention")
class Attention(Base):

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
        assert self.d_model % self.num_head == 0
        self.d_head = self.d_model // self.num_head
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=bias, **factory_kwargs)
        self.input_norm = norm_registry[ln](self.d_model, **factory_kwargs)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias, **factory_kwargs)
        self.init = init

    def init_weights(self, init_config):
        super().init_weights(init_config)

    def apply_rope(self, q, k, **kwargs): # (b l a p)
        rotary_pos_emb = kwargs.get("rotary_pos_emb", None)
        if rotary_pos_emb is None:
            return q, k
        cos, sin = rotary_pos_emb
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos[None, :, None, :], sin[None, :, None, :])
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_input(self, hidden_states, **kwargs):
        xqk = self.in_proj(hidden_states)
        x, q, k = torch.split(xqk, [self.d_model, self.d_model, self.d_model], dim=-1)
        x, q, k = map(lambda m: rearrange(m, "b l (a p) -> b l a p", a=self.num_head), (x, q, k))
        q, k = self.apply_rope(q, k, **kwargs)
        return x, q, k

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        shortcut = hidden_states
        batch_size = hidden_states.shape[0]
        seq_len = hidden_states.shape[-2]  # (b l p)
        hidden_states = self.input_norm(hidden_states)
        x, q, k = self.prepare_input(hidden_states, **kwargs)
        attn_out = flash_attn_func(q, k, x, causal=True, alibi_slopes=kwargs.get("alibi_slopes", None)).reshape(batch_size, seq_len, self.d_model)
        final_out = self.out_proj(attn_out) + shortcut
        return final_out, None

    def step(self, hidden_states, states=None):
        pass

    def nflops(self, bs, seq_len):
        pass

    @property
    def nparams(self):
        return sum([w.numel() for w in self.parameters()])

    @staticmethod
    def get_ckpt_name(model_config):
        return model_config._name_