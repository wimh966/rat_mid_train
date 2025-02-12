from causal_conv1d import causal_conv1d_fn
from flash_attn import flash_attn_func
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from ....utils.registry import layer_registry, activation_registry, norm_registry, init_registry
from ....utils import config as util_config
from ...base import Base
from ..util import apply_rotary_pos_emb
"""
act_fn should be identity, choices include out_gating, expand_qk and expand_v, num_head_qk, conv for q, k, and v.
no extra normalization
use flash attention for faster computation compared to the gated attention in linear_attentin_base
TODO: support GQA, MQA
"""

@layer_registry.register("attention")
class Attention(Base):

    def __init__(
        self,
        d_model,
        expand_qk=1.0,
        expand_v=1.0,
        num_head=8,
        num_head_qk=8,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        act_fn="identity", # silu, identity
        init=None,
        conv_init=None,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        self.d_model = d_model
        self.d_v = int(d_model * expand_v)
        self.d_qk = int(d_model * expand_qk)
        self.num_head = num_head
        self.num_head_qk = num_head_qk
        assert self.d_model % self.num_head == 0
        assert self.d_qk % self.num_head_qk == 0
        self.d_head_qk = self.d_qk // self.num_head_qk
        self.d_head_v = self.d_v // self.num_head

        self.d_conv = d_conv
        self.conv = conv
        self.out_gating = out_gating

        # in_proj first
        xbc_proj = self.d_v + 2 * self.d_qk
        in_proj = xbc_proj + (self.d_v if self.out_gating else 0)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_bias = torch.nn.Parameter(torch.empty(xbc_proj, **factory_kwargs))
            self.conv_weight = torch.nn.Parameter(torch.empty(xbc_proj, self.d_conv, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        self.input_norm = norm_registry["rmsnorm"](self.d_model, eps=1.0e-6, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)

        self.init = init
        self.conv_init = conv_init

        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)

    def conv_bias_act_split(self, xqk):
        if self.conv:
            xqk = causal_conv1d_fn(xqk.transpose(-1, -2), self.conv_weight, self.conv_bias).transpose(-1, -2)
        xqk = self.act_fn(xqk)
        x, q, k = torch.split(xqk, [self.d_v, self.d_qk, self.d_qk], dim=-1)
        return x, q, k

    def apply_rope(self, q, k, **kwargs):
        cos, sin= kwargs.get("rotary_pos_emb", None)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin) # (b a l h)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def prepare_input(self, hidden_states, **kwargs):
        zxqk = self.in_proj(hidden_states)
        z, xqk = torch.split(zxqk, [self.d_v if self.out_gating else 0, self.d_v + 2 * self.d_qk], dim=-1)
        x, q, k= self.conv_bias_act_split(xqk)
        x = rearrange(x, "b l (a h) -> b a l h", a=self.num_head)
        k = rearrange(k, "b l (a h) -> b a l h", a=self.num_head_qk).repeat(1, self.num_head // self.num_head_qk, 1, 1)
        q = rearrange(q, "b l (a h) -> b a l h", a=self.num_head_qk).repeat(1, self.num_head // self.num_head_qk, 1, 1)
        q, k = self.apply_rope(q, k, **kwargs)
        return z, x, q, k

    def prepare_output(self, out, z=None): # (out: b a l p) 
        out = torch.sigmoid(z) * out if self.out_gating else out
        return self.out_proj(out)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        batch_size = hidden_states.shape[0]
        seq_len = hidden_states.shape[-2]
        hidden_states = self.input_norm(hidden_states)
        z, x, q, k = self.prepare_input(hidden_states, **kwargs)
        q = q * self.d_head_qk ** -0.5
        attn_out = flash_attn_func(q, k, x, causal=True).reshape(batch_size, seq_len, self.d_v)
        final_out = self.prepare_output(attn_out, z) + block_shortcut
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
        return (
            model_config._name_
            + "d"
            + f"{model_config.d_model}"
            + "s"
            + f"{model_config.num_head}"
            + "conv"
            + f"{model_config.conv}"
            + "outgating"
            + f"{model_config.out_gating}"
        )