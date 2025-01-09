from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ..util import apply_rotary_pos_emb, segsum


@layer_registry.register("linear_attention")
class LinearAttention(Base):

    def __init__(
        self,
        d_model,
        expand=2, # expand_v
        num_head=8,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        act_fn="silu", # silu, identity
        feature_fn="silu", # silu, elu + 1
        extra_shortcut=False, # extra_shortcut
        extra_norm=True, # extra normalization
        rope=False, # whether to use rope for B and C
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
        self.d_v = d_model * expand
        self.num_head = num_head
        assert self.d_model % self.num_head == 0
        self.d_head_qk = self.d_model // self.num_head
        self.d_head_v = self.d_v // self.num_head
        self.d_qk = self.d_model
        self.bias = bias

        self.d_conv = d_conv
        self.conv = conv
        self.out_gating = out_gating
        self.extra_shortcut = extra_shortcut
        self.rope = rope

        self.init = init
        self.conv_init = conv_init

        # in_proj first
        xbc_proj = self.d_v + 2 * self.d_qk
        in_proj = xbc_proj + (self.d_v if self.out_gating else 0)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_bias = torch.nn.Parameter(torch.empty(xbc_proj, **factory_kwargs))
            self.conv_weight = torch.nn.Parameter(torch.empty(xbc_proj, self.d_conv, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        self.feature_fn = feature_fn
        # outputs and norm
        self.input_norm = norm_registry["rmsnorm"](self.d_model, eps=1.0e-6, **factory_kwargs)
        # group norm per head
        self.extra_norm = norm_registry["mh_rmsnorm"](self.num_head, self.d_v, eps=1.0e-6, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)

    def apply_rope(self, q, k, **kwargs):
        cos, sin= kwargs.get("rotary_pos_emb", None)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin) # (b a l h)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def conv_bias_act_split(self, xBC):
        if self.conv:
            xBC = causal_conv1d_fn(xBC.transpose(-1, -2), self.conv_weight, self.conv_bias).transpose(-1, -2)
        x, B, C = torch.split(xBC, [self.d_v, self.d_qk, self.d_qk], dim=-1)
        x = self.act_fn(x)
        if self.feature_fn == "elu":
            B = F.elu(B) + 1.0
            C = F.elu(C) + 1.0
        elif self.feature_fn == "identity":
            pass
        elif self.feature_fn == "silu":
            B = self.act_fn(B)
            C = self.act_fn(C)
        else:            
            raise NotImplementedError
        return x, B, C

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        seq_len = hidden_states.shape[-2]
        hidden_states = self.input_norm(hidden_states)
        zxBC = self.in_proj(hidden_states)
        z, xBC = torch.split(zxBC, [self.d_v if self.out_gating else 0, self.d_v + 2 * self.d_qk], dim=-1)
        x, B, C = self.conv_bias_act_split(xBC)
        x, B, C = [rearrange(m, "b l (a h) -> b a l h", a=self.num_head) for m in (x, B, C)]  # head format
        shortcut = x
        if self.rope:
            C, B = self.apply_rope(C, B, **kwargs)
        C = C * self.d_head_qk ** -0.5
        score_segsum_intra = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device="cuda"), diagonal=0)[None, None, :, :]
        attn_map = torch.einsum("balh,bath,balt->balt", C, B, score_segsum_intra) # (b, a, l, t)
        out = torch.einsum("balt, batp -> balp", attn_map, x)
        cum_out = attn_map.sum(dim=-1, keepdim=True) # (b a l)
        attn_map = attn_map / cum_out # cum_out or cum_out.abs()? 
        out = out + shortcut if self.extra_shortcut else out
        out = self.extra_norm(out) if self.extra_norm is not None else rearrange(out, "b a l p-> b l (a p)")
        out = F.silu(z) * out if self.out_gating else out
        final_out = self.out_proj(out) + block_shortcut
        return final_out, None

    def step(self, hidden_states, state=None, **kwargs):
        pass

    def nflops(self, bs, seq_len): #TODO: check here, in fact. I'm not very sure
        pass

    @property
    def nparams(
        self,
    ):
        return sum([w.numel() for w in self.parameters()])

    @staticmethod
    def get_ckpt_name(model_config):
        return (
            model_config._name_
            + "d"
            + f"{model_config.d_model}"
            + "s"
            + f"{model_config.num_head}"
            + "e"
            + f"{model_config.expand}"
            + "conv"
            + f"{model_config.conv}"
        )