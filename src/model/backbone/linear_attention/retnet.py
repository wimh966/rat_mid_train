from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry
from ....utils import config as util_config
from ...base import Base
# TODO:  only support parallel attention mode


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin): # cos and sin has been taken out based on the position ids
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def segsum(x: torch.Tensor):  # produce sum in the manner (]
    T = x.shape[-1]
    x = repeat(x, "... t -> ... t e", e=T)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
    return x_segsum


#TODO: no sharing q, k, and v
@layer_registry.register("retnet")
class RetNet(Base): 

    def __init__(
        self,
        d_model,
        expand=2, # expand_v
        num_head=8,
        shared_qk=False,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        act_fn="silu", # silu, identity
        extra_shortcut=False, # extra_shortcut
        extra_norm=True, # extra normalization
        group_norm=True,
        norm_before_gate=True,
        rope=True, # whether to use rope for B and C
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
        self.d_qk = self.d_model if not shared_qk else self.d_head_qk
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
        self.prepare_gating(**factory_kwargs)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if self.conv:
            self.conv_bias = torch.nn.Parameter(torch.empty(xbc_proj, **factory_kwargs))
            self.conv_weight = torch.nn.Parameter(torch.empty(xbc_proj, self.d_conv, **factory_kwargs))
        self.act_fn = activation_registry[act_fn]
        # outputs and norm
        self.input_norm = RMSNormGated(self.d_model, eps=1.0e-9, norm_before_gate=False, group_size=self.d_model, **factory_kwargs)
        # group norm per head
        self.group_norm = group_norm
        self.extra_norm = RMSNormGated(self.d_head_v if self.group_norm else self.d_v, eps=1.0e-9, norm_before_gate=norm_before_gate, group_size=self.d_head_v if self.group_norm else self.d_v, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)

    def prepare_gating(self, **factory_kwargs):
        self.register_buffer("g", torch.log(1 - 2 ** (-5 - torch.arange(self.num_head, dtype=torch.float))))

    def apply_rope(self, q, k, **kwargs):
        cos, sin= kwargs.get("rotary_pos_emb", None)
        q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin) # (b a l h)
        return q_rope.to(k.dtype), k_rope.to(k.dtype)

    def conv_bias_act_split(self, xBC):
        if self.conv:
            xBC = causal_conv1d_fn(xBC.transpose(-1, -2), self.conv_weight, self.conv_bias).transpose(-1, -2)
        xBC = self.act_fn(xBC)
        x, B, C = torch.split(xBC, [self.d_v, self.d_qk, self.d_qk], dim=-1)
        return x, B, C

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        zxBC = self.in_proj(hidden_states)
        z, xBC = torch.split(zxBC, [self.d_v if self.out_gating else 0, self.d_v + 2 * self.d_qk], dim=-1)
        x, B, C = self.conv_bias_act_split(xBC)
        x, B, C, z = [rearrange(m, "b l (a h) -> b a l h", a=head)
                      for m, head in zip((x, B, C, z), (self.num_head, self.d_qk // self.d_head_qk, self.d_qk // self.d_head_qk, self.num_head))]  # head format
        shortcut = x
        if self.rope:
            C, B = self.apply_rope(C, B, **kwargs)
        g = self.g.to(x.dtype)[None, :, None].expand(C.shape[0], self.num_head, C.shape[2]).contiguous()
        score_segsum_intra = torch.exp(segsum(g))
        attn_map = torch.einsum("balh,bath,balt->balt", C, B, score_segsum_intra) # (b, a, l, t)
        out = torch.einsum("balt, batp -> balp", attn_map, x)
        out = out + shortcut if self.extra_shortcut else out
        if self.group_norm:
            norm_out = self.extra_norm(out, z if self.out_gating else None) if self.extra_norm is not None else out
            norm_out = rearrange(norm_out, "b a l p -> b l (a p)")
        else:
            out = rearrange(out, "b a l p -> b l (a p)")            
            z = rearrange(z, "b a l p -> b l (a p)")
            norm_out = self.extra_norm(out, z if self.out_gating else None) if self.extra_norm is not None else out
        final_out = self.out_proj(norm_out) + block_shortcut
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