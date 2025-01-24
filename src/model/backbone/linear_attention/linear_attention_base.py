from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ...base import Base
from ....utils import config as util_config
from ..util import apply_rotary_pos_emb, segsum


class LinearAttentionBase(Base):

    def __init__(self,
                 d_model,
                 expand_qk=1.0,
                 expand_v=1.0,
                 num_head=8,
                 num_head_qk=8,
                 bias=False,
                 conv=False,
                 d_conv=4,
                 out_gating=False,
                 extra_norm=False,
                 act_fn="silu", # silu, identity
                 rope=False,
                 init=None,
                 conv_init=None,
                 shift_tokens=False,
                 use_offsetscale=False,
                 **kwargs):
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
        self.rope = rope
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
        # group norm per head
        self.extra_norm = norm_registry["mh_rmsnorm"](self.num_head, self.d_v, eps=1.0e-6, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)

        self.init = init
        self.conv_init = conv_init
        self.shift_tokens = shift_tokens
        self.use_offsetscale = use_offsetscale
        if self.use_offsetscale:
            self.offset_q = self.offset_k = None
        # self.apply(lambda module: self._init_weights(module, init))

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
        xBC = self.act_fn(xBC)
        x, B, C = torch.split(xBC, [self.d_v, self.d_qk, self.d_qk], dim=-1)
        return x, B, C

    def prepare_input(self, hidden_states, **kwargs):
        if self.shift_tokens:
            hidden_shift, hidden_pass = hidden_states.chunk(2, dim=-1)
            hidden_shift = F.pad(hidden_shift, (0, 0, 1, -1), value=0.)
            hidden_states = torch.cat((hidden_shift, hidden_pass), dim=-1)

        zxBC = self.in_proj(hidden_states)
        z, xBC = torch.split(zxBC, [self.d_v if self.out_gating else 0, self.d_v + 2 * self.d_qk], dim=-1)
        x, B, C = self.conv_bias_act_split(xBC)
        x = rearrange(x, "b l (a h) -> b a l h", a=self.num_head)
        if self.num_head_qk != self.num_head and self.use_offsetscale:
            B = rearrange(self.offset_k(B), "b e l (a h) -> b (e a) l h", a=self.num_head_qk).contiguous()
            C = rearrange(self.offset_q(C), "b e l (a h) -> b (e a) l h", a=self.num_head_qk).contiguous()
        else:
            B = rearrange(B, "b l (a h) -> b a l h", a=self.num_head_qk).repeat(1, self.num_head // self.num_head_qk, 1, 1)
            C = rearrange(C, "b l (a h) -> b a l h", a=self.num_head_qk).repeat(1, self.num_head // self.num_head_qk, 1, 1)
        if self.rope:
            C, B = self.apply_rope(C, B, **kwargs)
        return z, x, B, C

    def prepare_output(self, out, z=None): # (out: b a l p) 
        out = self.extra_norm(out) if self.extra_norm is not None else rearrange(out, "b a l p-> b l (a p)")
        out = torch.sigmoid(z) * out if self.out_gating else out
        return self.out_proj(out)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        seq_len = hidden_states.shape[-2]
        hidden_states = self.input_norm(hidden_states)
        z, x, B, C = self.prepare_input(hidden_states, **kwargs)
        score_segsum = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device="cuda"), diagonal=0)[None, None, :, :]


        # quad out
        quad_qk = torch.einsum("balh,bath,balt->balt", C, B, score_segsum) # (b, a, l, t)
        cum_out = quad_qk.sum(dim=-1, keepdim=True) # (b a l)
        quad_out = torch.einsum("balt, batp -> balp", quad_qk / (cum_out + 1e-10), x)

        # prepare_output
        final_out = self.prepare_output(quad_out, z) + block_shortcut
        return final_out, None

    def nflops(self, bs, seq_len):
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
            + "conv"
            + f"{model_config.conv}"
            + "outgating"
            + f"{model_config.out_gating}"

        )