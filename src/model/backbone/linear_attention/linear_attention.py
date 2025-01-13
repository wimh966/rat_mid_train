from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from .linear_attention_base import LinearAttentionBase
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ..util import apply_rotary_pos_emb, segsum, OffsetScale


@layer_registry.register("linear_attention")
class LinearAttention(LinearAttentionBase):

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
        extra_norm=False,
        act_fn="silu", # silu, identity
        rope=False,
        init=None,
        conv_init=None,
        shift_tokens=False,
        feature_fn="silu",
        extra_shortcut=False,
        use_offsetscale=False,
        **kwargs,
    ):
        super().__init__(d_model=d_model,
                         expand_qk=expand_qk,
                         expand_v=expand_v,
                         num_head=num_head,
                         num_head_qk=num_head_qk,
                         bias=bias,
                         conv=conv,
                         d_conv=d_conv,
                         out_gating=out_gating,
                         extra_norm=extra_norm,
                         act_fn=act_fn,
                         rope=rope,
                         init=init,
                         conv_init=conv_init,
                         shift_tokens=shift_tokens,
                         use_offsetscale=use_offsetscale,
                         **kwargs)
        self.feature_fn = feature_fn
        self.extra_shortcut = extra_shortcut
        if self.num_head_qk != self.num_head and self.use_offsetscale:
            self.offset_q = OffsetScale(self.d_qk, self.num_head // self.num_head_qk)
            self.offset_k = OffsetScale(self.d_qk, self.num_head // self.num_head_qk)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)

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

        z, x, B, C = self.prepare_input(hidden_states, **kwargs)
        score_segsum = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device="cuda"), diagonal=0)[None, None, :, :]
        C = C * self.d_head_qk ** -0.5
        shortcut = x

        # quad out
        quad_qk = torch.einsum("balh,bath,balt->balt", C, B, score_segsum) # (b, a, l, t)
        cum_out = quad_qk.sum(dim=-1, keepdim=True).abs() # (b a l)
        quad_out = torch.einsum("balt, batp -> balp", quad_qk / (cum_out + 1e-10), x)
        out = quad_out + shortcut if self.extra_shortcut else quad_out
        final_out = self.prepare_output(out, z) + block_shortcut
        return final_out, None
