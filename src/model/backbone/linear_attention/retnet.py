from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from .linear_attention_base import LinearAttentionBase
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ..util import apply_rotary_pos_emb, segsum, OffsetScale


@layer_registry.register("retnet")
class RetNet(LinearAttentionBase):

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
        self.extra_shortcut = extra_shortcut
        self.register_buffer("g", torch.log(1 - 2 ** (-5 - torch.arange(self.num_head, dtype=torch.float))))
        if self.num_head_qk != self.num_head and self.use_offsetscale:
            self.offset_q = OffsetScale(self.d_qk, self.num_head // self.num_head_qk)
            self.offset_k = OffsetScale(self.d_qk, self.num_head // self.num_head_qk)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        z, x, B, C = self.prepare_input(hidden_states, **kwargs)
        # prepare gating:
        g = self.g.to(x.dtype)[None, :, None].expand(C.shape[0], self.num_head, C.shape[2]).contiguous()
        score_segsum = torch.exp(segsum(g))
        shortcut = x

        quad_qk = torch.einsum("balh,bath,balt->balt", C, B, score_segsum) # (b, a, l, t)
        quad_out = torch.einsum("balt, batp -> balp", quad_qk, x)

        quad_out = quad_out + shortcut if self.extra_shortcut else quad_out
        final_out = self.prepare_output(quad_out, z) + block_shortcut
        return final_out, None