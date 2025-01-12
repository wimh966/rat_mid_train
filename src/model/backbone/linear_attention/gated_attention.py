import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from .linear_attention_base import LinearAttentionBase
from ....utils.registry import layer_registry, activation_registry


class OffsetScale(nn.Module):

    def __init__(self, dim, expand_head=1):
        super().__init__()
        self.dim = dim
        self.expand_head = expand_head
        self.gamma = nn.Parameter(torch.ones(expand_head, dim))
        self.beta = nn.Parameter(torch.zeros(expand_head, dim))
        nn.init.normal_(self.gamma, std = 0.02)

    def __repr__(self):
        return f"{self.__class__.__name__}(dim={self.dim}, expand_head={self.expand_head}, gamma={self.gamma.shape}, beta={self.beta.shape})"

    def forward(self, x) -> torch.Tensor: # (b l h)
        out = torch.einsum("b l h, a h -> b l a h", x, self.gamma) + self.beta
        return rearrange(out, "b l a h -> b a l h")


@layer_registry.register("gated_attention")
class GatedAttention(LinearAttentionBase): # output gate, refer to the paper "transformer quality in linear time"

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
        rope=True,
        init=None,
        conv_init=None,
        attn_fn="softmax",
        shift_tokens=False,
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
                         **kwargs)

        assert attn_fn in ["softmax", "relusquared"], "You might need to change the causal mask used in the attention function"
        self.attn_fn = activation_registry[attn_fn]
        assert self.rope is True
        if self.num_head_qk != self.num_head:
            assert self.num_head_qk % self.num_head == 0
            self.offset_q = OffsetScale(self.d_qk, self.num_head // self.num_head_qk)
            self.offset_k = OffsetScale(self.d_qk, self.num_head // self.num_head_qk)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)

    def prepare_input(self, hidden_states, **kwargs):
        if self.shift_tokens:
            hidden_shift, hidden_pass = hidden_states.chunk(2, dim=-1)
            hidden_shift = F.pad(hidden_shift, (0, 0, 1, -1), value=0.)
            hidden_states = torch.cat((hidden_shift, hidden_pass), dim=-1)

        zxBC = self.in_proj(hidden_states)
        z, xBC = torch.split(zxBC, [self.d_v if self.out_gating else 0, self.d_v + 2 * self.d_qk], dim=-1)
        x, B, C = self.conv_bias_act_split(xBC)
        if self.num_head_qk != self.num_head:
            B = rearrange(self.offset_k(B), "b e l (a h) -> b (e a) l h", a=self.num_head_qk).contiguous()
            C = rearrange(self.offset_q(C), "b e l (a h) -> b (e a) l h", a=self.num_head_qk).contiguous()
            x = rearrange(x, "b l (a h) -> b a l h", a=self.num_head)
        else:
            x, B, C = map(lambda m: rearrange(m, "b l (a h) -> b a l h", a=self.num_head), (x, B, C))
        if self.rope:
            C, B = self.apply_rope(C, B, **kwargs)
        return z, x, B, C

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        seq_len = hidden_states.shape[-2]
        hidden_states = self.input_norm(hidden_states)
        z, x, B, C = self.prepare_input(hidden_states, **kwargs)
        C = C * self.d_head_qk ** -0.5
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device="cuda"), diagonal=0)
        quad_qk = torch.einsum("balh,bath->balt", C, B).masked_fill(~mask, -torch.inf)  # (b, a, l, t)
        quad_qk = self.attn_fn(quad_qk, dim=-1, dtype=torch.float32).to(C.dtype)
        quad_out = torch.einsum("balt, batp -> balp", quad_qk, x)
        final_out = self.prepare_output(quad_out, z) + block_shortcut
        return final_out, None
