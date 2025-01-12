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

    def forward(self, x) -> torch.Tensor:
        out = torch.einsum('b l h, a h -> b l a h', x, self.gamma) + self.beta
        return rearrange(out, "b l a h -> b a l h")


@layer_registry.register("gated_chunk_attention")
class GatedChunkAttention(LinearAttentionBase):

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
        chunk_size=64,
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
                         **kwargs)
        self.chunk_size = chunk_size
        assert attn_fn in ["softmax", "relusquared"], "You might need to change the causal mask used in the attention function"
        self.attn_fn = activation_registry[attn_fn]
        assert self.rope is True
        assert self.num_head_qk % 2 == 0
        assert (2 * self.num_head) % self.num_head_qk == 0
        if self.num_head_qk != 2 * self.num_head:
            self.offset_q = OffsetScale(self.d_qk, 2 * self.num_head // self.num_head_qk)
            self.offset_k = OffsetScale(self.d_qk, 2 * self.num_head // self.num_head_qk)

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
        if self.num_head_qk != 2 * self.num_head:
            B = rearrange(self.offset_k(B), "b e l (a h) -> b (a e) l h", a=self.num_head_qk).contiguous()
            C = rearrange(self.offset_q(C), "b e l (a h) -> b (a e) l h", a=self.num_head_qk).contiguous()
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
        assert seq_len % self.chunk_size == 0, "not support such seq len"
        num_chunk = seq_len // self.chunk_size
        hidden_states = self.input_norm(hidden_states)
        z, x, B, C = self.prepare_input(hidden_states, **kwargs)
        B_quad, B_lin = B[:, :self.num_head], B[:, self.num_head:]
        C_quad, C_lin = C[:, :self.num_head], C[:, self.num_head:]
        C_quad, B_quad = self.apply_rope(C_quad, B_quad, **kwargs)
        C_lin, B_lin = self.apply_rope(C_lin, B_lin, **kwargs)

        x = rearrange(x, "b a (c l) h -> b a c l h", c=num_chunk)
        B_quad, B_lin, C_quad, C_lin = map(lambda m: rearrange(m, "b a (c l) h  -> b a c l h", c=num_chunk),
                                            (B_quad, B_lin, C_quad, C_lin))
        # inner chunk
        mask = torch.tril(torch.ones(self.chunk_size, self.chunk_size, dtype=torch.bool, device="cuda"), diagonal=0)
        quad_qk = torch.einsum("baclh, bacth -> baclt", C_quad, B_quad).masked_fill(~mask, -torch.inf)  # (b, a, c, l, t)
        quad_qk = self.attn_fn(quad_qk / self.chunk_size, dim=-1, dtype=torch.float32).to(C_quad.dtype)
        quad_out = torch.einsum("baclt, bactp -> baclp", quad_qk, x)
        # inter chunk
        lin_kv = torch.einsum("baclh, baclp -> bachp", B_lin, x) / self.chunk_size
        lin_kv = F.pad(lin_kv.cumsum(dim=2), (0, 0, 0, 0, 1, -1), value = 0.)
        lin_out = torch.einsum("baclh, bachp -> baclp", C_lin, lin_kv)
        out = rearrange(quad_out + lin_out, "b a c l p -> b a (c l) p")
        final_out = self.prepare_output(out, z) + block_shortcut
        return final_out, None
