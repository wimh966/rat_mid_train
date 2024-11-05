from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
from causal_conv1d import causal_conv1d_fn
import math
import torch
from typing import Tuple
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry
from ....utils import config as util_config
from ...base import Base
eps = 1e-9


def segsum(x: torch.Tensor):  # produce sum in the manner (]
    T = x.shape[-1]
    x = repeat(x, "... t -> ... t e", e=T)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
    return x_segsum


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin): # cos and sin has been taken out based on the position ids
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


@layer_registry.register("hybrid")
class Hybrid(Base):  # attention + ln + residual connection
    # TODO: seq_len in forward here divives block_size and chunk_size without remainder
    def __init__(
        self,
        d_model,
        d_state=128,
        d_softmax=64,
        d_conv=4,
        expand=2,
        d_head=64,
        bias=True,
        chunk_size=256,
        chunk_per_block=1,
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
        self.d_state = d_state
        self.d_head = d_head
        self.d_softmax = d_softmax # q, k dimension
        self.d_inner = d_model * expand
        self.d_conv = d_conv
        self.chunk_size = chunk_size
        self.chunk_per_block = chunk_per_block
        self.block_size = self.chunk_size * self.chunk_per_block
        self.bias = bias
        assert self.d_inner % self.d_head == 0
        self.num_head = self.d_inner // self.d_head
        self.init = init
        self.conv_init = conv_init
        # in_proj first
        in_proj = self.d_inner * 2 + 2 * self.d_state + self.d_softmax + self.num_head * self.d_softmax
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        # conv and bias
        conv_proj = self.d_inner + 2 * self.d_state + self.d_softmax + self.num_head * self.d_softmax
        self.conv_weight = torch.nn.Parameter(torch.empty(conv_proj, self.d_conv, **factory_kwargs))
        self.conv_bias = torch.nn.Parameter(torch.empty(conv_proj, **factory_kwargs))

        self.act = torch.nn.SiLU()
        # outputs
        self.D = nn.Parameter(torch.ones(self.num_head, **factory_kwargs))
        self.norm = RMSNormGated(self.d_inner, eps=1e-5, norm_before_gate=False, group_size=self.d_inner, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        # depth-wise conv
        init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
        init_func(self.conv_weight, self.conv_bias)

    def forward_block_chunk(self, x, C, B, f_score, g_score, **kwargs):
        seq_len = x.shape[-2]
        x = x * f_score[..., -1].unsqueeze(-1) # (b a l h)
        score = torch.log(f_score[..., 0])
        num_block = seq_len // self.block_size
        self_state = torch.einsum("balh,balh,balp", C, B, x)
        x, B, C = [rearrange(m, "b a (k l) h -> b a k l h", k=num_block) for m in (x, B, C)]
        score = rearrange(score, "b a (k l) -> b a k l", k=num_block)
        score_segsum_intra = torch.exp(segsum(score))
        score_cumsum = torch.cumsum(score, dim=-1) # (b a k l)
        # intra-block
        attn_map = torch.einsum("baklh,bakth,baklt->baklt", C, B, score_segsum_intra) # (b, a, c, l, t)
        intra_out = torch.einsum("baklt,bakth -> baklh", attn_map, x)
        # inter-block
        score_segsum_chunkend = score_cumsum[..., -1:] - torch.cumsum(score, dim=-1)  # (b a k l)
        final_state = torch.einsum("baklh,bakl,baklp -> bakhp", B, torch.exp(score_segsum_chunkend), x) # (b a c h p)
        C = rearrange(C, "b a k l h -> b a (k l) h")
        block_state = torch.einsum("balh, balk, bakhp->balp", C, g_score[..., :-2], final_state)
        out = rearrange(intra_out, "b a k l p -> b a (k l) p")
        out = out * (g_score[..., -2] / f_score[..., 0]).unsqueeze(-1) - self_state * (g_score[..., -2] / f_score[..., 0] - g_score[..., -1] / f_score[..., -1]).unsqueeze(-1)
        out = out + block_state
        return out, final_state

    def forward_per_block(self, x, C, B, f_score, g_score): # (b a l k + 2)
        seq_len = x.shape[-2]
        x = x * f_score[..., -1].unsqueeze(-1) # (b a l h)
        score = torch.log(f_score[..., 0]) # (b a l)
        num_block = seq_len // self.block_size
        num_chunk = self.chunk_per_block

        self_state = torch.einsum("balh,balh,balp->balp", C, B, x)
        # padding and chunking here
        x, B, C = [rearrange(m, "b a (k c l) h -> b a k c l h", c=num_chunk, k=num_block) for m in (x, B, C)]
        score = rearrange(score, "b a (k c l) -> b a k c l", c=num_chunk, k=num_block)
        score_segsum_intra = torch.exp(segsum(score))
        score_cumsum = torch.cumsum(score, dim=-1) # (b a k c l)
        # intra-chunk
        attn_map = torch.einsum("bakclh,bakcth,bakclt->bakclt", C, B, score_segsum_intra) # (b, a, c, l, t)
        intra_out = torch.einsum("bakclt,bakcth -> bakclh", attn_map, x)
        # inter-chunk
        score_segsum_chunkend = score_cumsum[..., -1:] - torch.cumsum(score, dim=-1)  # (b a k c l)
        state_intra = torch.einsum("bakclh,bakcl,bakclp -> bakchp", B, torch.exp(score_segsum_chunkend), x) # (b a c h p)
        state_intra = F.pad(state_intra, (0, 0, 0, 0, 1, 0)) 
        score_segsum_inter = segsum(F.pad(score_cumsum[..., -1], (1, 0)))
        all_state = torch.einsum("bakzc,bakchp->bakzhp", torch.exp(score_segsum_inter), state_intra)
        state = all_state[:,:, :, :-1]  # (b a k z h p)
        final_state = all_state[:, :, :, -1]
        inter_out = torch.einsum("bakclh,bakcl,bakchp -> bakclp", C, torch.exp(score_cumsum), state)
        out = intra_out + inter_out
        out = rearrange(out, "b a k c l p -> b a (k c l) p")
        C = rearrange(C, "b a k c l h -> b a (k c l) h")
        block_state = torch.einsum("balh, balk, bakhp->balp", C, g_score[..., :-2], final_state)
        out = out * (g_score[..., -1] / f_score[..., 0]).unsqueeze(-1) - self_state * (g_score[..., -2] / f_score[..., 0] - g_score[..., -1] / f_score[..., -1]).unsqueeze(-1)
        out = out + block_state
        return out, final_state

    def get_score(self, q, k, return_state=False): # TODO: enter positional encoding here
        q = q / math.sqrt(q.shape[-1])
        seq_len = k.shape[-2]
        self_score = torch.einsum("balh,balh->bal", q, k)
        k_shift = torch.roll(k, shifts=1, dims=-2)
        pre_score = torch.einsum("balh,balh->bal", q, k_shift)
        num_block = seq_len // self.block_size
        pre_score[..., ::num_block] = -torch.inf
        k_state = k[..., -1:, :] if return_state else None
        k = rearrange(k, "b a (k l) h -> b a k l h", k=num_block)
        k_state = torch.cat([k[..., -1, :], k_state], dim=-2) if return_state else None  # block_k_state, last_k_state

        block_score = torch.einsum("balh,bakh->balk", q, k[..., -1, :])
        mask = torch.tril(torch.ones(num_block, num_block, dtype=torch.bool, device=block_score.device), diagonal=-1)
        mask = repeat(mask, "... k -> ... e k", e=self.block_size)
        mask = rearrange(mask, "a b c -> (a b) c")
        block_score.masked_fill_(~mask, -torch.inf) # (balk)
        f_score = torch.softmax(torch.stack([pre_score, self_score], dim=-1), dim=-1, dtype=torch.float32).to(q.dtype) # (bal2)
        g_score = torch.softmax(
            torch.cat([block_score, pre_score.unsqueeze(-1), self_score.unsqueeze(-1)], dim=-1),
            dim=-1, dtype=torch.float32).to(q.dtype)  # (bal k + 2)
        return f_score + eps, g_score + eps, k_state

    def get_score_step(self, q, k, k_state, seq_pos):
        q = q / torch.sqrt(q.shape[-1])
        self_score = torch.einsum("balh,balh->bal", q, k)
        pre_score = torch.einsum("balh,balh->bal", q, k_state[..., -1, :])
        if seq_pos % self.block_size == 0:
            pre_score[..., 0] = -torch.inf
        block_score = torch.einsum("balh,bakh->balk", q, k[..., :-1, :])
        k_state[..., -1, :] = k
        if (seq_pos + 1) % self.block_size == 0:
            k_state = torch.cat([k_state, k], dim=-2)
        f_score = torch.softmax(torch.stack([pre_score, self_score], dim=-1), dtype=torch.float32).to(q.dtype) # 
        g_score = torch.softmax(
            torch.cat([block_score, pre_score.unsqueeze(-1), self_score.unsqueeze(-1)], dim=-1),
            dim=-1, dtype=torch.float32).to(q.dtype)
        return f_score + eps, g_score + eps, k_state

    def forward(self, hidden_states, return_state=False, **kwargs):
        seq_len = hidden_states.shape[-2]
        assert seq_len % self.block_size == 0
        zxBCqk = self.in_proj(hidden_states)
        z, xBCqk = torch.split(zxBCqk, [self.d_inner, self.d_inner + 2 * self.d_state + self.d_softmax + self.num_head * self.d_softmax], dim=-1) # (b l h)
        conv_state = xBCqk[:, -self.d_conv + 1:,:] if return_state else None
        xBCqk = causal_conv1d_fn(xBCqk.transpose(-1, -2), self.conv_weight, self.conv_bias, activation="silu").transpose(-1, -2)
        x, B, C, q, k = torch.split(xBCqk, [self.d_inner, self.d_state, self.d_state, self.num_head * self.d_softmax, self.d_softmax], dim=-1)
        x, B, C, q, k = [rearrange(m, "b l (a h) -> b a l h", a=head) for m, head in zip((x, B, C, q, k), (self.num_head, 1, 1, self.num_head, 1))] # head format
        shortcut = x
        rotary_pos_emb = kwargs.get("rotary_pos_emb", None)
        if rotary_pos_emb is not None:
            cos, sin = rotary_pos_emb
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        f_score, g_score, k_state = self.get_score(q, k, return_state=return_state) # 
        if self.block_size == self.chunk_size:
            out, final_state = self.forward_block_chunk(x, C, B, f_score, g_score)
        else:
            out, final_state = self.forward_per_block(x, C, B, f_score, g_score)  # b a l p, b a k h p 
        # residual connection rmsnorm+gating, output_proj
        out = rearrange(out + shortcut * self.D.unsqueeze(-1).unsqueeze(-1), "b a l h -> b l (a h)")
        out = self.norm(out, z)
        return self.out_proj(out), (conv_state, k_state, final_state) if return_state else None

    def step(self, hidden_states, seq_pos, state=None, **kwargs):
        conv_state = state[0]
        k_state = state[1]
        ssm_state = state[2]  # (b a k h p)
        seq_len = hidden_states.shape[-2]
        assert seq_len % self.block_size == 0
        zxBCqk = self.in_proj(hidden_states)
        z, xBCqk = torch.split(zxBCqk, [self.d_inner, self.d_inner + 2 * self.d_state + self.d_softmax + self.num_head * self.d_softmax], dim=-1) # (b l h)
        conv_input = torch.cat([conv_state, xBCqk], dim=-2)
        conv_state = conv_input[:, 1:]
        xBCqk = (torch.torch.einsum("bwh,hw->bh", conv_input, self.conv_weight) + self.conv_bias).unsqueeze(-2)
        xBCqk = self.act(xBCqk)
        x, B, C, q, k = torch.split(xBCqk, [self.d_inner, self.d_state, self.d_state, self.num_head * self.d_softmax, self.d_softmax], dim=-1)
        x, B, C, q, k = [rearrange(m, "b l (a h) -> b a l h", a=head) for m, head in zip((x, B, C, q, k), (self.num_head, 1, 1, self.num_head, 1))] # head format
        shortcut = x
        rotary_pos_emb = kwargs.get("rotary_pos_emb", None)
        if rotary_pos_emb is not None:
            cos, sin = rotary_pos_emb
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        f_score, g_score, k_state = self.get_score_step(q, k, k_state, seq_pos) # 
        self_state = torch.einsum("balh,balp->bahp", B, x)
        # f_score (b a 1) (ssm_state -1: b a h p)
        new_state = f_score[..., 0].unsqueeze(-1) * ssm_state[..., -1, :, :] + self_state * f_score[..., 1].unsqueeze(-1)
        out = torch.einsum("balk,bakhp -> balhp", g_score, torch.cat([ssm_state, self_state.unsqueeze(-3)], dim=-3))
        ssm_state[..., -1, :, :] = new_state
        if (seq_pos + 1) % self.block_size == 0:
            ssm_state = torch.cat([ssm_state, torch.zeros_like(ssm_state[..., -1:, :, :])], dim=-3)

        out = torch.einsum("balh,balhp->balp", C, out)
        out = rearrange(out + shortcut * self.D.unsqueeze(-1).unsqueeze(-1), "b a l h -> b l (a h)")
        out = self.norm(out, z)
        return self.out_proj(out), (conv_state, k_state, ssm_state)

    def nflops(self, bs, seq_len): #TODO: check here, in fact. I'm not very sure
        num_chunks = math.ceil(seq_len, self.chunk_size)
        d_in_proj = 2 * self.d_inner + 2 * self.d_state + self.num_head # zxbcdt
        proj_flops = 2 * bs * seq_len * self.d_model * d_in_proj + 2 * bs * seq_len * self.d_inner * self.d_model # input + output
        ssd_flops = 2 * bs * (
            num_chunks * (self.chunk_size * self.chunk_size * (self.d_state + self.d_inner)) + # intra chunks
            num_chunks * (self.d_inner * self.chunk_size * self.d_state * 2) + # inter chunks
            num_chunks * num_chunks * self.d_state * self.d_inner # decay chunk
        )
        return ssd_flops + proj_flops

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
            + f"{model_config.d_state}"
            + "b"
            + f"{model_config.chunk_per_block}"
            + "c"
            + f"{model_config.chunk_size}"
            + "e"
            + f"{model_config.expand}"
        )


