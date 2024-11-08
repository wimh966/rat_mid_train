from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
from causal_conv1d import causal_conv1d_fn
import math
import torch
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
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):  # cos and sin has been taken out based on the position ids
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


@layer_registry.register("hybridsimple")
class HybridSimple(Base):

    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        expand=2,
        d_head=64,
        conv=True,
        conv_bias=True,
        bias=False,
        chunk_size=256,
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
        self.d_inner = d_model * expand
        self.d_conv = d_conv
        self.chunk_size = chunk_size
        self.bias = bias
        assert self.d_inner % self.d_head == 0
        self.num_head = self.d_inner // self.d_head
        self.init = init
        self.conv_init = conv_init
        self.conv = conv
        self.conv_bias = conv_bias

        # in_proj first
        in_proj = self.d_inner * 2 + 2 * self.d_state + 2 * self.d_head
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)

        if self.conv:
            # xBCq
            conv_proj = self.d_inner + 2 * self.d_state
            self.conv_weight = torch.nn.Parameter(torch.empty(conv_proj, self.d_conv, **factory_kwargs))
            if self.conv_bias:
                self.conv_bias = torch.nn.Parameter(torch.empty(conv_proj, **factory_kwargs))
            else:
                self.conv_bias = None
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)

        self.act = torch.nn.SiLU()
        # outputs
        self.D = nn.Parameter(torch.ones(self.num_head, **factory_kwargs))
        self.norm = RMSNormGated(self.d_inner, eps=1e-5, norm_before_gate=False, group_size=self.d_inner, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)

    def forward(self, hidden_states: torch.Tensor, return_state=False, chunk_wise=True, **kwargs):
        seq_len = hidden_states.shape[-2]
        assert seq_len % self.chunk_size == 0
        num_chunk = seq_len // self.chunk_size

        zxBCqbq = self.in_proj(hidden_states)
        z, xBC, q, bq = torch.split(zxBCqbq, [self.d_inner, self.d_inner + 2 *
                                    self.d_state, self.d_head, self.d_head], dim=-1)  # (b l h)
        # TODO: state here conv_state = xBC[:, -self.d_conv + 1:,:] if return_state else None
        xBC = causal_conv1d_fn(xBC.transpose(-1, -2), self.conv_weight,
                               self.conv_bias, activation="silu").transpose(-1, -2)
        xBC = xBC + 1.0
        x, B, C = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
        x, B, C, q = [rearrange(m, "b (c l) (a h) -> b a c l h", a=head, c=num_chunk)
                      for m, head in zip((x, B, C, q), (self.num_head, 1, 1, 1))]  # head format
        shortcut = rearrange(x, "b a c l h -> b a (c l) h")
        bq = rearrange(bq, "b l (a h) -> b a l h", a=1)
        # TODO: x: return state here
        # chunking here
        self_score = torch.einsum("baclh,baclh->bacl", q, x)
        prev_score = torch.einsum("baclh,baclh->bacl", q, torch.roll(x, shifts=1, dims=-2))
        chunk_score = F.softmax(torch.stack([prev_score, self_score], dim=-1), dim=-1, dtype=torch.float32).to(bq.dtype)
        self_score = chunk_score[..., -1]
        self_score[..., 0] = 1.0
        score = chunk_score[..., 0]
        # intra-chunk
        x = x * self_score.unsqueeze(-1)  # (b a c l h)
        score = torch.log(score + eps)
        score_segsum_intra = torch.exp(segsum(score))
        score_cumsum = torch.cumsum(score, dim=-1)  # (b a c l)
        attn_map = torch.einsum("baclh,bacth,baclt->baclt", C, B, score_segsum_intra)  # (b, a, c, l, t)
        intra_out = torch.einsum("baclt,bacth -> baclh", attn_map, x)

        # state-per-chunk
        score_segsum_chunkend = score_cumsum[..., -1:] - torch.cumsum(score, dim=-1)  # (b a c l)
        state_per_chunk = torch.einsum(
            "baclh,bacl,baclp -> bachp", B, torch.exp(score_segsum_chunkend), x)  # (b a c h p)
        # score
        intra_out = rearrange(intra_out, "b a c l h -> b a (c l) h")
        rotary_pos_emb = kwargs.get("rotary_pos_emb", None)
        if rotary_pos_emb is not None:
            cos, sin = rotary_pos_emb
            bq, intra_out_emb = apply_rotary_pos_emb(bq, intra_out, cos, sin)
        else:
            intra_out_emb = intra_out
        inter_score = torch.einsum("balh, bach -> balc", bq,
                                   intra_out_emb[..., self.chunk_size - 1::self.chunk_size, :])
        mask = torch.tril(torch.ones(num_chunk, num_chunk, dtype=torch.bool, device=bq.device), diagonal=-1)
        mask = repeat(mask, "... k -> ... e k", e=self.chunk_size)
        mask = rearrange(mask, "a b c -> (a b) c")
        inter_score.masked_fill_(~mask, -torch.inf)  # (b a l c)
        intra_score = torch.einsum("balh, balh -> bal", bq, intra_out_emb)
        chunk_score = F.softmax(torch.cat([inter_score, intra_score.unsqueeze(-1)],
                                dim=-1), dim=-1, dtype=torch.float32).to(bq.dtype)
        inter_out = torch.einsum("balh, balc, bachp -> balp", rearrange(C,
                                 "b a c l h -> b a (c l) h"), chunk_score[..., :-1], state_per_chunk)
        out = inter_out + chunk_score[..., -1].unsqueeze(-1) * intra_out
        out = rearrange(out + shortcut * self.D.unsqueeze(-1).unsqueeze(-1), "b a l h -> b l (a h)")
        out = self.norm(out, z)
        return self.out_proj(out), None

    def step(self, hidden_states, state=None, seq_pos=0, **kwargs):
        pass

    def nflops(self, bs, seq_len):  # TODO: check here, in fact. I'm not very sure
        num_chunks = math.ceil(seq_len, self.chunk_size)
        d_in_proj = 2 * self.d_inner + 2 * self.d_state + self.num_head  # zxbcdt
        proj_flops = 2 * bs * seq_len * self.d_model * d_in_proj + 2 * \
            bs * seq_len * self.d_inner * self.d_model  # input + output
        ssd_flops = 2 * bs * (
            num_chunks * (self.chunk_size * self.chunk_size * (self.d_state + self.d_inner)) +  # intra chunks
            num_chunks * (self.d_inner * self.chunk_size * self.d_state * 2) +  # inter chunks
            num_chunks * num_chunks * self.d_state * self.d_inner  # decay chunk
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
            + "c"
            + f"{model_config.chunk_size}"
            + "e"
            + f"{model_config.expand}"
        )
