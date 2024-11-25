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


def segsum(x: torch.Tensor):  # produce sum in the manner (]
    T = x.shape[-1]
    x = repeat(x, "... t -> ... t e", e=T)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
    return x_segsum


@layer_registry.register("torchmambasimple")
class TorchMambaSimple(Base):  # attention + ln + residual connection

    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        expand=2,
        d_head=64,
        bias=False,
        conv_bias=False,
        conv=False,
        conv_init=None,
        chunk_size=256,
        init=None,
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
        self.conv_bias = conv_bias
        self.conv = conv
        assert self.d_inner % self.d_head == 0
        self.num_head = self.d_inner // self.d_head
        self.init = init
        # in_proj first
        in_proj = self.d_inner * 2 + 2 * self.d_state + self.d_head
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        # conv and bias
        if self.conv:
            conv_proj = self.d_inner + 2 * self.d_state
            self.conv_weight = torch.nn.Parameter(torch.empty(conv_proj, self.d_conv, **factory_kwargs))
            if self.conv_bias:
                self.conv_bias = torch.ones(conv_proj, **factory_kwargs)
                # torch.nn.Parameter(torch.empty(conv_proj, **factory_kwargs))
            else:
                self.conv_bias = None
            init_func = util_config.instantiate(init_registry, conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)
        self.act = torch.nn.SiLU()
        # outputs
        self.D = nn.Parameter(torch.ones(self.num_head, **factory_kwargs))
        self.input_norm = RMSNormGated(self.d_model, eps=1e-9, norm_before_gate=False, group_size=self.d_model, **factory_kwargs)
        self.norm = RMSNormGated(self.d_inner, eps=1e-5, norm_before_gate=False, group_size=self.d_inner, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)

    def forward(self, hidden_states, return_state=False, chunk_wise=True, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)

        zxBCq = self.in_proj(hidden_states)
        z, xBC, q= torch.split(zxBCq, [self.d_inner, self.d_inner + 2 * self.d_state, self.d_head], dim=-1) # (b l h)
        xBC = causal_conv1d_fn(xBC.transpose(-1, -2), self.conv_weight, activation="silu").transpose(-1, -2)
        xBC = xBC + 1.0
        x, B, C = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
        x, B, C, q = [rearrange(m, "b l (a h) -> b a l h", a=head) for m, head in zip((x, B, C, q), (self.num_head, 1, 1, 1))] # head format
        shortcut = x
        x_shift = torch.roll(x, shifts=1, dims=-2)
        score = torch.sigmoid(torch.einsum("balh,balh->bal", q, x_shift))
        self_score = 1.0 - score # (b a l)
        self_score[..., 0] = 1.0
        x = x * self_score.unsqueeze(-1) # (b a l h)
        score = torch.log(score)
        if chunk_wise:
            # padding and chunking here
            seq_len = x.shape[-2]
            num_chunk = math.ceil(seq_len / self.chunk_size)
            pad_length = num_chunk * self.chunk_size - seq_len
            x, B, C = [rearrange(F.pad(m, (0, 0, 0, pad_length)), "b a (c l) h -> b a c l h", c=num_chunk) for m in (x, B, C)]
            score = rearrange(F.pad(score, (0, pad_length)), "b a (c l) -> b a c l", c=num_chunk)
            score_segsum_intra = torch.exp(segsum(score))
            score_cumsum = torch.cumsum(score, dim=-1) # (b a c l)
            # intra-chunk
            attn_map = torch.einsum("baclh,bacth,baclt->baclt", C, B, score_segsum_intra) # (b, a, c, l, t)
            intra_out = torch.einsum("baclt,bacth -> baclh", attn_map, x)
            # inter-chunk
            score_segsum_chunkend = score_cumsum[..., -1:] - torch.cumsum(score, dim=-1) # (b a c l)
            state_intra = torch.einsum("baclh,bacl,baclp -> bachp", B, torch.exp(score_segsum_chunkend), x) # (b a c h p)
            state_intra = F.pad(state_intra, (0, 0, 0, 0, 1, 0)) 
            score_segsum_inter = segsum(F.pad(score_cumsum[..., -1], (1, 0)))
            all_state = torch.einsum("bazc,bachp->bazhp", torch.exp(score_segsum_inter), state_intra)
            state = all_state[:, :, :-1]  # (b a z h p)
            final_state = all_state[:, :, -1]
            inter_out = torch.einsum("baclh,bacl,bachp -> baclp", C, torch.exp(score_cumsum), state)
            out = intra_out + inter_out
            out = rearrange(out, "b a c l p -> b a (c l) p")[:,:, :seq_len]
        else:
            assert return_state is False
            score_segsum = torch.exp(segsum(score))
            # ssd
            attn_map = torch.einsum("balh,bath,balt -> balt", C, B, score_segsum)
            out = torch.einsum("balt,bath -> balh", attn_map, x)
            # residual connection rmsnorm+gating, output_proj
        out = rearrange(out + shortcut * self.D.unsqueeze(-1).unsqueeze(-1), "b a l h -> b l (a h)")
        out = self.norm(out, z)
        return self.out_proj(out) + block_shortcut, None

    def step(self, hidden_states, state=None, seq_pos=0, **kwargs):
        conv_state = state[0] # (b l h)
        k_state = state[1]
        ssm_state = state[2]
        zxBCqk = self.in_proj(hidden_states)
        z, xBCqk = torch.split(zxBCqk, [self.d_inner, self.d_inner + 2 * self.d_state + self.num_head * self.d_softmax + self.d_softmax], dim=-1) # (b l h)
        conv_input = torch.cat([conv_state, xBCqk], dim=-2)
        conv_state = conv_input[:, 1:]
        xBCqk = (torch.torch.einsum("bwh,hw->bh", conv_input, self.conv_weight) + self.conv_bias).unsqueeze(-2)
        xBCqk = self.act(xBCqk)
        x, B, C, q, k = torch.split(xBCqk, [self.d_inner, self.d_state, self.d_state, self.num_head * self.d_softmax, self.d_softmax], dim=-1)
        x, B, C, q, k = [rearrange(m, "b l (a h) -> b a l h", a=head) for m, head in zip((x, B, C, q, k), (self.num_head, 1, 1, self.num_head, 1))] # head format
        shortcut = x
        score = torch.sigmoid(torch.einsum("balh,balh->bal", q, k_state))
        self_score = 1.0 - score
        k_state = k
        if seq_pos == 0:
            self_score[..., 0] = 1.0

        x = x * self_score.unsqueeze(-1) # (b a l h)
        score = torch.log(score)
        new_state = torch.exp(score.unsqueeze(-1)) * ssm_state + torch.einsum("balh,balp->bahp", B, x)
        out = torch.einsum("balh,bahp->balp", C, new_state)
        out = rearrange(out + shortcut * self.D.unsqueeze(-1).unsqueeze(-1), "b a l h -> b l (a h)")
        out = self.norm(out, z)
        return self.out_proj(out), (conv_state, k_state, new_state)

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
            + "c"
            + f"{model_config.chunk_size}"
            + "e"
            + f"{model_config.expand}"
        )
