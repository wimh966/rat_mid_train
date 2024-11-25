from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
from causal_conv1d import causal_conv1d_fn
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, draw_registry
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


# rnn gating, remove convolution
@layer_registry.register("torchmamba_minimal")
class TorchMambaMinimal(Base):  # attention + ln + residual connection

    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        expand=2,
        d_head=64,
        bias=False,
        conv_bias=False,
        xbc_bias_list=["x", "B", "C"],
        xbc_bias_type="plus1", # plus1, learnable
        conv=True,
        out_gating=False,
        act_fn="tanh", # tanh, silu, relu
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
        self.conv = conv
        assert self.d_inner % self.d_head == 0
        self.num_head = self.d_inner // self.d_head
        self.init = init
        self.conv_init = conv_init
        self.out_gating = out_gating
        in_proj = self.d_inner + self.num_head
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        if conv:
            self.conv = conv
            self.conv_weight = torch.nn.Parameter(torch.empty(in_proj, self.d_conv, **factory_kwargs))
            if conv_bias:
                self.conv_bias = torch.nn.Parameter(torch.empty(in_proj, **factory_kwargs))
            else:
                self.conv_bias = None

        if act_fn == "silu":
            self.act_fn = torch.nn.SiLU()
        elif act_fn == "relu":
            self.act_fn = torch.nn.ReLU()
        elif act_fn == "tanh":
            self.act_fn = torch.nn.Tanh()
        else:
            raise NotImplementedError
        self.prepare_BC()
        # outputs
        self.norm = RMSNormGated(self.d_inner, eps=1e-9, norm_before_gate=False, group_size=self.d_inner, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    @torch.no_grad()
    def prepare_BC(self, ):
        normal_dist = torch.distributions.Normal(loc=0.0, scale=self.d_state ** -0.25)
        self.B = repeat(torch.arange(1, 1025, 1).cuda(), "t -> t e", e=self.d_state)
        st_list = torch.arange(0, 0.5, 0.5 / (self.d_state + 1))[1:].cuda()
        ed_list = 1.0 - st_list
        self.B = st_list + (self.B - 1) / 1023 * (ed_list - st_list)
        self.B = normal_dist.icdf(self.B)
        self.C = self.B

    @torch.no_grad()
    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
        init_func(self.conv_weight, self.conv_bias)
        log_min = torch.log(torch.tensor(1.0 / self.d_state))  # log(1/k)
        log_max = torch.log(torch.tensor(self.d_state))       # log(k)
        log_uniform = torch.rand((self.num_head, self.d_state)) * (log_max - log_min) + log_min
        self.B = log_uniform * self.B
        self.B[:, :self.d_state // 2] *= -1
        self.C = log_uniform * self.C
        self.C[:, :self.d_state // 2] *= -1 

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        shortcut = hidden_states
        seq_len = hidden_states.shape[-2]
        num_chunk = seq_len // self.chunk_size
        xzg = self.in_proj(hidden_states)
        if self.conv:
            xzg = causal_conv1d_fn(xzg.transpose(-1, -2), self.conv_weight, self.conv_bias, None).transpose(-1, -2)

        if self.out_gating:
            x, z, g = torch.split(xzg, [self.d_inner, self.d_inner, self.num_head], dim=-1)
            x = self.act_fn(x)
            z = torch.sigmoid(z)
            g = torch.sigmoid(g)
        else:
            z = None
            x, g = torch.split(xzg, [self.d_inner, self.num_head], dim=-1)
            x = self.act_fn(x)
            g = torch.sigmoid(g)
        x, B, C = [rearrange(m, "b l (a h) -> b a l h", a=head) for m, head in zip((x, self.B, self.C), (self.num_head, 1, 1))]  # head format
        score = rearrange(g, "b (c l) a -> b a c l", c=num_chunk)
        self_score = 1.0 - score
        self_score[..., 0, 0] = 1.0
        score = torch.log(score + 1e-9)
        if os.getenv("draw") == "true":
            with torch.no_grad():
                draw_registry.get("input").add_data(hidden_states)
                draw_registry.get("x").add_data(x)
                draw_registry.get("B").add_data(B)
                draw_registry.get("C").add_data(C)
                draw_registry.get("Bx").add_data(torch.einsum("balh,balp->balhp", B, x))
                draw_registry.get("g").add_data(g)
                draw_registry.get("score").add_data(1.0 - self_score)
                draw_registry.get("C_grad_coeff_0").add_data(torch.einsum("balh,balp -> balh", B, x)[:, 0])
                draw_registry.get("B_grad_coeff_0").add_data(torch.einsum("balh,balp -> balh", C, x)[:, 0])
                draw_registry.get("x_grad_coeff_0").add_data(torch.einsum("balh,balh -> bal", B, C)[:, 0])
                draw_registry.get("B_grad_coeff_1").add_data(torch.einsum("balh,balp -> balh", C[..., 1:, :], x[..., :-1, :])[:, 0])
                draw_registry.get("x_grad_coeff_1").add_data(torch.einsum("balh,balh -> bal", B[..., :-1, :], C[..., 1:, :])[:, 0])
                draw_registry.get("B_grad_coeff_2").add_data(torch.einsum("balh,balp -> balh", C[..., 2:, :], x[..., :-2, :])[:, 0])
                draw_registry.get("x_grad_coeff_2").add_data(torch.einsum("balh,balh -> bal", B[..., :-2, :], C[..., 2:, :])[:, 0])

        x, B, C = [rearrange(m, "b a (c l) h -> b a c l h", c=num_chunk) for m in (x, B, C)]  # head format
        x = x * self_score.unsqueeze(-1)  # (b a c l h)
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
        out = rearrange(out, "b a c l p -> b (c l) (a p)")

        if os.getenv("draw") == "true":
            with torch.no_grad():
                draw_registry.get("CABx").add_data(out)
        out = self.norm(out)
        if os.getenv("draw") == "true":
            with torch.no_grad():
                draw_registry.get("norm").add_data(out)
        out = self.out_proj(out, z) + shortcut
        return out, None

    def step(self, hidden_states, state=None, **kwargs):
        pass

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