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


@layer_registry.register("torchmamba2")
class TorchMamba2(Base):  # attention + ln + residual connection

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
        xbc_bias_type="plus1", # plus1, learnable, kernel
        conv=True,
        A_range=(1, 16),
        dt_range=(0.001, 0.1),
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
        self.conv_bias = conv_bias
        self.conv = conv
        assert self.d_inner % self.d_head == 0
        self.num_head = self.d_inner // self.d_head
        self.init = init
        self.conv_init = conv_init
        # in_proj first
        in_proj = self.d_inner * 2 + 2 * self.d_state + self.num_head
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        self.xbc_bias_type = xbc_bias_type
        self.xbc_bias_list = xbc_bias_list
        # conv, no conv bias here to simplify things
        if self.conv:
            conv_proj = self.d_inner + 2 * self.d_state
            self.conv_weight = torch.nn.Parameter(torch.empty(conv_proj, self.d_conv, **factory_kwargs))
            if self.conv_bias:
                self.conv_bias = torch.nn.Parameter(torch.empty(conv_proj, **factory_kwargs))
            else:
                self.conv_bias = None
        self.act = torch.nn.SiLU()
        # dt_bias to adjust the range and dA
        self.prepare_dt_bias(dt_range, **factory_kwargs)
        log_A = torch.log(torch.empty(self.num_head, **factory_kwargs).uniform_(*A_range))
        self.log_A = nn.Parameter(log_A)
        # outputs
        self.D = nn.Parameter(torch.ones(self.num_head, **factory_kwargs))
        self.norm = RMSNormGated(self.d_inner, eps=1e-9, norm_before_gate=False, group_size=self.d_inner, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight, self.conv_bias)

    def prepare_dt_bias(self, dt_range, **factory_kwargs):
        # Initialize log dt bias
        dt_max = dt_range[1]
        dt_min = dt_range[0]
        dt_init_floor = 1e-4
        dt = torch.exp(
            torch.rand(self.num_head, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        # Just to be explicit. Without this we already don't put wd on dt_bias because of the check
        # name.endswith("bias") in param_grouping.py
        self.dt_bias._no_weight_decay = True

    def forward(self, hidden_states, return_state=False, chunk_wise=True, **kwargs):
        zxBCdt = self.in_proj(hidden_states)
        z, xBC, dt = torch.split(zxBCdt, [self.d_inner, self.d_inner + 2 * self.d_state, self.num_head], dim=-1) # (b l h)
        conv_state = xBC[:, -self.d_conv + 1:,:] if return_state else None
        # xBC = causal_conv1d_fn(xBC.transpose(-1, -2), self.conv_weight, self.conv_bias, activation="silu").transpose(-1, -2)
        if self.xbc_bias_type == "learnable":
            x, B, C = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
            x = causal_conv1d_fn(x.transpose(-1, -2), self.conv_weight[: self.d_inner],
                                 self.conv_bias[: self.d_inner] if "x" in self.xbc_bias_list else None, activation="silu").transpose(-1, -2)
            B = causal_conv1d_fn(B.transpose(-1, -2), self.conv_weight[self.d_inner: self.d_inner + self.d_state],
                                 self.conv_bias[self.d_inner: self.d_inner + self.d_state] if "B" in self.xbc_bias_list else None, activation="silu").transpose(-1, -2)
            C = causal_conv1d_fn(C.transpose(-1, -2), self.conv_weight[-self.d_state:],
                                 self.conv_bias[-self.d_state:] if "C" in self.xbc_bias_list else None, activation="silu").transpose(-1, -2)

        elif self.xbc_bias_type == "plus1":
            x, B, C = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
            x = causal_conv1d_fn(x.transpose(-1, -2), self.conv_weight[: self.d_inner], None, activation="silu").transpose(-1, -2)
            B = causal_conv1d_fn(B.transpose(-1, -2), self.conv_weight[self.d_inner: self.d_inner + self.d_state], None, activation="silu").transpose(-1, -2)
            C = causal_conv1d_fn(C.transpose(-1, -2), self.conv_weight[-self.d_state:], None, activation="silu").transpose(-1, -2)
            if "x" in self.xbc_bias_list:
                x = x + 1.0
            if "B" in self.xbc_bias_list:
                B = B + 1.0
            if "C" in self.xbc_bias_list:
                C = C + 1.0
        elif self.xbc_bias_type == "kernel":
            xBC = causal_conv1d_fn(xBC.transpose(-1, -2), self.conv_weight, None).transpose(-1, -2)
            x, B, C = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
            B = torch.nn.functional.elu(B) + 1
            C = torch.nn.functional.elu(C) + 1
            x = self.act(x)

        x, B, C = [rearrange(m, "b l (a h) -> b a l h", a=head) for m, head in zip((x, B, C), (self.num_head, 1, 1))] # head format
        shortcut = x
        # dt
        if os.getenv("draw") == "true":
            draw_registry.get("pre_dt").add_data(dt)
            draw_registry.get("input").add_data(hidden_states)
        dt = nn.functional.softplus(dt + self.dt_bias)
        dt = rearrange(dt, "b l a -> b a l")
        # dA and x
        dA = dt * (-torch.exp(self.log_A).unsqueeze(-1))   # (b a l)

        if os.getenv("draw") == "true":
            with torch.no_grad():
                draw_registry.get("x").add_data(x)
                draw_registry.get("B").add_data(B)
                draw_registry.get("C").add_data(C)
                draw_registry.get("dt").add_data(dt)
                draw_registry.get("dA").add_data(torch.exp(dA))
                draw_registry.get("Bx").add_data(torch.einsum("balh,balp->balhp", B, x))

        x = x * dt.unsqueeze(-1) # (b a l h)
        if chunk_wise:
            # padding and chunking here
            seq_len = x.shape[-2]
            num_chunk = math.ceil(seq_len / self.chunk_size)
            pad_length = num_chunk * self.chunk_size - seq_len
            x, B, C = [rearrange(F.pad(m, (0, 0, 0, pad_length)), "b a (c l) h -> b a c l h", c=num_chunk) for m in (x, B, C)]
            dA = rearrange(F.pad(dA, (0, pad_length)), "b a (c l) -> b a c l", c=num_chunk)
            dA_segsum_intra = torch.exp(segsum(dA))
            dA_cumsum = torch.cumsum(dA, dim=-1) # (b a c l)
            # intra-chunk
            attn_map = torch.einsum("baclh,bacth,baclt->baclt", C, B, dA_segsum_intra) # (b, a, c, l, t)
            intra_out = torch.einsum("baclt,bacth -> baclh", attn_map, x)
            # inter-chunk
            dA_segsum_chunkend = dA_cumsum[..., -1:] - torch.cumsum(dA, dim=-1) # (b a c l)
            state_intra = torch.einsum("baclh,bacl,baclp -> bachp", B, torch.exp(dA_segsum_chunkend), x) # (b a c h p)
            state_intra = F.pad(state_intra, (0, 0, 0, 0, 1, 0)) 
            dA_segsum_inter = segsum(F.pad(dA_cumsum[..., -1], (1, 0)))
            all_state = torch.einsum("bazc,bachp->bazhp", torch.exp(dA_segsum_inter), state_intra)
            state = all_state[:, :, :-1]  # (b a z h p)
            final_state = all_state[:, :, -1]
            inter_out = torch.einsum("baclh,bacl,bachp -> baclp", C, torch.exp(dA_cumsum), state)
            out = intra_out + inter_out
            out = rearrange(out, "b a c l p -> b a (c l) p")[:,:, :seq_len]
        else:
            assert return_state is False
            dA_segsum = torch.exp(segsum(dA))
            # ssd
            attn_map = torch.einsum("balh,bath,balt -> balt", C, B, dA_segsum)
            out = torch.einsum("balt,bath -> balh", attn_map, x)

        if os.getenv("draw") == "true":
            with torch.no_grad():
                draw_registry.get("CABx").add_data(out)

        out = rearrange(out + shortcut * self.D.unsqueeze(-1).unsqueeze(-1), "b a l h -> b l (a h)")
        out = self.norm(out, z)
        return self.out_proj(out), (conv_state, final_state) if return_state else None

    def step(self, hidden_states, state=None, **kwargs):
        conv_state = state[0] # (b l h)
        ssm_state = state[1]
        zxBCdt = self.in_proj(hidden_states)
        z, xBC, dt = torch.split(zxBCdt, [self.d_inner, self.d_inner + 2 * self.d_state, self.num_head], dim=-1) # (b l h)
        conv_input = torch.cat([conv_state, xBC], dim=-2)
        conv_state = conv_input[:, 1:]

        xBC = (torch.torch.einsum("bwh,hw->bh", conv_input, self.conv_weight)).unsqueeze(-2)
        xBC = self.act(xBC)
        x, B, C = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
        x, B, C = [rearrange(m, "b l (a h) -> b a l h", a=head) for m, head in zip((x, B, C), (self.num_head, 1, 1))] # head format
        shortcut = x
        # dt
        dt = nn.functional.softplus(dt + self.dt_bias)
        dt = rearrange(dt, "b l a -> b a l")
        # dA and x
        dA = dt * (-torch.exp(self.log_A).unsqueeze(-1))   # (b a l)
        x = x * dt.unsqueeze(-1) # (b a l h)
        new_state = torch.exp(dA.unsqueeze(-1)) * ssm_state + torch.einsum("balh,balp->bahp", B, x)
        out = torch.einsum("balh,bahp->balp", C, new_state)
        out = rearrange(out + shortcut * self.D.unsqueeze(-1).unsqueeze(-1), "b a l h -> b l (a h)")
        out = self.norm(out, z)
        return self.out_proj(out), (conv_state, new_state)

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