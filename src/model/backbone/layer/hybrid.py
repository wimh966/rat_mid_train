from mamba_ssm import Mamba2
from mamba_ssm.ops.triton.ssd_bmm import _bmm_chunk_fwd, _bmm_chunk_bwd
from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated, LayerNorm
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined

from einops import rearrange, repeat
import torch.nn.functional as F
from causal_conv1d import causal_conv1d_fn
import math
import torch
import torch.nn as nn
from ....utils.registry import layer_registry
from ...base import Base


class Hybrid(nn.Module):

    def __init__(
        self,
        d_model,
        d_head=128,
        d_state=64,
        d_conv=4,
        conv_init=None,
        expand=2,
        block_size=256,
        **kwargs,
    ):
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.conv_init = conv_init # act for conv is swish
        self.expand = expand
        self.d_inner = self.expand * self.d_model
        self.d_head = d_head
        assert self.d_inner % self.d_head == 0
        self.nheads = self.d_inner // self.d_head
        self.block_size = block_size

        # parametrization of the A matrix
        A_init_range=(1, 16),
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        self.dt_limit=(0.0, float("inf")),
        # Initialize log dt bias
        dt = torch.exp(
            torch.rand(self.nheads, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        # Just to be explicit. Without this we already don't put wd on dt_bias because of the check
        # name.endswith("bias") in param_grouping.py
        self.dt_bias._no_weight_decay = True

        # A parameter
        assert A_init_range[0] > 0 and A_init_range[1] >= A_init_range[0]
        A = torch.empty(self.nheads, dtype=torch.float32, device=factory_kwargs["device"]).uniform_(*A_init_range)
        A_log = torch.log(A).to(dtype=factory_kwargs["dtype"])
        self.A_log = nn.Parameter(A_log)
        # self.register_buffer("A_log", torch.zeros(self.nheads, dtype=torch.float32, device=device), persistent=True)
        self.A_log._no_weight_decay = True


        # Order: [z, x, B, C, dt] 
        d_in_proj = 2 * self.d_inner + 2 * self.d_state + self.nheads
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=False, **factory_kwargs)
        conv_dim = self.d_inner + 2 * self.d_state
        self.conv1d = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            bias=False,
            kernel_size=d_conv,
            groups=conv_dim,
            padding=d_conv - 1,
            **factory_kwargs,
        )
        if self.conv_init is not None:
            nn.init.uniform_(self.conv1d.weight, -self.conv_init, self.conv_init)
        # D "skip" parameter
        self.D = nn.Parameter(torch.ones(self.nheads, device=factory_kwargs["device"]))
        self.D._no_weight_decay = True
        self.norm = RMSNormGated(self.d_inner, eps=1e-5, norm_before_gate=False, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False, **factory_kwargs)

    def forward(self, u): # 
        """
        u: (B, L, D)
        Returns: same shape as u
        """
        batch, seqlen, dim = u.shape

        zxbcdt = self.in_proj(u)  # (B, L, d_in_proj)
        A = -torch.exp(self.A_log)  # (nheads) or (d_inner, d_state)
        dt_limit_kwargs = {} if self.dt_limit == (0.0, float("inf")) else dict(dt_limit=self.dt_limit)

        z, xBC, dt = torch.split(
            zxbcdt, [self.d_inner, self.d_inner, self.d_inner + 2 * self.d_state, self.nheads], dim=-1
        )
        dt = F.softplus(dt + self.dt_bias)  # (B, L, nheads)

        xBC = causal_conv1d_fn(
            x=xBC.transpose(1, 2),
            weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
            bias=self.conv1d.bias,
            activation="swish",
        ).transpose(1, 2)

        num_blocks = math.ceil(seqlen, self.block_size)
        pad_length = num_blocks * self.block_size - seqlen

        # Split into 3 main branches: X, B, C
        # These correspond to V, K, Q respectively in the SSM/attention duality
        x, B, C = torch.split(xBC, [self.d_inner,  self.d_state, self.d_state], dim=-1)
        x = rearrange(x, "b l (h p) -> b h l p", p=self.d_head)
        x_block = rearrange(torch.nn.functional.pad(x, (0, 0, 0, 0, 0, pad_length)), "b h (nb bl) p -> b h nb bl p", p=self.d_head, bl=self.block_size) # num_heads, d_head
        # T^2
        B_block = rearrange(torch.nn.functional.pad(B, (0, 0, 0, pad_length), "b (nb bl) n -> b nb bl n", bl=self.block_size))
        C_block = rearrange(torch.nn.functional.pad(C, (0, 0, 0, pad_length), "b (nb bl) n -> b nb bl n", bl=self.block_size))
        BC_out = torch.einsum("bcln,bcln->bcll", B_block, C_block) # (b, num_blocks, block_size, block_size)
        dA_cumsum = None  #(num_block, head, block_size, block_size)
        # TODO: causal masking dA_cumsum
        dABCx_out = torch.einsum("bchtl,bchlp->bchtp", dA_cumsum * BC_out, x_block) # (b, num_blocks, head, block_size, d_inner)
        # relation
        block_keys = dABCx_out[..., -1, :] # (batch, num_blocks, head, d_inner)
        score = torch.einsum("bhqlp,bchp->bhqcl", x_block, block_keys) # (batch, head, num_blocks, block_size, num_blocks, d_head)
        mask = torch.triu(torch.ones(num_blocks, num_blocks), diagonal=1)[..., None]
        score = score * (1 - mask)
        diagonal_score = torch.einsum("bhqlp,bqhlp->bhql", x, dABCx_out)
        # TODO: add them together
        score = torch.softmax(score)
        # Multiply "gate" branch and apply extra normalization layer
        y = self.norm(y, z)
        out = self.out_proj(y)
        return out
        

        


@layer_registry.register("hybrid")
class WrapMamba2(Base):  # attention + ln + residual connection

    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,   
        expand=2,
        init=None,
        **kwargs,
    ):
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        super().__init__(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, **factory_kwargs)
        
        # do init on its own
        # self.apply(lambda module: self._init_weights(module=module, init_config=init))

    def forward(self, hidden_states, return_state=False, **kwargs): # TODO: deal with return_state == True, get the state
        return super().forward(hidden_states), None

    def step(
        self, hidden_states, state=None, **kwargs
    ):  # TODO: the state is not justified here. There are some bugs.
        conv_state = state[0]
        ssm_state = state[1]
        output, conv_state, ssm_state = super().step(hidden_states, conv_state, ssm_state)
        return output, torch.stack(conv_state, ssm_state)

    def nflops(self, bs, seq_len): #TODO: check here, in fact. I'm not very sure
        num_chunks = math.ceil(seq_len, self.chunk_size)
        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        proj_flops = 2 * bs * seq_len * self.d_model * d_in_proj + 2 * bs * seq_len * self.d_inner * self.d_model
        cross_flops = 2 * bs * (
            num_chunks * (self.chunk_size * self.chunk_size * (self.d_state + self.d_inner)) + # intra chunks
            num_chunks * (self.d_inner * self.chunk_size * self.d_state * 2) # inter chunks
        )
        return cross_flops + proj_flops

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
            + "e"
            + f"{model_config.expand}"
        )
