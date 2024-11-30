from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
from causal_conv1d import causal_conv1d_fn
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, draw_registry, activation_registry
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


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin): # cos and sin has been taken out based on the position ids
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# remove conv
@layer_registry.register("torchmamba_reducedstate")
class TorchMambaReducedState(Base):  # attention + ln + residual connection

    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        expand=2,
        d_head=64,
        bias=False,
        conv=False,
        xbc_bias_type="plus1", # plus1, learnable, no, kernel
        out_gating=False,
        ssm_shortcut=False, # normal, ssm
        act_fn="tanh", # tanh, silu, relu
        extra_norm=False, # extra normalization
        gating_design="rnn",
        BC_design="rope", # learnable, rope, gaussian, identity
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
        self.d_head = d_head
        self.d_inner = d_model * expand
        self.d_conv = d_conv
        self.chunk_size = chunk_size
        self.bias = bias
        self.conv = conv
        self.xbc_bias_type = xbc_bias_type
        self.out_gating = out_gating
        self.ssm_shortcut = ssm_shortcut
        assert self.d_inner % self.d_head == 0
        self.num_head = self.d_inner // self.d_head
        self.init = init
        self.conv_init = conv_init
        self.gating_design = gating_design
        self.BC_design = BC_design
        self.d_state = d_state
        assert self.BC_design != "learnable", "use torchmamba_minimal directly"
        # in_proj first
        x_proj = self.d_inner
        in_proj = x_proj + (self.d_inner if self.out_gating else 0) + (self.num_head if self.gating_design != "attention" else self.d_head)
        self.prepare_gating(**factory_kwargs)
        self.in_proj = nn.Linear(d_model, in_proj, bias=bias, **factory_kwargs)
        self.conv_bias = torch.nn.Parameter(torch.empty(x_proj, **factory_kwargs)) if self.xbc_bias_type == "learnable" else None
        self.conv_weight = torch.nn.Parameter(torch.empty(x_proj, self.d_conv, **factory_kwargs)) if self.conv else None
        self.act_fn = activation_registry[act_fn]

        # outputs and norm
        self.input_norm = RMSNormGated(self.d_model, eps=1.0e-9, norm_before_gate=False, group_size=self.d_model, **factory_kwargs)
        self.extra_norm = RMSNormGated(self.d_inner, eps=1.0e-9, norm_before_gate=False, group_size=self.d_inner, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.conv_bias is not None:
            nn.init.uniform_(self.conv_bias, -0.5, 0.5)
        if self.conv_weight is not None:
            nn.init.uniform_(self.conv_weight, -0.5, 0.5)

    def prepare_gating(self, **factory_kwargs):
        if self.gating_design == "mamba2":
            A_range = (1, 16)
            log_A = torch.log(
                torch.empty(self.num_head, **factory_kwargs).uniform_(*A_range)
            )
            self.log_A = nn.Parameter(log_A)

            dt_range = (0.001, 0.1)
            # Initialize log dt bias, dt
            dt_max = dt_range[1]
            dt_min = dt_range[0]
            dt_init_floor = 1e-4
            dt = torch.exp(torch.rand(self.num_head, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
            dt = torch.clamp(dt, min=dt_init_floor)
            # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias = nn.Parameter(inv_dt)
            # Just to be explicit. Without this we already don't put wd on dt_bias because of the check
            # name.endswith("bias") in param_grouping.py
            self.dt_bias._no_weight_decay = True
        elif self.gating_design in ["attention", "rnn"]:
            pass
        else:
            raise NotImplementedError

    def get_gating_score_chunk(self, g: torch.Tensor, num_chunk: int, x: torch.Tensor):
        if self.gating_design == "mamba2":
            dt = nn.functional.softplus(g + self.dt_bias) # (b l a)
            dt = rearrange(dt, "b (c l) a -> b a c l", a=self.num_head, c=num_chunk)
            # dA and x
            score = dt * (-torch.exp(self.log_A).unsqueeze(-1).unsqueeze(-1))
            self_score = dt
        elif self.gating_design == "rnn":
            score = rearrange(torch.sigmoid(g), "b (c l) a -> b a c l", c=num_chunk)
            self_score = 1.0 - score
            self_score[..., 0, 0] = 1.0
            score = torch.log(score + 1e-9)
        elif self.gating_design == "attention":
            q = rearrange(g, "b l (a h) -> b a l h", a=1)
            self_score = torch.einsum("balh,balh->bal", q, x)
            prev_score = torch.einsum("balh,balh->bal", q, torch.roll(x, shifts=1, dims=-2))
            score = F.softmax(torch.stack([prev_score, self_score], dim=-1), dim=-1, dtype=torch.float32).to(q.dtype)
            score = rearrange(score, "b a (c l) h -> b a c l h", c=num_chunk)
            self_score = score[..., -1] # (b a c l)
            self_score[..., 0, 0] = 1.0
            score = torch.log(score[..., 0] + 1.0e-9)
        else:
            raise NotImplementedError
        return score, self_score

    def conv_bias_act(self, xBC):
        if self.conv:
            xBC = causal_conv1d_fn(xBC.transpose(-1, -2), self.conv_weight, None, None).transpose(-1, -2)
        if self.xbc_bias_type == "learnable":
            xBC = xBC + self.conv_bias
        elif self.xbc_bias_type == "plus1":
            xBC = xBC + 1.0
        elif self.xbc_bias_type == "no":
            pass
        else:
            raise NotImplementedError
        return xBC

    @torch.no_grad()
    def get_BC(self, seq_len, xdtype, **kwargs): # BC_shape: (l h)
        if self.BC_design == "rope":
            rotary_pos_emb = kwargs.get("rotary_pos_emb", None)
            cos, sin = rotary_pos_emb
            C, B = apply_rotary_pos_emb(torch.ones_like(cos[0,0]), torch.ones_like(sin[0,0]), cos[0,0], sin[0,0]) # (b a l h)
        elif self.BC_design == "guassian":
            normal_dist = torch.distributions.Normal(loc=0.0, scale=self.d_state ** -0.25)
            B = repeat(torch.arange(1, seq_len + 1, 1).cuda(), "t -> t e", e=self.d_state) # (l h)
            st_list = torch.arange(0, 0.5, 0.5 / (self.d_state + 1))[1:].cuda()
            ed_list = 1.0 - st_list
            B = st_list + (B - 1) / ((seq_len - 1)) * (ed_list - st_list)
            B = normal_dist.icdf(B)
            C = B
        else:
            raise NotImplementedError
        return B.to(xdtype), C.to(xdtype)

    @torch.no_grad()
    def before_ssm_draw(self, hidden_states, x, B, C, g, self_score):
        if os.getenv("draw") == "true":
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

    @torch.no_grad()
    def after_ssm_draw(self, ssm_out, norm_out):
        if os.getenv("draw") == "true":
            draw_registry.get("CABx").add_data(ssm_out)
            draw_registry.get("norm").add_data(norm_out)

    def forward_woBC(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        seq_len = hidden_states.shape[-2]
        num_chunk = seq_len // self.chunk_size
        zxg = self.in_proj(hidden_states)
        z, x, g = torch.split(zxg, [self.d_inner if self.out_gating else 0, self.d_inner, self.num_head if self.gating_design != "attention" else self.d_head], dim=-1)
        x = self.conv_bias_act(x)
        shortcut = x
        score, self_score = self.get_gating_score_chunk(g, num_chunk, x)
        # ssm
        x = rearrange(x, "b (c l) (a h) -> b a c l h", c=num_chunk, a=self.num_head) # head format
        x = x * self_score.unsqueeze(-1)  # (b a c l h)
        score_segsum_intra = torch.exp(segsum(score))
        score_cumsum = torch.cumsum(score, dim=-1) # (b a c l)
        intra_out = torch.einsum("baclt,bacth -> baclh", score_segsum_intra, x)
        # inter-chunk
        score_segsum_chunkend = score_cumsum[..., -1:] - torch.cumsum(score, dim=-1) # (b a c l)
        state_intra = torch.einsum("bacl,baclp -> bacp", torch.exp(score_segsum_chunkend), x) # (b a c h p)
        state_intra = F.pad(state_intra, (0, 0, 1, 0)) 
        score_segsum_inter = segsum(F.pad(score_cumsum[..., -1], (1, 0)))
        all_state = torch.einsum("bazc,bacp->bazp", torch.exp(score_segsum_inter), state_intra)
        state = all_state[:, :, :-1]  # (b a z p)
        final_state = all_state[:, :, -1]
        inter_out = torch.einsum("bacl,bacp -> baclp", torch.exp(score_cumsum), state)
        out = intra_out + inter_out
        out = rearrange(out, "b a c l p -> b (c l) (a p)")
        out = out + shortcut if self.ssm_shortcut else out
        norm_out = self.extra_norm(out, z if self.out_gating else None) if self.extra_norm is not None else out
        final_out = self.out_proj(norm_out) + block_shortcut
        return final_out, None

    def forward(self, hidden_states, return_state=False, **kwargs):
        if self.BC_design == "identity":
            return self.forward_woBC(hidden_states, return_state, **kwargs)
        assert return_state is False
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        seq_len = hidden_states.shape[-2]
        num_chunk = seq_len // self.chunk_size
        zxBCg = self.in_proj(hidden_states)
        z, xBC, g = torch.split(zxBCg, [self.d_inner if self.out_gating else 0, self.d_inner, self.num_head if self.gating_design != "attention" else self.d_head], dim=-1)
        x = self.conv_bias_act(xBC)
        shortcut = x
        B, C = self.get_BC(seq_len, x.dtype, **kwargs)
        x = rearrange(x, "b l (a h) -> b a l h", a=self.num_head)
        B = repeat(B, "l h -> b a l h", a=1, b=hidden_states.shape[0])
        C = repeat(C, "l h -> b a l h", a=1, b=hidden_states.shape[0])
        score, self_score = self.get_gating_score_chunk(g, num_chunk, x)
        self.before_ssm_draw(hidden_states, x, B, C, g, self_score)
        # ssm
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
        out = out + shortcut if self.ssm_shortcut else out
        norm_out = self.extra_norm(out, z if self.out_gating else None) if self.extra_norm is not None else out
        final_out = self.out_proj(norm_out) + block_shortcut
        self.after_ssm_draw(out, norm_out)
        return final_out, None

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