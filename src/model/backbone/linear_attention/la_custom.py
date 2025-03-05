from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from ..util import segsum
# like mLSTM, but not. In my own gating and init design, bc design like mLSTM


@layer_registry.register("linear_attention_custom")
class LinearAttentionCustom(Base):

    def __init__(
        self,
        d_model,
        num_head=8,
        d_head=64,
        bias=False,
        conv=False,
        d_conv=4,
        out_gating=False,
        extra_norm=False,
        init=None,
        ln="rmsnorm",
        conv_init=None,
        chunk_size=256, # enable chunk_wise training
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": kwargs.get("device", "cuda"),
                          "dtype": kwargs.get("dtype", torch.float32)}
        self.d_model = d_model
        self.num_head = num_head
        self.out_gating = out_gating
        self.d_head = d_head
        self.chunk_size = chunk_size
        assert self.d_model % self.num_head == 0 and self.d_model // self.num_head == self.d_head
        assert out_gating is True
        assert bias is False
        assert self.d_model % 2 == 0

        self.in_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=bias, **factory_kwargs)
        self.gate_proj = nn.Linear(self.d_model, 2 * self.num_head, bias=True, **factory_kwargs)

        self.conv_init = conv_init
        self.conv = conv
        if conv:
            self.conv_weight = torch.nn.Parameter(torch.empty(2 * self.d_model, d_conv, **factory_kwargs))

        self.input_norm = norm_registry[ln](self.d_model, **factory_kwargs)
        self.extra_norm = norm_registry["mh_rmsnorm"](self.num_head, self.d_model, keep_shape=True, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=bias, **factory_kwargs)
        self.init = init

    def init_weights(self, init_config):
        super().init_weights(init_config)
        if self.conv:
            init_func = util_config.instantiate(init_registry, self.conv_init, partial=True)
            init_func(self.conv_weight)
        torch.nn.init.uniform_(self.gate_proj.bias.data[:self.num_head], 1, 2047)
        self.gate_proj.bias.data[: self.num_head] = torch.log(self.gate_proj.bias.data[: self.num_head])
        self.gate_proj.bias.data[self.num_head:] = -self.gate_proj.bias.data[: self.num_head]

    def conv_bias_act_split(self, xbc):
        if self.conv:
            xbc = causal_conv1d_fn(xbc.transpose(-1, -2), self.conv_weight, activation="silu").transpose(-1, -2)
        x, b, c = torch.split(xbc, [self.d_model, self.d_model // 2, self.d_model // 2], dim=-1)
        b = b + 1.0
        c = c + 1.0
        return x, b, c

    def prepare_input(self, hidden_states) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xbcz = self.in_proj(hidden_states)
        z = xbcz[..., -self.d_model:]
        x, b, c = self.conv_bias_act_split(xbcz[..., : 2 * self.d_model])
        x, b, c = [rearrange(m, "b l (a p) -> b a l p", a=self.num_head) for m in (x, b, c)]
        return x, b, c, z

    def prepare_output(self, out, z=None):
        out = torch.sigmoid(z) * out if self.out_gating else out
        return self.out_proj(out)

    def prepare_gate(self, hidden_states):
        gates = self.gate_proj(hidden_states)
        f_gate, i_gate = map(lambda m: rearrange(m, "b l a -> b a l"), (gates[..., :self.num_head], gates[..., self.num_head:]))
        return F.logsigmoid(f_gate), F.logsigmoid(i_gate)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        seq_len = hidden_states.shape[-2]
        assert seq_len % self.chunk_size == 0
        num_chunk = seq_len // self.chunk_size
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        x, b, c, z = self.prepare_input(hidden_states)
        f_gate, i_gate = self.prepare_gate(hidden_states)
        x, b, c, f_gate, i_gate = [rearrange(m, "b a (c l) ... -> b a c l ...", c=num_chunk) for m in (x, b, c, f_gate, i_gate)]
        shortcut = x
        log_score_segsum = segsum(f_gate, i_gate)
        score_segsum_intra = torch.exp(log_score_segsum) # a dimension (b a c l t)
        # inner chunk
        quad_qk = torch.einsum("baclh,bacth,baclt->baclt", c, b, score_segsum_intra) # (b, a, c, l, t)
        quad_out = torch.einsum("baclt,bacth -> baclh", quad_qk, x)
        # inter chunk
        score_cumsum = torch.cumsum(f_gate, dim=-1) # (b a c l)
        lin_kv_chunk = torch.einsum("baclh,bacl,baclp -> bachp", b, score_segsum_intra[..., -1, :], x) # (b a c h p)
        lin_kv_chunk = F.pad(lin_kv_chunk, (0, 0, 0, 0, 1, 0)) 
        lin_score_segsum = segsum(F.pad(score_cumsum[..., -1], (1, 0)))
        lin_kv = torch.einsum("bazc,bachp->bazhp", torch.exp(lin_score_segsum), lin_kv_chunk)
        lin_out = torch.einsum("baclh,bacl,bachp -> baclp", c, torch.exp(score_cumsum), lin_kv[:, :, :-1])
        out = lin_out + quad_out
        out = self.extra_norm(out + shortcut) if self.extra_norm is not None else out
        out = rearrange(out, "b a c l p -> b (c l) (a p)")
        final_out = self.prepare_output(out, z) + block_shortcut
        return final_out, None

    def nflops(self, bs, seq_len):
        pass

    @property
    def nparams(self,):
        return sum([w.numel() for w in self.parameters()])

    @staticmethod
    def get_ckpt_name(model_config):
        return (
            model_config._name_
            + "d"
            + f"{model_config.d_model}"
            + "a"
            + f"{model_config.num_head}"
            + "outgating"
            + f"{model_config.out_gating}"
        )