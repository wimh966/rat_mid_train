from causal_conv1d import causal_conv1d_fn
import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from einops import rearrange, repeat
from ....utils.registry import layer_registry, activation_registry, norm_registry
from ...base import Base
from ...op import pscan


# parallel scan for speed
@layer_registry.register("rnn_attention_parallel_lowrank")
class RNNAttentionParallelLowRank(Base):

    def __init__(
        self,
        d_model,
        expand_qk=1.0, # made for the cross-chunk
        expand_v=1.0,
        num_head=8,
        num_head_qk=8,
        d_head_bc=1,
        bias=False,
        out_gating=False,
        extra_norm=False,
        act_fn="silu", # silu, identity
        init=None,
        chunk_size=32,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": kwargs.get("device", "cuda"),
                          "dtype": kwargs.get("dtype", torch.float32)}
        self.chunk_size = chunk_size
        self.d_model = d_model
        self.d_v = int(d_model * expand_v)
        self.d_qk = int(d_model * expand_qk)
        self.num_head = num_head
        self.num_head_qk = num_head_qk
        assert self.d_model % self.num_head == 0
        assert self.d_qk % self.num_head_qk == 0
        assert self.num_head_qk == self.num_head

        self.d_head_qk = self.d_qk // self.num_head_qk
        self.d_head_v = self.d_v // self.num_head
        self.d_head_bc = d_head_bc
        self.out_gating = out_gating

        assert self.d_qk % (2 * self.d_head_bc) == 0
        assert self.d_v % (2 * self.d_head_bc) == 0
        self.kv = nn.Parameter(torch.empty(self.d_qk // 2 // self.d_head_bc, self.d_model, **factory_kwargs))
        self.ku = nn.Parameter(torch.empty(self.d_qk * self.d_head_bc, self.d_qk // 2 // self.d_head_bc, **factory_kwargs))
        self.xv = nn.Parameter(torch.empty(self.d_v // 2 // self.d_head_bc, self.d_model, **factory_kwargs))
        self.xu = nn.Parameter(torch.empty(self.d_v * self.d_head_bc, self.d_v // 2 // self.d_head_bc, **factory_kwargs))
        d_g = self.d_qk + self.d_v
        self.gv = nn.Parameter(torch.empty(d_g // 2 // self.d_head_bc, self.d_model, **factory_kwargs))
        self.gu = nn.Parameter(torch.empty(d_g * self.d_head_bc, d_g // 2 // self.d_head_bc, **factory_kwargs))
        self.gate_bias = nn.Parameter(torch.empty(d_g * self.d_head_bc, **factory_kwargs))
        self.in_proj_zq = nn.Linear(self.d_model, (self.d_v if self.out_gating else 0) + self.d_qk, bias=False, **factory_kwargs)
        self.act_fn = activation_registry.get(act_fn, act_fn)
        self.input_norm = norm_registry["rmsnorm"](self.d_model, **factory_kwargs)
        # group norm per head
        self.extra_norm_v = norm_registry["rmsnorm"](self.d_v, **factory_kwargs) if extra_norm else None
        self.extra_norm_qk = norm_registry["rmsnorm"](self.d_qk, **factory_kwargs) if extra_norm else None
        self.out_proj = nn.Linear(self.d_v, self.d_model, bias=bias, **factory_kwargs)
        self.init = init
        self.apply(lambda module: self._init_weights(module, init))

    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)
        if self.chunk_size != 1:
            torch.nn.init.uniform_(self.gate_bias.data, 1, self.chunk_size - 1)
            self.gate_bias.data = torch.log(self.gate_bias.data)
        self.ku, self.kv, self.xu, self.xv, self.gu, self.gv = map(
            lambda m: nn.init.normal_(m, std=0.02), (self.ku, self.kv, self.xu, self.xv, self.gu, self.gv))

    def prepare_input(self, hidden_states, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        k = torch.einsum("eh,hp,blp -> ble", self.ku, self.kv, hidden_states)
        x = torch.einsum("eh,hp,blp -> ble", self.xu, self.xv, hidden_states)
        g = torch.einsum("eh,hp,blp -> ble", self.gu, self.gv, hidden_states) + self.gate_bias
        zq = self.in_proj_zq(hidden_states)
        z, q = torch.split(zq, [self.d_v if self.out_gating else 0, self.d_qk], dim=-1)
        return z, q, self.act_fn(k), self.act_fn(x), torch.sigmoid(g)

    def prepare_output(self, out, z=None): # (out: b l p) 
        out = torch.sigmoid(z) * out if self.out_gating else out
        return self.out_proj(out)

    def forward(self, hidden_states, return_state=False, **kwargs):
        assert return_state is False
        seq_len = hidden_states.shape[-2]
        assert seq_len % self.chunk_size == 0
        num_chunk = seq_len // self.chunk_size
        block_shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        z, q, k, x, g = self.prepare_input(hidden_states, **kwargs)
        q = rearrange(q * self.d_head_qk ** -0.5, "b (c l) (a p) -> b a c l p", c=num_chunk, a=self.num_head_qk)
        k, x, g = [rearrange(m, "b (c l) p -> (b c) l p", c=num_chunk) for m in (k, x, g)]
        scan_out = pscan(g.unsqueeze(-1), ((1.0 - g) * torch.cat([k, x], dim=-1)).unsqueeze(-1)).squeeze(-1)
        intra_k = self.extra_norm_qk(torch.einsum("ph,he,ble -> blp", self.kv.T, self.ku.T, scan_out[..., :self.d_qk]))
        intra_x = self.extra_norm_v(torch.einsum("ph,he,ble -> blp", self.xv.T, self.xu.T, scan_out[..., self.d_qk:]))
        intra_x, intra_k = [rearrange(m, "(b c) l (a p) -> b a c l p", c=num_chunk, a=self.num_head) for m in (intra_x, intra_k)]
        intra_qk = torch.einsum("baclp,baclp->bacl", q, intra_k)
        mask = torch.tril(torch.ones(num_chunk, num_chunk, dtype=torch.bool, device="cuda"), diagonal=-1)
        inter_qk = torch.einsum("baclp,bazh->baclz", q, intra_k[..., -1, :]).transpose(-2, -3).masked_fill(~mask, -torch.inf).transpose(-2, -3)
        attn_score = F.softmax(torch.cat([inter_qk, intra_qk.unsqueeze(-1)], dim=-1), dim=-1, dtype=torch.float32).to(k.dtype)  # (b a c l z+1)
        inter_out = torch.einsum("baclz, bazp -> baclp", attn_score[..., :-1], intra_x[..., -1, :])
        out = inter_out + attn_score[..., -1:] * intra_x # b a c l p
        out = rearrange(out, "b a c l p -> b (c l) (a p)")
        final_out = self.prepare_output(out, z) + block_shortcut
        return final_out, None

    def nflops(self, bs, seq_len):
        pass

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
            + "a"
            + f"{model_config.num_head}"
            + "outgating"
            + f"{model_config.out_gating}"
        )