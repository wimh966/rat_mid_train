import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from ....utils.registry import layer_registry, init_registry, activation_registry, norm_registry
from ....utils import config as util_config
from ...base import Base
from torch.distributed.tensor._api import DTensor
from ...op import pscan, ascan
from ..cache import RNNCache


@layer_registry.register("rnn_ascan_tp")
class RNNAscanTP(Base):

    def __init__(
        self,
        d_model,
        bias=False,
        seq_len=1024,
        init=None,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": kwargs.get("device", "cuda"),
                          "dtype": kwargs.get("dtype", torch.float32)}
        self.d_model = d_model
        assert bias is False
        self.fgate_proj = nn.Linear(d_model, d_model, bias=True, **factory_kwargs)
        self.ogate_proj = nn.Linear(d_model, d_model, bias=bias, **factory_kwargs)
        self.x_proj = nn.Linear(d_model, d_model, bias=bias, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=bias, **factory_kwargs)
        self.init = init
        self.seq_len = seq_len
        self.layer_id = kwargs.get("layer_id", 0)
        self.gate_bias = nn.Parameter(torch.empty(self.d_model, **factory_kwargs)) # for the forget gate

    def init_weights(self, init_config):
        super().init_weights(init_config)
        torch.nn.init.uniform_(self.fgate_proj.bias.data, 1, self.seq_len - 1)
        self.fgate_proj.bias.data = torch.log(self.fgate_proj.bias.data)

    def prepare_input(self, hidden_states) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.ogate_proj(hidden_states)
        x = self.x_proj(hidden_states)
        g = self.fgate_proj(hidden_states)
        return torch.sigmoid(z), x, torch.sigmoid(g.to(torch.float32))

    def prepare_output(self, out, z=None): # (out: b l p) 
        out = z * out
        return self.out_proj(out)

    def forward(self, hidden_states, cache: RNNCache=None, **kwargs):
        bs = hidden_states.shape[0]
        z, x, g = self.prepare_input(hidden_states) # (b l d)
        new_x = pscan(g.unsqueeze(-1), ((1.0 - g) * x).unsqueeze(-1)).squeeze(-1)
        if cache is not None: # (b, 1, d) 
            cache.cache[self.layer_id][cache.bs_start: cache.bs_start + bs].copy_(new_x[:, -1:, :])
        final_out = self.prepare_output(new_x, z)
        return final_out

    def step(self, hidden_states, cache: RNNCache=None, **kwargs): # (b l p) cache # (b l p)
        bs = hidden_states.shape[0]
        z, x, g = self.prepare_input(hidden_states)
        rnncache = cache.cache[self.layer_id][cache.bs_start: cache.bs_start + bs]
        if cache.seq_start == 0:
            new_x = (1.0 - g) * x
        else:
            new_x = g * rnncache + (1.0 - g) * x
        rnncache.copy_(new_x)
        final_out = self.prepare_output(new_x, z)
        return final_out

    def nflops(self, bs, seq_len):
        pass

    @property
    def nparams(self,):
        return sum([w.numel() for w in self.parameters()])

    @staticmethod
    def get_ckpt_name(model_config):
        return model_config._name_