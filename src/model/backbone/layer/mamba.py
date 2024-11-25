from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
from mamba_ssm import Mamba2
import math
import torch
from ....utils.registry import layer_registry
from ...base import Base


@layer_registry.register("mamba2")
class WrapMamba2(Mamba2, Base):  # attention + ln + residual connection

    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        expand=2,
        chunk_size=256,
        bias=False,
        conv_bias=False,
        init=None,
        norm_eps=1e-5,
        **kwargs,
    ):
        factory_kwargs = {
            "device": kwargs.get("device", "cuda"),
            "dtype": kwargs.get("dtype", torch.float32),
        }
        # there is no way to pass the norm_eps in the block
        super().__init__(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            bias=bias,
            chunk_size=chunk_size,
            conv_bias=conv_bias,
            **factory_kwargs,
        )
        self.d_model = d_model
        self.input_norm = RMSNormGated(self.d_model, eps=norm_eps, norm_before_gate=False, group_size=self.d_model, **factory_kwargs)

        # do init on its own
        # self.apply(lambda module: self._init_weights(module=module, init_config=init))

    def forward(
        self, hidden_states, return_state=False, **kwargs
    ):  # TODO: deal with return_state == True, get the state
        shortcut = hidden_states
        hidden_states = self.input_norm(hidden_states)
        out = super().forward(hidden_states)
        return out + shortcut, None

    def step(
        self, hidden_states, state=None, **kwargs
    ):  # TODO: the state is not justified here. There are some bugs.
        pass

    def nflops(self, bs, seq_len):  # TODO: check here, in fact. I'm not very sure
        num_chunks = math.ceil(seq_len, self.chunk_size)
        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        proj_flops = (
            2 * bs * seq_len * self.d_model * d_in_proj
            + 2 * bs * seq_len * self.d_inner * self.d_model
        )
        cross_flops = (
            2
            * bs
            * (
                num_chunks
                * (
                    self.chunk_size * self.chunk_size * (self.d_state + self.d_inner)
                )  # intra chunks
                + num_chunks
                * (self.d_inner * self.chunk_size * self.d_state * 2)  # inter chunks
            )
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
            + "c"
            + f"{model_config.chunk_size}"
            + "e"
            + f"{model_config.expand}"
        )
