import torch.nn as nn
import torch
import transformer_engine.pytorch as te
from ..utils.registry import init_registry
from ..utils import config as util_config


class Base(nn.Module):

    def __init__(
        self,
    ):
        super().__init__()

    @torch.no_grad()
    def _init_weights(
        self, module, init_config
    ):  # be careful. initialization of nn.Parameter needed to be defined alone
        """initialize the weight"""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            init_func = util_config.instantiate(
                init_registry, init_config, partial=True
            )
            init_func(
                weight=module.weight,
                bias=module.bias if hasattr(module, "bias") else None,
            )
        elif isinstance(module, (nn.LayerNorm, te.LayerNorm, te.RMSNorm)):
            module.weight.data.fill_(1.0)
            if getattr(module, "bias", None) is not None:
                module.bias.data.zero_()
        else:
            pass

    @property
    def d_input(self):
        pass

    @property
    def d_output(self):
        pass

    def nflops(
        self,
    ):
        pass

    @property
    def nparams(
        self,
    ):
        pass

    @staticmethod
    def get_ckpt_name(model_config):
        return model_config._name_


class Identity(Base):

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x, *args, **kwargs):
        return x

    @property
    def nparams(
        self,
    ):
        return 0

    def nflops(self, *args, **kwargs):
        return 0

    @staticmethod
    def get_ckpt_name(model_config):
        return model_config._name_
