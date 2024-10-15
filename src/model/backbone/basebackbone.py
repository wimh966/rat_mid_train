import torch
import torch.nn as nn
import transformer_engine.pytorch as te
from .layer import CustomLinear  # send the bias later
from ...utils.registry import backbone_registry


@backbone_registry.register("base")
class BaseBackbone(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()

    @torch.no_grad()
    def _init_weights(self, module, init_config): # be careful. initialization of nn.Parameter needed to be defined alone
        """initialize the weight"""
        if init_config._name_ == "fixed":
            initializer_range = init_config.initializer_range
            if isinstance(module, (nn.Linear, CustomLinear)):
                module.weight.data.normal_(mean=0.0, std=initializer_range)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.data.normal_(mean=0.0, std=initializer_range)
            elif isinstance(module, (nn.LayerNorm, te.LayerNorm, te.RMSNorm)):
                if hasattr(module, "bias"):
                    module.bias.data.zero_()
                module.weight.data.fill_(1.0)
        elif init_config._name_ == "torch":
            pass # we use torch initialization
        elif init_config._name_ == "xavier":
            if isinstance(module, (nn.Linear, CustomLinear)):
                module.weight.data.normal_(mean=0.0, std=(module.weight.data.shape[-1] ** -0.5))
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.data.normal_(mean=0.0, std=(module.weight.data.shape[-1] ** -0.5))
            elif isinstance(module, (nn.LayerNorm, te.LayerNorm, te.RMSNorm)):
                if hasattr(module, "bias"):
                    module.bias.data.zero_()
                module.weight.data.fill_(1.0)
        else:
            raise NotImplementedError

    def forward(
        self,
    ):
        pass

    @property
    def d_input(self):
        pass

    @property
    def d_output(self):
        pass

    @property
    def nparams(
        self,
    ):
        pass

    # flops shouldn't be marked as a property
    def nflops(
        self,
    ):
        pass

    @staticmethod
    def get_ckpt_name(model_config):
        return ""
