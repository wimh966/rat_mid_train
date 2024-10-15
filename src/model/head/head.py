import torch
import torch.nn as nn
from ...utils.registry import head_registry


@head_registry.register("base")
class BaseHead(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()

    @torch.no_grad()  # abstract this function out if there are multiple heads
    def _init_weights(self, module, init_config):
        """initialize the weight"""
        if init_config._name_ == "fixed":
            initializer_range = init_config.initializer_range
            if isinstance(module, (nn.Linear)):
                module.weight.data.normal_(mean=0.0, std=initializer_range)
                if module.bias is not None:
                    module.bias.data.zero_()
        elif init_config._name_ == "torch":
            pass
        elif init_config._name_ == "xavier":
            if isinstance(module, nn.Linear):
                # (vocab_size, hidden states)
                module.weight.data.normal_(mean=0.0, std=(module.weight.data.shape[-1] ** -0.5))
                if module.bias is not None:
                    module.bias.data.zero_()
        else:
            raise NotImplementedError

    def forward(
        self,
    ):
        pass

    @property
    def d_input(self):
        return self.d_model

    @property
    def d_output(self):
        return self.vocab_size

    def nflops(self):
        pass

    @property
    def nparams(
        self,
    ):
        return self.d_input * self.d_output
    
    @staticmethod
    def get_ckpt_name(model_config):
        return ""


@head_registry.register("lm")
class LMHead(BaseHead):

    def __init__(self, vocab_size, d_model, init: dict = None, **kwargs):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False,
            device=kwargs.get("device", "cuda"),
            dtype=kwargs.get("dtype", torch.float32),
        )

        self.apply(
            lambda module: self._init_weights(module=module, init_config=init)
        )

    @torch.no_grad()
    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)

    def forward(self, input):
        lm_logits = self.lm_head(input)
        return lm_logits

    def step(self, input):
        return self.forward(input)

    @property
    def d_input(self):
        return self.d_model

    @property
    def d_output(self):
        return self.vocab_size

    def nflops(self, bs, seq_len):
        return 2 * bs * seq_len * self.d_input * self.d_output

    @property
    def nparams(
        self,
    ):
        return self.d_input * self.d_output

    @property
    def vocab_head(
        self,
    ):
        return self.lm_head
