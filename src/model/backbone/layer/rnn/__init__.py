import torch.nn as nn

class RNNCellBase(nn.Module):

    def __init__(
        d_input, 
        d_model,
        bias=True,
        num_chunks=1,
        act_fn = "tanh",
        init: dict = None,
        **kwargs,
    ):
        pass

    def forward(self, input, state):
        pass

    def nflops(self, bs):
        pass

    @property
    def nparams(
        self,
    ):
        pass

    @property
    def d_state(
        self,
    ):
        pass
      
    @property
    def d_state(
        self,
    ):
        pass

    @property
    def d_input(
        self,
    ):
        pass

    @property
    def d_output(
        self,
    ):
        pass
