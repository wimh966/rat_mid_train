class RNNCellBase:
    def __init__(
        self,
    ):
        pass

    def default_state(self, *batch_shape, d_model):
        pass

    def forward(self, input, state):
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
