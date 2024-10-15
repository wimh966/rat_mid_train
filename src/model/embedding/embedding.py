import torch
import torch.nn as nn
from ...utils.registry import embedding_registry
from ..op import RotaryEmbedding


@embedding_registry.register("base")
class BaseEmbedding(nn.Module):

    def __init__(
        self,
    ):
        super().__init__()

    @torch.no_grad()
    def _init_weights(self, module, init_config):
        """initialize the weight"""
        if init_config._name_ == "fixed":
            initializer_range = init_config.initializer_range
            if isinstance(module, nn.Embedding):
                module.weight.data.normal_(mean=0.0, std=initializer_range)
        elif init_config._name_ == "torch":
            pass
        elif init_config._name_ == "xavier":
            if isinstance(module, nn.Embedding):  # (vocab_size, hidden states)
                module.weight.data.normal_(
                    mean=0.0, std=(module.weight.data.shape[-1] ** -0.5)
                )
        else:
            raise NotImplementedError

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
        return ""


@embedding_registry.register("lm")
class LMEmbedding(BaseEmbedding):

    def __init__(
        self,
        vocab_size,
        d_model,
        seq_len,
        embd_drop=0.0,
        pos_emb: dict = None,
        init: dict = None,
        **kwargs,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.seq_len = seq_len
        self.embd_drop = embd_drop
        self.pos_emb = pos_emb
        self.wte = nn.Embedding(
            vocab_size,
            d_model,
            device=kwargs.get("device", "cuda"),
            dtype=kwargs.get("dtype", torch.float32),
        )
        # adjust the key rotary positional embedding
        if pos_emb._name_ == "absolute":
            self.wpe = nn.Embedding(seq_len, self.d_model)
        elif pos_emb._name_ == "rope":
            self.wpe = RotaryEmbedding(
                kv_channels=pos_emb.kv_channels,  # defined in the config file attn_dim // num_q_heads,
                rotary_interleaved=pos_emb.rotary_interleaved,
                seq_len_interpolation_factor=pos_emb.seq_len_interpolation_factor,
                rotary_base=pos_emb.rotary_base,
            )
        elif pos_emb._name_ == "empty":
            pass
        else:
            raise NotImplementedError

        self.drop = nn.Dropout(embd_drop)
        self.apply(lambda module: self._init_weights(module=module, init_config=init))

    def forward(self, input_ids, seq_start=0):  # the position of seq_start
        bs, seq = input_ids.shape
        seq_end = seq_start + seq

        inputs_embeds = self.wte(input_ids)
        if self.pos_emb._name_ == "absolute":
            position_ids = (
                torch.arange(
                    seq_start, seq_end, dtype=torch.long, device=input_ids.device
                )
                .unsqueeze(0)
                .view(-1, seq)
            )
            position_embeds = self.wpe(position_ids)
            hidden_states = inputs_embeds + position_embeds
        elif self.pos_emb._name_ in ["empty", "rope"]:
            hidden_states = inputs_embeds
        else:
            raise NotImplementedError
        hidden_states = self.drop(hidden_states)
        if self.pos_emb._name_ == "rope":  # designed for attention
            rotary_seq_len = self.seq_len
            rotary_pos_emb = self.wpe(rotary_seq_len)
            rotary_pos_emb = (rotary_pos_emb,) * 2
            q_pos_emb, k_pos_emb = rotary_pos_emb
            q_pos_emb = q_pos_emb[seq_start:seq_end, ...]
            k_pos_emb = k_pos_emb[:seq_end, ...]
            return hidden_states, {"rotary_pos_emb": (q_pos_emb, k_pos_emb)}
        else:
            return hidden_states, {}

    def step(self, input_ids, seq_start=0):
        return self.forward(input_ids, seq_start)

    @torch.no_grad()
    def _init_weights(self, module, init_config):
        super()._init_weights(module, init_config)

    @property
    def d_input(self):
        return self.vocab_size

    @property
    def d_output(self):
        return self.d_model

    def nflops(self, bs, seq_len):
        return 0

    @property
    def nparams(
        self,
    ):
        return self.d_input * self.d_output

    @property
    def vocab_embedding(
        self,
    ):
        return self.wte

    @staticmethod
    def get_ckpt_name(model_config):
        return f"pos{model_config.pos_emb._name_}"
