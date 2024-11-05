import torch
import torch.nn as nn
from ...utils.registry import embedding_registry
from ..base import Base


class RotaryEmbedding(nn.Module):

    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Build here to make `torch.jit.trace` work.
        self._set_cos_sin_cache(
            seq_len=max_position_embeddings, device=self.inv_freq.device, dtype=torch.get_default_dtype()
        )

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)

        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1) # (b a l h)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)

        return (
            self.cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
        )



@embedding_registry.register("lm")
class LMEmbedding(Base):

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
                dim=pos_emb.k_channels,
                max_position_embeddings=seq_len,
                base=pos_emb.base,
                device=kwargs.get("device", "cuda")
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
            rotary_seq_len = hidden_states.shape[-2]
            rotary_pos_emb = self.wpe(rotary_seq_len)
            rotary_pos_emb = (rotary_pos_emb,) * 2
            q_pos_emb, k_pos_emb = rotary_pos_emb
            q_pos_emb = q_pos_emb[seq_start:seq_end, ...]
            k_pos_emb = k_pos_emb[:seq_end, ...]
            return hidden_states, {"rotary_pos_emb": (q_pos_emb, k_pos_emb)}
        else:
            return hidden_states, {}

    def step(self, input_ids, seq_start=0): # (B, 1, D) step: seq_first
        bs, seq = input_ids.shape
        seq_end = seq_start + seq # one token one time
        assert seq == 1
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
        return model_config._name_ + f"pos{model_config.pos_emb._name_}"
