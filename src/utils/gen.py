import torch
import math
import copy
from datasets import load_dataset
from transformers import LlamaTokenizer
import torch.nn.functional as F
from ..model.backbone.cache import AttentionCache, LocalAttentionCache, RNNCache, RATCache


def get_cache(config):
    def get_attention_cache(bs, seq_len, num_layers, seq_cell):
        cache = AttentionCache(bs, seq_len, seq_cell.num_head, seq_cell.d_head, num_layers, dtype=torch.bfloat16, device="cuda")
        return cache

    def get_rnn_cache(bs, seq_len, num_layers, seq_cell):
        cache = RNNCache(bs, seq_cell.d_model, num_layers, dtype=torch.bfloat16, device="cuda")
        return cache

    def get_rat_cache(bs, seq_len, num_layers, seq_cell):
        max_num_chunk = math.ceil(seq_len / seq_cell.chunk_size)
        cache = RATCache(bs, max_num_chunk, seq_cell.chunk_size, seq_cell.num_head, seq_cell.d_head, seq_cell.d_model, num_layers, dtype=torch.bfloat16, device="cuda")
        return cache

    def get_local_attention_cache(bs, seq_len, num_layers, seq_cell):
        cache = LocalAttentionCache(bs, seq_cell.window_size, seq_cell.num_head, seq_cell.d_head, num_layers, dtype=torch.bfloat16, device="cuda")
        return cache

    cache_factory = {
        "attention": get_attention_cache,
        "olmo_attention": get_attention_cache,
        "rnn": get_rnn_cache,
        "rat": get_rat_cache,
        "olmo_rat": get_rat_cache,
        "local_attention": get_local_attention_cache,
    }
    if "interleave" in config.model.backbone._name_:
        num_seq_cell1 = config.model.backbone.num_layers // config.model.backbone.interleave_step
        cache_fn = cache_factory[config.model.backbone.seq_cell._name_]
        cache_0 = cache_fn(config.data.batch_size, config.data.seq_len, config.model.backbone.num_layers - num_seq_cell1, config.model.backbone.seq_cell)
        cache_fn = cache_factory[config.model.backbone.seq_cell1._name_]
        cache_1 = cache_fn(config.data.batch_size, config.data.seq_len, num_seq_cell1, config.model.backbone.seq_cell1)
        return (cache_0, cache_1)
    else:
        cache_fn = cache_factory[config.model.backbone.seq_cell._name_]
        cache = cache_fn(config.data.batch_size, config.data.seq_len, config.model.backbone.num_layers, config.model.backbone.seq_cell)
        return cache


max_new_tokens_dict = {
    "narrativeqa_summary": 128,
    "narrativeqa_text": 128,
    "narrativeqa_full": 128,
    "qmsum": 384,
    "qasper": 128,
    "multifieldqa_en": 64,
    "multifieldqa_zh": 64,
    "hotpotqa": 32,
    "2wikimqa": 32,
    "musique": 32,
    "wikisum": 256,
    "dureader": 128,
    "govreport": 512,
    "multi_news": 512,
    "vcsum": 512,
    "trec": 64,
    "triviaqa": 32,
    "samsum": 128,
    "lsht": 64,
    "passage_count": 32,
    "passage_retrieval_en": 32,
    "passage_retrieval_zh": 32,
    "lcc": 64,
    "repobench-p": 64
}


cache_dir = "/claire-rcp-scratch/shared/xwei/dataset/sft/downloads"


def get_test_set(data):
    return load_dataset('THUDM/LongBench', data, split="test", cache_dir=cache_dir)


def apply_repetition_penalty(logits, input_ids, penalty=1.2):
    token_tensor = torch.tensor(input_ids, dtype=torch.long, device=logits.device).unsqueeze(0).unsqueeze(1)
    score = logits.gather(2, token_tensor)  # shape: (B, 1, D)
    score = torch.where(score < 0, score * penalty, score / penalty)
    logits.scatter_(2, token_tensor, score)


@torch.no_grad()
def generate_greedy_search(
    model,
    cache,
    config,
    input_ids: torch.Tensor,
    seq_start: int = 2048,
    max_new_tokens: int=-1,
    enc=None,
    repetition_penalty=1.0,
):
    """
    Beam search decoding.
    model: your model, must return logits of shape [B, 1, V]
    input_ids: [B, 1]
    returns: [B, 1 + max_new_tokens]
    """
    if enc is None:
        enc = LlamaTokenizer.from_pretrained("huggyllama/llama-7b", cache_dir=cache_dir)
    if max_new_tokens == -1:
        max_new_tokens = max_new_tokens_dict.get(config.data._name_, 128)
    generated = []
    generated.append(input_ids.item())
    for step in range(seq_start, seq_start + max_new_tokens):
        if isinstance(cache, tuple):
            cache[0].set_seq(step)
            cache[1].set_seq(step)
        else:
            cache.set_seq(step)
        logits = model.step(input_ids=input_ids, seq_start=step, cache=cache).to(torch.float32).contiguous()
        if repetition_penalty != 1.0:
            apply_repetition_penalty(logits, generated, repetition_penalty)
        next_token = torch.argmax(logits, dim=-1)  # [B, 1]
        input_ids = next_token
        generated.append(next_token.item())
        if torch.all(next_token.squeeze(1) == config.data.ignore_input_index):
            break
    generated = enc.decode(generated, skip_special_tokens=True)
    return generated

@torch.no_grad()
def beam_search_generate(
    model,
    cache,
    config,
    input_ids: torch.Tensor,
    seq_start: int = 2048,
):
    raise NotImplementedError
    beam_size = 1
    device = input_ids.device
    B, T = input_ids.shape
    assert B == 1
    V = config.data.vocab_size
    # Step 1: Expand input and cache to [B * beam, ...]
    input_ids = input_ids.unsqueeze(1).expand(B, beam_size, T).reshape(B * beam_size, T)
    cache.expand_cache(beam_size)

    # Step 2: Init beam scores
    beam_scores = torch.zeros((B, beam_size), device=device)
    beam_scores[:, 1:] = -1e9  # only keep first beam active initially
    beam_scores = beam_scores.view(-1)
    max_new_tokens = max_new_tokens_dict.get(config.data._name_)
    generated = input_ids  # [B * beam, 1]

    for step in range(seq_start, seq_start + max_new_tokens):
        cache.set_seq(step)
        logits = model.step(input_ids=input_ids, seq_start=step, cache=cache).to(torch.float32)
        next_token_logits = logits[:, -1, :]
        log_probs = F.log_softmax(next_token_logits, dim=-1)  # [B*beam_size, V]
        log_probs = log_probs + beam_scores[:, None]  # [B*beam_size, V]
        log_probs = log_probs.view(B, beam_size * V)
        topk_log_probs, topk_indices = torch.topk(log_probs, beam_size, dim=-1)  # [B, beam]

        beam_indices = topk_indices // V  # [B, beam]
        token_indices = topk_indices % V  # [B, beam]

        new_input_ids = []
        new_generated = []
        new_cache = copy.deepcopy(cache)
        for beam in range(beam_size):
            idx = beam_indices[0, beam]
            token = token_indices[0, beam]
            new_input_ids.append(token)
            new_generated.append(torch.cat([generated[idx], token.view(1)], dim=0))
            for l, (k, v) in cache.cache.items():
                new_cache.cache[l][0][beam].copy_(k[idx])
                new_cache.cache[l][1][beam].copy_(v[idx])
        input_ids = torch.stack(new_input_ids).unsqueeze(-1)  # [B * beam, 1]
        generated = new_generated
        cache = new_cache
        beam_scores = topk_log_probs.view(-1)

        if all(seq[-1] == config.data.ignore_input_index for seq in generated):
            break

    # Pick best beam per batch
    sequences = torch.stack(generated).view(B, beam_size, -1)
    beam_scores = beam_scores.view(B, beam_size)
    best = beam_scores.argmax(dim=-1)
    del new_cache
    generated = torch.stack([sequences[b, best[b]] for b in range(B)])
    return None