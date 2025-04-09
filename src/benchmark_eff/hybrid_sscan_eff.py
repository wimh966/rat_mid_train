import os
import sys
import torch
import math
from triton.testing import do_bench
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)
from src.utils.registry import get_all_registries
registries = get_all_registries()
import src.model
import src.task
import src.optim
import src.data
for registry in registries:
    registry._is_register = False

from src.model.backbone.hybrid import HybridSscanRNNFullInterRoPE
from src.model.embedding.rope import IntraAbInterRoPE
from src.model.backbone.cache import HybridRNNCache
from config import *


class Hybrid:

    def __init__(self, bs, seq_len, chunk_size, config: BaseConfig, dtype=torch.bfloat16):
        self.bs = bs
        self.seq_len = seq_len
        self.chunk_size = chunk_size
        self.max_num_chunk = math.ceil(self.seq_len / self.chunk_size)
        self.config = config.to_dict()
        self.dtype = dtype

    def build(self, return_cache=False):
        hybrid = HybridSscanRNNFullInterRoPE(**self.config, ngroups=2, chunk_size=self.chunk_size, layer_id=0).cuda()
        rope = IntraAbInterRoPE(dim=self.config.d_model, rope_dim=self.config.d_head, 
                                max_chunk_size=self.chunk_size, chunk_size=self.chunk_size,
                                max_num_chunk=self.max_num_chunk, base=10000, device="cuda")
        if return_cache:
            cache = HybridRNNCache(self.bs, self.max_num_chunk, self.config.num_head, self.config.d_head, self.config.d_model,
                                    1, dtype=self.dtype, device="cuda")
            return torch.compile(hybrid), rope, cache
        return torch.compile(hybrid), rope

    def bench_train(self, seed=1005):
        torch.cuda.manual_seed(seed)
        inp = (torch.randn(self.bs, self.seq_len, self.config.d_model) * 0.02).cuda()
        model, rope = self.build()
        _, rope_kwargs = rope(0, self.seq_len, "cuda", self.dtype)
        def train():
            with torch.amp.autocast("cuda", enabled=True, dtype=self.dtype):
                out = model(inp, cache=None, **rope_kwargs)
            out.mean().backward() # also include backward time
        return do_bench(train)

    @torch.no_grad()
    def bench_context(self, seed=1005):
        torch.cuda.manual_seed(seed)
        inp = (torch.randn(self.bs, self.seq_len, self.config.d_model) * 0.02).cuda()
        model, rope, cache = self.build(return_cache=True)
        model.eval()
        cache.seq_start = 0
        cache.bs_start = 0
        cache.chunk_start = 0
        _, rope_kwargs = rope(0, self.seq_len, "cuda", self.dtype)
        @torch.amp.autocast("cuda", enabled=True, dtype=self.dtype)
        def context():
            model(inp, cache=cache, **rope_kwargs)
        return do_bench(context)

    @torch.no_grad()
    def bench_gen(self, seed=1005):
        torch.cuda.manual_seed(seed) # just test the last one, should be enough
        inp = (torch.randn(self.bs, 1, self.config.d_model) * 0.02).cuda()
        model, rope, cache = self.build(return_cache=True)
        model.eval()
        cache.seq_start = self.seq_len - 1
        cache.bs_start = 0
        cache.chunk_start = (self.seq_len - 1) // self.chunk_size
        _, rope_kwargs = rope.step(self.seq_len - 1, self.seq_len, "cuda", self.dtype)
        @torch.amp.autocast("cuda", enabled=True, dtype=self.dtype)
        def gen():
            model.step(inp, cache=cache, **rope_kwargs)
        return do_bench(gen)


if __name__ == "__main__":
    config = Config2()
    seq_list = [4096, 8192, 16384, 32768, 65536, 131072, 262144]
    bs_list = [64, 32, 16, 8, 4, 2, 1]
    for i in range(7):
        print("seq: {}, bs: {}".format(seq_list[i], bs_list[i]))
        model = Hybrid(bs_list[i], seq_list[i], 16, config)
        # train_ms = model.bench_train()
        train_ms = 0
        context_ms = model.bench_context()
        gen_ms = model.bench_gen()
        print("train: {:.2f}, context: {:.2f}, gen: {:.4f}".format(train_ms, context_ms, gen_ms))
    # bs_gen_list = [64, 128, 256, 512, 1024, 4096]
    # for seq in seq_list:
    #     result = []
    #     for bs in bs_gen_list:
    #         model = Hybrid(bs, seq, 2048, config)
    #         try:
    #             gen_ms = model.bench_gen()
    #             result.append(str(round(gen_ms, 2)))
    #         except Exception as e:
    #             result.append("OOM")
    #     print(f"seq: {seq}, bs: {'/'.join(result)}")
