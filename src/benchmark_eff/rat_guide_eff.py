import os
import sys
import torch
import math
import time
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

from src.model.backbone.olmo.olmo_rat_guide import OlmoRATGuide as rat_module
from src.model.embedding.pe import RoPEInterRoPE
from src.model.backbone.util import LinearTempDecay
from config import *


class RAT:

    def __init__(self, bs, seq_len, chunk_size, config: BaseConfig, dtype=torch.bfloat16):
        self.bs = bs
        self.seq_len = seq_len
        self.chunk_size = chunk_size
        self.max_num_chunk = math.ceil(self.seq_len / self.chunk_size)
        self.config = config.to_dict()
        self.dtype = dtype

    def build(self, return_cache=False):
        assert return_cache is False
        rat = rat_module(**self.config, chunk_size=self.chunk_size, fgate_dim=128, layer_id=0).cuda()
        LinearTempDecay.t_max = 20
        LinearTempDecay.start_b.cuda()
        LinearTempDecay.end_b.cuda()
        torch._dynamo.reset()
        rat = torch.compile(rat)
        rope = RoPEInterRoPE(dim=self.config.d_head, max_seq_len=self.seq_len, chunk_size=self.chunk_size, max_num_chunk=self.max_num_chunk, base=10000, device="cuda")
        return rat, rope

    def bench_train(self, seed=1005):
        torch.cuda.manual_seed(seed)
        inp = (torch.randn(self.bs, self.seq_len, self.config.d_model) * 0.02).cuda()
        model, rope = self.build()
        _, rope_kwargs = rope(0, self.seq_len, "cuda", self.dtype)

        def train():
            with torch.amp.autocast("cuda", enabled=True, dtype=self.dtype):
                out = model(inp, cache=None, **rope_kwargs)
            out.mean().backward() # also include backward time
        # warmup train()
        for i in range(10):
            train()
        torch.cuda.synchronize()
        t0 = time.time()
        for i in range(10):
            LinearTempDecay.update_ratio(i)
            print(LinearTempDecay.get_ratio())
            train()
        torch.cuda.synchronize()
        t2 = time.time()
        print(t2 - t0)

if __name__ == "__main__":
    config = Config2()
    seq_list = [4096, 8192, 16384, 32768, 65536, 131072, 262144]
    bs_list = [64, 32, 16, 8, 4, 2, 1]
    model = RAT(2, 4096, 4, config)
    model.bench_train()
