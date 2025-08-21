# import subprocess
# import os
# import subprocess
# from concurrent.futures import ThreadPoolExecutor

# with open("dolmino_50B.txt") as f:
#     urls = [line.strip() for line in f if line.strip()]

# def download(url):
#     subprocess.run([
#         "wget", "-c",
#         "-P", "/capstor/store/cscs/swissai/infra01/users/xwei/datasets/dolmino_mix_50B",
#         "--force-directories", url
#     ])

# with ThreadPoolExecutor(max_workers=64) as ex:  # 16 并发
#     ex.map(download, urls)

import os
import numpy as np
import random
from pathlib import Path
cache_dir = "/capstor/store/cscs/swissai/infra01/users/xwei/datasets/dolmino_mix_50B"

root = Path(cache_dir)
files = list(root.rglob("*.npy"))
random.seed(1234)
random.shuffle(files)
print(files[:10])
print(len(files))
dtype = np.uint32
total_tokens = 0
for f in files:
    n = os.path.getsize(f) // np.dtype(dtype).itemsize
    total_tokens += n

print(total_tokens)
all_arr = np.memmap(os.path.join(cache_dir, "olmo_train.bin"), dtype=dtype, mode="w+", shape=(total_tokens,))

st = 0
cnt = 0 
for f in files:
    n = os.path.getsize(f) // np.dtype(dtype).itemsize
    arr = np.memmap(f, dtype=dtype, mode="r", shape=(n,))
    all_arr[st: st + n] = arr[:]
    st += len(arr)
    cnt += 1
    if cnt % 10 == 0:
        all_arr.flush()

all_arr.flush()