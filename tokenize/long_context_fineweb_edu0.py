import os
import numpy as np
from datasets import Dataset, load_dataset
from argparse import ArgumentParser
from tqdm import tqdm
from transformers import LlamaTokenizer
from huggingface_hub import list_repo_tree
import shutil


cache_dir = "/claire-rcp-scratch/shared/xwei/dataset/fineweb_edu_8K/"
repo_id = "HuggingFaceFW/fineweb-edu" # 8TB
repo_tree = list_repo_tree(repo_id, repo_type="dataset", revision="main", path_in_repo="data")
repo_files = list(repo_tree)
files = [file.path for file in repo_files]


def tokenize(tokenizer, num_proc, dataset) -> Dataset:
    if tokenizer == "llama":
        enc = LlamaTokenizer.from_pretrained("huggyllama/llama-7b")
        eos_tokens = enc("</s>", truncation=False, padding=False, add_special_tokens=False)["input_ids"]
        def tokenize_process(example):
            ids = enc(example["text"], truncation=False, padding=False, add_special_tokens=False)["input_ids"]
            ids = ids + eos_tokens
            out = {'ids': ids, 'len': len(ids)}
            return out
    else:
        raise NotImplementedError
 
    tokenized = dataset.map(
        tokenize_process,
        desc="tokenizing the splits",
        num_proc=num_proc,
    )
    print(tokenized)
    return tokenized


def save_to_npmemmap(dset, path):
    filename = os.path.join(cache_dir, f"{path}.bin")
    dtype = np.uint16  # (can do since enc.max_token_value == 32000 is < 2**16)
    arr_len = np.sum(dset['len'], dtype=np.uint64)
    arr = np.memmap(filename, dtype=dtype, mode="w+", shape=(arr_len,))
    total_batches = 1024

    idx = 0
    for batch_idx in tqdm(range(total_batches), desc=f"writing {filename}"):
        # Batch together samples for faster write
        batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format("numpy")
        # Write into mmap
        arr_batch = np.concatenate(batch["ids"])
        arr[idx : idx + len(arr_batch)] = arr_batch
        idx += arr_batch.shape[0]
    arr.flush()


def main(args):
    files.reverse()
    for file in files[args.st: args.st + 10]:
        file = file.replace("data/", "")
        dataset = load_dataset("HuggingFaceFW/fineweb-edu", file)
        long_text = dataset.filter(
            lambda example: example["token_count"] >= 8 * 1000,
            batched=True,
            num_proc=args.num_proc).shuffle(seed=42)
        long_text.save_to_disk(f"/claire-rcp-scratch/shared/xwei/dataset/fineweb_edu_8K/{file}")
        # tokenized_dataset = tokenize(args.tokenizer, args.num_proc, long_text)
        # save_to_npmemmap(tokenized_dataset, file)


def parse_args():
    parser = ArgumentParser(description="Convert dataset into MDS format, optionally concatenating and tokenizing")
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--num_proc", type=int, required=True, default=None)
    parser.add_argument("--st", type=int, required=True, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
