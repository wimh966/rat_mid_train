from argparse import ArgumentParser
import os
import tiktoken
from datasets import load_dataset
from itertools import chain
import numpy as np
from tqdm import tqdm
from transformers import LlamaTokenizer, AutoTokenizer

cache_dir = "/claire-rcp-scratch/shared/xwei/dataset/wikitext-103/"
train_dir = os.path.join(cache_dir, "train.txt")
val_dir = os.path.join(cache_dir, "valid.txt")


def tokenize(tokenizer, num_proc, dataset, max_length):

    if tokenizer == "llama": # sentencepiece BPE
        enc = LlamaTokenizer.from_pretrained("huggyllama/llama-7b")
        eos_tokens = enc("</s>", truncation=False, padding=False, add_special_tokens=False)["input_ids"]

        def tokenize_process(example):
            ids = enc(example["text"], truncation=False, padding=False, add_special_tokens=False)["input_ids"]
            ids = ids + eos_tokens
            out = {'ids': ids, 'len': len(ids)}
            return out
    elif tokenizer == "gpt2":
        enc = tiktoken.get_encoding("gpt2")
        def tokenize_process(example):
            ids = enc.encode_ordinary(example["text"])
            ids.append(enc.eot_token)
            out = {"ids": ids, 'len': len(ids)}
            return out

    elif tokenizer == "byte":
        enc = AutoTokenizer.from_pretrained("google/byt5-small")
        def tokenize_process(example):
            ids = enc(example["text"], truncation=True, padding="max_length", max_length=max_length)["input_ids"]
            out = {"ids": ids, 'len': len(ids)}
            return out

    tokenized = dataset.map(
        tokenize_process,
        remove_columns=["text"],
        desc="tokenizing the splits",
        num_proc=num_proc,
    )
    print(tokenized)
    return tokenized


def save_to_npmemmap(split, dset, tokenizer, max_length):
    print(split)
    filename = os.path.join(os.path.join(cache_dir), f"{tokenizer}-{max_length}-{split}.bin")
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


def parse_args():
    parser = ArgumentParser(description="Convert dataset into MDS format, optionally concatenating and tokenizing")
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--num_proc", type=int, required=True, default=None)
    parser.add_argument("--max_length", type=int, required=True, default=0)
    return parser.parse_args()


def main(args):
    print(args.num_proc)
    dataset = load_dataset("text", data_files={"train": train_dir, "test": val_dir}).shuffle(seed=1234)
    print("begin to tokenize!")
    tokenized_dataset = tokenize(args.tokenizer, args.num_proc, dataset, args.max_length)
    save_to_npmemmap("train", tokenized_dataset["train"], args.tokenizer, args.max_length)
    save_to_npmemmap("val", tokenized_dataset["test"], args.tokenizer, args.max_length)


if __name__ == "__main__":
    main(parse_args())