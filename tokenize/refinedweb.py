from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer
from argparse import ArgumentParser
import os
from itertools import chain
import numpy as np
from tqdm import tqdm
from transformers import LlamaTokenizer
# TODO: no group here. It can be better by using group batches

long_path = "/claire-rcp-scratch/shared/xwei/dataset/tiiuae___falcon-refinedweb/default-4033b99bd924aaad/0.0.0/0111277fb19b16f696664cde7f0cb90f833dec72db2cc73cfdf87e697f78fe02"
cache_dir = "/claire-rcp-scratch/shared/xwei/dataset/refinedweb"
# tmp: 0.0->0.1 65B
# tmp1: 0.1->0.2 66B
# tmp2: 0.2->0.4 130B token # 0.2->0.3 66B
# tmp3: 0.4-0.55 100B token # 0.3->0.4 66B
# tmp4: 0.4->0.5 60B token
# prepare for a 10B dataset 0.02


def tokenize(tokenizer, num_proc, dataset):
    if tokenizer == "gpt2":
        enc = tiktoken.get_encoding("gpt2")
        def tokenize_process(example):
            ids = enc.encode_ordinary(example["text"])
            ids.append(enc.eot_token)
            out = {"ids": ids, 'len': len(ids)}
            return out
    elif tokenizer == "llama":
        enc = LlamaTokenizer.from_pretrained("huggyllama/llama-7b")
        eos_tokens = enc("</s>", truncation=False, padding=False, add_special_tokens=False)["input_ids"]
        def tokenize_process(example):
            ids = enc(example["text"], truncation=False, padding=False, add_special_tokens=False)["input_ids"]
            ids = ids + eos_tokens
            out = {'ids': ids, 'len': len(ids)}
            return out
    elif tokenizer == "opt":
        # 22B for train and 1B for test
        enc = AutoTokenizer.from_pretrained("facebook/opt-125m")
        def tokenize_process(example):
            ids = enc(example["text"], truncation=False, padding=False)["input_ids"]
            out = {"ids": ids, 'len': len(ids)}
            return out
    else:
        raise NotImplementedError

    tokenized = dataset.map(
        tokenize_process,
        remove_columns=["text", "url", "timestamp", "dump", "segment", "image_urls"],
        desc="tokenizing the splits",
        num_proc=num_proc,
    )
    print(tokenized)
    return tokenized


def save_to_npmemmap(split, dset, tokenizer):
    print(split)
    filename = os.path.join(os.path.join(cache_dir), f"{tokenizer}-{split}.bin")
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
    return parser.parse_args()


def main(args):
    print(args.num_proc)
    new_dataset = []
    for i in range(6):
        for j in range(10):
            if i == 5 and j > 3:
                continue
            refinedweb_chunk = load_dataset(path=long_path, split="train", data_files=f"falcon-refinedweb-train-0{i}{j}*-of-05379.arrow", num_proc=args.num_proc).shuffle(seed=i * 10 + j)
            total_rows = refinedweb_chunk.num_rows
            st_rows = 0 # int(0.0 * total_rows) + 1
            selected_rows = int(0.04 * total_rows) # int(0.5 * total_rows)
            cur_chunk = refinedweb_chunk.select(range(st_rows, selected_rows)).rename_column("content", "text")
            del refinedweb_chunk
            print("begin to tokenize!")
            # tokenization
            cur_chunk = tokenize(args.tokenizer, args.num_proc, cur_chunk)
            new_dataset.append(cur_chunk)

    new_dataset = concatenate_datasets(new_dataset)
    # 0.001 0.1
    new_dataset = new_dataset.train_test_split(test_size=0.05, seed=1005, shuffle=True)

    save_to_npmemmap("train", new_dataset["train"], args.tokenizer)
    save_to_npmemmap("val", new_dataset["test"], args.tokenizer)


if __name__ == "__main__":
    main(parse_args())
