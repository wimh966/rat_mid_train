import os
import torch
import numpy as np
from datasets import Dataset
from datasets import load_from_disk, concatenate_datasets
from argparse import ArgumentParser
from transformers import AutoTokenizer
from tqdm import tqdm
from transformers import LlamaTokenizer


cache_dir = "/claire-rcp-scratch/shared/xwei/dataset/fineweb_edu_long/"
tokens = 0


# 30B gpt2-tokens here
files = ['CC-MAIN-2024-46', 'CC-MAIN-2024-42', 'CC-MAIN-2024-38', 'CC-MAIN-2024-33', 'CC-MAIN-2024-30', 'CC-MAIN-2024-26', 'CC-MAIN-2024-22', 'CC-MAIN-2024-18', 'CC-MAIN-2024-10', 'CC-MAIN-2023-50', 'CC-MAIN-2023-40', 'CC-MAIN-2023-23', 'CC-MAIN-2023-14', 'CC-MAIN-2023-06', 'CC-MAIN-2022-49', 'CC-MAIN-2022-40', 'CC-MAIN-2022-33', 'CC-MAIN-2022-27', 'CC-MAIN-2022-21', 'CC-MAIN-2022-05', 'CC-MAIN-2021-49', 'CC-MAIN-2021-43', 'CC-MAIN-2021-39', 'CC-MAIN-2021-31', 'CC-MAIN-2021-25', 'CC-MAIN-2021-21', 'CC-MAIN-2021-17', 'CC-MAIN-2021-10', 'CC-MAIN-2021-04', 'CC-MAIN-2020-50', 'CC-MAIN-2020-45', 'CC-MAIN-2020-40', 'CC-MAIN-2020-34', 'CC-MAIN-2020-29', 'CC-MAIN-2020-24', 'CC-MAIN-2020-16', 'CC-MAIN-2020-10', 'CC-MAIN-2020-05', 'CC-MAIN-2019-51', 'CC-MAIN-2019-47', 'CC-MAIN-2019-43', 'CC-MAIN-2019-39', 'CC-MAIN-2019-35', 'CC-MAIN-2019-30']
print(len(files))
# files = []
# for filename in os.listdir(cache_dir):
#     dataset = load_from_disk(os.path.join(cache_dir, filename))
#     tokens += sum(dataset['train']['token_count'])
#     files.append(filename)
# print(tokens / 10 ** 9)
# print(files)


def tokenize(tokenizer, num_proc, dataset) -> Dataset:
    if tokenizer == "llama":
        enc = LlamaTokenizer.from_pretrained("huggyllama/llama-7b")
        eos_tokens = enc("</s>", truncation=False, padding=False, add_special_tokens=False)["input_ids"]
        def tokenize_process(example):
            ids = enc(example["text"], truncation=False, padding=False, add_special_tokens=False)["input_ids"]
            ids = ids + eos_tokens
            out = {'ids': ids, 'len': len(ids)}
            return out
    elif tokenizer == "olmo":
        enc = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B")
        eos_tokens = [enc.eos_token_id]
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


def save_to_npmemmap(dset, path, tokenizer):
    filename = os.path.join(cache_dir, f"{path}.bin")
    if tokenizer in ["olmo"]:
        dtype = np.uint32
    else:
        dtype = np.uint16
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
    print(args.num_proc)
    new_dataset = []
    st = 0
    ed = 20
    cnt = 0
    for file in files:
        chunk = load_from_disk(os.path.join(cache_dir, file))["train"]
        print("begin to tokenize!")
        new_chunk = tokenize(args.tokenizer, args.num_proc, chunk).filter(lambda example: example["len"] >= args.max_length)
        if cnt >= st and cnt < ed:
            new_dataset.append(new_chunk)
        del chunk
        cnt += 1
    new_dataset = concatenate_datasets(new_dataset)
    new_dataset = new_dataset.shuffle(seed=42)
    save_to_npmemmap(new_dataset, f"{args.tokenizer}_{st}_{ed}", args.tokenizer)


def parse_args():
    parser = ArgumentParser(description="Convert dataset into MDS format, optionally concatenating and tokenizing")
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--num_proc", type=int, required=True, default=None)
    parser.add_argument("--max_length", type=int, required=False, default=16384)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
