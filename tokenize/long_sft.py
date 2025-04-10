from datasets import load_dataset
from argparse import ArgumentParser
import os
import copy
import numpy as np
from tqdm import tqdm
from transformers import LlamaTokenizer


cache_dir = "/claire-rcp-scratch/shared/xwei/dataset/long_sft/"
# we do not need to use any prompt here


def tokenize(dataset, tokenizer, num_proc, max_length, ignore_input=False):
    if tokenizer == "llama":
        enc = LlamaTokenizer.from_pretrained("huggyllama/llama-7b")
        def tokenize_process(example):
            ids = enc(example["question"] + example["answer"] + "</s>", truncation=False, padding=False, add_special_tokens=False)["input_ids"]
            source_ids = enc(example["question"], truncation=False, padding=False, add_special_tokens=False)["input_ids"]
            source_ids_len = len(source_ids)
            if len(ids) < max_length:
                input_ids = ids + [2] * (max_length - len(ids))
                labels = ids[1:] + [2] + [-100] * (max_length - len(ids))
            else:
                input_ids = ids[: max_length - 1] + [2]
                labels = ids[1: max_length] + [-100]
            if ignore_input:
                labels[:min(source_ids_len - 1, max_length)] = -100
            out = {'input_ids': input_ids, 'labels': labels}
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


def save_to_npmemmap(split, dset, path, max_length):
    filename = os.path.join(cache_dir, f"{path}.bin")
    arr_len = dset.num_rows
    dtype = np.int16  # (can do since enc.max_token_value == 32000 is < 2**16)
    arr = np.memmap(filename, dtype=dtype, mode="w+", shape=(arr_len, max_length))
    total_batches = 512

    idx = 0
    for batch_idx in tqdm(range(total_batches), desc=f"writing {filename}"):
        # Batch together samples for faster write
        batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format("numpy")
        # Write into mmap
        arr_batch = np.stack(batch[split])
        arr[idx : idx + arr_batch.shape[0], :] = arr_batch
        idx += arr_batch.shape[0]
    arr.flush()


def parse_args():
    parser = ArgumentParser(description="Convert dataset into MDS format, optionally concatenating and tokenizing")
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--num_proc", type=int, required=True, default=None)
    parser.add_argument("--max_length", type=int, required=True, default=32768)
    parser.add_argument("--ignore_input", type=int, default=False)

    return parser.parse_args()


def main(args):
    dset = load_dataset("nvidia/ChatQA2-Long-SFT-data", "long_sft", cache_dir=cache_dir)
    new_dset = tokenize(dset, args.tokenizer, args.num_proc, args.max_length)
    if args.ignore_input:
        save_to_npmemmap("input_ids", new_dset["test"], f"llama-test-ignore-{args.max_length}-inputs", args.max_length)
        save_to_npmemmap("labels", new_dset["test"], f"llama-test-ignore-{args.max_length}-labels", args.max_length)
    else:
        save_to_npmemmap("input_ids", new_dset["train"], f"llama-train-{args.max_length}-inputs", args.max_length)
        save_to_npmemmap("labels", new_dset["train"], f"llama-train-{args.max_length}-labels", args.max_length)
        save_to_npmemmap("input_ids", new_dset["test"], f"llama-test-{args.max_length}-inputs", args.max_length)
        save_to_npmemmap("labels", new_dset["test"], f"llama-test-{args.max_length}-labels", args.max_length)


if __name__ == "__main__":
    main(parse_args())
