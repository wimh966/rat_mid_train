from argparse import ArgumentParser
import os
import copy
import numpy as np
from tqdm import tqdm
from transformers import LlamaTokenizer
from sft_util import PROMPT_DICT, load_sft_dataset


cache_dir = "/claire-rcp-scratch/shared/xwei/dataset/sft/"
# we do not need to use any prompt here


def tokenize(dataset, task, num_proc, max_length):
    enc = LlamaTokenizer.from_pretrained("huggyllama/llama-7b")
    def tokenize_process(example):
        prompt_template = PROMPT_DICT[task]
        prompt = prompt_template.format_map(example)
        ids = enc(prompt + example["answer"], truncation=False, padding=False, add_special_tokens=False)["input_ids"]
        # lost in middle
        if len(ids) >= max_length:
            half = (max_length - 1) // 2
            second_half = max_length - 1 - half
            ids = ids[:half] + ids[-second_half:]
            assert len(ids) < max_length, len(ids)
        input_ids = ids + [2] * (max_length - len(ids))
        labels = ids[1:] + [2] + [-100] * (max_length - len(ids))
        out = {'input_ids': input_ids, 'labels': labels}
        return out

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


def main(args):
    global cache_dir
    cache_dir = os.path.join(cache_dir, args.task)
    dset = load_sft_dataset(args.task)
    # we do generation on test set. now here is only train
    # new_dset = tokenize(dset["train"], args.task, args.num_proc, args.max_length) # get the train split here
    # save_to_npmemmap("input_ids", new_dset, f"llama-train-{args.max_length}-inputs", args.max_length)
    # save_to_npmemmap("labels", new_dset, f"llama-train-{args.max_length}-labels", args.max_length)
    new_dset = tokenize(dset["validation"], args.task, args.num_proc, args.max_length) # get the train split here
    save_to_npmemmap("input_ids", new_dset, f"llama-val-{args.max_length}-inputs", args.max_length)
    save_to_npmemmap("labels", new_dset, f"llama-val-{args.max_length}-labels", args.max_length)


if __name__ == "__main__":
    parser = ArgumentParser(description="Convert dataset into MDS format, optionally concatenating and tokenizing")
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--num_proc", type=int, required=True, default=None)
    parser.add_argument("--max_length", type=int, required=True, default=32768)
    main(parser.parse_args())
