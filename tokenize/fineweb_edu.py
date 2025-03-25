from datasets import load_dataset
from transformers import AutoTokenizer
from argparse import ArgumentParser
import os
import numpy as np
from tqdm import tqdm
from transformers import LlamaTokenizer


long_path = "/capstor/store/cscs/swissai/a06/datasets_raw/fineweb-edu-sample-100BT/sample/100BT/"
cache_dir = "/capstor/store/cscs/swissai/a10/datasets_tokenized/"


def tokenize(tokenizer, num_proc, dataset):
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
        remove_columns=["text", "url", "timestamp", "dump", "token_count", "image_urls"],
        desc="tokenizing the splits",
        num_proc=num_proc,
    )
    print(tokenized)
    return tokenized


def save_to_npmemmap(split, dset, tokenizer, cache_dir):
    print(split)
    filename = os.path.join(cache_dir, f"{tokenizer}-{split}.bin")
    dtype = np.uint16
    data_length = np.sum(dset['len'], dtype=np.uint64)

    if os.path.exists(filename):
        existing_data = np.memmap(filename, dtype=dtype, mode='r')
        old_length = existing_data.shape[0]
        total_length = old_length + data_length
        del existing_data
    else:
        old_length = 0
        total_length = data_length

    arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(total_length,))

    total_batches = 1024
    idx = old_length
    for batch_idx in tqdm(range(total_batches), desc=f"writing {filename}"):
        batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format("numpy")
        arr_batch = np.concatenate(batch["ids"])
        arr[idx: idx + len(arr_batch)] = arr_batch
        idx += len(arr_batch)
    arr.flush()


def parse_args():
    parser = ArgumentParser(description="Convert dataset into MDS format, optionally concatenating and tokenizing")
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--num_proc", type=int, required=True, default=None)
    return parser.parse_args()


def main(args):
    print(args.num_proc)
    new_dataset = []
    for i in range(13):
        for j in range(10):
            if i >= 10:
                fineweb_chunk = load_dataset("parquet", path=long_path, split="train", data_files=f"0{i}_0000{j}.parquet", num_proc=args.num_proc)
            else:
                fineweb_chunk = load_dataset("parquet", path=long_path, split="train", data_files=f"00{i}_0000{j}.parquet", num_proc=args.num_proc)
            print("begin to tokenize!")
            new_dataset = tokenize(args.tokenizer, args.num_proc, fineweb_chunk)
            new_dataset = new_dataset.train_test_split(test_size=0.005, seed=1005, shuffle=True)

            save_to_npmemmap("train", new_dataset["train"], args.tokenizer)
            save_to_npmemmap("val", new_dataset["test"], args.tokenizer)


if __name__ == "__main__":
    main(parse_args())
