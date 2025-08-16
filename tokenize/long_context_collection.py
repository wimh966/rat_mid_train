import os
cache_dir = "/claire-rcp-scratch/shared/xwei/dataset/lcc"
os.environ["HF_HOME"] = "/claire-rcp-scratch/shared/xwei/huggingface" # set this before importing transformer 
# np.uint16 is not enough for big vocab size
from datasets import load_dataset, concatenate_datasets
import os
from transformers import AutoTokenizer
from argparse import ArgumentParser
import numpy as np
from tqdm import tqdm


def tokenize(tokenizer, num_proc, dataset):
    if tokenizer == "phi":
        enc = AutoTokenizer.from_pretrained("microsoft/phi-2")
        eos_tokens = [enc.eos_token_id]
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

    all_columns = dataset.column_names
    columns_to_remove = [col for col in all_columns if col not in ["ids", "len"]]

    tokenized = dataset.map(
        tokenize_process,
        remove_columns=columns_to_remove,
        desc="tokenizing the splits",
        num_proc=num_proc,
    )
    print(tokenized)
    return tokenized


def save_to_npmemmap(dset, path):
    filename = os.path.join(cache_dir, f"{path}.bin")
    dtype = np.uint32  # needs to use a big value here
    arr_len = np.sum(dset['len'], dtype=np.uint64)
    print("number of tokens is {}".format(arr_len))
    arr = np.memmap(filename, dtype=dtype, mode="w+", shape=(arr_len,))
    total_batches = 1024

    idx = 0
    for batch_idx in tqdm(range(total_batches), desc=f"writing {filename}"):
        # Batch together samples for faster write
        batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True)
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
    all_files = [
        # "NI_decontaminated_materialized.jsonl.zst", # text 578043 # 5B data remove this dataset
        "P3_decontaminated_materialized.jsonl.zst", # text 814015 35544 long data
        "arxiv_doc_to_abs.jsonl.zst", # long dataset
        "pile_sub.jsonl.zst", # short
        "rp_sub.jsonl.zst", # question answering dataset  short
        "ul2_plus_oscar_en.jsonl.zst" # long data
    ]
    data_dir = "/claire-rcp-scratch/shared/xwei/huggingface/hub/datasets--togethercomputer--Long-Data-Collections/snapshots/613289c254401fcf41532d72e94eaf85a2554ae6/pretrain"
    for file in all_files:
        chunk = load_dataset("json", data_files=[os.path.join(data_dir, file)])["train"].shuffle(seed=1234)
        num = len(chunk)
        chunk = chunk.select(range(num // 2))
        new_chunk = tokenize(args.tokenizer, args.num_proc, chunk)
        new_dataset.append(new_chunk)
    new_dataset = concatenate_datasets(new_dataset)
    new_dataset = new_dataset.shuffle(seed=42)
    new_dataset = new_dataset.train_test_split(test_size=0.1, seed=1234)
    save_to_npmemmap(new_dataset['train'], f"{args.tokenizer}_train")
    save_to_npmemmap(new_dataset['test'], f"{args.tokenizer}_test")


if __name__ == "__main__":
    main(parse_args())
