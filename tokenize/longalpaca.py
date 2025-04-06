from datasets import load_dataset
from argparse import ArgumentParser
import os
import copy
import numpy as np
from tqdm import tqdm
from transformers import LlamaTokenizer


cache_dir = "/claire-rcp-scratch/shared/xwei/dataset/longalpaca/"


# do we put ignore labels also in the instruction? Still have some questions there.
PROMPT_DICT = {
    "prompt_input": (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:"
    ),
    "prompt_no_input": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:"
    ),
    "prompt_no_input_llama2":(
        "[INST] <<SYS>>\n"
        "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\n"
        "If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.\n"
        "<</SYS>> \n\n {instruction} [/INST]"
    ),
    "prompt_input_llama2": (
        "[INST] <<SYS>>\n"
        "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\n"
        "If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.\n"
        "<</SYS>> \n\n {instruction} \n{input} [/INST]"
    ),
    "prompt_llama2": "[INST]{instruction}[/INST]"
}


def tokenize(dataset, tokenizer, num_proc, max_length):
    if tokenizer == "llama":
        enc = LlamaTokenizer.from_pretrained("huggyllama/llama-7b")
        def tokenize_process(example):
            prompt_input, prompt_no_input = PROMPT_DICT["prompt_input"], PROMPT_DICT["prompt_no_input"]
            sources = prompt_input.format_map(example) if example.get("input", "") != "" else prompt_no_input.format_map(example)
            ids = enc(sources + example["output"] + "</s>", truncation=False, padding=False, add_special_tokens=False)["input_ids"]
            if len(ids) < max_length:
                input_ids = ids + [2] * (max_length - len(ids))
                labels = ids[1:] + [2] + [-100] * (max_length - len(ids))
            else:
                input_ids = ids[: max_length - 1] + [2]
                labels = ids[1: max_length] + [-100]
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
    return parser.parse_args()


def main(args):
    dset = load_dataset("Yukang/LongAlpaca-12k", cache_dir=cache_dir)
    new_dset = tokenize(dset, args.tokenizer, args.num_proc, args.max_length)
    save_to_npmemmap("input_ids", new_dset["train"], f"llama-{args.max_length}-inputs", args.max_length)
    save_to_npmemmap("labels", new_dset["train"], f"llama-{args.max_length}-labels", args.max_length)


if __name__ == "__main__":
    main(parse_args())
