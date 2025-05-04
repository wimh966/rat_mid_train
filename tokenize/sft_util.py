from datasets import load_dataset, load_from_disk
import os
import random
import json
from collections import defaultdict


cache_dir = "/claire-rcp-scratch/shared/xwei/dataset/sft/downloads"


PROMPT_DICT = {
    "narrativeqa": "Story: {context}\n\nQuestion: {input}\n\nAnswer:",
    "narrativeqa_full": "Story: {context}\n\nQuestion: {input}\n\nAnswer:",
    # "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    # "qasper": "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    # "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    # "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    # "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    # "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    # "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
    # "qmsum": "You are given a meeting transcript and a query containing a question or instruction. Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}\nAnswer:",
    # "multi_news": "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:",
    # "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}",
    # "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    # "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}",
    # "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
    # "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
    # "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
    # "repobench-p": "Please complete the code given below. \n{context}{input}Next line of code:\n"
}


def flatten_answers(batch, is_flat=True):
    if is_flat:
        result = {"context_flat": [], "input_flat": [], "answer_flat": []}
    else:
        result = {"context": [], "input": [], "answer": []}
    for i in range(len(batch["answer"])):
        for a in batch["answer"][i]:
            if is_flat:
                result["context_flat"].append(batch["context"][i])
                result["input_flat"].append(batch["input"][i])
                result["answer_flat"].append(a)
            else:
                result["context"].append(batch["context"][i])
                result["input"].append(batch["input"][i])
                result["answer"].append(a)
    return result


def save_test_answer(ds, task):
    path = os.path.join(os.path.dirname(cache_dir), f"{task}/test.jsonl")
    with open(path, 'w', encoding='utf-8') as f:
        for answer in ds['answer']:
            json.dump({"answer": answer}, f, ensure_ascii=False)
            f.write('\n')


def deduplicate_by_id(ds):
    grouped = defaultdict(list)
    for i, ex in enumerate(ds):
        story_id = ex["id"]
        grouped[story_id].append(i)
    MAX_PER_STORY = 4
    selected_indices = []
    for indices in grouped.values():
        k = min(MAX_PER_STORY, len(indices))
        sampled = random.sample(indices, k)
        selected_indices.extend(sampled)
    # 生成新 dataset
    filtered_ds = ds.select(selected_indices)
    return filtered_ds


def load_sft_dataset(task, split="train"):
    if task == "narrativeqa":
        ds = load_dataset("lighteval/narrative_qa_helm", split=split, cache_dir=cache_dir)
        ds = ds.rename_columns({"passage": "context", "question": "input", "references": "answer"})
        print(ds)
        if split == "test":
            save_test_answer(ds, task)
            return ds
        else:
            path = os.path.join(os.path.dirname(cache_dir), f"{task}/flat_{split}")
            if os.path.isdir(path):
                ds = load_from_disk(path)
            else:
                ds_flat = ds.map(flatten_answers, batched=True).shuffle(seed=1234)
                # ds_flat = ds_flat.rename_columns({"context_flat": "context", "input_flat": "input", "answer_flat": "answer"})
                ds_flat.save_to_disk(path)
                print("after flat", ds_flat)
                print(ds_flat["input"][0], ds_flat["answer"][0])
                ds = load_from_disk(path)
            return ds
    elif task == "narrativeqa_full":
        ds = load_dataset("yzhuang/narrative_qa", split=split, cache_dir=cache_dir)
        ds = ds.rename_columns({"context": "context", "question": "input", "answer": "answer"})
        print(ds)
        if split == "test":
            # ds = deduplicate_by_id(ds)
            save_test_answer(ds, task)
            print("after deduplication", ds)
            return ds
        else:
            # ds = deduplicate_by_id(ds)
            # print("after deduplication", ds)
            path = os.path.join(os.path.dirname(cache_dir), f"{task}/flat_{split}")
            if os.path.isdir(path):
                ds = load_from_disk(path)
            else:
                ds_flat = ds.map(flatten_answers, remove_columns=ds.column_names, batched=True).shuffle(seed=1234)
                ds_flat = ds_flat.rename_columns({"context_flat": "context", "input_flat": "input", "answer_flat": "answer"})
                ds_flat.save_to_disk(path)
                print("after flat", ds_flat)
                print(ds_flat["input"][0], ds_flat["answer"][0])
                ds = load_from_disk(path)
            return ds
    # columns are context, question, answer, no flat on test split
    elif task == "qmsum":
        if split == "test":
            ds = load_dataset('THUDM/LongBench', task, split=split, cache_dir=cache_dir)
            # ds = load_dataset("pszemraj/qmsum-cleaned", "no-prefix", split=split, cache_dir=cache_dir)
            ds = ds.rename_columns({"input": "input", "context": "context", "answers": "answer"})
            output_path = os.path.join(os.path.dirname(cache_dir), f"{task}/test.jsonl")
            with open(output_path, 'w', encoding='utf-8') as f:
                for answer in ds['answer']:
                    json.dump({"answer": answer[0]}, f, ensure_ascii=False)
                    f.write('\n')
            return ds
    else:
        raise NotImplementedError
