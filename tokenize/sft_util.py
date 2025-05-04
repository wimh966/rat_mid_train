from datasets import load_dataset, load_from_disk, concatenate_datasets
import os
import random
import json
from collections import defaultdict


cache_dir = "/claire-rcp-scratch/shared/xwei/dataset/sft/downloads"


PROMPT_DICT = {
    "narrativeqa_summary": "Story: {context}\n\nQuestion: {input}\n\nAnswer:",
    "narrativeqa_text": "Story: {context}\n\nQuestion: {input}\n\nAnswer:",
    "narrativeqa_full": "Story: {context}\n\nQuestion: {input}\n\nAnswer:",
    "qmsum": "Transcript: {context}\n\nQuestion: {input}\n\nAnswer:",
    "govreport": "Report: {context}\n\nSummary:",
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


def load_sft_dataset(task, split="train"):
    if task in ["narrativeqa_summary", "narrativeqa_text", "narrativeqa_full"]:
        ds = load_dataset("deepmind/narrativeqa", split=split)
        path = os.path.join(os.path.dirname(cache_dir), f"narrativeqa/{split}")
        if os.path.isdir(path):
            ds = load_from_disk(path)
        else:
            answer_choice = "answer1"
            def preprocess(example):
                summary = example["document"]["summary"]["text"]
                text = example["document"]["text"]
                full_text = summary + "\n\n" + text
                question = example["question"]["text"]
                answer1 = example["answers"][0]["text"]
                answer2 = example["answers"][1]["text"]
                if answer_choice == "answer1":
                    return {"question": question, "summary": summary, "text": text, "full_text": full_text, "answer": answer1}
                elif answer_choice == "answer2":
                    return {"question": question, "summary": summary, "text": text, "full_text": full_text, "answer": answer2}
                else:
                    return {"question": question, "summary": summary, "text": text, "full_text": full_text, "answer": [answer1, answer2]}
            if split == "test":
                answer_choice = "both"
                ds = ds.map(preprocess, remove_columns=ds.column_names, batched=False).shuffle(seed=1234)
            else:
                answer_choice = "answer1"
                ds1 = ds.map(preprocess, remove_columns=ds.column_names, batched=False)
                answer_choice = "answer2"
                ds2 = ds.map(preprocess, remove_columns=ds.column_names, batched=False)
                ds = concatenate_datasets([ds1, ds2]).shuffle(seed=1234)
            ds.save_to_disk(path)
        if task == "narrativeqa_summary":
            ds = ds.rename_columns({"question": "input", "summary": "context", "answer": "answer"})
        elif task == "narrativeqa_text":
            ds = ds.rename_columns({"question": "input", "text": "context", "answer": "answer"})
        else:
            ds = ds.rename_columns({"question": "input", "full_text": "context", "answer": "answer"})
        print(ds["input"][0], ds["answer"][0])
        if split == "test":
            save_test_answer(ds, task)
        return ds
    elif task == "qmsum":
        if split == "test":
            ds = load_dataset('THUDM/LongBench', task, split=split, cache_dir=cache_dir)
            # ds = load_dataset("pszemraj/qmsum-cleaned", "no-prefix", split=split, cache_dir=cache_dir)
            ds = ds.rename_columns({"input": "input", "context": "context", "answers": "answer"})
            save_test_answer(ds, task)
            return ds
        else:
            ds = load_dataset("pszemraj/qmsum-cleaned", "no-prefix", cache_dir=cache_dir, split=split).shuffle(seed=1234)
            ds = ds.rename_columns({"prompt": "input", "input": "context", "output": "answer"})
            return ds
    elif task == "govreport":
        from datasets import load_dataset
        ds = load_dataset("ccdv/govreport-summarization", split=split, cache_dir=cache_dir).shuffle(seed=1234)
        ds = ds.rename_columns({"report": "context", "summary": "answer"})
        if split == "test":
            save_test_answer(ds, task)
        return ds
    else:
        raise NotImplementedError
