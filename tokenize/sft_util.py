
from datasets import load_dataset, load_from_disk
import os
import json


cache_dir = "/claire-rcp-scratch/shared/xwei/dataset/sft/downloads"


PROMPT_DICT = {
    "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {question}\n\nAnswer:",
    "qasper": "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
    "qmsum": "You are given a meeting transcript and a query containing a question or instruction. Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}\nAnswer:",
    "multi_news": "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:",
    "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}",
    "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
    "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
    "repobench-p": "Please complete the code given below. \n{context}{input}Next line of code:\n"
}


def load_sft_dataset(task, split="train"):
    if task == "narrativeqa":
        # columns are context, question, answer, no flat on test split
        def flatten_answers(batch):
            result = {"id": [], "context": [], "question": [], "answer": []}
            for i in range(len(batch["id"])):
                for a in batch["answer"][i]:
                    result["id"].append(batch["id"][i])
                    result["context"].append(batch["context"][i])
                    result["question"].append(batch["question"][i])
                    result["answer"].append(a)
            return result
        if split == "test":
            return load_dataset("yzhuang/narrative_qa", cache_dir=cache_dir)["test"]
            # ds = load_dataset('THUDM/LongBench', task, split=split, cache_dir=cache_dir)
            # return ds.rename_columns({"input": "question", "answers": "answer", "context": "context"})
        else:
            path = os.path.join(cache_dir, "narrativeqa_flat")
            if os.path.isdir(path):
                ds = load_from_disk(path)
            else:
                ds = load_dataset("yzhuang/narrative_qa", cache_dir=cache_dir)
                ds_flat = ds.map(flatten_answers, remove_columns=ds['train'].column_names, batched=True).shuffle(seed=1234)
                ds_flat.save_to_disk(path)
                print(ds_flat['train'][0])
                print(f"before flat: {len(ds['train'])}, after flat: {len(ds_flat['train'])}")
                ds = load_from_disk(path)
            return ds[split]
    elif task == "qmsum":
        if split == "test":
            ds = load_dataset("pszemraj/qmsum-cleaned", "no-prefix", split=split, cache_dir=cache_dir)
            ds = ds.rename_columns({"prompt": "input", "input": "context", "output": "answer"})
            output_path = os.path.join(os.path.dirname(cache_dir), f"{task}/test.jsonl")
            with open(output_path, 'w', encoding='utf-8') as f:
                for example in ds:
                    answer_entry = example['answer']
                    json.dump(answer_entry, f, ensure_ascii=False)
                    f.write('\n')
            return ds
    else:
        raise NotImplementedError
