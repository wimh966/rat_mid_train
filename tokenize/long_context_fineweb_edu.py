import numpy
import os
from datasets import load_dataset
from huggingface_hub import list_repo_tree
import shutil


repo_id = "HuggingFaceFW/fineweb-edu" # 8TB
repo_tree = list_repo_tree(repo_id, repo_type="dataset", revision="main", path_in_repo="data")
repo_files = list(repo_tree)
files = [file.path for file in repo_files]
# Initialize progress bar
base_url = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/main/"
files.reverse()
for file in files[11:]:
    print(file)
    file = file.replace("data/", "")
    dataset = load_dataset("HuggingFaceFW/fineweb-edu", file)
    long_text = dataset.filter(lambda example: example["token_count"] >= 16 * 1000)
    long_text.save_to_disk(f"/claire-rcp-scratch/shared/xwei/dataset/fineweb_edu_long/{file}")
    shutil.rmtree("/home/xwei/.cache/huggingface")