import os
cache_dir = "/claire-rcp-scratch/shared/xwei/dataset/lcc"
os.environ["HF_HOME"] = "/claire-rcp-scratch/shared/xwei/huggingface" # set this before importing transformer 
# np.uint16 is not enough for big vocab size
from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("HuggingFaceTB/dclm-edu")