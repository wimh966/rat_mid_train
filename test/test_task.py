import yaml
import torch
import pytest
from easydict import EasyDict
import os
import sys
from hydra import compose, initialize
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval)
from typing import Union
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(project_root)
sys.path.insert(0, project_root)

from src.utils import config as util_config
from src.task.task import LMTask
from src.utils.registry import task_registry, data_registry, activation_registry
from src.utils.registry import get_all_registries
registries = get_all_registries()

import src.model
import src.task
import src.optimization
import src.data # to load all the things into registries
for registry in registries:
    registry._is_register = False

initialize(version_base=None, config_path="../configs/", job_name="test_dataloader")
# @pytest.mark.parametrize("yaml_path", ["config"])
def test_lm(yaml_path="config"):
    config = compose(config_name=yaml_path)
    config = EasyDict(OmegaConf.to_container(config, resolve=True, throw_on_missing=True))
    print(config)
    task: LMTask
    task = (
        util_config.instantiate(task_registry, config=config.task, model_config=config.model, device="cuda", dtype=torch.float32)
    )
    train_loader = util_config.instantiate(registry=data_registry, config=config.data.train, gradient_accumulation_steps=1)
    trainloader_iter = iter(train_loader)
    inputs, labels = next(trainloader_iter)
    with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
        output = task(inputs, seq_start=0, return_state=True)
        loss = task.get_loss(output[0], labels)
    print(loss.item())

test_lm()