import yaml
import torch
import pytest
from easydict import EasyDict
import os
import sys
from hydra import compose, initialize
from omegaconf import OmegaConf
from typing import Union
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(project_root)
sys.path.insert(0, project_root)

from src.utils import config as util_config
from src.data.lm_dataloader import LMOrderedDataloader, LMRandomDataloader
from src.utils.registry import data_registry
initialize(version_base=None, config_path="../configs/data", job_name="test_dataloader")


@pytest.mark.parametrize("yaml_path", ["wt103.yaml"])
def test_lm(yaml_path):
    config = compose(config_name=yaml_path)
    config = EasyDict(OmegaConf.to_container(config, resolve=True, throw_on_missing=True))
    print(config)
    train_loader: Union[LMOrderedDataloader, LMRandomDataloader]
    val_loader: LMOrderedDataloader
    train_loader = util_config.instantiate(registry=data_registry, config=config.train)
    val_loader = util_config.instantiate(registry=data_registry, config=config.val)
    print(len(train_loader), train_loader.nsamples)
    print(len(val_loader), val_loader.nsamples)
    trainloader_iter = iter(train_loader)
    inputs, labels = next(trainloader_iter)
    assert torch.allclose(inputs[:, 1: ], labels[:, : -1])
    valloader_iter = iter(val_loader)
    inputs, labels = next(valloader_iter)
    assert torch.allclose(inputs[:, 1: ], labels[:, : -1])
    # valloader_iter = iter(val_loader)
    # print(next(valloader_iter), next(valloader_iter))