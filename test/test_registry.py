import yaml
import pytest
from easydict import EasyDict as edict
import os
import sys
from typing import Union
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(project_root)
sys.path.insert(0, project_root)

from src.utils import config as util_config
from src.utils import registry
from src.data.lm_dataloader import LMOrderedDataloader, LMRandomDataloader
import src.task.metric



for registry_name in dir(registry):
    # Check if the variable name ends with '_registry' to filter out only registry objects
    if registry_name.endswith('_registry'):
        registry_value = getattr(registry, registry_name)
        print("{}: {}".format(registry_name.replace('_', ' ').title(), registry_value))