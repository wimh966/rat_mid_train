import torch
from easydict import EasyDict
import os
import sys
from mamba_ssm import Mamba2
from mamba_ssm.utils.generation import InferenceParams
import yaml
import pytest
from hydra import compose, initialize
from omegaconf import OmegaConf
import random
import numpy as np

OmegaConf.register_new_resolver("eval", eval)
from typing import Union

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(project_root)
sys.path.insert(0, project_root)

from src.utils.registry import backbone_registry
from src.utils import config as util_config
import src.model
from src.model.backbone.sequence import SequenceBackbone
from src.model.backbone.layer.torchmamba import TorchMamba2
from src.model.backbone.layer.hybrid import Hybrid


def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


initialize(version_base=None, config_path="../configs", job_name="test_hybrid")


# @pytest.mark.parametrize("yaml_path", ["config"])
# @pytest.mark.parametrize("seq_len", [10, 256, 512, 1024])
# @pytest.mark.parametrize("d_model", [768, 1024, 512, 1536])
def test_mamba(seq_len, d_model, yaml_path):
    config = compose(config_name=yaml_path)
    config.model.backbone.d_model = d_model
    config = EasyDict(
        OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    )
    set_seed(0)
    model = util_config.instantiate(backbone_registry, config.model.backbone)
    model.to("cuda")
    model = model.layers[0].seq_layer
    model: TorchMamba2
    weight_name = ["in_proj", "conv", "conv_bias", "A", "D", "dt_bias", "out_proj"]
    weight = [model.in_proj.weight, model.conv_weight, model.conv_bias, model.log_A, model.D, model.dt_bias, model.out_proj.weight]
    input = (torch.randn(8, seq_len, d_model) * 0.01).to("cuda")
    # test forward
    output1, final_state = model(input, return_state=True)
    # output2, _ = model(input, chunkwise=False)
    # assert torch.allclose(output1, output2, rtol=1e-2, atol=1e-2)
    set_seed(0)
    mamba_model = Mamba2(d_model=d_model, layer_idx=0, conv_bias=True, device="cuda").cuda()
    mamba_weight = [mamba_model.in_proj.weight, mamba_model.conv1d.weight.squeeze(dim=-2), mamba_model.conv1d.bias, mamba_model.A_log, mamba_model.D, mamba_model.dt_bias, mamba_model.out_proj.weight]
    for name, x, y in zip(weight_name, weight, mamba_weight):
        assert torch.allclose(x.data, y.data, rtol=1e-4, atol=1e-4)
    infer_params = InferenceParams(max_batch_size=8, max_seqlen=1024)
    output3 = mamba_model(input, inference_params=infer_params)
    cached = infer_params.key_value_memory_dict[0]
    # test conv_state, ssm_state, step
    assert torch.allclose(output1, output3, rtol=1e-2, atol=1e-2)
    assert torch.allclose(final_state[0], cached[0][..., 1:].transpose(-1, -2), rtol=1e-2, atol=1e-2)
    assert torch.allclose(final_state[1], cached[1].transpose(-1, -2), rtol=1e-2, atol=1e-2)
    with torch.no_grad():
        infer_input = (torch.randn(8, 1, d_model) * 0.001).to("cuda")
        step_out1, final_state = model.step(infer_input, final_state)
        step_out3, conv_state, ssm_state = mamba_model.step(infer_input, cached[0], cached[1])
        assert torch.allclose(step_out1, step_out3, rtol=1e-2, atol=1e-2)
        assert torch.allclose(final_state[0], conv_state[..., 1:].transpose(-1, -2), rtol=1e-2, atol=1e-2)
        assert torch.allclose(final_state[1], ssm_state.transpose(-1, -2), rtol=1e-2, atol=1e-2)
    # backward step
    output1.mean().backward()
    output3.mean().backward()
    for name, x, y in zip(weight_name, weight, mamba_weight):
        print(name)
        if name != "conv":
            print(x.shape, y.shape)
            assert torch.allclose(x.grad, y.grad, rtol=1e-2, atol=1e-2)


def test_hybrid(seq_len, d_model, yaml_path):
    config = compose(config_name=yaml_path)
    config.model.backbone.d_model = d_model
    config = EasyDict(
        OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    )
    set_seed(0)
    model = util_config.instantiate(backbone_registry, config.model.backbone)
    model.to("cuda")
    model = model.layers[0].seq_layer
    model: Hybrid
    input = (0.01 * torch.randn(8, seq_len, d_model)).cuda()
    output = model(input)
    print(output)

test_hybrid(512, 768, "config.yaml")
# test_mamba(512, 768, "config.yaml")