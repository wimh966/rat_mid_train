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

initialize(version_base=None, config_path="../configs", job_name="test_mamba2")


@pytest.mark.parametrize("yaml_path", ["config"])
@pytest.mark.parametrize("seq_len", [10, 256, 512, 1024])
@pytest.mark.parametrize("d_model", [768, 1024, 512, 1536])
def test_mamba(seq_len, d_model, yaml_path):
    config = compose(config_name=yaml_path)
    config.model.backbone.d_model = d_model
    config = EasyDict(
        OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    )
    model = util_config.instantiate(backbone_registry, config.model.backbone)
    model.to("cuda")
    model = model.layers[0].seq_layer
    model: TorchMamba2
    input = (torch.randn(8, seq_len, d_model) * 0.01).to("cuda")

    # test forward
    output1, final_state = model(input, return_state=True)
    output2, _ = model(input, chunkwise=False)
    assert torch.allclose(output1, output2, rtol=1e-2, atol=1e-2)
    mamba_model = Mamba2(d_model=d_model, layer_idx=0, conv_bias=False).cuda()
    mamba_model.out_proj.weight.data = model.out_proj.weight.data
    mamba_model.in_proj.weight.data = model.in_proj.weight.data
    mamba_model.conv1d.weight.data = model.conv_weight.data.unsqueeze(dim=-2)
    infer_params = InferenceParams(max_batch_size=8, max_seqlen=1024)
    output3 = mamba_model(input, inference_params=infer_params)
    cached = infer_params.key_value_memory_dict[0]
    assert torch.allclose(output1, output3, rtol=1e-2, atol=1e-2)
    # test conv_state
    assert torch.allclose(final_state[0], cached[0][..., 1:].transpose(-1, -2), rtol=1e-2, atol=1e-2)
    # test ssm_state
    assert torch.allclose(final_state[1], cached[1].transpose(-1, -2), rtol=1e-2, atol=1e-2)

    # test step
    infer_input = (torch.randn(8, 1, d_model) * 0.001).to("cuda")
    step_out1, final_state = model.step(infer_input, final_state)
    step_out3, conv_state, ssm_state = mamba_model.step(infer_input, cached[0], cached[1])
    assert torch.allclose(step_out1, step_out3, rtol=1e-2, atol=1e-2)
    assert torch.allclose(final_state[0], conv_state[..., 1:].transpose(-1, -2), rtol=1e-4, atol=1e-4)
    assert torch.allclose(final_state[1], ssm_state.transpose(-1, -2), rtol=1e-4, atol=1e-4)

