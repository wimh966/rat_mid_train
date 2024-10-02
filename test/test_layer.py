import pytest
import torch
import os
import sys
from easydict import EasyDict

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(project_root)
sys.path.insert(0, project_root)

from src.modules.layer import *

init_config = EasyDict({"weight_init": "xavier"})
config = EasyDict(
    {
        "bias": True,
        "d_hidden": 256,
        "act_fn": "relu",  # tanh
        "init": {"weight_init": "xavier"},
    }
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize(
    "shape", [(32, 512, 1024), (32, 1024, 512), (32, 512, 512)]
)  # (bs, d_input, d_hidden)
@pytest.mark.parametrize("act_fn", ["relu", "tanh"])
@pytest.mark.parametrize("bias", [True, False])
def test_rnncell(shape, device, act_fn, bias, dtype: torch.dtype):
    config.d_hidden = shape[2]
    config.act_fn = act_fn
    config.bias = bias
    torch.manual_seed(0)
    input = (0.02 * torch.rand(shape[0], shape[1])).to(device).to(dtype)
    h0 = (0.02 * torch.rand(shape[0], shape[2])).to(device).to(dtype)
    from torch.nn import RNNCell as TorchRNNCell

    torch.manual_seed(1234)
    module = RNNCell(shape[1], config, config.init, device, dtype)
    torch.manual_seed(1234)
    y_module = TorchRNNCell(
        shape[1],
        shape[2],
        bias=config.bias,
        nonlinearity=config.act_fn,
        device=device,
        dtype=dtype,
    )
    output = module(input, h0)
    y_output = y_module(input, h0)
    assert torch.allclose(output, y_output, rtol=1e-2, atol=1e-2)


# def test_init():
#     config.nblocks = 4
#     config.init.post_init = "ortho"
#     module = SeparableLinear(384, 384 * 4, True, True, config, init_config).cuda()
#     torch.manual_seed(0)
#     module.post_init()
#     blkdiag1 = module.blkdiag1.detach().clone()
#     blkdiag2 = module.blkdiag2.detach().clone()
#     torch.manual_seed(0)
#     module.old_post_init()
#     assert torch.allclose(blkdiag1, module.blkdiag1, rtol=1e-2, atol=0)
#     assert torch.allclose(blkdiag2, module.blkdiag2, rtol=1e-2, atol=0)


# test_init()
