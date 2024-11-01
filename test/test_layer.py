import torch
import os
import sys
from easydict import EasyDict
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(project_root)
sys.path.insert(0, project_root)
from src.model.backbone.layer.rnn import TorchRNN
from src.model.backbone.sequence import SequenceBackbone

rnns = []
num_layer = 3
for i in range(num_layer):
    torch_rnn = TorchRNN(
        "gru", 768, bias=True, ln="layernorm", residual="identity", init={"_name_": "torch"}
    )
    rnns.append(torch_rnn)

rnns = torch.nn.ModuleList(rnns).cuda()

input = torch.randn(32, 512, 768).cuda()
with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
    for layer in rnns:
        input, state = layer(input)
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
