import torch
from easydict import EasyDict


def convert_1B(task):
    pretrained_path = "/claire-rcp-scratch/shared/xwei/models/sequence_models/attention_fineweb_edu_1B_100BT.pth"

    torch.serialization.add_safe_globals([EasyDict])
    ckpt = torch.load(pretrained_path, map_location="cuda")
    ms = ckpt['task']
    hms = dict(task.named_parameters())
    print(hms.keys())
    for k, v in ms.items():
        if 'seq_layer.in_proj' in k:
            d_model = 2048
            qk_dim = 256
            print(k)
            hms[k].data[d_model: 2 * d_model] = v[:d_model]
            # ngroups = 2
            rep = d_model // qk_dim
            q_weight, k_weight = v[d_model: 2 * d_model].reshape(-1, rep, d_model).mean(1), v[2 * d_model:].reshape(-1, rep, d_model).mean(1)
            hms[k].data[3 * d_model: 3 * d_model + qk_dim] = q_weight
            hms[k].data[3 * d_model + qk_dim: 3 * d_model + 2 * qk_dim] = k_weight
        elif "head" not in k:
            hms[k].data.copy_(v)