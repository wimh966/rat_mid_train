import torch
from easydict import EasyDict


def convert_rnn():
    pretrained_path = "/scratch/xwei/sequence_model/rnn_pscan_fineweb_edu_1B_100BT.pth"
    new_path = "/scratch/xwei/sequence_model/rnn_pscan_fineweb_edu_1B_100BT_tp.pth"
    # pretrained_path = "/claire-rcp-scratch/shared/xwei/models/sequence_models/rnn_pscan_fineweb_edu_1B_100BT.pth"
    # new_path = "/claire-rcp-scratch/shared/xwei/models/sequence_models/rnn_pscan_fineweb_edu_1B_100BT_tp.pth"
    torch.serialization.add_safe_globals([EasyDict])
    ckpt = torch.load(pretrained_path, map_location="cuda")
    ms = ckpt['task']
    ms_tp = {}
    for k, v in ms.items():
        shape = v.shape
        if 'seq_layer.in_proj' in k:
            ms_tp[k.replace("in_proj", "ogate_proj")] = v[:shape[0] // 3]
            ms_tp[k.replace("in_proj", "x_proj")] = v[shape[0] // 3: shape[0] * 2 // 3]
            ms_tp[k.replace("in_proj", "fgate_proj")] = v[shape[0] * 2 // 3:]
        elif "seq_layer.gate_bias" in k:
            ms_tp[k.replace("gate_bias", "fgate_proj.bias")] = v
        elif "seq_layer.input_norm" in k:
            ms_tp[k.replace("seq_layer.input_norm", "seq_norm")] = v
        elif "hidden_layer.ln" in k:
            ms_tp[k.replace("hidden_layer.ln", "hidden_norm")] = v            
        else:
            ms_tp[k] = v
    print(ms_tp.keys())
    torch.save({"task": ms_tp}, new_path)


def convert_hybrid():
    # z, x, g, q, k
    pretrained_path = "/scratch/xwei/sequence_model/hybrid_rnn_l256_fineweb_edu_1B_100BT.pth"
    new_path = "/scratch/xwei/sequence_model/hybrid_rnn_l256_fineweb_edu_1B_100BT_tp.pth"
    # pretrained_path = "/claire-rcp-scratch/shared/xwei/models/sequence_models/hybrid_rnn_l256_fineweb_edu_1B_100BT.pth"
    # new_path = "/claire-rcp-scratch/shared/xwei/models/sequence_models/hybrid_rnn_l256_fineweb_edu_1B_100BT_tp.pth"
    torch.serialization.add_safe_globals([EasyDict])
    ckpt = torch.load(pretrained_path, map_location="cuda")
    ms = ckpt['task']
    ms_tp = {}
    for k, v in ms.items():
        shape = v.shape
        if 'seq_layer.in_proj' in k:
            ms_tp[k.replace("in_proj", "ogate_proj")] = v[:shape[1]]
            ms_tp[k.replace("in_proj", "x_proj")] = v[shape[1]: shape[1] * 2]
            ms_tp[k.replace("in_proj", "fgate_proj")] = v[shape[1] * 2: shape[1] * 3]
            ms_tp[k.replace("in_proj", "qk_proj")] = v[shape[1] * 3: ]
        elif "seq_layer.gate_bias" in k:
            ms_tp[k.replace("gate_bias", "fgate_proj.bias")] = v
        elif "seq_layer.input_norm" in k:
            ms_tp[k.replace("seq_layer.input_norm", "seq_norm")] = v
        elif "hidden_layer.ln" in k:
            ms_tp[k.replace("hidden_layer.ln", "hidden_norm")] = v            
        else:
            ms_tp[k] = v
    print(ms_tp.keys())
    torch.save({"task": ms_tp}, new_path)


def convert_attention():
    pretrained_path = "/scratch/xwei/sequence_model/attention_fineweb_edu_1B_100BT.pth"
    new_path = "/scratch/xwei/sequence_model/attention_fineweb_edu_1B_100BT_tp.pth"
    # pretrained_path = "/claire-rcp-scratch/shared/xwei/models/sequence_models/attention_fineweb_edu_1B_100BT.pth"
    # new_path = "/claire-rcp-scratch/shared/xwei/models/sequence_models/attention_fineweb_edu_1B_100BT_tp.pth"
    torch.serialization.add_safe_globals([EasyDict])
    ckpt = torch.load(pretrained_path, map_location="cuda")
    ms = ckpt['task']
    ms_tp = {}
    for k, v in ms.items():
        shape = v.shape
        if 'seq_layer.in_proj' in k:
            ms_tp[k.replace("in_proj", "v_proj")] = v[:shape[0] // 3]
            ms_tp[k.replace("in_proj", "q_proj")] = v[shape[0] // 3: shape[0] * 2 // 3]
            ms_tp[k.replace("in_proj", "k_proj")] = v[shape[0] * 2 // 3:]
        elif "seq_layer.input_norm" in k:
            ms_tp[k.replace("seq_layer.input_norm", "seq_norm")] = v
        elif "hidden_layer.ln" in k:
            ms_tp[k.replace("hidden_layer.ln", "hidden_norm")] = v            
        else:
            ms_tp[k] = v
    print(ms_tp.keys())
    torch.save({"task": ms_tp}, new_path)

# convert_attention()
convert_rnn()
convert_hybrid()