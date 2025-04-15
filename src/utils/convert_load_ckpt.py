import torch
from easydict import EasyDict
from ..task.task import LMTask
from ..model.embedding.embedding import LMEmbedding
from ..model.head.head import LMHead
from ..model.backbone.rnn import RNNPscan
from ..model.backbone.basic_layer import FFN, Attention, AttentionMid, AttentionMid2
from ..model.backbone.hybrid import HybridPscanRNNFullInterRoPEMid, HybridPscanRNNFullInterRoPEMid2
from transformers import AutoModelForCausalLM


def convert_from_opt(task: LMTask, pretrained_path):
    opt = AutoModelForCausalLM.from_pretrained(pretrained_path, cache_dir="/claire-rcp-scratch/shared/xwei/models/")
    task.embedding.wte.weight.data = opt.model.decoder.embed_tokens.weight.data
    task.head.lm_head.weight.data = opt.lm_head.weight.data
    task.backbone.ln.weight.data = opt.model.decoder.final_layer_norm.weight.data
    nopt_layer = len(opt.model.decoder.layers)
    ntask_layer = len(task.backbone.layers)
    assert nopt_layer == ntask_layer, "number of layers doesn't match"
    for i in range(ntask_layer):
        task.backbone.layers[i].hidden_layer.fc1.weight.data = opt.model.decoder.layers[i].fc1.weight.data
        task.backbone.layers[i].hidden_layer.fc2.weight.data = opt.model.decoder.layers[i].fc2.weight.data
        task.backbone.layers[i].hidden_layer.ln.weight.data = opt.model.decoder.layers[i].final_layer_norm.weight.data
        # if isinstance(task.backbone.layers[i].seq_layer, HybridPscanRNN):
        #     d_model = task.backbone.layers[i].seq_layer.d_model
        #     d_head = task.backbone.layers[i].seq_layer.d_head_v
        #     task.backbone.layers[i].seq_layer.in_proj.weight.data[d_model: 2 * d_model] = opt.model.decoder.layers[i].self_attn.v_proj.weight.data
        #     task.backbone.layers[i].seq_layer.out_proj.weight.data = opt.model.decoder.layers[i].self_attn.out_proj.weight.data
        #     task.backbone.layers[i].seq_layer.qk_proj.weight.data[:d_head] = opt.model.decoder.layers[i].self_attn.q_proj.weight.data[:d_head]
        #     task.backbone.layers[i].seq_layer.qk_proj.weight.data[d_head:] = opt.model.decoder.layers[i].self_attn.k_proj.weight.data[:d_head]
        #     task.backbone.layers[i].seq_layer.input_norm.weight.data = opt.model.decoder.layers[i].self_attn_layer_norm.weight.data
        #     task.backbone.layers[i].seq_layer.in_proj.weight.data = task.backbone.layers[i].seq_layer.in_proj.weight.data.contiguous()
        #     task.backbone.layers[i].seq_layer.qk_proj.weight.data = task.backbone.layers[i].seq_layer.qk_proj.weight.data.contiguous()

        if isinstance(task.backbone.layers[i].seq_layer, Attention):
            d_model = task.backbone.layers[i].seq_layer.d_model
            task.backbone.layers[i].seq_layer.in_proj.weight.data[:d_model] = opt.model.decoder.layers[i].self_attn.v_proj.weight.data
            task.backbone.layers[i].seq_layer.in_proj.weight.data[d_model: 2 * d_model] = opt.model.decoder.layers[i].self_attn.q_proj.weight.data
            task.backbone.layers[i].seq_layer.in_proj.weight.data[2 * d_model:] = opt.model.decoder.layers[i].self_attn.k_proj.weight.data
            task.backbone.layers[i].seq_layer.input_norm.weight.data = opt.model.decoder.layers[i].self_attn_layer_norm.weight.data
            task.backbone.layers[i].seq_layer.out_proj.weight.data = opt.model.decoder.layers[i].self_attn.out_proj.weight.data
            task.backbone.layers[i].seq_layer.in_proj.weight.data = task.backbone.layers[i].seq_layer.in_proj.weight.data.contiguous()

        elif isinstance(task.backbone.layers[i].seq_layer, RNNPscan):
            d_model = task.backbone.layers[i].seq_layer.d_model
            task.backbone.layers[i].seq_layer.input_norm.weight.data = opt.model.decoder.layers[i].self_attn_layer_norm.weight.data
            task.backbone.layers[i].seq_layer.out_proj.weight.data = opt.model.decoder.layers[i].self_attn.out_proj.weight.data
            task.backbone.layers[i].seq_layer.in_proj.weight.data[d_model: 2 * d_model] = opt.model.decoder.layers[i].self_attn.v_proj.weight.data
            task.backbone.layers[i].seq_layer.in_proj.weight.data = task.backbone.layers[i].seq_layer.in_proj.weight.data.contiguous()
        else:
            raise NotImplementedError


def make_contiguous(t: torch.Tensor):
    t = t.contiguous()


def convert_from_structuredffn(task: LMTask, pretrained_path):
    # pretrained_path is sth. like the ckpt_path here.
    ckpt = torch.load(pretrained_path, map_location="cuda")["model"]
    task.embedding.wte.weight.data = ckpt["model.wte.weight"]
    task.head.lm_head.weight.data = ckpt["lm_head.weight"]
    task.backbone.ln.weight.data = ckpt["model.ln_f.weight"]
    ntask_layer = len(task.backbone.layers)
    for i in range(ntask_layer):
        task.backbone.layers[i].hidden_layer.fc1.weight.data = ckpt[f"model.layers.{i}.mlp.fc1.weight"]
        task.backbone.layers[i].hidden_layer.fc2.weight.data = ckpt[f"model.layers.{i}.mlp.fc2.weight"]
        task.backbone.layers[i].hidden_layer.ln.weight.data = ckpt[f"model.layers.{i}.ln2.weight"]
        d_model = task.backbone.d_model
        q, k, v = torch.split(ckpt[f"model.layers.{i}.qkv_linear.weight"], [d_model, d_model, d_model], dim=0)
        qb, kb, vb = torch.split(ckpt[f"model.layers.{i}.qkv_linear.bias"], [d_model, d_model, d_model], dim=0)
        o = ckpt[f"model.layers.{i}.o_linear.weight"]
        ob = ckpt[f"model.layers.{i}.o_linear.bias"]
        ln = ckpt[f"model.layers.{i}.ln1.weight"]
        lnb = ckpt[f"model.layers.{i}.ln1.bias"]
        # if isinstance(task.backbone.layers[i].seq_layer, HybridPscanRNN):
        #     d_model = task.backbone.layers[i].seq_layer.d_model
        #     d_head = task.backbone.layers[i].seq_layer.d_head_v
        #     task.backbone.layers[i].seq_layer.in_proj.weight.data[d_model: 2 * d_model] = v
        #     task.backbone.layers[i].seq_layer.out_proj.weight.data = o
        #     task.backbone.layers[i].seq_layer.qk_proj.weight.data[:d_head] = q[:d_head]
        #     task.backbone.layers[i].seq_layer.qk_proj.weight.data[d_head:] = k[:d_head]
        #     task.backbone.layers[i].seq_layer.input_norm.weight.data = ln
        #     make_contiguous(task.backbone.layers[i].seq_layer.in_proj.weight.data)
        #     make_contiguous(task.backbone.layers[i].seq_layer.qk_proj.weight.data)

        if isinstance(task.backbone.layers[i].seq_layer, Attention):
            d_model = task.backbone.layers[i].seq_layer.d_model
            task.backbone.layers[i].seq_layer.in_proj.weight.data[:d_model] = v
            task.backbone.layers[i].seq_layer.in_proj.bias.data[:d_model] = vb
            task.backbone.layers[i].seq_layer.in_proj.weight.data[d_model: 2 * d_model] = q
            task.backbone.layers[i].seq_layer.in_proj.bias.data[d_model: 2 * d_model] = qb
            task.backbone.layers[i].seq_layer.in_proj.weight.data[2 * d_model:] = k
            task.backbone.layers[i].seq_layer.in_proj.bias.data[2 * d_model:] = kb
            task.backbone.layers[i].seq_layer.input_norm.weight.data = ln
            task.backbone.layers[i].seq_layer.input_norm.bias.data = lnb
            task.backbone.layers[i].seq_layer.out_proj.weight.data = o
            task.backbone.layers[i].seq_layer.out_proj.bias.data = ob

            task.backbone.layers[i].hidden_layer.fc1.bias.data = ckpt[f"model.layers.{i}.mlp.fc1.bias"]
            task.backbone.layers[i].hidden_layer.fc2.bias.data = ckpt[f"model.layers.{i}.mlp.fc2.bias"]
            task.backbone.layers[i].hidden_layer.ln.bias.data = ckpt[f"model.layers.{i}.ln2.bias"]
            make_contiguous(task.backbone.layers[i].seq_layer.in_proj.weight.data)
            make_contiguous(task.backbone.layers[i].seq_layer.in_proj.bias.data)

        elif isinstance(task.backbone.layers[i].seq_layer, RNNPscan):
            d_model = task.backbone.layers[i].seq_layer.d_model
            task.backbone.layers[i].seq_layer.input_norm.weight.data = ln
            task.backbone.layers[i].seq_layer.out_proj.weight.data = o
            task.backbone.layers[i].seq_layer.in_proj.weight.data[d_model: 2 * d_model] = v
            make_contiguous(task.backbone.layers[i].seq_layer.in_proj.weight.data)
        else:
            raise NotImplementedError


def convert_from_sequence_models(task: LMTask, pretrained_path):
    # for mid training
    ckpt = torch.load(pretrained_path, map_location="cuda")
    d_model = task.backbone.d_model
    state_dict = dict(task.named_parameters())
    for k, v in ckpt["task"].items():
        if "head" in k:
            continue
        if isinstance(task.backbone.layers[0].seq_layer, AttentionMid):
            if "in_proj" in k:
                state_dict[k.replace("in_proj", "qk_proj")].data.copy_(v)
            else:
                state_dict[k].data.copy_(v)
        elif isinstance(task.backbone.layers[0].seq_layer, AttentionMid2):
            if "in_proj" in k:
                state_dict[k.replace("in_proj", "qk_proj")].data.copy_(v[d_model:])
                state_dict[k.replace("in_proj", "v_proj")].data.copy_(v[:d_model])
            else:
                state_dict[k].data.copy_(v)
        elif isinstance(task.backbone.layers[0].seq_layer, HybridPscanRNNFullInterRoPEMid):
            if "in_proj" in k:
                state_dict[k].data.copy_(v[: 3 * d_model])
                state_dict[k.replace("in_proj", "qk_proj")].data.copy_(v[3 * d_model:])
            else:
                state_dict[k].data.copy_(v)
        elif isinstance(task.backbone.layers[0].seq_layer, HybridPscanRNNFullInterRoPEMid2):
            if "in_proj" in k:
                state_dict[k].data[: d_model] = v[:d_model]
                state_dict[k].data[d_model: ] = v[2 * d_model: 3 * d_model]
                state_dict[k.replace("in_proj", "qk_proj")].data[:d_model] = v[d_model: 2 * d_model]
                state_dict[k.replace("in_proj", "qk_proj")].data[d_model:] = v[3 * d_model:]
            else:
                state_dict[k].data.copy_(v)
        else:
            state_dict[k].data.copy_(v)


def convert(task, pretrained_path):
    torch.serialization.add_safe_globals([EasyDict])
    if not isinstance(task, LMTask):
        raise NotImplementedError
    if "opt" in pretrained_path:
        convert_from_opt(task, pretrained_path)
    elif "structuredffn" in pretrained_path.lower():
        convert_from_structuredffn(task, pretrained_path)
    elif "sequence_model" in pretrained_path:
        convert_from_sequence_models(task, pretrained_path)
    else:
        raise NotImplementedError