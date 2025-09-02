import torch
from easydict import EasyDict
from ..task.task import LMTask
from ..model.backbone.olmo.olmo_rat_guide_linear import OlmoRATGuideLinear


def convert_from_sequence_models(task: LMTask, pretrained_path):
    # for mid training
    ckpt = torch.load(pretrained_path, map_location="cuda")
    state_dict = ckpt['task']
    new_state_dict = {}
    for k, v in state_dict.items():
        if "_orig_mod." in k:
            new_state_dict[k.replace("_orig_mod.", "")] = v
        else:
            new_state_dict[k] = v
    task.load_state_dict(new_state_dict)


def convert_from_olmo(task: LMTask, pretrained_path):        
    ckpt = torch.load(pretrained_path, map_location="cuda")
    new_state_dict = task.state_dict()
    d_model = task.backbone.d_model
    d_ffn = task.backbone.layers[0].hidden_layer.d_ffn
    def convert_weight_bias(key1, key2, st=0, ed=-1): # [st, ed]
        if ed == -1:
            new_state_dict[f"{key1}.weight"][st:] = ckpt[f"{key2}.weight"]
        else:
            new_state_dict[f"{key1}.weight"][st: ed + 1] = ckpt[f"{key2}.weight"]
        assert f"{key2}.bias" not in ckpt

    convert_weight_bias("embedding.wte", "model.embed_tokens")
    convert_weight_bias("backbone.ln", "model.norm")
    convert_weight_bias("head.lm_head", "lm_head")
    for i in range(task.backbone.num_layers):
        seq_layer = f"backbone.layers.{i}.seq_layer"
        hidden_layer = f"backbone.layers.{i}.hidden_layer"
        self_attn = f"model.layers.{i}.self_attn"
        ffn = f"model.layers.{i}.mlp"
        convert_weight_bias(f"{seq_layer}.in_proj", f"{self_attn}.q_proj", st=d_model, ed=2 * d_model - 1)
        convert_weight_bias(f"{seq_layer}.in_proj", f"{self_attn}.k_proj", st=2 * d_model, ed=3 * d_model - 1)
        convert_weight_bias(f"{seq_layer}.in_proj", f"{self_attn}.v_proj", st=0, ed=d_model - 1)
        if isinstance(task.backbone.layers[i].seq_layer, OlmoRATGuideLinear):
            convert_weight_bias(f"{seq_layer}.orig_attn.in_proj", f"{self_attn}.q_proj", st=d_model, ed=2 * d_model - 1)
            convert_weight_bias(f"{seq_layer}.orig_attn.in_proj", f"{self_attn}.k_proj", st=2 * d_model, ed=3 * d_model - 1)
            convert_weight_bias(f"{seq_layer}.orig_attn.in_proj", f"{self_attn}.v_proj", st=0, ed=d_model - 1)
            convert_weight_bias(f"{seq_layer}.orig_attn.q_norm", f"{self_attn}.q_norm")
            convert_weight_bias(f"{seq_layer}.orig_attn.k_norm", f"{self_attn}.k_norm")
            convert_weight_bias(f"{seq_layer}.orig_attn.output_norm", f"model.layers.{i}.post_attention_layernorm")
            convert_weight_bias(f"{seq_layer}.orig_attn.out_proj", f"{self_attn}.o_proj")
            assert new_state_dict[f"{seq_layer}.orig_attn.in_proj.weight"].data_ptr() != new_state_dict[f"{seq_layer}.in_proj.weight"].data_ptr()
        convert_weight_bias(f"{seq_layer}.out_proj", f"{self_attn}.o_proj")
        convert_weight_bias(f"{hidden_layer}.gate_up_proj", f"{ffn}.gate_proj", st=0, ed=d_ffn - 1)
        convert_weight_bias(f"{hidden_layer}.gate_up_proj", f"{ffn}.up_proj", st=d_ffn, ed=-1)
        convert_weight_bias(f"{hidden_layer}.down_proj", f"{ffn}.down_proj")
        convert_weight_bias(f"{seq_layer}.output_norm", f"model.layers.{i}.post_attention_layernorm")
        convert_weight_bias(f"{hidden_layer}.output_norm", f"model.layers.{i}.post_feedforward_layernorm")
        convert_weight_bias(f"{seq_layer}.q_norm", f"{self_attn}.q_norm")
        convert_weight_bias(f"{seq_layer}.k_norm", f"{self_attn}.k_norm")
    task.load_state_dict(new_state_dict)


def convert(task, pretrained_path):
    torch.serialization.add_safe_globals([EasyDict])
    if not isinstance(task, LMTask):
        raise NotImplementedError
    if "olmo_pretrain" in pretrained_path:
        convert_from_olmo(task, pretrained_path)
    elif "sequence_model" in pretrained_path:
        convert_from_sequence_models(task, pretrained_path)
    else:
        raise NotImplementedError