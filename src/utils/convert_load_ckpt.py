from ..task.task import LMTask
from ..model.embedding.embedding import LMEmbedding
from ..model.head.head import LMHead
from ..model.backbone.rnn import RNNPscan
from ..model.backbone.hybrid import HybridPscanC2, HybridLinearC3
from ..model.backbone.linear_attention import LinearAttentionCustom
from ..model.backbone.basic_layer import FFN, Attention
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
        if isinstance(task.backbone.layers[i].seq_layer, HybridPscanC2):
            d_model = task.backbone.layers[i].seq_layer.d_model
            d_head = task.backbone.layers[i].seq_layer.d_head_v
            task.backbone.layers[i].seq_layer.in_proj.weight.data[d_model: 2 * d_model] = opt.model.decoder.layers[i].self_attn.v_proj.weight.data
            task.backbone.layers[i].seq_layer.out_proj.weight.data = opt.model.decoder.layers[i].self_attn.out_proj.weight.data
            task.backbone.layers[i].seq_layer.qk_proj.weight.data[:d_head] = opt.model.decoder.layers[i].self_attn.q_proj.weight.data[:d_head]
            task.backbone.layers[i].seq_layer.qk_proj.weight.data[d_head:] = opt.model.decoder.layers[i].self_attn.k_proj.weight.data[:d_head]
            task.backbone.layers[i].seq_layer.input_norm.weight.data = opt.model.decoder.layers[i].self_attn_layer_norm.weight.data
            task.backbone.layers[i].seq_layer.in_proj.weight.data = task.backbone.layers[i].seq_layer.in_proj.weight.data.contiguous()
            task.backbone.layers[i].seq_layer.qk_proj.weight.data = task.backbone.layers[i].seq_layer.qk_proj.weight.data.contiguous()

        elif isinstance(task.backbone.layers[i].seq_layer, Attention):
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


def convert(task, pretrained_path):
    if not isinstance(task, LMTask):
        raise NotImplementedError
    if "opt" in pretrained_path:
        convert_from_opt(task, pretrained_path)