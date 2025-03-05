# from ..task.task import LMTask
# from ..model.embedding.embedding import LMEmbedding
# from ..model.head.head import LMHead
# from ..model.backbone.hybrid import HybridPscanC2, HybridLinearC3
# from ..model.backbone.linear_attention import LinearAttentionCustom
# from ..model.backbone.basic_layer import FFN, Attention
# from transformers import AutoModelForCausalLM

# prefix = model.model.decoder
# list = [prefix.embed_tokens,
#         prefix.final_layer_norm,
#         prefix.layers[0].self_attn.k_proj,
#         prefix.layers[0].self_attn.q_proj,
#         prefix.layers[0].self_attn.v_proj,
#         prefix.layers[0].self_attn.out_proj,
#         prefix.layers[0].self_attn_layer_norm,
#         prefix.layers[0].fc1,
#         prefix.layers[0].fc2,
#         prefix.layers[0].final_layer_norm,
#         prefix.lm_head]

# hybrid_pscan_c2_opt_map = {
#     ""
# }
# def convert_opt(task: LMTask, pretrained_path):
#     opt = AutoModelForCausalLM.from_pretrained(pretrained_path)
#     task.backbone
#     task.embedding: LMEmbedding
#     task.head: LMHead
#     map = {
#         t
#     }
#     task.head.lm_head.weight.data = opt.lm_head.data
    

# def convert(task, pretrained_path):
#     if not isinstance(task, LMTask):
#         raise NotImplementedError
#     if "opt" in pretrained_path:
#         convert_opt()