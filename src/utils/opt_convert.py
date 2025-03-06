# # Load model directly
# import os
# import sys
# from transformers import AutoTokenizer, AutoModelForCausalLM
# project_root = os.path.dirname(
#     os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# )
# print(project_root)
# sys.path.insert(0, project_root)
# from src.model.backbone.hybrid import HybridPscanC2, HybridLinearC3
# keys = dict(HybridPscanC2(d_model=64, out_gating=True).named_parameters())
# print(keys.keys())
# model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m")
# print(model)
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
#         model.lm_head]
# for x in list:
#     print(x.weight.shape)