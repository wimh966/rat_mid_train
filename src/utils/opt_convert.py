# Load model directly
from transformers import AutoTokenizer, AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m")
print(model)
prefix = model.model.decoder
list = [prefix.embed_tokens,
        prefix.final_layer_norm,
        prefix.layers[0].self_attn.k_proj,
        prefix.layers[0].self_attn.q_proj,
        prefix.layers[0].self_attn.v_proj,
        prefix.layers[0].self_attn.out_proj,
        prefix.layers[0].self_attn_layer_norm,
        prefix.layers[0].fc1,
        prefix.layers[0].fc2,
        prefix.layers[0].final_layer_norm,
        model.lm_head]
for x in list:
    print(x.weight.shape)