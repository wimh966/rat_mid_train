seq_len=4096
nb_param=730 * 10**6
data=100 * 10**9
compute = nb_param * data * 6
#𝜂opt = 0.3118 · 𝐶 −0.1250 𝐵opt = 0.2920 · 𝐶 0.3271
lr = 0.3118 * (compute **(-0.125))
bs = 0.2920 * (compute ** (0.3271)) # batches of tokens
print(f"batch size : {bs / seq_len} \t learning rate : {lr}")


# 1.3b model, global_bs=512 (486), lr: 8e-4 (7.6e-4)