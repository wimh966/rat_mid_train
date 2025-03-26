seq_len=4096
nb_param=730 * 10**6
data=100 * 10**9
compute = nb_param * data * 6
#𝜂opt = 0.3118 · 𝐶 −0.1250 𝐵opt = 0.2920 · 𝐶 0.3271
lr = 0.3118 * (compute **(-0.125))
bs = 0.2920 * (compute ** (0.3271)) # batches of tokens
print(f"batch size : {bs / seq_len} \t learning rate : {lr}")


# 1.3b model, global_bs=512 (486), lr: 7e-4
# 730m model, bs=384 (402) lr: 8.0e-4
# 350m model, bs=256 (312) lr: 9.0e-4