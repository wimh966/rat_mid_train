import numpy as np
loss_list = []
rnn = {2048: np.nan, 2560: np.nan, 3072: np.nan, 3584:2.70, 4096: 2.69, 4608: 2.69}
ratl16_swa = {2048: np.nan, 2560: np.nan, 3072: np.nan, 3584:2.59, 4096:2.58, 4608: 2.58}
attention_swa = {2048: np.nan, 2560: np.nan, 3072: np.nan, 3584:2.59, 4096:2.58, 4608: 2.59}
attention_swa_nope = {}
ratl16_swa_nope = {3584: 2.61, 4096: 2.60, 4608: 2.60}
dict_keys = list(range(512, 3072 + 512, 512))
ind = 0
with open("output1.log", "r") as f:
    for line in f:
        if line.startswith("validation loss is"):
            # line like: validation loss is 2.6743 and metric is 14.50...
            parts = line.strip().split()
            try:
                loss = float(parts[3])  # 第四个 token 是 loss 值
                loss = round(loss, 2)
                if ind % 4 == 0:
                    rnn[dict_keys[ind // 4]] = loss
                elif ind % 4 == 2:
                    ratl16_swa[dict_keys[ind // 4]] = loss
                elif ind % 4 == 1:
                    attention_swa[dict_keys[ind // 4]] = loss
                elif ind % 4 == 3:
                    ratl16_swa_nope[dict_keys[ind // 4]] = loss
                ind += 1
            except (IndexError, ValueError):
                continue

dict_keys = list(range(5120, 16384 + 512, 512))
ind = 0
with open("output.log", "r") as f:
    for line in f:
        if line.startswith("validation loss is"):
            # line like: validation loss is 2.6743 and metric is 14.50...
            parts = line.strip().split()
            try:
                loss = float(parts[3])  # 第四个 token 是 loss 值
                loss = round(loss, 2)
                if ind % 4 == 0:
                    rnn[dict_keys[ind // 4]] = loss
                elif ind % 4 == 2:
                    ratl16_swa[dict_keys[ind // 4]] = loss
                elif ind % 4 == 1:
                    attention_swa[dict_keys[ind // 4]] = loss
                elif ind % 4 == 3:
                    ratl16_swa_nope[dict_keys[ind // 4]] = loss
                ind += 1
            except (IndexError, ValueError):
                continue


dict_keys = list(range(512, 16384 + 512, 512))
ind = 0
with open("output2.log", "r") as f:
    for line in f:
        if line.startswith("validation loss is"):
            # line like: validation loss is 2.6743 and metric is 14.50...
            parts = line.strip().split()
            try:
                loss = float(parts[3])  # 第四个 token 是 loss 值
                loss = round(loss, 2)
                attention_swa_nope[dict_keys[ind]] = loss
                ind += 1
            except (IndexError, ValueError):
                continue

rnn = dict(sorted(rnn.items()))
ratl16_swa = dict(sorted(ratl16_swa.items()))
attention_swa = dict(sorted(attention_swa.items()))
attention_swa_nope = dict(sorted(attention_swa_nope.items()))
ratl16_swa_nope = dict(sorted(ratl16_swa_nope.items()))

print(rnn)
print(ratl16_swa)
print(attention_swa)
print(attention_swa_nope)
print(ratl16_swa_nope)
# print(loss_list)
