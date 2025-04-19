import subprocess
import re
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--chunk_size", type=int, required=True)     # 倒数第二个路径部分
parser.add_argument("--exp", type=str, required=True)     # 倒数第二个路径部分
parser.add_argument("--seq_len", type=int, required=True)    # 倒数第一个路径部分
args = parser.parse_args()
multipliers = range(2, 65, 2)
base_command = [
    "torchrun", "--nnodes=1", "--nproc-per-node=1", 
    "lm.py", f"experiment=pg19_val/{args.exp}",
    f"model.backbone.seq_cell.chunk_size={args.chunk_size}",
    f"data.val.seq_len={args.seq_len}" 
]

results = {}


for m in multipliers:
    pe_base = 10000 * m
    print(f"\n🚀 Running experiment with model.embedding.pe.base={pe_base}...")

    cmd = base_command + [f"model.embedding.pe.base={pe_base}"]

    try:
        output = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed for base={pe_base}")
        print(e.output)
        continue

    match = re.search(r"validation loss is ([\d.]+) and metric is ([\d.]+)", output)
    if match:
        val_loss = float(match.group(1))
        metric = float(match.group(2))
        results[pe_base] = (val_loss, metric)
        print(f"✅ base={pe_base}: val_loss={val_loss}, metric={metric}")
    else:
        print("⚠️ Could not find loss and metric in output.")


print("\n📊 Sweep summary:")
for k in sorted(results):
    val_loss, metric = results[k]
    print(f"base={k}: val_loss={val_loss:.4f}, metric={metric:.4f}")

if results:
    best_base = min(results, key=lambda k: results[k][1])  # 选 metric 最小的
    best_loss, best_metric = results[best_base]
    print(f"\n🏆 Best base: {best_base} → val_loss={best_loss:.4f}, metric={best_metric:.4f}")
else:
    print("⚠️ No valid results found.")
