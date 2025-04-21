# seq_len=4096
for seq_len in 4096 8192 16384 32768
do
    torchrun --nnodes=1 --nproc-per-node=4 lm.py experiment=pg19_val/midtrain/hybridl16-xl data.val.seq_len=${seq_len} model.backbone.seq_cell.chunk_size=16
    torchrun --nnodes=1 --nproc-per-node=4 lm.py experiment=pg19_val/midtrain/hybridl16-xl data.val.seq_len=${seq_len} model.backbone.seq_cell.chunk_size=64
    torchrun --nnodes=1 --nproc-per-node=4 lm.py experiment=pg19_val/midtrain/hybridl16-xl data.val.seq_len=${seq_len} model.backbone.seq_cell.chunk_size=128
    torchrun --nnodes=1 --nproc-per-node=4 lm.py experiment=pg19_val/midtrain/rnn-xl data.val.seq_len=${seq_len} 
    torchrun --nnodes=1 --nproc-per-node=4 lm.py experiment=pg19_val/midtrain/attention-xl data.val.seq_len=${seq_len}
done