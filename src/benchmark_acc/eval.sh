# seq_len=4096
for seq_len in 3584 4096 4608 # 5120 5632 6144 6656 7168 7680 8192 8704 9216 9728 10240 10752 11264 11776 12288 12800 13312 13824 14336 14848 15360 15872 16384
do
    # torchrun --nnodes=1 --nproc-per-node=1 lm.py experiment=pg19/eval/rnn-xl data.val.seq_len=${seq_len}
    # torchrun --nnodes=1 --nproc-per-node=1 lm.py experiment=pg19/eval/rat-xl data.val.seq_len=${seq_len} 
    # torchrun --nnodes=1 --nproc-per-node=1 lm.py experiment=pg19/eval/attention-xl data.val.seq_len=${seq_len}
    # torchrun --nnodes=1 --nproc-per-node=1 lm.py experiment=pg19/eval/attention_localattention_interleave-xl data.val.seq_len=${seq_len} 
    # torchrun --nnodes=1 --nproc-per-node=1 lm.py experiment=pg19/eval/rat_localattention_interleave-xl data.val.seq_len=${seq_len}
    # torchrun --nnodes=1 --nproc-per-node=1 lm.py experiment=pg19/eval/attention_localattention_nope-xl data.val.seq_len=${seq_len} 
    torchrun --nnodes=1 --nproc-per-node=1 lm.py experiment=pg19/eval/rat_localattention_nope-xl data.val.seq_len=${seq_len}
done