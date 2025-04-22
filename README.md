## File Organization
```
benchmark_acc: entry to benchmark accuracy
benchmark_eff: entry to benchmark efficiency
model:
    backbone: sequence model backbone, and layers
        layers: attention, ffn, hybrid_pscan_rnn_full_interrope (ours), rnn_pscan (simple linear rnn)
    embedding: lm embedding and positional embedding
    head: lm head
task:
    concat backbone, embedding, and head, and also metric and loss
trainer:
    ddp trainer and fsdp trainer (for mid-training)
```

## Experiments
```
# pg19 training
torchrun --nnodes=1 --nproc_per_node=1 lm.py experiment=pg19/hybrid-s
```
