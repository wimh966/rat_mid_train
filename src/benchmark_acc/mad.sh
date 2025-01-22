lr1=0.0001
lr2=0.0005
lr3=0.001
wd1=0.0
wd2=0.1
wandb_job_type=mad
wandb_use=true
data=${1}
lr=${2}
wd=${3}
lr_command="optim.optimizer.lr="
wd_command="optim.optimizer.weight_decay="
la="torchrun --nnode=1 --nproc-per-node=1 lm.py experiment=mad/base wandb.job_type=${wandb_job_type} wandb_use=${wandb_use} data=mad/${data} model/backbone/layer@model.backbone.seq_cell=linear_attention model.backbone.seq_cell.rope=true"
retnet="torchrun --nnode=1 --nproc-per-node=1 lm.py experiment=mad/base wandb.job_type=${wandb_job_type} wandb_use=${wandb_use} data=mad/${data} model/backbone/layer@model.backbone.seq_cell=retnet model.backbone.seq_cell.rope=true"
mlstm="torchrun --nnode=1 --nproc-per-node=1 lm.py experiment=mad/base wandb.job_type=${wandb_job_type} wandb_use=${wandb_use} data=mad/${data} model/backbone/layer@model.backbone.seq_cell=mlstm model.backbone.seq_cell.rope=true"
mamba2custom="torchrun --nnode=1 --nproc-per-node=1 lm.py experiment=mad/base wandb.job_type=${wandb_job_type} wandb_use=${wandb_use} data=mad/${data} model/backbone/layer@model.backbone.seq_cell=mamba2_custom model.backbone.seq_cell.chunk_size=32 model.backbone.seq_cell.rope=true"
ga="torchrun --nnode=1 --nproc-per-node=1 lm.py experiment=mad/base wandb.job_type=${wandb_job_type} wandb_use=${wandb_use} data=mad/${data} model/backbone/layer@model.backbone.seq_cell=gated_attention model.backbone.seq_cell.rope=true"

rnn_attention_base_c1="torchrun --nnode=1 --nproc-per-node=1 lm.py experiment=mad/base wandb.job_type=${wandb_job_type} wandb_use=${wandb_use} data=mad/${data} model/backbone/layer@model.backbone.seq_cell=rnn_attention_base model.backbone.seq_cell.chunk_size=1"
rnn_attention_base_c2="torchrun --nnode=1 --nproc-per-node=1 lm.py experiment=mad/base wandb.job_type=${wandb_job_type} wandb_use=${wandb_use} data=mad/${data} model/backbone/layer@model.backbone.seq_cell=rnn_attention_base model.backbone.seq_cell.chunk_size=2"
rnn_attention_base_c4="torchrun --nnode=1 --nproc-per-node=1 lm.py experiment=mad/base wandb.job_type=${wandb_job_type} wandb_use=${wandb_use} data=mad/${data} model/backbone/layer@model.backbone.seq_cell=rnn_attention_base model.backbone.seq_cell.chunk_size=4"
rnn_attention_base_c16="torchrun --nnode=1 --nproc-per-node=1 lm.py experiment=mad/base wandb.job_type=${wandb_job_type} wandb_use=${wandb_use} data=mad/${data} model/backbone/layer@model.backbone.seq_cell=rnn_attention_base model.backbone.seq_cell.chunk_size=16"
rnn_attention_base_c32="torchrun --nnode=1 --nproc-per-node=1 lm.py experiment=mad/base wandb.job_type=${wandb_job_type} wandb_use=${wandb_use} data=mad/${data} model/backbone/layer@model.backbone.seq_cell=rnn_attention_base model.backbone.seq_cell.chunk_size=32"
rnn_attention_base_c64="torchrun --nnode=1 --nproc-per-node=1 lm.py experiment=mad/base wandb.job_type=${wandb_job_type} wandb_use=${wandb_use} data=mad/${data} model/backbone/layer@model.backbone.seq_cell=rnn_attention_base model.backbone.seq_cell.chunk_size=64"
rnn_attention_base_c128="torchrun --nnode=1 --nproc-per-node=1 lm.py experiment=mad/base wandb.job_type=${wandb_job_type} wandb_use=${wandb_use} data=mad/${data} model/backbone/layer@model.backbone.seq_cell=rnn_attention_base model.backbone.seq_cell.chunk_size=128"


# ${la} ${lr_command}${lr} ${wd_command}${wd}
# ${retnet} ${lr_command}${lr} ${wd_command}${wd}
# ${mlstm} ${lr_command}${lr} ${wd_command}${wd}
# ${mamba2custom} ${lr_command}${lr} ${wd_command}${wd}
# ${ga} ${lr_command}${lr} ${wd_command}${wd}
${rnn_attention_base_c1} ${lr_command}${lr} ${wd_command}${wd}
${rnn_attention_base_c2} ${lr_command}${lr} ${wd_command}${wd}
${rnn_attention_base_c4} ${lr_command}${lr} ${wd_command}${wd}
${rnn_attention_base_c16} ${lr_command}${lr} ${wd_command}${wd}
${rnn_attention_base_c32} ${lr_command}${lr} ${wd_command}${wd}
${rnn_attention_base_c64} ${lr_command}${lr} ${wd_command}${wd}
${rnn_attention_base_c128} ${lr_command}${lr} ${wd_command}${wd}