import os
import sys
import copy
import hydra
import wandb
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from omegaconf.listconfig import ListConfig

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(project_root)
sys.path.insert(0, project_root)
from src.trainer.lm_trainer import LMTrainer
from src.trainer.lm_shard_trainer import LMShardTrainer
from src.utils.registry import get_all_registries
registries = get_all_registries()
import src.model
import src.task
import src.optim
import src.data  # to load all the things into registries

for registry in registries:
    registry._is_register = False


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="config",
)
def main(config):
    print(config)
    config.model.backbone._name_ = "sequence"
    config.model.backbone.seq_cell._name_ = "attention"
    config.model.backbone.hidden_cell._name_ = "ffn"
    gpu_id = int(os.getenv("RANK", -1))
    shard_trainer = LMShardTrainer(config)
    trainer_config = copy.deepcopy(config)
    # trainer_config.model.backbone._name_ = "sequence"
    # trainer_config.model.backbone.seq_cell._name_ = "attention"
    # trainer_config.model.backbone.hidden_cell._name_ = "ffn"
    trainer = LMTrainer(trainer_config)
    trainloader_iter = iter(trainer.train_loader)
    shard_trainloader_iter = iter(shard_trainer.train_loader)
    # for k, v in shard_trainer.task_wrapper.state_dict().items():
    #     new_k = "_orig_mod.module." + k.replace("_orig_mod.", "")
    #     assert torch.allclose(v, trainer.task_wrapper.state_dict()[new_k], atol=1.0e-4, rtol=1.0e-4)
    # shard_trainer.task_wrapper = torch.compile(shard_trainer.task_wrapper)
    # trainer.task_wrapper = torch.compile(trainer.task_wrapper)
    for i in range(100):

        # for k, v in shard_trainer.task_wrapper.state_dict().items():
        #     assert torch.allclose(v, trainer.task.state_dict()[k], atol=1.0e-4, rtol=1.0e-4)

        inputs, labels = next(trainloader_iter)
        shard_inputs, shard_labels = next(shard_trainloader_iter)
        shard_loss, shard_predicts = shard_trainer.forward(inputs, labels)
        shard_loss.backward()
        shard_trainer.cac_gradient_clipping()
        shard_trainer.optimizer.step()
        shard_trainer.lr_scheduler.step()
        shard_trainer.optimizer.zero_grad()

        loss, predicts = trainer.forward(inputs, labels)
        loss.backward()
        if trainer.gradient_clipping is not False:
            torch.nn.utils.clip_grad_norm_(trainer.task.parameters(), trainer.gradient_clipping)
        trainer.optimizer.step()
        trainer.lr_scheduler.step()
        trainer.optimizer.zero_grad()

        # assert torch.allclose(predicts, shard_predicts, atol=1e-2, rtol=1e-2), f"Wrong at {i}"
        assert torch.allclose(loss, shard_loss, atol=1e-3, rtol=1e-3), f"Wrong at {i}, {loss}, {shard_loss}"

    # loss, metric = trainer.validate()
    # shard_loss, shard_metric = shard_trainer.validate()
    # print(loss, metric)
    # print(shard_loss, shard_metric)


if __name__ == "__main__":
    OmegaConf.register_new_resolver("eval", eval)
    OmegaConf.register_new_resolver("int", int)
    gpu_id = int(os.getenv("RANK", -1))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", -1))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", world_size=world_size, rank=gpu_id, init_method="env://")
    main()
    dist.destroy_process_group()
