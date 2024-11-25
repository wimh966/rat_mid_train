import os
import sys
import hydra
import wandb
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
print(project_root)
sys.path.insert(0, project_root)
from src.trainer.lm_trainer import LMTrainer
from src.utils.registry import get_all_registries

registries = get_all_registries()
import src.model
import src.task
import src.optimization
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
    gpu_id = int(os.getenv("RANK", -1))
    trainer = LMTrainer(config)
    trainer.train()
    if gpu_id != -1:
        dist.barrier()
    print("Finish Training!")
    print("Begin to validate!")
    trainer_output = trainer.validate()
    if "ppl" in config.task.metric_names:
        print(
            "The validation loss is {:.4f} and validation ppl is {:.4f}".format(
                trainer_output["loss"], trainer_output["ppl"]
            )
        )
    elif "acc" in config.task.metric_names:
        print(
            "The validation loss is {:.4f} and validation acc is {:.2f}".format(
                trainer_output["loss"], trainer_output["acc"]
            )
        )
    if gpu_id in [-1, 0] and config.wandb_use:
        wandb.finish()


if __name__ == "__main__":
    OmegaConf.register_new_resolver("eval", eval)
    gpu_id = int(os.getenv("RANK", -1))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", -1))
    if gpu_id != -1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl", world_size=world_size, rank=gpu_id, init_method="env://"
        )

    main()
