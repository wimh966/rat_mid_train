import torch
import numpy as np
import os
import torch.nn.functional as F
from torch.utils.data import DataLoader
from ..utils.registry import data_registry


class MadDataset(torch.utils.data.Dataset):

    def __init__(self, tokenized_file_path="") -> None:
        super().__init__()
        if tokenized_file_path == "":
            self.inputs = None
            self.targets = None
        else:
            self.inputs = torch.tensor(np.load(os.path.join(tokenized_file_path, 'inputs.npy')), dtype=torch.long)
            self.targets = torch.tensor(np.load(os.path.join(tokenized_file_path, 'targets.npy')), dtype=torch.long)
            # inputs (B, L)
            # targets (B, L)
            # the preprocess makes the seq_len into -1, thus to enable faster computation, we pad 1 back
            if self.inputs.shape[-1] % 32 != 0:
                self.inputs = F.pad(self.inputs, (0, 1), value=0)
                self.targets = F.pad(self.targets, (0, 1), value=-100)

    def __getitem__(self, idx):
        assert self.inputs is not None, 'no data generated yet; call self.generate_data!'
        return self.inputs[idx], self.targets[idx]

    def __len__(self):
        assert self.inputs is not None, 'no data generated yet; call self.generate_data!'
        return len(self.inputs)


@data_registry.register("mad")
def mad_dataloader(tokenized_file_path="", batch_size=128, seed=None, **kwargs):
    # only support single gpu for mad dataset
    dataset = MadDataset(tokenized_file_path)
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True if seed is not None else False,
        num_workers=16,
        pin_memory=True,
        persistent_workers=True,
    )
    dataloader.nsamples = len(dataset)
    return dataloader