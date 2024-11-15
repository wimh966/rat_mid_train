import torch
import sys
sys.path.append("/claire-rcp-scratch/home/xwei/transformers/utils/painting/src")
import act as painting_act


class DrawData:

    def __init__(self, num_layers=12, max_step=30, step_gap=1):
        self.step_gap = step_gap
        self.max_step = max_step # should consider the gradient accmumulation here
        self.step = 0
        self.total_step = 0
        self.num_layers = num_layers
        self.x_data = []
        self.y_data = [
            {"mean": [],
             "std": [],
             "min": [],
             "max": [],
             "norm": []} 
            for i in range(num_layers)
        ]

    def set_step(self, ):
        self.step = 0

    def cac_info(self, y: torch.Tensor):
        return {
            "mean": [y.mean().item()],
            "std": [y.std().item()],
            "min": [y.min().item()],
            "max": [y.max().item()],
            "norm": [y.norm().item()]
        }

    @torch.no_grad()
    def add_data(self, y):
        if self.step >= self.max_step:
            return
        if self.step % self.step_gap == 0:
            self.x_data.append(self.step)
            info = self.cac_info(y)
            for p in info:
                self.y_data[self.total_step % self.num_layers][p] += info[p]
        if (self.total_step + 1) % self.num_layers == 0:
            self.step += 1
        self.total_step += 1

    def draw_mean_std_range(self, draw_shape=(1, 1), figsize=None, labels=('steps', 'value'), save_path="test.png"):
        painting_act.draw_mean_std_range(self.x_data, self.y_data, draw_shape, figsize, labels, save_path)

    def draw_norm(self, draw_shape=(1, 1), figsize=None, labels=('steps', 'value'), save_path="test.png"):
        painting_act.draw_norm(self.x_data, self.y_data, draw_shape, figsize, labels, save_path)
