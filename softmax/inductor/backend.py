import torch

from softmax.torch_gpu.backend import make_runner as make_eager_runner


def make_runner():
    return torch.compile(
        make_eager_runner(), backend="inductor", mode="default", fullgraph=True, dynamic=False
    )
