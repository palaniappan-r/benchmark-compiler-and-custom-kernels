import torch

from rsmt.torch_gpu.backend import make_runner as make_eager_runner


def make_runner(table, tensors):
    eager = make_eager_runner(table, tensors)
    return torch.compile(eager, backend="inductor", fullgraph=True, dynamic=False)
