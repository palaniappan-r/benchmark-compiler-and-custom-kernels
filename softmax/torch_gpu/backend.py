import torch

from softmax.common.reference import softmax_reference


def make_runner():
    return softmax_reference


def make_native_runner():
    """Supplementary measurement: PyTorch's fused softmax kernel."""

    def run(x):
        return torch.nn.functional.softmax(x, dim=-1)

    return run
