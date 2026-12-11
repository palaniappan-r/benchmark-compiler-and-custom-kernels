import torch


def softmax_reference(x):
    """Decomposed row-wise softmax over the last dimension of a contiguous FP32 matrix."""
    shifted = x - x.amax(dim=-1, keepdim=True)
    numerators = shifted.exp()
    return numerators / numerators.sum(dim=-1, keepdim=True)


def expected_output(x):
    """Evaluate the same decomposition in FP64 on the CPU and round to FP32."""
    return softmax_reference(x.detach().cpu().double()).float()
