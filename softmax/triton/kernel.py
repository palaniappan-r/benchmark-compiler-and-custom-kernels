import torch
import triton
import triton.language as tl


@triton.jit
def _softmax(x, out, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, BLOCK)
    inside = column < cols
    values = tl.load(x + row * cols + column, inside, other=-float("inf"))
    shifted = values - tl.max(values, axis=0)
    numerators = tl.exp(shifted)
    total = tl.sum(numerators, axis=0)
    tl.store(out + row * cols + column, numerators / total, inside)


def _warps(block):
    if block >= 4096:
        return 16
    if block >= 2048:
        return 8
    return 4


def make_runner():
    """One program per row. The tile covers the whole row, rounded up to a power of two."""

    def run(x):
        rows, cols = x.shape
        out = torch.empty_like(x)
        if rows and cols:
            block = triton.next_power_of_2(cols)
            _softmax[(rows,)](x, out, cols, block, num_warps=_warps(block))
        return out

    return run
