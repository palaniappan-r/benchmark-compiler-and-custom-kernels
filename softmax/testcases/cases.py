from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Case:
    name: str
    rows: int
    cols: int
    purpose: str


# The evaluation plan's six main shapes, in plan order.
CASES = (
    Case("small_batch", 32, 1024, "Small batch at the reference width"),
    Case("narrow", 1024, 128, "Narrow rows at a fixed batch size"),
    Case("reference", 1024, 1024, "Row-count and width comparisons"),
    Case("wide", 1024, 4096, "Wide rows at the same batch size"),
    Case("large_batch", 4096, 1024, "Large batch at the reference width"),
    Case("partial_tile", 1024, 1000, "Partial tile after choosing kernel settings"),
)
CHECK_SEEDS = (0, 1, 2)
TIMING_SEED = 0
RTOL = 1e-5
ATOL = 1e-6
ROW_SUM_ATOL = 1e-5


def standard_normal(rows, cols, seed):
    """Generate on the CPU so every backend and device sees identical values."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, cols, generator=generator, dtype=torch.float32)


def check_inputs(case):
    """Yield labelled CPU inputs for the correctness checks of one case."""
    for seed in CHECK_SEEDS:
        yield f"seed {seed}", standard_normal(case.rows, case.cols, seed)
    x = standard_normal(case.rows, case.cols, 0)
    yield "offset +1000", x + 1000.0
    yield "offset -1000", x - 1000.0
    constant = x.clone()
    levels = torch.linspace(-50.0, 50.0, constant[::2].shape[0])
    constant[::2] = levels[:, None]
    yield "constant rows", constant
    yield "scale x30", x * 30.0
