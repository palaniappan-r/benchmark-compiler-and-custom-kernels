from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Case:
    name: str
    batch: int
    in_channels: int
    out_channels: int
    height: int
    width: int
    purpose: str

    @property
    def input_shape(self):
        return self.batch, self.in_channels, self.height, self.width

    @property
    def weight_shape(self):
        return self.out_channels, self.in_channels, 3, 3


# The evaluation plan's six main shapes, in plan order.
CASES = (
    Case("reference", 1, 16, 16, 56, 56, "Reference shape"),
    Case("more_input_channels", 1, 64, 16, 56, 56, "More input channels at fixed output size"),
    Case("more_output_channels", 1, 16, 64, 56, 56, "More output channels at fixed input size"),
    Case("larger_image", 1, 16, 16, 112, 112, "Larger spatial size at fixed channel counts"),
    Case("batch8", 8, 16, 16, 56, 56, "Larger batch at fixed image and channel sizes"),
    Case("odd_size", 1, 16, 16, 55, 57, "Odd spatial size that leaves partial tiles"),
)
CHECK_SEEDS = (0, 1, 2)
TIMING_SEED = 0
RTOL = 1e-4
ATOL = 1e-5


def random_inputs(case, seed):
    """Standard normal input, weights scaled by 1/sqrt(9 * C_in), and bias, generated on the CPU."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(case.input_shape, generator=generator, dtype=torch.float32)
    weight = torch.randn(case.weight_shape, generator=generator, dtype=torch.float32)
    weight /= math.sqrt(9 * case.in_channels)
    bias = torch.randn(case.out_channels, generator=generator, dtype=torch.float32)
    return x, weight, bias


def check_inputs(case):
    """Yield labelled CPU input triples for the correctness checks of one case."""
    for seed in CHECK_SEEDS:
        yield f"seed {seed}", random_inputs(case, seed)
    x, weight, bias = random_inputs(case, 0)

    # Zero input leaves only the bias; mixed signs check that ReLU clamps per channel.
    signs = torch.tensor([1.0, -1.0]).repeat((case.out_channels + 1) // 2)[: case.out_channels]
    yield "zero input, mixed-sign bias", (torch.zeros_like(x), weight, bias.abs() * signs)

    # Impulses in two opposite corners with asymmetric weights expose flipped or
    # shifted taps and wrong padding at the image edges.
    impulse = torch.zeros_like(x)
    impulse[:, :, 0, 0] = 1.0
    impulse[:, :, -1, -1] = 2.0
    taps = torch.arange(1.0, 10.0).reshape(3, 3)
    channel = torch.arange(case.in_channels, dtype=torch.float32).reshape(1, -1, 1, 1)
    output = torch.arange(case.out_channels, dtype=torch.float32).reshape(-1, 1, 1, 1)
    # Positive weights keep every response above zero so ReLU cannot hide a wrong tap.
    asymmetric = (taps + 0.1 * channel + 0.05 * output) / (9 * case.in_channels)
    yield "corner impulses, asymmetric weights", (impulse, asymmetric.contiguous(), torch.zeros_like(bias))
