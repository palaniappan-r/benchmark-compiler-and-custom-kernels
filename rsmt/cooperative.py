import argparse
import csv
from pathlib import Path
import sys

import torch

from rsmt.benchmark import DEFAULT_POWV, cuda_event_stats, wall_time_us
from rsmt.common.flute_tables import load_flute_tables
from rsmt.common.ptx import PtxKernel
from rsmt.testcases.workloads import load_design
from rsmt.triton.kernel import make_runner as make_triton_runner


CASES = {
    "cva6": (64, 532, 2970),
    "jpeg": (64, 532),
    "synthetic": (64, 532, 4096),
}
KERNELS = ("cpp_original", "rust_original", "cpp_cooperative", "rust_cooperative")


def main():
    parser = argparse.ArgumentParser(description="Compare CUDA launch layouts on nine-pin nets.")
    parser.add_argument("--ptx-dir", type=Path, required=True, help="Directory with all four PTX files.")
    parser.add_argument("--powv", type=Path, default=DEFAULT_POWV,
                        help="Override the included FLUTE table.")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable to this process.")

    device = torch.device("cuda:0")
    torch.set_num_threads(1)
    table = load_flute_tables(args.powv)[9]
    tensors = table.to_tensors(device)
    modules = {name: PtxKernel(args.ptx_dir / f"{name}.ptx", device) for name in KERNELS}
    backends = {"triton": make_triton_runner(table, tensors)}
    backends.update({name: module.bind(table, tensors) for name, module in modules.items()})
    names = list(backends)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if not args.check_only:
        writer.writerow(("pass", "design", "degree", "nets", "backend", "correctness",
                         "event_us", "event_p25_us", "event_p75_us", "wall_us"))
    with torch.inference_mode():
        for design, sizes in CASES.items():
            _, groups = load_design(design)
            for size in sizes:
                batch = groups[9][:size]
                if len(batch) != size:
                    raise ValueError(f"{design} fixture has fewer than {size} nine-pin nets.")
                pins = torch.tensor([net.pins for net in batch], dtype=torch.int32, device=device)
                expected = torch.tensor([net.wirelength for net in batch], dtype=torch.int64,
                                        device=device)
                for name, run in backends.items():
                    torch.testing.assert_close(run(pins), expected, atol=0, rtol=0,
                                               msg=f"{design} {size} {name}")
                    torch.testing.assert_close(run(pins[:0]), expected[:0], atol=0, rtol=0)
                print(f"{design}, {size} nets: checked {len(backends)} backends", file=sys.stderr)
                if args.check_only:
                    continue
                for repeat in range(3):
                    for name in names[repeat:] + names[:repeat]:
                        run = backends[name]
                        timings = (*cuda_event_stats(run, pins), wall_time_us(run, pins, 1))
                        writer.writerow((repeat + 1, design, 9, size, name, "passed",
                                         *(f"{time:.3f}" for time in timings)))


if __name__ == "__main__":
    main()
