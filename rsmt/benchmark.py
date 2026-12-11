import argparse
import csv
import hashlib
from pathlib import Path
import random
from statistics import median, quantiles
import sys

import torch

from rsmt.common.flute_tables import load_flute_tables
from rsmt.naive.naive_rsmt import naive_rsmt
from rsmt.reference.openroad import flute_lengths
from rsmt.testcases.workloads import Net, load_design
from rsmt.torch_cpu.backend import make_runner as make_cpu_runner


ROOT = Path(__file__).resolve().parent
DEFAULT_POWV = ROOT / "testcases/flute/POWV9.dat"
BACKENDS = ("torch_cpu", "torch_gpu", "inductor", "triton", "cuda_cpp", "cuda_rust")
FIELDS = (
    "design", "degree", "nets", "backend", "wall_us", "event_us", "event_p25_us",
    "event_p75_us", "wall_speedup_vs_cpu", "event_speedup_vs_torch_gpu",
    "event_speedup_vs_inductor",
)


def make_runners(table, backends, gpu, modules):
    cpu = torch.device("cpu")
    runners = {}
    if "torch_cpu" in backends:
        runners["torch_cpu"] = cpu, make_cpu_runner(table)
    if gpu is None:
        return runners

    tensors = table.to_tensors(gpu)
    for name in backends:
        if name == "torch_cpu":
            continue
        if name == "torch_gpu":
            from rsmt.torch_gpu.backend import make_runner
        elif name == "inductor":
            from rsmt.inductor.backend import make_runner
        elif name == "triton":
            from rsmt.triton.kernel import make_runner
        else:
            make_runner = modules[name].bind
        runners[name] = gpu, make_runner(table, tensors)
    return runners


def synthetic_nets(degree, count, openroad):
    rng = random.Random(2026 + degree)
    grid = [(x, y) for x in range(-8, 9) for y in range(-8, 9)]
    base = [
        [(0, i) for i in range(degree)],
        [(i, 0) for i in range(degree)],
    ]
    if degree == 4:
        base.extend([
            [(0, 0), (0, 1), (1, 0), (1, 1)],
            [(0, 0), (0, 4), (4, 1), (4, 3)],
        ])
    nets = [
        variant
        for net in base
        for variant in (
            net,
            net[::-1],
            [(x + 17, y - 23) for x, y in net],
            [(y, x) for x, y in net],
        )
    ][:count]
    nets.extend(rng.sample(grid, degree) for _ in range(count - len(nets)))
    lengths = flute_lengths(nets, openroad)
    return [Net(str(i), pins, length) for i, (pins, length) in enumerate(zip(nets, lengths))]


def check_case(design, nets, runners, inputs, check_empty):
    if "inductor" in runners:
        # The suite deliberately specializes many shapes. Start each case with
        # a fresh compiler cache, then warm the exact shape before timing.
        torch.compiler.reset()
    expected = [net.wirelength for net in nets]
    if len(nets[0].pins) == 4:
        for net in nets[:16]:
            exact = naive_rsmt(net.pins)
            if exact != net.wirelength:
                raise ValueError(f"{design} {net.name}: exact {exact}, FLUTE {net.wirelength}.")
    for name, (device, run) in runners.items():
        pins = inputs[device]
        result = run(pins)
        if result.dtype != torch.int64 or result.shape != (len(nets),):
            raise ValueError(f"{name} returned {result.shape} {result.dtype}; expected int64 lengths.")
        for net, actual, want in zip(nets, result.tolist(), expected, strict=True):
            if actual != want:
                raise ValueError(f"{design} {net.name}, {name}: got {actual}, expected {want}.")
        if check_empty:
            empty = run(pins[:0])
            if empty.shape != (0,) or empty.dtype != torch.int64:
                raise ValueError(f"{name} returned an invalid result for an empty batch.")


def wall_time_us(run, pins, threads):
    from torch.utils.benchmark import Timer

    measurement = Timer(
        stmt="run(pins)", globals={"run": run, "pins": pins}, num_threads=threads,
    ).blocked_autorange(min_run_time=0.5)
    return measurement.median * 1e6


def cuda_event_stats(run, pins, warmup=25, repeats=200):
    for _ in range(warmup):
        run(pins)
    torch.cuda.synchronize(pins.device)
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeats)
    ]
    stream = torch.cuda.current_stream(pins.device)
    for start, end in events:
        start.record(stream)
        run(pins)
        end.record(stream)
    events[-1][1].synchronize()
    times = [1000 * start.elapsed_time(end) for start, end in events]
    p25, _, p75 = quantiles(times, n=4, method="inclusive")
    return median(times), p25, p75


def speedup(baseline, value):
    return "" if baseline is None or not value else f"{baseline / value:.3f}"


def time_case(writer, design, degree, count, runners, inputs, threads):
    wall = {}
    events = {}
    for name, (device, run) in runners.items():
        pins = inputs[device]
        if device.type == "cuda":
            events[name] = cuda_event_stats(run, pins)
        wall[name] = wall_time_us(run, pins, threads)

    for name, value in wall.items():
        event = events.get(name)
        event_text = [""] * 3 if event is None else [f"{v:.3f}" for v in event]
        event_us = None if event is None else event[0]
        writer.writerow([
            design, degree, count, name, f"{value:.3f}", *event_text,
            speedup(wall.get("torch_cpu"), value),
            speedup(events.get("torch_gpu", (None,))[0], event_us),
            speedup(events.get("inductor", (None,))[0], event_us),
        ])


def benchmark_design(args, design, tables, gpu, modules, writer):
    batch_sizes = args.batches or ([64, 4096] if design == "synthetic" else ["full"])
    if design == "synthetic":
        count = max(batch_sizes)
        if args.openroad:
            groups = {degree: synthetic_nets(degree, count, args.openroad)
                      for degree in args.degrees}
        else:
            _, groups = load_design("synthetic")
            if any(count > len(groups.get(degree, ())) for degree in args.degrees):
                raise ValueError("The included synthetic fixture has 4,096 nets per degree. "
                                 "Pass --openroad to generate larger batches.")
    else:
        metadata, groups = load_design(design, args.fixture)
        print(f"{design} {metadata['platform']}, {metadata['checkpoint']}, "
              f"{metadata['dbu_per_micron']} DBU/µm, ODB {metadata['odb_sha256']}",
              file=sys.stderr)
    if not groups.keys() & set(args.degrees):
        raise ValueError(f"{design} has no nets for the selected pin counts.")

    for degree in args.degrees:
        nets = groups.get(degree)
        if not nets:
            continue
        runners = make_runners(tables[degree], args.backends, gpu, modules)
        devices = {device for device, _ in runners.values()}
        sizes = dict.fromkeys(
            len(nets) if size == "full" else min(size, len(nets)) for size in batch_sizes
        )
        for index, count in enumerate(sizes):
            batch = nets[:count]
            cpu_pins = torch.tensor([net.pins for net in batch], dtype=torch.int32)
            inputs = {device: cpu_pins.to(device) for device in devices}
            check_case(design, batch, runners, inputs, check_empty=index == 0)
            print(f"{design}: degree {degree}, {count} nets, {len(runners)} backends verified",
                  file=sys.stderr)
            if not args.check_only:
                time_case(writer, design, degree, count, runners, inputs, args.threads)


def batch_size(value):
    if value == "full":
        return value
    size = int(value)
    if not 1 <= size < 2**31:
        raise argparse.ArgumentTypeError("Batch sizes must fit a positive int32.")
    return size


def main():
    parser = argparse.ArgumentParser(description="Check and benchmark low-degree RSMT wirelength.")
    parser.add_argument("--design", nargs="+", choices=("cva6", "jpeg", "synthetic"),
                        default=["cva6", "jpeg"])
    parser.add_argument("--fixture", type=Path, help="Use a regenerated fixture for one design.")
    parser.add_argument("--powv", type=Path, default=DEFAULT_POWV,
                        help="Override the included FLUTE table.")
    parser.add_argument("--openroad", help="Generate synthetic inputs with an OpenROAD executable.")
    parser.add_argument("--backend", nargs="+", choices=BACKENDS)
    parser.add_argument("--cpp-ptx", type=Path, default=ROOT / "build/rsmt_cpp.ptx")
    parser.add_argument("--rust-ptx", type=Path, default=ROOT / "build/rsmt_rust.ptx")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--degrees", type=int, nargs="+", choices=range(4, 10),
                        default=list(range(4, 10)))
    parser.add_argument("--batches", type=batch_size, nargs="+", metavar="SIZE|full")
    args = parser.parse_args()
    default_backends = ("torch_cpu",) if args.cpu_only else BACKENDS
    args.backends = tuple(dict.fromkeys(args.backend or default_backends))
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.cpu_only and any(name != "torch_cpu" for name in args.backends):
        parser.error("--cpu-only can only select the torch_cpu backend.")
    if args.fixture and (len(args.design) != 1 or args.design[0] == "synthetic"):
        parser.error("--fixture requires exactly one real design.")
    if "synthetic" in args.design and "full" in (args.batches or []):
        parser.error("Synthetic workloads require numeric batch sizes.")

    gpu = None
    modules = {}
    try:
        if any(name != "torch_cpu" for name in args.backends):
            if not torch.cuda.is_available():
                parser.error("CUDA is unavailable. Use --cpu-only or run on the NVIDIA host.")
            gpu = torch.device("cuda:0")
            native_paths = {"cuda_cpp": args.cpp_ptx, "cuda_rust": args.rust_ptx}
            for name, path in native_paths.items():
                if name in args.backends:
                    from rsmt.common.ptx import PtxKernel

                    modules[name] = PtxKernel(path, gpu)
            print(f"GPU {torch.cuda.get_device_name(gpu)}; PyTorch CUDA {torch.version.cuda}",
                  file=sys.stderr)

        torch.set_num_threads(args.threads)
        print(f"PyTorch {torch.__version__}; CPU threads {args.threads}", file=sys.stderr)
        with args.powv.open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
        print(f"POWV9 SHA-256 {checksum}", file=sys.stderr)
        tables = load_flute_tables(args.powv, last_degree=max(args.degrees))
        writer = csv.writer(sys.stdout, lineterminator="\n")
        if not args.check_only:
            writer.writerow(FIELDS)
        with torch.inference_mode():
            for design in args.design:
                benchmark_design(args, design, tables, gpu, modules, writer)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
