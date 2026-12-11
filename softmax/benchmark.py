import argparse
import csv
from pathlib import Path
from statistics import median, quantiles
import sys

import torch

from softmax.common.reference import expected_output
from softmax.testcases.cases import (
    ATOL, CASES, ROW_SUM_ATOL, RTOL, TIMING_SEED, check_inputs, standard_normal,
)


ROOT = Path(__file__).resolve().parent
BACKENDS = ("torch_cpu", "torch_gpu", "inductor", "triton", "cuda_cpp", "cuda_rust")
SUPPLEMENTARY = ("torch_native_softmax",)
FIELDS = (
    "run_id", "case", "rows", "cols", "backend", "wall_us", "event_us", "event_p25_us",
    "event_p75_us", "rows_per_s", "wall_speedup_vs_cpu", "event_speedup_vs_torch_gpu",
    "event_speedup_vs_inductor",
)


def make_runners(backends, gpu, modules):
    runners = {}
    for name in backends:
        if name == "torch_cpu":
            from softmax.torch_cpu.backend import make_runner

            runners[name] = torch.device("cpu"), make_runner()
            continue
        if name == "torch_gpu":
            from softmax.torch_gpu.backend import make_runner
        elif name == "torch_native_softmax":
            from softmax.torch_gpu.backend import make_native_runner as make_runner
        elif name == "inductor":
            from softmax.inductor.backend import make_runner
        elif name == "triton":
            from softmax.triton.kernel import make_runner
        else:
            make_runner = modules[name].bind
        runners[name] = gpu, make_runner()
    return runners


def check_case(case, runners):
    if "inductor" in runners:
        # Start each case with a fresh compiler cache, then warm the exact shape before timing.
        torch.compiler.reset()
    for label, cpu_input in check_inputs(case):
        expected = expected_output(cpu_input)
        inputs = {device: cpu_input.to(device) for device, _ in runners.values()}
        for name, (device, run) in runners.items():
            actual = run(inputs[device])
            where = f"{case.name} ({case.rows}x{case.cols}), {label}, {name}"
            if actual.dtype != torch.float32 or actual.shape != cpu_input.shape:
                raise ValueError(f"{where}: returned {tuple(actual.shape)} {actual.dtype}.")
            actual = actual.cpu()
            try:
                torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)
            except AssertionError as error:
                raise ValueError(f"{where}: {error}") from None
            row_error = (actual.double().sum(dim=-1) - 1).abs().max().item()
            if row_error > ROW_SUM_ATOL:
                raise ValueError(f"{where}: a row sums to 1 ± {row_error:.3g}.")


def wall_time_us(run, x, threads):
    from torch.utils.benchmark import Timer

    measurement = Timer(
        stmt="run(x)", globals={"run": run, "x": x}, num_threads=threads,
    ).blocked_autorange(min_run_time=0.5)
    return measurement.median * 1e6


def cuda_event_stats(run, x, warmup=25, repeats=200):
    for _ in range(warmup):
        run(x)
    torch.cuda.synchronize(x.device)
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeats)
    ]
    stream = torch.cuda.current_stream(x.device)
    for start, end in events:
        start.record(stream)
        run(x)
        end.record(stream)
    events[-1][1].synchronize()
    times = [1000 * start.elapsed_time(end) for start, end in events]
    p25, _, p75 = quantiles(times, n=4, method="inclusive")
    return median(times), p25, p75


def ratio(baseline, value):
    return "" if baseline is None or not value else f"{baseline / value:.3f}"


def time_case(writer, run_id, case, runners, threads):
    cpu_input = standard_normal(case.rows, case.cols, TIMING_SEED)
    inputs = {device: cpu_input.to(device) for device, _ in runners.values()}
    wall, events = {}, {}
    for name, (device, run) in runners.items():
        x = inputs[device]
        if device.type == "cuda":
            events[name] = cuda_event_stats(run, x)
        wall[name] = wall_time_us(run, x, threads)

    for name, value in wall.items():
        event = events.get(name)
        event_text = [""] * 3 if event is None else [f"{v:.3f}" for v in event]
        latency = value if event is None else event[0]
        event_us = None if event is None else event[0]
        writer.writerow([
            run_id, case.name, case.rows, case.cols, name, f"{value:.3f}", *event_text,
            f"{case.rows / latency * 1e6:.1f}",
            ratio(wall.get("torch_cpu"), value),
            ratio(events.get("torch_gpu", (None,))[0], event_us),
            ratio(events.get("inductor", (None,))[0], event_us),
        ])


def main():
    parser = argparse.ArgumentParser(description="Check and benchmark row-wise FP32 softmax.")
    names = BACKENDS + SUPPLEMENTARY
    parser.add_argument("--backend", nargs="+", choices=names,
                        help="Default: all six backends plus torch_native_softmax.")
    parser.add_argument("--case", nargs="+", choices=[case.name for case in CASES],
                        help="Default: all six cases.")
    parser.add_argument("--cpp-ptx", type=Path, default=ROOT / "build/softmax_cpp.ptx")
    parser.add_argument("--rust-ptx", type=Path, default=ROOT / "build/softmax_rust.ptx")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--run-id", default="local", help="Label written to every CSV row.")
    args = parser.parse_args()
    default_backends = ("torch_cpu",) if args.cpu_only else names
    backends = tuple(dict.fromkeys(args.backend or default_backends))
    cases = [case for case in CASES if not args.case or case.name in args.case]
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.cpu_only and any(name != "torch_cpu" for name in backends):
        parser.error("--cpu-only can only select the torch_cpu backend.")

    gpu = None
    modules = {}
    try:
        if any(name != "torch_cpu" for name in backends):
            if not torch.cuda.is_available():
                parser.error("CUDA is unavailable. Use --cpu-only or run on the NVIDIA host.")
            gpu = torch.device("cuda:0")
            native_paths = {"cuda_cpp": args.cpp_ptx, "cuda_rust": args.rust_ptx}
            for name, path in native_paths.items():
                if name in backends:
                    from softmax.common.ptx import PtxKernel

                    modules[name] = PtxKernel(path, gpu)
            print(f"GPU {torch.cuda.get_device_name(gpu)}; PyTorch CUDA {torch.version.cuda}",
                  file=sys.stderr)

        torch.set_num_threads(args.threads)
        print(f"PyTorch {torch.__version__}; CPU threads {args.threads}; run {args.run_id}",
              file=sys.stderr)
        writer = csv.writer(sys.stdout, lineterminator="\n")
        if not args.check_only:
            writer.writerow(FIELDS)
        with torch.inference_mode():
            for case in cases:
                runners = make_runners(backends, gpu, modules)
                check_case(case, runners)
                print(f"{case.name}: {case.rows}x{case.cols}, {len(runners)} backends verified",
                      file=sys.stderr)
                if not args.check_only:
                    time_case(writer, args.run_id, case, runners, args.threads)
                    sys.stdout.flush()
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
