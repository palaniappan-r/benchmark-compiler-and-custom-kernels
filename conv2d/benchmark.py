import argparse
import csv
from pathlib import Path
from statistics import median, quantiles
import sys

import torch

from conv2d.common.reference import disable_tf32, expected_output
from conv2d.testcases.cases import ATOL, CASES, RTOL, TIMING_SEED, check_inputs, random_inputs


ROOT = Path(__file__).resolve().parent
BACKENDS = ("torch_cpu", "torch_gpu", "inductor", "triton", "cuda_cpp", "cuda_rust")
FIELDS = (
    "run_id", "case", "batch", "in_channels", "out_channels", "height", "width", "backend",
    "wall_us", "event_us", "event_p25_us", "event_p75_us", "images_per_s",
    "wall_speedup_vs_cpu", "event_speedup_vs_torch_gpu", "event_speedup_vs_inductor",
)


def make_runners(backends, gpu, modules):
    runners = {}
    for name in backends:
        if name == "torch_cpu":
            from conv2d.torch_cpu.backend import make_runner

            runners[name] = torch.device("cpu"), make_runner()
            continue
        if name == "torch_gpu":
            from conv2d.torch_gpu.backend import make_runner
        elif name == "inductor":
            from conv2d.inductor.backend import make_runner
        elif name == "triton":
            from conv2d.triton.kernel import make_runner
        else:
            make_runner = modules[name].bind
        runners[name] = gpu, make_runner()
    return runners


def describe(case):
    return (f"{case.name} (N={case.batch}, C={case.in_channels}, OC={case.out_channels}, "
            f"{case.height}x{case.width})")


def check_case(case, runners):
    if "inductor" in runners:
        # Start each case with a fresh compiler cache, then warm the exact shape before timing.
        torch.compiler.reset()
    output_shape = (case.batch, case.out_channels, case.height, case.width)
    for label, cpu_inputs in check_inputs(case):
        expected = expected_output(*cpu_inputs)
        inputs = {
            device: tuple(t.to(device).contiguous() for t in cpu_inputs)
            for device, _ in runners.values()
        }
        for name, (device, run) in runners.items():
            actual = run(*inputs[device])
            where = f"{describe(case)}, {label}, {name}"
            if actual.dtype != torch.float32 or tuple(actual.shape) != output_shape:
                raise ValueError(f"{where}: returned {tuple(actual.shape)} {actual.dtype}.")
            try:
                torch.testing.assert_close(actual.cpu(), expected, rtol=RTOL, atol=ATOL)
            except AssertionError as error:
                raise ValueError(f"{where}: {error}") from None


def wall_time_us(run, args, threads):
    from torch.utils.benchmark import Timer

    measurement = Timer(
        stmt="run(*args)", globals={"run": run, "args": args}, num_threads=threads,
    ).blocked_autorange(min_run_time=0.5)
    return measurement.median * 1e6


def cuda_event_stats(run, args, warmup=25, repeats=200):
    device = args[0].device
    for _ in range(warmup):
        run(*args)
    torch.cuda.synchronize(device)
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeats)
    ]
    stream = torch.cuda.current_stream(device)
    for start, end in events:
        start.record(stream)
        run(*args)
        end.record(stream)
    events[-1][1].synchronize()
    times = [1000 * start.elapsed_time(end) for start, end in events]
    p25, _, p75 = quantiles(times, n=4, method="inclusive")
    return median(times), p25, p75


def ratio(baseline, value):
    return "" if baseline is None or not value else f"{baseline / value:.3f}"


def time_case(writer, run_id, case, runners, threads):
    cpu_inputs = random_inputs(case, TIMING_SEED)
    inputs = {
        device: tuple(t.to(device).contiguous() for t in cpu_inputs)
        for device, _ in runners.values()
    }
    wall, events = {}, {}
    for name, (device, run) in runners.items():
        args = inputs[device]
        if device.type == "cuda":
            events[name] = cuda_event_stats(run, args)
        wall[name] = wall_time_us(run, args, threads)

    for name, value in wall.items():
        event = events.get(name)
        event_text = [""] * 3 if event is None else [f"{v:.3f}" for v in event]
        latency = value if event is None else event[0]
        event_us = None if event is None else event[0]
        writer.writerow([
            run_id, case.name, case.batch, case.in_channels, case.out_channels, case.height,
            case.width, name, f"{value:.3f}", *event_text, f"{case.batch / latency * 1e6:.1f}",
            ratio(wall.get("torch_cpu"), value),
            ratio(events.get("torch_gpu", (None,))[0], event_us),
            ratio(events.get("inductor", (None,))[0], event_us),
        ])


def main():
    parser = argparse.ArgumentParser(
        description="Check and benchmark FP32 3x3 convolution with bias and ReLU."
    )
    parser.add_argument("--backend", nargs="+", choices=BACKENDS, help="Default: all six.")
    parser.add_argument("--case", nargs="+", choices=[case.name for case in CASES],
                        help="Default: all six cases.")
    parser.add_argument("--cpp-ptx", type=Path, default=ROOT / "build/conv2d_cpp.ptx")
    parser.add_argument("--rust-ptx", type=Path, default=ROOT / "build/conv2d_rust.ptx")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--run-id", default="local", help="Label written to every CSV row.")
    args = parser.parse_args()
    default_backends = ("torch_cpu",) if args.cpu_only else BACKENDS
    backends = tuple(dict.fromkeys(args.backend or default_backends))
    cases = [case for case in CASES if not args.case or case.name in args.case]
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.cpu_only and any(name != "torch_cpu" for name in backends):
        parser.error("--cpu-only can only select the torch_cpu backend.")

    disable_tf32()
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
                    from conv2d.common.ptx import PtxKernel

                    modules[name] = PtxKernel(path, gpu)
            print(f"GPU {torch.cuda.get_device_name(gpu)}; PyTorch CUDA {torch.version.cuda}; "
                  f"cuDNN {torch.backends.cudnn.version()}; TF32 disabled", file=sys.stderr)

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
                print(f"{describe(case)}: {len(runners)} backends verified", file=sys.stderr)
                if not args.check_only:
                    time_case(writer, args.run_id, case, runners, args.threads)
                    sys.stdout.flush()
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
