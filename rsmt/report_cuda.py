import argparse
import csv
import math
from pathlib import Path
from statistics import geometric_mean, median

from rsmt.testcases.workloads import load_design


LABELS = {
    "torch_cpu": "PyTorch CPU",
    "torch_gpu": "PyTorch GPU",
    "inductor": "TorchInductor",
    "triton": "Triton",
    "cuda_cpp": "CUDA C++",
    "cuda_rust": "CUDA Rust",
}
TIMINGS = ("wall_us", "event_us", "event_p25_us", "event_p75_us")
REPRESENTATIVE_CASES = [
    ("synthetic", degree, batch) for degree in (4, 9) for batch in (64, 4096)
]


def expected_cases():
    real, full = [], []
    for design in ("cva6", "jpeg"):
        _, groups = load_design(design)
        for degree, nets in sorted(groups.items()):
            count = len(nets)
            for batch in sorted({min(64, count), min(4096, count), count}):
                real.append((design, degree, batch))
            full.append((design, degree, count))
    synthetic = [("synthetic", d, b) for d in range(4, 10) for b in (64, 4096)]
    return real, full, synthetic


def read_results(path, expected):
    expected_keys = {(*case, backend) for case in expected for backend in LABELS}
    rows = {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = row["design"], int(row["degree"]), int(row["nets"]), row["backend"]
            if key not in expected_keys or key in rows:
                raise ValueError(f"{path}: unexpected or duplicate measurement for {key}.")
            fields = TIMINGS[:1] if key[-1] == "torch_cpu" else TIMINGS
            values = [float(row[field]) for field in fields]
            if any(not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError(f"{path}: invalid timings for {key}.")
            if len(values) > 1 and not values[2] <= values[1] <= values[3]:
                raise ValueError(f"{path}: invalid event quartiles for {key}.")
            rows[key] = row
    if rows.keys() != expected_keys:
        raise ValueError(f"{path} does not contain every case for all six backends.")
    return rows


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(passes):
    for key, first in passes[0].items():
        row = {field: first[field] for field in ("design", "degree", "nets", "backend")}
        for field in TIMINGS[:2]:
            values = [float(run[key][field]) for run in passes if run[key][field]]
            for label, function in (("median", median), ("min", min), ("max", max)):
                row[f"{field}_{label}"] = f"{function(values):.3f}" if values else ""
        yield key, row


def format_summary(summary, full_cases):
    def timing(case, backend, metric):
        return float(summary[*case, backend][f"{metric}_us_median"])

    lines = [
        "## Speedup across the 12 full CVA6 and JPEG batches", "",
        "Each batch contributes equally to the geometric mean. Speedups use the median "
        "of the three pass medians. CPU comparisons use synchronized wall time and "
        "GPU comparisons use CUDA event time.", "",
        "| Backend | Wall speedup vs CPU | Event speedup vs PyTorch GPU | Event speedup vs Inductor |",
        "| --- | ---: | ---: | ---: |",
    ]
    for backend, label in LABELS.items():
        if backend == "torch_cpu":
            continue
        ratios = [
            geometric_mean(timing(case, baseline, metric) / timing(case, backend, metric)
                           for case in full_cases)
            for baseline, metric in (("torch_cpu", "wall"), ("torch_gpu", "event"),
                                     ("inductor", "event"))
        ]
        lines.append(f"| {label} | " + " | ".join(f"{ratio:.2f}×" for ratio in ratios) + " |")

    lines.extend([
        "", "## Selected synthetic cases", "",
        "Four and nine pins bracket the tested pin counts. Both batch sizes show how the "
        "same shapes scale. Cells show median wall time for CPU and median CUDA event time "
        "for GPU, in µs per batch.", "",
        "| Pins | Nets | " + " | ".join(LABELS.values()) + " | Best GPU (M nets/s) |",
        "| ---: | ---: | " + " | ".join(["---:"] * (len(LABELS) + 1)) + " |",
    ])
    for case in REPRESENTATIVE_CASES:
        _, degree, batch = case
        cpu_wall = timing(case, "torch_cpu", "wall")
        gpu_events = [timing(case, name, "event") for name in LABELS if name != "torch_cpu"]
        times = " | ".join(f"{value:,.2f}" for value in (cpu_wall, *gpu_events))
        lines.append(f"| {degree} | {batch:,} | {times} | {batch / min(gpu_events):.2f} |")
    return "\n".join(lines) + "\n"


def report(run_dir):
    real, full, synthetic = expected_cases()
    passes = [
        read_results(run_dir / f"run-{number}" / "real.csv", real)
        | read_results(run_dir / f"run-{number}" / "synthetic.csv", synthetic)
        for number in (1, 2, 3)
    ]
    measurements = [
        {"run_id": f"run-{number}", "correctness": "passed", **row}
        for number, run in enumerate(passes, 1)
        for row in run.values()
    ]
    summary = dict(summarize(passes))
    write_csv(run_dir / "timings.csv", measurements[0].keys(), measurements)
    write_csv(run_dir / "summary.csv", next(iter(summary.values())).keys(), summary.values())
    (run_dir / "results.md").write_text(
        "# RSMT benchmark results\n\n"
        "All six backends passed all 38 cases in three independent passes. "
        "[Per-pass timings](timings.csv), [per-case medians and ranges](summary.csv), "
        "[run environment](environment.txt).\n\n"
        + format_summary(summary, full),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description="Summarize three completed RSMT CUDA passes.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    try:
        report(args.run_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote timings.csv, summary.csv, and results.md to {args.run_dir}")


if __name__ == "__main__":
    main()
