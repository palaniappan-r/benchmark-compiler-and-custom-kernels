import argparse
import csv
import math
import os
from pathlib import Path
from statistics import geometric_mean, median
from tempfile import NamedTemporaryFile

from softmax.testcases.cases import CASES


ROOT = Path(__file__).resolve().parent
START = "<!-- cuda-suite:start -->"
END = "<!-- cuda-suite:end -->"
LABELS = {
    "torch_cpu": "PyTorch CPU",
    "torch_gpu": "PyTorch GPU",
    "inductor": "TorchInductor",
    "triton": "Triton",
    "cuda_cpp": "CUDA C++",
    "cuda_rust": "CUDA Rust",
}
NATIVE = "torch_native_softmax"
GPU = [name for name in LABELS if name != "torch_cpu"]
CUSTOM = ("triton", "cuda_cpp", "cuda_rust")
# Nonblank source lines per backend. Shared files count once for each backend that uses them.
SOURCES = {
    "torch_cpu": ("common/reference.py", "torch_cpu/backend.py"),
    "torch_gpu": ("common/reference.py", "torch_gpu/backend.py"),
    "inductor": ("common/reference.py", "inductor/backend.py"),
    "triton": ("triton/kernel.py",),
    "cuda_cpp": ("cuda_cpp/softmax_cuda.cu", "common/ptx.py"),
    "cuda_rust": ("cuda_rust/src/main.rs", "common/ptx.py"),
}


def measured(row, field):
    value = float(row[field])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid {field} for {row['backend']} in run {row['run_id']}.")
    return value


def read_runs(run_dir):
    """Return {(case, backend): [(wall_us, event_us or None), ...]} across runs."""
    paths = sorted(run_dir.glob("run*.csv"))
    if not paths:
        raise ValueError(f"No run*.csv files in {run_dir}.")
    samples, run_ids = {}, []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        if not rows:
            raise ValueError(f"{path} has no timing rows.")
        run_ids.append(rows[0]["run_id"])
        seen = set()
        for row in rows:
            key = row["case"], row["backend"]
            if key in seen:
                raise ValueError(f"Duplicate {key} in {path}.")
            seen.add(key)
            event = measured(row, "event_us") if row["event_us"] else None
            samples.setdefault(key, []).append((measured(row, "wall_us"), event))
    return samples, run_ids


def summary(samples, case, backend, use_event):
    values = [event if use_event else wall for wall, event in samples.get((case, backend), [])]
    if not values or None in values:
        return None
    return median(values), min(values), max(values)


def cell(stats):
    if stats is None:
        return "-"
    mid, low, high = stats
    return f"{mid:.2f} [{low:.2f}–{high:.2f}]"


def source_lines(name):
    total = 0
    for relative in SOURCES[name]:
        text = (ROOT / relative).read_text(encoding="utf-8")
        total += sum(1 for line in text.splitlines() if line.strip())
    return total


def compile_section(run_dir, output):
    samples, run_ids = read_runs(run_dir)
    environment = (run_dir / "environment.txt").read_text(encoding="utf-8").strip()
    relative = Path(os.path.relpath(run_dir, output.parent)).as_posix()
    present = [name for name in LABELS if any(key[1] == name for key in samples)]
    gpu = [name for name in GPU if name in present]
    lines = [
        "## CUDA host results", "",
        f"Runs: {', '.join(run_ids)}. Every backend passed the correctness checks before timing.",
        "Each cell is the median of the per-run medians, with the range across runs in brackets.",
        "The raw files stay in the git-ignored `build/` folder of the machine that ran the suite.", "",
        "```text", environment, "```", "",
        f"Raw data: `{relative}/run*.csv`", "",
        "### GPU latency (CUDA event time, µs)", "",
        "| Case | Rows × cols | " + " | ".join(LABELS[n] for n in gpu) + " |",
        "| --- | --- | " + " | ".join(["---:"] * len(gpu)) + " |",
    ]
    for case in CASES:
        values = [cell(summary(samples, case.name, n, True)) for n in gpu]
        lines.append(f"| {case.name} | {case.rows:,} × {case.cols:,} | " + " | ".join(values) + " |")

    lines += ["", "### Speedups from CUDA event medians", "",
              "| Case | " + " | ".join(
                  f"{LABELS[n]} vs {LABELS[b]}" for n in CUSTOM if n in present
                  for b in ("torch_gpu", "inductor")) + " | Rust vs C++ |",
              "| --- | " + " | ".join(
                  ["---:"] * (2 * sum(n in present for n in CUSTOM) + 1)) + " |"]
    ratios = {}
    for case in CASES:
        med = {n: summary(samples, case.name, n, True) for n in gpu}
        values = []
        for n in CUSTOM:
            if n not in present:
                continue
            for base in ("torch_gpu", "inductor"):
                if med.get(n) and med.get(base):
                    r = med[base][0] / med[n][0]
                    ratios.setdefault((n, base), []).append(r)
                    values.append(f"{r:.2f}×")
                else:
                    values.append("-")
        cpp, rust = med.get("cuda_cpp"), med.get("cuda_rust")
        values.append(f"{cpp[0] / rust[0]:.2f}×" if cpp and rust else "-")
        lines.append(f"| {case.name} | " + " | ".join(values) + " |")
    if ratios:
        geo = [f"{geometric_mean(ratios[key]):.2f}×" if key in ratios else "-"
               for key in ((n, b) for n in CUSTOM if n in present for b in ("torch_gpu", "inductor"))]
        lines.append("| geometric mean | " + " | ".join(geo) + " | |")
    lines += ["", "Rust vs C++ is the CUDA Rust speed relative to CUDA C++ (C++ time ÷ Rust time).", ""]

    lines += ["### CPU to GPU (synchronized wall time, µs)", "",
              "| Case | " + " | ".join(LABELS[n] for n in present) + " |",
              "| --- | " + " | ".join(["---:"] * len(present)) + " |"]
    for case in CASES:
        values = [cell(summary(samples, case.name, n, False)) for n in present]
        lines.append(f"| {case.name} | " + " | ".join(values) + " |")

    if any(key[1] == NATIVE for key in samples):
        lines += ["", "### Supplementary: `torch.nn.functional.softmax` (CUDA event time, µs)", "",
                  "| Case | Native softmax | PyTorch GPU (decomposed) |", "| --- | ---: | ---: |"]
        for case in CASES:
            lines.append(f"| {case.name} | {cell(summary(samples, case.name, NATIVE, True))} | "
                         f"{cell(summary(samples, case.name, 'torch_gpu', True))} |")

    lines += ["", "### Source lines", "",
              "Nonblank lines of kernel and wrapper code, counting the shared reference and PTX launcher once per backend. Build scripts are excluded.", "",
              "| Backend | Lines |", "| --- | ---: |"]
    lines += [f"| {LABELS[n]} | {source_lines(n)} |" for n in LABELS]
    return "\n".join(lines) + "\n"


def update_report(output, section):
    title = "# Row-wise softmax benchmark results\n"
    original = output.read_text(encoding="utf-8") if output.exists() else title
    if START in original or END in original:
        before, start, rest = original.partition(START)
        _, end, after = rest.partition(END)
        if not start or not end or START in after or END in after:
            raise ValueError("Invalid CUDA results markers in the existing report.")
    else:
        before, after = original.rstrip() + "\n\n", "\n"
    updated = f"{before}{START}\n{section}{END}{after}"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(updated)
    try:
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Add completed softmax timings to the report.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, help="Default: results.md in the run folder.")
    args = parser.parse_args()
    output = args.output or args.run_dir / "results.md"
    try:
        update_report(output, compile_section(args.run_dir, output))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
