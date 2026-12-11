#!/usr/bin/env bash
# Build both native kernels, check every backend on every case, and time the
# full conv2d matrix RUNS times (default 3), each in its own process and run ID.
# Set SKIP_RUST=1 to run the other backends when cargo-oxide is unavailable.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
python=("${BENCHMARK_PYTHON:-$root/.venv/bin/python}")
if ! command -v "${python[0]}" >/dev/null; then
    printf 'Set up the Python environment in README.md before running the suite.\n' >&2
    exit 2
fi
runs=${RUNS:-3}
skip_rust=${SKIP_RUST:-0}
if [[ ! $runs =~ ^[1-9][0-9]*$ ]]; then
    printf 'RUNS must be a positive integer.\n' >&2
    exit 2
fi

gpu=$("${python[@]}" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable to this process. Run from a terminal with NVIDIA device access.")
major, minor = torch.cuda.get_device_capability(0)
print(f"{major}{minor}")
PY
)
if ! "${python[@]}" -c 'import numpy, setuptools, triton; from cuda.bindings import driver'; then
    printf 'Install the benchmark dependencies with uv pip install --python .venv/bin/python -r requirements.txt.\n' >&2
    exit 2
fi
if ! command -v nvcc >/dev/null; then
    printf 'Put nvcc on PATH before running the suite.\n' >&2
    exit 2
fi
if [[ $skip_rust != 1 ]] && ! command -v cargo-oxide >/dev/null; then
    printf 'Put cargo-oxide on PATH, or set SKIP_RUST=1 to run without CUDA Rust.\n' >&2
    exit 2
fi

stamp=$(date +%Y%m%d-%H%M%S)
mkdir -p "$root/conv2d/build"
run_dir=$(mktemp -d "$root/conv2d/build/cuda-suite-$stamp.XXXXXX")
export CUDA_CACHE_PATH="$run_dir/driver-cache"
export TRITON_CACHE_DIR="$run_dir/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$run_dir/inductor-cache"
mkdir -p "$CUDA_CACHE_PATH"
printf 'Conv2d suite artifacts: %s\n' "$run_dir"

backends=(torch_cpu torch_gpu inductor triton cuda_cpp)
nvcc -O3 --std=c++17 --ptx "-arch=compute_$gpu" \
    conv2d/cuda_cpp/conv2d_cuda.cu -o "$run_dir/conv2d_cpp.ptx"
if [[ $skip_rust != 1 ]]; then
    bash conv2d/cuda_rust/build.sh "sm_$gpu" "$run_dir/conv2d_rust.ptx" \
        2>&1 | tee "$run_dir/rust-build.log"
    backends+=(cuda_rust)
fi

{
    printf 'Run date: %s\n' "$(date -Iseconds)"
    printf 'Host: %s\n' "$(hostname)"
    printf 'CPU: %s\n' "$(lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -1)"
    printf 'GPU: %s\n' "$("${python[@]}" -c 'import torch; print(torch.cuda.get_device_name(0))')"
    printf 'GPU architecture: sm_%s\n' "$gpu"
    nvidia-smi --query-gpu=driver_version,pstate,power.draw,power.limit,temperature.gpu \
        --format=csv 2>/dev/null || true
    "${python[@]}" -c 'import torch, triton; print(f"PyTorch: {torch.__version__}"); print(f"Triton: {triton.__version__}"); print(f"cuDNN: {torch.backends.cudnn.version()}")'
    nvcc --version | tail -2
    if [[ $skip_rust != 1 ]]; then
        rustc +1.99.1 --version
        cargo-oxide --version 2>/dev/null || true
        grep -m1 -o 'rev = "[0-9a-f]*"' conv2d/cuda_rust/Cargo.toml
    else
        printf 'CUDA Rust: skipped (SKIP_RUST=1)\n'
    fi
    printf 'CPU threads: 1; runs: %s; TF32 disabled\n' "$runs"
} > "$run_dir/environment.txt"

# Record Inductor's library calls and fusion for the reference shape, outside timed runs.
"${python[@]}" -m conv2d.inductor.inspect_code --case reference --out "$run_dir"

for run in $(seq 1 "$runs"); do
    run_id="$stamp-r$run"
    nvidia-smi --query-gpu=temperature.gpu,power.draw,pstate --format=csv,noheader \
        2>/dev/null | sed "s/^/$run_id start: /" >> "$run_dir/gpu-state.txt" || true
    "${python[@]}" -m conv2d.benchmark --threads 1 --run-id "$run_id" \
        --backend "${backends[@]}" \
        --cpp-ptx "$run_dir/conv2d_cpp.ptx" --rust-ptx "$run_dir/conv2d_rust.ptx" \
        > "$run_dir/run$run.csv" 2> >(tee "$run_dir/run$run.log" >&2)
done
"${python[@]}" -m conv2d.report_cuda "$run_dir"
