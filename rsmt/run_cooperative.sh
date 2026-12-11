#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
python="${BENCHMARK_PYTHON:-$root/.venv/bin/python}"
if ! command -v "$python" >/dev/null; then
    printf 'Set up the Python environment in README.md before running the suite.\n' >&2
    exit 2
fi
for tool in nvcc cargo cargo-oxide; do
    command -v "$tool" >/dev/null || { printf 'Missing %s on PATH.\n' "$tool" >&2; exit 2; }
done

gpu=$("$python" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable to this process.")
major, minor = torch.cuda.get_device_capability(0)
print(f"{major}{minor}")
PY
)

mkdir -p rsmt/build
run_dir=$(mktemp -d "$root/rsmt/build/cooperative.XXXXXX")
printf 'Cooperative RSMT artifacts: %s\n' "$run_dir"
export CUDA_CACHE_PATH="$run_dir/driver-cache"
export TRITON_CACHE_DIR="$run_dir/triton-cache"
mkdir -p "$CUDA_CACHE_PATH"
nvcc -O3 --std=c++17 --ptx "-arch=compute_$gpu" \
    rsmt/cuda_cpp/rsmt_cuda.cu -o "$run_dir/cpp_original.ptx"
nvcc -O3 --std=c++17 --ptx "-arch=compute_$gpu" \
    rsmt/cuda_cpp/rsmt_cooperative.cu -o "$run_dir/cpp_cooperative.ptx"
bash rsmt/cuda_rust/build.sh "sm_$gpu" "$run_dir/rust_original.ptx" \
    2>&1 | tee "$run_dir/rust-build.log"
bash rsmt/cuda_rust/build.sh "sm_$gpu" "$run_dir/rust_cooperative.ptx" --cooperative \
    2>&1 | tee -a "$run_dir/rust-build.log"
{
    date -Iseconds
    nvidia-smi --query-gpu=name,driver_version,pstate --format=csv
    printf 'GPU architecture: sm_%s\n' "$gpu"
    if [[ -r /sys/firmware/acpi/platform_profile ]]; then
        printf 'Power profile: %s\n' "$(cat /sys/firmware/acpi/platform_profile)"
    fi
    "$python" -c 'import sys, torch, triton; print(sys.version); print(torch.__version__, triton.__version__)'
    nvcc --version
    rustc +1.99.1 --version
    cargo +1.99.1 oxide --version
    sha256sum "$run_dir"/*.ptx
} > "$run_dir/environment.txt"
"$python" -m rsmt.cooperative --ptx-dir "$run_dir" "$@" \
    > "$run_dir/timings.csv" 2> >(tee "$run_dir/run.log" >&2)
