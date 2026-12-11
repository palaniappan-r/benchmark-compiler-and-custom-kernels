#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
python=("${BENCHMARK_PYTHON:-$root/.venv/bin/python}")
if ! command -v "${python[0]}" >/dev/null; then
    printf 'Set up the Python environment in README.md before running the suite.\n' >&2
    exit 2
fi
powv=${FLUTE_POWV:-$root/rsmt/testcases/flute/POWV9.dat}

gpu=$("${python[@]}" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable to this process. Run from a terminal with NVIDIA device access.")
major, minor = torch.cuda.get_device_capability(0)
print(f"{major}{minor}")
PY
)
if [[ ! -r $powv ]]; then
    printf 'Set FLUTE_POWV to a readable POWV9.dat file.\n' >&2
    exit 2
fi
if ! "${python[@]}" -c 'import numpy, setuptools, triton; from cuda.bindings import driver'; then
    printf 'Install the benchmark dependencies with uv pip install --python .venv/bin/python -r requirements.txt.\n' >&2
    exit 2
fi
if ! command -v nvcc >/dev/null || ! command -v cargo-oxide >/dev/null; then
    printf 'Put nvcc and cargo-oxide on PATH before running the suite.\n' >&2
    exit 2
fi
cargo +1.99.1 --version

mkdir -p rsmt/build
run_dir=$(mktemp -d "$root"/rsmt/build/cuda-suite.XXXXXX)
printf 'CUDA suite artifacts: %s\n' "$run_dir"
export CUDA_CACHE_PATH="$run_dir/driver-cache"
export TRITON_CACHE_DIR="$run_dir/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$run_dir/inductor-cache"
mkdir -p "$CUDA_CACHE_PATH"
nvcc -O3 --std=c++17 --ptx "-arch=compute_$gpu" \
    rsmt/cuda_cpp/rsmt_cuda.cu -o "$run_dir/rsmt_cpp.ptx"
bash rsmt/cuda_rust/build.sh "sm_$gpu" "$run_dir/rsmt_rust.ptx" 2>&1 | tee "$run_dir/rust-build.log"

{
    printf 'Suite: %s\n' "${run_dir##*/}"
    printf 'Start: %s\n' "$(date -Iseconds)"
    printf 'Host: %s\n' "$(hostname)"
    printf 'OS: %s\n' "$(uname -srmo)"
    lscpu | awk -F: '/^Model name:/ {sub(/^ +/, "", $2); print "CPU: " $2}'
    printf 'GPU: %s\n' "$("${python[@]}" -c 'import torch; print(torch.cuda.get_device_name(0))')"
    printf 'GPU architecture: sm_%s\n' "$gpu"
    if driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null); then
        printf 'NVIDIA driver: %s\n' "$(printf '%s\n' "$driver" | sort -u | paste -sd ',')"
    fi
    if [[ -r /sys/firmware/acpi/platform_profile ]]; then
        printf 'Platform profile: %s\n' "$(cat /sys/firmware/acpi/platform_profile)"
    fi
    for online in /sys/class/power_supply/*/online; do
        [[ -r $online ]] || continue
        printf 'Power supply %s online: %s\n' "$(basename "$(dirname "$online")")" "$(cat "$online")"
    done
    "${python[@]}" --version
    "${python[@]}" -c 'from importlib.metadata import version; [print(f"{name}: {version(name)}") for name in ("torch", "triton", "cuda-bindings", "numpy", "setuptools")]'
    nvcc --version | tail -2
    rustc +1.99.1 --version
    cargo +1.99.1 oxide --version
    sed -n '/^cuda-device = /p' rsmt/cuda_rust/Cargo.toml
    sha256sum "$powv" "$run_dir"/rsmt_{cpp,rust}.ptx
} > "$run_dir/environment.txt"

args=(--powv "$powv" --threads 1 --cpp-ptx "$run_dir/rsmt_cpp.ptx" --rust-ptx "$run_dir/rsmt_rust.ptx")
run_benchmark() {
    local output=$1
    shift
    printf '%q ' "${python[@]}" -m rsmt.benchmark "${args[@]}" "$@" > "$output.log"
    printf '\n' >> "$output.log"
    if ! "${python[@]}" -m rsmt.benchmark "${args[@]}" "$@" > "$output.csv" 2>> "$output.log"; then
        cat "$output.log" >&2
        return 1
    fi
}

for pass in 1 2 3; do
    pass_dir="$run_dir/run-$pass"
    mkdir "$pass_dir"
    printf 'RSMT benchmark pass %s of 3\n' "$pass"
    date -Iseconds > "$pass_dir/environment.txt"
    nvidia-smi --query-gpu=name,temperature.gpu,power.draw --format=csv >> "$pass_dir/environment.txt"
    run_benchmark "$pass_dir/real" --batches 64 4096 full
    run_benchmark "$pass_dir/synthetic" --design synthetic --batches 64 4096
    date -Iseconds >> "$pass_dir/environment.txt"
    nvidia-smi --query-gpu=name,temperature.gpu,power.draw --format=csv >> "$pass_dir/environment.txt"
done
"${python[@]}" -m rsmt.report_cuda "$run_dir"
