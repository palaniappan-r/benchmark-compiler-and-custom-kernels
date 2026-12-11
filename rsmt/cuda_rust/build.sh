#!/usr/bin/env bash
set -euo pipefail

backend=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build=$(dirname "$backend")/build
arch=${1:?Usage: bash rsmt/cuda_rust/build.sh sm_XX [output.ptx] [--cooperative]}
output=$(realpath -m -- "${2:-$build/rsmt_rust.ptx}")
if [[ $# -gt 3 || ($# -eq 3 && $3 != --cooperative) ]]; then
    printf 'Usage: bash rsmt/cuda_rust/build.sh sm_XX [output.ptx] [--cooperative]\n' >&2
    exit 2
fi
if [[ ! $arch =~ ^sm_[0-9]+[af]?$ ]]; then
    printf 'Expected a CUDA architecture such as sm_89.\n' >&2
    exit 2
fi
mkdir -p "$build/$arch"
project=$(mktemp -d "$build/$arch/rsmt-rust.XXXXXX")
cp -R "$backend"/{Cargo.toml,Cargo.lock,rust-toolchain.toml,.cargo,src} "$project/"
if [[ $# -eq 3 && $3 == --cooperative ]]; then
    mv "$project/src/cooperative.rs" "$project/src/main.rs"
fi
cd "$project"

# cargo-oxide 0.4.0 forwards Cargo flags after -- and emits PTX in the crate root.
export CARGO_TARGET_DIR="$project/target"
cargo +1.99.1 oxide doctor
cargo +1.99.1 oxide build --arch "$arch" -- --release --locked
ptx="$project/rsmt_rust.ptx"
if [[ ! -s $ptx ]]; then
    printf 'CUDA Rust build produced no PTX at %s\n' "$ptx" >&2
    exit 1
fi
mkdir -p "$(dirname "$output")"
cp "$ptx" "$output"
