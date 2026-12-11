#!/usr/bin/env bash
# Build the CUDA Rust kernel to PTX with cargo-oxide 0.4.0.
# Usage: bash softmax/cuda_rust/build.sh sm_XX [output.ptx]
set -euo pipefail

crate=softmax_rust
backend=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build=$(dirname "$backend")/build
arch=${1:?Usage: bash softmax/cuda_rust/build.sh sm_XX [output.ptx]}
output=$(realpath -m -- "${2:-$build/$crate.ptx}")
if [[ ! $arch =~ ^sm_[0-9]+[af]?$ ]]; then
    printf 'Expected a CUDA architecture such as sm_89.\n' >&2
    exit 2
fi

# Build a copy of the maintained crate under build/ so generated files stay out of Git.
work="$build/rust-$arch"
mkdir -p "$work/src" "$work/.cargo"
cp "$backend/Cargo.toml" "$backend/rust-toolchain.toml" "$work/"
cp "$backend/.cargo/config.toml" "$work/.cargo/config.toml"
cp "$backend/src/main.rs" "$work/src/main.rs"
if [[ -f $backend/Cargo.lock ]]; then
    cp "$backend/Cargo.lock" "$work/Cargo.lock"
fi
cd "$work"
export CARGO_TARGET_DIR="$work/target"
cargo +1.99.1 oxide doctor
# cargo-oxide 0.4.0 takes Cargo flags after --.
cargo +1.99.1 oxide build --arch "$arch" -- --release --locked

# cargo-oxide writes <crate>.ptx in the crate directory, not in the Cargo target directory.
ptx="$work/$crate.ptx"
if [[ ! -s $ptx ]]; then
    ptx=$(find "$work" -type f -name "$crate.ptx" -newer "$work/src/main.rs" -print -quit)
fi
if [[ -z $ptx || ! -s $ptx ]]; then
    printf 'cargo-oxide did not write %s.ptx under %s.\n' "$crate" "$work" >&2
    exit 1
fi
mkdir -p "$(dirname "$output")"
cp "$ptx" "$output"
printf 'cuda-rust revision: %s\n' "$(grep -m1 -o 'rev = "[0-9a-f]*"' Cargo.toml)"
if [[ -f Cargo.lock && ! -f $backend/Cargo.lock ]]; then
    printf 'Commit %s/Cargo.lock to pin transitive dependencies.\n' "$work" >&2
fi
printf 'Wrote %s\n' "$output"
