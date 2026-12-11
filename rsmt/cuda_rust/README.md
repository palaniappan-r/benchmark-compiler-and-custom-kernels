# CUDA Rust

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Use one CUDA thread per net. Match the CUDA C++ kernel's integer arithmetic and launch geometry.

1. Read the selected GPU's compute capability.

   ```bash
   rsmt_cc=$(python -c 'import torch; print("%d%d" % torch.cuda.get_device_capability(0))')
   ```

2. Build PTX with `cargo-oxide` 0.4.0, Rust 1.99.1, and CUDA Toolkit 13.x.

   ```bash
   bash rsmt/cuda_rust/build.sh "sm_$rsmt_cc"
   ```

   The script stages the maintained Cargo project under `rsmt/build`, runs `cargo oxide doctor`, and builds with `cargo +1.99.1 oxide build --arch "sm_$rsmt_cc" -- --release --locked`. Cargo uses [the lockfile](Cargo.lock) and pins `cuda-device`, `cuda-host`, and `cuda-core` to `8b91bb754a0668501a85d9b39823493d2b330d13`. The script copies the PTX from the staged crate root to `rsmt/build/rsmt_rust.ptx`. Pass an optional second argument to write to a different path.

3. Check and measure CUDA Rust on both designs.

   ```bash
   python -m rsmt.benchmark --backend torch_gpu cuda_rust
   ```

[NVIDIA cuda-oxide setup](https://nvidia.github.io/cuda-rust/cuda-oxide/getting-started/installation.html)

For the one-warp-per-net comparison, use the [nine-pin run script](../README.md#nine-pin-cuda-comparison).
