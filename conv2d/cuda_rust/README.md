# CUDA Rust

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

A 16×16 thread block computes a 16×16 output tile for 4 output channels of one image. The tile layout, shared-memory staging, accumulation order, and FP32 arithmetic match the [CUDA C++ kernel](../cuda_cpp/conv2d_cuda.cu). cuda-oxide contracts multiply-adds into FMA by default, like nvcc's default `--fmad=true`.

The crate in this folder is maintained with its manifest. [Cargo.toml](Cargo.toml) pins `cuda-device`, `cuda-host`, and `cuda-core` to `8b91bb754a0668501a85d9b39823493d2b330d13`. [Cargo.lock](Cargo.lock) pins the transitive dependencies. It was resolved without a GPU build, so commit any changes cargo makes to it on the first successful build.

```bash
conv_cc=$(python -c 'import torch; print("%d%d" % torch.cuda.get_device_capability(0))')
bash conv2d/cuda_rust/build.sh "sm_$conv_cc"
python -m conv2d.benchmark --backend torch_gpu cuda_rust
```

[build.sh](build.sh) copies the crate into `conv2d/build/rust-sm_XX/` and runs `cargo +1.99.1 oxide build --arch sm_XX -- --release --locked`. It writes `conv2d_rust.ptx` in the crate directory, which the script copies to the requested output path.
