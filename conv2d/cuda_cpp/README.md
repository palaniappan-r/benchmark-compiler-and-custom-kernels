# CUDA C++

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

A 16×16 thread block computes a 16×16 output tile for 4 output channels of one image. For each input channel, the block stages an 18×18 input tile (the output tile plus a one-pixel halo) and the 4 × 9 taps in shared memory. Each staged pixel then feeds up to 36 multiply-adds. Bias and ReLU are applied before the store. The [CUDA Rust kernel](../cuda_rust/src/main.rs) uses the same tile layout and accumulation order. The [shared launcher](../common/ptx.py) runs it on PyTorch's current stream with grid `(ceil(W/16), ceil(H/16), N × ceil(C_out/4))`.

```bash
conv_cc=$(python -c 'import torch; print("%d%d" % torch.cuda.get_device_capability(0))')
mkdir -p conv2d/build
nvcc -O3 --std=c++17 --ptx -arch="compute_$conv_cc" \
  conv2d/cuda_cpp/conv2d_cuda.cu -o conv2d/build/conv2d_cpp.ptx
python -m conv2d.benchmark --backend torch_gpu cuda_cpp
```
