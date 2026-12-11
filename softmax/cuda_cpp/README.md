# CUDA C++

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Use one 256-thread block per row. Each thread strides across the columns. The block combines the maximum and the sum with the same shared-memory tree reduction as the [CUDA Rust kernel](../cuda_rust/src/main.rs). The kernel uses `expf` and IEEE division with nvcc's default math settings (no `--use_fast_math`). The [shared launcher](../common/ptx.py) runs it on PyTorch's current stream.

```bash
softmax_cc=$(python -c 'import torch; print("%d%d" % torch.cuda.get_device_capability(0))')
mkdir -p softmax/build
nvcc -O3 --std=c++17 --ptx -arch="compute_$softmax_cc" \
  softmax/cuda_cpp/softmax_cuda.cu -o softmax/build/softmax_cpp.ptx
python -m softmax.benchmark --backend torch_gpu cuda_cpp
```
