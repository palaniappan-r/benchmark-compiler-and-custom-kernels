# CUDA C++

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Use one CUDA thread per net. Compile the kernel to PTX and load it through the [shared launcher](../common/ptx.py).

1. Read the selected GPU's compute capability.

   ```bash
   rsmt_cc=$(python -c 'import torch; print("%d%d" % torch.cuda.get_device_capability(0))')
   ```

2. Compile the kernel from the top of the benchmark folder.

   ```bash
   mkdir -p rsmt/build
   nvcc -O3 --std=c++17 --ptx -arch="compute_$rsmt_cc" \
     rsmt/cuda_cpp/rsmt_cuda.cu -o rsmt/build/rsmt_cpp.ptx
   ```

3. Check and measure CUDA C++ on both designs.

   ```bash
   python -m rsmt.benchmark --backend torch_gpu cuda_cpp
   ```
