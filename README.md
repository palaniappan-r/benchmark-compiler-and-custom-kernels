# ECE 226 GPU kernel benchmarks

| Workload | What it measures |
| --- | --- |
| [RSMT wirelength](rsmt/README.md) | FLUTE wirelength for CVA6, JPEG, and synthetic nets with 4–9 pins |
| [Row-wise softmax](softmax/README.md) | FP32 softmax on six matrix shapes |
| [Convolution](conv2d/README.md) | FP32 3×3 convolution with bias and ReLU on six shapes |

Each suite compares PyTorch on CPU and GPU, TorchInductor, Triton, CUDA C++, and
CUDA Rust. Softmax also includes PyTorch's built-in softmax. RSMT has a separate
[nine-pin CUDA comparison](rsmt/README.md#nine-pin-cuda-comparison).

## Setup

Use Linux x86-64 and install [uv](https://docs.astral.sh/uv/getting-started/installation/).
The Python setup is the same for all three workloads. The PyTorch wheel also
works for CPU checks on a machine without an NVIDIA GPU.

```bash
uv venv --python 3.11.15
uv pip install --python .venv/bin/python 'torch==2.10.0+cu128' --index https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

The PyTorch wheel includes Triton 3.6.0. The first setup downloads Python and
packages as needed. Standard runs use the included RSMT inputs and lookup table.

### GPU and native kernels

For the full suites, use an NVIDIA GPU, a driver that supports CUDA 13.x, and
[CUDA Toolkit 13.x](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
with `nvcc` on `PATH`. Install a C/C++ compiler and the standard Linux build
tools for Triton and TorchInductor. The reference machine used an RTX 4080
Laptop GPU (compute capability 8.9) and CUDA Toolkit 13.5.

```bash
nvidia-smi -L
nvcc --version
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

For CUDA Rust, install [rustup](https://rustup.rs/) and the Clang/LLVM tools
listed in the [cuda-oxide setup guide](https://nvidia.github.io/cuda-rust/cuda-oxide/getting-started/installation.html).
Install the versions used by the benchmarks.

```bash
rustup toolchain install 1.99.1
rustup component add rust-src rustc-dev llvm-tools --toolchain 1.99.1
cargo +1.99.1 install --locked --git https://github.com/NVIDIA/cuda-rust.git \
  --tag cuda-oxide/v0.4.0 cargo-oxide
cargo +1.99.1 oxide --version
(cd rsmt/cuda_rust && cargo +1.99.1 oxide doctor)
```

The Cargo lockfiles pin the dependencies. The first Rust build may download
them. If the tools are installed in a custom location, put `cargo-oxide` on
`PATH` and set `CUDA_TOOLKIT_PATH` to the CUDA Toolkit directory.

## Run the benchmarks

For CPU checks without timing, run these three commands.

```bash
python -m rsmt.benchmark --cpu-only --check-only --design cva6 jpeg synthetic
python -m softmax.benchmark --cpu-only --check-only
python -m conv2d.benchmark --cpu-only --check-only
```

For full checks and timings on the GPU host, run the suites one at a time.

```bash
bash rsmt/run_cuda_suite.sh
bash softmax/run_cuda_suite.sh
bash conv2d/run_cuda_suite.sh
```

Each script prints its output folder under the workload's `build/` directory.
Start with its `results.md` for a summary or open the CSVs for per-case timings.

For comparable timings, use AC power, keep the power profile fixed, and avoid
other GPU workloads during a run. The suites use one CPU thread. GPU timing
uses 25 warmup calls and 200 timed calls per case. Use synchronized wall time
for CPU-to-GPU comparisons and CUDA event time for GPU-to-GPU comparisons.