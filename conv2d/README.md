# 2D convolution with bias and ReLU benchmark

Each backend computes `conv2d(x, weight, bias, padding=1).relu()` as one forward block. Inputs are contiguous FP32 NCHW tensors with OIHW weights: 3×3 filters, stride 1, padding 1, dilation 1, one group. Accumulation is FP32, and TF32 is disabled for every backend.

| Implementation | Role |
| --- | --- |
| [PyTorch CPU](torch_cpu/README.md) | CPU baseline with the [eager reference](common/reference.py) |
| [PyTorch GPU](torch_gpu/README.md) | GPU eager baseline with the same function (cuDNN) |
| [TorchInductor](inductor/README.md) | The same function compiled with `torch.compile` |
| [Triton](triton/README.md) | 16 output channels × 128 neighboring output pixels per program |
| [CUDA C++](cuda_cpp/README.md) and [CUDA Rust](cuda_rust/README.md) | 16×16 output tile × 4 output channels per block, with the input tile and halo staged in shared memory |

## Cases

[cases.py](testcases/cases.py) defines the inputs. They are generated on the CPU so every device sees the same values.

| Case | N | C in | C out | H × W | Purpose |
| --- | ---: | ---: | ---: | --- | --- |
| `reference` | 1 | 16 | 16 | 56 × 56 | Reference shape |
| `more_input_channels` | 1 | 64 | 16 | 56 × 56 | More input channels at fixed output size |
| `more_output_channels` | 1 | 16 | 64 | 56 × 56 | More output channels at fixed input size |
| `larger_image` | 1 | 16 | 16 | 112 × 112 | Larger spatial size at fixed channel counts |
| `batch8` | 8 | 16 | 16 | 56 × 56 | Larger batch at fixed image and channel sizes |
| `odd_size` | 1 | 16 | 16 | 55 × 57 | Odd spatial size that leaves partial tiles |

## Correctness Checks

Every backend must pass every check for a case before that case is timed.

1. Standard normal inputs, weights, and biases with seeds `0`, `1`, and `2`. Weights are scaled by `1 / sqrt(9 × C_in)`.
2. Zero input with a bias whose sign alternates across output channels. The output must be the bias clamped at zero.
3. Impulses in the top-left and bottom-right corners with positive, asymmetric weights. This catches flipped or shifted taps and wrong padding at the edges.
4. Compare with the same block evaluated in FP64 on the CPU and rounded to FP32, using `rtol=1e-4` and `atol=1e-5`.

Timing uses the seed-0 inputs.

## Set up Python

Follow the [shared setup](../README.md#setup), then run the commands below from the top of the benchmark folder.

```bash
python -m conv2d.benchmark --cpu-only --check-only
```

## Build and benchmark

Run the full suite from an NVIDIA-enabled terminal.

```bash
bash conv2d/run_cuda_suite.sh
```

The script builds both native kernels into `conv2d/build/cuda-suite-*/`. It records Inductor's generated code for the reference shape, then runs the full matrix three times, each in a separate process with its own run ID. It writes `results.md` in the run folder. Set `RUNS=1` for a quick pass. Set `SKIP_RUST=1` to run the other backends while the CUDA Rust toolchain is unavailable.

The run folder holds `environment.txt`, `gpu-state.txt`, `inductor_reference.py` and `.txt`, `run<N>.csv`, `run<N>.log`, and `rust-build.log`.

### Run a single case

```bash
python -m conv2d.benchmark --backend torch_gpu triton --case odd_size
python -m conv2d.inductor.inspect_code --case reference --out conv2d/build
```

Add `--check-only` to validate a case without timing. See the backend pages above for manual native builds.

## Timing

- Inputs are prepared and copied to the GPU before timing. Each backend allocates its output inside the timed call.
- GPU backends warm up with 25 calls, then record 200 calls with CUDA events on the current stream. The CSV holds the median and quartiles.
- Every backend also gets a synchronized wall-time median from `torch.utils.benchmark.Timer` (at least 0.5 s) with one CPU thread.
- `images_per_s` uses CUDA event time for GPU backends and wall time for the CPU.
- TorchInductor compiles each shape with `dynamic=False`. The compiler cache resets at the start of each case.
- cuDNN autotuning (`torch.backends.cudnn.benchmark`) stays at its default, off.

## CSV fields

`run_id, case, batch, in_channels, out_channels, height, width, backend, wall_us, event_us, event_p25_us, event_p75_us, images_per_s, wall_speedup_vs_cpu, event_speedup_vs_torch_gpu, event_speedup_vs_inductor`
