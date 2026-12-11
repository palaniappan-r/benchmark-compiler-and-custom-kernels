# Row-wise softmax benchmark

Each backend takes a contiguous FP32 matrix and returns FP32 probabilities along the last dimension. The eager reference subtracts the row maximum, exponentiates, and divides by the row sum.

| Implementation | Role |
| --- | --- |
| [PyTorch CPU](torch_cpu/README.md) | CPU baseline with the [decomposed reference](common/reference.py) |
| [PyTorch GPU](torch_gpu/README.md) | GPU eager baseline with the same function |
| [TorchInductor](inductor/README.md) | The same function compiled with `torch.compile` |
| [Triton](triton/README.md) | One program per row; the tile covers the whole row |
| [CUDA C++](cuda_cpp/README.md) and [CUDA Rust](cuda_rust/README.md) | One 256-thread block per row with a shared-memory tree reduction |
| `torch_native_softmax` | Supplementary: `torch.nn.functional.softmax(x, dim=-1)` on CUDA |

## Cases

All inputs are FP32 and generated on the CPU so every device sees the same values. [cases.py](testcases/cases.py) defines them.

| Case | Rows × columns | Purpose |
| --- | --- | --- |
| `small_batch` | 32 × 1,024 | Small batch at the reference width |
| `narrow` | 1,024 × 128 | Narrow rows at a fixed batch size |
| `reference` | 1,024 × 1,024 | Row-count and width comparisons |
| `wide` | 1,024 × 4,096 | Wide rows at the same batch size |
| `large_batch` | 4,096 × 1,024 | Large batch at the reference width |
| `partial_tile` | 1,024 × 1,000 | Partial tile; 1,000 is not a multiple of the 256-thread stride or a power of two |

## Correctness Checks

Every backend must pass every check for a case before that case is timed.

1. Standard normal inputs with seeds `0`, `1`, and `2`.
2. The seed-0 input shifted by +1000 and −1000, with every other row set to a constant, and scaled by 30.
3. Compare with the same decomposition evaluated in FP64 on the CPU and rounded to FP32, using `rtol=1e-5` and `atol=1e-6`.
4. Check that every row sums to one within `1e-5`.

Timing uses the seed-0 standard normal input.

## Set up Python

Follow the [shared setup](../README.md#setup), then run the commands below from the top of the benchmark folder.

```bash
python -m softmax.benchmark --cpu-only --check-only
```

## Build and benchmark

Run the full suite from an NVIDIA-enabled terminal.

```bash
bash softmax/run_cuda_suite.sh
```

The script builds both native kernels into `softmax/build/cuda-suite-*/`. It then runs the full matrix three times, each in a separate process with its own run ID, and writes `results.md` in the run folder. Set `RUNS=1` for a quick pass. Set `SKIP_RUST=1` to run the other backends while the CUDA Rust toolchain is unavailable.

The run folder holds `environment.txt`, `gpu-state.txt` (temperature and power before each run), `run<N>.csv`, `run<N>.log`, and `rust-build.log`.

### Run a single case

```bash
python -m softmax.benchmark --backend torch_gpu triton --case partial_tile
```

`--backend` accepts `torch_cpu`, `torch_gpu`, `inductor`, `triton`, `cuda_cpp`, `cuda_rust`, and `torch_native_softmax`.

Add `--check-only` to validate a case without timing. See the backend pages above for manual native builds.

## Timing

- Inputs are prepared and copied to the GPU before timing. Each backend allocates its output inside the timed call.
- GPU backends warm up with 25 calls, then record 200 calls with CUDA events on the current stream. The CSV holds the median and quartiles.
- Every backend also gets a synchronized wall-time median from `torch.utils.benchmark.Timer` (at least 0.5 s) with one CPU thread. Use wall time for CPU-to-GPU comparisons and CUDA event time for GPU-to-GPU comparisons.
- `rows_per_s` uses CUDA event time for GPU backends and wall time for the CPU.
- TorchInductor compiles each shape with `dynamic=False`. The compiler cache resets at the start of each case, and the checks warm the exact shape before timing.

## CSV fields

`run_id, case, rows, cols, backend, wall_us, event_us, event_p25_us, event_p75_us, rows_per_s, wall_speedup_vs_cpu, event_speedup_vs_torch_gpu, event_speedup_vs_inductor`
