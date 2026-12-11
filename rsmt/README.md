# RSMT wirelength

Each backend computes one rectilinear Steiner minimum tree wirelength per net.
A batch holds nets with the same pin count, from 4 through 9. Inputs are
contiguous `int32` tensors shaped `[batch, pins, 2]`. Outputs are `int64` and
must match the saved OpenROAD FLUTE lengths exactly.

Set up [Python and CUDA](../README.md#setup) first. Run the commands below from
the top of the benchmark folder.

## Check and time

```bash
python -m rsmt.benchmark --cpu-only --check-only --design cva6 jpeg synthetic
bash rsmt/run_cuda_suite.sh
```

The CUDA script builds C++ and Rust for the selected GPU, then checks and times
38 cases in each of three passes. It uses batches of 64, up to 4,096, and all
nets of each pin count for CVA6 and JPEG. Synthetic batches contain 64 or
4,096 nets for each pin count. The synthetic generator uses seed
`2026 + pin count`. Its inputs and expected lengths are saved in this folder
along with the [FLUTE lookup table](testcases/flute/README.md).

The script prints a folder under `rsmt/build/cuda-suite.*`. Look there for
`timings.csv` (all passes), `summary.csv` (the median and range across passes),
`results.md`, and `environment.txt`. The individual CSVs and check logs sit in
`run-1/`, `run-2/`, and `run-3/`.

To check a few nine-pin batches with the eager GPU and Triton backends, run:

```bash
python -m rsmt.benchmark --design cva6 jpeg --degrees 9 --batches 64 full \
  --backend torch_gpu triton --check-only
```

Remove `--check-only` to print timings as CSV. You can choose
`torch_cpu`, `torch_gpu`, `inductor`, `triton`, `cuda_cpp`, or `cuda_rust` with
`--backend`. The [CUDA C++](cuda_cpp/README.md) and [CUDA Rust](cuda_rust/README.md)
pages show how to build those two backends for individual runs.

## Nine-pin CUDA comparison

```bash
bash rsmt/run_cooperative.sh
```

This builds both launch layouts in C++ and Rust and compares them with Triton.
One layout uses one thread per net, and the other uses one warp per net. The
eight batches are CVA6 (64, 532, and 2,970 nets), JPEG (64 and 532), and synthetic
(64, 532, and 4,096). The script checks all five backends before timing each
batch and records three passes in `rsmt/build/cooperative.*/timings.csv`.
Use the median of the three `event_us` values for a design, batch size, and
backend. Pass `--check-only` to build and validate without timing.

## Change the inputs

The included [fixtures](testcases/README.md) work with the standard commands.
If you have OpenROAD installed, pass `--openroad /path/to/openroad` to a
synthetic run to generate new batches and reference lengths. Use `--fixture`
with one real design to load a different fixture, or `--powv` to override
the included FLUTE table.
