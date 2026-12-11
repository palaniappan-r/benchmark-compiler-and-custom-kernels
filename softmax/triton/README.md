# Triton

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Use one program per row. The tile width is the row width rounded up to a power of two. Masked columns load as negative infinity and are skipped on store. The kernel computes the row maximum and sum in FP32 and uses 4, 8, or 16 warps for tiles up to 1,024, 2,048, and 4,096 columns.

```bash
python -m softmax.benchmark --backend torch_gpu triton
```

To check the kernel logic without a GPU, run it on CPU tensors with `TRITON_INTERPRET=1`. The interpreter uses NumPy's `exp`, not the GPU's, so it does not reproduce GPU rounding exactly.
