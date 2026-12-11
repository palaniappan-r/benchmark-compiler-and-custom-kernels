# Triton

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Each program computes 16 output channels for 128 neighboring output pixels of one image. For each input channel and tap, it loads one masked input vector (zero padding comes from the mask) and reuses it across the 16 channels. Accumulation uses FP32 multiply-adds, not `tl.dot`, so TF32 is never involved. Bias and ReLU are applied before the store.

```bash
python -m conv2d.benchmark --backend torch_gpu triton
```

To check the kernel logic without a GPU, run it on CPU tensors with `TRITON_INTERPRET=1`. With NumPy 2.4 the interpreter cannot use a kernel argument as a loop bound, so use NumPy 2.2 for that check only.
