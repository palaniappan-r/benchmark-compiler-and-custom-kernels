# TorchInductor on GPU

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Compile the GPU eager function with `torch.compile`. Compile and check each input shape before timing it.

```bash
python -m rsmt.benchmark --backend torch_gpu inductor
```

Set `TORCH_LOGS=output_code` to inspect the generated kernels.
