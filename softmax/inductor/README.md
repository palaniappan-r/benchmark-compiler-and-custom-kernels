# TorchInductor on GPU

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Compile the GPU eager function with `torch.compile(..., backend="inductor", mode="default", fullgraph=True, dynamic=False)`. Each shape is compiled and checked before it is timed.

```bash
python -m softmax.benchmark --backend torch_gpu inductor
```

Set `TORCH_LOGS=output_code` to inspect the generated kernel.
