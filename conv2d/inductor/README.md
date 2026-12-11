# TorchInductor on GPU

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Compile the GPU eager function with `torch.compile(..., backend="inductor", mode="default", fullgraph=True, dynamic=False)`. Each shape is compiled and checked before it is timed.

```bash
python -m conv2d.benchmark --backend torch_gpu inductor
```

Record the convolution library calls and whether bias and ReLU share a generated kernel. Run this outside timed runs; the suite runs it automatically.

```bash
python -m conv2d.inductor.inspect_code --case reference --out conv2d/build
```

It writes the generated code to `inductor_reference.py` and a summary to `inductor_reference.txt`.
