# PyTorch eager on CPU

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Run the [shared tensor algorithm](../common/torch_flute.py) on CPU tensors. Compare its wall time with the GPU backends at the same batch size.

```bash
python -m rsmt.benchmark --cpu-only --threads 1
```
