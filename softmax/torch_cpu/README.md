# PyTorch eager on CPU

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Run the [decomposed reference](../common/reference.py) on CPU tensors with one thread.

```bash
python -m softmax.benchmark --cpu-only --threads 1
```
