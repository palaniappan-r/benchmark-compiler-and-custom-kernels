# PyTorch eager on GPU

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Run the [decomposed reference](../common/reference.py) on CUDA tensors. This is the GPU eager baseline. The same file provides the supplementary `torch_native_softmax` backend, which calls `torch.nn.functional.softmax(x, dim=-1)`.

```bash
python -m softmax.benchmark --backend torch_gpu torch_native_softmax
```
