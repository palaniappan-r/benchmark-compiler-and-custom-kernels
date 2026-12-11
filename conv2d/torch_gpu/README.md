# PyTorch eager on GPU

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Run the [eager reference](../common/reference.py) on CUDA tensors. PyTorch dispatches the convolution to cuDNN, then runs ReLU as a separate kernel. TF32 is disabled.

```bash
python -m conv2d.benchmark --backend torch_gpu
```
