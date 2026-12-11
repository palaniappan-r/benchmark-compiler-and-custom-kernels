# PyTorch eager on GPU

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Run the [shared tensor algorithm](../common/torch_flute.py) on CUDA tensors. Use this backend as the GPU eager baseline.

```bash
python -m rsmt.benchmark --backend torch_cpu torch_gpu
```
