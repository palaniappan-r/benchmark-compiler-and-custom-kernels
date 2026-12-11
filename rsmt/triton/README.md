# Triton

Follow the [shared setup](../../README.md#setup) and run these commands from the top of the benchmark folder.

Use one Triton program per net. Parallelize pin ranking and candidate scoring inside each program.

```bash
python -m rsmt.benchmark --backend torch_gpu triton
```
