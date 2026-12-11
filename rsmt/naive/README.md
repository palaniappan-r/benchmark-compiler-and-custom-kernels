# Naive exact RSMT

Find Hanan grid intersections from the input pins. Enumerate possible Steiner points, run a rectilinear minimum spanning tree, and keep the shortest length.

```bash
python -m rsmt.naive.naive_rsmt
```

Expect lengths `3`, `3`, and `10`. The benchmark uses this solver to cross-check a sample of four-pin nets.
