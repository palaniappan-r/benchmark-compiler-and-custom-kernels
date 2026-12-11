# JPEG encoder

Use `nets.jsonl.gz` for the JPEG encoder. The fixture uses ASAP7 and the local `jpeg_u85/state-4.odb` checkpoint. It contains 8,933 nets across degrees four through nine.

```bash
python -m rsmt.benchmark --design jpeg
```

Build an alternative checkpoint with `make place DESIGN_CONFIG=./designs/asap7/jpeg/config.mk` in OpenROAD Flow Scripts' `flow` directory. Export `results/asap7/jpeg/base/3_place.odb` using the [fixture procedure](../README.md#replace-a-fixture). [JPEG design sources](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/master/flow/designs/src/jpeg)
