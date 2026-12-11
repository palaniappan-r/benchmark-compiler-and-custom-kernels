# CVA6

Use `nets.jsonl.gz` for the CVA6 core. The fixture uses ASAP7 and the local `cva6_u75/5_1_grt.odb` checkpoint. It contains 17,496 nets across degrees four through nine.

```bash
python -m rsmt.benchmark --design cva6
```

Build an alternative checkpoint with `make place DESIGN_CONFIG=./designs/asap7/cva6/config.mk` in OpenROAD Flow Scripts' `flow` directory. Export `results/asap7/cva6/base/3_place.odb` using the [fixture procedure](../README.md#replace-a-fixture). [CVA6 sources](https://github.com/openhwgroup/cva6)
