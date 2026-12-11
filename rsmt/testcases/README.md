# RSMT benchmark inputs

Each gzip file contains one metadata line followed by JSON records. Each record
holds a net name, pin coordinates, and the native OpenROAD FLUTE wirelength.

| Fixture | Checkpoint | Eligible nets |
| --- | --- | ---: |
| [CVA6](cva6/README.md) | Global routing input to detailed routing | 17,496 |
| [JPEG](jpeg/README.md) | Detailed routing pass 4 | 8,933 |
| [Synthetic](synthetic/README.md) | Generated with a fixed seed for each pin count | 24,576 |

## Run the included fixtures

Use the [RSMT setup](../README.md) and run these commands from the top of the benchmark folder.

```bash
python -m rsmt.benchmark --cpu-only --check-only
python -m rsmt.benchmark --cpu-only --check-only --design synthetic
```

Remove `--check-only` to collect CPU timings. The full run script checks and
times the same inputs with all six backends.

## Replace a fixture

1. Obtain a placed OpenDB checkpoint from your design flow. Use the same placement stage for a controlled comparison across designs.
2. Export pins with an OpenROAD executable that can read the checkpoint.

   ```bash
   python -m rsmt.testcases.prepare cva6 --platform asap7 --odb "$CVA6_ODB" \
     --openroad "$OPENROAD_BIN" --output /tmp/cva6.jsonl.gz
   ```

3. Verify the exported fixture before timing it.

   ```bash
   python -m rsmt.benchmark --design cva6 \
     --fixture /tmp/cva6.jsonl.gz --cpu-only --check-only
   ```

OpenDB supplies average instance terminal locations and first placed port pin centers. Coordinates and wirelengths are in database units (DBU). The extractor discards power, ground, and nets with missing pin locations. It deduplicates colocated pins and keeps nets with four through nine distinct locations. The metadata records all exclusions and the checkpoint hash.

The fixtures measure geometric wirelength from pins. The runner reads no routed segments. [OpenROAD Flow Scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts)
