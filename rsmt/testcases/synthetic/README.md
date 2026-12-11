# Synthetic nets

`nets.jsonl.gz` contains 4,096 nets for each pin count from 4 through 9. It uses
the generator in [benchmark.py](../../benchmark.py), seeded with
`2026 + pin count`, and stores the exact lengths measured with OpenROAD FLUTE.
The smaller batches are prefixes of the same inputs. Each group begins with
cases that exercise coordinate ties, pin ordering, translations, and axis swaps.
