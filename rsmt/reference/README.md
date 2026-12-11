# OpenROAD FLUTE reference

`flute_lengths.tcl` invokes OpenROAD's native FLUTE tree builder. The fixture generator stores its integer wirelengths for every eligible net.

Use the [fixture preparation command](../testcases/README.md) to recompute those lengths. Use `--design synthetic --openroad "$OPENROAD_BIN"` to call the reference on generated nets.
