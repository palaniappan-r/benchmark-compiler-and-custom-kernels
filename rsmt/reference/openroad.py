import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def run_openroad(executable, script, **environment):
    result = subprocess.run(
        [executable, "-no_init", "-exit", str(script)],
        env={**os.environ, **environment}, capture_output=True, text=True,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"OpenROAD failed ({result.returncode}): {detail}")
    return result.stdout


def flute_lengths(nets, executable):
    """Use OpenROAD's native FLUTE tree builder to get one length per net."""
    with TemporaryDirectory() as directory:
        source = Path(directory) / "pins.txt"
        with source.open("w") as stream:
            for net in nets:
                stream.write(" ".join(str(value) for pin in net for value in pin) + "\n")
        output = run_openroad(
            executable, Path(__file__).with_name("flute_lengths.tcl"),
            RSMT_ORACLE_INPUT=str(source),
        )
    lengths = [int(value) for value in re.findall(r"^Wire length = (\d+)\b", output, re.M)]
    if len(lengths) != len(nets):
        raise ValueError(f"OpenROAD returned {len(lengths)} lengths for {len(nets)} nets.")
    return lengths
