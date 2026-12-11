import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from rsmt.reference.openroad import flute_lengths, run_openroad


ROOT = Path(__file__).resolve().parent
TOPS = {"cva6": "cva6", "jpeg": "jpeg_encoder"}


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_export(path):
    with path.open(encoding="utf-8") as stream:
        top, units = stream.readline().rstrip("\n").split("\t")
        counts = iter(stream.readline().strip().split("\t"))
        excluded = {name: int(value) for name, value in zip(counts, counts, strict=True)}
        nets = []
        for line in stream:
            name, *coordinates = line.rstrip("\n").split("\t")
            values = iter(map(int, coordinates))
            nets.append((name, list(zip(values, values, strict=True))))
    return top, int(units), excluded, nets


def prepare(args):
    script = ROOT / "export_pins.tcl"
    with TemporaryDirectory() as directory:
        export = Path(directory) / "pins.tsv"
        run_openroad(args.openroad, script, RSMT_ODB=str(args.odb.resolve()),
                     RSMT_PIN_EXPORT=str(export))
        top, units, excluded, nets = read_export(export)
    if top != TOPS[args.design]:
        raise ValueError(f"Expected top {TOPS[args.design]!r}, got {top!r}.")
    if not nets:
        raise ValueError("The checkpoint has no eligible placed nets.")
    lengths = flute_lengths([pins for _, pins in nets], args.openroad)
    version = subprocess.check_output([args.openroad, "-version"], text=True).strip()
    metadata = {
        "schema": 1,
        "design": args.design,
        "top": top,
        "platform": args.platform,
        "checkpoint": args.checkpoint or args.odb.name,
        "odb_sha256": sha256_file(args.odb),
        "openroad_version": version,
        "openroad_sha256": sha256_file(args.openroad),
        "dbu_per_micron": units,
        "excluded_nets": excluded,
        "nets_by_degree": dict(sorted(Counter(len(pins) for _, pins in nets).items())),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory) / "nets.jsonl.gz"
        with temporary.open("wb") as output, gzip.GzipFile(
            fileobj=output, mode="wb", filename="", mtime=0,
        ) as stream:
            stream.write((json.dumps(metadata, sort_keys=True) + "\n").encode())
            for (name, pins), length in zip(nets, lengths, strict=True):
                row = json.dumps([name, pins, length], separators=(",", ":")) + "\n"
                stream.write(row.encode())
        temporary.replace(args.output)
    print(json.dumps(metadata, indent=2))
    print(f"Wrote {len(nets)} nets to {args.output}")


def main():
    import shutil

    parser = argparse.ArgumentParser(description="Export placed pins and native FLUTE lengths.")
    parser.add_argument("design", choices=TOPS)
    parser.add_argument("--odb", required=True, type=Path)
    parser.add_argument("--openroad", default="openroad")
    parser.add_argument("--platform", required=True)
    parser.add_argument("--checkpoint", help="Label that identifies the source checkpoint.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    executable = shutil.which(args.openroad)
    if not executable:
        parser.error(f"OpenROAD executable not found: {args.openroad}")
    args.openroad = Path(executable).resolve()
    args.output = args.output or ROOT / args.design / "nets.jsonl.gz"
    try:
        prepare(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
