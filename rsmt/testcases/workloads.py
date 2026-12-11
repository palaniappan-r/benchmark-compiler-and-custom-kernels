from collections import defaultdict
from dataclasses import dataclass
import gzip
import json
from pathlib import Path


@dataclass
class Net:
    name: str
    pins: list[tuple[int, int]]
    wirelength: int


def load_design(design, path=None):
    path = path or Path(__file__).resolve().parent / design / "nets.jsonl.gz"
    groups = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as source:
        metadata = json.loads(source.readline())
        if metadata["schema"] != 1 or metadata["design"] != design:
            raise ValueError(f"{path} does not contain a version 1 {design} fixture.")
        for line in source:
            name, pins, length = json.loads(line)
            pins = [tuple(pin) for pin in pins]
            degree = len(pins)
            if (
                not 4 <= degree <= 9 or len(set(pins)) != degree
                or any(len(pin) != 2 or any(type(v) is not int or not -(2**31) <= v < 2**31
                                          for v in pin) for pin in pins)
                or type(length) is not int or length < 0
            ):
                raise ValueError(f"{path} contains an invalid record for {name!r}.")
            groups[degree].append(Net(name, pins, length))
    if {str(degree): len(nets) for degree, nets in groups.items()} != metadata["nets_by_degree"]:
        raise ValueError(f"{path} net counts differ from its metadata.")
    return metadata, groups
