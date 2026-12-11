from array import array
from dataclasses import dataclass
from math import factorial
from pathlib import Path


@dataclass
class FluteTable:
    degree: int
    offsets: array
    counts: array
    coefficients: array

    @property
    def width(self):
        return 2 * self.degree - 2

    @property
    def groups(self):
        return len(self.counts)

    @property
    def max_candidates(self):
        return max(self.counts)

    def to_tensors(self, device):
        import torch

        def convert(data):
            return torch.frombuffer(data, dtype=torch.int32).clone().to(device)

        return (
            convert(self.offsets),
            convert(self.counts),
            convert(self.coefficients).view(-1, self.width),
        )


def _value(byte):
    if 48 <= byte <= 57:
        return byte - 48
    if byte >= 65:
        return byte - 65 + 10
    return 0


def _decode_candidate(line, earlier, width):
    if not line:
        raise ValueError("Unexpected end of candidate data.")
    parent = _value(line[0])
    if parent >= len(earlier):
        raise ValueError("A FLUTE candidate refers to a missing parent.")
    row = earlier[parent].copy()

    # A zero-code byte separates the additions from the subtractions.
    # Pad end-of-line so records without subtractions have a terminator.
    segments = iter([*map(_value, line[1:]), 0, 0])
    signs = (1,) if len(earlier) == 1 else (1, -1)
    for sign in signs:
        for segment in segments:
            if segment == 0:
                break
            if segment >= width:
                raise ValueError("A FLUTE segment index is out of range.")
            row[segment] += sign
    return row


def load_flute_tables(path, last_degree=9):
    """Decode the FLUTE 3.1 POWV9.dat wirelength table."""
    if not 4 <= last_degree <= 9:
        raise ValueError("last_degree must be in [4, 9].")
    tables = {}
    with Path(path).open("rb") as source:
        for degree in range(4, last_degree + 1):
            header = source.readline()
            while header and not header.strip():
                header = source.readline()
            if header.strip() != f"d={degree}".encode():
                raise ValueError(f"Missing FLUTE table header for degree {degree}.")

            table = FluteTable(degree, array("i"), array("i"), array("i"))
            width = table.width
            for group in range(factorial(degree) // 4):
                line = source.readline()
                if not line:
                    raise ValueError("Unexpected end of FLUTE group data.")
                count = _value(line[0])
                if count == 0:
                    alias = int(line[1:])
                    if not 0 <= alias < group:
                        raise ValueError("A FLUTE group refers to a missing group.")
                    table.offsets.append(table.offsets[alias])
                    table.counts.append(table.counts[alias])
                    continue

                table.offsets.append(len(table.coefficients) // width)
                table.counts.append(count)
                earlier = [[0] * width]
                for _ in range(count):
                    row = _decode_candidate(source.readline(), earlier, width)
                    earlier.append(row)
                    table.coefficients.extend(row)
            tables[degree] = table
    return tables
