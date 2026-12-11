from itertools import combinations, product


def manhattan_mst(points):
    """Return the weight of a Manhattan minimum spanning tree."""
    parents = list(range(len(points)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    edges = sorted(
        (abs(x1 - x2) + abs(y1 - y2), i, j)
        for (i, (x1, y1)), (j, (x2, y2)) in combinations(enumerate(points), 2)
    )
    weight = 0
    remaining = len(points) - 1
    for distance, i, j in edges:
        a, b = root(i), root(j)
        if a != b:
            parents[b] = a
            weight += distance
            remaining -= 1
            if remaining == 0:
                break
    return weight


def naive_rsmt(pins):
    """Compute the exact length for up to four distinct pins."""
    pins = sorted(set(tuple(pin) for pin in pins))
    if len(pins) > 4:
        raise ValueError("Use the teaching solver on up to four distinct pins.")
    if len(pins) < 2:
        return 0

    xs, ys = zip(*pins)
    grid_nodes = set(product(set(xs), set(ys)))
    junctions = sorted(grid_nodes.difference(pins))
    best = manhattan_mst(pins)
    for size in range(1, len(junctions) + 1):
        for selected in combinations(junctions, size):
            best = min(best, manhattan_mst([*pins, *selected]))
    return best


if __name__ == "__main__":
    for pins, expected in (
        ([(0, 1), (1, 0), (2, 1)], 3),
        ([(0, 0), (0, 1), (1, 0), (1, 1)], 3),
        ([(0, 0), (0, 4), (4, 1), (4, 3)], 10),
    ):
        result = naive_rsmt(pins)
        assert result == expected, (pins, result)
        print(f"{pins} -> {result}")
