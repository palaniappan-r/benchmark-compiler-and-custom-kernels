import torch
import triton
import triton.language as tl


@triton.jit
def _at(values, lanes, index):
    return tl.sum(tl.where(lanes == index, values, 0), axis=0)


@triton.jit
def _select(values, lanes, indices):
    matches = lanes[None, :] == indices[:, None]
    return tl.sum(tl.where(matches, values[None, :], 0), axis=1)


@triton.jit
def _rsmt(pins, offsets, counts, coefficients, out,
          D: tl.constexpr, GROUPS: tl.constexpr,
          PINS: tl.constexpr, SLOTS: tl.constexpr, CANDIDATES: tl.constexpr):
    net = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, PINS)
    j = lane[None, :]
    earlier = j < lane[:, None]
    x = tl.load(pins + (net * D + lane) * 2, lane < D, other=0).to(tl.int64)
    y = tl.load(pins + (net * D + lane) * 2 + 1, lane < D, other=0).to(tl.int64)
    x_less = (x[None, :] < x[:, None]) | ((x[None, :] == x[:, None]) & earlier)
    y_less = (y[None, :] < y[:, None]) | ((y[None, :] == y[:, None]) & earlier)
    xr = tl.sum((x_less & (j < D)).to(tl.int32), axis=1)
    yr = tl.sum((y_less & (j < D)).to(tl.int32), axis=1)

    x_match = (xr[None, :] == lane[:, None]) & (j < D)
    y_match = (yr[None, :] == lane[:, None]) & (j < D)
    xs = tl.sum(tl.where(x_match, x[None, :], 0), axis=1)
    ys = tl.sum(tl.where(y_match, y[None, :], 0), axis=1)
    perm = tl.sum(tl.where(y_match, xr[None, :], 0), axis=1)

    pivot = _at(perm, lane, 2)
    key = tl.sum(((lane < 2) & (perm < pivot)).to(tl.int32), axis=0)
    for i in tl.static_range(3, D):
        rank = _at(perm, lane, i)
        smaller = (lane > i) & (lane < D) & (perm < rank)
        key = (i + 1) * key + rank - tl.sum(smaller.to(tl.int32), axis=0)

    reflected = key >= GROUPS
    group = tl.where(reflected, 2 * GROUPS - 1 - key, key)
    start = tl.load(offsets + group)
    count = tl.load(counts + group)

    slot = tl.arange(0, SLOTS)
    y_inner = (slot >= 1) & (slot <= D - 3)
    x_inner = (slot >= D) & (slot <= 2 * D - 4)
    dx_index = slot - (D - 1)
    dx_index = tl.where(reflected, D - 2 - dx_index, dx_index)
    dx = _select(xs, lane, dx_index + 1) - _select(xs, lane, dx_index)
    dy = _select(ys, lane, slot + 1) - _select(ys, lane, slot)
    gaps = tl.where(x_inner, dx, tl.where(y_inner, dy, 0))
    base = _at(xs, lane, D - 1) - _at(xs, lane, 0)
    base += _at(ys, lane, D - 1) - _at(ys, lane, 0)

    row = tl.arange(0, CANDIDATES)
    width = 2 * D - 2
    index = (start.to(tl.int64) + row[:, None]) * width + slot[None, :]
    valid = (row[:, None] < count) & (slot[None, :] < width)
    weights = tl.load(coefficients + index, valid, other=0).to(tl.int64)
    correction = tl.sum(weights * gaps[None, :], axis=1)
    best = tl.min(tl.where(row < count, correction, 1 << 62), axis=0)
    tl.store(out + net, base + best)


def make_runner(table, tensors):
    offsets, counts, coefficients = tensors
    degree = table.degree
    groups = table.groups
    pin_lanes = triton.next_power_of_2(degree)
    gap_lanes = triton.next_power_of_2(table.width)
    candidate_lanes = triton.next_power_of_2(table.max_candidates)

    def run(pins):
        batch = pins.shape[0]
        out = torch.empty(batch, device=pins.device, dtype=torch.int64)
        if batch:
            _rsmt[(batch,)](
                pins, offsets, counts, coefficients, out, degree, groups,
                pin_lanes, gap_lanes, candidate_lanes,
                num_warps=4,
            )
        return out

    return run
