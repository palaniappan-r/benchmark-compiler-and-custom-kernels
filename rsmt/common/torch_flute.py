from functools import partial

import torch


def flute_length(pins, offsets, counts, coefficients, max_candidates):
    """Return an int64 length for each net in a contiguous int32 [B, D, 2] tensor."""
    degree = pins.shape[1]
    groups = counts.shape[0]
    x, y = pins.to(torch.int64).unbind(dim=2)

    order = torch.arange(degree, device=pins.device)
    earlier = order[None, :] < order[:, None]

    less_x = x[:, None, :] < x[:, :, None]
    same_x = x[:, None, :] == x[:, :, None]
    x_rank = (less_x | (same_x & earlier)).sum(dim=2)

    less_y = y[:, None, :] < y[:, :, None]
    same_y = y[:, None, :] == y[:, :, None]
    y_rank = (less_y | (same_y & earlier)).sum(dim=2)

    xs = torch.zeros_like(x).scatter(1, x_rank, x)
    ys = torch.zeros_like(y).scatter(1, y_rank, y)
    permutation = torch.zeros_like(x_rank).scatter(1, y_rank, x_rank)

    key = (permutation[:, :2] < permutation[:, 2:3]).sum(dim=1)
    for i in range(3, degree):
        current = permutation[:, i]
        smaller_after = (permutation[:, i + 1:] < current[:, None]).sum(dim=1)
        key = (i + 1) * key + current - smaller_after

    reflected = key >= groups
    group = torch.where(reflected, 2 * groups - 1 - key, key)
    dx = xs[:, 1:] - xs[:, :-1]
    dy = ys[:, 1:] - ys[:, :-1]
    dx = torch.where(reflected[:, None], dx.flip((1,)), dx)
    zero = xs.new_zeros((pins.shape[0], 1))
    gaps = torch.cat((zero, dy[:, 1:-1], zero, zero, dx[:, 1:-1], zero), dim=1)
    base = (xs[:, -1] - xs[:, 0]) + (ys[:, -1] - ys[:, 0])

    candidate = torch.arange(max_candidates, device=pins.device)
    valid = candidate[None, :] < counts[group, None]
    rows = offsets[group, None] + candidate[None, :]
    rows = torch.where(valid, rows, 0)
    corrections = (coefficients[rows] * gaps[:, None, :]).sum(dim=2)
    best = corrections.masked_fill(~valid, 1 << 62).amin(dim=1)
    return base + best


def bind_flute(table, tensors):
    offsets, counts, coefficients = tensors
    return partial(flute_length, offsets=offsets, counts=counts,
                   coefficients=coefficients, max_candidates=table.max_candidates)
