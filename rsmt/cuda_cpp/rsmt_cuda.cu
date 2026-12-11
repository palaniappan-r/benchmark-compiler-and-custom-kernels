#include <stdint.h>

extern "C" __global__ void rsmt_cpp(
    const int32_t* pins, const int32_t* offsets, const int32_t* counts,
    const int32_t* coefficients, int64_t* out, int32_t batch,
    int32_t degree, int32_t groups
) {
    const int64_t net = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (net >= batch) {
        return;
    }
    const auto* xy = pins + 2 * degree * net;
    int64_t xs[9] = {}, ys[9] = {};
    int rank_in_y_order[9] = {};

    for (int i = 0; i < degree; ++i) {
        const int x = xy[2 * i], y = xy[2 * i + 1];
        int xr = 0, yr = 0;
        for (int j = 0; j < degree; ++j) {
            const int xj = xy[2 * j], yj = xy[2 * j + 1];
            xr += (xj < x || (xj == x && j < i));
            yr += (yj < y || (yj == y && j < i));
        }
        xs[xr] = x;
        ys[yr] = y;
        rank_in_y_order[yr] = xr;
    }

    const int* p = rank_in_y_order;
    int key = (p[0] < p[2]) + (p[1] < p[2]);
    for (int i = 3; i < degree; ++i) {
        int digit = p[i];
        for (int j = i + 1; j < degree; ++j) {
            digit -= (p[j] < p[i]);
        }
        key = (i + 1) * key + digit;
    }
    const bool reflected = key >= groups;
    const int group = reflected ? 2 * groups - 1 - key : key;
    const int width = 2 * degree - 2;
    int64_t gaps[16] = {};
    for (int i = 1; i <= degree - 3; ++i) {
        const int xi = reflected ? degree - 2 - i : i;
        gaps[i] = ys[i + 1] - ys[i];
        gaps[degree - 1 + i] = xs[xi + 1] - xs[xi];
    }

    const int start = offsets[group], count = counts[group];
    int64_t best = INT64_MAX;
    for (int i = 0; i < count; ++i) {
        const int32_t* row = coefficients + int64_t(start + i) * width;
        int64_t correction = 0;
        for (int j = 0; j < width; ++j) {
            correction += row[j] * gaps[j];
        }
        if (correction < best) {
            best = correction;
        }
    }
    const int64_t base = xs[degree - 1] - xs[0] + ys[degree - 1] - ys[0];
    out[net] = base + best;
}
