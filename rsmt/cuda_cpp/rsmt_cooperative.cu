#include <stdint.h>

// A single warp collaborates on one nine-pin net.
extern "C" __global__ void rsmt_cooperative(
    const int32_t* pins, const int32_t* offsets, const int32_t* counts,
    const int32_t* coefficients, int64_t* out, int32_t batch,
    int32_t degree, int32_t groups
) {
    constexpr int D = 9, WIDTH = 16, WARP = 32;
    __shared__ int32_t xs[D], ys[D], p[D];
    __shared__ int32_t start, count, reflected;
    const int64_t net = blockIdx.x;
    const int lane = threadIdx.x;
    if (net >= batch || degree != D) {
        return;
    }

    if (lane < D) {
        const auto* xy = pins + 2 * D * net;
        const int x = xy[2 * lane], y = xy[2 * lane + 1];
        int xr = 0, yr = 0;
        for (int j = 0; j < D; ++j) {
            const int xj = xy[2 * j], yj = xy[2 * j + 1];
            xr += xj < x || (xj == x && j < lane);
            yr += yj < y || (yj == y && j < lane);
        }
        xs[xr] = x;
        ys[yr] = y;
        p[yr] = xr;
    }
    __syncthreads();

    if (lane == 0) {
        int key = (p[0] < p[2]) + (p[1] < p[2]);
        for (int i = 3; i < D; ++i) {
            int digit = p[i];
            for (int j = i + 1; j < D; ++j) {
                digit -= p[j] < p[i];
            }
            key = (i + 1) * key + digit;
        }
        reflected = key >= groups;
        const int group = reflected ? 2 * groups - 1 - key : key;
        start = offsets[group];
        count = counts[group];
    }
    __syncthreads();

    long long best = INT64_MAX;
    for (int candidate = lane; candidate < count; candidate += WARP) {
        const auto* row = coefficients + (int64_t(start) + candidate) * WIDTH;
        int64_t correction = 0;
        for (int i = 1; i <= D - 3; ++i) {
            const int xi = reflected ? D - 2 - i : i;
            const int64_t dy = int64_t(ys[i + 1]) - ys[i];
            const int64_t dx = int64_t(xs[xi + 1]) - xs[xi];
            correction += row[i] * dy + row[D - 1 + i] * dx;
        }
        best = correction < best ? correction : best;
    }
    for (int delta = WARP / 2; delta > 0; delta /= 2) {
        const long long other = __shfl_down_sync(0xffffffff, best, delta);
        best = other < best ? other : best;
    }
    if (lane == 0) {
        out[net] = int64_t(xs[D - 1]) - xs[0] + int64_t(ys[D - 1]) - ys[0] + best;
    }
}
