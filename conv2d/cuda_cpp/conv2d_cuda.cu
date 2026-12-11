#include <stdint.h>

// A 16x16 thread block computes a 16x16 output tile for OC_TILE output channels
// of one image. For each input channel the block stages an 18x18 input tile
// (the output tile plus a one-pixel halo) and that channel's 3x3 taps for its
// OC_TILE output channels in shared memory, so each loaded input pixel is reused
// by up to 9 * OC_TILE multiply-adds. Bias and ReLU are applied before the store.
// The CUDA Rust kernel uses the same tile layout and accumulation order.
constexpr int TILE = 16;
constexpr int HALO_TILE = TILE + 2;
constexpr int HALO_ELEMENTS = HALO_TILE * HALO_TILE;
constexpr int THREADS = TILE * TILE;
constexpr int OC_TILE = 4;

extern "C" __global__ void conv2d_cpp(
    const float* x, const float* weight, const float* bias, float* out,
    int32_t batch, int32_t in_channels, int32_t out_channels, int32_t height, int32_t width
) {
    __shared__ float tile[HALO_ELEMENTS];
    __shared__ float taps[OC_TILE * 9];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * TILE + tx;
    const int groups = (out_channels + OC_TILE - 1) / OC_TILE;
    const int64_t n = blockIdx.z / groups;
    const int oc0 = (blockIdx.z % groups) * OC_TILE;
    const int x0 = blockIdx.x * TILE, y0 = blockIdx.y * TILE;
    const int64_t plane = int64_t(height) * width;

    float acc[OC_TILE] = {};
    for (int c = 0; c < in_channels; ++c) {
        const float* image = x + (n * in_channels + c) * plane;
        for (int i = tid; i < HALO_ELEMENTS; i += THREADS) {
            const int gy = y0 + i / HALO_TILE - 1;
            const int gx = x0 + i % HALO_TILE - 1;
            const bool inside = gy >= 0 && gy < height && gx >= 0 && gx < width;
            tile[i] = inside ? image[int64_t(gy) * width + gx] : 0.0f;
        }
        if (tid < OC_TILE * 9) {
            const int oc = oc0 + tid / 9;
            taps[tid] = oc < out_channels
                ? weight[(int64_t(oc) * in_channels + c) * 9 + tid % 9] : 0.0f;
        }
        __syncthreads();
        for (int o = 0; o < OC_TILE; ++o) {
            for (int kh = 0; kh < 3; ++kh) {
                for (int kw = 0; kw < 3; ++kw) {
                    acc[o] += taps[o * 9 + kh * 3 + kw] * tile[(ty + kh) * HALO_TILE + tx + kw];
                }
            }
        }
        __syncthreads();
    }

    const int oy = y0 + ty, ox = x0 + tx;
    if (oy >= height || ox >= width) {
        return;
    }
    for (int o = 0; o < OC_TILE; ++o) {
        const int oc = oc0 + o;
        if (oc < out_channels) {
            const float value = acc[o] + bias[oc];
            out[(n * out_channels + oc) * plane + int64_t(oy) * width + ox] =
                value > 0.0f ? value : 0.0f;
        }
    }
}
