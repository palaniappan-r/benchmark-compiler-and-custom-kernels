#include <stdint.h>

// One 256-thread block per row. Threads stride across the columns, then the
// block combines their partial results with a shared-memory tree reduction.
// The CUDA Rust kernel uses the same layout and reduction order.
constexpr int THREADS = 256;

extern "C" __global__ void softmax_cpp(
    const float* x, float* out, int32_t rows, int32_t cols
) {
    __shared__ float partial[THREADS];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) {
        return;  // Uniform across the block, so no thread skips a barrier.
    }
    const float* src = x + row * cols;
    float* dst = out + row * cols;

    float row_max = -INFINITY;
    for (int c = tid; c < cols; c += THREADS) {
        const float v = src[c];
        row_max = v > row_max ? v : row_max;
    }
    partial[tid] = row_max;
    __syncthreads();
    for (int stride = THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            const float other = partial[tid + stride];
            partial[tid] = other > partial[tid] ? other : partial[tid];
        }
        __syncthreads();
    }
    row_max = partial[0];
    __syncthreads();

    float sum = 0.0f;
    for (int c = tid; c < cols; c += THREADS) {
        sum += expf(src[c] - row_max);
    }
    partial[tid] = sum;
    __syncthreads();
    for (int stride = THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }
    const float total = partial[0];

    for (int c = tid; c < cols; c += THREADS) {
        dst[c] = expf(src[c] - row_max) / total;
    }
}
