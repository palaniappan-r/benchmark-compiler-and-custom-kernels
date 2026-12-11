use cuda_device::{SharedArray, kernel, thread};
use cuda_host::cuda_module;

// One 256-thread block per row, matching the CUDA C++ kernel's layout,
// shared-memory tree reduction, and FP32 arithmetic.
const THREADS: usize = 256;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn softmax_rust(x: u64, out: u64, rows: i32, cols: i32) {
        static mut PARTIAL: SharedArray<f32, THREADS> = SharedArray::UNINIT;
        let partial = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTIAL) };

        let row = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        if row >= rows as usize {
            return; // Uniform across the block, so no thread skips a barrier.
        }
        let n = cols as usize;
        // The shared launcher supplies valid, contiguous FP32 device allocations.
        unsafe {
            let src = (x as *const f32).add(row * n);
            let dst = (out as *mut f32).add(row * n);

            let mut row_max = f32::NEG_INFINITY;
            let mut c = tid;
            while c < n {
                let v = *src.add(c);
                row_max = if v > row_max { v } else { row_max };
                c += THREADS;
            }
            partial.add(tid).write(row_max);
            thread::sync_threads();
            let mut stride = THREADS / 2;
            while stride > 0 {
                if tid < stride {
                    let other = partial.add(tid + stride).read();
                    let mine = partial.add(tid).read();
                    partial.add(tid).write(if other > mine { other } else { mine });
                }
                thread::sync_threads();
                stride /= 2;
            }
            let row_max = partial.read();
            thread::sync_threads();

            let mut sum = 0.0f32;
            let mut c = tid;
            while c < n {
                sum += (*src.add(c) - row_max).exp();
                c += THREADS;
            }
            partial.add(tid).write(sum);
            thread::sync_threads();
            let mut stride = THREADS / 2;
            while stride > 0 {
                if tid < stride {
                    let other = partial.add(tid + stride).read();
                    partial.add(tid).write(partial.add(tid).read() + other);
                }
                thread::sync_threads();
                stride /= 2;
            }
            let total = partial.read();

            let mut c = tid;
            while c < n {
                *dst.add(c) = (*src.add(c) - row_max).exp() / total;
                c += THREADS;
            }
        }
    }
}

fn main() {}
