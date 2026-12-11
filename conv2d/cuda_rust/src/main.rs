use cuda_device::{SharedArray, kernel, thread};
use cuda_host::cuda_module;

// A 16x16 thread block computes a 16x16 output tile for OC_TILE output channels
// of one image, matching the CUDA C++ kernel's tile layout, shared-memory
// staging, accumulation order, and FP32 arithmetic.
const TILE: usize = 16;
const HALO_TILE: usize = TILE + 2;
const HALO_ELEMENTS: usize = HALO_TILE * HALO_TILE;
const THREADS: usize = TILE * TILE;
const OC_TILE: usize = 4;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn conv2d_rust(
        x: u64,
        weight: u64,
        bias: u64,
        out: u64,
        batch: i32,
        in_channels: i32,
        out_channels: i32,
        height: i32,
        width: i32,
    ) {
        static mut TILE_SMEM: SharedArray<f32, HALO_ELEMENTS> = SharedArray::UNINIT;
        static mut TAPS_SMEM: SharedArray<f32, { OC_TILE * 9 }> = SharedArray::UNINIT;
        let tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TILE_SMEM) };
        let taps = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TAPS_SMEM) };

        let _ = batch; // The grid covers the batch; the launcher passes it for parity with C++.
        let tx = thread::threadIdx_x() as usize;
        let ty = thread::threadIdx_y() as usize;
        let tid = ty * TILE + tx;
        let cin = in_channels as usize;
        let cout = out_channels as usize;
        let h = height as i64;
        let w = width as i64;
        let groups = cout.div_ceil(OC_TILE);
        let z = thread::blockIdx_z() as usize;
        let n = z / groups;
        let oc0 = (z % groups) * OC_TILE;
        let x0 = thread::blockIdx_x() as i64 * TILE as i64;
        let y0 = thread::blockIdx_y() as i64 * TILE as i64;
        let plane = (h * w) as usize;

        let mut acc = [0.0f32; OC_TILE];
        // The shared launcher supplies valid, contiguous FP32 NCHW and OIHW device allocations.
        unsafe {
            let mut c = 0usize;
            while c < cin {
                let image = (x as *const f32).add((n * cin + c) * plane);
                let mut i = tid;
                while i < HALO_ELEMENTS {
                    let gy = y0 + (i / HALO_TILE) as i64 - 1;
                    let gx = x0 + (i % HALO_TILE) as i64 - 1;
                    let inside = gy >= 0 && gy < h && gx >= 0 && gx < w;
                    let value = if inside { *image.add((gy * w + gx) as usize) } else { 0.0 };
                    tile.add(i).write(value);
                    i += THREADS;
                }
                if tid < OC_TILE * 9 {
                    let oc = oc0 + tid / 9;
                    let value = if oc < cout {
                        *(weight as *const f32).add((oc * cin + c) * 9 + tid % 9)
                    } else {
                        0.0
                    };
                    taps.add(tid).write(value);
                }
                thread::sync_threads();
                for o in 0..OC_TILE {
                    for kh in 0..3 {
                        for kw in 0..3 {
                            *acc.get_unchecked_mut(o) += taps.add(o * 9 + kh * 3 + kw).read()
                                * tile.add((ty + kh) * HALO_TILE + tx + kw).read();
                        }
                    }
                }
                thread::sync_threads();
                c += 1;
            }

            let oy = y0 + ty as i64;
            let ox = x0 + tx as i64;
            if oy >= h || ox >= w {
                return;
            }
            for o in 0..OC_TILE {
                let oc = oc0 + o;
                if oc < cout {
                    let value = *acc.get_unchecked(o) + *(bias as *const f32).add(oc);
                    let index = (n * cout + oc) * plane + (oy * w + ox) as usize;
                    *(out as *mut f32).add(index) = if value > 0.0 { value } else { 0.0 };
                }
            }
        }
    }
}

fn main() {}
