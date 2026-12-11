use cuda_device::{SharedArray, kernel, thread, warp};
use cuda_host::cuda_module;

const PINS: usize = 9;
const WIDTH: usize = 16;
const WARP: usize = 32;

#[cuda_module]
mod kernels {
    use super::*;

    // A single warp collaborates on one nine-pin net.
    #[kernel]
    pub fn rsmt_cooperative(
        pins: u64, offsets: u64, counts: u64, coefficients: u64,
        out: u64, batch: i32, degree: i32, groups: i32,
    ) {
        static mut XS: SharedArray<i32, PINS> = SharedArray::UNINIT;
        static mut YS: SharedArray<i32, PINS> = SharedArray::UNINIT;
        static mut PERM: SharedArray<i32, PINS> = SharedArray::UNINIT;
        static mut GROUP_INFO: SharedArray<i32, 3> = SharedArray::UNINIT;

        let net = thread::blockIdx_x() as usize;
        let lane = thread::threadIdx_x() as usize;
        if net >= batch as usize || degree != PINS as i32 {
            return;
        }

        // The launcher supplies valid buffers and exactly one full warp per block.
        unsafe {
            let xs = SharedArray::as_raw_mut_ptr(&raw mut XS);
            let ys = SharedArray::as_raw_mut_ptr(&raw mut YS);
            let p = SharedArray::as_raw_mut_ptr(&raw mut PERM);
            let info = SharedArray::as_raw_mut_ptr(&raw mut GROUP_INFO);

            if lane < PINS {
                let xy = (pins as *const i32).add(2 * PINS * net);
                let x = *xy.add(2 * lane);
                let y = *xy.add(2 * lane + 1);
                let mut xr = 0usize;
                let mut yr = 0usize;
                for j in 0..PINS {
                    let xj = *xy.add(2 * j);
                    let yj = *xy.add(2 * j + 1);
                    xr += (xj < x || (xj == x && j < lane)) as usize;
                    yr += (yj < y || (yj == y && j < lane)) as usize;
                }
                xs.add(xr).write(x);
                ys.add(yr).write(y);
                p.add(yr).write(xr as i32);
            }
            thread::sync_threads();

            if lane == 0 {
                let mut key = (*p < *p.add(2)) as i32 + (*p.add(1) < *p.add(2)) as i32;
                for i in 3..PINS {
                    let rank = *p.add(i);
                    let mut digit = rank;
                    for j in i + 1..PINS {
                        digit -= (*p.add(j) < rank) as i32;
                    }
                    key = (i as i32 + 1) * key + digit;
                }
                let reflected = key >= groups;
                let group = if reflected { 2 * groups - 1 - key } else { key } as usize;
                info.write(*(offsets as *const i32).add(group));
                info.add(1).write(*(counts as *const i32).add(group));
                info.add(2).write(reflected as i32);
            }
            thread::sync_threads();

            let start = *info as usize;
            let count = *info.add(1) as usize;
            let reflected = *info.add(2) != 0;
            let mut best = i64::MAX;
            let mut candidate = lane;
            while candidate < count {
                let row = (coefficients as *const i32).add((start + candidate) * WIDTH);
                let mut correction = 0i64;
                for i in 1..=PINS - 3 {
                    let xi = if reflected { PINS - 2 - i } else { i };
                    let dy = *ys.add(i + 1) as i64 - *ys.add(i) as i64;
                    let dx = *xs.add(xi + 1) as i64 - *xs.add(xi) as i64;
                    correction += *row.add(i) as i64 * dy + *row.add(PINS - 1 + i) as i64 * dx;
                }
                best = best.min(correction);
                candidate += WARP;
            }
            let mut delta = WARP as u32 / 2;
            while delta > 0 {
                let other = warp::shuffle_down_u64(best as u64, delta) as i64;
                best = best.min(other);
                delta /= 2;
            }
            if lane == 0 {
                let base = *xs.add(PINS - 1) as i64 - *xs as i64
                    + *ys.add(PINS - 1) as i64 - *ys as i64;
                *(out as *mut i64).add(net) = base + best;
            }
        }
    }
}

fn main() {}
