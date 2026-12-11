use cuda_device::{kernel, thread};
use cuda_host::cuda_module;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn rsmt_rust(
        pins: u64,
        offsets: u64,
        counts: u64,
        coefficients: u64,
        out: u64,
        batch: i32,
        degree: i32,
        groups: i32,
    ) {
        let net = thread::index_1d().get() as usize;
        if net >= batch as usize {
            return;
        }
        let d = degree as usize;
        // The shared launcher supplies valid, aligned device allocations.
        unsafe {
            let xy = (pins as *const i32).add(2 * d * net);
            let mut xs = [0i64; 9];
            let mut ys = [0i64; 9];
            let mut p = [0i32; 9];
            for i in 0..d {
                let x = *xy.add(2 * i);
                let y = *xy.add(2 * i + 1);
                let mut xr = 0usize;
                let mut yr = 0usize;
                for j in 0..d {
                    let xj = *xy.add(2 * j);
                    let yj = *xy.add(2 * j + 1);
                    xr += (xj < x || (xj == x && j < i)) as usize;
                    yr += (yj < y || (yj == y && j < i)) as usize;
                }
                *xs.get_unchecked_mut(xr) = x as i64;
                *ys.get_unchecked_mut(yr) = y as i64;
                *p.get_unchecked_mut(yr) = xr as i32;
            }

            let mut key = (p[0] < p[2]) as i32 + (p[1] < p[2]) as i32;
            for i in 3..d {
                let rank = *p.get_unchecked(i);
                let mut digit = rank;
                for j in i + 1..d {
                    digit -= (*p.get_unchecked(j) < rank) as i32;
                }
                key = (i as i32 + 1) * key + digit;
            }
            let reflected = key >= groups;
            let group = if reflected { 2 * groups - 1 - key } else { key } as usize;
            let width = 2 * d - 2;
            let mut gaps = [0i64; 16];
            for i in 1..=d - 3 {
                let xi = if reflected { d - 2 - i } else { i };
                *gaps.get_unchecked_mut(i) = *ys.get_unchecked(i + 1) - *ys.get_unchecked(i);
                *gaps.get_unchecked_mut(d - 1 + i) =
                    *xs.get_unchecked(xi + 1) - *xs.get_unchecked(xi);
            }

            let start = *(offsets as *const i32).add(group) as usize;
            let count = *(counts as *const i32).add(group) as usize;
            let mut best = i64::MAX;
            for i in 0..count {
                let row = (coefficients as *const i32).add((start + i) * width);
                let mut correction = 0i64;
                for j in 0..width {
                    correction += (*row.add(j) as i64) * *gaps.get_unchecked(j);
                }
                if correction < best {
                    best = correction;
                }
            }
            let base = *xs.get_unchecked(d - 1) - xs[0] + *ys.get_unchecked(d - 1) - ys[0];
            *(out as *mut i64).add(net) = base + best;
        }
    }
}

fn main() {}
