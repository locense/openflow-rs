//! Phase 10 wall-distance BVH benchmark: exact BVH index vs the
//! brute-force `O(n_points * n_segments)` scan on deterministic
//! synthetic wall-segment soups (circles + blade-like chords).
//! Prints one JSON object per size for `scripts/validate_phase10.py`.

use std::time::Instant;

use cfd_core::WallDistanceIndex;

fn segments(n: usize) -> Vec<[[f64; 2]; 2]> {
    // Deterministic soup: concentric circle arcs plus radial chords,
    // mimicking an impeller wall layout at scale.
    let mut out = Vec::with_capacity(n);
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    for i in 0..n {
        let ring = 0.35 + 0.95 * ((i % 7) as f64) / 6.0;
        let theta = 2.0 * std::f64::consts::PI * next();
        let dtheta = 0.01 + 0.05 * next();
        let a = [ring * theta.cos(), ring * theta.sin()];
        let b = [ring * (theta + dtheta).cos(), ring * (theta + dtheta).sin()];
        out.push([a, b]);
    }
    out
}

fn points(n: usize) -> Vec<[f64; 2]> {
    let mut out = Vec::with_capacity(n);
    let side = (n as f64).sqrt().ceil() as usize;
    for i in 0..n {
        let x = -1.3 + 2.6 * (i % side) as f64 / side as f64;
        let y = -1.3 + 2.6 * (i / side) as f64 / side as f64;
        out.push([x, y]);
    }
    out
}

fn point_segment_distance(point: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let ap = [point[0] - a[0], point[1] - a[1]];
    let len2 = ab[0] * ab[0] + ab[1] * ab[1];
    let t = if len2 > 0.0 {
        ((ap[0] * ab[0] + ap[1] * ab[1]) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = ap[0] - t * ab[0];
    let dy = ap[1] - t * ab[1];
    (dx * dx + dy * dy).sqrt()
}

fn main() {
    for (n_segments, n_points) in [
        (1_000_usize, 100_000_usize),
        (10_000, 100_000),
        (50_000, 20_000),
    ] {
        let segs = segments(n_segments);
        let pts = points(n_points);

        let t0 = Instant::now();
        let index = WallDistanceIndex::new(segs.clone());
        let build_s = t0.elapsed().as_secs_f64();

        let reps = 5;
        let t0 = Instant::now();
        let mut bvh_sum = 0.0;
        for _ in 0..reps {
            for point in &pts {
                bvh_sum += index.nearest_distance(*point);
            }
        }
        let bvh_s = t0.elapsed().as_secs_f64() / reps as f64;

        let t0 = Instant::now();
        let mut brute_sum = 0.0;
        let mut max_diff = 0.0_f64;
        for point in &pts {
            let mut best = f64::INFINITY;
            for segment in &segs {
                let d = point_segment_distance(*point, segment[0], segment[1]);
                if d < best {
                    best = d;
                }
            }
            brute_sum += best;
            let diff = (best - index.nearest_distance(*point)).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        let brute_s = t0.elapsed().as_secs_f64();
        println!(
            "{{\"segments\":{},\"points\":{},\"nodes\":{},\"memory_bytes\":{},\"build_seconds\":{:.6},\"bvh_seconds\":{:.6},\"brute_seconds\":{:.6},\"speedup\":{:.2},\"max_abs_diff\":{:.3e},\"checksum\":{:.6}}}",
            n_segments,
            n_points,
            index.n_nodes(),
            index.memory_bytes(),
            build_s,
            bvh_s,
            brute_s,
            brute_s / bvh_s.max(1.0e-12),
            max_diff,
            brute_sum + bvh_sum / reps as f64,
        );
    }
}
