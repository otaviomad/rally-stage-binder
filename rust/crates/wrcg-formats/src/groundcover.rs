use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundcoverInstance {
    pub species: String,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub yaw_deg: f32,
    pub scale: f32,
    pub normal: [f32; 3],
    pub max_visible_m: f32,
}

/// Exact linear-time O(W*H) 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher),
/// parallelized across rows and columns with Rayon.
/// Input `mask`: `true` = obstacle/feature pixel (distance 0), `false` = background.
/// Returns Euclidean distance in pixels (capped to `max_dist_px`).
pub fn edt_2d_exact(mask: &[bool], width: usize, height: usize, max_dist_px: f32) -> Vec<f32> {
    const INF: f64 = 1e18;
    let mut grid = vec![INF; width * height];

    // Pass 1: 1D squared EDT along each column (parallel)
    let col_results: Vec<Vec<f64>> = (0..width)
        .into_par_iter()
        .map(|x| {
            let mut f = vec![INF; height];
            for y in 0..height {
                if mask[y * width + x] {
                    f[y] = 0.0;
                }
            }
            edt_1d(&f)
        })
        .collect();

    for (x, col) in col_results.into_iter().enumerate() {
        for (y, val) in col.into_iter().enumerate() {
            grid[y * width + x] = val;
        }
    }

    // Pass 2: 1D squared EDT along each row (parallel) + sqrt + cap
    let cap = f64::from(max_dist_px);
    grid.par_chunks_mut(width).for_each(|row| {
        let d2 = edt_1d(row);
        for (dst, &v) in row.iter_mut().zip(d2.iter()) {
            *dst = v.sqrt().min(cap);
        }
    });

    grid.into_iter().map(|v| v as f32).collect()
}

fn edt_1d(f: &[f64]) -> Vec<f64> {
    let n = f.len();
    if n == 0 {
        return Vec::new();
    }
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f64; n + 1];
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let mut s = intersection(f, q, v[k]);
        while k > 0 && s <= z[k] {
            k -= 1;
            s = intersection(f, q, v[k]);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }

    let mut out = vec![0.0f64; n];
    let mut k2 = 0usize;
    for (q, slot) in out.iter_mut().enumerate() {
        let qf = q as f64;
        while z[k2 + 1] < qf {
            k2 += 1;
        }
        let dx = qf - v[k2] as f64;
        *slot = dx * dx + f[v[k2]];
    }
    out
}

#[inline]
fn intersection(f: &[f64], q: usize, r: usize) -> f64 {
    let qf = q as f64;
    let rf = r as f64;
    ((f[q] + qf * qf) - (f[r] + rf * rf)) / (2.0 * (qf - rf))
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Spatial height and distance-field grid inputs for [`generate_groundcover`].
#[derive(Debug, Clone, Copy)]
pub struct GroundcoverGrid<'a> {
    pub heights: &'a [f32],
    pub road_dist_m: &'a [f32],
    pub route_dist_m: &'a [f32],
    pub width: usize,
    pub height: usize,
    pub origin_xy: [f32; 2],
    pub cell_m: f32,
}

/// Species and placement parameters for [`generate_groundcover`].
#[derive(Debug, Clone, Copy)]
pub struct GroundcoverSpec<'a> {
    pub species: &'a str,
    pub min_road_clear_m: f32,
    pub max_route_dist_m: f32,
    pub density_prob: f32,
    pub max_instances: usize,
}

/// Deterministic parallel groundcover generator replacing slow Python loops in `wr_groundcover.py`.
/// Samples vegetation cells on a `cell_m` grid respecting road clearance, route band, and slope limits.
pub fn generate_groundcover(
    grid: &GroundcoverGrid<'_>,
    spec: &GroundcoverSpec<'_>,
) -> Vec<GroundcoverInstance> {
    let max_tilt_cos = 60.0f32.to_radians().cos();
    let width = grid.width;
    let cell_m = grid.cell_m;
    let rows: Vec<Vec<GroundcoverInstance>> = (1..grid.height.saturating_sub(1))
        .into_par_iter()
        .map(|y| {
            let mut local = Vec::new();
            for x in 1..width.saturating_sub(1) {
                let idx = y * width + x;
                if grid.road_dist_m[idx] < spec.min_road_clear_m
                    || grid.route_dist_m[idx] > spec.max_route_dist_m
                {
                    continue;
                }
                let h = hash_u32(
                    (x as u32).wrapping_mul(73_856_093) ^ (y as u32).wrapping_mul(19_349_663),
                );
                let u = (h as f32) / (u32::MAX as f32);
                if u > spec.density_prob {
                    continue;
                }
                // Central-difference terrain normal
                let dzdx = (grid.heights[idx + 1] - grid.heights[idx - 1]) / (2.0 * cell_m);
                let dzdy = (grid.heights[idx + width] - grid.heights[idx - width]) / (2.0 * cell_m);
                let inv_len = 1.0 / (dzdx * dzdx + dzdy * dzdy + 1.0).sqrt();
                let normal = [-dzdx * inv_len, -dzdy * inv_len, inv_len];
                if normal[2] < max_tilt_cos {
                    continue;
                }
                let jx = ((hash_u32(h ^ 1) as f32) / (u32::MAX as f32) - 0.5) * cell_m;
                let jy = ((hash_u32(h ^ 2) as f32) / (u32::MAX as f32) - 0.5) * cell_m;
                let yaw = ((hash_u32(h ^ 3) as f32) / (u32::MAX as f32)) * 360.0;
                let scale = 0.75 + ((hash_u32(h ^ 4) as f32) / (u32::MAX as f32)) * 0.5;
                local.push(GroundcoverInstance {
                    species: spec.species.to_string(),
                    x: grid.origin_xy[0] + (x as f32) * cell_m + jx,
                    y: grid.origin_xy[1] + (y as f32) * cell_m + jy,
                    z: grid.heights[idx],
                    yaw_deg: yaw,
                    scale,
                    normal,
                    max_visible_m: 180.0,
                });
            }
            local
        })
        .collect();

    let mut out: Vec<GroundcoverInstance> = rows.into_iter().flatten().collect();
    if out.len() > spec.max_instances {
        out.truncate(spec.max_instances);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edt_2d_exact_matches_euclidean_distance() {
        let w = 16;
        let h = 16;
        let mut mask = vec![false; w * h];
        mask[5 * w + 5] = true;
        let dist = edt_2d_exact(&mask, w, h, 100.0);
        assert_eq!(dist[5 * w + 5], 0.0);
        assert!((dist[5 * w + 8] - 3.0).abs() < 1e-5);
        assert!((dist[9 * w + 8] - 5.0).abs() < 1e-5); // 3-4-5 triangle
    }

    #[test]
    fn edt_high_index_beyond_f32_mantissa_stays_exact() {
        // Beyond q = 4096, q^2 > 2^24 loses precision in f32 and deletes even q from the lower
        // envelope, leaking dx = 1.0 px inside solid obstacle regions.
        let zeros = vec![0.0f64; 5000];
        let d1 = edt_1d(&zeros);
        assert!(
            d1.iter().all(|&v| v == 0.0),
            "expected all zeros in edt_1d(len=5000), first non-zero at {:?}",
            d1.iter().position(|&v| v != 0.0)
        );

        let w = 5000;
        let h = 4;
        let solid = vec![true; w * h];
        let dist_solid = edt_2d_exact(&solid, w, h, 100.0);
        assert!(
            dist_solid.iter().all(|&v| v == 0.0),
            "expected all zeros in edt_2d_exact(5000x4 all-true), first non-zero at {:?}",
            dist_solid.iter().position(|&v| v != 0.0)
        );

        // Also verify exact far-field distance across the >4096 boundary.
        let mut single = vec![false; w * h];
        single[2 * w + 4999] = true;
        let dist_single = edt_2d_exact(&single, w, h, 10_000.0);
        assert_eq!(dist_single[2 * w + 4999], 0.0);
        assert_eq!(dist_single[2 * w + 4098], 901.0);
        assert_eq!(dist_single[2 * w], 4999.0);
    }
}
