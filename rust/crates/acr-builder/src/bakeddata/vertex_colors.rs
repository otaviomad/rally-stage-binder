//! ACR 0.7 `MeshColliderData.Colors` vertex-color mask synthesizer for `MeshVertexDataMapping`.
//!
//! Official ACR 0.7 `DMPhysicalMaterial`s (such as `PM_SurfaceTarmacSmooth`) read per-vertex
//! `[R, G, B, A]` channels from `BakedMeshCollisionData.Colors` to drive:
//! - **R**: Ideal-line trajectory grip / tyre rubbering intensity (`1.0` on racing line, `0.0` off-line)
//! - **G**: Tyre-track / crown wear factor (`0.0..1.0`)
//! - **B**: Wetness / puddle pooling depth (peaks in flat/low-grade gutters & outer tracks, low on crests)
//! - **A**: Road-to-verge transition mask (`1.0` on carriageway, smooth falloff to `0.0` across verge)

use glam::DVec2;
use wrcg_formats::route::RoutePoint;

/// Tuning parameters for ACR 0.7 `MeshVertexDataMapping` vertex color generation.
#[derive(Debug, Clone, Copy)]
pub struct VertexColorMaskConfig {
    /// Half-width of the paved/gravel carriageway (meters).
    pub road_half_width_m: f64,
    /// Width of the road-to-verge transition band beyond `road_half_width_m` (meters).
    pub verge_transition_m: f64,
    /// Half-width of the high-grip ideal trajectory ribbon (meters).
    pub ideal_line_sigma_m: f64,
    /// Maximum lateral apex shift of the ideal line toward the inside of a corner (fraction of `road_half_width_m`).
    pub max_apex_shift_ratio: f64,
    /// Stage origin shift `[x, y, z]` in WRCG meters (subtracted from `RoutePoint.pos`).
    pub shift_m: [f32; 3],
}

impl Default for VertexColorMaskConfig {
    fn default() -> Self {
        Self {
            road_half_width_m: 3.5,
            verge_transition_m: 2.5,
            ideal_line_sigma_m: 1.4,
            max_apex_shift_ratio: 0.62,
            shift_m: [0.0; 3],
        }
    }
}

/// Precomputed route sample in shifted UE Z-up meters for fast per-vertex projection.
#[derive(Debug, Clone, Copy)]
pub struct RouteColorSample {
    pub xy_m: DVec2,
    pub right_xy: DVec2,
    /// Signed horizontal curvature `kappa` (1/m): `+` = right bend, `-` = left bend.
    pub curvature: f64,
    /// Absolute longitudinal grade `|dz/ds|`.
    pub abs_grade: f64,
}

/// Precompute shifted-meter centerline samples with signed curvature and longitudinal grade
/// from raw WRCG `RoutePoint`s.
pub fn build_route_color_samples(route: &[RoutePoint], shift_m: [f32; 3]) -> Vec<RouteColorSample> {
    let n = route.len();
    if n == 0 {
        return Vec::new();
    }

    let pts: Vec<[f64; 3]> = route
        .iter()
        .map(|p| {
            [
                p.pos.x - f64::from(shift_m[0]),
                p.pos.y - f64::from(shift_m[1]),
                p.pos.z - f64::from(shift_m[2]),
            ]
        })
        .collect();

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = pts[i.saturating_sub(1)];
        let curr = pts[i];
        let next = pts[(i + 1).min(n - 1)];

        let d = DVec2::new(next[0] - prev[0], next[1] - prev[1]);
        let fwd = d.normalize_or(DVec2::X);
        let right = DVec2::new(fwd.y, -fwd.x);

        let v1 = DVec2::new(curr[0] - prev[0], curr[1] - prev[1]).normalize_or(fwd);
        let v2 = DVec2::new(next[0] - curr[0], next[1] - curr[1]).normalize_or(v1);
        let cross_z = v1.x * v2.y - v1.y * v2.x;
        let dot = v1.dot(v2).clamp(-1.0, 1.0);
        let ds_m =
            ((route[(i + 1).min(n - 1)].s_m - route[i.saturating_sub(1)].s_m) * 0.5).max(0.5);
        // Right-handed Z-up: cross_z < 0 turns right (+right), cross_z > 0 turns left (-right).
        let signed_curvature = -(cross_z.atan2(dot)) / ds_m;
        let abs_grade = ((next[2] - prev[2]) / (ds_m * 2.0)).abs();

        out.push(RouteColorSample {
            xy_m: DVec2::new(curr[0], curr[1]),
            right_xy: right,
            curvature: signed_curvature,
            abs_grade,
        });
    }
    out
}

/// Compute flat per-vertex `[R, G, B, A]` colors (`4 * ue_vertices.len()` floats) for
/// `MeshColliderData.Colors` from shifted UE Z-up meter vertex positions and precomputed route samples.
///
/// Falls back to constant `[0.0, 0.0, 0.0, 1.0]` only when `samples` is empty.
pub fn compute_mesh_vertex_colors(
    ue_vertices_m: &[[f32; 3]],
    samples: &[RouteColorSample],
    cfg: VertexColorMaskConfig,
) -> Vec<f32> {
    if samples.is_empty() || ue_vertices_m.is_empty() {
        return vec![0.0, 0.0, 0.0, 1.0];
    }

    let mut colors = Vec::with_capacity(ue_vertices_m.len() * 4);
    let half_w = cfg.road_half_width_m.max(0.5);
    let verge_w = cfg.verge_transition_m.max(0.25);
    let sigma = cfg.ideal_line_sigma_m.max(0.25);

    // Coarse-to-fine search over route samples (every 16th sample then ±16 local refinement).
    let coarse_step = if samples.len() > 64 { 16 } else { 1 };

    for &v in ue_vertices_m {
        let p = DVec2::new(f64::from(v[0]), f64::from(v[1]));
        let nearest = find_nearest_sample(p, samples, coarse_step);
        let sample = samples[nearest];

        // Refine signed lateral offset using local segment when available.
        let delta = p - sample.xy_m;
        let signed_lat = delta.dot(sample.right_xy);
        let abs_lat = signed_lat.abs();

        // R: Ideal-line trajectory grip / rubbering.
        // In corners, the ideal apex shifts toward the inside of the bend (`sign(curvature)`).
        let apex_frac = (sample.curvature * 35.0).clamp(-1.0, 1.0) * cfg.max_apex_shift_ratio;
        let ideal_offset_m = apex_frac * half_w;
        let dist_from_ideal = (signed_lat - ideal_offset_m).abs();
        let ideal_gaussian = (-0.5 * (dist_from_ideal / sigma).powi(2)).exp();
        // Suppress rubbering cleanly once outside the carriageway.
        let road_mask = smoothstep(half_w + 0.6, half_w - 0.35, abs_lat);
        let r = (ideal_gaussian * road_mask).clamp(0.0, 1.0) as f32;

        // G: Dual wheel-track wear intensity (peaks around ±0.85 m from ideal line).
        let track_dist = (dist_from_ideal - 0.85).abs();
        let g = ((-0.5 * (track_dist / 0.55).powi(2)).exp() * road_mask).clamp(0.0, 1.0) as f32;

        // B: Wetness / puddle pooling.
        // Water drains off steep grades and crowned centerlines, pooling in flatter gutters
        // and outer road edges (`0.55..1.15 * half_w`) and low-curvature flats.
        let flatness = (1.0 - (sample.abs_grade / 0.09).clamp(0.0, 1.0)).powf(1.5);
        let gutter_band = smoothstep(0.25 * half_w, 0.85 * half_w, abs_lat)
            * smoothstep(half_w + verge_w * 0.6, half_w * 0.95, abs_lat);
        let low_camber_bonus = 1.0 - (sample.curvature.abs() * 18.0).clamp(0.0, 0.45);
        let b = (flatness * (0.18 * road_mask + 0.82 * gutter_band) * low_camber_bonus)
            .clamp(0.0, 1.0) as f32;

        // A: Road-to-verge transition (`1.0` inside road, smoothly `1.0 -> 0.0` across verge).
        let a = smoothstep(half_w + verge_w, half_w, abs_lat).clamp(0.0, 1.0) as f32;

        colors.extend_from_slice(&[r, g, b, a]);
    }

    colors
}

fn find_nearest_sample(p: DVec2, samples: &[RouteColorSample], coarse_step: usize) -> usize {
    let mut best_idx = 0usize;
    let mut best_d2 = f64::INFINITY;

    let mut i = 0usize;
    while i < samples.len() {
        let d2 = p.distance_squared(samples[i].xy_m);
        if d2 < best_d2 {
            best_d2 = d2;
            best_idx = i;
        }
        i += coarse_step;
    }
    if coarse_step > 1 {
        let last = samples.len() - 1;
        let d2 = p.distance_squared(samples[last].xy_m);
        if d2 < best_d2 {
            best_d2 = d2;
            best_idx = last;
        }
        let lo = best_idx.saturating_sub(coarse_step);
        let hi = (best_idx + coarse_step).min(last);
        for (idx, sample) in samples.iter().enumerate().take(hi + 1).skip(lo) {
            let d2 = p.distance_squared(sample.xy_m);
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = idx;
            }
        }
    }
    best_idx
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    if (edge1 - edge0).abs() < 1e-9 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
