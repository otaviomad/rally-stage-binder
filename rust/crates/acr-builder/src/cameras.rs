use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use wrcg_formats::route::RoutePoint;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayCamera {
    pub index: usize,
    pub pos_m: [f64; 3],
    pub start_s_m: f64,
    pub end_s_m: f64,
    pub focal_length_mm: f64,
}

/// Fast pure-Rust replay TV camera planner (port of `wr_cameras.py`):
/// Evaluates line-of-sight runs (20..110 m) against an occlusion heightfield in parallel with Rayon.
pub fn plan_replay_cameras(
    route: &[RoutePoint],
    occlusion_grid: &[f32],
    grid_w: usize,
    grid_h: usize,
    origin_xy: [f64; 2],
    cell_m: f64,
) -> Vec<ReplayCamera> {
    if route.len() < 4 || occlusion_grid.len() < grid_w * grid_h {
        return Vec::new();
    }

    let sample_occ = |x: f64, y: f64| -> f64 {
        let gx = ((x - origin_xy[0]) / cell_m).round() as isize;
        let gy = ((y - origin_xy[1]) / cell_m).round() as isize;
        if gx < 0 || gy < 0 || (gx as usize) >= grid_w || (gy as usize) >= grid_h {
            return f64::NEG_INFINITY;
        }
        f64::from(occlusion_grid[(gy as usize) * grid_w + (gx as usize)])
    };

    let has_los = |cam: DVec3, target: DVec3| -> bool {
        let dist = cam.distance(target);
        let steps = (dist / cell_m.max(0.5)).ceil() as usize;
        for step in 1..steps {
            let t = (step as f64) / (steps as f64);
            let p = cam.lerp(target, t);
            if sample_occ(p.x, p.y) > p.z {
                return false;
            }
        }
        true
    };

    // Precompute candidate camera positions every 15 m on left & right roadside (+2.8 m height)
    let candidates: Vec<(usize, DVec3)> = (0..route.len())
        .step_by(15)
        .flat_map(|i| {
            let prev = route[i.saturating_sub(1)].pos;
            let next = route[(i + 1).min(route.len() - 1)].pos;
            let dir = (next - prev).truncate().normalize_or(glam::DVec2::X);
            let right = glam::DVec2::new(dir.y, -dir.x);
            let base = route[i].pos;
            [-1.0f64, 1.0f64].into_iter().map(move |side| {
                let xy = base.truncate() + right * (side * 6.5);
                let z = sample_occ(xy.x, xy.y).max(base.z) + 2.8;
                (i, DVec3::new(xy.x, xy.y, z))
            })
        })
        .collect();

    // Score visible run lengths in parallel
    let runs: Vec<(usize, usize, DVec3)> = candidates
        .into_par_iter()
        .map(|(anchor, cam_pos)| {
            let mut start = anchor;
            while start > 0 && (route[anchor].s_m - route[start - 1].s_m) < 60.0 {
                if !has_los(cam_pos, route[start - 1].pos + DVec3::Z * 1.2) {
                    break;
                }
                start -= 1;
            }
            let mut end = anchor;
            while end + 1 < route.len() && (route[end + 1].s_m - route[start].s_m) < 110.0 {
                if !has_los(cam_pos, route[end + 1].pos + DVec3::Z * 1.2) {
                    break;
                }
                end += 1;
            }
            (start, end, cam_pos)
        })
        .collect();

    // Greedily cover the route from s=0 to end
    let mut cameras = Vec::new();
    let mut cursor = 0usize;
    while cursor + 1 < route.len() {
        let best = runs
            .iter()
            .filter(|&&(s, e, _)| s <= cursor && e > cursor)
            .max_by_key(|&&(_, e, _)| e);
        let (next_end, cam_pos) = if let Some(&(_, e, pos)) = best {
            (e, pos)
        } else {
            let fallback_end = (cursor + 40).min(route.len() - 1);
            let p = route[cursor].pos + DVec3::new(0.0, 0.0, 4.0);
            (fallback_end, p)
        };
        let span_m = (route[next_end].s_m - route[cursor].s_m).max(1.0);
        let focal = (35.0 + span_m * 0.45).clamp(28.0, 120.0);
        cameras.push(ReplayCamera {
            index: cameras.len(),
            pos_m: cam_pos.to_array(),
            start_s_m: route[cursor].s_m,
            end_s_m: route[next_end].s_m,
            focal_length_mm: focal,
        });
        if next_end <= cursor {
            break;
        }
        cursor = next_end;
    }
    cameras
}
