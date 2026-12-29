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

/// Stamp tree trunk/canopy and large prop world AABBs (`(min_m, max_m)`) into a 2 m occlusion
/// heightfield so [`plan_replay_cameras`] avoids placing cameras inside roadside trees or
/// behind buildings/barriers.
pub fn stamp_obstacles_into_occlusion_grid(
    occlusion_grid: &mut [f32],
    grid_w: usize,
    grid_h: usize,
    origin_xy: [f64; 2],
    cell_m: f64,
    obstacles_aabb_m: &[([f64; 3], [f64; 3])],
) {
    if cell_m <= 0.0 || occlusion_grid.len() < grid_w * grid_h {
        return;
    }
    for &(min_m, max_m) in obstacles_aabb_m {
        if !min_m[2].is_finite() || !max_m[2].is_finite() || max_m[2] <= min_m[2] {
            continue;
        }
        let gx0 = ((min_m[0] - origin_xy[0]) / cell_m).floor() as isize;
        let gx1 = ((max_m[0] - origin_xy[0]) / cell_m).ceil() as isize;
        let gy0 = ((min_m[1] - origin_xy[1]) / cell_m).floor() as isize;
        let gy1 = ((max_m[1] - origin_xy[1]) / cell_m).ceil() as isize;
        let z_top = max_m[2] as f32;
        for gy in gy0.max(0)..=gy1.min(grid_h as isize - 1) {
            for gx in gx0.max(0)..=gx1.min(grid_w as isize - 1) {
                let idx = (gy as usize) * grid_w + (gx as usize);
                if z_top > occlusion_grid[idx] {
                    occlusion_grid[idx] = z_top;
                }
            }
        }
    }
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
            [-1.0f64, 1.0f64].into_iter().filter_map(move |side| {
                let xy = base.truncate() + right * (side * 6.5);
                let occ = sample_occ(xy.x, xy.y);
                // Reject candidate sites sitting inside tall stamped tree canopies or buildings.
                if occ > base.z + 3.2 {
                    return None;
                }
                let z = occ.max(base.z) + 2.8;
                Some((i, DVec3::new(xy.x, xy.y, z)))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamped_tree_obstacle_blocks_camera_side_and_keeps_clear_sightline() {
        let route: Vec<RoutePoint> = (0..=40)
            .map(|i| RoutePoint {
                s_m: f64::from(i) * 2.0,
                pos: DVec3::new(f64::from(i) * 2.0, 0.0, 0.0),
            })
            .collect();
        let (w, h) = (64usize, 64usize);
        let origin = [-20.0, -64.0];
        let mut grid = vec![0.0f32; w * h];
        // Stamp a dense 10 m tree wall along the right side (`y = -10..-4 m`) so cameras pick the clear left side (`y > 0`).
        stamp_obstacles_into_occlusion_grid(
            &mut grid,
            w,
            h,
            origin,
            2.0,
            &[([-4.0, -10.0, 0.0], [90.0, -4.0, 10.0])],
        );
        let cams = plan_replay_cameras(&route, &grid, w, h, origin, 2.0);
        assert!(!cams.is_empty());
        assert!(
            cams.iter().all(|c| c.pos_m[1] > 0.0),
            "all cameras must avoid the stamped right-side tree wall: {cams:?}"
        );
    }
}
