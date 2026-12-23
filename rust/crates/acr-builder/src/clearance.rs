use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use wrcg_formats::route::{RoutePoint, project_on_polyline};

/// Half-width of the 2.1 m driving safety corridor (`wr_route_clearance.py`).
pub const CORRIDOR_HALF_WIDTH_M: f64 = 1.05;
pub const CAR_BODY_MIN_Z_M: f64 = 0.25;
pub const CAR_BODY_MAX_Z_M: f64 = 1.85;

#[derive(Debug, Clone)]
pub struct ClearanceCandidate {
    pub source_path: String,
    pub psi: String,
    pub bbox_min: DVec3,
    pub bbox_max: DVec3,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearanceReport {
    pub enabled: bool,
    pub excluded_paths: Vec<String>,
    pub kept_override_paths: Vec<String>,
}

/// Port of `_internal/wr_route_clearance.py`:
/// Checks parked vehicles and `BARRIER_CROWD` portable fences against the 2.1 m driving corridor
/// at car-body height, respecting `route_clearance_keep_paths`.
pub fn evaluate_route_clearance(
    enabled: bool,
    route: &[RoutePoint],
    candidates: &[ClearanceCandidate],
    keep_paths: &[String],
) -> ClearanceReport {
    if !enabled || route.is_empty() {
        return ClearanceReport {
            enabled,
            excluded_paths: Vec::new(),
            kept_override_paths: Vec::new(),
        };
    }

    let keep_set: HashSet<&str> = keep_paths.iter().map(String::as_str).collect();
    let mut excluded_paths = Vec::new();
    let mut kept_override_paths = Vec::new();

    for cand in candidates {
        let psi_up = cand.psi.to_ascii_uppercase();
        let is_target = psi_up.contains("/VEHICLES/") || psi_up.contains("BARRIER_CROWD");
        if !is_target {
            continue;
        }
        let center = (cand.bbox_min + cand.bbox_max) * 0.5;
        let half = (cand.bbox_max - cand.bbox_min) * 0.5;
        let (perp_m, s_m) = project_on_polyline(route, center);

        // Find approximate road Z at s_m
        let road_z = route
            .iter()
            .min_by(|a, b| (a.s_m - s_m).abs().total_cmp(&(b.s_m - s_m).abs()))
            .map_or(center.z, |p| p.pos.z);

        let horiz_radius = half.x.hypot(half.y);
        let z_overlaps = cand.bbox_max.z >= road_z + CAR_BODY_MIN_Z_M
            && cand.bbox_min.z <= road_z + CAR_BODY_MAX_Z_M;
        let xy_overlaps = (perp_m - horiz_radius) < CORRIDOR_HALF_WIDTH_M;

        if xy_overlaps && z_overlaps {
            if keep_set.contains(cand.source_path.as_str()) {
                kept_override_paths.push(cand.source_path.clone());
            } else {
                excluded_paths.push(cand.source_path.clone());
            }
        }
    }

    excluded_paths.sort();
    excluded_paths.dedup();
    kept_override_paths.sort();
    kept_override_paths.dedup();

    ClearanceReport {
        enabled,
        excluded_paths,
        kept_override_paths,
    }
}
