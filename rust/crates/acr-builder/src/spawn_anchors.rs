//! Map-universal spawn-target & spine-anchor resolver querying emitted `BakedData` collision.
//!
//! Eliminates underground `ServiceParkTargetPoint` / `BC_RefuelZoneTargetPoint_C` / start-line
//! spawns on downhill or curved stages by raycasting all 4 wheel footprints + center against the
//! actual emitted drivable `BakedData` triangles (DM Y-up frame, upward normal `n.y > 0.5`),
//! checking a generous car clearance OBB against wall/guardrail/tree/prop mesh & simple colliders,
//! and enforcing safe positive `+Z` drop clearance (`+0.65 m` for Service Park, `+0.15 m` for
//! start/end target points and triggers).

use anyhow::Result;
use glam::{DMat3, DVec3};
use ue_asset::umap::{LIMBO_PLANE_ACTOR_NAME, LIMBO_PLANE_PHYSMAT_NAME, StageSpineAnchors};
use wrcg_formats::route::RoutePoint;

use crate::bakeddata::{
    BakedCollisionBuilder, BakedDataUexp, SimpleBoxCollider, SimpleCapsuleCollider,
    SimpleSphereCollider, catalog_package_path,
};
use crate::prop_cook::ue_rotator_deg_to_mat3;

/// Half-extent (`m`) of stock ACR 0.7's `30 m × 30 m` `SM_LimboPlane` staging floor pad.
pub const LIMBO_PLANE_HALF_EXTENT_M: f32 = 15.0;

/// Emit an upward-facing `30 m × 30 m` `PM_SurfaceConcrete` `SM_LimboPlane` collision quad
/// directly into `BakedData` at `(0.0, 0.0, limbo_plane_z_m)` so `dmphysics` `Car::forcePosition`
/// hits it when spawning at `AcrTargetPoint` (preventing the `forceFlatPlane` jump to `Z=+52.3 cm`).
///
/// Must bypass `TerrainCollisionCorridor` and off-world prop Z filtering.
pub fn add_limbo_plane_collision(
    builder: &mut BakedCollisionBuilder,
    limbo_plane_z_m: f32,
) -> Result<usize> {
    let h = LIMBO_PLANE_HALF_EXTENT_M;
    let z = limbo_plane_z_m;
    let owner = format!("PersistentLevel.{LIMBO_PLANE_ACTOR_NAME}");
    // UE5 Z-up CCW quad -> `ue_z_up_to_dm_y_up` `[x, z, -y]` yields DM `normal = (0, +1, 0)`.
    builder.add_ue_mesh(
        owner,
        &[[-h, -h, z], [h, -h, z], [h, h, z], [-h, h, z]],
        vec![0, 1, 2, 0, 2, 3],
        LIMBO_PLANE_PHYSMAT_NAME,
        false,
    )
}

/// Height clearance (`m`) above the highest of the 5 footprint ground hits for `ServiceParkTargetPoint`
/// and `BC_RefuelZoneTargetPoint_C` (matches stock `WalesS4` `+0.92 m` drop-in pad convention while
/// staying well inside any nearby gantry/tent ceiling).
pub const SERVICE_PARK_Z_CLEARANCE_M: f64 = 0.65;
/// Minimum height clearance (`m`) above the highest of the 5 footprint ground hits for start/end
/// target points and sequence trigger boxes (`BC_StartSequenceTrigger_C` half-height is `0.40 m`).
pub const START_END_Z_CLEARANCE_M: f64 = 0.15;
/// Longitudinal half-wheelbase (`m`) used for the 4-wheel footprint ground-hit probes.
pub const CAR_WHEEL_HALF_LONG_M: f64 = 1.8;
/// Lateral half-track (`m`) used for the 4-wheel footprint ground-hit probes.
pub const CAR_WHEEL_HALF_LAT_M: f64 = 0.95;
/// Car clearance OBB longitudinal half-extent (`m`).
pub const CAR_CLEARANCE_HALF_LONG_M: f64 = 2.7;
/// Car clearance OBB lateral half-extent (`m`).
pub const CAR_CLEARANCE_HALF_LAT_M: f64 = 1.6;
/// Lower bound of the car clearance OBB relative to `max(footprint ground_z)` (`m`).
pub const CAR_CLEARANCE_Z_MIN_M: f64 = 0.15;
/// Upper bound of the car clearance OBB relative to `max(footprint ground_z)` (`m`).
pub const CAR_CLEARANCE_Z_MAX_M: f64 = 2.0;

const FOOTPRINT_LOCAL_M: [[f64; 2]; 5] = [
    [0.0, 0.0],
    [CAR_WHEEL_HALF_LONG_M, -CAR_WHEEL_HALF_LAT_M],
    [CAR_WHEEL_HALF_LONG_M, CAR_WHEEL_HALF_LAT_M],
    [-CAR_WHEEL_HALF_LONG_M, -CAR_WHEEL_HALF_LAT_M],
    [-CAR_WHEEL_HALF_LONG_M, CAR_WHEEL_HALF_LAT_M],
];

const LOCAL_QUERY_RADIUS_M: f64 = 100.0;
const RAYCAST_MIN_DZ_M: f64 = -15.0;
const RAYCAST_MAX_DZ_M: f64 = 10.0;
const MIN_UPWARD_NORMAL_Y: f64 = 0.5;
const BEHIND_CANDIDATE_OFFSETS_M: &[f64] = &[18.0, 14.0, 10.0, 22.0, 26.0, 8.0];
const FORWARD_FALLBACK_OFFSETS_M: &[f64] = &[4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 30.0];
const TRACE_STEP_M: f64 = 2.0;
const MAX_TRACE_BACK_M: f64 = 26.0;

/// Start and finish poses (UE5 Z-up cm, heading yaw degrees) matching `GameplayStageData`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageEndpoints {
    pub start_location_cm: [f64; 3],
    pub start_yaw_deg: f64,
    pub end_location_cm: [f64; 3],
    pub end_yaw_deg: f64,
}

/// Complete resolved spawn-target & trigger Z anchors derived from emitted `BakedData`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedStageAnchors {
    pub spine: StageSpineAnchors,
    pub start_trigger_z_cm: f64,
    pub end_trigger_z_cm: f64,
    /// Signed offset along road direction (`< 0` = behind start, `> 0` = forward fallback).
    pub service_park_selected_offset_m: f64,
    /// True if all 5 footprint probes under `ServiceParkTargetPoint` hit `Road` collision.
    pub service_park_on_road: bool,
    /// True if `ServiceParkTargetPoint` passed both 5-point ground hit and obstacle clearance.
    pub service_park_clearance_ok: bool,
    /// Ground lift (`m`) applied relative to raw `start_location_cm[2]` (`service_park.z - start.z`).
    pub service_park_dz_from_raw_start_m: f64,
}

#[derive(Debug, Clone, Copy)]
struct DrivableTri {
    /// Vertices in UE5 Z-up meters (`[dm_x, dm_z, dm_y]`).
    p: [DVec3; 3],
    min_xy: [f64; 2],
    max_xy: [f64; 2],
    min_z: f64,
    max_z: f64,
    is_road: bool,
}

#[derive(Debug, Clone, Copy)]
struct ObstacleTri {
    /// Vertices in UE5 Z-up meters (`[dm_x, dm_z, dm_y]`).
    p: [DVec3; 3],
    min: DVec3,
    max: DVec3,
}

#[derive(Debug, Clone, Copy)]
struct OrientedBox {
    center: DVec3,
    /// Columns are local X, Y, Z unit axes in UE5 Z-up world space.
    axes: DMat3,
    half_extents: DVec3,
}

#[derive(Debug, Clone, Copy)]
struct WorldCapsule {
    a: DVec3,
    b: DVec3,
    radius: f64,
}

#[derive(Debug, Clone, Copy)]
struct WorldSphere {
    center: DVec3,
    radius: f64,
}

struct LocalCollisionQuery {
    drivable: Vec<DrivableTri>,
    obstacle_tris: Vec<ObstacleTri>,
    boxes: Vec<OrientedBox>,
    capsules: Vec<WorldCapsule>,
    spheres: Vec<WorldSphere>,
}

#[derive(Debug, Clone, Copy)]
struct FootprintHit {
    max_z: f64,
    min_z: f64,
    all_road: bool,
    road_hits: usize,
}

#[derive(Debug, Clone, Copy)]
struct CandidatePose {
    xy_m: [f64; 2],
    ref_z_m: f64,
    yaw_deg: f64,
    signed_offset_m: f64,
    followed_road: bool,
}

#[derive(Debug, Clone, Copy)]
struct ScoredCandidate {
    pose: CandidatePose,
    hit: FootprintHit,
    clear: bool,
    score: f64,
}

/// Resolve all stage spine anchors and start/end trigger elevations against the actual emitted
/// `BakedData` collision geometry.
#[must_use]
pub fn resolve_stage_anchors(
    baked: &BakedDataUexp,
    route: &[RoutePoint],
    shift_m: [f32; 3],
    endpoints: StageEndpoints,
) -> ResolvedStageAnchors {
    let start_m = cm_to_m(endpoints.start_location_cm);
    let end_m = cm_to_m(endpoints.end_location_cm);
    let query = LocalCollisionQuery::from_baked_data(baked, [start_m, end_m], LOCAL_QUERY_RADIUS_M);

    let start_hit = query.sample_footprint(
        [start_m[0], start_m[1]],
        endpoints.start_yaw_deg,
        start_m[2],
    );
    let start_z_m = start_hit.map_or(start_m[2], |h| {
        h.max_z.max(start_m[2]) + START_END_Z_CLEARANCE_M
    });
    let resolved_start_cm = [
        endpoints.start_location_cm[0],
        endpoints.start_location_cm[1],
        start_z_m * 100.0,
    ];

    let end_hit = query.sample_footprint([end_m[0], end_m[1]], endpoints.end_yaw_deg, end_m[2]);
    let end_z_m = end_hit.map_or(end_m[2], |h| {
        h.max_z.max(end_m[2]) + START_END_Z_CLEARANCE_M
    });

    let mut candidates =
        build_behind_road_trace_candidates(&query, start_m, endpoints.start_yaw_deg);
    append_straight_behind_candidates(&mut candidates, start_m, endpoints.start_yaw_deg);
    append_forward_route_candidates(&mut candidates, route, shift_m, start_m);

    let mut best: Option<ScoredCandidate> = None;
    for pose in candidates {
        let Some(hit) = query.sample_footprint(pose.xy_m, pose.yaw_deg, pose.ref_z_m) else {
            continue;
        };
        let clear = query.is_car_footprint_clear(pose.xy_m, pose.yaw_deg, hit.max_z);
        let score = score_candidate(pose, hit, clear, endpoints.start_yaw_deg);
        let cand = ScoredCandidate {
            pose,
            hit,
            clear,
            score,
        };
        if best.is_none_or(|b| cand.score > b.score) {
            best = Some(cand);
        }
    }

    let (sp_loc_cm, sp_yaw_deg, selected_offset_m, on_road, clearance_ok) =
        if let Some(chosen) = best {
            let z_m = chosen.hit.max_z + SERVICE_PARK_Z_CLEARANCE_M;
            (
                [
                    chosen.pose.xy_m[0] * 100.0,
                    chosen.pose.xy_m[1] * 100.0,
                    z_m * 100.0,
                ],
                chosen.pose.yaw_deg,
                chosen.pose.signed_offset_m,
                chosen.hit.all_road,
                chosen.clear,
            )
        } else {
            let yaw_rad = endpoints.start_yaw_deg.to_radians();
            let fx = start_m[0] - yaw_rad.cos() * 20.0;
            let fy = start_m[1] - yaw_rad.sin() * 20.0;
            let z_m = start_m[2] + SERVICE_PARK_Z_CLEARANCE_M;
            (
                [fx * 100.0, fy * 100.0, z_m * 100.0],
                endpoints.start_yaw_deg,
                -20.0,
                false,
                false,
            )
        };

    ResolvedStageAnchors {
        spine: StageSpineAnchors {
            start_location_cm: resolved_start_cm,
            start_yaw_deg: endpoints.start_yaw_deg,
            service_park_location_cm: sp_loc_cm,
            service_park_yaw_deg: sp_yaw_deg,
            refuel_zone_location_cm: sp_loc_cm,
            refuel_zone_yaw_deg: sp_yaw_deg,
        },
        start_trigger_z_cm: start_z_m * 100.0,
        end_trigger_z_cm: end_z_m * 100.0,
        service_park_selected_offset_m: selected_offset_m,
        service_park_on_road: on_road,
        service_park_clearance_ok: clearance_ok,
        service_park_dz_from_raw_start_m: sp_loc_cm[2] / 100.0 - start_m[2],
    }
}

fn score_candidate(pose: CandidatePose, hit: FootprintHit, clear: bool, start_yaw_deg: f64) -> f64 {
    let mut score = 0.0;
    if clear {
        score += 1_000.0;
    }
    if pose.signed_offset_m < 0.0 {
        // Prefer official behind-start Service Park placement over forward stage fallback.
        score += 300.0;
        let ideal_dist_err = (pose.signed_offset_m + 18.0).abs();
        score -= ideal_dist_err * 2.5;
    } else {
        // Among forward fallbacks, stay close to the start line.
        score -= pose.signed_offset_m * 1.5;
    }
    if hit.all_road {
        score += 200.0;
    } else {
        score += (hit.road_hits as f64) * 20.0;
    }
    if pose.followed_road {
        score += 15.0;
    }
    let grade_span = (hit.max_z - hit.min_z).max(0.0);
    score -= grade_span * 15.0;
    let yaw_delta = angle_diff_deg(pose.yaw_deg, start_yaw_deg).abs();
    score -= yaw_delta * 0.2;
    score
}

fn build_behind_road_trace_candidates(
    query: &LocalCollisionQuery,
    start_m: [f64; 3],
    start_yaw_deg: f64,
) -> Vec<CandidatePose> {
    let mut out = Vec::new();
    let mut cur_xy = [start_m[0], start_m[1]];
    let mut cur_z = start_m[2];
    let mut cur_yaw = start_yaw_deg;
    let mut dist = 0.0;
    let mut traced: Vec<(f64, [f64; 2], f64, f64)> = Vec::new();

    while dist + TRACE_STEP_M <= MAX_TRACE_BACK_M + 1e-6 {
        let yaw_rad = cur_yaw.to_radians();
        let fwd = [yaw_rad.cos(), yaw_rad.sin()];
        let right = [-yaw_rad.sin(), yaw_rad.cos()];
        let pred = [
            cur_xy[0] - fwd[0] * TRACE_STEP_M,
            cur_xy[1] - fwd[1] * TRACE_STEP_M,
        ];

        // Probe laterally across the predicted cross-section for road hits to follow curved roads.
        let mut road_sum_lat = 0.0;
        let mut road_sum_z = 0.0;
        let mut road_count = 0usize;
        for step in -9..=9 {
            let lat = f64::from(step) * 0.5;
            let px = pred[0] + right[0] * lat;
            let py = pred[1] + right[1] * lat;
            if let Some((z, true)) = query.raycast_highest_drivable(px, py, cur_z) {
                road_sum_lat += lat;
                road_sum_z += z;
                road_count += 1;
            }
        }
        if road_count == 0 {
            break;
        }
        let avg_lat = (road_sum_lat / (road_count as f64)).clamp(-2.5, 2.5);
        let next_xy = [pred[0] + right[0] * avg_lat, pred[1] + right[1] * avg_lat];
        let next_z = road_sum_z / (road_count as f64);
        let back_dx = cur_xy[0] - next_xy[0];
        let back_dy = cur_xy[1] - next_xy[1];
        if back_dx.hypot(back_dy) > 0.25 {
            cur_yaw = back_dy.atan2(back_dx).to_degrees();
        }
        dist += TRACE_STEP_M;
        cur_xy = next_xy;
        cur_z = next_z;
        traced.push((dist, cur_xy, cur_z, cur_yaw));
    }

    for &target_d in BEHIND_CANDIDATE_OFFSETS_M {
        if let Some(&(_, xy, z, yaw)) = traced
            .iter()
            .find(|(d, _, _, _)| (*d - target_d).abs() < 0.5)
        {
            out.push(CandidatePose {
                xy_m: xy,
                ref_z_m: z,
                yaw_deg: yaw,
                signed_offset_m: -target_d,
                followed_road: true,
            });
        }
    }
    out
}

fn append_straight_behind_candidates(
    out: &mut Vec<CandidatePose>,
    start_m: [f64; 3],
    start_yaw_deg: f64,
) {
    let yaw_rad = start_yaw_deg.to_radians();
    let fx = yaw_rad.cos();
    let fy = yaw_rad.sin();
    for &d in BEHIND_CANDIDATE_OFFSETS_M {
        out.push(CandidatePose {
            xy_m: [start_m[0] - fx * d, start_m[1] - fy * d],
            ref_z_m: start_m[2],
            yaw_deg: start_yaw_deg,
            signed_offset_m: -d,
            followed_road: false,
        });
    }
}

fn append_forward_route_candidates(
    out: &mut Vec<CandidatePose>,
    route: &[RoutePoint],
    shift_m: [f32; 3],
    start_m: [f64; 3],
) {
    if route.len() < 2 {
        return;
    }
    let s0 = route[0].s_m;
    for &offset_m in FORWARD_FALLBACK_OFFSETS_M {
        let target_s = s0 + offset_m;
        if let Some((pos, yaw_deg)) = sample_route_ue_m(route, shift_m, target_s)
            && (pos[0] - start_m[0]).hypot(pos[1] - start_m[1]) >= 2.0
        {
            out.push(CandidatePose {
                xy_m: [pos[0], pos[1]],
                ref_z_m: pos[2],
                yaw_deg,
                signed_offset_m: offset_m,
                followed_road: true,
            });
        }
    }
}

fn sample_route_ue_m(
    route: &[RoutePoint],
    shift_m: [f32; 3],
    target_s: f64,
) -> Option<([f64; 3], f64)> {
    let to_ue = |p: DVec3| {
        [
            p.x - f64::from(shift_m[0]),
            -(p.y - f64::from(shift_m[1])),
            p.z - f64::from(shift_m[2]),
        ]
    };
    let last = route.last()?;
    if target_s > last.s_m {
        return None;
    }
    for w in route.windows(2) {
        if w[1].s_m < target_s {
            continue;
        }
        let span = (w[1].s_m - w[0].s_m).max(1e-6);
        let t = ((target_s - w[0].s_m) / span).clamp(0.0, 1.0);
        let a = to_ue(w[0].pos);
        let b = to_ue(w[1].pos);
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        if dx.hypot(dy) < 1e-4 {
            continue;
        }
        return Some((
            [a[0] + dx * t, a[1] + dy * t, a[2] + (b[2] - a[2]) * t],
            dy.atan2(dx).to_degrees(),
        ));
    }
    None
}

impl LocalCollisionQuery {
    fn from_baked_data(baked: &BakedDataUexp, centers: [[f64; 3]; 2], radius_m: f64) -> Self {
        let mut drivable = Vec::new();
        let mut obstacle_tris = Vec::new();
        let mut boxes = Vec::new();
        let mut capsules = Vec::new();
        let mut spheres = Vec::new();
        let r2 = radius_m * radius_m;
        let near_any = |x: f64, y: f64| -> bool {
            centers.iter().any(|c| {
                let dx = x - c[0];
                let dy = y - c[1];
                dx * dx + dy * dy <= r2
            })
        };

        for mesh in &baked.meshes {
            let is_obstacle = is_obstacle_mesh(mesh.phys_material_import, &mesh.owner_sub_path);
            let is_road = mesh.owner_sub_path.contains("Road");
            let n_verts = mesh.positions.len() / 3;
            for tri in mesh.indices.as_chunks::<3>().0 {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts {
                    continue;
                }
                let dm = [
                    dm_vert(&mesh.positions, i0),
                    dm_vert(&mesh.positions, i1),
                    dm_vert(&mesh.positions, i2),
                ];
                let p = [
                    DVec3::new(dm[0].x, dm[0].z, dm[0].y),
                    DVec3::new(dm[1].x, dm[1].z, dm[1].y),
                    DVec3::new(dm[2].x, dm[2].z, dm[2].y),
                ];
                if !p.iter().any(|v| near_any(v.x, v.y)) {
                    continue;
                }
                if is_obstacle {
                    let min = p[0].min(p[1]).min(p[2]);
                    let max = p[0].max(p[1]).max(p[2]);
                    obstacle_tris.push(ObstacleTri { p, min, max });
                    continue;
                }
                // Check upward-facing normal in Kunos DM right-handed Y-up frame (`+Y` up).
                let dm_normal = (dm[1] - dm[0]).cross(dm[2] - dm[0]);
                let len = dm_normal.length();
                if len <= 1e-6 || (dm_normal.y / len) <= MIN_UPWARD_NORMAL_Y {
                    continue;
                }
                let min_xy = [
                    p[0].x.min(p[1].x).min(p[2].x),
                    p[0].y.min(p[1].y).min(p[2].y),
                ];
                let max_xy = [
                    p[0].x.max(p[1].x).max(p[2].x),
                    p[0].y.max(p[1].y).max(p[2].y),
                ];
                let min_z = p[0].z.min(p[1].z).min(p[2].z);
                let max_z = p[0].z.max(p[1].z).max(p[2].z);
                drivable.push(DrivableTri {
                    p,
                    min_xy,
                    max_xy,
                    min_z,
                    max_z,
                    is_road,
                });
            }
        }

        for simple in &baked.simple_colliders {
            for b in &simple.boxes {
                let c_m = cm_to_m(b.center);
                if near_any(c_m[0], c_m[1]) {
                    boxes.push(oriented_box_from_simple(b));
                }
            }
            for c in &simple.capsules {
                let c_m = cm_to_m(c.center);
                if near_any(c_m[0], c_m[1]) {
                    capsules.push(world_capsule_from_simple(c));
                }
            }
            for s in &simple.spheres {
                let c_m = cm_to_m(s.center);
                if near_any(c_m[0], c_m[1]) {
                    spheres.push(world_sphere_from_simple(s));
                }
            }
        }

        Self {
            drivable,
            obstacle_tris,
            boxes,
            capsules,
            spheres,
        }
    }

    fn raycast_highest_drivable(&self, x: f64, y: f64, ref_z: f64) -> Option<(f64, bool)> {
        let z_min = ref_z + RAYCAST_MIN_DZ_M;
        let z_max = ref_z + RAYCAST_MAX_DZ_M;
        let mut best: Option<(f64, bool)> = None;
        for tri in &self.drivable {
            if x < tri.min_xy[0] - 1e-6
                || x > tri.max_xy[0] + 1e-6
                || y < tri.min_xy[1] - 1e-6
                || y > tri.max_xy[1] + 1e-6
                || tri.max_z < z_min
                || tri.min_z > z_max
            {
                continue;
            }
            let Some(z) = barycentric_z(tri.p[0], tri.p[1], tri.p[2], x, y) else {
                continue;
            };
            if z < z_min || z > z_max {
                continue;
            }
            let replace = match best {
                None => true,
                Some((bz, b_road)) => {
                    z > bz + 0.02 || (tri.is_road && !b_road && (z - bz).abs() <= 0.15)
                }
            };
            if replace {
                best = Some((z, tri.is_road));
            }
        }
        best
    }

    fn sample_footprint(&self, xy_m: [f64; 2], yaw_deg: f64, ref_z: f64) -> Option<FootprintHit> {
        let yaw_rad = yaw_deg.to_radians();
        let fwd = [yaw_rad.cos(), yaw_rad.sin()];
        let right = [-yaw_rad.sin(), yaw_rad.cos()];
        let mut max_z = f64::NEG_INFINITY;
        let mut min_z = f64::INFINITY;
        let mut road_hits = 0usize;
        for [lx, ly] in FOOTPRINT_LOCAL_M {
            let px = xy_m[0] + fwd[0] * lx + right[0] * ly;
            let py = xy_m[1] + fwd[1] * lx + right[1] * ly;
            let (z, is_road) = self.raycast_highest_drivable(px, py, ref_z)?;
            max_z = max_z.max(z);
            min_z = min_z.min(z);
            if is_road {
                road_hits += 1;
            }
        }
        Some(FootprintHit {
            max_z,
            min_z,
            all_road: road_hits == FOOTPRINT_LOCAL_M.len(),
            road_hits,
        })
    }

    fn is_car_footprint_clear(&self, xy_m: [f64; 2], yaw_deg: f64, ground_z: f64) -> bool {
        let z_center = ground_z + f64::midpoint(CAR_CLEARANCE_Z_MIN_M, CAR_CLEARANCE_Z_MAX_M);
        let z_half = (CAR_CLEARANCE_Z_MAX_M - CAR_CLEARANCE_Z_MIN_M) * 0.5;
        let car_box = OrientedBox {
            center: DVec3::new(xy_m[0], xy_m[1], z_center),
            axes: ue_rotator_deg_to_mat3([0.0, yaw_deg, 0.0]),
            half_extents: DVec3::new(CAR_CLEARANCE_HALF_LONG_M, CAR_CLEARANCE_HALF_LAT_M, z_half),
        };
        let inv_axes = car_box.axes.transpose();

        for tri in &self.obstacle_tris {
            if !aabb_overlaps_point_cloud(car_box, tri.min, tri.max) {
                continue;
            }
            let local_tri = [
                inv_axes * (tri.p[0] - car_box.center),
                inv_axes * (tri.p[1] - car_box.center),
                inv_axes * (tri.p[2] - car_box.center),
            ];
            if triangle_intersects_aabb(local_tri, car_box.half_extents) {
                return false;
            }
        }
        for b in &self.boxes {
            if obb_intersects_obb(car_box, *b) {
                return false;
            }
        }
        for c in &self.capsules {
            let la = inv_axes * (c.a - car_box.center);
            let lb = inv_axes * (c.b - car_box.center);
            if segment_intersects_expanded_aabb(la, lb, car_box.half_extents, c.radius) {
                return false;
            }
        }
        for s in &self.spheres {
            let ls = inv_axes * (s.center - car_box.center);
            let clamped = ls.clamp(-car_box.half_extents, car_box.half_extents);
            if ls.distance_squared(clamped) <= s.radius * s.radius {
                return false;
            }
        }
        true
    }
}

fn is_obstacle_mesh(phys_material_import: i32, owner_sub_path: &str) -> bool {
    if owner_sub_path.contains("TreeTrunks") {
        return true;
    }
    let idx = -(phys_material_import + 3);
    if idx < 0 {
        return false;
    }
    let Some(path) = catalog_package_path(idx as usize) else {
        return false;
    };
    path.contains("PM_Wall") || path.contains("PM_DynamicHay") || path.contains("PM_WrcgWood")
}

fn dm_vert(positions: &[f32], idx: usize) -> DVec3 {
    let o = idx * 3;
    DVec3::new(
        f64::from(positions[o]),
        f64::from(positions[o + 1]),
        f64::from(positions[o + 2]),
    )
}

fn cm_to_m(v: [f64; 3]) -> [f64; 3] {
    [v[0] * 0.01, v[1] * 0.01, v[2] * 0.01]
}

fn angle_diff_deg(a: f64, b: f64) -> f64 {
    let mut d = (a - b) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d
}

fn oriented_box_from_simple(b: &SimpleBoxCollider) -> OrientedBox {
    OrientedBox {
        center: DVec3::from_array(cm_to_m(b.center)),
        axes: ue_rotator_deg_to_mat3(b.rotation),
        half_extents: DVec3::new(
            f64::from(b.x.abs()) * 0.005,
            f64::from(b.y.abs()) * 0.005,
            f64::from(b.z.abs()) * 0.005,
        ),
    }
}

fn world_capsule_from_simple(c: &SimpleCapsuleCollider) -> WorldCapsule {
    let center = DVec3::from_array(cm_to_m(c.center));
    let axes = ue_rotator_deg_to_mat3(c.rotation);
    let half_len = f64::from(c.length.abs()) * 0.005;
    let up = axes.z_axis * half_len;
    WorldCapsule {
        a: center - up,
        b: center + up,
        radius: f64::from(c.radius.abs()) * 0.01,
    }
}

fn world_sphere_from_simple(s: &SimpleSphereCollider) -> WorldSphere {
    WorldSphere {
        center: DVec3::from_array(cm_to_m(s.center)),
        radius: f64::from(s.radius.abs()) * 0.01,
    }
}

fn barycentric_z(a: DVec3, b: DVec3, c: DVec3, x: f64, y: f64) -> Option<f64> {
    let v0x = b.x - a.x;
    let v0y = b.y - a.y;
    let v1x = c.x - a.x;
    let v1y = c.y - a.y;
    let denom = v0x * v1y - v1x * v0y;
    if denom.abs() < 1e-10 {
        return None;
    }
    let inv = 1.0 / denom;
    let dx = x - a.x;
    let dy = y - a.y;
    let u = (dx * v1y - v1x * dy) * inv;
    let v = (v0x * dy - dx * v0y) * inv;
    let eps = 1e-5;
    if u >= -eps && v >= -eps && u + v <= 1.0 + eps {
        Some(a.z + u * (b.z - a.z) + v * (c.z - a.z))
    } else {
        None
    }
}

fn aabb_overlaps_point_cloud(obb: OrientedBox, tri_min: DVec3, tri_max: DVec3) -> bool {
    let r = obb.half_extents.length();
    tri_max.x >= obb.center.x - r
        && tri_min.x <= obb.center.x + r
        && tri_max.y >= obb.center.y - r
        && tri_min.y <= obb.center.y + r
        && tri_max.z >= obb.center.z - r
        && tri_min.z <= obb.center.z + r
}

fn triangle_intersects_aabb(t: [DVec3; 3], h: DVec3) -> bool {
    // 1. Box face axes (X, Y, Z)
    let t_min = t[0].min(t[1]).min(t[2]);
    let t_max = t[0].max(t[1]).max(t[2]);
    if t_min.x > h.x
        || t_max.x < -h.x
        || t_min.y > h.y
        || t_max.y < -h.y
        || t_min.z > h.z
        || t_max.z < -h.z
    {
        return false;
    }
    let edges = [t[1] - t[0], t[2] - t[1], t[0] - t[2]];
    // 2. Triangle normal axis
    let normal = edges[0].cross(t[2] - t[0]);
    if !axis_overlaps_tri_box(normal, t, h) {
        return false;
    }
    // 3. 9 edge x box-axis cross products
    for e in edges {
        for box_axis in [DVec3::X, DVec3::Y, DVec3::Z] {
            let axis = e.cross(box_axis);
            if axis.length_squared() > 1e-12 && !axis_overlaps_tri_box(axis, t, h) {
                return false;
            }
        }
    }
    true
}

fn axis_overlaps_tri_box(axis: DVec3, t: [DVec3; 3], h: DVec3) -> bool {
    let p0 = t[0].dot(axis);
    let p1 = t[1].dot(axis);
    let p2 = t[2].dot(axis);
    let r = h.x * axis.x.abs() + h.y * axis.y.abs() + h.z * axis.z.abs();
    let t_min = p0.min(p1).min(p2);
    let t_max = p0.max(p1).max(p2);
    t_min <= r && t_max >= -r
}

fn obb_intersects_obb(a: OrientedBox, b: OrientedBox) -> bool {
    let a_axes = [a.axes.x_axis, a.axes.y_axis, a.axes.z_axis];
    let b_axes = [b.axes.x_axis, b.axes.y_axis, b.axes.z_axis];
    let d = b.center - a.center;
    let project = |axis: DVec3, axes: [DVec3; 3], he: DVec3| {
        he.x * axis.dot(axes[0]).abs()
            + he.y * axis.dot(axes[1]).abs()
            + he.z * axis.dot(axes[2]).abs()
    };
    for axis in a_axes.into_iter().chain(b_axes) {
        let ra = project(axis, a_axes, a.half_extents);
        let rb = project(axis, b_axes, b.half_extents);
        if d.dot(axis).abs() > ra + rb {
            return false;
        }
    }
    for aa in a_axes {
        for ba in b_axes {
            let axis = aa.cross(ba);
            if axis.length_squared() <= 1e-12 {
                continue;
            }
            let ra = project(axis, a_axes, a.half_extents);
            let rb = project(axis, b_axes, b.half_extents);
            if d.dot(axis).abs() > ra + rb {
                return false;
            }
        }
    }
    true
}

fn segment_intersects_expanded_aabb(a: DVec3, b: DVec3, h: DVec3, radius: f64) -> bool {
    // Quick exact slab check against AABB expanded by radius, then refine with sampled segment points
    // against rounded-box distance so diagonal corner misses are accurate.
    let exp = h + DVec3::splat(radius);
    let d = b - a;
    let mut t_min = 0.0f64;
    let mut t_max = 1.0f64;
    for i in 0..3 {
        if d[i].abs() < 1e-9 {
            if a[i] < -exp[i] || a[i] > exp[i] {
                return false;
            }
        } else {
            let inv = 1.0 / d[i];
            let mut t1 = (-exp[i] - a[i]) * inv;
            let mut t2 = (exp[i] - a[i]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return false;
            }
        }
    }
    let r2 = radius * radius;
    for k in 0..=8 {
        let t = t_min + (t_max - t_min) * (f64::from(k) * 0.125);
        let p = a + d * t;
        let clamped = p.clamp(-h, h);
        if p.distance_squared(clamped) <= r2 {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bakeddata::{BakedCollisionBuilder, CollidersStride};
    use glam::DVec3;
    use ue_asset::umap::LIMBO_PLANE_PHYSMAT_PKG;

    fn add_wrcg_quad(
        builder: &mut BakedCollisionBuilder,
        owner: &str,
        physmat: &str,
        corners_wrcg: [[f32; 3]; 4],
    ) {
        builder
            .add_ue_mesh(owner, &corners_wrcg, vec![0, 1, 2, 0, 2, 3], physmat, false)
            .unwrap();
    }

    fn straight_route(len_m: usize, grade: f64) -> Vec<RoutePoint> {
        (0..=len_m)
            .map(|i| RoutePoint {
                s_m: i as f64,
                pos: DVec3::new(i as f64, 0.0, (i as f64) * grade),
            })
            .collect()
    }

    #[test]
    fn downhill_start_lifts_service_park_cleanly_above_all_four_wheels() {
        // 10% grade ascending along +X => going backwards (-X) drops, or wait:
        // JP_Japan: ground behind start (-20 m) is HIGHER (+1.84 m) than start (z = 0)!
        // So road Z slopes DOWN going forward (+X): z(x) = -0.10 * x.
        let mut builder = BakedCollisionBuilder::new();
        let grade = -0.10f32;
        add_wrcg_quad(
            &mut builder,
            "PersistentLevel.TestRoad_000",
            "PM_SurfaceTarmacSmooth",
            [
                [-35.0, -5.0, -35.0 * grade],
                [40.0, -5.0, 40.0 * grade],
                [40.0, 5.0, 40.0 * grade],
                [-35.0, 5.0, -35.0 * grade],
            ],
        );
        let baked = builder.build();
        let route = straight_route(40, f64::from(grade));
        let endpoints = StageEndpoints {
            start_location_cm: [0.0, 0.0, 0.0],
            start_yaw_deg: 0.0,
            end_location_cm: [4_000.0, 0.0, f64::from(40.0 * grade) * 100.0],
            end_yaw_deg: 0.0,
        };

        let resolved = resolve_stage_anchors(&baked, &route, [0.0; 3], endpoints);
        assert!(resolved.service_park_selected_offset_m < 0.0);
        assert!(resolved.service_park_on_road);
        assert!(resolved.service_park_clearance_ok);

        let sp_m = cm_to_m(resolved.spine.service_park_location_cm);
        let query =
            LocalCollisionQuery::from_baked_data(&baked, [sp_m, sp_m], LOCAL_QUERY_RADIUS_M);
        let sp_hit = query
            .sample_footprint(
                [sp_m[0], sp_m[1]],
                resolved.spine.service_park_yaw_deg,
                sp_m[2],
            )
            .expect("all 4 wheels + center must hit road below SP");
        assert!(
            sp_m[2] >= sp_hit.max_z + 0.50,
            "SP Z ({:.3}) must be >= max 4-wheel ground Z ({:.3}) + 0.50 m",
            sp_m[2],
            sp_hit.max_z
        );
        assert!(
            resolved.spine.start_location_cm[2] / 100.0 >= 0.10 + (CAR_WHEEL_HALF_LONG_M * 0.10),
            "Start Z must sit cleanly above the uphill rear wheels at start line"
        );
        assert!(resolved.spine.service_park_location_cm[2] > 200.0);
    }

    #[test]
    fn curved_behind_start_road_avoids_straight_back_guardrail_and_tree_box() {
        let mut builder = BakedCollisionBuilder::new();
        // Forward stage runs along +X from x = 0..40 m.
        add_wrcg_quad(
            &mut builder,
            "PersistentLevel.TestRoad_Fwd",
            "PM_SurfaceTarmacSmooth",
            [
                [-8.0, -4.5, 0.0],
                [40.0, -4.5, 0.0],
                [40.0, 4.5, 0.0],
                [-8.0, 4.5, 0.0],
            ],
        );
        // Behind start (x < 0), road curves cleanly toward WRCG -Y (UE +Y).
        add_wrcg_quad(
            &mut builder,
            "PersistentLevel.TestRoad_Curve",
            "PM_SurfaceTarmacSmooth",
            [
                [-26.0, -14.0, 0.0],
                [-4.0, -4.5, 0.0],
                [-4.0, 4.5, 0.0],
                [-26.0, -5.0, 0.0],
            ],
        );
        // Guardrail triangle wall right at straight-back (-20 m, y = 0)
        add_wrcg_quad(
            &mut builder,
            "PersistentLevel.Guardrail_001",
            "PM_WallMetalGuardrail",
            [
                [-22.0, -2.5, 0.0],
                [-18.0, -2.5, 0.0],
                [-18.0, 2.5, 1.5],
                [-22.0, 2.5, 1.5],
            ],
        );
        // TreeTrunks SimpleBoxCollider right at straight-back (-18 m, y = 0)
        builder
            .add_box_collider(
                "None",
                "PersistentLevel.TreeTrunks_001",
                "PM_WallWoodTreeTrunks",
                SimpleBoxCollider::from_half_extents(
                    [-1_800.0, 0.0, 100.0],
                    [0.0; 3],
                    [80.0, 80.0, 150.0],
                ),
            )
            .unwrap();

        let baked = builder.build();
        let route = straight_route(40, 0.0);
        let endpoints = StageEndpoints {
            start_location_cm: [0.0, 0.0, 0.0],
            start_yaw_deg: 0.0,
            end_location_cm: [4_000.0, 0.0, 0.0],
            end_yaw_deg: 0.0,
        };
        let resolved = resolve_stage_anchors(&baked, &route, [0.0; 3], endpoints);
        assert!(resolved.service_park_clearance_ok);
        assert!(resolved.service_park_on_road);
        let sp_m = cm_to_m(resolved.spine.service_park_location_cm);
        let query =
            LocalCollisionQuery::from_baked_data(&baked, [sp_m, sp_m], LOCAL_QUERY_RADIUS_M);
        let hit = query
            .sample_footprint(
                [sp_m[0], sp_m[1]],
                resolved.spine.service_park_yaw_deg,
                sp_m[2],
            )
            .unwrap();
        assert!(query.is_car_footprint_clear(
            [sp_m[0], sp_m[1]],
            resolved.spine.service_park_yaw_deg,
            hit.max_z
        ));
        // Must have deflected off y = 0 to follow the curve (or picked an unblocked spot).
        assert!(
            sp_m[0] < -8.0 && sp_m[1] > 1.0,
            "expected SP to follow curve onto clear road, got {sp_m:?}"
        );
    }

    #[test]
    fn flat_and_uphill_start_selects_behind_start_with_positive_clearance() {
        let mut builder = BakedCollisionBuilder::new();
        let grade = 0.02f32;
        add_wrcg_quad(
            &mut builder,
            "PersistentLevel.TestRoad_Flat",
            "PM_SurfaceTarmacSmooth",
            [
                [-35.0, -5.0, -35.0 * grade],
                [40.0, -5.0, 40.0 * grade],
                [40.0, 5.0, 40.0 * grade],
                [-35.0, 5.0, -35.0 * grade],
            ],
        );
        let baked = builder.build();
        let route = straight_route(40, f64::from(grade));
        let endpoints = StageEndpoints {
            start_location_cm: [0.0, 0.0, 0.0],
            start_yaw_deg: 0.0,
            end_location_cm: [4_000.0, 0.0, f64::from(40.0 * grade) * 100.0],
            end_yaw_deg: 0.0,
        };
        let resolved = resolve_stage_anchors(&baked, &route, [0.0; 3], endpoints);
        assert!((resolved.service_park_selected_offset_m - (-18.0)).abs() < 1e-6);
        assert!(resolved.service_park_on_road);
        assert!(resolved.service_park_clearance_ok);
        let sp_z_m = resolved.spine.service_park_location_cm[2] / 100.0;
        let expected_ground_z = -18.0 * f64::from(grade) + CAR_WHEEL_HALF_LONG_M * f64::from(grade);
        assert!((sp_z_m - (expected_ground_z + SERVICE_PARK_Z_CLEARANCE_M)).abs() < 0.02);
    }

    #[test]
    fn blocked_behind_start_falls_back_to_clear_forward_route_spot() {
        let mut builder = BakedCollisionBuilder::new();
        // Only forward road exists (no drivable behind-start road).
        add_wrcg_quad(
            &mut builder,
            "PersistentLevel.TestRoad_FwdOnly",
            "PM_SurfaceGravelHard",
            [
                [-3.0, -5.0, 0.0],
                [40.0, -5.0, 0.0],
                [40.0, 5.0, 0.0],
                [-3.0, 5.0, 0.0],
            ],
        );
        let baked = builder.build();
        let route = straight_route(40, 0.0);
        let endpoints = StageEndpoints {
            start_location_cm: [0.0, 0.0, 0.0],
            start_yaw_deg: 0.0,
            end_location_cm: [4_000.0, 0.0, 0.0],
            end_yaw_deg: 0.0,
        };
        let resolved = resolve_stage_anchors(&baked, &route, [0.0; 3], endpoints);
        assert!(resolved.service_park_selected_offset_m >= 4.0);
        assert!(resolved.service_park_on_road);
        assert!(resolved.service_park_clearance_ok);
        assert!(
            (resolved.spine.service_park_location_cm[2] / 100.0 - SERVICE_PARK_Z_CLEARANCE_M).abs()
                < 1e-3
        );
    }

    #[test]
    fn uphill_finish_lifts_end_trigger_above_highest_wheel_ground() {
        let mut builder = BakedCollisionBuilder::new();
        let grade = 0.08f32;
        add_wrcg_quad(
            &mut builder,
            "PersistentLevel.TestRoad_Finish",
            "PM_SurfaceTarmacSmooth",
            [
                [-10.0, -5.0, -10.0 * grade],
                [50.0, -5.0, 50.0 * grade],
                [50.0, 5.0, 50.0 * grade],
                [-10.0, 5.0, -10.0 * grade],
            ],
        );
        let baked = builder.build();
        let route = straight_route(40, f64::from(grade));
        let end_raw_z_cm = 4_000.0 * f64::from(grade);
        let endpoints = StageEndpoints {
            start_location_cm: [0.0, 0.0, 0.0],
            start_yaw_deg: 0.0,
            end_location_cm: [4_000.0, 0.0, end_raw_z_cm],
            end_yaw_deg: 0.0,
        };
        let resolved = resolve_stage_anchors(&baked, &route, [0.0; 3], endpoints);
        let max_wheel_z_m = 40.0 * f64::from(grade) + CAR_WHEEL_HALF_LONG_M * f64::from(grade);
        assert!(
            resolved.end_trigger_z_cm / 100.0 >= max_wheel_z_m + START_END_Z_CLEARANCE_M - 0.01
        );
    }

    #[test]
    fn limbo_plane_baked_collision_catches_center_and_all_four_force_position_corners() {
        let limbo_z_m = -2_000.0f32;
        let spawn_z_m = -1_997.0f64;
        let mut builder = BakedCollisionBuilder::new();
        // Include a stage road at z = 0 m to verify coalescing and non-interference across Z.
        add_wrcg_quad(
            &mut builder,
            "PersistentLevel.TestRoad_000",
            "PM_SurfaceTarmacSmooth",
            [
                [-35.0, -5.0, 0.0],
                [40.0, -5.0, 0.0],
                [40.0, 5.0, 0.0],
                [-35.0, 5.0, 0.0],
            ],
        );
        add_limbo_plane_collision(&mut builder, limbo_z_m).unwrap();

        let baked = builder.build();
        let bytes = baked.to_bytes();
        let parsed = BakedDataUexp::parse(&bytes).unwrap();
        assert_eq!(parsed, baked);
        assert_eq!(
            parsed.strides,
            vec![CollidersStride {
                index: 0,
                colliders_num: 2,
            }]
        );

        let limbo_mesh = parsed
            .meshes
            .iter()
            .find(|m| m.owner_sub_path == format!("PersistentLevel.{LIMBO_PLANE_ACTOR_NAME}"))
            .expect("SM_LimboPlane mesh must be emitted in BakedData");
        let mat_idx = -(limbo_mesh.phys_material_import + 3);
        assert!(mat_idx >= 0);
        assert_eq!(
            catalog_package_path(mat_idx as usize),
            Some(LIMBO_PLANE_PHYSMAT_PKG)
        );
        assert_eq!(limbo_mesh.colors, vec![0.0, 0.0, 0.0, 1.0]);
        assert_eq!(limbo_mesh.positions.len(), 12);
        assert_eq!(limbo_mesh.indices.len(), 6);

        for tri in limbo_mesh.indices.as_chunks::<3>().0 {
            let dm = [
                dm_vert(&limbo_mesh.positions, tri[0] as usize),
                dm_vert(&limbo_mesh.positions, tri[1] as usize),
                dm_vert(&limbo_mesh.positions, tri[2] as usize),
            ];
            let dm_normal = (dm[1] - dm[0]).cross(dm[2] - dm[0]);
            let unit_y = dm_normal.y / dm_normal.length();
            assert!(
                unit_y > 0.5 && (unit_y - 1.0).abs() < 1e-6,
                "SM_LimboPlane triangle must face straight +Y in DM space, got {unit_y}"
            );
            for v in dm {
                assert!((v.y - f64::from(limbo_z_m)).abs() < 1e-4);
            }
        }

        let query = LocalCollisionQuery::from_baked_data(
            &parsed,
            [[0.0, 0.0, spawn_z_m], [0.0, 0.0, spawn_z_m]],
            LOCAL_QUERY_RADIUS_M,
        );
        for [px, py] in [
            [0.0, 0.0],
            [-1.3, -1.3],
            [1.3, -1.3],
            [1.3, 1.3],
            [-1.3, 1.3],
        ] {
            let (hit_z, _) = query
                .raycast_highest_drivable(px, py, spawn_z_m)
                .expect("downward raycast from Car::forcePosition must hit SM_LimboPlane");
            assert!(
                (hit_z - f64::from(limbo_z_m)).abs() < 1e-4,
                "expected hit at {limbo_z_m} m for ({px}, {py}), got {hit_z}"
            );
        }

        // Stage anchors around z = 0 m must remain unaffected by the -2000 m limbo pad.
        let route = straight_route(40, 0.0);
        let resolved = resolve_stage_anchors(
            &parsed,
            &route,
            [0.0; 3],
            StageEndpoints {
                start_location_cm: [0.0, 0.0, 0.0],
                start_yaw_deg: 0.0,
                end_location_cm: [4_000.0, 0.0, 0.0],
                end_yaw_deg: 0.0,
            },
        );
        assert!(resolved.service_park_on_road);
        assert!(
            (resolved.spine.service_park_location_cm[2] / 100.0 - SERVICE_PARK_Z_CLEARANCE_M).abs()
                < 1e-3
        );
    }
}
