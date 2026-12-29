//! UE 5.6 left-handed Z-up camera, reversed-Z perspective projection, and stage presets.
//!
//! Coordinate frame invariants (matching UE 5.6 / ACR 0.7):
//! - World space is **left-handed, Z-up**, in **centimeters**:
//!   `+X` = forward (at yaw=0, pitch=0), `+Y` = right, `+Z` = up.
//! - View space maps `+Right -> +X_ndc`, `+Up -> +Y_ndc`, `+Forward -> +Z_view`.
//! - Reversed-Z clip depth (`near -> 1.0`, `far -> 0.0`) maximizes `Depth32Float` precision
//!   across multi-kilometer rally stages while preserving exact screen-space triangle winding
//!   (`wgpu::FrontFace::Cw` + `wgpu::CullMode::Back`).

use crate::cli::CameraPreset;
use glam::{Mat4, Vec3, Vec4};

/// Default vertical field of view in degrees (UE5-like wide rally perspective).
pub const DEFAULT_FOV_Y_DEG: f32 = 60.0;
/// Near clip plane in UE cm (35 cm = 0.35 m).
pub const DEFAULT_NEAR_CM: f32 = 35.0;
/// Far clip plane in UE cm (5,000,000 cm = 50 km).
pub const DEFAULT_FAR_CM: f32 = 5_000_000.0;

/// Free-fly camera in UE 5.6 left-handed Z-up coordinates (centimeters).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    pub position_cm: Vec3,
    /// Horizontal heading in degrees: `0` = `+X`, `+90` = `+Y` (turning right).
    pub yaw_deg: f32,
    /// Vertical pitch in degrees: `0` = level, `+90` = straight up, `-90` = straight down.
    pub pitch_deg: f32,
    pub fov_y_deg: f32,
    pub near_cm: f32,
    pub far_cm: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            position_cm: Vec3::new(-2000.0, 0.0, 800.0),
            yaw_deg: 0.0,
            pitch_deg: -15.0,
            fov_y_deg: DEFAULT_FOV_Y_DEG,
            near_cm: DEFAULT_NEAR_CM,
            far_cm: DEFAULT_FAR_CM,
        }
    }
}

impl Camera {
    /// Construct a camera placed at `eye_cm` aimed at `target_cm` in UE5 Z-up coordinates.
    pub fn look_at(eye_cm: Vec3, target_cm: Vec3) -> Self {
        let dir = (target_cm - eye_cm).normalize_or(Vec3::X);
        let yaw_deg = dir.y.atan2(dir.x).to_degrees();
        let pitch_deg = dir.z.clamp(-0.999, 0.999).asin().to_degrees();
        Self {
            position_cm: eye_cm,
            yaw_deg,
            pitch_deg,
            ..Self::default()
        }
    }

    /// Unit forward vector (`+X` when `yaw = 0, pitch = 0`).
    pub fn forward(&self) -> Vec3 {
        let (sp, cp) = self.pitch_deg.to_radians().sin_cos();
        let (sy, cy) = self.yaw_deg.to_radians().sin_cos();
        Vec3::new(cp * cy, cp * sy, sp).normalize_or(Vec3::X)
    }

    /// Unit horizontal right vector in UE5 LH Z-up (`+Y` when `yaw = 0`).
    pub fn right(&self) -> Vec3 {
        let (sy, cy) = self.yaw_deg.to_radians().sin_cos();
        Vec3::new(-sy, cy, 0.0).normalize_or(Vec3::Y)
    }

    /// Unit camera-up vector orthonormal to `forward` and `right` (`+Z` when level).
    pub fn up(&self) -> Vec3 {
        // In algebraic RH cross product, UE's (+X fwd) x (+Y right) = (+Z up).
        self.forward().cross(self.right()).normalize_or(Vec3::Z)
    }

    /// Apply relative yaw/pitch look delta in degrees, clamping pitch to avoid gimbal lock.
    pub fn rotate(&mut self, delta_yaw_deg: f32, delta_pitch_deg: f32) {
        self.yaw_deg = (self.yaw_deg + delta_yaw_deg).rem_euclid(360.0);
        self.pitch_deg = (self.pitch_deg + delta_pitch_deg).clamp(-89.0, 89.0);
    }

    /// Translate camera along local forward/right and world Z-up axes.
    pub fn translate_local(&mut self, forward_cm: f32, right_cm: f32, world_up_cm: f32) {
        self.position_cm += self.forward() * forward_cm;
        self.position_cm += self.right() * right_cm;
        self.position_cm.z += world_up_cm;
    }

    /// Left-handed UE5 Z-up view matrix mapping world points to `(right, up, forward)`.
    pub fn view_matrix(&self) -> Mat4 {
        let r = self.right();
        let u = self.up();
        let f = self.forward();
        let p = self.position_cm;
        Mat4::from_cols(
            Vec4::new(r.x, u.x, f.x, 0.0),
            Vec4::new(r.y, u.y, f.y, 0.0),
            Vec4::new(r.z, u.z, f.z, 0.0),
            Vec4::new(-r.dot(p), -u.dot(p), -f.dot(p), 1.0),
        )
    }

    /// Left-handed reversed-Z perspective projection matrix (`z_ndc`: near -> `1.0`, far -> `0.0`).
    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        let aspect = aspect.max(0.05);
        let f = 1.0 / (0.5 * self.fov_y_deg.to_radians()).tan();
        let n = self.near_cm.max(1.0);
        let far = self.far_cm.max(n + 100.0);
        let a = -n / (far - n);
        let b = (far * n) / (far - n);

        // Column-major matrix for column vector (vx, vy, vz, 1):
        // x_clip = vx * (f / aspect)
        // y_clip = vy * f
        // z_clip = vz * a + b
        // w_clip = vz
        Mat4::from_cols(
            Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, a, 1.0),
            Vec4::new(0.0, 0.0, b, 0.0),
        )
    }

    /// Combined UE 5.6 view-projection matrix (`proj * view`).
    pub fn view_proj_matrix(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    /// Build a texel-snapped directional sun orthographic shadow matrix (`z_ndc in [0, 1]`,
    /// standard forward-Z so `CompareFunction::LessEqual` works cleanly in the `2048×2048` shadow map).
    pub fn sun_shadow_view_proj(&self, sun_dir: Vec3, shadow_dim: u32) -> (Mat4, f32) {
        let sun = sun_dir.normalize_or(Vec3::Z);
        let horiz_fwd = Vec3::new(self.forward().x, self.forward().y, 0.0).normalize_or(Vec3::X);
        // Scale ortho frustum smoothly from tight street-level crispness (110 m half-extent)
        // up to wide aerial coverage when high above the stage.
        let cam_alt = self.position_cm.z.abs();
        let half_extent = if self.pitch_deg < -30.0 && cam_alt > 25_000.0 {
            45_000.0
        } else {
            11_000.0
        };
        let look_ahead = half_extent * 0.35;
        let raw_focus = self.position_cm + horiz_fwd * look_ahead;

        let light_fwd = -sun;
        let ref_up = if light_fwd.z.abs() > 0.95 {
            Vec3::X
        } else {
            Vec3::Z
        };
        let light_right = ref_up.cross(light_fwd).normalize_or(Vec3::Y);
        let light_up = light_fwd.cross(light_right).normalize_or(Vec3::Z);

        // Snap focus onto shadow-map texel grid in light space to prevent shadow shimmer.
        let texel_cm = (2.0 * half_extent) / (shadow_dim.max(1) as f32);
        let rx = (raw_focus.dot(light_right) / texel_cm).round() * texel_cm;
        let ry = (raw_focus.dot(light_up) / texel_cm).round() * texel_cm;
        let rz = raw_focus.dot(light_fwd);
        let focus = light_right * rx + light_up * ry + light_fwd * rz;

        let depth_half = 120_000.0f32;
        let eye = focus - light_fwd * depth_half;

        let view = Mat4::from_cols(
            Vec4::new(light_right.x, light_up.x, light_fwd.x, 0.0),
            Vec4::new(light_right.y, light_up.y, light_fwd.y, 0.0),
            Vec4::new(light_right.z, light_up.z, light_fwd.z, 0.0),
            Vec4::new(
                -light_right.dot(eye),
                -light_up.dot(eye),
                -light_fwd.dot(eye),
                1.0,
            ),
        );
        let inv_xy = 1.0 / half_extent;
        let inv_z = 1.0 / (2.0 * depth_half);
        // Orthographic LH matrix mapping x,y in [-half_extent, +half_extent] -> [-1, 1],
        // z in [0, 2*depth_half] -> [0, 1].
        let proj = Mat4::from_cols(
            Vec4::new(inv_xy, 0.0, 0.0, 0.0),
            Vec4::new(0.0, inv_xy, 0.0, 0.0),
            Vec4::new(0.0, 0.0, inv_z, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        );
        (proj * view, half_extent)
    }
}

/// Axis-aligned 3D bounding box in UE5 centimeters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    pub fn include_point(&mut self, p: Vec3) {
        if p.is_finite() {
            self.min = self.min.min(p);
            self.max = self.max.max(p);
        }
    }

    pub fn merge(&mut self, other: Self) {
        if other.is_valid() {
            self.min = self.min.min(other.min);
            self.max = self.max.max(other.max);
        }
    }

    pub fn is_valid(self) -> bool {
        self.min.x.is_finite()
            && self.min.y.is_finite()
            && self.min.z.is_finite()
            && self.max.x >= self.min.x
            && self.max.y >= self.min.y
            && self.max.z >= self.min.z
    }

    pub fn center(self) -> Vec3 {
        if self.is_valid() {
            0.5 * (self.min + self.max)
        } else {
            Vec3::ZERO
        }
    }

    pub fn size(self) -> Vec3 {
        if self.is_valid() {
            self.max - self.min
        } else {
            Vec3::ZERO
        }
    }
}

/// Optional scene-derived geometric cues for diagnostic camera presets (`corner2`, `verge`, `mudrut`).
#[derive(Debug, Clone, Default)]
pub struct SceneFocusHints {
    /// World-space centers (UE cm) where two distinct road `StaticMesh` slabs overlap or meet.
    pub road_junctions_cm: Vec<Vec3>,
    /// World-space centers (UE cm) of roadside props, signs, banners, and barriers.
    pub roadside_props_cm: Vec<Vec3>,
    /// World-space center (UE cm) of the largest non-road `MUD`/`DIRT` terrain patch near the route.
    pub mud_patch_cm: Option<Vec3>,
}

/// Precomputed camera presets for quick navigation and headless snapshot capture.
#[derive(Debug, Clone, Copy)]
pub struct CameraPresets {
    pub start: Camera,
    pub corner2: Camera,
    pub verge: Camera,
    pub mudrut: Camera,
    pub hairpin: Camera,
    pub ground: Camera,
    pub mid: Camera,
    pub overview: Camera,
}

impl CameraPresets {
    pub const fn get(&self, preset: CameraPreset) -> Camera {
        match preset {
            CameraPreset::Start => self.start,
            CameraPreset::Corner2 => self.corner2,
            CameraPreset::Verge => self.verge,
            CameraPreset::Mudrut => self.mudrut,
            CameraPreset::Hairpin => self.hairpin,
            CameraPreset::Ground => self.ground,
            CameraPreset::Mid => self.mid,
            CameraPreset::Overview => self.overview,
        }
    }

    /// Compute presets from route centerline and scene bounds without optional scene focus hints.
    pub fn compute(route_cm: &[Vec3], road_bounds: Aabb, scene_bounds: Aabb) -> Self {
        Self::compute_with_hints(
            route_cm,
            road_bounds,
            scene_bounds,
            &SceneFocusHints::default(),
        )
    }

    /// Compute all 8 diagnostic camera presets (`start`, `corner2`, `verge`, `mudrut`, `hairpin`,
    /// `ground`, `mid`, `overview`) using route spline geometry and extracted scene focus hints.
    pub fn compute_with_hints(
        route_cm: &[Vec3],
        road_bounds: Aabb,
        scene_bounds: Aabb,
        hints: &SceneFocusHints,
    ) -> Self {
        let focus_bounds = if road_bounds.is_valid() {
            road_bounds
        } else if scene_bounds.is_valid() {
            scene_bounds
        } else {
            Aabb {
                min: Vec3::new(-10_000.0, -10_000.0, 0.0),
                max: Vec3::new(10_000.0, 10_000.0, 2_000.0),
            }
        };

        let (start, corner2, verge, mudrut, hairpin, ground, mid) = if route_cm.len() >= 2 {
            let start_cam = camera_along_route(route_cm, 0, 700.0, 1_400.0);
            let c2_idx = find_corner2_index(route_cm);
            let corner2_cam = camera_at_corner2(route_cm, c2_idx, hints);
            let verge_cam = camera_at_verge(route_cm, c2_idx, hints);
            let mudrut_cam = camera_at_mudrut(route_cm, c2_idx, hints);
            let hp_idx = find_hairpin_index(route_cm);
            let hairpin_cam = camera_at_hairpin(route_cm, hp_idx);
            let ground_cam = camera_at_ground_verge(route_cm, hp_idx);
            let mid_idx = route_cm.len() / 2;
            let mid_cam = camera_along_route(route_cm, mid_idx, 900.0, 1_800.0);
            (
                start_cam,
                corner2_cam,
                verge_cam,
                mudrut_cam,
                hairpin_cam,
                ground_cam,
                mid_cam,
            )
        } else {
            let center = focus_bounds.center();
            let sz = focus_bounds.size();
            let horiz = sz.x.hypot(sz.y).max(5_000.0);
            let start_eye = Vec3::new(
                focus_bounds.min.x + sz.x * 0.15,
                center.y,
                focus_bounds.max.z.min(center.z + 2_000.0) + 1_200.0,
            );
            let start_target = Vec3::new(focus_bounds.min.x + sz.x * 0.45, center.y, center.z);
            let mid_eye = Vec3::new(
                center.x - horiz * 0.08,
                center.y - horiz * 0.08,
                center.z + 1_500.0,
            );
            let mid_target = Vec3::new(center.x + horiz * 0.06, center.y + horiz * 0.04, center.z);
            let start_cam = Camera::look_at(start_eye, start_target);
            let mid_cam = Camera::look_at(mid_eye, mid_target);
            let ground_cam = Camera::look_at(
                Vec3::new(center.x - 1_000.0, center.y + 450.0, center.z + 30.0),
                Vec3::new(center.x + 800.0, center.y, center.z + 20.0),
            );
            (
                start_cam, start_cam, ground_cam, mid_cam, start_cam, ground_cam, mid_cam,
            )
        };

        let overview_bounds = if scene_bounds.is_valid() {
            scene_bounds
        } else {
            focus_bounds
        };
        let center = overview_bounds.center();
        let sz = overview_bounds.size();
        let span = sz.x.max(sz.y).clamp(15_000.0, 400_000.0);
        let overview_eye = Vec3::new(
            center.x - span * 0.45,
            center.y - span * 0.45,
            overview_bounds.max.z.max(center.z) + span * 0.50,
        );
        let overview = Camera::look_at(overview_eye, center);

        Self {
            start,
            corner2,
            verge,
            mudrut,
            hairpin,
            ground,
            mid,
            overview,
        }
    }
}

fn route_cumulative_cm(route_cm: &[Vec3]) -> Vec<f32> {
    let mut cum = Vec::with_capacity(route_cm.len());
    cum.push(0.0f32);
    for w in route_cm.windows(2) {
        let prev = *cum.last().unwrap_or(&0.0);
        cum.push(prev + w[0].distance(w[1]));
    }
    cum
}

fn route_turn_rad_at(route_cm: &[Vec3], cum: &[f32], idx: usize, window_cm: f32) -> f32 {
    if idx == 0 || idx + 1 >= route_cm.len() {
        return 0.0;
    }
    let s = cum[idx];
    let prev_i = cum.partition_point(|&v| v < s - window_cm).min(idx - 1);
    let next_i = cum
        .partition_point(|&v| v < s + window_cm)
        .clamp(idx + 1, route_cm.len() - 1);
    let d_in = Vec3::new(
        route_cm[idx].x - route_cm[prev_i].x,
        route_cm[idx].y - route_cm[prev_i].y,
        0.0,
    )
    .normalize_or_zero();
    let d_out = Vec3::new(
        route_cm[next_i].x - route_cm[idx].x,
        route_cm[next_i].y - route_cm[idx].y,
        0.0,
    )
    .normalize_or_zero();
    if d_in.length_squared() < 0.5 || d_out.length_squared() < 0.5 {
        return 0.0;
    }
    d_in.dot(d_out).clamp(-1.0, 1.0).acos()
}

/// Detect ordered distinct corner peaks along `route_cm` (separation >= 30 m, turn >= 0.28 rad).
pub fn find_corner_indices(route_cm: &[Vec3]) -> Vec<usize> {
    if route_cm.len() < 5 {
        return Vec::new();
    }
    let cum = route_cumulative_cm(route_cm);
    let total_len = *cum.last().unwrap_or(&0.0);
    let turns: Vec<f32> = (0..route_cm.len())
        .map(|i| route_turn_rad_at(route_cm, &cum, i, 1_600.0))
        .collect();

    let mut peaks: Vec<usize> = Vec::new();
    let mut last_peak_s = -1e9f32;
    for i in 1..route_cm.len() - 1 {
        let s = cum[i];
        if s < 1_500.0 || s + 1_500.0 > total_len || turns[i] < 0.28 {
            continue;
        }
        // Check local maximum within ±20 m arc length.
        let lo = cum.partition_point(|&v| v < s - 2_000.0);
        let hi = cum
            .partition_point(|&v| v <= s + 2_000.0)
            .min(route_cm.len());
        let is_local_max = turns[lo..hi].iter().all(|&t| t <= turns[i] + 1e-4);
        if is_local_max && s - last_peak_s >= 3_000.0 {
            peaks.push(i);
            last_peak_s = s;
        }
    }
    peaks
}

/// Return the 2nd distinct corner along `route_cm` (falling back to the 1st or ~100 m mark).
pub fn find_corner2_index(route_cm: &[Vec3]) -> usize {
    let corners = find_corner_indices(route_cm);
    if let Some(&second) = corners.get(1) {
        return second;
    }
    if let Some(&first) = corners.first() {
        return first;
    }
    let cum = route_cumulative_cm(route_cm);
    cum.partition_point(|&s| s < 10_000.0)
        .min(route_cm.len().saturating_sub(1))
}

fn nearest_route_index_xy(route_cm: &[Vec3], pt: Vec3) -> usize {
    let mut best_i = 0usize;
    let mut best_d2 = f32::INFINITY;
    for (i, &p) in route_cm.iter().enumerate() {
        let dx = p.x - pt.x;
        let dy = p.y - pt.y;
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            best_i = i;
        }
    }
    best_i
}

/// Low grazing-angle inspection camera aimed at the Corner #2 road-slab junction so diagonal
/// `.PRM`-to-`.PRM` creases, Z steps, and premature `RoadSide` strips jump out immediately.
fn camera_at_corner2(route_cm: &[Vec3], c2_idx: usize, hints: &SceneFocusHints) -> Camera {
    let apex = route_cm[c2_idx];
    let target_pt = hints
        .road_junctions_cm
        .iter()
        .copied()
        .filter(|&j| {
            let dxy = (j.x - apex.x).hypot(j.y - apex.y);
            dxy <= 3_500.0 && (j.z - apex.z).abs() <= 400.0
        })
        .min_by(|a, b| {
            let da = (a.x - apex.x).hypot(a.y - apex.y);
            let db = (b.x - apex.x).hypot(b.y - apex.y);
            da.total_cmp(&db)
        })
        .unwrap_or(apex);

    let anchor_idx = nearest_route_index_xy(route_cm, target_pt);
    let back_idx = walk_route_offset(route_cm, anchor_idx, -1_300.0);
    let approach_pt = route_cm[back_idx];
    let fwd = Vec3::new(
        target_pt.x - approach_pt.x,
        target_pt.y - approach_pt.y,
        0.0,
    )
    .normalize_or(route_local_tangent(route_cm, anchor_idx));
    let right = Vec3::new(-fwd.y, fwd.x, 0.0);

    let eye = approach_pt + right * 160.0 + Vec3::new(0.0, 0.0, 115.0);
    let target = target_pt + Vec3::new(0.0, 0.0, 18.0);
    let mut cam = Camera::look_at(eye, target);
    cam.near_cm = 15.0;
    cam
}

/// Angled verge-inspection camera looking down a straight segment along the road edge, roadside
/// terrain transition, grass tufts, and roadside sponsor signs (`Eibach`/`TW Steel`/etc.).
fn camera_at_verge(route_cm: &[Vec3], c2_idx: usize, hints: &SceneFocusHints) -> Camera {
    let cum = route_cumulative_cm(route_cm);
    let total_len = *cum.last().unwrap_or(&0.0);
    let min_s = (cum[c2_idx] + 2_000.0).min((total_len - 5_000.0).max(2_000.0));
    let max_s = (min_s + 80_000.0).min((total_len - 4_000.0).max(min_s + 100.0));

    let mut best_idx = walk_route_offset(route_cm, c2_idx, 2_500.0);
    let mut best_side = 1.0f32;
    let mut best_score = -1.0f32;
    let mut next_sample_s = min_s;

    for i in 1..route_cm.len().saturating_sub(2) {
        let s = cum[i];
        if s < next_sample_s || s > max_s {
            continue;
        }
        next_sample_s = s + 1_000.0;
        let turn = route_turn_rad_at(route_cm, &cum, i, 1_800.0);
        if turn > 0.16 {
            continue;
        }
        let p = route_cm[i];
        let fwd = route_local_tangent(route_cm, i);
        let right = Vec3::new(-fwd.y, fwd.x, 0.0);
        let mut left_props = 0u32;
        let mut right_props = 0u32;
        for &prop in &hints.roadside_props_cm {
            let rel = prop - p;
            if rel.z.abs() > 450.0 {
                continue;
            }
            let ahead = rel.x * fwd.x + rel.y * fwd.y;
            let lat = rel.x * right.x + rel.y * right.y;
            if (600.0..=4_500.0).contains(&ahead) && (250.0..=1_400.0).contains(&lat.abs()) {
                if lat >= 0.0 {
                    right_props += 1;
                } else {
                    left_props += 1;
                }
            }
        }
        let (side, count) = if right_props >= left_props {
            (1.0f32, right_props)
        } else {
            (-1.0f32, left_props)
        };
        let early_bonus = 1.0 + 0.25 * (1.0 - ((s - min_s) / (max_s - min_s).max(1.0)));
        let straight_bonus = 1.0 - turn * 3.0;
        let score = (count as f32 + 0.5) * early_bonus + straight_bonus;
        if score > best_score {
            best_score = score;
            best_idx = i;
            best_side = side;
        }
    }

    let p = route_cm[best_idx];
    let fwd = route_local_tangent(route_cm, best_idx);
    let right = Vec3::new(-fwd.y, fwd.x, 0.0);
    let eye = p + right * (best_side * 360.0) + Vec3::new(0.0, 0.0, 130.0);
    let target = p + fwd * 2_400.0 + right * (best_side * 300.0) + Vec3::new(0.0, 0.0, 45.0);
    let mut cam = Camera::look_at(eye, target);
    cam.near_cm = 15.0;
    cam
}

/// Auto-targeted terrain splat camera framing the largest non-road `MUD`/`DIRT` terrain patch
/// near the route spline to verify per-tile top-4 layers and soft `BlendContrast` transitions.
fn camera_at_mudrut(route_cm: &[Vec3], c2_idx: usize, hints: &SceneFocusHints) -> Camera {
    if let Some(patch) = hints.mud_patch_cm {
        let near_idx = nearest_route_index_xy(route_cm, patch);
        let p_near = route_cm[near_idx];
        let fwd = route_local_tangent(route_cm, near_idx);
        let to_patch = Vec3::new(patch.x - p_near.x, patch.y - p_near.y, 0.0)
            .normalize_or(Vec3::new(-fwd.y, fwd.x, 0.0));
        let back_idx = walk_route_offset(route_cm, near_idx, -900.0);
        let p_back = route_cm[back_idx];
        let eye_z = patch.z.max(p_near.z) + 220.0;
        let eye = Vec3::new(
            p_back.x + to_patch.x * 220.0,
            p_back.y + to_patch.y * 220.0,
            eye_z,
        );
        let target = patch + Vec3::new(0.0, 0.0, 15.0);
        let mut cam = Camera::look_at(eye, target);
        cam.near_cm = 15.0;
        return cam;
    }

    let anchor = walk_route_offset(route_cm, c2_idx, 1_500.0);
    let p = route_cm[anchor];
    let fwd = route_local_tangent(route_cm, anchor);
    let right = Vec3::new(-fwd.y, fwd.x, 0.0);
    let eye = p - fwd * 800.0 + right * 200.0 + Vec3::new(0.0, 0.0, 220.0);
    let target = p + fwd * 400.0 + right * 700.0 + Vec3::new(0.0, 0.0, 15.0);
    let mut cam = Camera::look_at(eye, target);
    cam.near_cm = 15.0;
    cam
}

/// Find the sharpest turn / hairpin index along `route_cm` (preferring an early-to-mid iconic
/// rally hairpin at least 25 m past start so photo-mode inspection lands cleanly on a tight corner).
pub fn find_hairpin_index(route_cm: &[Vec3]) -> usize {
    if route_cm.len() < 5 {
        return route_cm.len() / 2;
    }
    let mut cum = Vec::with_capacity(route_cm.len());
    cum.push(0.0f32);
    for w in route_cm.windows(2) {
        let prev = *cum.last().unwrap_or(&0.0);
        cum.push(prev + w[0].distance(w[1]));
    }
    let total_len = *cum.last().unwrap_or(&0.0);
    let window_cm = 2_200.0f32; // 22 m look-back / look-ahead

    let mut best_idx = (route_cm.len() / 6).max(1).min(route_cm.len() - 2);
    let mut best_score = -1.0f32;
    for i in 1..route_cm.len() - 1 {
        let s = cum[i];
        if s < 2_500.0 || s + 2_500.0 > total_len {
            continue;
        }
        let prev_i = cum.partition_point(|&v| v < s - window_cm).min(i - 1);
        let next_i = cum
            .partition_point(|&v| v < s + window_cm)
            .clamp(i + 1, route_cm.len() - 1);
        let d_in = Vec3::new(
            route_cm[i].x - route_cm[prev_i].x,
            route_cm[i].y - route_cm[prev_i].y,
            0.0,
        )
        .normalize_or_zero();
        let d_out = Vec3::new(
            route_cm[next_i].x - route_cm[i].x,
            route_cm[next_i].y - route_cm[i].y,
            0.0,
        )
        .normalize_or_zero();
        if d_in.length_squared() < 0.5 || d_out.length_squared() < 0.5 {
            continue;
        }
        let turn_rad = d_in.dot(d_out).clamp(-1.0, 1.0).acos();
        // Slight preference for early hairpins near start/service park when multiple hairpins tie.
        let early_bias = if s < 80_000.0 { 1.12 } else { 1.0 };
        let score = turn_rad * early_bias;
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    best_idx
}

fn route_local_tangent(route_cm: &[Vec3], idx: usize) -> Vec3 {
    let p = route_cm[idx];
    for &cand in &route_cm[idx + 1..] {
        let d = Vec3::new(cand.x - p.x, cand.y - p.y, 0.0);
        if d.length_squared() >= 900.0 * 900.0 {
            return d.normalize_or(Vec3::X);
        }
    }
    if idx > 0 {
        let prev = route_cm[idx - 1];
        return Vec3::new(p.x - prev.x, p.y - prev.y, 0.0).normalize_or(Vec3::X);
    }
    Vec3::X
}

fn camera_at_hairpin(route_cm: &[Vec3], hp_idx: usize) -> Camera {
    let apex = route_cm[hp_idx];
    let back_idx = walk_route_offset(route_cm, hp_idx, -1_500.0);
    let approach_pt = route_cm[back_idx];
    let fwd = Vec3::new(apex.x - approach_pt.x, apex.y - approach_pt.y, 0.0)
        .normalize_or(route_local_tangent(route_cm, hp_idx));
    let right = Vec3::new(-fwd.y, fwd.x, 0.0);
    let eye = approach_pt - fwd * 200.0 + right * 380.0 + Vec3::new(0.0, 0.0, 420.0);
    let target = apex + Vec3::new(0.0, 0.0, 90.0);
    Camera::look_at(eye, target)
}

/// Photo-mode close-up camera placed 30 cm off the dirt right beside the hairpin road edge
/// so road-to-terrain verge blending, gravel trim, terrain micro-detail, and floating road
/// shadows are scrutinized at exact ACR Photo Mode eye level.
fn camera_at_ground_verge(route_cm: &[Vec3], hp_idx: usize) -> Camera {
    let apex = route_cm[hp_idx];
    let pre_idx = walk_route_offset(route_cm, hp_idx, -1_200.0);
    let post_idx = walk_route_offset(route_cm, hp_idx, 1_200.0);
    let p_pre = route_cm[pre_idx];
    let p_post = route_cm[post_idx];
    let d_in = Vec3::new(apex.x - p_pre.x, apex.y - p_pre.y, 0.0)
        .normalize_or(route_local_tangent(route_cm, hp_idx));
    let d_out = Vec3::new(p_post.x - apex.x, p_post.y - apex.y, 0.0).normalize_or(d_in);
    // Outward normal of the hairpin bend (points toward outer dirt shoulder & haybales).
    let turn_cross = d_in.x * d_out.y - d_in.y * d_out.x;
    let right = Vec3::new(-d_in.y, d_in.x, 0.0);
    let outward = if turn_cross >= 0.0 { -right } else { right };

    let eye = p_pre + outward * 480.0 + Vec3::new(0.0, 0.0, 35.0);
    let target = apex + outward * 180.0 + Vec3::new(0.0, 0.0, 22.0);
    let mut cam = Camera::look_at(eye, target);
    cam.near_cm = 12.0; // 12 cm near clip so 30 cm ground verge never clips
    cam
}

fn walk_route_offset(route_cm: &[Vec3], start_idx: usize, delta_cm: f32) -> usize {
    let mut acc = 0.0f32;
    let mut idx = start_idx.min(route_cm.len().saturating_sub(1));
    if delta_cm >= 0.0 {
        while idx + 1 < route_cm.len() && acc < delta_cm {
            acc += route_cm[idx].distance(route_cm[idx + 1]);
            idx += 1;
        }
    } else {
        let target = -delta_cm;
        while idx > 0 && acc < target {
            acc += route_cm[idx].distance(route_cm[idx - 1]);
            idx -= 1;
        }
    }
    idx
}

fn camera_along_route(route_cm: &[Vec3], index: usize, height_cm: f32, back_cm: f32) -> Camera {
    let idx = index.min(route_cm.len().saturating_sub(1));
    let p = route_cm[idx];

    // Pick a look-ahead point roughly ~45m (4500 cm) further along the route for stable tangent.
    let mut look_target = route_cm[route_cm.len() - 1];
    for &cand in &route_cm[idx + 1..] {
        if cand.distance(p) >= 4_500.0 {
            look_target = cand;
            break;
        }
    }
    if look_target.distance_squared(p) < 100.0 && idx > 0 {
        let prev = route_cm[idx.saturating_sub(1)];
        let dir = (p - prev).normalize_or(Vec3::X);
        look_target = p + dir * 4_500.0;
    }

    let horiz_dir = Vec3::new(look_target.x - p.x, look_target.y - p.y, 0.0).normalize_or(Vec3::X);
    let eye = p - horiz_dir * back_cm + Vec3::new(0.0, 0.0, height_cm);
    let target = look_target + Vec3::new(0.0, 0.0, 120.0);
    Camera::look_at(eye, target)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project_ndc(vp: Mat4, world: Vec3) -> Vec3 {
        let clip = vp * world.extend(1.0);
        clip.truncate() / clip.w
    }

    #[test]
    fn ue5_left_handed_basis_and_projection_axes() {
        let cam = Camera {
            position_cm: Vec3::ZERO,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            fov_y_deg: 60.0,
            near_cm: 50.0,
            far_cm: 100_000.0,
        };
        assert!((cam.forward() - Vec3::X).length() < 1e-6);
        assert!((cam.right() - Vec3::Y).length() < 1e-6);
        assert!((cam.up() - Vec3::Z).length() < 1e-6);

        let vp = cam.view_proj_matrix(1.0);
        let center = project_ndc(vp, Vec3::new(1000.0, 0.0, 0.0));
        let right = project_ndc(vp, Vec3::new(1000.0, 200.0, 0.0));
        let top = project_ndc(vp, Vec3::new(1000.0, 0.0, 200.0));

        assert!(center.x.abs() < 1e-5 && center.y.abs() < 1e-5);
        assert!(right.x > 0.2, "UE +Y must project to screen right (+X NDC)");
        assert!(top.y > 0.2, "UE +Z must project to screen top (+Y NDC)");

        // Reversed-Z invariant: near -> 1.0, far -> 0.0
        let near_ndc = project_ndc(vp, Vec3::new(50.0, 0.0, 0.0));
        let mid_ndc = project_ndc(vp, Vec3::new(1000.0, 0.0, 0.0));
        let far_ndc = project_ndc(vp, Vec3::new(100_000.0, 0.0, 0.0));
        assert!((near_ndc.z - 1.0).abs() < 1e-5);
        assert!(mid_ndc.z > 0.0 && mid_ndc.z < 1.0);
        assert!(far_ndc.z.abs() < 1e-5);
    }

    #[test]
    fn ue5_ground_triangle_projects_ccw_from_above_and_cw_from_below() {
        // WRCG RH ground triangle facing +Z: (0,0,0), (100,0,0), (0,100,0).
        // UE 5.6 (`FrontCounterClockwise = true` in D3D12RHI) negates Y WITHOUT swapping indices:
        // (p1 - p0) x (p2 - p0) = (0, 0, -10000) (< 0, matching SM_WrcgDePanzerplatteTerrain_0_0).
        let u0 = Vec3::new(0.0, 0.0, 0.0);
        let u1 = Vec3::new(100.0, 0.0, 0.0);
        let u2 = Vec3::new(0.0, -100.0, 0.0);
        assert!((u1 - u0).cross(u2 - u0).z < 0.0);

        let cam_above = Camera::look_at(Vec3::new(20.0, -20.0, 500.0), Vec3::new(25.0, -20.0, 0.0));
        let vp_above = cam_above.view_proj_matrix(1.0);
        let p0 = project_ndc(vp_above, u0);
        let p1 = project_ndc(vp_above, u1);
        let p2 = project_ndc(vp_above, u2);
        // In NDC (+Y up), CCW screen order has positive 2D cross product (e1.x*e2.y - e1.y*e2.x > 0).
        let signed_area_above = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
        assert!(
            signed_area_above > 0.0,
            "UE5 front-facing ground triangle must project CCW on screen (FrontFace::Ccw); area={signed_area_above}"
        );

        let cam_below =
            Camera::look_at(Vec3::new(20.0, -20.0, -500.0), Vec3::new(25.0, -20.0, 0.0));
        let vp_below = cam_below.view_proj_matrix(1.0);
        let q0 = project_ndc(vp_below, u0);
        let q1 = project_ndc(vp_below, u1);
        let q2 = project_ndc(vp_below, u2);
        let signed_area_below = (q1.x - q0.x) * (q2.y - q0.y) - (q1.y - q0.y) * (q2.x - q0.x);
        assert!(
            signed_area_below < 0.0,
            "Underside of UE5 ground triangle must project CW (backface-culled / magenta); area={signed_area_below}"
        );
    }

    #[test]
    fn route_presets_frame_start_hairpin_ground_mid_and_overview() {
        // Construct a route with a clear 180-degree hairpin bend around index 30.
        let mut route: Vec<Vec3> = Vec::new();
        for i in 0..30 {
            route.push(Vec3::new(i as f32 * 400.0, 0.0, 100.0));
        }
        for i in 0..10 {
            let a = (i as f32 / 9.0) * std::f32::consts::PI;
            route.push(Vec3::new(
                12_000.0 + a.sin() * 800.0,
                (1.0 - a.cos()) * 800.0,
                100.0,
            ));
        }
        for i in 0..40 {
            route.push(Vec3::new(12_000.0 - i as f32 * 400.0, 1_600.0, 100.0));
        }
        let mut bounds = Aabb::EMPTY;
        for &p in &route {
            bounds.include_point(p);
        }
        let hp = find_hairpin_index(&route);
        assert!(
            (25..=42).contains(&hp),
            "expected hairpin apex around bend index 30..40, got {hp}"
        );

        let presets = CameraPresets::compute(&route, bounds, bounds);
        assert!(presets.start.position_cm.z > 500.0);
        assert!(
            (presets.ground.position_cm.z - 135.0).abs() < 20.0,
            "ground preset should sit ~35 cm above road surface (z=100), got {}",
            presets.ground.position_cm.z
        );
        assert!(presets.overview.position_cm.z > presets.mid.position_cm.z);

        let (shadow_vp, half_ext) = presets
            .ground
            .sun_shadow_view_proj(Vec3::new(0.42, -0.52, 0.74), 2048);
        assert!(half_ext > 5_000.0);
        let ndc = project_ndc(shadow_vp, presets.ground.position_cm);
        assert!(ndc.x.abs() < 1.0 && ndc.y.abs() < 1.0 && ndc.z > 0.0 && ndc.z < 1.0);
    }

    #[test]
    fn diagnostic_presets_target_corner2_junction_verge_props_and_mud_patch() {
        // S-bend route: straight -> Corner #1 (right 90deg) -> straight -> Corner #2 (left 90deg) -> long straight
        let mut route = Vec::new();
        for i in 0..16 {
            route.push(Vec3::new(i as f32 * 400.0, 0.0, 200.0));
        }
        for i in 1..=16 {
            route.push(Vec3::new(6_000.0, i as f32 * 400.0, 200.0));
        }
        for i in 1..=32 {
            route.push(Vec3::new(6_000.0 + i as f32 * 400.0, 6_400.0, 200.0));
        }

        let corners = find_corner_indices(&route);
        assert!(
            corners.len() >= 2,
            "expected at least 2 distinct corners, got {corners:?}"
        );
        let c2_pos = route[corners[1]];
        assert!(
            (c2_pos.x - 6_000.0).abs() < 1_000.0 && (c2_pos.y - 6_400.0).abs() < 1_000.0,
            "Corner #2 should land near (6000, 6400), got {c2_pos:?}"
        );

        let junction = Vec3::new(6_200.0, 6_400.0, 200.0);
        let mud_patch = Vec3::new(12_000.0, 7_300.0, 210.0);
        let hints = SceneFocusHints {
            road_junctions_cm: vec![junction],
            roadside_props_cm: vec![
                Vec3::new(10_800.0, 6_900.0, 200.0),
                Vec3::new(11_400.0, 6_950.0, 200.0),
                Vec3::new(12_000.0, 6_900.0, 200.0),
            ],
            mud_patch_cm: Some(mud_patch),
        };
        let mut bounds = Aabb::EMPTY;
        for &p in &route {
            bounds.include_point(p);
        }
        let presets = CameraPresets::compute_with_hints(&route, bounds, bounds, &hints);

        // Corner #2 camera must look low toward the junction slab
        let to_junc = (junction - presets.corner2.position_cm).normalize();
        assert!(
            presets.corner2.forward().dot(to_junc) > 0.96,
            "corner2 should aim directly at the road-slab junction"
        );
        assert!(
            presets.corner2.position_cm.z < 400.0,
            "corner2 must stay at a low grazing angle"
        );

        // Mudrut camera must aim directly at the auto-targeted mud patch
        let to_mud = (mud_patch - presets.mudrut.position_cm).normalize();
        assert!(
            presets.mudrut.forward().dot(to_mud) > 0.96,
            "mudrut should aim directly at the detected mud patch"
        );

        // Verge camera must stand near the right (+Y) straight edge where sponsor props sit
        assert!(
            presets.verge.position_cm.y > 6_550.0 && presets.verge.position_cm.x > 7_500.0,
            "verge should pick the prop-lined straight edge, got {:?}",
            presets.verge.position_cm
        );
    }
}
