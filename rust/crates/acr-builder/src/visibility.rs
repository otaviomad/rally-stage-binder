use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};

use glam::DVec3;

/// Largest LOD0 dimension (m) -> draw distance (cm), matching `wr_perf.py:DRAW_BY_SIZE`.
pub const DRAW_BY_SIZE: [(f64, f64); 5] = [
    (0.6, 10_000.0),
    (1.5, 20_000.0),
    (4.0, 35_000.0),
    (10.0, 70_000.0),
    (25.0, 150_000.0),
];

pub const LINEAR_MIN_CM: f64 = 150_000.0;
pub const SHRUB_MIN_CM: f64 = 45_000.0;

/// Focal length in pixels for 1080p at 60 deg vertical FOV (matches `wr_visibility.py`).
pub const FOCAL_PIXELS: f64 = 935.3;

/// Route centerline resampling interval in metres for open-approach analysis.
pub const ROUTE_SAMPLE_STEP_M: f64 = 25.0;

/// Maximum look-ahead/look-behind distance along the route centerline in metres.
pub const MAX_APPROACH_M: f64 = 2_200.0;

const CHORD_STRAIGHTNESS_RATIO: f64 = 0.92;
const CORRIDOR_BASE_M: f64 = 15.0;
const CORRIDOR_SLOPE: f64 = 0.065;
const MAX_CREST_DZ_M: f64 = 4.0;
const MAX_APPROACH_ROUTE_DIST_M: f64 = 180.0;
const OPEN_APPROACH_PAD_M: f64 = 100.0;
const DISTANCE_QUANTUM_M: f64 = 25.0;
const LANDMARK_MIN_SIZE_M: f64 = 5.0;
const DETAIL_MAX_SIZE_M: f64 = 1.5;
const GROUP_MIN_SIZE_M: f64 = 1.3;
const GROUP_CELL_SIZE_M: f64 = 30.0;
const GROUP_MIN_RADIUS_M: f64 = 12.0;
const GROUP_MAX_RADIUS_M: f64 = 30.0;
const GROUP_FAR_TRI_BUDGET: u64 = 40_000;
const GROUP_BUDGET_CAP_M: f64 = 1_500.0;
const GROUP_MEMBER_FLOOR_M: f64 = 500.0;
const STRUCTURE_MIN_DRAW_M: f64 = 1_800.0;
/// Large buildings/structures whose bounding radius meets or exceeds this threshold (`>= 6 m`,
/// i.e. LOD0 max dimension `>= 12 m`) are treated as horizon landmarks and never distance-culled.
const LARGE_BUILDING_MIN_DIM_M: f64 = 12.0;
const ROW_LINK_DIST_M: f64 = 15.0;
const ROW_MAX_SPAN_M: f64 = 60.0;
const ROW_CELL_SIZE_M: f64 = 15.0;

const NO_LIMIT_WORDS: [&str; 5] = [
    "PYLON",
    "HIGHVOLTAGE",
    "SPLINESPAWNERLINES",
    "ELECTRIC_LINE",
    "POWER_LINE",
];

const LANDMARK_SUBSTRINGS: [&str; 8] = [
    "BALLOON",
    "FAR_MOUNTAIN",
    "LANDSCAPES",
    "PT_CITY",
    "CITY01",
    "CITY02",
    "MARPLE_BILLBOARD_L",
    "HORIZON",
];
const LANDMARK_TOKENS: [&str; 9] = [
    "ARCH",
    "TOWER",
    "GANTRY",
    "LIGHTHOUSE",
    "WINDMILL",
    "CHIMNEY",
    "CRANE",
    "SPIRE",
    "OBELISK",
];

const DETAIL_SUBSTRINGS: [&str; 8] = [
    "BOUTEILLE",
    "BOTTLE",
    "CAN_",
    "EXTINGUISHER",
    "CARDBOARD",
    "BOX_",
    "BAG_",
    "MAILBOX",
];
const DETAIL_TOKENS: [&str; 1] = ["CUP"];

const SNOWBANK_WORDS: [&str; 6] = [
    "SNOWBLOCK",
    "SNOW_EMBARKMENT",
    "SNOW_EMBANKMENT",
    "SNOWBANK",
    "SNOW_BANK",
    "SNOWDRIFT",
];

const GROUND_WORDS: [&str; 3] = ["ROCK", "BOULDER", "CLIFF"];

const SHRUB_WORDS: [&str; 9] = [
    "BUSH",
    "SHRUB",
    "BOXTHORN",
    "AZALEA",
    "BROOMCREEPER",
    "ROSEMARY",
    "HEATHER",
    "MYRTLE",
    "LAVENDER",
];

const LINEAR_WORDS: [&str; 14] = [
    "HIGHWAY",
    "RAIL",
    "WALL",
    "FENCE",
    "BARRIER",
    "SIDEWALK",
    "KERB",
    "CURB",
    "GUARD",
    "_MIDDLE",
    "GRID",
    "GRILLE",
    "CHAINLINK",
    "PLASTICBLOCKER",
];

const LINEAR_EXTRA_WORDS: [&str; 2] = ["CLOTH", "TAPE"];

const STRUCTURE_WORDS: [&str; 11] = [
    "HOUSE", "BUILDING", "BUNGALOW", "GARAGE", "HANGAR", "TENT", "ARCH_", "SCREEN", "STAND",
    "TRIBUNE", "TRAILER",
];

const VEHICLE_WORDS: [&str; 11] = [
    "VEHICLE", "CAR_", "PICK_UP", "COACH", "SNOWPLOW", "COMBI", "CRUISER", "PRIUS", "CADILLAC",
    "TRUCK", "TRACTOR",
];

const SIGN_WORDS: [&str; 7] = [
    "SIGN",
    "SPONSOR",
    "ARROW",
    "FLAG",
    "DRAPEAU",
    "ORIFLAMME",
    "BANNER",
];

/// Route-aware prop visibility classification matching `_internal/wr_visibility.py`,
/// plus [`Self::Landmark`] for tall skyline silhouettes that never distance-cull.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VisibilityCategory {
    Utility,
    Landmark,
    Detail,
    Snowbank,
    Ground,
    Linear,
    Shrub,
    Structure,
    Vehicle,
    Sign,
    Prop,
}

impl VisibilityCategory {
    /// Classify a prop from its stem/path text and largest world-space LOD0 dimension (m).
    pub fn classify(text: &str, size_m: f64) -> Self {
        let upper = text.to_ascii_uppercase();
        if contains_any(&upper, &NO_LIMIT_WORDS) {
            return Self::Utility;
        }
        if size_m.is_finite()
            && size_m >= LANDMARK_MIN_SIZE_M
            && (contains_any(&upper, &LANDMARK_SUBSTRINGS)
                || contains_any_token(&upper, &LANDMARK_TOKENS))
        {
            return Self::Landmark;
        }
        if contains_any(&upper, &DETAIL_SUBSTRINGS) || contains_any_token(&upper, &DETAIL_TOKENS) {
            return Self::Detail;
        }
        // Check structural/linear/sign categories before the 1.5 m size fallback so short
        // guardrail, barrier, fence, cloth-fence, rock, and sign segments never demote to Detail.
        if contains_any(&upper, &SNOWBANK_WORDS) {
            return Self::Snowbank;
        }
        if contains_any(&upper, &GROUND_WORDS) {
            return Self::Ground;
        }
        if contains_any(&upper, &LINEAR_WORDS) || contains_any(&upper, &LINEAR_EXTRA_WORDS) {
            return Self::Linear;
        }
        if contains_any(&upper, &SIGN_WORDS) {
            return Self::Sign;
        }
        if !size_m.is_finite() || size_m <= DETAIL_MAX_SIZE_M {
            return Self::Detail;
        }
        if contains_any(&upper, &SHRUB_WORDS) {
            return Self::Shrub;
        }
        if contains_any(&upper, &STRUCTURE_WORDS) {
            if size_m >= LARGE_BUILDING_MIN_DIM_M {
                return Self::Landmark;
            }
            return Self::Structure;
        }
        if contains_any(&upper, &VEHICLE_WORDS) {
            return Self::Vehicle;
        }
        Self::Prop
    }

    /// Minimum and maximum draw distance in metres `(min_m, cap_m)` after triangle-budget caps.
    /// Returns `(0.0, 0.0)` for unlimited categories (`Utility`, `Landmark`).
    pub fn limits_m(self, far_lod_triangles: Option<u32>) -> (f64, f64) {
        let (min_m, mut cap_m): (f64, f64) = match self {
            Self::Utility | Self::Landmark => return (0.0, 0.0),
            Self::Structure => (STRUCTURE_MIN_DRAW_M, 2_600.0),
            Self::Vehicle => (350.0, 1_800.0),
            Self::Linear => (900.0, 2_000.0),
            Self::Sign => (350.0, 1_500.0),
            Self::Snowbank => (220.0, 280.0),
            Self::Ground => (450.0, 1_800.0),
            Self::Prop => (400.0, 1_200.0),
            Self::Detail => (80.0, 250.0),
            Self::Shrub => (450.0, 1_000.0),
        };
        if let Some(tris) = far_lod_triangles {
            if tris > 10_000 {
                cap_m = cap_m.min(1_100.0);
            } else if tris > 4_000 {
                cap_m = cap_m.min(1_500.0);
            }
        }
        if self == Self::Structure {
            cap_m = cap_m.max(min_m);
        }
        (min_m, cap_m)
    }

    /// Returns `true` for categories that are never distance-culled (`0.0` cm / `bNeverDistanceCull`).
    pub const fn is_unlimited(self) -> bool {
        matches!(self, Self::Utility | Self::Landmark)
    }

    const fn is_group_candidate(self) -> bool {
        matches!(
            self,
            Self::Structure | Self::Vehicle | Self::Prop | Self::Sign
        )
    }
}

/// Per-instance input for stage-wide, route-aware prop draw-distance computation.
///
/// `world_pos_m` must share the same horizontal-XY / Z-up metre frame as `route_pts_m`
/// (either WRCG Z-up metres or UE5 Z-up metres).
#[derive(Debug, Clone)]
pub struct StageVisibilityProp {
    /// Sanitized prop stem or actor base name (e.g. `SM_CMN_BANNER_FANATEC`).
    pub stem: String,
    /// Source asset path (e.g. `DATA:/GRAPH/PROPS/SM_CMN_BANNER_FANATEC.PSI` or `/Game/...`).
    pub psi: String,
    /// Largest world-space LOD0 dimension in metres (accounting for instance scale).
    pub size_m: f64,
    /// World-space reference position `[x, y, z]` in metres (same frame as `route_pts_m`).
    pub world_pos_m: [f32; 3],
    /// Optional explicit positive draw-distance floor in metres (e.g. WRCG `MaxVisibleDistance`).
    /// Non-positive values mean "no explicit override" (not unlimited).
    pub existing_draw_m: f32,
    /// Optional triangle count of the farthest LOD mesh for conservative distance caps.
    pub far_lod_triangles: Option<u32>,
}

/// Precomputed bidirectional open-approach corridor profile along a stage route centerline.
#[derive(Debug, Clone)]
pub struct RouteVisibilityProfile {
    points_m: Vec<[f64; 3]>,
    reach_m: Vec<f64>,
}

impl RouteVisibilityProfile {
    /// Build a bidirectional open-approach profile from route centerline samples in metres.
    /// Returns `None` if fewer than two distinct finite points are provided.
    pub fn from_route_pts_m(route_pts_m: &[[f32; 3]]) -> Option<Self> {
        let (dedup, arc) = dedup_route_with_arc(route_pts_m)?;
        let (points_m, samples) = resample_route(&dedup, &arc);
        if points_m.len() < 2 {
            return None;
        }
        let reach_m = compute_bidirectional_reach(&points_m, &samples);
        Some(Self { points_m, reach_m })
    }

    /// Return `(route_distance_m, open_approach_m)` from the nearest resampled route point.
    pub fn query(&self, pos_m: [f32; 3]) -> (f64, f64) {
        if !pos_m.iter().all(|v| v.is_finite()) {
            return (f64::INFINITY, 0.0);
        }
        let px = f64::from(pos_m[0]);
        let py = f64::from(pos_m[1]);
        let pz = f64::from(pos_m[2]);
        let mut best_sq = f64::INFINITY;
        let mut best_idx = 0usize;
        for (i, p) in self.points_m.iter().enumerate() {
            let dx = p[0] - px;
            let dy = p[1] - py;
            let dz = p[2] - pz;
            let d_sq = dx * dx + dy * dy + dz * dz;
            if d_sq < best_sq {
                best_sq = d_sq;
                best_idx = i;
            }
        }
        (best_sq.sqrt(), self.reach_m[best_idx])
    }
}

/// Detailed per-prop result returned by [`evaluate_stage_prop_visibility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PropVisibilityResult {
    pub category: VisibilityCategory,
    /// Draw distance in cm (`0.0` = unlimited / `bNeverDistanceCull`, matching `umap.rs`).
    pub draw_distance_cm: f32,
    pub route_distance_m: f64,
    pub open_approach_m: f64,
}

#[derive(Debug, Clone)]
pub struct PropVisibilityInput {
    pub stem: String,
    pub psi: String,
    pub lod0_max_dim_m: f64,
    pub world_pos_cm: DVec3,
    pub existing_draw_cm: f64,
}

/// Compute monotonic draw distance in cm (`None` = unlimited / never distance culled),
/// matching `wr_perf.py` & `wr_visibility.py`.
pub fn compute_draw_distance_cm(
    input: &PropVisibilityInput,
    floor_m: f64,
    linear_m: f64,
    long_view_xy_cm: &[[f64; 2]],
) -> Option<f64> {
    // Long straight open-approach check (< 100 m = 10,000 cm)
    for &[lx, ly] in long_view_xy_cm {
        let dx = input.world_pos_cm.x - lx;
        let dy = input.world_pos_cm.y - ly;
        if dx * dx + dy * dy < 10_000.0 * 10_000.0 {
            return None;
        }
    }

    let psi_upper = input.psi.to_ascii_uppercase();
    if contains_any(&psi_upper, &NO_LIMIT_WORDS) {
        return None;
    }

    let mut cm = DRAW_BY_SIZE
        .iter()
        .find(|&&(lim, _)| input.lod0_max_dim_m <= lim)
        .map(|&(_, d)| d)?;

    cm = cm.max(floor_m * 100.0);

    let leaf = psi_upper
        .replace('\\', "/")
        .rsplit('/')
        .next()
        .unwrap_or("")
        .to_string();
    let stem_upper = input.stem.to_ascii_uppercase();
    let text = format!("{stem_upper} {leaf}");
    if contains_any(&text, &LINEAR_WORDS) {
        cm = cm.max(LINEAR_MIN_CM).max(linear_m * 100.0);
    }
    if contains_any(&stem_upper, &SHRUB_WORDS) {
        cm = cm.max(SHRUB_MIN_CM);
    }

    // Never reduce an existing explicit draw distance (monotonic visibility policy)
    if input.existing_draw_cm > 0.0 {
        cm = cm.max(input.existing_draw_cm);
    }
    Some(cm)
}

/// Evaluate category, open-approach reach, and draw distance (cm) for every prop in a stage,
/// applying projected-pixel targets, category floors/caps, and coherent neighbor grouping.
pub fn evaluate_stage_prop_visibility(
    props: &[StageVisibilityProp],
    route_pts_m: &[[f32; 3]],
) -> Vec<PropVisibilityResult> {
    if props.is_empty() {
        return Vec::new();
    }
    let profile = RouteVisibilityProfile::from_route_pts_m(route_pts_m);
    let mut rows = Vec::with_capacity(props.len());
    for prop in props {
        let leaf = prop.psi.rsplit(['/', '\\']).next().unwrap_or("");
        let text = format!("{} {leaf}", prop.stem);
        let category = VisibilityCategory::classify(&text, prop.size_m);
        let (route_distance_m, open_approach_m) = profile
            .as_ref()
            .map_or((f64::INFINITY, 0.0), |p| p.query(prop.world_pos_m));
        let (_, cost_cap_m) = category.limits_m(prop.far_lod_triangles);
        let after_m = compute_prop_distance_m(prop, category, route_distance_m, open_approach_m);
        rows.push(WorkingRow {
            category,
            size_m: if prop.size_m.is_finite() {
                prop.size_m.max(0.0)
            } else {
                0.0
            },
            pos_m: [
                f64::from(prop.world_pos_m[0]),
                f64::from(prop.world_pos_m[1]),
                f64::from(prop.world_pos_m[2]),
            ],
            pos_finite: prop.world_pos_m.iter().all(|v| v.is_finite()),
            route_distance_m,
            open_approach_m,
            far_lod_triangles: prop.far_lod_triangles.unwrap_or(0),
            cost_cap_m,
            after_m,
        });
    }
    apply_coherent_groups(props, &mut rows);
    apply_same_category_row_continuity(&mut rows);
    rows.into_iter()
        .map(|row| PropVisibilityResult {
            category: row.category,
            draw_distance_cm: if row.category.is_unlimited() {
                0.0
            } else {
                (row.after_m * 100.0) as f32
            },
            route_distance_m: row.route_distance_m,
            open_approach_m: row.open_approach_m,
        })
        .collect()
}

/// Compute per-prop draw distances in cm for an entire stage (`0.0` = unlimited / never-cull,
/// matching `umap.rs`'s `LDMaxDrawDistance` / `CachedMaxDrawDistance` convention).
pub fn compute_stage_prop_draw_distances_cm(
    props: &[StageVisibilityProp],
    route_pts_m: &[[f32; 3]],
) -> Vec<f32> {
    evaluate_stage_prop_visibility(props, route_pts_m)
        .into_iter()
        .map(|r| r.draw_distance_cm)
        .collect()
}

struct WorkingRow {
    category: VisibilityCategory,
    size_m: f64,
    pos_m: [f64; 3],
    pos_finite: bool,
    route_distance_m: f64,
    open_approach_m: f64,
    far_lod_triangles: u32,
    cost_cap_m: f64,
    after_m: f64,
}

fn contains_any(upper: &str, words: &[&str]) -> bool {
    words.iter().any(|w| upper.contains(w))
}

fn contains_any_token(upper: &str, tokens: &[&str]) -> bool {
    upper
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|part| !part.is_empty() && tokens.contains(&part))
}

fn round_up_quantum_m(distance_m: f64) -> f64 {
    (distance_m / DISTANCE_QUANTUM_M).ceil() * DISTANCE_QUANTUM_M
}

fn compute_prop_distance_m(
    prop: &StageVisibilityProp,
    category: VisibilityCategory,
    route_distance_m: f64,
    open_approach_m: f64,
) -> f64 {
    if category.is_unlimited() {
        return 0.0;
    }
    let (min_m, cap_m) = category.limits_m(prop.far_lod_triangles);
    let size_m = if prop.size_m.is_finite() {
        prop.size_m.max(0.0)
    } else {
        0.0
    };
    let pixels = if category == VisibilityCategory::Shrub {
        3.0
    } else {
        6.0
    };
    let mut dist_m = min_m.max(size_m * FOCAL_PIXELS / pixels);
    if !matches!(
        category,
        VisibilityCategory::Detail | VisibilityCategory::Shrub | VisibilityCategory::Snowbank
    ) && route_distance_m < MAX_APPROACH_ROUTE_DIST_M
    {
        let open_target_m =
            (open_approach_m + OPEN_APPROACH_PAD_M).min(size_m * FOCAL_PIXELS / 2.0);
        dist_m = dist_m.max(open_target_m);
    }
    let quantized_m = round_up_quantum_m(dist_m).min(cap_m);
    let existing_m = if prop.existing_draw_m.is_finite() && prop.existing_draw_m > 0.0 {
        f64::from(prop.existing_draw_m)
    } else {
        0.0
    };
    let final_m = quantized_m.max(existing_m);
    if category == VisibilityCategory::Snowbank {
        final_m.min(cap_m)
    } else {
        final_m
    }
}

fn dedup_route_with_arc(route_pts_m: &[[f32; 3]]) -> Option<(Vec<[f64; 3]>, Vec<f64>)> {
    let mut dedup: Vec<[f64; 3]> = Vec::with_capacity(route_pts_m.len());
    let mut arc: Vec<f64> = Vec::with_capacity(route_pts_m.len());
    for pt in route_pts_m {
        if !pt.iter().all(|v| v.is_finite()) {
            continue;
        }
        let p = [f64::from(pt[0]), f64::from(pt[1]), f64::from(pt[2])];
        if let Some(prev) = dedup.last() {
            let dx = p[0] - prev[0];
            let dy = p[1] - prev[1];
            let dz = p[2] - prev[2];
            let seg = (dx * dx + dy * dy + dz * dz).sqrt();
            if seg <= 0.001 {
                continue;
            }
            let last_arc = arc.last().copied().unwrap_or(0.0);
            dedup.push(p);
            arc.push(last_arc + seg);
        } else {
            dedup.push(p);
            arc.push(0.0);
        }
    }
    if dedup.len() < 2 {
        return None;
    }
    Some((dedup, arc))
}

fn resample_route(dedup: &[[f64; 3]], arc: &[f64]) -> (Vec<[f64; 3]>, Vec<f64>) {
    let total_m = arc.last().copied().unwrap_or(0.0);
    let mut samples = Vec::new();
    let mut s = 0.0;
    while s <= total_m {
        samples.push(s);
        s += ROUTE_SAMPLE_STEP_M;
    }
    if let Some(&last_s) = samples.last()
        && total_m - last_s > 0.001
    {
        samples.push(total_m);
    }

    let mut points = Vec::with_capacity(samples.len());
    let mut seg = 0usize;
    for &sample_s in &samples {
        while seg + 2 < arc.len() && arc[seg + 1] < sample_s {
            seg += 1;
        }
        let s0 = arc[seg];
        let s1 = arc[seg + 1];
        let t = if s1 > s0 {
            ((sample_s - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let p0 = dedup[seg];
        let p1 = dedup[seg + 1];
        points.push([
            p0[0] + (p1[0] - p0[0]) * t,
            p0[1] + (p1[1] - p0[1]) * t,
            p0[2] + (p1[2] - p0[2]) * t,
        ]);
    }
    (points, samples)
}

fn compute_bidirectional_reach(points: &[[f64; 3]], samples: &[f64]) -> Vec<f64> {
    let n = points.len();
    let mut reach = vec![0.0f64; n];
    for (k, &target) in points.iter().enumerate() {
        let s_k = samples[k];
        // Backward walk
        for q in (0..k).rev() {
            if s_k - samples[q] > MAX_APPROACH_M {
                break;
            }
            if let Some(chord) = open_corridor_chord_m(points, samples, k, q, target) {
                reach[k] = reach[k].max(chord);
            }
        }
        // Forward walk
        for q in (k + 1)..n {
            if samples[q] - s_k > MAX_APPROACH_M {
                break;
            }
            if let Some(chord) = open_corridor_chord_m(points, samples, k, q, target) {
                reach[k] = reach[k].max(chord);
            }
        }
    }
    reach
}

fn open_corridor_chord_m(
    points: &[[f64; 3]],
    samples: &[f64],
    k: usize,
    q: usize,
    target: [f64; 3],
) -> Option<f64> {
    let line_x = points[q][0] - target[0];
    let line_y = points[q][1] - target[1];
    let line_z = points[q][2] - target[2];
    let chord = line_x.hypot(line_y);
    let length = (samples[q] - samples[k]).abs();
    if chord < 1e-6 || chord < CHORD_STRAIGHTNESS_RATIO * length {
        return None;
    }
    let inv_chord = 1.0 / chord;
    let ux = line_x * inv_chord;
    let uy = line_y * inv_chord;
    let max_cross = CORRIDOR_BASE_M + CORRIDOR_SLOPE * chord;
    let (lo, hi) = if k < q { (k, q) } else { (q, k) };
    for p in &points[lo..=hi] {
        let rx = p[0] - target[0];
        let ry = p[1] - target[1];
        let along = rx * ux + ry * uy;
        let cross = (rx * uy - ry * ux).abs();
        let height = target[2] + along * inv_chord * line_z;
        if cross > max_cross || p[2] - height > MAX_CREST_DZ_M {
            return None;
        }
    }
    Some(chord)
}

fn cell_key(pos_m: [f64; 3], cell_size_m: f64) -> (i64, i64) {
    (
        (pos_m[0] / cell_size_m).floor() as i64,
        (pos_m[1] / cell_size_m).floor() as i64,
    )
}

fn dist_3d_sq(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn apply_group_boost(rows: &mut [WorkingRow], members: &[usize]) {
    let mut target = 0.0f64;
    let mut far_cost = 0u64;
    for &idx in members {
        target = target.max(rows[idx].after_m);
        far_cost = far_cost.saturating_add(u64::from(rows[idx].far_lod_triangles));
    }
    if far_cost > GROUP_FAR_TRI_BUDGET {
        target = target.min(GROUP_BUDGET_CAP_M);
    }
    for &idx in members {
        let row = &mut rows[idx];
        let member_cap = (row.size_m * FOCAL_PIXELS / 1.5).max(GROUP_MEMBER_FLOOR_M);
        let boosted =
            round_up_quantum_m(row.after_m.max(target.min(member_cap))).min(row.cost_cap_m);
        row.after_m = row.after_m.max(boosted);
    }
}

/// Exact assembly grouping matching `_internal/wr_visibility.py::_coherent_groups`,
/// using a 30 m grid so 3x3 cell lookups cover the maximum 30 m radius without misses.
fn apply_coherent_groups(props: &[StageVisibilityProp], rows: &mut [WorkingRow]) {
    let mut candidates: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter_map(|(i, r)| {
            (r.pos_finite && r.category.is_group_candidate() && r.size_m >= GROUP_MIN_SIZE_M)
                .then_some(i)
        })
        .collect();
    if candidates.len() < 2 {
        return;
    }

    let mut buckets: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for &idx in &candidates {
        buckets
            .entry(cell_key(rows[idx].pos_m, GROUP_CELL_SIZE_M))
            .or_default()
            .push(idx);
    }

    candidates.sort_by(|&a, &b| {
        rows[b]
            .size_m
            .partial_cmp(&rows[a].size_m)
            .unwrap_or(Ordering::Equal)
            .then_with(|| props[a].stem.cmp(&props[b].stem))
            .then_with(|| a.cmp(&b))
    });

    let mut used = vec![false; rows.len()];
    let mut members = Vec::new();
    for anchor in candidates {
        if used[anchor] {
            continue;
        }
        let pos = rows[anchor].pos_m;
        let (cx, cy) = cell_key(pos, GROUP_CELL_SIZE_M);
        let radius = (rows[anchor].size_m * 1.5).clamp(GROUP_MIN_RADIUS_M, GROUP_MAX_RADIUS_M);
        let radius_sq = radius * radius;
        members.clear();
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(bucket) = buckets.get(&(cx + dx, cy + dy)) {
                    for &idx in bucket {
                        if !used[idx] && dist_3d_sq(rows[idx].pos_m, pos) <= radius_sq {
                            members.push(idx);
                        }
                    }
                }
            }
        }
        if members.len() < 2 {
            continue;
        }
        for &idx in &members {
            used[idx] = true;
        }
        apply_group_boost(rows, &members);
    }
}

/// Bounded same-category propagation so straight-line rows (e.g. banners/tents spaced <= 15 m)
/// share their leading member's draw distance instead of splitting at star-cluster boundaries.
fn apply_same_category_row_continuity(rows: &mut [WorkingRow]) {
    let mut seeds: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter_map(|(i, r)| {
            (r.pos_finite && r.category.is_group_candidate() && r.size_m >= GROUP_MIN_SIZE_M)
                .then_some(i)
        })
        .collect();
    if seeds.len() < 2 {
        return;
    }

    let mut buckets: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for &idx in &seeds {
        buckets
            .entry(cell_key(rows[idx].pos_m, ROW_CELL_SIZE_M))
            .or_default()
            .push(idx);
    }

    seeds.sort_by(|&a, &b| {
        rows[b]
            .after_m
            .partial_cmp(&rows[a].after_m)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });

    let link_sq = ROW_LINK_DIST_M * ROW_LINK_DIST_M;
    let span_sq = ROW_MAX_SPAN_M * ROW_MAX_SPAN_M;
    let mut visited = vec![false; rows.len()];
    let mut queue = VecDeque::new();
    let mut cluster = Vec::new();

    for seed in seeds {
        if visited[seed] {
            continue;
        }
        let seed_pos = rows[seed].pos_m;
        let category = rows[seed].category;
        visited[seed] = true;
        queue.clear();
        cluster.clear();
        queue.push_back(seed);
        cluster.push(seed);

        while let Some(cur) = queue.pop_front() {
            let cur_pos = rows[cur].pos_m;
            let (cx, cy) = cell_key(cur_pos, ROW_CELL_SIZE_M);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if let Some(bucket) = buckets.get(&(cx + dx, cy + dy)) {
                        for &cand in bucket {
                            if !visited[cand]
                                && rows[cand].category == category
                                && dist_3d_sq(rows[cand].pos_m, cur_pos) <= link_sq
                                && dist_3d_sq(rows[cand].pos_m, seed_pos) <= span_sq
                            {
                                visited[cand] = true;
                                queue.push_back(cand);
                                cluster.push(cand);
                            }
                        }
                    }
                }
            }
        }

        if cluster.len() >= 2 {
            apply_group_boost(rows, &cluster);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_stage_prop(
        stem: &str,
        size_m: f64,
        world_pos_m: [f32; 3],
        existing_draw_m: f32,
    ) -> StageVisibilityProp {
        StageVisibilityProp {
            stem: stem.to_string(),
            psi: format!("DATA:/GRAPH/PROPS/{stem}.PSI"),
            size_m,
            world_pos_m,
            existing_draw_m,
            far_lod_triangles: None,
        }
    }

    #[test]
    fn draw_distance_bands_and_linear_override() {
        let rail = PropVisibilityInput {
            stem: "SMALLHIGHWAY_MID".into(),
            psi: "DATA:/GRAPH/PROPS/SMALLHIGHWAY_MID.PSI".into(),
            lod0_max_dim_m: 3.0,
            world_pos_cm: DVec3::ZERO,
            existing_draw_cm: 0.0,
        };
        assert_eq!(
            compute_draw_distance_cm(&rail, 0.0, 0.0, &[]),
            Some(150_000.0)
        );

        let plastic = PropVisibilityInput {
            stem: "PLASTICBLOCKER".into(),
            psi: "DATA:/GRAPH/PROPS/PLASTICBLOCKER.PSI".into(),
            lod0_max_dim_m: 2.07,
            world_pos_cm: DVec3::ZERO,
            existing_draw_cm: 0.0,
        };
        assert_eq!(
            compute_draw_distance_cm(&plastic, 0.0, 0.0, &[]),
            Some(150_000.0)
        );

        let pylon = PropVisibilityInput {
            stem: "PYLON_01".into(),
            psi: "DATA:/GRAPH/PROPS/HIGHVOLTAGE_PYLON.PSI".into(),
            lod0_max_dim_m: 12.0,
            world_pos_cm: DVec3::ZERO,
            existing_draw_cm: 0.0,
        };
        assert_eq!(compute_draw_distance_cm(&pylon, 0.0, 0.0, &[]), None);
    }

    #[test]
    fn banner_along_500m_open_straight_gets_at_least_600m() {
        let route = [[0.0, 0.0, 0.0], [500.0, 0.0, 0.0]];
        let props = [make_stage_prop(
            "SM_CMN_BANNER_FANATEC",
            3.0,
            [500.0, 6.0, 0.0],
            0.0,
        )];

        let results = evaluate_stage_prop_visibility(&props, &route);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].category, VisibilityCategory::Sign);
        assert!(
            results[0].open_approach_m >= 499.0,
            "expected ~500 m open approach, got {}",
            results[0].open_approach_m
        );
        assert!(
            results[0].draw_distance_cm >= 60_000.0,
            "expected >= 600 m (60_000 cm), got {} cm",
            results[0].draw_distance_cm
        );

        let distances = compute_stage_prop_draw_distances_cm(&props, &route);
        assert!((distances[0] - results[0].draw_distance_cm).abs() < 1e-3);
    }

    #[test]
    fn coherent_grouping_raises_trailing_banner_row_to_leader() {
        // 500 m straight into a sharp crest that cuts off open approach past x = 500 m.
        let route = [
            [0.0, 0.0, 0.0],
            [500.0, 0.0, 0.0],
            [525.0, 0.0, 6.0],
            [550.0, 0.0, 0.0],
            [575.0, 0.0, 0.0],
        ];
        // Leading banner sits at the 500 m straight end (open_approach_m >= 500 m -> 600 m).
        // Trailing banners sit beyond the crest 10 m apart spanning 40 m (beyond a single 12 m star radius).
        let props = [
            make_stage_prop("SM_CMN_BANNER_FANATEC", 3.0, [500.0, 6.0, 0.0], 0.0),
            make_stage_prop("SM_CMN_BANNER_FANATEC", 3.0, [510.0, 6.0, 0.0], 0.0),
            make_stage_prop("SM_CMN_BANNER_FANATEC", 3.0, [520.0, 6.0, 0.0], 0.0),
            make_stage_prop("SM_CMN_BANNER_FANATEC", 3.0, [530.0, 6.0, 0.0], 0.0),
            make_stage_prop("SM_CMN_BANNER_FANATEC", 3.0, [540.0, 6.0, 0.0], 0.0),
        ];

        let isolated = compute_stage_prop_draw_distances_cm(&props[4..5], &route);
        assert!(
            isolated[0] < 60_000.0,
            "trailing banner alone should stay below 600 m behind the crest, got {} cm",
            isolated[0]
        );

        let grouped = compute_stage_prop_draw_distances_cm(&props, &route);
        let leader = grouped[0];
        assert!(
            leader >= 60_000.0,
            "leader should be >= 600 m, got {leader} cm"
        );
        for (idx, &dist_cm) in grouped.iter().enumerate() {
            assert!(
                (dist_cm - leader).abs() < 1e-3,
                "banner {idx} ({dist_cm} cm) should match leader ({leader} cm)"
            );
        }
    }

    #[test]
    fn tall_landmarks_never_distance_cull() {
        let route = [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]];
        let props = [
            make_stage_prop("SM_ADVERTISINGBALLOON", 10.06, [50.0, 20.0, 0.0], 400.0),
            make_stage_prop("SM_ARCH_START_DE", 6.13, [0.0, 0.0, 0.0], 700.0),
            make_stage_prop("SM_TOWER_PANZERPLATTE", 18.73, [10.0, 15.0, 0.0], 1_500.0),
            // A small prop next to the arch must NOT inherit unlimited (0.0) culling.
            make_stage_prop("SM_CMN_HAYSTACK_ADAC", 2.36, [4.0, 3.0, 0.0], 0.0),
        ];

        let results = evaluate_stage_prop_visibility(&props, &route);
        for (idx, res) in results.iter().enumerate().take(3) {
            assert_eq!(res.category, VisibilityCategory::Landmark);
            assert!(
                res.draw_distance_cm == 0.0,
                "landmark {idx} must be unlimited (0.0), got {}",
                res.draw_distance_cm
            );
        }
        assert_eq!(results[3].category, VisibilityCategory::Prop);
        assert!(
            results[3].draw_distance_cm > 0.0 && results[3].draw_distance_cm <= 120_000.0,
            "haystack next to arch must stay bounded, got {} cm",
            results[3].draw_distance_cm
        );
    }

    #[test]
    fn small_props_behind_tight_hairpin_stay_bounded() {
        // 500 m fast straight -> 180-deg tight hairpin -> short 25 m exit leg.
        let route = [
            [0.0, 0.0, 0.0],
            [500.0, 0.0, 0.0],
            [508.0, 8.0, 0.0],
            [500.0, 16.0, 0.0],
            [475.0, 16.0, 0.0],
        ];
        // Tiny stakes tucked behind the hairpin without explicit MaxVisibleDistance.
        let props = [
            make_stage_prop("STICK02", 1.30, [480.0, 20.0, 0.0], 0.0),
            make_stage_prop("BOTTLE_01", 0.35, [478.0, 19.0, 0.0], 0.0),
        ];

        let results = evaluate_stage_prop_visibility(&props, &route);
        assert_eq!(results[0].category, VisibilityCategory::Detail);
        assert!(
            results[0].open_approach_m <= 50.0,
            "hairpin exit should block the 500 m straight, got {} m",
            results[0].open_approach_m
        );
        assert!(
            results[0].draw_distance_cm > 0.0 && results[0].draw_distance_cm <= 25_000.0,
            "STICK02 behind hairpin must stay bounded in (0, 250 m], got {} cm",
            results[0].draw_distance_cm
        );
        assert!(
            results[1].draw_distance_cm > 0.0 && results[1].draw_distance_cm <= 10_000.0,
            "tiny bottle must stay bounded near detail floor, got {} cm",
            results[1].draw_distance_cm
        );
    }

    #[test]
    fn crest_blocks_line_of_sight_and_plasticblocker_is_linear() {
        let route = [[0.0, 0.0, 0.0], [200.0, 0.0, 12.0], [400.0, 0.0, 0.0]];
        let profile = RouteVisibilityProfile::from_route_pts_m(&route);
        assert!(profile.is_some());
        if let Some(p) = profile {
            let (_, reach_start) = p.query([0.0, 0.0, 0.0]);
            assert!(
                reach_start < 350.0,
                "12 m crest at 200 m must block sightline to 400 m, got {reach_start} m"
            );
        }

        let props = [make_stage_prop(
            "PLASTICBLOCKER_01",
            2.07,
            [200.0, 4.0, 12.0],
            0.0,
        )];
        let results = evaluate_stage_prop_visibility(&props, &route);
        assert_eq!(results[0].category, VisibilityCategory::Linear);
        assert!(
            results[0].draw_distance_cm >= 90_000.0,
            "PLASTICBLOCKER must meet linear 900 m floor, got {} cm",
            results[0].draw_distance_cm
        );
    }

    #[test]
    fn short_linear_sign_ground_segments_do_not_demote_to_detail_and_props_floor_at_400m() {
        let route = [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]];
        let props = [
            make_stage_prop("SMALLHIGHWAY_END_01", 1.2, [10.0, 4.0, 0.0], 0.0),
            make_stage_prop("BARRIER_CONCRETE_01", 1.2, [20.0, 4.0, 0.0], 0.0),
            make_stage_prop("FENCE_WOOD_01", 1.2, [30.0, 4.0, 0.0], 0.0),
            make_stage_prop("CLOTH_FENCE_01", 1.2, [40.0, 4.0, 0.0], 0.0),
            make_stage_prop("SIGN_TURN_RIGHT", 1.2, [50.0, 4.0, 0.0], 0.0),
            make_stage_prop("ROCK_SMALL_01", 1.2, [60.0, 4.0, 0.0], 0.0),
            make_stage_prop("SM_GENERIC_PROP", 2.0, [70.0, 4.0, 0.0], 0.0),
        ];

        let results = evaluate_stage_prop_visibility(&props, &route);
        for (idx, min_cm) in [(0, 90_000.0), (1, 90_000.0), (2, 90_000.0), (3, 80_000.0)] {
            assert_eq!(results[idx].category, VisibilityCategory::Linear);
            assert!(
                results[idx].draw_distance_cm >= min_cm,
                "short linear prop {idx} fell below {min_cm} cm: {}",
                results[idx].draw_distance_cm
            );
        }
        assert_eq!(results[4].category, VisibilityCategory::Sign);
        assert!(results[4].draw_distance_cm >= 35_000.0);
        assert_eq!(results[5].category, VisibilityCategory::Ground);
        assert!(results[5].draw_distance_cm >= 45_000.0);
        assert_eq!(results[6].category, VisibilityCategory::Prop);
        assert!(
            results[6].draw_distance_cm >= 40_000.0,
            "prop floor must be >= 400 m (40_000 cm), got {} cm",
            results[6].draw_distance_cm
        );
    }

    #[test]
    fn structure_floor_prevents_adobe_house_pop_in_even_with_high_far_lod_tris() {
        let route = [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]];
        let mut small_house = make_stage_prop("MX_HOUSE_01_02", 8.0, [50.0, 40.0, 0.0], 0.0);
        small_house.far_lod_triangles = Some(12_000);
        let mut brick_house = make_stage_prop("MX_HOUSE_01_02_BRICK", 9.25, [80.0, 40.0, 0.0], 0.0);
        brick_house.far_lod_triangles = Some(5_000);
        let large_building = make_stage_prop("MX_BUILDING_CHURCH", 12.0, [100.0, 60.0, 0.0], 800.0);

        let results =
            evaluate_stage_prop_visibility(&[small_house, brick_house, large_building], &route);
        assert_eq!(results[0].category, VisibilityCategory::Structure);
        assert!(
            results[0].draw_distance_cm >= 180_000.0,
            "house with >10k far-LOD tris must keep >= 1800 m floor, got {} cm",
            results[0].draw_distance_cm
        );
        assert_eq!(results[1].category, VisibilityCategory::Structure);
        assert!(
            results[1].draw_distance_cm >= 180_000.0,
            "house with >4k far-LOD tris must keep >= 1800 m floor, got {} cm",
            results[1].draw_distance_cm
        );
        assert_eq!(results[2].category, VisibilityCategory::Landmark);
        assert_eq!(
            results[2].draw_distance_cm, 0.0,
            "large building (>= 6 m radius / 12 m dim) must be unlimited (0.0)"
        );
    }

    #[test]
    fn snowbanks_cap_tightly_at_280m_while_houses_keep_long_draw_distance() {
        let route = [[0.0, 0.0, 0.0], [600.0, 0.0, 0.0]];
        let props = [
            make_stage_prop("SNOWBLOCK_05", 6.0, [500.0, 4.0, 0.0], 0.0),
            make_stage_prop("SNOW_EMBARKMENT_05", 8.0, [510.0, 4.0, 0.0], 1_800.0),
            make_stage_prop("SNOW_EMBANKMENT_04", 7.0, [520.0, 4.0, 0.0], 1_075.0),
            make_stage_prop("SNOW_BANK_01", 5.0, [530.0, 4.0, 0.0], 0.0),
            make_stage_prop("SNOWDRIFT_01", 4.0, [540.0, 4.0, 0.0], 0.0),
            make_stage_prop("HOUSE_SE_01", 9.0, [550.0, 20.0, 0.0], 0.0),
        ];

        let results = evaluate_stage_prop_visibility(&props, &route);
        for (idx, res) in results.iter().enumerate().take(5) {
            assert_eq!(
                res.category,
                VisibilityCategory::Snowbank,
                "prop {idx} ({}) must classify as Snowbank",
                props[idx].stem
            );
            assert!(
                (22_000.0..=28_000.0).contains(&res.draw_distance_cm),
                "{} must stay in [220 m, 280 m], got {} cm",
                props[idx].stem,
                res.draw_distance_cm
            );
        }
        assert_eq!(results[5].category, VisibilityCategory::Structure);
        assert!(
            results[5].draw_distance_cm >= 180_000.0,
            "HOUSE must stay >= 1800 m, got {} cm",
            results[5].draw_distance_cm
        );
    }

    #[test]
    fn horizon_mountains_and_backdrop_cities_classify_as_unlimited_landmarks() {
        let route = [[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]];
        let props = [
            make_stage_prop("FR_FAR_MOUNTAIN_02", 1_200.0, [2_500.0, 800.0, 0.0], 0.0),
            make_stage_prop("PT_CITY01_SLOPE", 350.0, [1_800.0, -600.0, 0.0], 0.0),
            make_stage_prop("PT_CITY02_HARBOR", 240.0, [2_100.0, -900.0, 0.0], 0.0),
            make_stage_prop("MARPLE_BILLBOARD_L_ROUND", 80.0, [1_400.0, 500.0, 0.0], 0.0),
            make_stage_prop(
                "LANDSCAPES/FR_VALLEY_RING.PSI",
                900.0,
                [3_000.0, 0.0, 0.0],
                0.0,
            ),
            make_stage_prop("HORIZON_RIDGE_01", 400.0, [4_000.0, 200.0, 0.0], 0.0),
        ];

        let results = evaluate_stage_prop_visibility(&props, &route);
        for (idx, res) in results.iter().enumerate() {
            assert_eq!(
                res.category,
                VisibilityCategory::Landmark,
                "{} must classify as Landmark",
                props[idx].stem
            );
            assert!(
                res.category.is_unlimited(),
                "{} must have unlimited draw distance",
                props[idx].stem
            );
            assert_eq!(
                res.draw_distance_cm, 0.0,
                "{} must emit 0.0 cm (never distance cull), got {}",
                props[idx].stem, res.draw_distance_cm
            );
        }
    }
}
