//! ACR 0.7 Two-Tier Crowd System (`CrowdSetup` + `HighResCrowdSetup`),
//! `BC_CrowdManagedAmbientSound_C` OBBs, and Regional `BC_CrowdSystemManager_<Region>_C`.
//!
//! Matches official Supernova ACR 0.7 crowd architecture:
//! - Region-matched `BC_CrowdSystemManager_<Region>_C` (`Alsace`, `Autumn`, `Greece`, `Sweden`,
//!   `Wales`, `Winter`) with `ThresholdTemp = 5.0 °C` seasonal coat switching.
//! - Two-tier per-cell `BC_CrowdSystemSpawnerBakedActor_C`:
//!   - `HighResCrowdSetup`: front-row close-up modular spectators with terrain `SlopeDegrees`.
//!   - `CrowdSetup`: mass-instanced VAT/bone-baked spectators behind the front row.
//! - Deterministic `ue_asset::crowd_spatial::assign_crowd_spatial` assignment preventing adjacent
//!   spectator clones.
//! - `BC_CrowdManagedAmbientSound_C` oriented bounding boxes (`bUseOrientedBox = true`,
//!   `NoiseMakersName = "Horn"`) wrapped around each spectator cluster.

use glam::DVec2;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use ue_asset::crowd_spatial::{CrowdCandidate, CrowdPerson, assign_crowd_spatial};
use ue_asset::umap::CrowdPropType;
use wrcg_formats::route::RoutePoint;
use wrcg_formats::stage_extract::{ClothFenceIr, WrcgSpectatorSpot};

/// Official ACR 0.7 seasonal crowd temperature threshold (°C).
pub const DEFAULT_CROWD_TEMP_THRESHOLD_C: f32 = 5.0;
/// Minimum safe roadside clearance (meters) from route centerline for route-anchored spectator placement.
pub const MIN_CROWD_ROAD_CLEARANCE_M: f64 = 5.8;
/// Minimum safe clearance (meters) from route centerline for spectators behind `.PLM` yellow fences.
const MIN_FENCE_SPECTATOR_ROAD_CLEARANCE_M: f64 = 4.2;
/// Maximum spectators per `CrowdSetup` spawner so local element offsets stay compact (`< 10 m`).
const MAX_SPECTATORS_PER_SPAWNER: usize = 12;
/// Hard horizontal radius cap (UE5 cm) from a spawner's `Root` anchor to any spectator element.
const MAX_SPAWNER_LOCAL_RADIUS_CM: f64 = 850.0;
/// Default WRCG `.PLM` spectator thinning fraction (`crowd_spawn.fraction`).
pub const WR_CROWD_DEFAULT_FRACTION: f64 = 0.55;
/// Default WRCG `.PLM` spectator spatial cluster cell edge in meters (`crowd_spawn.cluster_m`).
pub const WR_CROWD_DEFAULT_CLUSTER_M: f64 = 12.0;
/// Default spacing between red smoke flare cells in meters (`crowd_spawn.flare_spacing_m`).
pub const WR_CROWD_DEFAULT_FLARE_SPACING_M: f64 = 40.0;
/// Legacy `MIN_ROUTE_M`: nobody closer than this to the route centerline (meters).
pub const MIN_WRCG_SPECTATOR_ROUTE_M: f64 = 2.0;
/// Tighter centerline clearance (meters) for artist-placed safety officials standing behind
/// start-ramp barriers or beside shoulder ambulances.
const MIN_WRCG_OFFICIAL_ROUTE_M: f64 = 3.0;
/// Legacy `MAX_ROUTE_M`: spectators farther than this are outside the detailed terrain (meters).
pub const MAX_WRCG_SPECTATOR_ROUTE_M: f64 = 120.0;
/// Legacy `FLARE_MIN_GROUP`: groups at least this large receive a front-row red smoke flare.
const WRCG_FLARE_MIN_GROUP: usize = 3;
/// Legacy `FLARE_EVERY`: one additional flare per this many spectators in a group.
const WRCG_FLARE_EVERY: usize = 8;
/// WRCG table chairs are clustered at the legacy 8 m `CLUSTER_M` cell size.
const WRCG_SEATED_CLUSTER_M: f64 = 8.0;
/// Safe per-spawner element cap verified against stock ACR `BC_CrowdSystemSpawnerBakedActor_C`
/// (official `GreeceS3Elatia` cells carry up to 27 elements; legacy Panzerplatte up to 28).
const WRCG_MAX_SPECTATORS_PER_SPAWNER: usize = 32;
/// Safe spawner local radius verified against stock ACR spawners (official cells reach ~23 m).
const WRCG_MAX_SPAWNER_LOCAL_RADIUS_CM: f64 = 1_800.0;

/// Legacy WRCG `crowd_spawn` tuning used by the PLM spectator planner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrowdSpawnOptions {
    /// Fraction of spots kept per spatial cell (`0.33333` = legacy Panzerplatte).
    pub fraction: f64,
    /// Spatial cluster cell edge in meters (`12.0` m = legacy's 243 Panzerplatte spawners).
    pub cluster_m: f64,
    /// Red-flare cell spacing in meters (`40.0` m; `0.0` disables spacing).
    pub flare_spacing_m: f64,
}

impl Default for CrowdSpawnOptions {
    fn default() -> Self {
        Self {
            fraction: WR_CROWD_DEFAULT_FRACTION,
            cluster_m: WR_CROWD_DEFAULT_CLUSTER_M,
            flare_spacing_m: WR_CROWD_DEFAULT_FLARE_SPACING_M,
        }
    }
}

/// Official ACR 0.7 `BC_CrowdSystemManager_<Region>_C` regional variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CrowdRegion {
    #[default]
    Alsace,
    Autumn,
    Greece,
    Sweden,
    Wales,
    Winter,
}

impl CrowdRegion {
    /// Exact official ACR 0.7 Blueprint class name for this region's crowd manager.
    #[must_use]
    pub const fn manager_blueprint_class(self) -> &'static str {
        match self {
            Self::Alsace => "BC_CrowdSystemManager_Alsace_C",
            Self::Autumn => "BC_CrowdSystemManager_Autumn_C",
            Self::Greece => "BC_CrowdSystemManager_Greece_C",
            Self::Sweden => "BC_CrowdSystemManager_Sweden_C",
            Self::Wales => "BC_CrowdSystemManager_Wales_C",
            Self::Winter => "BC_CrowdSystemManager_Winter_C",
        }
    }

    /// Infer the closest official ACR 0.7 crowd manager region from stage/location metadata.
    #[must_use]
    pub fn from_stage_hint(hint: &str, is_snow: bool) -> Self {
        let upper = hint.trim().to_ascii_uppercase();
        if upper.contains("SWEDEN") || upper.starts_with("SE_") || upper.starts_with("SE2_") {
            Self::Sweden
        } else if is_snow
            || upper.contains("LIVIGNO")
            || upper.contains("MONTE")
            || upper.contains("NORWAY")
        {
            Self::Winter
        } else if upper.contains("WALES")
            || upper.starts_with("GB_")
            || upper.contains("YPRES")
            || upper.contains("CHILE")
            || upper.contains("NEWZEALAND")
            || upper.contains("NEW_ZEALAND")
        {
            Self::Wales
        } else if upper.contains("GREECE")
            || upper.contains("ACROPOLIS")
            || upper.contains("SPAIN")
            || upper.contains("PORTUGAL")
            || upper.contains("TURKEY")
            || upper.contains("MEXICO")
            || upper.contains("KENYA")
            || upper.contains("SARDEGNA")
            || upper.contains("ARGENTINA")
            || upper.contains("CORSE")
            || upper.contains("SANREMO")
        {
            Self::Greece
        } else if upper.contains("JAPAN")
            || upper.starts_with("JP_")
            || upper.contains("WRCGJP")
            || upper.contains("OKAZAKI")
            || upper.contains("FINLAND")
        {
            Self::Autumn
        } else {
            Self::Alsace
        }
    }
}

/// Official ACR 0.7 two-tier crowd spawner tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CrowdTier {
    /// Close-up front-row modular skeletal characters (`SetupTag = "HighResCrowdSetup"`).
    HighRes,
    /// Mass-instanced VAT/bone-baked spectators (`SetupTag = "CrowdSetup"`).
    MassInstanced,
}

impl CrowdTier {
    #[must_use]
    pub const fn setup_tag(self) -> &'static str {
        match self {
            Self::HighRes => "HighResCrowdSetup",
            Self::MassInstanced => "CrowdSetup",
        }
    }
}

/// Verified ACR 0.7 stock `CrowdSetup` (`DA_CrowdMeshTypes_Autumn`) spectator `RepresentationId`s
/// with full ISM LOD visibility at all distances and no 40-actor cap.
pub const ACR07_CROWD_SETUP_IDS: &[&str] = &[
    "Corey_Autumn",
    "Simon_Autumn",
    "Spectator01_Autumn",
    "Nathan_Autumn",
    "Paige_Autumn",
    "Christine_Autumn",
    "Janet_Autumn",
    "Ryo_Autumn",
];
/// Verified ACR 0.7 stock `HighResCrowdSetup` spectator head `RepresentationId`s.
pub const ACR07_CROWD_HEAD_IDS: &[&str] = &[
    "Head004", "Head006", "Head008", "Head009", "Head010", "Head012", "Head013", "Head014",
];
/// Verified ACR 0.7 stock `HighResCrowdSetup` spectator body `RepresentationId`s (`AdditionalMeshes`).
pub const ACR07_CROWD_BODY_IDS: &[&str] = &["CrowdSpringMale01", "CrowdSpringFemale01"];
/// Verified ACR 0.7 stock optional spectator accessory `RepresentationId`s (`AdditionalMeshes`).
pub const ACR07_CROWD_ACCESSORY_IDS: &[&str] = &["RainHat", "CameraA1", "Umbrella"];

/// Individual spectator placement inside a `BC_CrowdSystemSpawnerBakedActor_C`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrowdSpectatorPlacement {
    /// World position in UE5 Z-up cm.
    pub position_cm: [f64; 3],
    /// Facing yaw in UE5 degrees (pointing toward the stage centerline).
    pub yaw_deg: f64,
    /// Local terrain slope angle in degrees for upright/slope alignment.
    pub slope_degrees: f32,
    /// Verified ACR 0.7 head `RepresentationId` (`Head004`..`Head014`).
    pub representation_id: String,
    /// Verified ACR 0.7 body mesh `RepresentationId` (`CrowdSpringMale01` / `CrowdSpringFemale01`).
    #[serde(default)]
    pub body_mesh_id: String,
    /// Optional verified ACR 0.7 accessory mesh (`RainHat`, `CameraA1`, `Umbrella`).
    #[serde(default)]
    pub accessory_mesh_id: Option<String>,
    pub clothes_id: i32,
    pub skin_id: i32,
    pub look_at_track: bool,
    /// ACR `CrowdSystemAttributes.AttributesMap["PropType"]` add-mesh kind (`None`, `Chair`, `Smoke`).
    #[serde(default)]
    pub prop_type: CrowdPropType,
}

impl CrowdSpectatorPlacement {
    /// Local transform offset in UE5 cm relative to the owning spawner's `Root` world anchor.
    #[must_use]
    pub fn local_position_cm(&self, anchor_cm: [f64; 3]) -> [f64; 3] {
        [
            self.position_cm[0] - anchor_cm[0],
            self.position_cm[1] - anchor_cm[1],
            self.position_cm[2] - anchor_cm[2],
        ]
    }
}

/// Per-cell `BC_CrowdSystemSpawnerBakedActor_C` specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrowdSpawnerActorSpec {
    pub actor_name: String,
    pub setup_tag: String,
    pub tier: CrowdTier,
    pub cell_xy: [i32; 2],
    /// World anchor (`Root.RelativeLocation`) in UE5 cm; spectator elements are emitted in local
    /// coordinates relative to this anchor.
    #[serde(default)]
    pub anchor_cm: [f64; 3],
    pub spectators: Vec<CrowdSpectatorPlacement>,
}

/// `BC_CrowdManagedAmbientSound_C` oriented audio volume wrapping a spectator cluster.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrowdAmbientAudioObb {
    pub actor_name: String,
    pub use_oriented_box: bool,
    /// Box center in UE5 Z-up cm.
    pub center_cm: [f64; 3],
    /// Box heading yaw in UE5 degrees aligned with road tangent.
    pub yaw_deg: f64,
    /// Box half-extents `(hx, hy, hz)` in UE5 cm.
    pub extent_cm: [f64; 3],
    pub group_size: u32,
    pub noise_makers_name: String,
}

/// Optional heightfield reference for ground-snapping spectators and computing `SlopeDegrees`.
#[derive(Debug, Clone, Copy)]
pub struct CrowdTerrainGrid<'a> {
    pub heights_m: &'a [f32],
    pub width: usize,
    pub height: usize,
    pub origin_xy_m: [f64; 2],
    pub cell_m: f64,
}

impl CrowdTerrainGrid<'_> {
    fn sample_height_and_slope(&self, x_m: f64, y_m: f64, fallback_z_m: f64) -> (f64, f32) {
        let gx = ((x_m - self.origin_xy_m[0]) / self.cell_m).round() as isize;
        let gy = ((y_m - self.origin_xy_m[1]) / self.cell_m).round() as isize;
        if gx < 1 || gy < 1 || (gx as usize) + 1 >= self.width || (gy as usize) + 1 >= self.height {
            return (fallback_z_m, 0.0);
        }
        let x = gx as usize;
        let y = gy as usize;
        let h_c = f64::from(self.heights_m[y * self.width + x]);
        let h_l = f64::from(self.heights_m[y * self.width + (x - 1)]);
        let h_r = f64::from(self.heights_m[y * self.width + (x + 1)]);
        let h_d = f64::from(self.heights_m[(y - 1) * self.width + x]);
        let h_u = f64::from(self.heights_m[(y + 1) * self.width + x]);
        let dz_dx = (h_r - h_l) / (2.0 * self.cell_m);
        let dz_dy = (h_u - h_d) / (2.0 * self.cell_m);
        let slope_deg = dz_dx.hypot(dz_dy).atan().to_degrees() as f32;
        (h_c, slope_deg)
    }
}

/// Complete ACR 0.7 two-tier crowd + ambient audio plan for a stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageCrowdPlan {
    pub manager_region: CrowdRegion,
    pub manager_class: String,
    pub temp_threshold_c: f32,
    pub spawners: Vec<CrowdSpawnerActorSpec>,
    pub audio_obbs: Vec<CrowdAmbientAudioObb>,
}

impl StageCrowdPlan {
    #[must_use]
    pub fn total_spectators(&self) -> usize {
        self.spawners.iter().map(|s| s.spectators.len()).sum()
    }
}

/// Vertical tolerance (m) when applying a nearby road/shoulder elevation floor so elevated
/// bridges or buried tunnels never teleport spectators onto another deck.
const CROWD_ROAD_FLOOR_MAX_DZ_M: f32 = 3.0;

/// Re-snap every spectator/official in `plan` onto the **final conformed terrain** surface
/// (never pre-conformed `.PWS` heights or buried `.PLM` Z), clamping up to `road_z` whenever a
/// spectator stands over a ground road/shoulder footprint within [`CROWD_ROAD_FLOOR_MAX_DZ_M`].
/// Recomputes each spawner's `anchor_cm` to stay aligned with its updated spectators.
pub fn snap_crowd_plan_to_surface(
    plan: &mut StageCrowdPlan,
    shift_m: [f32; 3],
    sample_surface_z_and_slope: impl Fn(f32, f32) -> Option<(f32, f32)>,
    sample_road_z: impl Fn(f32, f32) -> Option<f32>,
) {
    for spawner in &mut plan.spawners {
        let mut changed = false;
        for spec in &mut spawner.spectators {
            let wx = (spec.position_cm[0] * 0.01 + f64::from(shift_m[0])) as f32;
            let wy = (-spec.position_cm[1] * 0.01 + f64::from(shift_m[1])) as f32;
            let prev_z_m = (spec.position_cm[2] * 0.01 + f64::from(shift_m[2])) as f32;
            let (mut target_z_m, slope_deg) =
                sample_surface_z_and_slope(wx, wy).unwrap_or((prev_z_m, spec.slope_degrees));
            if let Some(road_z_m) = sample_road_z(wx, wy)
                && road_z_m.is_finite()
                && (road_z_m - target_z_m).abs() <= CROWD_ROAD_FLOOR_MAX_DZ_M
                && road_z_m > target_z_m
            {
                target_z_m = road_z_m;
            }
            if target_z_m.is_finite() {
                spec.position_cm[2] = (f64::from(target_z_m) - f64::from(shift_m[2])) * 100.0;
                spec.slope_degrees = slope_deg;
                changed = true;
            }
        }
        if changed {
            spawner.anchor_cm = if spawner.actor_name.contains("_W") {
                compute_wrcg_spawner_anchor_cm(&spawner.spectators)
            } else {
                compute_spawner_anchor_cm(&spawner.spectators)
            };
        }
    }
}

/// Plan ACR 0.7 `CrowdSetup` spectator clusters along the stage route, assigning spatially diverse
/// appearances via `assign_crowd_spatial` and emitting matching `BC_CrowdManagedAmbientSound_C` OBBs.
#[must_use]
pub fn plan_stage_crowds(
    route: &[RoutePoint],
    shift_m: [f32; 3],
    terrain: Option<CrowdTerrainGrid<'_>>,
    region: CrowdRegion,
) -> StageCrowdPlan {
    plan_stage_crowds_with_fences(route, shift_m, terrain, region, &[])
}

/// Plan ACR 0.7 `CrowdSetup` spectator clusters anchored directly behind extracted `.PLM` yellow
/// safety fences (`NetCloth` / `LargeNetCloth` / `DE_FENCE`) plus start/hairpin route anchors,
/// using proven `DA_CrowdMeshTypes_Autumn` IDs (`Skin` `0..3`, `Clothes` `0..10`) for full ISM LOD
/// visibility with zero 40-actor cap.
#[must_use]
pub fn plan_stage_crowds_with_fences(
    route: &[RoutePoint],
    shift_m: [f32; 3],
    terrain: Option<CrowdTerrainGrid<'_>>,
    region: CrowdRegion,
    cloth_fences: &[ClothFenceIr],
) -> StageCrowdPlan {
    if route.len() < 10 {
        return empty_stage_crowd_plan(region);
    }

    let pool = default_crowd_setup_candidate_pool(region);
    let mut acc = FenceCrowdAccumulator::default();

    // 1. Primary clusters: directly behind extracted `.PLM` yellow spectator safety fences.
    build_fence_spectators_and_obbs(route, cloth_fences, shift_m, terrain, &mut acc);

    // 2. Fallback / start & corner clusters along the route where no fence cluster is nearby.
    let zone_anchors = select_spectator_zone_anchors(route, &acc.covered_zone_xy_m);
    let (route_placements, route_obbs) =
        build_zone_spectators_and_obbs(route, &zone_anchors, shift_m, terrain, acc.next_zone_idx);
    let mut placements = acc.placements;
    let mut audio_obbs = acc.audio_obbs;
    placements.extend(route_placements);
    audio_obbs.extend(route_obbs);

    // Run deterministic 600 cm spatial diversity assignment across all spectators.
    assign_crowd_appearances(&pool, placements.iter_mut().map(|(_, _, p)| p));

    // Group per spectator zone & split into compact clusters (<= 12 people, < 10 m radius) so
    // every spawner's `Root` anchor sits tightly around its spectator elements.
    let mut grouped: BTreeMap<(usize, CrowdTier), Vec<CrowdSpectatorPlacement>> = BTreeMap::new();
    for (zone_idx, tier, placement) in placements {
        grouped.entry((zone_idx, tier)).or_default().push(placement);
    }

    let mut spawners = Vec::new();
    for ((zone_idx, tier), spectators) in grouped {
        for (chunk_idx, chunk_vec) in split_spectators_spatially(
            spectators,
            MAX_SPECTATORS_PER_SPAWNER,
            MAX_SPAWNER_LOCAL_RADIUS_CM,
        )
        .into_iter()
        .enumerate()
        {
            let anchor_cm = compute_spawner_anchor_cm(&chunk_vec);
            let cell_xy = [
                (anchor_cm[0] / 35_000.0).floor() as i32,
                (anchor_cm[1] / 35_000.0).floor() as i32,
            ];
            let actor_name = if chunk_idx == 0 {
                format!("BC_CrowdSpawner_{}_Z{zone_idx:03}", tier.setup_tag())
            } else {
                format!(
                    "BC_CrowdSpawner_{}_Z{zone_idx:03}_{chunk_idx:02}",
                    tier.setup_tag()
                )
            };
            spawners.push(CrowdSpawnerActorSpec {
                actor_name,
                setup_tag: tier.setup_tag().to_string(),
                tier,
                cell_xy,
                anchor_cm,
                spectators: chunk_vec,
            });
        }
    }

    StageCrowdPlan {
        manager_region: region,
        manager_class: region.manager_blueprint_class().to_string(),
        temp_threshold_c: DEFAULT_CROWD_TEMP_THRESHOLD_C,
        spawners,
        audio_obbs,
    }
}

fn empty_stage_crowd_plan(region: CrowdRegion) -> StageCrowdPlan {
    StageCrowdPlan {
        manager_region: region,
        manager_class: region.manager_blueprint_class().to_string(),
        temp_threshold_c: DEFAULT_CROWD_TEMP_THRESHOLD_C,
        spawners: Vec::new(),
        audio_obbs: Vec::new(),
    }
}

/// Deterministic 600 cm spatial diversity assignment shared by every crowd planner.
fn assign_crowd_appearances<'a>(
    pool: &[CrowdCandidate],
    placements: impl IntoIterator<Item = &'a mut CrowdSpectatorPlacement>,
) {
    let mut refs: Vec<&mut CrowdSpectatorPlacement> = placements.into_iter().collect();
    let mut spatial_people: Vec<CrowdPerson> = refs
        .iter()
        .enumerate()
        .map(|(idx, p)| CrowdPerson {
            actor_idx: 0,
            element_idx: idx,
            key: format!("spec_{idx:05}"),
            x: p.position_cm[0].round() as i64,
            y: p.position_cm[1].round() as i64,
            z: p.position_cm[2].round() as i64,
            choice: 0,
        })
        .collect();
    assign_crowd_spatial(&mut spatial_people, pool);
    for (person, placement) in spatial_people.iter().zip(refs.iter_mut()) {
        if let Some(cand) = pool.get(person.choice) {
            placement
                .representation_id
                .clone_from(&cand.representation_id);
            placement.clothes_id = cand.clothes;
            placement.skin_id = cand.skin;
            placement.body_mesh_id.clear();
            placement.accessory_mesh_id = None;
        }
    }
}

/// UE5 yaw in degrees (`[0, 360)`) that turns a crowd character's local `+Y` toward a WRCG
/// world-space XY target from a WRCG world-space XY position. WRCG world `(x, y)` maps to UE
/// `(x, -y)`, and the legacy planner subtracts `90°` because characters face local `+Y`.
#[must_use]
pub fn crowd_yaw_toward_wrcg_point(spectator_xy_m: [f64; 2], target_xy_m: [f64; 2]) -> f64 {
    let dx_ue = target_xy_m[0] - spectator_xy_m[0];
    let dy_ue = -(target_xy_m[1] - spectator_xy_m[1]);
    (dy_ue.atan2(dx_ue).to_degrees() - 90.0).rem_euclid(360.0)
}

/// Default horizontal padding (meters) around solid prop OBBs when rejecting standing spectators.
pub const CROWD_OBSTACLE_PAD_M: f64 = 0.35;
/// Horizontal padding (meters) used when nudging start/end sequence marshals clear of props.
pub const MARSHAL_OBSTACLE_PAD_M: f64 = 0.75;
/// Minimum vertical clearance above spectator ground Z (meters) for overhead props (arches/bridges).
const OVERHEAD_CLEARANCE_Z_M: f64 = 2.0;
/// Minimum top Z above spectator ground Z (meters) for a prop to be tall enough to block standing people.
const MIN_BLOCKING_TOP_Z_M: f64 = 0.15;
/// Lateral outward nudge step (meters) and step count for clearing start/end sequence marshals.
const MARSHAL_NUDGE_STEP_M: f64 = 0.5;
const MARSHAL_NUDGE_MAX_STEPS: usize = 6;

/// Returns `true` ONLY for real man-made building/structure props (never rocks, cliffs,
/// boulders, stones, scarps, walls, fences, barriers, signs, or poles).
#[must_use]
pub fn is_building_prop_token(name: &str, psi_path: &str) -> bool {
    const BUILDING_TOKENS: &[&str] = &[
        "HOUSE",
        "BUILDING",
        "BARN",
        "SHED",
        "CABIN",
        "GARAGE",
        "CHURCH",
        "CHAPEL",
        "MILL",
        "WAREHOUSE",
        "FACTORY",
        "COTTAGE",
        "VILLA",
        "SILO",
        "TOWER",
        "HANGAR",
        "STATION",
        "HOTEL",
        "CAFE",
        "SHOP",
        "MARKET",
        "SCHOOL",
        "FARM",
        "TENT",
        "CANOPY",
        "GAZEBO",
        "KIOSK",
        "STAND",
        "GRANDSTAND",
        "TRIBUNE",
        "BRIDGE",
        "VIADUCT",
        "TUNNEL",
        "CONTAINER",
    ];
    const NON_BUILDING_SUBSTRINGS: &[&str] = &[
        "ROCK",
        "CLIFF",
        "BOULDER",
        "SCARP",
        "ROCHER",
        "STONEWALL",
        "FENCE",
        "BARRIER",
        "SIGNPOST",
        "SIGNBOARD",
        "LIGHTPOLE",
        "FLAGPOLE",
    ];
    const NON_BUILDING_TOKENS: &[&str] = &[
        "ROCK", "CLIFF", "BOULDER", "STONE", "SCARP", "WALL", "FENCE", "BARRIER", "SIGN", "POLE",
        "ROCHER",
    ];
    let hay = format!("{name} {psi_path}").to_ascii_uppercase();
    if NON_BUILDING_SUBSTRINGS.iter().any(|sub| hay.contains(sub)) {
        return false;
    }
    let mut has_building = false;
    for raw_tok in hay.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw_tok.is_empty() {
            continue;
        }
        let stem = raw_tok.trim_end_matches(|c: char| c.is_ascii_digit());
        if NON_BUILDING_TOKENS.contains(&raw_tok) || NON_BUILDING_TOKENS.contains(&stem) {
            return false;
        }
        if BUILDING_TOKENS.contains(&raw_tok) || BUILDING_TOKENS.contains(&stem) {
            has_building = true;
        }
    }
    has_building
}

/// Returns `true` for parked or static rally/service vehicle props (word-token matched so
/// `SCARP`/`CARPET`/`BARRICADE` never false-match) so nearby `.PWS` shrubs and low tree boughs
/// maintain extra clearance around vehicle silhouettes.
#[must_use]
pub fn is_vehicle_prop_token(name: &str, psi_path: &str) -> bool {
    const VEHICLE_TOKENS: &[&str] = &[
        "AMBULANCE",
        "VAN",
        "CAR",
        "CARAVAN",
        "TRUCK",
        "CAMPER",
        "FIRETRUCK",
        "POLICE",
    ];
    let hay = format!("{name} {psi_path}").to_ascii_uppercase();
    hay.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|raw_tok| {
            if raw_tok.is_empty() {
                return false;
            }
            let stem = raw_tok.trim_end_matches(|c: char| c.is_ascii_digit());
            VEHICLE_TOKENS.contains(&raw_tok) || VEHICLE_TOKENS.contains(&stem)
        })
}

/// World-space horizontal oriented bounding box (OBB) of a placed solid prop in WRCG meters,
/// used for map-universal crowd, marshal, grass, and building-only tall-tree clearance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PropObstacleObb {
    /// World-space center `(x, y)` in WRCG meters.
    pub center_xy_m: [f64; 2],
    /// Orthonormal local X axis projected to world XY.
    pub axis_x_xy: [f64; 2],
    /// Orthonormal local Y axis projected to world XY.
    pub axis_y_xy: [f64; 2],
    /// Half-extents `(hx, hy)` along `(axis_x_xy, axis_y_xy)` in WRCG meters.
    pub half_extents_m: [f64; 2],
    /// World-space minimum Z of the prop bounding box in WRCG meters.
    pub min_z_m: f64,
    /// World-space maximum Z of the prop bounding box in WRCG meters.
    pub max_z_m: f64,
    /// True only for man-made structures ([`is_building_prop_token`]), so tall trees are never
    /// stripped across large cliff/rock assemblies.
    pub is_building: bool,
    /// True for parked/static vehicle props ([`is_vehicle_prop_token`]), adding wider shrub
    /// padding and blocking overhanging tall trees.
    pub is_vehicle: bool,
}

impl PropObstacleObb {
    /// True when a standing person at `(wx_m, wy_m, ground_z_m)` falls inside this solid prop's
    /// padded horizontal OBB and vertical blocking range.
    #[must_use]
    pub fn contains_standing_person(
        &self,
        wx_m: f64,
        wy_m: f64,
        ground_z_m: f64,
        pad_m: f64,
    ) -> bool {
        if self.min_z_m > ground_z_m + OVERHEAD_CLEARANCE_Z_M
            || self.max_z_m < ground_z_m + MIN_BLOCKING_TOP_Z_M
        {
            return false;
        }
        let dx = wx_m - self.center_xy_m[0];
        let dy = wy_m - self.center_xy_m[1];
        let lx = (dx * self.axis_x_xy[0] + dy * self.axis_x_xy[1]).abs();
        let ly = (dx * self.axis_y_xy[0] + dy * self.axis_y_xy[1]).abs();
        lx <= self.half_extents_m[0] + pad_m && ly <= self.half_extents_m[1] + pad_m
    }
}

/// True when a standing person at `(wx_m, wy_m, ground_z_m)` overlaps any solid prop OBB.
#[must_use]
pub fn is_blocked_by_prop_obstacles(
    wx_m: f64,
    wy_m: f64,
    ground_z_m: f64,
    obstacles: &[PropObstacleObb],
    pad_m: f64,
) -> bool {
    obstacles
        .iter()
        .any(|obb| obb.contains_standing_person(wx_m, wy_m, ground_z_m, pad_m))
}

/// Nudge a WRCG `(x, y)` anchor laterally outward along `outward_xy` in `0.5 m` steps (up to
/// `3.0 m`) until it clears every solid prop OBB padded by `pad_m`. Never moves inward toward
/// the road; returns the original XY if every candidate step is blocked.
#[must_use]
pub fn nudge_clear_of_prop_obstacles(
    xy_m: [f64; 2],
    outward_xy: [f64; 2],
    ground_z_m: f64,
    obstacles: &[PropObstacleObb],
    pad_m: f64,
) -> [f64; 2] {
    if obstacles.is_empty()
        || !is_blocked_by_prop_obstacles(xy_m[0], xy_m[1], ground_z_m, obstacles, pad_m)
    {
        return xy_m;
    }
    let len = outward_xy[0].hypot(outward_xy[1]);
    if len <= 1e-6 {
        return xy_m;
    }
    let ux = outward_xy[0] / len;
    let uy = outward_xy[1] / len;
    for step in 1..=MARSHAL_NUDGE_MAX_STEPS {
        let dist = step as f64 * MARSHAL_NUDGE_STEP_M;
        let cand = [xy_m[0] + ux * dist, xy_m[1] + uy * dist];
        if !is_blocked_by_prop_obstacles(cand[0], cand[1], ground_z_m, obstacles, pad_m) {
            return cand;
        }
    }
    xy_m
}

/// Plan ACR 0.7 crowds from the extracted WRCG `.PLM` spectator graph (`Public*` / `PublicVA*` /
/// `PublicMA*` / `Spectator*` nodes plus `START_ZONE/CHAISE_*` table chairs), falling back to the
/// fence/zone planner only when a stage has zero PLM spectator spots.
#[must_use]
pub fn plan_stage_crowds_with_spectators(
    route: &[RoutePoint],
    shift_m: [f32; 3],
    terrain: Option<CrowdTerrainGrid<'_>>,
    region: CrowdRegion,
    cloth_fences: &[ClothFenceIr],
    wrcg_spectators: &[WrcgSpectatorSpot],
) -> StageCrowdPlan {
    plan_stage_crowds_with_spectators_and_obstacles(
        route,
        shift_m,
        terrain,
        region,
        cloth_fences,
        wrcg_spectators,
        &[],
    )
}

/// [`plan_stage_crowds_with_spectators`] with map-universal solid-prop OBB clearance
/// (`pad = 0.35 m`) applied to standing spectators before thinning, grouping, and `HighRes`
/// front-row promotion.
#[must_use]
pub fn plan_stage_crowds_with_spectators_and_obstacles(
    route: &[RoutePoint],
    shift_m: [f32; 3],
    terrain: Option<CrowdTerrainGrid<'_>>,
    region: CrowdRegion,
    cloth_fences: &[ClothFenceIr],
    wrcg_spectators: &[WrcgSpectatorSpot],
    prop_obstacles: &[PropObstacleObb],
) -> StageCrowdPlan {
    plan_wrcg_crowd_request(&WrcgCrowdPlanRequest {
        route,
        shift_m,
        terrain,
        region,
        cloth_fences,
        wrcg_spectators,
        prop_obstacles,
        options: CrowdSpawnOptions::default(),
    })
}

/// [`plan_stage_crowds_with_spectators`] with explicit legacy `crowd_spawn` tuning.
#[must_use]
pub fn plan_stage_crowds_with_spectators_and_options(
    route: &[RoutePoint],
    shift_m: [f32; 3],
    terrain: Option<CrowdTerrainGrid<'_>>,
    region: CrowdRegion,
    cloth_fences: &[ClothFenceIr],
    wrcg_spectators: &[WrcgSpectatorSpot],
    options: CrowdSpawnOptions,
) -> StageCrowdPlan {
    plan_wrcg_crowd_request(&WrcgCrowdPlanRequest {
        route,
        shift_m,
        terrain,
        region,
        cloth_fences,
        wrcg_spectators,
        prop_obstacles: &[],
        options,
    })
}

struct WrcgCrowdPlanRequest<'a> {
    route: &'a [RoutePoint],
    shift_m: [f32; 3],
    terrain: Option<CrowdTerrainGrid<'a>>,
    region: CrowdRegion,
    cloth_fences: &'a [ClothFenceIr],
    wrcg_spectators: &'a [WrcgSpectatorSpot],
    prop_obstacles: &'a [PropObstacleObb],
    options: CrowdSpawnOptions,
}

fn plan_wrcg_crowd_request(req: &WrcgCrowdPlanRequest<'_>) -> StageCrowdPlan {
    if req.route.len() < 10 {
        return empty_stage_crowd_plan(req.region);
    }
    if req.wrcg_spectators.is_empty() {
        return plan_stage_crowds_with_fences(
            req.route,
            req.shift_m,
            req.terrain,
            req.region,
            req.cloth_fences,
        );
    }
    plan_wrcg_spectator_crowds(req)
}

#[derive(Clone)]
struct WrcgSpotCandidate {
    placement: CrowdSpectatorPlacement,
    route_dist_m: f64,
    is_official: bool,
}

fn is_wrcg_official_spot(spot: &WrcgSpectatorSpot) -> bool {
    wrcg_formats::is_wrcg_official_name(&spot.node_name)
}

fn plan_wrcg_spectator_crowds(req: &WrcgCrowdPlanRequest<'_>) -> StageCrowdPlan {
    let pool = default_crowd_setup_candidate_pool(req.region);
    let standing_cell_cm = req.options.cluster_m.max(1.0) * 100.0;
    let seated_cell_cm = WRCG_SEATED_CLUSTER_M * 100.0;
    let mut standing_cells: BTreeMap<(i64, i64), Vec<WrcgSpotCandidate>> = BTreeMap::new();
    let mut seated_cells: BTreeMap<(i64, i64), Vec<WrcgSpotCandidate>> = BTreeMap::new();

    for spot in req.wrcg_spectators {
        let Some(cand) = wrcg_spot_to_candidate(
            req.route,
            req.shift_m,
            req.terrain,
            spot,
            req.prop_obstacles,
        ) else {
            continue;
        };
        let cell_cm = if spot.seated {
            seated_cell_cm
        } else {
            standing_cell_cm
        };
        let key = (
            (cand.placement.position_cm[0] / cell_cm).floor() as i64,
            (cand.placement.position_cm[1] / cell_cm).floor() as i64,
        );
        if spot.seated {
            seated_cells.entry(key).or_default().push(cand);
        } else {
            standing_cells.entry(key).or_default().push(cand);
        }
    }

    // Deterministic thinning by stage fraction, nearest-to-road spots first (legacy `add_crowd`).
    // Artist-placed officials (marshals, paramedics, safety, press) are never thinned out so small
    // 1-2 person ramp/ambulance posts remain intact.
    let fraction = req.options.fraction.clamp(0.0, 1.0);
    let mut standing_groups: Vec<Vec<WrcgSpotCandidate>> = Vec::with_capacity(standing_cells.len());
    for (_, group) in standing_cells {
        let (mut kept, mut ordinary): (Vec<_>, Vec<_>) =
            group.into_iter().partition(|c| c.is_official);
        if !ordinary.is_empty() && fraction < 1.0 {
            let count = ((ordinary.len() as f64 * fraction).round_ties_even() as usize)
                .max(1)
                .min(ordinary.len());
            ordinary.sort_by(|a, b| a.route_dist_m.total_cmp(&b.route_dist_m));
            let step = ordinary.len() as f64 / count as f64;
            let picked: Vec<WrcgSpotCandidate> = (0..count)
                .map(|i| ordinary[((i as f64) * step) as usize].clone())
                .collect();
            ordinary = picked;
        }
        kept.extend(ordinary);
        standing_groups.push(kept);
    }

    assign_standing_flares(&mut standing_groups, req.options.flare_spacing_m);

    let mut all: Vec<CrowdSpectatorPlacement> = Vec::new();
    let mut ranges: Vec<(usize, usize, bool)> = Vec::new();
    for group in standing_groups {
        let start = all.len();
        all.extend(group.into_iter().map(|c| c.placement));
        ranges.push((start, all.len(), true));
    }
    for (_, group) in seated_cells {
        let start = all.len();
        all.extend(group.into_iter().map(|c| c.placement));
        ranges.push((start, all.len(), false));
    }
    assign_crowd_appearances(&pool, all.iter_mut());

    let mut spawners = Vec::new();
    let mut audio_obbs = Vec::new();
    for (start, end, standing) in ranges {
        let group = all[start..end].to_vec();
        for chunk in split_spectators_spatially(
            group,
            WRCG_MAX_SPECTATORS_PER_SPAWNER,
            WRCG_MAX_SPAWNER_LOCAL_RADIUS_CM,
        ) {
            if chunk.is_empty() {
                continue;
            }
            let idx = spawners.len();
            if standing {
                audio_obbs.push(wrcg_audio_obb(idx, &chunk));
            }
            spawners.push(build_wrcg_spawner(idx, chunk));
        }
    }

    StageCrowdPlan {
        manager_region: req.region,
        manager_class: req.region.manager_blueprint_class().to_string(),
        temp_threshold_c: DEFAULT_CROWD_TEMP_THRESHOLD_C,
        spawners,
        audio_obbs,
    }
}

fn wrcg_spot_to_candidate(
    route: &[RoutePoint],
    shift_m: [f32; 3],
    terrain: Option<CrowdTerrainGrid<'_>>,
    spot: &WrcgSpectatorSpot,
    prop_obstacles: &[PropObstacleObb],
) -> Option<WrcgSpotCandidate> {
    let wx = f64::from(spot.position_m.x);
    let wy = f64::from(spot.position_m.y);
    let wz = f64::from(spot.position_m.z);
    let (route_idx, route_dist_m) = nearest_route_point_xy(route, wx, wy)?;
    let is_official = is_wrcg_official_spot(spot);
    let min_route_m = if is_official {
        MIN_WRCG_OFFICIAL_ROUTE_M
    } else {
        MIN_WRCG_SPECTATOR_ROUTE_M
    };
    if route_dist_m < min_route_m {
        return None;
    }
    if !spot.seated && route_dist_m > MAX_WRCG_SPECTATOR_ROUTE_M {
        return None;
    }
    let (ground_z, slope_degrees) =
        terrain.map_or((wz, 0.0), |grid| grid.sample_height_and_slope(wx, wy, wz));
    if !spot.seated
        && is_blocked_by_prop_obstacles(wx, wy, ground_z, prop_obstacles, CROWD_OBSTACLE_PAD_M)
    {
        return None;
    }
    let rp = route[route_idx].pos;
    let yaw_deg = crowd_yaw_toward_wrcg_point([wx, wy], [rp.x, rp.y]);
    let prop_type = if spot.seated {
        CrowdPropType::Chair
    } else {
        CrowdPropType::None
    };
    Some(WrcgSpotCandidate {
        placement: CrowdSpectatorPlacement {
            position_cm: [
                (wx - f64::from(shift_m[0])) * 100.0,
                -(wy - f64::from(shift_m[1])) * 100.0,
                (ground_z - f64::from(shift_m[2])) * 100.0,
            ],
            yaw_deg,
            slope_degrees,
            representation_id: String::new(),
            body_mesh_id: String::new(),
            accessory_mesh_id: None,
            clothes_id: 0,
            skin_id: 0,
            look_at_track: true,
            prop_type,
        },
        route_dist_m,
        is_official,
    })
}

fn compute_wrcg_spawner_anchor_cm(spectators: &[CrowdSpectatorPlacement]) -> [f64; 3] {
    if spectators.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let n = spectators.len() as f64;
    let cx = spectators.iter().map(|s| s.position_cm[0]).sum::<f64>() / n;
    let cy = spectators.iter().map(|s| s.position_cm[1]).sum::<f64>() / n;
    let min_z = spectators
        .iter()
        .map(|s| s.position_cm[2])
        .fold(f64::INFINITY, f64::min);
    [cx, cy, min_z + 150.0]
}

fn build_wrcg_spawner(
    actor_idx: usize,
    spectators: Vec<CrowdSpectatorPlacement>,
) -> CrowdSpawnerActorSpec {
    let anchor_cm = compute_wrcg_spawner_anchor_cm(&spectators);
    let cell_xy = [
        (anchor_cm[0] / 35_000.0).floor() as i32,
        (anchor_cm[1] / 35_000.0).floor() as i32,
    ];
    let tier = CrowdTier::MassInstanced;
    CrowdSpawnerActorSpec {
        actor_name: format!("BC_CrowdSpawner_{}_W{actor_idx:04}", tier.setup_tag()),
        setup_tag: tier.setup_tag().to_string(),
        tier,
        cell_xy,
        anchor_cm,
        spectators,
    }
}

fn wrcg_audio_obb(obb_idx: usize, spectators: &[CrowdSpectatorPlacement]) -> CrowdAmbientAudioObb {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for s in spectators {
        for axis in 0..3 {
            min[axis] = min[axis].min(s.position_cm[axis]);
            max[axis] = max[axis].max(s.position_cm[axis]);
        }
    }
    CrowdAmbientAudioObb {
        actor_name: format!("BC_CrowdManagedAmbientSound_W{obb_idx:04}"),
        use_oriented_box: true,
        center_cm: [
            f64::midpoint(min[0], max[0]),
            f64::midpoint(min[1], max[1]),
            f64::midpoint(min[2], max[2]),
        ],
        yaw_deg: 0.0,
        extent_cm: [
            ((max[0] - min[0]) * 0.5 + 100.0).max(150.0),
            ((max[1] - min[1]) * 0.5 + 100.0).max(150.0),
            ((max[2] - min[2]) * 0.5 + 10.0).max(120.0),
        ],
        group_size: spectators.len() as u32,
        noise_makers_name: "Horn".to_string(),
    }
}

/// Red smoke flares: front row of groups >= 3, one extra per 8 spectators, at most one per
/// `flare_spacing_m` cell (legacy `FLARE_MIN_GROUP` / `FLARE_EVERY` / `flare_spacing_m`).
fn assign_standing_flares(standing_groups: &mut [Vec<WrcgSpotCandidate>], flare_spacing_m: f64) {
    let mut flare_cells: BTreeSet<(i64, i64)> = BTreeSet::new();
    for group in standing_groups {
        if group.len() < WRCG_FLARE_MIN_GROUP {
            continue;
        }
        let mut n_flares = 1 + group.len() / WRCG_FLARE_EVERY;
        if flare_spacing_m > 0.0 {
            let n = group.len() as f64;
            let cx: f64 = group
                .iter()
                .map(|c| c.placement.position_cm[0])
                .sum::<f64>()
                / n;
            let cy: f64 = group
                .iter()
                .map(|c| c.placement.position_cm[1])
                .sum::<f64>()
                / n;
            let spacing_cm = flare_spacing_m * 100.0;
            let flare_cell = (
                (cx / spacing_cm).floor() as i64,
                (cy / spacing_cm).floor() as i64,
            );
            if !flare_cells.insert(flare_cell) {
                continue;
            }
            n_flares = 1;
        }
        let mut order: Vec<usize> = (0..group.len()).collect();
        order.sort_by(|&a, &b| group[a].route_dist_m.total_cmp(&group[b].route_dist_m));
        for &idx in order.iter().take(n_flares) {
            group[idx].placement.prop_type = CrowdPropType::Smoke;
        }
    }
}

fn split_spectators_spatially(
    spectators: Vec<CrowdSpectatorPlacement>,
    max_per_spawner: usize,
    max_radius_cm: f64,
) -> Vec<Vec<CrowdSpectatorPlacement>> {
    let mut chunks: Vec<Vec<CrowdSpectatorPlacement>> = Vec::new();
    let mut cur: Vec<CrowdSpectatorPlacement> = Vec::new();
    for spec in spectators {
        let fits = if cur.is_empty() {
            true
        } else if cur.len() >= max_per_spawner {
            false
        } else {
            let mut sx = spec.position_cm[0];
            let mut sy = spec.position_cm[1];
            for s in &cur {
                sx += s.position_cm[0];
                sy += s.position_cm[1];
            }
            let n = (cur.len() + 1) as f64;
            let cx = sx / n;
            let cy = sy / n;
            let new_ok =
                (spec.position_cm[0] - cx).hypot(spec.position_cm[1] - cy) <= max_radius_cm;
            new_ok
                && cur
                    .iter()
                    .all(|s| (s.position_cm[0] - cx).hypot(s.position_cm[1] - cy) <= max_radius_cm)
        };
        if !fits && !cur.is_empty() {
            chunks.push(std::mem::take(&mut cur));
        }
        cur.push(spec);
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn is_spectator_safety_fence(fence: &ClothFenceIr) -> bool {
    let kind_up = fence.kind.to_ascii_uppercase();
    let pma_up = fence.material_pma.to_ascii_uppercase();
    kind_up.contains("NETCLOTH") || pma_up.contains("FENCE") || fence.height_m >= 0.75
}

fn nearest_route_point_xy(route: &[RoutePoint], wx: f64, wy: f64) -> Option<(usize, f64)> {
    let mut best_idx = 0usize;
    let mut best_d2 = f64::INFINITY;
    for (i, pt) in route.iter().enumerate() {
        let dx = wx - pt.pos.x;
        let dy = wy - pt.pos.y;
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            best_idx = i;
        }
    }
    best_d2.is_finite().then_some((best_idx, best_d2.sqrt()))
}

#[derive(Default)]
struct FenceCrowdAccumulator {
    next_zone_idx: usize,
    placements: Vec<(usize, CrowdTier, CrowdSpectatorPlacement)>,
    audio_obbs: Vec<CrowdAmbientAudioObb>,
    covered_zone_xy_m: Vec<[f64; 2]>,
}

fn build_fence_spectators_and_obbs(
    route: &[RoutePoint],
    cloth_fences: &[ClothFenceIr],
    shift_m: [f32; 3],
    terrain: Option<CrowdTerrainGrid<'_>>,
    acc: &mut FenceCrowdAccumulator,
) {
    for fence in cloth_fences {
        if fence.points_wrcg_m.len() < 2 || !is_spectator_safety_fence(fence) {
            continue;
        }
        let Some((fence_specs, center_m, road_yaw)) =
            collect_single_fence_spectators(route, fence, shift_m, terrain)
        else {
            continue;
        };
        let zone_idx = acc.next_zone_idx;
        acc.next_zone_idx += 1;
        acc.covered_zone_xy_m.push([center_m[0], center_m[1]]);

        let group_size = fence_specs.len() as u32;
        for spec in fence_specs {
            acc.placements
                .push((zone_idx, CrowdTier::MassInstanced, spec));
        }
        acc.audio_obbs.push(CrowdAmbientAudioObb {
            actor_name: format!("BC_CrowdManagedAmbientSound_{zone_idx:03}"),
            use_oriented_box: true,
            center_cm: [
                (center_m[0] - f64::from(shift_m[0])) * 100.0,
                -(center_m[1] - f64::from(shift_m[1])) * 100.0,
                (center_m[2] - f64::from(shift_m[2])) * 100.0,
            ],
            yaw_deg: road_yaw,
            extent_cm: [750.0, 260.0, 220.0],
            group_size,
            noise_makers_name: "Horn".to_string(),
        });
    }
}

fn collect_single_fence_spectators(
    route: &[RoutePoint],
    fence: &ClothFenceIr,
    shift_m: [f32; 3],
    terrain: Option<CrowdTerrainGrid<'_>>,
) -> Option<(Vec<CrowdSpectatorPlacement>, [f64; 3], f64)> {
    let mut fence_specs: Vec<CrowdSpectatorPlacement> = Vec::new();
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut sum_z = 0.0f64;
    let mut last_road_yaw = 0.0f64;

    for seg in fence.points_wrcg_m.windows(2) {
        let p0 = DVec2::new(f64::from(seg[0][0]), f64::from(seg[0][1]));
        let p1 = DVec2::new(f64::from(seg[1][0]), f64::from(seg[1][1]));
        let diff = p1 - p0;
        let seg_len = diff.length();
        if seg_len < 1.2 {
            continue;
        }
        let dir = diff / seg_len;
        let mid = (p0 + p1) * 0.5;
        let Some((r_idx, route_dist)) = nearest_route_point_xy(route, mid.x, mid.y) else {
            continue;
        };
        if route_dist > 35.0 {
            continue;
        }
        let rp = route[r_idx].pos;
        let from_road = DVec2::new(mid.x - rp.x, mid.y - rp.y);
        let mut outward = DVec2::new(dir.y, -dir.x);
        if outward.dot(from_road) < 0.0 {
            outward = -outward;
        }
        let face_xy = -outward;
        let face_yaw_deg = (-face_xy.y).atan2(face_xy.x).to_degrees();
        last_road_yaw = (-dir.y).atan2(dir.x).to_degrees();

        let count_along = ((seg_len / 1.85).floor() as usize).clamp(1, 6);
        for k in 0..count_along {
            let frac = (k as f64 + 0.5) / (count_along as f64);
            let base_xy = p0 + diff * frac;
            let base_z = f64::from(seg[0][2]) + f64::from(seg[1][2] - seg[0][2]) * frac;
            let depth_m = if k.is_multiple_of(2) { 1.45 } else { 2.35 };
            let wx = base_xy.x + outward.x * depth_m;
            let wy = base_xy.y + outward.y * depth_m;
            if nearest_route_point_xy(route, wx, wy)
                .is_none_or(|(_, d)| d < MIN_FENCE_SPECTATOR_ROAD_CLEARANCE_M)
            {
                continue;
            }
            let (wz, slope_degrees) = terrain.map_or((base_z, 0.0), |grid| {
                grid.sample_height_and_slope(wx, wy, base_z)
            });
            if slope_degrees > 38.0 {
                continue;
            }
            sum_x += wx;
            sum_y += wy;
            sum_z += wz;
            fence_specs.push(CrowdSpectatorPlacement {
                position_cm: [
                    (wx - f64::from(shift_m[0])) * 100.0,
                    -(wy - f64::from(shift_m[1])) * 100.0,
                    (wz - f64::from(shift_m[2])) * 100.0,
                ],
                yaw_deg: face_yaw_deg,
                slope_degrees,
                representation_id: String::new(),
                body_mesh_id: String::new(),
                accessory_mesh_id: None,
                clothes_id: 0,
                skin_id: 0,
                look_at_track: true,
                prop_type: CrowdPropType::None,
            });
        }
    }
    if fence_specs.is_empty() {
        return None;
    }
    let n = fence_specs.len() as f64;
    Some((
        fence_specs,
        [sum_x / n, sum_y / n, sum_z / n + 1.5],
        last_road_yaw,
    ))
}

fn select_spectator_zone_anchors(route: &[RoutePoint], covered_xy_m: &[[f64; 2]]) -> Vec<usize> {
    let mut anchors = Vec::new();
    let total_len_m = route[route.len() - 1].s_m - route[0].s_m;
    let spacing_m = (total_len_m / 18.0).clamp(110.0, 220.0);
    let mut next_s = route[0].s_m + 18.0;

    for (i, pt) in route.iter().enumerate() {
        if pt.s_m >= next_s && i + 5 < route.len() {
            let near_fence_crowd = covered_xy_m
                .iter()
                .any(|c| (pt.pos.x - c[0]).hypot(pt.pos.y - c[1]) < 32.0);
            if !near_fence_crowd {
                anchors.push(i);
            }
            next_s = pt.s_m + spacing_m;
        }
    }
    if anchors.is_empty() && covered_xy_m.is_empty() && route.len() > 10 {
        anchors.push(route.len() / 2);
    }
    anchors
}

fn build_zone_spectators_and_obbs(
    route: &[RoutePoint],
    anchors: &[usize],
    shift_m: [f32; 3],
    terrain: Option<CrowdTerrainGrid<'_>>,
    zone_offset: usize,
) -> (
    Vec<(usize, CrowdTier, CrowdSpectatorPlacement)>,
    Vec<CrowdAmbientAudioObb>,
) {
    let mut placements = Vec::new();
    let mut audio_obbs = Vec::new();

    for (local_idx, &anchor) in anchors.iter().enumerate() {
        let zone_idx = zone_offset + local_idx;
        let prev = route[anchor.saturating_sub(2)].pos;
        let curr = route[anchor].pos;
        let next = route[(anchor + 2).min(route.len() - 1)].pos;
        let fwd = DVec2::new(next.x - prev.x, next.y - prev.y).normalize_or(DVec2::X);
        let right = DVec2::new(fwd.y, -fwd.x);
        let side = if zone_idx.is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };

        // Facing vector from spectators back toward the road centerline.
        let look_xy = -right * side;
        let face_yaw_deg = (-look_xy.y).atan2(look_xy.x).to_degrees();
        let road_yaw_deg = (-fwd.y).atan2(fwd.x).to_degrees();

        let mut zone_count = 0u32;
        // Two staggered rows of proven `CrowdSetup` spectators (`5` front + `6` back = `11` per zone).
        for (count, lat_m) in [
            (5usize, MIN_CROWD_ROAD_CLEARANCE_M),
            (6usize, MIN_CROWD_ROAD_CLEARANCE_M + 1.65),
        ] {
            for k in 0..count {
                let along_m = (k as f64 - (count as f64 - 1.0) * 0.5) * 1.55;
                let wx = curr.x + fwd.x * along_m + right.x * (side * lat_m);
                let wy = curr.y + fwd.y * along_m + right.y * (side * lat_m);
                let (wz, slope_degrees) = terrain.map_or((curr.z, 0.0), |grid| {
                    grid.sample_height_and_slope(wx, wy, curr.z)
                });
                // Skip overly steep cliffs (> 38 deg) where spectators cannot stand realistically.
                if slope_degrees > 38.0 {
                    continue;
                }
                let pos_cm = [
                    (wx - f64::from(shift_m[0])) * 100.0,
                    -(wy - f64::from(shift_m[1])) * 100.0,
                    (wz - f64::from(shift_m[2])) * 100.0,
                ];
                placements.push((
                    zone_idx,
                    CrowdTier::MassInstanced,
                    CrowdSpectatorPlacement {
                        position_cm: pos_cm,
                        yaw_deg: face_yaw_deg,
                        slope_degrees,
                        representation_id: String::new(),
                        body_mesh_id: String::new(),
                        accessory_mesh_id: None,
                        clothes_id: 0,
                        skin_id: 0,
                        look_at_track: true,
                        prop_type: CrowdPropType::None,
                    },
                ));
                zone_count += 1;
            }
        }

        if zone_count > 0 {
            let cx_m = curr.x + right.x * (side * (MIN_CROWD_ROAD_CLEARANCE_M + 0.8));
            let cy_m = curr.y + right.y * (side * (MIN_CROWD_ROAD_CLEARANCE_M + 0.8));
            let cz_m = curr.z + 1.5;
            audio_obbs.push(CrowdAmbientAudioObb {
                actor_name: format!("BC_CrowdManagedAmbientSound_{zone_idx:03}"),
                use_oriented_box: true,
                center_cm: [
                    (cx_m - f64::from(shift_m[0])) * 100.0,
                    -(cy_m - f64::from(shift_m[1])) * 100.0,
                    (cz_m - f64::from(shift_m[2])) * 100.0,
                ],
                yaw_deg: road_yaw_deg,
                extent_cm: [750.0, 260.0, 220.0],
                group_size: zone_count,
                noise_makers_name: "Horn".to_string(),
            });
        }
    }

    (placements, audio_obbs)
}

fn compute_spawner_anchor_cm(spectators: &[CrowdSpectatorPlacement]) -> [f64; 3] {
    if spectators.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sz = 0.0;
    for s in spectators {
        sx += s.position_cm[0];
        sy += s.position_cm[1];
        sz += s.position_cm[2];
    }
    let n = spectators.len() as f64;
    [sx / n, sy / n, sz / n]
}

fn default_crowd_setup_candidate_pool(region: CrowdRegion) -> Vec<CrowdCandidate> {
    let region_clothes_offset = match region {
        CrowdRegion::Sweden | CrowdRegion::Winter => 4,
        CrowdRegion::Greece => 2,
        CrowdRegion::Alsace | CrowdRegion::Autumn | CrowdRegion::Wales => 0,
    };
    let mut pool = Vec::with_capacity(ACR07_CROWD_SETUP_IDS.len() * 2);
    for (i, &rep_id) in ACR07_CROWD_SETUP_IDS.iter().enumerate() {
        for variant in 0..2 {
            pool.push(CrowdCandidate {
                representation_id: rep_id.to_string(),
                clothes: (region_clothes_offset + (i as i32) * 2 + variant) % 11,
                skin: (i as i32 + variant) % 4,
            });
        }
    }
    pool
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    #[test]
    fn two_tier_crowd_plan_assigns_diversity_slope_and_audio_obbs() {
        let route: Vec<RoutePoint> = (0..=400)
            .map(|i| RoutePoint {
                s_m: f64::from(i),
                pos: DVec3::new(f64::from(i), 0.0, 0.0),
            })
            .collect();

        // Gently sloped terrain grid (5.7 deg slope along +Y: dz/dy = 0.1)
        let w = 250usize;
        let h = 40usize;
        let mut heights = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                heights[y * w + x] = (y as f32) * 0.2; // 2 m cell -> dz/dy = 0.1 (~5.71 deg)
            }
        }
        let grid = CrowdTerrainGrid {
            heights_m: &heights,
            width: w,
            height: h,
            origin_xy_m: [-20.0, -40.0],
            cell_m: 2.0,
        };

        let plan = plan_stage_crowds(&route, [0.0, 0.0, 0.0], Some(grid), CrowdRegion::Wales);
        assert_eq!(plan.manager_class, "BC_CrowdSystemManager_Wales_C");
        assert!((plan.temp_threshold_c - 5.0).abs() < 1e-4);
        assert!(plan.spawners.iter().all(|s| s.setup_tag == "CrowdSetup"));
        assert!(!plan.audio_obbs.is_empty() && plan.total_spectators() >= 22);

        for spawner in &plan.spawners {
            for spec in &spawner.spectators {
                assert!(
                    ACR07_CROWD_SETUP_IDS.contains(&spec.representation_id.as_str()),
                    "expected verified ACR 0.7 CrowdSetup ID, got {}",
                    spec.representation_id
                );
                assert!((0..4).contains(&spec.skin_id));
                assert!((0..11).contains(&spec.clothes_id));
                // Local offset relative to spawner Root anchor must stay tight (< 10 m, matching
                // official ACR 0.7 few-hundred-cm spawner local bounds).
                let local = spec.local_position_cm(spawner.anchor_cm);
                assert!(
                    local[0].hypot(local[1]) < 1_000.0,
                    "local spectator offset exceeded 10 m spawner radius: {local:?}"
                );
                assert!(
                    (spec.slope_degrees - 5.71).abs() < 0.5,
                    "expected ~5.71 deg slope, got {}",
                    spec.slope_degrees
                );
                // Safe roadside clearance (>= 5.8 m = 580 cm)
                assert!(spec.position_cm[1].abs() >= 579.0);
            }
        }
        for obb in &plan.audio_obbs {
            assert!(obb.use_oriented_box);
            assert_eq!(obb.noise_makers_name, "Horn");
            assert!(obb.group_size >= 10);
        }
    }

    #[test]
    fn fence_anchored_crowd_places_spectators_behind_yellow_netcloth_away_from_road() {
        let route: Vec<RoutePoint> = (0..=100)
            .map(|i| RoutePoint {
                s_m: f64::from(i),
                pos: DVec3::new(f64::from(i), 0.0, 0.0),
            })
            .collect();
        // Long 40 m yellow spectator fence at WRCG Y = +5.0 m along X = 20..60 m
        // (must split spatially into multiple spawners each strictly < 10 m radius!).
        let fence = ClothFenceIr {
            name: "Spline_Spawner.1".into(),
            kind: "NetCloth".into(),
            material_pma: "WIN32/GRAPH/RAILCLONE/NET_TAPE/PMA/DE_FENCE.PMA".into(),
            material: None,
            points_wrcg_m: vec![[20.0, 5.0, 1.0], [40.0, 5.0, 1.0], [60.0, 5.0, 1.0]],
            height_m: 1.2,
            panel_width_m: 3.0,
            panel_count: 13,
        };
        let plan = plan_stage_crowds_with_fences(
            &route,
            [0.0, 0.0, 0.0],
            None,
            CrowdRegion::Alsace,
            &[fence],
        );
        let fence_spawners: Vec<&CrowdSpawnerActorSpec> = plan
            .spawners
            .iter()
            .filter(|s| s.actor_name.contains("_Z000"))
            .collect();
        assert!(
            fence_spawners.len() >= 2,
            "40 m fence must split into multiple < 10 m spawners, got {}",
            fence_spawners.len()
        );
        for spawner in &plan.spawners {
            assert_eq!(spawner.setup_tag, "CrowdSetup");
            for spec in &spawner.spectators {
                let local = spec.local_position_cm(spawner.anchor_cm);
                assert!(
                    local[0].hypot(local[1]) < 1_000.0,
                    "spawner {} exceeded 10 m local radius: {local:?}",
                    spawner.actor_name
                );
                assert!(ACR07_CROWD_SETUP_IDS.contains(&spec.representation_id.as_str()));
            }
        }
        for spec in &fence_spawners[0].spectators {
            // WRCG Y = +5.0 m -> UE Y = -500 cm; behind fence away from road means UE Y < -600 cm!
            assert!(
                spec.position_cm[1] < -600.0,
                "spectator must stand behind fence away from road, got {:?}",
                spec.position_cm
            );
        }
    }

    #[test]
    fn crowd_region_matches_stage_hints() {
        assert_eq!(
            CrowdRegion::from_stage_hint("SE2_SWEDEN", true).manager_blueprint_class(),
            "BC_CrowdSystemManager_Sweden_C"
        );
        assert_eq!(
            CrowdRegion::from_stage_hint("GR_ACROPOLIS", false).manager_blueprint_class(),
            "BC_CrowdSystemManager_Greece_C"
        );
        assert_eq!(
            CrowdRegion::from_stage_hint("SSS_DE_PANZERPLATTE", false).manager_blueprint_class(),
            "BC_CrowdSystemManager_Alsace_C"
        );
        assert_eq!(
            CrowdRegion::from_stage_hint("MC_MONTECARLO", true).manager_blueprint_class(),
            "BC_CrowdSystemManager_Winter_C"
        );
        assert_eq!(
            CrowdRegion::from_stage_hint("NZ_NEW_ZEALAND", false).manager_blueprint_class(),
            "BC_CrowdSystemManager_Wales_C"
        );
        for hint in ["JP_03", "WRCGJP_S1", "OKAZAKI_S2"] {
            assert_eq!(
                CrowdRegion::from_stage_hint(hint, false),
                CrowdRegion::Autumn,
                "Japan stage hint {hint} must map to Autumn"
            );
        }
    }

    #[test]
    fn building_prop_token_matches_structures_and_rejects_rocks_cliffs_walls() {
        for (name, psi) in [
            ("House_145", "DATA:/PROPS/HOUSE_01.PSI"),
            ("Grandstand_A", "DATA:/PROPS/TRIBUNE_02.PSI"),
            ("Container03", "DATA:/PROPS/CONTAINER.PSI"),
            ("Bridge_01", "DATA:/PROPS/VIADUCT.PSI"),
        ] {
            assert!(
                is_building_prop_token(name, psi),
                "{name} / {psi} must be classified as building"
            );
        }
        for (name, psi) in [
            ("MILD_NORDIC_CLIFF_01", "DATA:/PROPS/MILD_NORDIC_CLIFF.PSI"),
            ("ROCK_ASSEMBLY_02", "DATA:/PROPS/ROCK_ASSEMBLY.PSI"),
            ("Rock62_04", "DATA:/PROPS/Rock62.PSI"),
            ("MAD_CLIFF", "DATA:/PROPS/MAD_CLIFF.PSI"),
            ("CLIFF_MODULAR_01", "DATA:/PROPS/CLIFF_MODULAR.PSI"),
            ("STONE_WALL_01", "DATA:/PROPS/STONEWALL.PSI"),
            ("WOOD_FENCE_02", "DATA:/PROPS/FENCE.PSI"),
            ("BARRIER_01", "DATA:/PROPS/BARRIER.PSI"),
            ("SIGN_STOP", "DATA:/PROPS/SIGN_01.PSI"),
            ("LIGHT_POLE_01", "DATA:/PROPS/POLE.PSI"),
            ("STONE_SCARP", "DATA:/PROPS/SCARP.PSI"),
        ] {
            assert!(
                !is_building_prop_token(name, psi),
                "{name} / {psi} must NOT be classified as building"
            );
        }
    }

    #[test]
    fn snap_crowd_plan_to_surface_uses_final_conformed_terrain_and_road_z_floor() {
        let mk_spec = |x_m: f64, y_m: f64, z_m: f64| CrowdSpectatorPlacement {
            position_cm: [x_m * 100.0, -y_m * 100.0, z_m * 100.0],
            yaw_deg: 0.0,
            slope_degrees: 0.0,
            representation_id: "Corey_Autumn".to_string(),
            body_mesh_id: String::new(),
            accessory_mesh_id: None,
            clothes_id: 0,
            skin_id: 0,
            look_at_track: true,
            prop_type: CrowdPropType::None,
        };
        let mut plan = StageCrowdPlan {
            manager_region: CrowdRegion::Greece,
            manager_class: CrowdRegion::Greece.manager_blueprint_class().to_string(),
            temp_threshold_c: DEFAULT_CROWD_TEMP_THRESHOLD_C,
            spawners: vec![CrowdSpawnerActorSpec {
                actor_name: "BC_CrowdSpawner_CrowdSetup_W0000".to_string(),
                setup_tag: "CrowdSetup".to_string(),
                tier: CrowdTier::MassInstanced,
                cell_xy: [0, 0],
                anchor_cm: [0.0, 0.0, 1_150.0],
                spectators: vec![
                    mk_spec(10.0, 0.0, 10.0), // buried in pre-conformed sand bank (final = 11.7)
                    mk_spec(20.0, 0.0, 10.0), // on road shoulder (final = 11.4, road = 11.9)
                    mk_spec(30.0, 0.0, 10.0), // under bridge (final = 11.0, bridge = 20.0)
                ],
            }],
            audio_obbs: Vec::new(),
        };
        snap_crowd_plan_to_surface(
            &mut plan,
            [0.0, 0.0, 0.0],
            |wx, _wy| {
                if (wx - 10.0).abs() < 0.1 {
                    Some((11.7, 14.0))
                } else if (wx - 20.0).abs() < 0.1 {
                    Some((11.4, 2.0))
                } else {
                    Some((11.0, 3.0))
                }
            },
            |wx, _wy| {
                if (wx - 20.0).abs() < 0.1 {
                    Some(11.9)
                } else if (wx - 30.0).abs() < 0.1 {
                    Some(20.0)
                } else {
                    None
                }
            },
        );
        let specs = &plan.spawners[0].spectators;
        assert!((specs[0].position_cm[2] - 1_170.0).abs() < 1e-3);
        assert!((specs[0].slope_degrees - 14.0).abs() < 1e-3);
        assert!((specs[1].position_cm[2] - 1_190.0).abs() < 1e-3);
        assert!((specs[2].position_cm[2] - 1_100.0).abs() < 1e-3);
        // W-prefixed spawner anchor tracks min_z + 150 cm.
        assert!((plan.spawners[0].anchor_cm[2] - 1_250.0).abs() < 1e-3);
    }

    #[test]
    fn yaw_toward_route_points_local_plus_y_at_every_cardinal_side() {
        let expected_ue_dir = [
            ([-1.0, 0.0], [1.0, 0.0]),  // WRCG -X (UE -X) faces UE +X
            ([1.0, 0.0], [-1.0, 0.0]),  // WRCG +X (UE +X) faces UE -X
            ([0.0, 1.0], [0.0, 1.0]),   // WRCG +Y (UE -Y) faces UE +Y
            ([0.0, -1.0], [0.0, -1.0]), // WRCG -Y (UE +Y) faces UE -Y
        ];
        for (spectator, expect_dir) in expected_ue_dir {
            let yaw = crowd_yaw_toward_wrcg_point(spectator, [0.0, 0.0]);
            let r = yaw.to_radians();
            // UE local +Y rotated about +Z by yaw is (-sin yaw, cos yaw).
            let forward = [-r.sin(), r.cos()];
            assert!(
                (forward[0] - expect_dir[0]).abs() < 1e-9
                    && (forward[1] - expect_dir[1]).abs() < 1e-9,
                "spectator at {spectator:?}: yaw {yaw} gave forward {forward:?}, expected {expect_dir:?}"
            );
        }
        // Exact known values: +X side -> 90 deg, -X side -> 270 deg, +Y side -> 0 deg, -Y side -> 180 deg.
        assert!((crowd_yaw_toward_wrcg_point([10.0, 0.0], [0.0, 0.0]) - 90.0).abs() < 1e-9);
        assert!((crowd_yaw_toward_wrcg_point([-10.0, 0.0], [0.0, 0.0]) - 270.0).abs() < 1e-9);
        assert!(crowd_yaw_toward_wrcg_point([0.0, 10.0], [0.0, 0.0]).abs() < 1e-9);
        assert!((crowd_yaw_toward_wrcg_point([0.0, -10.0], [0.0, 0.0]) - 180.0).abs() < 1e-9);
    }

    #[test]
    fn wrcg_plm_spectators_plan_thinning_chairs_and_red_flares() {
        let route: Vec<RoutePoint> = (0..=300)
            .map(|i| RoutePoint {
                s_m: f64::from(i),
                pos: DVec3::new(f64::from(i), 0.0, 0.0),
            })
            .collect();
        let mut spots = Vec::new();
        for i in 0..10 {
            spots.push(WrcgSpectatorSpot {
                position_m: glam::Vec3::new(40.0 + i as f32 * 0.5, 9.0, 0.0),
                original_yaw_deg: Some(0.0),
                seated: false,
                group: "Public_Man".to_string(),
                node_name: format!("PublicVA_{:02}", i + 1),
            });
        }
        // One spot too close (<2 m) to the route must be rejected, while 2.5 m survives.
        spots.push(WrcgSpectatorSpot {
            position_m: glam::Vec3::new(50.0, 1.5, 0.0),
            original_yaw_deg: Some(0.0),
            seated: false,
            group: "Public_Man".to_string(),
            node_name: "PublicVA_99".to_string(),
        });
        // WRCG table chair becomes a seated `Chair` prop spectator.
        spots.push(WrcgSpectatorSpot {
            position_m: glam::Vec3::new(120.0, -8.0, 0.0),
            original_yaw_deg: None,
            seated: true,
            group: "CHAISE".to_string(),
            node_name: "Chair_01".to_string(),
        });

        let opts = CrowdSpawnOptions {
            fraction: 0.5,
            cluster_m: 50.0,
            flare_spacing_m: 0.0,
        };
        let plan = plan_stage_crowds_with_spectators_and_options(
            &route,
            [0.0, 0.0, 0.0],
            None,
            CrowdRegion::Alsace,
            &[],
            &spots,
            opts,
        );
        // 10 standing spots thinned 50% -> 5, plus 1 seated = 6 spectators; the too-close spot is dropped.
        assert_eq!(plan.total_spectators(), 6);
        let flat: Vec<&CrowdSpectatorPlacement> = plan
            .spawners
            .iter()
            .flat_map(|s| s.spectators.iter())
            .collect();
        assert_eq!(
            flat.iter()
                .filter(|s| s.prop_type == CrowdPropType::Chair)
                .count(),
            1
        );
        assert_eq!(
            flat.iter()
                .filter(|s| s.prop_type == CrowdPropType::Smoke)
                .count(),
            1
        );
        assert_eq!(
            flat.iter()
                .filter(|s| s.prop_type == CrowdPropType::None)
                .count(),
            4
        );
        let flare = flat
            .iter()
            .find(|s| s.prop_type == CrowdPropType::Smoke)
            .unwrap();
        // Front row = nearest kept spot to the route (y = 9 m); yaw faces route (local +Y toward -Y UE).
        assert!(flare.position_cm[1] < -850.0);
        assert!((flare.yaw_deg - 0.0).abs() < 1e-6 || (flare.yaw_deg - 360.0).abs() < 1e-6);
        assert!(flat.iter().all(|s| s.look_at_track));
        assert_eq!(plan.spawners.len(), 2);
        assert_eq!(plan.audio_obbs.len(), 1);
    }

    #[test]
    fn standing_spectators_rejected_inside_solid_prop_obbs_while_seated_and_overhead_preserved() {
        let route: Vec<RoutePoint> = (0..=20)
            .map(|i| RoutePoint {
                s_m: f64::from(i) * 10.0,
                pos: DVec3::new(f64::from(i) * 10.0, 0.0, 0.0),
            })
            .collect();
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let obstacles = vec![
            // Hay bale / barrier centered at (50, 10)
            PropObstacleObb {
                center_xy_m: [50.0, 10.0],
                axis_x_xy: [1.0, 0.0],
                axis_y_xy: [0.0, 1.0],
                half_extents_m: [1.0, 1.0],
                min_z_m: 0.0,
                max_z_m: 2.3,
                is_building: false,
                is_vehicle: false,
            },
            // Chair at (70, 10) — seated spectator MUST be preserved even if OBB existed
            PropObstacleObb {
                center_xy_m: [70.0, 10.0],
                axis_x_xy: [1.0, 0.0],
                axis_y_xy: [0.0, 1.0],
                half_extents_m: [0.5, 0.5],
                min_z_m: 0.0,
                max_z_m: 0.9,
                is_building: false,
                is_vehicle: false,
            },
            // Overhead arch spanning (90, 10), bottom Z = 2.5 m > 2.0 m
            PropObstacleObb {
                center_xy_m: [90.0, 10.0],
                axis_x_xy: [1.0, 0.0],
                axis_y_xy: [0.0, 1.0],
                half_extents_m: [2.0, 1.0],
                min_z_m: 2.5,
                max_z_m: 6.0,
                is_building: false,
                is_vehicle: false,
            },
            // 45-deg rotated closed building centered at (120, 12), long thin box (3.0 x 0.6 half-ext)
            PropObstacleObb {
                center_xy_m: [120.0, 12.0],
                axis_x_xy: [inv_s2, inv_s2],
                axis_y_xy: [-inv_s2, inv_s2],
                half_extents_m: [3.0, 0.6],
                min_z_m: 0.0,
                max_z_m: 4.0,
                is_building: true,
                is_vehicle: false,
            },
        ];
        let spot = |x: f32, y: f32, seated: bool, name: &str| WrcgSpectatorSpot {
            position_m: glam::Vec3::new(x, y, 0.0),
            original_yaw_deg: None,
            seated,
            group: if seated { "CHAISE" } else { "Public" }.to_string(),
            node_name: name.to_string(),
        };
        let spots = vec![
            spot(50.0, 10.0, false, "inside_bale"), // rejected (center)
            spot(51.25, 10.0, false, "inside_bale_pad"), // rejected (within 0.35 m pad)
            spot(51.50, 10.0, false, "outside_bale_pad"), // kept (0.50 m outside)
            spot(70.0, 10.0, true, "seated_on_chair"), // kept (seated)
            spot(90.0, 10.0, false, "under_arch"),  // kept (overhead min_z > 2.0)
            spot(121.8, 13.8, false, "in_rotated_wall"), // rejected (along rotated +X)
            spot(118.2, 13.8, false, "outside_rot_aabb"), // kept (in AABB corner, outside OBB)
        ];
        let plan = plan_stage_crowds_with_spectators_and_obstacles(
            &route,
            [0.0, 0.0, 0.0],
            None,
            CrowdRegion::Alsace,
            &[],
            &spots,
            &obstacles,
        );
        let xs_m: Vec<i64> = plan
            .spawners
            .iter()
            .flat_map(|s| s.spectators.iter())
            .map(|p| (p.position_cm[0] / 100.0 * 100.0).round() as i64)
            .collect();
        assert_eq!(xs_m.len(), 4, "expected 4 kept spots, got {xs_m:?}");
        for exp in [5150i64, 7000, 9000, 11820] {
            assert!(
                xs_m.contains(&exp),
                "missing kept spot x_cm={exp} in {xs_m:?}"
            );
        }
        // Nudge moves blocked marshal laterally outward to the first clear 0.5 m step.
        let nudged = nudge_clear_of_prop_obstacles(
            [50.0, 10.0],
            [0.0, 1.0],
            0.0,
            &obstacles[..1],
            MARSHAL_OBSTACLE_PAD_M,
        );
        assert!(
            (nudged[0] - 50.0).abs() < 1e-6 && nudged[1] > 11.75,
            "expected marshal nudged past 1.0 + 0.75 m = 11.75 m, got {nudged:?}"
        );
    }

    #[test]
    fn two_person_official_group_is_preserved_at_exact_plm_positions_facing_road() {
        let route: Vec<RoutePoint> = (0..=250)
            .map(|i| RoutePoint {
                s_m: f64::from(i),
                pos: DVec3::new(f64::from(i), 0.0, 0.0),
            })
            .collect();
        let spots = vec![
            // Two roadside marshals at s=100 m must NOT be thinned to 1 under default 0.33333 fraction.
            WrcgSpectatorSpot {
                position_m: glam::Vec3::new(100.0, 6.0, 0.0),
                original_yaw_deg: None,
                seated: false,
                group: "CHARACTERS_PS5".to_string(),
                node_name: "Marshal_5".to_string(),
            },
            WrcgSpectatorSpot {
                position_m: glam::Vec3::new(102.0, 6.2, 0.0),
                original_yaw_deg: None,
                seated: false,
                group: "CHARACTERS_PS5".to_string(),
                node_name: "Marshal_6".to_string(),
            },
            // Two paramedics beside an ambulance just behind the 3.5-4.0 m shoulder band.
            WrcgSpectatorSpot {
                position_m: glam::Vec3::new(200.0, -3.8, 0.0),
                original_yaw_deg: None,
                seated: false,
                group: "Global".to_string(),
                node_name: "Medic".to_string(),
            },
            WrcgSpectatorSpot {
                position_m: glam::Vec3::new(201.0, -4.1, 0.0),
                original_yaw_deg: None,
                seated: false,
                group: "Global".to_string(),
                node_name: "Medic_1".to_string(),
            },
        ];
        let plan = plan_stage_crowds_with_spectators_and_options(
            &route,
            [0.0, 0.0, 0.0],
            None,
            CrowdRegion::Autumn,
            &[],
            &spots,
            CrowdSpawnOptions::default(),
        );
        assert_eq!(plan.spawners.len(), 2, "expected 2 official spawners");
        let marshal_spawner = plan
            .spawners
            .iter()
            .find(|s| (s.anchor_cm[0] - 10_100.0).abs() < 100.0)
            .expect("missing s=100 m marshal spawner");
        assert_eq!(marshal_spawner.spectators.len(), 2);
        for spec in &marshal_spawner.spectators {
            // WRCG +Y -> UE -Y; facing the road (UE +Y) means yaw ~ 0 deg.
            assert!(
                spec.yaw_deg.abs() < 1e-6 || (spec.yaw_deg - 360.0).abs() < 1e-6,
                "marshal must face road, got yaw={}",
                spec.yaw_deg
            );
            assert!(
                (spec.position_cm[0] - 10_000.0).abs() < 1e-3
                    || (spec.position_cm[0] - 10_200.0).abs() < 1e-3
            );
        }
        let medic_spawner = plan
            .spawners
            .iter()
            .find(|s| (s.anchor_cm[0] - 20_070.0).abs() < 100.0)
            .expect("missing s=200 m medic spawner");
        assert_eq!(medic_spawner.spectators.len(), 2);
        for spec in &medic_spawner.spectators {
            // WRCG -Y -> UE +Y; facing the road (UE -Y) means yaw ~ 180 deg.
            assert!(
                (spec.yaw_deg - 180.0).abs() < 1e-6,
                "medic must face road, got yaw={}",
                spec.yaw_deg
            );
        }

        // Ordinary spectator inside a SAFETY_ZONE group or with a prefix-colliding name
        // must NOT be classified as an official.
        let mk_spot = |group: &str, node_name: &str| WrcgSpectatorSpot {
            position_m: glam::Vec3::new(10.0, 5.0, 0.0),
            original_yaw_deg: None,
            seated: false,
            group: group.to_string(),
            node_name: node_name.to_string(),
        };
        assert!(!is_wrcg_official_spot(&mk_spot("SAFETY_ZONE", "Public_01")));
        assert!(!is_wrcg_official_spot(&mk_spot("Global", "PRESSURE_01")));
        assert!(is_wrcg_official_spot(&mk_spot("Global", "SAFETY_1")));
        assert!(is_wrcg_official_spot(&mk_spot("Global", "Press-02")));
    }
}
