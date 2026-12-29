use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::gameplay::{GameplayStageData, GameplaySublevelBuilder};
use crate::package::verify_package_identity;
use crate::properties::PropertyValue;
use crate::svt::{DEFAULT_RVT_TILE_COUNT, DEFAULT_SVT_STREAM_LOW_MIPS, RvtSvtMetadata, SvtBounds};
use crate::umap::{GenericActorSpec, HismActorSpec, StaticMeshActorSpec, UmapBuilder};
use crate::usmap::Usmap;

/// Official ACR 0.7 `WorldPartitionRuntimeSpatialHash` `MainGrid` cell size (`350 m` = `35_000 cm`).
pub const WP_CELL_SIZE_CM: f64 = 35_000.0;
/// Official ACR 0.7 `MainGrid` loading range (`640 m` = `64_000 cm`).
pub const WP_LOADING_RANGE_CM: f64 = 64_000.0;
/// Official ACR 0.7 `bBlockOnSlowStreaming = false`.
pub const WP_BLOCK_ON_SLOW_STREAMING: bool = false;

/// Official ACR 0.7 HLOD material package path (`M_TrackHLOD` child).
pub const HLOD_MATERIAL_PACKAGE: &str = "/Game/Environments/RallyShared/HLODLayers/MI_TrackHLOD";
/// Official ACR 0.7 HLOD material object name.
pub const HLOD_MATERIAL_OBJECT: &str = "MI_TrackHLOD";
/// Official ACR 0.7 `MI_TrackHLOD` fuzzy distance fade (`220 m` = `22_000 cm`).
pub const HLOD_FUZZY_DISTANCE_FADE_CM: f32 = 22_000.0;

/// Integer 2D cell coordinate on the World Partition `MainGrid`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellCoord {
    pub x: i32,
    pub y: i32,
}

impl CellCoord {
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

/// UE5 World Partition `MainGrid` spatial hash configuration matching ACR 0.7 Supernova stages.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldPartitionGrid {
    pub cell_size_cm: f64,
    pub loading_range_cm: f64,
    pub block_on_slow_streaming: bool,
}

impl Default for WorldPartitionGrid {
    fn default() -> Self {
        Self::acr07_default()
    }
}

impl WorldPartitionGrid {
    /// Official ACR 0.7 `MainGrid`: `350 m` cells, `640 m` loading range, non-blocking streaming.
    pub const fn acr07_default() -> Self {
        Self {
            cell_size_cm: WP_CELL_SIZE_CM,
            loading_range_cm: WP_LOADING_RANGE_CM,
            block_on_slow_streaming: WP_BLOCK_ON_SLOW_STREAMING,
        }
    }

    pub fn new(
        cell_size_cm: f64,
        loading_range_cm: f64,
        block_on_slow_streaming: bool,
    ) -> Result<Self> {
        if !cell_size_cm.is_finite() || cell_size_cm <= 0.0 {
            bail!("WorldPartitionGrid cell_size_cm must be finite and > 0 (got {cell_size_cm})");
        }
        if !loading_range_cm.is_finite() || loading_range_cm < cell_size_cm {
            bail!(
                "WorldPartitionGrid loading_range_cm ({loading_range_cm}) must be >= cell_size_cm ({cell_size_cm})"
            );
        }
        Ok(Self {
            cell_size_cm,
            loading_range_cm,
            block_on_slow_streaming,
        })
    }

    /// Bucket a UE5 world `(x_cm, y_cm)` coordinate into its deterministic `MainGrid` cell.
    pub fn cell_for_position(&self, x_cm: f64, y_cm: f64) -> CellCoord {
        CellCoord {
            x: (x_cm / self.cell_size_cm).floor() as i32,
            y: (y_cm / self.cell_size_cm).floor() as i32,
        }
    }

    /// World-space `[min_xy, max_xy]` bounds in UE5 cm for `coord`.
    pub fn cell_bounds_cm(&self, coord: CellCoord) -> ([f64; 2], [f64; 2]) {
        let min_x = f64::from(coord.x) * self.cell_size_cm;
        let min_y = f64::from(coord.y) * self.cell_size_cm;
        (
            [min_x, min_y],
            [min_x + self.cell_size_cm, min_y + self.cell_size_cm],
        )
    }

    /// World-space center `(x_cm, y_cm)` of `coord`.
    pub fn cell_center_cm(&self, coord: CellCoord) -> [f64; 2] {
        let (min_xy, max_xy) = self.cell_bounds_cm(coord);
        [
            f64::midpoint(min_xy[0], max_xy[0]),
            f64::midpoint(min_xy[1], max_xy[1]),
        ]
    }

    /// Canonical UE5 `MainGrid` layer cell name (`MainGrid_L0_X<x>_Y<y>`).
    pub fn cell_name(coord: CellCoord) -> String {
        format!("MainGrid_L0_X{}_Y{}", coord.x, coord.y)
    }

    /// Deterministic 128-bit `SourceCellGuid` (`[u8; 16]`) binding a streaming cell and its
    /// `WorldPartitionHLOD` proxy together.
    pub fn source_cell_guid(stage_name: &str, coord: CellCoord) -> [u8; 16] {
        let hi = fnv1a_64_seed(0xCBF2_9CE4_8422_2325, stage_name, coord, 0);
        let lo = fnv1a_64_seed(0x8422_2325_CBF2_9CE4, stage_name, coord, 1);
        let mut guid = [0u8; 16];
        guid[0..8].copy_from_slice(&hi.to_le_bytes());
        guid[8..16].copy_from_slice(&lo.to_le_bytes());
        guid
    }

    /// Deterministic cell package stem hash used in `/Game/Levels/<StageName>/_Generated_/<CellHash>`.
    pub fn cell_hash(stage_name: &str, coord: CellCoord) -> String {
        let guid = Self::source_cell_guid(stage_name, coord);
        let mut lo = [0u8; 8];
        lo.copy_from_slice(&guid[0..8]);
        let v = u64::from_le_bytes(lo);
        format!("WP_{v:016X}")
    }

    /// Canonical UE5 package path for a streaming cell:
    /// `/Game/Levels/<StageName>/_Generated_/<CellHash>`.
    pub fn cell_package_path(stage_name: &str, coord: CellCoord) -> String {
        let hash = Self::cell_hash(stage_name, coord);
        format!("/Game/Levels/{stage_name}/_Generated_/{hash}")
    }

    /// Canonical UE5 package path for the persistent `.umap`: `/Game/Levels/<StageName>`.
    pub fn persistent_package_path(stage_name: &str) -> String {
        format!("/Game/Levels/{stage_name}")
    }

    /// Canonical UE5 package path for the Gameplay sublevel `.umap`:
    /// `/Game/Levels/<StageName>/<StageName>_<suffix>`.
    pub fn gameplay_package_path(stage_name: &str, suffix: &str) -> String {
        format!("/Game/Levels/{stage_name}/{stage_name}_{suffix}")
    }
}

/// Specification for a road-corridor `BoxReflectionCapture` actor placed in the persistent `.umap`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReflectionCaptureSpec {
    pub actor_name: String,
    /// World location in UE cm `[x, y, z]`.
    pub location: [f64; 3],
    /// Road heading yaw in degrees.
    pub yaw_deg: f64,
    /// Capture box scale in UE5 cm directly (official ACR 0.7 road boxes are ~`3000 x 1150 x 2500 cm`).
    pub scale: [f64; 3],
    /// Official ACR 0.7 `bRelight = true`.
    pub relight: bool,
    /// Official ACR 0.7 `bBoxCenterFollowsCamera = true`.
    pub box_center_follows_camera: bool,
    /// Official ACR 0.7 `BoxTransitionDistance = 300.0 cm`.
    pub box_transition_distance: f32,
    /// Official ACR 0.7 `BoxTransitionMultiplierXAxis = 4.5`.
    pub box_transition_multiplier_x_axis: f32,
}

impl ReflectionCaptureSpec {
    pub fn new(actor_name: impl Into<String>, location: [f64; 3], yaw_deg: f64) -> Self {
        Self {
            actor_name: actor_name.into(),
            location,
            yaw_deg,
            scale: [3_000.0, 1_150.0, 2_500.0],
            relight: true,
            box_center_follows_camera: true,
            box_transition_distance: 300.0,
            box_transition_multiplier_x_axis: 4.5,
        }
    }
}

/// Specification for the persistent `.umap`'s `BC_DMSky_*` actor (true stage GPS + volumetric fog).
#[derive(Debug, Clone, PartialEq)]
pub struct SkySpec {
    pub actor_name: String,
    pub blueprint_package: String,
    pub blueprint_class: String,
    pub latitude_deg: f64,
    pub longitude_deg: f64,
    pub year: i32,
    pub month: i32,
    pub day: i32,
    pub enable_volumetric_fog: bool,
    pub volumetric_fog_distance_cm: f32,
    pub fog_density: f32,
    pub fog_height_falloff: f32,
}

impl Default for SkySpec {
    fn default() -> Self {
        Self {
            actor_name: "BC_DMSky_Stage".to_string(),
            blueprint_package: "/Game/Blueprints/Sky/BC_DMSky_Candidate".to_string(),
            blueprint_class: "BC_DMSky_Candidate_C".to_string(),
            latitude_deg: 49.6,
            longitude_deg: 7.3,
            year: 2025,
            month: 6,
            day: 21,
            enable_volumetric_fog: true,
            volumetric_fog_distance_cm: 15_000.0,
            fog_density: 0.002_16,
            fog_height_falloff: 0.007_4,
        }
    }
}

/// Specification for a `WeatherOcclusionVolume` actor shielding tunnels/underpasses from rain/snow.
#[derive(Debug, Clone, PartialEq)]
pub struct WeatherOcclusionSpec {
    pub actor_name: String,
    pub location: [f64; 3],
    pub rotation: [f64; 3],
    pub extent_cm: [f64; 3],
}

/// Specification for the persistent `.umap`'s `RuntimeVirtualTextureVolume` binding `RVT_<Stage>`
/// and pre-baked `SVT_<Stage>` with `bUseStreamingMipsOnly = true` (zero `WrcgRvtWriter_*` actors).
#[derive(Debug, Clone, PartialEq)]
pub struct SvtRvtSpec {
    pub actor_name: String,
    pub rvt_package_path: String,
    pub rvt_object_name: String,
    pub svt_package_path: String,
    pub svt_object_name: String,
    pub bounds: SvtBounds,
    pub tile_count: u32,
    pub stream_low_mips: u32,
    pub use_streaming_mips_only: bool,
}

impl SvtRvtSpec {
    pub fn from_metadata(meta: &RvtSvtMetadata) -> Self {
        Self {
            actor_name: format!("RuntimeVirtualTextureVolume_{}", meta.svt_object_name),
            rvt_package_path: meta.rvt_package_path.clone(),
            rvt_object_name: meta.rvt_object_name.clone(),
            svt_package_path: meta.svt_package_path.clone(),
            svt_object_name: meta.svt_object_name.clone(),
            bounds: meta.bounds,
            tile_count: meta.tile_count,
            stream_low_mips: meta.stream_low_mips,
            use_streaming_mips_only: meta.use_streaming_mips_only,
        }
    }

    pub fn new(stage_name: &str, package_root: &str, bounds: SvtBounds) -> Self {
        let root = package_root.trim_end_matches('/');
        let rvt_object_name = format!("RVT_{stage_name}");
        let svt_object_name = format!("SVT_{stage_name}");
        Self {
            actor_name: format!("RuntimeVirtualTextureVolume_{stage_name}"),
            rvt_package_path: format!("{root}/{rvt_object_name}"),
            rvt_object_name,
            svt_package_path: format!("{root}/{svt_object_name}"),
            svt_object_name,
            bounds,
            tile_count: DEFAULT_RVT_TILE_COUNT,
            stream_low_mips: DEFAULT_SVT_STREAM_LOW_MIPS,
            use_streaming_mips_only: true,
        }
    }
}

/// Specification for an extra stock `RuntimeVirtualTextureVolume` actor (e.g. `RVT_Munster`)
/// that terrain writer copies render into so stock RVT grass materials sample live ground colour.
#[derive(Debug, Clone, PartialEq)]
pub struct StockRvtVolumeSpec {
    pub actor_name: String,
    pub rvt_package_path: String,
    pub rvt_object_name: String,
    pub bounds_min_cm: [f64; 3],
    pub bounds_max_cm: [f64; 3],
}

/// Add a `RuntimeVirtualTextureVolume` + `RuntimeVirtualTextureComponent` pair bound to a stock
/// `RuntimeVirtualTexture` asset. Returns `(actor_export_ref, component_export_ref)`.
pub fn add_stock_rvt_volume(
    builder: &mut UmapBuilder,
    spec: &StockRvtVolumeSpec,
    usmap: &Usmap,
) -> Result<(i32, i32)> {
    let rvt_imp = builder.ensure_asset_import(
        "/Script/Engine",
        "RuntimeVirtualTexture",
        &spec.rvt_package_path,
        &spec.rvt_object_name,
    );
    let mut comp_props = BTreeMap::new();
    comp_props.insert("VirtualTexture".to_string(), PropertyValue::Object(rvt_imp));
    let scale = [
        (spec.bounds_max_cm[0] - spec.bounds_min_cm[0]).max(1.0),
        (spec.bounds_max_cm[1] - spec.bounds_min_cm[1]).max(1.0),
        (spec.bounds_max_cm[2] - spec.bounds_min_cm[2]).max(1.0),
    ];
    let generic = GenericActorSpec {
        actor_name: spec.actor_name.clone(),
        actor_class_package: "/Script/Engine".to_string(),
        actor_class_name: "RuntimeVirtualTextureVolume".to_string(),
        component_name: "VirtualTextureComponent".to_string(),
        component_class_package: "/Script/Engine".to_string(),
        component_class_name: "RuntimeVirtualTextureComponent".to_string(),
        location: spec.bounds_min_cm,
        rotation: [0.0, 0.0, 0.0],
        scale,
        actor_properties: BTreeMap::new(),
        component_properties: comp_props,
        extra_component_deps: vec![rvt_imp],
    };
    builder.add_generic_actor(&generic, usmap)
}

/// Specification for a per-cell `WorldPartitionHLOD` distant proxy placed in the persistent `.umap`.
#[derive(Debug, Clone, PartialEq)]
pub struct HlodProxySpec {
    pub coord: CellCoord,
    pub actor_name: String,
    pub source_cell_guid: [u8; 16],
    pub mesh_package_path: String,
    pub mesh_asset_name: String,
    pub location: [f64; 3],
    pub material_package_path: String,
    pub material_asset_name: String,
    pub fuzzy_distance_fade_cm: f32,
}

/// Gameplay sublevel actor layout (`SplinesActor`, `RaceSector`, `PacenoteSetupActor`, triggers,
/// `BC_ReplayCamerasActor_C`).
#[derive(Debug, Clone, PartialEq)]
pub struct GameplaySublevelSpec {
    pub sublevel_suffix: String,
    pub splines_actor_name: String,
    pub race_sector_name: String,
    pub pacenote_setup_name: String,
    pub start_trigger_location: [f64; 3],
    pub end_trigger_location: [f64; 3],
    pub replay_camera_locations: Vec<[f64; 3]>,
}

impl Default for GameplaySublevelSpec {
    fn default() -> Self {
        Self {
            sublevel_suffix: "gameplay_fwd_real".to_string(),
            splines_actor_name: "SplinesActor".to_string(),
            race_sector_name: "RaceSector".to_string(),
            pacenote_setup_name: "PacenoteSetupActor".to_string(),
            start_trigger_location: [0.0, 0.0, 0.0],
            end_trigger_location: [10_000.0, 0.0, 0.0],
            replay_camera_locations: Vec::new(),
        }
    }
}

/// Planned contents of a single 350 m World Partition cell.
#[derive(Debug, Clone)]
pub struct PlannedCell {
    pub coord: CellCoord,
    pub cell_name: String,
    pub cell_hash: String,
    pub source_cell_guid: [u8; 16],
    pub package_path: String,
    pub bounds_min_cm: [f64; 2],
    pub bounds_max_cm: [f64; 2],
    pub static_meshes: Vec<StaticMeshActorSpec>,
    pub hisms: Vec<HismActorSpec>,
    pub hlod_proxy: HlodProxySpec,
}

/// Complete deterministic World Partition layout computed before binary `.umap` emission.
#[derive(Debug, Clone)]
pub struct WorldPartitionPlan {
    pub stage_name: String,
    pub grid: WorldPartitionGrid,
    pub persistent_package_path: String,
    pub gameplay_package_path: String,
    pub cells: Vec<PlannedCell>,
    pub reflection_capture_count: usize,
    pub weather_occlusion_count: usize,
    pub has_sky: bool,
    pub has_svt_rvt: bool,
    pub use_streaming_mips_only: bool,
}

/// Single emitted UE 5.6 `.umap` + `.uexp` binary package with its Content-relative path.
#[derive(Debug, Clone)]
pub struct EmittedUmapPackage {
    pub package_path: String,
    pub object_name: String,
    /// Path relative to `<legacy_root>` (e.g. `acr/Content/Levels/<StageName>.umap`).
    pub relative_content_path: String,
    pub umap: Vec<u8>,
    pub uexp: Vec<u8>,
    pub actor_count: usize,
}

/// Single emitted 350 m `_Generated_/<CellHash>.umap` streaming cell package.
#[derive(Debug, Clone)]
pub struct EmittedCellPackage {
    pub coord: CellCoord,
    pub cell_name: String,
    pub cell_hash: String,
    pub source_cell_guid: [u8; 16],
    pub package: EmittedUmapPackage,
    pub static_mesh_count: usize,
    pub hism_count: usize,
}

/// Complete emitted binary World Partition level set:
/// 1 persistent `.umap`, N× 350 m `_Generated_/<CellHash>.umap` cells, and 1 Gameplay sublevel `.umap`.
#[derive(Debug, Clone)]
pub struct WorldPartitionPackages {
    pub plan: WorldPartitionPlan,
    pub persistent: EmittedUmapPackage,
    pub cells: Vec<EmittedCellPackage>,
    pub gameplay: EmittedUmapPackage,
}

impl WorldPartitionPackages {
    /// Write persistent `.umap`, all `_Generated_/<CellHash>.umap` streaming cells, and the
    /// Gameplay sublevel `.umap` under `legacy_root`, verifying `verify_package_identity` on each.
    pub fn write_to_legacy_root(&self, legacy_root: &Path) -> Result<Vec<PathBuf>> {
        let mut written = Vec::with_capacity(self.cells.len() + 2);
        written.push(write_and_verify_package(legacy_root, &self.persistent)?);
        for cell in &self.cells {
            written.push(write_and_verify_package(legacy_root, &cell.package)?);
        }
        written.push(write_and_verify_package(legacy_root, &self.gameplay)?);
        Ok(written)
    }
}

/// Clean-slate ACR 0.7 World Partition builder partitioning stage actors into 350 m `MainGrid`
/// streaming cells, synthesizing per-cell `WorldPartitionHLOD` (`MI_TrackHLOD`) proxies, and
/// wiring persistent global actors (`RVT`/`SVT`, `BoxReflectionCapture`, `BC_DMSky_*`,
/// `WeatherOcclusionVolume`) plus the Gameplay sublevel.
#[derive(Debug, Clone)]
pub struct WorldPartitionBuilder {
    pub stage_name: String,
    pub grid: WorldPartitionGrid,
    pub static_meshes: Vec<StaticMeshActorSpec>,
    pub hisms: Vec<HismActorSpec>,
    pub reflection_captures: Vec<ReflectionCaptureSpec>,
    pub sky: Option<SkySpec>,
    pub weather_occlusions: Vec<WeatherOcclusionSpec>,
    pub svt_rvt: Option<SvtRvtSpec>,
    pub gameplay: GameplaySublevelSpec,
    /// Optional full ACR 0.7 Gameplay sublevel data (`SplinesActor`, `RaceSector`,
    /// `BC_StartSequenceTrigger_C` / `BC_EndSequenceTrigger_C`, `BC_ReplayCamerasActor_C`).
    pub gameplay_stage_data: Option<GameplayStageData>,
    pub custom_hlod_meshes: BTreeMap<CellCoord, (String, String)>,
}

impl WorldPartitionBuilder {
    pub fn new(stage_name: impl Into<String>) -> Self {
        Self {
            stage_name: stage_name.into(),
            grid: WorldPartitionGrid::acr07_default(),
            static_meshes: Vec::new(),
            hisms: Vec::new(),
            reflection_captures: Vec::new(),
            sky: None,
            weather_occlusions: Vec::new(),
            svt_rvt: None,
            gameplay: GameplaySublevelSpec::default(),
            gameplay_stage_data: None,
            custom_hlod_meshes: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn with_grid(mut self, grid: WorldPartitionGrid) -> Self {
        self.grid = grid;
        self
    }

    pub fn add_static_mesh(&mut self, spec: StaticMeshActorSpec) -> &mut Self {
        self.static_meshes.push(spec);
        self
    }

    pub fn add_hism(&mut self, spec: HismActorSpec) -> &mut Self {
        self.hisms.push(spec);
        self
    }

    pub fn add_reflection_capture(&mut self, spec: ReflectionCaptureSpec) -> &mut Self {
        self.reflection_captures.push(spec);
        self
    }

    pub fn set_sky(&mut self, spec: SkySpec) -> &mut Self {
        self.sky = Some(spec);
        self
    }

    pub fn add_weather_occlusion(&mut self, spec: WeatherOcclusionSpec) -> &mut Self {
        self.weather_occlusions.push(spec);
        self
    }

    pub fn set_svt_rvt(&mut self, spec: SvtRvtSpec) -> &mut Self {
        self.svt_rvt = Some(spec);
        self
    }

    pub fn set_gameplay(&mut self, spec: GameplaySublevelSpec) -> &mut Self {
        self.gameplay = spec;
        self
    }

    /// Attach full ACR 0.7 drivable Gameplay sublevel data (`SplinesActor`, `RaceSector`s,
    /// `BC_StartSequenceTrigger_C`/`BC_EndSequenceTrigger_C`, `BC_ReplayCamerasActor_C`).
    pub fn set_gameplay_stage_data(&mut self, data: GameplayStageData) -> &mut Self {
        self.gameplay
            .sublevel_suffix
            .clone_from(&data.sublevel_suffix);
        self.gameplay_stage_data = Some(data);
        self
    }

    /// Override the proxy `StaticMesh` `(package_path, asset_name)` used for a cell's `WorldPartitionHLOD`.
    pub fn set_cell_hlod_mesh(
        &mut self,
        coord: CellCoord,
        mesh_package_path: impl Into<String>,
        mesh_asset_name: impl Into<String>,
    ) -> &mut Self {
        self.custom_hlod_meshes
            .insert(coord, (mesh_package_path.into(), mesh_asset_name.into()));
        self
    }

    /// Deterministically partition all stage actors into 350 m `MainGrid` cells and compute
    /// `SourceCellGuid`, cell hashes, package paths, and per-cell `WorldPartitionHLOD` proxies.
    pub fn build_plan(&self) -> Result<WorldPartitionPlan> {
        if self.stage_name.is_empty() {
            bail!("WorldPartitionBuilder requires a non-empty stage_name");
        }
        if let Some(ref svt) = self.svt_rvt
            && !svt.use_streaming_mips_only
        {
            bail!(
                "ACR 0.7 SVT/RVT requires use_streaming_mips_only = true to eliminate duplicate WrcgRvtWriter_* actors"
            );
        }

        let mut sm_buckets: BTreeMap<CellCoord, Vec<StaticMeshActorSpec>> = BTreeMap::new();
        for sm in &self.static_meshes {
            let coord = self.grid.cell_for_position(sm.location[0], sm.location[1]);
            sm_buckets.entry(coord).or_default().push(sm.clone());
        }

        let mut hism_buckets: BTreeMap<CellCoord, Vec<HismActorSpec>> = BTreeMap::new();
        for hism in &self.hisms {
            let cx = f64::midpoint(
                hism.built_instance_bounds_min[0],
                hism.built_instance_bounds_max[0],
            );
            let cy = f64::midpoint(
                hism.built_instance_bounds_min[1],
                hism.built_instance_bounds_max[1],
            );
            let coord = self.grid.cell_for_position(cx, cy);
            hism_buckets.entry(coord).or_default().push(hism.clone());
        }

        let mut all_coords: Vec<CellCoord> = sm_buckets
            .keys()
            .chain(hism_buckets.keys())
            .copied()
            .collect();
        all_coords.sort();
        all_coords.dedup();

        let mut cells = Vec::with_capacity(all_coords.len());
        for coord in all_coords {
            let static_meshes = sm_buckets.remove(&coord).unwrap_or_default();
            let hisms = hism_buckets.remove(&coord).unwrap_or_default();
            cells.push(self.build_planned_cell(coord, static_meshes, hisms));
        }

        let persistent_package_path = WorldPartitionGrid::persistent_package_path(&self.stage_name);
        let gameplay_package_path = WorldPartitionGrid::gameplay_package_path(
            &self.stage_name,
            &self.gameplay.sublevel_suffix,
        );

        Ok(WorldPartitionPlan {
            stage_name: self.stage_name.clone(),
            grid: self.grid,
            persistent_package_path,
            gameplay_package_path,
            cells,
            reflection_capture_count: self.reflection_captures.len(),
            weather_occlusion_count: self.weather_occlusions.len(),
            has_sky: self.sky.is_some(),
            has_svt_rvt: self.svt_rvt.is_some(),
            use_streaming_mips_only: self
                .svt_rvt
                .as_ref()
                .is_none_or(|s| s.use_streaming_mips_only),
        })
    }

    fn build_planned_cell(
        &self,
        coord: CellCoord,
        static_meshes: Vec<StaticMeshActorSpec>,
        hisms: Vec<HismActorSpec>,
    ) -> PlannedCell {
        let cell_name = WorldPartitionGrid::cell_name(coord);
        let cell_hash = WorldPartitionGrid::cell_hash(&self.stage_name, coord);
        let source_cell_guid = WorldPartitionGrid::source_cell_guid(&self.stage_name, coord);
        let package_path = WorldPartitionGrid::cell_package_path(&self.stage_name, coord);
        let (bounds_min_cm, bounds_max_cm) = self.grid.cell_bounds_cm(coord);
        let center = self.grid.cell_center_cm(coord);

        let (hlod_mesh_pkg, hlod_mesh_asset) = self
            .custom_hlod_meshes
            .get(&coord)
            .cloned()
            .or_else(|| {
                static_meshes
                    .first()
                    .map(|sm| (sm.mesh_package_path.clone(), sm.mesh_asset_name.clone()))
            })
            .unwrap_or_else(|| {
                let asset = format!("SM_{}_HLOD_X{}_Y{}", self.stage_name, coord.x, coord.y);
                let pkg = format!("/Game/Environments/{}/HLOD/{asset}", self.stage_name);
                (pkg, asset)
            });

        let hlod_proxy = HlodProxySpec {
            coord,
            actor_name: format!("HLODTrack_X{}_Y{}", coord.x, coord.y),
            source_cell_guid,
            mesh_package_path: hlod_mesh_pkg,
            mesh_asset_name: hlod_mesh_asset,
            location: [center[0], center[1], 0.0],
            material_package_path: HLOD_MATERIAL_PACKAGE.to_string(),
            material_asset_name: HLOD_MATERIAL_OBJECT.to_string(),
            fuzzy_distance_fade_cm: HLOD_FUZZY_DISTANCE_FADE_CM,
        };

        PlannedCell {
            coord,
            cell_name,
            cell_hash,
            source_cell_guid,
            package_path,
            bounds_min_cm,
            bounds_max_cm,
            static_meshes,
            hisms,
            hlod_proxy,
        }
    }

    /// Emit the complete UE 5.6 binary World Partition package set from a cooked donor `.umap`/`.uexp`:
    /// persistent `.umap`, N× 350 m `_Generated_/<CellHash>.umap` streaming cells, and Gameplay sublevel.
    pub fn emit_packages(
        &self,
        donor_umap: &[u8],
        donor_uexp: &[u8],
        usmap: &Usmap,
    ) -> Result<WorldPartitionPackages> {
        let plan = self.build_plan()?;
        let persistent = self.emit_persistent_package(&plan, donor_umap, donor_uexp, usmap)?;

        let mut cells = Vec::with_capacity(plan.cells.len());
        for planned in &plan.cells {
            cells.push(emit_cell_package(planned, donor_umap, donor_uexp, usmap)?);
        }

        let gameplay = self.emit_gameplay_package(&plan, donor_umap, donor_uexp, usmap)?;

        Ok(WorldPartitionPackages {
            plan,
            persistent,
            cells,
            gameplay,
        })
    }

    fn emit_persistent_package(
        &self,
        plan: &WorldPartitionPlan,
        donor_umap: &[u8],
        donor_uexp: &[u8],
        usmap: &Usmap,
    ) -> Result<EmittedUmapPackage> {
        let mut builder = UmapBuilder::from_donor_bytes(donor_umap, donor_uexp)?;
        builder.set_target_package(&plan.persistent_package_path, &self.stage_name);

        if let Some(ref svt) = self.svt_rvt {
            add_svt_rvt_volume(&mut builder, svt, usmap)?;
        }
        if let Some(ref sky) = self.sky {
            add_sky_actor(&mut builder, sky, usmap)?;
        }
        for occ in &self.weather_occlusions {
            add_weather_occlusion_actor(&mut builder, occ, usmap)?;
        }
        for cap in &self.reflection_captures {
            add_reflection_capture_actor(&mut builder, cap, usmap)?;
        }
        for cell in &plan.cells {
            add_hlod_proxy_actor(&mut builder, &cell.hlod_proxy, usmap)?;
        }

        finalize_emitted_package(&builder, &plan.persistent_package_path, &self.stage_name)
    }

    fn emit_gameplay_package(
        &self,
        plan: &WorldPartitionPlan,
        donor_umap: &[u8],
        donor_uexp: &[u8],
        usmap: &Usmap,
    ) -> Result<EmittedUmapPackage> {
        if let Some(ref data) = self.gameplay_stage_data {
            let (pkg, _summary) = GameplaySublevelBuilder::new(data.clone())
                .build_package(donor_umap, donor_uexp, usmap)?;
            return Ok(pkg);
        }

        let object_name = format!("{}_{}", self.stage_name, self.gameplay.sublevel_suffix);
        let mut builder = UmapBuilder::from_donor_bytes(donor_umap, donor_uexp)?;
        builder.set_target_package(&plan.gameplay_package_path, &object_name);

        let actors = [
            (self.gameplay.splines_actor_name.as_str(), [0.0, 0.0, 0.0]),
            (self.gameplay.race_sector_name.as_str(), [0.0, 0.0, 0.0]),
            (self.gameplay.pacenote_setup_name.as_str(), [0.0, 0.0, 0.0]),
            (
                "BC_StartSequenceTrigger_0",
                self.gameplay.start_trigger_location,
            ),
            (
                "BC_EndSequenceTrigger_0",
                self.gameplay.end_trigger_location,
            ),
            ("BC_ReplayCamerasActor_0", [0.0, 0.0, 0.0]),
        ];

        for (name, loc) in actors {
            let spec = GenericActorSpec {
                actor_name: name.to_string(),
                actor_class_package: "/Script/Engine".to_string(),
                actor_class_name: "Actor".to_string(),
                component_name: format!("{name}_Root"),
                component_class_package: "/Script/Engine".to_string(),
                component_class_name: "SceneComponent".to_string(),
                location: loc,
                rotation: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                actor_properties: BTreeMap::new(),
                component_properties: BTreeMap::new(),
                extra_component_deps: Vec::new(),
            };
            builder.add_generic_actor(&spec, usmap)?;
        }

        finalize_emitted_package(&builder, &plan.gameplay_package_path, &object_name)
    }
}

fn emit_cell_package(
    planned: &PlannedCell,
    donor_umap: &[u8],
    donor_uexp: &[u8],
    usmap: &Usmap,
) -> Result<EmittedCellPackage> {
    let mut builder = UmapBuilder::from_donor_bytes(donor_umap, donor_uexp)?;
    builder.set_target_package(&planned.package_path, &planned.cell_hash);

    for sm in &planned.static_meshes {
        builder.add_static_mesh_actor(sm, usmap)?;
    }
    for hism in &planned.hisms {
        builder.add_hism_actor(hism, usmap)?;
    }

    let package = finalize_emitted_package(&builder, &planned.package_path, &planned.cell_hash)?;
    Ok(EmittedCellPackage {
        coord: planned.coord,
        cell_name: planned.cell_name.clone(),
        cell_hash: planned.cell_hash.clone(),
        source_cell_guid: planned.source_cell_guid,
        package,
        static_mesh_count: planned.static_meshes.len(),
        hism_count: planned.hisms.len(),
    })
}

fn add_svt_rvt_volume(
    builder: &mut UmapBuilder,
    svt: &SvtRvtSpec,
    usmap: &Usmap,
) -> Result<(i32, i32)> {
    let rvt_imp = builder.ensure_asset_import(
        "/Script/Engine",
        "RuntimeVirtualTexture",
        &svt.rvt_package_path,
        &svt.rvt_object_name,
    );
    let svt_imp = builder.ensure_asset_import(
        "/Script/Engine",
        "VirtualTextureBuilder",
        &svt.svt_package_path,
        &svt.svt_object_name,
    );

    let mut comp_props = BTreeMap::new();
    comp_props.insert("VirtualTexture".to_string(), PropertyValue::Object(rvt_imp));
    comp_props.insert(
        "StreamingTexture".to_string(),
        PropertyValue::Object(svt_imp),
    );
    comp_props.insert(
        "StreamLowMips".to_string(),
        PropertyValue::Int32(svt.stream_low_mips as i32),
    );
    comp_props.insert(
        "bUseStreamingMipsOnly".to_string(),
        PropertyValue::Bool(svt.use_streaming_mips_only),
    );

    let spec = GenericActorSpec {
        actor_name: svt.actor_name.clone(),
        actor_class_package: "/Script/Engine".to_string(),
        actor_class_name: "RuntimeVirtualTextureVolume".to_string(),
        component_name: "VirtualTextureComponent".to_string(),
        component_class_package: "/Script/Engine".to_string(),
        component_class_name: "RuntimeVirtualTextureComponent".to_string(),
        location: [svt.bounds.min_x_cm, svt.bounds.min_y_cm, -10_000.0],
        rotation: [0.0, 0.0, 0.0],
        scale: [svt.bounds.extent_x(), svt.bounds.extent_y(), 50_000.0],
        actor_properties: BTreeMap::new(),
        component_properties: comp_props,
        extra_component_deps: vec![rvt_imp, svt_imp],
    };
    builder.add_generic_actor(&spec, usmap)
}

fn add_reflection_capture_actor(
    builder: &mut UmapBuilder,
    cap: &ReflectionCaptureSpec,
    usmap: &Usmap,
) -> Result<(i32, i32)> {
    let mut comp_props = BTreeMap::new();
    comp_props.insert("bRelight".to_string(), PropertyValue::Bool(cap.relight));
    comp_props.insert(
        "bBoxCenterFollowsCamera".to_string(),
        PropertyValue::Bool(cap.box_center_follows_camera),
    );
    comp_props.insert(
        "BoxTransitionDistance".to_string(),
        PropertyValue::Float(cap.box_transition_distance),
    );
    comp_props.insert(
        "BoxTransitionMultiplierXAxis".to_string(),
        PropertyValue::Float(cap.box_transition_multiplier_x_axis),
    );

    let spec = GenericActorSpec {
        actor_name: cap.actor_name.clone(),
        actor_class_package: "/Script/Engine".to_string(),
        actor_class_name: "BoxReflectionCapture".to_string(),
        component_name: "NewReflectionComponent".to_string(),
        component_class_package: "/Script/Engine".to_string(),
        component_class_name: "BoxReflectionCaptureComponent".to_string(),
        location: cap.location,
        rotation: [0.0, cap.yaw_deg, 0.0],
        scale: cap.scale,
        actor_properties: BTreeMap::new(),
        component_properties: comp_props,
        extra_component_deps: Vec::new(),
    };
    builder.add_generic_actor(&spec, usmap)
}

fn add_sky_actor(builder: &mut UmapBuilder, sky: &SkySpec, usmap: &Usmap) -> Result<(i32, i32)> {
    let mut actor_props = BTreeMap::new();
    actor_props.insert(
        "Latitude".to_string(),
        PropertyValue::Double(sky.latitude_deg),
    );
    actor_props.insert(
        "Longitude".to_string(),
        PropertyValue::Double(sky.longitude_deg),
    );
    actor_props.insert("Year".to_string(), PropertyValue::Int32(sky.year));
    actor_props.insert("Month".to_string(), PropertyValue::Int32(sky.month));
    actor_props.insert("Day".to_string(), PropertyValue::Int32(sky.day));

    let mut comp_props = BTreeMap::new();
    comp_props.insert(
        "bEnableVolumetricFog".to_string(),
        PropertyValue::Bool(sky.enable_volumetric_fog),
    );
    comp_props.insert(
        "VolumetricFogDistance".to_string(),
        PropertyValue::Float(sky.volumetric_fog_distance_cm),
    );
    comp_props.insert(
        "FogDensity".to_string(),
        PropertyValue::Float(sky.fog_density),
    );
    comp_props.insert(
        "FogHeightFalloff".to_string(),
        PropertyValue::Float(sky.fog_height_falloff),
    );

    let spec = GenericActorSpec {
        actor_name: sky.actor_name.clone(),
        actor_class_package: sky.blueprint_package.clone(),
        actor_class_name: sky.blueprint_class.clone(),
        component_name: "HeightFog".to_string(),
        component_class_package: "/Script/Engine".to_string(),
        component_class_name: "ExponentialHeightFogComponent".to_string(),
        location: [0.0, 0.0, 0.0],
        rotation: [0.0, 0.0, 0.0],
        scale: [1.0, 1.0, 1.0],
        actor_properties: actor_props,
        component_properties: comp_props,
        extra_component_deps: Vec::new(),
    };
    builder.add_generic_actor(&spec, usmap)
}

fn add_weather_occlusion_actor(
    builder: &mut UmapBuilder,
    occ: &WeatherOcclusionSpec,
    usmap: &Usmap,
) -> Result<(i32, i32)> {
    let spec = GenericActorSpec {
        actor_name: occ.actor_name.clone(),
        actor_class_package: "/Script/Engine".to_string(),
        actor_class_name: "Actor".to_string(),
        component_name: format!("{}_Bounds", occ.actor_name),
        component_class_package: "/Script/Engine".to_string(),
        component_class_name: "SceneComponent".to_string(),
        location: occ.location,
        rotation: occ.rotation,
        scale: occ.extent_cm,
        actor_properties: BTreeMap::new(),
        component_properties: BTreeMap::new(),
        extra_component_deps: Vec::new(),
    };
    builder.add_generic_actor(&spec, usmap)
}

fn add_hlod_proxy_actor(
    builder: &mut UmapBuilder,
    hlod: &HlodProxySpec,
    usmap: &Usmap,
) -> Result<(i32, i32)> {
    let mut sm_spec = StaticMeshActorSpec::new(
        &hlod.actor_name,
        &hlod.mesh_package_path,
        &hlod.mesh_asset_name,
    );
    sm_spec.location = hlod.location;
    sm_spec.max_draw_distance = hlod.fuzzy_distance_fade_cm;
    sm_spec.cast_shadow = false;
    sm_spec.override_materials.push((
        hlod.material_package_path.clone(),
        hlod.material_asset_name.clone(),
    ));
    builder.add_static_mesh_actor(&sm_spec, usmap)
}

fn finalize_emitted_package(
    builder: &UmapBuilder,
    package_path: &str,
    object_name: &str,
) -> Result<EmittedUmapPackage> {
    let (umap, uexp) = builder.to_bytes()?;
    let actor_count = builder.level_actors()?.len();
    let relative_content_path = package_path_to_content_rel(package_path)?;
    Ok(EmittedUmapPackage {
        package_path: package_path.to_string(),
        object_name: object_name.to_string(),
        relative_content_path,
        umap,
        uexp,
        actor_count,
    })
}

fn package_path_to_content_rel(package_path: &str) -> Result<String> {
    let rest = package_path.strip_prefix("/Game/").with_context(|| {
        format!("World Partition package path must start with '/Game/': {package_path}")
    })?;
    Ok(format!("acr/Content/{rest}.umap"))
}

fn write_and_verify_package(legacy_root: &Path, pkg: &EmittedUmapPackage) -> Result<PathBuf> {
    let dst = legacy_root.join(&pkg.relative_content_path);
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&dst, &pkg.umap)?;
    fs::write(dst.with_extension("uexp"), &pkg.uexp)?;
    verify_package_identity(legacy_root, &dst)?;
    Ok(dst)
}

fn fnv1a_64_seed(mut hash: u64, stage_name: &str, coord: CellCoord, lane: u8) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01B3;
    let feed = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(PRIME);
        }
    };
    feed(&mut hash, stage_name.as_bytes());
    feed(&mut hash, b"|MainGrid_L0|");
    feed(&mut hash, &coord.x.to_le_bytes());
    feed(&mut hash, &coord.y.to_le_bytes());
    feed(&mut hash, &[lane]);
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn find_limbo_donor(root: &Path) -> Option<PathBuf> {
        let nc = root.join("work/acr/native-compat");
        if let Ok(entries) = fs::read_dir(&nc) {
            for e in entries.flatten() {
                let cand = e.path().join("legacy/acr/Content/Levels/LimboLevel.umap");
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
        None
    }

    #[test]
    fn grid_bucketing_deterministic_guids_and_paths() {
        let grid = WorldPartitionGrid::acr07_default();
        assert!((grid.cell_size_cm - 35_000.0).abs() < 1e-6);
        assert!((grid.loading_range_cm - 64_000.0).abs() < 1e-6);
        assert!(!grid.block_on_slow_streaming);

        // Positive and negative coordinates bucket cleanly across 350 m boundaries
        assert_eq!(grid.cell_for_position(0.0, 0.0), CellCoord::new(0, 0));
        assert_eq!(
            grid.cell_for_position(34_999.9, 34_999.9),
            CellCoord::new(0, 0)
        );
        assert_eq!(
            grid.cell_for_position(35_000.0, -0.1),
            CellCoord::new(1, -1)
        );
        assert_eq!(
            grid.cell_for_position(-35_000.0, -35_000.1),
            CellCoord::new(-1, -2)
        );

        let g1 = WorldPartitionGrid::source_cell_guid("WrcgWalesHafren", CellCoord::new(2, -1));
        let g2 = WorldPartitionGrid::source_cell_guid("WrcgWalesHafren", CellCoord::new(2, -1));
        let g3 = WorldPartitionGrid::source_cell_guid("WrcgWalesHafren", CellCoord::new(2, 0));
        let g4 = WorldPartitionGrid::source_cell_guid("WrcgOtherStage", CellCoord::new(2, -1));
        assert_eq!(g1, g2, "GUID must be deterministic");
        assert_ne!(g1, g3, "Adjacent cells must have distinct GUIDs");
        assert_ne!(g1, g4, "Different stages must have distinct GUIDs");

        let pkg = WorldPartitionGrid::cell_package_path("WrcgWalesHafren", CellCoord::new(2, -1));
        assert!(pkg.starts_with("/Game/Levels/WrcgWalesHafren/_Generated_/WP_"));
        assert_eq!(
            WorldPartitionGrid::cell_name(CellCoord::new(2, -1)),
            "MainGrid_L0_X2_Y-1"
        );
    }

    #[test]
    fn builder_enforces_streaming_mips_only_and_buckets_hlod_and_actors() {
        let mut wp = WorldPartitionBuilder::new("WrcgTestStage");

        // Reject bUseStreamingMipsOnly = false (prevents legacy WrcgRvtWriter_* regression)
        let mut bad_svt = SvtRvtSpec::new(
            "WrcgTestStage",
            "/Game/Environments/WrcgTestStage/VirtualTexture",
            SvtBounds::new(-50_000.0, -50_000.0, 50_000.0, 50_000.0).unwrap(),
        );
        bad_svt.use_streaming_mips_only = false;
        wp.set_svt_rvt(bad_svt);
        assert!(wp.build_plan().is_err());

        // Valid bUseStreamingMipsOnly = true
        wp.set_svt_rvt(SvtRvtSpec::new(
            "WrcgTestStage",
            "/Game/Environments/WrcgTestStage/VirtualTexture",
            SvtBounds::new(-50_000.0, -50_000.0, 50_000.0, 50_000.0).unwrap(),
        ));

        let mut sm0 = StaticMeshActorSpec::new("Tile_0", "/Game/Test/SM_0", "SM_0");
        sm0.location = [10_000.0, 10_000.0, 0.0]; // Cell (0, 0)
        let mut sm1 = StaticMeshActorSpec::new("Tile_1", "/Game/Test/SM_1", "SM_1");
        sm1.location = [50_000.0, -10_000.0, 0.0]; // Cell (1, -1)
        let mut sm2 = StaticMeshActorSpec::new("Prop_0", "/Game/Test/SM_Prop", "SM_Prop");
        sm2.location = [15_000.0, 12_000.0, 100.0]; // Same cell (0, 0)

        wp.add_static_mesh(sm0)
            .add_static_mesh(sm1)
            .add_static_mesh(sm2)
            .add_reflection_capture(ReflectionCaptureSpec::new(
                "BoxReflectionCapture_0",
                [10_000.0, 5_000.0, 200.0],
                45.0,
            ))
            .set_sky(SkySpec::default())
            .add_weather_occlusion(WeatherOcclusionSpec {
                actor_name: "WeatherOcclusion_Tunnel0".to_string(),
                location: [20_000.0, 0.0, 300.0],
                rotation: [0.0, 0.0, 0.0],
                extent_cm: [1500.0, 600.0, 400.0],
            });

        let plan = wp.build_plan().unwrap();
        assert_eq!(plan.cells.len(), 2);
        assert!(plan.use_streaming_mips_only);
        assert!(plan.has_svt_rvt);
        assert!(plan.has_sky);
        assert_eq!(plan.reflection_capture_count, 1);
        assert_eq!(plan.weather_occlusion_count, 1);

        let c0 = plan
            .cells
            .iter()
            .find(|c| c.coord == CellCoord::new(0, 0))
            .unwrap();
        assert_eq!(c0.static_meshes.len(), 2);
        assert_eq!(c0.hlod_proxy.material_package_path, HLOD_MATERIAL_PACKAGE);
        assert_eq!(c0.hlod_proxy.material_asset_name, HLOD_MATERIAL_OBJECT);
        assert_eq!(c0.hlod_proxy.source_cell_guid, c0.source_cell_guid);
    }

    fn make_smoke_hism() -> HismActorSpec {
        HismActorSpec {
            actor_name: "PCGGrassContainer_25600_0_0_0".to_string(),
            component_name: "CustomGrassRegistererComponent_0".to_string(),
            mesh_package_path: "/Game/Environments/Test/SM_WildGrass".to_string(),
            mesh_asset_name: "SM_WildGrass".to_string(),
            override_materials: Vec::new(),
            sorted_instances: vec![0, 1],
            instance_reorder_table: vec![0, 1],
            num_built_instances: 2,
            instance_count_to_render: 2,
            occlusion_layer_num_nodes: 1,
            built_instance_bounds_min: [40_000.0, 1_000.0, 0.0],
            built_instance_bounds_max: [50_000.0, 9_000.0, 200.0],
            mesh_bounds_origin: [0.0, 0.0, 50.0],
            mesh_bounds_extent: [20.0, 20.0, 50.0],
            mesh_bounds_radius: 60.0,
            start_cull_distance: 10_000,
            end_cull_distance: 15_000,
            render_flags: crate::umap::HismRenderFlags::grass_or_shrub(),
            hism_extras: vec![0x01, 0x02, 0x03, 0x04],
        }
    }

    #[test]
    fn oracle_emit_persistent_cells_and_gameplay_verify_package_identity() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(donor_path) = find_limbo_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let donor_umap = fs::read(&donor_path).unwrap();
        let donor_uexp = fs::read(donor_path.with_extension("uexp")).unwrap();

        let mut wp = WorldPartitionBuilder::new("WrcgWpSmokeTest");
        let mut sm_a = StaticMeshActorSpec::new(
            "TrackTile_0_0",
            "/Game/Environments/WrcgWpSmokeTest/Meshes/SM_Track_0_0",
            "SM_Track_0_0",
        );
        sm_a.location = [5_000.0, 5_000.0, 0.0];

        let mut sm_b = StaticMeshActorSpec::new(
            "TrackTile_1_0",
            "/Game/Environments/WrcgWpSmokeTest/Meshes/SM_Track_1_0",
            "SM_Track_1_0",
        );
        sm_b.location = [45_000.0, 5_000.0, 0.0];

        wp.add_static_mesh(sm_a)
            .add_static_mesh(sm_b)
            .add_hism(make_smoke_hism())
            .add_reflection_capture(ReflectionCaptureSpec::new(
                "BoxReflectionCapture_0",
                [15_000.0, 5_000.0, 250.0],
                12.5,
            ))
            .set_sky(SkySpec::default())
            .add_weather_occlusion(WeatherOcclusionSpec {
                actor_name: "WeatherOcclusion_Tunnel0".to_string(),
                location: [25_000.0, 5_000.0, 150.0],
                rotation: [0.0, 0.0, 0.0],
                extent_cm: [2_000.0, 800.0, 500.0],
            })
            .set_svt_rvt(SvtRvtSpec::new(
                "WrcgWpSmokeTest",
                "/Game/Environments/WrcgWpSmokeTest/VirtualTexture",
                SvtBounds::new(0.0, 0.0, 70_000.0, 35_000.0).unwrap(),
            ))
            .set_gameplay_stage_data(
                GameplayStageData::from_centerline_cm(
                    "WrcgWpSmokeTest",
                    &[
                        [0.0, 0.0, 0.0],
                        [15_000.0, 2_000.0, 100.0],
                        [30_000.0, 0.0, 200.0],
                    ],
                    2,
                    15_000.0,
                )
                .unwrap(),
            );

        let emitted = wp.emit_packages(&donor_umap, &donor_uexp, &usmap).unwrap();
        assert_eq!(emitted.cells.len(), 2);
        // Persistent has 6 donor actors + SVT/RVT + Sky + WeatherOcclusion + ReflectionCapture + 2 HLODs = 12
        assert_eq!(emitted.persistent.actor_count, 12);
        // Gameplay has 6 donor actors + SplinesActor + 3 RaceSectors + Start + End + StartTargetPoint + ReplayCameras + PacenoteSetup = 15
        assert_eq!(emitted.gameplay.actor_count, 15);

        let tmp = std::env::temp_dir().join("ue_asset_wp_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let paths = emitted.write_to_legacy_root(&tmp).unwrap();
        assert_eq!(paths.len(), 4);

        // Reload each written package and confirm exact FolderName & actor counts
        let p_reloaded = UmapBuilder::open_donor(&paths[0]).unwrap();
        assert_eq!(
            p_reloaded.header.folder_name,
            "/Game/Levels/WrcgWpSmokeTest"
        );
        assert_eq!(p_reloaded.level_actors().unwrap().len(), 12);

        let c0_reloaded = UmapBuilder::open_donor(&paths[1]).unwrap();
        assert!(
            c0_reloaded
                .header
                .folder_name
                .starts_with("/Game/Levels/WrcgWpSmokeTest/_Generated_/WP_")
        );
        assert_eq!(c0_reloaded.level_actors().unwrap().len(), 7); // 6 donor + 1 TrackTile

        let c1_reloaded = UmapBuilder::open_donor(&paths[2]).unwrap();
        assert_eq!(c1_reloaded.level_actors().unwrap().len(), 8); // 6 donor + 1 TrackTile + 1 HISM

        let gp_reloaded = UmapBuilder::open_donor(&paths[3]).unwrap();
        assert_eq!(
            gp_reloaded.header.folder_name,
            "/Game/Levels/WrcgWpSmokeTest/WrcgWpSmokeTest_gameplay_fwd_real"
        );
        assert_eq!(gp_reloaded.level_actors().unwrap().len(), 15);

        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }
}
