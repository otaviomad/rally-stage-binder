use anyhow::{Result, bail};
use std::collections::BTreeMap;

use crate::package::FullExportEntry;
use crate::properties::{PropertyValue, write_unversioned_properties};
use crate::umap::{
    UmapBuilder, filter_schema_props, require_usmap_schema, write_cooked_actor_tail,
};
use crate::usmap::Usmap;
use crate::world_partition::{EmittedUmapPackage, WorldPartitionGrid};

/// Official ACR 0.7 `BC_StartSequenceTrigger_C` / `BC_EndSequenceTrigger_C` box half-extent (`cm`).
pub const TRIGGER_BOX_HALF_EXTENT_CM: [f64; 3] = [220.0, 220.0, 40.0];
/// Default `RaceSector` trigger gate half-extent (`cm`): at `Yaw = heading - 90°`, local `+X`
/// spans across the road (`±15 m` = `30 m` wide) and local `+Y` is along the road (`±1.5 m` thin).
pub const DEFAULT_SECTOR_BOX_HALF_EXTENT_CM: [f64; 3] = [1_500.0, 150.0, 800.0];
/// Default half-width (`cm`) used to offset `LeftBorderSpline` / `RightBorderSpline` from centerline.
pub const DEFAULT_SPLINE_HALF_WIDTH_CM: f64 = 450.0;
/// Maximum recommended per-side road/apron half-width (`cm`) matching legacy Panzerplatte (`800 cm`).
pub const MAX_SPLINE_HALF_WIDTH_CM: f64 = 800.0;
/// Official ACR 0.7 `ContourSpline` out-of-bounds loop lateral offset (`35 m` = `3,500 cm`,
/// matching official `WalesS4HafrenSouth` median `36.9 m`).
pub const CONTOUR_SPLINE_OFFSET_CM: f64 = 3_500.0;
/// UE 5.6 `USplineComponent::ReparamStepsPerSegment` CDO default (10 steps per spline segment).
/// `USplineComponent::GetDistanceAlongSplineAtSplineInputKey` indexes
/// `ReparamTable.Points[Floor(InKey) * ReparamStepsPerSegment]`, so an open spline with `N`
/// control points MUST carry `(N - 1) * 10 + 1` entries in `ReparamTable.Points`.
pub const SPLINE_REPARAM_STEPS_PER_SEGMENT: usize = 10;

/// Single control point along an ACR 0.7 `DMSplineComponent` in UE5 Z-up centimeters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GameplaySplinePoint {
    /// Cumulative arc-length distance along the spline in UE5 cm.
    pub s_cm: f64,
    /// World position `[x, y, z]` in UE5 Z-up cm.
    pub position_cm: [f64; 3],
    /// Road heading yaw in degrees (`atan2(dy, dx).to_degrees()`).
    pub heading_deg: f64,
    /// Road longitudinal grade slope in degrees (`atan2(dz, horiz).to_degrees()`).
    pub slope_deg: f64,
    /// Symmetric fallback road half-width in cm used when `left_width_cm`/`right_width_cm` are `None`.
    pub half_width_cm: f64,
    /// Optional independent left border / `DMSplineMetadata.LeftWidth` half-width in cm.
    pub left_width_cm: Option<f64>,
    /// Optional independent right border / `DMSplineMetadata.RightWidth` half-width in cm.
    pub right_width_cm: Option<f64>,
}

impl GameplaySplinePoint {
    /// Effective left half-width (`cm`), preferring `left_width_cm` over symmetric `half_width_cm`.
    #[must_use]
    pub fn effective_left_width_cm(&self) -> f64 {
        self.left_width_cm.unwrap_or(self.half_width_cm).abs()
    }

    /// Effective right half-width (`cm`), preferring `right_width_cm` over symmetric `half_width_cm`.
    #[must_use]
    pub fn effective_right_width_cm(&self) -> f64 {
        self.right_width_cm.unwrap_or(self.half_width_cm).abs()
    }

    /// Assign independent left and right half-widths (`cm`), updating `half_width_cm` to their mean.
    pub fn set_asymmetric_widths_cm(&mut self, left_cm: f64, right_cm: f64) {
        let l = left_cm.abs();
        let r = right_cm.abs();
        self.left_width_cm = Some(l);
        self.right_width_cm = Some(r);
        self.half_width_cm = f64::midpoint(l, r);
    }

    /// Return a copy with independent left and right half-widths (`cm`).
    #[must_use]
    pub fn with_asymmetric_widths_cm(mut self, left_cm: f64, right_cm: f64) -> Self {
        self.set_asymmetric_widths_cm(left_cm, right_cm);
        self
    }
}

/// Start / intermediate split / finish `RaceSector` boundary along the stage route.
#[derive(Debug, Clone, PartialEq)]
pub struct RaceSectorSpec {
    /// Sector ordinal (`0` = start, `1..N-1` = splits, `N` = finish).
    pub index: i32,
    /// Arc-length position along the route in UE5 cm.
    pub s_cm: f64,
    /// World gate center `[x, y, z]` in UE5 cm.
    pub location_cm: [f64; 3],
    /// Gate yaw in degrees.
    pub yaw_deg: f64,
    /// `BoxComponent` half-extent `[x, y, z]` in cm.
    pub box_extent_cm: [f64; 3],
}

/// Distinguishes `BC_StartSequenceTrigger_C` from `BC_EndSequenceTrigger_C`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceTriggerKind {
    Start,
    End,
}

/// Official ACR 0.7 Start Grid or Stop Control trigger box specification.
#[derive(Debug, Clone, PartialEq)]
pub struct SequenceTriggerSpec {
    pub kind: SequenceTriggerKind,
    /// World position `[x, y, z]` in UE5 cm.
    pub location_cm: [f64; 3],
    /// Road heading in degrees (`Yaw = heading_deg - 90.0`).
    pub heading_deg: f64,
    /// Road grade slope in degrees (`Roll = -slope_deg`).
    pub slope_deg: f64,
    /// `BoxComponent` half-extent in cm (default `220 x 220 x 40`).
    pub box_extent_cm: [f64; 3],
}

impl SequenceTriggerSpec {
    pub fn new(
        kind: SequenceTriggerKind,
        location_cm: [f64; 3],
        heading_deg: f64,
        slope_deg: f64,
    ) -> Self {
        Self {
            kind,
            location_cm,
            heading_deg,
            slope_deg,
            box_extent_cm: TRIGGER_BOX_HALF_EXTENT_CM,
        }
    }

    /// Official ACR 0.7 trigger box orientation `[Pitch, Yaw, Roll]` in degrees:
    /// `Pitch = 0`, `Yaw = heading - 90 deg`, `Roll = -slope`.
    pub fn rotation_deg(&self) -> [f64; 3] {
        [
            0.0,
            normalize_angle_deg(self.heading_deg - 90.0),
            -self.slope_deg,
        ]
    }
}

/// Single `TvCameraComponent` attached to `BC_ReplayCamerasActor_C`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayCameraSpec {
    pub name: String,
    /// Camera world location `[x, y, z]` in UE5 cm.
    pub location_cm: [f64; 3],
    /// Route spline distance (`cm`) where this camera activates.
    pub start_s_cm: f64,
    /// Route spline distance (`cm`) where this camera hands off.
    pub end_s_cm: f64,
    /// Initial focal length in millimeters (36 mm full-frame sensor).
    pub focal_length_mm: f32,
    /// Ending focal length in millimeters for zoom tracking.
    pub end_focal_length_mm: f32,
    /// Starting look-at `[Pitch, Yaw, Roll]` in degrees.
    pub start_rotation_deg: [f64; 3],
    /// Ending look-at `[Pitch, Yaw, Roll]` in degrees.
    pub end_rotation_deg: [f64; 3],
}

impl ReplayCameraSpec {
    /// Horizontal FOV in degrees derived from `focal_length_mm` on a 36 mm full-frame sensor.
    pub fn field_of_view_deg(&self) -> f32 {
        let fl = self.focal_length_mm.max(8.0);
        2.0 * (18.0f32 / fl).atan().to_degrees()
    }
}

/// Complete drivable ACR 0.7 Gameplay sublevel stage description.
#[derive(Debug, Clone, PartialEq)]
pub struct GameplayStageData {
    pub stage_name: String,
    pub sublevel_suffix: String,
    pub center_spline: Vec<GameplaySplinePoint>,
    pub ideal_spline: Vec<GameplaySplinePoint>,
    pub contour_spline: Vec<GameplaySplinePoint>,
    pub race_sectors: Vec<RaceSectorSpec>,
    pub start_trigger: SequenceTriggerSpec,
    pub end_trigger: SequenceTriggerSpec,
    pub replay_cameras: Vec<ReplayCameraSpec>,
    pub pacenote_actor_name: String,
    /// Optional UE package path to a `DT_Pacenote*` `UDataTable` wired onto
    /// `PacenoteSetupActor::PacenoteTable` (e.g. `"/Game/Data/Pacenote/Tables/DT_PacenoteStage"`).
    pub pacenote_table_pkg: Option<String>,
}

impl GameplayStageData {
    /// Synthesize a complete drivable `GameplayStageData` from ordered UE5 Z-up centimeter
    /// centerline points (`points_cm.len() >= 2`).
    pub fn from_centerline_cm(
        stage_name: impl Into<String>,
        points_cm: &[[f64; 3]],
        sector_count: usize,
        camera_spacing_cm: f64,
    ) -> Result<Self> {
        if points_cm.len() < 2 {
            bail!(
                "GameplayStageData requires at least 2 centerline points (got {})",
                points_cm.len()
            );
        }
        let stage_name = stage_name.into();
        if stage_name.is_empty() {
            bail!("GameplayStageData requires a non-empty stage_name");
        }

        let center_spline = build_spline_points(points_cm, DEFAULT_SPLINE_HALF_WIDTH_CM);
        let contour_spline = build_closed_contour_spline(&center_spline, CONTOUR_SPLINE_OFFSET_CM);
        let first = center_spline[0];
        let last = center_spline[center_spline.len() - 1];
        let total_len_cm = last.s_cm.max(1.0);

        let sectors = sector_count.max(2);
        let mut race_sectors = Vec::with_capacity(sectors + 1);
        for idx in 0..=sectors {
            let target_s = total_len_cm * (idx as f64 / sectors as f64);
            let pt = sample_spline_at_s(&center_spline, target_s);
            race_sectors.push(RaceSectorSpec {
                index: idx as i32,
                s_cm: pt.s_cm,
                location_cm: pt.position_cm,
                yaw_deg: normalize_angle_deg(pt.heading_deg - 90.0),
                box_extent_cm: DEFAULT_SECTOR_BOX_HALF_EXTENT_CM,
            });
        }

        let start_trigger = SequenceTriggerSpec::new(
            SequenceTriggerKind::Start,
            first.position_cm,
            first.heading_deg,
            first.slope_deg,
        );
        let end_trigger = SequenceTriggerSpec::new(
            SequenceTriggerKind::End,
            last.position_cm,
            last.heading_deg,
            last.slope_deg,
        );

        let replay_cameras = build_default_replay_cameras(&center_spline, camera_spacing_cm);

        Ok(Self {
            stage_name,
            sublevel_suffix: "gameplay_fwd_real".to_string(),
            ideal_spline: center_spline.clone(),
            contour_spline,
            center_spline,
            race_sectors,
            start_trigger,
            end_trigger,
            replay_cameras,
            pacenote_actor_name: "PacenoteSetupActor".to_string(),
            pacenote_table_pkg: None,
        })
    }

    /// Wire an optional `DT_Pacenote*` `UDataTable` package path onto `PacenoteSetupActor`.
    #[must_use]
    pub fn with_pacenote_table(mut self, pkg_path: impl Into<String>) -> Self {
        self.pacenote_table_pkg = Some(pkg_path.into());
        self
    }

    pub fn package_path(&self) -> String {
        WorldPartitionGrid::gameplay_package_path(&self.stage_name, &self.sublevel_suffix)
    }

    pub fn object_name(&self) -> String {
        format!("{}_{}", self.stage_name, self.sublevel_suffix)
    }
}

/// Summary metrics for an emitted Gameplay sublevel package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GameplaySublevelSummary {
    pub package_path: String,
    pub object_name: String,
    pub spline_point_count: usize,
    pub race_sector_count: usize,
    pub replay_camera_count: usize,
    pub total_actors: usize,
    pub total_exports: usize,
}

/// Pure-Rust binary UE 5.6 ACR 0.7 Gameplay sublevel composer emitting:
/// - `SplinesActor` + `DMSplineComponent`s (`CenterSpline`, `IdealSpline`, `ContourSpline`,
///   `LeftBorderSpline`, `RightBorderSpline`)
/// - `RaceSector` start/split/finish actors (`Trigger` `BoxComponent` + `SplineLocationsComponent`)
/// - `BC_StartSequenceTrigger_C` & `BC_EndSequenceTrigger_C` (`220x220x40 cm`, `Yaw=heading-90`,
///   `Roll=-slope`)
/// - `BC_ReplayCamerasActor_C` + N× `TvCameraComponent`s
/// - `PacenoteSetupActor`
#[derive(Debug, Clone)]
pub struct GameplaySublevelBuilder {
    pub data: GameplayStageData,
}

impl GameplaySublevelBuilder {
    pub fn new(data: GameplayStageData) -> Self {
        Self { data }
    }

    /// Build a standalone Gameplay `.umap`/`.uexp` binary package from a cooked donor `.umap`.
    pub fn build_package(
        &self,
        donor_umap: &[u8],
        donor_uexp: &[u8],
        usmap: &Usmap,
    ) -> Result<(EmittedUmapPackage, GameplaySublevelSummary)> {
        let mut builder = UmapBuilder::from_donor_bytes(donor_umap, donor_uexp)?;
        let pkg_path = self.data.package_path();
        let obj_name = self.data.object_name();
        builder.set_target_package(&pkg_path, &obj_name);

        let summary = self.emit_into_umap(&mut builder, usmap)?;
        let (umap, uexp) = builder.to_bytes()?;
        let relative_content_path = pkg_path
            .strip_prefix("/Game/")
            .map(|rest| format!("acr/Content/{rest}.umap"))
            .ok_or_else(|| anyhow::anyhow!("Invalid gameplay package path '{pkg_path}'"))?;

        let pkg = EmittedUmapPackage {
            package_path: pkg_path,
            object_name: obj_name,
            relative_content_path,
            umap,
            uexp,
            actor_count: summary.total_actors,
        };
        Ok((pkg, summary))
    }

    /// Emit all ACR 0.7 Gameplay actors directly into an existing `UmapBuilder`.
    pub fn emit_into_umap(
        &self,
        builder: &mut UmapBuilder,
        usmap: &Usmap,
    ) -> Result<GameplaySublevelSummary> {
        if self.data.center_spline.len() < 2 {
            bail!("GameplaySublevelBuilder requires at least 2 center_spline points");
        }

        emit_splines_actor(builder, &self.data, usmap)?;
        for sector in &self.data.race_sectors {
            emit_race_sector(builder, sector, usmap)?;
        }
        emit_sequence_trigger(builder, &self.data.start_trigger, usmap)?;
        emit_sequence_trigger(builder, &self.data.end_trigger, usmap)?;
        emit_start_target_point_actor(builder, &self.data.start_trigger, usmap)?;
        emit_replay_cameras_actor(builder, &self.data.replay_cameras, usmap)?;
        emit_pacenote_setup_actor(
            builder,
            &self.data.pacenote_actor_name,
            self.data.pacenote_table_pkg.as_deref(),
            usmap,
        )?;

        Ok(GameplaySublevelSummary {
            package_path: self.data.package_path(),
            object_name: self.data.object_name(),
            spline_point_count: self.data.center_spline.len(),
            race_sector_count: self.data.race_sectors.len(),
            replay_camera_count: self.data.replay_cameras.len(),
            total_actors: builder.level_actors()?.len(),
            total_exports: builder.header.exports.len(),
        })
    }
}

struct SubobjectDesc {
    object_name: String,
    class_index: i32,
    template_index: i32,
    outer_index: i32,
    object_flags: u32,
    payload: Vec<u8>,
    create_before_ser_deps: Vec<i32>,
    register_as_level_actor: bool,
}

fn push_export_with_deps(builder: &mut UmapBuilder, desc: SubobjectDesc) -> Result<i32> {
    let name_idx = builder.ensure_name(&desc.object_name);
    let first_dep = builder.header.preload_dependencies.len() as i32;
    for &dep in &desc.create_before_ser_deps {
        builder.header.preload_dependencies.push(dep);
    }
    builder.header.preload_dependencies.push(desc.class_index);
    builder
        .header
        .preload_dependencies
        .push(desc.template_index);
    builder.header.preload_dependencies.push(desc.outer_index);

    let entry = FullExportEntry {
        class_index: desc.class_index,
        super_index: 0,
        template_index: desc.template_index,
        outer_index: desc.outer_index,
        object_name: (name_idx, 0),
        object_flags: desc.object_flags,
        serial_size: desc.payload.len() as i64,
        serial_offset: 0,
        b_forced_export: 0,
        b_not_for_client: 0,
        b_not_for_server: 0,
        b_is_inherited_instance: 0,
        package_flags: 0,
        b_not_always_loaded_for_editor_game: 0,
        b_is_asset: 0,
        b_generate_public_hash: 0,
        first_export_dependency: first_dep,
        ser_before_ser_deps: 0,
        create_before_ser_deps: desc.create_before_ser_deps.len() as i32,
        ser_before_create_deps: 2,
        create_before_create_deps: 1,
    };
    builder.add_raw_export(entry, desc.payload, desc.register_as_level_actor)
}

fn serialize_actor_props(
    usmap: &Usmap,
    preferred_schema: &str,
    _fallback_schema: &str,
    props: &BTreeMap<String, PropertyValue>,
    actor_label: &str,
) -> Result<Vec<u8>> {
    let schema = require_usmap_schema(usmap, preferred_schema)?;
    let filtered = filter_schema_props(usmap, schema, props);
    let mut payload = Vec::new();
    write_unversioned_properties(&mut payload, usmap, schema, &filtered)?;
    write_cooked_actor_tail(&mut payload, actor_label);
    Ok(payload)
}

fn serialize_component_props(
    usmap: &Usmap,
    preferred_schema: &str,
    _fallback_schema: &str,
    props: &BTreeMap<String, PropertyValue>,
) -> Result<Vec<u8>> {
    let schema = require_usmap_schema(usmap, preferred_schema)?;
    let filtered = filter_schema_props(usmap, schema, props);
    let mut payload = Vec::new();
    write_unversioned_properties(&mut payload, usmap, schema, &filtered)?;
    // Cooked UE 5.6 USceneComponent / UActorComponent trailer: bHasGuid=0 (4B) + 0i32 (4B) = 8B
    payload.extend_from_slice(&0i32.to_le_bytes());
    payload.extend_from_slice(&0i32.to_le_bytes());
    Ok(payload)
}

fn build_splines_actor_props(
    root_ref: i32,
    center_ref: i32,
    ideal_ref: i32,
    contour_ref: i32,
    left_ref: i32,
    right_ref: i32,
) -> (BTreeMap<String, PropertyValue>, Vec<i32>) {
    let mut actor_props = BTreeMap::new();
    let actor_deps = vec![
        root_ref,
        center_ref,
        ideal_ref,
        contour_ref,
        left_ref,
        right_ref,
    ];
    actor_props.insert("RootComponent".to_string(), PropertyValue::Object(root_ref));
    actor_props.insert(
        "CenterSpline".to_string(),
        PropertyValue::Object(center_ref),
    );
    actor_props.insert("IdealSpline".to_string(), PropertyValue::Object(ideal_ref));
    actor_props.insert(
        "ContourSpline".to_string(),
        PropertyValue::Object(contour_ref),
    );
    actor_props.insert(
        "LeftBorderSpline".to_string(),
        PropertyValue::Object(left_ref),
    );
    actor_props.insert(
        "RightBorderSpline".to_string(),
        PropertyValue::Object(right_ref),
    );
    (actor_props, actor_deps)
}

struct SplinesActorImports {
    actor_cls: i32,
    actor_tmpl: i32,
    spline_cls: i32,
    meta_cls: i32,
    meta_tmpl: i32,
    scene_cls: i32,
    root_tmpl: i32,
}

fn ensure_splines_actor_imports(builder: &mut UmapBuilder) -> SplinesActorImports {
    let engine_pkg = builder.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/Engine");
    let dm_pkg = builder.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/dmphysics");
    let actor_cls = builder.ensure_import("/Script/CoreUObject", "Class", dm_pkg, "SplinesActor");
    let actor_tmpl = builder.ensure_import(
        "/Script/dmphysics",
        "SplinesActor",
        dm_pkg,
        "Default__SplinesActor",
    );
    let spline_cls =
        builder.ensure_import("/Script/CoreUObject", "Class", dm_pkg, "DMSplineComponent");
    let meta_cls =
        builder.ensure_import("/Script/CoreUObject", "Class", dm_pkg, "DMSplineMetadata");
    let meta_tmpl = builder.ensure_import(
        "/Script/dmphysics",
        "DMSplineMetadata",
        dm_pkg,
        "Default__DMSplineMetadata",
    );
    let scene_cls =
        builder.ensure_import("/Script/CoreUObject", "Class", engine_pkg, "SceneComponent");
    let root_tmpl = builder.ensure_import("/Script/CoreUObject", "Object", actor_tmpl, "Root");
    SplinesActorImports {
        actor_cls,
        actor_tmpl,
        spline_cls,
        meta_cls,
        meta_tmpl,
        scene_cls,
        root_tmpl,
    }
}

fn emit_splines_actor(
    builder: &mut UmapBuilder,
    data: &GameplayStageData,
    usmap: &Usmap,
) -> Result<i32> {
    let imp = ensure_splines_actor_imports(builder);
    let level_ref = (builder.persistent_level_export_idx + 1) as i32;
    let base_idx = builder.header.exports.len() as i32;
    let (actor_ref, root_ref) = (base_idx + 1, base_idx + 2);
    let (center_ref, ideal_ref, ideal_meta_ref, contour_ref, left_ref, right_ref) = (
        base_idx + 3,
        base_idx + 4,
        base_idx + 5,
        base_idx + 6,
        base_idx + 7,
        base_idx + 8,
    );

    let (actor_props, actor_deps) = build_splines_actor_props(
        root_ref,
        center_ref,
        ideal_ref,
        contour_ref,
        left_ref,
        right_ref,
    );
    let actor_name = format!("SplinesActor_{}", data.stage_name);
    let actor_payload =
        serialize_actor_props(usmap, "SplinesActor", "Actor", &actor_props, &actor_name)?;
    let actual_actor = push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: actor_name,
            class_index: imp.actor_cls,
            template_index: imp.actor_tmpl,
            outer_index: level_ref,
            object_flags: 0x0000_0008,
            payload: actor_payload,
            create_before_ser_deps: actor_deps,
            register_as_level_actor: true,
        },
    )?;
    debug_assert_eq!(actual_actor, actor_ref);

    let root_payload =
        serialize_component_props(usmap, "SceneComponent", "SceneComponent", &BTreeMap::new())?;
    let actual_root = push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: "Root".to_string(),
            class_index: imp.scene_cls,
            template_index: imp.root_tmpl,
            outer_index: actor_ref,
            object_flags: 0x0004_0008,
            payload: root_payload,
            create_before_ser_deps: Vec::new(),
            register_as_level_actor: false,
        },
    )?;
    debug_assert_eq!(actual_root, root_ref);

    emit_all_five_dm_splines(
        builder,
        data,
        &imp,
        (actor_ref, root_ref, ideal_ref, ideal_meta_ref),
        usmap,
    )?;

    Ok(actual_actor)
}

fn emit_all_five_dm_splines(
    builder: &mut UmapBuilder,
    data: &GameplayStageData,
    imp: &SplinesActorImports,
    refs: (i32, i32, i32, i32),
    usmap: &Usmap,
) -> Result<()> {
    let (actor_ref, root_ref, ideal_ref, ideal_meta_ref) = refs;
    let ideal_pts = if data.ideal_spline.len() >= 2 {
        &data.ideal_spline
    } else {
        &data.center_spline
    };
    let contour_pts = if data.contour_spline.len() >= 2 {
        &data.contour_spline
    } else {
        &data.center_spline
    };
    let left_pts = offset_spline_lateral(&data.center_spline, -1.0);
    let right_pts = offset_spline_lateral(&data.center_spline, 1.0);

    let base_refs = (imp.spline_cls, imp.actor_tmpl, actor_ref, root_ref);
    emit_dm_spline_component(
        builder,
        "CenterSpline",
        &data.center_spline,
        base_refs,
        SplineComponentOpts::default(),
        usmap,
    )?;
    emit_dm_spline_component(
        builder,
        "IdealSpline",
        ideal_pts,
        base_refs,
        SplineComponentOpts {
            metadata_ref: Some(ideal_meta_ref),
            ..SplineComponentOpts::default()
        },
        usmap,
    )?;
    let actual_meta = emit_dm_spline_metadata(
        builder,
        ideal_pts,
        imp.meta_cls,
        imp.meta_tmpl,
        ideal_ref,
        usmap,
    )?;
    debug_assert_eq!(actual_meta, ideal_meta_ref);
    emit_dm_spline_component(
        builder,
        "ContourSpline",
        contour_pts,
        base_refs,
        SplineComponentOpts {
            closed_loop: true,
            component_tags: &["RespawnPlane"],
            metadata_ref: None,
        },
        usmap,
    )?;
    emit_dm_spline_component(
        builder,
        "LeftBorderSpline",
        &left_pts,
        base_refs,
        SplineComponentOpts::default(),
        usmap,
    )?;
    emit_dm_spline_component(
        builder,
        "RightBorderSpline",
        &right_pts,
        base_refs,
        SplineComponentOpts::default(),
        usmap,
    )?;
    Ok(())
}

#[derive(Default, Clone, Copy)]
struct SplineComponentOpts<'a> {
    metadata_ref: Option<i32>,
    closed_loop: bool,
    component_tags: &'a [&'a str],
}

fn emit_dm_spline_component(
    builder: &mut UmapBuilder,
    name: &str,
    pts: &[GameplaySplinePoint],
    refs: (i32, i32, i32, i32),
    opts: SplineComponentOpts<'_>,
    usmap: &Usmap,
) -> Result<i32> {
    let (spline_cls, actor_tmpl, actor_ref, root_ref) = refs;
    let tmpl = builder.ensure_import("/Script/CoreUObject", "Object", actor_tmpl, name);
    let mut comp_props = BTreeMap::new();
    let mut deps = vec![root_ref];
    if let Some(mref) = opts.metadata_ref {
        comp_props.insert("MetaData".to_string(), PropertyValue::Object(mref));
        deps.push(mref);
    }
    comp_props.insert("SplineCurves".to_string(), build_spline_curves_prop(pts));
    comp_props.insert(
        "bSplineHasBeenEdited".to_string(),
        PropertyValue::Bool(true),
    );
    if opts.closed_loop {
        comp_props.insert("bClosedLoop".to_string(), PropertyValue::Bool(true));
    }
    comp_props.insert("AttachParent".to_string(), PropertyValue::Object(root_ref));
    if !opts.component_tags.is_empty() {
        let tags: Vec<PropertyValue> = opts
            .component_tags
            .iter()
            .map(|tag| PropertyValue::Name {
                index: builder.ensure_name(tag),
                number: 0,
            })
            .collect();
        comp_props.insert("ComponentTags".to_string(), PropertyValue::Array(tags));
    }
    let payload =
        serialize_component_props(usmap, "DMSplineComponent", "SplineComponent", &comp_props)?;
    push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: name.to_string(),
            class_index: spline_cls,
            template_index: tmpl,
            outer_index: actor_ref,
            object_flags: 0x0004_0008,
            payload,
            create_before_ser_deps: deps,
            register_as_level_actor: false,
        },
    )
}

fn emit_dm_spline_metadata(
    builder: &mut UmapBuilder,
    pts: &[GameplaySplinePoint],
    meta_cls: i32,
    meta_tmpl: i32,
    spline_ref: i32,
    usmap: &Usmap,
) -> Result<i32> {
    let make_curve = |out_val_fn: fn(&GameplaySplinePoint) -> f32| {
        let points: Vec<PropertyValue> = pts
            .iter()
            .enumerate()
            .map(|(i, pt)| {
                let mut f = BTreeMap::new();
                f.insert("InVal".to_string(), PropertyValue::Float(i as f32));
                f.insert("OutVal".to_string(), PropertyValue::Float(out_val_fn(pt)));
                f.insert("ArriveTangent".to_string(), PropertyValue::Float(0.0));
                f.insert("LeaveTangent".to_string(), PropertyValue::Float(0.0));
                f.insert("InterpMode".to_string(), PropertyValue::Byte(0));
                PropertyValue::Struct {
                    struct_type: "InterpCurvePointFloat".to_string(),
                    fields: f,
                }
            })
            .collect();
        let mut cf = BTreeMap::new();
        cf.insert("Points".to_string(), PropertyValue::Array(points));
        PropertyValue::Struct {
            struct_type: "InterpCurveFloat".to_string(),
            fields: cf,
        }
    };
    let left_width_val = |pt: &GameplaySplinePoint| pt.effective_left_width_cm() as f32;
    let right_width_val = |pt: &GameplaySplinePoint| pt.effective_right_width_cm() as f32;
    let zero_val = |_pt: &GameplaySplinePoint| 0.0f32;
    // ACR 0.7 `Car::postStep_getCarData` indexes ALL SIX `FInterpCurveFloat` arrays on
    // `UDMSplineMetadata` unchecked (`0..IdealSpline.NumPoints`): leaving any curve empty
    // causes a NULL+4 crash in the ACR Physics Thread!
    let mut props = BTreeMap::new();
    props.insert("LeftWidth".to_string(), make_curve(left_width_val));
    props.insert("RightWidth".to_string(), make_curve(right_width_val));
    props.insert("SkidIntensity".to_string(), make_curve(zero_val));
    props.insert("ZoneSkidIntensity".to_string(), make_curve(zero_val));
    props.insert("ZoneForwLenPct".to_string(), make_curve(zero_val));
    props.insert("ZoneBackLenPct".to_string(), make_curve(zero_val));
    let filtered = filter_schema_props(usmap, "DMSplineMetadata", &props);
    let mut payload = Vec::new();
    write_unversioned_properties(&mut payload, usmap, "DMSplineMetadata", &filtered)?;
    payload.extend_from_slice(&0i32.to_le_bytes());
    push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: "DMSplineMetadata_0".to_string(),
            class_index: meta_cls,
            template_index: meta_tmpl,
            outer_index: spline_ref,
            object_flags: 0x0000_0008,
            payload,
            create_before_ser_deps: Vec::new(),
            register_as_level_actor: false,
        },
    )
}

struct RaceSectorImports {
    sector_cls: i32,
    sector_tmpl: i32,
    box_cls: i32,
    trigger_tmpl: i32,
    sl_cls: i32,
    sl_tmpl: i32,
}

fn ensure_race_sector_imports(builder: &mut UmapBuilder) -> RaceSectorImports {
    let engine_pkg = builder.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/Engine");
    let acr_pkg = builder.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/acr");
    let sector_cls = builder.ensure_import("/Script/CoreUObject", "Class", acr_pkg, "RaceSector");
    let sector_tmpl =
        builder.ensure_import("/Script/acr", "RaceSector", acr_pkg, "Default__RaceSector");
    let box_cls = builder.ensure_import("/Script/CoreUObject", "Class", engine_pkg, "BoxComponent");
    let trigger_tmpl =
        builder.ensure_import("/Script/CoreUObject", "Object", sector_tmpl, "Trigger");
    let sl_cls = builder.ensure_import(
        "/Script/CoreUObject",
        "Class",
        acr_pkg,
        "SplineLocationsComponent",
    );
    let sl_tmpl = builder.ensure_import(
        "/Script/CoreUObject",
        "Object",
        sector_tmpl,
        "SplineLocations",
    );
    RaceSectorImports {
        sector_cls,
        sector_tmpl,
        box_cls,
        trigger_tmpl,
        sl_cls,
        sl_tmpl,
    }
}

fn emit_race_sector(
    builder: &mut UmapBuilder,
    sector: &RaceSectorSpec,
    usmap: &Usmap,
) -> Result<i32> {
    let imp = ensure_race_sector_imports(builder);
    let level_ref = (builder.persistent_level_export_idx + 1) as i32;
    let base_idx = builder.header.exports.len() as i32;
    let actor_ref = base_idx + 1;
    let trigger_ref = base_idx + 2;
    let sl_ref = base_idx + 3;

    let mut actor_props = BTreeMap::new();
    actor_props.insert("Trigger".to_string(), PropertyValue::Object(trigger_ref));
    actor_props.insert(
        "SplineLocationsComponent".to_string(),
        PropertyValue::Object(sl_ref),
    );
    actor_props.insert("Index".to_string(), PropertyValue::Int32(sector.index));
    actor_props.insert(
        "RootComponent".to_string(),
        PropertyValue::Object(trigger_ref),
    );

    let actor_name = format!("RaceSector_{}", sector.index);
    let actor_payload =
        serialize_actor_props(usmap, "RaceSector", "Actor", &actor_props, &actor_name)?;
    let actual_actor = push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: actor_name,
            class_index: imp.sector_cls,
            template_index: imp.sector_tmpl,
            outer_index: level_ref,
            object_flags: 0x0000_0008,
            payload: actor_payload,
            create_before_ser_deps: vec![trigger_ref, sl_ref],
            register_as_level_actor: true,
        },
    )?;
    debug_assert_eq!(actual_actor, actor_ref);

    let box_payload = build_trigger_box_payload(
        sector.box_extent_cm,
        sector.location_cm,
        [0.0, sector.yaw_deg, 0.0],
        usmap,
    )?;
    let actual_trigger = push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: "Trigger".to_string(),
            class_index: imp.box_cls,
            template_index: imp.trigger_tmpl,
            outer_index: actor_ref,
            object_flags: 0x0004_0008,
            payload: box_payload,
            create_before_ser_deps: Vec::new(),
            register_as_level_actor: false,
        },
    )?;
    debug_assert_eq!(actual_trigger, trigger_ref);

    let sl_payload = serialize_component_props(
        usmap,
        "SplineLocationsComponent",
        "ActorComponent",
        &BTreeMap::new(),
    )?;
    let actual_sl = push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: "SplineLocations".to_string(),
            class_index: imp.sl_cls,
            template_index: imp.sl_tmpl,
            outer_index: actor_ref,
            object_flags: 0x0004_0008,
            payload: sl_payload,
            create_before_ser_deps: Vec::new(),
            register_as_level_actor: false,
        },
    )?;
    debug_assert_eq!(actual_sl, sl_ref);

    Ok(actual_actor)
}

fn build_trigger_box_payload(
    extent_cm: [f64; 3],
    location_cm: [f64; 3],
    rotation_deg: [f64; 3],
    usmap: &Usmap,
) -> Result<Vec<u8>> {
    let mut box_props = BTreeMap::new();
    box_props.insert("BoxExtent".to_string(), PropertyValue::Vector3(extent_cm));
    box_props.insert(
        "RelativeLocation".to_string(),
        PropertyValue::Vector3(location_cm),
    );
    box_props.insert(
        "RelativeRotation".to_string(),
        PropertyValue::Rotator(rotation_deg),
    );
    serialize_component_props(usmap, "BoxComponent", "SceneComponent", &box_props)
}

struct TriggerImports {
    bp_cls: i32,
    bp_tmpl: i32,
    box_cls: i32,
    box_tmpl: i32,
    sl_cls: i32,
    sl_tmpl: i32,
}

fn ensure_trigger_imports(
    builder: &mut UmapBuilder,
    pkg_path: &str,
    bp_class: &str,
) -> TriggerImports {
    let engine_pkg = builder.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/Engine");
    let acr_pkg = builder.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/acr");
    let bp_pkg = builder.ensure_import("/Script/CoreUObject", "Package", 0, pkg_path);
    let bp_cls = builder.ensure_import(
        "/Script/Engine",
        "BlueprintGeneratedClass",
        bp_pkg,
        bp_class,
    );
    let bp_tmpl =
        builder.ensure_import(pkg_path, bp_class, bp_pkg, &format!("Default__{bp_class}"));
    let box_cls = builder.ensure_import("/Script/CoreUObject", "Class", engine_pkg, "BoxComponent");
    let box_tmpl = builder.ensure_import("/Script/Engine", "BoxComponent", bp_tmpl, "BoxComponent");
    let sl_cls = builder.ensure_import(
        "/Script/CoreUObject",
        "Class",
        acr_pkg,
        "SplineLocationsComponent",
    );
    let sl_tmpl = builder.ensure_import(
        "/Script/acr",
        "SplineLocationsComponent",
        bp_tmpl,
        "SplineLocations",
    );
    TriggerImports {
        bp_cls,
        bp_tmpl,
        box_cls,
        box_tmpl,
        sl_cls,
        sl_tmpl,
    }
}

fn emit_sequence_trigger(
    builder: &mut UmapBuilder,
    trigger: &SequenceTriggerSpec,
    usmap: &Usmap,
) -> Result<i32> {
    let (pkg_path, bp_class, actor_name) = match trigger.kind {
        SequenceTriggerKind::Start => (
            "/Game/Data/Gameplay/Triggers/BC_StartSequenceTrigger",
            "BC_StartSequenceTrigger_C",
            "BC_StartSequenceTrigger_C_0",
        ),
        SequenceTriggerKind::End => (
            "/Game/Data/Gameplay/Triggers/BC_EndSequenceTrigger",
            "BC_EndSequenceTrigger_C",
            "BC_EndSequenceTrigger_C_0",
        ),
    };

    let imp = ensure_trigger_imports(builder, pkg_path, bp_class);
    let level_ref = (builder.persistent_level_export_idx + 1) as i32;
    let base_idx = builder.header.exports.len() as i32;
    let actor_ref = base_idx + 1;
    let box_ref = base_idx + 2;
    let sl_ref = base_idx + 3;

    let mut actor_props = BTreeMap::new();
    actor_props.insert("BoxComponent".to_string(), PropertyValue::Object(box_ref));
    actor_props.insert(
        "SplineLocationsComponent".to_string(),
        PropertyValue::Object(sl_ref),
    );
    actor_props.insert("RootComponent".to_string(), PropertyValue::Object(box_ref));

    let actor_payload = serialize_actor_props(usmap, bp_class, "Actor", &actor_props, actor_name)?;
    let actual_actor = push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: actor_name.to_string(),
            class_index: imp.bp_cls,
            template_index: imp.bp_tmpl,
            outer_index: level_ref,
            object_flags: 0x0000_0008,
            payload: actor_payload,
            create_before_ser_deps: vec![box_ref, sl_ref],
            register_as_level_actor: true,
        },
    )?;
    debug_assert_eq!(actual_actor, actor_ref);

    let box_payload = build_trigger_box_payload(
        trigger.box_extent_cm,
        trigger.location_cm,
        trigger.rotation_deg(),
        usmap,
    )?;
    let actual_box = push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: "BoxComponent".to_string(),
            class_index: imp.box_cls,
            template_index: imp.box_tmpl,
            outer_index: actor_ref,
            object_flags: 0x0004_0008,
            payload: box_payload,
            create_before_ser_deps: Vec::new(),
            register_as_level_actor: false,
        },
    )?;
    debug_assert_eq!(actual_box, box_ref);

    let sl_payload = serialize_component_props(
        usmap,
        "SplineLocationsComponent",
        "ActorComponent",
        &BTreeMap::new(),
    )?;
    let actual_sl = push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: "SplineLocations".to_string(),
            class_index: imp.sl_cls,
            template_index: imp.sl_tmpl,
            outer_index: actor_ref,
            object_flags: 0x0004_0008,
            payload: sl_payload,
            create_before_ser_deps: Vec::new(),
            register_as_level_actor: false,
        },
    )?;
    debug_assert_eq!(actual_sl, sl_ref);

    Ok(actual_actor)
}

fn emit_start_target_point_actor(
    builder: &mut UmapBuilder,
    start_trigger: &SequenceTriggerSpec,
    usmap: &Usmap,
) -> Result<i32> {
    const BP_PKG: &str = "/Game/Data/Gameplay/Triggers/BC_CompleStartTargetPoint";
    const BP_CLS: &str = "BC_CompleStartTargetPoint_C";
    const ACTOR_NAME: &str = "BC_CompleStartTargetPoint_C_0";

    let engine_pkg = builder.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/Engine");
    let bp_pkg = builder.ensure_import("/Script/CoreUObject", "Package", 0, BP_PKG);
    let bp_cls = builder.ensure_import("/Script/Engine", "BlueprintGeneratedClass", bp_pkg, BP_CLS);
    let bp_tmpl = builder.ensure_import(
        BP_PKG,
        BP_CLS,
        bp_pkg,
        "Default__BC_CompleStartTargetPoint_C",
    );
    let scene_cls =
        builder.ensure_import("/Script/CoreUObject", "Class", engine_pkg, "SceneComponent");
    let scene_tmpl =
        builder.ensure_import("/Script/Engine", "SceneComponent", bp_tmpl, "SceneComp");

    let level_ref = (builder.persistent_level_export_idx + 1) as i32;
    let base_idx = builder.header.exports.len() as i32;
    let actor_ref = base_idx + 1;
    let comp_ref = base_idx + 2;

    let mut actor_props = BTreeMap::new();
    actor_props.insert("RootComponent".to_string(), PropertyValue::Object(comp_ref));
    let actor_payload = serialize_actor_props(usmap, BP_CLS, "Actor", &actor_props, ACTOR_NAME)?;
    let actual_actor = push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: ACTOR_NAME.to_string(),
            class_index: bp_cls,
            template_index: bp_tmpl,
            outer_index: level_ref,
            object_flags: 0x0000_0008,
            payload: actor_payload,
            create_before_ser_deps: vec![comp_ref],
            register_as_level_actor: true,
        },
    )?;
    debug_assert_eq!(actual_actor, actor_ref);

    let mut comp_props = BTreeMap::new();
    comp_props.insert(
        "RelativeLocation".to_string(),
        PropertyValue::Vector3(start_trigger.location_cm),
    );
    comp_props.insert(
        "RelativeRotation".to_string(),
        PropertyValue::Rotator([0.0, start_trigger.heading_deg, 0.0]),
    );
    let comp_payload =
        serialize_component_props(usmap, "SceneComponent", "SceneComponent", &comp_props)?;
    let actual_comp = push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: "SceneComp".to_string(),
            class_index: scene_cls,
            template_index: scene_tmpl,
            outer_index: actor_ref,
            object_flags: 0x0004_0008,
            payload: comp_payload,
            create_before_ser_deps: Vec::new(),
            register_as_level_actor: false,
        },
    )?;
    debug_assert_eq!(actual_comp, comp_ref);

    Ok(actual_actor)
}

struct ReplayCameraImports {
    bp_cls: i32,
    bp_tmpl: i32,
    scene_cls: i32,
    root_tmpl: i32,
    tv_cls: i32,
    tv_tmpl: i32,
}

fn ensure_replay_camera_imports(builder: &mut UmapBuilder) -> ReplayCameraImports {
    const BP_PKG: &str = "/Game/Data/Cameras/Common/BC_ReplayCamerasActor";
    const BP_CLS: &str = "BC_ReplayCamerasActor_C";

    let engine_pkg = builder.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/Engine");
    let acr_pkg = builder.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/acr");
    let bp_pkg = builder.ensure_import("/Script/CoreUObject", "Package", 0, BP_PKG);
    let bp_cls = builder.ensure_import("/Script/Engine", "BlueprintGeneratedClass", bp_pkg, BP_CLS);
    let bp_tmpl = builder.ensure_import(BP_PKG, BP_CLS, bp_pkg, "Default__BC_ReplayCamerasActor_C");
    let scene_cls =
        builder.ensure_import("/Script/CoreUObject", "Class", engine_pkg, "SceneComponent");
    let root_tmpl = builder.ensure_import(
        "/Script/Engine",
        "SceneComponent",
        bp_cls,
        "DefaultSceneRoot_GEN_VARIABLE",
    );
    let tv_cls =
        builder.ensure_import("/Script/CoreUObject", "Class", acr_pkg, "TvCameraComponent");
    let tv_tmpl = builder.ensure_import(
        "/Script/acr",
        "TvCameraComponent",
        acr_pkg,
        "Default__TvCameraComponent",
    );
    ReplayCameraImports {
        bp_cls,
        bp_tmpl,
        scene_cls,
        root_tmpl,
        tv_cls,
        tv_tmpl,
    }
}

fn emit_replay_cameras_actor(
    builder: &mut UmapBuilder,
    cameras: &[ReplayCameraSpec],
    usmap: &Usmap,
) -> Result<i32> {
    let imp = ensure_replay_camera_imports(builder);
    let level_ref = (builder.persistent_level_export_idx + 1) as i32;
    let base_idx = builder.header.exports.len() as i32;
    let actor_ref = base_idx + 1;
    let root_ref = base_idx + 2;

    let mut cam_refs = Vec::with_capacity(cameras.len());
    let mut actor_deps = vec![root_ref];
    for i in 0..cameras.len() {
        let cref = base_idx + 3 + i as i32;
        cam_refs.push(PropertyValue::Object(cref));
        actor_deps.push(cref);
    }

    let mut actor_props = BTreeMap::new();
    actor_props.insert(
        "DefaultSceneRoot".to_string(),
        PropertyValue::Object(root_ref),
    );
    actor_props.insert("RootComponent".to_string(), PropertyValue::Object(root_ref));
    if !cam_refs.is_empty() {
        actor_props.insert(
            "InstanceComponents".to_string(),
            PropertyValue::Array(cam_refs),
        );
    }

    let actor_payload = serialize_actor_props(
        usmap,
        "BC_ReplayCamerasActor_C",
        "Actor",
        &actor_props,
        "BC_ReplayCamerasActor_C_0",
    )?;
    let actual_actor = push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: "BC_ReplayCamerasActor_C_0".to_string(),
            class_index: imp.bp_cls,
            template_index: imp.bp_tmpl,
            outer_index: level_ref,
            object_flags: 0x0000_0008,
            payload: actor_payload,
            create_before_ser_deps: actor_deps,
            register_as_level_actor: true,
        },
    )?;
    debug_assert_eq!(actual_actor, actor_ref);

    let mut root_props = BTreeMap::new();
    root_props.insert("UCSSerializationIndex".to_string(), PropertyValue::Int32(0));
    root_props.insert("bNetAddressable".to_string(), PropertyValue::Bool(true));
    let scs_method = usmap
        .enum_value("EComponentCreationMethod", "SimpleConstructionScript")
        .unwrap_or(1) as u8;
    root_props.insert(
        "CreationMethod".to_string(),
        PropertyValue::Byte(scs_method),
    );
    let root_payload =
        serialize_component_props(usmap, "SceneComponent", "SceneComponent", &root_props)?;
    let actual_root = push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: "DefaultSceneRoot".to_string(),
            class_index: imp.scene_cls,
            template_index: imp.root_tmpl,
            outer_index: actor_ref,
            object_flags: 0x0000_0000,
            payload: root_payload,
            create_before_ser_deps: Vec::new(),
            register_as_level_actor: false,
        },
    )?;
    debug_assert_eq!(actual_root, root_ref);

    for cam in cameras {
        let cam_props = build_tv_camera_props(cam, root_ref);
        let payload =
            serialize_component_props(usmap, "TvCameraComponent", "SceneComponent", &cam_props)?;
        push_export_with_deps(
            builder,
            SubobjectDesc {
                object_name: cam.name.clone(),
                class_index: imp.tv_cls,
                template_index: imp.tv_tmpl,
                outer_index: actor_ref,
                object_flags: 0x0000_0008,
                payload,
                create_before_ser_deps: vec![root_ref],
                register_as_level_actor: false,
            },
        )?;
    }

    Ok(actual_actor)
}

fn emit_pacenote_setup_actor(
    builder: &mut UmapBuilder,
    actor_name: &str,
    pacenote_table_pkg: Option<&str>,
    usmap: &Usmap,
) -> Result<i32> {
    let acr_pkg = builder.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/acr");
    let cls = builder.ensure_import(
        "/Script/CoreUObject",
        "Class",
        acr_pkg,
        "PacenoteSetupActor",
    );
    let tmpl = builder.ensure_import(
        "/Script/acr",
        "PacenoteSetupActor",
        acr_pkg,
        "Default__PacenoteSetupActor",
    );
    let level_ref = (builder.persistent_level_export_idx + 1) as i32;

    let mut actor_props = BTreeMap::new();
    let mut create_before_ser_deps = Vec::new();
    if let Some(pkg_path) = pacenote_table_pkg {
        let obj_name = pkg_path.rsplit('/').next().unwrap_or(pkg_path);
        if !obj_name.is_empty() {
            let dt_imp =
                builder.ensure_asset_import("/Script/Engine", "DataTable", pkg_path, obj_name);
            actor_props.insert("PacenoteTable".to_string(), PropertyValue::Object(dt_imp));
            create_before_ser_deps.push(dt_imp);
        }
    }

    let payload = serialize_actor_props(
        usmap,
        "PacenoteSetupActor",
        "Actor",
        &actor_props,
        actor_name,
    )?;
    push_export_with_deps(
        builder,
        SubobjectDesc {
            object_name: actor_name.to_string(),
            class_index: cls,
            template_index: tmpl,
            outer_index: level_ref,
            object_flags: 0x0000_0008,
            payload,
            create_before_ser_deps,
            register_as_level_actor: true,
        },
    )
}

fn build_tv_camera_props(cam: &ReplayCameraSpec, root_ref: i32) -> BTreeMap<String, PropertyValue> {
    let mut tracking = BTreeMap::new();
    tracking.insert("bEnableTracking".to_string(), PropertyValue::Bool(true));
    tracking.insert(
        "RelativeOffset".to_string(),
        PropertyValue::Vector3([20.0, 15.0, 58.0]),
    );
    tracking.insert(
        "StartingRotation".to_string(),
        PropertyValue::Rotator(cam.start_rotation_deg),
    );
    tracking.insert(
        "EndingRotation".to_string(),
        PropertyValue::Rotator(cam.end_rotation_deg),
    );

    let mut zoom = BTreeMap::new();
    zoom.insert(
        "StartSplineDist".to_string(),
        PropertyValue::Float(cam.start_s_cm as f32),
    );
    zoom.insert(
        "EndSplineDist".to_string(),
        PropertyValue::Float(cam.end_s_cm as f32),
    );
    zoom.insert(
        "StartFocalLength".to_string(),
        PropertyValue::Float(cam.focal_length_mm),
    );
    zoom.insert(
        "EndFocalLength".to_string(),
        PropertyValue::Float(cam.end_focal_length_mm),
    );

    let mut props = BTreeMap::new();
    props.insert(
        "StartSplineDist".to_string(),
        PropertyValue::Float(cam.start_s_cm as f32),
    );
    props.insert(
        "TrackingSettings".to_string(),
        PropertyValue::Struct {
            struct_type: "CameraTrackingSettings".to_string(),
            fields: tracking,
        },
    );
    props.insert(
        "DefaultFocalLength".to_string(),
        PropertyValue::Float(cam.focal_length_mm),
    );
    props.insert(
        "ZoomSettings".to_string(),
        PropertyValue::Array(vec![PropertyValue::Struct {
            struct_type: "CameraZoomSettings".to_string(),
            fields: zoom,
        }]),
    );
    props.insert(
        "CurrentFocalLength".to_string(),
        PropertyValue::Float(cam.focal_length_mm),
    );
    props.insert(
        "FieldOfView".to_string(),
        PropertyValue::Float(cam.field_of_view_deg()),
    );
    props.insert(
        "bConstrainAspectRatio".to_string(),
        PropertyValue::Bool(false),
    );
    props.insert("AttachParent".to_string(), PropertyValue::Object(root_ref));
    props.insert(
        "RelativeLocation".to_string(),
        PropertyValue::Vector3(cam.location_cm),
    );
    props.insert(
        "RelativeRotation".to_string(),
        PropertyValue::Rotator(cam.start_rotation_deg),
    );
    props.insert("CreationMethod".to_string(), PropertyValue::Byte(3)); // EComponentCreationMethod::Instance
    props
}

fn build_spline_curves_prop(pts: &[GameplaySplinePoint]) -> PropertyValue {
    let mut pos_points = Vec::with_capacity(pts.len());
    let mut rot_points = Vec::with_capacity(pts.len());
    let mut scale_points = Vec::with_capacity(pts.len());
    let tangents: Vec<[f64; 3]> = (0..pts.len())
        .map(|i| compute_spline_tangent(pts, i))
        .collect();

    for (i, pt) in pts.iter().enumerate() {
        let tangent = tangents[i];
        let in_val = i as f32;

        let mut p_fields = BTreeMap::new();
        p_fields.insert("InVal".to_string(), PropertyValue::Float(in_val));
        p_fields.insert("OutVal".to_string(), PropertyValue::Vector3(pt.position_cm));
        p_fields.insert("ArriveTangent".to_string(), PropertyValue::Vector3(tangent));
        p_fields.insert("LeaveTangent".to_string(), PropertyValue::Vector3(tangent));
        p_fields.insert("InterpMode".to_string(), PropertyValue::Byte(1)); // CIM_CurveAuto
        pos_points.push(PropertyValue::Struct {
            struct_type: "InterpCurvePointVector".to_string(),
            fields: p_fields,
        });

        let mut r_fields = BTreeMap::new();
        r_fields.insert("InVal".to_string(), PropertyValue::Float(in_val));
        r_fields.insert(
            "OutVal".to_string(),
            PropertyValue::Quat([0.0, 0.0, 0.0, 1.0]),
        );
        r_fields.insert(
            "ArriveTangent".to_string(),
            PropertyValue::Quat([0.0, 0.0, 0.0, 1.0]),
        );
        r_fields.insert(
            "LeaveTangent".to_string(),
            PropertyValue::Quat([0.0, 0.0, 0.0, 1.0]),
        );
        r_fields.insert("InterpMode".to_string(), PropertyValue::Byte(1));
        rot_points.push(PropertyValue::Struct {
            struct_type: "InterpCurvePointQuat".to_string(),
            fields: r_fields,
        });

        let mut s_fields = BTreeMap::new();
        s_fields.insert("InVal".to_string(), PropertyValue::Float(in_val));
        s_fields.insert(
            "OutVal".to_string(),
            PropertyValue::Vector3([1.0, 1.0, 1.0]),
        );
        s_fields.insert(
            "ArriveTangent".to_string(),
            PropertyValue::Vector3([0.0, 0.0, 0.0]),
        );
        s_fields.insert(
            "LeaveTangent".to_string(),
            PropertyValue::Vector3([0.0, 0.0, 0.0]),
        );
        s_fields.insert("InterpMode".to_string(), PropertyValue::Byte(1));
        scale_points.push(PropertyValue::Struct {
            struct_type: "InterpCurvePointVector".to_string(),
            fields: s_fields,
        });
    }

    let reparam_points = build_reparam_table_points(pts, &tangents);

    let make_curve = |struct_type: &str, points: Vec<PropertyValue>| {
        let mut fields = BTreeMap::new();
        fields.insert("Points".to_string(), PropertyValue::Array(points));
        PropertyValue::Struct {
            struct_type: struct_type.to_string(),
            fields,
        }
    };

    let mut curves = BTreeMap::new();
    curves.insert(
        "Position".to_string(),
        make_curve("InterpCurveVector", pos_points),
    );
    curves.insert(
        "Rotation".to_string(),
        make_curve("InterpCurveQuat", rot_points),
    );
    curves.insert(
        "Scale".to_string(),
        make_curve("InterpCurveVector", scale_points),
    );
    curves.insert(
        "ReparamTable".to_string(),
        make_curve("InterpCurveFloat", reparam_points),
    );

    PropertyValue::Struct {
        struct_type: "SplineCurves".to_string(),
        fields: curves,
    }
}

/// Build the UE 5.6 `FSplineCurves::ReparamTable` with `SPLINE_REPARAM_STEPS_PER_SEGMENT` (10)
/// subdivisions per spline segment (`(N - 1) * 10 + 1` entries for an open spline of `N` points),
/// matching `FSplineCurves::UpdateSpline()` via 5-point Gauss-Legendre cubic Hermite integration.
fn build_reparam_table_points(
    pts: &[GameplaySplinePoint],
    tangents: &[[f64; 3]],
) -> Vec<PropertyValue> {
    let make_point = |in_val: f32, out_val: f32| {
        let mut fields = BTreeMap::new();
        fields.insert("InVal".to_string(), PropertyValue::Float(in_val));
        fields.insert("OutVal".to_string(), PropertyValue::Float(out_val));
        fields.insert("ArriveTangent".to_string(), PropertyValue::Float(0.0));
        fields.insert("LeaveTangent".to_string(), PropertyValue::Float(0.0));
        fields.insert("InterpMode".to_string(), PropertyValue::Byte(0)); // CIM_Linear
        PropertyValue::Struct {
            struct_type: "InterpCurvePointFloat".to_string(),
            fields,
        }
    };

    if pts.is_empty() {
        return Vec::new();
    }
    let steps = SPLINE_REPARAM_STEPS_PER_SEGMENT;
    let total_entries = pts.len().saturating_sub(1) * steps + 1;
    let mut out = Vec::with_capacity(total_entries);
    out.push(make_point(0.0, 0.0));

    let mut cumulative_cm = 0.0f64;
    for seg in 0..pts.len().saturating_sub(1) {
        let p0 = pts[seg].position_cm;
        let t0 = tangents[seg];
        let p1 = pts[seg + 1].position_cm;
        let t1 = tangents[seg + 1];
        for step in 1..=steps {
            let a = (step - 1) as f64 / steps as f64;
            let b = step as f64 / steps as f64;
            cumulative_cm += hermite_subsegment_length(p0, t0, p1, t1, a, b);
            let out_key = if step == steps {
                (seg + 1) as f32
            } else {
                seg as f32 + (step as f32 / steps as f32)
            };
            out.push(make_point(cumulative_cm as f32, out_key));
        }
    }
    out
}

/// 5-point Gauss-Legendre quadrature of `||H'(t)||` over `[a, b] ⊆ [0, 1]` for a cubic Hermite
/// spline segment `(p0, t0, p1, t1)` (matches UE 5.6 `FSplineCurves::GetSegmentLength`).
fn hermite_subsegment_length(
    p0: [f64; 3],
    t0: [f64; 3],
    p1: [f64; 3],
    t1: [f64; 3],
    a: f64,
    b: f64,
) -> f64 {
    const NODES: [f64; 5] = [
        0.0,
        -0.538_469_310_105_683_1,
        0.538_469_310_105_683_1,
        -0.906_179_845_938_664,
        0.906_179_845_938_664,
    ];
    const WEIGHTS: [f64; 5] = [
        0.568_888_888_888_888_9,
        0.478_628_670_499_366_47,
        0.478_628_670_499_366_47,
        0.236_926_885_056_189_08,
        0.236_926_885_056_189_08,
    ];
    let half = 0.5 * (b - a);
    let mid = f64::midpoint(a, b);
    let mut sum = 0.0;
    for (node, weight) in NODES.iter().zip(WEIGHTS.iter()) {
        let t = mid + half * node;
        let t2 = t * t;
        let hp0 = 6.0 * t2 - 6.0 * t;
        let ht0 = 3.0 * t2 - 4.0 * t + 1.0;
        let hp1 = -6.0 * t2 + 6.0 * t;
        let ht1 = 3.0 * t2 - 2.0 * t;
        let dx = hp0 * p0[0] + ht0 * t0[0] + hp1 * p1[0] + ht1 * t1[0];
        let dy = hp0 * p0[1] + ht0 * t0[1] + hp1 * p1[1] + ht1 * t1[1];
        let dz = hp0 * p0[2] + ht0 * t0[2] + hp1 * p1[2] + ht1 * t1[2];
        sum += weight * (dx * dx + dy * dy + dz * dz).sqrt();
    }
    half * sum
}

fn compute_spline_tangent(pts: &[GameplaySplinePoint], idx: usize) -> [f64; 3] {
    let prev = pts[idx.saturating_sub(1)].position_cm;
    let next = pts[(idx + 1).min(pts.len() - 1)].position_cm;
    let scale = if idx == 0 || idx + 1 == pts.len() {
        1.0
    } else {
        0.5
    };
    [
        (next[0] - prev[0]) * scale,
        (next[1] - prev[1]) * scale,
        (next[2] - prev[2]) * scale,
    ]
}

fn build_spline_points(points_cm: &[[f64; 3]], half_width_cm: f64) -> Vec<GameplaySplinePoint> {
    let mut out = Vec::with_capacity(points_cm.len());
    let mut s_cm = 0.0f64;

    for i in 0..points_cm.len() {
        if i > 0 {
            let a = points_cm[i - 1];
            let b = points_cm[i];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let dz = b[2] - a[2];
            s_cm += (dx * dx + dy * dy + dz * dz).sqrt();
        }
        let prev = points_cm[i.saturating_sub(1)];
        let next = points_cm[(i + 1).min(points_cm.len() - 1)];
        let dx = next[0] - prev[0];
        let dy = next[1] - prev[1];
        let dz = next[2] - prev[2];
        let horiz = dx.hypot(dy).max(1e-6);
        let heading_deg = dy.atan2(dx).to_degrees();
        let slope_deg = dz.atan2(horiz).to_degrees();

        out.push(GameplaySplinePoint {
            s_cm,
            position_cm: points_cm[i],
            heading_deg,
            slope_deg,
            half_width_cm,
            left_width_cm: None,
            right_width_cm: None,
        });
    }
    out
}

/// Curvature-adaptive resampling of dense 1 m centerline points into smooth ACR 0.7
/// `DMSplineComponent` spacing (`min_step_cm` on tight corners, `max_step_cm` on straights).
#[must_use]
pub fn resample_centerline_adaptive_cm(
    points_cm: &[[f64; 3]],
    min_step_cm: f64,
    max_step_cm: f64,
    max_heading_delta_deg: f64,
) -> Vec<[f64; 3]> {
    if points_cm.len() <= 2 {
        return points_cm.to_vec();
    }
    let min_step = min_step_cm.max(50.0);
    let max_step = max_step_cm.max(min_step);
    let mut out = Vec::with_capacity(points_cm.len() / 8 + 4);
    out.push(points_cm[0]);

    let mut last_kept = points_cm[0];
    let mut last_dir = {
        let d = [
            points_cm[1][0] - points_cm[0][0],
            points_cm[1][1] - points_cm[0][1],
        ];
        let l = d[0].hypot(d[1]).max(1e-6);
        [d[0] / l, d[1] / l]
    };

    for i in 1..(points_cm.len() - 1) {
        let p = points_cm[i];
        let dx = p[0] - last_kept[0];
        let dy = p[1] - last_kept[1];
        let dz = p[2] - last_kept[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist < min_step {
            continue;
        }
        let next = points_cm[i + 1];
        let ndx = next[0] - p[0];
        let ndy = next[1] - p[1];
        let nlen = ndx.hypot(ndy).max(1e-6);
        let cur_dir = [ndx / nlen, ndy / nlen];
        let dot = (last_dir[0] * cur_dir[0] + last_dir[1] * cur_dir[1]).clamp(-1.0, 1.0);
        let turn_deg = dot.acos().to_degrees();
        if dist >= max_step || turn_deg >= max_heading_delta_deg {
            out.push(p);
            last_kept = p;
            last_dir = cur_dir;
        }
    }
    let end = points_cm[points_cm.len() - 1];
    let end_dist = (end[0] - last_kept[0])
        .hypot(end[1] - last_kept[1])
        .hypot(end[2] - last_kept[2]);
    if end_dist < min_step * 0.4 && out.len() > 1 {
        let last_slot = out.len() - 1;
        out[last_slot] = end;
    } else {
        out.push(end);
    }
    out
}

/// Build a closed `ContourSpline` perimeter loop at `±offset_cm` around `center` (forward along
/// left perimeter, returning along right perimeter, matching official Wales `~36.9 m` corridor),
/// enforcing `>= 14 m` segment-to-centerline clearance and untangling local 2D self-intersections.
#[must_use]
pub fn build_closed_contour_spline(
    center: &[GameplaySplinePoint],
    offset_cm: f64,
) -> Vec<GameplaySplinePoint> {
    if center.len() < 2 {
        return center.to_vec();
    }
    let off = offset_cm.abs().max(500.0);
    let sized: Vec<GameplaySplinePoint> = center
        .iter()
        .map(|pt| GameplaySplinePoint {
            half_width_cm: off,
            left_width_cm: None,
            right_width_cm: None,
            ..*pt
        })
        .collect();
    let left_side = offset_spline_lateral_with_clamp(&sized, -1.0, true);
    let right_side = offset_spline_lateral_with_clamp(&sized, 1.0, true);
    let mut ring = Vec::with_capacity(left_side.len() + right_side.len());
    ring.extend_from_slice(&left_side);
    for pt in right_side.iter().rev() {
        ring.push(*pt);
    }
    // Enforce >= 14 m clearance from centerline segments and untangle any loop crossings on tight hairpins.
    let min_clear_cm = (off * 0.40).min(1_400.0);
    for _ in 0..4 {
        ring = untangle_self_intersections_2d(&ring, true);
        let pushed = push_contour_clear_of_center(&mut ring, center, min_clear_cm);
        if !pushed {
            break;
        }
    }
    let ring_cm: Vec<[f64; 3]> = ring.iter().map(|p| p.position_cm).collect();
    build_spline_points(&ring_cm, off)
}

/// Count exact non-adjacent 2D XY segment crossings in a spline (`0` = completely untangled).
#[must_use]
pub fn count_self_intersections_2d(pts: &[GameplaySplinePoint], closed: bool) -> usize {
    let n = pts.len();
    let seg_count = if closed { n } else { n.saturating_sub(1) };
    if seg_count < 4 {
        return 0;
    }
    let mut count = 0usize;
    for i in 0..seg_count {
        let a0 = pts[i].position_cm;
        let a1 = pts[(i + 1) % n].position_cm;
        for j in (i + 2)..seg_count {
            if closed && i == 0 && j + 1 == seg_count {
                continue;
            }
            let b0 = pts[j].position_cm;
            let b1 = pts[(j + 1) % n].position_cm;
            if segment_intersect_2d(a0, a1, b0, b1).is_some() {
                count += 1;
            }
        }
    }
    count
}

fn segment_intersect_2d(
    a0: [f64; 3],
    a1: [f64; 3],
    b0: [f64; 3],
    b1: [f64; 3],
) -> Option<(f64, f64)> {
    let rx = a1[0] - a0[0];
    let ry = a1[1] - a0[1];
    let sx = b1[0] - b0[0];
    let sy = b1[1] - b0[1];
    let denom = rx * sy - ry * sx;
    if denom.abs() < 1e-6 {
        return None;
    }
    let qpx = b0[0] - a0[0];
    let qpy = b0[1] - a0[1];
    let t = (qpx * sy - qpy * sx) / denom;
    let u = (qpx * ry - qpy * rx) / denom;
    if t > 1e-4 && t < 1.0 - 1e-4 && u > 1e-4 && u < 1.0 - 1e-4 {
        Some((t, u))
    } else {
        None
    }
}

/// Maximum segment index span treated as a local hairpin bowtie (never amputate global
/// figure-8 / parallel return-leg stage crossings such as `SSS_DE_PANZERPLATTE`).
const MAX_LOCAL_BOWTIE_SPAN: usize = 12;
/// Maximum sub-loop arc length (UE5 cm = `150 m`) allowed to be trimmed as a local bowtie.
const MAX_LOCAL_BOWTIE_ARC_CM: f64 = 15_000.0;

fn polyline_subloop_arc_cm(pts: &[GameplaySplinePoint], start: usize, end: usize) -> f64 {
    let n = pts.len();
    if n < 2 {
        return 0.0;
    }
    let mut arc = 0.0;
    let mut cur = start;
    while cur != end {
        let next = (cur + 1) % n;
        let a = pts[cur].position_cm;
        let b = pts[next].position_cm;
        arc += (b[0] - a[0]).hypot(b[1] - a[1]);
        cur = next;
    }
    arc
}

fn untangle_self_intersections_2d(
    pts: &[GameplaySplinePoint],
    closed: bool,
) -> Vec<GameplaySplinePoint> {
    let mut out = pts.to_vec();
    let max_passes = out.len().saturating_mul(2).max(16);
    for _ in 0..max_passes {
        let n = out.len();
        let seg_count = if closed { n } else { n.saturating_sub(1) };
        if seg_count < 4 {
            break;
        }
        let mut found: Option<(usize, usize, f64, bool)> = None;
        'outer: for i in 0..seg_count {
            let a0 = out[i].position_cm;
            let a1 = out[(i + 1) % n].position_cm;
            for j in (i + 2)..seg_count {
                if closed && i == 0 && j + 1 == seg_count {
                    continue;
                }
                let inner_len = j - i;
                let outer_len = n - inner_len;
                let trim_inner = inner_len <= MAX_LOCAL_BOWTIE_SPAN;
                let trim_outer = closed && (2..=MAX_LOCAL_BOWTIE_SPAN).contains(&outer_len);
                if !trim_inner && !trim_outer {
                    continue;
                }
                let b0 = out[j].position_cm;
                let b1 = out[(j + 1) % n].position_cm;
                if let Some((t, _)) = segment_intersect_2d(a0, a1, b0, b1) {
                    let use_outer = trim_outer && (!trim_inner || outer_len < inner_len);
                    let arc_cm = if use_outer {
                        polyline_subloop_arc_cm(&out, j, i)
                    } else {
                        polyline_subloop_arc_cm(&out, i, j)
                    };
                    if arc_cm <= MAX_LOCAL_BOWTIE_ARC_CM {
                        found = Some((i, j, t, use_outer));
                        break 'outer;
                    }
                }
            }
        }
        let Some((i, j, t, use_outer)) = found else {
            break;
        };
        let a0 = out[i];
        let a1 = out[(i + 1) % n];
        let inter = GameplaySplinePoint {
            position_cm: [
                a0.position_cm[0] + (a1.position_cm[0] - a0.position_cm[0]) * t,
                a0.position_cm[1] + (a1.position_cm[1] - a0.position_cm[1]) * t,
                a0.position_cm[2] + (a1.position_cm[2] - a0.position_cm[2]) * t,
            ],
            ..a0
        };
        if use_outer {
            let inner_len = j - i;
            let mut next = Vec::with_capacity(inner_len + 1);
            next.push(inter);
            next.extend_from_slice(&out[(i + 1)..=j]);
            out = next;
        } else {
            let inner_len = j - i;
            let mut next = Vec::with_capacity(n - inner_len + 1);
            next.extend_from_slice(&out[..=i]);
            next.push(inter);
            if j + 1 < n {
                next.extend_from_slice(&out[(j + 1)..]);
            }
            out = next;
        }
    }
    out
}

fn closest_point_on_segment_2d(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let ab2 = abx * abx + aby * aby;
    if ab2 < 1e-6 {
        return a;
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / ab2).clamp(0.0, 1.0);
    [a[0] + abx * t, a[1] + aby * t, a[2] + (b[2] - a[2]) * t]
}

fn push_contour_clear_of_center(
    ring: &mut [GameplaySplinePoint],
    center: &[GameplaySplinePoint],
    min_dist_cm: f64,
) -> bool {
    let mut moved = false;
    let min_d2 = min_dist_cm * min_dist_cm;
    for pt in ring.iter_mut() {
        let mut best_d2 = f64::INFINITY;
        let mut best_c = center[0].position_cm;
        if center.len() >= 2 {
            for seg in center.windows(2) {
                let cp = closest_point_on_segment_2d(
                    pt.position_cm,
                    seg[0].position_cm,
                    seg[1].position_cm,
                );
                let dx = pt.position_cm[0] - cp[0];
                let dy = pt.position_cm[1] - cp[1];
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_c = cp;
                }
            }
        } else {
            let dx = pt.position_cm[0] - best_c[0];
            let dy = pt.position_cm[1] - best_c[1];
            best_d2 = dx * dx + dy * dy;
        }
        if best_d2 < min_d2 {
            let dx = pt.position_cm[0] - best_c[0];
            let dy = pt.position_cm[1] - best_c[1];
            let d = best_d2.sqrt();
            let (nx, ny) = if d > 1.0 {
                (dx / d, dy / d)
            } else {
                let rad = pt.heading_deg.to_radians();
                (-rad.sin(), rad.cos())
            };
            pt.position_cm[0] = best_c[0] + nx * (min_dist_cm + 50.0);
            pt.position_cm[1] = best_c[1] + ny * (min_dist_cm + 50.0);
            moved = true;
        }
    }
    moved
}

fn offset_spline_lateral(pts: &[GameplaySplinePoint], sign: f64) -> Vec<GameplaySplinePoint> {
    offset_spline_lateral_with_clamp(pts, sign, false)
}

fn offset_spline_lateral_with_clamp(
    pts: &[GameplaySplinePoint],
    sign: f64,
    clamp_to_local_radius: bool,
) -> Vec<GameplaySplinePoint> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    let mut raw: Vec<GameplaySplinePoint> = Vec::with_capacity(pts.len());
    for (i, pt) in pts.iter().enumerate() {
        let rad = pt.heading_deg.to_radians();
        // Right-hand lateral normal in UE5 Z-up XY plane (+90 deg CCW from forward tangent).
        let nx = -rad.sin();
        let ny = rad.cos();
        let mut mag = if sign < 0.0 {
            pt.effective_left_width_cm()
        } else {
            pt.effective_right_width_cm()
        };
        if clamp_to_local_radius && i > 0 && i + 1 < pts.len() {
            let p_prev = pts[i - 1].position_cm;
            let p_cur = pt.position_cm;
            let p_next = pts[i + 1].position_cm;
            let v0 = [p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]];
            let v1 = [p_next[0] - p_cur[0], p_next[1] - p_cur[1]];
            let l0 = v0[0].hypot(v0[1]);
            let l1 = v1[0].hypot(v1[1]);
            if l0 > 1.0 && l1 > 1.0 {
                let d0 = [v0[0] / l0, v0[1] / l0];
                let d1 = [v1[0] / l1, v1[1] / l1];
                let cross = d0[0] * d1[1] - d0[1] * d1[0];
                let dot = (d0[0] * d1[0] + d0[1] * d1[1]).clamp(-1.0, 1.0);
                let d_theta = cross.atan2(dot); // > 0 means curving toward +normal (sign = +1)
                let ds = f64::midpoint(l0, l1);
                let inward_kappa = (d_theta / ds) * sign;
                if inward_kappa > 1e-6 {
                    let local_radius_cm = 1.0 / inward_kappa;
                    mag = mag.min((0.75 * local_radius_cm).max(80.0));
                }
            }
        }
        let d = sign * mag;
        raw.push(GameplaySplinePoint {
            position_cm: [
                pt.position_cm[0] + nx * d,
                pt.position_cm[1] + ny * d,
                pt.position_cm[2],
            ],
            ..*pt
        });
    }

    // Second-line monotonic progression guard: drop any inner-apex point that folds backward
    // relative to the local road tangent so hairpin borders never self-intersect into a bowtie.
    let mut clean = Vec::with_capacity(raw.len());
    clean.push(raw[0]);
    for pt in raw.iter().skip(1).take(raw.len().saturating_sub(2)) {
        let prev = clean[clean.len() - 1].position_cm;
        let rad = pt.heading_deg.to_radians();
        let tx = rad.cos();
        let ty = rad.sin();
        let prog = (pt.position_cm[0] - prev[0]) * tx + (pt.position_cm[1] - prev[1]) * ty;
        if prog > 10.0 {
            clean.push(*pt);
        }
    }
    if let Some(&last) = raw.last() {
        clean.push(last);
    }
    untangle_self_intersections_2d(&clean, false)
}

fn sample_spline_at_s(pts: &[GameplaySplinePoint], target_s: f64) -> GameplaySplinePoint {
    if target_s <= pts[0].s_cm {
        return pts[0];
    }
    let last = pts[pts.len() - 1];
    if target_s >= last.s_cm {
        return last;
    }
    for win in pts.windows(2) {
        let a = win[0];
        let b = win[1];
        if target_s <= b.s_cm {
            let span = (b.s_cm - a.s_cm).max(1e-6);
            let t = ((target_s - a.s_cm) / span).clamp(0.0, 1.0);
            let (left_width_cm, right_width_cm) =
                if a.left_width_cm.is_some() || b.left_width_cm.is_some() {
                    let la = a.effective_left_width_cm();
                    let lb = b.effective_left_width_cm();
                    let ra = a.effective_right_width_cm();
                    let rb = b.effective_right_width_cm();
                    (Some(la + (lb - la) * t), Some(ra + (rb - ra) * t))
                } else {
                    (None, None)
                };
            return GameplaySplinePoint {
                s_cm: target_s,
                position_cm: [
                    a.position_cm[0] + (b.position_cm[0] - a.position_cm[0]) * t,
                    a.position_cm[1] + (b.position_cm[1] - a.position_cm[1]) * t,
                    a.position_cm[2] + (b.position_cm[2] - a.position_cm[2]) * t,
                ],
                heading_deg: a.heading_deg,
                slope_deg: a.slope_deg + (b.slope_deg - a.slope_deg) * t,
                half_width_cm: a.half_width_cm + (b.half_width_cm - a.half_width_cm) * t,
                left_width_cm,
                right_width_cm,
            };
        }
    }
    last
}

fn build_default_replay_cameras(
    pts: &[GameplaySplinePoint],
    spacing_cm: f64,
) -> Vec<ReplayCameraSpec> {
    let total_s = pts[pts.len() - 1].s_cm;
    let step = spacing_cm.max(5_000.0);
    let count = ((total_s / step).ceil() as usize).clamp(1, 64);
    let seg_len = total_s / count as f64;
    let mut out = Vec::with_capacity(count);

    for i in 0..count {
        let start_s = i as f64 * seg_len;
        let end_s = ((i + 1) as f64 * seg_len).min(total_s);
        let mid_s = f64::midpoint(start_s, end_s);
        let start_pt = sample_spline_at_s(pts, start_s);
        let mid_pt = sample_spline_at_s(pts, mid_s);
        let end_pt = sample_spline_at_s(pts, end_s);

        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        let rad = mid_pt.heading_deg.to_radians();
        let cam_loc = [
            mid_pt.position_cm[0] - rad.sin() * (900.0 * side),
            mid_pt.position_cm[1] + rad.cos() * (900.0 * side),
            mid_pt.position_cm[2] + 450.0,
        ];

        out.push(ReplayCameraSpec {
            name: if i == 0 {
                "TvCamera".to_string()
            } else {
                format!("TvCamera_{i}")
            },
            location_cm: cam_loc,
            start_s_cm: start_s,
            end_s_cm: end_s,
            focal_length_mm: 85.0,
            end_focal_length_mm: 50.0,
            start_rotation_deg: look_at_rotator_deg(cam_loc, start_pt.position_cm),
            end_rotation_deg: look_at_rotator_deg(cam_loc, end_pt.position_cm),
        });
    }
    out
}

fn look_at_rotator_deg(from: [f64; 3], to: [f64; 3]) -> [f64; 3] {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    let horiz = dx.hypot(dy).max(1e-6);
    let pitch = dz.atan2(horiz).to_degrees();
    let yaw = dy.atan2(dx).to_degrees();
    [pitch, yaw, 0.0]
}

fn normalize_angle_deg(mut deg: f64) -> f64 {
    while deg > 180.0 {
        deg -= 360.0;
    }
    while deg < -180.0 {
        deg += 360.0;
    }
    deg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::package::verify_package_identity;
    use crate::properties::read_unversioned_properties;
    use std::fs;
    use std::path::{Path, PathBuf};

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
    fn sequence_trigger_orientation_and_camera_fov_invariants() {
        // Heading 90 deg (north/+Y) with +6 deg uphill slope -> Yaw = 0 deg, Roll = -6 deg
        let trig =
            SequenceTriggerSpec::new(SequenceTriggerKind::Start, [100.0, 200.0, 300.0], 90.0, 6.0);
        assert_eq!(trig.box_extent_cm, [220.0, 220.0, 40.0]);
        let rot = trig.rotation_deg();
        assert!((rot[0] - 0.0).abs() < 1e-9);
        assert!((rot[1] - 0.0).abs() < 1e-9);
        assert!((rot[2] + 6.0).abs() < 1e-9);

        // Wrap-around heading: -120 deg -> -210 -> +150 deg
        let trig_wrap =
            SequenceTriggerSpec::new(SequenceTriggerKind::End, [0.0, 0.0, 0.0], -120.0, -4.5);
        let rot_wrap = trig_wrap.rotation_deg();
        assert!((rot_wrap[1] - 150.0).abs() < 1e-9);
        assert!((rot_wrap[2] - 4.5).abs() < 1e-9);

        // 36mm full-frame sensor: 36mm focal length => ~53.13 deg horizontal FOV
        let cam = ReplayCameraSpec {
            name: "TvCamera".to_string(),
            location_cm: [0.0, 0.0, 500.0],
            start_s_cm: 0.0,
            end_s_cm: 10_000.0,
            focal_length_mm: 36.0,
            end_focal_length_mm: 50.0,
            start_rotation_deg: [0.0, 0.0, 0.0],
            end_rotation_deg: [0.0, 10.0, 0.0],
        };
        assert!((cam.field_of_view_deg() - 53.1301).abs() < 0.01);
    }

    #[test]
    fn oracle_gameplay_sublevel_emits_schema_verified_acr07_actors() {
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

        // 400 m synthetic rally stage climbing 20 m with a gentle curve
        let centerline: Vec<[f64; 3]> = (0..=40)
            .map(|i| {
                let s = f64::from(i) * 1_000.0;
                let y = (f64::from(i) * 0.08).sin() * 2_500.0;
                let z = f64::from(i) * 50.0;
                [s, y, z]
            })
            .collect();

        let stage_data =
            GameplayStageData::from_centerline_cm("WrcgDePanzerplatte", &centerline, 3, 15_000.0)
                .unwrap()
                .with_pacenote_table(
                    "/Game/Data/Pacenote/Tables/DT_PacenoteWrcgDePanzerplatteFull",
                );
        assert_eq!(stage_data.race_sectors.len(), 4);
        assert_eq!(stage_data.replay_cameras.len(), 3);

        let gp_builder = GameplaySublevelBuilder::new(stage_data);
        let (emitted, summary) = gp_builder
            .build_package(&donor_umap, &donor_uexp, &usmap)
            .unwrap();

        assert_eq!(summary.spline_point_count, 41);
        assert_eq!(summary.race_sector_count, 4);
        assert_eq!(summary.replay_camera_count, 3);
        // 6 donor actors + SplinesActor + 4 RaceSectors + Start + End + StartTargetPoint + ReplayCameras + PacenoteSetup = 16
        assert_eq!(summary.total_actors, 16);

        // Write to temp dir and verify UE5 package identity
        let tmp = std::env::temp_dir().join("ue_asset_gameplay_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join(&emitted.relative_content_path);
        fs::create_dir_all(dst.parent().unwrap()).unwrap();
        fs::write(&dst, &emitted.umap).unwrap();
        fs::write(dst.with_extension("uexp"), &emitted.uexp).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        // Re-parse written .umap/.uexp and verify unversioned properties round-trip against bin/acr_stage.usmap!
        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        assert_eq!(
            reloaded.header.folder_name,
            "/Game/Levels/WrcgDePanzerplatte/WrcgDePanzerplatte_gameplay_fwd_real"
        );
        assert_eq!(reloaded.level_actors().unwrap().len(), 16);
        assert_reloaded_gameplay_exports(&reloaded, &usmap);

        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn find_export_ref_by_name(reloaded: &UmapBuilder, name: &str) -> i32 {
        reloaded
            .header
            .exports
            .iter()
            .enumerate()
            .find_map(|(i, exp)| {
                (reloaded.header.name_at(exp.object_name.0) == Some(name)).then_some((i + 1) as i32)
            })
            .unwrap_or_else(|| panic!("{name} export missing"))
    }

    fn assert_reloaded_gameplay_exports(reloaded: &UmapBuilder, usmap: &Usmap) {
        let mut verified = [false; 8];
        let start_target_actor_ref =
            find_export_ref_by_name(reloaded, "BC_CompleStartTargetPoint_C_0");
        let replay_cam_actor_ref = find_export_ref_by_name(reloaded, "BC_ReplayCamerasActor_C_0");

        for (i, exp) in reloaded.header.exports.iter().enumerate() {
            let Some(obj_name) = reloaded.header.name_at(exp.object_name.0) else {
                continue;
            };
            let payload = &reloaded.exports_data[i];
            let mut pos = 0usize;
            match obj_name {
                "CenterSpline" => {
                    let props =
                        read_unversioned_properties(payload, &mut pos, usmap, "DMSplineComponent")
                            .unwrap();
                    assert_eq!(
                        props.get("bSplineHasBeenEdited"),
                        Some(&PropertyValue::Bool(true))
                    );
                    assert_center_spline_reparam_table(&props, 41);
                    assert!(props.contains_key("AttachParent"));
                    assert_eq!(&payload[pos..], &[0u8; 8]);
                    verified[0] = true;
                }
                "RaceSector_2" => {
                    let props = read_unversioned_properties(payload, &mut pos, usmap, "RaceSector")
                        .unwrap();
                    assert_eq!(props.get("Index"), Some(&PropertyValue::Int32(2)));
                    assert!(props.contains_key("Trigger"));
                    assert!(props.contains_key("SplineLocationsComponent"));
                    assert_actor_tail(&payload[pos..], "RaceSector_2");
                    verified[1] = true;
                }
                "BoxComponent" => {
                    let props =
                        read_unversioned_properties(payload, &mut pos, usmap, "BoxComponent")
                            .unwrap();
                    assert_eq!(
                        props.get("BoxExtent"),
                        Some(&PropertyValue::Vector3(TRIGGER_BOX_HALF_EXTENT_CM))
                    );
                    assert!(props.contains_key("RelativeRotation"));
                    assert_eq!(&payload[pos..], &[0u8; 8]);
                    verified[2] = true;
                }
                "TvCamera" => {
                    let props =
                        read_unversioned_properties(payload, &mut pos, usmap, "TvCameraComponent")
                            .unwrap();
                    assert!(props.contains_key("StartSplineDist"));
                    assert!(props.contains_key("DefaultFocalLength"));
                    assert!(props.contains_key("TrackingSettings"));
                    assert!(props.contains_key("ZoomSettings"));
                    assert_eq!(&payload[pos..], &[0u8; 8]);
                    verified[3] = true;
                }
                "BC_CompleStartTargetPoint_C_0" => {
                    let props =
                        read_unversioned_properties(payload, &mut pos, usmap, "Actor").unwrap();
                    assert!(props.contains_key("RootComponent"));
                    assert_actor_tail(&payload[pos..], "BC_CompleStartTargetPoint_C_0");
                    verified[4] = true;
                }
                "SceneComp" if exp.outer_index == start_target_actor_ref => {
                    let props =
                        read_unversioned_properties(payload, &mut pos, usmap, "SceneComponent")
                            .unwrap();
                    assert_eq!(
                        props.get("RelativeLocation"),
                        Some(&PropertyValue::Vector3([0.0, 0.0, 0.0]))
                    );
                    assert!(props.contains_key("RelativeRotation"));
                    assert_eq!(&payload[pos..], &[0u8; 8]);
                    verified[5] = true;
                }
                "DefaultSceneRoot" if exp.outer_index == replay_cam_actor_ref => {
                    assert_replay_cam_default_scene_root(exp, payload, usmap);
                    verified[6] = true;
                }
                "PacenoteSetupActor" => {
                    assert_pacenote_setup_export(reloaded, exp, payload, usmap);
                    verified[7] = true;
                }
                _ => {}
            }
        }
        assert!(
            verified.iter().all(|&v| v),
            "Missing verified gameplay exports: {verified:?}"
        );
        assert_dm_spline_metadata_all_six_curves(reloaded, usmap, 41);
    }

    fn assert_dm_spline_metadata_all_six_curves(
        reloaded: &UmapBuilder,
        usmap: &Usmap,
        expected_n: usize,
    ) {
        let meta_idx = reloaded
            .header
            .exports
            .iter()
            .position(|e| reloaded.header.name_at(e.object_name.0) == Some("DMSplineMetadata_0"))
            .expect("DMSplineMetadata_0 export must exist");
        let mut meta_pos = 0usize;
        let meta_props = read_unversioned_properties(
            &reloaded.exports_data[meta_idx],
            &mut meta_pos,
            usmap,
            "DMSplineMetadata",
        )
        .unwrap();
        for curve_name in [
            "LeftWidth",
            "RightWidth",
            "SkidIntensity",
            "ZoneSkidIntensity",
            "ZoneForwLenPct",
            "ZoneBackLenPct",
        ] {
            let Some(PropertyValue::Struct { fields: cf, .. }) = meta_props.get(curve_name) else {
                panic!("DMSplineMetadata missing required curve '{curve_name}'");
            };
            let Some(PropertyValue::Array(cpts)) = cf.get("Points") else {
                panic!("DMSplineMetadata.{curve_name} missing Points array");
            };
            assert_eq!(
                cpts.len(),
                expected_n,
                "DMSplineMetadata.{curve_name}.Points length must equal IdealSpline point count"
            );
        }
    }

    fn assert_replay_cam_default_scene_root(exp: &FullExportEntry, payload: &[u8], usmap: &Usmap) {
        assert_eq!(
            exp.object_flags, 0x0000_0000,
            "BC_ReplayCamerasActor_C::DefaultSceneRoot must use RF_NoFlags"
        );
        let mut pos = 0usize;
        let props =
            read_unversioned_properties(payload, &mut pos, usmap, "SceneComponent").unwrap();
        assert_eq!(
            props.get("UCSSerializationIndex"),
            Some(&PropertyValue::Int32(0))
        );
        assert_eq!(
            props.get("bNetAddressable"),
            Some(&PropertyValue::Bool(true))
        );
        assert_eq!(
            props.get("CreationMethod"),
            Some(&PropertyValue::Byte(
                usmap
                    .enum_value("EComponentCreationMethod", "SimpleConstructionScript")
                    .unwrap_or(1) as u8
            ))
        );
        assert_eq!(&payload[pos..], &[0u8; 8]);
    }

    fn assert_pacenote_setup_export(
        reloaded: &UmapBuilder,
        exp: &FullExportEntry,
        payload: &[u8],
        usmap: &Usmap,
    ) {
        let mut pos = 0usize;
        let props =
            read_unversioned_properties(payload, &mut pos, usmap, "PacenoteSetupActor").unwrap();
        let Some(PropertyValue::Object(dt_imp)) = props.get("PacenoteTable") else {
            panic!("PacenoteSetupActor missing PacenoteTable ObjectProperty");
        };
        assert!(*dt_imp < 0);
        let imp = &reloaded.header.imports[(-*dt_imp - 1) as usize];
        assert_eq!(reloaded.header.name_at(imp.class_name.0), Some("DataTable"));
        assert_eq!(
            reloaded.header.name_at(imp.object_name.0),
            Some("DT_PacenoteWrcgDePanzerplatteFull")
        );
        let dep_start = exp.first_export_dependency as usize;
        let cbs_end = dep_start + exp.create_before_ser_deps as usize;
        assert!(reloaded.header.preload_dependencies[dep_start..cbs_end].contains(dt_imp));
        assert_actor_tail(&payload[pos..], "PacenoteSetupActor");
    }

    fn assert_center_spline_reparam_table(
        props: &BTreeMap<String, PropertyValue>,
        expected_control_points: usize,
    ) {
        let Some(PropertyValue::Struct { fields, .. }) = props.get("SplineCurves") else {
            panic!("CenterSpline missing SplineCurves struct");
        };
        let Some(PropertyValue::Struct {
            fields: rp_curve, ..
        }) = fields.get("ReparamTable")
        else {
            panic!("SplineCurves missing ReparamTable");
        };
        let Some(PropertyValue::Array(rp_pts)) = rp_curve.get("Points") else {
            panic!("ReparamTable missing Points array");
        };
        let expected_len = (expected_control_points - 1) * SPLINE_REPARAM_STEPS_PER_SEGMENT + 1;
        assert_eq!(
            rp_pts.len(),
            expected_len,
            "ReparamTable must have (N-1)*10+1 entries for UE 5.6 GetDistanceAlongSplineAtSplineInputKey"
        );
        let mut prev_dist = -1.0f32;
        for (idx, pt) in rp_pts.iter().enumerate() {
            let PropertyValue::Struct { fields: pf, .. } = pt else {
                panic!("ReparamTable point {idx} not a struct");
            };
            let dist = match pf.get("InVal") {
                Some(PropertyValue::Float(v)) => *v,
                Some(PropertyValue::Zero) => 0.0,
                other => panic!("unexpected InVal at {idx}: {other:?}"),
            };
            let key = match pf.get("OutVal") {
                Some(PropertyValue::Float(v)) => *v,
                Some(PropertyValue::Zero) => 0.0,
                other => panic!("unexpected OutVal at {idx}: {other:?}"),
            };
            assert!(
                dist >= prev_dist,
                "ReparamTable InVal must be non-decreasing at {idx}: {dist} < {prev_dist}"
            );
            prev_dist = dist;
            if idx % SPLINE_REPARAM_STEPS_PER_SEGMENT == 0 {
                let expected_key = (idx / SPLINE_REPARAM_STEPS_PER_SEGMENT) as f32;
                assert!((key - expected_key).abs() < 1e-5);
            }
        }
        assert!(prev_dist > 40_000.0);
    }

    #[test]
    fn reparam_table_matches_ue56_ten_steps_per_segment_and_exact_straight_arc_length() {
        let straight: Vec<[f64; 3]> = (0..=5)
            .map(|i| [f64::from(i) * 1_000.0, 0.0, 0.0])
            .collect();
        let pts = build_spline_points(&straight, DEFAULT_SPLINE_HALF_WIDTH_CM);
        let curves = build_spline_curves_prop(&pts);
        let mut props = BTreeMap::new();
        props.insert("SplineCurves".to_string(), curves);
        let PropertyValue::Struct { fields, .. } = props.get("SplineCurves").unwrap() else {
            unreachable!();
        };
        let PropertyValue::Struct {
            fields: rp_curve, ..
        } = fields.get("ReparamTable").unwrap()
        else {
            unreachable!();
        };
        let PropertyValue::Array(rp_pts) = rp_curve.get("Points").unwrap() else {
            unreachable!();
        };
        assert_eq!(rp_pts.len(), 5 * SPLINE_REPARAM_STEPS_PER_SEGMENT + 1);
        let PropertyValue::Struct { fields: last, .. } = rp_pts.last().unwrap() else {
            unreachable!();
        };
        let Some(PropertyValue::Float(total_dist)) = last.get("InVal") else {
            panic!("expected Float InVal on final ReparamTable point");
        };
        assert!(
            (*total_dist - 5_000.0).abs() < 1e-2,
            "straight 5-segment 1000cm spline must integrate to 5000.0 cm, got {total_dist}"
        );
    }

    #[test]
    fn offset_border_spline_prevents_hairpin_bowtie_self_intersection() {
        // Tight 4 m radius 180-deg left hairpin with 5.5 m half-width (550 cm > 400 cm radius).
        let mut pts_cm = Vec::new();
        for i in 0..=4 {
            pts_cm.push([f64::from(i) * 500.0, 0.0, 0.0]);
        }
        let cx = 2_000.0;
        let cy = 400.0;
        let r = 400.0;
        for step in 1..=12 {
            let a = -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * (f64::from(step) / 12.0);
            pts_cm.push([cx + r * a.cos(), cy + r * a.sin(), 0.0]);
        }
        for i in 1..=4 {
            pts_cm.push([2_000.0 - f64::from(i) * 500.0, 800.0, 0.0]);
        }
        let center = build_spline_points(&pts_cm, 550.0);
        for sign in [-1.0, 1.0] {
            let border = offset_spline_lateral(&center, sign);
            assert!(border.len() >= 6);
            assert_eq!(
                count_self_intersections_2d(&border, false),
                0,
                "border spline (sign={sign}) must have zero 2D self-intersections"
            );
            for w in border.windows(2) {
                let rad = w[1].heading_deg.to_radians();
                let dx = w[1].position_cm[0] - w[0].position_cm[0];
                let dy = w[1].position_cm[1] - w[0].position_cm[1];
                let forward = dx * rad.cos() + dy * rad.sin();
                assert!(
                    forward > 0.0,
                    "border spline (sign={sign}) folded backward into a bowtie: forward={forward}"
                );
            }
        }
        let contour = build_closed_contour_spline(&center, CONTOUR_SPLINE_OFFSET_CM);
        assert_eq!(
            count_self_intersections_2d(&contour, true),
            0,
            "ContourSpline must have zero 2D self-intersections on tight hairpin"
        );
        for pt in &contour {
            let min_d = center
                .iter()
                .map(|c| {
                    (pt.position_cm[0] - c.position_cm[0])
                        .hypot(pt.position_cm[1] - c.position_cm[1])
                })
                .fold(f64::INFINITY, f64::min);
            assert!(
                min_d >= 1_200.0,
                "ContourSpline must stay >= 12 m from CenterSpline, got {min_d:.1} cm"
            );
        }
    }

    #[test]
    fn untangle_preserves_figure8_stage_and_only_removes_local_bowties() {
        // Synthetic 2 km figure-8 stage (like SSS_DE_PANZERPLATTE) whose return leg crosses
        // over the outbound straight ~60 points later: border & contour splines MUST retain
        // >= 85% of their vertices (never amputating the loop!).
        let mut pts_cm = Vec::new();
        let n = 80usize;
        for i in 0..=n {
            let t = std::f64::consts::TAU * (i as f64 / n as f64);
            let x = 25_000.0 * t.sin();
            let y = 12_500.0 * (2.0 * t).sin();
            pts_cm.push([x, y, 0.0]);
        }
        let center = build_spline_points(&pts_cm, 300.0);
        for sign in [-1.0, 1.0] {
            let border = offset_spline_lateral(&center, sign);
            assert!(
                border.len() * 100 >= center.len() * 85,
                "figure-8 border (sign={sign}) was over-trimmed: {} vs {}",
                border.len(),
                center.len()
            );
        }
        let contour = build_closed_contour_spline(&center, CONTOUR_SPLINE_OFFSET_CM);
        assert!(
            contour.len() * 100 >= center.len() * 170,
            "figure-8 ContourSpline was over-trimmed: {} vs {}",
            contour.len(),
            center.len() * 2
        );
    }

    #[test]
    fn race_sector_box_spans_wide_across_road_and_thin_along_road() {
        // Road running due East (+X, heading = 0 deg) -> RaceSector Yaw = -90 deg.
        let pts = vec![[0.0, 0.0, 0.0], [5_000.0, 0.0, 0.0], [10_000.0, 0.0, 0.0]];
        let stage = GameplayStageData::from_centerline_cm("GateTest", &pts, 3, 5_000.0).unwrap();
        let sec = &stage.race_sectors[1];
        let yaw_rad = sec.yaw_deg.to_radians();
        // Local +X unit vector after Yaw = heading - 90 deg must point across the road (|dot(road_dir)| ~ 0).
        let local_x = [yaw_rad.cos(), yaw_rad.sin()];
        let road_dir = [1.0f64, 0.0];
        assert!(
            (local_x[0] * road_dir[0] + local_x[1] * road_dir[1]).abs() < 1e-6,
            "local +X must be perpendicular to road direction"
        );
        // Across-road full width (2 * box_extent_cm[0]) must be >= 20 m (`2,000 cm`),
        // and along-road half-thickness (`box_extent_cm[1]`) must be thin (`<= 300 cm`).
        assert!(sec.box_extent_cm[0] * 2.0 >= 2_000.0);
        assert!(sec.box_extent_cm[1] <= 300.0);
    }

    fn assert_actor_tail(actual: &[u8], label: &str) {
        let mut expected = Vec::new();
        write_cooked_actor_tail(&mut expected, label);
        assert_eq!(actual, expected.as_slice(), "{label} cooked tail mismatch");
    }

    #[test]
    fn asymmetric_widths_emit_metadata_borders_and_respawn_plane_tag() {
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

        let centerline: Vec<[f64; 3]> = (0..=8)
            .map(|i| [f64::from(i) * 1_000.0, 0.0, 0.0])
            .collect();
        let mut stage_data =
            GameplayStageData::from_centerline_cm("AsymTest", &centerline, 2, 10_000.0).unwrap();
        for pt in &mut stage_data.center_spline {
            pt.set_asymmetric_widths_cm(750.0, 280.0);
        }
        for pt in &mut stage_data.ideal_spline {
            pt.set_asymmetric_widths_cm(750.0, 280.0);
        }

        let (emitted, _) = GameplaySublevelBuilder::new(stage_data)
            .build_package(&donor_umap, &donor_uexp, &usmap)
            .unwrap();
        let tmp = std::env::temp_dir().join("ue_asset_gameplay_asym_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join(&emitted.relative_content_path);
        fs::create_dir_all(dst.parent().unwrap()).unwrap();
        fs::write(&dst, &emitted.umap).unwrap();
        fs::write(dst.with_extension("uexp"), &emitted.uexp).unwrap();
        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        assert_asymmetric_spline_exports(&reloaded, &usmap);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_asymmetric_spline_exports(reloaded: &UmapBuilder, usmap: &Usmap) {
        let read_spline_y = |name: &str| -> f64 {
            let idx = find_export_ref_by_name(reloaded, name) as usize - 1;
            let mut pos = 0usize;
            let props = read_unversioned_properties(
                &reloaded.exports_data[idx],
                &mut pos,
                usmap,
                "DMSplineComponent",
            )
            .unwrap();
            let Some(PropertyValue::Struct { fields, .. }) = props.get("SplineCurves") else {
                panic!("{name} missing SplineCurves");
            };
            let Some(PropertyValue::Struct { fields: pos_c, .. }) = fields.get("Position") else {
                panic!("{name} missing Position");
            };
            let Some(PropertyValue::Array(pts)) = pos_c.get("Points") else {
                panic!("{name} missing Points");
            };
            let PropertyValue::Struct { fields: p0, .. } = &pts[0] else {
                panic!("{name} point 0 not struct");
            };
            let Some(PropertyValue::Vector3(v)) = p0.get("OutVal") else {
                panic!("{name} missing OutVal");
            };
            v[1]
        };
        assert!((read_spline_y("LeftBorderSpline") - (-750.0)).abs() < 1e-3);
        assert!((read_spline_y("RightBorderSpline") - 280.0).abs() < 1e-3);

        let meta_idx = find_export_ref_by_name(reloaded, "DMSplineMetadata_0") as usize - 1;
        let mut mpos = 0usize;
        let mprops = read_unversioned_properties(
            &reloaded.exports_data[meta_idx],
            &mut mpos,
            usmap,
            "DMSplineMetadata",
        )
        .unwrap();
        let curve_first_val = |curve: &str| -> f32 {
            let PropertyValue::Struct { fields, .. } = mprops.get(curve).unwrap() else {
                panic!("missing {curve}");
            };
            let PropertyValue::Array(pts) = fields.get("Points").unwrap() else {
                panic!("missing Points");
            };
            let PropertyValue::Struct { fields: p0, .. } = &pts[0] else {
                panic!("missing p0");
            };
            match p0.get("OutVal") {
                Some(PropertyValue::Float(v)) => *v,
                other => panic!("unexpected {curve} OutVal: {other:?}"),
            }
        };
        assert!((curve_first_val("LeftWidth") - 750.0).abs() < 1e-3);
        assert!((curve_first_val("RightWidth") - 280.0).abs() < 1e-3);

        let contour_idx = find_export_ref_by_name(reloaded, "ContourSpline") as usize - 1;
        let mut cpos = 0usize;
        let cprops = read_unversioned_properties(
            &reloaded.exports_data[contour_idx],
            &mut cpos,
            usmap,
            "DMSplineComponent",
        )
        .unwrap();
        let Some(PropertyValue::Array(tags)) = cprops.get("ComponentTags") else {
            panic!("ContourSpline missing ComponentTags");
        };
        assert_eq!(tags.len(), 1);
        let PropertyValue::Name { index, number: 0 } = tags[0] else {
            panic!("ContourSpline tag is not FName: {:?}", tags[0]);
        };
        assert_eq!(reloaded.header.name_at(index), Some("RespawnPlane"));
    }

    #[test]
    fn border_spline_preserves_full_width_without_radius_shrink_on_curves() {
        // Quarter-circle arc of radius 600 cm with asymmetric inner width 500 cm.
        // Old 0.75 * R logic would clip inner width down to 450 cm; we must keep full 500 cm!
        let r = 600.0f64;
        let inner_w = 500.0f64;
        let outer_w = 780.0f64;
        let pts_cm: Vec<[f64; 3]> = (0..=10)
            .map(|i| {
                let a = std::f64::consts::FRAC_PI_2 * (f64::from(i) / 10.0);
                [r * a.cos(), r * a.sin(), 0.0]
            })
            .collect();
        // UE5 left-handed Z-up (+X fwd, +Y right): [r*cos(a), r*sin(a)] curves toward its
        // +normal (sign = +1.0, right) around the origin, so right is INNER and left (-1.0) is OUTER.
        let mut center = build_spline_points(&pts_cm, 500.0);
        for pt in &mut center {
            pt.set_asymmetric_widths_cm(outer_w, inner_w);
        }
        let inner_border = offset_spline_lateral(&center, 1.0);
        let mid_idx = inner_border.len() / 2;
        let d_from_origin =
            inner_border[mid_idx].position_cm[0].hypot(inner_border[mid_idx].position_cm[1]);
        assert!(
            ((r - inner_w) - d_from_origin).abs() < 2.0,
            "inner border shrunk inside road width: expected radius {:.1}, got {:.1}",
            r - inner_w,
            d_from_origin
        );
        let outer_border = offset_spline_lateral(&center, -1.0);
        let mid_out = outer_border.len() / 2;
        let d_out =
            outer_border[mid_out].position_cm[0].hypot(outer_border[mid_out].position_cm[1]);
        assert!(
            ((r + outer_w) - d_out).abs() < 2.0,
            "outer border width mismatch: expected radius {:.1}, got {:.1}",
            r + outer_w,
            d_out
        );
    }
}
