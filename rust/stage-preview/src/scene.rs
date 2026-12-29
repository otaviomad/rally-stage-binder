//! Cooked UE 5.6 legacy stage scene loader:
//! - Parses `.umap` (`UmapBuilder::open_donor`) + `StaticMeshComponent` / `HISM` transforms
//!   using `.usmap` unversioned properties (falling back to scanning `Meshes/**/*.uasset` when
//!   a `.umap` or `.usmap` is absent).
//! - Loads multi-section `StaticMeshAsset` LOD 0 geometry with tangent basis and exact
//!   `StaticMaterials[section.material_index]` slot resolution (overridden by `OverrideMaterials`).
//! - Synthesizes lightweight UE 5.6-wound proxy trees/shrubs/grass for external stock ACR HISM
//!   foliage (unless `--no-proxies` is passed).
//! - Resolves `MaterialInstanceConstant` -> diffuse + normal `Texture2DAsset` textures in parallel.
//! - Parses optional `DA_*BakedData.uexp` (`acr_builder::BakedDataUexp::parse`) for toggleable
//!   physics collision wireframes + route centerline overlay and synced camera presets.

use crate::camera::{Aabb, CameraPresets, SceneFocusHints};
use crate::materials::{
    MaterialData, SurfaceProfile, format_fname, resolve_import_asset_path,
    resolve_materials_parallel, ue_package_to_uasset_path,
};
use crate::proxies::{FoliageProxyKind, build_decal_quad, build_spectator_proxy};
use crate::supernova::DECAL_ACTOR_KEY_PREFIX;
use acr_builder::bakeddata::{BakedDataUexp, MeshColliderData, SimpleColliderAggregatedData};
use acr_builder::hism::HismExtras;
use anyhow::{Context, Result, bail};
use glam::{DVec3, Mat4, Quat, Vec3, Vec4};
use rayon::prelude::*;
use stage_core::coords::UeRotator;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use ue_asset::Usmap;
use ue_asset::package::UAssetHeader;
use ue_asset::properties::{PropertyValue, read_unversioned_properties};
use ue_asset::static_mesh::{StaticMeshAsset, f16_to_f32, unpack_normal};
use ue_asset::umap::UmapBuilder;
use walkdir::WalkDir;

/// Maximum physics wireframe line segments emitted so huge collision meshes stay responsive.
const MAX_PHYSICS_LINE_SEGMENTS: usize = 600_000;

/// Packed mesh vertex:
/// `[px, py, pz, nx, ny, nz, tx, ty, tz, tw, u, v, vc_r, vc_g, vc_b, vc_a]` (64 bytes).
pub type MeshVertex = [f32; 16];
/// Packed wireframe vertex: `[px, py, pz, r, g, b]` (24 bytes).
pub type WireVertex = [f32; 6];
/// Packed instance model matrix (16 `f32`, column-major, 64 bytes).
pub type InstanceMatrix = [f32; 16];

/// GPU-ready geometry for one `StaticMesh` or synthesized foliage/crowd/decal proxy.
#[derive(Debug, Clone)]
pub struct SceneMesh {
    pub name: String,
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub sections: Vec<SceneSection>,
    pub local_bounds: Aabb,
    /// True when `FColorVertexBuffer` `A` carries a smooth verge feather (`0` at edge, `1` on surface).
    pub has_verge_feather: bool,
}

#[derive(Debug, Clone)]
pub struct SceneSection {
    pub first_index: u32,
    pub index_count: u32,
    pub default_material_key: String,
}

/// An instanced draw group binding `(mesh_idx, section_idx, material_idx, cast_shadow)` to 1..N transforms.
#[derive(Debug, Clone)]
pub struct DrawGroup {
    pub mesh_idx: usize,
    pub section_idx: usize,
    pub material_idx: usize,
    pub cast_shadow: bool,
    pub instances: Vec<InstanceMatrix>,
}

/// UE 5.6 `ExponentialHeightFogComponent` parameters parsed from the stage `.umap`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightFogInfo {
    /// World Z altitude of the fog base plane in UE cm (`RelativeLocation.Z`).
    pub z_cm: f32,
    /// UE5 `FogDensity` (ACR 0.7 Wales default `0.00216`).
    pub fog_density: f32,
    /// UE5 `FogHeightFalloff` per meter (ACR 0.7 Wales default `0.0074`).
    pub fog_height_falloff: f32,
    /// UE5 `StartDistance` in cm.
    pub start_distance_cm: f32,
    /// UE5 `FogMaxOpacity` (`0..1`).
    pub max_opacity: f32,
    /// True when parsed directly from an `.umap` `ExponentialHeightFogComponent`.
    pub from_umap: bool,
}

impl HeightFogInfo {
    /// Healthy ACR 0.7 baseline matching official Wales/Munster (`-68 m` below stage floor).
    pub const fn default_for_stage_floor(floor_z_cm: f32) -> Self {
        Self {
            z_cm: floor_z_cm - 6_800.0,
            fog_density: 0.002_16,
            fog_height_falloff: 0.007_4,
            start_distance_cm: 0.0,
            max_opacity: 0.90,
            from_umap: false,
        }
    }

    /// Relative density multiplier `exp(-falloff * (sample_z_m - fog_z_m))` at world Z (`cm`).
    /// When `HeightFog.Z` sits `+295 m` above `Z = 0` (`falloff = 0.0074`), returns `~8.87×`!
    pub fn density_multiplier_at_z_cm(self, sample_z_cm: f32) -> f32 {
        let height_above_fog_m = (sample_z_cm - self.z_cm) * 0.01;
        let exp_arg = (self.fog_height_falloff.max(0.0001) * height_above_fog_m).clamp(-5.0, 20.0);
        (-exp_arg).exp()
    }
}

/// Quantitative stage parity counters logged for side-by-side comparison tracking.
#[derive(Debug, Clone, Default)]
pub struct SceneTelemetry {
    pub terrain_tiles: usize,
    pub road_meshes: usize,
    pub prop_meshes: usize,
    pub prop_instances: usize,
    pub decal_actors: usize,
    pub crowd_proxies: usize,
    pub hism_instances: usize,
    pub hism_proxy_instances: usize,
    pub unique_materials: usize,
    pub textured_materials: usize,
    pub normal_mapped_materials: usize,
    pub masked_materials: usize,
    pub deferred_decal_errors: usize,
    pub total_tris: usize,
    pub height_fog_z_m: Option<f32>,
    pub height_fog_delta_m: Option<f32>,
}

/// Complete CPU-side loaded stage ready for GPU upload.
#[derive(Debug, Clone)]
pub struct StageScene {
    pub label: String,
    pub meshes: Vec<SceneMesh>,
    pub materials: Vec<MaterialData>,
    pub draw_groups: Vec<DrawGroup>,
    pub physics_lines: Vec<WireVertex>,
    pub route_cm: Vec<Vec3>,
    pub route_bounds: Aabb,
    pub road_bounds: Aabb,
    pub scene_bounds: Aabb,
    pub height_fog: HeightFogInfo,
    pub focus_hints: SceneFocusHints,
    pub telemetry: SceneTelemetry,
}

impl StageScene {
    pub fn presets(&self) -> CameraPresets {
        CameraPresets::compute_with_hints(
            &self.route_cm,
            self.road_bounds,
            self.scene_bounds,
            &self.focus_hints,
        )
    }

    /// Representative UE 5.6 world anchor (cm) used to align two builds of the same stage
    /// when their export `shift_m` origins differ.
    pub fn anchor_point(&self) -> Vec3 {
        if self.route_bounds.is_valid() {
            self.route_bounds.center()
        } else if self.road_bounds.is_valid() {
            self.road_bounds.center()
        } else {
            self.scene_bounds.center()
        }
    }
}

/// Shared synced camera presets plus optional right-viewport origin offset (UE cm).
#[derive(Debug, Clone, Copy)]
pub struct SyncedCameraSetup {
    pub presets: CameraPresets,
    pub right_camera_offset_cm: Vec3,
}

/// Compute shared synced camera presets and optional split-screen origin alignment for `(left, right)`.
pub fn compute_shared_presets(
    left: &StageScene,
    right: Option<&StageScene>,
    align_origins: bool,
) -> SyncedCameraSetup {
    let right_camera_offset_cm = if let Some(r) = right
        && align_origins
    {
        let delta = if left.road_bounds.is_valid() && r.road_bounds.is_valid() {
            r.road_bounds.center() - left.road_bounds.center()
        } else {
            r.anchor_point() - left.anchor_point()
        };
        if delta.length() > 500.0 {
            delta
        } else {
            Vec3::ZERO
        }
    } else {
        Vec3::ZERO
    };

    let shifted_route: Vec<Vec3>;
    let route: &[Vec3] = if !left.route_cm.is_empty() {
        left.route_cm.as_slice()
    } else if let Some(r) = right
        && !r.route_cm.is_empty()
    {
        shifted_route = r
            .route_cm
            .iter()
            .map(|&p| p - right_camera_offset_cm)
            .collect();
        shifted_route.as_slice()
    } else {
        &[]
    };

    let mut road_bounds = left.road_bounds;
    let mut scene_bounds = left.scene_bounds;
    let mut hints = left.focus_hints.clone();
    if let Some(r) = right {
        if !road_bounds.is_valid() && r.road_bounds.is_valid() {
            road_bounds = Aabb {
                min: r.road_bounds.min - right_camera_offset_cm,
                max: r.road_bounds.max - right_camera_offset_cm,
            };
        }
        if r.scene_bounds.is_valid() {
            scene_bounds.merge(Aabb {
                min: r.scene_bounds.min - right_camera_offset_cm,
                max: r.scene_bounds.max - right_camera_offset_cm,
            });
        }
        if hints.road_junctions_cm.is_empty() {
            hints.road_junctions_cm = r
                .focus_hints
                .road_junctions_cm
                .iter()
                .map(|&p| p - right_camera_offset_cm)
                .collect();
        }
        if hints.roadside_props_cm.is_empty() {
            hints.roadside_props_cm = r
                .focus_hints
                .roadside_props_cm
                .iter()
                .map(|&p| p - right_camera_offset_cm)
                .collect();
        }
        if hints.mud_patch_cm.is_none()
            && let Some(mp) = r.focus_hints.mud_patch_cm
        {
            hints.mud_patch_cm = Some(mp - right_camera_offset_cm);
        }
    }

    SyncedCameraSetup {
        presets: CameraPresets::compute_with_hints(route, road_bounds, scene_bounds, &hints),
        right_camera_offset_cm,
    }
}

fn format_fog_telemetry(t: &SceneTelemetry) -> String {
    match (t.height_fog_z_m, t.height_fog_delta_m) {
        (Some(z), Some(d)) => format!(" height_fog_z={z:.1}m (delta={d:+.1}m)"),
        _ => String::new(),
    }
}

/// Print structured parity telemetry comparing the loaded stage(s) to `stderr`.
pub fn print_parity_telemetry(
    left: &StageScene,
    right: Option<&StageScene>,
    origin_delta_cm: Vec3,
) {
    let lt = &left.telemetry;
    let lfog = format_fog_telemetry(lt);
    eprintln!(
        "[stage-preview] telemetry LEFT '{}': terrain_tiles={} road_meshes={} prop_meshes={} prop_instances={} decals={} crowds={} hism_instances={} (proxies={}) unique_materials={} textured={} normal_mapped={} masked={} decal_errors={} total_tris={}{lfog}",
        left.label,
        lt.terrain_tiles,
        lt.road_meshes,
        lt.prop_meshes,
        lt.prop_instances,
        lt.decal_actors,
        lt.crowd_proxies,
        lt.hism_instances,
        lt.hism_proxy_instances,
        lt.unique_materials,
        lt.textured_materials,
        lt.normal_mapped_materials,
        lt.masked_materials,
        lt.deferred_decal_errors,
        lt.total_tris,
    );
    if let Some(r) = right {
        let rt = &r.telemetry;
        let rfog = format_fog_telemetry(rt);
        eprintln!(
            "[stage-preview] telemetry RIGHT '{}': terrain_tiles={} road_meshes={} prop_meshes={} prop_instances={} decals={} crowds={} hism_instances={} (proxies={}) unique_materials={} textured={} normal_mapped={} masked={} decal_errors={} total_tris={}{rfog}",
            r.label,
            rt.terrain_tiles,
            rt.road_meshes,
            rt.prop_meshes,
            rt.prop_instances,
            rt.decal_actors,
            rt.crowd_proxies,
            rt.hism_instances,
            rt.hism_proxy_instances,
            rt.unique_materials,
            rt.textured_materials,
            rt.normal_mapped_materials,
            rt.masked_materials,
            rt.deferred_decal_errors,
            rt.total_tris,
        );
        eprintln!(
            "[stage-preview] telemetry origin_delta_m (right - left): ({:.1}, {:.1}, {:.1})",
            origin_delta_cm.x * 0.01,
            origin_delta_cm.y * 0.01,
            origin_delta_cm.z * 0.01,
        );
    }
}

/// Options controlling stage loading.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub max_tex_dim: u32,
    pub usmap_path: Option<PathBuf>,
    pub enable_proxies: bool,
}

/// Load a cooked UE 5.6 legacy stage directory (e.g. `work/acr/mods/selected_stages/legacy`).
pub fn load_stage_scene(stage_dir: &Path, opts: &LoadOptions) -> Result<StageScene> {
    if !stage_dir.is_dir() {
        bail!("Stage directory does not exist: {}", stage_dir.display());
    }
    let content_root = resolve_content_root(stage_dir);
    let label = infer_stage_label(stage_dir, &content_root);
    let usmap = discover_and_load_usmap(stage_dir, opts.usmap_path.as_deref());

    let mut extracted = collect_umap_placements(&content_root, usmap.as_ref(), opts.enable_proxies);
    if extracted.placements.is_empty() {
        extracted.placements = collect_fallback_mesh_placements(&content_root);
    }
    if extracted.placements.is_empty() {
        bail!(
            "No loadable StaticMesh assets found under {}",
            content_root.display()
        );
    }

    let (meshes, mesh_index_by_source) = load_unique_meshes(&extracted.placements, usmap.as_ref());
    if meshes.is_empty() {
        bail!(
            "Failed to parse any StaticMesh assets under {}",
            content_root.display()
        );
    }

    let assembled = assemble_draw_groups(&extracted.placements, &meshes, &mesh_index_by_source);
    let materials =
        resolve_materials_parallel(&content_root, &assembled.material_keys, opts.max_tex_dim);

    let (mut physics_lines, baked_route_cm, baked_road_bounds) =
        load_baked_data_overlay(&content_root, assembled.scene_bounds);
    // Prefer authoritative SplinesActor::CenterSpline from .umap (handles 4-slot BakedData
    // omitting empty-grid Slots 4/5 cleanly!), falling back to BakedData route spline.
    let route_cm = if extracted.center_spline_cm.len() >= 2 {
        if baked_route_cm.len() < 2 {
            append_route_centerline_overlay(&extracted.center_spline_cm, &mut physics_lines);
        }
        extracted.center_spline_cm
    } else {
        baked_route_cm
    };
    let road_bounds = if assembled.road_bounds.is_valid() {
        assembled.road_bounds
    } else {
        baked_road_bounds
    };
    let mut route_bounds = Aabb::EMPTY;
    for &pt in &route_cm {
        route_bounds.include_point(pt);
    }

    let (height_fog, height_fog_z_m, height_fog_delta_m) = resolve_stage_height_fog(
        &label,
        extracted.height_fog,
        route_bounds,
        road_bounds,
        assembled.scene_bounds,
    );
    let mud_patch_cm =
        find_mud_patch_near_route(&route_cm, &meshes, &assembled.draw_groups, &materials);
    let focus_hints = SceneFocusHints {
        road_junctions_cm: assembled.road_junctions_cm,
        roadside_props_cm: assembled.roadside_props_cm,
        mud_patch_cm,
    };

    let telemetry = SceneTelemetry {
        terrain_tiles: assembled.terrain_tiles,
        road_meshes: assembled.road_meshes,
        prop_meshes: assembled.prop_meshes,
        prop_instances: assembled.prop_instances,
        decal_actors: assembled.decal_actors,
        crowd_proxies: assembled.crowd_proxies,
        hism_instances: assembled.hism_instances,
        hism_proxy_instances: assembled.hism_proxy_instances,
        unique_materials: materials.len(),
        textured_materials: materials.iter().filter(|m| !m.is_fallback).count(),
        normal_mapped_materials: materials.iter().filter(|m| m.has_normal_map()).count(),
        masked_materials: materials.iter().filter(|m| m.blend.is_masked()).count(),
        deferred_decal_errors: materials
            .iter()
            .filter(|m| m.surface_profile == SurfaceProfile::DeferredDecalError)
            .count(),
        total_tris: assembled.total_triangles,
        height_fog_z_m,
        height_fog_delta_m,
    };

    Ok(StageScene {
        label,
        meshes,
        materials,
        draw_groups: assembled.draw_groups,
        physics_lines,
        route_cm,
        route_bounds,
        road_bounds,
        scene_bounds: assembled.scene_bounds,
        height_fog,
        focus_hints,
        telemetry,
    })
}

fn resolve_stage_height_fog(
    label: &str,
    extracted_fog: Option<HeightFogInfo>,
    route_bounds: Aabb,
    road_bounds: Aabb,
    scene_bounds: Aabb,
) -> (HeightFogInfo, Option<f32>, Option<f32>) {
    let stage_floor_cm = if route_bounds.is_valid() {
        route_bounds.min.z
    } else if road_bounds.is_valid() {
        road_bounds.min.z
    } else if scene_bounds.is_valid() {
        scene_bounds.min.z
    } else {
        0.0
    };
    let height_fog =
        extracted_fog.unwrap_or_else(|| HeightFogInfo::default_for_stage_floor(stage_floor_cm));
    if !height_fog.from_umap {
        return (height_fog, None, None);
    }
    let delta_m = (height_fog.z_cm - stage_floor_cm) * 0.01;
    if delta_m > 10.0 {
        let amp = height_fog.density_multiplier_at_z_cm(stage_floor_cm);
        eprintln!(
            "[stage-preview] WARN '{label}': ExponentialHeightFog.Z={:.1}m sits {:+.1}m ABOVE stage floor ({:.1}m) -> {:.1}x fog soup!",
            height_fog.z_cm * 0.01,
            delta_m,
            stage_floor_cm * 0.01,
            amp
        );
    }
    (height_fog, Some(height_fog.z_cm * 0.01), Some(delta_m))
}

fn resolve_content_root(stage_dir: &Path) -> PathBuf {
    let acr_content = stage_dir.join("acr").join("Content");
    if acr_content.is_dir() {
        return acr_content;
    }
    let content = stage_dir.join("Content");
    if content.is_dir() {
        return content;
    }
    stage_dir.to_path_buf()
}

fn infer_stage_label(stage_dir: &Path, content_root: &Path) -> String {
    let env_dir = content_root.join("Environments");
    if let Ok(entries) = fs::read_dir(&env_dir) {
        let mut names: Vec<String> = entries
            .flatten()
            .filter(|e| e.path().is_dir())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| !n.eq_ignore_ascii_case("WrcgShared"))
            .collect();
        names.sort();
        if let Some(first) = names.into_iter().next() {
            return first;
        }
    }
    stage_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Stage")
        .to_string()
}

fn discover_and_load_usmap(stage_dir: &Path, explicit: Option<&Path>) -> Option<Usmap> {
    if let Some(p) = explicit {
        match Usmap::open(p) {
            Ok(u) => return Some(u),
            Err(e) => eprintln!(
                "[stage-preview] warn: failed to load --usmap {}: {e}",
                p.display()
            ),
        }
    }

    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("bin").join("acr_stage.usmap"));
        candidates.push(
            cwd.join("_internal")
                .join("wr_assets")
                .join("native_compat")
                .join("current.usmap"),
        );
    }
    for ancestor in stage_dir.ancestors().take(8) {
        candidates.push(ancestor.join("bin").join("acr_stage.usmap"));
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().take(6) {
            candidates.push(ancestor.join("bin").join("acr_stage.usmap"));
        }
    }

    for cand in candidates {
        if cand.is_file()
            && let Ok(usmap) = Usmap::open(&cand)
        {
            return Some(usmap);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// .umap Actor & Transform Extraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum MeshSource {
    LocalAsset(PathBuf),
    FoliageProxy(FoliageProxyKind),
    DecalQuad,
    SpectatorProxy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlacementKind {
    StaticActor,
    HismLocal,
    HismProxy,
    DecalActor,
    CrowdProxy,
}

#[derive(Debug, Clone)]
struct MeshPlacement {
    source: MeshSource,
    mesh_ue_path: String,
    override_materials: Vec<Option<String>>,
    transforms: Vec<Mat4>,
    kind: PlacementKind,
    cast_shadow: bool,
}

struct UmapExtraction {
    placements: Vec<MeshPlacement>,
    center_spline_cm: Vec<Vec3>,
    height_fog: Option<HeightFogInfo>,
}

fn collect_umap_placements(
    content_root: &Path,
    usmap: Option<&Usmap>,
    enable_proxies: bool,
) -> UmapExtraction {
    let levels_dir = content_root.join("Levels");
    if !levels_dir.is_dir() {
        return UmapExtraction {
            placements: Vec::new(),
            center_spline_cm: Vec::new(),
            height_fog: None,
        };
    }

    let umap_paths: Vec<PathBuf> = WalkDir::new(&levels_dir)
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file())
        .map(walkdir::DirEntry::into_path)
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("umap"))
        })
        .collect();

    let mut placements = Vec::new();
    let mut center_spline_cm = Vec::new();
    let mut height_fog = None;
    for umap_path in umap_paths {
        match extract_placements_from_umap(content_root, &umap_path, usmap, enable_proxies) {
            Ok(mut ext) => {
                placements.append(&mut ext.placements);
                if ext.center_spline_cm.len() > center_spline_cm.len() {
                    center_spline_cm = ext.center_spline_cm;
                }
                if height_fog.is_none() && ext.height_fog.is_some() {
                    height_fog = ext.height_fog;
                }
            }
            Err(e) => {
                eprintln!("[stage-preview] warn: skipped {}: {e}", umap_path.display());
            }
        }
    }
    UmapExtraction {
        placements,
        center_spline_cm,
        height_fog,
    }
}

struct ParsedUmapComponent {
    export_ref: i32,
    source: MeshSource,
    mesh_ue_path: String,
    override_materials: Vec<Option<String>>,
    kind: PlacementKind,
    cast_shadow: bool,
    hism_matrices: Vec<Mat4>,
    local_post_xf: Mat4,
}

struct UmapScanContext<'a> {
    content_root: &'a Path,
    umap: &'a UmapBuilder,
    usmap: &'a Usmap,
    active_actors: Option<HashSet<i32>>,
    enable_proxies: bool,
}

fn extract_placements_from_umap(
    content_root: &Path,
    umap_path: &Path,
    usmap: Option<&Usmap>,
    enable_proxies: bool,
) -> Result<UmapExtraction> {
    let umap = UmapBuilder::open_donor(umap_path)
        .with_context(|| format!("Failed to parse {}", umap_path.display()))?;
    let Some(usmap) = usmap else {
        return Ok(UmapExtraction {
            placements: Vec::new(),
            center_spline_cm: Vec::new(),
            height_fog: None,
        });
    };

    let active_actors: Option<HashSet<i32>> = umap
        .level_actors()
        .ok()
        .map(|v| v.into_iter().filter(|&a| a > 0).collect());
    let scan_ctx = UmapScanContext {
        content_root,
        umap: &umap,
        usmap,
        active_actors,
        enable_proxies,
    };

    let mut comp_local: HashMap<i32, (Mat4, i32)> = HashMap::new();
    let mut raw_components = Vec::new();
    let mut raw_center_splines: Vec<(i32, Vec<Vec3>)> = Vec::new();
    let mut raw_height_fogs: Vec<(i32, HeightFogInfo)> = Vec::new();

    for idx in 0..umap.header.exports.len() {
        if let Some(parsed) = parse_umap_component_export(
            &scan_ctx,
            idx,
            &mut comp_local,
            &mut raw_center_splines,
            &mut raw_height_fogs,
        ) {
            raw_components.push(parsed);
        }
    }

    let mut placements = Vec::with_capacity(raw_components.len());
    for comp in raw_components {
        let comp_world = resolve_world_transform(comp.export_ref, &comp_local);
        let transforms = match comp.kind {
            PlacementKind::StaticActor | PlacementKind::DecalActor => {
                vec![comp_world * comp.local_post_xf]
            }
            PlacementKind::HismLocal | PlacementKind::HismProxy | PlacementKind::CrowdProxy => {
                if comp.hism_matrices.is_empty() {
                    continue;
                }
                comp.hism_matrices
                    .into_iter()
                    .map(|inst_m| comp_world * inst_m)
                    .collect()
            }
        };
        placements.push(MeshPlacement {
            source: comp.source,
            mesh_ue_path: comp.mesh_ue_path,
            override_materials: comp.override_materials,
            transforms,
            kind: comp.kind,
            cast_shadow: comp.cast_shadow,
        });
    }

    if enable_proxies && let Some(crowd) = extract_crowd_spawner_placement(&scan_ctx, &comp_local) {
        placements.push(crowd);
    }

    let mut center_spline_cm = Vec::new();
    for (spline_ref, local_pts) in raw_center_splines {
        let xf = resolve_world_transform(spline_ref, &comp_local);
        let world_pts: Vec<Vec3> = local_pts
            .into_iter()
            .map(|p| xf.transform_point3(p))
            .collect();
        if world_pts.len() > center_spline_cm.len() {
            center_spline_cm = world_pts;
        }
    }

    let height_fog = raw_height_fogs.into_iter().next().map(|(fog_ref, mut f)| {
        let world_origin =
            resolve_world_transform(fog_ref, &comp_local).transform_point3(Vec3::ZERO);
        f.z_cm = world_origin.z;
        f
    });

    Ok(UmapExtraction {
        placements,
        center_spline_cm,
        height_fog,
    })
}

fn parse_umap_component_export(
    ctx: &UmapScanContext<'_>,
    idx: usize,
    comp_local: &mut HashMap<i32, (Mat4, i32)>,
    raw_center_splines: &mut Vec<(i32, Vec<Vec3>)>,
    raw_height_fogs: &mut Vec<(i32, HeightFogInfo)>,
) -> Option<ParsedUmapComponent> {
    let exp = &ctx.umap.header.exports[idx];
    let export_ref = (idx + 1) as i32;
    let cls = resolve_import_name(&ctx.umap.header, exp.class_index).unwrap_or("");
    let is_sm = cls == "StaticMeshComponent";
    let is_hism =
        cls == "HierarchicalInstancedStaticMeshComponent" || cls == "InstancedStaticMeshComponent";
    let is_decal = cls == "DecalComponent";
    let is_spline = cls == "DMSplineComponent" || cls == "SplineComponent";
    let is_fog = cls == "ExponentialHeightFogComponent";
    if !is_sm && !is_hism && !is_decal && !is_spline && !is_fog && cls != "SceneComponent" {
        return None;
    }
    if let Some(ref active) = ctx.active_actors
        && !belongs_to_active_actor(&ctx.umap.header, exp.outer_index, active)
    {
        return None;
    }

    let payload = &ctx.umap.exports_data[idx];
    let mut pos = 0usize;
    let schema = if ctx.usmap.get_schema(cls).is_some() {
        cls
    } else if is_spline {
        "SplineComponent"
    } else {
        "SceneComponent"
    };
    let props = read_unversioned_properties(payload, &mut pos, ctx.usmap, schema).ok()?;

    let local_mat = extract_ue_transform(&props);
    let attach_parent = match props.get("AttachParent") {
        Some(PropertyValue::Object(p)) if *p > 0 => *p,
        _ => 0,
    };
    comp_local.insert(export_ref, (local_mat, attach_parent));

    if is_fog {
        raw_height_fogs.push((export_ref, parse_height_fog_props(&props)));
        return None;
    }

    if is_spline {
        let obj_name = format_fname(&ctx.umap.header, exp.object_name).unwrap_or_default();
        if obj_name.eq_ignore_ascii_case("CenterSpline") {
            let pts = extract_spline_curve_points(&props);
            if pts.len() >= 2 {
                raw_center_splines.push((export_ref, pts));
            }
        }
        return None;
    }

    if is_hidden_component(&props) {
        return None;
    }
    if is_decal {
        return parse_umap_decal_component(ctx, export_ref, &props);
    }
    if !is_sm && !is_hism {
        return None;
    }

    parse_umap_static_or_hism(ctx, export_ref, is_hism, payload, &props)
}

fn parse_height_fog_props(props: &BTreeMap<String, PropertyValue>) -> HeightFogInfo {
    let get_f = |k: &str, d: f32| match props.get(k) {
        Some(PropertyValue::Float(v)) if v.is_finite() => *v,
        Some(PropertyValue::Double(v)) if v.is_finite() => *v as f32,
        _ => d,
    };
    let z_cm = match props.get("RelativeLocation") {
        Some(PropertyValue::Vector3(v)) => v[2] as f32,
        Some(PropertyValue::Vector3f(v)) => v[2],
        _ => 0.0,
    };
    HeightFogInfo {
        z_cm,
        fog_density: get_f("FogDensity", 0.002_16).clamp(0.0, 0.25),
        fog_height_falloff: get_f("FogHeightFalloff", 0.007_4).clamp(0.0001, 2.0),
        start_distance_cm: get_f("StartDistance", 0.0).max(0.0),
        max_opacity: get_f("FogMaxOpacity", 0.90).clamp(0.0, 1.0),
        from_umap: true,
    }
}

fn parse_umap_static_or_hism(
    ctx: &UmapScanContext<'_>,
    export_ref: i32,
    is_hism: bool,
    payload: &[u8],
    props: &BTreeMap<String, PropertyValue>,
) -> Option<ParsedUmapComponent> {
    let Some(PropertyValue::Object(mesh_imp)) = props.get("StaticMesh") else {
        return None;
    };
    let (mesh_pkg, _mesh_obj) = resolve_import_asset_path(&ctx.umap.header, *mesh_imp)?;
    if should_skip_mesh_path(&mesh_pkg) {
        return None;
    }

    let local_uasset =
        ue_package_to_uasset_path(ctx.content_root, &mesh_pkg).filter(|p| p.is_file());
    let (source, kind, proxy_kind) = if let Some(uasset) = local_uasset {
        let k = if is_hism {
            PlacementKind::HismLocal
        } else {
            PlacementKind::StaticActor
        };
        (MeshSource::LocalAsset(uasset), k, None)
    } else if is_hism && ctx.enable_proxies {
        let fk = FoliageProxyKind::classify(&mesh_pkg)?;
        (
            MeshSource::FoliageProxy(fk),
            PlacementKind::HismProxy,
            Some(fk),
        )
    } else {
        return None;
    };

    let override_materials = if proxy_kind.is_some() {
        Vec::new()
    } else {
        extract_override_materials(&ctx.umap.header, props)
    };
    let cast_shadow = proxy_kind != Some(FoliageProxyKind::Grass) && extract_cast_shadow(props);

    let hism_matrices = if is_hism {
        let mut mats: Vec<Mat4> = HismExtras::parse(payload)
            .map(|ex| ex.matrices.iter().map(ue_fmatrix44d_to_glam).collect())
            .unwrap_or_default();
        if let Some(fk) = proxy_kind {
            let raw_cols: Vec<InstanceMatrix> =
                mats.into_iter().map(|m| m.to_cols_array()).collect();
            mats = fk
                .filter_instances(raw_cols)
                .into_iter()
                .map(|c| Mat4::from_cols_array(&c))
                .collect();
        }
        mats
    } else {
        Vec::new()
    };

    Some(ParsedUmapComponent {
        export_ref,
        source,
        mesh_ue_path: mesh_pkg,
        override_materials,
        kind,
        cast_shadow,
        hism_matrices,
        local_post_xf: Mat4::IDENTITY,
    })
}

fn parse_umap_decal_component(
    ctx: &UmapScanContext<'_>,
    export_ref: i32,
    props: &BTreeMap<String, PropertyValue>,
) -> Option<ParsedUmapComponent> {
    let Some(PropertyValue::Object(mat_imp)) = props.get("DecalMaterial") else {
        return None;
    };
    let (mat_pkg, _) = resolve_import_asset_path(&ctx.umap.header, *mat_imp)?;
    let decal_size = match props.get("DecalSize") {
        Some(PropertyValue::Vector3(v)) => [v[0] as f32, v[1] as f32, v[2] as f32],
        Some(PropertyValue::Vector3f(v)) => *v,
        _ => [128.0, 256.0, 256.0],
    };
    let sort_order = match props.get("SortOrder") {
        Some(PropertyValue::Int32(n)) => *n,
        _ => 0,
    };
    // UE5 DecalComponent projects along local +X = -Z_world (`Pitch = -90°`), so -X is +Z_world.
    let lift_cm = 2.5 + (sort_order.clamp(-10, 40) as f32) * 0.08;
    let post_xf = Mat4::from_translation(Vec3::new(-lift_cm, 0.0, 0.0))
        * Mat4::from_scale(Vec3::new(
            1.0,
            decal_size[1].abs().max(5.0),
            decal_size[2].abs().max(5.0),
        ));

    Some(ParsedUmapComponent {
        export_ref,
        source: MeshSource::DecalQuad,
        mesh_ue_path: "DecalActor".to_string(),
        override_materials: vec![Some(format!("{DECAL_ACTOR_KEY_PREFIX}{mat_pkg}"))],
        kind: PlacementKind::DecalActor,
        cast_shadow: false,
        hism_matrices: Vec::new(),
        local_post_xf: post_xf,
    })
}

fn extract_cast_shadow(props: &BTreeMap<String, PropertyValue>) -> bool {
    let disabled = matches!(
        props.get("CastShadow"),
        Some(PropertyValue::Bool(false) | PropertyValue::Zero)
    ) || matches!(
        props.get("bCastDynamicShadow"),
        Some(PropertyValue::Bool(false) | PropertyValue::Zero)
    );
    !disabled
}

fn extract_spline_curve_points(props: &BTreeMap<String, PropertyValue>) -> Vec<Vec3> {
    let Some(PropertyValue::Struct { fields, .. }) = props.get("SplineCurves") else {
        return Vec::new();
    };
    let Some(PropertyValue::Struct {
        fields: pos_fields, ..
    }) = fields.get("Position")
    else {
        return Vec::new();
    };
    let Some(PropertyValue::Array(points)) = pos_fields.get("Points") else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(points.len());
    for pt in points {
        if let PropertyValue::Struct { fields: pf, .. } = pt {
            match pf.get("OutVal") {
                Some(PropertyValue::Vector3(v)) => {
                    out.push(Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32));
                }
                Some(PropertyValue::Vector3f(v)) => {
                    out.push(Vec3::new(v[0], v[1], v[2]));
                }
                _ => {}
            }
        }
    }
    out
}

fn extract_crowd_spawner_placement(
    ctx: &UmapScanContext<'_>,
    comp_local: &HashMap<i32, (Mat4, i32)>,
) -> Option<MeshPlacement> {
    let mut transforms = Vec::new();
    for (idx, exp) in ctx.umap.header.exports.iter().enumerate() {
        let actor_ref = (idx + 1) as i32;
        if let Some(ref active) = ctx.active_actors
            && !active.contains(&actor_ref)
        {
            continue;
        }
        let cls = resolve_import_name(&ctx.umap.header, exp.class_index).unwrap_or("");
        if !cls.contains("CrowdSystemSpawner") {
            continue;
        }
        let schema = if ctx.usmap.get_schema(cls).is_some() {
            cls
        } else {
            "Actor"
        };
        let payload = &ctx.umap.exports_data[idx];
        let mut pos = 0usize;
        let Ok(props) = read_unversioned_properties(payload, &mut pos, ctx.usmap, schema) else {
            continue;
        };

        let root_ref = match props.get("RootComponent") {
            Some(PropertyValue::Object(r)) if *r > 0 => *r,
            _ => ctx
                .umap
                .header
                .exports
                .iter()
                .enumerate()
                .find_map(|(ci, ce)| {
                    let cref = (ci + 1) as i32;
                    (ce.outer_index == actor_ref && comp_local.contains_key(&cref)).then_some(cref)
                })
                .unwrap_or(0),
        };
        let spawner_world = if root_ref > 0 {
            resolve_world_transform(root_ref, comp_local)
        } else {
            Mat4::IDENTITY
        };

        let Some(PropertyValue::Struct { fields, .. }) = props.get("BakedSpawnData") else {
            continue;
        };
        let Some(PropertyValue::Array(elements)) = fields.get("Elements") else {
            continue;
        };
        for elem in elements {
            if let PropertyValue::Struct { fields: ef, .. } = elem
                && let Some(local_xf) = ef.get("Transform").and_then(extract_ue_ftransform)
            {
                transforms.push(spawner_world * local_xf);
            }
        }
    }

    if transforms.is_empty() {
        return None;
    }
    Some(MeshPlacement {
        source: MeshSource::SpectatorProxy,
        mesh_ue_path: "CrowdSystemSpawner".to_string(),
        override_materials: Vec::new(),
        transforms,
        kind: PlacementKind::CrowdProxy,
        cast_shadow: true,
    })
}

fn extract_ue_ftransform(val: &PropertyValue) -> Option<Mat4> {
    let PropertyValue::Struct { fields, .. } = val else {
        return None;
    };
    let trans = match fields.get("Translation") {
        Some(PropertyValue::Vector3(v)) => Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32),
        Some(PropertyValue::Vector3f(v)) => Vec3::from_array(*v),
        _ => Vec3::ZERO,
    };
    let rot = match fields.get("Rotation") {
        Some(PropertyValue::Quat(q)) => {
            Quat::from_xyzw(q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32).normalize()
        }
        Some(PropertyValue::Struct { fields: qf, .. }) => {
            let get_f = |k: &str, d: f32| match qf.get(k) {
                Some(PropertyValue::Double(v)) => *v as f32,
                Some(PropertyValue::Float(v)) => *v,
                _ => d,
            };
            Quat::from_xyzw(
                get_f("X", 0.0),
                get_f("Y", 0.0),
                get_f("Z", 0.0),
                get_f("W", 1.0),
            )
            .normalize()
        }
        _ => Quat::IDENTITY,
    };
    let scale = match fields.get("Scale3D") {
        Some(PropertyValue::Vector3(v)) => Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32),
        Some(PropertyValue::Vector3f(v)) => Vec3::from_array(*v),
        _ => Vec3::ONE,
    };
    Some(Mat4::from_scale_rotation_translation(scale, rot, trans))
}

fn belongs_to_active_actor(
    header: &UAssetHeader,
    mut outer_ref: i32,
    active_actors: &HashSet<i32>,
) -> bool {
    for _ in 0..4 {
        if outer_ref <= 0 {
            return false;
        }
        if active_actors.contains(&outer_ref) {
            return true;
        }
        let Some(exp) = header.exports.get((outer_ref - 1) as usize) else {
            return false;
        };
        outer_ref = exp.outer_index;
    }
    false
}

fn resolve_world_transform(export_ref: i32, table: &HashMap<i32, (Mat4, i32)>) -> Mat4 {
    let mut chain = Vec::new();
    let mut cur = export_ref;
    for _ in 0..8 {
        let Some(&(local, parent)) = table.get(&cur) else {
            break;
        };
        chain.push(local);
        if parent <= 0 || parent == cur {
            break;
        }
        cur = parent;
    }
    let mut world = Mat4::IDENTITY;
    for m in chain.into_iter().rev() {
        world *= m;
    }
    world
}

fn is_hidden_component(props: &BTreeMap<String, PropertyValue>) -> bool {
    matches!(props.get("bHiddenInGame"), Some(PropertyValue::Bool(true)))
        || matches!(
            props.get("bVisible"),
            Some(PropertyValue::Bool(false) | PropertyValue::Zero)
        )
}

fn should_skip_mesh_path(ue_path: &str) -> bool {
    let low = ue_path.to_ascii_lowercase();
    low.contains("/physicssupport/") || low.contains("collisiononly") || low.contains("ucx_")
}

fn extract_override_materials(
    header: &UAssetHeader,
    props: &BTreeMap<String, PropertyValue>,
) -> Vec<Option<String>> {
    let Some(PropertyValue::Array(items)) = props.get("OverrideMaterials") else {
        return Vec::new();
    };
    items
        .iter()
        .map(|item| match item {
            PropertyValue::Object(imp) => {
                resolve_import_asset_path(header, *imp).map(|(pkg, _)| pkg)
            }
            _ => None,
        })
        .collect()
}

/// Compose UE 5.6 `RelativeLocation` + `RelativeRotation` + `RelativeScale3D` into a column-major
/// `glam::Mat4` (`M * v = R * (S * v) + T`), matching `UeRotator::to_ue_matrix`.
pub fn compose_ue_transform(location: [f64; 3], rotation: [f64; 3], scale: [f64; 3]) -> Mat4 {
    let r = UeRotator {
        pitch: rotation[0],
        yaw: rotation[1],
        roll: rotation[2],
    }
    .to_ue_matrix();
    let cx = r.x_axis * scale[0];
    let cy = r.y_axis * scale[1];
    let cz = r.z_axis * scale[2];
    Mat4::from_cols(
        Vec4::new(cx.x as f32, cx.y as f32, cx.z as f32, 0.0),
        Vec4::new(cy.x as f32, cy.y as f32, cy.z as f32, 0.0),
        Vec4::new(cz.x as f32, cz.y as f32, cz.z as f32, 0.0),
        Vec4::new(
            location[0] as f32,
            location[1] as f32,
            location[2] as f32,
            1.0,
        ),
    )
}

fn extract_ue_transform(props: &BTreeMap<String, PropertyValue>) -> Mat4 {
    let location = match props.get("RelativeLocation") {
        Some(PropertyValue::Vector3(v)) => *v,
        Some(PropertyValue::Vector3f(v)) => [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])],
        _ => [0.0, 0.0, 0.0],
    };
    let rotation = match props.get("RelativeRotation") {
        Some(PropertyValue::Rotator(v)) => *v,
        _ => [0.0, 0.0, 0.0],
    };
    let scale = match props.get("RelativeScale3D") {
        Some(PropertyValue::Vector3(v)) => *v,
        Some(PropertyValue::Vector3f(v)) => [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])],
        _ => [1.0, 1.0, 1.0],
    };
    compose_ue_transform(location, rotation, scale)
}

/// Convert UE 5.6 row-vector `FMatrix44d` (translation in elements `12..15`) into column-major
/// `glam::Mat4` (`M * v_col == (v_row * M_ue)^T`).
pub fn ue_fmatrix44d_to_glam(m: &[f64; 16]) -> Mat4 {
    let mut f = [0.0f32; 16];
    for i in 0..16 {
        f[i] = m[i] as f32;
    }
    Mat4::from_cols_array(&f)
}

fn resolve_import_name(header: &UAssetHeader, index: i32) -> Option<&str> {
    if index < 0 {
        let imp = header.imports.get((-index - 1) as usize)?;
        header.name_at(imp.object_name.0)
    } else {
        None
    }
}

fn collect_fallback_mesh_placements(content_root: &Path) -> Vec<MeshPlacement> {
    let env_dir = content_root.join("Environments");
    let scan_root = if env_dir.is_dir() {
        env_dir
    } else {
        content_root.to_path_buf()
    };

    let mut out = Vec::new();
    for entry in WalkDir::new(scan_root).into_iter().flatten() {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.into_path();
        if !path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("uasset"))
        {
            continue;
        }
        let path_str = path.to_string_lossy().replace('\\', "/");
        if should_skip_mesh_path(&path_str)
            || (!path_str.contains("/Meshes/") && !path_str.contains("/Props/"))
        {
            continue;
        }
        if path_str.contains("/Materials/") || path_str.contains("/Textures/") {
            continue;
        }
        let rel = path
            .strip_prefix(content_root)
            .ok()
            .map(|r| {
                format!(
                    "/Game/{}",
                    r.with_extension("").to_string_lossy().replace('\\', "/")
                )
            })
            .unwrap_or_default();
        out.push(MeshPlacement {
            source: MeshSource::LocalAsset(path),
            mesh_ue_path: rel,
            override_materials: Vec::new(),
            transforms: vec![Mat4::IDENTITY],
            kind: PlacementKind::StaticActor,
            cast_shadow: true,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// StaticMesh Loading (with Exact StaticMaterials Slot Order) & Batch Assembly
// ---------------------------------------------------------------------------

fn load_unique_meshes(
    placements: &[MeshPlacement],
    usmap: Option<&Usmap>,
) -> (Vec<SceneMesh>, HashMap<MeshSource, usize>) {
    let mut unique_sources: Vec<MeshSource> = Vec::new();
    let mut seen: HashSet<MeshSource> = HashSet::new();
    for p in placements {
        if seen.insert(p.source.clone()) {
            unique_sources.push(p.source.clone());
        }
    }

    let parsed: Vec<(MeshSource, SceneMesh)> = unique_sources
        .par_iter()
        .filter_map(|src| {
            let mesh = match src {
                MeshSource::LocalAsset(path) => load_local_static_mesh(path, usmap)?,
                MeshSource::FoliageProxy(kind) => kind.build_mesh(),
                MeshSource::DecalQuad => build_decal_quad(),
                MeshSource::SpectatorProxy => build_spectator_proxy(),
            };
            Some((src.clone(), mesh))
        })
        .collect();

    let mut meshes = Vec::with_capacity(parsed.len());
    let mut index_map = HashMap::with_capacity(parsed.len());
    for (src, mesh) in parsed {
        let idx = meshes.len();
        index_map.insert(src, idx);
        meshes.push(mesh);
    }
    (meshes, index_map)
}

fn load_local_static_mesh(uasset_path: &Path, usmap: Option<&Usmap>) -> Option<SceneMesh> {
    let uasset = fs::read(uasset_path).ok()?;
    let uexp = fs::read(uasset_path.with_extension("uexp")).ok()?;
    let slot_materials = read_static_mesh_material_slots(&uasset, &uexp, usmap);

    if let Ok(sm) = StaticMeshAsset::from_bytes(&uasset, &uexp)
        && let Some(mesh) = convert_static_mesh(&sm, &slot_materials)
    {
        return Some(mesh);
    }
    read_static_mesh_lod0_fallback(&uasset, &uexp, &slot_materials)
}

/// Extract ordered `StaticMesh::StaticMaterials` package paths using `.usmap` unversioned
/// properties (with full `FName` number suffix resolution), falling back to `ImportMap` order.
pub(crate) fn read_static_mesh_material_slots(
    uasset: &[u8],
    uexp: &[u8],
    usmap: Option<&Usmap>,
) -> Vec<String> {
    let Ok(header) = UAssetHeader::parse(uasset) else {
        return Vec::new();
    };
    let sm_exp = header
        .exports
        .iter()
        .find(|e| resolve_import_name(&header, e.class_index) == Some("StaticMesh"));

    if let (Some(exp), Some(usmap)) = (sm_exp, usmap) {
        let total_hdr = uasset.len() as i64;
        let sm_start = (exp.serial_offset - total_hdr).max(0) as usize;
        let sm_end = (sm_start + exp.serial_size.max(0) as usize).min(uexp.len());
        let sm_data = &uexp[sm_start..sm_end];
        let mut pos = 0usize;
        if let Ok(props) = read_unversioned_properties(sm_data, &mut pos, usmap, "StaticMesh")
            && let Some(PropertyValue::Array(items)) = props.get("StaticMaterials")
        {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let pkg = match item {
                    PropertyValue::Struct { fields, .. } => match fields.get("MaterialInterface") {
                        Some(PropertyValue::Object(imp_idx)) => {
                            resolve_import_asset_path(&header, *imp_idx)
                                .map(|(pkg, _)| pkg)
                                .unwrap_or_default()
                        }
                        _ => String::new(),
                    },
                    _ => String::new(),
                };
                out.push(pkg);
            }
            if !out.is_empty() {
                return out;
            }
        }
    }

    // Fallback: material imports from ImportMap (preserving full FName numbering).
    let mut out = Vec::new();
    for (i, imp) in header.imports.iter().enumerate() {
        let cls = header.name_at(imp.class_name.0).unwrap_or("");
        if (cls == "MaterialInstanceConstant" || cls == "Material" || cls == "MaterialInterface")
            && let Some((pkg, _)) = resolve_import_asset_path(&header, -(i as i32 + 1))
        {
            out.push(pkg);
        }
    }
    out
}

fn convert_static_mesh(sm: &StaticMeshAsset, slot_materials: &[String]) -> Option<SceneMesh> {
    let lod = sm.lods.first()?;
    if lod.positions.is_empty() || lod.indices.len() < 3 {
        return None;
    }

    let nv = lod.positions.len();
    let mut raw_normals = Vec::with_capacity(nv);
    let mut raw_tangents = Vec::with_capacity(nv);
    for i in 0..nv {
        let (n_arr, binorm_sign) = lod
            .tangents_z
            .get(i)
            .map_or(([0.0, 0.0, 0.0], 1.0), |&tz| unpack_normal(tz));
        let t_arr = lod
            .tangents_x
            .get(i)
            .map_or([0.0, 0.0, 0.0], |&tx| unpack_normal(tx).0);
        raw_normals.push(Vec3::from_array(n_arr));
        let sign = if binorm_sign < 0.0 { -1.0 } else { 1.0 };
        raw_tangents.push(Vec4::new(t_arr[0], t_arr[1], t_arr[2], sign));
    }

    let uvs: Vec<[f32; 2]> = (0..nv)
        .map(|i| {
            lod.uvs
                .get(i)
                .and_then(|chs| chs.first())
                .copied()
                .unwrap_or([0.0, 0.0])
        })
        .collect();

    // UE 5.6 FColorVertexBuffer stores BGRA bytes [B, G, R, A] -> unpack to normalized RGBA.
    let vcolors: Vec<[f32; 4]> = if lod.colors.len() == nv {
        lod.colors
            .iter()
            .map(|c| {
                [
                    f32::from(c[2]) / 255.0,
                    f32::from(c[1]) / 255.0,
                    f32::from(c[0]) / 255.0,
                    f32::from(c[3]) / 255.0,
                ]
            })
            .collect()
    } else {
        vec![[0.0, 0.0, 0.0, 1.0]; nv]
    };

    let (vertices, local_bounds, has_verge_feather) = build_scene_mesh_vertices(
        &lod.positions,
        &raw_normals,
        &raw_tangents,
        &uvs,
        &vcolors,
        &lod.indices,
    );

    let mut sections = Vec::new();
    for sec in &lod.sections {
        let idx_count = sec.num_triangles * 3;
        if idx_count == 0 || (sec.first_index as usize) + (idx_count as usize) > lod.indices.len() {
            continue;
        }
        let mat_idx = sec.material_index.max(0) as usize;
        let default_material_key = resolve_slot_material_key(sm, slot_materials, mat_idx);
        sections.push(SceneSection {
            first_index: sec.first_index,
            index_count: idx_count,
            default_material_key,
        });
    }
    if sections.is_empty() {
        sections.push(SceneSection {
            first_index: 0,
            index_count: (lod.indices.len() / 3 * 3) as u32,
            default_material_key: resolve_slot_material_key(sm, slot_materials, 0),
        });
    }

    Some(SceneMesh {
        name: sm.object_name.clone(),
        vertices,
        indices: lod.indices.clone(),
        sections,
        local_bounds,
        has_verge_feather,
    })
}

fn resolve_slot_material_key(
    sm: &StaticMeshAsset,
    slot_materials: &[String],
    slot_idx: usize,
) -> String {
    if let Some(pkg) = slot_materials.get(slot_idx)
        && !pkg.is_empty()
    {
        return pkg.clone();
    }
    if let Some(m) = sm.material_imports.get(slot_idx)
        && !m.package_path.is_empty()
    {
        return m.package_path.clone();
    }
    format!("fallback:{}", sm.object_name)
}

/// Fallback LOD-0-only `StaticMesh` reader for multi-LOD cooked assets whose higher LODs
/// contain extra UE 5.6 fields that `StaticMeshAsset::from_bytes` rejects.
fn read_static_mesh_lod0_fallback(
    uasset: &[u8],
    uexp: &[u8],
    slot_materials: &[String],
) -> Option<SceneMesh> {
    let header = UAssetHeader::parse(uasset).ok()?;

    let mut sm_export = None;
    let mut bs_export_idx = None;
    for (i, exp) in header.exports.iter().enumerate() {
        let cls = resolve_import_name(&header, exp.class_index);
        if cls == Some("StaticMesh") {
            sm_export = Some(exp);
        } else if cls == Some("BodySetup") {
            bs_export_idx = Some(i);
        }
    }
    let sm_exp = sm_export?;
    let object_name = format_fname(&header, sm_exp.object_name)?;

    let total_hdr = uasset.len() as i64;
    let sm_start = (sm_exp.serial_offset - total_hdr).max(0) as usize;
    let sm_end = (sm_start + sm_exp.serial_size.max(0) as usize).min(uexp.len());
    let buf = &uexp[sm_start..sm_end];

    let mut pos = find_lod0_start(buf, bs_export_idx)?;
    pos += 2; // LOD0 FStripDataFlags
    let num_sections = read_le_i32(buf, &mut pos)?;
    if !(1..=1024).contains(&num_sections) {
        return None;
    }
    let mut raw_sections = Vec::with_capacity(num_sections as usize);
    for _ in 0..num_sections {
        if pos + 40 > buf.len() {
            return None;
        }
        let mat_idx = i32::from_le_bytes(buf[pos..pos + 4].try_into().ok()?);
        let first_index = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().ok()?);
        let num_tris = u32::from_le_bytes(buf[pos + 8..pos + 12].try_into().ok()?);
        pos += 40;
        raw_sections.push((mat_idx, first_index, num_tris));
    }

    let pos_buf_start = find_lod0_positions_start(buf, pos)?;
    pos = pos_buf_start + 2;
    let positions = parse_lod0_positions(buf, &mut pos)?;
    let (normals, tangents, uvs, vcolors) =
        parse_lod0_vertex_attrs(buf, &mut pos, positions.len())?;
    let indices = parse_lod0_indices(buf, &mut pos)?;
    if positions.is_empty() || indices.len() < 3 {
        return None;
    }

    let (vertices, local_bounds, has_verge_feather) =
        build_scene_mesh_vertices(&positions, &normals, &tangents, &uvs, &vcolors, &indices);
    let mut sections = Vec::new();
    for (mat_idx, first_index, num_tris) in raw_sections {
        let index_count = num_tris * 3;
        if index_count == 0 || (first_index as usize) + (index_count as usize) > indices.len() {
            continue;
        }
        let default_material_key = slot_materials
            .get(mat_idx.max(0) as usize)
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("fallback:{object_name}"));
        sections.push(SceneSection {
            first_index,
            index_count,
            default_material_key,
        });
    }
    if sections.is_empty() {
        sections.push(SceneSection {
            first_index: 0,
            index_count: (indices.len() / 3 * 3) as u32,
            default_material_key: slot_materials
                .first()
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| format!("fallback:{object_name}")),
        });
    }

    Some(SceneMesh {
        name: object_name,
        vertices,
        indices,
        sections,
        local_bounds,
        has_verge_feather,
    })
}

fn find_lod0_start(sm_data: &[u8], bs_export_idx: Option<usize>) -> Option<usize> {
    let expected_bs_ref = bs_export_idx.map(|i| (i + 1) as i32);
    let max_scan = sm_data.len().saturating_sub(44).min(8192);
    for pos in 4..=max_scan {
        if sm_data[pos] == 0x05
            && sm_data[pos + 1] == 0x00
            && i32::from_le_bytes(sm_data[pos + 2..pos + 6].try_into().ok()?) == 1
        {
            let bs_ref = i32::from_le_bytes(sm_data[pos + 6..pos + 10].try_into().ok()?);
            let nav_ref = i32::from_le_bytes(sm_data[pos + 10..pos + 14].try_into().ok()?);
            let bs_ok = match expected_bs_ref {
                Some(exp_ref) => bs_ref == exp_ref || bs_ref == 0,
                None => (0..=16).contains(&bs_ref),
            };
            if bs_ok && nav_ref == 0 {
                let sockets = i32::from_le_bytes(sm_data[pos + 30..pos + 34].try_into().ok()?);
                if (0..=256).contains(&sockets) {
                    let lod_cnt_pos = pos + 34 + (sockets as usize) * 4;
                    if lod_cnt_pos + 10 <= sm_data.len() {
                        let lod_cnt = i32::from_le_bytes(
                            sm_data[lod_cnt_pos..lod_cnt_pos + 4].try_into().ok()?,
                        );
                        let sf0 = sm_data[lod_cnt_pos + 4];
                        let sec_cnt = i32::from_le_bytes(
                            sm_data[lod_cnt_pos + 6..lod_cnt_pos + 10].try_into().ok()?,
                        );
                        if (1..=8).contains(&lod_cnt) && sf0 == 0x05 && (1..=256).contains(&sec_cnt)
                        {
                            return Some(lod_cnt_pos + 4);
                        }
                    }
                }
            }
        }
    }
    None
}

fn find_lod0_positions_start(buf: &[u8], start: usize) -> Option<usize> {
    let max_scan = buf.len().saturating_sub(18).min(start + 256);
    for p in start..=max_scan {
        if buf[p] == 0x05 {
            let stride = i32::from_le_bytes(buf[p + 2..p + 6].try_into().ok()?);
            let nv = i32::from_le_bytes(buf[p + 6..p + 10].try_into().ok()?);
            let es = i32::from_le_bytes(buf[p + 10..p + 14].try_into().ok()?);
            let ec = i32::from_le_bytes(buf[p + 14..p + 18].try_into().ok()?);
            if stride == 12
                && es == 12
                && nv > 0
                && ec == nv
                && p + 18 + (nv as usize) * 12 <= buf.len()
            {
                return Some(p);
            }
        }
    }
    None
}

fn parse_lod0_positions(buf: &[u8], pos: &mut usize) -> Option<Vec<[f32; 3]>> {
    let stride = read_le_i32(buf, pos)?;
    let nv = read_le_i32(buf, pos)?;
    let es = read_le_i32(buf, pos)?;
    let ec = read_le_i32(buf, pos)?;
    if stride != 12 || es != 12 || nv <= 0 || ec != nv {
        return None;
    }
    let count = nv as usize;
    if *pos + count * 12 > buf.len() {
        return None;
    }
    let mut positions = Vec::with_capacity(count);
    for _ in 0..count {
        let x = f32::from_le_bytes(buf[*pos..*pos + 4].try_into().ok()?);
        let y = f32::from_le_bytes(buf[*pos + 4..*pos + 8].try_into().ok()?);
        let z = f32::from_le_bytes(buf[*pos + 8..*pos + 12].try_into().ok()?);
        *pos += 12;
        positions.push([x, y, z]);
    }
    Some(positions)
}

type ParsedLod0Attrs = (Vec<Vec3>, Vec<Vec4>, Vec<[f32; 2]>, Vec<[f32; 4]>);

fn decode_lod0_tangents(
    buf: &[u8],
    pos: &mut usize,
    nv: usize,
    high_tan: bool,
) -> Option<(Vec<Vec3>, Vec<Vec4>)> {
    let tan_es = read_le_i32(buf, pos)?.max(0) as usize;
    let tan_ec = read_le_i32(buf, pos)?.max(0) as usize;
    if *pos + tan_es * tan_ec > buf.len() {
        return None;
    }
    let mut normals = Vec::with_capacity(nv);
    let mut tangents = Vec::with_capacity(nv);
    for _ in 0..tan_ec {
        let (tx, tz) = if !high_tan && tan_es == 8 {
            (
                [
                    buf[*pos] as i8,
                    buf[*pos + 1] as i8,
                    buf[*pos + 2] as i8,
                    buf[*pos + 3] as i8,
                ],
                [
                    buf[*pos + 4] as i8,
                    buf[*pos + 5] as i8,
                    buf[*pos + 6] as i8,
                    buf[*pos + 7] as i8,
                ],
            )
        } else if tan_es >= 16 {
            (
                [
                    (i16::from_le_bytes([buf[*pos], buf[*pos + 1]]) >> 8) as i8,
                    (i16::from_le_bytes([buf[*pos + 2], buf[*pos + 3]]) >> 8) as i8,
                    (i16::from_le_bytes([buf[*pos + 4], buf[*pos + 5]]) >> 8) as i8,
                    (i16::from_le_bytes([buf[*pos + 6], buf[*pos + 7]]) >> 8) as i8,
                ],
                [
                    (i16::from_le_bytes([buf[*pos + 8], buf[*pos + 9]]) >> 8) as i8,
                    (i16::from_le_bytes([buf[*pos + 10], buf[*pos + 11]]) >> 8) as i8,
                    (i16::from_le_bytes([buf[*pos + 12], buf[*pos + 13]]) >> 8) as i8,
                    (i16::from_le_bytes([buf[*pos + 14], buf[*pos + 15]]) >> 8) as i8,
                ],
            )
        } else {
            ([127, 0, 0, 127], [0, 0, 127, 127])
        };
        let (t_vec, _) = unpack_normal(tx);
        let (n_vec, sign) = unpack_normal(tz);
        normals.push(Vec3::from_array(n_vec));
        tangents.push(Vec4::new(
            t_vec[0],
            t_vec[1],
            t_vec[2],
            if sign < 0.0 { -1.0 } else { 1.0 },
        ));
        *pos += tan_es;
    }
    normals.resize(nv, Vec3::ZERO);
    tangents.resize(nv, Vec4::new(1.0, 0.0, 0.0, 1.0));
    Some((normals, tangents))
}

fn parse_lod0_vertex_attrs(buf: &[u8], pos: &mut usize, nv: usize) -> Option<ParsedLod0Attrs> {
    if *pos + 26 > buf.len() {
        return None;
    }
    *pos += 2;
    let num_tex_coords = read_le_i32(buf, pos)?.max(1) as usize;
    let smvb_nv = read_le_i32(buf, pos)?.max(0) as usize;
    let full_uvs = read_le_i32(buf, pos)? != 0;
    let high_tan = read_le_i32(buf, pos)? != 0;

    let (normals, tangents) = decode_lod0_tangents(buf, pos, nv, high_tan)?;

    let uv_es = read_le_i32(buf, pos)?.max(0) as usize;
    let uv_ec = read_le_i32(buf, pos)?.max(0) as usize;
    if *pos + uv_es * uv_ec > buf.len() {
        return None;
    }
    let uv_base = *pos;
    *pos += uv_es * uv_ec;

    let mut uvs = Vec::with_capacity(nv);
    let stride_verts = if uv_ec == smvb_nv { 1 } else { num_tex_coords };
    for v_idx in 0..nv {
        let slot = v_idx * stride_verts;
        let off = uv_base + slot * uv_es;
        let uv = if full_uvs && off + 8 <= uv_base + uv_es * uv_ec {
            let u = f32::from_le_bytes(buf[off..off + 4].try_into().ok()?);
            let v = f32::from_le_bytes(buf[off + 4..off + 8].try_into().ok()?);
            [u, v]
        } else if off + 4 <= uv_base + uv_es * uv_ec {
            let u = f16_to_f32(u16::from_le_bytes([buf[off], buf[off + 1]]));
            let v = f16_to_f32(u16::from_le_bytes([buf[off + 2], buf[off + 3]]));
            [u, v]
        } else {
            [0.0, 0.0]
        };
        uvs.push(uv);
    }

    if *pos + 10 > buf.len() {
        return None;
    }
    *pos += 2;
    let _c_stride = read_le_i32(buf, pos)?;
    let c_nv = read_le_i32(buf, pos)?;
    let mut vcolors = vec![[0.0f32, 0.0, 0.0, 1.0]; nv];
    if c_nv > 0 {
        let c_es = read_le_i32(buf, pos)?.max(0) as usize;
        let c_ec = read_le_i32(buf, pos)?.max(0) as usize;
        let c_bytes = c_es.checked_mul(c_ec)?;
        if *pos + c_bytes > buf.len() {
            return None;
        }
        if c_es == 4 && c_ec == nv {
            for (i, vc) in vcolors.iter_mut().enumerate() {
                let b = *pos + i * 4;
                *vc = [
                    f32::from(buf[b + 2]) / 255.0,
                    f32::from(buf[b + 1]) / 255.0,
                    f32::from(buf[b]) / 255.0,
                    f32::from(buf[b + 3]) / 255.0,
                ];
            }
        }
        *pos += c_bytes;
    }
    Some((normals, tangents, uvs, vcolors))
}

fn parse_lod0_indices(buf: &[u8], pos: &mut usize) -> Option<Vec<u32>> {
    if *pos + 12 > buf.len() {
        return None;
    }
    let is_32bit = read_le_i32(buf, pos)? != 0;
    let elem_size = read_le_i32(buf, pos)?;
    let byte_len = read_le_i32(buf, pos)?;
    if elem_size != 1 || byte_len <= 0 || *pos + byte_len as usize > buf.len() {
        return None;
    }
    let slice = &buf[*pos..*pos + byte_len as usize];
    *pos += byte_len as usize;
    let indices = if is_32bit {
        slice
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    } else {
        slice
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u32::from(u16::from_le_bytes(c)))
            .collect()
    };
    Some(indices)
}

fn build_scene_mesh_vertices(
    positions: &[[f32; 3]],
    raw_normals: &[Vec3],
    raw_tangents: &[Vec4],
    uvs: &[[f32; 2]],
    vcolors: &[[f32; 4]],
    indices: &[u32],
) -> (Vec<MeshVertex>, Aabb, bool) {
    let nv = positions.len();
    let mut normals: Vec<Vec3> = raw_normals
        .iter()
        .map(|&n| {
            if n.length_squared() > 0.05 {
                n.normalize()
            } else {
                Vec3::ZERO
            }
        })
        .collect();
    let valid_count = normals.iter().filter(|n| n.length_squared() > 0.5).count();
    if valid_count * 2 < nv {
        normals.fill(Vec3::ZERO);
        for tri in indices.as_chunks::<3>().0 {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 < nv && i1 < nv && i2 < nv {
                let a = Vec3::from_array(positions[i0]);
                let b = Vec3::from_array(positions[i1]);
                let c = Vec3::from_array(positions[i2]);
                let fnrm = (c - a).cross(b - a);
                normals[i0] += fnrm;
                normals[i1] += fnrm;
                normals[i2] += fnrm;
            }
        }
        for n in &mut normals {
            *n = n.normalize_or(Vec3::Z);
        }
    }

    let mut local_bounds = Aabb::EMPTY;
    let mut vertices = Vec::with_capacity(nv);
    let mut min_alpha = 1.0f32;
    let mut max_alpha = 0.0f32;
    for (i, &p) in positions.iter().enumerate() {
        local_bounds.include_point(Vec3::from_array(p));
        let n = normals[i];
        let raw_t = raw_tangents
            .get(i)
            .copied()
            .unwrap_or(Vec4::new(0.0, 0.0, 0.0, 1.0));
        let t_xyz = if raw_t.truncate().length_squared() > 0.05 {
            raw_t.truncate().normalize()
        } else {
            let ref_axis = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            ref_axis.cross(n).normalize_or(Vec3::X)
        };
        let t_w = if raw_t.w < 0.0 { -1.0 } else { 1.0 };
        let uv = uvs.get(i).copied().unwrap_or([0.0, 0.0]);
        let u = if uv[0].is_finite() { uv[0] } else { 0.0 };
        let v = if uv[1].is_finite() { uv[1] } else { 0.0 };
        let vc = vcolors.get(i).copied().unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let va = vc[3].clamp(0.0, 1.0);
        min_alpha = min_alpha.min(va);
        max_alpha = max_alpha.max(va);
        vertices.push([
            p[0],
            p[1],
            p[2],
            n.x,
            n.y,
            n.z,
            t_xyz.x,
            t_xyz.y,
            t_xyz.z,
            t_w,
            u,
            v,
            vc[0].clamp(0.0, 1.0),
            vc[1].clamp(0.0, 1.0),
            vc[2].clamp(0.0, 1.0),
            va,
        ]);
    }
    let has_verge_feather = min_alpha < 0.98 && max_alpha > 0.5;
    (vertices, local_bounds, has_verge_feather)
}

fn read_le_i32(buf: &[u8], pos: &mut usize) -> Option<i32> {
    let slice = buf.get(*pos..*pos + 4)?;
    *pos += 4;
    Some(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

struct AssembledScene {
    draw_groups: Vec<DrawGroup>,
    material_keys: Vec<String>,
    road_bounds: Aabb,
    scene_bounds: Aabb,
    road_junctions_cm: Vec<Vec3>,
    roadside_props_cm: Vec<Vec3>,
    total_triangles: usize,
    terrain_tiles: usize,
    road_meshes: usize,
    prop_meshes: usize,
    prop_instances: usize,
    decal_actors: usize,
    crowd_proxies: usize,
    hism_instances: usize,
    hism_proxy_instances: usize,
}

#[derive(Default)]
struct PlacementCounters {
    terrain_tiles: usize,
    road_mesh_set: HashSet<usize>,
    prop_mesh_set: HashSet<usize>,
    prop_instances: usize,
    decal_actors: usize,
    crowd_proxies: usize,
    hism_instances: usize,
    hism_proxy_instances: usize,
}

impl PlacementCounters {
    fn record(
        &mut self,
        placement: &MeshPlacement,
        mesh_idx: usize,
        is_terrain: bool,
        is_road: bool,
    ) {
        let inst_count = placement.transforms.len();
        match placement.kind {
            PlacementKind::HismProxy => {
                self.hism_instances += inst_count;
                self.hism_proxy_instances += inst_count;
            }
            PlacementKind::HismLocal => self.hism_instances += inst_count,
            PlacementKind::DecalActor => self.decal_actors += inst_count,
            PlacementKind::CrowdProxy => self.crowd_proxies += inst_count,
            PlacementKind::StaticActor => {
                if is_terrain {
                    self.terrain_tiles += inst_count;
                } else if is_road {
                    self.road_mesh_set.insert(mesh_idx);
                } else {
                    self.prop_mesh_set.insert(mesh_idx);
                    self.prop_instances += inst_count;
                }
            }
        }
    }
}

fn assemble_draw_groups(
    placements: &[MeshPlacement],
    meshes: &[SceneMesh],
    mesh_index_by_source: &HashMap<MeshSource, usize>,
) -> AssembledScene {
    let mut mat_map: HashMap<String, usize> = HashMap::new();
    let mut material_keys: Vec<String> = Vec::new();
    let mut group_map: BTreeMap<(usize, usize, usize, bool), Vec<InstanceMatrix>> = BTreeMap::new();

    let mut road_bounds = Aabb::EMPTY;
    let mut scene_bounds = Aabb::EMPTY;
    let mut road_boxes: Vec<Aabb> = Vec::new();
    let mut roadside_props_cm: Vec<Vec3> = Vec::new();
    let mut total_triangles = 0usize;
    let mut counts = PlacementCounters::default();

    for placement in placements {
        let Some(&mesh_idx) = mesh_index_by_source.get(&placement.source) else {
            continue;
        };
        let mesh = &meshes[mesh_idx];
        let is_road = is_road_mesh(&placement.mesh_ue_path, &mesh.name);
        let is_terrain = is_terrain_mesh(&placement.mesh_ue_path, &mesh.name);
        let is_sign_prop =
            !is_road && !is_terrain && is_roadside_prop(&placement.mesh_ue_path, &mesh.name);
        let inst_count = placement.transforms.len();
        counts.record(placement, mesh_idx, is_terrain, is_road);

        if placement.kind == PlacementKind::StaticActor {
            for &xf in &placement.transforms {
                let world_box = transform_aabb(mesh.local_bounds, xf);
                scene_bounds.merge(world_box);
                if is_road {
                    road_bounds.merge(world_box);
                    if world_box.is_valid() {
                        road_boxes.push(world_box);
                    }
                } else if is_sign_prop && world_box.is_valid() {
                    roadside_props_cm.push(world_box.center());
                }
            }
        }

        for (sec_idx, sec) in mesh.sections.iter().enumerate() {
            let mat_key = placement
                .override_materials
                .get(sec_idx)
                .and_then(Option::as_ref)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| sec.default_material_key.clone());

            let mat_idx = *mat_map.entry(mat_key.clone()).or_insert_with(|| {
                let id = material_keys.len();
                material_keys.push(mat_key);
                id
            });

            let entry = group_map
                .entry((mesh_idx, sec_idx, mat_idx, placement.cast_shadow))
                .or_default();
            for &xf in &placement.transforms {
                entry.push(xf.to_cols_array());
            }
            total_triangles += (sec.index_count as usize / 3) * inst_count;
        }
    }

    let draw_groups = group_map
        .into_iter()
        .map(
            |((mesh_idx, section_idx, material_idx, cast_shadow), instances)| DrawGroup {
                mesh_idx,
                section_idx,
                material_idx,
                cast_shadow,
                instances,
            },
        )
        .collect();

    let road_junctions_cm = collect_road_slab_junctions(&road_boxes);

    AssembledScene {
        draw_groups,
        material_keys,
        road_bounds,
        scene_bounds,
        road_junctions_cm,
        roadside_props_cm,
        total_triangles,
        terrain_tiles: counts.terrain_tiles,
        road_meshes: counts.road_mesh_set.len(),
        prop_meshes: counts.prop_mesh_set.len(),
        prop_instances: counts.prop_instances,
        decal_actors: counts.decal_actors,
        crowd_proxies: counts.crowd_proxies,
        hism_instances: counts.hism_instances,
        hism_proxy_instances: counts.hism_proxy_instances,
    }
}

fn is_roadside_prop(ue_path: &str, name: &str) -> bool {
    let low = format!("{ue_path} {name}").to_ascii_lowercase();
    low.contains("banner")
        || low.contains("sign")
        || low.contains("panel")
        || low.contains("board")
        || low.contains("fence")
        || low.contains("barrier")
        || low.contains("post")
        || low.contains("flag")
        || low.contains("hay")
}

/// Detect world-space centers where two distinct road `StaticMesh` slabs overlap or touch
/// (within 60 cm XY and 150 cm Z), pinpointing `.PRM`-to-`.PRM` junction creases for `--at corner2`.
fn collect_road_slab_junctions(road_boxes: &[Aabb]) -> Vec<Vec3> {
    let pad = 60.0f32;
    let mut junctions = Vec::new();
    for i in 0..road_boxes.len() {
        let a = road_boxes[i];
        for b in road_boxes.iter().skip(i + 1) {
            let min_x = a.min.x.max(b.min.x);
            let max_x = a.max.x.min(b.max.x);
            let min_y = a.min.y.max(b.min.y);
            let max_y = a.max.y.min(b.max.y);
            let min_z = a.min.z.max(b.min.z);
            let max_z = a.max.z.min(b.max.z);
            if max_x + pad >= min_x && max_y + pad >= min_y && max_z + 150.0 >= min_z {
                junctions.push(Vec3::new(
                    f32::midpoint(min_x, max_x),
                    f32::midpoint(min_y, max_y),
                    f32::midpoint(min_z, max_z),
                ));
            }
        }
    }
    junctions
}

/// Auto-target the largest non-road `MUD`/`DIRT` (or richest secondary earthy splat) terrain
/// patch within `3.5..25 m` of the route centerline for `--at mudrut`.
fn find_mud_patch_near_route(
    route_cm: &[Vec3],
    meshes: &[SceneMesh],
    draw_groups: &[DrawGroup],
    materials: &[MaterialData],
) -> Option<Vec3> {
    if route_cm.len() < 2 {
        return None;
    }
    let route_samples = resample_route_xy_cm(route_cm, 500.0);
    if route_samples.is_empty() {
        return None;
    }

    // Cell grid (4 m × 4 m) -> (weighted_score, pos_sum, count)
    let mut cells: HashMap<(i32, i32), (f32, Vec3, u32)> = HashMap::new();
    for g in draw_groups {
        let (Some(mesh), Some(mat)) = (meshes.get(g.mesh_idx), materials.get(g.material_idx))
        else {
            continue;
        };
        if mat.surface_profile != SurfaceProfile::ServiceParkTerrain {
            continue;
        }
        let Some(ref layered) = mat.layered else {
            continue;
        };
        let layer_mud_weights = score_terrain_mud_layers(layered);
        if layer_mud_weights.iter().all(|&w| w <= 0.0) {
            continue;
        }

        for cols in &g.instances {
            let xf = Mat4::from_cols_array(cols);
            let wbox = transform_aabb(mesh.local_bounds, xf);
            if !aabb_near_route(&wbox, &route_samples, 3_000.0) {
                continue;
            }
            accumulate_tile_mud_cells(mesh, xf, &route_samples, layer_mud_weights, &mut cells);
        }
    }

    cells
        .into_values()
        .filter(|&(score, _, count)| score > 1.0 && count >= 2)
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, sum, count)| sum / (count as f32))
}

fn resample_route_xy_cm(route_cm: &[Vec3], step_cm: f32) -> Vec<(Vec3, f32)> {
    let mut out = Vec::new();
    let mut cum = 0.0f32;
    let mut next_s = 0.0f32;
    for (i, &p) in route_cm.iter().enumerate() {
        if i > 0 {
            cum += route_cm[i - 1].distance(p);
        }
        if i == 0 || cum >= next_s {
            out.push((p, cum));
            next_s = cum + step_cm;
        }
    }
    out
}

fn aabb_near_route(wbox: &Aabb, route_samples: &[(Vec3, f32)], pad_cm: f32) -> bool {
    if !wbox.is_valid() {
        return false;
    }
    route_samples.iter().any(|&(p, _)| {
        p.x >= wbox.min.x - pad_cm
            && p.x <= wbox.max.x + pad_cm
            && p.y >= wbox.min.y - pad_cm
            && p.y <= wbox.max.y + pad_cm
    })
}

fn score_terrain_mud_layers(layered: &crate::supernova::LayeredMaterialData) -> [f32; 4] {
    let mut scores = [0.0f32; 4];
    for (i, layer) in layered.layers.iter().enumerate() {
        let low = layer.source_name.to_ascii_lowercase();
        let name_is_mud = low.contains("mud")
            || low.contains("rut")
            || low.contains("dirt")
            || low.contains("soil")
            || low.contains("clay")
            || low.contains("earth");
        let color_is_earthy = layer.color.as_deref().is_some_and(is_earthy_brown_image);
        // Prefer secondary layers (slots 1..3 = G/B/A splat patches) over uniform base slot 0.
        let slot_bonus = if i == 0 { 0.35 } else { 1.0 };
        if name_is_mud {
            scores[i] = 3.0 * slot_bonus;
        } else if color_is_earthy {
            scores[i] = 1.6 * slot_bonus;
        } else if i > 0 && layer.color.is_some() {
            scores[i] = 0.45;
        }
    }
    scores
}

fn is_earthy_brown_image(img: &crate::materials::DecodedImage) -> bool {
    let pixels = img.rgba.as_chunks::<4>().0;
    if pixels.is_empty() {
        return false;
    }
    let step = (pixels.len() / 1024).max(1);
    let (mut sr, mut sg, mut sb, mut n) = (0.0f64, 0.0f64, 0.0f64, 0u64);
    for px in pixels.iter().step_by(step) {
        sr += f64::from(px[0]) / 255.0;
        sg += f64::from(px[1]) / 255.0;
        sb += f64::from(px[2]) / 255.0;
        n += 1;
    }
    if n == 0 {
        return false;
    }
    let (r, g, b) = (sr / n as f64, sg / n as f64, sb / n as f64);
    r > g * 1.04 && r > b * 1.18 && r < 0.65 && g < 0.58
}

fn accumulate_tile_mud_cells(
    mesh: &SceneMesh,
    xf: Mat4,
    route_samples: &[(Vec3, f32)],
    layer_mud_weights: [f32; 4],
    cells: &mut HashMap<(i32, i32), (f32, Vec3, u32)>,
) {
    let stride = (mesh.vertices.len() / 4096).max(1);
    for v in mesh.vertices.iter().step_by(stride) {
        let vc_r = v[12];
        let vc_g = v[13];
        let vc_b = v[14];
        let vc_a = v[15];
        let w3 = vc_a;
        let w2 = (1.0 - vc_a) * vc_b;
        let w1 = (1.0 - vc_a) * (1.0 - vc_b) * vc_g;
        let w0 = (1.0 - vc_a) * (1.0 - vc_b) * (1.0 - vc_g) * vc_r;
        let mud_val = w0 * layer_mud_weights[0]
            + w1 * layer_mud_weights[1]
            + w2 * layer_mud_weights[2]
            + w3 * layer_mud_weights[3];
        if mud_val < 0.40 {
            continue;
        }
        let wp = xf.transform_point3(Vec3::new(v[0], v[1], v[2]));
        let mut min_d2 = f32::INFINITY;
        let mut best_s = 0.0f32;
        for &(rp, rs) in route_samples {
            let dx = wp.x - rp.x;
            let dy = wp.y - rp.y;
            let d2 = dx * dx + dy * dy;
            if d2 < min_d2 {
                min_d2 = d2;
                best_s = rs;
            }
        }
        let dist_cm = min_d2.sqrt();
        if !(350.0..=2_500.0).contains(&dist_cm) {
            continue;
        }
        let early_bias = if best_s < 150_000.0 { 1.25 } else { 1.0 };
        let key = ((wp.x / 400.0).floor() as i32, (wp.y / 400.0).floor() as i32);
        let entry = cells.entry(key).or_insert((0.0, Vec3::ZERO, 0));
        entry.0 += mud_val * early_bias;
        entry.1 += wp;
        entry.2 += 1;
    }
}

fn is_terrain_mesh(ue_path: &str, name: &str) -> bool {
    let low = format!("{ue_path} {name}").to_ascii_lowercase();
    low.contains("terrain_") || low.contains("terrain")
}

fn is_road_mesh(ue_path: &str, name: &str) -> bool {
    let low = format!("{ue_path} {name}").to_ascii_lowercase();
    low.contains("/road/") || low.contains("road") || low.contains("prm_r_")
}

fn transform_aabb(local: Aabb, xf: Mat4) -> Aabb {
    if !local.is_valid() {
        return Aabb::EMPTY;
    }
    let mut out = Aabb::EMPTY;
    for sx in [local.min.x, local.max.x] {
        for sy in [local.min.y, local.max.y] {
            for sz in [local.min.z, local.max.z] {
                out.include_point(xf.transform_point3(Vec3::new(sx, sy, sz)));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// BakedData Physics Collision Wireframe & Route Centerline Overlay
// ---------------------------------------------------------------------------

fn load_baked_data_overlay(
    content_root: &Path,
    scene_bounds: Aabb,
) -> (Vec<WireVertex>, Vec<Vec3>, Aabb) {
    let Some(baked_uexp) = find_baked_data_uexp(content_root) else {
        return (Vec::new(), Vec::new(), Aabb::EMPTY);
    };
    let Ok(raw) = fs::read(&baked_uexp) else {
        return (Vec::new(), Vec::new(), Aabb::EMPTY);
    };
    let Ok(baked) = BakedDataUexp::parse(&raw) else {
        eprintln!(
            "[stage-preview] warn: failed to parse BakedData {}",
            baked_uexp.display()
        );
        return (Vec::new(), Vec::new(), Aabb::EMPTY);
    };

    let (scale_to_cm, y_sign) = infer_baked_mesh_frame(&baked.meshes, scene_bounds);
    let mut lines: Vec<WireVertex> = Vec::new();
    let mut road_bounds = Aabb::EMPTY;

    let total_tris: usize = baked
        .meshes
        .iter()
        .map(MeshColliderData::triangle_count)
        .sum();
    let tri_stride = ((total_tris * 3) / MAX_PHYSICS_LINE_SEGMENTS.max(1)).max(1);

    for mesh in &baked.meshes {
        append_baked_mesh_wireframe(
            mesh,
            scale_to_cm,
            y_sign,
            tri_stride,
            &mut lines,
            &mut road_bounds,
        );
    }
    for simple in &baked.simple_colliders {
        append_simple_collider_wireframe(simple, &mut lines);
    }

    let route_cm = extract_route_spline_cm(&baked);
    if route_cm.len() >= 2 {
        append_route_centerline_overlay(&route_cm, &mut lines);
    }

    (lines, route_cm, road_bounds)
}

fn find_baked_data_uexp(content_root: &Path) -> Option<PathBuf> {
    let env_dir = content_root.join("Environments");
    if !env_dir.is_dir() {
        return None;
    }
    WalkDir::new(env_dir)
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file())
        .map(walkdir::DirEntry::into_path)
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("DA_") && n.ends_with("BakedData.uexp"))
        })
}

fn infer_baked_mesh_frame(meshes: &[MeshColliderData], scene_bounds: Aabb) -> (f32, f32) {
    let mut raw_bounds = Aabb::EMPTY;
    for m in meshes.iter().take(64) {
        for chunk in m.positions.as_chunks::<3>().0.iter().step_by(8) {
            raw_bounds.include_point(Vec3::new(chunk[0], chunk[2], chunk[1]));
        }
    }
    if !raw_bounds.is_valid() {
        return (100.0, 1.0);
    }
    let raw_span = raw_bounds.size().x.max(raw_bounds.size().y);
    let scene_span = scene_bounds.size().x.max(scene_bounds.size().y);
    let scale_to_cm =
        if (scene_bounds.is_valid() && scene_span > 10_000.0 && raw_span < scene_span * 0.1)
            || raw_span < 15_000.0
        {
            100.0
        } else {
            1.0
        };

    let y_sign = if scene_bounds.is_valid() {
        let sc = scene_bounds.center();
        let rc = raw_bounds.center() * scale_to_cm;
        let err_pos = (rc.y - sc.y).abs();
        let err_neg = (-rc.y - sc.y).abs();
        if err_neg + 1_000.0 < err_pos {
            -1.0
        } else {
            1.0
        }
    } else {
        1.0
    };
    (scale_to_cm, y_sign)
}

fn dm_point_to_ue_cm(dm: [f32; 3], scale_to_cm: f32, y_sign: f32) -> [f32; 3] {
    [
        dm[0] * scale_to_cm,
        dm[2] * scale_to_cm * y_sign,
        dm[1] * scale_to_cm,
    ]
}

fn collision_color(owner_sub_path: &str) -> [f32; 3] {
    let low = owner_sub_path.to_ascii_lowercase();
    if low.contains("road") {
        [0.06, 0.90, 1.0]
    } else if low.contains("wall") || low.contains("extra") || low.contains("barrier") {
        [1.0, 0.36, 0.12]
    } else {
        [0.24, 0.88, 0.36]
    }
}

fn append_baked_mesh_wireframe(
    mesh: &MeshColliderData,
    scale_to_cm: f32,
    y_sign: f32,
    tri_stride: usize,
    out: &mut Vec<WireVertex>,
    road_bounds: &mut Aabb,
) {
    let verts = mesh.positions.as_chunks::<3>().0;
    let nv = verts.len();
    if nv == 0 {
        return;
    }
    let color = collision_color(&mesh.owner_sub_path);
    let is_road = mesh.owner_sub_path.to_ascii_lowercase().contains("road");
    if is_road {
        for &v in verts {
            road_bounds.include_point(Vec3::from_array(dm_point_to_ue_cm(v, scale_to_cm, y_sign)));
        }
    }
    let step = if is_road { 1 } else { tri_stride };

    for tri in mesh.indices.as_chunks::<3>().0.iter().step_by(step) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= nv || i1 >= nv || i2 >= nv {
            continue;
        }
        let p0 = dm_point_to_ue_cm(verts[i0], scale_to_cm, y_sign);
        let p1 = dm_point_to_ue_cm(verts[i1], scale_to_cm, y_sign);
        let p2 = dm_point_to_ue_cm(verts[i2], scale_to_cm, y_sign);
        push_line(out, p0, p1, color);
        push_line(out, p1, p2, color);
        push_line(out, p2, p0, color);
    }
}

fn append_simple_collider_wireframe(
    simple: &SimpleColliderAggregatedData,
    out: &mut Vec<WireVertex>,
) {
    let color = [1.0, 0.22, 0.45];
    for b in &simple.boxes {
        let c = DVec3::from_array(b.center);
        let rot = UeRotator {
            pitch: b.rotation[0],
            yaw: b.rotation[1],
            roll: b.rotation[2],
        }
        .to_ue_matrix();
        let hx = rot.x_axis * f64::from(b.x * 0.5);
        let hy = rot.y_axis * f64::from(b.y * 0.5);
        let hz = rot.z_axis * f64::from(b.z * 0.5);
        let corners: [[f32; 3]; 8] = [
            dvec3_arr(c - hx - hy - hz),
            dvec3_arr(c + hx - hy - hz),
            dvec3_arr(c + hx + hy - hz),
            dvec3_arr(c - hx + hy - hz),
            dvec3_arr(c - hx - hy + hz),
            dvec3_arr(c + hx - hy + hz),
            dvec3_arr(c + hx + hy + hz),
            dvec3_arr(c - hx + hy + hz),
        ];
        for (a, b_idx) in [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ] {
            push_line(out, corners[a], corners[b_idx], color);
        }
    }
    for cap in &simple.capsules {
        let c = DVec3::from_array(cap.center);
        let r = f64::from(cap.radius);
        let hh = f64::from(cap.length * 0.5 + cap.radius);
        let bot = dvec3_arr(c - DVec3::new(0.0, 0.0, hh));
        let top = dvec3_arr(c + DVec3::new(0.0, 0.0, hh));
        push_line(out, bot, top, color);
        let x0 = dvec3_arr(c - DVec3::new(r, 0.0, 0.0));
        let x1 = dvec3_arr(c + DVec3::new(r, 0.0, 0.0));
        let y0 = dvec3_arr(c - DVec3::new(0.0, r, 0.0));
        let y1 = dvec3_arr(c + DVec3::new(0.0, r, 0.0));
        push_line(out, x0, x1, color);
        push_line(out, y0, y1, color);
    }
}

fn dvec3_arr(v: DVec3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

fn extract_route_spline_cm(baked: &BakedDataUexp) -> Vec<Vec3> {
    let Some(spline) = baked.splines.first() else {
        return Vec::new();
    };
    spline
        .base_spline_data
        .points
        .iter()
        .map(|pt| Vec3::new(pt.point[0] as f32, pt.point[1] as f32, pt.point[2] as f32))
        .collect()
}

fn append_route_centerline_overlay(route_cm: &[Vec3], out: &mut Vec<WireVertex>) {
    let gold = [1.0, 0.86, 0.12];
    let lift = Vec3::new(0.0, 0.0, 140.0);
    for pair in route_cm.windows(2) {
        let a = pair[0] + lift;
        let b = pair[1] + lift;
        push_line(out, a.to_array(), b.to_array(), gold);
    }
    for (i, &p) in route_cm.iter().enumerate() {
        if i % 25 == 0 {
            let base = p.to_array();
            let top = (p + Vec3::new(0.0, 0.0, 320.0)).to_array();
            push_line(out, base, top, [1.0, 0.96, 0.50]);
        }
    }
}

#[inline]
fn push_line(out: &mut Vec<WireVertex>, a: [f32; 3], b: [f32; 3], color: [f32; 3]) {
    out.push([a[0], a[1], a[2], color[0], color[1], color[2]]);
    out.push([b[0], b[1], b[2], color[0], color[1], color[2]]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use acr_builder::bakeddata::MeshColliderTransform;
    use ue_asset::static_mesh::{
        BodySetupAggGeom, MaterialImportClass, StaticMeshLodBuilder, StaticMeshMaterialRef,
    };

    #[test]
    fn ue_transform_and_hism_matrix_match_ue_conventions() {
        let m = compose_ue_transform([100.0, -200.0, 50.0], [0.0, 90.0, 0.0], [2.0, 3.0, 4.0]);
        let p_x = m.transform_point3(Vec3::X);
        assert!((p_x - Vec3::new(100.0, -198.0, 50.0)).length() < 1e-4);
        let p_z = m.transform_point3(Vec3::Z);
        assert!((p_z - Vec3::new(100.0, -200.0, 54.0)).length() < 1e-4);

        let hism_raw: [f64; 16] = [
            0.0, 2.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 500.0, -300.0, 25.0, 1.0,
        ];
        let hm = ue_fmatrix44d_to_glam(&hism_raw);
        let hp = hm.transform_point3(Vec3::new(1.0, 0.0, 1.0));
        assert!((hp - Vec3::new(500.0, -298.0, 27.0)).length() < 1e-4);
    }

    #[test]
    fn dm_baked_mesh_frame_detects_meter_scale() {
        let mesh = MeshColliderData {
            transform: MeshColliderTransform::default(),
            positions: vec![-500.0, 10.0, -300.0, 500.0, 25.0, 300.0, 0.0, 15.0, 0.0],
            colors: vec![1.0; 12],
            indices: vec![0, 1, 2],
            phys_material_import: -3,
            owner_package_name: (0, 0),
            owner_asset_name: (1, 0),
            owner_sub_path: "PersistentLevel.Road000".to_string(),
        };
        let scene_bounds = Aabb {
            min: Vec3::new(-60_000.0, -40_000.0, 0.0),
            max: Vec3::new(60_000.0, 40_000.0, 5_000.0),
        };
        let (scale, y_sign) = infer_baked_mesh_frame(&[mesh], scene_bounds);
        assert!((scale - 100.0).abs() < 1e-6);
        assert!((y_sign - 1.0).abs() < 1e-6);
    }

    #[test]
    fn multi_section_static_mesh_resolves_distinct_slot_materials() {
        let mut lb = StaticMeshLodBuilder::new(1);
        let a = lb.add_vertex(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0],
        );
        let b = lb.add_vertex(
            [100.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0],
        );
        let c = lb.add_vertex(
            [0.0, -100.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0],
        );
        lb.add_triangle(a, b, c);
        lb.add_section(0, 0, 1, true, true);

        let d = lb.add_vertex(
            [0.0, 0.0, 100.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0],
        );
        let e = lb.add_vertex(
            [100.0, 0.0, 100.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0],
        );
        let f = lb.add_vertex(
            [0.0, -100.0, 100.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0],
        );
        lb.add_triangle(d, e, f);
        lb.add_section(1, 3, 1, true, true);

        let sm = StaticMeshAsset::new(
            "/Game/Test/SM_Multi",
            "SM_Multi",
            vec![
                StaticMeshMaterialRef {
                    package_path: "/Game/Test/MI_Slot0".to_string(),
                    asset_name: "MI_Slot0".to_string(),
                    slot_name: "Slot0".to_string(),
                    class_name: MaterialImportClass::MaterialInstanceConstant,
                },
                StaticMeshMaterialRef {
                    package_path: "/Game/Test/MI_Slot1".to_string(),
                    asset_name: "MI_Slot1".to_string(),
                    slot_name: "Slot1".to_string(),
                    class_name: MaterialImportClass::MaterialInstanceConstant,
                },
            ],
            vec![lb.build()],
            BodySetupAggGeom::default(),
        );
        let (uasset, uexp) = sm.to_bytes().unwrap();
        let slots = read_static_mesh_material_slots(&uasset, &uexp, None);
        assert_eq!(slots, vec!["/Game/Test/MI_Slot0", "/Game/Test/MI_Slot1"]);

        let scene_mesh = convert_static_mesh(&sm, &slots).unwrap();
        assert_eq!(scene_mesh.sections.len(), 2);
        assert_eq!(
            scene_mesh.sections[0].default_material_key,
            "/Game/Test/MI_Slot0"
        );
        assert_eq!(
            scene_mesh.sections[1].default_material_key,
            "/Game/Test/MI_Slot1"
        );

        // Verify OverrideMaterials[1] overrides section 1 while leaving section 0 intact.
        let src = MeshSource::LocalAsset(PathBuf::from("SM_Multi.uasset"));
        let mut idx_map = HashMap::new();
        idx_map.insert(src.clone(), 0usize);
        let placements = vec![MeshPlacement {
            source: src,
            mesh_ue_path: "/Game/Test/SM_Multi".to_string(),
            override_materials: vec![None, Some("/Game/Test/MI_Override1".to_string())],
            transforms: vec![Mat4::IDENTITY],
            kind: PlacementKind::StaticActor,
            cast_shadow: true,
        }];
        let assembled = assemble_draw_groups(&placements, &[scene_mesh], &idx_map);
        assert_eq!(assembled.draw_groups.len(), 2);
        assert!(
            assembled
                .material_keys
                .contains(&"/Game/Test/MI_Slot0".to_string())
        );
        assert!(
            assembled
                .material_keys
                .contains(&"/Game/Test/MI_Override1".to_string())
        );
        assert!(
            !assembled
                .material_keys
                .contains(&"/Game/Test/MI_Slot1".to_string())
        );
    }

    #[test]
    fn multi_lod_and_vertex_colored_static_mesh_loads_lod0_cleanly() {
        // Build a 2-LOD mesh with populated FColorVertexBuffer (BGRA road shader weights).
        let mut lod0 = StaticMeshLodBuilder::new(1);
        let v0 = lod0.add_vertex_colored(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0],
            [12, 48, 210, 255],
        );
        let v1 = lod0.add_vertex_colored(
            [400.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0],
            [20, 64, 180, 255],
        );
        let v2 = lod0.add_vertex_colored(
            [400.0, -400.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0],
            [35, 96, 150, 0],
        );
        let v3 = lod0.add_vertex_colored(
            [0.0, -400.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0],
            [50, 128, 120, 0],
        );
        lod0.add_triangle(v0, v1, v2);
        lod0.add_triangle(v0, v2, v3);
        lod0.add_section(0, 0, 2, true, true);

        let mut lod1 = StaticMeshLodBuilder::new(1);
        let l0 = lod1.add_vertex_colored(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0],
            [12, 48, 210, 255],
        );
        let l1 = lod1.add_vertex_colored(
            [400.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0],
            [20, 64, 180, 255],
        );
        let l2 = lod1.add_vertex_colored(
            [0.0, -400.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0],
            [50, 128, 120, 255],
        );
        lod1.add_triangle(l0, l1, l2);
        lod1.add_section(0, 0, 1, true, true);

        let sm = StaticMeshAsset::new(
            "/Game/Test/SM_ColoredRoad",
            "SM_ColoredRoad",
            vec![StaticMeshMaterialRef {
                package_path: "/Game/Test/MI_MunsterAsphalt1".to_string(),
                asset_name: "MI_MunsterAsphalt1".to_string(),
                slot_name: "Road".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            }],
            vec![lod0.build(), lod1.build()],
            BodySetupAggGeom::default(),
        );
        let (uasset, uexp) = sm.to_bytes().unwrap();
        let reparsed = StaticMeshAsset::from_bytes(&uasset, &uexp).unwrap();
        assert_eq!(reparsed.lods.len(), 2);
        assert_eq!(reparsed.lods[0].colors.len(), 4);

        let slots = read_static_mesh_material_slots(&uasset, &uexp, None);
        let scene_mesh = convert_static_mesh(&reparsed, &slots).unwrap();
        // Always renders LOD 0 (4 vertices, 2 triangles = 6 indices) and carries FColor BGRA -> RGBA.
        assert_eq!(scene_mesh.vertices.len(), 4);
        assert_eq!(scene_mesh.indices.len(), 6);
        assert!(scene_mesh.local_bounds.is_valid());
        assert!(scene_mesh.has_verge_feather);
        // Vertex 0 BGRA = [12, 48, 210, 255] -> vc_r=210/255, vc_g=48/255, vc_b=12/255, vc_a=1.0
        assert!((scene_mesh.vertices[0][12] - 210.0 / 255.0).abs() < 1e-4);
        assert!((scene_mesh.vertices[0][13] - 48.0 / 255.0).abs() < 1e-4);
        assert!((scene_mesh.vertices[0][14] - 12.0 / 255.0).abs() < 1e-4);
        assert!((scene_mesh.vertices[0][15] - 1.0).abs() < 1e-5);
        assert!(scene_mesh.vertices[2][15].abs() < 1e-5);

        // Real official ACR 0.7 3-LOD vertex-colored road mesh oracle (if donor cache exists).
        let official_road = Path::new(
            "../../work/acr/acr07-donors/acr/Content/Environments/AlsaceS2Munster/GeneratedSplits/SM_AlsaceS2MunsterTrack0709_Road_0.uasset",
        );
        if official_road.is_file() {
            let loaded = load_local_static_mesh(official_road, None)
                .expect("official 3-LOD vertex-colored road mesh should load cleanly");
            assert!(loaded.vertices.len() >= 100);
            assert!(loaded.indices.len() >= 300);
            assert!(!loaded.sections.is_empty());
            assert!(loaded.local_bounds.is_valid());
        }
    }

    #[test]
    fn fname_number_suffix_formats_numbered_assets() {
        let header = UAssetHeader {
            folder_name: "/Game/Test".to_string(),
            package_flags: 0,
            names: vec!["SM_Terrain_0".to_string(), "MI_Road".to_string()],
            names_referenced_from_export_data_count: 2,
            imports: Vec::new(),
            exports: Vec::new(),
            preload_dependencies: Vec::new(),
            data_resources: Vec::new(),
            trailing_null_bytes: 0,
        };
        assert_eq!(
            format_fname(&header, (0, 1)).as_deref(),
            Some("SM_Terrain_0_0")
        );
        assert_eq!(
            format_fname(&header, (0, 11)).as_deref(),
            Some("SM_Terrain_0_10")
        );
        assert_eq!(format_fname(&header, (1, 0)).as_deref(), Some("MI_Road"));
    }

    #[test]
    fn height_fog_altitude_amplification_catches_fog_soup_regression() {
        // Broken Wales donor altitude (+295 m above Z=0 floor) -> ~8.9x milky fog soup!
        let broken_fog = HeightFogInfo {
            z_cm: 29_496.74,
            fog_density: 0.002_16,
            fog_height_falloff: 0.007_4,
            start_distance_cm: 0.0,
            max_opacity: 0.90,
            from_umap: true,
        };
        let amp_broken = broken_fog.density_multiplier_at_z_cm(0.0);
        assert!(
            (amp_broken - 8.87).abs() < 0.2,
            "expected ~8.87x fog soup when HeightFog.Z=+295m above Z=0, got {amp_broken}"
        );

        // Fixed official ACR altitude (-68 m below Z=0 floor) -> ~0.60x crisp contrast!
        let fixed_fog = HeightFogInfo::default_for_stage_floor(0.0);
        let amp_fixed = fixed_fog.density_multiplier_at_z_cm(0.0);
        assert!(
            (amp_fixed - 0.605).abs() < 0.05,
            "expected ~0.605x density at -68m below floor, got {amp_fixed}"
        );
        assert!(amp_broken > amp_fixed * 12.0);
    }

    #[test]
    fn road_slab_junctions_and_mud_patch_finder_locate_exact_targets() {
        let slab_a = Aabb {
            min: Vec3::new(0.0, -300.0, 195.0),
            max: Vec3::new(5_000.0, 300.0, 210.0),
        };
        let slab_b = Aabb {
            min: Vec3::new(4_950.0, -300.0, 194.0),
            max: Vec3::new(10_000.0, 300.0, 208.0),
        };
        let slab_far = Aabb {
            min: Vec3::new(30_000.0, 10_000.0, 200.0),
            max: Vec3::new(35_000.0, 10_600.0, 210.0),
        };
        let juncs = collect_road_slab_junctions(&[slab_a, slab_b, slab_far]);
        assert_eq!(juncs.len(), 1);
        assert!((juncs[0].x - 4_975.0).abs() < 5.0);

        // Construct a terrain tile with a MUD_GRASS_01 patch in channel G at (4000, 900, 200)
        let route: Vec<Vec3> = (0..20)
            .map(|i| Vec3::new(i as f32 * 500.0, 0.0, 200.0))
            .collect();
        let mut verts = Vec::new();
        for ix in 0..8 {
            for iy in 0..8 {
                let x = 2_000.0 + ix as f32 * 400.0;
                let y = 400.0 + iy as f32 * 200.0;
                // Patch around x=4000, y=900 uses G=1.0 (layer 1 = MUD_GRASS_01)
                let is_mud = (x - 4_000.0).abs() <= 450.0 && (y - 900.0).abs() <= 250.0;
                let vc_g = if is_mud { 1.0 } else { 0.0 };
                verts.push([
                    x, y, 200.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, vc_g, 0.0, 0.0,
                ]);
            }
        }
        let mesh = SceneMesh {
            name: "SM_Terrain_0_0".to_string(),
            vertices: verts,
            indices: vec![0, 1, 2],
            sections: vec![SceneSection {
                first_index: 0,
                index_count: 3,
                default_material_key: "MI_Terrain".to_string(),
            }],
            local_bounds: Aabb {
                min: Vec3::new(2_000.0, 400.0, 200.0),
                max: Vec3::new(5_000.0, 2_000.0, 200.0),
            },
            has_verge_feather: false,
        };
        let mut layered = crate::supernova::LayeredMaterialData::default();
        layered.layers[0].source_name = "T_GRASS_01_C".to_string();
        layered.layers[1].source_name = "T_MUD_GRASS_01_C".to_string();
        let mat = MaterialData {
            key: "MI_Terrain".to_string(),
            diffuse_rgba: vec![128, 128, 128, 255],
            width: 1,
            height: 1,
            normal_rgba: None,
            normal_width: 1,
            normal_height: 1,
            normal_strength: 1.0,
            emissive_rgba: None,
            emissive_width: 1,
            emissive_height: 1,
            emissive_color: [0.0; 3],
            is_srgb: true,
            base_color_tint: [1.0; 4],
            roughness: 0.85,
            metallic: 0.0,
            blend: crate::materials::SurfaceBlend::OpaqueSingleSided,
            surface_profile: SurfaceProfile::ServiceParkTerrain,
            layered: Some(Box::new(layered)),
            is_fallback: false,
        };
        let groups = vec![DrawGroup {
            mesh_idx: 0,
            section_idx: 0,
            material_idx: 0,
            cast_shadow: true,
            instances: vec![Mat4::IDENTITY.to_cols_array()],
        }];
        let patch = find_mud_patch_near_route(&route, &[mesh], &groups, &[mat])
            .expect("should auto-detect mud patch near spline");
        assert!(
            (patch.x - 4_000.0).abs() < 600.0 && (patch.y - 900.0).abs() < 400.0,
            "mud patch should center near (4000, 900), got {patch:?}"
        );
    }
}
