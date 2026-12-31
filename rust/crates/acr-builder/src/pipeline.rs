use anyhow::{Context, Result, bail};
use glam::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use stage_core::config::{STAGE_PREFIX, resolve_road_tile_resolution};
use stage_core::{InstallsConfig, MemoryBudget, StageBuildConfig, WorkerBudget};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use ue_asset::Usmap;
use ue_asset::material::{TextureCloneRequest, WaterSurfaceCloneRequest};
use ue_asset::package::{UAssetHeader, verify_package_identity};
use ue_asset::static_mesh::{
    BodySetupAggGeom, MaterialImportClass, StaticMeshAsset, StaticMeshLodBuilder,
    StaticMeshMaterialRef,
};
use ue_asset::svt::BakedSvt;
use ue_asset::texture2d::{
    MipStorage, PixelFormat, Texture2DAsset, Texture2DMip, build_bc1_mip_chain,
    encode_rgba_to_bc3_with_source_alpha,
};
use ue_asset::umap::{
    BakedDmLightingSpec, CrowdPropType, DEFAULT_LIMBO_PLANE_Z_CM, LIMBO_PLANE_PHYSMAT_NAME,
    UmapBuilder,
};
use ue_iostore::{
    CompressOptions, IoStoreToc, VerifyMode, compress_container_with_progress, needs_repack,
};
use wrcg_formats::WrcgFs;
use wrcg_formats::npy::{NpyArray, NpyDType, read_npy, read_npz};
use wrcg_formats::plm::read_plm;
use wrcg_formats::prm::read_prm;
use wrcg_formats::ptx::{PtxFormat, decode_surface_rgba8, read_ptx};
use wrcg_formats::route::{RoutePoint, read_route_csv};
#[cfg(test)]
use wrcg_formats::stage_extract::extract_stage_from_wrcg;
use wrcg_formats::stage_extract::{
    PrmSourceKind, StageSourceIr, extract_stage_from_wrcg_with_stage_mask,
};
use wrcg_formats::terrain_extract::{ExtractedTerrain, extract_terrain_from_wrcg};

use crate::atmosphere::{
    EnvLitEntityType, StageAtmospherePlan, WeatherOcclusionVolumeSpec, build_stage_atmosphere_plan,
    generate_night_lamps,
};
use crate::bakeddata::{AcrRegion, BakedCollisionBuilder, wrcg_surface_to_regional_physmat};
use crate::cameras::{ReplayCamera, plan_replay_cameras, stamp_obstacles_into_occlusion_grid};
use crate::crowd_07::{
    CrowdRegion, CrowdTerrainGrid, PropObstacleObb, StageCrowdPlan,
    plan_stage_crowds_with_spectators_and_obstacles, snap_crowd_plan_to_surface,
};
use crate::datatable::{
    AI_TRACK_VARIANTS_CARS_DATA_REL_PATH, AI_TRACK_VARIANTS_CARS_DATA_STEM, AiTargetTimesSpec,
    BinaryMenuTables, BinaryStageMenuEntry, BinaryStageMenuExtras, LOADING_SCREEN_REL_DATA_PATH,
    MENU_MAIN_REL_DATA_PATH, MENU_TABLE_STEMS, STOCK_GENERIC_LOCATION_LOGO_PATH,
    StageLoadingScreenSpec, StageLocationSpec, StageTrackMetadataSpec, StageUiTexturesSpec,
    read_binary_loading_screen_table, read_binary_menu_tables,
    register_stage_in_binary_menu_with_extras, resolve_stock_country_row,
    stage_loading_screen_texture_path, table_stem, verify_binary_menu_integrity,
    wrcg_location_row_name, write_binary_loading_screen_table, write_binary_menu_tables,
};
use crate::deploy::{
    DeployOptions, DeployStageSpec, deploy_stage_and_menu_with_game_wait_cb,
    filter_managed_menu_tables, is_managed_menu_stem, merge_binary_loading_screen,
    merge_binary_menu_tables,
};
use crate::dm_gi_bake::{
    DmBiome, DmBiomeLightingPreset, DmCanopyPrimitive, DmGiBakeConfig, DmGiBakeInput,
    DmHeightfieldView, bake_dm_gi,
};
use crate::foliage_07::{
    FarForestRequest, FoliageInstance, FoliageRegion, GRASS_PRIORITY_ROAD_DIST_M,
    GRASS_PRIORITY_ROUTE_DIST_M, GroundcoverClass, GroundcoverLayerFlags,
    GroundcoverRockColliderBatch, GroupedColliderContext, MAX_TOTAL_GRASS_INSTANCES,
    ROAD_GRAVEL_SAFETY_MARGIN_M, ROAD_SAFETY_MARGIN_M, RoadClearanceField, SPLAT_GRASS_BUDGET,
    SPLAT_GRASS_CELL_M, SPLAT_GRASS_MAX_DIST_M, SplatGrassGrid, SplatGrassOptions,
    StageFoliagePlan, TREE_TRUNK_MAX_ROAD_DIST_M, TREE_TRUNK_MAX_ROUTE_DIST_CM, TerrainLayerGrid,
    TreeTrunkCapsuleBatch, build_cloth_fence_rock_obstacles,
    build_road_clearance_field_with_extra_roads, cap_total_grass_instances,
    cap_total_grass_instances_prioritized_with_verge, extract_grouped_groundcover_rock_colliders,
    extract_grouped_tree_trunk_capsules, foliage_instance_matrix_on_slope,
    generate_far_backdrop_mesh_forest_instances, generate_far_forest_instances_with_obstacles,
    generate_splat_grass_with_options, generate_splat_groundcover_extras_with_options,
    is_grass_groundcover_species, is_groundcover_extra_species, is_shrub_or_herbaceous_species,
    partition_stage_foliage, regional_groundcover_by_hash, regional_groundcover_def,
    regional_groundcover_roster, regional_rvt_assets, regional_tree_mesh, route_distance_grid,
    stock_tree_crown_radius_m, stock_tree_height_scale_factor,
    uses_non_med_gravel_shoulder_clearance,
};
use crate::hism::{HismBuiltData, HismClusterBuilder, MeshBounds};
use crate::pacenotes::{
    PacenoteBuildOptions, PacenoteEmitRequest, emit_stage_pacenotes_datatable_for_route,
};
use crate::pipeline_07::{
    WorldPartitionComposeInput, bake_and_write_stage_svt, compose_world_partition_stage,
    compute_stage_endpoints_cm, downsample_rgba8_to_max_dim, stock_foliage_mesh_bounds_cm,
    transcode_ior_ptx_to_orm_mips, write_orm_texture_asset,
};
use crate::pipeline_pkg::{
    CookedStageUiTextures, DmGiEmitInput, ExtractedTerrainCookInput, IrCollisionInput,
    IrTextureCookInput, NativeFloraCookInput, PrmIrCookInput, PwsGrassPlacement,
    StageTerrainSurfaceTextures, TerrainCollisionCorridor, VegetationZFilter,
    add_ir_prm_collision_and_build_road_slab, add_ir_prop_colliders_with_road_slab,
    collect_curb_footprint_tris, collect_extracted_terrain_collision_with_layers,
    collect_inclined_wall_obbs, collect_river_footprint_tris, collect_roadside_cliff_aabbs,
    collect_static_curb_footprint_tris, collect_static_tunnel_portal_tris,
    collect_static_wall_footprint_tris, collect_wall_footprint_tris, compute_route_shift,
    compute_stage_pws_terrain_mean_linear_rgb, cook_extracted_terrain_pass, cook_ir_prm_meshes,
    cook_ir_textures_from_pkg, cook_native_flora_meshes, cook_stage_ui_textures,
    emit_baked_dm_gi_packages, extract_foliage_from_ir_props, extract_vegetation_from_pws,
    filter_ir_to_active_stage_corridor, filter_tree_trunk_batches_off_road,
    find_stage_inventory_entry, is_native_dryplant_species, point_to_segment_dist_sq_2d,
    resolve_prm_road_physmat, resolve_stage_config_or_direct,
};
use crate::progress::{ExportPhase, ExportProgressEvent, PhaseCounter, ProgressReporter};
use crate::prop_cook::{
    CookedNativeFloraMesh, CookedTextureLookup, DonorArchetype, DonorClonerPool, PropCookInput,
    PropCookOutput, cook_ir_props_and_decals, has_any_token,
    is_excluded_unanimated_or_floating_prop, is_wet_stage, wrcg_transform_to_ue_trs,
};
use crate::spawn_anchors::{
    LIMBO_PLANE_HALF_EXTENT_M, ResolvedStageAnchors, add_limbo_plane_collision,
    resolve_stage_anchors,
};
use crate::terrain::{
    PrmJunctionConformer, RoadShoulderConformer, TerrainSurfaceSampler, TerrainTile, WorldTri,
    bake_terrain_tiles, build_bc5_normal_mip_chain, linear_to_srgb, srgb_to_linear, tone_snow_rgb,
};

#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub slug: String,
    pub workers: usize,
    pub install: bool,
    pub keep_wrcg: bool,
    /// Optional CLI override (`--road-tile-res`) for baked road-tile albedo resolution.
    pub road_tile_resolution: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StageTimings {
    pub plm_ms: f64,
    pub route_ms: f64,
    #[serde(default)]
    pub terrain_extract_ms: f64,
    pub textures_ms: f64,
    pub terrain_ms: f64,
    pub prm_meshes_ms: f64,
    pub baked_data_ms: f64,
    #[serde(default)]
    pub dm_gi_ms: f64,
    pub hism_ms: f64,
    pub cameras_ms: f64,
    pub level_ms: f64,
    pub verify_ms: f64,
    pub iostore_pack_ms: f64,
    #[serde(default)]
    pub pack_retoc_ms: f64,
    #[serde(default)]
    pub compress_ms: f64,
    #[serde(default)]
    pub deploy_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportSummary {
    pub slug: String,
    pub stage_name: String,
    #[serde(default)]
    pub shift_m: [f32; 3],
    pub terrain_tiles: usize,
    #[serde(default)]
    pub road_tile_resolution: u32,
    #[serde(default)]
    pub road_tiles: usize,
    pub replay_cameras: usize,
    pub route_samples: usize,
    #[serde(default)]
    pub plm_nodes: usize,
    #[serde(default)]
    pub plm_meshes: usize,
    #[serde(default)]
    pub plm_splines: usize,
    #[serde(default)]
    pub prm_meshes_cooked: usize,
    #[serde(default)]
    pub props_cooked: usize,
    #[serde(default)]
    pub prop_actors_placed: usize,
    #[serde(default)]
    pub terrain_albedo_tiles_baked: usize,
    #[serde(default)]
    pub textures_cooked: usize,
    #[serde(default)]
    pub materials_cloned: usize,
    #[serde(default)]
    pub baked_collision_meshes: usize,
    #[serde(default)]
    pub baked_collision_triangles: usize,
    #[serde(default)]
    pub hism_groups: usize,
    #[serde(default)]
    pub hism_instances: usize,
    #[serde(default)]
    pub hism_cluster_nodes: usize,
    #[serde(default)]
    pub level_actors_written: usize,
    #[serde(default)]
    pub wp_cells: usize,
    #[serde(default)]
    pub pbr_orm_textures: usize,
    #[serde(default)]
    pub svt_mips: usize,
    #[serde(default)]
    pub reflection_captures: usize,
    #[serde(default)]
    pub simple_colliders: usize,
    #[serde(default)]
    pub grass_containers: usize,
    #[serde(default)]
    pub grass_hism_instances: usize,
    #[serde(default)]
    pub near_tree_hism_instances: usize,
    #[serde(default)]
    pub far_tree_hism_instances: usize,
    #[serde(default)]
    pub rvt_volumes: usize,
    #[serde(default)]
    pub crowd_spawners: usize,
    #[serde(default)]
    pub crowd_spectators: usize,
    #[serde(default)]
    pub crowd_chair_props: usize,
    #[serde(default)]
    pub crowd_smoke_props: usize,
    #[serde(default)]
    pub pacenotes_emitted: usize,
    #[serde(default)]
    pub lights_emitted: usize,
    #[serde(default)]
    pub legacy_assets_verified: usize,
    #[serde(default)]
    pub iostore_chunks: u32,
    #[serde(default)]
    pub iostore_blocks: u32,
    #[serde(default)]
    pub iostore_utoc_path: Option<PathBuf>,
    #[serde(default)]
    pub timings: StageTimings,
    pub elapsed_secs: f64,
    pub output_dir: PathBuf,
}

#[derive(Debug, Clone)]
pub struct CookedHismGroup {
    pub key: String,
    pub species: String,
    pub mesh_index: i32,
    pub built: HismBuiltData,
    pub extras_bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub(crate) struct CookedTextureInfo {
    pub(crate) package_path: String,
    pub(crate) object_name: String,
    pub(crate) is_diffuse: bool,
    pub(crate) is_normal: bool,
    pub(crate) is_orm: bool,
    pub(crate) source_vpath: Option<String>,
}

#[derive(Debug, Deserialize)]
struct VegInstancesFile {
    #[serde(default)]
    instances: Vec<VegInstanceRow>,
}

#[derive(Debug, Deserialize)]
struct VegInstanceRow {
    species: String,
    #[serde(default)]
    mesh: i32,
    x: f64,
    y: f64,
    z: f64,
    #[serde(default)]
    yaw_deg: f64,
    #[serde(default = "default_one_f64")]
    scale: f64,
}

fn default_one_f64() -> f64 {
    1.0
}

type HismRawGroup = ((String, i32), Vec<[f64; 16]>);
pub(crate) type PlacedActorEntry = (String, String, String, [f64; 3]);

struct StageContentCookOutput {
    textures_cooked: usize,
    pbr_orm_textures: usize,
    materials_cloned: usize,
    terrain_mat_pkg: String,
    terrain_mat_obj: String,
    road_mat_pkg: String,
    road_mat_obj: String,
    road_tile_resolution: u32,
    road_tiles: usize,
    baked_tiles: Vec<TerrainTile>,
    terrain_actors: Vec<PlacedActorEntry>,
    cooked_prm_actors: Vec<PlacedActorEntry>,
    has_per_section_prm_mats: bool,
    prop_actors: Vec<ue_asset::umap::StaticMeshActorSpec>,
    physics_actors: Vec<ue_asset::umap::PhysicsActorSpec>,
    physics_support_actor: Option<(String, String, String)>,
    decal_actors: Vec<ue_asset::umap::DecalActorSpec>,
    props_cooked: usize,
    terrain_albedo_tiles_baked: usize,
    baked_collision_meshes: usize,
    baked_collision_triangles: usize,
    simple_colliders: usize,
    hism_groups_built: Vec<CookedHismGroup>,
    native_flora_meshes: HashMap<String, CookedNativeFloraMesh>,
    birch_white_bark_mat: Option<(String, String)>,
    foliage_plan: StageFoliagePlan,
    atmosphere: StageAtmospherePlan,
    crowd_plan: StageCrowdPlan,
    baked_svt: Option<BakedSvt>,
    baked_dm_lighting: Option<BakedDmLightingSpec>,
    surface_sampler: Option<TerrainSurfaceSampler>,
    replay_cameras: Vec<ReplayCamera>,
    resolved_anchors: Option<ResolvedStageAnchors>,
    rvt_volumes: usize,
}

/// Orchestrate a pure-Rust stage build using Rayon workers and direct binary UE 5.6 serialization
/// (zero Python, zero `.NET`, zero intermediate PNG/JSON asset dumps).
fn resolve_and_log_road_tile_resolution(opts: &ExportOptions, stage_cfg: &StageBuildConfig) -> u32 {
    let resolved =
        resolve_road_tile_resolution(opts.road_tile_resolution, stage_cfg.road_tile_resolution);
    eprintln!(
        "[rust-exporter] road tile resolution: {resolved} (CLI override: {}, config: {:?})",
        opts.road_tile_resolution
            .map_or_else(|| "none".to_string(), |v| v.to_string()),
        stage_cfg.road_tile_resolution
    );
    resolved
}

pub fn run_stage_export(root: &Path, opts: &ExportOptions) -> Result<ExportSummary> {
    run_stage_export_with_progress(root, opts, &|_| {})
}

struct ExtractedStageRoute {
    stage_ir: Option<StageSourceIr>,
    plm_counts: (usize, usize, usize),
    route: Vec<RoutePoint>,
    shift_m: [f32; 3],
}

fn extract_stage_ir_and_route(
    root: &Path,
    env: &ExportEnv,
    timings: &mut StageTimings,
) -> Result<ExtractedStageRoute> {
    let t = Instant::now();
    let stage_ir = extract_stage_ir_or_fallback(env)?;
    let plm_counts = if let Some(ref ir) = stage_ir {
        (
            ir.plm_node_count,
            ir.prm_assets.len() + ir.prop_instances.len(),
            usize::from(!ir.route_centerline.is_empty()),
        )
    } else {
        parse_stage_plm_counts(root, &env.stage_cfg)?
    };
    timings.plm_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let (route, shift_m) = resolve_stage_route(stage_ir.as_ref(), env.wrcg_stage_dir.as_deref())?;
    timings.route_ms = t.elapsed().as_secs_f64() * 1000.0;
    Ok(ExtractedStageRoute {
        stage_ir,
        plm_counts,
        route,
        shift_m,
    })
}

struct PreparedWorkspace {
    env: ExportEnv,
    road_tile_resolution: u32,
    out_dir: PathBuf,
    legacy_root: PathBuf,
    content_root: PathBuf,
    env_dir: PathBuf,
    env_ue_base: String,
}

fn prepare_export_workspace(
    root: &Path,
    opts: &ExportOptions,
    progress: &ProgressReporter<'_>,
) -> Result<PreparedWorkspace> {
    progress.begin_phase(ExportPhase::Prepare, 1, ExportPhase::Prepare.label());
    let env = prepare_export_env(root, opts)?;
    let road_tile_resolution = resolve_and_log_road_tile_resolution(opts, &env.stage_cfg);
    let out_dir = root
        .join("work")
        .join("acr")
        .join("rust-builds")
        .join(&opts.slug);
    let legacy_root = out_dir.join("legacy");
    let content_root = legacy_root.join("acr").join("Content");
    let env_dir = content_root.join("Environments").join(&env.stage_cfg.name);
    if legacy_root.is_dir() {
        let _ = stage_core::fs_ops::remove_dir_retry(&legacy_root);
    }
    fs::create_dir_all(&env_dir)?;
    let env_ue_base = format!("/Game/Environments/{}", env.stage_cfg.name);
    progress.finish_phase(ExportPhase::Prepare, 1, ExportPhase::Prepare.label());
    Ok(PreparedWorkspace {
        env,
        road_tile_resolution,
        out_dir,
        legacy_root,
        content_root,
        env_dir,
        env_ue_base,
    })
}

/// Export a WRCG stage into a verified UE 5.6 `IoStore` container (and optionally deploy it),
/// streaming lock-free throttled [`ExportProgressEvent`] updates across all 13 phases.
pub fn run_stage_export_with_progress(
    root: &Path,
    opts: &ExportOptions,
    on_progress: &(dyn Fn(ExportProgressEvent) + Sync),
) -> Result<ExportSummary> {
    let t_total = Instant::now();
    let mut timings = StageTimings::default();
    let progress = ProgressReporter::new(on_progress, opts.install);
    let PreparedWorkspace {
        env,
        road_tile_resolution,
        out_dir,
        legacy_root,
        content_root,
        env_dir,
        env_ue_base,
    } = prepare_export_workspace(root, opts, &progress)?;

    // 0 & 1. Direct-from-.PKG stage extraction (primary path) + Route & stage origin shift
    progress.begin_phase(
        ExportPhase::ExtractTerrain,
        1,
        ExportPhase::ExtractTerrain.label(),
    );
    let ExtractedStageRoute {
        stage_ir,
        plm_counts: (plm_nodes, plm_meshes, plm_splines),
        route,
        shift_m,
    } = extract_stage_ir_and_route(root, &env, &mut timings)?;

    // 2..6. PBR/ORM, SVT, Terrain, PRM, Foliage 0.7, 6-Slot BakedData, Atmosphere, Crowds, Cameras
    let (mut cooked, route_side_widths_cm) = cook_stage_content_passes(
        &ContentPassInput {
            pool: &env.pool,
            root,
            wrcg_fs: &env.wrcg_fs,
            wrcg_stage_dir: env.wrcg_stage_dir.as_deref(),
            stage_ir: stage_ir.as_ref(),
            stage_cfg: &env.stage_cfg,
            route: &route,
            shift_m,
            content_root: &content_root,
            env_dir: &env_dir,
            env_ue_base: &env_ue_base,
            road_tile_resolution,
            limbo_plane_z_m: resolve_donor_limbo_plane_z_m(root, &env.usmap)?,
        },
        &mut timings,
        &progress,
    )?;

    // Prune unreferenced materials & textures before level composition & IoStore packing.
    prune_and_log_stage_assets(&env_dir, &env_ue_base, &mut cooked)?;

    // 7. Cook real WRCG loading screen & picker UI textures + compose World Partition level
    let (stage_entry, ui_textures) = cook_ui_textures_for_stage(&env, &env_dir, &env_ue_base)?;
    progress.begin_phase(ExportPhase::Level, 1, ExportPhase::Level.label());
    let t = Instant::now();
    let (level_actors_written, wp_cells, pacenotes_emitted, lights_emitted, crowd_spawners) =
        compose_stage_level_if_donor(&StageLevelComposeCtx {
            root,
            env: &env,
            legacy_root: &legacy_root,
            env_ue_base: &env_ue_base,
            cooked: &cooked,
            stage_ir: stage_ir.as_ref(),
            route: &route,
            route_side_widths_cm: &route_side_widths_cm,
            shift_m,
        })?;
    timings.level_ms = t.elapsed().as_secs_f64() * 1000.0;
    progress.finish_phase(ExportPhase::Level, 1, ExportPhase::Level.label());

    // 8 & 9. Verify emitted packages + Pack IoStore container + optional transactional deploy
    let pack = verify_and_pack_stage(
        &mut VerifyAndPackInput {
            pool: &env.pool,
            root,
            legacy_root: &legacy_root,
            out_dir: &out_dir,
            opts,
            installs: &env.installs,
            usmap: &env.usmap,
            stage_cfg: &env.stage_cfg,
            stage_entry: stage_entry.as_ref(),
            ui_textures: ui_textures.as_ref(),
            route: &route,
            timings: &mut timings,
        },
        &progress,
    )?;

    let summary = assemble_export_summary(&SummaryAssemblyInput {
        slug: &opts.slug,
        stage_name: &env.stage_cfg.name,
        shift_m,
        out_dir: &out_dir,
        route_samples: route.len(),
        plm_counts: (plm_nodes, plm_meshes, plm_splines),
        cooked: &cooked,
        level_actors_written,
        wp_cells,
        pacenotes_emitted,
        lights_emitted,
        crowd_spawners,
        pack,
        timings,
        elapsed_secs: t_total.elapsed().as_secs_f64(),
    });
    stage_core::fs_ops::atomic_write_json(&out_dir.join("summary.json"), &summary)?;
    Ok(summary)
}

fn prune_and_log_stage_assets(
    env_dir: &Path,
    env_ue_base: &str,
    cooked: &mut StageContentCookOutput,
) -> Result<()> {
    let (pruned_mats, pruned_textures) =
        prune_unreferenced_stage_assets(env_dir, env_ue_base, cooked)?;
    if pruned_mats > 0 || pruned_textures > 0 {
        cooked.materials_cloned = cooked.materials_cloned.saturating_sub(pruned_mats);
        cooked.textures_cooked = cooked.textures_cooked.saturating_sub(pruned_textures);
        eprintln!(
            "[rust-exporter] pruned {pruned_mats} unreferenced MICs and {pruned_textures} unreferenced textures"
        );
    }
    Ok(())
}

fn cook_ui_textures_for_stage(
    env: &ExportEnv,
    env_dir: &Path,
    env_ue_base: &str,
) -> Result<(
    Option<wrcg_formats::inventory::WrcgStageEntry>,
    Option<CookedStageUiTextures>,
)> {
    let stage_entry = find_stage_inventory_entry(&env.wrcg_fs, &env.stage_cfg);
    let ui_textures = cook_stage_ui_textures(
        &env.wrcg_fs,
        stage_entry.as_ref(),
        &env.stage_cfg.name,
        env_dir,
        env_ue_base,
    )?;
    Ok((stage_entry, ui_textures))
}

struct StageLevelComposeCtx<'a> {
    root: &'a Path,
    env: &'a ExportEnv,
    legacy_root: &'a Path,
    env_ue_base: &'a str,
    cooked: &'a StageContentCookOutput,
    stage_ir: Option<&'a StageSourceIr>,
    route: &'a [RoutePoint],
    route_side_widths_cm: &'a [[f64; 2]],
    shift_m: [f32; 3],
}

fn compose_stage_level_if_donor(
    ctx: &StageLevelComposeCtx<'_>,
) -> Result<(usize, usize, usize, usize, usize)> {
    let (pacenotes_emitted, pacenote_table_pkg) = if let Some(ir) = ctx.stage_ir {
        emit_stage_pacenotes_datatable_for_route(&PacenoteEmitRequest {
            root: ctx.root,
            legacy_root: ctx.legacy_root,
            stage_name: &ctx.env.stage_cfg.name,
            pacenotes: &ir.pacenotes,
            route: ctx.route,
            shift_m: ctx.shift_m,
            usmap: &ctx.env.usmap,
            options: PacenoteBuildOptions {
                is_snow: is_snow_stage_for_pacenotes(&ctx.env.stage_cfg),
            },
        })?
    } else {
        (0, None)
    };
    let Some(donor_umap) = find_donor_umap(ctx.root) else {
        bail!(
            "Missing stock ACR donor level (.umap/.uexp) under {} \
             (expected WalesS4HafrenSouth.umap or LimboLevel.umap). \
             Ensure bin/retoc/retoc.exe exists and stock ACR is configured.",
            crate::donors::donors_content_root(ctx.root)
                .join("Levels")
                .display()
        );
    };
    let cooked = ctx.cooked;
    let terrain_material_mode =
        if cooked.terrain_albedo_tiles_baked > 0 || cooked.materials_cloned == 0 {
            crate::pipeline_07::ActorMaterialMode::UseMeshStaticMaterials
        } else {
            crate::pipeline_07::ActorMaterialMode::OverrideSingle(
                cooked.terrain_mat_pkg.clone(),
                cooked.terrain_mat_obj.clone(),
            )
        };
    let road_material_mode = if cooked.has_per_section_prm_mats || cooked.materials_cloned == 0 {
        crate::pipeline_07::ActorMaterialMode::UseMeshStaticMaterials
    } else {
        crate::pipeline_07::ActorMaterialMode::OverrideSingle(
            cooked.road_mat_pkg.clone(),
            cooked.road_mat_obj.clone(),
        )
    };
    let plm_lights = ctx.stage_ir.map_or(&[][..], |ir| ir.lights.as_slice());
    let route_side_widths_cm = ctx.route_side_widths_cm;
    let foliage_region = stage_foliage_region(&ctx.env.stage_cfg);
    let is_gravel_surface =
        infer_stage_is_gravel_surface(ctx.stage_ir, &ctx.env.stage_cfg.wrcg_level);
    let (actors, cells, lights_emitted, crowds_emitted) =
        compose_world_partition_stage(&WorldPartitionComposeInput {
            donor_umap_path: &donor_umap,
            usmap: &ctx.env.usmap,
            legacy_root: ctx.legacy_root,
            stage_name: &ctx.env.stage_cfg.name,
            env_ue_base: ctx.env_ue_base,
            terrain_actors: &cooked.terrain_actors,
            prm_actors: &cooked.cooked_prm_actors,
            prop_actors: &cooked.prop_actors,
            physics_actors: &cooked.physics_actors,
            physics_support_actor: cooked.physics_support_actor.as_ref(),
            decal_actors: &cooked.decal_actors,
            terrain_material_mode,
            road_material_mode,
            hism_groups: &cooked.hism_groups_built,
            native_flora_meshes: &cooked.native_flora_meshes,
            birch_white_bark_mat: cooked.birch_white_bark_mat.as_ref(),
            atmosphere: &cooked.atmosphere,
            plm_lights,
            crowd_plan: &cooked.crowd_plan,
            svt: cooked.baked_svt.as_ref(),
            pacenote_table_pkg: pacenote_table_pkg.as_deref(),
            foliage_region,
            is_gravel_surface,
            surface_sampler: cooked.surface_sampler.as_ref(),
            route: ctx.route,
            route_side_widths_cm,
            shift_m: ctx.shift_m,
            replay_cameras: &cooked.replay_cameras,
            resolved_anchors: cooked.resolved_anchors.as_ref(),
            baked_dm_lighting: cooked.baked_dm_lighting.as_ref(),
        })?;
    Ok((
        actors,
        cells,
        pacenotes_emitted,
        lights_emitted,
        crowds_emitted,
    ))
}

/// Determine whether a stage's dominant driving surface is gravel/dirt (for `TrackDustType`)
/// from actual `.PRM` road surface materials/tokens rather than `weather_row` (so tarmac rallies
/// sharing Greece's Mediterranean weather preset — Spain, Corsica, Sanremo — never emit gravel dust).
fn infer_stage_is_gravel_surface(stage_ir: Option<&StageSourceIr>, wrcg_level: &str) -> bool {
    if let Some(ir) = stage_ir {
        let mut gravel_tris = 0usize;
        let mut tarmac_tris = 0usize;
        for asset in &ir.prm_assets {
            if asset.kind == PrmSourceKind::SplineSkinned {
                continue;
            }
            let weight = asset.phys_triangle_count.max(1);
            let is_gravel_mat = asset
                .materials
                .iter()
                .any(|m| m.class == wrcg_formats::material::WrcgMaterialClass::RoadGravel)
                || asset.surface_tokens.iter().any(|t| {
                    let u = t.to_ascii_uppercase();
                    u.contains("GRAVEL")
                        || u.contains("DIRT")
                        || u.contains("MUD")
                        || u.contains("SAND")
                });
            let is_tarmac_mat = asset
                .materials
                .iter()
                .any(|m| m.class == wrcg_formats::material::WrcgMaterialClass::RoadAsphalt)
                || asset.surface_tokens.iter().any(|t| {
                    let u = t.to_ascii_uppercase();
                    u.contains("ASPHALT")
                        || u.contains("TARMAC")
                        || u.contains("CONCRETE")
                        || u.contains("COBBLE")
                });
            if is_gravel_mat && !is_tarmac_mat {
                gravel_tris += weight;
            } else if is_tarmac_mat {
                tarmac_tris += weight;
            }
        }
        if gravel_tris + tarmac_tris > 0 {
            return gravel_tris > tarmac_tris;
        }
    }
    let up = wrcg_level.to_ascii_uppercase();
    up.starts_with("GB_")
        || up.contains("WALES")
        || up.contains("GRAVEL")
        || up.contains("FINLAND")
        || up.contains("GREECE")
        || up.contains("KENYA")
        || up.contains("PORTUGAL")
        || up.contains("SARDEGNA")
        || up.contains("ESTONIA")
        || up.contains("MEXICO")
        || up.contains("ARGENTINA")
        || up.contains("CHILE")
        || up.contains("TURKEY")
        || up.contains("NEWZEALAND")
}

const SIDE_WIDTH_MIN_CM: f64 = 250.0;
const SIDE_WIDTH_MAX_CM: f64 = 800.0;
const SIDE_WIDTH_MAX_M: f64 = SIDE_WIDTH_MAX_CM / 100.0;
const SIDE_WIDTH_BIN_M: f64 = 0.5;
const SIDE_WIDTH_MAX_DZ_M: f64 = 0.45;
const SIDE_WIDTH_GAP_TOL_BINS: usize = 2; // 1.0 m contiguous step allowance
const SIDE_WIDTH_CELL_M: f64 = 16.0;

#[derive(Clone, Copy)]
struct SurfaceSample2d {
    x: f64,
    y: f64,
    z: f64,
}

fn is_barrier_blocking_apron(prop: &wrcg_formats::stage_extract::PlacedPropInstance) -> bool {
    let up = format!("{} {}", prop.node_name, prop.psi_path).to_ascii_uppercase();
    [
        "BARRIER",
        "GUARDRAIL",
        "HIGHWAY",
        "WALL",
        "MUR",
        "HINKELSTEIN",
        "PLASTICBLOCKER",
        "BOULDER",
        "ROCK",
    ]
    .iter()
    .any(|tok| up.contains(tok))
}

struct SideWidthGrid {
    surface: HashMap<(i32, i32), Vec<SurfaceSample2d>>,
    barriers: HashMap<(i32, i32), Vec<[f64; 3]>>,
}

fn push_surface_sample(grid: &mut HashMap<(i32, i32), Vec<SurfaceSample2d>>, s: SurfaceSample2d) {
    let cx = (s.x / SIDE_WIDTH_CELL_M).floor() as i32;
    let cy = (s.y / SIDE_WIDTH_CELL_M).floor() as i32;
    grid.entry((cx, cy)).or_default().push(s);
}

fn push_tri_edge_samples(
    tri_pts: [[f32; 3]; 3],
    is_road: bool,
    grid: &mut HashMap<(i32, i32), Vec<SurfaceSample2d>>,
    road_cells_1m: &mut HashSet<(i32, i32)>,
) {
    let [a, b, c] = tri_pts;
    let pts = [
        a,
        b,
        c,
        [
            f32::midpoint(a[0], b[0]),
            f32::midpoint(a[1], b[1]),
            f32::midpoint(a[2], b[2]),
        ],
        [
            f32::midpoint(b[0], c[0]),
            f32::midpoint(b[1], c[1]),
            f32::midpoint(b[2], c[2]),
        ],
        [
            f32::midpoint(c[0], a[0]),
            f32::midpoint(c[1], a[1]),
            f32::midpoint(c[2], a[2]),
        ],
        [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ],
    ];
    for p in pts {
        let s = SurfaceSample2d {
            x: f64::from(p[0]),
            y: f64::from(p[1]),
            z: f64::from(p[2]),
        };
        push_surface_sample(grid, s);
        if is_road {
            road_cells_1m.insert((s.x.floor() as i32, s.y.floor() as i32));
        }
    }
}

fn add_prm_surfaces_to_grid(
    prm_assets: &[wrcg_formats::stage_extract::ExtractedPrmAsset],
    region: AcrRegion,
    grid: &mut HashMap<(i32, i32), Vec<SurfaceSample2d>>,
    road_cells_1m: &mut HashSet<(i32, i32)>,
) {
    for asset in prm_assets {
        if asset.kind == PrmSourceKind::SplineSkinned {
            continue;
        }
        let prm_upper = asset.virtual_path.to_ascii_uppercase();
        for sec in &asset.prm.sections {
            let Some(lod0) = sec.lods.first() else {
                continue;
            };
            for sub in &lod0.submeshes {
                for &p in &sub.positions {
                    let wp = sec.transform.transform_point3(Vec3::from_array(p));
                    let s = SurfaceSample2d {
                        x: f64::from(wp.x),
                        y: f64::from(wp.y),
                        z: f64::from(wp.z),
                    };
                    push_surface_sample(grid, s);
                    road_cells_1m.insert((s.x.floor() as i32, s.y.floor() as i32));
                }
            }
        }
        for phys in &asset.prm.phys_meshes {
            let tokens = phys.surface_tokens();
            let npos = phys.positions.len();
            for (t_idx, &tri) in phys.triangles.iter().enumerate() {
                let mat_id = phys.tri_materials.get(t_idx).copied().unwrap_or(0) as usize;
                let surf = tokens.get(mat_id).map_or("ASPHALT", String::as_str);
                let pm = resolve_prm_road_physmat(surf, &prm_upper, region);
                if pm != "PM_SurfaceGravelFine" && pm != "PM_SurfaceConcrete" {
                    continue;
                }
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 < npos && i1 < npos && i2 < npos {
                    push_tri_edge_samples(
                        [phys.positions[i0], phys.positions[i1], phys.positions[i2]],
                        false,
                        grid,
                        road_cells_1m,
                    );
                }
            }
        }
    }
}

fn add_pws_aprons_to_grid(
    et: &ExtractedTerrain,
    terrain_layers: &[wrcg_formats::plm::PlmTerrainLayer],
    region: AcrRegion,
    grid: &mut HashMap<(i32, i32), Vec<SurfaceSample2d>>,
    road_cells_1m: &mut HashSet<(i32, i32)>,
) {
    let mut apron_layers = [false; 128];
    for layer in terrain_layers {
        let hint = layer
            .physics_material
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(layer.name.as_str());
        let pm = resolve_prm_road_physmat(hint, "", region);
        if (pm == "PM_SurfaceGravelFine" || pm == "PM_SurfaceConcrete")
            && (layer.index as usize) < apron_layers.len()
        {
            apron_layers[layer.index as usize] = true;
        }
    }
    let npos = et.positions.len();
    for (&tri, &raw_layer) in et.triangles.iter().zip(et.tri_layers.iter()) {
        if (raw_layer & 0x80) != 0 {
            continue;
        }
        let lidx = (raw_layer & 0x7F) as usize;
        if !apron_layers.get(lidx).copied().unwrap_or(false) {
            continue;
        }
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= npos || i1 >= npos || i2 >= npos {
            continue;
        }
        let (a, b, c) = (et.positions[i0], et.positions[i1], et.positions[i2]);
        let cx = ((a[0] + b[0] + c[0]) / 3.0).floor() as i32;
        let cy = ((a[1] + b[1] + c[1]) / 3.0).floor() as i32;
        let near_road = (-8..=8).step_by(2).any(|dy| {
            (-8..=8)
                .step_by(2)
                .any(|dx| road_cells_1m.contains(&(cx + dx, cy + dy)))
        });
        if near_road {
            push_tri_edge_samples([a, b, c], false, grid, road_cells_1m);
        }
    }
}

fn build_side_width_grid(
    prm_assets: &[wrcg_formats::stage_extract::ExtractedPrmAsset],
    extracted_terrain: Option<&ExtractedTerrain>,
    terrain_layers: &[wrcg_formats::plm::PlmTerrainLayer],
    props: &[wrcg_formats::stage_extract::PlacedPropInstance],
    region: AcrRegion,
) -> SideWidthGrid {
    let mut surface = HashMap::new();
    let mut road_cells_1m = HashSet::new();
    add_prm_surfaces_to_grid(prm_assets, region, &mut surface, &mut road_cells_1m);
    if let Some(et) = extracted_terrain {
        add_pws_aprons_to_grid(et, terrain_layers, region, &mut surface, &mut road_cells_1m);
    }
    let mut barriers: HashMap<(i32, i32), Vec<[f64; 3]>> = HashMap::new();
    for prop in props {
        if !is_barrier_blocking_apron(prop) {
            continue;
        }
        let t = prop.world_transform.w_axis;
        let (x, y, z) = (f64::from(t.x), f64::from(t.y), f64::from(t.z));
        let cx = (x / SIDE_WIDTH_CELL_M).floor() as i32;
        let cy = (y / SIDE_WIDTH_CELL_M).floor() as i32;
        barriers.entry((cx, cy)).or_default().push([x, y, z]);
    }
    SideWidthGrid { surface, barriers }
}

fn measure_side_extent_cm(bins: &[bool], barrier_bin: Option<usize>, default_hw_cm: f64) -> f64 {
    let mut last_hit: Option<usize> = None;
    let mut gap = 0usize;
    let limit = barrier_bin.map_or(bins.len(), |b| b.min(bins.len()));
    for (idx, &occupied) in bins.iter().take(limit).enumerate() {
        if occupied {
            last_hit = Some(idx);
            gap = 0;
        } else if last_hit.is_some() {
            gap += 1;
            if gap > SIDE_WIDTH_GAP_TOL_BINS {
                break;
            }
        } else if (idx as f64) * SIDE_WIDTH_BIN_M > 2.5 {
            break;
        }
    }
    match last_hit {
        Some(idx) => {
            let max_lat_m = ((idx + 1) as f64) * SIDE_WIDTH_BIN_M;
            if max_lat_m >= 1.5 {
                (max_lat_m * 100.0 + 25.0).clamp(SIDE_WIDTH_MIN_CM, SIDE_WIDTH_MAX_CM)
            } else {
                default_hw_cm
            }
        }
        None => default_hw_cm,
    }
}

/// Measure independent per-side `[left_width_cm, right_width_cm]` (`[250, 800] cm`) along `route`
/// across ground `.PRM` road vertices PLUS contiguous driveable gravel/concrete shoulder/apron
/// triangles (`|dz| <= 0.45 m`, never spilling across barriers or grass).
///
/// Sign convention matches `ue_asset::gameplay::offset_spline_lateral`: in WRCG XY (RH Z-up),
/// `(-uy, ux)` points **LEFT** (`left_width_cm`) and `(uy, -ux)` points **RIGHT** (`right_width_cm`).
pub(crate) fn measure_route_prm_side_widths_cm(
    route: &[RoutePoint],
    prm_assets: &[wrcg_formats::stage_extract::ExtractedPrmAsset],
    extracted_terrain: Option<&ExtractedTerrain>,
    terrain_layers: &[wrcg_formats::plm::PlmTerrainLayer],
    props: &[wrcg_formats::stage_extract::PlacedPropInstance],
    stage_hint: &str,
) -> Vec<[f64; 2]> {
    let region = AcrRegion::from_stage_hint(stage_hint);
    let hint_up = stage_hint.to_ascii_uppercase();
    let is_gravel = hint_up.contains("WALES")
        || hint_up.contains("GB_")
        || hint_up.contains("GRAVEL")
        || hint_up.contains("FINLAND")
        || hint_up.contains("GREECE")
        || hint_up.contains("KENYA");
    let default_hw_cm =
        (if is_gravel { 250.0f64 } else { 290.0f64 }).clamp(SIDE_WIDTH_MIN_CM, SIDE_WIDTH_MAX_CM);
    if route.len() < 2 || prm_assets.is_empty() {
        return vec![[default_hw_cm, default_hw_cm]; route.len()];
    }

    let width_grid =
        build_side_width_grid(prm_assets, extracted_terrain, terrain_layers, props, region);
    let grid = &width_grid.surface;
    let barrier_grid = &width_grid.barriers;
    let num_bins = (SIDE_WIDTH_MAX_M / SIDE_WIDTH_BIN_M).ceil() as usize;
    route
        .par_iter()
        .enumerate()
        .map(|(i, rp)| {
            let p0 = route[i.saturating_sub(1)].pos;
            let p1 = route[(i + 1).min(route.len() - 1)].pos;
            let tx = p1.x - p0.x;
            let ty = p1.y - p0.y;
            let tlen = tx.hypot(ty).max(1e-6);
            let (ux, uy) = (tx / tlen, ty / tlen);
            // WRCG RH Z-up: `(-uy, ux)` is driver LEFT; `(uy, -ux)` is driver RIGHT.
            let (nx_left, ny_left) = (-uy, ux);
            let cx = (rp.pos.x / SIDE_WIDTH_CELL_M).floor() as i32;
            let cy = (rp.pos.y / SIDE_WIDTH_CELL_M).floor() as i32;

            let mut left_bins = vec![false; num_bins];
            let mut right_bins = vec![false; num_bins];
            let mut left_barrier: Option<usize> = None;
            let mut right_barrier: Option<usize> = None;

            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(pts) = grid.get(&(cx + dx, cy + dy)) {
                        for s in pts {
                            if (s.z - rp.pos.z).abs() > SIDE_WIDTH_MAX_DZ_M {
                                continue;
                            }
                            let rx = s.x - rp.pos.x;
                            let ry = s.y - rp.pos.y;
                            if (rx * ux + ry * uy).abs() > 4.0 {
                                continue;
                            }
                            let lat = rx * nx_left + ry * ny_left;
                            let alat = lat.abs();
                            if alat <= SIDE_WIDTH_MAX_M {
                                let b =
                                    ((alat / SIDE_WIDTH_BIN_M).floor() as usize).min(num_bins - 1);
                                if lat >= 0.0 {
                                    left_bins[b] = true;
                                } else {
                                    right_bins[b] = true;
                                }
                            }
                        }
                    }
                    if let Some(bpts) = barrier_grid.get(&(cx + dx, cy + dy)) {
                        for &[bx, by, bz] in bpts {
                            if (bz - rp.pos.z).abs() > 2.0 {
                                continue;
                            }
                            let rx = bx - rp.pos.x;
                            let ry = by - rp.pos.y;
                            if (rx * ux + ry * uy).abs() > 3.5 {
                                continue;
                            }
                            let lat = rx * nx_left + ry * ny_left;
                            let alat = lat.abs();
                            if alat > 1.75 && alat <= SIDE_WIDTH_MAX_M {
                                let b = (alat / SIDE_WIDTH_BIN_M).floor() as usize;
                                if lat >= 0.0 {
                                    left_barrier = Some(left_barrier.map_or(b, |prev| prev.min(b)));
                                } else {
                                    right_barrier =
                                        Some(right_barrier.map_or(b, |prev| prev.min(b)));
                                }
                            }
                        }
                    }
                }
            }
            let left_cm = measure_side_extent_cm(&left_bins, left_barrier, default_hw_cm);
            let right_cm = measure_side_extent_cm(&right_bins, right_barrier, default_hw_cm);
            [left_cm, right_cm]
        })
        .collect()
}

fn resolve_route_spline_hints(stage_cfg: &StageBuildConfig) -> Vec<&str> {
    let mut hints = Vec::with_capacity(2);
    if let Some(primary) = stage_cfg
        .stage_id
        .as_deref()
        .map(|s| s.rsplit_once('/').map_or(s, |(_, rhs)| rhs).trim())
        .filter(|s| !s.is_empty())
    {
        hints.push(primary);
    }
    if let Some(fallback) = stage_cfg
        .startends_stage
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && !hints.iter().any(|h| h.eq_ignore_ascii_case(fallback))
    {
        hints.push(fallback);
    }
    hints
}

fn is_snow_stage_for_pacenotes(stage_cfg: &StageBuildConfig) -> bool {
    if stage_cfg.acr_surface.as_deref().is_some_and(|s| {
        let up = s.to_ascii_uppercase();
        up.contains("SNOW") || up.contains("ICE")
    }) {
        return true;
    }
    stage_foliage_region(stage_cfg) == FoliageRegion::NordicSnow
}

fn extract_stage_ir_or_fallback(env: &ExportEnv) -> Result<Option<StageSourceIr>> {
    let spline_hints = resolve_route_spline_hints(&env.stage_cfg);
    let stage_mask = find_stage_inventory_entry(&env.wrcg_fs, &env.stage_cfg)
        .and_then(|e| e.selective_load_id)
        .filter(|&id| id < 24)
        .map(|id| 1u32 << id);
    let has_explicit_hint = !spline_hints.is_empty();
    let attempt = if has_explicit_hint {
        let mut first_err: Option<anyhow::Error> = None;
        let mut found = None;
        for hint in &spline_hints {
            match extract_stage_from_wrcg_with_stage_mask(
                &env.wrcg_fs,
                &env.stage_cfg.wrcg_level,
                Some(hint),
                stage_mask,
            ) {
                Ok(ir) => {
                    found = Some(ir);
                    break;
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        match found {
            Some(ir) => Ok(ir),
            None => Err(first_err.unwrap_or_else(|| {
                anyhow::anyhow!(
                    "No spline hint matched {} (tried {:?})",
                    env.stage_cfg.wrcg_level,
                    spline_hints
                )
            })),
        }
    } else {
        extract_stage_from_wrcg_with_stage_mask(
            &env.wrcg_fs,
            &env.stage_cfg.wrcg_level,
            None,
            stage_mask,
        )
    };
    match attempt {
        Ok(mut ir) => {
            if has_explicit_hint && ir.route_centerline.len() >= 10 {
                let route_copy = ir.route_centerline.clone();
                let (prms_dropped, props_dropped) =
                    filter_ir_to_active_stage_corridor(&mut ir, &route_copy, 500.0);
                if prms_dropped > 0 || props_dropped > 0 {
                    eprintln!(
                        "[rust-exporter] active-stage 500 m corridor filter for {}: dropped {prms_dropped} sibling-stage PRMs and {props_dropped} distant props",
                        ir.level,
                    );
                }
            }
            eprintln!(
                "[rust-exporter] direct-from-PKG IR for {} (spline={}): {} PLM nodes, {} PRMs ({} PhysX tris), {} props ({} simple colliders), {} pacenotes, {:.1} m route",
                ir.level,
                ir.route_info.spline_name,
                ir.plm_node_count,
                ir.prm_assets.len(),
                ir.total_phys_triangles(),
                ir.prop_instances.len(),
                ir.total_simple_colliders(),
                ir.pacenotes.len(),
                ir.route_length_m(),
            );
            Ok(Some(ir))
        }
        Err(err) if env.wrcg_stage_dir.is_none() => Err(err).with_context(|| {
            format!(
                "Direct-from-PKG stage extraction failed for '{}' ({})",
                env.stage_cfg.slug, env.stage_cfg.wrcg_level
            )
        }),
        Err(err) => {
            eprintln!(
                "[rust-exporter] warn: direct-from-PKG extraction failed for {} ({err}); using cached work/wrcg/{}",
                env.stage_cfg.wrcg_level, env.stage_cfg.slug
            );
            Ok(None)
        }
    }
}

fn resolve_stage_route(
    stage_ir: Option<&StageSourceIr>,
    wrcg_stage_dir: Option<&Path>,
) -> Result<(Vec<RoutePoint>, [f32; 3])> {
    if let Some(ir) = stage_ir
        && !ir.route_centerline.is_empty()
    {
        let shift_m = compute_route_shift(&ir.route_centerline);
        return Ok((ir.route_centerline.clone(), shift_m));
    }
    if let Some(dir) = wrcg_stage_dir {
        return load_route_and_shift(dir);
    }
    Ok((Vec::new(), [0.0, 0.0, 0.0]))
}

type PackSummaryOutput = (usize, u32, u32, Option<PathBuf>);

fn is_grass_hism_species(species: &str) -> bool {
    is_grass_groundcover_species(species)
}

fn count_crowd_prop(plan: &StageCrowdPlan, kind: CrowdPropType) -> usize {
    plan.spawners
        .iter()
        .flat_map(|s| s.spectators.iter())
        .filter(|p| p.prop_type == kind)
        .count()
}

fn count_emitted_rvt_volumes(cfg: &StageBuildConfig, terrain_actors: &[PlacedActorEntry]) -> usize {
    if terrain_actors.is_empty() {
        0
    } else {
        regional_rvt_assets(stage_foliage_region(cfg)).len()
    }
}

struct SummaryAssemblyInput<'a> {
    slug: &'a str,
    stage_name: &'a str,
    shift_m: [f32; 3],
    out_dir: &'a Path,
    route_samples: usize,
    plm_counts: (usize, usize, usize),
    cooked: &'a StageContentCookOutput,
    level_actors_written: usize,
    wp_cells: usize,
    pacenotes_emitted: usize,
    lights_emitted: usize,
    crowd_spawners: usize,
    pack: PackSummaryOutput,
    timings: StageTimings,
    elapsed_secs: f64,
}

fn assemble_export_summary(input: &SummaryAssemblyInput<'_>) -> ExportSummary {
    let (plm_nodes, plm_meshes, plm_splines) = input.plm_counts;
    let (legacy_assets_verified, iostore_chunks, iostore_blocks, ref iostore_utoc_path) =
        input.pack;
    let cooked = input.cooked;
    ExportSummary {
        slug: input.slug.to_string(),
        stage_name: input.stage_name.to_string(),
        shift_m: input.shift_m,
        terrain_tiles: cooked.baked_tiles.len(),
        road_tile_resolution: cooked.road_tile_resolution,
        road_tiles: cooked.road_tiles,
        replay_cameras: cooked.replay_cameras.len(),
        route_samples: input.route_samples,
        plm_nodes,
        plm_meshes,
        plm_splines,
        prm_meshes_cooked: cooked.cooked_prm_actors.len(),
        props_cooked: cooked.props_cooked,
        prop_actors_placed: cooked.prop_actors.len(),
        terrain_albedo_tiles_baked: cooked.terrain_albedo_tiles_baked,
        textures_cooked: cooked.textures_cooked,
        materials_cloned: cooked.materials_cloned,
        baked_collision_meshes: cooked.baked_collision_meshes,
        baked_collision_triangles: cooked.baked_collision_triangles,
        hism_groups: cooked.hism_groups_built.len(),
        hism_instances: cooked
            .hism_groups_built
            .iter()
            .map(|g| g.built.sorted_matrices.len())
            .sum(),
        hism_cluster_nodes: cooked
            .hism_groups_built
            .iter()
            .map(|g| g.built.nodes.len())
            .sum(),
        level_actors_written: input.level_actors_written,
        wp_cells: input.wp_cells,
        pbr_orm_textures: cooked.pbr_orm_textures,
        svt_mips: cooked
            .baked_svt
            .as_ref()
            .map_or(0, |s| s.texture.mips.len()),
        reflection_captures: cooked.atmosphere.reflection_captures.len(),
        simple_colliders: cooked.simple_colliders,
        grass_containers: cooked.foliage_plan.grass_containers.len(),
        grass_hism_instances: cooked
            .hism_groups_built
            .iter()
            .filter(|g| is_grass_hism_species(&g.species))
            .map(|g| g.built.sorted_matrices.len())
            .sum(),
        near_tree_hism_instances: cooked
            .hism_groups_built
            .iter()
            .filter(|g| {
                let lower = g.species.to_ascii_lowercase();
                !is_grass_hism_species(&g.species)
                    && !is_groundcover_extra_species(&g.species)
                    && !lower.starts_with("far_")
            })
            .map(|g| g.built.sorted_matrices.len())
            .sum(),
        far_tree_hism_instances: cooked
            .hism_groups_built
            .iter()
            .filter(|g| g.species.to_ascii_lowercase().starts_with("far_"))
            .map(|g| g.built.sorted_matrices.len())
            .sum(),
        rvt_volumes: cooked.rvt_volumes,
        crowd_spawners: input.crowd_spawners,
        crowd_spectators: cooked.crowd_plan.total_spectators(),
        crowd_chair_props: count_crowd_prop(&cooked.crowd_plan, CrowdPropType::Chair),
        crowd_smoke_props: count_crowd_prop(&cooked.crowd_plan, CrowdPropType::Smoke),
        pacenotes_emitted: input.pacenotes_emitted,
        lights_emitted: input.lights_emitted,
        legacy_assets_verified,
        iostore_chunks,
        iostore_blocks,
        iostore_utoc_path: iostore_utoc_path.clone(),
        timings: input.timings.clone(),
        elapsed_secs: input.elapsed_secs,
        output_dir: input.out_dir.to_path_buf(),
    }
}

struct ContentPassInput<'a> {
    pool: &'a rayon::ThreadPool,
    root: &'a Path,
    wrcg_fs: &'a WrcgFs,
    wrcg_stage_dir: Option<&'a Path>,
    stage_ir: Option<&'a StageSourceIr>,
    stage_cfg: &'a StageBuildConfig,
    route: &'a [RoutePoint],
    shift_m: [f32; 3],
    content_root: &'a Path,
    env_dir: &'a Path,
    env_ue_base: &'a str,
    road_tile_resolution: u32,
    limbo_plane_z_m: f32,
}

fn resolve_donor_limbo_plane_z_m(root: &Path, usmap: &Usmap) -> Result<f32> {
    let z_cm = match find_donor_umap(root) {
        Some(donor_umap) => UmapBuilder::open_donor(&donor_umap)?.resolve_limbo_plane_z_cm(usmap),
        None => DEFAULT_LIMBO_PLANE_Z_CM,
    };
    Ok((z_cm * 0.01) as f32)
}

fn build_cooked_texture_lookup(cooked_textures: &[CookedTextureInfo]) -> CookedTextureLookup {
    let mut tex_lookup = CookedTextureLookup::default();
    for tex in cooked_textures {
        tex_lookup.insert(
            tex.source_vpath.as_deref(),
            &tex.package_path,
            &tex.object_name,
        );
    }
    tex_lookup
}

struct TerrainAndMaterialsPass {
    terrain_mat_pkg: String,
    terrain_mat_obj: String,
    road_mat_pkg: String,
    road_mat_obj: String,
    materials_cloned: usize,
    terrain_pass: TerrainDirectPassResult,
    terrain_mean_linear_rgb: Option<[f32; 3]>,
    baked_svt: Option<BakedSvt>,
}

fn cook_stage_terrain_and_materials(
    input: &ContentPassInput<'_>,
    donors: &DonorClonerPool,
    cooked_textures: &[CookedTextureInfo],
    default_matte_orm: Option<&(String, String)>,
    pre_extracted_terrain: Option<ExtractedTerrain>,
    terrain_mean_linear_rgb: Option<[f32; 3]>,
    progress: &ProgressReporter<'_>,
) -> Result<TerrainAndMaterialsPass> {
    let terrain_mat_obj = format!("MI_{}Terrain", input.stage_cfg.name);
    let terrain_mat_pkg = format!("{}/Materials/{terrain_mat_obj}", input.env_ue_base);
    let road_mat_obj = format!("MI_{}Road", input.stage_cfg.name);
    let road_mat_pkg = format!("{}/Materials/{road_mat_obj}", input.env_ue_base);
    let base_materials = clone_stage_surface_materials(
        donors,
        input.env_dir,
        &SurfaceMaterialBundle {
            terrain_pkg: &terrain_mat_pkg,
            terrain_obj: &terrain_mat_obj,
            road_pkg: &road_mat_pkg,
            road_obj: &road_mat_obj,
            is_snow: input.stage_cfg.is_snow(),
            default_matte_orm,
        },
        cooked_textures,
    )?;
    let terrain_pass = cook_terrain_direct_or_legacy(
        input,
        donors,
        &terrain_mat_pkg,
        &terrain_mat_obj,
        pre_extracted_terrain,
        progress,
    )?;
    let baked_svt = bake_and_write_stage_svt(
        &input.stage_cfg.name,
        input.env_dir,
        input.env_ue_base,
        input.stage_cfg.is_snow(),
        &terrain_pass.baked_tiles,
        terrain_pass.h2_grid.as_ref(),
        input.shift_m,
    )
    .ok();
    let materials_cloned = base_materials + terrain_pass.tile_materials_cloned;
    Ok(TerrainAndMaterialsPass {
        terrain_mat_pkg,
        terrain_mat_obj,
        road_mat_pkg,
        road_mat_obj,
        materials_cloned,
        terrain_pass,
        terrain_mean_linear_rgb,
        baked_svt,
    })
}

struct CookedStageTextures {
    textures: Vec<CookedTextureInfo>,
    default_matte_orm: Option<(String, String)>,
    default_foliage_normal_roughness: Option<(String, String)>,
    pbr_orm_textures: usize,
}

fn cook_textures_and_default_matte(
    input: &ContentPassInput<'_>,
    donors: &DonorClonerPool,
    terrain_mean_linear_rgb: Option<[f32; 3]>,
    progress: &ProgressReporter<'_>,
) -> Result<CookedStageTextures> {
    let textures = cook_textures_direct_or_legacy(input, terrain_mean_linear_rgb, progress)?;
    let default_matte_orm = donors
        .has_any()
        .then(|| {
            emit_default_matte_orm_texture(&input.stage_cfg.name, input.env_dir, input.env_ue_base)
        })
        .transpose()?;
    let default_foliage_normal_roughness = donors
        .has_foliage_two_sided()
        .then(|| {
            emit_default_foliage_normal_roughness_texture(
                &input.stage_cfg.name,
                input.env_dir,
                input.env_ue_base,
            )
        })
        .transpose()?;
    let pbr_orm_textures =
        textures.iter().filter(|t| t.is_orm).count() + usize::from(default_matte_orm.is_some());
    Ok(CookedStageTextures {
        textures,
        default_matte_orm,
        default_foliage_normal_roughness,
        pbr_orm_textures,
    })
}

/// Neutral matte dielectric roughness byte (`232/255 = 0.91`) for `T_<Stage>DefaultMatteL`,
/// keeping opaque `BUSH`/`HEDGE` and untextured prop fallback sections velvety matte.
const DEFAULT_MATTE_ORM_ROUGHNESS_U8: u8 = 232;
/// Linear matte `PF_DXT5` roughness alpha byte (`238/255 = 0.933`) for `M_SpeedTree` foliage
/// `NormalRoughness` so leaves never inherit glossy `T_OlivetreeOliveleaf_N` (`A = 0.262`).
const DEFAULT_FOLIAGE_NR_ROUGHNESS_U8: u8 = 238;

fn emit_default_foliage_normal_roughness_texture(
    stage_name: &str,
    env_dir: &Path,
    env_ue_base: &str,
) -> Result<(String, String)> {
    let tex_dir = env_dir.join("Textures");
    fs::create_dir_all(&tex_dir)?;
    let obj_name = format!("T_{stage_name}FoliageMatteNR");
    let pkg_path = format!("{env_ue_base}/Textures/{obj_name}");
    let alpha_block = crate::terrain::encode_bc4_block(&[DEFAULT_FOLIAGE_NR_ROUGHNESS_U8; 16]);
    let mut mips = Vec::with_capacity(5);
    let mut dim = 16u32;
    loop {
        let px_count = (dim * dim) as usize;
        let rgba = [128u8, 128, 255, DEFAULT_FOLIAGE_NR_ROUGHNESS_U8].repeat(px_count);
        let blocks = (dim.div_ceil(4) * dim.div_ceil(4)) as usize;
        let mut src_bc3 = vec![0u8; blocks * 16];
        for b in 0..blocks {
            src_bc3[b * 16..b * 16 + 8].copy_from_slice(&alpha_block);
        }
        let data = encode_rgba_to_bc3_with_source_alpha(&rgba, dim, dim, &src_bc3)?;
        mips.push(Texture2DMip {
            size_x: dim as i32,
            size_y: dim as i32,
            size_z: 1,
            data,
            storage: MipStorage::Inline,
        });
        if dim == 1 {
            break;
        }
        dim /= 2;
    }
    let tex = Texture2DAsset::new(
        pkg_path.clone(),
        obj_name.clone(),
        PixelFormat::Dxt5,
        16,
        16,
        false,
        mips,
    );
    tex.write_to_files(&tex_dir.join(format!("{obj_name}.uasset")))?;
    Ok((pkg_path, obj_name))
}

fn emit_default_matte_orm_texture(
    stage_name: &str,
    env_dir: &Path,
    env_ue_base: &str,
) -> Result<(String, String)> {
    let tex_dir = env_dir.join("Textures");
    fs::create_dir_all(&tex_dir)?;
    let obj_name = format!("T_{stage_name}DefaultMatteL");
    let pkg_path = format!("{env_ue_base}/Textures/{obj_name}");
    let rgba = [255u8, DEFAULT_MATTE_ORM_ROUGHNESS_U8, 0, 255].repeat(4 * 4);
    let mips = build_bc1_mip_chain(&rgba, 4, 4)?;
    let tex = Texture2DAsset::new(
        pkg_path.clone(),
        obj_name.clone(),
        PixelFormat::Dxt1,
        4,
        4,
        false,
        mips,
    );
    tex.write_to_files(&tex_dir.join(format!("{obj_name}.uasset")))?;
    Ok((pkg_path, obj_name))
}

fn run_baked_data_pass(
    input: &ContentPassInput<'_>,
    terrain_pass: &mut TerrainDirectPassResult,
    prop_out: &PropCookOutput,
    tree_trunk_capsules: &[TreeTrunkCapsuleBatch],
    groundcover_rock_colliders: &[GroundcoverRockColliderBatch],
    timings: &mut StageTimings,
) -> Result<(usize, usize, usize, Option<ResolvedStageAnchors>)> {
    let mut baked_excluded = prop_out.excluded_prop_indices.clone();
    baked_excluded.extend(&prop_out.breakable_excluded_indices);
    let t = Instant::now();
    let res = build_and_write_baked_data(BakedDataPassInput {
        wrcg_stage_dir: input.wrcg_stage_dir,
        stage_ir: input.stage_ir,
        extracted_terrain: terrain_pass.extracted_terrain.as_ref(),
        collision_terrain_positions: terrain_pass.collision_terrain_positions.take(),
        shoulder_conformer: terrain_pass.shoulder_conformer.as_ref(),
        terrain_arrays: terrain_pass.terrain_npz_arrays.as_ref(),
        surface_sampler: terrain_pass.surface_sampler.as_ref(),
        route: input.route,
        excluded_prop_indices: &baked_excluded,
        tree_trunk_capsules,
        groundcover_rock_colliders,
        shift_m: input.shift_m,
        stage_cfg: input.stage_cfg,
        env_dir: input.env_dir,
        env_ue_base: input.env_ue_base,
        limbo_plane_z_m: input.limbo_plane_z_m,
    })?;
    eprintln!(
        "[rust-exporter] emitted SM_LimboPlane collision quad in BakedData at z={:.2} m (±{:.1} m, {LIMBO_PLANE_PHYSMAT_NAME})",
        input.limbo_plane_z_m, LIMBO_PLANE_HALF_EXTENT_M
    );
    timings.baked_data_ms = t.elapsed().as_secs_f64() * 1000.0;
    Ok(res)
}

struct PrmPropsWaterAndPlan {
    cooked_prm_actors: Vec<PlacedActorEntry>,
    water_actors: Vec<ue_asset::umap::StaticMeshActorSpec>,
    adjusted_water_planes: Vec<wrcg_formats::plm::PlmWaterPlane>,
    prm_mats_cloned: usize,
    prop_out: PropCookOutput,
    replay_cameras: Vec<ReplayCamera>,
    atmosphere: StageAtmospherePlan,
    crowd_plan: StageCrowdPlan,
    route_side_widths_cm: Vec<[f64; 2]>,
}

fn cook_prm_props_water_and_plan(
    input: &ContentPassInput<'_>,
    donors: &DonorClonerPool,
    tex_lookup: &CookedTextureLookup,
    cooked_textures_pass: &CookedStageTextures,
    tm: &TerrainAndMaterialsPass,
    timings: &mut StageTimings,
    progress: &ProgressReporter<'_>,
) -> Result<PrmPropsWaterAndPlan> {
    let t = Instant::now();
    let prm_count = input.stage_ir.map_or(0, |ir| ir.prm_assets.len());
    let prop_psi_count = input.stage_ir.map_or(0, |ir| {
        ir.prop_instances
            .iter()
            .map(|p| p.psi_path.as_str())
            .collect::<HashSet<_>>()
            .len()
    });
    let prm_props_total = prm_count + prop_psi_count;
    let prm_props_done = AtomicUsize::new(0);
    progress.begin_phase(
        ExportPhase::PrmAndProps,
        prm_props_total,
        ExportPhase::PrmAndProps.label(),
    );
    let sub_progress = PhaseCounter::new(
        progress,
        ExportPhase::PrmAndProps,
        &prm_props_done,
        prm_props_total,
        ExportPhase::PrmAndProps.label(),
    );
    let (cooked_prm_actors, prm_mats_cloned, prop_out) = cook_prm_and_props_pass(
        input,
        donors,
        tex_lookup,
        cooked_textures_pass.default_matte_orm.as_ref(),
        cooked_textures_pass
            .default_foliage_normal_roughness
            .as_ref(),
        tm,
        sub_progress,
    )?;
    let (water_actors, adjusted_water_planes) =
        cook_stage_water_planes(input, tm.terrain_pass.surface_sampler.as_ref(), donors)?;
    timings.prm_meshes_ms = t.elapsed().as_secs_f64() * 1000.0;
    progress.finish_phase(
        ExportPhase::PrmAndProps,
        prm_props_total,
        ExportPhase::PrmAndProps.label(),
    );
    let t = Instant::now();
    let (replay_cameras, atmosphere, crowd_plan) = plan_cameras_atmosphere_and_crowds(
        input,
        tm.terrain_pass.h2_grid.as_ref(),
        tm.terrain_pass.extracted_terrain.as_ref(),
        tm.terrain_pass.surface_sampler.as_ref(),
        &prop_out.prop_obstacles,
    );
    timings.cameras_ms = t.elapsed().as_secs_f64() * 1000.0;
    let route_side_widths_cm = input.pool.install(|| {
        measure_stage_route_side_widths_cm(input, tm.terrain_pass.extracted_terrain.as_ref())
    });
    Ok(PrmPropsWaterAndPlan {
        cooked_prm_actors,
        water_actors,
        adjusted_water_planes,
        prm_mats_cloned,
        prop_out,
        replay_cameras,
        atmosphere,
        crowd_plan,
        route_side_widths_cm,
    })
}

struct BakedAndDmGiOutput {
    baked_collision_meshes: usize,
    baked_collision_triangles: usize,
    simple_colliders: usize,
    resolved_anchors: Option<ResolvedStageAnchors>,
    baked_dm_lighting: Option<BakedDmLightingSpec>,
}

fn run_baked_and_dm_gi_phases(
    input: &ContentPassInput<'_>,
    terrain_pass: &mut TerrainDirectPassResult,
    prop_out: &PropCookOutput,
    foliage_out: &FoliagePassResult,
    timings: &mut StageTimings,
    progress: &ProgressReporter<'_>,
) -> Result<BakedAndDmGiOutput> {
    progress.begin_phase(ExportPhase::BakedData, 1, ExportPhase::BakedData.label());
    let (baked_collision_meshes, baked_collision_triangles, simple_colliders, resolved_anchors) =
        run_baked_data_pass(
            input,
            terrain_pass,
            prop_out,
            &foliage_out.tree_trunk_capsules,
            &foliage_out.groundcover_rock_colliders,
            timings,
        )?;
    progress.finish_phase(ExportPhase::BakedData, 1, ExportPhase::BakedData.label());
    progress.begin_phase(
        ExportPhase::DmGiAndAssets,
        1,
        ExportPhase::DmGiAndAssets.label(),
    );
    let t_dm = Instant::now();
    let baked_dm_lighting = bake_and_emit_stage_dm_gi(
        input,
        terrain_pass.extracted_terrain.as_ref(),
        terrain_pass.h2_grid.as_ref(),
        &foliage_out.hism_groups_built,
        &foliage_out.native_flora_meshes,
    )?;
    timings.dm_gi_ms = t_dm.elapsed().as_secs_f64() * 1000.0;
    progress.finish_phase(
        ExportPhase::DmGiAndAssets,
        1,
        ExportPhase::DmGiAndAssets.label(),
    );
    Ok(BakedAndDmGiOutput {
        baked_collision_meshes,
        baked_collision_triangles,
        simple_colliders,
        resolved_anchors,
        baked_dm_lighting,
    })
}

struct ExtractedAndCookedTextures {
    pre_extracted_terrain: Option<ExtractedTerrain>,
    terrain_mean_linear_rgb: Option<[f32; 3]>,
    cooked_textures_pass: CookedStageTextures,
    tex_lookup: CookedTextureLookup,
}

fn extract_and_cook_textures_phase(
    input: &ContentPassInput<'_>,
    donors: &DonorClonerPool,
    timings: &mut StageTimings,
    progress: &ProgressReporter<'_>,
) -> Result<ExtractedAndCookedTextures> {
    let t_ext = Instant::now();
    let pre_extracted_terrain =
        extract_terrain_from_wrcg(input.wrcg_fs, &input.stage_cfg.wrcg_level).ok();
    timings.terrain_extract_ms = t_ext.elapsed().as_secs_f64() * 1000.0;
    progress.finish_phase(
        ExportPhase::ExtractTerrain,
        1,
        ExportPhase::ExtractTerrain.label(),
    );
    let terrain_mean_linear_rgb = pre_extracted_terrain
        .as_ref()
        .and_then(compute_stage_pws_terrain_mean_linear_rgb);
    let t = Instant::now();
    let cooked_textures_pass =
        cook_textures_and_default_matte(input, donors, terrain_mean_linear_rgb, progress)?;
    let tex_lookup = build_cooked_texture_lookup(&cooked_textures_pass.textures);
    timings.textures_ms = t.elapsed().as_secs_f64() * 1000.0;
    progress.finish_phase(
        ExportPhase::Textures,
        cooked_textures_pass.textures.len().max(1),
        ExportPhase::Textures.label(),
    );
    Ok(ExtractedAndCookedTextures {
        pre_extracted_terrain,
        terrain_mean_linear_rgb,
        cooked_textures_pass,
        tex_lookup,
    })
}

fn cook_stage_content_passes(
    input: &ContentPassInput<'_>,
    timings: &mut StageTimings,
    progress: &ProgressReporter<'_>,
) -> Result<(StageContentCookOutput, Vec<[f64; 2]>)> {
    let donors = DonorClonerPool::open(input.root);
    let ExtractedAndCookedTextures {
        pre_extracted_terrain,
        terrain_mean_linear_rgb,
        cooked_textures_pass,
        mut tex_lookup,
    } = extract_and_cook_textures_phase(input, &donors, timings, progress)?;
    let t = Instant::now();
    let mut tm = cook_stage_terrain_and_materials(
        input,
        &donors,
        &cooked_textures_pass.textures,
        cooked_textures_pass.default_matte_orm.as_ref(),
        pre_extracted_terrain,
        terrain_mean_linear_rgb,
        progress,
    )?;
    timings.terrain_ms = t.elapsed().as_secs_f64() * 1000.0;
    progress.finish_phase(
        ExportPhase::Terrain,
        tm.terrain_pass.baked_tiles.len().max(1),
        ExportPhase::Terrain.label(),
    );
    let mid = cook_prm_props_water_and_plan(
        input,
        &donors,
        &tex_lookup,
        &cooked_textures_pass,
        &tm,
        timings,
        progress,
    )?;
    progress.begin_phase(ExportPhase::Foliage, 1, ExportPhase::Foliage.label());
    let foliage_out = run_foliage_pass_with_timing(
        input,
        &mut FoliagePassDeps {
            terrain_pass: &tm.terrain_pass,
            water_planes: &mid.adjusted_water_planes,
            prop_obstacles: &mid.prop_out.prop_obstacles,
            route_side_widths_cm: &mid.route_side_widths_cm,
            donors: &donors,
            tex_lookup: &mut tex_lookup,
            default_matte_orm: cooked_textures_pass.default_matte_orm.as_ref(),
            default_foliage_normal_roughness: cooked_textures_pass
                .default_foliage_normal_roughness
                .as_ref(),
            fallback_mat: (&tm.road_mat_pkg, &tm.road_mat_obj),
        },
        timings,
    )?;
    progress.finish_phase(ExportPhase::Foliage, 1, ExportPhase::Foliage.label());
    let textures_cooked = cooked_textures_pass.textures.len() + foliage_out.textures_cooked;
    let pbr_orm_textures = cooked_textures_pass.pbr_orm_textures + foliage_out.orm_textures_cooked;
    let materials_cloned = tm.materials_cloned
        + mid.prm_mats_cloned
        + mid.prop_out.materials_cloned
        + foliage_out.materials_cloned;
    let baked = run_baked_and_dm_gi_phases(
        input,
        &mut tm.terrain_pass,
        &mid.prop_out,
        &foliage_out,
        timings,
        progress,
    )?;
    let route_side_widths_cm = mid.route_side_widths_cm;
    let out = finalize_stage_content_output(StageContentFinalizeInput {
        input,
        textures_cooked,
        pbr_orm_textures,
        materials_cloned,
        tm,
        cooked_prm_actors: mid.cooked_prm_actors,
        water_actors: mid.water_actors,
        prm_mats_cloned: mid.prm_mats_cloned,
        prop_out: mid.prop_out,
        foliage_out,
        atmosphere: mid.atmosphere,
        crowd_plan: mid.crowd_plan,
        replay_cameras: mid.replay_cameras,
        baked_collision_meshes: baked.baked_collision_meshes,
        baked_collision_triangles: baked.baked_collision_triangles,
        simple_colliders: baked.simple_colliders,
        resolved_anchors: baked.resolved_anchors,
        baked_dm_lighting: baked.baked_dm_lighting,
    });
    Ok((out, route_side_widths_cm))
}

struct StageContentFinalizeInput<'a> {
    input: &'a ContentPassInput<'a>,
    textures_cooked: usize,
    pbr_orm_textures: usize,
    materials_cloned: usize,
    tm: TerrainAndMaterialsPass,
    cooked_prm_actors: Vec<PlacedActorEntry>,
    water_actors: Vec<ue_asset::umap::StaticMeshActorSpec>,
    prm_mats_cloned: usize,
    prop_out: PropCookOutput,
    foliage_out: FoliagePassResult,
    atmosphere: StageAtmospherePlan,
    crowd_plan: StageCrowdPlan,
    replay_cameras: Vec<ReplayCamera>,
    baked_collision_meshes: usize,
    baked_collision_triangles: usize,
    simple_colliders: usize,
    resolved_anchors: Option<ResolvedStageAnchors>,
    baked_dm_lighting: Option<BakedDmLightingSpec>,
}

fn finalize_stage_content_output(f: StageContentFinalizeInput<'_>) -> StageContentCookOutput {
    let rvt_volumes =
        count_emitted_rvt_volumes(f.input.stage_cfg, &f.tm.terrain_pass.terrain_actors);
    StageContentCookOutput {
        textures_cooked: f.textures_cooked,
        rvt_volumes,
        pbr_orm_textures: f.pbr_orm_textures,
        materials_cloned: f.materials_cloned,
        terrain_mat_pkg: f.tm.terrain_mat_pkg,
        terrain_mat_obj: f.tm.terrain_mat_obj,
        road_mat_pkg: f.tm.road_mat_pkg,
        road_mat_obj: f.tm.road_mat_obj,
        road_tile_resolution: f.input.road_tile_resolution,
        road_tiles: f.tm.terrain_pass.road_tiles,
        baked_tiles: f.tm.terrain_pass.baked_tiles,
        terrain_actors: f.tm.terrain_pass.terrain_actors,
        cooked_prm_actors: f.cooked_prm_actors,
        has_per_section_prm_mats: f.prm_mats_cloned > 0,
        prop_actors: {
            let mut actors = f.prop_out.actors;
            actors.extend(f.water_actors);
            actors
        },
        physics_actors: f.prop_out.physics_actors,
        physics_support_actor: f.prop_out.physics_support_actor,
        decal_actors: {
            let mut decals = f.prop_out.decal_actors;
            decals.extend(f.tm.terrain_pass.gravel_seam_decals);
            decals
        },
        props_cooked: f.prop_out.unique_prop_meshes + f.prop_out.unique_cloth_meshes,
        terrain_albedo_tiles_baked: f.tm.terrain_pass.albedo_tiles_baked,
        baked_collision_meshes: f.baked_collision_meshes,
        baked_collision_triangles: f.baked_collision_triangles,
        simple_colliders: f.simple_colliders,
        hism_groups_built: f.foliage_out.hism_groups_built,
        native_flora_meshes: f.foliage_out.native_flora_meshes,
        birch_white_bark_mat: f.foliage_out.birch_white_bark_mat,
        foliage_plan: f.foliage_out.foliage_plan,
        atmosphere: f.atmosphere,
        crowd_plan: f.crowd_plan,
        baked_svt: f.tm.baked_svt,
        baked_dm_lighting: f.baked_dm_lighting,
        surface_sampler: f.tm.terrain_pass.surface_sampler,
        replay_cameras: f.replay_cameras,
        resolved_anchors: f.resolved_anchors,
    }
}

struct OwnedDmHeightfield {
    nx: usize,
    ny: usize,
    origin_x_m: f32,
    origin_y_m: f32,
    cell_size_m: f32,
    heights_m: Vec<f32>,
    albedo_rgb: Option<Vec<[f32; 3]>>,
}

fn resolve_dm_biome(stage_cfg: &StageBuildConfig, foliage_region: FoliageRegion) -> DmBiome {
    if stage_cfg.is_snow() || foliage_region == FoliageRegion::NordicSnow {
        return DmBiome::NordicSnow;
    }
    let hint = format!(
        "{} {}",
        stage_cfg.wrcg_level,
        stage_cfg.weather_row.as_deref().unwrap_or("")
    )
    .to_ascii_uppercase();
    if ["MC_", "MONTE", "BOLLENE", "ALPS", "ALPINE"]
        .iter()
        .any(|tok| hint.contains(tok))
    {
        return DmBiome::Alpine;
    }
    match foliage_region {
        FoliageRegion::NordicSnow => DmBiome::NordicSnow,
        FoliageRegion::Alpine => DmBiome::Alpine,
        FoliageRegion::Mediterranean | FoliageRegion::Portugal | FoliageRegion::AridDesert => {
            DmBiome::MediterraneanDry
        }
        FoliageRegion::Savanna => DmBiome::TropicalSavanna,
        FoliageRegion::Wales
        | FoliageRegion::CentralEurope
        | FoliageRegion::EastAsia
        | FoliageRegion::TemperateRainforest => DmBiome::Temperate,
    }
}

fn dm_canopy_style(biome: DmBiome) -> ([f32; 3], f32) {
    match biome {
        DmBiome::NordicSnow => ([0.16, 0.19, 0.17], 0.76),
        DmBiome::MediterraneanDry => ([0.06, 0.09, 0.03], 0.72),
        DmBiome::TropicalSavanna => ([0.075, 0.095, 0.032], 0.68),
        DmBiome::Alpine => ([0.055, 0.085, 0.045], 0.78),
        DmBiome::Temperate => ([0.045, 0.085, 0.025], 0.80),
    }
}

fn is_non_woody_canopy_token(lower: &str) -> bool {
    [
        "grass", "flower", "stone", "rock", "pebble", "boulder", "fern", "moss", "weed", "tuft",
        "clover", "daisy",
    ]
    .iter()
    .any(|tok| lower.contains(tok))
}

fn collect_dm_canopy_primitives(
    hism_groups: &[CookedHismGroup],
    foliage_region: FoliageRegion,
    native_flora_meshes: &HashMap<String, CookedNativeFloraMesh>,
    biome: DmBiome,
) -> Vec<DmCanopyPrimitive> {
    let (albedo_rgb, base_opacity) = dm_canopy_style(biome);
    let mut out = Vec::new();
    for group in hism_groups {
        let lower = group.species.to_ascii_lowercase();
        if is_grass_hism_species(&group.species)
            || is_groundcover_extra_species(&group.species)
            || is_native_dryplant_species(&group.species)
            || is_non_woody_canopy_token(&lower)
        {
            continue;
        }
        let (origin_cm, extent_cm, opacity) =
            if let Some(cooked) = native_flora_meshes.get(&group.species) {
                if !cooked.is_large_tree && cooked.bounds.box_extent.z < 120.0 {
                    continue;
                }
                (
                    [
                        f64::from(cooked.bounds.origin.x),
                        f64::from(cooked.bounds.origin.y),
                        f64::from(cooked.bounds.origin.z),
                    ],
                    [
                        f64::from(cooked.bounds.box_extent.x),
                        f64::from(cooked.bounds.box_extent.y),
                        f64::from(cooked.bounds.box_extent.z),
                    ],
                    if cooked.is_large_tree {
                        base_opacity
                    } else {
                        base_opacity * 0.85
                    },
                )
            } else {
                let (_, mesh_obj) = regional_tree_mesh(
                    foliage_region,
                    &group.species,
                    group.mesh_index.unsigned_abs() as usize,
                );
                let (orig, ext, _) = stock_foliage_mesh_bounds_cm(mesh_obj);
                let is_far_or_shrub =
                    lower.starts_with("far_") || lower.contains("shrub") || lower.contains("bush");
                let op = if is_far_or_shrub {
                    base_opacity * 0.85
                } else {
                    base_opacity
                };
                (orig, ext, op)
            };

        for m in &group.built.sorted_matrices {
            let scale_xy = m[0].hypot(m[1]).clamp(0.1, 8.0) as f32;
            let scale_z = m[10].abs().clamp(0.1, 8.0) as f32;
            let radius_m = extent_cm[0].max(extent_cm[1]) as f32 * scale_xy / 100.0 * 0.72;
            let half_height_m = extent_cm[2] as f32 * scale_z / 100.0 * 0.65;
            if !radius_m.is_finite()
                || !half_height_m.is_finite()
                || radius_m < 0.75
                || half_height_m < 0.75
            {
                continue;
            }
            let cx = (m[12] as f32 + origin_cm[0] as f32 * scale_xy) / 100.0;
            let cy = (m[13] as f32 + origin_cm[1] as f32 * scale_xy) / 100.0;
            let cz = (m[14] as f32 + (origin_cm[2] as f32 + extent_cm[2] as f32 * 0.25) * scale_z)
                / 100.0;
            if !cx.is_finite() || !cy.is_finite() || !cz.is_finite() {
                continue;
            }
            out.push(DmCanopyPrimitive {
                center_ue_m: [cx, cy, cz],
                radius_m: radius_m.min(14.0),
                half_height_m: half_height_m.min(18.0),
                opacity,
                albedo_rgb,
            });
        }
    }
    out
}

fn rasterize_pws_albedo_ue_grid(
    et: &ExtractedTerrain,
    nx: usize,
    ny: usize,
    fallback_albedo: [f32; 3],
) -> Option<Vec<[f32; 3]>> {
    if et.macro_color_tiles.is_empty() {
        return None;
    }
    let dim = wrcg_formats::terrain_extract::PWS_COLOR_DIM;
    let [ox, oy] = et.origin_xy_m;
    let cell_m = et.height_2m_cell_m;
    let max_x = ox + (nx - 1) as f32 * cell_m;
    let max_y = oy + (ny - 1) as f32 * cell_m;
    let mut albedo = vec![fallback_albedo; nx * ny];
    for tile in &et.macro_color_tiles {
        let n = &tile.node;
        if n.size_m <= 0.0
            || n.x0_m > max_x
            || n.x0_m + n.size_m < ox
            || n.y0_m > max_y
            || n.y0_m + n.size_m < oy
        {
            continue;
        }
        let Ok(rgba) =
            decode_surface_rgba8(PtxFormat::Bc1, dim as u32, dim as u32, &tile.color_bc1)
        else {
            continue;
        };
        let ix0 = (((n.x0_m - ox) / cell_m).floor().max(0.0) as usize).min(nx - 1);
        let ix1 = (((n.x0_m + n.size_m - ox) / cell_m).ceil().max(0.0) as usize).min(nx - 1);
        let wy0 = (((n.y0_m - oy) / cell_m).floor().max(0.0) as usize).min(ny - 1);
        let wy1 = (((n.y0_m + n.size_m - oy) / cell_m).ceil().max(0.0) as usize).min(ny - 1);
        let inv_size = (dim - 1) as f32 / n.size_m;
        for iy_wrcg in wy0..=wy1 {
            let wy = oy + iy_wrcg as f32 * cell_m;
            if wy < n.y0_m || wy > n.y0_m + n.size_m {
                continue;
            }
            let ty = ((wy - n.y0_m) * inv_size)
                .round()
                .clamp(0.0, (dim - 1) as f32) as usize;
            let iy_ue = (ny - 1) - iy_wrcg;
            let row_off = iy_ue * nx;
            let tex_row = ty * dim;
            for ix in ix0..=ix1 {
                let wx = ox + ix as f32 * cell_m;
                if wx < n.x0_m || wx > n.x0_m + n.size_m {
                    continue;
                }
                let tx = ((wx - n.x0_m) * inv_size)
                    .round()
                    .clamp(0.0, (dim - 1) as f32) as usize;
                let px = (tex_row + tx) * 4;
                albedo[row_off + ix] = [
                    srgb_to_linear(f32::from(rgba[px]) / 255.0),
                    srgb_to_linear(f32::from(rgba[px + 1]) / 255.0),
                    srgb_to_linear(f32::from(rgba[px + 2]) / 255.0),
                ];
            }
        }
    }
    Some(albedo)
}

fn build_dm_heightfield_buffers(
    extracted_terrain: Option<&ExtractedTerrain>,
    h2_grid: Option<&(Vec<f32>, usize, usize)>,
    shift_m: [f32; 3],
    fallback_albedo: [f32; 3],
) -> Option<OwnedDmHeightfield> {
    let (src, nx, ny, origin_xy_m, cell_size_m, albedo_rgb) = if let Some(et) = extracted_terrain {
        if et.height_2m_width < 2
            || et.height_2m_height < 2
            || et.heights_2m.len() != et.height_2m_width * et.height_2m_height
        {
            return None;
        }
        let alb = rasterize_pws_albedo_ue_grid(
            et,
            et.height_2m_width,
            et.height_2m_height,
            fallback_albedo,
        );
        (
            et.heights_2m.as_slice(),
            et.height_2m_width,
            et.height_2m_height,
            et.origin_xy_m,
            et.height_2m_cell_m,
            alb,
        )
    } else if let Some((grid, w, h)) = h2_grid {
        if *w < 2 || *h < 2 || grid.len() != w * h {
            return None;
        }
        (grid.as_slice(), *w, *h, [-2048.0, -2048.0], 2.0, None)
    } else {
        return None;
    };

    // Flip Y rows so UE row 0 sits at the minimum UE Y coordinate (`-(max_y_wrcg - shift_m[1])`).
    let mut heights_m = vec![0.0_f32; nx * ny];
    for iy_ue in 0..ny {
        let iy_wrcg = (ny - 1) - iy_ue;
        let dst_off = iy_ue * nx;
        let src_off = iy_wrcg * nx;
        for ix in 0..nx {
            let h = src[src_off + ix] - shift_m[2];
            heights_m[dst_off + ix] = if h.is_finite() { h } else { 0.0 };
        }
    }
    let origin_x_m = origin_xy_m[0] - shift_m[0];
    let origin_y_m = -(origin_xy_m[1] + (ny - 1) as f32 * cell_size_m - shift_m[1]);
    Some(OwnedDmHeightfield {
        nx,
        ny,
        origin_x_m,
        origin_y_m,
        cell_size_m,
        heights_m,
        albedo_rgb,
    })
}

fn bake_and_emit_stage_dm_gi(
    input: &ContentPassInput<'_>,
    extracted_terrain: Option<&ExtractedTerrain>,
    h2_grid: Option<&(Vec<f32>, usize, usize)>,
    hism_groups: &[CookedHismGroup],
    native_flora_meshes: &HashMap<String, CookedNativeFloraMesh>,
) -> Result<Option<BakedDmLightingSpec>> {
    if find_donor_umap(input.root).is_none() || input.route.is_empty() {
        return Ok(None);
    }
    let foliage_region = stage_foliage_region(input.stage_cfg);
    let biome = resolve_dm_biome(input.stage_cfg, foliage_region);
    let preset = DmBiomeLightingPreset::for_biome(biome);
    let Some(hf) = build_dm_heightfield_buffers(
        extracted_terrain,
        h2_grid,
        input.shift_m,
        preset.default_ground_albedo,
    ) else {
        return Ok(None);
    };
    let route_points_ue_m: Vec<[f32; 3]> = input
        .route
        .iter()
        .map(|p| {
            [
                (p.pos.x - f64::from(input.shift_m[0])) as f32,
                -(p.pos.y - f64::from(input.shift_m[1])) as f32,
                (p.pos.z - f64::from(input.shift_m[2])) as f32,
            ]
        })
        .collect();
    let canopy =
        collect_dm_canopy_primitives(hism_groups, foliage_region, native_flora_meshes, biome);
    let baked = input.pool.install(|| {
        bake_dm_gi(&DmGiBakeInput {
            heightfield: DmHeightfieldView {
                nx: hf.nx,
                ny: hf.ny,
                origin_x_m: hf.origin_x_m,
                origin_y_m: hf.origin_y_m,
                cell_size_m: hf.cell_size_m,
                heights_m: &hf.heights_m,
                albedo_rgb: hf.albedo_rgb.as_deref(),
            },
            canopy: &canopy,
            route_points_ue_m: &route_points_ue_m,
            preset,
            config: DmGiBakeConfig::default(),
        })
    })?;
    let tel = &baked.telemetry;
    eprintln!(
        "[rust-exporter] baked native DarkMatter GI ({biome:?}): bricks={} (LOD0={} LOD1={} LOD2={}), ind={}x{}, atlas={}x{}x{}, time={:.0} ms (atlas={:.0} gi={:.0} shadow={:.0} pack={:.0}), sh0_a_med=[{:.3}, {:.3}], canopies={}, pws_albedo={}",
        tel.total_bricks,
        tel.lod0_bricks,
        tel.lod1_bricks,
        tel.lod2_bricks,
        tel.indirection_dims[0],
        tel.indirection_dims[1],
        tel.atlas_dims[0],
        tel.atlas_dims[1],
        tel.atlas_dims[2],
        tel.total_ms,
        tel.atlas_build_ms,
        tel.gi_bake_ms,
        tel.shadow_bake_ms,
        tel.pack_ms,
        tel.sh0_a_z0_median,
        tel.sh0_a_z3_median,
        canopy.len(),
        hf.albedo_rgb.is_some(),
    );
    let spec = emit_baked_dm_gi_packages(&DmGiEmitInput {
        content_root: input.content_root,
        stage_name: &input.stage_cfg.name,
        baked: &baked,
        preset: &preset,
    })?;
    Ok(Some(spec))
}

const STOCK_WATER_MATERIAL_PKG: &str = "/Game/Environments/RallyShared/Materials/M_Water";
const STOCK_WATER_MATERIAL_OBJ: &str = "M_Water";
const WATER_GRID_SUBDIVISIONS: usize = 8;
const WATER_LARGE_GRID_SUBDIVISIONS: usize = 16;
const WATER_LARGE_PLANE_SIZE_M: f32 = 250.0;
const WATER_MAX_GLOBAL_ROUTE_DROP_M: f32 = 2.0;
const WATER_MIN_PLANE_SIZE_M: f32 = 1.0;
const WATER_ROAD_OVERLAP_PAD_M: f64 = 1.0;
const WATER_ROAD_CLEARANCE_M: f32 = 0.25;
/// Vertical shoreline buffer (m) above each water surface plane inside which terrestrial
/// vegetation is culled (`wz <= sz + 0.15 m`) so bushes and grass never sprout out of
/// shallow water or right at the waterline (e.g. `fr_07` Corsica bay).
const WATER_SUBMERGED_CULL_MARGIN_M: f64 = 0.15;
const WATER_UV_TILE_M: f32 = 100.0;

#[derive(Debug, Clone, Copy)]
struct OrientedWaterPlane {
    center_wrcg: glam::DVec3,
    axis_x: glam::DVec3,
    axis_y: glam::DVec3,
    axis_z: glam::DVec3,
    half_extents: [f64; 2],
}

impl OrientedWaterPlane {
    fn from_plm(plane: &wrcg_formats::plm::PlmWaterPlane) -> Option<Self> {
        let sx = plane.size_m[0];
        let sy = plane.size_m[1];
        let hx = f64::from(plane.half_extents[0]);
        let hy = f64::from(plane.half_extents[1]);
        if !sx.is_finite()
            || !sy.is_finite()
            || !hx.is_finite()
            || !hy.is_finite()
            || sx < WATER_MIN_PLANE_SIZE_M
            || sy < WATER_MIN_PLANE_SIZE_M
            || !plane.position.is_finite()
        {
            return None;
        }
        let raw_x = plane.world_transform.x_axis.truncate().as_dvec3();
        let raw_y = plane.world_transform.y_axis.truncate().as_dvec3();
        let axis_x = if raw_x.length_squared() > 1e-12 {
            raw_x.normalize()
        } else {
            glam::DVec3::X
        };
        let y_orth = raw_y - axis_x * raw_y.dot(axis_x);
        let axis_y = if y_orth.length_squared() > 1e-12 {
            y_orth.normalize()
        } else {
            let fallback = if axis_x.x.abs() < 0.9 {
                glam::DVec3::X
            } else {
                glam::DVec3::Y
            };
            fallback.cross(axis_x).normalize()
        };
        let axis_z = axis_x.cross(axis_y).normalize_or(glam::DVec3::Z);
        let (axis_y, axis_z) = if axis_z.z < 0.0 {
            (-axis_y, -axis_z)
        } else {
            (axis_y, axis_z)
        };
        Some(Self {
            center_wrcg: plane.position.as_dvec3(),
            axis_x,
            axis_y,
            axis_z,
            half_extents: [hx, hy],
        })
    }

    fn local_uv_at_xy(&self, wx: f64, wy: f64) -> Option<(f64, f64)> {
        let det = self.axis_z.z;
        if det.abs() <= 1e-4 {
            return None;
        }
        let dx = wx - self.center_wrcg.x;
        let dy = wy - self.center_wrcg.y;
        let u = (dx * self.axis_y.y - dy * self.axis_y.x) / det;
        let v = (self.axis_x.x * dy - self.axis_x.y * dx) / det;
        Some((u, v))
    }

    fn contains_xy(&self, wx: f64, wy: f64, pad_m: f64) -> bool {
        self.local_uv_at_xy(wx, wy).is_some_and(|(u, v)| {
            u.abs() <= self.half_extents[0] + pad_m && v.abs() <= self.half_extents[1] + pad_m
        })
    }

    fn surface_z_at(&self, wx: f64, wy: f64) -> Option<f64> {
        let (u, v) = self.local_uv_at_xy(wx, wy)?;
        Some(self.center_wrcg.z + u * self.axis_x.z + v * self.axis_y.z)
    }
}

fn is_non_tunnel_route_point(
    rp: &RoutePoint,
    surface_sampler: Option<&TerrainSurfaceSampler>,
) -> bool {
    if !rp.pos.x.is_finite() || !rp.pos.y.is_finite() || !rp.pos.z.is_finite() {
        return false;
    }
    let road_z = rp.pos.z as f32;
    !surface_sampler
        .and_then(|s| s.sample_z(rp.pos.x as f32, rp.pos.y as f32))
        .is_some_and(|tz| tz - road_z > crate::road_bake::TUNNEL_COVER_M)
}

fn adjust_water_plane_z_for_route(
    plane: &wrcg_formats::plm::PlmWaterPlane,
    oriented: &OrientedWaterPlane,
    route: &[RoutePoint],
    surface_sampler: Option<&TerrainSurfaceSampler>,
) -> f32 {
    // Never globally drag huge valley/river planes underground because of a single crossing;
    // breached vertices are clamped locally in `clamp_large_water_mesh_for_route`.
    if plane.size_m[0].max(plane.size_m[1]) > WATER_LARGE_PLANE_SIZE_M {
        return plane.position.z;
    }
    let mut max_drop = 0.0f64;
    for rp in route {
        if !is_non_tunnel_route_point(rp, surface_sampler) {
            continue;
        }
        if !oriented.contains_xy(rp.pos.x, rp.pos.y, WATER_ROAD_OVERLAP_PAD_M) {
            continue;
        }
        let Some(surf_z) = oriented.surface_z_at(rp.pos.x, rp.pos.y) else {
            continue;
        };
        let ceiling_z = rp.pos.z - f64::from(WATER_ROAD_CLEARANCE_M);
        if surf_z >= ceiling_z {
            max_drop = max_drop.max(surf_z - ceiling_z);
        }
    }
    plane.position.z - max_drop.min(f64::from(WATER_MAX_GLOBAL_ROUTE_DROP_M)) as f32
}

fn clamp_large_water_mesh_for_route(
    sm: &mut StaticMeshAsset,
    center_wrcg: glam::DVec3,
    cell_radius_m: f64,
    route: &[RoutePoint],
    surface_sampler: Option<&TerrainSurfaceSampler>,
) {
    let Some(lod) = sm.lods.first_mut() else {
        return;
    };
    let r2 = cell_radius_m * cell_radius_m;
    for pos_ue in &mut lod.positions {
        let wx = center_wrcg.x + f64::from(pos_ue[0]) / 100.0;
        let wy = center_wrcg.y - f64::from(pos_ue[1]) / 100.0;
        let mut wz = center_wrcg.z + f64::from(pos_ue[2]) / 100.0;
        let orig_wz = wz;
        for rp in route {
            if !is_non_tunnel_route_point(rp, surface_sampler) {
                continue;
            }
            let dx = rp.pos.x - wx;
            let dy = rp.pos.y - wy;
            if dx * dx + dy * dy <= r2 {
                let ceiling_z = rp.pos.z - f64::from(WATER_ROAD_CLEARANCE_M);
                if wz > ceiling_z {
                    wz = ceiling_z;
                }
            }
        }
        if wz < orig_wz {
            pos_ue[2] = ((wz - center_wrcg.z) * 100.0) as f32;
        }
    }
}

/// Returns `true` when `plane_name` identifies a dynamic puddle water plane regardless of
/// underscore, hyphen, or space separators (e.g. `DYNAMICPUDDLE_SS1_04`, `Dynamic_Puddle_01`).
pub(crate) fn is_dynamic_puddle_water_plane_name(plane_name: &str) -> bool {
    let normalized: String = plane_name
        .chars()
        .filter(|c| !matches!(c, '_' | '-' | ' '))
        .map(|c| c.to_ascii_uppercase())
        .collect();
    normalized.contains("DYNAMICPUDDLE")
}

/// Returns `true` for dry-stage dynamic puddle planes so they are never emitted as
/// hard-edged water sheets (e.g. Kenya, Mexico, Turkey).
pub(crate) fn should_skip_water_plane_mesh(plane_name: &str, is_wet: bool) -> bool {
    !is_wet && is_dynamic_puddle_water_plane_name(plane_name)
}

fn build_water_plane_static_mesh(
    plane: &wrcg_formats::plm::PlmWaterPlane,
    oriented: &OrientedWaterPlane,
    package_path: &str,
    object_name: &str,
    water_mat_ref: &StaticMeshMaterialRef,
) -> StaticMeshAsset {
    let mut lod_builder = StaticMeshLodBuilder::new(1).with_full_precision_uvs(true);
    let n = if plane.size_m[0].max(plane.size_m[1]) > WATER_LARGE_PLANE_SIZE_M {
        WATER_LARGE_GRID_SUBDIVISIONS
    } else {
        WATER_GRID_SUBDIVISIONS
    };
    let hx = plane.half_extents[0];
    let hy = plane.half_extents[1];
    let ax = oriented.axis_x;
    let ay = oriented.axis_y;
    let az = oriented.axis_z;
    let ue_tangent = Vec3::new(ax.x as f32, -ax.y as f32, ax.z as f32).normalize_or(Vec3::X);
    let ue_normal = Vec3::new(az.x as f32, -az.y as f32, az.z as f32).normalize_or(Vec3::Z);
    let tangent = ue_tangent.to_array();
    let normal = ue_normal.to_array();

    let mut grid_pos = Vec::with_capacity((n + 1) * (n + 1));
    for iy in 0..=n {
        let fy = iy as f32 / n as f32;
        let ly = -hy + fy * (2.0 * hy);
        for ix in 0..=n {
            let fx = ix as f32 / n as f32;
            let lx = -hx + fx * (2.0 * hx);
            let local_w = ax * f64::from(lx) + ay * f64::from(ly);
            let local_ue = [
                (local_w.x * 100.0) as f32,
                (-local_w.y * 100.0) as f32,
                (local_w.z * 100.0) as f32,
            ];
            let uv0 = [lx / WATER_UV_TILE_M, ly / WATER_UV_TILE_M];
            grid_pos.push(local_ue);
            lod_builder.add_vertex(local_ue, normal, tangent, uv0);
        }
    }
    let stride = (n + 1) as u32;
    for iy in 0..n as u32 {
        for ix in 0..n as u32 {
            let v00 = iy * stride + ix;
            let v10 = v00 + 1;
            let v01 = v00 + stride;
            let v11 = v01 + 1;
            for (a, b, c) in [(v00, v10, v11), (v00, v11, v01)] {
                let p0 = Vec3::from_array(grid_pos[a as usize]);
                let p1 = Vec3::from_array(grid_pos[b as usize]);
                let p2 = Vec3::from_array(grid_pos[c as usize]);
                if (p1 - p0).cross(p2 - p0).dot(ue_normal) < 0.0 {
                    lod_builder.add_triangle(a, b, c);
                } else {
                    lod_builder.add_triangle(a, c, b);
                }
            }
        }
    }
    let body_setup = BodySetupAggGeom {
        collision_profile: "NoCollision".to_string(),
        ..Default::default()
    };
    StaticMeshAsset::new(
        package_path,
        object_name,
        vec![water_mat_ref.clone()],
        vec![lod_builder.build()],
        body_setup,
    )
}

struct FrozenLakeTextures {
    albedo: (String, String),
    normal: (String, String),
    orm: (String, String),
}

fn emit_frozen_lake_textures(
    stage_name: &str,
    env_dir: &Path,
    env_ue_base: &str,
) -> Result<FrozenLakeTextures> {
    let tex_dir = env_dir.join("Textures");
    fs::create_dir_all(&tex_dir)?;
    let dim = crate::prop_cook::FROZEN_LAKE_TEX_DIM;
    let (albedo_rgba, orm_rgba) = crate::prop_cook::build_frozen_lake_albedo_and_orm_rgba8(dim);

    let albedo_obj = format!("T_{stage_name}FrozenLakeB");
    let albedo_pkg = format!("{env_ue_base}/Textures/{albedo_obj}");
    let albedo_mips = build_bc1_mip_chain(&albedo_rgba, dim, dim)?;
    Texture2DAsset::new(
        albedo_pkg.clone(),
        albedo_obj.clone(),
        PixelFormat::Dxt1,
        dim as i32,
        dim as i32,
        true,
        albedo_mips,
    )
    .with_never_stream(true)
    .write_to_files(&tex_dir.join(format!("{albedo_obj}.uasset")))?;

    let normal_obj = format!("T_{stage_name}FrozenLakeN");
    let normal_pkg = format!("{env_ue_base}/Textures/{normal_obj}");
    let normal_rgba = [128u8, 128, 255, 255].repeat(4 * 4);
    let normal_mips = build_bc5_normal_mip_chain(&normal_rgba, 4, 4)?;
    Texture2DAsset::new(
        normal_pkg.clone(),
        normal_obj.clone(),
        PixelFormat::Bc5,
        4,
        4,
        false,
        normal_mips,
    )
    .with_never_stream(true)
    .write_to_files(&tex_dir.join(format!("{normal_obj}.uasset")))?;

    let orm_obj = format!("T_{stage_name}FrozenLakeL");
    let orm_pkg = format!("{env_ue_base}/Textures/{orm_obj}");
    let orm_mips = build_bc1_mip_chain(&orm_rgba, dim, dim)?;
    Texture2DAsset::new(
        orm_pkg.clone(),
        orm_obj.clone(),
        PixelFormat::Dxt1,
        dim as i32,
        dim as i32,
        false,
        orm_mips,
    )
    .with_never_stream(true)
    .write_to_files(&tex_dir.join(format!("{orm_obj}.uasset")))?;

    Ok(FrozenLakeTextures {
        albedo: (albedo_pkg, albedo_obj),
        normal: (normal_pkg, normal_obj),
        orm: (orm_pkg, orm_obj),
    })
}

fn emit_stage_water_material_ref(
    stage_name: &str,
    is_snow: bool,
    env_dir: &Path,
    env_ue_base: &str,
    donors: &DonorClonerPool,
) -> Result<StaticMeshMaterialRef> {
    let mat_dir = env_dir.join("Materials").join("Water");
    let obj_name = format!("MI_{stage_name}WaterSurface");
    let pkg_path = format!("{env_ue_base}/Materials/Water/{obj_name}");
    let mat_out = mat_dir.join(format!("{obj_name}.uasset"));
    let cloned = if is_snow {
        let tex = emit_frozen_lake_textures(stage_name, env_dir, env_ue_base)?;
        let req = TextureCloneRequest {
            target_package_path: pkg_path.clone(),
            target_object_name: obj_name.clone(),
            diffuse: Some(tex.albedo),
            normal: Some(tex.normal.clone()),
            orm: Some(tex.orm),
            tint_rgba: Some([1.0, 1.0, 1.0, 1.0]),
            global_color_intensity: Some(1.0),
            detail_normal: Some(tex.normal.clone()),
            detail_normal_strength: Some(0.0),
            global_normal_texture: Some(tex.normal),
            specular: Some(crate::prop_cook::FROZEN_LAKE_SPECULAR),
            ..Default::default()
        };
        donors.clone_and_write(DonorArchetype::TintedOpaque, &req, &mat_out)?
    } else {
        let req = WaterSurfaceCloneRequest::natural_river(&pkg_path, &obj_name);
        donors.clone_water_surface_and_write(&req, &mat_out)?
    };
    if cloned {
        Ok(StaticMeshMaterialRef {
            package_path: pkg_path,
            asset_name: obj_name,
            slot_name: "WaterMat".to_string(),
            class_name: MaterialImportClass::MaterialInstanceConstant,
        })
    } else {
        Ok(StaticMeshMaterialRef {
            package_path: STOCK_WATER_MATERIAL_PKG.to_string(),
            asset_name: STOCK_WATER_MATERIAL_OBJ.to_string(),
            slot_name: "WaterMat".to_string(),
            class_name: MaterialImportClass::Material,
        })
    }
}

fn cook_stage_water_material_ref(
    input: &ContentPassInput<'_>,
    donors: &DonorClonerPool,
) -> Result<StaticMeshMaterialRef> {
    emit_stage_water_material_ref(
        &input.stage_cfg.name,
        input.stage_cfg.is_snow(),
        input.env_dir,
        input.env_ue_base,
        donors,
    )
}

fn cook_stage_water_planes(
    input: &ContentPassInput<'_>,
    surface_sampler: Option<&TerrainSurfaceSampler>,
    donors: &DonorClonerPool,
) -> Result<(
    Vec<ue_asset::umap::StaticMeshActorSpec>,
    Vec<wrcg_formats::plm::PlmWaterPlane>,
)> {
    let Some(ir) = input.stage_ir else {
        return Ok((Vec::new(), Vec::new()));
    };
    if ir.water_planes.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let is_wet = is_wet_stage(input.stage_cfg);
    let water_dir = input.env_dir.join("Meshes").join("Water");
    fs::create_dir_all(&water_dir)?;

    let mut water_mat_ref: Option<StaticMeshMaterialRef> = None;
    let mut actors = Vec::new();
    let mut adjusted = Vec::new();
    let mut skipped_dry_puddles = 0usize;
    for (idx, plane) in ir.water_planes.iter().enumerate() {
        if should_skip_water_plane_mesh(&plane.name, is_wet) {
            skipped_dry_puddles += 1;
            continue;
        }
        let Some(oriented) = OrientedWaterPlane::from_plm(plane) else {
            continue;
        };
        let mat_ref = if let Some(existing) = water_mat_ref.as_ref() {
            existing
        } else {
            let cooked = cook_stage_water_material_ref(input, donors)?;
            water_mat_ref.insert(cooked)
        };
        let effective_z =
            adjust_water_plane_z_for_route(plane, &oriented, input.route, surface_sampler);
        let mut adj_plane = plane.clone();
        adj_plane.position.z = effective_z;
        adj_plane.world_transform.w_axis.z = effective_z;

        let clean: String = plane
            .name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let mesh_name = format!("SM_{}Water_{idx:03}_{clean}", input.stage_cfg.name);
        let pkg_path = format!("{}/Meshes/Water/{mesh_name}", input.env_ue_base);
        let actor_name = format!("WrcgWater_{idx:03}_{clean}");
        let mut sm =
            build_water_plane_static_mesh(&adj_plane, &oriented, &pkg_path, &mesh_name, mat_ref);
        if plane.size_m[0].max(plane.size_m[1]) > WATER_LARGE_PLANE_SIZE_M {
            let cell_r = f64::from(plane.size_m[0].max(plane.size_m[1]))
                / WATER_LARGE_GRID_SUBDIVISIONS as f64
                * 0.55;
            clamp_large_water_mesh_for_route(
                &mut sm,
                adj_plane.position.as_dvec3(),
                cell_r,
                input.route,
                surface_sampler,
            );
        }
        sm.write_to_files(&water_dir.join(format!("{mesh_name}.uasset")))?;

        let mut spec = ue_asset::umap::StaticMeshActorSpec::new(actor_name, pkg_path, mesh_name);
        spec.location = [
            (f64::from(plane.position.x) - f64::from(input.shift_m[0])) * 100.0,
            -(f64::from(plane.position.y) - f64::from(input.shift_m[1])) * 100.0,
            (f64::from(effective_z) - f64::from(input.shift_m[2])) * 100.0,
        ];
        spec.max_draw_distance = 0.0;
        spec.cast_shadow = false;
        spec.no_collision = true;
        spec.receives_decals = false;
        actors.push(spec);
        adjusted.push(adj_plane);
    }
    if !actors.is_empty() || skipped_dry_puddles > 0 {
        let mat_label = water_mat_ref
            .as_ref()
            .map_or("none", |m| m.asset_name.as_str());
        eprintln!(
            "[rust-exporter] water planes for {}: emitted {} subdivided {mat_label} meshes ({skipped_dry_puddles} dry puddles skipped, {} degenerate skipped)",
            input.stage_cfg.name,
            actors.len(),
            ir.water_planes
                .len()
                .saturating_sub(actors.len() + skipped_dry_puddles)
        );
    }
    Ok((actors, adjusted))
}

const RIVER_WATER_GRID_CELL_M: f64 = 16.0;
const RIVER_WATER_LARGE_TRI_MAX_CELLS: i64 = 1_024;
const RIVER_BARY_EPS: f64 = 1e-5;

struct RiverWaterTri {
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    denom: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl RiverWaterTri {
    fn from_world_tri(tri: &WorldTri) -> Option<Self> {
        let a = [
            f64::from(tri.0[0]),
            f64::from(tri.0[1]),
            f64::from(tri.0[2]),
        ];
        let b = [
            f64::from(tri.1[0]),
            f64::from(tri.1[1]),
            f64::from(tri.1[2]),
        ];
        let c = [
            f64::from(tri.2[0]),
            f64::from(tri.2[1]),
            f64::from(tri.2[2]),
        ];
        let denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        if !denom.is_finite() || denom.abs() < 1e-9 {
            return None;
        }
        let min_x = a[0].min(b[0]).min(c[0]);
        let max_x = a[0].max(b[0]).max(c[0]);
        let min_y = a[1].min(b[1]).min(c[1]);
        let max_y = a[1].max(b[1]).max(c[1]);
        if !(min_x.is_finite() && max_x.is_finite() && min_y.is_finite() && max_y.is_finite()) {
            return None;
        }
        Some(Self {
            a,
            b,
            c,
            denom,
            min_x,
            max_x,
            min_y,
            max_y,
        })
    }

    fn surface_z_at(&self, wx: f64, wy: f64) -> Option<f64> {
        if wx < self.min_x - 1e-4
            || wx > self.max_x + 1e-4
            || wy < self.min_y - 1e-4
            || wy > self.max_y + 1e-4
        {
            return None;
        }
        let w0 = ((self.b[1] - self.c[1]) * (wx - self.c[0])
            + (self.c[0] - self.b[0]) * (wy - self.c[1]))
            / self.denom;
        let w1 = ((self.c[1] - self.a[1]) * (wx - self.c[0])
            + (self.a[0] - self.c[0]) * (wy - self.c[1]))
            / self.denom;
        let w2 = 1.0 - w0 - w1;
        if w0 >= -RIVER_BARY_EPS && w1 >= -RIVER_BARY_EPS && w2 >= -RIVER_BARY_EPS {
            Some(w0 * self.a[2] + w1 * self.b[2] + w2 * self.c[2])
        } else {
            None
        }
    }
}

struct RiverWaterSurfaceIndex {
    tris: Vec<RiverWaterTri>,
    cells: HashMap<(i32, i32), Vec<usize>>,
    large_tris: Vec<usize>,
}

impl RiverWaterSurfaceIndex {
    fn build(river_tris: &[WorldTri]) -> Self {
        let mut tris = Vec::new();
        let mut cells: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        let mut large_tris = Vec::new();
        let inv = 1.0 / RIVER_WATER_GRID_CELL_M;
        for raw in river_tris {
            let Some(tri) = RiverWaterTri::from_world_tri(raw) else {
                continue;
            };
            let idx = tris.len();
            let cx0 = (tri.min_x * inv).floor() as i32;
            let cx1 = (tri.max_x * inv).floor() as i32;
            let cy0 = (tri.min_y * inv).floor() as i32;
            let cy1 = (tri.max_y * inv).floor() as i32;
            let span_cells = (i64::from(cx1) - i64::from(cx0) + 1)
                .saturating_mul(i64::from(cy1) - i64::from(cy0) + 1);
            tris.push(tri);
            if span_cells > RIVER_WATER_LARGE_TRI_MAX_CELLS {
                large_tris.push(idx);
            } else {
                for cy in cy0..=cy1 {
                    for cx in cx0..=cx1 {
                        cells.entry((cx, cy)).or_default().push(idx);
                    }
                }
            }
        }
        Self {
            tris,
            cells,
            large_tris,
        }
    }

    fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    fn is_submerged(&self, wx: f64, wy: f64, wz: f64) -> bool {
        let cx = (wx / RIVER_WATER_GRID_CELL_M).floor() as i32;
        let cy = (wy / RIVER_WATER_GRID_CELL_M).floor() as i32;
        if let Some(bucket) = self.cells.get(&(cx, cy))
            && bucket.iter().any(|&i| {
                self.tris[i]
                    .surface_z_at(wx, wy)
                    .is_some_and(|sz| wz <= sz + WATER_SUBMERGED_CULL_MARGIN_M)
            })
        {
            return true;
        }
        self.large_tris.iter().any(|&i| {
            self.tris[i]
                .surface_z_at(wx, wy)
                .is_some_and(|sz| wz <= sz + WATER_SUBMERGED_CULL_MARGIN_M)
        })
    }
}

fn cull_submerged_vegetation(
    water_planes: &[wrcg_formats::plm::PlmWaterPlane],
    river_tris: &[WorldTri],
    shift_m: [f32; 3],
    grouped: &mut BTreeMap<(String, i32), Vec<[f64; 16]>>,
    foliage_instances: &mut Vec<FoliageInstance>,
) -> (usize, usize) {
    let planes: Vec<OrientedWaterPlane> = water_planes
        .iter()
        .filter_map(OrientedWaterPlane::from_plm)
        .collect();
    let river_grid = RiverWaterSurfaceIndex::build(river_tris);
    if planes.is_empty() && river_grid.is_empty() {
        return (0, 0);
    }
    let is_submerged = |pos_ue_cm: [f64; 3]| -> bool {
        let wx = pos_ue_cm[0] / 100.0 + f64::from(shift_m[0]);
        let wy = -pos_ue_cm[1] / 100.0 + f64::from(shift_m[1]);
        let wz = pos_ue_cm[2] / 100.0 + f64::from(shift_m[2]);
        planes.iter().any(|p| {
            p.contains_xy(wx, wy, 0.0)
                && p.surface_z_at(wx, wy)
                    .is_some_and(|sz| wz <= sz + WATER_SUBMERGED_CULL_MARGIN_M)
        }) || river_grid.is_submerged(wx, wy, wz)
    };

    let mut grouped_dropped = 0usize;
    for ((species, _), mats) in grouped.iter_mut() {
        if species == "gc_rock" || species == "gc_stone" {
            continue;
        }
        let before = mats.len();
        mats.retain(|m| !is_submerged([m[12], m[13], m[14]]));
        grouped_dropped += before - mats.len();
    }
    grouped.retain(|_, mats| !mats.is_empty());

    let before_fi = foliage_instances.len();
    foliage_instances.retain(|inst| !is_submerged(inst.position_cm));
    (grouped_dropped, before_fi - foliage_instances.len())
}

fn cook_prm_and_props_pass(
    input: &ContentPassInput<'_>,
    donors: &DonorClonerPool,
    tex_lookup: &CookedTextureLookup,
    default_matte_orm: Option<&(String, String)>,
    default_foliage_normal_roughness: Option<&(String, String)>,
    tm: &TerrainAndMaterialsPass,
    progress: PhaseCounter<'_>,
) -> Result<(Vec<PlacedActorEntry>, usize, PropCookOutput)> {
    let (cooked_prm_actors, prm_mats_cloned) = cook_prm_meshes_direct_or_legacy(
        input,
        donors,
        tex_lookup,
        default_foliage_normal_roughness,
        &tm.terrain_pass,
        (&tm.road_mat_pkg, &tm.road_mat_obj),
        progress,
    )?;
    let prop_out = cook_stage_props_if_ir(
        input,
        donors,
        tex_lookup,
        default_matte_orm,
        default_foliage_normal_roughness,
        tm,
        progress,
    )?;
    Ok((cooked_prm_actors, prm_mats_cloned, prop_out))
}

fn cook_stage_props_if_ir(
    input: &ContentPassInput<'_>,
    donors: &DonorClonerPool,
    tex_lookup: &CookedTextureLookup,
    default_matte_orm: Option<&(String, String)>,
    default_foliage_normal_roughness: Option<&(String, String)>,
    tm: &TerrainAndMaterialsPass,
    progress: PhaseCounter<'_>,
) -> Result<PropCookOutput> {
    let Some(ir) = input.stage_ir else {
        return Ok(PropCookOutput::default());
    };
    if ir.prop_instances.is_empty() && ir.decals.is_empty() && ir.cloth_fences.is_empty() {
        return Ok(PropCookOutput::default());
    }
    let out = cook_ir_props_and_decals(&PropCookInput {
        pool: input.pool,
        wrcg_fs: input.wrcg_fs,
        ir,
        stage_cfg: input.stage_cfg,
        route: input.route,
        shift_m: input.shift_m,
        env_dir: input.env_dir,
        env_ue_base: input.env_ue_base,
        donors,
        tex_lookup,
        default_matte_orm,
        default_foliage_normal_roughness,
        default_flat_normal: tm.terrain_pass.surface_textures.flat_normal.as_ref(),
        fallback_mat: (&tm.road_mat_pkg, &tm.road_mat_obj),
        shoulder_conformer: tm.terrain_pass.shoulder_conformer.as_ref(),
        surface_sampler: tm.terrain_pass.surface_sampler.as_ref(),
        // Harmonize gravel/dirt decals against the dominant Section 1 road albedo (not grass-heavy
        // macro .PWS terrain mean), falling back to .PWS mean only when no road diffuse exists.
        terrain_mean_linear_rgb: tm
            .terrain_pass
            .surface_textures
            .dominant_road_mean_linear_rgb
            .or(tm.terrain_mean_linear_rgb),
        tarmac_section1_tris: &tm.terrain_pass.tarmac_section1_road_tris,
        progress: Some(progress),
    })?;
    eprintln!(
        "[rust-exporter] visual props, physics, decals & cloth fences for {}: {} prop meshes ({} static actors, {} BC_PhysicsActor breakables, {} Chaos support slabs, {} clearance-filtered), {} DecalActors, {} cloth fences ({} actors), {} MICs",
        input.stage_cfg.name,
        out.unique_prop_meshes,
        out.prop_actors_placed,
        out.physics_actors_placed,
        out.chaos_support_slabs,
        out.clearance_excluded,
        out.decal_actors_placed,
        out.unique_cloth_meshes,
        out.cloth_actors_placed,
        out.materials_cloned,
    );
    Ok(out)
}

fn cook_prm_meshes_direct_or_legacy(
    input: &ContentPassInput<'_>,
    donors: &DonorClonerPool,
    tex_lookup: &CookedTextureLookup,
    default_foliage_normal_roughness: Option<&(String, String)>,
    terrain_pass: &TerrainDirectPassResult,
    road_mat: (&str, &str),
    progress: PhaseCounter<'_>,
) -> Result<(Vec<PlacedActorEntry>, usize)> {
    let (road_mat_pkg, road_mat_obj) = road_mat;
    let surface_textures = &terrain_pass.surface_textures;
    let terrain_sampler = terrain_pass
        .raw_surface_sampler
        .as_ref()
        .or(terrain_pass.surface_sampler.as_ref());
    if let Some(ir) = input.stage_ir
        && !ir.prm_assets.is_empty()
    {
        cook_ir_prm_meshes(&PrmIrCookInput {
            pool: input.pool,
            ir,
            stage_name: &input.stage_cfg.name,
            shift_m: input.shift_m,
            env_dir: input.env_dir,
            env_ue_base: input.env_ue_base,
            donors,
            tex_lookup,
            matte_orm: surface_textures.matte_orm.as_ref(),
            default_foliage_normal_roughness,
            flat_normal: surface_textures.flat_normal.as_ref(),
            shared_road_simple: surface_textures.road_simple_mat.as_ref(),
            road_simple_v_scale: surface_textures.road_simple_v_scale,
            road_simple_slots: &surface_textures.road_simple_slots,
            raw_terrain: terrain_pass.extracted_terrain.as_ref(),
            gravel_section1_tris: &terrain_pass.gravel_section1_road_tris,
            terrain_sampler,
            fallback_mat_pkg: road_mat_pkg,
            fallback_mat_obj: road_mat_obj,
            is_wet: is_wet_stage(input.stage_cfg),
            progress: Some(progress),
        })
    } else {
        let actors = input.pool.install(|| {
            cook_stage_prm_meshes(
                input.root,
                input.stage_cfg,
                input.shift_m,
                input.env_dir,
                input.env_ue_base,
                road_mat_pkg,
                road_mat_obj,
            )
        })?;
        Ok((actors, 0))
    }
}

fn cook_textures_direct_or_legacy(
    input: &ContentPassInput<'_>,
    terrain_mean_linear_rgb: Option<[f32; 3]>,
    progress: &ProgressReporter<'_>,
) -> Result<Vec<CookedTextureInfo>> {
    if let Some(ir) = input.stage_ir
        && !ir.textures_by_role.is_empty()
    {
        let tex_out_dir = input.env_dir.join("Textures");
        let tex_ue_base = format!("{}/Textures", input.env_ue_base);
        let direct = cook_ir_textures_from_pkg(&IrTextureCookInput {
            pool: input.pool,
            wrcg_fs: input.wrcg_fs,
            ir,
            tex_out_dir: &tex_out_dir,
            tex_ue_base: &tex_ue_base,
            is_snow: input.stage_cfg.is_snow(),
            decals_enabled: input.stage_cfg.decals.unwrap_or(true),
            road_albedo: input.stage_cfg.road_albedo.unwrap_or(1.0) as f32,
            terrain_mean_linear_rgb,
            progress: Some(progress),
        })?;
        if !direct.is_empty() {
            return Ok(direct);
        }
    }
    if let Some(dir) = input.wrcg_stage_dir {
        return Ok(cook_stage_textures(
            input.pool,
            input.root,
            dir,
            input.stage_cfg,
            input.env_dir,
            input.env_ue_base,
        ));
    }
    Ok(Vec::new())
}

struct TerrainDirectPassResult {
    extracted_terrain: Option<ExtractedTerrain>,
    collision_terrain_positions: Option<Vec<[f32; 3]>>,
    shoulder_conformer: Option<RoadShoulderConformer>,
    section1_road_tris: Vec<WorldTri>,
    gravel_section1_road_tris: Vec<WorldTri>,
    tarmac_section1_road_tris: Vec<WorldTri>,
    raw_surface_sampler: Option<TerrainSurfaceSampler>,
    surface_sampler: Option<TerrainSurfaceSampler>,
    surface_textures: StageTerrainSurfaceTextures,
    terrain_npz_arrays: Option<BTreeMap<String, NpyArray>>,
    baked_tiles: Vec<TerrainTile>,
    terrain_actors: Vec<PlacedActorEntry>,
    h2_grid: Option<(Vec<f32>, usize, usize)>,
    albedo_tiles_baked: usize,
    tile_materials_cloned: usize,
    road_tiles: usize,
    gravel_seam_decals: Vec<ue_asset::umap::DecalActorSpec>,
}

impl TerrainDirectPassResult {
    fn empty(
        terrain_npz_arrays: Option<BTreeMap<String, NpyArray>>,
        baked_tiles: Vec<TerrainTile>,
        terrain_actors: Vec<PlacedActorEntry>,
        h2_grid: Option<(Vec<f32>, usize, usize)>,
    ) -> Self {
        Self {
            extracted_terrain: None,
            collision_terrain_positions: None,
            shoulder_conformer: None,
            section1_road_tris: Vec::new(),
            gravel_section1_road_tris: Vec::new(),
            tarmac_section1_road_tris: Vec::new(),
            raw_surface_sampler: None,
            surface_sampler: None,
            surface_textures: StageTerrainSurfaceTextures::default(),
            terrain_npz_arrays,
            baked_tiles,
            terrain_actors,
            h2_grid,
            albedo_tiles_baked: 0,
            tile_materials_cloned: 0,
            road_tiles: 0,
            gravel_seam_decals: Vec::new(),
        }
    }
}

fn log_direct_terrain_summary(
    input: &ContentPassInput<'_>,
    terrain: &ExtractedTerrain,
    cooked: &crate::pipeline_pkg::ExtractedTerrainCookOutput,
) {
    eprintln!(
        "[rust-exporter] direct-from-PWS terrain for {}: {} tiles ({} road-touching @ {}, {} non-road, {} baked BC1 albedo+N with shared matte ORM, {} verts conformed flush to roads), {} tris ({} holes), {} PWS trees, {} PWS ground veg, {}x{} 2m grid",
        terrain.level,
        cooked.baked_tiles.len(),
        cooked.road_tiles,
        input.road_tile_resolution,
        cooked.baked_tiles.len().saturating_sub(cooked.road_tiles),
        cooked.albedo_tiles_baked,
        cooked.terrain_verts_conformed,
        terrain.triangles.len(),
        terrain.hole_triangle_count(),
        terrain.vegetation_trees.len(),
        terrain.vegetation_ground.len(),
        terrain.height_2m_width,
        terrain.height_2m_height,
    );
}

fn cook_terrain_direct_or_legacy(
    input: &ContentPassInput<'_>,
    donors: &DonorClonerPool,
    terrain_mat_pkg: &str,
    terrain_mat_obj: &str,
    pre_extracted_terrain: Option<ExtractedTerrain>,
    progress: &ProgressReporter<'_>,
) -> Result<TerrainDirectPassResult> {
    if let Some(mut et) = pre_extracted_terrain {
        let prm_assets = input
            .stage_ir
            .map_or(&[][..], |ir| ir.prm_assets.as_slice());
        let terrain_layers = input
            .stage_ir
            .map_or(&[][..], |ir| ir.terrain_layers.as_slice());
        let cliff_footprints = input
            .stage_ir
            .map(|ir| collect_roadside_cliff_aabbs(ir, input.route))
            .unwrap_or_default();
        let static_curb_tris = input
            .stage_ir
            .map(collect_static_curb_footprint_tris)
            .unwrap_or_default();
        let static_wall_tris = input
            .stage_ir
            .map(collect_static_wall_footprint_tris)
            .unwrap_or_default();
        let static_tunnel_portal_tris = input
            .stage_ir
            .map(collect_static_tunnel_portal_tris)
            .unwrap_or_default();
        let cooked = cook_extracted_terrain_pass(&ExtractedTerrainCookInput {
            pool: input.pool,
            wrcg_fs: input.wrcg_fs,
            terrain: &et,
            prm_assets,
            cliff_footprints: &cliff_footprints,
            static_curb_tris: &static_curb_tris,
            static_wall_tris: &static_wall_tris,
            static_tunnel_portal_tris: &static_tunnel_portal_tris,
            terrain_layers,
            terrain_tiling: input.stage_ir.map_or(4.0, |ir| ir.terrain_tiling),
            route: input.route,
            shift_m: input.shift_m,
            stage_name: &input.stage_cfg.name,
            env_dir: input.env_dir,
            env_ue_base: input.env_ue_base,
            donors,
            road_albedo: input.stage_cfg.road_albedo.unwrap_or(1.0) as f32,
            road_tile_resolution: input.road_tile_resolution,
            tyre_marks: input.stage_cfg.tyre_marks != Some(false),
            fallback_mat_pkg: terrain_mat_pkg,
            fallback_mat_obj: terrain_mat_obj,
            progress: Some(progress),
        })?;
        // Sync `ExtractedTerrain.positions` to the exact road-conformed vertex elevations used by
        // visual tiles (`0.0 cm` flush), and build a separate collision-only height array for
        // `BakedData` recessed beneath ground `.PRM` roads so wheel raycasts hit road surfaces.
        log_direct_terrain_summary(input, &et, &cooked);
        et.positions = cooked.conformed_positions;
        let collision_terrain_positions = cooked.shoulder_conformer.as_ref().map(|sc| {
            input.pool.install(|| {
                sc.build_collision_terrain_positions(&et.positions, &et.triangles, &et.tri_layers)
            })
        });
        let h2_grid = Some((
            et.heights_2m.clone(),
            et.height_2m_width,
            et.height_2m_height,
        ));
        return Ok(TerrainDirectPassResult {
            extracted_terrain: Some(et),
            collision_terrain_positions,
            shoulder_conformer: cooked.shoulder_conformer,
            section1_road_tris: cooked.section1_road_tris,
            gravel_section1_road_tris: cooked.gravel_section1_road_tris,
            tarmac_section1_road_tris: cooked.tarmac_section1_road_tris,
            raw_surface_sampler: cooked.raw_surface_sampler,
            surface_sampler: cooked.surface_sampler,
            surface_textures: cooked.surface_textures,
            terrain_npz_arrays: None,
            baked_tiles: cooked.baked_tiles,
            terrain_actors: cooked.terrain_actors,
            h2_grid,
            albedo_tiles_baked: cooked.albedo_tiles_baked,
            tile_materials_cloned: cooked.tile_materials_cloned,
            road_tiles: cooked.road_tiles,
            gravel_seam_decals: cooked.gravel_seam_decals,
        });
    }

    let Some(dir) = input.wrcg_stage_dir else {
        return Ok(TerrainDirectPassResult::empty(
            None,
            Vec::new(),
            Vec::new(),
            None,
        ));
    };
    let terrain_dir = dir.join("terrain");
    let (npz, tiles, actors) = cook_terrain_tiles_pass(&TerrainPassContext {
        pool: input.pool,
        terrain_dir: &terrain_dir,
        shift_m: input.shift_m,
        stage_name: &input.stage_cfg.name,
        env_dir: input.env_dir,
        env_ue_base: input.env_ue_base,
        terrain_mat_pkg,
        terrain_mat_obj,
    })?;
    let h2_grid = load_heights_2m_grid(&terrain_dir)?;
    Ok(TerrainDirectPassResult::empty(npz, tiles, actors, h2_grid))
}

struct FoliagePassDeps<'a> {
    terrain_pass: &'a TerrainDirectPassResult,
    water_planes: &'a [wrcg_formats::plm::PlmWaterPlane],
    prop_obstacles: &'a [PropObstacleObb],
    route_side_widths_cm: &'a [[f64; 2]],
    donors: &'a DonorClonerPool,
    tex_lookup: &'a mut CookedTextureLookup,
    default_matte_orm: Option<&'a (String, String)>,
    default_foliage_normal_roughness: Option<&'a (String, String)>,
    fallback_mat: (&'a str, &'a str),
}

fn run_foliage_pass_with_timing(
    input: &ContentPassInput<'_>,
    deps: &mut FoliagePassDeps<'_>,
    timings: &mut StageTimings,
) -> Result<FoliagePassResult> {
    let t = Instant::now();
    let mut native_flora_input = NativeFloraCookInput {
        pool: input.pool,
        wrcg_fs: input.wrcg_fs,
        stage_name: &input.stage_cfg.name,
        env_dir: input.env_dir,
        env_ue_base: input.env_ue_base,
        donors: deps.donors,
        tex_lookup: deps.tex_lookup,
        default_matte_orm: deps.default_matte_orm,
        default_foliage_normal_roughness: deps.default_foliage_normal_roughness,
        is_snow: input.stage_cfg.is_snow(),
        road_albedo: input.stage_cfg.road_albedo.unwrap_or(1.0) as f32,
        fallback_mat: deps.fallback_mat,
    };
    let out = input.pool.install(|| {
        cook_foliage_and_hism_pass(
            input,
            deps.terrain_pass,
            deps.water_planes,
            deps.prop_obstacles,
            deps.route_side_widths_cm,
            &mut native_flora_input,
        )
    })?;
    timings.hism_ms = t.elapsed().as_secs_f64() * 1000.0;
    Ok(out)
}

fn stage_acr_region(cfg: &StageBuildConfig) -> AcrRegion {
    let from_level = AcrRegion::from_stage_hint(&cfg.wrcg_level);
    if from_level != AcrRegion::Generic {
        return from_level;
    }
    cfg.weather_row
        .as_deref()
        .map_or(from_level, AcrRegion::from_stage_hint)
}

fn measure_stage_route_side_widths_cm(
    input: &ContentPassInput<'_>,
    extracted_terrain: Option<&ExtractedTerrain>,
) -> Vec<[f64; 2]> {
    let prm_assets = input
        .stage_ir
        .map_or(&[][..], |ir| ir.prm_assets.as_slice());
    let terrain_layers = input
        .stage_ir
        .map_or(&[][..], |ir| ir.terrain_layers.as_slice());
    let props = input
        .stage_ir
        .map_or(&[][..], |ir| ir.prop_instances.as_slice());
    measure_route_prm_side_widths_cm(
        input.route,
        prm_assets,
        extracted_terrain,
        terrain_layers,
        props,
        stage_acr_region_hint(input.stage_cfg),
    )
}

fn stage_acr_region_hint(cfg: &StageBuildConfig) -> &str {
    if AcrRegion::from_stage_hint(&cfg.wrcg_level) == AcrRegion::Generic {
        cfg.weather_row.as_deref().unwrap_or(&cfg.wrcg_level)
    } else {
        &cfg.wrcg_level
    }
}

fn stage_foliage_region(cfg: &StageBuildConfig) -> FoliageRegion {
    if cfg.is_snow() {
        return FoliageRegion::NordicSnow;
    }
    let from_level = FoliageRegion::from_stage_id(&cfg.wrcg_level);
    if from_level != FoliageRegion::CentralEurope {
        return from_level;
    }
    cfg.weather_row.as_deref().map_or(from_level, |weather| {
        FoliageRegion::from_stage_hint(weather, false)
    })
}

fn stage_crowd_region(cfg: &StageBuildConfig) -> CrowdRegion {
    let from_level = CrowdRegion::from_stage_hint(&cfg.wrcg_level, cfg.is_snow());
    if from_level != CrowdRegion::Alsace {
        return from_level;
    }
    cfg.weather_row.as_deref().map_or(from_level, |weather| {
        CrowdRegion::from_stage_hint(weather, cfg.is_snow())
    })
}

const DEFAULT_CROWN_ROAD_HALF_WIDTH_M: f32 = 3.5;
const MIN_CROWN_ROAD_HALF_WIDTH_M: f32 = 2.5;
const CROWN_MAX_ROAD_HALF_WIDTH_M: f32 = 5.0;
const CROWN_TARMAC_MAX_ROAD_HALF_WIDTH_M: f32 = 3.4;
const CROWN_TREE_SHOULDER_MARGIN_M: f32 = 0.25;
const CROWN_TREE_TRUNK_RATIO: f32 = 0.14;
const CROWN_TREE_TRUNK_MIN_M: f32 = 0.12;
const CROWN_TREE_TRUNK_MAX_M: f32 = 0.18;
const CROWN_TREE_FLOOR_M: f32 = 3.0;
const CROWN_COMPACT_MAX_EXT_M: f32 = 1.8;
const CROWN_COMPACT_MARGIN_M: f32 = 0.30;
const CROWN_COMPACT_SHARE: f32 = 0.35;
const CROWN_COMPACT_FLOOR_M: f32 = 1.8;
const CROWN_SHRUB_PRM_ROAD_CLEAR_M: f32 = 0.45;
const CROWN_SEG_CELL_M: f32 = 16.0;

struct RouteCrownClearanceFilter<'a> {
    /// `(a_m, b_m, left_hw_m, right_hw_m)` in UE5 XY (LH Z-up: `cross < 0` is driver LEFT).
    segments_m: Vec<([f32; 2], [f32; 2], f32, f32)>,
    cells: HashMap<(i32, i32), Vec<usize>>,
    max_hw_m: f32,
    max_query_radius_m: f32,
    road_clearance: Option<&'a RoadClearanceField>,
    shift_m: [f32; 3],
}

impl<'a> RouteCrownClearanceFilter<'a> {
    #[cfg(test)]
    fn from_route_ue_cm(route_ue_cm: &[[f64; 3]], route_side_widths_cm: &[[f64; 2]]) -> Self {
        Self::from_route_ue_cm_with_max_hw(
            route_ue_cm,
            route_side_widths_cm,
            CROWN_MAX_ROAD_HALF_WIDTH_M,
        )
    }

    fn from_route_ue_cm_with_max_hw(
        route_ue_cm: &[[f64; 3]],
        route_side_widths_cm: &[[f64; 2]],
        max_road_hw_m: f32,
    ) -> Self {
        let mut segments_m = Vec::new();
        let mut cells: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        let mut max_hw_m = MIN_CROWN_ROAD_HALF_WIDTH_M;
        let mut push_seg = |a: [f32; 2], b: [f32; 2], left_hw_m: f32, right_hw_m: f32| {
            max_hw_m = max_hw_m.max(left_hw_m).max(right_hw_m);
            let idx = segments_m.len();
            segments_m.push((a, b, left_hw_m, right_hw_m));
            let cx0 = (a[0].min(b[0]) / CROWN_SEG_CELL_M).floor() as i32;
            let cx1 = (a[0].max(b[0]) / CROWN_SEG_CELL_M).floor() as i32;
            let cy0 = (a[1].min(b[1]) / CROWN_SEG_CELL_M).floor() as i32;
            let cy1 = (a[1].max(b[1]) / CROWN_SEG_CELL_M).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    cells.entry((cx, cy)).or_default().push(idx);
                }
            }
        };
        let default_hw = DEFAULT_CROWN_ROAD_HALF_WIDTH_M.min(max_road_hw_m);
        let hw_pair_at = |i: usize| -> [f32; 2] {
            route_side_widths_cm.get(i).map_or([default_hw; 2], |w| {
                [
                    ((w[0] / 100.0) as f32).clamp(MIN_CROWN_ROAD_HALF_WIDTH_M, max_road_hw_m),
                    ((w[1] / 100.0) as f32).clamp(MIN_CROWN_ROAD_HALF_WIDTH_M, max_road_hw_m),
                ]
            })
        };
        if route_ue_cm.len() == 1 {
            let p = [
                (route_ue_cm[0][0] / 100.0) as f32,
                (route_ue_cm[0][1] / 100.0) as f32,
            ];
            if p[0].is_finite() && p[1].is_finite() {
                let [l, r] = hw_pair_at(0);
                push_seg(p, p, l, r);
            }
        } else {
            for (i, win) in route_ue_cm.windows(2).enumerate() {
                let a = [(win[0][0] / 100.0) as f32, (win[0][1] / 100.0) as f32];
                let b = [(win[1][0] / 100.0) as f32, (win[1][1] / 100.0) as f32];
                if a[0].is_finite() && a[1].is_finite() && b[0].is_finite() && b[1].is_finite() {
                    let [l0, r0] = hw_pair_at(i);
                    let [l1, r1] = hw_pair_at(i + 1);
                    push_seg(a, b, l0.max(l1), r0.max(r1));
                }
            }
        }
        Self {
            segments_m,
            cells,
            max_hw_m,
            max_query_radius_m: 32.0,
            road_clearance: None,
            shift_m: [0.0; 3],
        }
    }

    fn with_road_clearance(
        mut self,
        road_clearance: Option<&'a RoadClearanceField>,
        shift_m: [f32; 3],
    ) -> Self {
        self.road_clearance = road_clearance;
        self.shift_m = shift_m;
        self
    }

    fn clears(&self, pos_ue_cm: [f64; 3], scale: f64, crown_radius_m: f32, is_shrub: bool) -> bool {
        // When physical PRM road-edge distance is known for a compact shrub (`height < 3.5 m`),
        // trust the real ribbon boundary over the wider centerline `DEFAULT_HW` fallback so
        // cliff-toe bushes (`0.59..2.17 m` clear) survive while road overlaps stay culled.
        if is_shrub && let Some(field) = self.road_clearance.filter(|f| f.has_road) {
            let wx = (pos_ue_cm[0] * 0.01 + f64::from(self.shift_m[0])) as f32;
            let wy = (-pos_ue_cm[1] * 0.01 + f64::from(self.shift_m[1])) as f32;
            let wz = (pos_ue_cm[2] * 0.01 + f64::from(self.shift_m[2])) as f32;
            let road_d = field.sample_dist_3d_m(wx, wy, wz);
            if road_d.is_finite() {
                return road_d >= CROWN_SHRUB_PRM_ROAD_CLEAR_M;
            }
        }
        if self.segments_m.is_empty() {
            return true;
        }
        let px = (pos_ue_cm[0] / 100.0) as f32;
        let py = (pos_ue_cm[1] / 100.0) as f32;
        let raw_crown_r = crown_radius_m.max(0.0);
        let sc = scale.max(0.0) as f32;
        // Clear tall trees by estimated trunk radius so roadside canopies overhang the track
        // naturally, and compact cacti/bushes (`ext_xy < 1.8 m`) closely behind curbs.
        let is_compact = is_shrub || raw_crown_r < CROWN_COMPACT_MAX_EXT_M;
        let (clearance_pad_m, floor_m) = if is_compact {
            (
                CROWN_COMPACT_MARGIN_M + CROWN_COMPACT_SHARE * raw_crown_r * sc,
                CROWN_COMPACT_FLOOR_M,
            )
        } else {
            let trunk_r = (raw_crown_r * CROWN_TREE_TRUNK_RATIO)
                .clamp(CROWN_TREE_TRUNK_MIN_M, CROWN_TREE_TRUNK_MAX_M);
            (
                CROWN_TREE_SHOULDER_MARGIN_M + trunk_r * sc,
                CROWN_TREE_FLOOR_M,
            )
        };
        let reach_m = (self.max_hw_m + clearance_pad_m + 1.0)
            .max(floor_m)
            .min(self.max_query_radius_m);
        let cell_span = (reach_m / CROWN_SEG_CELL_M).ceil() as i32;
        let cx = (px / CROWN_SEG_CELL_M).floor() as i32;
        let cy = (py / CROWN_SEG_CELL_M).floor() as i32;
        for dy in -cell_span..=cell_span {
            for dx in -cell_span..=cell_span {
                if let Some(indices) = self.cells.get(&(cx + dx, cy + dy)) {
                    for &si in indices {
                        let (a, b, left_hw_m, right_hw_m) = self.segments_m[si];
                        // UE5 XY (LH Z-up, ue_y = -wrcg_y): cross < 0 is driver LEFT (`w[0]`).
                        let cross = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
                        let side_hw_m = if cross < 0.0 {
                            left_hw_m
                        } else if cross > 0.0 {
                            right_hw_m
                        } else {
                            left_hw_m.max(right_hw_m)
                        };
                        let req = (side_hw_m + clearance_pad_m).max(floor_m);
                        if point_to_segment_dist_sq_2d(px, py, a[0], a[1], b[0], b[1]) < req * req {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

fn species_crown_clearance_params(
    species: &str,
    mesh_index: i32,
    foliage_region: FoliageRegion,
    native_flora_meshes: &HashMap<String, CookedNativeFloraMesh>,
) -> Option<(f32, bool)> {
    if is_grass_hism_species(species)
        || is_groundcover_extra_species(species)
        || is_native_dryplant_species(species)
    {
        return None;
    }
    if let Some(cooked) = native_flora_meshes.get(species) {
        let crown_r_m = cooked.bounds.box_extent.x.max(cooked.bounds.box_extent.y) / 100.0;
        let height_m = cooked.bounds.box_extent.z * 2.0 / 100.0;
        // Tall spreading trees (>= 5.0 m) clear by trunk radius so canopies overhang the track
        // naturally; low dense shrubs (< 3.5 m) stay strictly clear via compact clearance.
        let is_shrub = !cooked.is_large_tree || height_m < 3.5;
        return Some((crown_r_m, is_shrub));
    }
    let (_, mesh_obj) =
        regional_tree_mesh(foliage_region, species, mesh_index.unsigned_abs() as usize);
    let is_shrub =
        is_shrub_or_herbaceous_species(species) || is_shrub_or_herbaceous_species(mesh_obj);
    // Use un-normalized base crown radius here because `pipeline_pkg.rs` and far-forest emission
    // already bake `stock_tree_height_scale_factor` into the instance matrix scale.
    Some((stock_tree_crown_radius_m(mesh_obj), is_shrub))
}

fn filter_foliage_by_crown_clearance(
    filter: &RouteCrownClearanceFilter<'_>,
    foliage_region: FoliageRegion,
    native_flora_meshes: &HashMap<String, CookedNativeFloraMesh>,
    grouped: &mut BTreeMap<(String, i32), Vec<[f64; 16]>>,
    foliage_instances: &mut Vec<FoliageInstance>,
) -> (usize, usize) {
    let mut grouped_dropped = 0usize;
    for ((species, mesh_index), mats) in grouped.iter_mut() {
        let Some((crown_r_m, is_shrub)) = species_crown_clearance_params(
            species,
            *mesh_index,
            foliage_region,
            native_flora_meshes,
        ) else {
            continue;
        };
        let before = mats.len();
        mats.retain(|m| {
            let sc = m[0].hypot(m[1]).max(m[10].abs());
            filter.clears([m[12], m[13], m[14]], sc, crown_r_m, is_shrub)
        });
        grouped_dropped += before - mats.len();
    }
    grouped.retain(|_, mats| !mats.is_empty());

    let before_fi = foliage_instances.len();
    foliage_instances.retain(|inst| {
        if inst.is_grass_species() {
            return true;
        }
        let Some((crown_r_m, is_shrub)) = species_crown_clearance_params(
            &inst.species,
            inst.mesh_index,
            foliage_region,
            native_flora_meshes,
        ) else {
            return true;
        };
        filter.clears(inst.position_cm, inst.scale, crown_r_m, is_shrub)
    });
    (grouped_dropped, before_fi - foliage_instances.len())
}

struct FoliagePassResult {
    hism_groups_built: Vec<CookedHismGroup>,
    native_flora_meshes: HashMap<String, CookedNativeFloraMesh>,
    birch_white_bark_mat: Option<(String, String)>,
    foliage_plan: StageFoliagePlan,
    tree_trunk_capsules: Vec<TreeTrunkCapsuleBatch>,
    groundcover_rock_colliders: Vec<GroundcoverRockColliderBatch>,
    textures_cooked: usize,
    orm_textures_cooked: usize,
    materials_cloned: usize,
}

fn extract_foliage_colliders(
    grouped: &BTreeMap<(String, i32), Vec<[f64; 16]>>,
    foliage_region: FoliageRegion,
    route_ue_cm: &[[f64; 3]],
    shift_m: [f32; 3],
    road_clearance: Option<&RoadClearanceField>,
    native_flora_meshes: &HashMap<String, CookedNativeFloraMesh>,
) -> (
    Vec<TreeTrunkCapsuleBatch>,
    Vec<GroundcoverRockColliderBatch>,
) {
    let native_flora_heights_cm: HashMap<String, f32> = native_flora_meshes
        .iter()
        .map(|(k, m)| (k.clone(), m.bounds.box_extent.z * 2.0))
        .collect();
    let collider_ctx = GroupedColliderContext {
        region: foliage_region,
        route_ue_cm,
        shift_m,
        road_clearance,
        native_flora_heights_cm: &native_flora_heights_cm,
    };
    let filtered_grouped;
    let collider_grouped = if grouped.keys().any(|(sp, _)| is_native_dryplant_species(sp)) {
        filtered_grouped = grouped
            .iter()
            .filter(|((sp, _), _)| !is_native_dryplant_species(sp))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect::<BTreeMap<_, _>>();
        &filtered_grouped
    } else {
        grouped
    };
    let tree_trunk_capsules = extract_grouped_tree_trunk_capsules(collider_grouped, &collider_ctx);
    let groundcover_rock_colliders =
        extract_grouped_groundcover_rock_colliders(collider_grouped, &collider_ctx);
    let trunk_count: usize = tree_trunk_capsules.iter().map(|b| b.capsules.len()).sum();
    let rock_count: usize = groundcover_rock_colliders
        .iter()
        .map(|b| b.boxes.len())
        .sum();
    eprintln!(
        "[rust-exporter] tree trunk capsules: {trunk_count} trunks in {} cell batches (PM_WallWoodTreeTrunks, <= {} m route / <= {} m road)",
        tree_trunk_capsules.len(),
        TREE_TRUNK_MAX_ROUTE_DIST_CM / 100.0,
        TREE_TRUNK_MAX_ROAD_DIST_M
    );
    eprintln!(
        "[rust-exporter] groundcover rock colliders: {rock_count} boulders/large stones in {} cell batches (PM_WallRock)",
        groundcover_rock_colliders.len(),
    );
    (tree_trunk_capsules, groundcover_rock_colliders)
}

fn cull_stage_submerged_vegetation(
    stage_ir: Option<&StageSourceIr>,
    water_planes: &[wrcg_formats::plm::PlmWaterPlane],
    shift_m: [f32; 3],
    grouped: &mut BTreeMap<(String, i32), Vec<[f64; 16]>>,
    foliage_instances: &mut Vec<FoliageInstance>,
) {
    let river_tris =
        stage_ir.map_or_else(Vec::new, |ir| collect_river_footprint_tris(&ir.prm_assets));
    let (water_grouped_dropped, water_fi_dropped) = cull_submerged_vegetation(
        water_planes,
        &river_tris,
        shift_m,
        grouped,
        foliage_instances,
    );
    if water_grouped_dropped > 0 || water_fi_dropped > 0 {
        eprintln!(
            "[rust-exporter] water-plane/river culling: dropped {water_grouped_dropped} submerged HISM trees/shrubs and {water_fi_dropped} foliage records ({} river tris)",
            river_tris.len()
        );
    }
}

const NEAR_ROUTE_GRASS_CELL_M: f32 = GRASS_PRIORITY_ROUTE_DIST_M;

struct NearRouteSegIndex {
    segments_m: Vec<([f32; 2], [f32; 2])>,
    cells: HashMap<(i32, i32), Vec<usize>>,
}

impl NearRouteSegIndex {
    fn from_route_ue_cm(route_ue_cm: &[[f64; 3]]) -> Self {
        let mut segments_m = Vec::new();
        let mut cells: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        let mut push_seg = |a: [f32; 2], b: [f32; 2]| {
            let idx = segments_m.len();
            segments_m.push((a, b));
            let cx0 = (a[0].min(b[0]) / NEAR_ROUTE_GRASS_CELL_M).floor() as i32;
            let cx1 = (a[0].max(b[0]) / NEAR_ROUTE_GRASS_CELL_M).floor() as i32;
            let cy0 = (a[1].min(b[1]) / NEAR_ROUTE_GRASS_CELL_M).floor() as i32;
            let cy1 = (a[1].max(b[1]) / NEAR_ROUTE_GRASS_CELL_M).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    cells.entry((cx, cy)).or_default().push(idx);
                }
            }
        };
        if route_ue_cm.len() == 1 {
            let p = [
                (route_ue_cm[0][0] / 100.0) as f32,
                (route_ue_cm[0][1] / 100.0) as f32,
            ];
            if p[0].is_finite() && p[1].is_finite() {
                push_seg(p, p);
            }
        } else {
            for win in route_ue_cm.windows(2) {
                let a = [(win[0][0] / 100.0) as f32, (win[0][1] / 100.0) as f32];
                let b = [(win[1][0] / 100.0) as f32, (win[1][1] / 100.0) as f32];
                if a[0].is_finite() && a[1].is_finite() && b[0].is_finite() && b[1].is_finite() {
                    push_seg(a, b);
                }
            }
        }
        Self { segments_m, cells }
    }

    fn within_dist_m(&self, pos_ue_cm: [f64; 3], max_dist_m: f32) -> bool {
        if self.segments_m.is_empty() {
            return false;
        }
        let px = (pos_ue_cm[0] / 100.0) as f32;
        let py = (pos_ue_cm[1] / 100.0) as f32;
        if !px.is_finite() || !py.is_finite() {
            return false;
        }
        let max_d2 = max_dist_m * max_dist_m;
        let cx = (px / NEAR_ROUTE_GRASS_CELL_M).floor() as i32;
        let cy = (py / NEAR_ROUTE_GRASS_CELL_M).floor() as i32;
        let span = (max_dist_m / NEAR_ROUTE_GRASS_CELL_M).ceil() as i32;
        for dy in -span..=span {
            for dx in -span..=span {
                if let Some(indices) = self.cells.get(&(cx + dx, cy + dy)) {
                    for &si in indices {
                        let (a, b) = self.segments_m[si];
                        if point_to_segment_dist_sq_2d(px, py, a[0], a[1], b[0], b[1]) <= max_d2 {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

/// Cap grass instances down to `max_total` while keeping 100% of near-route roadside grass
/// (`<= 25 m` from route segments or `<= 15 m` from any road mesh) before thinning far-hill grass.
fn cap_grass_protecting_near_route(
    instances: &mut Vec<FoliageInstance>,
    max_total: usize,
    route_ue_cm: &[[f64; 3]],
    road_clearance: Option<&RoadClearanceField>,
    shift_m: [f32; 3],
    prioritize_verge: bool,
) -> usize {
    let grass_total = instances.iter().filter(|i| i.is_grass_species()).count();
    if grass_total <= max_total {
        return 0;
    }
    let has_road = road_clearance.is_some_and(|f| f.has_road);
    if route_ue_cm.is_empty() && !has_road {
        return cap_total_grass_instances(instances, max_total);
    }
    let route_idx = NearRouteSegIndex::from_route_ue_cm(route_ue_cm);
    let is_near_grass = |inst: &FoliageInstance| -> bool {
        if route_idx.within_dist_m(inst.position_cm, GRASS_PRIORITY_ROUTE_DIST_M) {
            return true;
        }
        road_clearance.is_some_and(|field| {
            field.has_road && {
                let wx = (inst.position_cm[0] * 0.01 + f64::from(shift_m[0])) as f32;
                let wy = (-inst.position_cm[1] * 0.01 + f64::from(shift_m[1])) as f32;
                let wz = (inst.position_cm[2] * 0.01 + f64::from(shift_m[2])) as f32;
                field.sample_dist_3d_m(wx, wy, wz) <= GRASS_PRIORITY_ROAD_DIST_M
            }
        })
    };
    let mut kept: Vec<FoliageInstance> = Vec::with_capacity(instances.len());
    let mut far_grass: Vec<FoliageInstance> = Vec::new();
    let mut near_count = 0usize;
    for inst in std::mem::take(instances) {
        if !inst.is_grass_species() {
            kept.push(inst);
        } else if is_near_grass(&inst) {
            near_count += 1;
            kept.push(inst);
        } else {
            far_grass.push(inst);
        }
    }
    let dropped = if near_count >= max_total {
        far_grass.len() + cap_total_grass_instances(&mut kept, max_total)
    } else {
        let far_budget = max_total - near_count;
        let far_dropped = cap_total_grass_instances_prioritized_with_verge(
            &mut far_grass,
            far_budget,
            route_ue_cm,
            road_clearance,
            shift_m,
            prioritize_verge,
        );
        kept.extend(far_grass);
        far_dropped
    };
    *instances = kept;
    dropped
}

fn cull_and_cap_stage_foliage(
    input: &ContentPassInput<'_>,
    water_planes: &[wrcg_formats::plm::PlmWaterPlane],
    route_ue_cm: &[[f64; 3]],
    route_side_widths_cm: &[[f64; 2]],
    foliage_region: FoliageRegion,
    native_meshes: &HashMap<String, CookedNativeFloraMesh>,
    collected: &mut CollectedStageFoliage,
) {
    let is_tarmac = !input.stage_cfg.is_snow()
        && !infer_stage_is_gravel_surface(input.stage_ir, &input.stage_cfg.wrcg_level);
    let max_road_hw_m = if is_tarmac {
        CROWN_TARMAC_MAX_ROAD_HALF_WIDTH_M
    } else {
        CROWN_MAX_ROAD_HALF_WIDTH_M
    };
    let crown_filter = RouteCrownClearanceFilter::from_route_ue_cm_with_max_hw(
        route_ue_cm,
        route_side_widths_cm,
        max_road_hw_m,
    )
    .with_road_clearance(collected.road_clearance.as_ref(), input.shift_m);
    let (crown_grouped_dropped, crown_fi_dropped) = filter_foliage_by_crown_clearance(
        &crown_filter,
        foliage_region,
        native_meshes,
        &mut collected.grouped,
        &mut collected.foliage_instances,
    );
    if crown_grouped_dropped > 0 || crown_fi_dropped > 0 {
        eprintln!(
            "[rust-exporter] crown-radius route clearance: dropped {crown_grouped_dropped} HISM trees/shrubs and {crown_fi_dropped} foliage records"
        );
    }
    cull_stage_submerged_vegetation(
        input.stage_ir,
        water_planes,
        input.shift_m,
        &mut collected.grouped,
        &mut collected.foliage_instances,
    );
    let prioritize_verge =
        !input.stage_cfg.is_snow() && foliage_region == FoliageRegion::Mediterranean && !is_tarmac;
    let grass_dropped = cap_grass_protecting_near_route(
        &mut collected.foliage_instances,
        MAX_TOTAL_GRASS_INSTANCES,
        route_ue_cm,
        collected.road_clearance.as_ref(),
        input.shift_m,
        prioritize_verge,
    );
    if grass_dropped > 0 {
        eprintln!(
            "[rust-exporter] total grass cap: dropped {grass_dropped} excess instances (max {MAX_TOTAL_GRASS_INSTANCES})"
        );
    }
}

fn cook_birch_white_bark_override(
    input: &ContentPassInput<'_>,
    donors: &DonorClonerPool,
    foliage_region: FoliageRegion,
    hism_groups_built: &[CookedHismGroup],
) -> Result<(Option<(String, String)>, usize)> {
    let has_silver_birch = hism_groups_built.iter().any(|g| {
        let (_, mesh_obj) = regional_tree_mesh(
            foliage_region,
            &g.species,
            g.mesh_index.unsigned_abs() as usize,
        );
        crate::pipeline_07::is_silver_birch_mesh(mesh_obj)
    });
    if !(has_silver_birch && donors.has_birch_bark()) {
        return Ok((None, 0));
    }
    let mat_obj = format!("MI_{}BirchWhiteBark", input.stage_cfg.name);
    let mat_pkg = format!("{}/Materials/Foliage/{mat_obj}", input.env_ue_base);
    let mat_dir = input.env_dir.join("Materials").join("Foliage");
    fs::create_dir_all(&mat_dir)?;
    let wrote = donors.clone_birch_white_bark_and_write(
        &mat_pkg,
        &mat_obj,
        &mat_dir.join(format!("{mat_obj}.uasset")),
    )?;
    Ok(if wrote {
        (Some((mat_pkg, mat_obj)), 1)
    } else {
        (None, 0)
    })
}

fn cook_foliage_and_hism_pass(
    input: &ContentPassInput<'_>,
    terrain_pass: &TerrainDirectPassResult,
    water_planes: &[wrcg_formats::plm::PlmWaterPlane],
    prop_obstacles: &[PropObstacleObb],
    route_side_widths_cm: &[[f64; 2]],
    native_flora_input: &mut NativeFloraCookInput<'_>,
) -> Result<FoliagePassResult> {
    let foliage_region = stage_foliage_region(input.stage_cfg);
    let route_ue_cm: Vec<[f64; 3]> = input
        .route
        .iter()
        .map(|p| {
            [
                (p.pos.x - f64::from(input.shift_m[0])) * 100.0,
                -(p.pos.y - f64::from(input.shift_m[1])) * 100.0,
                (p.pos.z - f64::from(input.shift_m[2])) * 100.0,
            ]
        })
        .collect();
    let is_gravel = !input.stage_cfg.is_snow()
        && infer_stage_is_gravel_surface(input.stage_ir, &input.stage_cfg.wrcg_level);
    let cfg = HismClusterBuildInput {
        wrcg_stage_dir: input.wrcg_stage_dir,
        stage_ir: input.stage_ir,
        wrcg_fs: input.wrcg_fs,
        water_planes,
        extracted_terrain: terrain_pass.extracted_terrain.as_ref(),
        h2_grid: terrain_pass.h2_grid.as_ref(),
        surface_sampler: terrain_pass.surface_sampler.as_ref(),
        section1_road_tris: &terrain_pass.section1_road_tris,
        prop_obstacles,
        route: input.route,
        shift_m: input.shift_m,
        emit_groundcover: input.stage_cfg.ground_cover.unwrap_or(true),
        foliage_region,
        is_gravel,
    };
    let mut collected = input.pool.install(|| collect_stage_foliage_groups(&cfg))?;
    let active_flora_uris: BTreeMap<String, String> =
        std::mem::take(&mut collected.native_flora_uris)
            .into_iter()
            .filter(|(k, _)| collected.grouped.keys().any(|(sp, _)| sp == k))
            .collect();
    let native_out = cook_native_flora_meshes(native_flora_input, &active_flora_uris)?;
    cull_and_cap_stage_foliage(
        input,
        water_planes,
        &route_ue_cm,
        route_side_widths_cm,
        foliage_region,
        &native_out.meshes,
        &mut collected,
    );
    let (tree_trunk_capsules, groundcover_rock_colliders) = extract_foliage_colliders(
        &collected.grouped,
        foliage_region,
        &route_ue_cm,
        input.shift_m,
        collected.road_clearance.as_ref(),
        &native_out.meshes,
    );
    let mut hism_groups_built = input.pool.install(|| {
        build_hism_groups_with_bounds(collected.grouped, foliage_region, &native_out.meshes)
    });
    let foliage_plan = partition_stage_foliage(&collected.foliage_instances, &route_ue_cm);
    // Emit each 256 m `PCGGrassContainer` cell as species-specific culled HISM groups with
    // stock RVT override materials so grass blends organically and culls at 100..150 m.
    let grass_groups = input.pool.install(|| {
        build_grass_container_hisms(
            &foliage_plan,
            foliage_region,
            terrain_pass.surface_sampler.as_ref(),
            input.shift_m,
        )
    });
    hism_groups_built.extend(grass_groups);
    let (birch_white_bark_mat, extra_mats_cloned) = cook_birch_white_bark_override(
        input,
        native_flora_input.donors,
        foliage_region,
        &hism_groups_built,
    )?;
    Ok(FoliagePassResult {
        hism_groups_built,
        native_flora_meshes: native_out.meshes,
        birch_white_bark_mat,
        foliage_plan,
        tree_trunk_capsules,
        groundcover_rock_colliders,
        textures_cooked: native_out.textures_cooked,
        orm_textures_cooked: native_out.orm_textures_cooked,
        materials_cloned: native_out.materials_cloned + extra_mats_cloned,
    })
}

fn build_camera_occlusion_grid(
    grid: &[f32],
    w: usize,
    h: usize,
    stage_ir: Option<&StageSourceIr>,
    extracted_terrain: Option<&ExtractedTerrain>,
) -> Vec<f32> {
    let mut occ_grid = grid.to_vec();
    let mut obstacles: Vec<([f64; 3], [f64; 3])> = Vec::new();
    if let Some(et) = extracted_terrain {
        for tree in &et.vegetation_trees {
            if tree.x_m.is_finite() && tree.y_m.is_finite() && tree.z_m.is_finite() {
                let r = f64::from((2.5 * tree.scale).clamp(1.5, 5.0));
                let top_z = f64::from(tree.z_m + (10.0 * tree.scale).clamp(5.0, 22.0));
                let x = f64::from(tree.x_m);
                let y = f64::from(tree.y_m);
                obstacles.push(([x - r, y - r, f64::from(tree.z_m)], [x + r, y + r, top_z]));
            }
        }
    }
    if let Some(ir) = stage_ir {
        for prop in &ir.prop_instances {
            if is_excluded_unanimated_or_floating_prop(&prop.node_name, &prop.psi_path, None) {
                continue;
            }
            if let Some(asset) = ir.prop_catalog.get(&prop.psi_path) {
                let ext = (asset.mesh_bbox_max - asset.mesh_bbox_min) * 0.5;
                let height = ext.z * 2.0;
                if height.is_finite() && (3.0..=40.0).contains(&height) {
                    let t = prop.world_transform.w_axis;
                    let r = f64::from(ext.x.max(ext.y).clamp(1.0, 14.0));
                    let x = f64::from(t.x);
                    let y = f64::from(t.y);
                    let z = f64::from(t.z);
                    obstacles.push(([x - r, y - r, z], [x + r, y + r, z + f64::from(height)]));
                }
            }
        }
    }
    if !obstacles.is_empty() {
        stamp_obstacles_into_occlusion_grid(
            &mut occ_grid,
            w,
            h,
            [-2048.0, -2048.0],
            2.0,
            &obstacles,
        );
    }
    occ_grid
}

fn sample_ground_road_z_from_ir(
    ir: Option<&StageSourceIr>,
    plan: &StageCrowdPlan,
    shift_m: [f32; 3],
) -> Vec<(Vec3, Vec3, Vec3)> {
    let Some(ir) = ir else {
        return Vec::new();
    };
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for sp in &plan.spawners {
        for s in &sp.spectators {
            let wx = (s.position_cm[0] * 0.01 + f64::from(shift_m[0])) as f32;
            let wy = (-s.position_cm[1] * 0.01 + f64::from(shift_m[1])) as f32;
            min_x = min_x.min(wx - 1.0);
            min_y = min_y.min(wy - 1.0);
            max_x = max_x.max(wx + 1.0);
            max_y = max_y.max(wy + 1.0);
        }
    }
    if !min_x.is_finite() {
        return Vec::new();
    }
    let mut tris = Vec::new();
    for asset in &ir.prm_assets {
        if asset.kind == PrmSourceKind::SplineSkinned {
            continue;
        }
        for sec in &asset.prm.sections {
            let Some(lod0) = sec.lods.first() else {
                continue;
            };
            let xf = sec.transform;
            for sub in &lod0.submeshes {
                let n = sub.positions.len();
                for tri in sub.indices.as_chunks::<3>().0 {
                    let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    if i0 >= n || i1 >= n || i2 >= n {
                        continue;
                    }
                    let a = xf.transform_point3(Vec3::from_array(sub.positions[i0]));
                    let b = xf.transform_point3(Vec3::from_array(sub.positions[i1]));
                    let c = xf.transform_point3(Vec3::from_array(sub.positions[i2]));
                    if a.x.max(b.x).max(c.x) < min_x
                        || a.x.min(b.x).min(c.x) > max_x
                        || a.y.max(b.y).max(c.y) < min_y
                        || a.y.min(b.y).min(c.y) > max_y
                    {
                        continue;
                    }
                    tris.push((a, b, c));
                }
            }
        }
    }
    tris
}

fn road_z_at_xy_in_tris(tris: &[(Vec3, Vec3, Vec3)], wx: f32, wy: f32) -> Option<f32> {
    let mut best_z: Option<f32> = None;
    for &(a, b, c) in tris {
        if wx < a.x.min(b.x).min(c.x) - 0.1
            || wx > a.x.max(b.x).max(c.x) + 0.1
            || wy < a.y.min(b.y).min(c.y) - 0.1
            || wy > a.y.max(b.y).max(c.y) + 0.1
        {
            continue;
        }
        let abx = b.x - a.x;
        let aby = b.y - a.y;
        let acx = c.x - a.x;
        let acy = c.y - a.y;
        let det = abx * acy - aby * acx;
        if det.abs() <= 1e-6 {
            continue;
        }
        let apx = wx - a.x;
        let apy = wy - a.y;
        let u = (apx * acy - apy * acx) / det;
        let v = (abx * apy - aby * apx) / det;
        let w = 1.0 - u - v;
        if u >= -0.02 && v >= -0.02 && w >= -0.02 {
            let z =
                (w * a.z + u * b.z + v * c.z).clamp(a.z.min(b.z).min(c.z), a.z.max(b.z).max(c.z));
            if z.is_finite() {
                best_z = Some(best_z.map_or(z, |prev| prev.max(z)));
            }
        }
    }
    best_z
}

fn plan_cameras_atmosphere_and_crowds(
    input: &ContentPassInput<'_>,
    h2_grid: Option<&(Vec<f32>, usize, usize)>,
    extracted_terrain: Option<&ExtractedTerrain>,
    surface_sampler: Option<&TerrainSurfaceSampler>,
    prop_obstacles: &[PropObstacleObb],
) -> (Vec<ReplayCamera>, StageAtmospherePlan, StageCrowdPlan) {
    let replay_cameras = match h2_grid {
        Some((grid, w, h)) if !input.route.is_empty() => {
            let occ_grid =
                build_camera_occlusion_grid(grid, *w, *h, input.stage_ir, extracted_terrain);
            plan_replay_cameras(input.route, &occ_grid, *w, *h, [-2048.0, -2048.0], 2.0)
        }
        _ => Vec::new(),
    };
    let mut atmosphere = build_stage_atmosphere_plan(
        &input.stage_cfg.wrcg_level,
        input.stage_cfg.is_snow(),
        input.route,
        input.shift_m,
        &[],
    );
    if let Some(ir) = input.stage_ir {
        for (idx, occ) in ir.occluders.iter().enumerate() {
            let trs = wrcg_transform_to_ue_trs(occ.world_transform, input.shift_m);
            atmosphere
                .weather_occlusion_volumes
                .push(WeatherOcclusionVolumeSpec {
                    name: format!("WrcgOccluder_{idx:03}"),
                    center_cm: trs.location_cm,
                    yaw_deg: trs.rotation_deg[1],
                    half_extent_cm: [
                        (f64::from(occ.half_extents_m[0]) * trs.scale[0].abs() * 100.0).max(50.0),
                        (f64::from(occ.half_extents_m[1]) * trs.scale[1].abs() * 100.0).max(50.0),
                        (f64::from(occ.half_extents_m[2]) * trs.scale[2].abs() * 100.0).max(50.0),
                    ],
                });
        }
        if input.stage_cfg.lamp_lights.unwrap_or(true) {
            let explicit_lamps = collect_streetlamp_prop_positions_wrcg(ir);
            if !explicit_lamps.is_empty() {
                let street_lamps = generate_night_lamps(
                    input.route,
                    input.shift_m,
                    &explicit_lamps,
                    EnvLitEntityType::PublicProperties,
                );
                atmosphere.night_lamps.extend(street_lamps);
            }
        }
    }
    let crowd_region = stage_crowd_region(input.stage_cfg);
    let crowd_grid = h2_grid.map(|(grid, w, h)| CrowdTerrainGrid {
        heights_m: grid,
        width: *w,
        height: *h,
        origin_xy_m: [-2048.0, -2048.0],
        cell_m: 2.0,
    });
    let crowd_fences = input
        .stage_ir
        .map_or(&[][..], |ir| ir.cloth_fences.as_slice());
    let wrcg_spectators = input
        .stage_ir
        .map_or(&[][..], |ir| ir.wrcg_spectators.as_slice());
    let mut crowd_plan = plan_stage_crowds_with_spectators_and_obstacles(
        input.route,
        input.shift_m,
        crowd_grid,
        crowd_region,
        crowd_fences,
        wrcg_spectators,
        prop_obstacles,
    );
    // Re-snap every spectator/official onto the final conformed terrain triangles (never raw
    // pre-conformed `.PWS` heightfields or buried `.PLM` Z) and lift up to ground road/shoulder Z.
    let road_tris = sample_ground_road_z_from_ir(input.stage_ir, &crowd_plan, input.shift_m);
    if surface_sampler.is_some() || !road_tris.is_empty() {
        snap_crowd_plan_to_surface(
            &mut crowd_plan,
            input.shift_m,
            |wx, wy| {
                surface_sampler
                    .and_then(|s| s.sample_z_and_normal(wx, wy))
                    .map(|(z, n)| (z, n[2].clamp(-1.0, 1.0).acos().to_degrees()))
                    .or_else(|| extracted_terrain.map(|et| (et.sample_height_2m(wx, wy), 0.0)))
            },
            |wx, wy| road_z_at_xy_in_tris(&road_tris, wx, wy),
        );
    }
    (replay_cameras, atmosphere, crowd_plan)
}

struct VerifyAndPackInput<'a> {
    pool: &'a rayon::ThreadPool,
    root: &'a Path,
    legacy_root: &'a Path,
    out_dir: &'a Path,
    opts: &'a ExportOptions,
    installs: &'a InstallsConfig,
    usmap: &'a Usmap,
    stage_cfg: &'a StageBuildConfig,
    stage_entry: Option<&'a wrcg_formats::inventory::WrcgStageEntry>,
    ui_textures: Option<&'a CookedStageUiTextures>,
    route: &'a [RoutePoint],
    timings: &'a mut StageTimings,
}

fn link_or_copy_file(src: &Path, dst: &Path) -> Result<()> {
    if dst.exists() {
        let _ = fs::remove_file(dst);
    }
    if fs::hard_link(src, dst).is_ok() {
        return Ok(());
    }
    fs::copy(src, dst).with_context(|| {
        format!(
            "Failed linking/copying {} -> {}",
            src.display(),
            dst.display()
        )
    })?;
    Ok(())
}

fn ensure_stock_countries_rows(
    retoc: &Path,
    stock_paks: &Path,
    cache_root: &Path,
    usmap: &Usmap,
) -> Result<Vec<String>> {
    let countries_path = cache_root
        .join("acr")
        .join("Content")
        .join("Data")
        .join(MENU_MAIN_REL_DATA_PATH)
        .join("Common")
        .join("DT_Countries.uasset");
    if !countries_path.is_file()
        && retoc.is_file()
        && stock_paks.join("pakchunk1-Windows.utoc").is_file()
    {
        let status = Command::new(retoc)
            .args([
                "to-legacy",
                "--version",
                "UE5_6",
                "--no-shaders",
                "--no-script-objects",
                "-f",
                "DT_Countries",
            ])
            .arg(stock_paks)
            .arg(cache_root)
            .status()
            .with_context(|| format!("Failed to invoke {} for 'DT_Countries'", retoc.display()))?;
        if !status.success() {
            bail!("retoc failed extracting stock menu table filter 'DT_Countries'");
        }
    }
    if !countries_path.is_file() {
        return Ok(Vec::new());
    }
    let dt = ue_asset::DataTableAsset::read_from_files(&countries_path, usmap)?;
    Ok(dt.rows.into_iter().map(|r| r.row_name).collect())
}

const STOCK_MENU_BASELINE_FILTERS: &[&str] = &[
    "Data/Database/Main/Common/DT_Levels.uasset",
    "Data/Database/Main/Common/DT_Countries.uasset",
    "Data/Database/Main/AI/DT_AITrackVariantsCarsData.uasset",
    "Data/UI/Datatable/DT_LoadingScreen.uasset",
    "Data/Database/Main/TrackSelection/DT_Tracks.uasset",
    "Data/Database/Main/TrackSelection/DT_TracksVariants.uasset",
    "Data/Database/Main/TrackSelection/DT_TracksLocations.uasset",
    "Data/Database/Main/TrackSelection/DT_TracksLocationsLogos.uasset",
    "Data/Database/Main/TrackSelection/DT_TracksLocationsBackgrounds.uasset",
    "Data/Database/Main/TrackSelection/DT_TracksTextures.uasset",
];

fn ensure_stock_menu_baseline(
    root: &Path,
    installs: &InstallsConfig,
    usmap: &Usmap,
) -> Result<(
    PathBuf,
    BinaryMenuTables,
    Option<ue_asset::DataTableAsset>,
    Vec<String>,
)> {
    let cache_root = root
        .join("work")
        .join("acr")
        .join("cache")
        .join("stock-menu-baseline");
    let content_data = cache_root.join("acr").join("Content").join("Data");
    let menu_dir = content_data.join(MENU_MAIN_REL_DATA_PATH);
    let countries_path = menu_dir.join("Common").join("DT_Countries.uasset");
    let retoc = root.join("bin").join("retoc").join("retoc.exe");
    let stock_paks = installs.acr_stock_paks();
    let has_all_tables = menu_dir.is_dir()
        && read_binary_menu_tables(&menu_dir, usmap).is_ok_and(|t| {
            MENU_TABLE_STEMS
                .iter()
                .all(|stem| t.keys().any(|k| table_stem(k) == *stem))
        })
        && content_data.join(LOADING_SCREEN_REL_DATA_PATH).is_file()
        && countries_path.is_file();
    if !has_all_tables {
        if !retoc.is_file() || !stock_paks.join("pakchunk1-Windows.utoc").is_file() {
            bail!(
                "Stock ACR menu baseline missing and cannot extract from {}",
                stock_paks.display()
            );
        }
        fs::create_dir_all(&cache_root)?;
        let mut cmd = Command::new(&retoc);
        cmd.args([
            "to-legacy",
            "--version",
            "UE5_6",
            "--no-shaders",
            "--no-script-objects",
        ]);
        for filter in STOCK_MENU_BASELINE_FILTERS {
            cmd.arg("-f").arg(filter);
        }
        let status = cmd
            .arg(&stock_paks)
            .arg(&cache_root)
            .status()
            .with_context(|| {
                format!(
                    "Failed to invoke {} for stock menu baseline",
                    retoc.display()
                )
            })?;
        if !status.success() {
            bail!("retoc failed extracting stock menu baseline tables");
        }
    }
    let country_rows = ensure_stock_countries_rows(&retoc, &stock_paks, &cache_root, usmap)?;
    let tables = filter_managed_menu_tables(&read_binary_menu_tables(&menu_dir, usmap)?);
    let loading_dt = read_binary_loading_screen_table(&content_data, usmap)?;
    Ok((menu_dir, tables, loading_dt, country_rows))
}

fn extract_menu_triplet_tables(
    retoc: &Path,
    stock_paks: &Path,
    menu_triplet: &ue_iostore::TripletInfo,
    tmp_root: &Path,
    usmap: &Usmap,
) -> Result<(BinaryMenuTables, Option<ue_asset::DataTableAsset>)> {
    let src_dir = tmp_root.join("src");
    let out_extract = tmp_root.join("out");
    fs::create_dir_all(&src_dir)?;
    fs::create_dir_all(&out_extract)?;
    for base in ["global.utoc", "global.ucas"] {
        let p = stock_paks.join(base);
        if p.is_file() {
            link_or_copy_file(&p, &src_dir.join(base))?;
        }
    }
    for ext in ["pak", "ucas", "utoc"] {
        let stock_p = stock_paks.join(format!("pakchunk1-Windows.{ext}"));
        if stock_p.is_file() {
            link_or_copy_file(&stock_p, &src_dir.join(format!("pakchunk1-Windows.{ext}")))?;
        }
        let menu_p = menu_triplet.utoc.with_extension(ext);
        link_or_copy_file(
            &menu_p,
            &src_dir.join(format!("{}.{ext}", menu_triplet.stem)),
        )?;
    }
    for filter in [
        "DT_LoadingScreen",
        "DT_AITrackVariantsCarsData",
        "DT_Tracks",
        "DT_Levels",
    ] {
        let status = Command::new(retoc)
            .args([
                "to-legacy",
                "--version",
                "UE5_6",
                "--no-shaders",
                "--no-script-objects",
                "-f",
                filter,
            ])
            .arg(&src_dir)
            .arg(&out_extract)
            .status()
            .with_context(|| {
                format!(
                    "Failed extracting installed menu {} filter '{filter}'",
                    menu_triplet.stem
                )
            })?;
        if !status.success() {
            bail!(
                "retoc failed extracting installed menu {} filter '{filter}'",
                menu_triplet.stem
            );
        }
    }
    let ext_data = out_extract.join("acr").join("Content").join("Data");
    let ext_menu = ext_data.join(MENU_MAIN_REL_DATA_PATH);
    let installed_tables = filter_managed_menu_tables(&read_binary_menu_tables(&ext_menu, usmap)?);
    let installed_ls = read_binary_loading_screen_table(&ext_data, usmap)?;
    Ok((installed_tables, installed_ls))
}

fn load_installed_menu_baseline(
    root: &Path,
    installs: &InstallsConfig,
    usmap: &Usmap,
    out_dir: &Path,
) -> Result<(
    PathBuf,
    BinaryMenuTables,
    Option<ue_asset::DataTableAsset>,
    Vec<String>,
)> {
    let (_, stock_tables, stock_loading_dt, country_rows) =
        ensure_stock_menu_baseline(root, installs, usmap)?;
    let profile = installs.resolved_profile();
    let highest_menu = ue_iostore::scan_triplets(&profile)?
        .into_iter()
        .filter(|t| t.complete && is_managed_menu_stem(&t.stem))
        .max_by(|a, b| {
            a.priority
                .cmp(&b.priority)
                .then_with(|| a.stem.cmp(&b.stem))
        });

    let (eff_tables, eff_loading_dt) = if let Some(menu_triplet) = highest_menu {
        let retoc = root.join("bin").join("retoc").join("retoc.exe");
        let stock_paks = installs.acr_stock_paks();
        let tmp_root = root.join("work").join("acr").join("cache").join(format!(
            "installed-menu-{}",
            stage_core::fs_ops::random_hex(6)
        ));
        let res = extract_menu_triplet_tables(&retoc, &stock_paks, &menu_triplet, &tmp_root, usmap);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp_root);
        let (installed_tables, installed_ls) = res?;
        let merged_tables = filter_managed_menu_tables(&merge_binary_menu_tables(
            &stock_tables,
            &installed_tables,
            &[],
        ));
        let merged_ls = match (&stock_loading_dt, &installed_ls) {
            (Some(base), Some(inc)) => Some(merge_binary_loading_screen(base, inc, &[])),
            (None, Some(inc)) => Some(inc.clone()),
            (Some(base), None) => Some(base.clone()),
            (None, None) => None,
        };
        eprintln!(
            "[rust-exporter] loaded installed menu baseline {} (priority {})",
            menu_triplet.stem, menu_triplet.priority
        );
        (merged_tables, merged_ls)
    } else {
        (stock_tables, stock_loading_dt)
    };

    let base_root = out_dir.join("menu-baseline");
    if base_root.is_dir() {
        let _ = stage_core::fs_ops::remove_dir_retry(&base_root);
    }
    let base_data_dir = base_root.join("acr").join("Content").join("Data");
    let base_menu_dir = base_data_dir.join(MENU_MAIN_REL_DATA_PATH);
    write_binary_menu_tables(&eff_tables, &base_menu_dir, usmap)?;
    if let Some(ref ls) = eff_loading_dt {
        write_binary_loading_screen_table(ls, &base_data_dir, usmap)?;
    }
    Ok((base_menu_dir, eff_tables, eff_loading_dt, country_rows))
}

fn stock_location_background_fallback(tables: &BinaryMenuTables) -> String {
    tables
        .iter()
        .find(|(k, _)| table_stem(k) == "DT_TracksLocationsBackgrounds")
        .and_then(|(_, dt)| dt.row("Wales").or_else(|| dt.rows.first()).map(|r| (dt, r)))
        .and_then(|(dt, r)| match r.fields.get("Value") {
            Some(ue_asset::PropertyValue::SoftObject {
                package_name: (pkg_idx, _),
                ..
            }) => dt.name_at(*pkg_idx).map(str::to_string),
            _ => None,
        })
        .unwrap_or_else(|| "/Game/Data/UITextures/Tracks/T_WalesRally".to_string())
}

fn resolve_stage_location_choice(
    input: &VerifyAndPackInput<'_>,
    tables: &BinaryMenuTables,
    surface_name: &str,
    country_rows: &[String],
) -> (String, Option<StageLocationSpec>) {
    let loc_dt = tables
        .iter()
        .find(|(k, _)| table_stem(k) == "DT_TracksLocations")
        .map(|(_, v)| v);
    if let Some(existing) = input
        .stage_cfg
        .location
        .as_deref()
        .filter(|loc| loc_dt.is_some_and(|dt| dt.row(loc).is_some()))
    {
        return (existing.to_string(), None);
    }
    let country_display = input
        .stage_entry
        .map(|e| e.country.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| stage_core::places::country_for_location(&input.stage_cfg.wrcg_level));
    let label = if country_display.is_empty() {
        "Custom"
    } else {
        country_display
    };
    let row = wrcg_location_row_name(label);
    let country_row = resolve_stock_country_row(country_rows, label);
    let bkg_path = input.ui_textures.map_or_else(
        || stock_location_background_fallback(tables),
        |u| u.background.clone(),
    );
    let logo_path = input
        .ui_textures
        .and_then(|u| u.logo.clone())
        .unwrap_or_else(|| STOCK_GENERIC_LOCATION_LOGO_PATH.to_string());
    (
        row,
        Some(StageLocationSpec {
            display_name: format!("[MOD] {label}"),
            country_row,
            surface: surface_name.to_string(),
            logo_texture_path: logo_path,
            background_texture_path: bkg_path,
        }),
    )
}

fn build_stage_menu_entry_and_extras(
    input: &VerifyAndPackInput<'_>,
    tables: &BinaryMenuTables,
    has_loading_dt: bool,
    country_rows: &[String],
) -> (BinaryStageMenuEntry, BinaryStageMenuExtras) {
    let stage_name = &input.stage_cfg.name;
    let variant_name = input
        .stage_cfg
        .variant_row
        .clone()
        .unwrap_or_else(|| format!("{stage_name}Full"));
    let display_name = input
        .stage_cfg
        .stage_name
        .clone()
        .unwrap_or_else(|| stage_name.clone());
    let surface_name = input.stage_cfg.acr_surface.as_deref().unwrap_or("gravel");
    // Template track/variant must match the WalesS4HafrenSouth donor spine .umap WorldDataLayers
    // (`DL_HafrenSouthFullForward*`), otherwise FsmActionLoadRaceDataLayers dereferences null.
    let template_track_row = "WalesS4HafrenSouth";
    let template_variant_row = "WelesS4HafrenSouthFullForward";
    let (location_row, location_spec) =
        resolve_stage_location_choice(input, tables, surface_name, country_rows);
    let length_km = input.route.last().zip(input.route.first()).map_or(
        input
            .stage_entry
            .map_or(3.0f32, |e| (e.length_m / 1000.0) as f32),
        |(b, a)| ((b.s_m - a.s_m) / 1000.0).max(0.1) as f32,
    );
    let sector_count = tables
        .iter()
        .find(|(k, _)| table_stem(k) == "DT_TracksVariants")
        .and_then(|(_, dt)| dt.row(template_variant_row))
        .and_then(|r| r.fields.get("Sectors"))
        .and_then(|v| match v {
            ue_asset::PropertyValue::Array(items) if !items.is_empty() => Some(items.len()),
            _ => None,
        })
        .unwrap_or(3);
    let pace_multiplier = match input.stage_entry.and_then(|e| e.speed_per_country) {
        Some(wrcg_formats::inventory::WrcgSpeedTier::Low) => 1.05,
        Some(wrcg_formats::inventory::WrcgSpeedTier::High) => 0.96,
        Some(wrcg_formats::inventory::WrcgSpeedTier::Middle) | None => 1.00,
    };
    let weather_row = input
        .stage_cfg
        .weather_distribution
        .as_deref()
        .or(input.stage_cfg.weather_row.as_deref())
        .map(str::to_string);
    let entry = BinaryStageMenuEntry {
        stage_name: stage_name.clone(),
        variant_name,
        display_name,
        location_row,
        template_track_row: template_track_row.to_string(),
        template_variant_row: template_variant_row.to_string(),
        length_km,
    };
    let extras = BinaryStageMenuExtras {
        loading_screen: has_loading_dt.then(|| StageLoadingScreenSpec {
            map_name: stage_name.clone(),
            texture_package_path: input.ui_textures.map_or_else(
                || stage_loading_screen_texture_path(stage_name, stage_name),
                |u| u.loading_wide.clone(),
            ),
        }),
        ui_textures: input.ui_textures.map(|u| StageUiTexturesSpec {
            background_texture_path: Some(u.background.clone()),
            card_texture_path: Some(u.card.clone()),
            lobby_texture_path: Some(u.lobby.clone()),
        }),
        ai_times: tables
            .keys()
            .any(|k| table_stem(k) == AI_TRACK_VARIANTS_CARS_DATA_STEM)
            .then_some(AiTargetTimesSpec {
                surface: surface_name.to_string(),
                sector_lengths_km: vec![length_km / (sector_count as f32); sector_count],
                pace_multiplier,
                reference_row_override: None,
            }),
        location_spec,
        track_metadata: Some(StageTrackMetadataSpec {
            surface: Some(surface_name.to_string()),
            weather_row,
            air_temperature_c: input.stage_cfg.air_temperature_c.map(|t| t as f32),
            road_width_m: input.stage_cfg.road_width_m.map(|w| w as f32),
            start_lat_lon: input.stage_cfg.start_lat_lon,
        }),
    };
    (entry, extras)
}

fn prepare_incoming_menu_dir(input: &VerifyAndPackInput<'_>) -> Result<(PathBuf, PathBuf, String)> {
    let (base_menu_dir, mut tables, mut loading_dt, country_rows) =
        load_installed_menu_baseline(input.root, input.installs, input.usmap, input.out_dir)?;
    let donor_dl = tables
        .iter()
        .find(|(k, _)| table_stem(k) == "DT_TracksVariants")
        .and_then(|(_, dt)| dt.row("WelesS4HafrenSouthFullForward"))
        .and_then(|r| r.fields.get("DataLayers"))
        .cloned();
    let (entry, extras) =
        build_stage_menu_entry_and_extras(input, &tables, loading_dt.is_some(), &country_rows);
    register_stage_in_binary_menu_with_extras(&mut tables, loading_dt.as_mut(), &entry, &extras)?;
    verify_binary_menu_integrity(
        &tables,
        loading_dt.as_ref(),
        &entry.stage_name,
        &entry.variant_name,
        &entry.location_row,
        donor_dl.as_ref(),
    )?;

    let inc_root = input.out_dir.join("menu-incoming");
    if inc_root.is_dir() {
        let _ = stage_core::fs_ops::remove_dir_retry(&inc_root);
    }
    let inc_data_dir = inc_root.join("acr").join("Content").join("Data");
    let inc_menu_dir = inc_data_dir.join(MENU_MAIN_REL_DATA_PATH);
    write_binary_menu_tables(
        &filter_managed_menu_tables(&tables),
        &inc_menu_dir,
        input.usmap,
    )?;
    if let Some(ref ls) = loading_dt {
        write_binary_loading_screen_table(ls, &inc_data_dir, input.usmap)?;
    }
    if !inc_menu_dir
        .join(AI_TRACK_VARIANTS_CARS_DATA_REL_PATH)
        .is_file()
    {
        eprintln!(
            "[rust-exporter] warn: incoming menu dir missing {AI_TRACK_VARIANTS_CARS_DATA_REL_PATH}"
        );
    }
    eprintln!(
        "[rust-exporter] menu registered '{}' ({}) under '{}' (display: {})",
        entry.stage_name,
        entry.variant_name,
        entry.location_row,
        extras
            .location_spec
            .as_ref()
            .map_or(entry.location_row.as_str(), |s| s.display_name.as_str())
    );
    Ok((base_menu_dir, inc_menu_dir, entry.stage_name))
}

fn verify_and_pack_stage(
    input: &mut VerifyAndPackInput<'_>,
    progress: &ProgressReporter<'_>,
) -> Result<(usize, u32, u32, Option<PathBuf>)> {
    let t = Instant::now();
    let legacy_assets = collect_ue_packages(input.legacy_root)?;
    let verify_total = legacy_assets.len();
    let verify_done = AtomicUsize::new(0);
    progress.begin_phase(
        ExportPhase::Verify,
        verify_total,
        ExportPhase::Verify.label(),
    );
    input.pool.install(|| -> Result<()> {
        legacy_assets.par_iter().try_for_each(|path| {
            let res = verify_package_identity(input.legacy_root, path);
            let done = verify_done.fetch_add(1, Ordering::Relaxed) + 1;
            progress.step(
                ExportPhase::Verify,
                done,
                verify_total,
                ExportPhase::Verify.label(),
            );
            res
        })
    })?;
    input.timings.verify_ms = t.elapsed().as_secs_f64() * 1000.0;
    progress.finish_phase(
        ExportPhase::Verify,
        verify_total,
        ExportPhase::Verify.label(),
    );

    let t = Instant::now();
    let (iostore_chunks, iostore_blocks, iostore_utoc_path) = pack_and_verify_iostore(
        input.root,
        input.legacy_root,
        input.out_dir,
        &input.opts.slug,
        input.pool,
        input.timings,
        progress,
    )?;
    if input.opts.install
        && let Some(ref utoc) = iostore_utoc_path
    {
        progress.begin_phase(ExportPhase::Deploy, 1, ExportPhase::Deploy.label());
        let t_dep = Instant::now();
        let (baseline_menu_dir, incoming_menu_dir, active_row) = match prepare_incoming_menu_dir(
            input,
        ) {
            Ok((b, i, row)) => (Some(b), Some(i), vec![row]),
            Err(err) => {
                eprintln!(
                    "[rust-exporter] warn: menu baseline preparation skipped ({err}); deploying stage container only"
                );
                (None, None, Vec::new())
            }
        };
        let deploy_report = deploy_stage_and_menu_with_game_wait_cb(
            &DeployStageSpec {
                slug: input.opts.slug.clone(),
                stage_utoc_src: utoc.clone(),
                menu_utoc_src: None,
                baseline_menu_dir,
                incoming_menu_dir,
                active_track_rows: active_row,
            },
            &DeployOptions {
                tool_root: input.root.to_path_buf(),
                acr_profile: input.installs.resolved_profile(),
                acr_stock_paks: Some(input.installs.acr_stock_paks()),
                usmap_path: Some(input.root.join("bin").join("acr_stage.usmap")),
                wait_for_game_exit: true,
            },
            &|waiting| progress.set_waiting_for_game(waiting),
        )?;
        input.timings.deploy_ms = t_dep.elapsed().as_secs_f64() * 1000.0;
        progress.finish_phase(ExportPhase::Deploy, 1, ExportPhase::Deploy.label());
        eprintln!(
            "[rust-exporter] deployed {} at priority {} -> {}",
            deploy_report.slug,
            deploy_report.patch_priority,
            deploy_report.stage_utoc_dst.display()
        );
    }
    input.timings.iostore_pack_ms = t.elapsed().as_secs_f64() * 1000.0;
    Ok((
        legacy_assets.len(),
        iostore_chunks,
        iostore_blocks,
        iostore_utoc_path,
    ))
}

struct ExportEnv {
    installs: InstallsConfig,
    stage_cfg: StageBuildConfig,
    pool: rayon::ThreadPool,
    usmap: Usmap,
    wrcg_fs: WrcgFs,
    wrcg_stage_dir: Option<PathBuf>,
}

fn prepare_export_env(root: &Path, opts: &ExportOptions) -> Result<ExportEnv> {
    let installs = InstallsConfig::load(root)
        .context("Run `stage-studio configure --wrcg <dir> --acr <dir>` first")?;
    installs.validate()?;

    let wrcg_fs = WrcgFs::new(installs.wrcg.clone(), root.join("work").join("wrcg_fs"));
    let stage_cfg = resolve_stage_config_or_direct(root, &wrcg_fs, &opts.slug)?;

    let allow_paging = std::env::var("WR_TERRAIN_ALLOW_PAGING").as_deref() == Ok("1");
    let budget = WorkerBudget::compute(opts.workers, allow_paging, MemoryBudget::query());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(budget.general_workers.max(1))
        .build()
        .context("Failed to create Rayon worker pool")?;

    let usmap_path = root.join("bin").join("acr_stage.usmap");
    let usmap = Usmap::open(&usmap_path)?;
    eprintln!(
        "[rust-exporter] loaded {} schemas / {} names from {} ({} workers)",
        usmap.schemas.len(),
        usmap.names.len(),
        usmap_path.display(),
        budget.general_workers
    );

    crate::donors::ensure_acr_donors_extracted(root, &installs)?;

    let legacy_dir = root.join("work").join("wrcg").join(&opts.slug);
    let wrcg_stage_dir = legacy_dir.is_dir().then_some(legacy_dir);
    Ok(ExportEnv {
        installs,
        stage_cfg,
        pool,
        usmap,
        wrcg_fs,
        wrcg_stage_dir,
    })
}

fn parse_stage_plm_counts(
    root: &Path,
    stage_cfg: &StageBuildConfig,
) -> Result<(usize, usize, usize)> {
    let plm_path = root
        .join("work")
        .join("wrcg_fs")
        .join("WIN32")
        .join("LEVELS")
        .join(&stage_cfg.wrcg_level)
        .join(format!("{}.PLM", stage_cfg.wrcg_level));
    if !plm_path.is_file() {
        return Ok((0, 0, 0));
    }
    let raw_plm = fs::read(&plm_path)?;
    let scene = read_plm(&raw_plm)
        .with_context(|| format!("Failed to parse PLM {}", plm_path.display()))?;
    Ok((
        scene.nodes.len(),
        scene.components_by_class("Mesh").len(),
        scene.splines().len(),
    ))
}

fn load_route_and_shift(wrcg_stage_dir: &Path) -> Result<(Vec<RoutePoint>, [f32; 3])> {
    let route_csv = wrcg_stage_dir.join("route_centerline_1m.csv");
    let route = if route_csv.is_file() {
        read_route_csv(&route_csv)?
    } else {
        Vec::new()
    };
    let shift_m = if route.is_empty() {
        [0.0, 0.0, 0.0]
    } else {
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sz = 0.0;
        for p in &route {
            sx += p.pos.x;
            sy += p.pos.y;
            sz += p.pos.z;
        }
        let n = route.len() as f64;
        [(sx / n) as f32, (sy / n) as f32, (sz / n) as f32]
    };
    Ok((route, shift_m))
}

fn cook_stage_textures(
    pool: &rayon::ThreadPool,
    root: &Path,
    wrcg_stage_dir: &Path,
    stage_cfg: &StageBuildConfig,
    env_dir: &Path,
    env_ue_base: &str,
) -> Vec<CookedTextureInfo> {
    let ptx_sources = discover_stage_ptx_files(root, wrcg_stage_dir, stage_cfg);
    let is_snow = stage_cfg.is_snow();
    let tex_out_dir = env_dir.join("Textures");
    let tex_ue_base = format!("{env_ue_base}/Textures");

    pool.install(|| {
        ptx_sources
            .par_iter()
            .filter_map(|ptx_path| {
                let road_albedo = stage_cfg.road_albedo.unwrap_or(1.0) as f32;
                match cook_ptx_to_texture2d(
                    ptx_path,
                    &tex_out_dir,
                    &tex_ue_base,
                    is_snow,
                    road_albedo,
                ) {
                    Ok(info) => Some(info),
                    Err(e) => {
                        eprintln!(
                            "[rust-exporter] warn: skipped PTX {}: {e}",
                            ptx_path.display()
                        );
                        None
                    }
                }
            })
            .collect()
    })
}

/// Crowd/prop/vehicle tokens that must NEVER be bound as terrain or road surface textures.
const EXCLUDED_SURFACE_TEXTURE_TOKENS: &[&str] = &[
    "PUBLIC", "HAIR", "CLOTHES", "MARSHAL", "MEDIC", "PRESS", "SAFETY", "BANNER", "TENT", "FLAG",
    "BALLOON", "CAR_", "SIGN", "RADAR", "CADILLAC", "PRIUS", "TAHOE", "CRUISER", "CROWD",
    "AUDIENCE", "HUMAN", "BODY", "HEAD", "SKIN", "FACE", "JACKET", "PANTS", "SHOE", "HELMET",
    "DRIVER", "CODRIVER", "CHAIR", "UMBRELLA", "CAMERA", "PHONE", "_BBNRM",
];

const TERRAIN_PREFERRED_TOKENS: &[&str] = &[
    "TERRAIN", "GRASS", "GRAVEL", "DIRT", "MUD", "SNOW", "GROUND", "SOIL",
];
const TERRAIN_SNOW_PREFERRED_TOKENS: &[&str] = &[
    "SNOW", "ICE", "TERRAIN", "GRASS", "GRAVEL", "DIRT", "MUD", "GROUND", "SOIL",
];
const ROAD_PREFERRED_TOKENS: &[&str] = &[
    "WS_ASPHALT",
    "RS_ASPHALT",
    "ASPHALT",
    "TARMAC",
    "ROAD",
    "GRAVEL",
];

fn is_excluded_surface_texture(tex: &CookedTextureInfo) -> bool {
    let upper = tex.object_name.to_ascii_uppercase();
    if EXCLUDED_SURFACE_TEXTURE_TOKENS
        .iter()
        .any(|tok| upper.contains(tok))
    {
        return true;
    }
    tex.source_vpath.as_deref().is_some_and(|vp| {
        let vp_up = vp.replace('\\', "/").to_ascii_uppercase();
        vp_up.contains("/CROWD/") || vp_up.contains("/VEHICLES/") || vp_up.contains("/CHARACTERS/")
    })
}

fn select_surface_texture<'a>(
    cooked_textures: &'a [CookedTextureInfo],
    role_matches: impl Fn(&CookedTextureInfo) -> bool,
    preferred_tokens: &[&str],
) -> Option<(&'a str, &'a str)> {
    for &tok in preferred_tokens {
        if let Some(found) = cooked_textures.iter().find(|t| {
            role_matches(t)
                && !is_excluded_surface_texture(t)
                && t.object_name.to_ascii_uppercase().contains(tok)
        }) {
            return Some((found.package_path.as_str(), found.object_name.as_str()));
        }
    }
    cooked_textures
        .iter()
        .find(|t| role_matches(t) && !is_excluded_surface_texture(t))
        .map(|t| (t.package_path.as_str(), t.object_name.as_str()))
}

struct SurfaceMaterialTarget<'a> {
    mat_pkg: &'a str,
    mat_obj: &'a str,
    is_snow: bool,
    preferred_tokens: &'a [&'a str],
    default_matte_orm: Option<&'a (String, String)>,
}

fn write_cloned_surface_material(
    donors: &DonorClonerPool,
    env_dir: &Path,
    target: &SurfaceMaterialTarget<'_>,
    cooked_textures: &[CookedTextureInfo],
) -> Result<bool> {
    let diff = select_surface_texture(cooked_textures, |t| t.is_diffuse, target.preferred_tokens)
        .map(|(p, o)| (p.to_string(), o.to_string()));
    let nrm = select_surface_texture(cooked_textures, |t| t.is_normal, target.preferred_tokens)
        .map(|(p, o)| (p.to_string(), o.to_string()));
    let orm = select_surface_texture(cooked_textures, |t| t.is_orm, target.preferred_tokens)
        .map(|(p, o)| (p.to_string(), o.to_string()))
        .or_else(|| target.default_matte_orm.cloned());
    let archetype = if target.is_snow {
        DonorArchetype::Snow
    } else {
        DonorArchetype::Opaque
    };
    let req = TextureCloneRequest {
        target_package_path: target.mat_pkg.to_string(),
        target_object_name: target.mat_obj.to_string(),
        diffuse: diff,
        normal: nrm,
        orm,
        tint_rgba: Some([1.0, 1.0, 1.0, 1.0]),
        ..Default::default()
    };
    let mic_out = env_dir
        .join("Materials")
        .join(format!("{}.uasset", target.mat_obj));
    donors.clone_and_write(archetype, &req, &mic_out)
}

struct SurfaceMaterialBundle<'a> {
    terrain_pkg: &'a str,
    terrain_obj: &'a str,
    road_pkg: &'a str,
    road_obj: &'a str,
    is_snow: bool,
    default_matte_orm: Option<&'a (String, String)>,
}

fn clone_stage_surface_materials(
    donors: &DonorClonerPool,
    env_dir: &Path,
    bundle: &SurfaceMaterialBundle<'_>,
    cooked_textures: &[CookedTextureInfo],
) -> Result<usize> {
    if !donors.has_any() {
        return Ok(0);
    }
    let terrain_tokens = if bundle.is_snow {
        TERRAIN_SNOW_PREFERRED_TOKENS
    } else {
        TERRAIN_PREFERRED_TOKENS
    };
    let mut cloned = 0usize;
    if write_cloned_surface_material(
        donors,
        env_dir,
        &SurfaceMaterialTarget {
            mat_pkg: bundle.terrain_pkg,
            mat_obj: bundle.terrain_obj,
            is_snow: bundle.is_snow,
            preferred_tokens: terrain_tokens,
            default_matte_orm: bundle.default_matte_orm,
        },
        cooked_textures,
    )? {
        cloned += 1;
    }
    if write_cloned_surface_material(
        donors,
        env_dir,
        &SurfaceMaterialTarget {
            mat_pkg: bundle.road_pkg,
            mat_obj: bundle.road_obj,
            is_snow: bundle.is_snow,
            preferred_tokens: ROAD_PREFERRED_TOKENS,
            default_matte_orm: bundle.default_matte_orm,
        },
        cooked_textures,
    )? {
        cloned += 1;
    }
    Ok(cloned)
}

type TerrainPassOutput = (
    Option<BTreeMap<String, NpyArray>>,
    Vec<TerrainTile>,
    Vec<PlacedActorEntry>,
);

struct TerrainPassContext<'a> {
    pool: &'a rayon::ThreadPool,
    terrain_dir: &'a Path,
    shift_m: [f32; 3],
    stage_name: &'a str,
    env_dir: &'a Path,
    env_ue_base: &'a str,
    terrain_mat_pkg: &'a str,
    terrain_mat_obj: &'a str,
}

fn cook_terrain_tiles_pass(ctx: &TerrainPassContext<'_>) -> Result<TerrainPassOutput> {
    let mesh_npz_path = if ctx.terrain_dir.join("terrain_mesh_adj.npz").is_file() {
        ctx.terrain_dir.join("terrain_mesh_adj.npz")
    } else {
        ctx.terrain_dir.join("terrain_mesh.npz")
    };

    let terrain_npz_arrays = if mesh_npz_path.is_file() {
        let raw_npz = fs::read(&mesh_npz_path)?;
        Some(read_npz(&raw_npz)?)
    } else {
        None
    };

    let mut baked_tiles: Vec<TerrainTile> = Vec::new();
    let mut terrain_actors: Vec<PlacedActorEntry> = Vec::new();
    if let Some(ref arrays) = terrain_npz_arrays
        && let (Some(pos_arr), Some(tri_arr), Some(layer_arr)) = (
            arrays.get("positions"),
            arrays.get("triangles"),
            arrays.get("tri_layer"),
        )
    {
        let pos_flat = pos_arr.as_f32()?;
        let positions: Vec<[f32; 3]> = pos_flat.as_chunks::<3>().0.to_vec();
        let tri_flat = tri_arr.as_u32()?;
        let triangles: Vec<[u32; 3]> = tri_flat.as_chunks::<3>().0.to_vec();
        let layers = &layer_arr.data;
        baked_tiles = ctx
            .pool
            .install(|| bake_terrain_tiles(&positions, &triangles, layers, ctx.shift_m));

        let meshes_dir = ctx.env_dir.join("Meshes");
        fs::create_dir_all(&meshes_dir)?;
        let mat_ref = StaticMeshMaterialRef {
            package_path: ctx.terrain_mat_pkg.to_string(),
            asset_name: ctx.terrain_mat_obj.to_string(),
            slot_name: "TerrainMat".to_string(),
            class_name: MaterialImportClass::MaterialInstanceConstant,
        };

        terrain_actors = ctx.pool.install(|| -> Result<Vec<PlacedActorEntry>> {
            baked_tiles
                .par_iter()
                .map(|tile| {
                    let tx_tok = tile_coord_token(tile.tile_x);
                    let ty_tok = tile_coord_token(tile.tile_y);
                    let tile_name = format!("SM_{}Terrain_{tx_tok}_{ty_tok}", ctx.stage_name);
                    let pkg_path = format!("{}/Meshes/{tile_name}", ctx.env_ue_base);
                    let actor_name = format!("WrcgTerrain_{tx_tok}_{ty_tok}");
                    let origin = terrain_tile_origin_cm(tile);
                    let sm = build_terrain_tile_static_mesh(
                        tile, origin, &pkg_path, &tile_name, &mat_ref, None, None,
                    );
                    let uasset_path = meshes_dir.join(format!("{tile_name}.uasset"));
                    sm.write_to_files(&uasset_path)?;
                    Ok((actor_name, pkg_path, tile_name, origin))
                })
                .collect()
        })?;
    }
    Ok((terrain_npz_arrays, baked_tiles, terrain_actors))
}

pub(crate) fn terrain_tile_origin_cm(tile: &TerrainTile) -> [f64; 3] {
    if tile.positions_cm.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in &tile.positions_cm {
        min_x = min_x.min(f64::from(p[0]));
        min_y = min_y.min(f64::from(p[1]));
        max_x = max_x.max(f64::from(p[0]));
        max_y = max_y.max(f64::from(p[1]));
    }
    [
        f64::midpoint(min_x, max_x),
        f64::midpoint(min_y, max_y),
        0.0,
    ]
}

fn load_heights_2m_grid(terrain_dir: &Path) -> Result<Option<(Vec<f32>, usize, usize)>> {
    let h2_path = terrain_dir.join("heights_2m.npy");
    if !h2_path.is_file() {
        return Ok(None);
    }
    let raw = fs::read(&h2_path)?;
    let arr = read_npy(&raw)?;
    if arr.shape.len() == 2 {
        Ok(Some((arr.as_f32()?, arr.shape[1], arr.shape[0])))
    } else {
        Ok(None)
    }
}

fn discover_stage_ptx_files(
    root: &Path,
    wrcg_stage_dir: &Path,
    stage_cfg: &StageBuildConfig,
) -> Vec<PathBuf> {
    let wrcg_win32 = root.join("work").join("wrcg_fs").join("WIN32");
    let mut found = Vec::new();
    let mut seen = std::collections::BTreeSet::new();

    // Primary: map stage texture PNG stems (`GRAPH__ROADS_PROCEDURAL__...png`) directly to cached `.PTX` files.
    let stage_tex_dir = wrcg_stage_dir.join("textures");
    if stage_tex_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&stage_tex_dir)
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("png") {
                continue;
            }
            let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if !stem.contains("__") {
                continue;
            }
            let rel_ptx = format!("{}.PTX", stem.replace("__", "/"));
            let candidate = wrcg_win32.join(&rel_ptx);
            if candidate.is_file() && seen.insert(candidate.clone()) {
                found.push(candidate.clone());
            }
            // Also pull companion `_IOR.PTX` (`StructureMap`) for ACR 0.7 Linear ORM `_L` transcoding!
            let upper = stem.to_ascii_uppercase();
            if let Some(base_len) = upper
                .strip_suffix("_DIFF")
                .or_else(|| upper.strip_suffix("_COL"))
                .or_else(|| upper.strip_suffix("_ALB"))
                .map(str::len)
            {
                let ior_stem = format!("{}_IOR", &stem[..base_len]);
                let ior_candidate = wrcg_win32.join(format!("{}.PTX", ior_stem.replace("__", "/")));
                if ior_candidate.is_file() && seen.insert(ior_candidate.clone()) {
                    found.push(ior_candidate);
                }
            }
        }
    }

    // Fallback: search cached WIN32/GRAPH/ROADS_PROCEDURAL for PTX files matching the stage slug.
    if found.is_empty() {
        let road_dir = wrcg_win32.join("GRAPH").join("ROADS_PROCEDURAL");
        let slug_upper = stage_cfg.slug.to_ascii_uppercase();
        collect_matching_ptx(&road_dir, &slug_upper, &mut found, 32);
    }

    found.sort();
    found
}

fn collect_matching_ptx(dir: &Path, needle_upper: &str, out: &mut Vec<PathBuf>, limit: usize) {
    if out.len() >= limit || !dir.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= limit {
            break;
        }
        let p = entry.path();
        if p.is_dir() {
            collect_matching_ptx(&p, needle_upper, out, limit);
        } else if p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ptx"))
        {
            let name = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_uppercase();
            if needle_upper.is_empty() || name.contains(needle_upper) {
                out.push(p);
            }
        }
    }
}

fn cook_ptx_to_texture2d(
    ptx_path: &Path,
    tex_out_dir: &Path,
    tex_ue_base: &str,
    is_snow: bool,
    road_albedo: f32,
) -> Result<CookedTextureInfo> {
    let raw =
        fs::read(ptx_path).with_context(|| format!("Failed to read PTX {}", ptx_path.display()))?;
    let ptx =
        read_ptx(&raw).with_context(|| format!("Failed to parse PTX {}", ptx_path.display()))?;
    if ptx.mips.is_empty() {
        bail!("PTX has 0 mips");
    }

    let raw_stem = ptx_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Texture");
    let clean_stem: String = raw_stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let object_name = format!("T_{clean_stem}");
    let package_path = format!("{tex_ue_base}/{object_name}");

    let upper = clean_stem.to_ascii_uppercase();
    let is_orm = upper.ends_with("_IOR") || upper.contains("STRUCTURE");
    let is_normal = upper.ends_with("_NRM") || upper.ends_with("_N") || upper.contains("NORMAL");
    let is_diffuse = !is_orm
        && (upper.ends_with("_DIFF")
            || upper.ends_with("_COL")
            || upper.ends_with("_ALB")
            || upper.ends_with("_BASE"));

    // ACR 0.7 PBR `_IOR` (`StructureMap`) -> Linear ORM `_L` (`R=AO, G=Roughness, B=Metallic`).
    if is_orm {
        return cook_orm_ptx(&ptx, &clean_stem, &object_name, tex_ue_base, tex_out_dir);
    }

    let upper_path = ptx_path.to_string_lossy().to_ascii_uppercase();
    let (is_surface_diffuse, tone) = classify_ptx_surface_cooking(&upper_path, is_diffuse, is_snow);

    let (pixel_format, out_w, out_h, srgb, mips) = cook_non_orm_ptx_mips(
        &ptx,
        is_diffuse && !is_normal,
        tone,
        is_surface_diffuse,
        road_albedo,
    )?;

    let tex = Texture2DAsset::new(
        package_path.clone(),
        object_name.clone(),
        pixel_format,
        out_w as i32,
        out_h as i32,
        srgb,
        mips,
    );
    let out_path = tex_out_dir.join(format!("{object_name}.uasset"));
    tex.write_to_files(&out_path)?;

    Ok(CookedTextureInfo {
        package_path,
        object_name,
        is_diffuse,
        is_normal,
        is_orm: false,
        source_vpath: None,
    })
}

/// Losslessly convert `BC5_SNORM` (signed `i8` endpoints `[-128..127]`) blocks into UE 5.6's
/// `DXGI_FORMAT_BC5_UNORM` (`u8` endpoints `[0..255]`) in place.
///
/// Flipping bit 7 (`^= 0x80`) on the 4 endpoint bytes (`[0, 1, 8, 9]`) of every 16-byte BC5 block
/// is a strictly order-preserving bijection from `i8` to `u8` (`-128 -> 0`, `0 -> 128`, `+127 -> 255`),
/// preserving 6-value vs 8-value interpolation mode flags and all 3-bit indices identically.
pub(crate) fn bc5_snorm_to_unorm_in_place(data: &mut [u8]) {
    for block in data.as_chunks_mut::<16>().0 {
        block[0] ^= 0x80;
        block[1] ^= 0x80;
        block[8] ^= 0x80;
        block[9] ^= 0x80;
    }
}

pub(crate) fn passthrough_ptx_mips(ptx: &wrcg_formats::ptx::PtxTexture) -> Vec<Texture2DMip> {
    let is_bc5_snorm = ptx.format == PtxFormat::Bc5Snorm;
    ptx.mips
        .iter()
        .map(|m| {
            let mut data = m.data.clone();
            if is_bc5_snorm {
                bc5_snorm_to_unorm_in_place(&mut data);
            }
            Texture2DMip {
                size_x: m.width as i32,
                size_y: m.height as i32,
                size_z: 1,
                data,
                storage: MipStorage::Inline,
            }
        })
        .collect()
}

fn cook_orm_ptx(
    ptx: &wrcg_formats::ptx::PtxTexture,
    clean_stem: &str,
    object_name: &str,
    tex_ue_base: &str,
    tex_out_dir: &Path,
) -> Result<CookedTextureInfo> {
    let m0 = &ptx.mips[0];
    let rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data)?;
    let (out_w, out_h, orm_mips) =
        transcode_ior_ptx_to_orm_mips(&rgba, m0.width, m0.height, clean_stem)?;
    let orm_obj = format!("{object_name}_L");
    let orm_pkg = format!("{tex_ue_base}/{orm_obj}");
    write_orm_texture_asset(
        orm_pkg.clone(),
        &orm_obj,
        out_w,
        out_h,
        orm_mips,
        tex_out_dir,
    )?;
    Ok(CookedTextureInfo {
        package_path: orm_pkg,
        object_name: orm_obj,
        is_diffuse: false,
        is_normal: false,
        is_orm: true,
        source_vpath: None,
    })
}

/// Maximum edge dimension for re-encoded BC1 diffuse textures (`2048x2048`).
pub(crate) const MAX_REENCODED_DIFFUSE_DIM: u32 = 2048;

/// Returns `true` if decoded RGBA8 pixels contain meaningful alpha cutout (`A < 245`).
pub(crate) fn has_meaningful_alpha_cutout(rgba: &[u8]) -> bool {
    rgba.as_chunks::<4>().0.iter().any(|px| px[3] < 245)
}

/// Pixel-toning policy for non-ORM diffuse `.PTX` textures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PtxToneMode {
    None,
    Road,
    Snow,
    RoadAndSnow,
}

impl PtxToneMode {
    pub(crate) fn from_flags(is_road_diffuse: bool, is_snow: bool) -> Self {
        match (is_road_diffuse, is_snow) {
            (false, false) => Self::None,
            (true, false) => Self::Road,
            (false, true) => Self::Snow,
            (true, true) => Self::RoadAndSnow,
        }
    }
}

/// Resolve `(opaque_surface, tone)` for one `.PTX` diffuse from its uppercase source path.
///
/// Decals (`DECALS/` paths, stems containing `DECAL`, or `D_*` stems) MUST preserve their
/// authored alpha masks and are never opaque road surfaces and never toned: raw `.PLM` decal
/// diffuse + raw `.PLM` `DecalColor` naturally matches the authentic raw WRCG asphalt baked
/// into the terrain tiles. Road diffuses stay opaque `PF_DXT1` and receive the stage's
/// `road_albedo` linear multiplier (matching legacy `_road_tone`).
pub(crate) fn classify_ptx_surface_cooking(
    upper_vpath: &str,
    is_diffuse: bool,
    is_snow: bool,
) -> (bool, PtxToneMode) {
    let upper_stem = Path::new(upper_vpath)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let is_decal = upper_vpath.contains("DECAL")
        || upper_stem.contains("DECAL")
        || upper_stem.starts_with("D_");
    if is_decal {
        return (false, PtxToneMode::None);
    }
    let is_road_line_cutout = [
        "TARMAC_LINES",
        "LINES_GENERIC",
        "ROAD_LINE",
        "MARKING",
        "SOLID_LINE",
    ]
    .iter()
    .any(|tok| upper_vpath.contains(tok));
    if is_road_line_cutout {
        return (false, PtxToneMode::None);
    }
    let is_road = upper_vpath.contains("ROAD")
        || upper_vpath.contains("ASPHALT")
        || upper_vpath.contains("TARMAC")
        || upper_vpath.contains("PAVE");
    let is_terrain = upper_vpath.contains("TERRAIN");
    let is_surface_diffuse = is_diffuse && (is_road || is_terrain);
    let is_normal_or_ior = upper_vpath.contains("_NRM") || upper_vpath.contains("_IOR");
    let should_tone_snow = is_diffuse
        && is_snow
        && !is_normal_or_ior
        && (is_terrain || is_road || upper_vpath.contains("SNOW"));
    let tone = PtxToneMode::from_flags(is_diffuse && is_road, should_tone_snow);
    (is_surface_diffuse, tone)
}

/// Apply the selected RGB tone policy to an RGBA8 buffer in place (alpha untouched).
pub(crate) fn tone_rgba8_rgb(rgba: &mut [u8], tone: PtxToneMode, road_albedo: f32) {
    if matches!(tone, PtxToneMode::None) {
        return;
    }
    let apply_road = matches!(tone, PtxToneMode::Road | PtxToneMode::RoadAndSnow)
        && road_albedo.is_finite()
        && (road_albedo - 1.0).abs() > 1e-6;
    if apply_road {
        for px in rgba.as_chunks_mut::<4>().0 {
            for channel in &mut px[..3] {
                let lin = srgb_to_linear(f32::from(*channel) / 255.0);
                *channel =
                    (linear_to_srgb((lin * road_albedo).clamp(0.0, 1.0)) * 255.0).round() as u8;
            }
        }
    }
    if matches!(tone, PtxToneMode::Snow | PtxToneMode::RoadAndSnow) {
        let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
        for px in rgba.as_chunks::<4>().0 {
            rgb.extend_from_slice(&px[0..3]);
        }
        tone_snow_rgb(&mut rgb);
        for (dst, src) in rgba
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(rgb.as_chunks::<3>().0.iter())
        {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        }
    }
}

/// Cook a non-ORM `.PTX` into UE 5.6 inline mipmaps with ZERO `PF_B8G8R8A8` output:
/// - Untoned non-surface BC1/BC3/BC5/BC7 pass through losslessly (`BC5_SNORM` -> `BC5_UNORM`).
/// - Non-surface `BC3` foliage diffuse with real alpha cutout preserves `PF_DXT5` passthrough.
/// - Calibrated tarmac decal `BC3` diffuses are re-encoded as `PF_DXT5` with RGB luminance
///   calibration and the source BC4 alpha blocks copied verbatim (alpha never altered).
/// - Road/terrain surface diffuses are ALWAYS opaque `PF_DXT1` (alpha forced to 255) and road
///   diffuses get data-driven luminance calibration toward sunlit dry tarmac brightness.
/// - Toned diffuses and uncompressed `Bgra8` sources are capped at `<= 2048x2048` and encoded
///   to inline BC1 (`PF_DXT1`).
pub(crate) fn cook_non_orm_ptx_mips(
    ptx: &wrcg_formats::ptx::PtxTexture,
    srgb_diffuse: bool,
    tone: PtxToneMode,
    opaque_surface: bool,
    road_albedo: f32,
) -> Result<(PixelFormat, u32, u32, bool, Vec<Texture2DMip>)> {
    let passthrough_pf = match ptx.format {
        PtxFormat::Bc1 => Some(PixelFormat::Dxt1),
        PtxFormat::Bc3 => Some(PixelFormat::Dxt5),
        PtxFormat::Bc5Snorm | PtxFormat::Bc5Unorm => Some(PixelFormat::Bc5),
        PtxFormat::Bc7 => Some(PixelFormat::Bc7),
        _ => None,
    };

    if !opaque_surface
        && matches!(tone, PtxToneMode::None)
        && let Some(pf) = passthrough_pf
    {
        let srgb = srgb_diffuse && pf != PixelFormat::Bc5;
        return Ok((pf, ptx.width, ptx.height, srgb, passthrough_ptx_mips(ptx)));
    }

    if !opaque_surface && !matches!(tone, PtxToneMode::None) && ptx.format == PtxFormat::Bc3 {
        let mut mips = Vec::with_capacity(ptx.mips.len());
        for mip in &ptx.mips {
            let mut rgba = decode_surface_rgba8(ptx.format, mip.width, mip.height, &mip.data)?;
            tone_rgba8_rgb(&mut rgba, tone, road_albedo);
            let data =
                encode_rgba_to_bc3_with_source_alpha(&rgba, mip.width, mip.height, &mip.data)?;
            mips.push(Texture2DMip {
                size_x: mip.width as i32,
                size_y: mip.height as i32,
                size_z: 1,
                data,
                storage: MipStorage::Inline,
            });
        }
        return Ok((PixelFormat::Dxt5, ptx.width, ptx.height, srgb_diffuse, mips));
    }

    let m0 = &ptx.mips[0];
    let mut rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data)?;
    if !opaque_surface && ptx.format == PtxFormat::Bc3 && has_meaningful_alpha_cutout(&rgba) {
        return Ok((
            PixelFormat::Dxt5,
            ptx.width,
            ptx.height,
            srgb_diffuse,
            passthrough_ptx_mips(ptx),
        ));
    }

    if !matches!(tone, PtxToneMode::None) {
        tone_rgba8_rgb(&mut rgba, tone, road_albedo);
    }
    if opaque_surface {
        for px in rgba.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
    }

    let (out_w, out_h, capped_rgba) =
        downsample_rgba8_to_max_dim(rgba, m0.width, m0.height, MAX_REENCODED_DIFFUSE_DIM);
    let mips = build_bc1_mip_chain(&capped_rgba, out_w, out_h)?;
    Ok((PixelFormat::Dxt1, out_w, out_h, srgb_diffuse, mips))
}

pub(crate) fn tile_coord_token(v: i32) -> String {
    if v < 0 {
        format!("M{}", -v)
    } else {
        format!("P{v}")
    }
}

/// Compute the terrain tangent aligned to `+X_UE` (exact `dP/du` for planar tile `UV0`) and
/// handedness sign matching `bitangent_hint` (`-Vec3::Y` for WRCG planar `UV0`, `+Vec3::Y` for
/// the legacy `pos / 400.0` fallback).
fn terrain_uv_tangent_and_sign(n: Vec3, bitangent_hint: Vec3) -> ([f32; 3], f32) {
    let raw_t = Vec3::X - n * n.x;
    let t = if raw_t.length_squared() > 1e-8 {
        raw_t.normalize()
    } else {
        (Vec3::Y - n * n.y).normalize_or(Vec3::Y)
    };
    let sign = if n.cross(t).dot(bitangent_hint) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    (t.to_array(), sign)
}

pub(crate) fn build_terrain_tile_static_mesh(
    tile: &TerrainTile,
    origin_cm: [f64; 3],
    package_path: &str,
    object_name: &str,
    mat_ref: &StaticMeshMaterialRef,
    tile_uv_bounds: Option<([f32; 3], [f32; 3])>,
    vertex_colors: Option<&[[u8; 4]]>,
) -> StaticMeshAsset {
    let mut lod_builder = StaticMeshLodBuilder::new(1);
    let bitangent_hint = if tile_uv_bounds.is_some() {
        -Vec3::Y
    } else {
        Vec3::Y
    };
    for (idx, (&pos, &nrm)) in tile
        .positions_cm
        .iter()
        .zip(tile.normals.iter())
        .enumerate()
    {
        let n = Vec3::from_array(nrm).normalize_or(Vec3::Z);
        let (tangent, tangent_sign) = terrain_uv_tangent_and_sign(n, bitangent_hint);
        // Per-tile baked albedo maps [0, 1] directly over WRCG tile bounds `[min_x, min_y, size]`
        // (matching `ExtractedTerrain::bake_tile_albedo_rgba`); legacy fallback uses 4m planar UV.
        let uv0 = if let Some(([min_x_m, min_y_m, size_m], shift_m)) = tile_uv_bounds {
            let wrcg_x = pos[0] / 100.0 + shift_m[0];
            let wrcg_y = -pos[1] / 100.0 + shift_m[1];
            [
                ((wrcg_x - min_x_m) / size_m).clamp(0.0, 1.0),
                ((wrcg_y - min_y_m) / size_m).clamp(0.0, 1.0),
            ]
        } else {
            [pos[0] / 400.0, pos[1] / 400.0]
        };
        let local_pos = [
            pos[0] - origin_cm[0] as f32,
            pos[1] - origin_cm[1] as f32,
            pos[2] - origin_cm[2] as f32,
        ];
        if let Some(bgra) = vertex_colors.and_then(|cols| cols.get(idx).copied()) {
            lod_builder.add_vertex_multi_uv_colored(
                local_pos,
                n.to_array(),
                tangent,
                tangent_sign,
                &[uv0],
                bgra,
            );
        } else {
            lod_builder.add_vertex_multi_uv(
                local_pos,
                n.to_array(),
                tangent,
                tangent_sign,
                vec![uv0],
            );
        }
    }
    for tri in tile.indices.as_chunks::<3>().0 {
        lod_builder.add_triangle(tri[0], tri[1], tri[2]);
    }
    let lod = lod_builder.build();
    // Kunos DM `BakedData` owns 100% of terrain driving physics; leave Chaos `BodySetup` empty
    // (`NoCollision`) so sloped tile AABBs never create floating ceilings blocking Photo Mode!
    let body_setup = BodySetupAggGeom {
        collision_profile: "NoCollision".to_string(),
        ..Default::default()
    };

    StaticMeshAsset::new(
        package_path,
        object_name,
        vec![mat_ref.clone()],
        vec![lod],
        body_setup,
    )
}

/// Cooked per-surface `MI_<Stage>RoadSimple*` slot bound on `Section 1` terrain tiles and
/// matching elevated/tunnel procedural `.PRM` road sections.
#[derive(Debug, Clone)]
pub(crate) struct RoadSimpleCookedSlot {
    pub material_ref: StaticMeshMaterialRef,
    pub v_scale: f32,
    pub diffuse_uri_key: String,
    pub road_blend_layer: Option<ue_asset::material::TerrainPbrLayerSpec>,
    pub surface_class: crate::road_bake::RoadSurfaceClass,
}

/// Additional `cast_shadow = false` terrain-shoulder section bound to a tile's secondary
/// `M_ServiceParkTerrain` material (`MI_<Stage>Terrain_<tx>_<ty>_S<slot>`) when a mixed-luma
/// tarmac tile carries an incompatible secondary road slot with its own `RoadBlend` layer.
pub(crate) struct ExtraSection0Shoulder<'a> {
    pub material_ref: &'a StaticMeshMaterialRef,
    pub tris: &'a [crate::road_bake::Section1RoadTri],
    pub vertex_colors: &'a [[[u8; 4]; 3]],
}

/// Inputs for building a legacy-parity multi-section terrain tile `StaticMesh`
/// (`[MI_Terrain, MI_RoadSimple, MI_RoadSimple_01, ...]`).
pub(crate) struct TwoSectionTerrainMeshInput<'a> {
    pub tile: &'a TerrainTile,
    pub origin_cm: [f64; 3],
    pub package_path: &'a str,
    pub object_name: &'a str,
    pub terrain_mat_ref: &'a StaticMeshMaterialRef,
    pub road_slots: &'a [RoadSimpleCookedSlot],
    pub tile_uv_bounds: ([f32; 3], [f32; 3]),
    /// Dropped outer `.PRM` shoulder triangles welded into Section 0 (`mat = 0`) at exact `z_prm`
    /// with planar tile `UV0` matching the base terrain grid.
    pub section0_shoulder_tris: &'a [crate::road_bake::Section1RoadTri],
    pub section1_tris: &'a [crate::road_bake::Section1RoadTri],
    /// Optional per-vertex UE5 BGRA8 `FColor` buffer for `Section 0` base terrain vertices
    /// (`M_ServiceParkTerrain` 4-layer splat blend). When `Some`, `Section 1` road vertices get
    /// explicit `[0, 0, 0, 0]` BGRA (never `[255, 255, 255, 255]`).
    pub section0_vertex_colors: Option<&'a [[u8; 4]]>,
    /// Optional per-triangle, per-vertex UE5 BGRA8 `FColor` triples aligned with
    /// `section0_shoulder_tris`.
    pub section0_shoulder_vertex_colors: Option<&'a [[[u8; 4]; 3]]>,
    /// Optional secondary per-slot `M_ServiceParkTerrain` shoulder sections emitted right after
    /// primary `s1` and before `Section 1` road ribbons.
    pub extra_section0_shoulders: &'a [ExtraSection0Shoulder<'a>],
}

#[derive(Clone, Copy)]
enum TriVertexColors<'a> {
    None,
    PerTri(&'a [[[u8; 4]; 3]]),
    Constant([u8; 4]),
}

fn append_road_tris_to_lod(
    lod_builder: &mut StaticMeshLodBuilder,
    tris: &[crate::road_bake::Section1RoadTri],
    origin_cm: [f64; 3],
    tile_uv_bounds: ([f32; 3], [f32; 3]),
    planar_tile_uv0: bool,
    road_simple_v_scale: f32,
    tri_vertex_colors: TriVertexColors<'_>,
) {
    let ([min_x_m, min_y_m, size_m], shift_m) = tile_uv_bounds;
    for (tri_idx, tri) in tris.iter().enumerate() {
        let mut vids = [0u32; 3];
        let mut local_pts = [Vec3::ZERO; 3];
        let mut normals = [Vec3::Z; 3];
        let mut uv0s = [[0.0f32; 2]; 3];
        let mut uv1s = [[0.0f32; 2]; 3];
        for k in 0..3 {
            let pm = tri.pos[k];
            let pos_ue = [
                (pm[0] - shift_m[0]) * 100.0,
                -(pm[1] - shift_m[1]) * 100.0,
                (pm[2] - shift_m[2]) * 100.0,
            ];
            let local_pos = [
                pos_ue[0] - origin_cm[0] as f32,
                pos_ue[1] - origin_cm[1] as f32,
                pos_ue[2] - origin_cm[2] as f32,
            ];
            local_pts[k] = Vec3::from_array(local_pos);
            let mut n =
                Vec3::new(tri.nrm[k][0], -tri.nrm[k][1], tri.nrm[k][2]).normalize_or(Vec3::Z);
            if n.z < 0.0 {
                n = -n;
            }
            normals[k] = n;
            uv0s[k] = if planar_tile_uv0 {
                [
                    ((pm[0] - min_x_m) / size_m).clamp(0.0, 1.0),
                    ((pm[1] - min_y_m) / size_m).clamp(0.0, 1.0),
                ]
            } else {
                [tri.uv0[k][0], tri.uv0[k][1] * road_simple_v_scale]
            };
            uv1s[k] = [pos_ue[0] / 400.0, pos_ue[1] / 400.0];
        }
        for k in 0..3 {
            let (tangent, tangent_sign) = if planar_tile_uv0 {
                terrain_uv_tangent_and_sign(normals[k], -Vec3::Y)
            } else {
                prm_uv_tangent_and_sign_ue(
                    local_pts[0].to_array(),
                    local_pts[1].to_array(),
                    local_pts[2].to_array(),
                    uv0s[0],
                    uv0s[1],
                    uv0s[2],
                    normals[k],
                )
            };
            let vert_bgra = match tri_vertex_colors {
                TriVertexColors::None => None,
                TriVertexColors::PerTri(cols) => cols.get(tri_idx).map(|tri_c| tri_c[k]),
                TriVertexColors::Constant(c) => Some(c),
            };
            vids[k] = if let Some(bgra) = vert_bgra {
                lod_builder.add_vertex_multi_uv_colored(
                    local_pts[k].to_array(),
                    normals[k].to_array(),
                    tangent,
                    tangent_sign,
                    &[uv0s[k], uv1s[k]],
                    bgra,
                )
            } else {
                lod_builder.add_vertex_multi_uv(
                    local_pts[k].to_array(),
                    normals[k].to_array(),
                    tangent,
                    tangent_sign,
                    vec![uv0s[k], uv1s[k]],
                )
            };
        }
        // Guarantee UE5 left-handed CW upward winding (`cross.z < 0`).
        let cross_z = (local_pts[1] - local_pts[0])
            .cross(local_pts[2] - local_pts[0])
            .z;
        if cross_z < 0.0 {
            lod_builder.add_triangle(vids[0], vids[1], vids[2]);
        } else {
            lod_builder.add_triangle(vids[0], vids[2], vids[1]);
        }
    }
}

/// Build a 2-section UE 5.6 terrain tile `StaticMeshAsset` matching legacy `SM_Wrcg*Terrain_*`:
/// - Full-precision `f32` UVs (`num_tex_coords = 2`) because road `V` coordinates reach `1248+`.
/// - Section 0 (`mat = 0`): 100% unculled terrain mesh (recessed `-3.0 cm` strictly beneath kept
///   Section 1) plus welded dropped outer `.PRM` shoulder triangles at exact `z_prm`, both with
///   `[0, 1]` planar tile `UV0` and world-aligned `4.0 m/repeat` `UV1`.
/// - Section 1 (`mat = 1`): unwelded ground `.PRM` triangle soup at exact `.PRM` Z (`+0.000 cm`),
///   zero vertex colors (`[0, 0, 0, 0]` when `section0_vertex_colors` is set), zero vertical
///   skirts, road-aligned `UV0`, world-aligned `4.0 m/repeat` `UV1`.
fn append_two_section_base_terrain(
    lod_builder: &mut StaticMeshLodBuilder,
    input: &TwoSectionTerrainMeshInput<'_>,
) {
    let ([min_x_m, min_y_m, size_m], shift_m) = input.tile_uv_bounds;
    let origin_cm = input.origin_cm;
    for (idx, (&pos, &nrm)) in input
        .tile
        .positions_cm
        .iter()
        .zip(input.tile.normals.iter())
        .enumerate()
    {
        let n = Vec3::from_array(nrm).normalize_or(Vec3::Z);
        let (tangent, tangent_sign) = terrain_uv_tangent_and_sign(n, -Vec3::Y);
        let wrcg_x = pos[0] / 100.0 + shift_m[0];
        let wrcg_y = -pos[1] / 100.0 + shift_m[1];
        let uv0 = [
            ((wrcg_x - min_x_m) / size_m).clamp(0.0, 1.0),
            ((wrcg_y - min_y_m) / size_m).clamp(0.0, 1.0),
        ];
        let uv1 = [pos[0] / 400.0, pos[1] / 400.0];
        let local_pos = [
            pos[0] - origin_cm[0] as f32,
            pos[1] - origin_cm[1] as f32,
            pos[2] - origin_cm[2] as f32,
        ];
        if let Some(cols) = input.section0_vertex_colors {
            let bgra = cols.get(idx).copied().unwrap_or([0, 0, 255, 0]);
            lod_builder.add_vertex_multi_uv_colored(
                local_pos,
                n.to_array(),
                tangent,
                tangent_sign,
                &[uv0, uv1],
                bgra,
            );
        } else {
            lod_builder.add_vertex_multi_uv(
                local_pos,
                n.to_array(),
                tangent,
                tangent_sign,
                vec![uv0, uv1],
            );
        }
    }
    for tri in input.tile.indices.as_chunks::<3>().0 {
        lod_builder.add_triangle(tri[0], tri[1], tri[2]);
    }
}

fn append_extra_section0_shoulders(
    lod_builder: &mut StaticMeshLodBuilder,
    materials: &mut Vec<StaticMeshMaterialRef>,
    extras: &[ExtraSection0Shoulder<'_>],
    origin_cm: [f64; 3],
    tile_uv_bounds: ([f32; 3], [f32; 3]),
    has_vc: bool,
) {
    for extra in extras {
        if extra.tris.is_empty() {
            continue;
        }
        let sec_vc = if has_vc {
            TriVertexColors::PerTri(extra.vertex_colors)
        } else {
            TriVertexColors::None
        };
        let sec_first_index = lod_builder.current_index_count();
        append_road_tris_to_lod(
            lod_builder,
            extra.tris,
            origin_cm,
            tile_uv_bounds,
            true,
            1.0,
            sec_vc,
        );
        let mat_idx = materials.len() as i32;
        lod_builder.add_section(
            mat_idx,
            sec_first_index,
            extra.tris.len() as u32,
            true,
            false,
        );
        materials.push(extra.material_ref.clone());
    }
}

pub(crate) fn build_two_section_terrain_tile_static_mesh(
    input: &TwoSectionTerrainMeshInput<'_>,
) -> StaticMeshAsset {
    let mut lod_builder = StaticMeshLodBuilder::new(2).with_full_precision_uvs(true);
    let origin_cm = input.origin_cm;
    let has_vc = input.section0_vertex_colors.is_some();
    append_two_section_base_terrain(&mut lod_builder, input);
    let base_tris = (input.tile.indices.len() / 3) as u32;
    lod_builder.add_section(0, 0, base_tris, true, true);
    if !input.section0_shoulder_tris.is_empty() {
        let shoulder_vc = if has_vc {
            input.section0_shoulder_vertex_colors.map_or(
                TriVertexColors::Constant([0, 0, 255, 0]),
                TriVertexColors::PerTri,
            )
        } else {
            TriVertexColors::None
        };
        let shoulder_first_index = lod_builder.current_index_count();
        append_road_tris_to_lod(
            &mut lod_builder,
            input.section0_shoulder_tris,
            origin_cm,
            input.tile_uv_bounds,
            true,
            1.0,
            shoulder_vc,
        );
        // Split the outer `.PRM` shoulder skirt into its own section sharing material slot 0 so
        // `cast_shadow = false` matches Section 1 RoadSimple and stops casting dark gutter creases
        // onto the recessed terrain bed, while base terrain cliffs retain `cast_shadow = true`.
        lod_builder.add_section(
            0,
            shoulder_first_index,
            input.section0_shoulder_tris.len() as u32,
            true,
            false,
        );
    }

    let mut materials = vec![input.terrain_mat_ref.clone()];
    append_extra_section0_shoulders(
        &mut lod_builder,
        &mut materials,
        input.extra_section0_shoulders,
        origin_cm,
        input.tile_uv_bounds,
        has_vc,
    );
    if !input.section1_tris.is_empty() && !input.road_slots.is_empty() {
        let mut tris_by_slot: BTreeMap<usize, Vec<crate::road_bake::Section1RoadTri>> =
            BTreeMap::new();
        for &tri in input.section1_tris {
            let raw_slot = usize::from(tri.material_slot);
            let slot_idx = if raw_slot < input.road_slots.len() {
                raw_slot
            } else {
                0
            };
            tris_by_slot.entry(slot_idx).or_default().push(tri);
        }
        let sec1_vc = if has_vc {
            TriVertexColors::Constant([0, 0, 0, 0])
        } else {
            TriVertexColors::None
        };
        for (slot_idx, slot_tris) in tris_by_slot {
            let slot = &input.road_slots[slot_idx];
            let sec_first_index = lod_builder.current_index_count();
            append_road_tris_to_lod(
                &mut lod_builder,
                &slot_tris,
                origin_cm,
                input.tile_uv_bounds,
                false,
                slot.v_scale,
                sec1_vc,
            );
            let mat_idx = materials.len() as i32;
            // Disable shadow casting on the flush road ribbon so it never throws phantom dark
            // strips onto the `-3.0 cm` recessed Section 0 terrain bed.
            lod_builder.add_section(
                mat_idx,
                sec_first_index,
                slot_tris.len() as u32,
                true,
                false,
            );
            materials.push(slot.material_ref.clone());
        }
    }

    let body_setup = BodySetupAggGeom {
        collision_profile: "NoCollision".to_string(),
        ..Default::default()
    };
    StaticMeshAsset::new(
        input.package_path,
        input.object_name,
        materials,
        vec![lod_builder.build()],
        body_setup,
    )
}

fn decode_npy_strings(arr: &NpyArray) -> Vec<String> {
    match arr.dtype {
        NpyDType::Unicode(n) if n > 0 => arr
            .data
            .chunks_exact(n * 4)
            .map(|chunk| {
                let mut s = String::new();
                for &ch_bytes in chunk.as_chunks::<4>().0 {
                    let cp = u32::from_le_bytes(ch_bytes);
                    if cp == 0 {
                        break;
                    }
                    if let Some(c) = char::from_u32(cp) {
                        s.push(c);
                    }
                }
                s
            })
            .collect(),
        NpyDType::Bytes(n) if n > 0 => arr
            .data
            .chunks_exact(n)
            .map(|chunk| {
                let end = chunk.iter().position(|&b| b == 0).unwrap_or(chunk.len());
                String::from_utf8_lossy(&chunk[..end]).into_owned()
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn decode_npy_u16_or_u32(arr: &NpyArray) -> Vec<u32> {
    match arr.dtype {
        NpyDType::U8 => arr.data.iter().map(|&b| u32::from(b)).collect(),
        NpyDType::U16 => arr
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u32::from(u16::from_le_bytes(c)))
            .collect(),
        NpyDType::U32 => arr
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect(),
        NpyDType::I32 => arr
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c).max(0) as u32)
            .collect(),
        _ => Vec::new(),
    }
}

pub(crate) fn add_grouped_collision_meshes(
    builder: &mut BakedCollisionBuilder,
    stage_name: &str,
    prefix: &str,
    positions_m: &[[f32; 3]],
    buckets: BTreeMap<(String, String), Vec<[u32; 3]>>,
    shift_m: [f32; 3],
) -> Result<()> {
    for ((owner_suffix, physmat), tris) in buckets {
        if tris.is_empty() {
            continue;
        }
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut verts: Vec<[f32; 3]> = Vec::new();
        let mut indices: Vec<u32> = Vec::with_capacity(tris.len() * 3);
        for tri in tris {
            let mut ltri = [0u32; 3];
            for (k, &orig) in tri.iter().enumerate() {
                let lv = *remap.entry(orig).or_insert_with(|| {
                    let idx = verts.len() as u32;
                    let p = positions_m[orig as usize];
                    verts.push([p[0] - shift_m[0], p[1] - shift_m[1], p[2] - shift_m[2]]);
                    idx
                });
                ltri[k] = lv;
            }
            indices.extend_from_slice(&ltri);
        }
        let owner = format!("PersistentLevel.{stage_name}{prefix}{owner_suffix}");
        builder.add_ue_mesh(owner, &verts, indices, &physmat, true)?;
    }
    Ok(())
}

fn collect_terrain_collision_meshes(
    builder: &mut BakedCollisionBuilder,
    arrays: &BTreeMap<String, NpyArray>,
    stage_name: &str,
    shift_m: [f32; 3],
    region: AcrRegion,
) -> Result<()> {
    let (Some(pos_arr), Some(tri_arr), Some(layer_arr)) = (
        arrays.get("positions"),
        arrays.get("triangles"),
        arrays.get("tri_layer"),
    ) else {
        return Ok(());
    };
    let layer_names = arrays
        .get("layer_names")
        .map(decode_npy_strings)
        .unwrap_or_default();
    let pos_flat = pos_arr.as_f32()?;
    let positions: Vec<[f32; 3]> = pos_flat.as_chunks::<3>().0.to_vec();
    let tri_flat = tri_arr.as_u32()?;
    let mut buckets: BTreeMap<(String, String), Vec<[u32; 3]>> = BTreeMap::new();
    for (&tri_c, &raw_layer) in tri_flat
        .as_chunks::<3>()
        .0
        .iter()
        .zip(layer_arr.data.iter())
    {
        if (raw_layer & 0x80) != 0 {
            continue;
        }
        let layer_idx = (raw_layer & 0x7F) as usize;
        let lname = layer_names.get(layer_idx).map_or("grass", String::as_str);
        let physmat = wrcg_surface_to_regional_physmat(lname, region).to_string();
        let p0 = positions[tri_c[0] as usize];
        let tx = (p0[0] / 256.0).floor() as i32;
        let ty = (p0[1] / 256.0).floor() as i32;
        let key = (
            format!(
                "_{}_{}_{}",
                tile_coord_token(tx),
                tile_coord_token(ty),
                layer_idx
            ),
            physmat,
        );
        buckets.entry(key).or_default().push(tri_c);
    }
    add_grouped_collision_meshes(
        builder,
        stage_name,
        "TerrainCol",
        &positions,
        buckets,
        shift_m,
    )
}

fn collect_prm_collision_meshes(
    builder: &mut BakedCollisionBuilder,
    prm_npz: &Path,
    stage_name: &str,
    shift_m: [f32; 3],
    region: AcrRegion,
) -> Result<()> {
    if !prm_npz.is_file() {
        return Ok(());
    }
    let raw = fs::read(prm_npz)?;
    let arrays = read_npz(&raw)?;
    let (Some(pos_arr), Some(tri_arr)) = (arrays.get("positions"), arrays.get("triangles")) else {
        return Ok(());
    };
    let pos_flat = pos_arr.as_f32()?;
    let positions: Vec<[f32; 3]> = pos_flat.as_chunks::<3>().0.to_vec();
    let tri_flat = tri_arr.as_u32()?;
    let pieces = arrays
        .get("tri_piece")
        .map(decode_npy_u16_or_u32)
        .unwrap_or_default();
    let surfs = arrays
        .get("tri_surface")
        .map(decode_npy_u16_or_u32)
        .unwrap_or_default();
    let surf_names = arrays
        .get("surface_names")
        .map(decode_npy_strings)
        .unwrap_or_default();

    let mut buckets: BTreeMap<(String, String), Vec<[u32; 3]>> = BTreeMap::new();
    for (i, &tri_c) in tri_flat.as_chunks::<3>().0.iter().enumerate() {
        let piece_id = pieces.get(i).copied().unwrap_or(0);
        let surf_id = surfs.get(i).copied().unwrap_or(0) as usize;
        let sname = surf_names.get(surf_id).map_or("asphalt", String::as_str);
        let physmat = wrcg_surface_to_regional_physmat(sname, region).to_string();
        let key = (format!("{piece_id:03}_{surf_id:02}"), physmat);
        buckets.entry(key).or_default().push(tri_c);
    }
    add_grouped_collision_meshes(builder, stage_name, "Road", &positions, buckets, shift_m)
}

fn collect_extra_collision_meshes(
    builder: &mut BakedCollisionBuilder,
    extra_npz: &Path,
    stage_name: &str,
    shift_m: [f32; 3],
    region: AcrRegion,
) -> Result<()> {
    if !extra_npz.is_file() {
        return Ok(());
    }
    let raw = fs::read(extra_npz)?;
    let arrays = read_npz(&raw)?;
    let (Some(pos_arr), Some(tri_arr)) = (arrays.get("positions"), arrays.get("triangles")) else {
        return Ok(());
    };
    let pos_flat = pos_arr.as_f32()?;
    let positions: Vec<[f32; 3]> = pos_flat.as_chunks::<3>().0.to_vec();
    let tri_flat = tri_arr.as_u32()?;
    let surfs = arrays
        .get("tri_surface")
        .map(decode_npy_u16_or_u32)
        .unwrap_or_default();
    let surf_names = arrays
        .get("surface_names")
        .map(decode_npy_strings)
        .unwrap_or_default();
    let cats = arrays
        .get("tri_category")
        .map(decode_npy_u16_or_u32)
        .unwrap_or_default();
    let cat_names = arrays
        .get("category_names")
        .map(decode_npy_strings)
        .unwrap_or_default();
    let clutter_id = cat_names.iter().position(|c| c == "clutter");

    let mut buckets: BTreeMap<(String, String), Vec<[u32; 3]>> = BTreeMap::new();
    for (i, &tri_c) in tri_flat.as_chunks::<3>().0.iter().enumerate() {
        if let Some(cid) = clutter_id
            && cats.get(i).copied() == Some(cid as u32)
        {
            continue;
        }
        let surf_id = surfs.get(i).copied().unwrap_or(0) as usize;
        let sname = surf_names.get(surf_id).map_or("concrete", String::as_str);
        let physmat = wrcg_surface_to_regional_physmat(sname, region).to_string();
        let key = (format!("{surf_id:02}"), physmat);
        buckets.entry(key).or_default().push(tri_c);
    }
    add_grouped_collision_meshes(
        builder, stage_name, "ExtraCol", &positions, buckets, shift_m,
    )
}

struct BakedDataPassInput<'a> {
    wrcg_stage_dir: Option<&'a Path>,
    stage_ir: Option<&'a StageSourceIr>,
    extracted_terrain: Option<&'a ExtractedTerrain>,
    collision_terrain_positions: Option<Vec<[f32; 3]>>,
    shoulder_conformer: Option<&'a RoadShoulderConformer>,
    terrain_arrays: Option<&'a BTreeMap<String, NpyArray>>,
    surface_sampler: Option<&'a TerrainSurfaceSampler>,
    route: &'a [RoutePoint],
    excluded_prop_indices: &'a HashSet<usize>,
    tree_trunk_capsules: &'a [TreeTrunkCapsuleBatch],
    groundcover_rock_colliders: &'a [GroundcoverRockColliderBatch],
    shift_m: [f32; 3],
    stage_cfg: &'a StageBuildConfig,
    env_dir: &'a Path,
    env_ue_base: &'a str,
    limbo_plane_z_m: f32,
}

fn terrain_with_collision_positions(
    et: &ExtractedTerrain,
    positions: Vec<[f32; 3]>,
) -> ExtractedTerrain {
    ExtractedTerrain {
        level: et.level.clone(),
        pws_path: String::new(),
        origin_xy_m: et.origin_xy_m,
        height_2m_cell_m: et.height_2m_cell_m,
        height_2m_width: 0,
        height_2m_height: 0,
        heights_2m: Vec::new(),
        positions,
        triangles: et.triangles.clone(),
        tri_layers: et.tri_layers.clone(),
        mesh_window_m: et.mesh_window_m,
        mesh_cell_m: et.mesh_cell_m,
        decoded_tile_count: 0,
        macro_color_tiles: Vec::new(),
        splat_tiles: Vec::new(),
        vegetation_trees: Vec::new(),
        vegetation_ground: Vec::new(),
        fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
    }
}

fn add_foliage_simple_colliders(
    builder: &mut BakedCollisionBuilder,
    tree_trunk_capsules: &[TreeTrunkCapsuleBatch],
    groundcover_rock_colliders: &[GroundcoverRockColliderBatch],
) -> Result<()> {
    for batch in tree_trunk_capsules {
        builder.add_simple_collider(
            "None",
            batch.owner.clone(),
            "PM_WallWoodTreeTrunks",
            Vec::new(),
            Vec::new(),
            batch.capsules.clone(),
        )?;
    }
    for batch in groundcover_rock_colliders {
        builder.add_simple_collider(
            "None",
            batch.owner.clone(),
            "PM_WallRock",
            batch.boxes.clone(),
            Vec::new(),
            Vec::new(),
        )?;
    }
    Ok(())
}

fn build_collision_terrain_for_baked(
    et: &ExtractedTerrain,
    collision_terrain_positions: Option<Vec<[f32; 3]>>,
    shoulder_conformer: Option<&RoadShoulderConformer>,
    stage_name: &str,
) -> Option<ExtractedTerrain> {
    if collision_terrain_positions.is_none() && shoulder_conformer.is_none() {
        return None;
    }
    let positions = collision_terrain_positions.unwrap_or_else(|| et.positions.clone());
    let mut col_et = terrain_with_collision_positions(et, positions);
    if let Some(sc) = shoulder_conformer {
        let culled = sc.cull_tunnel_bore_tri_layers(
            &col_et.positions,
            &col_et.triangles,
            &mut col_et.tri_layers,
        );
        if culled > 0 {
            eprintln!(
                "[rust-exporter] tunnel-bore collision culling: punched {culled} terrain tris in {stage_name}"
            );
        }
    }
    Some(col_et)
}

fn add_foliage_colliders_with_road_slab(
    builder: &mut BakedCollisionBuilder,
    tree_trunk_capsules: &[TreeTrunkCapsuleBatch],
    groundcover_rock_colliders: &[GroundcoverRockColliderBatch],
    road_slab: Option<&crate::pipeline_pkg::DrivableRoadSlabGrid>,
    shift_m: [f32; 3],
    stage_name: &str,
) -> Result<()> {
    let filtered_trunks_owned;
    let capsules = if let Some(slab) = road_slab {
        let (kept, dropped) =
            filter_tree_trunk_batches_off_road(tree_trunk_capsules, slab, shift_m);
        if dropped > 0 {
            eprintln!(
                "[rust-exporter] tree trunk road-slab guard ({stage_name}): dropped {dropped} on-road capsules"
            );
        }
        filtered_trunks_owned = kept;
        filtered_trunks_owned.as_slice()
    } else {
        tree_trunk_capsules
    };
    add_foliage_simple_colliders(builder, capsules, groundcover_rock_colliders)
}

fn collect_baked_terrain_collision(
    builder: &mut BakedCollisionBuilder,
    input: &mut BakedDataPassInput<'_>,
    road_slab_opt: Option<&crate::pipeline_pkg::DrivableRoadSlabGrid>,
    region: AcrRegion,
) -> Result<()> {
    if let Some(et) = input.extracted_terrain {
        let terrain_layers = input
            .stage_ir
            .map_or(&[][..], |ir| ir.terrain_layers.as_slice());
        let prm_assets = input
            .stage_ir
            .map_or(&[][..], |ir| ir.prm_assets.as_slice());
        let corridor = TerrainCollisionCorridor::from_route_and_prms(input.route, prm_assets);
        // Feed road-recessed collision positions and tunnel-bore-culled `tri_layers` to
        // `BakedData` while keeping visual `ExtractedTerrain.positions` flush with road Z.
        let collision_et = build_collision_terrain_for_baked(
            et,
            input.collision_terrain_positions.take(),
            input.shoulder_conformer,
            &input.stage_cfg.name,
        );
        let et_for_collision = collision_et.as_ref().unwrap_or(et);
        collect_extracted_terrain_collision_with_layers(
            builder,
            et_for_collision,
            terrain_layers,
            &crate::pipeline_pkg::TerrainCollisionOpts {
                corridor: corridor.as_ref(),
                road_slab: road_slab_opt,
                stage_name: &input.stage_cfg.name,
                shift_m: input.shift_m,
                region,
            },
        )?;
    } else if let Some(arrays) = input.terrain_arrays {
        collect_terrain_collision_meshes(
            builder,
            arrays,
            &input.stage_cfg.name,
            input.shift_m,
            region,
        )?;
    }
    Ok(())
}

fn build_and_write_baked_data(
    mut input: BakedDataPassInput<'_>,
) -> Result<(usize, usize, usize, Option<ResolvedStageAnchors>)> {
    let region = stage_acr_region(input.stage_cfg);
    // Keep BakedData MeshColliderData.Colors at stock ACR 0.7 constant `[0, 0, 0, 1]`
    // (66,624 / 66,624 official meshes across WalesS4, AlsaceS2, SwedenS1, SwedenS3, MainMenuWales),
    // saving 62–111 MiB per stage.
    let mut builder = BakedCollisionBuilder::with_region(region);
    // Explicit staging pad matching `PersistentLevel.SM_LimboPlane`; bypasses corridor and prop-Z filters.
    add_limbo_plane_collision(&mut builder, input.limbo_plane_z_m)?;

    let ir_collision_input = input.stage_ir.map(|ir| IrCollisionInput {
        ir,
        stage_name: &input.stage_cfg.name,
        route: input.route,
        excluded_prop_indices: input.excluded_prop_indices,
        surface_sampler: input.surface_sampler,
        shift_m: input.shift_m,
        region,
    });
    let road_slab = if let Some(ref ir_input) = ir_collision_input {
        Some(add_ir_prm_collision_and_build_road_slab(
            &mut builder,
            ir_input,
        )?)
    } else {
        None
    };
    let road_slab_opt = road_slab.as_ref().filter(|g| !g.is_empty());

    add_foliage_colliders_with_road_slab(
        &mut builder,
        input.tree_trunk_capsules,
        input.groundcover_rock_colliders,
        road_slab_opt,
        input.shift_m,
        &input.stage_cfg.name,
    )?;

    let stage_name = input.stage_cfg.name.clone();
    let route = input.route;
    let shift_m = input.shift_m;
    let env_ue_base = input.env_ue_base;
    let env_dir = input.env_dir;
    let wrcg_stage_dir = input.wrcg_stage_dir;
    collect_baked_terrain_collision(&mut builder, &mut input, road_slab_opt, region)?;
    if let Some(ref ir_input) = ir_collision_input {
        add_ir_prop_colliders_with_road_slab(&mut builder, ir_input, road_slab_opt)?;
    } else if let Some(dir) = wrcg_stage_dir {
        collect_prm_collision_meshes(
            &mut builder,
            &dir.join("collision_all_prm.npz"),
            &stage_name,
            shift_m,
            region,
        )?;
        collect_extra_collision_meshes(
            &mut builder,
            &dir.join("collision_extra.npz"),
            &stage_name,
            shift_m,
            region,
        )?;
    }

    let mut baked = builder.build();
    // Omit Slots 4/5 (`BakedSplinesData` / `DataLayerToSplineDataIndices`) whenever spatial
    // lookup grids (`grid_elements_data`) are empty so `DA_*BakedData` matches official 4-slot
    // `DA_MainMenuWalesBakedData` (Slots 0..3 only).
    baked.strip_empty_grid_splines();
    let mesh_count = baked.meshes.len();
    let tri_count = baked.total_triangles();
    let simple_count = baked.simple_colliders.len();
    let resolved_anchors = resolve_and_log_stage_anchors(&baked, route, shift_m, &stage_name);

    if mesh_count > 0 || simple_count > 0 {
        let obj_name = format!("DA_{stage_name}BakedData");
        let pkg_path = format!("{env_ue_base}/DataAssets/{obj_name}");
        let level_pkg = format!("/Game/Levels/{stage_name}");
        let uasset_path = env_dir
            .join("DataAssets")
            .join(format!("{obj_name}.uasset"));
        baked.write_package(
            &uasset_path,
            &pkg_path,
            &obj_name,
            &level_pkg,
            &input.stage_cfg.name,
        )?;
    }

    Ok((mesh_count, tri_count, simple_count, resolved_anchors))
}

fn resolve_and_log_stage_anchors(
    baked: &crate::bakeddata::BakedDataUexp,
    route: &[RoutePoint],
    shift_m: [f32; 3],
    stage_name: &str,
) -> Option<ResolvedStageAnchors> {
    let endpoints = compute_stage_endpoints_cm(route, shift_m)?;
    let anchors = resolve_stage_anchors(baked, route, shift_m, endpoints);
    eprintln!(
        "[rust-exporter] resolved spine anchors ({stage_name}): SP offset={:.1} m, on_road={}, clear={}, SP Z={:.2} m (dz={:+.2} m vs raw start), start Z={:.2} m, end Z={:.2} m",
        anchors.service_park_selected_offset_m,
        anchors.service_park_on_road,
        anchors.service_park_clearance_ok,
        anchors.spine.service_park_location_cm[2] / 100.0,
        anchors.service_park_dz_from_raw_start_m,
        anchors.start_trigger_z_cm / 100.0,
        anchors.end_trigger_z_cm / 100.0,
    );
    Some(anchors)
}

fn load_veg_instances_json(
    veg_json: &Path,
    shift_m: [f32; 3],
    z_filter: &VegetationZFilter<'_>,
    grouped: &mut BTreeMap<(String, i32), Vec<[f64; 16]>>,
    foliage_out: &mut Vec<FoliageInstance>,
) -> Result<()> {
    let file = fs::File::open(veg_json)?;
    let reader = BufReader::with_capacity(256 * 1024, file);
    let parsed: VegInstancesFile = serde_json::from_reader(reader)
        .with_context(|| format!("Failed to parse {}", veg_json.display()))?;
    for inst in parsed.instances {
        if !z_filter.accepts(inst.x as f32, inst.y as f32, inst.z as f32) {
            continue;
        }
        let x_cm = (inst.x - f64::from(shift_m[0])) * 100.0;
        let y_cm = -(inst.y - f64::from(shift_m[1])) * 100.0;
        let z_cm = (inst.z - f64::from(shift_m[2])) * 100.0;
        let yaw = (-inst.yaw_deg).to_radians();
        let (s, c) = yaw.sin_cos();
        let sc = inst.scale.max(0.05);
        let mat = [
            c * sc,
            s * sc,
            0.0,
            0.0,
            -s * sc,
            c * sc,
            0.0,
            0.0,
            0.0,
            0.0,
            sc,
            0.0,
            x_cm,
            y_cm,
            z_cm,
            1.0,
        ];
        foliage_out.push(FoliageInstance {
            species: inst.species.clone(),
            mesh_index: inst.mesh,
            position_cm: [x_cm, y_cm, z_cm],
            yaw_deg: -inst.yaw_deg,
            scale: sc,
        });
        grouped
            .entry((inst.species, inst.mesh))
            .or_default()
            .push(mat);
    }
    Ok(())
}

const LAMP_PROP_TOKENS: &[&str] = &["STREETLAMP", "FLOODLIGHT", "LIGHTPOST", "LAMPPOST", "LAMP"];

fn collect_streetlamp_prop_positions_wrcg(ir: &StageSourceIr) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for inst in &ir.prop_instances {
        let hay = format!("{} {}", inst.node_name, inst.psi_path);
        if has_any_token(&hay, LAMP_PROP_TOKENS) {
            let t = inst.world_transform.w_axis;
            out.push([f64::from(t.x), f64::from(t.y), f64::from(t.z)]);
        }
    }
    out
}

struct SplatGrassPrepared {
    origin_m: [f32; 2],
    width: usize,
    height: usize,
    route_dist: Vec<f32>,
    road_dist: Vec<f32>,
    layer_classes: Vec<GroundcoverClass>,
    layer_flags: Vec<GroundcoverLayerFlags>,
    heights_m: Vec<f32>,
    has_road_collision: bool,
}

struct DenseGrassInput<'a> {
    terrain: Option<&'a ExtractedTerrain>,
    h2_grid: Option<&'a (Vec<f32>, usize, usize)>,
    terrain_layers: &'a [wrcg_formats::plm::PlmTerrainLayer],
    route: &'a [RoutePoint],
    shift_m: [f32; 3],
    surface_sampler: Option<&'a TerrainSurfaceSampler>,
    prop_obstacles: &'a [PropObstacleObb],
    rock_obstacles: &'a [PropObstacleObb],
    foliage_region: FoliageRegion,
    road_clearance: Option<&'a RoadClearanceField>,
    is_gravel: bool,
}

fn sample_h2_grid_m(h2: &(Vec<f32>, usize, usize), x_m: f32, y_m: f32) -> f32 {
    let (grid, w, h) = h2;
    if *w < 2 || *h < 2 || grid.len() < w * h {
        return 0.0;
    }
    let u = f32::midpoint(x_m, 2048.0).clamp(0.0, (*w - 1) as f32 - 1e-4);
    let v = f32::midpoint(y_m, 2048.0).clamp(0.0, (*h - 1) as f32 - 1e-4);
    let x0 = u.floor() as usize;
    let y0 = v.floor() as usize;
    let du = u - x0 as f32;
    let dv = v - y0 as f32;
    let x1 = (x0 + 1).min(*w - 1);
    let y1 = (y0 + 1).min(*h - 1);
    let h00 = grid[y0 * *w + x0];
    let h10 = grid[y0 * *w + x1];
    let h01 = grid[y1 * *w + x0];
    let h11 = grid[y1 * *w + x1];
    (h00 * (1.0 - du) + h10 * du) * (1.0 - dv) + (h01 * (1.0 - du) + h11 * du) * dv
}

fn prepare_splat_grass_grid(input: &DenseGrassInput<'_>) -> Option<SplatGrassPrepared> {
    if input.route.is_empty() {
        return None;
    }
    let margin = SPLAT_GRASS_MAX_DIST_M + 5.0;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    );
    for p in input.route {
        let x = p.pos.x as f32;
        let y = p.pos.y as f32;
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let (bx0, by0, bx1, by1) = input
        .terrain
        .map_or((-2048.0, -2048.0, 2048.0, 2048.0), |et| {
            let [x0, y0, size] = et.mesh_window_m;
            (x0, y0, x0 + size, y0 + size)
        });
    let x0 = (min_x - margin).max(bx0);
    let y0 = (min_y - margin).max(by0);
    let x1 = (max_x + margin).min(bx1);
    let y1 = (max_y + margin).min(by1);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let cell = SPLAT_GRASS_CELL_M;
    let width = (((x1 - x0) / cell).ceil() as usize).max(2);
    let height = (((y1 - y0) / cell).ceil() as usize).max(2);
    let origin = [x0, y0];
    let route_dist = route_distance_grid(width, height, origin, cell, input.route, margin);
    let road_field = input.road_clearance.filter(|f| f.has_road);
    let has_road_collision = road_field.is_some();
    let road_dist = if let Some(field) = road_field {
        let mut d = Vec::with_capacity(width * height);
        for gy in 0..height {
            let y = origin[1] + (gy as f32 + 0.5) * cell;
            for gx in 0..width {
                let x = origin[0] + (gx as f32 + 0.5) * cell;
                d.push(field.sample_dist_m(x, y));
            }
        }
        d
    } else {
        route_dist.clone()
    };
    let layer_grid = input.terrain.map(|et| {
        TerrainLayerGrid::from_extracted_terrain_for_region(
            et,
            input.terrain_layers,
            input.foliage_region,
        )
    });
    let cells = width * height;
    let mut layer_classes = Vec::with_capacity(cells);
    let mut layer_flags = Vec::with_capacity(cells);
    let mut heights_m = Vec::with_capacity(cells);
    for gy in 0..height {
        for gx in 0..width {
            let x = origin[0] + (gx as f32 + 0.5) * cell;
            let y = origin[1] + (gy as f32 + 0.5) * cell;
            layer_classes.push(
                layer_grid
                    .as_ref()
                    .map_or(GroundcoverClass::Grass, |lg| lg.class_at(x, y)),
            );
            layer_flags.push(layer_grid.as_ref().map_or(
                GroundcoverLayerFlags::from_bits(GroundcoverLayerFlags::STONY),
                |lg| lg.flags_at(x, y),
            ));
            heights_m.push(
                input
                    .surface_sampler
                    .and_then(|s| s.sample_z(x, y))
                    .unwrap_or_else(|| {
                        input.terrain.map_or_else(
                            || input.h2_grid.map_or(0.0, |hg| sample_h2_grid_m(hg, x, y)),
                            |et| et.sample_height_2m(x, y),
                        )
                    }),
            );
        }
    }
    Some(SplatGrassPrepared {
        origin_m: origin,
        width,
        height,
        route_dist,
        road_dist,
        layer_classes,
        layer_flags,
        heights_m,
        has_road_collision,
    })
}

const SIGN_BANNER_GRASS_PAD_M: f64 = 0.55;
const SIGN_BANNER_MIN_SPAN_M: f64 = 0.25;

fn is_banner_or_sign_prop_token(node_name: &str, psi_path: &str) -> bool {
    const SUBSTRING_MATCHES: &[&str] = &[
        "BANNER",
        "BANNERS",
        "FANATEC",
        "SPONSOR",
        "BILLBOARD",
        "SIGNBOARD",
        "SIGNAGE",
        "ADBOARD",
        "POSTER",
        "PANNEAU",
    ];
    const EXACT_TOKENS: &[&str] = &["SIGN", "SIGNS", "PANEL", "PANELS", "BOARD", "BOARDS", "AD"];
    let hay = format!("{node_name} {psi_path}").to_ascii_uppercase();
    if SUBSTRING_MATCHES.iter().any(|sub| hay.contains(sub)) {
        return true;
    }
    hay.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| EXACT_TOKENS.contains(&tok))
}

/// Augment `base_obstacles` with XY-padded OBBs for ground-level banner/sign/ad props (including
/// breakables such as `EE_BANNER_VISITESTONIA` and `FANATEC`) so splat grass, `gc_broom`, and
/// `gc_willow` never stab through trackside signage.
fn append_banner_sign_grass_obstacles(
    stage_ir: Option<&StageSourceIr>,
    base_obstacles: &[PropObstacleObb],
) -> Vec<PropObstacleObb> {
    let mut out = base_obstacles.to_vec();
    let Some(ir) = stage_ir else {
        return out;
    };
    for inst in &ir.prop_instances {
        if is_excluded_unanimated_or_floating_prop(&inst.node_name, &inst.psi_path, None)
            || !is_banner_or_sign_prop_token(&inst.node_name, &inst.psi_path)
        {
            continue;
        }
        let Some(asset) = ir.prop_catalog.get(&inst.psi_path) else {
            continue;
        };
        let lmin = asset.mesh_bbox_min;
        let lmax = asset.mesh_bbox_max;
        if !lmin.is_finite()
            || !lmax.is_finite()
            || lmax.x < lmin.x
            || lmax.y < lmin.y
            || lmax.z < lmin.z
        {
            continue;
        }
        let lc = (lmin + lmax) * 0.5;
        let lh = (lmax - lmin) * 0.5;
        let wc = inst.world_transform.transform_point3(lc);
        let ax = inst.world_transform.transform_vector3(Vec3::X);
        let ay = inst.world_transform.transform_vector3(Vec3::Y);
        let az = inst.world_transform.transform_vector3(Vec3::Z);
        let ux_raw = glam::Vec2::new(ax.x, ax.y);
        let ux = if ux_raw.length_squared() > 1e-8 {
            ux_raw.normalize()
        } else {
            glam::Vec2::X
        };
        let uy = glam::Vec2::new(-ux.y, ux.x);
        let ax_xy = glam::Vec2::new(ax.x, ax.y);
        let ay_xy = glam::Vec2::new(ay.x, ay.y);
        let az_xy = glam::Vec2::new(az.x, az.y);
        let hx = f64::from(
            ax_xy.dot(ux).abs() * lh.x + ay_xy.dot(ux).abs() * lh.y + az_xy.dot(ux).abs() * lh.z,
        );
        let hy = f64::from(
            ax_xy.dot(uy).abs() * lh.x + ay_xy.dot(uy).abs() * lh.y + az_xy.dot(uy).abs() * lh.z,
        );
        if (2.0 * hx).max(2.0 * hy) < SIGN_BANNER_MIN_SPAN_M {
            continue;
        }
        let hz = f64::from(ax.z.abs() * lh.x + ay.z.abs() * lh.y + az.z.abs() * lh.z);
        out.push(PropObstacleObb {
            center_xy_m: [f64::from(wc.x), f64::from(wc.y)],
            axis_x_xy: [f64::from(ux.x), f64::from(ux.y)],
            axis_y_xy: [f64::from(uy.x), f64::from(uy.y)],
            half_extents_m: [hx + SIGN_BANNER_GRASS_PAD_M, hy + SIGN_BANNER_GRASS_PAD_M],
            min_z_m: f64::from(wc.z) - hz,
            max_z_m: f64::from(wc.z) + hz,
            is_building: false,
            is_vehicle: false,
        });
    }
    out
}

fn generate_dense_splat_grass_and_extras(
    input: &DenseGrassInput<'_>,
    grass_out: &mut Vec<FoliageInstance>,
    extras_out: &mut Vec<FoliageInstance>,
) -> (usize, usize) {
    let Some(prepared) = prepare_splat_grass_grid(input) else {
        return (0, 0);
    };
    let grid = SplatGrassGrid {
        origin_m: prepared.origin_m,
        cell_m: SPLAT_GRASS_CELL_M,
        width: prepared.width,
        height: prepared.height,
        route_dist_m: &prepared.route_dist,
        road_dist_m: &prepared.road_dist,
        layer_classes: &prepared.layer_classes,
        layer_flags: Some(&prepared.layer_flags),
        heights_m: &prepared.heights_m,
        has_road_collision: prepared.has_road_collision,
        road_clearance: input.road_clearance,
        prop_obstacles: input.prop_obstacles,
        rock_obstacles: input.rock_obstacles,
        surface_sampler: input.surface_sampler,
        shift_m: input.shift_m,
        budget: SPLAT_GRASS_BUDGET,
    };
    let med_gravel = input.is_gravel && input.foliage_region == FoliageRegion::Mediterranean;
    let non_med_gravel = input.is_gravel
        && !med_gravel
        && uses_non_med_gravel_shoulder_clearance(input.foliage_region);
    let grass_opts = SplatGrassOptions::default()
        .with_gravel_verge_clearance(med_gravel)
        .with_non_med_gravel_shoulder_clear(non_med_gravel);
    let grass =
        generate_splat_grass_with_options(&grid, input.foliage_region, grass_opts, grass_out);
    let extras = generate_splat_groundcover_extras_with_options(
        &grid,
        input.foliage_region,
        grass_opts,
        extras_out,
    );
    (grass, extras)
}

fn foliage_instance_matrix(inst: &FoliageInstance) -> [f64; 16] {
    let (s, c) = inst.yaw_deg.to_radians().sin_cos();
    let sc = inst.scale.clamp(0.2, 5.0);
    [
        c * sc,
        s * sc,
        0.0,
        0.0,
        -s * sc,
        c * sc,
        0.0,
        0.0,
        0.0,
        0.0,
        sc,
        0.0,
        inst.position_cm[0],
        inst.position_cm[1],
        inst.position_cm[2],
        1.0,
    ]
}

fn build_grass_container_hisms(
    plan: &StageFoliagePlan,
    foliage_region: FoliageRegion,
    surface_sampler: Option<&TerrainSurfaceSampler>,
    shift_m: [f32; 3],
) -> Vec<CookedHismGroup> {
    let builder = HismClusterBuilder::default();
    let builder_ref = &builder;
    plan.grass_containers
        .par_iter()
        .filter(|gc| !gc.instances.is_empty())
        .flat_map_iter(|gc| {
            let mut by_species: BTreeMap<
                &'static str,
                (crate::foliage_07::GroundcoverSpeciesDef, Vec<[f64; 16]>),
            > = BTreeMap::new();
            for (idx, inst) in gc.instances.iter().enumerate() {
                let hash = (idx
                    ^ (inst.position_cm[0].round() as i64).unsigned_abs() as usize
                    ^ ((inst.position_cm[1].round() as i64).unsigned_abs() as usize)
                        .rotate_left(7))
                    % regional_groundcover_roster(foliage_region).len();
                let def = regional_groundcover_def(foliage_region, &inst.species)
                    .copied()
                    .unwrap_or_else(|| *regional_groundcover_by_hash(foliage_region, hash));
                let normal_wrcg = surface_sampler.and_then(|s| {
                    let wx = (inst.position_cm[0] * 0.01 + f64::from(shift_m[0])) as f32;
                    let wy = (-inst.position_cm[1] * 0.01 + f64::from(shift_m[1])) as f32;
                    s.sample_z_and_normal(wx, wy).map(|(_, n)| n)
                });
                by_species
                    .entry(def.id)
                    .or_insert_with(|| (def, Vec::new()))
                    .1
                    .push(foliage_instance_matrix_on_slope(
                        inst,
                        normal_wrcg,
                        def.radius_m,
                        def.height_m,
                        true,
                    ));
            }
            let cx_tok = tile_coord_token(gc.cell[0]);
            let cy_tok = tile_coord_token(gc.cell[1]);
            let cz_tok = tile_coord_token(gc.cell[2]);
            by_species
                .into_iter()
                .map(move |(id, (def, mats))| {
                    let (origin, extent, radius) = def.mesh_bounds_cm();
                    let bounds = MeshBounds::new(
                        [origin[0] as f32, origin[1] as f32, origin[2] as f32],
                        [extent[0] as f32, extent[1] as f32, extent[2] as f32],
                        radius as f32,
                    );
                    let built = builder_ref.build(&mats, bounds);
                    let extras_bytes = built.to_extras(Vec::new()).to_bytes();
                    CookedHismGroup {
                        key: format!("grass_c{cx_tok}_{cy_tok}_{cz_tok}_{id}"),
                        species: id.to_string(),
                        mesh_index: 0,
                        built,
                        extras_bytes,
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

struct HismClusterBuildInput<'a> {
    wrcg_stage_dir: Option<&'a Path>,
    stage_ir: Option<&'a StageSourceIr>,
    wrcg_fs: &'a WrcgFs,
    water_planes: &'a [wrcg_formats::plm::PlmWaterPlane],
    extracted_terrain: Option<&'a ExtractedTerrain>,
    h2_grid: Option<&'a (Vec<f32>, usize, usize)>,
    surface_sampler: Option<&'a TerrainSurfaceSampler>,
    section1_road_tris: &'a [WorldTri],
    prop_obstacles: &'a [PropObstacleObb],
    route: &'a [RoutePoint],
    shift_m: [f32; 3],
    emit_groundcover: bool,
    foliage_region: FoliageRegion,
    is_gravel: bool,
}

fn add_dense_grass_and_far_forest(
    cfg: &HismClusterBuildInput<'_>,
    road_clearance: Option<&RoadClearanceField>,
    grouped: &mut BTreeMap<(String, i32), Vec<[f64; 16]>>,
    foliage_instances: &mut Vec<FoliageInstance>,
) {
    if cfg.emit_groundcover && !cfg.route.is_empty() {
        let terrain_layers = cfg
            .stage_ir
            .map_or(&[][..], |ir| ir.terrain_layers.as_slice());
        let foliage_obstacles =
            append_banner_sign_grass_obstacles(cfg.stage_ir, cfg.prop_obstacles);
        let fence_rock_obstacles = cfg.stage_ir.map_or_else(Vec::new, |ir| {
            build_cloth_fence_rock_obstacles(&ir.cloth_fences)
        });
        let mut extras = Vec::new();
        let (generated, extra_count) = generate_dense_splat_grass_and_extras(
            &DenseGrassInput {
                terrain: cfg.extracted_terrain,
                h2_grid: cfg.h2_grid,
                terrain_layers,
                route: cfg.route,
                shift_m: cfg.shift_m,
                surface_sampler: cfg.surface_sampler,
                prop_obstacles: &foliage_obstacles,
                rock_obstacles: &fence_rock_obstacles,
                foliage_region: cfg.foliage_region,
                road_clearance,
                is_gravel: cfg.is_gravel,
            },
            foliage_instances,
            &mut extras,
        );
        if generated > 0 {
            eprintln!(
                "[rust-exporter] dense splat grass: {generated} instances across {} regional species",
                regional_groundcover_roster(cfg.foliage_region).len()
            );
        }
        if extra_count > 0 {
            eprintln!("[rust-exporter] groundcover shrubs/stones/rocks: {extra_count} instances");
            for inst in &extras {
                let mat = if let Some(def) =
                    regional_groundcover_def(cfg.foliage_region, &inst.species)
                    && def.kind == crate::foliage_07::GroundcoverKind::Shrub
                {
                    let normal_wrcg = cfg.surface_sampler.and_then(|s| {
                        let wx = (inst.position_cm[0] * 0.01 + f64::from(cfg.shift_m[0])) as f32;
                        let wy = (-inst.position_cm[1] * 0.01 + f64::from(cfg.shift_m[1])) as f32;
                        s.sample_z_and_normal(wx, wy).map(|(_, n)| n)
                    });
                    foliage_instance_matrix_on_slope(
                        inst,
                        normal_wrcg,
                        def.radius_m,
                        def.height_m,
                        true,
                    )
                } else {
                    foliage_instance_matrix(inst)
                };
                grouped
                    .entry((inst.species.clone(), inst.mesh_index))
                    .or_default()
                    .push(mat);
            }
        }
    }
    let Some(et) = cfg.extracted_terrain else {
        return;
    };
    append_far_forest_groups(cfg, et, grouped);
}

fn append_far_forest_groups(
    cfg: &HismClusterBuildInput<'_>,
    et: &ExtractedTerrain,
    grouped: &mut BTreeMap<(String, i32), Vec<[f64; 16]>>,
) {
    let terrain_layers = cfg
        .stage_ir
        .map_or(&[][..], |ir| ir.terrain_layers.as_slice());
    let mut far_trees = Vec::new();
    let far_count = generate_far_forest_instances_with_obstacles(
        &FarForestRequest {
            terrain: et,
            terrain_layers,
            route: cfg.route,
            shift_m: cfg.shift_m,
            region: cfg.foliage_region,
            surface_sampler: cfg.surface_sampler,
            prop_obstacles: cfg.prop_obstacles,
        },
        &mut far_trees,
    );
    if far_count > 0 {
        eprintln!(
            "[rust-exporter] far-forest impostors: {far_count} distant trees (4 m cells, 150-350 m ramp)"
        );
    }
    append_far_backdrop_mesh_trees(cfg, et, &mut far_trees);
    for inst in &mut far_trees {
        if !crate::foliage_07::is_native_flora_species(&inst.species) {
            let (_, mesh_obj) = regional_tree_mesh(
                cfg.foliage_region,
                &inst.species,
                inst.mesh_index.unsigned_abs() as usize,
            );
            inst.scale *= f64::from(stock_tree_height_scale_factor(cfg.foliage_region, mesh_obj));
        }
        grouped
            .entry((inst.species.clone(), inst.mesh_index))
            .or_default()
            .push(foliage_instance_matrix(inst));
    }
}

fn append_far_backdrop_mesh_trees(
    cfg: &HismClusterBuildInput<'_>,
    et: &ExtractedTerrain,
    far_trees: &mut Vec<FoliageInstance>,
) {
    if !crate::foliage_07::region_allows_far_backdrop_forest(cfg.foliage_region) {
        return;
    }
    let Some(ir) = cfg.stage_ir else {
        return;
    };
    let pkgs = cfg.wrcg_fs.open_pkg_collection().ok();
    let mut backdrop_tris: Vec<[[f32; 3]; 3]> = Vec::new();
    for inst in &ir.prop_instances {
        let up = inst.psi_path.to_ascii_uppercase();
        if !(up.contains("FAR_MESH") || up.contains("FAR_MOUNTAIN")) {
            continue;
        }
        let Some(asset) = ir.prop_catalog.get(&inst.psi_path) else {
            continue;
        };
        let Ok(sections) = wrcg_formats::stage_extract::load_prop_lod0_render_sections(
            cfg.wrcg_fs,
            pkgs.as_ref(),
            asset,
        ) else {
            continue;
        };
        for sec in sections {
            let npos = sec.positions.len();
            for tri in sec.indices.as_chunks::<3>().0 {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 < npos && i1 < npos && i2 < npos {
                    backdrop_tris.push([
                        inst.world_transform
                            .transform_point3(Vec3::from_array(sec.positions[i0]))
                            .to_array(),
                        inst.world_transform
                            .transform_point3(Vec3::from_array(sec.positions[i1]))
                            .to_array(),
                        inst.world_transform
                            .transform_point3(Vec3::from_array(sec.positions[i2]))
                            .to_array(),
                    ]);
                }
            }
        }
    }
    if backdrop_tris.is_empty() {
        return;
    }
    let water_z_m = cfg
        .water_planes
        .iter()
        .map(|w| w.world_transform.w_axis.z)
        .fold(None::<f32>, |acc, z| Some(acc.map_or(z, |m| m.max(z))));
    let backdrop_count = generate_far_backdrop_mesh_forest_instances(
        &backdrop_tris,
        et,
        cfg.route,
        cfg.shift_m,
        cfg.foliage_region,
        water_z_m,
        far_trees,
    );
    if backdrop_count > 0 {
        eprintln!(
            "[rust-exporter] far-backdrop cone forest: {backdrop_count} grounded trees on *_FAR_MESH"
        );
    }
}

fn resolve_hism_group_bounds(
    region: FoliageRegion,
    species: &str,
    mesh_index: i32,
    default_bounds: MeshBounds,
    native_flora_meshes: &HashMap<String, CookedNativeFloraMesh>,
) -> MeshBounds {
    if let Some(cooked) = native_flora_meshes.get(species) {
        return cooked.bounds;
    }
    regional_groundcover_def(region, species).map_or(default_bounds, |def| {
        let v = def.resolve_variant(mesh_index.unsigned_abs() as usize);
        MeshBounds::new(
            [
                v.origin_cm[0] as f32,
                v.origin_cm[1] as f32,
                v.origin_cm[2] as f32,
            ],
            [
                v.extent_cm[0] as f32,
                v.extent_cm[1] as f32,
                v.extent_cm[2] as f32,
            ],
            v.radius_cm as f32,
        )
    })
}

struct CollectedStageFoliage {
    grouped: BTreeMap<(String, i32), Vec<[f64; 16]>>,
    foliage_instances: Vec<FoliageInstance>,
    native_flora_uris: BTreeMap<String, String>,
    road_clearance: Option<RoadClearanceField>,
}

fn build_stage_road_clearance(cfg: &HismClusterBuildInput<'_>) -> Option<RoadClearanceField> {
    let ir = cfg.stage_ir?;
    let sample_ground_z = |x: f32, y: f32| -> f32 {
        cfg.surface_sampler
            .and_then(|s| s.sample_z(x, y))
            .unwrap_or_else(|| {
                cfg.extracted_terrain.map_or_else(
                    || {
                        cfg.h2_grid
                            .map_or(f32::NAN, |hg| sample_h2_grid_m(hg, x, y))
                    },
                    |et| et.sample_height_2m(x, y),
                )
            })
    };
    let mut field = build_road_clearance_field_with_extra_roads(
        &ir.prm_assets,
        cfg.section1_road_tris,
        cfg.route,
        cfg.extracted_terrain.map(|et| {
            (
                [et.mesh_window_m[0], et.mesh_window_m[1]],
                et.mesh_window_m[2],
            )
        }),
        if cfg.is_gravel && cfg.foliage_region == FoliageRegion::Mediterranean {
            ROAD_GRAVEL_SAFETY_MARGIN_M
        } else {
            ROAD_SAFETY_MARGIN_M
        },
        sample_ground_z,
    )?;
    let wall_tris = collect_wall_footprint_tris(&ir.prm_assets);
    let mut curb_tris = collect_curb_footprint_tris(&ir.prm_assets);
    curb_tris.extend(collect_static_curb_footprint_tris(ir));
    if !wall_tris.is_empty() || !curb_tris.is_empty() {
        field.apply_wall_and_curb_exclusions(&wall_tris, &curb_tris);
    }
    Some(field)
}

fn collect_stage_foliage_groups(cfg: &HismClusterBuildInput<'_>) -> Result<CollectedStageFoliage> {
    let mut grouped: BTreeMap<(String, i32), Vec<[f64; 16]>> = BTreeMap::new();
    let mut foliage_instances = Vec::new();
    let mut native_flora_uris: BTreeMap<String, String> = BTreeMap::new();
    let z_filter = VegetationZFilter::from_stage(cfg.extracted_terrain, cfg.h2_grid, cfg.route);
    let road_clearance = build_stage_road_clearance(cfg);
    let veg_json = cfg
        .wrcg_stage_dir
        .map(|d| d.join("vegetation").join("instances.json"));
    if cfg.extracted_terrain.is_none()
        && cfg.stage_ir.is_none()
        && let Some(path) = veg_json.as_deref()
        && path.is_file()
    {
        load_veg_instances_json(
            path,
            cfg.shift_m,
            &z_filter,
            &mut grouped,
            &mut foliage_instances,
        )?;
    } else {
        if let Some(et) = cfg.extracted_terrain
            && (!et.vegetation_trees.is_empty() || !et.vegetation_ground.is_empty())
        {
            let veg_types = cfg
                .stage_ir
                .map_or(&[][..], |ir| ir.vegetation_types.as_slice());
            let veg_asset_uris = cfg.stage_ir.map(|ir| &ir.vegetation_asset_uris);
            let terrain_layers = cfg
                .stage_ir
                .map_or(&[][..], |ir| ir.terrain_layers.as_slice());
            let inclined_wall_obbs = cfg
                .stage_ir
                .map(collect_inclined_wall_obbs)
                .unwrap_or_default();
            let pws_uris = extract_vegetation_from_pws(
                et,
                veg_types,
                cfg.shift_m,
                &z_filter,
                &PwsGrassPlacement {
                    region: cfg.foliage_region,
                    surface_sampler: cfg.surface_sampler,
                    road_clearance: road_clearance.as_ref(),
                    vegetation_asset_uris: veg_asset_uris,
                    prop_obstacles: cfg.prop_obstacles,
                    inclined_wall_obbs: &inclined_wall_obbs,
                    terrain_layers,
                    is_gravel: cfg.is_gravel,
                },
                &mut grouped,
                &mut foliage_instances,
            );
            for (k, v) in pws_uris {
                native_flora_uris.entry(k).or_insert(v);
            }
        }
        if let Some(ir) = cfg.stage_ir
            && !ir.prop_instances.is_empty()
        {
            let prop_uris = extract_foliage_from_ir_props(
                ir,
                cfg.foliage_region,
                cfg.shift_m,
                &z_filter,
                cfg.surface_sampler,
                &mut grouped,
                &mut foliage_instances,
            );
            for (k, v) in prop_uris {
                native_flora_uris.entry(k).or_insert(v);
            }
        }
        add_dense_grass_and_far_forest(
            cfg,
            road_clearance.as_ref(),
            &mut grouped,
            &mut foliage_instances,
        );
    }

    Ok(CollectedStageFoliage {
        grouped,
        foliage_instances,
        native_flora_uris,
        road_clearance,
    })
}

fn build_hism_groups_with_bounds(
    grouped: BTreeMap<(String, i32), Vec<[f64; 16]>>,
    foliage_region: FoliageRegion,
    native_flora_meshes: &HashMap<String, CookedNativeFloraMesh>,
) -> Vec<CookedHismGroup> {
    let entries: Vec<HismRawGroup> = grouped.into_iter().collect();
    let builder = HismClusterBuilder::default();
    let default_bounds = MeshBounds::new([0.0, 0.0, 150.0], [120.0, 120.0, 180.0], 250.0);

    entries
        .into_par_iter()
        .map(|((species, mesh_index), mats)| {
            let bounds = resolve_hism_group_bounds(
                foliage_region,
                &species,
                mesh_index,
                default_bounds,
                native_flora_meshes,
            );
            let built = builder.build(&mats, bounds);
            let extras_bytes = built.to_extras(Vec::new()).to_bytes();
            let key = format!("{species}_{mesh_index}");
            CookedHismGroup {
                key,
                species,
                mesh_index,
                built,
                extras_bytes,
            }
        })
        .collect()
}

fn collect_ue_packages(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    walk_ue_packages(dir, &mut out)?;
    out.sort();
    Ok(out)
}

fn walk_ue_packages(d: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if !d.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(d)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() {
            walk_ue_packages(&p, out)?;
        } else if let Some(ext) = p.extension().and_then(|e| e.to_str())
            && (ext.eq_ignore_ascii_case("uasset") || ext.eq_ignore_ascii_case("umap"))
        {
            out.push(p);
        }
    }
    Ok(())
}

fn pack_and_verify_iostore(
    root: &Path,
    legacy_root: &Path,
    out_dir: &Path,
    slug: &str,
    pool: &rayon::ThreadPool,
    timings: &mut StageTimings,
    progress: &ProgressReporter<'_>,
) -> Result<(u32, u32, Option<PathBuf>)> {
    let retoc = root.join("bin").join("retoc").join("retoc.exe");
    if !retoc.is_file() {
        return Ok((0, 0, None));
    }

    let pack_out_dir = out_dir.join("out");
    fs::create_dir_all(&pack_out_dir)?;

    let stem = format!("{STAGE_PREFIX}_{slug}_P");
    let raw_utoc = pack_out_dir.join(format!("{stem}_raw.utoc"));
    let final_utoc = pack_out_dir.join(format!("{stem}.utoc"));

    // Clean any stale outputs before invoking retoc
    for ext in ["utoc", "ucas", "pak"] {
        let _ = fs::remove_file(raw_utoc.with_extension(ext));
        let _ = fs::remove_file(final_utoc.with_extension(ext));
    }

    progress.begin_phase(ExportPhase::PackRetoc, 1, ExportPhase::PackRetoc.label());
    let t_retoc = Instant::now();
    let output = Command::new(&retoc)
        .args(["to-zen", "--version", "UE5_6"])
        .arg(legacy_root)
        .arg(&raw_utoc)
        .output()
        .with_context(|| format!("Failed to invoke {}", retoc.display()))?;
    timings.pack_retoc_ms = t_retoc.elapsed().as_secs_f64() * 1000.0;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        bail!(
            "retoc to-zen failed (exit {:?}):\nstdout: {stdout}\nstderr: {stderr}",
            output.status.code()
        );
    }
    progress.finish_phase(ExportPhase::PackRetoc, 1, ExportPhase::PackRetoc.label());

    // Pure-Rust lossless Zlib compression (preserves uncompressed bootstrap blocks for UE 5.6!)
    progress.begin_phase(
        ExportPhase::CompressIoStore,
        1,
        ExportPhase::CompressIoStore.label(),
    );
    let t_comp = Instant::now();
    pool.install(|| {
        compress_container_with_progress(
            &raw_utoc,
            &final_utoc,
            CompressOptions {
                level: 6,
                verify: VerifyMode::FullReadback,
                compute_output_sha256: false,
            },
            &|done, total| {
                progress.step(
                    ExportPhase::CompressIoStore,
                    done,
                    total,
                    ExportPhase::CompressIoStore.label(),
                );
            },
        )
    })?;
    timings.compress_ms = t_comp.elapsed().as_secs_f64() * 1000.0;
    progress.finish_phase(
        ExportPhase::CompressIoStore,
        1,
        ExportPhase::CompressIoStore.label(),
    );

    // Copy companion .pak alongside final .utoc if retoc produced one
    let raw_pak = raw_utoc.with_extension("pak");
    if raw_pak.is_file() {
        fs::rename(&raw_pak, final_utoc.with_extension("pak"))?;
    }
    let _ = fs::remove_file(&raw_utoc);
    let _ = fs::remove_file(raw_utoc.with_extension("ucas"));

    // Verify resulting .utoc/.ucas via pure-Rust IoStoreToc::open
    let toc = IoStoreToc::open(&final_utoc)?;
    if needs_repack(&toc) {
        bail!(
            "Packed IoStore container {} failed bootstrap/compression check (needs_repack=true)",
            final_utoc.display()
        );
    }
    let (_mount, dir_entries) = toc.parse_directory_index()?;
    if dir_entries.is_empty() {
        bail!(
            "Packed IoStore container {} has empty directory index",
            final_utoc.display()
        );
    }

    Ok((
        toc.chunk_count as u32,
        toc.block_count as u32,
        Some(final_utoc),
    ))
}

fn find_donor_umap(root: &Path) -> Option<PathBuf> {
    let donor_levels = crate::donors::donors_content_root(root).join("Levels");
    for name in ["WalesS4HafrenSouth.umap", "LimboLevel.umap"] {
        let cand = donor_levels.join(name);
        if cand.is_file() && cand.with_extension("uexp").is_file() {
            return Some(cand);
        }
    }
    let nc = root.join("work").join("acr").join("native-compat");
    if let Ok(entries) = fs::read_dir(&nc) {
        let dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        // Prefer official ACR 0.7 WalesS4HafrenSouth.umap (contains WorldSettings.DefaultGameMode
        // = BC_GameMode_C + all 23 required Kunos DM singleton managers; stripped to a clean spine
        // by UmapBuilder::prepare_acr07_stage_spine).
        for dir in &dirs {
            let spine = dir
                .join("templates")
                .join("acr")
                .join("Content")
                .join("Levels")
                .join("WalesS4HafrenSouth.umap");
            if spine.is_file() && spine.with_extension("uexp").is_file() {
                return Some(spine);
            }
        }
        for dir in &dirs {
            let cand = dir
                .join("legacy")
                .join("acr")
                .join("Content")
                .join("Levels")
                .join("LimboLevel.umap");
            if cand.is_file() && cand.with_extension("uexp").is_file() {
                return Some(cand);
            }
        }
    }
    let fallback = root.join("work/acr/legacy_el/acr/Content/Levels/GreeceS3Elatia.umap");
    if fallback.is_file() && fallback.with_extension("uexp").is_file() {
        return Some(fallback);
    }
    None
}

#[cfg(test)]
fn foliage_mesh_for_species(species: &str, mesh_idx: i32) -> (&'static str, &'static str) {
    let lower = species.to_ascii_lowercase();
    let variant = (mesh_idx.unsigned_abs() % 3) + 1;
    if lower.contains("pine") || lower.contains("spruce") || lower.contains("conifer") {
        // Upright straight-trunked conifers (`lowZ 0.8..3.2 m` max radius <= 53 cm).
        match variant {
            1 => (
                "/Game/Foliage/Trees/AleppoPine/SM_AleppoPine02",
                "SM_AleppoPine02",
            ),
            2 => (
                "/Game/Foliage/Trees/Blackpine/SM_Blackpine06",
                "SM_Blackpine06",
            ),
            _ => (
                "/Game/Foliage/Trees/Blackpine/SM_Blackpine09",
                "SM_Blackpine09",
            ),
        }
    } else if lower.contains("olive") {
        match variant {
            1 => (
                "/Game/Foliage/Trees/Olivetree/SM_Olivetree01",
                "SM_Olivetree01",
            ),
            2 => (
                "/Game/Foliage/Trees/Olivetree/SM_Olivetree02",
                "SM_Olivetree02",
            ),
            _ => (
                "/Game/Foliage/Trees/Olivetree/SM_Olivetree03",
                "SM_Olivetree03",
            ),
        }
    } else if lower.contains("grass") || lower.contains("groundcover") {
        match variant {
            1 => (
                "/Game/Foliage/GroundCover/GreenGrassLong02/SM_GreengrassLong02",
                "SM_GreengrassLong02",
            ),
            2 => (
                "/Game/Foliage/GroundCover/WildGrass/SM_WildGrassServicePark",
                "SM_WildGrassServicePark",
            ),
            _ => (
                "/Game/Foliage/GroundCover/DryGrass05/SM_Drygrass05",
                "SM_Drygrass05",
            ),
        }
    } else if lower.contains("shrub") || lower.contains("bush") {
        (
            "/Game/Foliage/Trees/Boxthorn/SM_Boxthorn01",
            "SM_Boxthorn01",
        )
    } else if lower.contains("birch") {
        match variant {
            1 => (
                "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch06",
                "SM_Silverbirch06",
            ),
            2 => (
                "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch12",
                "SM_Silverbirch12",
            ),
            _ => (
                "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch03",
                "SM_Silverbirch03",
            ),
        }
    } else {
        // Upright straight-trunked broadleafs only (excludes leaning `SM_Blackmaple02` whose
        // low sideways branch extends 6.62 m at 0.8..3.2 m height).
        match variant {
            1 => (
                "/Game/Foliage/Trees/Blackmaple/SM_Blackmaple06",
                "SM_Blackmaple06",
            ),
            2 => (
                "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch12",
                "SM_Silverbirch12",
            ),
            _ => (
                "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch06",
                "SM_Silverbirch06",
            ),
        }
    }
}

/// Remove unreferenced stage materials and textures from `env_dir` by tracing exact UE5
/// `UAssetHeader` package references from all placed `StaticMesh` actors -> `Materials/` ->
/// `Textures/`. Guarantees 0 unreferenced textures reach `IoStore` packing.
fn prune_unreferenced_stage_assets(
    env_dir: &Path,
    env_ue_base: &str,
    cooked: &StageContentCookOutput,
) -> Result<(usize, usize)> {
    let mut ref_meshes: HashSet<String> = HashSet::new();
    let mut ref_mats: HashSet<String> = HashSet::new();

    for (_, pkg, _, _) in cooked
        .terrain_actors
        .iter()
        .chain(cooked.cooked_prm_actors.iter())
    {
        ref_meshes.insert(pkg.to_ascii_uppercase());
    }
    for actor in &cooked.prop_actors {
        ref_meshes.insert(actor.mesh_package_path.to_ascii_uppercase());
        for (mat_pkg, _) in &actor.override_materials {
            ref_mats.insert(mat_pkg.to_ascii_uppercase());
        }
    }
    for phys in &cooked.physics_actors {
        ref_meshes.insert(phys.mesh_package_path.to_ascii_uppercase());
        for (mat_pkg, _) in &phys.override_materials {
            ref_mats.insert(mat_pkg.to_ascii_uppercase());
        }
    }
    for flora in cooked.native_flora_meshes.values() {
        ref_meshes.insert(flora.package_path.to_ascii_uppercase());
        for (mat_pkg, _) in &flora.override_materials {
            ref_mats.insert(mat_pkg.to_ascii_uppercase());
        }
    }
    if let Some((_, pkg, _)) = &cooked.physics_support_actor {
        ref_meshes.insert(pkg.to_ascii_uppercase());
    }
    for decal in &cooked.decal_actors {
        ref_mats.insert(decal.material_package_path.to_ascii_uppercase());
    }
    if cooked.terrain_albedo_tiles_baked == 0 && !cooked.terrain_mat_pkg.is_empty() {
        ref_mats.insert(cooked.terrain_mat_pkg.to_ascii_uppercase());
    }
    if !cooked.has_per_section_prm_mats
        && !cooked.road_mat_pkg.is_empty()
        && !cooked.cooked_prm_actors.is_empty()
    {
        ref_mats.insert(cooked.road_mat_pkg.to_ascii_uppercase());
    }
    if let Some((mat_pkg, _)) = &cooked.birch_white_bark_mat {
        ref_mats.insert(mat_pkg.to_ascii_uppercase());
    }

    let mat_prefix_a = format!("{env_ue_base}/Materials/").to_ascii_uppercase();
    let mat_prefix_b = format!("{env_ue_base}/Props/Materials/").to_ascii_uppercase();
    let tex_prefix = format!("{env_ue_base}/Textures/").to_ascii_uppercase();

    // 1. Scan all referenced StaticMesh `.uasset`s to discover every referenced stage material.
    for dir in [
        env_dir.join("Meshes"),
        env_dir.join("Props"),
        env_dir.join("Foliage"),
    ] {
        for path in collect_ue_packages(&dir)? {
            if let Some(pkg) = env_uasset_package_path(env_dir, env_ue_base, &path)
                && ref_meshes.contains(&pkg.to_ascii_uppercase())
            {
                collect_header_refs_with_prefixes(
                    &path,
                    &[&mat_prefix_a, &mat_prefix_b],
                    &mut ref_mats,
                );
            }
        }
    }

    // 1b. Transitively expand referenced stage MIC parent chains (e.g. RoadSide -> RoadTrim -> RoadBase).
    expand_referenced_mic_parents(
        env_dir,
        env_ue_base,
        &[&mat_prefix_a, &mat_prefix_b],
        &mut ref_mats,
    )?;

    // 2. Prune unreferenced stage MICs and collect every texture referenced by surviving MICs.
    let mut ref_textures: HashSet<String> = HashSet::new();
    let mut pruned_mats = 0usize;
    for dir in [
        env_dir.join("Materials"),
        env_dir.join("Props").join("Materials"),
    ] {
        for path in collect_ue_packages(&dir)? {
            let Some(pkg) = env_uasset_package_path(env_dir, env_ue_base, &path) else {
                continue;
            };
            if ref_mats.contains(&pkg.to_ascii_uppercase()) {
                collect_header_refs_with_prefixes(&path, &[&tex_prefix], &mut ref_textures);
            } else {
                remove_uasset_pair(&path);
                pruned_mats += 1;
            }
        }
    }

    // 3. Prune any unreferenced texture `.uasset`/`.uexp` under `env_dir/Textures/`.
    let mut pruned_textures = 0usize;
    for path in collect_ue_packages(&env_dir.join("Textures"))? {
        let Some(pkg) = env_uasset_package_path(env_dir, env_ue_base, &path) else {
            continue;
        };
        if !ref_textures.contains(&pkg.to_ascii_uppercase()) {
            remove_uasset_pair(&path);
            pruned_textures += 1;
        }
    }

    Ok((pruned_mats, pruned_textures))
}

fn expand_referenced_mic_parents(
    env_dir: &Path,
    env_ue_base: &str,
    mat_prefixes: &[&str],
    ref_mats: &mut HashSet<String>,
) -> Result<()> {
    let mut mic_files: Vec<(String, PathBuf)> = Vec::new();
    for dir in [
        env_dir.join("Materials"),
        env_dir.join("Props").join("Materials"),
    ] {
        for path in collect_ue_packages(&dir)? {
            if let Some(pkg) = env_uasset_package_path(env_dir, env_ue_base, &path) {
                mic_files.push((pkg.to_ascii_uppercase(), path));
            }
        }
    }
    for _ in 0..4 {
        let before = ref_mats.len();
        for (pkg_up, path) in &mic_files {
            if ref_mats.contains(pkg_up) {
                collect_header_refs_with_prefixes(path, mat_prefixes, ref_mats);
            }
        }
        if ref_mats.len() == before {
            break;
        }
    }
    Ok(())
}

fn env_uasset_package_path(
    env_dir: &Path,
    env_ue_base: &str,
    uasset_path: &Path,
) -> Option<String> {
    let rel = uasset_path.strip_prefix(env_dir).ok()?;
    let rel_no_ext = rel.with_extension("");
    let slash = rel_no_ext.to_string_lossy().replace('\\', "/");
    Some(format!("{env_ue_base}/{slash}"))
}

fn collect_header_refs_with_prefixes(
    uasset_path: &Path,
    upper_prefixes: &[&str],
    out_upper: &mut HashSet<String>,
) {
    let Ok(bytes) = fs::read(uasset_path) else {
        return;
    };
    let Ok(hdr) = UAssetHeader::parse(&bytes) else {
        return;
    };
    for name in &hdr.names {
        let up = name.to_ascii_uppercase();
        if upper_prefixes.iter().any(|p| up.starts_with(p)) {
            out_upper.insert(up);
        }
    }
}

fn remove_uasset_pair(uasset_path: &Path) {
    let _ = fs::remove_file(uasset_path);
    let _ = fs::remove_file(uasset_path.with_extension("uexp"));
    let _ = fs::remove_file(uasset_path.with_extension("ubulk"));
}

fn cook_stage_prm_meshes(
    root: &Path,
    stage_cfg: &StageBuildConfig,
    shift_m: [f32; 3],
    env_dir: &Path,
    env_ue_base: &str,
    mat_pkg: &str,
    mat_obj: &str,
) -> Result<Vec<PlacedActorEntry>> {
    let level_common = root
        .join("work")
        .join("wrcg_fs")
        .join("COMMON")
        .join("LEVELS")
        .join(&stage_cfg.wrcg_level);
    let mut prm_files = Vec::new();
    for subdir in ["ROADBUILDSTEP", "SPLINEMESHSKINNERBUILDSTEP"] {
        let dir = level_common.join(subdir);
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("prm"))
                {
                    prm_files.push((subdir, p));
                }
            }
        }
    }
    if prm_files.is_empty() {
        return Ok(Vec::new());
    }
    prm_files.sort_by(|a, b| a.1.cmp(&b.1));

    let road_dir = env_dir.join("Meshes").join("Road");
    fs::create_dir_all(&road_dir)?;
    let mat_ref = StaticMeshMaterialRef {
        package_path: mat_pkg.to_string(),
        asset_name: mat_obj.to_string(),
        slot_name: "RoadMat".to_string(),
        class_name: MaterialImportClass::MaterialInstanceConstant,
    };

    let cooked: Vec<PlacedActorEntry> = prm_files
        .par_iter()
        .filter_map(|(subdir, prm_path)| {
            cook_single_prm_mesh(
                subdir,
                prm_path,
                &stage_cfg.name,
                shift_m,
                env_ue_base,
                &road_dir,
                &mat_ref,
            )
        })
        .collect();

    Ok(cooked)
}

fn cook_single_prm_mesh(
    subdir: &str,
    prm_path: &Path,
    stage_name: &str,
    shift_m: [f32; 3],
    env_ue_base: &str,
    road_dir: &Path,
    mat_ref: &StaticMeshMaterialRef,
) -> Option<PlacedActorEntry> {
    let raw = fs::read(prm_path).ok()?;
    let prm = read_prm(&raw).ok()?;
    let origin_cm = compute_prm_world_origin_cm(&prm, shift_m);
    let mut lod_builder = StaticMeshLodBuilder::new(1);
    let mut total_tris = 0usize;

    for section in &prm.sections {
        let Some(lod0) = section.lods.first() else {
            continue;
        };
        let xf = section.transform;
        for sub in &lod0.submeshes {
            if sub.positions.is_empty() || sub.indices.len() < 3 {
                continue;
            }
            let uvs = sub.uv0();
            total_tris += lod_builder_add_prm_submesh(
                &mut lod_builder,
                &PrmSubmeshTransform {
                    xf,
                    shift_m,
                    origin_cm,
                    uv_scale: [1.0, 1.0],
                    uv_offset: [0.0, 0.0],
                    z_bias_m: 0.0,
                    world_planar_uv_tile_m: None,
                    junction_conformer: None,
                },
                &sub.positions,
                &sub.normals,
                &uvs,
                &sub.indices,
            );
        }
    }

    if total_tris == 0 {
        return None;
    }

    let raw_stem = prm_path.file_stem()?.to_str()?;
    let tag = if subdir == "ROADBUILDSTEP" { "R" } else { "S" };
    let clean: String = raw_stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mesh_name = format!("SM_{stage_name}Prm_{tag}_{clean}");
    let pkg_path = format!("{env_ue_base}/Meshes/Road/{mesh_name}");
    let actor_name = format!("WrcgPrm_{tag}_{clean}");

    let lod = lod_builder.build();
    let body_setup = BodySetupAggGeom {
        collision_profile: "NoCollision".to_string(),
        ..Default::default()
    };

    let sm = StaticMeshAsset::new(
        pkg_path.clone(),
        mesh_name.clone(),
        vec![mat_ref.clone()],
        vec![lod],
        body_setup,
    );
    let out_path = road_dir.join(format!("{mesh_name}.uasset"));
    sm.write_to_files(&out_path).ok()?;
    Some((actor_name, pkg_path, mesh_name, origin_cm))
}

fn compute_prm_world_origin_cm(prm: &wrcg_formats::prm::PrmFile, shift_m: [f32; 3]) -> [f64; 3] {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for section in &prm.sections {
        let Some(lod0) = section.lods.first() else {
            continue;
        };
        let xf = section.transform;
        for sub in &lod0.submeshes {
            for &p in &sub.positions {
                let wp = xf.transform_point3(Vec3::from_array(p));
                let x = (f64::from(wp.x) - f64::from(shift_m[0])) * 100.0;
                let y = -(f64::from(wp.y) - f64::from(shift_m[1])) * 100.0;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if min_x.is_finite() {
        [
            f64::midpoint(min_x, max_x),
            f64::midpoint(min_y, max_y),
            0.0,
        ]
    } else {
        [0.0, 0.0, 0.0]
    }
}

pub(crate) struct PrmSubmeshTransform<'a> {
    pub(crate) xf: glam::Mat4,
    pub(crate) shift_m: [f32; 3],
    pub(crate) origin_cm: [f64; 3],
    pub(crate) uv_scale: [f32; 2],
    pub(crate) uv_offset: [f32; 2],
    pub(crate) z_bias_m: f32,
    /// When `Some(tile_m)`, project world-space WRCG XY coordinates (`pos.x / tile_m, pos.y / tile_m`)
    /// instead of mesh `uv0` (used for `vc.R >= 240` world-space cobblestone plazas such as `pt_06`).
    pub(crate) world_planar_uv_tile_m: Option<f32>,
    pub(crate) junction_conformer: Option<(&'a PrmJunctionConformer, usize)>,
}

/// Transform a `.PRM` vertex into UE5 local centimetres (including junction conforming,
/// stage-origin shift, optional Z bias and Y-axis handedness negation).
fn prm_vertex_world_ue_pos(xform: &PrmSubmeshTransform<'_>, p: [f32; 3]) -> [f32; 3] {
    let wp = xform.xf.transform_point3(Vec3::from_array(p)).to_array();
    let conformed = match xform.junction_conformer {
        Some((conf, asset_idx)) => conf.conform_point(asset_idx, wp),
        None => wp,
    };
    let wm = [
        conformed[0] - xform.shift_m[0],
        conformed[1] - xform.shift_m[1],
        conformed[2] - xform.shift_m[2] + xform.z_bias_m,
    ];
    // Keep exact `0.0 cm` Z parity with `BakedData` road collision (plus optional ribbon bias).
    [
        wm[0] * 100.0 - xform.origin_cm[0] as f32,
        -wm[1] * 100.0 - xform.origin_cm[1] as f32,
        wm[2] * 100.0 - xform.origin_cm[2] as f32,
    ]
}

/// Emit the three `.PRM` UV channels (`UV0`, `UV1`, `UV2`) for one road vertex.
fn prm_vertex_uv_channels(
    xform: &PrmSubmeshTransform<'_>,
    raw_uv: [f32; 2],
) -> ([f32; 2], [f32; 2], [f32; 2]) {
    let u = raw_uv[0] * xform.uv_scale[0] + xform.uv_offset[0];
    let v = raw_uv[1] * xform.uv_scale[1] + xform.uv_offset[1];
    ([u, v], [0.5, v], [0.0, v])
}

/// Compute a triangle's UV0-derived tangent and handedness sign (`±1.0`) in UE5 coordinates
/// from `(dP/du, dP/dv)` derivatives, orthogonalizing the tangent against `normal`; falls back to
/// `(up.cross(normal), 1.0)` only when the triangle's UV area (or projected tangent) is degenerate.
pub(crate) fn prm_uv_tangent_and_sign_ue(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    normal: Vec3,
) -> ([f32; 3], f32) {
    let fallback = || {
        let up = if normal.z.abs() < 0.99 {
            Vec3::Z
        } else {
            Vec3::X
        };
        (up.cross(normal).normalize_or(Vec3::X).to_array(), 1.0)
    };
    let e1 = Vec3::from_array(p1) - Vec3::from_array(p0);
    let e2 = Vec3::from_array(p2) - Vec3::from_array(p0);
    let du1 = uv1[0] - uv0[0];
    let dv1 = uv1[1] - uv0[1];
    let du2 = uv2[0] - uv0[0];
    let dv2 = uv2[1] - uv0[1];
    let det = du1 * dv2 - du2 * dv1;
    if det.abs() <= 1e-8 {
        return fallback();
    }
    let raw_tangent = (e1 * dv2 - e2 * dv1) / det;
    let raw_bitangent = (e2 * du1 - e1 * du2) / det;
    let orthogonal = raw_tangent - normal * normal.dot(raw_tangent);
    if orthogonal.length_squared() <= 1e-10 {
        fallback()
    } else {
        let tangent = orthogonal.normalize();
        let sign = if normal.cross(tangent).dot(raw_bitangent) >= 0.0 {
            1.0
        } else {
            -1.0
        };
        (tangent.to_array(), sign)
    }
}

pub(crate) fn lod_builder_add_prm_submesh(
    lod_builder: &mut StaticMeshLodBuilder,
    xform: &PrmSubmeshTransform<'_>,
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> usize {
    if positions.is_empty() || indices.len() < 3 {
        return 0;
    }
    let nverts = positions.len();
    // Emit only vertices referenced by `indices` so splitting a submesh into Section A (`RoadBase`)
    // and Section B (`RoadSide`) produces zero duplicate/unused vertices and zero UV conflicts.
    let mut remap = vec![u32::MAX; nverts];
    let mut tris = 0usize;
    for tri in indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= nverts || i1 >= nverts || i2 >= nverts {
            continue;
        }
        let tri_verts = [i0, i1, i2];
        let needs_geom = tri_verts.iter().any(|&vi| remap[vi] == u32::MAX);
        let mut tri_ue_pos = [[0.0f32; 3]; 3];
        let mut tri_uvs = [([0.0f32; 2], [0.0f32; 2], [0.0f32; 2]); 3];
        if needs_geom {
            for (k, &vi) in tri_verts.iter().enumerate() {
                tri_ue_pos[k] = prm_vertex_world_ue_pos(xform, positions[vi]);
                let raw_uv = if let Some(tile_m) = xform.world_planar_uv_tile_m
                    && tile_m.is_finite()
                    && tile_m > 1e-3
                {
                    let wp = xform.xf.transform_point3(Vec3::from_array(positions[vi]));
                    [wp.x / tile_m, wp.y / tile_m]
                } else {
                    uvs.get(vi).copied().unwrap_or([0.0, 0.0])
                };
                tri_uvs[k] = prm_vertex_uv_channels(xform, raw_uv);
            }
        }
        let mut out_tri = [0u32; 3];
        for (k, &vi) in tri_verts.iter().enumerate() {
            let mut dst = remap[vi];
            if dst == u32::MAX {
                let raw_n = normals.get(vi).copied().unwrap_or([0.0, 0.0, 1.0]);
                let wn = xform.xf.transform_vector3(Vec3::from_array(raw_n));
                let ue_n = Vec3::new(wn.x, -wn.y, wn.z).normalize_or(Vec3::Z);
                let (tangent, tangent_sign) = prm_uv_tangent_and_sign_ue(
                    tri_ue_pos[0],
                    tri_ue_pos[1],
                    tri_ue_pos[2],
                    tri_uvs[0].0,
                    tri_uvs[1].0,
                    tri_uvs[2].0,
                    ue_n,
                );
                let (uv0, uv1, uv2) = tri_uvs[k];
                dst = lod_builder.add_vertex_multi_uv(
                    tri_ue_pos[k],
                    ue_n.to_array(),
                    tangent,
                    tangent_sign,
                    vec![uv0, uv1, uv2],
                );
                remap[vi] = dst;
            }
            out_tri[k] = dst;
        }
        // UE5 is left-handed CW: Y-negation already flips handedness, so keep [0, 1, 2] unswapped.
        lod_builder.add_triangle(out_tri[0], out_tri[1], out_tri[2]);
        tris += 1;
    }
    tris
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crowd_07::plan_stage_crowds_with_fences;

    fn mk_tex(name: &str, is_diffuse: bool, is_normal: bool, is_orm: bool) -> CookedTextureInfo {
        CookedTextureInfo {
            package_path: format!("/Game/Test/Textures/{name}"),
            object_name: name.to_string(),
            is_diffuse,
            is_normal,
            is_orm,
            source_vpath: None,
        }
    }

    #[test]
    fn surface_texture_selector_rejects_crowd_and_prop_textures_and_splits_terrain_vs_road() {
        let cooked = vec![
            mk_tex("T_AFR_MALE_PUBLIC_DIFF", true, false, false),
            mk_tex("T_HAIR_PUBLIC_NRM", false, true, false),
            mk_tex("T_HAIR_PUBLIC_IOR_L", false, false, true),
            mk_tex("T_MARSHAL_JACKET_DIFF", true, false, false),
            mk_tex("T_CADILLAC_CAR_DIFF", true, false, false),
            mk_tex("T_WS_ASPHALT_ROAD_DIFF", true, false, false),
            mk_tex("T_TERRAIN_GRASS_01_DIFF", true, false, false),
            mk_tex("T_WS_ASPHALT_ROAD_NRM", false, true, false),
            mk_tex("T_TERRAIN_GRASS_01_NRM", false, true, false),
            mk_tex("T_WS_ASPHALT_ROAD_IOR_L", false, false, true),
            mk_tex("T_TERRAIN_GRASS_01_IOR_L", false, false, true),
        ];

        assert_eq!(
            select_surface_texture(&cooked, |t| t.is_diffuse, TERRAIN_PREFERRED_TOKENS)
                .map(|(_, obj)| obj),
            Some("T_TERRAIN_GRASS_01_DIFF")
        );
        assert_eq!(
            select_surface_texture(&cooked, |t| t.is_normal, TERRAIN_PREFERRED_TOKENS)
                .map(|(_, obj)| obj),
            Some("T_TERRAIN_GRASS_01_NRM")
        );
        assert_eq!(
            select_surface_texture(&cooked, |t| t.is_orm, TERRAIN_PREFERRED_TOKENS)
                .map(|(_, obj)| obj),
            Some("T_TERRAIN_GRASS_01_IOR_L")
        );
        assert_eq!(
            select_surface_texture(&cooked, |t| t.is_diffuse, ROAD_PREFERRED_TOKENS)
                .map(|(_, obj)| obj),
            Some("T_WS_ASPHALT_ROAD_DIFF")
        );
        assert_eq!(
            select_surface_texture(&cooked, |t| t.is_normal, ROAD_PREFERRED_TOKENS)
                .map(|(_, obj)| obj),
            Some("T_WS_ASPHALT_ROAD_NRM")
        );
        assert_eq!(
            select_surface_texture(&cooked, |t| t.is_orm, ROAD_PREFERRED_TOKENS)
                .map(|(_, obj)| obj),
            Some("T_WS_ASPHALT_ROAD_IOR_L")
        );

        // If ONLY crowd/prop textures exist, return None rather than binding skin/hair to terrain/road
        let crowd_only = vec![
            mk_tex("T_AFR_MALE_PUBLIC_DIFF", true, false, false),
            mk_tex("T_HAIR_PUBLIC_NRM", false, true, false),
        ];
        assert!(
            select_surface_texture(&crowd_only, |t| t.is_diffuse, TERRAIN_PREFERRED_TOKENS)
                .is_none()
        );
    }

    #[test]
    fn prm_submesh_preserves_ue5_cw_front_facing_winding() {
        let mut lod_builder = StaticMeshLodBuilder::new(1);
        let positions = [[0.0f32, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]];
        let normals = [[0.0f32, 0.0, 1.0]; 3];
        let uvs = [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let indices = [0u32, 1, 2];

        let tris = lod_builder_add_prm_submesh(
            &mut lod_builder,
            &PrmSubmeshTransform {
                xf: glam::Mat4::IDENTITY,
                shift_m: [0.0, 0.0, 0.0],
                origin_cm: [0.0, 0.0, 0.0],
                uv_scale: [1.0, 1.0],
                uv_offset: [0.0, 0.0],
                z_bias_m: 0.0,
                world_planar_uv_tile_m: None,
                junction_conformer: None,
            },
            &positions,
            &normals,
            &uvs,
            &indices,
        );
        assert_eq!(tris, 1);
        let lod = lod_builder.build();
        assert_eq!(lod.indices, vec![0, 1, 2]);
        let p0 = Vec3::from_array(lod.positions[0]);
        let p1 = Vec3::from_array(lod.positions[1]);
        let p2 = Vec3::from_array(lod.positions[2]);
        assert!(
            (p1 - p0).cross(p2 - p0).z < 0.0,
            "PRM upward triangle must have cross.z < 0 for UE5 left-handed CW winding"
        );
    }

    #[test]
    fn prm_submesh_derives_uv_aligned_tangents_and_falls_back_on_degenerate_uv() {
        let transform = PrmSubmeshTransform {
            xf: glam::Mat4::IDENTITY,
            shift_m: [0.0, 0.0, 0.0],
            origin_cm: [0.0, 0.0, 0.0],
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
            z_bias_m: 0.0,
            world_planar_uv_tile_m: None,
            junction_conformer: None,
        };
        // Rotated WRCG triangle: UE positions p0=(0,0), p1=(6,-8), p2=(-8,-6).
        // UVs align +U along p0->p1, so the UV tangent must be (0.6, -0.8, 0), NOT the
        // normal-only fallback `X x Z = (0, -1, 0)`.
        let positions = [[0.0f32, 0.0, 0.0], [6.0, 8.0, 0.0], [-8.0, 6.0, 0.0]];
        let normals = [[0.0f32, 0.0, 1.0]; 3];
        let uvs = [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let mut builder = StaticMeshLodBuilder::new(1);
        assert_eq!(
            lod_builder_add_prm_submesh(
                &mut builder,
                &transform,
                &positions,
                &normals,
                &uvs,
                &[0u32, 1, 2],
            ),
            1
        );
        let lod = builder.build();
        let (tangent, _) = ue_asset::static_mesh::unpack_normal(lod.tangents_x[0]);
        let tangent = Vec3::from_array(tangent);
        let expected = Vec3::new(0.6, -0.8, 0.0);
        assert!(
            tangent.dot(expected) > 0.98,
            "expected UV-derived tangent {expected:?}, got {tangent:?}"
        );
        let fallback = Vec3::new(0.0, -1.0, 0.0);
        assert!(
            tangent.dot(fallback) < 0.9,
            "UV tangent must not collapse to normal-only fallback"
        );

        // Collinear/degenerate UVs -> fallback `up.cross(normal)` = (0, -1, 0).
        let deg_positions = [[0.0f32, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]];
        let deg_uvs = [[0.25f32, 0.5], [0.25, 0.5], [0.25, 0.5]];
        let mut builder2 = StaticMeshLodBuilder::new(1);
        lod_builder_add_prm_submesh(
            &mut builder2,
            &transform,
            &deg_positions,
            &normals,
            &deg_uvs,
            &[0u32, 1, 2],
        );
        let lod2 = builder2.build();
        let (fallback_tangent, _) = ue_asset::static_mesh::unpack_normal(lod2.tangents_x[0]);
        assert!(
            Vec3::from_array(fallback_tangent).dot(fallback) > 0.98,
            "degenerate UV area must fall back to up.cross(normal), got {fallback_tangent:?}"
        );
    }

    #[test]
    fn bc5_snorm_to_unorm_maps_signed_endpoints_bijectively_and_preserves_order() {
        // Block 0: 8-value mode (e0 > e1 in signed i8: +127 > -128 for R; 0 > -64 for G).
        // Block 1: 6-value mode (e0 <= e1 in signed i8: -10 <= +10 for R; 0 <= 0 for G).
        let idx_r = [0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC];
        let idx_g = [0xDEu8, 0xF0, 0x11, 0x22, 0x33, 0x44];
        let mut buf = Vec::new();
        buf.extend_from_slice(&[127i8 as u8, (-128i8) as u8]);
        buf.extend_from_slice(&idx_r);
        buf.extend_from_slice(&[0i8 as u8, (-64i8) as u8]);
        buf.extend_from_slice(&idx_g);
        buf.extend_from_slice(&[(-10i8) as u8, 10i8 as u8]);
        buf.extend_from_slice(&idx_r);
        buf.extend_from_slice(&[0i8 as u8, 0i8 as u8]);
        buf.extend_from_slice(&idx_g);

        bc5_snorm_to_unorm_in_place(&mut buf);

        // Block 0 endpoints: +127 -> 255, -128 -> 0 (still e0 > e1); 0 -> 128, -64 -> 64 (still e0 > e1).
        assert_eq!((buf[0], buf[1]), (255, 0));
        assert!(buf[0] > buf[1]);
        assert_eq!(&buf[2..8], &idx_r);
        assert_eq!((buf[8], buf[9]), (128, 64));
        assert!(buf[8] > buf[9]);
        assert_eq!(&buf[10..16], &idx_g);

        // Block 1 endpoints: -10 -> 118, +10 -> 138 (still e0 <= e1); 0 -> 128 flat neutral!
        assert_eq!((buf[16], buf[17]), (118, 138));
        assert!(buf[16] <= buf[17]);
        assert_eq!(&buf[18..24], &idx_r);
        assert_eq!((buf[24], buf[25]), (128, 128));
        assert_eq!(&buf[26..32], &idx_g);
    }

    #[test]
    fn terrain_tile_static_mesh_maps_exact_unit_uvs_matching_pws_albedo_bounds() {
        let shift_m = [500.0f32, -250.0, 10.0];
        let tile_x = 2; // WRCG x in [256, 384]
        let tile_y = -1; // WRCG y in [-128, 0]
        let bounds_m = [256.0f32, -128.0, 128.0];
        let to_ue = |x: f32, y: f32| [(x - shift_m[0]) * 100.0, -(y - shift_m[1]) * 100.0, 0.0];
        let tile = TerrainTile {
            tile_x,
            tile_y,
            positions_cm: vec![
                to_ue(256.0, -128.0),
                to_ue(384.0, -128.0),
                to_ue(384.0, 0.0),
                to_ue(256.0, 0.0),
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        let mat_ref = StaticMeshMaterialRef {
            package_path: "/Game/Test/MI_Tile".into(),
            asset_name: "MI_Tile".into(),
            slot_name: "TerrainMat".into(),
            class_name: MaterialImportClass::MaterialInstanceConstant,
        };
        let origin = terrain_tile_origin_cm(&tile);
        let sm = build_terrain_tile_static_mesh(
            &tile,
            origin,
            "/Game/Test/SM_Tile",
            "SM_Tile",
            &mat_ref,
            Some((bounds_m, shift_m)),
            None,
        );
        let uvs = &sm.lods[0].uvs;
        assert!((uvs[0][0][0] - 0.0).abs() < 1e-4 && (uvs[0][0][1] - 0.0).abs() < 1e-4);
        assert!((uvs[1][0][0] - 1.0).abs() < 1e-4 && (uvs[1][0][1] - 0.0).abs() < 1e-4);
        assert!((uvs[2][0][0] - 1.0).abs() < 1e-4 && (uvs[2][0][1] - 1.0).abs() < 1e-4);
        assert!((uvs[3][0][0] - 0.0).abs() < 1e-4 && (uvs[3][0][1] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn prm_submesh_preserves_collision_z_parity_and_applies_junction_conformer() {
        let primary = vec![
            ([0.0f32, 0.0, 10.0], [10.0, 0.0, 10.0], [10.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [10.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let secondary = vec![
            ([8.0f32, 0.0, 10.04], [18.0, 0.0, 10.04], [18.0, 6.0, 10.04]),
            ([8.0, 0.0, 10.04], [18.0, 6.0, 10.04], [8.0, 6.0, 10.04]),
        ];
        let conf = PrmJunctionConformer::build(&[(false, secondary), (true, primary)]);

        let mut lod_builder = StaticMeshLodBuilder::new(1);
        // Vertex 0 overlaps primary (+4 cm above) -> tucked -0.8 cm below primary (999.2 cm).
        // Vertex 1 & 2 are far from primary (x = 15 m, u = 0.0 outer skirt!) -> 0.0 cm skirt drop!
        let positions = [[9.0f32, 3.0, 10.04], [15.0, 0.0, 10.04], [15.0, 6.0, 10.04]];
        let normals = [[0.0, 0.0, 1.0]; 3];
        let uvs = [[0.5, 0.0], [0.0, 0.0], [1.0, 1.0]];
        let indices = [0u32, 1, 2];

        let tris = lod_builder_add_prm_submesh(
            &mut lod_builder,
            &PrmSubmeshTransform {
                xf: glam::Mat4::IDENTITY,
                shift_m: [0.0, 0.0, 0.0],
                origin_cm: [0.0, 0.0, 0.0],
                uv_scale: [1.0, 1.0],
                uv_offset: [0.0, 0.0],
                z_bias_m: 0.0,
                world_planar_uv_tile_m: None,
                junction_conformer: Some((&conf, 0)),
            },
            &positions,
            &normals,
            &uvs,
            &indices,
        );
        assert_eq!(tris, 1);
        let lod = lod_builder.build();
        assert!(
            lod.colors.is_empty(),
            "opaque road meshes must omit synthetic FColor wear/dust channels"
        );
        assert!(
            (lod.positions[0][2] - 999.2).abs() < 1e-2,
            "overlapping secondary end must tuck -0.8 cm under primary, got {}",
            lod.positions[0][2]
        );
        // Outer edge u=0.0 and u=1.0 must stay at exact 1004.0 cm (0.0 cm visual-vs-BakedData delta).
        assert!((lod.positions[1][2] - 1004.0).abs() < 1e-3);
        assert!((lod.positions[2][2] - 1004.0).abs() < 1e-3);
    }

    #[test]
    fn foliage_mesh_for_species_only_returns_verified_acr07_stock_meshes() {
        const VERIFIED_STOCK_FOLIAGE: &[&str] = &[
            "/Game/Foliage/Trees/AleppoPine/SM_AleppoPine02",
            "/Game/Foliage/Trees/Blackpine/SM_Blackpine06",
            "/Game/Foliage/Trees/Blackpine/SM_Blackpine09",
            "/Game/Foliage/Trees/Olivetree/SM_Olivetree01",
            "/Game/Foliage/Trees/Olivetree/SM_Olivetree02",
            "/Game/Foliage/Trees/Olivetree/SM_Olivetree03",
            "/Game/Foliage/GroundCover/GreenGrassLong02/SM_GreengrassLong02",
            "/Game/Foliage/GroundCover/WildGrass/SM_WildGrassServicePark",
            "/Game/Foliage/GroundCover/DryGrass05/SM_Drygrass05",
            "/Game/Foliage/Trees/Boxthorn/SM_Boxthorn01",
            "/Game/Foliage/Trees/Blackmaple/SM_Blackmaple06",
            "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch03",
            "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch06",
            "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch12",
        ];
        for species in [
            "oak",
            "pine",
            "spruce",
            "olive",
            "grass",
            "groundcover",
            "shrub",
            "bush",
            "birch",
            "broadleaf",
        ] {
            for idx in 0..6 {
                let (pkg, obj) = foliage_mesh_for_species(species, idx);
                assert!(
                    !pkg.contains("SM_Oak")
                        && !pkg.contains("SM_GrassClump_01")
                        && !pkg.contains("SM_Blackmaple02"),
                    "Nonexistent SM_Oak, RVT-black SM_GrassClump_01, or leaning SM_Blackmaple02 must never be returned for '{species}'"
                );
                assert!(
                    VERIFIED_STOCK_FOLIAGE.contains(&pkg),
                    "Unverified foliage mesh '{pkg}' for '{species}' variant {idx}"
                );
                assert_eq!(pkg.rsplit('/').next(), Some(obj));
            }
        }
    }

    #[test]
    fn decal_diffuse_paths_preserve_dxt5_alpha_and_calibrate_only_tarmac_patches() {
        use wrcg_formats::ptx::{PtxMip, PtxTexture};

        // Real DXT5 decal block with non-opaque alpha (alpha0 = 32, alpha1 = 255).
        let mut decal_block = [0u8; 16];
        decal_block[0] = 32;
        decal_block[1] = 255;
        decal_block[2..8].copy_from_slice(&[0x55, 0xAA, 0x12, 0x34, 0x56, 0x78]);
        decal_block[8..16].copy_from_slice(&[0x21, 0x43, 0x65, 0x87, 0x03, 0x02, 0x01, 0x00]);
        let ptx = PtxTexture {
            width: 4,
            height: 4,
            depth: 1,
            mip_count: 1,
            flags: 0x10000,
            texture_type: 0,
            format: PtxFormat::Bc3,
            mips: vec![PtxMip {
                width: 4,
                height: 4,
                data: decal_block.to_vec(),
                surface_count: 1,
            }],
        };

        // Tire / dirt / sand / generic crack decals stay untoned and pass through verbatim.
        for vpath in [
            "WIN32/GRAPH/DECALS/ASPHALT/TEXTURES/D_ASPHALT_CRACK_01_DIFF.PTX",
            "WIN32/GRAPH/DECALS/GRAVEL/TEXTURES/GRAVEL_TIRE_PRINT_TURN_B_DIFF.PTX",
            "WIN32/GRAPH/DECALS/GRAVEL/TEXTURES/SAND_PATCH_DIFF.PTX",
            "WIN32/GRAPH/DECALS/ASPHALT/TEXTURES/TARMAC_DECAL_SKID_01_DIFF.PTX",
        ] {
            let (opaque_surface, tone) = classify_ptx_surface_cooking(vpath, true, true);
            assert!(
                !opaque_surface,
                "decal '{vpath}' must stay DXT5, never opaque DXT1"
            );
            assert_eq!(tone, PtxToneMode::None, "decal '{vpath}' must not be toned");
            let (pf, w, h, srgb, mips) =
                cook_non_orm_ptx_mips(&ptx, true, tone, opaque_surface, 0.6).unwrap();
            assert_eq!(pf, PixelFormat::Dxt5, "decal '{vpath}' must stay PF_DXT5");
            assert_eq!((w, h), (4, 4));
            assert!(srgb);
            assert_eq!(
                mips[0].data,
                decal_block.to_vec(),
                "decal '{vpath}' alpha/RGB block must pass through losslessly"
            );
        }

        // Tarmac/asphalt road-patch/blend/slice/puddle/crack/pothole decals stay PF_DXT5,
        // keep their raw untoned PLM diffuse RGB, and preserve their DXT5 alpha bytes verbatim.
        for vpath in [
            "WIN32/GRAPH/DECALS/ASPHALT/TEXTURES/TARMAC_ROAD_PATCH3_DIFF.PTX",
            "WIN32/GRAPH/DECALS/ASPHALT/TEXTURES/DECAL_ASPHALTSLICE_01_DIFF.PTX",
            "WIN32/GRAPH/DECALS/BLEND_ROAD/TEXTURES/D_TC_ROADBLENDPANZER_01_DIFF.PTX",
            "WIN32/GRAPH/DECALS/ASPHALT/TEXTURES/TARMAC_ROAD_CLEAN_A_DIFF.PTX",
            "WIN32/GRAPH/DECALS/ASPHALT/TEXTURES/TARMAC_DECAL_PUDDLE_01_DIFF.PTX",
            "WIN32/GRAPH/DECALS/ASPHALT/TEXTURES/TARMAC_DECAL_CRACK_01_DIFF.PTX",
            "WIN32/GRAPH/DECALS/ASPHALT/TEXTURES/TARMAC_DECAL_POTHOLE_08_DIFF.PTX",
        ] {
            let (opaque_surface, tone) = classify_ptx_surface_cooking(vpath, true, true);
            assert!(
                !opaque_surface,
                "tarmac decal '{vpath}' must never become opaque DXT1"
            );
            assert_eq!(
                tone,
                PtxToneMode::None,
                "tarmac decal '{vpath}' must stay untoned (raw PLM diffuse)"
            );
            let (pf, w, h, srgb, mips) =
                cook_non_orm_ptx_mips(&ptx, true, tone, opaque_surface, 0.6).unwrap();
            assert_eq!(pf, PixelFormat::Dxt5, "decal '{vpath}' must stay PF_DXT5");
            assert_eq!((w, h), (4, 4));
            assert!(srgb);
            assert_eq!(
                mips[0].data,
                decal_block.to_vec(),
                "tarmac decal '{vpath}' RGB/alpha blocks must pass through verbatim"
            );
        }

        // Real road diffuse still gets opaque DXT1 + road luminance calibration.
        let (opaque_road, road_tone) = classify_ptx_surface_cooking(
            "WIN32/GRAPH/ROADS_PROCEDURAL/TARMAC/TEXTURES/WS_ASPHALT_PANZERPLATTE_01_DIFF.PTX",
            true,
            false,
        );
        assert!(opaque_road);
        assert_eq!(road_tone, PtxToneMode::Road);

        // Road-line cutout strips keep PF_DXT5 alpha and untoned bright white RGB.
        for line_vpath in [
            "WIN32/GRAPH/ROADS/TARMAC_LINES/TEXTURES/LINES_GENERIC_CLEAN_DIFF.PTX",
            "WIN32/GRAPH/ROADS/TARMAC_LINES/TEXTURES/LINES_GENERIC_DIRTY_DIFF.PTX",
            "WIN32/GRAPH/ROADS/TEXTURES/ROAD_LINE_DASHED_DIFF.PTX",
            "WIN32/GRAPH/ROADS/TEXTURES/LANE_MARKING_01_DIFF.PTX",
            "WIN32/GRAPH/ROADS/TEXTURES/SOLID_LINE_WHITE_DIFF.PTX",
        ] {
            assert_eq!(
                classify_ptx_surface_cooking(line_vpath, true, false),
                (false, PtxToneMode::None),
                "road-line cutout '{line_vpath}' must preserve DXT5 alpha and white RGB"
            );
        }
    }

    #[test]
    fn snow_toning_applies_only_to_terrain_road_and_snow_textures() {
        for prop_vpath in [
            "WIN32/GRAPH/PROPS/FURNITURE/TEXTURES/T_BAZAR_TABLE_DIFF.PTX",
            "WIN32/GRAPH/PROPS/FURNITURE/TEXTURES/T_CHAISE_1_DIFF.PTX",
            "WIN32/GRAPH/PROPS/LIGHTS/TEXTURES/T_CONSTRUCTION_LIGHT_01_DIFF.PTX",
            "WIN32/GRAPH/PROPS/SIGNS/TEXTURES/T_STAGE_START_DIFF.PTX",
            "WIN32/GRAPH/BUILDINGS/WOOD/TEXTURES/T_CABIN_WALL_DIFF.PTX",
        ] {
            let (opaque, tone) = classify_ptx_surface_cooking(prop_vpath, true, true);
            assert!(
                !opaque,
                "prop '{prop_vpath}' must not become opaque surface"
            );
            assert_eq!(
                tone,
                PtxToneMode::None,
                "prop '{prop_vpath}' must never be bleached on snow stages"
            );
        }
        assert_eq!(
            classify_ptx_surface_cooking(
                "WIN32/GRAPH/TERRAIN/TEXTURES/T_DIRT_DIFF.PTX",
                true,
                true
            ),
            (true, PtxToneMode::Snow)
        );
        assert_eq!(
            classify_ptx_surface_cooking(
                "WIN32/GRAPH/PROPS/ICE/TEXTURES/T_SNOW_DRIFT_DIFF.PTX",
                true,
                true
            ),
            (false, PtxToneMode::Snow)
        );
        assert_eq!(
            classify_ptx_surface_cooking(
                "WIN32/GRAPH/ROADS_PROCEDURAL/SNOW/TEXTURES/WS_ASPHALT_SWEDEN_DIFF.PTX",
                true,
                true
            ),
            (true, PtxToneMode::RoadAndSnow)
        );
        assert_eq!(
            classify_ptx_surface_cooking(
                "WIN32/GRAPH/DECALS/SNOW/TEXTURES/DECAL_SNOW_EDGE_DIFF.PTX",
                true,
                true
            ),
            (false, PtxToneMode::None)
        );
        // Normal / IOR maps must never be snow-toned even if misclassified as diffuse.
        assert_eq!(
            classify_ptx_surface_cooking(
                "WIN32/GRAPH/TERRAIN/SNOW/TEXTURES/TE_SNOW_ROUGH_BLUE_01_NRMIOR.PTX",
                true,
                true
            ),
            (true, PtxToneMode::None)
        );
        assert_eq!(
            classify_ptx_surface_cooking(
                "WIN32/GRAPH/TERRAIN/SNOW/TEXTURES/TE_SNOW_PACK_IOR.PTX",
                true,
                true
            ),
            (true, PtxToneMode::None)
        );
    }

    #[test]
    fn dark_tarmac_patch_decal_passes_through_raw_with_dxt5_alpha_intact() {
        use wrcg_formats::ptx::{PtxMip, PtxTexture};

        // Dark tarmac patch decal (mean ~62 sRGB) keeps its raw PLM diffuse RGB and PF_DXT5
        // alpha blocks byte-exact (no road luminance lifting).
        let mut dark_block = [0u8; 16];
        dark_block[0..8].copy_from_slice(&[32, 255, 0xAA, 0x55, 0x12, 0x34, 0x56, 0x78]);
        let dark_gray_565 = ((7u16 << 11) | (15u16 << 5) | 7u16).to_le_bytes();
        dark_block[8..10].copy_from_slice(&dark_gray_565);
        dark_block[10..12].copy_from_slice(&dark_gray_565);
        let ptx_dark = PtxTexture {
            width: 4,
            height: 4,
            depth: 1,
            mip_count: 1,
            flags: 0x10000,
            texture_type: 0,
            format: PtxFormat::Bc3,
            mips: vec![PtxMip {
                width: 4,
                height: 4,
                data: dark_block.to_vec(),
                surface_count: 1,
            }],
        };
        let before = decode_surface_rgba8(PtxFormat::Bc3, 4, 4, &dark_block).unwrap();
        let (opaque, tone) = classify_ptx_surface_cooking(
            "WIN32/GRAPH/DECALS/ASPHALT/TEXTURES/TARMAC_ROAD_PATCH3_DIFF.PTX",
            true,
            true,
        );
        assert!(!opaque);
        assert_eq!(tone, PtxToneMode::None);
        let (pf, _, _, _, mips) =
            cook_non_orm_ptx_mips(&ptx_dark, true, tone, opaque, 0.6).unwrap();
        assert_eq!(pf, PixelFormat::Dxt5);
        assert_eq!(mips[0].data, dark_block.to_vec());
        let after = decode_surface_rgba8(PtxFormat::Bc3, 4, 4, &mips[0].data).unwrap();
        let mean_rgb = |rgba: &[u8]| -> f32 {
            rgba.as_chunks::<4>()
                .0
                .iter()
                .map(|px| (f32::from(px[0]) + f32::from(px[1]) + f32::from(px[2])) / 3.0)
                .sum::<f32>()
                / (rgba.len() / 4) as f32
        };
        let before_mean = mean_rgb(&before);
        let after_mean = mean_rgb(&after);
        assert!(
            (55.0..=70.0).contains(&before_mean),
            "synthetic dark patch must start near 62 sRGB, got {before_mean}"
        );
        assert!(
            (after_mean - before_mean).abs() < 0.01,
            "raw tarmac decal diffuse must stay untoned, {before_mean} -> {after_mean}"
        );
    }

    #[test]
    fn emit_default_matte_orm_texture_uses_velvety_matte_roughness() {
        let dir =
            std::env::temp_dir().join(format!("stage_studio_matte_orm_{}", std::process::id()));
        let _ = stage_core::fs_ops::remove_dir_retry(&dir);
        let (pkg, obj) =
            emit_default_matte_orm_texture("TestStage", &dir, "/Game/Test").expect("emit matte");
        assert_eq!(obj, "T_TestStageDefaultMatteL");
        assert_eq!(pkg, "/Game/Test/Textures/T_TestStageDefaultMatteL");
        let uasset_path = dir.join("Textures").join(format!("{obj}.uasset"));
        let uexp_bytes = fs::read(uasset_path.with_extension("uexp")).expect("read uexp");
        assert!(uasset_path.is_file());
        // Verify BC1 mip0 RGB565 endpoints decode to AO>=250, roughness>=230 (~0.91), metallic==0.
        let rgba = [255u8, DEFAULT_MATTE_ORM_ROUGHNESS_U8, 0, 255].repeat(4 * 4);
        let mips = build_bc1_mip_chain(&rgba, 4, 4).expect("bc1 mips");
        assert_eq!(mips[0].data.len(), 8);
        assert!(
            uexp_bytes.windows(8).any(|w| w == mips[0].data.as_slice()),
            "emitted uexp must contain the G=232 BC1 block"
        );
        let decoded =
            decode_surface_rgba8(PtxFormat::Bc1, 4, 4, &mips[0].data).expect("decode bc1");
        assert!(decoded[0] >= 250 && decoded[1] >= 230 && decoded[2] == 0);
        let _ = stage_core::fs_ops::remove_dir_retry(&dir);
    }

    #[test]
    fn cook_non_orm_ptx_mips_never_emits_bgra8_and_preserves_dxt5_alpha_cutout() {
        use wrcg_formats::ptx::{PtxMip, PtxTexture};

        // 1. Uncompressed BGRA8 road diffuse -> re-encoded to inline BC1 (`PF_DXT1`), sRGB=true!
        let ptx_bgra = PtxTexture {
            width: 8,
            height: 8,
            depth: 1,
            mip_count: 1,
            flags: 0,
            texture_type: 0,
            format: PtxFormat::Bgra8,
            mips: vec![PtxMip {
                width: 8,
                height: 8,
                data: vec![140u8; 8 * 8 * 4],
                surface_count: 1,
            }],
        };
        let (pf, w, h, srgb, mips) =
            cook_non_orm_ptx_mips(&ptx_bgra, true, PtxToneMode::Road, true, 0.6).unwrap();
        assert_eq!(pf, PixelFormat::Dxt1);
        assert_eq!((w, h), (8, 8));
        assert!(srgb);
        assert_eq!(mips.len(), 4); // 8, 4, 2, 1
        assert!(mips.iter().all(|m| m.storage == MipStorage::Inline));

        // 2. BC3 foliage diffuse with alpha cutout and no surface tone -> keeps `PF_DXT5` passthrough!
        let mut dxt5_block = [0u8; 16];
        dxt5_block[0] = 0; // alpha0 = 0 (transparent!)
        dxt5_block[1] = 255; // alpha1 = 255
        let ptx_cutout = PtxTexture {
            width: 4,
            height: 4,
            depth: 1,
            mip_count: 1,
            flags: 0,
            texture_type: 0,
            format: PtxFormat::Bc3,
            mips: vec![PtxMip {
                width: 4,
                height: 4,
                data: dxt5_block.to_vec(),
                surface_count: 1,
            }],
        };
        let (pf2, w2, h2, srgb2, mips2) =
            cook_non_orm_ptx_mips(&ptx_cutout, true, PtxToneMode::None, false, 0.6).unwrap();
        assert_eq!(pf2, PixelFormat::Dxt5);
        assert_eq!((w2, h2), (4, 4));
        assert!(srgb2);
        assert_eq!(mips2.len(), 1);

        // 3. Regression (Bug 2b): opaque road diffuse BC3 with unused/garbage alpha MUST be
        // encoded as opaque Dxt1 (never Dxt5 alpha cutout).
        let (pf3, w3, h3, srgb3, mips3) =
            cook_non_orm_ptx_mips(&ptx_cutout, true, PtxToneMode::Road, true, 0.6).unwrap();
        assert_eq!(pf3, PixelFormat::Dxt1);
        assert_eq!((w3, h3), (4, 4));
        assert!(srgb3);
        assert_eq!(mips3.len(), 3); // 4, 2, 1 inline BC1 mip chain
    }

    #[test]
    fn road_albedo_tone_scales_linear_asphalt_and_unit_factor_is_noop() {
        let mean_srgb = |rgba: &[u8]| -> f32 {
            rgba.as_chunks::<4>()
                .0
                .iter()
                .map(|px| (f32::from(px[0]) + f32::from(px[1]) + f32::from(px[2])) / 3.0)
                .sum::<f32>()
                / (rgba.len() / 4) as f32
        };
        // Raw WRCG Panzerplatte asphalt (~49 sRGB) * 0.6 linear -> ~37 sRGB (legacy `_road_tone`).
        let mut dark = [49u8, 49, 49, 255].repeat(64);
        tone_rgba8_rgb(&mut dark, PtxToneMode::Road, 0.6);
        let dark_mean = mean_srgb(&dark);
        assert!(
            (34.0..=41.0).contains(&dark_mean),
            "raw 49 sRGB asphalt * 0.6 linear must land ~37 sRGB, got {dark_mean}"
        );
        // Warm asphalt preserves warm R > G > B order.
        let mut warm = [96u8, 82, 68, 255].repeat(64);
        tone_rgba8_rgb(&mut warm, PtxToneMode::Road, 0.6);
        assert!(warm[0] > warm[1] && warm[1] > warm[2]);
        // Factor 1.0 leaves raw road diffuse byte-for-byte untouched.
        let mut raw = [49u8, 49, 49, 255].repeat(64);
        let before = raw.clone();
        tone_rgba8_rgb(&mut raw, PtxToneMode::Road, 1.0);
        assert_eq!(raw, before);
    }

    fn write_stub_uasset_pkg(path: &Path, pkg: &str, names: &[&str]) {
        let mut hdr = UAssetHeader {
            folder_name: pkg.to_string(),
            package_flags: ue_asset::package::DEFAULT_COOKED_PACKAGE_FLAGS,
            names: names.iter().map(|s| (*s).to_string()).collect(),
            names_referenced_from_export_data_count: names.len() as i32,
            imports: Vec::new(),
            exports: Vec::new(),
            preload_dependencies: Vec::new(),
            data_resources: Vec::new(),
            trailing_null_bytes: 0,
        };
        hdr.names_referenced_from_export_data_count = hdr.names.len() as i32;
        fs::write(path, hdr.serialize(4)).unwrap();
        fs::write(path.with_extension("uexp"), [0u8; 4]).unwrap();
    }

    fn seed_prune_test_dir(tmp: &Path, env_ue_base: &str) -> (String, String, String, String) {
        let meshes_dir = tmp.join("Meshes");
        let mats_dir = tmp.join("Materials");
        let tex_dir = tmp.join("Textures");
        fs::create_dir_all(&meshes_dir).unwrap();
        fs::create_dir_all(&mats_dir).unwrap();
        fs::create_dir_all(&tex_dir).unwrap();

        let live_mesh = format!("{env_ue_base}/Meshes/SM_Live");
        let live_mat = format!("{env_ue_base}/Materials/MI_Live");
        let decal_mat = format!("{env_ue_base}/Materials/MI_LiveDecal");
        let dead_mat = format!("{env_ue_base}/Materials/MI_Dead");
        let live_tex = format!("{env_ue_base}/Textures/T_Live");
        let decal_tex = format!("{env_ue_base}/Textures/T_LiveDecal");
        let dead_tex = format!("{env_ue_base}/Textures/T_Dead");

        write_stub_uasset_pkg(
            &meshes_dir.join("SM_Live.uasset"),
            &live_mesh,
            &[&live_mesh, &live_mat],
        );
        write_stub_uasset_pkg(
            &mats_dir.join("MI_Live.uasset"),
            &live_mat,
            &[&live_mat, &live_tex],
        );
        write_stub_uasset_pkg(
            &mats_dir.join("MI_LiveDecal.uasset"),
            &decal_mat,
            &[&decal_mat, &decal_tex],
        );
        write_stub_uasset_pkg(
            &mats_dir.join("MI_Dead.uasset"),
            &dead_mat,
            &[&dead_mat, &dead_tex],
        );
        write_stub_uasset_pkg(&tex_dir.join("T_Live.uasset"), &live_tex, &[&live_tex]);
        write_stub_uasset_pkg(
            &tex_dir.join("T_LiveDecal.uasset"),
            &decal_tex,
            &[&decal_tex],
        );
        write_stub_uasset_pkg(&tex_dir.join("T_Dead.uasset"), &dead_tex, &[&dead_tex]);
        (live_mesh, live_mat, decal_mat, dead_mat)
    }

    #[test]
    fn prune_unreferenced_stage_assets_deletes_orphan_mics_and_textures_and_keeps_live_ones() {
        let tmp = std::env::temp_dir().join("acr_builder_prune_assets_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let env_ue_base = "/Game/Environments/PruneTest";
        let (live_mesh_pkg, live_mat_pkg, decal_mat_pkg, dead_mat_pkg) =
            seed_prune_test_dir(&tmp, env_ue_base);
        let mats_dir = tmp.join("Materials");
        let tex_dir = tmp.join("Textures");

        let cooked = StageContentCookOutput {
            textures_cooked: 3,
            pbr_orm_textures: 0,
            materials_cloned: 3,
            terrain_mat_pkg: dead_mat_pkg.clone(),
            terrain_mat_obj: "MI_Dead".into(),
            road_mat_pkg: live_mat_pkg.clone(),
            road_mat_obj: "MI_Live".into(),
            road_tile_resolution: 4096,
            road_tiles: 0,
            baked_tiles: Vec::new(),
            terrain_actors: vec![(
                "LiveActor".into(),
                live_mesh_pkg,
                "SM_Live".into(),
                [0.0; 3],
            )],
            cooked_prm_actors: Vec::new(),
            has_per_section_prm_mats: true,
            prop_actors: Vec::new(),
            physics_actors: Vec::new(),
            physics_support_actor: None,
            decal_actors: vec![ue_asset::umap::DecalActorSpec::new(
                "WrcgDecal_00000",
                decal_mat_pkg,
                "MI_LiveDecal",
            )],
            props_cooked: 0,
            terrain_albedo_tiles_baked: 1,
            baked_collision_meshes: 0,
            baked_collision_triangles: 0,
            simple_colliders: 0,
            hism_groups_built: Vec::new(),
            native_flora_meshes: HashMap::new(),
            birch_white_bark_mat: None,
            foliage_plan: StageFoliagePlan::default(),
            atmosphere: build_stage_atmosphere_plan("TEST", false, &[], [0.0; 3], &[]),
            crowd_plan: plan_stage_crowds_with_fences(
                &[],
                [0.0; 3],
                None,
                CrowdRegion::from_stage_hint("TEST", false),
                &[],
            ),
            baked_svt: None,
            baked_dm_lighting: None,
            surface_sampler: None,
            replay_cameras: Vec::new(),
            resolved_anchors: None,
            rvt_volumes: 0,
        };

        let (pruned_mats, pruned_tex) =
            prune_unreferenced_stage_assets(&tmp, env_ue_base, &cooked).unwrap();
        assert_eq!((pruned_mats, pruned_tex), (1, 1));
        assert!(mats_dir.join("MI_Live.uasset").is_file());
        assert!(mats_dir.join("MI_LiveDecal.uasset").is_file());
        assert!(!mats_dir.join("MI_Dead.uasset").is_file());
        assert!(tex_dir.join("T_Live.uasset").is_file());
        assert!(tex_dir.join("T_LiveDecal.uasset").is_file());
        assert!(!tex_dir.join("T_Dead.uasset").is_file());
        assert!(!tex_dir.join("T_Dead.uexp").is_file());
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn prune_unreferenced_stage_assets_retains_birch_white_bark_mic() {
        let tmp = std::env::temp_dir().join("acr_builder_prune_birch_white_bark_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let env_ue_base = "/Game/Environments/WrcgFiArvaja";
        let mats_dir = tmp.join("Materials").join("Foliage");
        fs::create_dir_all(&mats_dir).unwrap();

        let birch_obj = "MI_WrcgFiArvajaBirchWhiteBark";
        let birch_pkg = format!("{env_ue_base}/Materials/Foliage/{birch_obj}");
        let double_prefix_obj = "MI_WrcgWrcgFiArvajaBirchWhiteBark";
        let double_prefix_pkg = format!("{env_ue_base}/Materials/Foliage/{double_prefix_obj}");
        write_stub_uasset_pkg(
            &mats_dir.join(format!("{birch_obj}.uasset")),
            &birch_pkg,
            &[],
        );
        write_stub_uasset_pkg(
            &mats_dir.join(format!("{double_prefix_obj}.uasset")),
            &double_prefix_pkg,
            &[],
        );

        let cooked = StageContentCookOutput {
            textures_cooked: 0,
            pbr_orm_textures: 0,
            materials_cloned: 2,
            terrain_mat_pkg: String::new(),
            terrain_mat_obj: String::new(),
            road_mat_pkg: String::new(),
            road_mat_obj: String::new(),
            road_tile_resolution: 4096,
            road_tiles: 0,
            baked_tiles: Vec::new(),
            terrain_actors: Vec::new(),
            cooked_prm_actors: Vec::new(),
            has_per_section_prm_mats: false,
            prop_actors: Vec::new(),
            physics_actors: Vec::new(),
            physics_support_actor: None,
            decal_actors: Vec::new(),
            props_cooked: 0,
            terrain_albedo_tiles_baked: 1,
            baked_collision_meshes: 0,
            baked_collision_triangles: 0,
            simple_colliders: 0,
            hism_groups_built: Vec::new(),
            native_flora_meshes: HashMap::new(),
            birch_white_bark_mat: Some((birch_pkg, birch_obj.to_string())),
            foliage_plan: StageFoliagePlan::default(),
            atmosphere: build_stage_atmosphere_plan("TEST", false, &[], [0.0; 3], &[]),
            crowd_plan: plan_stage_crowds_with_fences(
                &[],
                [0.0; 3],
                None,
                CrowdRegion::from_stage_hint("TEST", false),
                &[],
            ),
            baked_svt: None,
            baked_dm_lighting: None,
            surface_sampler: None,
            replay_cameras: Vec::new(),
            resolved_anchors: None,
            rvt_volumes: 0,
        };

        let (pruned_mats, _) = prune_unreferenced_stage_assets(&tmp, env_ue_base, &cooked).unwrap();
        assert_eq!(pruned_mats, 1);
        assert!(mats_dir.join(format!("{birch_obj}.uasset")).is_file());
        assert!(
            !mats_dir
                .join(format!("{double_prefix_obj}.uasset"))
                .is_file()
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn prune_unreferenced_stage_assets_preserves_3tier_mic_parent_chain() {
        let tmp = std::env::temp_dir().join("acr_builder_prune_3tier_mic_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let env_ue_base = "/Game/Environments/Prune3Tier";
        let meshes_dir = tmp.join("Meshes").join("Road");
        let mats_dir = tmp.join("Materials").join("Road");
        let tex_dir = tmp.join("Textures").join("Road");
        fs::create_dir_all(&meshes_dir).unwrap();
        fs::create_dir_all(&mats_dir).unwrap();
        fs::create_dir_all(&tex_dir).unwrap();

        let road_mesh = format!("{env_ue_base}/Meshes/Road/SM_Road0");
        let side_mic = format!("{env_ue_base}/Materials/Road/MI_RoadSide");
        let trim_mic = format!("{env_ue_base}/Materials/Road/MI_RoadTrim");
        let base_mic = format!("{env_ue_base}/Materials/Road/MI_RoadBase");
        let base_tex = format!("{env_ue_base}/Textures/Road/T_RoadBase_C");
        let side_tex = format!("{env_ue_base}/Textures/Road/T_Verge_C");
        let orphan_tex = format!("{env_ue_base}/Textures/Road/T_Orphan");

        write_stub_uasset_pkg(
            &meshes_dir.join("SM_Road0.uasset"),
            &road_mesh,
            &[&road_mesh, &side_mic],
        );
        write_stub_uasset_pkg(
            &mats_dir.join("MI_RoadSide.uasset"),
            &side_mic,
            &[&side_mic, &trim_mic, &side_tex],
        );
        write_stub_uasset_pkg(
            &mats_dir.join("MI_RoadTrim.uasset"),
            &trim_mic,
            &[&trim_mic, &base_mic],
        );
        write_stub_uasset_pkg(
            &mats_dir.join("MI_RoadBase.uasset"),
            &base_mic,
            &[&base_mic, &base_tex],
        );
        write_stub_uasset_pkg(
            &tex_dir.join("T_RoadBase_C.uasset"),
            &base_tex,
            &[&base_tex],
        );
        write_stub_uasset_pkg(&tex_dir.join("T_Verge_C.uasset"), &side_tex, &[&side_tex]);
        write_stub_uasset_pkg(
            &tex_dir.join("T_Orphan.uasset"),
            &orphan_tex,
            &[&orphan_tex],
        );

        let cooked = StageContentCookOutput {
            textures_cooked: 3,
            pbr_orm_textures: 0,
            materials_cloned: 3,
            terrain_mat_pkg: base_mic.clone(),
            terrain_mat_obj: "MI_RoadBase".into(),
            road_mat_pkg: side_mic.clone(),
            road_mat_obj: "MI_RoadSide".into(),
            road_tile_resolution: 4096,
            road_tiles: 0,
            baked_tiles: Vec::new(),
            terrain_actors: Vec::new(),
            cooked_prm_actors: vec![("Road0".into(), road_mesh, "SM_Road0".into(), [0.0; 3])],
            has_per_section_prm_mats: true,
            prop_actors: Vec::new(),
            physics_actors: Vec::new(),
            physics_support_actor: None,
            decal_actors: Vec::new(),
            props_cooked: 0,
            terrain_albedo_tiles_baked: 0,
            baked_collision_meshes: 0,
            baked_collision_triangles: 0,
            simple_colliders: 0,
            hism_groups_built: Vec::new(),
            native_flora_meshes: HashMap::new(),
            birch_white_bark_mat: None,
            foliage_plan: StageFoliagePlan::default(),
            atmosphere: build_stage_atmosphere_plan("TEST", false, &[], [0.0; 3], &[]),
            crowd_plan: plan_stage_crowds_with_fences(
                &[],
                [0.0; 3],
                None,
                CrowdRegion::from_stage_hint("TEST", false),
                &[],
            ),
            baked_svt: None,
            baked_dm_lighting: None,
            surface_sampler: None,
            replay_cameras: Vec::new(),
            resolved_anchors: None,
            rvt_volumes: 0,
        };

        let (pruned_mats, pruned_tex) =
            prune_unreferenced_stage_assets(&tmp, env_ue_base, &cooked).unwrap();
        assert_eq!((pruned_mats, pruned_tex), (0, 1));
        assert!(mats_dir.join("MI_RoadSide.uasset").is_file());
        assert!(mats_dir.join("MI_RoadTrim.uasset").is_file());
        assert!(mats_dir.join("MI_RoadBase.uasset").is_file());
        assert!(tex_dir.join("T_RoadBase_C.uasset").is_file());
        assert!(tex_dir.join("T_Verge_C.uasset").is_file());
        assert!(!tex_dir.join("T_Orphan.uasset").is_file());
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    struct TwoSectionFixture {
        tile: TerrainTile,
        bounds: ([f32; 3], [f32; 3]),
        shoulder: Vec<crate::road_bake::Section1RoadTri>,
        sec1: Vec<crate::road_bake::Section1RoadTri>,
        mat_t: StaticMeshMaterialRef,
        road_slots: Vec<RoadSimpleCookedSlot>,
    }

    fn two_section_fixture() -> TwoSectionFixture {
        let shift_m = [7.5f32, -12.25, 100.0];
        let bounds = ([128.0f32, 256.0, 128.0], shift_m);
        let to_ue = |w: [f32; 3]| {
            [
                (w[0] - shift_m[0]) * 100.0,
                -(w[1] - shift_m[1]) * 100.0,
                (w[2] - shift_m[2]) * 100.0,
            ]
        };
        let tile = TerrainTile {
            tile_x: 1,
            tile_y: 2,
            positions_cm: vec![
                to_ue([138.0, 266.0, 100.03]),
                to_ue([256.0, 256.0, 100.0]),
                to_ue([256.0, 384.0, 100.0]),
                to_ue([128.0, 384.0, 100.0]),
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        let shoulder = vec![crate::road_bake::Section1RoadTri {
            pos: [
                [137.0, 266.0, 100.03],
                [138.0, 266.0, 100.03],
                [138.0, 272.0, 100.03],
            ],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0, 1248.5], [0.13, 1248.5], [0.13, 1249.25]],
            outer_weight: [1.0, 0.0, 0.0],
            edge_u: [0.5; 3],
            material_slot: 0,
        }];
        let sec1 = vec![crate::road_bake::Section1RoadTri {
            pos: [
                [138.0, 266.0, 100.03],
                [144.0, 266.0, 100.03],
                [144.0, 272.0, 100.03],
            ],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.13, 1248.5], [0.87, 1248.5], [0.87, 1249.25]],
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot: 0,
        }];
        let mat_t = StaticMeshMaterialRef {
            package_path: "/Game/Test/MI_Terrain".into(),
            asset_name: "MI_Terrain".into(),
            slot_name: "TerrainMat".into(),
            class_name: MaterialImportClass::MaterialInstanceConstant,
        };
        let road_slots = vec![RoadSimpleCookedSlot {
            material_ref: StaticMeshMaterialRef {
                package_path: "/Game/Test/MI_RoadSimple".into(),
                asset_name: "MI_RoadSimple".into(),
                slot_name: "RoadMat".into(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
            v_scale: 0.5,
            diffuse_uri_key: "DATA:/ROADS/RS_PRIMARY_DIFF.PTX".into(),
            road_blend_layer: None,
            surface_class: crate::road_bake::RoadSurfaceClass::GravelOrDirt,
        }];
        TwoSectionFixture {
            tile,
            bounds,
            shoulder,
            sec1,
            mat_t,
            road_slots,
        }
    }

    #[test]
    fn two_section_terrain_mesh_preserves_full_precision_uvs_slots_and_cw_winding() {
        let fx = two_section_fixture();
        let shift_m = fx.bounds.1;
        let sm = build_two_section_terrain_tile_static_mesh(&TwoSectionTerrainMeshInput {
            tile: &fx.tile,
            origin_cm: [0.0, 0.0, 0.0],
            package_path: "/Game/Test/SM_TwoSec",
            object_name: "SM_TwoSec",
            terrain_mat_ref: &fx.mat_t,
            road_slots: &fx.road_slots,
            tile_uv_bounds: fx.bounds,
            section0_shoulder_tris: &fx.shoulder,
            section1_tris: &fx.sec1,
            section0_vertex_colors: None,
            section0_shoulder_vertex_colors: None,
            extra_section0_shoulders: &[],
        });
        assert_eq!(sm.material_imports.len(), 2);
        let lod = &sm.lods[0];
        assert_eq!(lod.num_tex_coords, 2);
        assert!(lod.use_full_precision_uvs);
        assert_eq!(lod.colors, Vec::<[u8; 4]>::new());
        assert_eq!(lod.sections.len(), 3);
        assert_eq!(
            (
                lod.sections[0].material_index,
                lod.sections[0].first_index,
                lod.sections[0].num_triangles,
                lod.sections[0].flags.cast_shadow(),
            ),
            (0, 0, 2, true)
        );
        assert_eq!(
            (
                lod.sections[1].material_index,
                lod.sections[1].first_index,
                lod.sections[1].num_triangles,
                lod.sections[1].flags.cast_shadow(),
                lod.sections[1].flags.enable_collision(),
            ),
            (0, 6, 1, false, true)
        );
        assert_eq!(
            (
                lod.sections[2].material_index,
                lod.sections[2].first_index,
                lod.sections[2].num_triangles,
                lod.sections[2].flags.cast_shadow(),
            ),
            (1, 9, 1, false)
        );
        // Shoulder vertex at WRCG (138.0, 266.0, 100.03) matches base grid vertex 0 UV0 to < 1e-5
        // and welds to Section 1 vertex 0 at 0.000 cm.
        let grid_uv0 = lod.uvs[0][0];
        let sh_idx = (4..7)
            .find(|&v| {
                (Vec3::from_array(lod.positions[v]) - Vec3::from_array(lod.positions[0])).length()
                    < 1e-4
            })
            .expect("shoulder boundary vertex at (138, 266)");
        let sec1_idx = (7..10)
            .find(|&v| {
                (Vec3::from_array(lod.positions[v]) - Vec3::from_array(lod.positions[0])).length()
                    < 1e-4
            })
            .expect("section 1 boundary vertex at (138, 266)");
        assert!(
            (lod.uvs[sh_idx][0][0] - grid_uv0[0]).abs() < 1e-5
                && (lod.uvs[sh_idx][0][1] - grid_uv0[1]).abs() < 1e-5,
            "shoulder planar UV0 must match base terrain grid: sh={:?} grid={grid_uv0:?}",
            lod.uvs[sh_idx][0]
        );
        assert!(
            (Vec3::from_array(lod.positions[sh_idx]) - Vec3::from_array(lod.positions[sec1_idx]))
                .length()
                < 1e-4,
            "shoulder and section 1 boundary must weld at 0.000 cm"
        );
        assert!(
            (lod.uvs[sec1_idx][0][1] - 1248.5 * 0.5).abs() < 1e-4,
            "f32 road V must scale cleanly by road_simple_v_scale (0.5)"
        );
        assert!(
            (lod.uvs[sec1_idx][1][0] - (138.0 - shift_m[0]) * 100.0 / 400.0).abs() < 1e-4,
            "UV1 must be 4m/repeat"
        );
        for tri_start in [6usize, 9usize] {
            let p0 = Vec3::from_array(lod.positions[lod.indices[tri_start] as usize]);
            let p1 = Vec3::from_array(lod.positions[lod.indices[tri_start + 1] as usize]);
            let p2 = Vec3::from_array(lod.positions[lod.indices[tri_start + 2] as usize]);
            assert!(
                (p1 - p0).cross(p2 - p0).z < 0.0,
                "tri at index {tri_start} must be UE5 CW upward"
            );
        }
    }

    #[test]
    fn shoulder_only_terrain_tile_omits_empty_section1() {
        let fx = two_section_fixture();
        let sh_only = build_two_section_terrain_tile_static_mesh(&TwoSectionTerrainMeshInput {
            tile: &fx.tile,
            origin_cm: [0.0, 0.0, 0.0],
            package_path: "/Game/Test/SM_ShOnly",
            object_name: "SM_ShOnly",
            terrain_mat_ref: &fx.mat_t,
            road_slots: &fx.road_slots,
            tile_uv_bounds: fx.bounds,
            section0_shoulder_tris: &fx.shoulder,
            section1_tris: &[],
            section0_vertex_colors: None,
            section0_shoulder_vertex_colors: None,
            extra_section0_shoulders: &[],
        });
        assert_eq!(sh_only.material_imports.len(), 1);
        assert_eq!(sh_only.lods[0].sections.len(), 2);
        assert_eq!(sh_only.lods[0].sections[0].num_triangles, 2);
        assert!(sh_only.lods[0].sections[0].flags.cast_shadow());
        assert_eq!(
            (
                sh_only.lods[0].sections[1].material_index,
                sh_only.lods[0].sections[1].first_index,
                sh_only.lods[0].sections[1].num_triangles,
                sh_only.lods[0].sections[1].flags.cast_shadow(),
            ),
            (0, 6, 1, false)
        );
    }

    #[test]
    fn two_section_terrain_mesh_groups_distinct_road_material_slots_and_clamps_overflow() {
        let mut fx = two_section_fixture();
        fx.road_slots.push(RoadSimpleCookedSlot {
            material_ref: StaticMeshMaterialRef {
                package_path: "/Game/Test/MI_RoadSimple_01".into(),
                asset_name: "MI_RoadSimple_01".into(),
                slot_name: "RoadMat_01".into(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
            v_scale: 0.25,
            diffuse_uri_key: "DATA:/ROADS/RS_CONCRETE_DIFF.PTX".into(),
            road_blend_layer: None,
            surface_class: crate::road_bake::RoadSurfaceClass::GravelOrDirt,
        });
        let sec1 = vec![
            crate::road_bake::Section1RoadTri {
                pos: [
                    [138.0, 266.0, 100.03],
                    [144.0, 266.0, 100.03],
                    [144.0, 272.0, 100.03],
                ],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 10.0], [1.0, 10.0], [1.0, 12.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.5; 3],
                material_slot: 0,
            },
            crate::road_bake::Section1RoadTri {
                pos: [
                    [138.0, 266.0, 100.03],
                    [144.0, 272.0, 100.03],
                    [138.0, 272.0, 100.03],
                ],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 20.0], [1.0, 24.0], [0.0, 24.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.5; 3],
                material_slot: 1,
            },
            // Out-of-range slot index must fall back cleanly to slot 0.
            crate::road_bake::Section1RoadTri {
                pos: [
                    [144.0, 266.0, 100.03],
                    [148.0, 266.0, 100.03],
                    [148.0, 272.0, 100.03],
                ],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 30.0], [1.0, 30.0], [1.0, 32.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.5; 3],
                material_slot: 9,
            },
        ];
        let sm = build_two_section_terrain_tile_static_mesh(&TwoSectionTerrainMeshInput {
            tile: &fx.tile,
            origin_cm: [0.0, 0.0, 0.0],
            package_path: "/Game/Test/SM_MultiRoad",
            object_name: "SM_MultiRoad",
            terrain_mat_ref: &fx.mat_t,
            road_slots: &fx.road_slots,
            tile_uv_bounds: fx.bounds,
            section0_shoulder_tris: &fx.shoulder,
            section1_tris: &sec1,
            section0_vertex_colors: None,
            section0_shoulder_vertex_colors: None,
            extra_section0_shoulders: &[],
        });
        assert_eq!(sm.material_imports.len(), 3);
        assert_eq!(sm.material_imports[0].asset_name, "MI_Terrain");
        assert_eq!(sm.material_imports[1].asset_name, "MI_RoadSimple");
        assert_eq!(sm.material_imports[2].asset_name, "MI_RoadSimple_01");
        let lod = &sm.lods[0];
        assert_eq!(lod.sections.len(), 4);
        assert_eq!(
            (
                lod.sections[1].material_index,
                lod.sections[1].num_triangles,
                lod.sections[1].flags.cast_shadow(),
            ),
            (0, 1, false)
        );
        assert_eq!(
            (
                lod.sections[2].material_index,
                lod.sections[2].num_triangles
            ),
            (1, 2)
        );
        assert_eq!(
            (
                lod.sections[3].material_index,
                lod.sections[3].num_triangles
            ),
            (2, 1)
        );
        let slot0_v0 = lod.uvs[lod.indices[lod.sections[2].first_index as usize] as usize][0][1];
        let slot1_v0 = lod.uvs[lod.indices[lod.sections[3].first_index as usize] as usize][0][1];
        assert!((slot0_v0 - 5.0).abs() < 1e-4);
        assert!((slot1_v0 - 5.0).abs() < 1e-4);
    }

    #[test]
    fn two_section_terrain_mesh_preserves_section0_vc_tangent_sign_and_zeros_section1_vc() {
        let fx = two_section_fixture();
        let sec0_vc = vec![
            [10u8, 20, 200, 25],
            [30, 40, 180, 35],
            [50, 60, 160, 45],
            [70, 80, 140, 55],
        ];
        let sh_vc = vec![[[0u8, 0, 255, 0], [11, 22, 199, 33], [44, 55, 155, 66]]];
        let sm = build_two_section_terrain_tile_static_mesh(&TwoSectionTerrainMeshInput {
            tile: &fx.tile,
            origin_cm: [0.0, 0.0, 0.0],
            package_path: "/Game/Test/SM_ServiceParkVc",
            object_name: "SM_ServiceParkVc",
            terrain_mat_ref: &fx.mat_t,
            road_slots: &fx.road_slots,
            tile_uv_bounds: fx.bounds,
            section0_shoulder_tris: &fx.shoulder,
            section1_tris: &fx.sec1,
            section0_vertex_colors: Some(&sec0_vc),
            section0_shoulder_vertex_colors: Some(&sh_vc),
            extra_section0_shoulders: &[],
        });
        let lod = &sm.lods[0];
        assert_eq!(lod.colors.len(), lod.positions.len());
        assert_eq!(&lod.colors[0..4], sec0_vc.as_slice());
        assert_eq!(&lod.colors[4..7], sh_vc[0].as_slice());
        assert_eq!(
            &lod.colors[7..10],
            &[[0u8, 0, 0, 0]; 3],
            "Section 1 road vertices must receive explicit zero BGRA, never white"
        );
        // Planar WRCG UV0 handedness on flat +Z normal must keep tangent_sign = -1.0.
        for &packed in &lod.tangents_z[0..4] {
            let (_, sign) = ue_asset::static_mesh::unpack_normal(packed);
            assert!(
                (sign + 1.0).abs() < 0.05,
                "expected tangent_sign = -1.0 on Section 0 vertex, got {sign}"
            );
        }
        // Single-section colored terrain tile must also preserve tangent_sign = -1.0.
        let single_vc = vec![[0u8, 0, 255, 0]; fx.tile.positions_cm.len()];
        let single = build_terrain_tile_static_mesh(
            &fx.tile,
            [0.0, 0.0, 0.0],
            "/Game/Test/SM_SingleVc",
            "SM_SingleVc",
            &fx.mat_t,
            Some(fx.bounds),
            Some(&single_vc),
        );
        for &packed in &single.lods[0].tangents_z {
            let (_, sign) = ue_asset::static_mesh::unpack_normal(packed);
            assert!(
                (sign + 1.0).abs() < 0.05,
                "expected tangent_sign = -1.0 on single-section colored terrain, got {sign}"
            );
        }
    }

    #[test]
    fn append_road_tris_to_lod_emits_uv_aligned_tangents_on_rotated_road_tri() {
        let mut lod_builder = StaticMeshLodBuilder::new(2).with_full_precision_uvs(true);
        // Rotated WRCG triangle: UE positions (0,0), (600,-800), (-800,-600) cm.
        // UVs align +U along p0->p1, so tangent must be (0.6, -0.8, 0), NOT up.cross(n) = (0, -1, 0).
        let tris = [crate::road_bake::Section1RoadTri {
            pos: [[0.0, 0.0, 0.0], [6.0, 8.0, 0.0], [-8.0, 6.0, 0.0]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot: 0,
        }];
        append_road_tris_to_lod(
            &mut lod_builder,
            &tris,
            [0.0, 0.0, 0.0],
            ([0.0, 0.0, 128.0], [0.0, 0.0, 0.0]),
            false,
            1.0,
            TriVertexColors::None,
        );
        let lod = lod_builder.build();
        assert_eq!(lod.tangents_x.len(), 3);
        let expected = Vec3::new(0.6, -0.8, 0.0);
        for &packed in &lod.tangents_x {
            let (t, _) = ue_asset::static_mesh::unpack_normal(packed);
            let dot = Vec3::from_array(t).dot(expected);
            assert!(
                dot > 0.99,
                "expected UV-aligned tangent ~(0.6, -0.8, 0), got {t:?}"
            );
        }
    }

    #[test]
    fn section0_shoulder_tangent_continuity_section1_handedness_and_no_shadow() {
        let fx = two_section_fixture();
        // Build two-section tile with both planar-like (+X, -Y) and reversed-V (+X, +Y) Section 1 tris.
        let mut sec1 = fx.sec1.clone();
        sec1.push(crate::road_bake::Section1RoadTri {
            pos: [
                [144.0, 266.0, 100.03],
                [150.0, 266.0, 100.03],
                [144.0, 272.0, 100.03],
            ],
            nrm: [[0.0, 0.0, 1.0]; 3],
            // +u along +X_UE, +v along +Y_UE (WRCG -Y), opposite planar WRCG UV0 handedness.
            uv0: [[0.0, 1.0], [1.0, 1.0], [0.0, 0.0]],
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot: 0,
        });
        let sm = build_two_section_terrain_tile_static_mesh(&TwoSectionTerrainMeshInput {
            tile: &fx.tile,
            origin_cm: [0.0, 0.0, 0.0],
            package_path: "/Game/Test/SM_TangentParity",
            object_name: "SM_TangentParity",
            terrain_mat_ref: &fx.mat_t,
            road_slots: &fx.road_slots,
            tile_uv_bounds: fx.bounds,
            section0_shoulder_tris: &fx.shoulder,
            section1_tris: &sec1,
            section0_vertex_colors: None,
            section0_shoulder_vertex_colors: None,
            extra_section0_shoulders: &[],
        });
        let lod = &sm.lods[0];
        assert!(lod.sections[0].flags.cast_shadow());
        assert!(!lod.sections[1].flags.cast_shadow());
        assert!(!lod.sections[2].flags.cast_shadow());

        let sh_idx = (4..7)
            .find(|&v| {
                (Vec3::from_array(lod.positions[v]) - Vec3::from_array(lod.positions[0])).length()
                    < 1e-4
            })
            .expect("welded shoulder boundary vertex");
        let (t0, _) = ue_asset::static_mesh::unpack_normal(lod.tangents_x[0]);
        let (_, s0) = ue_asset::static_mesh::unpack_normal(lod.tangents_z[0]);
        let (t_sh, _) = ue_asset::static_mesh::unpack_normal(lod.tangents_x[sh_idx]);
        let (_, s_sh) = ue_asset::static_mesh::unpack_normal(lod.tangents_z[sh_idx]);
        assert!(
            Vec3::from_array(t0).dot(Vec3::from_array(t_sh)) > 0.999,
            "Section 0 base and shoulder tangents must align: t0={t0:?} t_sh={t_sh:?}"
        );
        assert!(
            Vec3::from_array(t0).dot(Vec3::X) > 0.999,
            "flat planar UV0 tangent must be +X_UE, got {t0:?}"
        );
        assert!(
            (s0 + 1.0).abs() < 0.02,
            "Section 0 sign must be -1.0, got {s0}"
        );
        assert!(
            (s_sh + 1.0).abs() < 0.02,
            "shoulder sign must match Section 0 (-1.0), got {s_sh}"
        );

        let rev_v0 = lod.indices[lod.sections[2].first_index as usize + 3] as usize;
        let (_, s_rev) = ue_asset::static_mesh::unpack_normal(lod.tangents_z[rev_v0]);
        assert!(
            (s_rev - 1.0).abs() < 0.02,
            "reversed-V Section 1 triangle must flip handedness sign to +1.0, got {s_rev}"
        );

        let single_planar = build_terrain_tile_static_mesh(
            &fx.tile,
            [0.0, 0.0, 0.0],
            "/Game/Test/SM_SinglePlanar",
            "SM_SinglePlanar",
            &fx.mat_t,
            Some(fx.bounds),
            None,
        );
        let (tp, _) = ue_asset::static_mesh::unpack_normal(single_planar.lods[0].tangents_x[0]);
        let (_, sp) = ue_asset::static_mesh::unpack_normal(single_planar.lods[0].tangents_z[0]);
        assert!(Vec3::from_array(tp).dot(Vec3::X) > 0.999);
        assert!((sp + 1.0).abs() < 0.02);

        let single_legacy = build_terrain_tile_static_mesh(
            &fx.tile,
            [0.0, 0.0, 0.0],
            "/Game/Test/SM_SingleLegacy",
            "SM_SingleLegacy",
            &fx.mat_t,
            None,
            None,
        );
        let (_, sl) = ue_asset::static_mesh::unpack_normal(single_legacy.lods[0].tangents_z[0]);
        assert!((sl - 1.0).abs() < 0.02);
    }

    #[test]
    fn prm_submesh_applies_uv_offset_and_z_bias_m() {
        let transform = PrmSubmeshTransform {
            xf: glam::Mat4::IDENTITY,
            shift_m: [0.0, 0.0, 0.0],
            origin_cm: [0.0, 0.0, 0.0],
            uv_scale: [0.25, 1.0],
            uv_offset: [0.75, 0.0],
            z_bias_m: 0.006,
            world_planar_uv_tile_m: None,
            junction_conformer: None,
        };
        let pos_ue = prm_vertex_world_ue_pos(&transform, [1.0, 2.0, 10.0]);
        assert!(
            (pos_ue[2] - 1000.6).abs() < 1e-4,
            "expected +6 mm lift, got {pos_ue:?}"
        );
        let (uv0, uv1, uv2) = prm_vertex_uv_channels(&transform, [0.4, 3.0]);
        assert!((uv0[0] - 0.85).abs() < 1e-5 && (uv0[1] - 3.0).abs() < 1e-5);
        assert!((uv1[1] - 3.0).abs() < 1e-5 && (uv2[1] - 3.0).abs() < 1e-5);
    }

    fn make_test_water_plane(
        name: &str,
        pos: Vec3,
        size_m: [f32; 2],
        yaw_deg: f32,
    ) -> wrcg_formats::plm::PlmWaterPlane {
        let rot = glam::Mat4::from_rotation_z(yaw_deg.to_radians());
        wrcg_formats::plm::PlmWaterPlane {
            name: name.to_string(),
            kind: wrcg_formats::plm::PlmWaterPlaneKind::Lake,
            position: pos,
            rot_deg: Vec3::new(0.0, yaw_deg, 0.0),
            world_transform: glam::Mat4::from_translation(pos) * rot,
            half_extents: [size_m[0] * 0.5, size_m[1] * 0.5],
            size_m,
            base_color_rgba: None,
        }
    }

    fn test_ue_mat_at(wx: f64, wy: f64, wz: f64) -> [f64; 16] {
        let mut m = [0.0; 16];
        m[0] = 1.0;
        m[5] = 1.0;
        m[10] = 1.0;
        m[12] = wx * 100.0;
        m[13] = -wy * 100.0;
        m[14] = wz * 100.0;
        m[15] = 1.0;
        m
    }

    fn assert_waterline_culling(lake: &wrcg_formats::plm::PlmWaterPlane) {
        let mut grouped = BTreeMap::new();
        grouped.insert(
            ("spruce".to_string(), 0),
            vec![
                test_ue_mat_at(100.0, 50.0, 9.95),  // sz - 0.05 m -> culled
                test_ue_mat_at(100.0, 50.0, 10.0),  // sz (waterline) -> culled
                test_ue_mat_at(100.0, 50.0, 10.10), // sz + 0.10 m -> culled
                test_ue_mat_at(100.0, 50.0, 10.30), // sz + 0.30 m (dry bank) -> kept
                test_ue_mat_at(140.0, 50.0, 8.0),   // outside XY -> kept
            ],
        );
        grouped.insert(
            ("gc_rock".to_string(), 0),
            vec![test_ue_mat_at(100.0, 50.0, 9.0)],
        );
        let mk_fi = |z_m: f64| FoliageInstance {
            species: "gc_clump".to_string(),
            mesh_index: 0,
            position_cm: [100.0 * 100.0, -50.0 * 100.0, z_m * 100.0],
            yaw_deg: 0.0,
            scale: 1.0,
        };
        let mut fi = vec![mk_fi(9.95), mk_fi(10.0), mk_fi(10.10), mk_fi(10.30)];
        let (gd, fd) = cull_submerged_vegetation(
            std::slice::from_ref(lake),
            &[],
            [0.0, 0.0, 0.0],
            &mut grouped,
            &mut fi,
        );
        assert_eq!((gd, fd), (3, 3));
        assert_eq!(grouped[&("spruce".to_string(), 0)].len(), 2);
        assert_eq!(grouped[&("gc_rock".to_string(), 0)].len(), 1);
        assert_eq!(fi.len(), 1);
        assert!((fi[0].position_cm[2] - 1_030.0).abs() < 1e-3);
    }

    #[test]
    fn water_plane_mesh_emission_clamps_road_overlap_and_culls_submerged_vegetation() {
        let tiny = make_test_water_plane("TINY", Vec3::new(0.0, 0.0, 5.0), [0.5, 10.0], 0.0);
        assert!(OrientedWaterPlane::from_plm(&tiny).is_none());

        let lake =
            make_test_water_plane("LAKE_A", Vec3::new(100.0, 50.0, 10.0), [40.0, 20.0], 30.0);
        let oriented = OrientedWaterPlane::from_plm(&lake).expect("valid lake");
        let mat_ref = StaticMeshMaterialRef {
            package_path: STOCK_WATER_MATERIAL_PKG.to_string(),
            asset_name: STOCK_WATER_MATERIAL_OBJ.to_string(),
            slot_name: "WaterMat".to_string(),
            class_name: MaterialImportClass::Material,
        };
        let sm = build_water_plane_static_mesh(
            &lake,
            &oriented,
            "/Game/Test/SM_Water",
            "SM_Water",
            &mat_ref,
        );
        assert_eq!(sm.material_imports.len(), 1);
        assert_eq!(
            sm.material_imports[0].package_path,
            "/Game/Environments/RallyShared/Materials/M_Water"
        );
        assert_eq!(sm.material_imports[0].asset_name, "M_Water");
        assert_eq!(sm.body_setup.collision_profile, "NoCollision");
        let lod = &sm.lods[0];
        assert_eq!(lod.positions.len(), (WATER_GRID_SUBDIVISIONS + 1).pow(2));
        assert_eq!(lod.indices.len() / 3, WATER_GRID_SUBDIVISIONS.pow(2) * 2);
        // Planar water UVs use a >= 80 m macro period so frozen lake ice shows zero stripes.
        let uv_span_x = lod
            .uvs
            .iter()
            .map(|ch| ch[0][0])
            .fold(f32::NEG_INFINITY, f32::max)
            - lod
                .uvs
                .iter()
                .map(|ch| ch[0][0])
                .fold(f32::INFINITY, f32::min);
        assert!(
            (uv_span_x - 40.0 / WATER_UV_TILE_M).abs() < 1e-4 && WATER_UV_TILE_M >= 80.0,
            "unexpected water UV span {uv_span_x} for tile period {WATER_UV_TILE_M} m"
        );
        for tri in lod.indices.as_chunks::<3>().0 {
            let p0 = Vec3::from_array(lod.positions[tri[0] as usize]);
            let p1 = Vec3::from_array(lod.positions[tri[1] as usize]);
            let p2 = Vec3::from_array(lod.positions[tri[2] as usize]);
            assert!(
                (p1 - p0).cross(p2 - p0).z < 0.0,
                "water tri must be CW upward"
            );
        }

        // Route point overlapping within 1 m pushes water surface below road Z, while a tunnel
        // buried > 3 m below terrain must NOT collapse the lake.
        let terrain_pos = vec![
            [0.0, 0.0, 15.0],
            [200.0, 0.0, 15.0],
            [200.0, 200.0, 15.0],
            [0.0, 200.0, 15.0],
        ];
        let sampler = TerrainSurfaceSampler::build(&terrain_pos, &[[0, 1, 2], [0, 2, 3]], &[0, 0]);
        let tunnel_route = vec![RoutePoint {
            s_m: 0.0,
            pos: glam::DVec3::new(100.0, 50.0, 6.0),
        }];
        assert!(
            (adjust_water_plane_z_for_route(&lake, &oriented, &tunnel_route, Some(&sampler))
                - 10.0)
                .abs()
                < 1e-4,
            "buried tunnel under lake must not drag lake downward"
        );
        let wet_route = vec![RoutePoint {
            s_m: 0.0,
            pos: glam::DVec3::new(100.0, 50.0, 9.9),
        }];
        assert!(
            adjust_water_plane_z_for_route(&lake, &oriented, &wet_route, None)
                <= 9.9 - WATER_ROAD_CLEARANCE_M + 1e-4,
            "overlapping route must clamp water surface below road Z"
        );

        assert_waterline_culling(&lake);
    }

    #[test]
    fn tilted_ocean_river_plane_preserves_3d_slope_and_ignores_higher_bridge() {
        let rot = glam::Mat4::from_rotation_z(-31.97_f32.to_radians())
            * glam::Mat4::from_rotation_y(-1.75_f32.to_radians());
        let ocean5 = wrcg_formats::plm::PlmWaterPlane {
            name: "Ocean_5".to_string(),
            kind: wrcg_formats::plm::PlmWaterPlaneKind::Ocean,
            position: Vec3::new(0.0, 0.0, 434.33),
            rot_deg: Vec3::new(0.0, -31.97, -1.75),
            world_transform: glam::Mat4::from_translation(Vec3::new(0.0, 0.0, 434.33)) * rot,
            half_extents: [750.0, 250.0],
            size_m: [1500.0, 500.0],
            base_color_rgba: None,
        };
        let oriented = OrientedWaterPlane::from_plm(&ocean5).expect("valid tilted Ocean_5");
        // Lower end of the tilted 1500 m plane sits ~22.9 m below center (411.47 m), so a bridge
        // at 417.47 m is 6 m ABOVE the river and must trigger ZERO downward drag.
        let low_end = oriented.center_wrcg - oriented.axis_x * 749.0;
        let low_surface_z = oriented
            .surface_z_at(low_end.x, low_end.y)
            .expect("surface Z at low end");
        let bridge_route = vec![RoutePoint {
            s_m: 0.0,
            pos: glam::DVec3::new(low_end.x, low_end.y, low_surface_z + 6.0),
        }];
        let effective_z = adjust_water_plane_z_for_route(&ocean5, &oriented, &bridge_route, None);
        assert!(
            (effective_z - ocean5.position.z).abs() < 1e-4,
            "tilted river passing 6 m below bridge must suffer zero downward drag, got {effective_z}"
        );

        let mat_ref = StaticMeshMaterialRef {
            package_path: STOCK_WATER_MATERIAL_PKG.to_string(),
            asset_name: STOCK_WATER_MATERIAL_OBJ.to_string(),
            slot_name: "WaterMat".to_string(),
            class_name: MaterialImportClass::Material,
        };
        let sm = build_water_plane_static_mesh(
            &ocean5,
            &oriented,
            "/Game/Test/SM_Ocean5",
            "SM_Ocean5",
            &mat_ref,
        );
        let lod = &sm.lods[0];
        let z_min_m = lod
            .positions
            .iter()
            .map(|p| p[2] / 100.0)
            .fold(f32::INFINITY, f32::min);
        let z_max_m = lod
            .positions
            .iter()
            .map(|p| p[2] / 100.0)
            .fold(f32::NEG_INFINITY, f32::max);
        let expected_tilt_m = 1500.0 * 1.75_f32.to_radians().sin();
        assert!(
            ((z_max_m - z_min_m) - expected_tilt_m).abs() < 0.2,
            "expected ~{expected_tilt_m:.2} m 3D valley tilt, got {:.2} m",
            z_max_m - z_min_m
        );
        let ue_normal = Vec3::new(
            oriented.axis_z.x as f32,
            -oriented.axis_z.y as f32,
            oriented.axis_z.z as f32,
        )
        .normalize();
        for tri in lod.indices.as_chunks::<3>().0 {
            let p0 = Vec3::from_array(lod.positions[tri[0] as usize]);
            let p1 = Vec3::from_array(lod.positions[tri[1] as usize]);
            let p2 = Vec3::from_array(lod.positions[tri[2] as usize]);
            assert!(
                (p1 - p0).cross(p2 - p0).dot(ue_normal) < 0.0,
                "tilted water tri must have LH CW upward winding"
            );
        }

        // Upper end sits ~22.9 m above center (457.2 m); a tree at 450.0 m is submerged even
        // though it would have been +15.7 m above the old flattened horizontal midpoint.
        let high_end = oriented.center_wrcg + oriented.axis_x * 749.0;
        let mut grouped = BTreeMap::new();
        grouped.insert(
            ("spruce".to_string(), 0),
            vec![
                test_ue_mat_at(high_end.x, high_end.y, 450.0), // submerged below tilted upper end
                test_ue_mat_at(low_end.x, low_end.y, 420.0),   // above tilted lower end -> kept
            ],
        );
        let mut fi = Vec::new();
        let (gd, fd) =
            cull_submerged_vegetation(&[ocean5], &[], [0.0, 0.0, 0.0], &mut grouped, &mut fi);
        assert_eq!((gd, fd), (1, 0));
        assert_eq!(grouped[&("spruce".to_string(), 0)].len(), 1);
    }

    #[test]
    fn river_skinmesh_tris_cull_submerged_and_shoreline_vegetation_only() {
        // Sloped RIVER_SKINMESH bay triangle: at (4.0, 4.0) exact surface Z is -7.40 m.
        let tri: WorldTri = ([0.0, 0.0, -7.0], [20.0, 0.0, -9.0], [0.0, 20.0, -7.0]);
        let sz = -7.40;
        let mut grouped = BTreeMap::new();
        grouped.insert(
            ("low_scrub".to_string(), 9),
            vec![
                test_ue_mat_at(4.0, 4.0, sz - 0.15), // submerged -> culled
                test_ue_mat_at(4.0, 4.0, sz),        // waterline -> culled
                test_ue_mat_at(4.0, 4.0, sz + 0.10), // within 0.15 m margin -> culled
                test_ue_mat_at(4.0, 4.0, sz + 0.30), // dry bank -> kept
                test_ue_mat_at(15.0, 15.0, -10.0),   // outside triangle XY -> kept
            ],
        );
        grouped.insert(
            ("gc_rock".to_string(), 0),
            vec![test_ue_mat_at(4.0, 4.0, sz - 0.50)],
        );
        let mk_fi = |wx: f64, wy: f64, wz: f64| FoliageInstance {
            species: "gc_straw".to_string(),
            mesh_index: 0,
            position_cm: [wx * 100.0, -wy * 100.0, wz * 100.0],
            yaw_deg: 0.0,
            scale: 1.0,
        };
        let mut fi = vec![
            mk_fi(4.0, 4.0, sz - 0.15),
            mk_fi(4.0, 4.0, sz),
            mk_fi(4.0, 4.0, sz + 0.10),
            mk_fi(4.0, 4.0, sz + 0.30),
            mk_fi(15.0, 15.0, -10.0),
        ];
        let (gd, fd) =
            cull_submerged_vegetation(&[], &[tri], [0.0, 0.0, 0.0], &mut grouped, &mut fi);
        assert_eq!((gd, fd), (3, 3));
        assert_eq!(grouped[&("low_scrub".to_string(), 9)].len(), 2);
        assert_eq!(grouped[&("gc_rock".to_string(), 0)].len(), 1);
        assert_eq!(fi.len(), 2);
        assert!((fi[0].position_cm[2] / 100.0 - (sz + 0.30)).abs() < 1e-4);
        assert!((fi[1].position_cm[0] / 100.0 - 15.0).abs() < 1e-4);
    }

    #[test]
    fn side_widths_include_panzerplatte_inside_gravel_apron_and_stop_at_barriers() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let installs = match InstallsConfig::load(&root) {
            Ok(cfg) if cfg.validate().is_ok() => cfg,
            _ => return,
        };
        let wrcg_fs = WrcgFs::new(installs.wrcg, root.join("work").join("wrcg_fs"));
        let Ok(ir) =
            extract_stage_from_wrcg(&wrcg_fs, "SSS_DE_PANZERPLATTE", Some("SS1_TrackSpline"))
        else {
            return;
        };
        let et = extract_terrain_from_wrcg(&wrcg_fs, "SSS_DE_PANZERPLATTE").ok();
        let widths = measure_route_prm_side_widths_cm(
            &ir.route_centerline,
            &ir.prm_assets,
            et.as_ref(),
            &ir.terrain_layers,
            &ir.prop_instances,
            "SSS_DE_PANZERPLATTE",
        );
        assert_eq!(widths.len(), ir.route_centerline.len());
        let mut max_c01_left = 0.0f64;
        let mut min_c01_left = f64::INFINITY;
        for (rp, &[l_cm, r_cm]) in ir.route_centerline.iter().zip(widths.iter()) {
            assert!((SIDE_WIDTH_MIN_CM..=SIDE_WIDTH_MAX_CM).contains(&l_cm));
            assert!((SIDE_WIDTH_MIN_CM..=SIDE_WIDTH_MAX_CM).contains(&r_cm));
            if (76.0..=95.0).contains(&rp.s_m) {
                max_c01_left = max_c01_left.max(l_cm);
                min_c01_left = min_c01_left.min(l_cm);
            }
        }
        eprintln!(
            "[test] Panzerplatte s=76..95m left_width_cm range: {min_c01_left:.1}..{max_c01_left:.1}"
        );
        assert!(
            max_c01_left >= 480.0,
            "C01 L (s=76..95 m) left_width_cm must cover inside gravel apron (>= 480 cm), got max {max_c01_left:.1}"
        );
    }

    #[test]
    fn prune_unreferenced_stage_assets_preserves_physics_actors_and_support_mesh() {
        let tmp = std::env::temp_dir().join("acr_builder_prune_physics_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let env_ue_base = "/Game/Environments/PrunePhys";
        let props_dir = tmp.join("Props");
        let phys_sup_dir = tmp.join("PhysicsSupport");
        let mats_dir = tmp.join("Props").join("Materials");
        let tex_dir = tmp.join("Textures");
        fs::create_dir_all(&mats_dir).unwrap();
        fs::create_dir_all(&phys_sup_dir).unwrap();
        fs::create_dir_all(&tex_dir).unwrap();

        let brk_mesh = format!("{env_ue_base}/Props/SM_Stick");
        let sup_mesh = format!("{env_ue_base}/PhysicsSupport/SM_Support");
        let brk_mat = format!("{env_ue_base}/Props/Materials/MI_Stick");
        let brk_tex = format!("{env_ue_base}/Textures/T_Stick");
        write_stub_uasset_pkg(
            &props_dir.join("SM_Stick.uasset"),
            &brk_mesh,
            &[&brk_mesh, &brk_mat],
        );
        write_stub_uasset_pkg(
            &phys_sup_dir.join("SM_Support.uasset"),
            &sup_mesh,
            &[&sup_mesh],
        );
        write_stub_uasset_pkg(
            &mats_dir.join("MI_Stick.uasset"),
            &brk_mat,
            &[&brk_mat, &brk_tex],
        );
        write_stub_uasset_pkg(&tex_dir.join("T_Stick.uasset"), &brk_tex, &[&brk_tex]);

        let cooked = StageContentCookOutput {
            textures_cooked: 1,
            pbr_orm_textures: 0,
            materials_cloned: 1,
            terrain_mat_pkg: String::new(),
            terrain_mat_obj: String::new(),
            road_mat_pkg: String::new(),
            road_mat_obj: String::new(),
            road_tile_resolution: 4096,
            road_tiles: 0,
            baked_tiles: Vec::new(),
            terrain_actors: Vec::new(),
            cooked_prm_actors: Vec::new(),
            has_per_section_prm_mats: false,
            prop_actors: Vec::new(),
            physics_actors: vec![ue_asset::umap::PhysicsActorSpec::new(
                "WrcgBreakable_00000_Stick",
                brk_mesh,
                "SM_Stick",
            )],
            physics_support_actor: Some((
                "WrcgPhysicsSupport_Test".into(),
                sup_mesh,
                "SM_Support".into(),
            )),
            decal_actors: Vec::new(),
            props_cooked: 1,
            terrain_albedo_tiles_baked: 0,
            baked_collision_meshes: 0,
            baked_collision_triangles: 0,
            simple_colliders: 0,
            hism_groups_built: Vec::new(),
            native_flora_meshes: HashMap::new(),
            birch_white_bark_mat: None,
            foliage_plan: StageFoliagePlan::default(),
            atmosphere: build_stage_atmosphere_plan("TEST", false, &[], [0.0; 3], &[]),
            crowd_plan: plan_stage_crowds_with_fences(
                &[],
                [0.0; 3],
                None,
                CrowdRegion::from_stage_hint("TEST", false),
                &[],
            ),
            baked_svt: None,
            baked_dm_lighting: None,
            surface_sampler: None,
            replay_cameras: Vec::new(),
            resolved_anchors: None,
            rvt_volumes: 0,
        };
        let (pruned_mats, pruned_tex) =
            prune_unreferenced_stage_assets(&tmp, env_ue_base, &cooked).unwrap();
        assert_eq!((pruned_mats, pruned_tex), (0, 0));
        assert!(mats_dir.join("MI_Stick.uasset").is_file());
        assert!(tex_dir.join("T_Stick.uasset").is_file());
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn seed_native_flora_prune_fixture(
        tmp: &Path,
        env_ue_base: &str,
    ) -> HashMap<String, CookedNativeFloraMesh> {
        let foliage_dir = tmp.join("Foliage");
        let flora_mats_dir = tmp.join("Materials").join("Foliage");
        let tex_dir = tmp.join("Textures");
        fs::create_dir_all(&foliage_dir).unwrap();
        fs::create_dir_all(&flora_mats_dir).unwrap();
        fs::create_dir_all(&tex_dir).unwrap();
        let flora_mesh = format!("{env_ue_base}/Foliage/SM_TestFlora_BAOBAB");
        let bark_mat = format!("{env_ue_base}/Materials/Foliage/MI_BaobabBark");
        let leaf_mat = format!("{env_ue_base}/Materials/Foliage/MI_BaobabLeaf");
        let orphan_mat = format!("{env_ue_base}/Materials/Foliage/MI_Orphan");
        let bark_tex = format!("{env_ue_base}/Textures/T_BaobabBark");
        let leaf_tex = format!("{env_ue_base}/Textures/T_BaobabLeaf");
        let orphan_tex = format!("{env_ue_base}/Textures/T_OrphanFlora");
        write_stub_uasset_pkg(
            &foliage_dir.join("SM_TestFlora_BAOBAB.uasset"),
            &flora_mesh,
            &[&flora_mesh, &bark_mat, &leaf_mat],
        );
        write_stub_uasset_pkg(
            &flora_mats_dir.join("MI_BaobabBark.uasset"),
            &bark_mat,
            &[&bark_mat, &bark_tex],
        );
        write_stub_uasset_pkg(
            &flora_mats_dir.join("MI_BaobabLeaf.uasset"),
            &leaf_mat,
            &[&leaf_mat, &leaf_tex],
        );
        write_stub_uasset_pkg(
            &flora_mats_dir.join("MI_Orphan.uasset"),
            &orphan_mat,
            &[&orphan_mat, &orphan_tex],
        );
        write_stub_uasset_pkg(
            &tex_dir.join("T_BaobabBark.uasset"),
            &bark_tex,
            &[&bark_tex],
        );
        write_stub_uasset_pkg(
            &tex_dir.join("T_BaobabLeaf.uasset"),
            &leaf_tex,
            &[&leaf_tex],
        );
        write_stub_uasset_pkg(
            &tex_dir.join("T_OrphanFlora.uasset"),
            &orphan_tex,
            &[&orphan_tex],
        );
        HashMap::from([(
            "native_flora:BAOBAB".into(),
            CookedNativeFloraMesh {
                species_key: "native_flora:BAOBAB".into(),
                package_path: flora_mesh,
                asset_name: "SM_TestFlora_BAOBAB".into(),
                bounds: MeshBounds::new([0.0, 0.0, 400.0], [300.0, 300.0, 400.0], 583.0),
                override_materials: vec![
                    (bark_mat, "MI_BaobabBark".into()),
                    (leaf_mat, "MI_BaobabLeaf".into()),
                ],
                is_large_tree: true,
            },
        )])
    }

    #[test]
    fn prune_unreferenced_stage_assets_preserves_native_flora_meshes_mics_and_textures() {
        let tmp = std::env::temp_dir().join("acr_builder_prune_native_flora_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let env_ue_base = "/Game/Environments/PruneFloraTest";
        let native_flora_meshes = seed_native_flora_prune_fixture(&tmp, env_ue_base);
        let foliage_dir = tmp.join("Foliage");
        let flora_mats_dir = tmp.join("Materials").join("Foliage");
        let tex_dir = tmp.join("Textures");
        let cooked = StageContentCookOutput {
            textures_cooked: 3,
            pbr_orm_textures: 0,
            materials_cloned: 3,
            terrain_mat_pkg: String::new(),
            terrain_mat_obj: String::new(),
            road_mat_pkg: String::new(),
            road_mat_obj: String::new(),
            road_tile_resolution: 4096,
            road_tiles: 0,
            baked_tiles: Vec::new(),
            terrain_actors: Vec::new(),
            cooked_prm_actors: Vec::new(),
            has_per_section_prm_mats: false,
            prop_actors: Vec::new(),
            physics_actors: Vec::new(),
            physics_support_actor: None,
            decal_actors: Vec::new(),
            props_cooked: 0,
            terrain_albedo_tiles_baked: 0,
            baked_collision_meshes: 0,
            baked_collision_triangles: 0,
            simple_colliders: 0,
            hism_groups_built: Vec::new(),
            native_flora_meshes,
            birch_white_bark_mat: None,
            foliage_plan: StageFoliagePlan::default(),
            atmosphere: build_stage_atmosphere_plan("TEST", false, &[], [0.0; 3], &[]),
            crowd_plan: plan_stage_crowds_with_fences(
                &[],
                [0.0; 3],
                None,
                CrowdRegion::from_stage_hint("TEST", false),
                &[],
            ),
            baked_svt: None,
            baked_dm_lighting: None,
            surface_sampler: None,
            replay_cameras: Vec::new(),
            resolved_anchors: None,
            rvt_volumes: 0,
        };
        let (pruned_mats, pruned_tex) =
            prune_unreferenced_stage_assets(&tmp, env_ue_base, &cooked).unwrap();
        assert_eq!((pruned_mats, pruned_tex), (1, 1));
        assert!(foliage_dir.join("SM_TestFlora_BAOBAB.uasset").is_file());
        assert!(flora_mats_dir.join("MI_BaobabBark.uasset").is_file());
        assert!(flora_mats_dir.join("MI_BaobabLeaf.uasset").is_file());
        assert!(!flora_mats_dir.join("MI_Orphan.uasset").is_file());
        assert!(tex_dir.join("T_BaobabBark.uasset").is_file());
        assert!(tex_dir.join("T_BaobabLeaf.uasset").is_file());
        assert!(!tex_dir.join("T_OrphanFlora.uasset").is_file());
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn stage_foliage_region_prefers_wrcg_level_over_weather_row_key() {
        let cases = [
            ("MX_MEXICO", Some("Greece"), FoliageRegion::AridDesert),
            ("KE_KENYA", Some("Greece"), FoliageRegion::Savanna),
            ("AR_ARGENTINA", Some("Greece"), FoliageRegion::AridDesert),
            (
                "CL_CHILE",
                Some("Wales"),
                FoliageRegion::TemperateRainforest,
            ),
            ("MC_MONTECARLO", Some("MonteCarlo"), FoliageRegion::Alpine),
            ("JP_JAPAN", Some("Alsace"), FoliageRegion::EastAsia),
            (
                "NZ_NEWZEALAND",
                Some("Wales"),
                FoliageRegion::TemperateRainforest,
            ),
            ("SE2_SWEDEN", Some("Livigno"), FoliageRegion::NordicSnow),
            (
                "SSS_DE_PANZERPLATTE",
                Some("Alsace"),
                FoliageRegion::CentralEurope,
            ),
            ("BE_YPRES", Some("Wales"), FoliageRegion::Wales),
        ];
        for (level, weather_row, expected) in cases {
            let cfg: StageBuildConfig = serde_json::from_value(serde_json::json!({
                "slug": "test",
                "name": "WrcgTest",
                "wrcg_level": level,
                "weather_row": weather_row,
            }))
            .unwrap();
            assert_eq!(
                stage_foliage_region(&cfg),
                expected,
                "{level} with weather_row={weather_row:?}"
            );
        }
    }

    #[test]
    fn spline_hint_resolution_uses_startends_fallback_and_dedups() {
        let mk_cfg = |stage_id: Option<&str>, startends: Option<&str>| -> StageBuildConfig {
            serde_json::from_value(serde_json::json!({
                "slug": "es_ss1",
                "name": "WrcgEsSS1",
                "wrcg_level": "ES2_SPAIN",
                "stage_id": stage_id,
                "startends_stage": startends,
            }))
            .unwrap()
        };
        let legacy_es = mk_cfg(Some("ES2_SPAIN/SS1"), Some("SS3"));
        assert_eq!(resolve_route_spline_hints(&legacy_es), vec!["SS1", "SS3"]);
        let fixed_es = mk_cfg(Some("ES2_SPAIN/SS3"), Some("SS3"));
        assert_eq!(resolve_route_spline_hints(&fixed_es), vec!["SS3"]);
        let only_startends = mk_cfg(None, Some("SS3R"));
        assert_eq!(resolve_route_spline_hints(&only_startends), vec!["SS3R"]);
        let unhinted = mk_cfg(None, None);
        assert_eq!(resolve_route_spline_hints(&unhinted), [] as [&str; 0]);
    }

    #[test]
    fn menu_template_matches_donor_spine_datalayers_across_all_surfaces() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let usmap_path = root.join("bin/acr_stage.usmap");
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let installs = match InstallsConfig::load(&root) {
            Ok(cfg) if cfg.validate().is_ok() => cfg,
            _ => return,
        };
        let Ok((_menu_dir, mut tables, mut loading_dt, country_rows)) =
            ensure_stock_menu_baseline(&root, &installs, &usmap)
        else {
            return;
        };
        let donor_layers = tables
            .iter()
            .find(|(k, _)| table_stem(k) == "DT_TracksVariants")
            .and_then(|(_, dt)| dt.row("WelesS4HafrenSouthFullForward"))
            .and_then(|r| r.fields.get("DataLayers"))
            .cloned()
            .expect("donor HafrenSouth DataLayers");
        let wrcg_fs = WrcgFs::new(installs.wrcg.clone(), root.join("work").join("wrcg_fs"));
        let Ok(base_cfg) = resolve_stage_config_or_direct(&root, &wrcg_fs, "SSS_DE_PANZERPLATTE")
        else {
            return;
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let mut timings = StageTimings::default();
        for (surface, expected_loc) in [
            ("tarmac", "WrcgGermany"),
            ("gravel", "WrcgGermany"),
            ("snow", "WrcgGermany"),
        ] {
            let mut cfg = base_cfg.clone();
            cfg.name = format!("WrcgTest{surface}");
            cfg.stage_name = Some("Test".into());
            cfg.acr_surface = Some(surface.into());
            let opts = ExportOptions {
                slug: "test".into(),
                workers: 1,
                install: false,
                keep_wrcg: false,
                road_tile_resolution: None,
            };
            let input = VerifyAndPackInput {
                pool: &pool,
                root: &root,
                legacy_root: &root,
                out_dir: &root,
                opts: &opts,
                installs: &installs,
                usmap: &usmap,
                stage_cfg: &cfg,
                stage_entry: None,
                ui_textures: None,
                route: &[],
                timings: &mut timings,
            };
            let (entry, extras) = build_stage_menu_entry_and_extras(
                &input,
                &tables,
                loading_dt.is_some(),
                &country_rows,
            );
            assert_eq!(entry.template_track_row, "WalesS4HafrenSouth");
            assert_eq!(entry.template_variant_row, "WelesS4HafrenSouthFullForward");
            assert_eq!(entry.location_row, expected_loc);
            assert_eq!(
                extras
                    .location_spec
                    .as_ref()
                    .map(|l| l.country_row.as_str()),
                Some("Germany")
            );
            assert_eq!(
                extras.ai_times.as_ref().map(|a| a.surface.as_str()),
                Some(surface)
            );
            register_stage_in_binary_menu_with_extras(
                &mut tables,
                loading_dt.as_mut(),
                &entry,
                &extras,
            )
            .unwrap();
            verify_binary_menu_integrity(
                &tables,
                loading_dt.as_ref(),
                &entry.stage_name,
                &entry.variant_name,
                &entry.location_row,
                Some(&donor_layers),
            )
            .unwrap();
        }
    }

    #[test]
    fn trunk_clearance_keeps_roadside_mesquite_and_clears_on_road_tree() {
        let route_ue_cm = vec![[0.0, 0.0, 0.0], [2_000.0, 0.0, 0.0]];
        let mx_filter =
            RouteCrownClearanceFilter::from_route_ue_cm(&route_ue_cm, &[[260.0, 260.0]; 2]);
        let mut native = HashMap::new();
        native.insert(
            "native_flora:MESQUITE_01".to_string(),
            CookedNativeFloraMesh {
                species_key: "native_flora:MESQUITE_01".to_string(),
                package_path: "/Game/Test/SM_Mesquite".to_string(),
                asset_name: "SM_Mesquite".to_string(),
                bounds: MeshBounds::new([0.0, 0.0, 800.0], [891.0, 1051.0, 840.0], 1600.0),
                override_materials: Vec::new(),
                is_large_tree: true,
            },
        );
        let mat_at = |x_cm: f64, y_cm: f64, sc: f64| {
            [
                sc, 0.0, 0.0, 0.0, 0.0, sc, 0.0, 0.0, 0.0, 0.0, sc, 0.0, x_cm, y_cm, 0.0, 1.0,
            ]
        };
        let mut grouped = BTreeMap::new();
        // MESQUITE_01 at 5.5 m survives (trunk req ~3.8 m); on-road tree at 1.5 m is cleared.
        grouped.insert(
            ("native_flora:MESQUITE_01".to_string(), 0),
            vec![mat_at(1000.0, 150.0, 0.93), mat_at(1000.0, 550.0, 0.93)],
        );
        let mut fi = vec![
            FoliageInstance {
                species: "native_flora:MESQUITE_01".to_string(),
                mesh_index: 0,
                position_cm: [1000.0, 150.0, 0.0],
                yaw_deg: 0.0,
                scale: 0.93,
            },
            FoliageInstance {
                species: "native_flora:MESQUITE_01".to_string(),
                mesh_index: 0,
                position_cm: [1000.0, 550.0, 0.0],
                yaw_deg: 0.0,
                scale: 0.93,
            },
        ];
        let (g_drop, f_drop) = filter_foliage_by_crown_clearance(
            &mx_filter,
            FoliageRegion::AridDesert,
            &native,
            &mut grouped,
            &mut fi,
        );
        assert_eq!((g_drop, f_drop), (1, 1));
        assert_eq!(
            grouped[&("native_flora:MESQUITE_01".to_string(), 0)].len(),
            1
        );
        assert_eq!(
            grouped[&("native_flora:MESQUITE_01".to_string(), 0)][0][13],
            550.0
        );
        assert_eq!(fi.len(), 1);
    }

    #[test]
    fn compact_clearance_keeps_cacti_and_japan_egg_bushes() {
        let route_ue_cm = vec![[0.0, 0.0, 0.0], [2_000.0, 0.0, 0.0]];
        let mx_filter =
            RouteCrownClearanceFilter::from_route_ue_cm(&route_ue_cm, &[[260.0, 260.0]; 2]);
        let jp_filter =
            RouteCrownClearanceFilter::from_route_ue_cm(&route_ue_cm, &[[320.0, 320.0]; 2]);
        let mut native = HashMap::new();
        native.insert(
            "native_flora:CACTUSPRICKY".to_string(),
            CookedNativeFloraMesh {
                species_key: "native_flora:CACTUSPRICKY".to_string(),
                package_path: "/Game/Test/SM_Cactus".to_string(),
                asset_name: "SM_Cactus".to_string(),
                bounds: MeshBounds::new([0.0, 0.0, 250.0], [163.0, 160.0, 253.0], 400.0),
                override_materials: Vec::new(),
                is_large_tree: true,
            },
        );
        native.insert(
            "native_flora:EGG_BUSH".to_string(),
            CookedNativeFloraMesh {
                species_key: "native_flora:EGG_BUSH".to_string(),
                package_path: "/Game/Test/SM_EggBush".to_string(),
                asset_name: "SM_EggBush".to_string(),
                bounds: MeshBounds::new([0.0, 0.0, 59.0], [48.0, 48.0, 59.0], 100.0),
                override_materials: Vec::new(),
                is_large_tree: false,
            },
        );
        let mat_at = |x_cm: f64, y_cm: f64, sc: f64| {
            [
                sc, 0.0, 0.0, 0.0, 0.0, sc, 0.0, 0.0, 0.0, 0.0, sc, 0.0, x_cm, y_cm, 0.0, 1.0,
            ]
        };
        let mut mx_grouped = BTreeMap::new();
        mx_grouped.insert(
            ("native_flora:CACTUSPRICKY".to_string(), 0),
            vec![mat_at(1000.0, 360.0, 1.0)],
        );
        let mut mx_fi = vec![FoliageInstance {
            species: "native_flora:CACTUSPRICKY".to_string(),
            mesh_index: 0,
            position_cm: [1000.0, 360.0, 0.0],
            yaw_deg: 0.0,
            scale: 1.0,
        }];
        assert_eq!(
            filter_foliage_by_crown_clearance(
                &mx_filter,
                FoliageRegion::AridDesert,
                &native,
                &mut mx_grouped,
                &mut mx_fi,
            ),
            (0, 0)
        );
        assert_eq!(mx_fi.len(), 1);

        let mut jp_grouped = BTreeMap::new();
        jp_grouped.insert(
            ("native_flora:EGG_BUSH".to_string(), 0),
            vec![mat_at(1000.0, 375.0, 0.70)],
        );
        let mut jp_fi = vec![FoliageInstance {
            species: "native_flora:EGG_BUSH".to_string(),
            mesh_index: 0,
            position_cm: [1000.0, 375.0, 0.0],
            yaw_deg: 0.0,
            scale: 0.70,
        }];
        assert_eq!(
            filter_foliage_by_crown_clearance(
                &jp_filter,
                FoliageRegion::EastAsia,
                &native,
                &mut jp_grouped,
                &mut jp_fi,
            ),
            (0, 0)
        );
        assert_eq!(jp_fi.len(), 1);

        // Compact roadside woody shrub on a narrow 2.5 m gravel track (`req = 2.5 + 0.30 + 0.35*0.45
        // = 2.9575 m`) survives below the old 3.0 m floor while overlapping bushes are still culled.
        let gravel_filter =
            RouteCrownClearanceFilter::from_route_ue_cm(&route_ue_cm, &[[250.0, 250.0]; 2]);
        assert!(gravel_filter.clears([1000.0, 297.0, 0.0], 1.0, 0.45, true));
        assert!(!gravel_filter.clears([1000.0, 245.0, 0.0], 1.0, 0.45, true));
        assert!(!gravel_filter.clears([1000.0, 280.0, 0.0], 1.0, 0.45, true));
    }

    #[test]
    fn compact_shrub_uses_physical_prm_road_distance_over_wide_route_fallback() {
        let route_ue_cm = vec![[0.0, 0.0, 0.0], [2_000.0, 0.0, 0.0]];
        // Default wide centerline hw (3.5 m) would reject a shrub at y = 3.5 m (`req = 4.3 m`).
        let field = RoadClearanceField {
            origin_m: [0.0, -10.0],
            cell_m: 1.0,
            width: 20,
            height: 20,
            dist_m: {
                let mut d = vec![f32::INFINITY; 400];
                // Cell (10, 6) corresponds to WRCG (10.5, -3.5) -> UE5 (1000 cm, 350 cm): road_d = 0.65 m.
                d[6 * 20 + 10] = 0.65;
                // Cell (10, 7) corresponds to WRCG (10.5, -2.5) -> UE5 (1000 cm, 250 cm): road_d = 0.20 m.
                d[7 * 20 + 10] = 0.20;
                d
            },
            road_z_m: vec![0.0; 400],
            curb_dist_m: Vec::new(),
            has_road: true,
        };
        let filter = RouteCrownClearanceFilter::from_route_ue_cm(&route_ue_cm, &[])
            .with_road_clearance(Some(&field), [0.0; 3]);

        // Cliff-toe compact shrub clear of physical PRM road survives even when route_d = 3.5 m.
        assert!(filter.clears([1050.0, 350.0, 0.0], 1.0, 1.2, true));
        // Compact shrub overlapping the PRM road (< 0.45 m) is still culled.
        assert!(!filter.clears([1050.0, 250.0, 0.0], 1.0, 1.2, true));
        // Shrub vertically > 4.0 m away (`sample_dist_3d_m == INFINITY`) falls back to route_d.
        assert!(!filter.clears([1050.0, 350.0, 600.0], 1.0, 1.2, true));
        // Tall tree (`is_shrub = false`) stays governed by route_d regardless of shrub exemption.
        assert!(!filter.clears([1050.0, 350.0, 0.0], 1.0, 2.5, false));
    }

    #[test]
    fn stage_acr_region_prefers_wrcg_level_over_weather_row() {
        let mut cfg: StageBuildConfig = serde_json::from_str(
            r#"{"slug":"se_ss3","name":"WrcgSeSS3","wrcg_level":"SE2_SWEDEN","weather_row":"Livigno"}"#,
        )
        .unwrap();
        assert_eq!(stage_acr_region(&cfg), AcrRegion::Sweden);
        assert_eq!(stage_acr_region_hint(&cfg), "SE2_SWEDEN");

        cfg.wrcg_level = "CUSTOM_WINTER".to_string();
        assert_eq!(stage_acr_region(&cfg), AcrRegion::Livigno);
        assert_eq!(stage_acr_region_hint(&cfg), "Livigno");
        assert_eq!(stage_crowd_region(&cfg), CrowdRegion::Winter);

        cfg.wrcg_level = "JP_Japan".to_string();
        cfg.weather_row = Some("Wales".to_string());
        assert_eq!(stage_crowd_region(&cfg), CrowdRegion::Autumn);
    }

    #[test]
    fn dry_stage_skips_dynamic_puddle_water_planes_but_keeps_rivers_and_oceans() {
        assert!(is_dynamic_puddle_water_plane_name("DYNAMICPUDDLE_SS1_04"));
        assert!(is_dynamic_puddle_water_plane_name("Dynamic_Puddle_01"));
        assert!(is_dynamic_puddle_water_plane_name("dynamic-puddle 08"));
        assert!(!is_dynamic_puddle_water_plane_name("Ocean_1"));
        assert!(should_skip_water_plane_mesh("DYNAMICPUDDLE_SS1_04", false));
        assert!(should_skip_water_plane_mesh("DynamicPuddle_01", false));
        assert!(should_skip_water_plane_mesh("Dynamic_Puddle_01", false));
        assert!(should_skip_water_plane_mesh("Dynamic_Puddle_08", false));
        assert!(!should_skip_water_plane_mesh("DYNAMICPUDDLE_SS1_04", true));
        assert!(!should_skip_water_plane_mesh("Dynamic_Puddle_01", true));
        assert!(!should_skip_water_plane_mesh("Ocean_1", false));
        assert!(!should_skip_water_plane_mesh(
            "RIVER_SPAWNER_2675531983",
            false
        ));
    }

    #[test]
    fn stage_location_choice_uses_cooked_rally_logo_with_generic_fallback() {
        let cfg: StageBuildConfig = serde_json::from_str(
            r#"{"slug":"de_sss","name":"WrcgDe","wrcg_level":"SSS_DE_PANZERPLATTE"}"#,
        )
        .unwrap();
        let root = Path::new(".");
        let opts = ExportOptions {
            slug: "de_sss".into(),
            workers: 1,
            install: false,
            keep_wrcg: false,
            road_tile_resolution: None,
        };
        let installs: InstallsConfig = serde_json::from_str(r#"{"wrcg":"","acr":""}"#).unwrap();
        let usmap = Usmap::empty();
        let mut timings = StageTimings::default();
        let ui_with_logo = CookedStageUiTextures {
            loading_wide: "/Game/Environments/WrcgDe/UI/T_WrcgDeTrackBkgWide".into(),
            background: "/Game/Environments/WrcgDe/UI/T_WrcgDe_Background".into(),
            card: "/Game/Environments/WrcgDe/UI/T_WrcgDe_Card".into(),
            lobby: "/Game/Environments/WrcgDe/UI/T_WrcgDe_Lobby".into(),
            logo: Some("/Game/Environments/WrcgDe/UI/T_WrcgGermanyLogo".into()),
        };
        let tables = BinaryMenuTables::new();
        let input = VerifyAndPackInput {
            pool: &rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
            root,
            legacy_root: root,
            out_dir: root,
            opts: &opts,
            installs: &installs,
            usmap: &usmap,
            stage_cfg: &cfg,
            stage_entry: None,
            ui_textures: Some(&ui_with_logo),
            route: &[],
            timings: &mut timings,
        };
        let (_, spec) = resolve_stage_location_choice(&input, &tables, "tarmac", &[]);
        assert_eq!(
            spec.unwrap().logo_texture_path,
            "/Game/Environments/WrcgDe/UI/T_WrcgGermanyLogo"
        );
        let ui_without_logo = CookedStageUiTextures {
            logo: None,
            ..ui_with_logo.clone()
        };
        let input_fb = VerifyAndPackInput {
            ui_textures: Some(&ui_without_logo),
            ..input
        };
        let (_, spec_fb) = resolve_stage_location_choice(&input_fb, &tables, "tarmac", &[]);
        assert_eq!(
            spec_fb.unwrap().logo_texture_path,
            STOCK_GENERIC_LOCATION_LOGO_PATH
        );
    }

    #[test]
    fn mesquite_overhang_behind_dropoff_survives_while_on_road_and_low_shrub_clear() {
        let route_ue_cm = vec![[0.0, 0.0, 0.0], [2_000.0, 0.0, 0.0]];
        let filter =
            RouteCrownClearanceFilter::from_route_ue_cm(&route_ue_cm, &[[260.0, 260.0]; 2]);
        let mut native = HashMap::new();
        native.insert(
            "native_flora:MESQUITE_01".to_string(),
            CookedNativeFloraMesh {
                species_key: "native_flora:MESQUITE_01".to_string(),
                package_path: "/Game/Test/SM_Mesquite01".to_string(),
                asset_name: "SM_Mesquite01".to_string(),
                bounds: MeshBounds::new([0.0, 0.0, 500.0], [900.0, 900.0, 500.0], 1280.0),
                override_materials: Vec::new(),
                is_large_tree: true,
            },
        );
        native.insert(
            "native_flora:WIDE_LOW_SHRUB".to_string(),
            CookedNativeFloraMesh {
                species_key: "native_flora:WIDE_LOW_SHRUB".to_string(),
                package_path: "/Game/Test/SM_LowShrub".to_string(),
                asset_name: "SM_LowShrub".to_string(),
                bounds: MeshBounds::new([0.0, 0.0, 150.0], [220.0, 220.0, 150.0], 260.0),
                override_materials: Vec::new(),
                is_large_tree: true,
            },
        );
        let (cr_m, is_shrub_m) = species_crown_clearance_params(
            "native_flora:MESQUITE_01",
            0,
            FoliageRegion::AridDesert,
            &native,
        )
        .unwrap();
        assert!(!is_shrub_m);
        // 3.5 m off-road beyond 2.6 m half-width = 6.1 m from centerline survives overhang filter.
        assert!(filter.clears([1000.0, 610.0, -80.0], 1.0, cr_m, is_shrub_m));
        // 0.5 m inside the road edge = 2.1 m from centerline is culled.
        assert!(!filter.clears([1000.0, 210.0, 0.0], 1.0, cr_m, is_shrub_m));

        // Shrub under 3.5 m tall always routes to strict compact clearance.
        let (cr_s, is_shrub_s) = species_crown_clearance_params(
            "native_flora:WIDE_LOW_SHRUB",
            0,
            FoliageRegion::AridDesert,
            &native,
        )
        .unwrap();
        assert!(is_shrub_s);
        assert!(!filter.clears([1000.0, 320.0, 0.0], 1.0, cr_s, is_shrub_s));
    }

    #[test]
    fn asymmetric_crown_clearance_uses_per_side_width_in_ue_xy() {
        // Driving along +X in UE5 (ue_y = -wrcg_y): negative Y is driver LEFT (3.0 m),
        // positive Y is driver RIGHT (5.0 m).
        let route_ue_cm = vec![[0.0, 0.0, 0.0], [2_000.0, 0.0, 0.0]];
        let filter =
            RouteCrownClearanceFilter::from_route_ue_cm(&route_ue_cm, &[[300.0, 500.0]; 2]);
        let crown_r_m = 6.0;
        // Narrower LEFT side: 0.85 m outside road edge (3.85 m > 3.0 + 0.25 + 0.18 = 3.43 m) survives.
        assert!(filter.clears([1000.0, -385.0, 0.0], 1.0, crown_r_m, false));
        // Narrower LEFT side: trunk inside road (2.80 m < 3.43 m) is culled.
        assert!(!filter.clears([1000.0, -280.0, 0.0], 1.0, crown_r_m, false));
        // Wider RIGHT side: 4.50 m < 5.0 + 0.25 + 0.18 = 5.43 m is culled; 5.90 m survives.
        assert!(!filter.clears([1000.0, 450.0, 0.0], 1.0, crown_r_m, false));
        assert!(filter.clears([1000.0, 590.0, 0.0], 1.0, crown_r_m, false));

        // Even with an 800 cm wide gravel shoulder reported by measure_route_prm_side_widths_cm,
        // the clearance cap keeps ar_06's left roadside SYZYGIUM at 5.89 m while clearing on-road.
        let wide_filter =
            RouteCrownClearanceFilter::from_route_ue_cm(&route_ue_cm, &[[800.0, 800.0]; 2]);
        assert!(wide_filter.clears([1000.0, -589.0, 0.0], 1.0, crown_r_m, false));
        assert!(!wide_filter.clears([1000.0, -210.0, 0.0], 1.0, crown_r_m, false));

        // On tarmac stages (e.g. it_04 with wide 6.9 m apron geometry), capping road half-width
        // at 3.4 m (`req = 3.83 m`) keeps roadside beech trunks at 3.92 m & 4.78 m while blocking < 3.5 m.
        let tarmac_filter = RouteCrownClearanceFilter::from_route_ue_cm_with_max_hw(
            &route_ue_cm,
            &[[690.0, 690.0]; 2],
            CROWN_TARMAC_MAX_ROAD_HALF_WIDTH_M,
        );
        assert!(tarmac_filter.clears([1000.0, 392.0, 0.0], 1.0, crown_r_m, false));
        assert!(tarmac_filter.clears([1000.0, 478.0, 0.0], 1.0, crown_r_m, false));
        assert!(!tarmac_filter.clears([1000.0, 350.0, 0.0], 1.0, crown_r_m, false));
        assert!(!tarmac_filter.clears([1000.0, 320.0, 0.0], 1.0, crown_r_m, false));
    }

    #[test]
    fn snow_stage_emits_frozen_ice_simple_mic_while_non_snow_keeps_water_master() {
        use ue_asset::material::{MaterialInstanceCloner, MaterialParamValue};

        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("workspace root");
        let donors = DonorClonerPool::open(root);
        let has_tinted = donors.cloner_for(DonorArchetype::TintedOpaque).is_some();
        let has_water = donors
            .cloner_for(DonorArchetype::Water)
            .is_some_and(MaterialInstanceCloner::is_water_master);
        if !has_tinted || !has_water {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "acr_builder_frozen_lake_test_{}",
            std::process::id()
        ));
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);

        let snow_ref = emit_stage_water_material_ref(
            "WrcgTestSnow",
            true,
            &tmp,
            "/Game/Environments/WrcgTestSnow",
            &donors,
        )
        .expect("emit frozen lake MIC");
        assert_eq!(snow_ref.asset_name, "MI_WrcgTestSnowWaterSurface");
        assert_eq!(
            snow_ref.class_name,
            MaterialImportClass::MaterialInstanceConstant
        );
        let snow_cloner = MaterialInstanceCloner::open_donor(
            &tmp.join("Materials")
                .join("Water")
                .join("MI_WrcgTestSnowWaterSurface.uasset"),
        )
        .expect("reopen frozen lake MIC");
        assert!(
            !snow_cloner.is_water_master(),
            "snow stage must emit M_Simple frozen-ice MIC, never MI_LoutrakiOcean"
        );
        let snow_params = snow_cloner.inspect_parameters();
        match snow_params.get("Specular") {
            Some(MaterialParamValue::Scalar { value, .. }) => {
                assert!(
                    (*value - crate::prop_cook::FROZEN_LAKE_SPECULAR).abs() < 1e-4,
                    "expected Specular={}, got {value}",
                    crate::prop_cook::FROZEN_LAKE_SPECULAR
                );
            }
            other => panic!("expected Specular scalar on frozen lake MIC, got {other:?}"),
        }
        match snow_params.get("Global_ColorIntensity") {
            Some(MaterialParamValue::Scalar { value, .. }) => {
                assert!((*value - 1.0).abs() < 1e-4, "got {value}");
            }
            other => panic!("expected Global_ColorIntensity=1.0, got {other:?}"),
        }
        for (name, param) in &snow_params {
            if let MaterialParamValue::Texture { object_name, .. } = param {
                assert_ne!(
                    object_name, "T_xgixbbt_2K_N",
                    "frozen lake param {name} must not retain stone-wall normal"
                );
            }
        }
        for (tex_name, expect_srgb, expect_fmt) in [
            ("T_WrcgTestSnowFrozenLakeB.uasset", true, PixelFormat::Dxt1),
            ("T_WrcgTestSnowFrozenLakeN.uasset", false, PixelFormat::Bc5),
            ("T_WrcgTestSnowFrozenLakeL.uasset", false, PixelFormat::Dxt1),
        ] {
            let tex = Texture2DAsset::read_from_files(&tmp.join("Textures").join(tex_name))
                .expect("read frozen lake texture");
            assert!(tex.never_stream, "{tex_name} must set NeverStream=true");
            assert_eq!(tex.srgb, expect_srgb, "{tex_name} srgb mismatch");
            assert_eq!(tex.pixel_format, expect_fmt, "{tex_name} format mismatch");
        }

        let river_ref = emit_stage_water_material_ref(
            "WrcgTestRiver",
            false,
            &tmp,
            "/Game/Environments/WrcgTestRiver",
            &donors,
        )
        .expect("emit natural river MIC");
        assert_eq!(river_ref.asset_name, "MI_WrcgTestRiverWaterSurface");
        let river_cloner = MaterialInstanceCloner::open_donor(
            &tmp.join("Materials")
                .join("Water")
                .join("MI_WrcgTestRiverWaterSurface.uasset"),
        )
        .expect("reopen river MIC");
        assert!(
            river_cloner.is_water_master(),
            "non-snow stage must keep MI_LoutrakiOcean water master"
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn cap_grass_protecting_near_route_keeps_all_roadside_tufts_before_thinning_far() {
        let route_ue_cm = vec![[0.0, 0.0, 0.0], [20_000.0, 0.0, 0.0]];
        let mk_tuft = |x_cm: f64, y_cm: f64| FoliageInstance {
            species: "gc_wild".to_string(),
            mesh_index: 0,
            position_cm: [x_cm, y_cm, 0.0],
            yaw_deg: 0.0,
            scale: 1.0,
        };
        let mut instances = Vec::with_capacity(1001);
        for i in 0..200usize {
            let x_cm = (i as f64) * 100.0;
            let y_cm = ((i % 25) as f64) * 100.0; // 0..24 m <= 25 m from route segment
            instances.push(mk_tuft(x_cm, y_cm));
        }
        for i in 0..800usize {
            let x_cm = ((i % 200) as f64) * 100.0;
            instances.push(mk_tuft(x_cm, 10_000.0)); // 100 m off route
        }
        instances.push(FoliageInstance {
            species: "native_flora:OLIVE_01".to_string(),
            mesh_index: 0,
            position_cm: [5_000.0, 12_000.0, 0.0],
            yaw_deg: 0.0,
            scale: 1.0,
        });

        let mut capped = instances.clone();
        let dropped =
            cap_grass_protecting_near_route(&mut capped, 400, &route_ue_cm, None, [0.0; 3], false);
        assert_eq!(dropped, 600);
        let near_kept = capped
            .iter()
            .filter(|i| i.is_grass_species() && i.position_cm[1] <= 2_500.0)
            .count();
        let far_kept = capped
            .iter()
            .filter(|i| i.is_grass_species() && i.position_cm[1] > 2_500.0)
            .count();
        let tree_kept = capped.iter().filter(|i| !i.is_grass_species()).count();
        assert_eq!(
            near_kept, 200,
            "100% of near-route <=25m grass must survive"
        );
        assert_eq!(far_kept, 200, "remaining budget fills from distant grass");
        assert_eq!(tree_kept, 1, "non-grass foliage must never be dropped");

        let mut tight = instances;
        let tight_dropped =
            cap_grass_protecting_near_route(&mut tight, 100, &route_ue_cm, None, [0.0; 3], false);
        assert_eq!(tight_dropped, 900);
        let tight_near = tight
            .iter()
            .filter(|i| i.is_grass_species() && i.position_cm[1] <= 2_500.0)
            .count();
        let tight_far = tight
            .iter()
            .filter(|i| i.is_grass_species() && i.position_cm[1] > 2_500.0)
            .count();
        assert_eq!(tight_near, 100);
        assert_eq!(tight_far, 0);
    }

    fn test_prop_asset(
        psi_path: &str,
        bbox_min: Vec3,
        bbox_max: Vec3,
    ) -> wrcg_formats::stage_extract::ExtractedPropAsset {
        wrcg_formats::stage_extract::ExtractedPropAsset {
            psi_path: psi_path.to_string(),
            p3d_path: String::new(),
            psi_bindings: BTreeMap::new(),
            psi_bindings_by_slot: BTreeMap::new(),
            materials_by_node: BTreeMap::new(),
            materials_by_pma: BTreeMap::new(),
            mesh_bbox_min: bbox_min,
            mesh_bbox_max: bbox_max,
            mesh_count: 1,
            phys_shapes: Vec::new(),
        }
    }

    fn test_placed_prop(
        node_id: u32,
        node_name: &str,
        psi_path: &str,
        pos: Vec3,
    ) -> wrcg_formats::stage_extract::PlacedPropInstance {
        wrcg_formats::stage_extract::PlacedPropInstance {
            node_id,
            node_name: node_name.to_string(),
            psi_path: psi_path.to_string(),
            p3d_path: None,
            world_transform: glam::Mat4::from_translation(pos),
            materials: Vec::new(),
            simple_colliders: Vec::new(),
            has_triangle_mesh_collider: false,
            max_visible_distance: None,
            is_static_baked: false,
            custom_color: None,
            is_water: false,
        }
    }

    fn test_stage_ir_with_props(
        prop_catalog: BTreeMap<String, wrcg_formats::stage_extract::ExtractedPropAsset>,
        prop_instances: Vec<wrcg_formats::stage_extract::PlacedPropInstance>,
    ) -> StageSourceIr {
        StageSourceIr {
            level: "EE_SS2".to_string(),
            plm_path: String::new(),
            plm_version: 0,
            plm_node_count: 0,
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::ZERO,
            route_info: wrcg_formats::stage_extract::RouteWindowInfo {
                spline_name: String::new(),
                closed: false,
                control_point_count: 0,
                start_s_m: 0.0,
                end_s_m: 0.0,
                total_length_m: 0.0,
                start_marker: None,
                end_marker: None,
            },
            route_centerline: Vec::new(),
            prm_assets: Vec::new(),
            prop_catalog,
            prop_instances,
            decals: Vec::new(),
            terrain_layers: Vec::new(),
            terrain_tiling: 6.0,
            vegetation_types: Vec::new(),
            vegetation_asset_uris: BTreeMap::new(),
            lights: Vec::new(),
            pacenotes: Vec::new(),
            occluders: Vec::new(),
            cloth_fences: Vec::new(),
            wrcg_spectators: Vec::new(),
            prop_physics: BTreeMap::new(),
            water_planes: Vec::new(),
            textures_by_role: BTreeMap::new(),
        }
    }

    #[test]
    fn banner_sign_grass_obstacles_pad_xy_preserve_z_and_avoid_road_false_positives() {
        assert!(is_banner_or_sign_prop_token(
            "WrcgBreakable_00012_EE_BANNER_VISITESTONIA",
            "WIN32/GRAPH/PROPS/EE_BANNER_VISITESTONIA.PSI"
        ));
        assert!(is_banner_or_sign_prop_token(
            "SM_CMN_BANNER_FANATEC",
            "DATA:/GRAPH/PROPS/SM_CMN_BANNER_FANATEC.PSI"
        ));
        assert!(is_banner_or_sign_prop_token(
            "Prop_01",
            "WIN32/GRAPH/PROPS/EE_AD_01.PSI"
        ));
        assert!(is_banner_or_sign_prop_token(
            "ROAD_SIGN_01",
            "WIN32/GRAPH/PROPS/SIGN_PANEL.PSI"
        ));
        assert!(!is_banner_or_sign_prop_token(
            "ROAD_BARRIER_01",
            "WIN32/GRAPH/PROPS/ROAD_BARRIER.PSI"
        ));
        assert!(!is_banner_or_sign_prop_token(
            "SHADOW_PLANE",
            "WIN32/GRAPH/PROPS/DESIGN_WALL.PSI"
        ));

        let banner_psi = "WIN32/GRAPH/PROPS/EE_BANNER_VISITESTONIA.PSI";
        let non_sign_psi = "WIN32/GRAPH/PROPS/ROAD_BARRIER.PSI";
        let mut prop_catalog = BTreeMap::new();
        prop_catalog.insert(
            banner_psi.to_string(),
            test_prop_asset(
                banner_psi,
                Vec3::new(-2.0, -0.05, 0.0),
                Vec3::new(2.0, 0.05, 1.1),
            ),
        );
        prop_catalog.insert(
            non_sign_psi.to_string(),
            test_prop_asset(
                non_sign_psi,
                Vec3::new(-1.0, -0.2, 0.0),
                Vec3::new(1.0, 0.2, 1.0),
            ),
        );
        let ir = test_stage_ir_with_props(
            prop_catalog,
            vec![
                test_placed_prop(
                    1,
                    "WrcgBreakable_00001_EE_BANNER_VISITESTONIA",
                    banner_psi,
                    Vec3::new(10.0, 20.0, 5.0),
                ),
                test_placed_prop(
                    2,
                    "ROAD_BARRIER_01",
                    non_sign_psi,
                    Vec3::new(30.0, 20.0, 5.0),
                ),
            ],
        );
        let obs = append_banner_sign_grass_obstacles(Some(&ir), &[]);
        assert_eq!(obs.len(), 1, "only the banner/sign prop must be appended");
        let b = obs[0];
        assert!(!b.is_building);
        assert!((b.half_extents_m[0] - (2.0 + SIGN_BANNER_GRASS_PAD_M)).abs() < 1e-6);
        assert!((b.half_extents_m[1] - (0.05 + SIGN_BANNER_GRASS_PAD_M)).abs() < 1e-6);
        assert!((b.min_z_m - 5.0).abs() < 1e-6);
        assert!((b.max_z_m - 6.1).abs() < 1e-6);
    }

    #[test]
    fn find_donor_umap_prefers_acr07_donors_over_legacy_fallbacks() {
        let root = std::env::temp_dir().join(format!(
            "acr_builder_donor_umap_{}_{}",
            std::process::id(),
            stage_core::fs_ops::random_hex(4)
        ));
        let write_pair = |p: &Path| {
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, b"umap").unwrap();
            fs::write(p.with_extension("uexp"), b"uexp").unwrap();
        };
        let donor_levels = crate::donors::donors_content_root(&root).join("Levels");
        let wales = donor_levels.join("WalesS4HafrenSouth.umap");
        let limbo = donor_levels.join("LimboLevel.umap");
        let nc_wales = root.join(
            "work/acr/native-compat/old/templates/acr/Content/Levels/WalesS4HafrenSouth.umap",
        );
        let legacy_el = root.join("work/acr/legacy_el/acr/Content/Levels/GreeceS3Elatia.umap");

        assert_eq!(find_donor_umap(&root), None);
        write_pair(&legacy_el);
        assert_eq!(find_donor_umap(&root), Some(legacy_el));

        write_pair(&nc_wales);
        assert_eq!(find_donor_umap(&root), Some(nc_wales));

        write_pair(&limbo);
        assert_eq!(find_donor_umap(&root), Some(limbo.clone()));

        write_pair(&wales);
        assert_eq!(find_donor_umap(&root), Some(wales.clone()));

        // Missing `.uexp` must disqualify Wales and fall back to Limbo.
        fs::remove_file(wales.with_extension("uexp")).unwrap();
        assert_eq!(find_donor_umap(&root), Some(limbo));

        stage_core::remove_dir_retry(&root).unwrap();
    }

    #[test]
    fn collect_stage_foliage_groups_skips_legacy_instances_json_in_direct_mode() {
        let root = std::env::temp_dir().join(format!(
            "acr_builder_veg_precedence_{}_{}",
            std::process::id(),
            stage_core::fs_ops::random_hex(4)
        ));
        let veg_dir = root.join("vegetation");
        fs::create_dir_all(&veg_dir).unwrap();
        fs::write(
            veg_dir.join("instances.json"),
            r#"{"instances":[{"species":"LEGACY_SENTINEL_TREE","mesh":0,"x":0.0,"y":0.0,"z":0.0,"yaw_deg":0.0,"scale":1.0}]}"#,
        )
        .unwrap();

        let wrcg_fs = WrcgFs::new(root.clone(), root.clone());
        let base_cfg = HismClusterBuildInput {
            wrcg_stage_dir: Some(&root),
            stage_ir: None,
            wrcg_fs: &wrcg_fs,
            water_planes: &[],
            extracted_terrain: None,
            h2_grid: None,
            surface_sampler: None,
            section1_road_tris: &[],
            prop_obstacles: &[],
            route: &[],
            shift_m: [0.0, 0.0, 0.0],
            emit_groundcover: false,
            foliage_region: FoliageRegion::CentralEurope,
            is_gravel: false,
        };
        let legacy = collect_stage_foliage_groups(&base_cfg).unwrap();
        assert!(
            legacy
                .grouped
                .contains_key(&("LEGACY_SENTINEL_TREE".to_string(), 0)),
            "legacy-only mode should load vegetation/instances.json"
        );

        let ir = test_stage_ir_with_props(BTreeMap::new(), Vec::new());
        let ir_cfg = HismClusterBuildInput {
            stage_ir: Some(&ir),
            ..base_cfg
        };
        let with_ir = collect_stage_foliage_groups(&ir_cfg).unwrap();
        assert!(with_ir.grouped.is_empty());
        assert_eq!(with_ir.foliage_instances, [] as [FoliageInstance; 0]);

        let et = ExtractedTerrain {
            level: "TEST".to_string(),
            pws_path: String::new(),
            origin_xy_m: [0.0, 0.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 0,
            height_2m_height: 0,
            heights_2m: Vec::new(),
            positions: Vec::new(),
            triangles: Vec::new(),
            tri_layers: Vec::new(),
            mesh_window_m: [0.0, 0.0, 0.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 0,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::from_tiles(Vec::new()),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
        };
        let et_cfg = HismClusterBuildInput {
            extracted_terrain: Some(&et),
            ..base_cfg
        };
        let with_et = collect_stage_foliage_groups(&et_cfg).unwrap();
        assert!(with_et.grouped.is_empty());
        assert_eq!(with_et.foliage_instances, [] as [FoliageInstance; 0]);

        stage_core::remove_dir_retry(&root).unwrap();
    }
}
