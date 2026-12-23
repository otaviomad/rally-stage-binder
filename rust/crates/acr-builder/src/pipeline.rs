use anyhow::{Context, Result, bail};
use glam::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use stage_core::config::STAGE_PREFIX;
use stage_core::{InstallsConfig, MemoryBudget, StageBuildConfig, WorkerBudget};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use ue_asset::Usmap;
use ue_asset::material::{MaterialCloneSpec, MaterialInstanceCloner};
use ue_asset::package::verify_package_identity;
use ue_asset::static_mesh::{
    BodySetupAggGeom, KBoxElem, StaticMeshAsset, StaticMeshLodBuilder, StaticMeshMaterialRef,
};
use ue_asset::texture2d::{MipStorage, PixelFormat, Texture2DAsset, Texture2DMip};
use ue_asset::umap::{HismActorSpec, StaticMeshActorSpec, UmapBuilder};
use ue_iostore::{IoStoreToc, compress_container, needs_repack};
use wrcg_formats::WrcgFs;
use wrcg_formats::groundcover::{
    GroundcoverGrid, GroundcoverSpec, edt_2d_exact, generate_groundcover,
};
use wrcg_formats::npy::{NpyArray, NpyDType, read_npy, read_npz};
use wrcg_formats::plm::read_plm;
use wrcg_formats::prm::read_prm;
use wrcg_formats::ptx::{PtxFormat, decode_surface_rgba8, read_ptx};
use wrcg_formats::route::{RoutePoint, read_route_csv};

use crate::bakeddata::{
    AcrRegion, BakedCollisionBuilder, SplineBuildSpec, VertexColorMaskConfig,
    wrcg_surface_to_regional_physmat,
};
use crate::cameras::plan_replay_cameras;
use crate::hism::{HismBuiltData, HismClusterBuilder, MeshBounds};
use crate::terrain::{TerrainTile, bake_terrain_tiles, tone_road_rgb, tone_snow_rgb};

#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub slug: String,
    pub workers: usize,
    pub install: bool,
    pub keep_wrcg: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StageTimings {
    pub plm_ms: f64,
    pub route_ms: f64,
    pub textures_ms: f64,
    pub terrain_ms: f64,
    pub prm_meshes_ms: f64,
    pub baked_data_ms: f64,
    pub hism_ms: f64,
    pub cameras_ms: f64,
    pub level_ms: f64,
    pub verify_ms: f64,
    pub iostore_pack_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportSummary {
    pub slug: String,
    pub stage_name: String,
    pub terrain_tiles: usize,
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
struct CookedTextureInfo {
    package_path: String,
    object_name: String,
    is_diffuse: bool,
    is_normal: bool,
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

struct LevelCompositionInput<'a> {
    root: &'a Path,
    usmap: &'a Usmap,
    stage_name: &'a str,
    env_ue_base: &'a str,
    content_root: &'a Path,
    baked_tiles: &'a [TerrainTile],
    prm_actors: &'a [(String, String, String)],
    terrain_mat_pkg: &'a str,
    terrain_mat_obj: &'a str,
    has_terrain_mat: bool,
    hism_groups: &'a [CookedHismGroup],
}

struct StageContentCookOutput {
    textures_cooked: usize,
    materials_cloned: usize,
    terrain_mat_pkg: String,
    terrain_mat_obj: String,
    baked_tiles: Vec<TerrainTile>,
    cooked_prm_actors: Vec<(String, String, String)>,
    baked_collision_meshes: usize,
    baked_collision_triangles: usize,
    hism_groups_built: Vec<CookedHismGroup>,
    replay_cameras: usize,
}

/// Orchestrate a pure-Rust stage build using Rayon workers and direct binary UE 5.6 serialization
/// (zero Python, zero `.NET`, zero intermediate PNG/JSON asset dumps).
pub fn run_stage_export(root: &Path, opts: &ExportOptions) -> Result<ExportSummary> {
    let t_total = Instant::now();
    let mut timings = StageTimings::default();

    let (installs, stage_cfg, pool, usmap, wrcg_stage_dir) = prepare_export_env(root, opts)?;
    let out_dir = root
        .join("work")
        .join("acr")
        .join("rust-builds")
        .join(&opts.slug);
    let legacy_root = out_dir.join("legacy");
    let content_root = legacy_root.join("acr").join("Content");
    let env_dir = content_root.join("Environments").join(&stage_cfg.name);
    if legacy_root.is_dir() {
        let _ = stage_core::fs_ops::remove_dir_retry(&legacy_root);
    }
    fs::create_dir_all(&env_dir)?;
    let env_ue_base = format!("/Game/Environments/{}", stage_cfg.name);

    // 0 & 1. Native KT Engine .PLM scene parse + Route & stage origin shift
    let t = Instant::now();
    let (plm_nodes, plm_meshes, plm_splines) = parse_stage_plm_counts(root, &stage_cfg)?;
    timings.plm_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let (route, shift_m) = load_route_and_shift(&wrcg_stage_dir)?;
    timings.route_ms = t.elapsed().as_secs_f64() * 1000.0;

    // 2..6. Textures, Terrain, PRM meshes, ACR 0.7 BakedData, HISM clusters, Replay cameras
    let cooked = cook_stage_content_passes(
        &ContentPassInput {
            pool: &pool,
            root,
            wrcg_stage_dir: &wrcg_stage_dir,
            stage_cfg: &stage_cfg,
            route: &route,
            shift_m,
            env_dir: &env_dir,
            env_ue_base: &env_ue_base,
        },
        &mut timings,
    )?;

    // 7. Compose binary UE 5.6 Levels/<Name>.umap/.uexp
    let t = Instant::now();
    let level_actors_written = compose_stage_level(&LevelCompositionInput {
        root,
        usmap: &usmap,
        stage_name: &stage_cfg.name,
        env_ue_base: &env_ue_base,
        content_root: &content_root,
        baked_tiles: &cooked.baked_tiles,
        prm_actors: &cooked.cooked_prm_actors,
        terrain_mat_pkg: &cooked.terrain_mat_pkg,
        terrain_mat_obj: &cooked.terrain_mat_obj,
        has_terrain_mat: cooked.materials_cloned > 0,
        hism_groups: &cooked.hism_groups_built,
    })?;
    timings.level_ms = t.elapsed().as_secs_f64() * 1000.0;

    // 8 & 9. Verify emitted packages + Pack IoStore container
    let (legacy_assets_verified, iostore_chunks, iostore_blocks, iostore_utoc_path) =
        verify_and_pack_stage(
            &pool,
            root,
            &legacy_root,
            &out_dir,
            opts,
            &installs,
            &mut timings,
        )?;

    let summary = ExportSummary {
        slug: opts.slug.clone(),
        stage_name: stage_cfg.name.clone(),
        terrain_tiles: cooked.baked_tiles.len(),
        replay_cameras: cooked.replay_cameras,
        route_samples: route.len(),
        plm_nodes,
        plm_meshes,
        plm_splines,
        prm_meshes_cooked: cooked.cooked_prm_actors.len(),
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
        level_actors_written,
        legacy_assets_verified,
        iostore_chunks,
        iostore_blocks,
        iostore_utoc_path,
        timings,
        elapsed_secs: t_total.elapsed().as_secs_f64(),
        output_dir: out_dir.clone(),
    };
    stage_core::fs_ops::atomic_write_json(&out_dir.join("summary.json"), &summary)?;
    Ok(summary)
}

struct ContentPassInput<'a> {
    pool: &'a rayon::ThreadPool,
    root: &'a Path,
    wrcg_stage_dir: &'a Path,
    stage_cfg: &'a StageBuildConfig,
    route: &'a [RoutePoint],
    shift_m: [f32; 3],
    env_dir: &'a Path,
    env_ue_base: &'a str,
}

fn cook_stage_content_passes(
    input: &ContentPassInput<'_>,
    timings: &mut StageTimings,
) -> Result<StageContentCookOutput> {
    let t = Instant::now();
    let cooked_textures = cook_stage_textures(
        input.pool,
        input.root,
        input.wrcg_stage_dir,
        input.stage_cfg,
        input.env_dir,
        input.env_ue_base,
    );
    timings.textures_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let terrain_mat_obj = format!("MI_{}Terrain", input.stage_cfg.name);
    let terrain_mat_pkg = format!("{}/Materials/{terrain_mat_obj}", input.env_ue_base);
    let materials_cloned = clone_terrain_donor_material(
        input.root,
        input.env_dir,
        &terrain_mat_pkg,
        &terrain_mat_obj,
        &cooked_textures,
    )?;
    let terrain_dir = input.wrcg_stage_dir.join("terrain");
    let (terrain_npz_arrays, baked_tiles) = cook_terrain_tiles_pass(&TerrainPassContext {
        pool: input.pool,
        terrain_dir: &terrain_dir,
        shift_m: input.shift_m,
        stage_name: &input.stage_cfg.name,
        env_dir: input.env_dir,
        env_ue_base: input.env_ue_base,
        terrain_mat_pkg: &terrain_mat_pkg,
        terrain_mat_obj: &terrain_mat_obj,
    })?;
    timings.terrain_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let cooked_prm_actors = input.pool.install(|| {
        cook_stage_prm_meshes(
            input.root,
            input.stage_cfg,
            input.shift_m,
            input.env_dir,
            input.env_ue_base,
            &terrain_mat_pkg,
            &terrain_mat_obj,
        )
    })?;
    timings.prm_meshes_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let (baked_collision_meshes, baked_collision_triangles) = build_and_write_baked_data(
        input.wrcg_stage_dir,
        terrain_npz_arrays.as_ref(),
        input.route,
        input.shift_m,
        input.stage_cfg,
        input.env_dir,
        input.env_ue_base,
    )?;
    timings.baked_data_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let h2_grid = load_heights_2m_grid(&terrain_dir)?;
    let hism_groups_built = input.pool.install(|| {
        build_hism_clusters(
            input.wrcg_stage_dir,
            h2_grid.as_ref(),
            input.route,
            input.shift_m,
        )
    })?;
    timings.hism_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let replay_cameras = match h2_grid {
        Some((ref grid, w, h)) if !input.route.is_empty() => {
            plan_replay_cameras(input.route, grid, w, h, [-2048.0, -2048.0], 2.0).len()
        }
        _ => 0,
    };
    timings.cameras_ms = t.elapsed().as_secs_f64() * 1000.0;

    Ok(StageContentCookOutput {
        textures_cooked: cooked_textures.len(),
        materials_cloned,
        terrain_mat_pkg,
        terrain_mat_obj,
        baked_tiles,
        cooked_prm_actors,
        baked_collision_meshes,
        baked_collision_triangles,
        hism_groups_built,
        replay_cameras,
    })
}

fn verify_and_pack_stage(
    pool: &rayon::ThreadPool,
    root: &Path,
    legacy_root: &Path,
    out_dir: &Path,
    opts: &ExportOptions,
    installs: &InstallsConfig,
    timings: &mut StageTimings,
) -> Result<(usize, u32, u32, Option<PathBuf>)> {
    let t = Instant::now();
    let legacy_assets = collect_ue_packages(legacy_root)?;
    pool.install(|| -> Result<()> {
        legacy_assets
            .par_iter()
            .try_for_each(|path| verify_package_identity(legacy_root, path))
    })?;
    timings.verify_ms = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let (iostore_chunks, iostore_blocks, iostore_utoc_path) =
        pack_and_verify_iostore(root, legacy_root, out_dir, &opts.slug)?;
    if opts.install
        && let Some(ref utoc) = iostore_utoc_path
    {
        install_packed_triplet(utoc, &installs.resolved_profile())?;
    }
    timings.iostore_pack_ms = t.elapsed().as_secs_f64() * 1000.0;
    Ok((
        legacy_assets.len(),
        iostore_chunks,
        iostore_blocks,
        iostore_utoc_path,
    ))
}

fn prepare_export_env(
    root: &Path,
    opts: &ExportOptions,
) -> Result<(
    InstallsConfig,
    StageBuildConfig,
    rayon::ThreadPool,
    Usmap,
    PathBuf,
)> {
    let installs = InstallsConfig::load(root)
        .context("Run `stage-studio configure --wrcg <dir> --acr <dir>` first")?;
    installs.validate()?;

    let cfg_path = root
        .join("custom")
        .join("data")
        .join("stage_builds")
        .join(format!("{}.json", opts.slug));
    let stage_cfg = StageBuildConfig::load(&cfg_path)
        .with_context(|| format!("Stage build config not found for slug '{}'", opts.slug))?;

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

    let _wrcg_fs = WrcgFs::new(installs.wrcg.clone(), root.join("work").join("wrcg_fs"));
    let wrcg_stage_dir = root.join("work").join("wrcg").join(&opts.slug);
    if !wrcg_stage_dir.is_dir() {
        bail!(
            "WRCG stage workspace not extracted yet: {} (run extraction or supply cached work/wrcg/{})",
            wrcg_stage_dir.display(),
            opts.slug
        );
    }
    Ok((installs, stage_cfg, pool, usmap, wrcg_stage_dir))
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
    let road_albedo = stage_cfg.road_albedo.unwrap_or(1.0) as f32;
    let is_snow = stage_cfg.is_snow();
    let tex_out_dir = env_dir.join("Textures");
    let tex_ue_base = format!("{env_ue_base}/Textures");

    pool.install(|| {
        ptx_sources
            .par_iter()
            .filter_map(|ptx_path| {
                match cook_ptx_to_texture2d(
                    ptx_path,
                    &tex_out_dir,
                    &tex_ue_base,
                    road_albedo,
                    is_snow,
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

fn clone_terrain_donor_material(
    root: &Path,
    env_dir: &Path,
    terrain_mat_pkg: &str,
    terrain_mat_obj: &str,
    cooked_textures: &[CookedTextureInfo],
) -> Result<usize> {
    let Some(donor_mic) = find_donor_mic(root) else {
        return Ok(0);
    };
    let cloner = MaterialInstanceCloner::open_donor(&donor_mic)?;
    let mut spec = MaterialCloneSpec {
        target_package_path: terrain_mat_pkg.to_string(),
        target_object_name: terrain_mat_obj.to_string(),
        ..Default::default()
    };
    if let Some(diff) = cooked_textures.iter().find(|t| t.is_diffuse) {
        spec.texture_import_replacements.insert(
            "T_WrcgRoadSimpleB".to_string(),
            (diff.package_path.clone(), diff.object_name.clone()),
        );
    }
    if let Some(nrm) = cooked_textures.iter().find(|t| t.is_normal) {
        spec.texture_import_replacements.insert(
            "T_WrcgRoadSimpleN".to_string(),
            (nrm.package_path.clone(), nrm.object_name.clone()),
        );
    }
    let (mic_uasset, mic_uexp) = cloner.clone_binary(&spec)?;
    let mic_out = env_dir
        .join("Materials")
        .join(format!("{terrain_mat_obj}.uasset"));
    if let Some(parent) = mic_out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&mic_out, &mic_uasset)?;
    fs::write(mic_out.with_extension("uexp"), &mic_uexp)?;
    Ok(1)
}

type TerrainPassOutput = (Option<BTreeMap<String, NpyArray>>, Vec<TerrainTile>);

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
        };

        ctx.pool.install(|| -> Result<()> {
            baked_tiles.par_iter().try_for_each(|tile| {
                let tile_name = format!(
                    "SM_{}Terrain_{}_{}",
                    ctx.stage_name,
                    tile_coord_token(tile.tile_x),
                    tile_coord_token(tile.tile_y)
                );
                let pkg_path = format!("{}/Meshes/{tile_name}", ctx.env_ue_base);
                let sm = build_terrain_tile_static_mesh(tile, &pkg_path, &tile_name, &mat_ref);
                let uasset_path = meshes_dir.join(format!("{tile_name}.uasset"));
                sm.write_to_files(&uasset_path)
            })
        })?;
    }
    Ok((terrain_npz_arrays, baked_tiles))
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
                found.push(candidate);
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
    road_albedo: f32,
    is_snow: bool,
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
    let is_normal = upper.ends_with("_NRM") || upper.ends_with("_N") || upper.contains("NORMAL");
    let is_diffuse = upper.ends_with("_DIFF")
        || upper.ends_with("_COL")
        || upper.ends_with("_ALB")
        || upper.ends_with("_BASE");
    let is_road_path = ptx_path
        .to_string_lossy()
        .to_ascii_uppercase()
        .contains("ROAD");

    let needs_road_tone = is_diffuse && is_road_path && (road_albedo - 1.0).abs() >= 1e-4;
    let needs_snow_tone = is_diffuse && is_snow;

    // Passthrough BCn directly whenever no pixel toning is required and UE format maps 1:1.
    let passthrough_pf = match ptx.format {
        PtxFormat::Bc1 => Some(PixelFormat::Dxt1),
        PtxFormat::Bc3 => Some(PixelFormat::Dxt5),
        PtxFormat::Bc5Snorm | PtxFormat::Bc5Unorm => Some(PixelFormat::Bc5),
        PtxFormat::Bc7 => Some(PixelFormat::Bc7),
        PtxFormat::Bgra8 => Some(PixelFormat::B8G8R8A8),
        _ => None,
    };

    let (pixel_format, srgb, mips) = if !needs_road_tone
        && !needs_snow_tone
        && let Some(pf) = passthrough_pf
    {
        let srgb = is_diffuse && !is_normal && pf != PixelFormat::Bc5;
        let mips: Vec<Texture2DMip> = ptx
            .mips
            .iter()
            .map(|m| {
                let storage = if m.data.len() > 16_384 {
                    MipStorage::ExternalUbulk
                } else {
                    MipStorage::Inline
                };
                Texture2DMip {
                    size_x: m.width as i32,
                    size_y: m.height as i32,
                    size_z: 1,
                    data: m.data.clone(),
                    storage,
                }
            })
            .collect();
        (pf, srgb, mips)
    } else {
        let m0 = &ptx.mips[0];
        let mips = encode_toned_bgra8_mips(
            ptx.format,
            m0.width,
            m0.height,
            &m0.data,
            needs_road_tone,
            needs_snow_tone,
            road_albedo,
        )?;
        (PixelFormat::B8G8R8A8, is_diffuse && !is_normal, mips)
    };

    let tex = Texture2DAsset::new(
        package_path.clone(),
        object_name.clone(),
        pixel_format,
        ptx.width as i32,
        ptx.height as i32,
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
    })
}

fn encode_toned_bgra8_mips(
    format: PtxFormat,
    width: u32,
    height: u32,
    mip0_data: &[u8],
    needs_road_tone: bool,
    needs_snow_tone: bool,
    road_albedo: f32,
) -> Result<Vec<Texture2DMip>> {
    let mut rgba = decode_surface_rgba8(format, width, height, mip0_data)?;
    if needs_road_tone || needs_snow_tone {
        let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
        for px in rgba.as_chunks::<4>().0 {
            rgb.extend_from_slice(&px[0..3]);
        }
        if needs_road_tone {
            tone_road_rgb(&mut rgb, road_albedo);
        }
        if needs_snow_tone {
            tone_snow_rgb(&mut rgb);
        }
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
    for px in rgba.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
    Ok(build_bgra8_mip_chain(width, height, rgba))
}

fn build_bgra8_mip_chain(mut w: u32, mut h: u32, mut data: Vec<u8>) -> Vec<Texture2DMip> {
    let mut mips = Vec::new();
    loop {
        let storage = if data.len() > 16_384 {
            MipStorage::ExternalUbulk
        } else {
            MipStorage::Inline
        };
        let next = if w > 1 || h > 1 {
            Some(downsample_bgra8_2x(w, h, &data))
        } else {
            None
        };
        mips.push(Texture2DMip {
            size_x: w as i32,
            size_y: h as i32,
            size_z: 1,
            data,
            storage,
        });
        match next {
            Some((nw, nh, ndata)) => {
                w = nw;
                h = nh;
                data = ndata;
            }
            None => break,
        }
    }
    mips
}

fn downsample_bgra8_2x(w: u32, h: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1);
        let sy1 = (y * 2 + 1).min(h - 1);
        for x in 0..nw {
            let sx0 = (x * 2).min(w - 1);
            let sx1 = (x * 2 + 1).min(w - 1);
            let o00 = ((sy0 * w + sx0) * 4) as usize;
            let o10 = ((sy0 * w + sx1) * 4) as usize;
            let o01 = ((sy1 * w + sx0) * 4) as usize;
            let o11 = ((sy1 * w + sx1) * 4) as usize;
            let d = ((y * nw + x) * 4) as usize;
            for c in 0..4 {
                let sum = u32::from(src[o00 + c])
                    + u32::from(src[o10 + c])
                    + u32::from(src[o01 + c])
                    + u32::from(src[o11 + c]);
                dst[d + c] = ((sum + 2) / 4) as u8;
            }
        }
    }
    (nw, nh, dst)
}

fn find_donor_mic(root: &Path) -> Option<PathBuf> {
    let candidate = root.join(
        "work/acr/mods/selected_stages/legacy/acr/Content/Environments/WrcgDePanzerplatte/Materials/MI_WrcgRoadSimple.uasset",
    );
    if candidate.is_file() {
        return Some(candidate);
    }
    None
}

fn tile_coord_token(v: i32) -> String {
    if v < 0 {
        format!("M{}", -v)
    } else {
        format!("P{v}")
    }
}

fn build_terrain_tile_static_mesh(
    tile: &TerrainTile,
    package_path: &str,
    object_name: &str,
    mat_ref: &StaticMeshMaterialRef,
) -> StaticMeshAsset {
    let mut lod_builder = StaticMeshLodBuilder::new(1);
    for (&pos, &nrm) in tile.positions_cm.iter().zip(tile.normals.iter()) {
        let n = Vec3::from_array(nrm).normalize_or(Vec3::Z);
        let up = if n.z.abs() < 0.99 { Vec3::Z } else { Vec3::X };
        let tangent = up.cross(n).normalize_or(Vec3::X).to_array();
        // Planar world UV at 4m tiling (400 cm per UV tile)
        let uv0 = [pos[0] / 400.0, pos[1] / 400.0];
        lod_builder.add_vertex(pos, n.to_array(), tangent, uv0);
    }
    for tri in tile.indices.as_chunks::<3>().0 {
        lod_builder.add_triangle(tri[0], tri[1], tri[2]);
    }
    let lod = lod_builder.build();
    let b = &lod.bounds;
    let body_setup = BodySetupAggGeom {
        box_elems: vec![KBoxElem {
            center: b.origin,
            rotation: [0.0, 0.0, 0.0],
            x: (b.box_extent[0] * 2.0).max(1.0) as f32,
            y: (b.box_extent[1] * 2.0).max(1.0) as f32,
            z: (b.box_extent[2] * 2.0).max(1.0) as f32,
        }],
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

fn add_grouped_collision_meshes(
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

fn build_and_write_baked_data(
    wrcg_stage_dir: &Path,
    terrain_arrays: Option<&BTreeMap<String, NpyArray>>,
    route: &[RoutePoint],
    shift_m: [f32; 3],
    stage_cfg: &StageBuildConfig,
    env_dir: &Path,
    env_ue_base: &str,
) -> Result<(usize, usize)> {
    let region_hint = stage_cfg
        .weather_row
        .as_deref()
        .unwrap_or(&stage_cfg.wrcg_level);
    let region = AcrRegion::from_stage_hint(region_hint);
    let mut builder = BakedCollisionBuilder::with_region(region);
    if !route.is_empty() {
        builder.set_route_vertex_colors(
            route,
            VertexColorMaskConfig {
                shift_m,
                ..Default::default()
            },
        );
        builder.add_route_spline(
            "None",
            "CenterSpline",
            route,
            shift_m,
            SplineBuildSpec::default(),
        );
    }

    if let Some(arrays) = terrain_arrays {
        collect_terrain_collision_meshes(&mut builder, arrays, &stage_cfg.name, shift_m, region)?;
    }
    collect_prm_collision_meshes(
        &mut builder,
        &wrcg_stage_dir.join("collision_all_prm.npz"),
        &stage_cfg.name,
        shift_m,
        region,
    )?;
    collect_extra_collision_meshes(
        &mut builder,
        &wrcg_stage_dir.join("collision_extra.npz"),
        &stage_cfg.name,
        shift_m,
        region,
    )?;

    let baked = builder.build();
    let mesh_count = baked.meshes.len();
    let tri_count = baked.total_triangles();

    if mesh_count > 0 {
        let obj_name = format!("DA_{}BakedData", stage_cfg.name);
        let pkg_path = format!("{env_ue_base}/DataAssets/{obj_name}");
        let level_pkg = format!("/Game/Levels/{}", stage_cfg.name);
        let uasset_path = env_dir
            .join("DataAssets")
            .join(format!("{obj_name}.uasset"));
        baked.write_package(
            &uasset_path,
            &pkg_path,
            &obj_name,
            &level_pkg,
            &stage_cfg.name,
        )?;
    }

    Ok((mesh_count, tri_count))
}

fn load_veg_instances_json(
    veg_json: &Path,
    shift_m: [f32; 3],
    grouped: &mut BTreeMap<(String, i32), Vec<[f64; 16]>>,
) -> Result<()> {
    let file = fs::File::open(veg_json)?;
    let reader = BufReader::with_capacity(256 * 1024, file);
    let parsed: VegInstancesFile = serde_json::from_reader(reader)
        .with_context(|| format!("Failed to parse {}", veg_json.display()))?;
    for inst in parsed.instances {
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
        grouped
            .entry((inst.species, inst.mesh))
            .or_default()
            .push(mat);
    }
    Ok(())
}

fn generate_fallback_groundcover_instances(
    grid: &[f32],
    w: usize,
    h: usize,
    route: &[RoutePoint],
    shift_m: [f32; 3],
) -> Vec<[f64; 16]> {
    let mut route_mask = vec![false; w * h];
    for p in route {
        let gx = f32::midpoint(p.pos.x as f32, 2048.0).round() as isize;
        let gy = f32::midpoint(p.pos.y as f32, 2048.0).round() as isize;
        if gx >= 0 && (gx as usize) < w && gy >= 0 && (gy as usize) < h {
            route_mask[gy as usize * w + gx as usize] = true;
        }
    }
    let dist = edt_2d_exact(&route_mask, w, h, 2.0);
    let gc = generate_groundcover(
        &GroundcoverGrid {
            heights: grid,
            road_dist_m: &dist,
            route_dist_m: &dist,
            width: w,
            height: h,
            origin_xy: [-2048.0, -2048.0],
            cell_m: 2.0,
        },
        &GroundcoverSpec {
            species: "groundcover",
            min_road_clear_m: 6.0,
            max_route_dist_m: 60.0,
            density_prob: 0.05,
            max_instances: 20_000,
        },
    );
    gc.into_iter()
        .map(|inst| {
            let x_cm = (f64::from(inst.x) - f64::from(shift_m[0])) * 100.0;
            let y_cm = -(f64::from(inst.y) - f64::from(shift_m[1])) * 100.0;
            let z_cm = (f64::from(inst.z) - f64::from(shift_m[2])) * 100.0;
            let (s, c) = (-f64::from(inst.yaw_deg)).to_radians().sin_cos();
            let sc = f64::from(inst.scale);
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
                x_cm,
                y_cm,
                z_cm,
                1.0,
            ]
        })
        .collect()
}

fn build_hism_clusters(
    wrcg_stage_dir: &Path,
    h2_grid: Option<&(Vec<f32>, usize, usize)>,
    route: &[RoutePoint],
    shift_m: [f32; 3],
) -> Result<Vec<CookedHismGroup>> {
    let mut grouped: BTreeMap<(String, i32), Vec<[f64; 16]>> = BTreeMap::new();

    let veg_json = wrcg_stage_dir.join("vegetation").join("instances.json");
    if veg_json.is_file() {
        load_veg_instances_json(&veg_json, shift_m, &mut grouped)?;
    } else if let Some((grid, w, h)) = h2_grid
        && !route.is_empty()
    {
        let mats = generate_fallback_groundcover_instances(grid, *w, *h, route, shift_m);
        if !mats.is_empty() {
            grouped.insert(("groundcover".to_string(), 0), mats);
        }
    }

    let entries: Vec<HismRawGroup> = grouped.into_iter().collect();
    let builder = HismClusterBuilder::default();
    let default_bounds = MeshBounds::new([0.0, 0.0, 150.0], [120.0, 120.0, 180.0], 250.0);

    let cooked: Vec<CookedHismGroup> = entries
        .into_par_iter()
        .map(|((species, mesh_index), mats)| {
            let built = builder.build(&mats, default_bounds);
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
        .collect();

    Ok(cooked)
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

    let output = Command::new(&retoc)
        .args(["to-zen", "--version", "UE5_6"])
        .arg(legacy_root)
        .arg(&raw_utoc)
        .output()
        .with_context(|| format!("Failed to invoke {}", retoc.display()))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        bail!(
            "retoc to-zen failed (exit {:?}):\nstdout: {stdout}\nstderr: {stderr}",
            output.status.code()
        );
    }

    // Pure-Rust lossless Zlib compression (preserves uncompressed bootstrap blocks for UE 5.6!)
    compress_container(&raw_utoc, &final_utoc, 6)?;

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
    let nc = root.join("work").join("acr").join("native-compat");
    if let Ok(entries) = fs::read_dir(&nc) {
        for entry in entries.flatten() {
            let cand = entry
                .path()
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

fn foliage_mesh_for_species(species: &str, mesh_idx: i32) -> (&'static str, &'static str) {
    let lower = species.to_ascii_lowercase();
    let variant = (mesh_idx.unsigned_abs() % 3) + 1;
    if lower.contains("pine") || lower.contains("spruce") || lower.contains("conifer") {
        match variant {
            1 => (
                "/Game/Foliage/Trees/AleppoPine/SM_AleppoPine01",
                "SM_AleppoPine01",
            ),
            2 => (
                "/Game/Foliage/Trees/AleppoPine/SM_AleppoPine02",
                "SM_AleppoPine02",
            ),
            _ => (
                "/Game/Foliage/Trees/AleppoPine/SM_AleppoPine03",
                "SM_AleppoPine03",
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
    } else if lower.contains("shrub") || lower.contains("bush") || lower.contains("groundcover") {
        (
            "/Game/Foliage/Trees/Boxthorn/SM_Boxthorn01",
            "SM_Boxthorn01",
        )
    } else {
        match variant {
            1 => ("/Game/Foliage/Trees/Oak/SM_Oak01", "SM_Oak01"),
            2 => ("/Game/Foliage/Trees/Oak/SM_Oak02", "SM_Oak02"),
            _ => ("/Game/Foliage/Trees/Oak/SM_Oak03", "SM_Oak03"),
        }
    }
}

fn compose_stage_level(input: &LevelCompositionInput<'_>) -> Result<usize> {
    let Some(donor_umap) = find_donor_umap(input.root) else {
        return Ok(0);
    };

    let mut umap = UmapBuilder::open_donor(&donor_umap)?;
    let target_pkg = format!("/Game/Levels/{}", input.stage_name);
    umap.set_target_package(&target_pkg, input.stage_name);

    let mut actors_added = 0usize;

    // 1. Add terrain tile StaticMeshActors
    for tile in input.baked_tiles {
        let tx_tok = tile_coord_token(tile.tile_x);
        let ty_tok = tile_coord_token(tile.tile_y);
        let mesh_name = format!("SM_{}Terrain_{tx_tok}_{ty_tok}", input.stage_name);
        let mesh_pkg = format!("{}/Meshes/{mesh_name}", input.env_ue_base);
        let actor_name = format!("WrcgTerrain_{tx_tok}_{ty_tok}");

        let mut spec = StaticMeshActorSpec::new(actor_name, mesh_pkg, mesh_name);
        if input.has_terrain_mat {
            spec.override_materials.push((
                input.terrain_mat_pkg.to_string(),
                input.terrain_mat_obj.to_string(),
            ));
        }
        umap.add_static_mesh_actor(&spec, input.usmap)?;
        actors_added += 1;
    }

    // 2. Add native .PRM road & spline-skinner StaticMeshActors
    for (actor_name, mesh_pkg, mesh_name) in input.prm_actors {
        let mut spec = StaticMeshActorSpec::new(actor_name, mesh_pkg, mesh_name);
        if input.has_terrain_mat {
            spec.override_materials.push((
                input.terrain_mat_pkg.to_string(),
                input.terrain_mat_obj.to_string(),
            ));
        }
        umap.add_static_mesh_actor(&spec, input.usmap)?;
        actors_added += 1;
    }

    // 3. Add vegetation HISM actors with Rayon-built KD-tree & ClusterTree binaries
    for group in input.hism_groups {
        if group.built.sorted_matrices.is_empty() {
            continue;
        }
        let (mesh_pkg, mesh_obj) = foliage_mesh_for_species(&group.species, group.mesh_index);
        let clean_key: String = group
            .key
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let spec = HismActorSpec {
            actor_name: format!("WrcgVeg_{clean_key}"),
            component_name: format!("HISM_{clean_key}"),
            mesh_package_path: mesh_pkg.to_string(),
            mesh_asset_name: mesh_obj.to_string(),
            override_materials: Vec::new(),
            sorted_instances: group.built.sorted_instances.clone(),
            instance_reorder_table: group.built.instance_reorder_table.clone(),
            num_built_instances: group.built.sorted_matrices.len() as i32,
            instance_count_to_render: group.built.sorted_matrices.len() as i32,
            occlusion_layer_num_nodes: group.built.occlusion_layer_num_nodes as i32,
            built_instance_bounds_min: group.built.built_instance_bounds_min,
            built_instance_bounds_max: group.built.built_instance_bounds_max,
            mesh_bounds_origin: [0.0, 0.0, 150.0],
            mesh_bounds_extent: [120.0, 120.0, 180.0],
            mesh_bounds_radius: 250.0,
            start_cull_distance: 25_000,
            end_cull_distance: 65_000,
            hism_extras: group.extras_bytes.clone(),
        };
        umap.add_hism_actor(&spec, input.usmap)?;
        actors_added += 1;
    }

    let level_out = input
        .content_root
        .join("Levels")
        .join(format!("{}.umap", input.stage_name));
    umap.write_to_files(&level_out)?;
    Ok(actors_added)
}

fn cook_stage_prm_meshes(
    root: &Path,
    stage_cfg: &StageBuildConfig,
    shift_m: [f32; 3],
    env_dir: &Path,
    env_ue_base: &str,
    mat_pkg: &str,
    mat_obj: &str,
) -> Result<Vec<(String, String, String)>> {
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
    };

    let cooked: Vec<(String, String, String)> = prm_files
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
) -> Option<(String, String, String)> {
    let raw = fs::read(prm_path).ok()?;
    let prm = read_prm(&raw).ok()?;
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
                &xf,
                &sub.positions,
                &sub.normals,
                &uvs,
                &sub.indices,
                shift_m,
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
    let b = &lod.bounds;
    let body_setup = BodySetupAggGeom {
        box_elems: vec![KBoxElem {
            center: b.origin,
            rotation: [0.0, 0.0, 0.0],
            x: (b.box_extent[0] * 2.0).max(1.0) as f32,
            y: (b.box_extent[1] * 2.0).max(1.0) as f32,
            z: (b.box_extent[2] * 2.0).max(1.0) as f32,
        }],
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
    Some((actor_name, pkg_path, mesh_name))
}

fn lod_builder_add_prm_submesh(
    lod_builder: &mut StaticMeshLodBuilder,
    xf: &glam::Mat4,
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
    shift_m: [f32; 3],
) -> usize {
    let mut base_idx = None;
    for (i, &p) in positions.iter().enumerate() {
        let wp = xf.transform_point3(Vec3::from_array(p));
        let ue_pos = [
            (wp.x - shift_m[0]) * 100.0,
            -(wp.y - shift_m[1]) * 100.0,
            (wp.z - shift_m[2]) * 100.0,
        ];
        let raw_n = normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
        let wn = xf.transform_vector3(Vec3::from_array(raw_n));
        let ue_n = Vec3::new(wn.x, -wn.y, wn.z).normalize_or(Vec3::Z);
        let up = if ue_n.z.abs() < 0.99 {
            Vec3::Z
        } else {
            Vec3::X
        };
        let tangent = up.cross(ue_n).normalize_or(Vec3::X).to_array();
        let uv0 = uvs.get(i).copied().unwrap_or([0.0, 0.0]);
        let idx = lod_builder.add_vertex(ue_pos, ue_n.to_array(), tangent, uv0);
        if base_idx.is_none() {
            base_idx = Some(idx);
        }
    }
    let Some(base) = base_idx else {
        return 0;
    };
    let nverts = positions.len() as u32;
    let mut tris = 0usize;
    for tri in indices.as_chunks::<3>().0 {
        if tri[0] < nverts && tri[1] < nverts && tri[2] < nverts {
            // Flip winding for Y-negation det = -1
            lod_builder.add_triangle(base + tri[0], base + tri[2], base + tri[1]);
            tris += 1;
        }
    }
    tris
}

fn install_packed_triplet(utoc_src: &Path, profile_paks_dir: &Path) -> Result<()> {
    fs::create_dir_all(profile_paks_dir)?;
    for ext in ["utoc", "ucas", "pak"] {
        let src = utoc_src.with_extension(ext);
        if src.is_file()
            && let Some(fname) = src.file_name()
        {
            let dst = profile_paks_dir.join(fname);
            let tmp = dst.with_extension(format!("{ext}.tmp"));
            fs::copy(&src, &tmp)?;
            fs::rename(&tmp, &dst)?;
        }
    }
    Ok(())
}
