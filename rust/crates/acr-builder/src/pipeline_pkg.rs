//! Standalone direct-from-`.PKG` WRCG ingestion helpers for `pipeline.rs`.
//!
//! Enables cooking ANY WRC Generations stage (such as `GB_WALESGB` Hafren) directly from
//! `WIN32/PKG/CHUNK_*` archives via `wrcg_formats::stage_extract::extract_stage_from_wrcg`
//! with ZERO Python, ZERO `.npy`/`.npz` staging, and ZERO pre-extracted `work/wrcg/<slug>/` dir.

use anyhow::{Context, Result, bail};
use glam::{DVec3, Mat4, Vec3};
use rayon::prelude::*;
use stage_core::StageBuildConfig;
use stage_core::places::place_for_location;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use ue_asset::material::{
    ServiceParkTerrainCloneRequest, TerrainPbrLayerSpec, TextureCloneRequest,
    encode_service_park_terrain_vc_bgra_with_macro,
};
use ue_asset::pbr::{IorChannelLayout, SurfaceClass, transcode_ior_to_orm_rgba_with_hint};
use ue_asset::static_mesh::{
    BodySetupAggGeom, MaterialImportClass, StaticMeshAsset, StaticMeshLodBuilder,
    StaticMeshMaterialRef,
};
use ue_asset::texture2d::{
    MipStorage, PixelFormat, TC_EDITOR_ICON, TEXTUREGROUP_UI, Texture2DAsset, Texture2DMip,
    build_bc1_mip_chain, encode_rgba_to_bc1, encode_rgba_to_bc3_with_source_alpha,
};
use ue_asset::umap::BakedDmLightingSpec;
use ue_asset::volume_texture::VolumeTextureAsset;
use wrcg_formats::WrcgFs;
use wrcg_formats::inventory::{
    DEFAULT_LOADING_PTX_PATH, WrcgStageEntry, WrcgStageSurface, discover_wrcg_stages,
    resolve_rally_logo_ptx_path, resolve_stage_loading_ptx_path,
};
use wrcg_formats::material::WrcgMaterialClass;
use wrcg_formats::p3d::{P3dRenderSection, read_p3d};
use wrcg_formats::plm::{PlmTerrainLayer, PlmVegetationType};
use wrcg_formats::prm::{PrmFile, PrmSubmesh};
use wrcg_formats::ptx::{PtxFormat, PtxTexture, decode_surface_rgba8, read_ptx};
use wrcg_formats::route::RoutePoint;
use wrcg_formats::stage_extract::{
    ExtractedPbrMaterial, ExtractedPrmAsset, ExtractedPropAsset, PlacedPropInstance, PrmSourceKind,
    PropSimpleCollider, StageSourceIr, TextureRole, extract_prop_world_collision_meshes,
    load_flora_p3d_asset_with_pkg,
};
use wrcg_formats::terrain_extract::{
    DecodedTerrainLayerTexture, ExtractedTerrain, PWS_COLOR_DIM, PWS_SPLAT_DIM,
    load_terrain_layer_normal_textures, load_terrain_layer_textures,
};

use crate::bakeddata::{
    AcrRegion, BakedCollisionBuilder, SimpleBoxCollider, SimpleCapsuleCollider,
    wrcg_surface_to_regional_physmat,
};
use crate::crowd_07::PropObstacleObb;
use crate::dm_gi_bake::{BakedDmGiOutput, DmBiomeLightingPreset};
use crate::foliage_07::{
    ARID_TUFT_SPECIES, DEFAULT_TREE_TRUNK_RADIUS_M, FoliageInstance, FoliageRegion,
    GROUNDCOVER_STONE_MIN_NORMAL_Z, GROUNDCOVER_STONE_ROAD_CLEAR_M, LOW_SCRUB_SPECIES,
    MIN_PWS_SHRUB_SCALE, NATIVE_FLORA_SPECIES_PREFIX, RoadClearanceField,
    SPLAT_GRASS_NON_MED_GRAVEL_FOOTPRINT_SHARE, SPLAT_GRASS_ROAD_CLEAR_M, WINTER_SCRUB_SPECIES,
    allocate_tier_caps, compute_tree_root_seated_z, is_at_gravel_shoulder_elevation,
    is_exotic_native_flora_token, is_native_flora_species, is_native_flower_uri,
    is_shrub_or_herbaceous_species, is_stone_or_pebble_groundcover, native_flora_species_key,
    non_med_gravel_road_clear_m, pws_grass_species_def, regional_tree_mesh,
    snap_foliage_z_to_terrain_cm, snap_groundcover_z_to_terrain_cm, stock_tree_height_scale_factor,
    uses_non_med_gravel_shoulder_clearance,
};
use crate::pipeline::{
    CookedTextureInfo, ExtraSection0Shoulder, MAX_REENCODED_DIFFUSE_DIM, PlacedActorEntry,
    PrmSubmeshTransform, RoadSimpleCookedSlot, TwoSectionTerrainMeshInput,
    add_grouped_collision_meshes, build_terrain_tile_static_mesh,
    build_two_section_terrain_tile_static_mesh, classify_ptx_surface_cooking,
    cook_non_orm_ptx_mips, has_meaningful_alpha_cutout, lod_builder_add_prm_submesh,
    terrain_tile_origin_cm, tile_coord_token, tone_rgba8_rgb,
};
use crate::pipeline_07::{
    downsample_rgba8_to_max_dim, transcode_ior_ptx_to_orm_mips, write_orm_texture_asset,
};
use crate::prop_cook::{
    AlphaCoverageStats, CachedMaterialSpec, CookedNativeFloraMesh, CookedTextureLookup,
    DonorArchetype, DonorClonerPool, NativeFloraCookCaches, NativeFloraMeshBuildCtx,
    PbrMaterialCache, classify_foliage_hism_species_key,
    classify_native_flora_material_archetype_with_alpha, cook_native_flora_mesh_asset,
    filter_native_flora_extra_lods, has_any_token, is_foliage_hism_prop,
    is_foliage_or_plant_material_hint, is_static_curb_block_prop, merged_alpha_diffuse_key,
    normalize_vpath_key, plan_terrain_tile_albedo_resolutions, probe_ptx_alpha_coverage,
    sanitize_ue_asset_token, subsurface_texture_key, ue_rotator_deg_to_mat3,
    wrcg_transform_to_ue_trs,
};
use crate::road_bake::{
    PrmTriZone, RoadBakeScene, RoadBakeSceneInput, RoadSurfaceClass, Section1RoadTri,
    WALL_CURB_TARMAC_EDGE_RADIUS_M, WallCurbProximityGrid, build_planar_road_simple_orm_strip,
    classify_prm_tri_zones_coherent, is_elevated_road_height,
    stitch_road_simple_single_variant_bands,
};
use crate::terrain::{
    AdaptiveTerrainBakeInput, PrmJunctionConformer, RoadShoulderConformer, TILE_SIZE_M,
    TerrainSurfaceSampler, TerrainTile, WorldTri, asset_route_proximity_m,
    bake_terrain_tiles_adaptive_05m, bake_terrain_tiles_with_conformer, build_bc5_normal_mip_chain,
    build_distant_horizon_skirt_tile, build_flat_normal_bc5, build_neutral_macro_mask_bc1,
    conform_terrain_with_conformer, downsample_normal_rgba8_to_max_dim, encode_bc4_block,
    linear_to_srgb, sample_pws_layer_weights_with_macro, select_gravel_verge_layer,
    select_layer_zero_source_layer, select_roadside_terrain_layer, select_tile_top4_layers,
    srgb_to_linear, terrain_uses_pws_layer_zero, tile_touches_road_geometry,
};

/// Resolve a `StageBuildConfig` from `custom/data/stage_builds/<slug>.json`, or auto-discover it
/// directly from WRC Generations' `.CFG` inventory (`wrcg_formats::inventory::discover_wrcg_stages`),
/// falling back to direct level tokens (e.g. `"GB_WALESGB"`, `"GB_WALESGB/SS1"`, `"gb_ss1"`, `"hafren"`).
pub(crate) fn resolve_stage_config_or_direct(
    root: &Path,
    wrcg_fs: &WrcgFs,
    slug: &str,
) -> Result<StageBuildConfig> {
    let cfg_path = root
        .join("custom")
        .join("data")
        .join("stage_builds")
        .join(format!("{slug}.json"));
    if cfg_path.is_file() {
        return StageBuildConfig::load(&cfg_path);
    }

    let trimmed = slug.trim();
    if trimmed.is_empty() {
        bail!("Stage slug must not be empty");
    }

    if let Ok(entries) = discover_wrcg_stages(wrcg_fs)
        && let Some(entry) = find_inventory_entry(&entries, trimmed)
    {
        return Ok(stage_config_from_inventory_entry(entry));
    }

    let (level_folder, spline_hint, display_name) = parse_direct_stage_token(trimmed);
    let place = place_for_location(&level_folder);
    let is_winter = level_folder.starts_with("SE")
        || level_folder.starts_with("NO_")
        || level_folder.starts_with("MC_");

    let clean_slug: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();

    Ok(synthesize_stage_config(SynthesizedStageSeed {
        slug: clean_slug,
        name: display_name,
        wrcg_level: level_folder,
        stage_id: spline_hint,
        stage_name: trimmed.to_string(),
        start_lat_lon: [place.lat, place.lon],
        weather_row: place.weather_row.to_string(),
        acr_surface: if is_winter { "snow" } else { "gravel" }.to_string(),
    }))
}

fn find_inventory_entry<'a>(
    entries: &'a [WrcgStageEntry],
    token: &str,
) -> Option<&'a WrcgStageEntry> {
    let q = token.trim();
    entries
        .iter()
        .find(|e| e.slug.eq_ignore_ascii_case(q) || e.stage_id.eq_ignore_ascii_case(q))
        .or_else(|| {
            entries.iter().find(|e| {
                e.display_name.eq_ignore_ascii_case(q)
                    || (e.level_folder.eq_ignore_ascii_case(q) && !e.is_reverse)
            })
        })
        .or_else(|| {
            entries
                .iter()
                .find(|e| e.level_folder.eq_ignore_ascii_case(q))
        })
}

fn stage_config_from_inventory_entry(entry: &WrcgStageEntry) -> StageBuildConfig {
    let place = place_for_location(&entry.level_folder);
    let surface = match entry.surface {
        WrcgStageSurface::Snow => "snow",
        WrcgStageSurface::Tarmac => "tarmac",
        WrcgStageSurface::Gravel => "gravel",
    };
    let ue_name = format!(
        "Wrcg{}{}",
        pascal_case_token(&entry.country_code),
        pascal_case_token(&entry.display_name)
    );
    let spline_hint = if entry.stage_tag.is_empty() {
        None
    } else {
        Some(entry.stage_tag.clone())
    };
    synthesize_stage_config(SynthesizedStageSeed {
        slug: entry.slug.clone(),
        name: ue_name,
        wrcg_level: entry.level_folder.clone(),
        stage_id: spline_hint,
        stage_name: entry.display_name.clone(),
        start_lat_lon: [place.lat, place.lon],
        weather_row: place.weather_row.to_string(),
        acr_surface: surface.to_string(),
    })
}

struct SynthesizedStageSeed {
    slug: String,
    name: String,
    wrcg_level: String,
    stage_id: Option<String>,
    stage_name: String,
    start_lat_lon: [f64; 2],
    weather_row: String,
    acr_surface: String,
}

fn synthesize_stage_config(seed: SynthesizedStageSeed) -> StageBuildConfig {
    StageBuildConfig {
        slug: seed.slug,
        name: seed.name,
        wrcg_level: seed.wrcg_level,
        stage_id: seed.stage_id,
        kind: "spline".to_string(),
        anchor: "route_centre".to_string(),
        track_name: None,
        variant_row: None,
        stage_name: Some(seed.stage_name),
        short_name: None,
        start_lat_lon: Some(seed.start_lat_lon),
        weather_row: Some(seed.weather_row),
        weather_distribution: None,
        air_temperature_c: None,
        acr_surface: Some(seed.acr_surface),
        car_setup: None,
        tyres: None,
        tyre_degradation: None,
        location: None,
        road_width_m: None,
        road_roughness: None,
        road_albedo: None,
        road_tile_resolution: None,
        pre_start_m: None,
        vegetation: Some(true),
        props: None,
        decals: Some(true),
        start_marshal: Some(true),
        finish_marshal: Some(true),
        crowd: Some(true),
        crowd_tag: None,
        startends_stage: None,
        ground_cover: Some(true),
        rvt: Some(true),
        replay_cameras: Some(true),
        lamp_lights: Some(true),
        skids: Some(true),
        tyre_marks: Some(true),
        skinned_meshes: true,
        route_clearance: true,
        route_clearance_keep_paths: Vec::new(),
        terrain_far_grades: Vec::new(),
        sky: None,
        export: None,
        extra: BTreeMap::new(),
    }
}

fn parse_direct_stage_token(token: &str) -> (String, Option<String>, String) {
    let upper = token.to_ascii_uppercase();
    if let Some((lvl, sp)) = upper.split_once('/') {
        let name = format!("Wrcg{}", pascal_case_token(lvl));
        return (lvl.to_string(), Some(sp.to_string()), name);
    }
    if upper == "HAFREN" || upper == "GB_SS1" || upper == "GB_WALESGB" {
        return (
            "GB_WALESGB".to_string(),
            Some("ES_TrackSpline".to_string()),
            "WrcgGbHafren".to_string(),
        );
    }
    if upper == "PANZERPLATTE" {
        return (
            "SSS_DE_PANZERPLATTE".to_string(),
            Some("SS1_TrackSpline".to_string()),
            "WrcgDePanzerplatte".to_string(),
        );
    }
    let name = format!("Wrcg{}", pascal_case_token(&upper));
    (upper, None, name)
}

fn pascal_case_token(s: &str) -> String {
    s.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => {
                    let mut out = first.to_ascii_uppercase().to_string();
                    out.push_str(&chars.as_str().to_ascii_lowercase());
                    out
                }
            }
        })
        .collect()
}

fn record_texture_uri_key(
    uri: Option<&str>,
    vpaths: &mut HashSet<String>,
    stems: &mut HashSet<String>,
) {
    let Some(u) = uri else {
        return;
    };
    let key = normalize_vpath_key(u);
    if key.is_empty() {
        return;
    }
    if let Some(stem) = Path::new(&key).file_stem().and_then(|s| s.to_str()) {
        stems.insert(sanitize_ue_asset_token(stem).to_ascii_uppercase());
    }
    vpaths.insert(key);
}

struct ReferencedIrTextures {
    vpaths: HashSet<String>,
    stems: HashSet<String>,
    /// Unique `(diffuse_uri, alpha_uri)` pairs for materials carrying a separate Houdini `AlphaMap`.
    alpha_pairs: BTreeMap<String, (String, String)>,
    /// Diffuse URIs for alpha-tested prop plant/hedge materials requiring warmed `*_SS` textures.
    ss_diffs: BTreeSet<String>,
    /// Diffuse URIs for non-alpha-tested prop plant hints that need alpha-coverage probing for `*_SS`.
    probe_ss_diffs: BTreeSet<String>,
}

fn record_extracted_mat_textures(mat: &ExtractedPbrMaterial, out: &mut ReferencedIrTextures) {
    let diff = mat.diffuse_map.as_deref().filter(|u| !u.trim().is_empty());
    let alpha = mat.alpha_map.as_deref().filter(|u| !u.trim().is_empty());
    if let (Some(d), Some(a)) = (diff, alpha) {
        let key = normalize_vpath_key(&merged_alpha_diffuse_key(d, a));
        out.alpha_pairs
            .entry(key)
            .or_insert_with(|| (d.to_string(), a.to_string()));
    } else {
        record_texture_uri_key(diff, &mut out.vpaths, &mut out.stems);
    }
    record_texture_uri_key(mat.normal_map.as_deref(), &mut out.vpaths, &mut out.stems);
    record_texture_uri_key(mat.ior_map.as_deref(), &mut out.vpaths, &mut out.stems);
    record_texture_uri_key(mat.emissive_map.as_deref(), &mut out.vpaths, &mut out.stems);
}

fn collect_referenced_ir_texture_keys(
    ir: &StageSourceIr,
    decals_enabled: bool,
) -> ReferencedIrTextures {
    let mut out = ReferencedIrTextures {
        vpaths: HashSet::new(),
        stems: HashSet::new(),
        alpha_pairs: BTreeMap::new(),
        ss_diffs: BTreeSet::new(),
        probe_ss_diffs: BTreeSet::new(),
    };

    // 1. Non-foliage visual `.P3D` props
    let mut active_psis = BTreeSet::new();
    for inst in &ir.prop_instances {
        if !is_foliage_hism_prop(&inst.node_name, &inst.psi_path) {
            active_psis.insert(inst.psi_path.as_str());
        }
    }
    for psi in active_psis {
        if let Some(asset) = ir.prop_catalog.get(psi) {
            for mat in asset
                .materials_by_pma
                .values()
                .chain(asset.materials_by_node.values())
            {
                record_extracted_mat_textures(mat, &mut out);
                if is_foliage_or_plant_material_hint(mat)
                    && let Some(d) = mat.diffuse_map.as_deref().filter(|u| !u.trim().is_empty())
                {
                    if mat.alpha_tested {
                        out.ss_diffs.insert(d.to_string());
                    } else {
                        out.probe_ss_diffs.insert(d.to_string());
                    }
                }
            }
        }
    }

    // 2. Active `.PLM` road/shoulder decals
    if decals_enabled {
        for decal in &ir.decals {
            if decal.opacity < 0.02 || decal.material.diffuse_map.is_none() {
                continue;
            }
            record_extracted_mat_textures(&decal.material, &mut out);
        }
    }

    // 3. Selected `.PRM` road material slots (`PROCEDURALROAD.PMA` winner only) plus all
    // external `.PMA` textures (diffuse+alpha, normal, IOR, emissive) for `SplineSkinned` PRMs.
    for asset in &ir.prm_assets {
        let count = asset.prm.materials.len().max(asset.materials.len());
        for mat_idx in 0..count {
            let prm_mat = asset.prm.materials.get(mat_idx);
            let extracted = asset.materials.get(mat_idx);
            let is_proc = prm_mat.is_some_and(wrcg_formats::prm::PrmMaterial::is_procedural_road);
            if !is_proc && let Some(ext) = extracted {
                record_extracted_mat_textures(ext, &mut out);
            }
            let (diff, nrm, orm) = select_prm_texture_uris(prm_mat, extracted, is_proc);
            record_texture_uri_key(diff, &mut out.vpaths, &mut out.stems);
            record_texture_uri_key(nrm, &mut out.vpaths, &mut out.stems);
            record_texture_uri_key(orm, &mut out.vpaths, &mut out.stems);
            if is_proc
                && let Some(pm) = prm_mat
                && prm_material_has_world_space_paving_submesh(asset, mat_idx, pm)
            {
                record_texture_uri_key(pm.world_diffuse_map(), &mut out.vpaths, &mut out.stems);
                record_texture_uri_key(pm.world_normal_map(), &mut out.vpaths, &mut out.stems);
                record_texture_uri_key(pm.world_ior_map(), &mut out.vpaths, &mut out.stems);
            }
        }
    }

    // 4. Active `.PLM` Cloth fences (`DE_FENCE` yellow safety mesh & `TAPE_STRIPED` rally tape)
    for fence in &ir.cloth_fences {
        if let Some(ref mat) = fence.material {
            record_extracted_mat_textures(mat, &mut out);
        }
    }

    out
}

/// Bundled inputs for cooking active `.PTX` textures directly from `WrcgFs` / `.PKG` archives.
pub(crate) struct IrTextureCookInput<'a> {
    pub pool: &'a rayon::ThreadPool,
    pub wrcg_fs: &'a WrcgFs,
    pub ir: &'a StageSourceIr,
    pub tex_out_dir: &'a Path,
    pub tex_ue_base: &'a str,
    pub is_snow: bool,
    pub decals_enabled: bool,
    pub road_albedo: f32,
    pub terrain_mean_linear_rgb: Option<[f32; 3]>,
}

/// Cook `.PTX` textures referenced by active non-foliage props, decals, and `.PRM` road slots
/// directly from `WrcgFs` / `.PKG` archives into UE 5.6 `Texture2DAsset`s (including in-memory
/// `_IOR` -> Linear ORM `_L` BC1 transcoding, `DiffuseMap`+`AlphaMap` -> `PF_DXT5` merging, and
/// non-BC5 normal -> `PF_BC5` re-encoding, ZERO `PF_B8G8R8A8`).
fn reclassify_misfiled_diffuse_role(vpath: &str) -> TextureRole {
    let fname = Path::new(vpath)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(vpath)
        .to_ascii_uppercase();
    if fname.contains("_NRM") || fname.contains("_NORMAL") {
        TextureRole::Normal
    } else if fname.contains("_IOR") {
        TextureRole::StructureIor
    } else {
        TextureRole::Diffuse
    }
}

fn collect_ir_texture_work_items(
    ir: &StageSourceIr,
    needed: &ReferencedIrTextures,
) -> Vec<(TextureRole, String)> {
    let filter_active = !needed.vpaths.is_empty() || !needed.alpha_pairs.is_empty();
    let mut work_items: Vec<(TextureRole, String)> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for role in [
        TextureRole::Normal,
        TextureRole::StructureIor,
        TextureRole::Diffuse,
        TextureRole::Emissive,
    ] {
        let Some(paths) = ir.textures_by_role.get(&role) else {
            continue;
        };
        for vpath in paths {
            if !seen.insert(vpath.to_ascii_uppercase()) {
                continue;
            }
            if filter_active {
                let norm = normalize_vpath_key(vpath);
                let stem_match = Path::new(&norm)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| {
                        needed
                            .stems
                            .contains(&sanitize_ue_asset_token(s).to_ascii_uppercase())
                    });
                if !needed.vpaths.contains(&norm) && !stem_match {
                    continue;
                }
            }
            let effective_role = if role == TextureRole::Diffuse {
                reclassify_misfiled_diffuse_role(vpath)
            } else {
                role
            };
            work_items.push((effective_role, vpath.clone()));
        }
    }
    work_items
}

pub(crate) fn cook_ir_textures_from_pkg(
    input: &IrTextureCookInput<'_>,
) -> Result<Vec<CookedTextureInfo>> {
    fs::create_dir_all(input.tex_out_dir)?;
    let pkgs = input.wrcg_fs.open_pkg_collection().ok();
    let needed = collect_referenced_ir_texture_keys(input.ir, input.decals_enabled);
    let work_items = collect_ir_texture_work_items(input.ir, &needed);

    // Read raw `.PTX` bytes from cache/PKG sequentially (zero file-handle contention), then cook in parallel.
    let loaded: Vec<(TextureRole, String, Vec<u8>)> = work_items
        .into_iter()
        .filter_map(|(role, vpath)| {
            input
                .wrcg_fs
                .read_bytes_with_pkg(&vpath, pkgs.as_ref())
                .ok()
                .map(|bytes| (role, vpath, bytes))
        })
        .collect();

    let loaded_alpha: Vec<(String, Vec<u8>, String, Vec<u8>)> = needed
        .alpha_pairs
        .into_values()
        .filter_map(|(diff_vp, alpha_vp)| {
            let diff_raw = input
                .wrcg_fs
                .read_bytes_with_pkg(&diff_vp, pkgs.as_ref())
                .ok()?;
            let alpha_raw = input
                .wrcg_fs
                .read_bytes_with_pkg(&alpha_vp, pkgs.as_ref())
                .ok()?;
            Some((diff_vp, diff_raw, alpha_vp, alpha_raw))
        })
        .collect();

    let raw_ss_items = load_prop_subsurface_items(
        input.wrcg_fs,
        pkgs.as_ref(),
        needed.ss_diffs,
        needed.probe_ss_diffs,
        &loaded,
        &loaded_alpha,
    );

    let warm_terrain_rgb = if input.is_snow {
        None
    } else {
        input.terrain_mean_linear_rgb
    };
    let ptx_opts = PtxCookOptions {
        tex_out_dir: input.tex_out_dir,
        tex_ue_base: input.tex_ue_base,
        is_snow: input.is_snow,
        road_albedo: input.road_albedo,
        terrain_mean_linear_rgb: warm_terrain_rgb,
        native_pebble_warm_rgb: None,
    };
    let stem_map = build_raw_ptx_stem_map(&loaded, &loaded_alpha, &raw_ss_items);
    let mut cooked: Vec<CookedTextureInfo> = input.pool.install(|| {
        loaded
            .par_iter()
            .filter_map(|(role, vpath, raw)| {
                let stem = stem_map
                    .get(&normalize_vpath_key(vpath))
                    .map(String::as_str);
                cook_ptx_bytes(*role, vpath, raw, &ptx_opts, stem).ok()
            })
            .collect()
    });
    cooked.extend(cook_alpha_diffuse_pairs_parallel(
        input.pool,
        &loaded_alpha,
        &ptx_opts,
        &stem_map,
    ));
    cooked.extend(input.pool.install(|| {
        raw_ss_items
            .par_iter()
            .filter_map(|(diff_vp, raw)| {
                let stem = stem_map
                    .get(&normalize_vpath_key(diff_vp))
                    .map(String::as_str);
                cook_warmed_subsurface_ptx_bytes(
                    diff_vp,
                    raw,
                    input.tex_out_dir,
                    input.tex_ue_base,
                    input.is_snow,
                    stem,
                )
                .ok()
            })
            .collect::<Vec<_>>()
    }));
    Ok(cooked)
}

fn load_prop_subsurface_items(
    wrcg_fs: &WrcgFs,
    pkgs: Option<&wrcg_formats::pkg::PkgCollection>,
    mut ss_diffs: BTreeSet<String>,
    probe_ss_diffs: BTreeSet<String>,
    loaded: &[(TextureRole, String, Vec<u8>)],
    loaded_alpha: &[(String, Vec<u8>, String, Vec<u8>)],
) -> Vec<(String, Vec<u8>)> {
    let mut alpha_cache: HashMap<String, Option<AlphaCoverageStats>> = HashMap::new();
    for vp in probe_ss_diffs {
        if !ss_diffs.contains(&vp)
            && probe_ptx_alpha_coverage(wrcg_fs, pkgs, &vp, &mut alpha_cache)
                .is_some_and(AlphaCoverageStats::has_meaningful_cutout)
        {
            ss_diffs.insert(vp);
        }
    }
    ss_diffs
        .into_iter()
        .filter_map(|diff_vp| {
            let cached = loaded
                .iter()
                .find(|(role, vp, _)| {
                    *role == TextureRole::Diffuse && vp.eq_ignore_ascii_case(&diff_vp)
                })
                .map(|(_, _, b)| b.clone())
                .or_else(|| {
                    loaded_alpha
                        .iter()
                        .find(|(vp, _, _, _)| vp.eq_ignore_ascii_case(&diff_vp))
                        .map(|(_, b, _, _)| b.clone())
                });
            let bytes = cached.or_else(|| wrcg_fs.read_bytes_with_pkg(&diff_vp, pkgs).ok())?;
            Some((diff_vp, bytes))
        })
        .collect()
}

struct PtxCookOptions<'a> {
    tex_out_dir: &'a Path,
    tex_ue_base: &'a str,
    is_snow: bool,
    road_albedo: f32,
    terrain_mean_linear_rgb: Option<[f32; 3]>,
    native_pebble_warm_rgb: Option<[f32; 3]>,
}

fn build_raw_ptx_stem_map(
    items: &[(TextureRole, String, Vec<u8>)],
    alpha_items: &[(String, Vec<u8>, String, Vec<u8>)],
    ss_items: &[(String, Vec<u8>)],
) -> HashMap<String, String> {
    build_disambiguated_ptx_stems(
        items
            .iter()
            .map(|(_, vp, _)| vp.as_str())
            .chain(
                alpha_items
                    .iter()
                    .map(|(diff_vp, _, _, _)| diff_vp.as_str()),
            )
            .chain(ss_items.iter().map(|(diff_vp, _)| diff_vp.as_str())),
    )
}

fn cook_alpha_diffuse_pairs_parallel(
    pool: &rayon::ThreadPool,
    loaded_alpha: &[(String, Vec<u8>, String, Vec<u8>)],
    opts: &PtxCookOptions<'_>,
    stem_map: &HashMap<String, String>,
) -> Vec<CookedTextureInfo> {
    if loaded_alpha.is_empty() {
        return Vec::new();
    }
    pool.install(|| {
        loaded_alpha
            .par_iter()
            .filter_map(|(diff_vp, diff_raw, alpha_vp, alpha_raw)| {
                let diff_stem_override = stem_map
                    .get(&normalize_vpath_key(diff_vp))
                    .map(String::as_str);
                cook_merged_alpha_diffuse_ptx_bytes(&MergedAlphaPtxInput {
                    diff_vpath: diff_vp,
                    diff_raw,
                    alpha_vpath: alpha_vp,
                    alpha_raw,
                    tex_out_dir: opts.tex_out_dir,
                    tex_ue_base: opts.tex_ue_base,
                    is_snow: opts.is_snow,
                    road_albedo: opts.road_albedo,
                    terrain_mean_linear_rgb: opts.terrain_mean_linear_rgb,
                    native_pebble_warm_rgb: opts.native_pebble_warm_rgb,
                    diff_stem_override,
                })
                .ok()
            })
            .collect()
    })
}

struct MergedAlphaPtxInput<'a> {
    diff_vpath: &'a str,
    diff_raw: &'a [u8],
    alpha_vpath: &'a str,
    alpha_raw: &'a [u8],
    tex_out_dir: &'a Path,
    tex_ue_base: &'a str,
    is_snow: bool,
    road_albedo: f32,
    terrain_mean_linear_rgb: Option<[f32; 3]>,
    native_pebble_warm_rgb: Option<[f32; 3]>,
    diff_stem_override: Option<&'a str>,
}

fn sanitize_ptx_stem(vpath: &str) -> String {
    let stem_raw = Path::new(vpath)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Texture");
    sanitize_ue_asset_token(stem_raw)
}

fn ptx_parent_dir_tokens(vpath: &str) -> Vec<String> {
    let normalized = vpath.replace('\\', "/");
    let mut parts = normalized.split('/').collect::<Vec<_>>();
    // Drop filename itself.
    let _ = parts.pop();
    parts
        .into_iter()
        .rev()
        .filter(|seg| {
            !seg.is_empty()
                && !seg.eq_ignore_ascii_case("TEXTURES")
                && !seg.eq_ignore_ascii_case("TEXTURE")
                && !seg.ends_with(':')
        })
        .map(sanitize_ue_asset_token)
        .filter(|tok| !tok.is_empty())
        .collect()
}

fn fnv1a_32_hex(key: &str) -> String {
    let mut hash: u32 = 0x811C_9DC5;
    for b in key.as_bytes() {
        hash ^= u32::from(*b);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    format!("{hash:08X}")
}

fn candidate_disambiguated_stem(base_stem: &str, rev_dirs: &[String], depth: usize) -> String {
    let take = depth.min(rev_dirs.len());
    if take == 0 {
        return base_stem.to_string();
    }
    let mut prefix: Vec<&str> = rev_dirs[..take].iter().map(String::as_str).collect();
    prefix.reverse();
    format!("{}_{base_stem}", prefix.join("_"))
}

/// Produce deterministic, collision-free UE5 texture stems (`T_<stem>`) for a `.PTX` batch.
///
/// Unambiguous stems keep `sanitize_ptx_stem(vpath)` unchanged; stems shared by >= 2 distinct
/// normalized vpaths prepend the shortest distinguishing parent directory tokens (skipping
/// `TEXTURES`/`TEXTURE`), with an 8-hex-digit FNV-1a suffix fallback if still colliding.
fn build_disambiguated_ptx_stems<'a>(
    vpaths: impl IntoIterator<Item = &'a str>,
) -> HashMap<String, String> {
    let mut unique: BTreeMap<String, &'a str> = BTreeMap::new();
    for vp in vpaths {
        unique.entry(normalize_vpath_key(vp)).or_insert(vp);
    }
    let mut groups: BTreeMap<String, Vec<(String, String, Vec<String>)>> = BTreeMap::new();
    for (norm_key, vp) in unique {
        let stem = sanitize_ptx_stem(vp);
        let group_key = stem.to_ascii_uppercase();
        let rev_dirs = ptx_parent_dir_tokens(vp);
        groups
            .entry(group_key)
            .or_default()
            .push((norm_key, stem, rev_dirs));
    }
    let mut out: HashMap<String, String> = HashMap::with_capacity(groups.len());
    let mut used_upper: HashSet<String> = HashSet::new();
    // Reserve unambiguous stems first so disambiguated names never shadow them.
    for items in groups.values() {
        if items.len() == 1 {
            let (norm_key, stem, _) = &items[0];
            used_upper.insert(stem.to_ascii_uppercase());
            out.insert(norm_key.clone(), stem.clone());
        }
    }
    for items in groups.values() {
        if items.len() < 2 {
            continue;
        }
        let max_depth = items
            .iter()
            .map(|(_, _, dirs)| dirs.len())
            .max()
            .unwrap_or(0);
        let mut depths = vec![1usize; items.len()];
        loop {
            let mut counts: HashMap<String, usize> = HashMap::new();
            let cands: Vec<String> = items
                .iter()
                .zip(depths.iter())
                .map(|((_, stem, dirs), &d)| candidate_disambiguated_stem(stem, dirs, d))
                .collect();
            for c in &cands {
                *counts.entry(c.to_ascii_uppercase()).or_insert(0) += 1;
            }
            let mut progressed = false;
            for (idx, c) in cands.iter().enumerate() {
                let cu = c.to_ascii_uppercase();
                let collides =
                    counts.get(&cu).copied().unwrap_or(0) > 1 || used_upper.contains(&cu);
                if collides && depths[idx] < items[idx].2.len() && depths[idx] < max_depth {
                    depths[idx] += 1;
                    progressed = true;
                }
            }
            if !progressed {
                for (idx, (norm_key, _, _)) in items.iter().enumerate() {
                    let mut final_stem = cands[idx].clone();
                    if used_upper.contains(&final_stem.to_ascii_uppercase()) {
                        let hash = fnv1a_32_hex(norm_key);
                        final_stem = format!("{final_stem}_{hash}");
                    }
                    used_upper.insert(final_stem.to_ascii_uppercase());
                    out.insert(norm_key.clone(), final_stem);
                }
                break;
            }
        }
    }
    out
}

fn merged_alpha_object_name(
    diff_vpath: &str,
    alpha_vpath: &str,
    diff_stem_override: Option<&str>,
) -> String {
    let raw_diff_stem = sanitize_ptx_stem(diff_vpath);
    let diff_stem = diff_stem_override.unwrap_or(&raw_diff_stem);
    let alpha_stem = sanitize_ptx_stem(alpha_vpath);
    let diff_base = raw_diff_stem
        .strip_suffix("_DIFF")
        .or_else(|| raw_diff_stem.strip_suffix("_diff"))
        .unwrap_or(&raw_diff_stem);
    if alpha_stem
        .to_ascii_uppercase()
        .starts_with(&diff_base.to_ascii_uppercase())
    {
        format!("T_{diff_stem}_A")
    } else {
        format!("T_{diff_stem}_{alpha_stem}_A")
    }
}

fn expand_bc4_to_bc3_source(alpha_bc4: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let blocks = (width.max(1) as usize).div_ceil(4) * (height.max(1) as usize).div_ceil(4);
    let expected_bc4 = blocks * 8;
    if alpha_bc4.len() < expected_bc4 {
        bail!(
            "Truncated BC4 alpha mip ({width}x{height}): expected >= {expected_bc4} bytes, got {}",
            alpha_bc4.len()
        );
    }
    let mut source_bc3 = vec![0u8; blocks * 16];
    for b in 0..blocks {
        source_bc3[b * 16..b * 16 + 8].copy_from_slice(&alpha_bc4[b * 8..b * 8 + 8]);
    }
    Ok(source_bc3)
}

fn pack_rgba_alpha_as_bc3_source(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    let w = width.max(1) as usize;
    let h = height.max(1) as usize;
    let blocks_x = w.div_ceil(4);
    let blocks_y = h.div_ceil(4);
    let mut source_bc3 = vec![0u8; blocks_x * blocks_y * 16];
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut vals = [0u8; 16];
            for py in 0..4 {
                let sy = (by * 4 + py).min(h - 1);
                for px in 0..4 {
                    let sx = (bx * 4 + px).min(w - 1);
                    vals[py * 4 + px] = rgba[(sy * w + sx) * 4 + 3];
                }
            }
            let block_idx = by * blocks_x + bx;
            source_bc3[block_idx * 16..block_idx * 16 + 8]
                .copy_from_slice(&encode_bc4_block(&vals));
        }
    }
    source_bc3
}

fn sample_alpha_r_resized(alpha_rgba: &[u8], aw: u32, ah: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let sw = aw.max(1) as usize;
    let sh = ah.max(1) as usize;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    let mut out = vec![0u8; dw * dh];
    for y in 0..dh {
        let sy = ((y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5)
            .round()
            .clamp(0.0, (sh - 1) as f32) as usize;
        for x in 0..dw {
            let sx = ((x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5)
                .round()
                .clamp(0.0, (sw - 1) as f32) as usize;
            out[y * dw + x] = alpha_rgba[(sy * sw + sx) * 4];
        }
    }
    out
}

const BAYER_4X4: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

fn apply_bayer4x4_alpha_dither(rgba: &mut [u8], width: usize, height: usize) {
    let Some(byte_len) = width.checked_mul(height).and_then(|px| px.checked_mul(4)) else {
        return;
    };
    if width == 0 || height == 0 || rgba.len() < byte_len {
        return;
    }
    for y in 0..height {
        let bayer_row = BAYER_4X4[y & 3];
        let row_base = y * width * 4;
        for (x, &b) in (0..width).zip(bayer_row.iter().cycle()) {
            let idx = row_base + x * 4 + 3;
            let a = rgba[idx];
            rgba[idx] = if a <= 8 {
                0
            } else if a >= 245 {
                255
            } else {
                let thresh = (f32::from(b) + 0.5) * (255.0 / 16.0);
                if f32::from(a) > thresh { 255 } else { 0 }
            };
        }
    }
}

fn encode_bc3_mip_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    dither_alpha: bool,
) -> Result<Vec<u8>> {
    let mut dithered;
    let src_rgba = if dither_alpha {
        dithered = rgba.to_vec();
        apply_bayer4x4_alpha_dither(&mut dithered, width as usize, height as usize);
        dithered.as_slice()
    } else {
        rgba
    };
    let src_bc3 = pack_rgba_alpha_as_bc3_source(src_rgba, width, height);
    encode_rgba_to_bc3_with_source_alpha(src_rgba, width, height, &src_bc3)
}

fn append_rgba_bc3_tail_mips(
    mut cur_w: u32,
    mut cur_h: u32,
    mut cur_rgba: Vec<u8>,
    dither_alpha: bool,
    mips: &mut Vec<Texture2DMip>,
) -> Result<()> {
    while cur_w > 1 || cur_h > 1 {
        let next_cap = (cur_w.max(cur_h) / 2).max(1);
        let (nw, nh, next_rgba) = downsample_rgba8_to_max_dim(cur_rgba, cur_w, cur_h, next_cap);
        let data = encode_bc3_mip_rgba(&next_rgba, nw, nh, dither_alpha)?;
        mips.push(Texture2DMip {
            size_x: nw as i32,
            size_y: nh as i32,
            size_z: 1,
            data,
            storage: MipStorage::Inline,
        });
        cur_w = nw;
        cur_h = nh;
        cur_rgba = next_rgba;
    }
    Ok(())
}

fn is_foliage_alpha_sharpen_vpath(vpath: &str) -> bool {
    let up = vpath.to_ascii_uppercase();
    if has_any_token(
        &up,
        &[
            "DECAL", "GLASS", "WINDOW", "SHADOW", "LINE", "MARKING", "NET", "FENCE",
        ],
    ) {
        return false;
    }
    up.contains("VEGETATION")
        || up.contains("FLORA")
        || up.contains("FOLIAGE")
        || up.contains("TREE/")
        || up.contains("BUSH/")
        || up.contains("GRASS/")
        || has_any_token(
            &up,
            &[
                "LEAF", "LEAVES", "FROND", "NEEDLE", "NEEDLES", "BRANCH", "TWIG", "FLOWER",
                "FLOWERS", "PETAL", "AZALE", "AZALEA", "SHRUB", "BUSH", "PLANT", "WEED", "FERN",
                "CROP", "MAIZE", "HEDGEROW", "HEDGE",
            ],
        )
}

/// Remap soft Houdini foliage alpha masks so UE5's `OpacityMaskClipValue = 0.3333` (`85`) cuts
/// cleanly at WRCG's `0.50` feather silhouette instead of keeping opaque halos (`MESQUITE`,
/// `ACACIA`, `TREE_02`, `GREENSHRUB`, `SYZYGIUM`) or ghostly petals (`AZALE_LEAVES`).
/// Already-binary masks are left untouched and return `false`.
fn sharpen_houdini_foliage_alpha(rgba: &mut [u8]) -> bool {
    let mut hist = [0u64; 256];
    let mut total = 0u64;
    let mut non_empty = 0u64;
    let mut mid_band = 0u64;
    for px in rgba.as_chunks::<4>().0 {
        let a = px[3];
        hist[usize::from(a)] += 1;
        total += 1;
        if a >= 20 {
            non_empty += 1;
        }
        if (85..128).contains(&a) {
            mid_band += 1;
        }
    }
    if total == 0 || non_empty == 0 {
        return false;
    }
    let p95_rank = ((non_empty as f64) * 0.95).ceil() as u64;
    let mut accum = 0u64;
    let mut p95 = 255u8;
    for (val, &cnt) in hist.iter().enumerate().skip(20) {
        accum += cnt;
        if accum >= p95_rank {
            p95 = val as u8;
            break;
        }
    }
    let is_soft = p95 < 220 || (mid_band * 100 >= total * 4);
    if !is_soft {
        return false;
    }
    let (lo, hi) = if p95 < 145 {
        let p95_f = f32::from(p95);
        (p95_f * 0.65, (p95_f * 0.92).max(p95_f * 0.65 + 1.0))
    } else {
        (112.0, 144.0)
    };
    let inv_span = 1.0 / (hi - lo);
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = f32::from(px[3]);
        let t = ((a - lo) * inv_span).clamp(0.0, 1.0);
        let s = t * t * (3.0 - 2.0 * t);
        px[3] = (s * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    true
}

fn build_merged_alpha_bc3_mips(
    diff_ptx: &PtxTexture,
    alpha_ptx: &PtxTexture,
    tone: crate::pipeline::PtxToneMode,
    road_albedo: f32,
    adjust_plan: DiffuseAdjustPlan,
    sharpen_alpha: bool,
) -> Result<(u32, u32, Vec<Texture2DMip>)> {
    let dm0 = &diff_ptx.mips[0];
    let am0 = &alpha_ptx.mips[0];
    let do_sharpen = sharpen_alpha && {
        let mut probe = decode_surface_rgba8(alpha_ptx.format, am0.width, am0.height, &am0.data)?;
        for px in probe.as_chunks_mut::<4>().0 {
            px[3] = px[0];
        }
        sharpen_houdini_foliage_alpha(&mut probe)
    };
    if alpha_ptx.format == PtxFormat::Bc4 && dm0.width == am0.width && dm0.height == am0.height {
        let mut mips = Vec::with_capacity(diff_ptx.mips.len() + 2);
        let mut tail: Option<(u32, u32, Vec<u8>)> = None;
        for (mip_idx, dm) in diff_ptx.mips.iter().enumerate() {
            let Some(am) = alpha_ptx
                .mips
                .get(mip_idx)
                .filter(|m| m.width == dm.width && m.height == dm.height)
            else {
                break;
            };
            let mut rgba = decode_surface_rgba8(diff_ptx.format, dm.width, dm.height, &dm.data)?;
            tone_rgba8_rgb(&mut rgba, tone, road_albedo);
            apply_diffuse_adjustment(&mut rgba, adjust_plan);
            let source_bc3 = if do_sharpen {
                let alpha_rgba =
                    decode_surface_rgba8(alpha_ptx.format, am.width, am.height, &am.data)?;
                for (dst, src) in rgba
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(alpha_rgba.as_chunks::<4>().0.iter())
                {
                    dst[3] = src[0];
                }
                sharpen_houdini_foliage_alpha(&mut rgba);
                pack_rgba_alpha_as_bc3_source(&rgba, dm.width, dm.height)
            } else {
                expand_bc4_to_bc3_source(&am.data, dm.width, dm.height)?
            };
            let data =
                encode_rgba_to_bc3_with_source_alpha(&rgba, dm.width, dm.height, &source_bc3)?;
            mips.push(Texture2DMip {
                size_x: dm.width as i32,
                size_y: dm.height as i32,
                size_z: 1,
                data,
                storage: MipStorage::Inline,
            });
            let next_matched = alpha_ptx
                .mips
                .get(mip_idx + 1)
                .zip(diff_ptx.mips.get(mip_idx + 1))
                .is_some_and(|(na, nd)| na.width == nd.width && na.height == nd.height);
            if !next_matched && (dm.width > 1 || dm.height > 1) {
                if !do_sharpen {
                    let alpha_rgba =
                        decode_surface_rgba8(alpha_ptx.format, am.width, am.height, &am.data)?;
                    for (dst, src) in rgba
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(alpha_rgba.as_chunks::<4>().0.iter())
                    {
                        dst[3] = src[0];
                    }
                }
                tail = Some((dm.width, dm.height, rgba));
            }
        }
        if let Some((tw, th, trgba)) = tail {
            append_rgba_bc3_tail_mips(tw, th, trgba, false, &mut mips)?;
        }
        return Ok((dm0.width, dm0.height, mips));
    }

    let mut rgba = decode_surface_rgba8(diff_ptx.format, dm0.width, dm0.height, &dm0.data)?;
    tone_rgba8_rgb(&mut rgba, tone, road_albedo);
    apply_diffuse_adjustment(&mut rgba, adjust_plan);
    let alpha_rgba = decode_surface_rgba8(alpha_ptx.format, am0.width, am0.height, &am0.data)?;
    let alpha_r = sample_alpha_r_resized(&alpha_rgba, am0.width, am0.height, dm0.width, dm0.height);
    for (dst, &a) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(alpha_r.iter()) {
        dst[3] = a;
    }
    if do_sharpen {
        sharpen_houdini_foliage_alpha(&mut rgba);
    }
    let src_bc3 = pack_rgba_alpha_as_bc3_source(&rgba, dm0.width, dm0.height);
    let mip0_data = encode_rgba_to_bc3_with_source_alpha(&rgba, dm0.width, dm0.height, &src_bc3)?;
    let mut mips = vec![Texture2DMip {
        size_x: dm0.width as i32,
        size_y: dm0.height as i32,
        size_z: 1,
        data: mip0_data,
        storage: MipStorage::Inline,
    }];
    append_rgba_bc3_tail_mips(dm0.width, dm0.height, rgba, false, &mut mips)?;
    Ok((dm0.width, dm0.height, mips))
}

/// Mean linear luminance threshold below which dark organic reed/bamboo/stick/thatch diffuses
/// are lifted so fences like Kenya's `WALL_BAMBOO_01` do not render pitch-black charcoal.
const DARK_ORGANIC_DIFFUSE_MIN_MEAN_LUMA: f32 = 0.09;
/// Target mean linear luminance when lifting ultra-dark organic reed/bamboo/stick/thatch diffuses.
const DARK_ORGANIC_DIFFUSE_TARGET_LUMA: f32 = 0.15;
/// Safety multiplier cap so near-black textures never explode compression noise.
const DARK_ORGANIC_DIFFUSE_MAX_SCALE: f32 = 4.0;
const DARK_ORGANIC_EXCLUDE_TOKENS: &[&str] = &[
    "ASPHALT", "TARMAC", "COAL", "CHARCOAL", "RUBBER", "TIRE", "TYRE",
];
/// `p90` linear luminance threshold above which `BUSH_VEGETABLE` / `CROP` / `MAIZE` foliage
/// diffuses receive soft highlight compression toward [`FOLIAGE_HIGHLIGHT_CAP`].
const FOLIAGE_HIGHLIGHT_P90_THRESHOLD: f32 = 0.22;
const FOLIAGE_HIGHLIGHT_KNEE: f32 = 0.12;
const FOLIAGE_HIGHLIGHT_CAP: f32 = 0.19;
const DIFFUSE_LUMA_BLACK_EPS: f32 = 0.002;
/// Terrain mean linear RGB warmth threshold (`r > b * 1.6`) triggering cold-rock harmonization.
const WARM_ARID_TERRAIN_RB_RATIO: f32 = 1.6;
/// Rock diffuse linear chroma saturation `(max - min) / max` below which neutral/cold boulders
/// harmonize toward the stage's own warm `.PWS` terrain chromaticity.
const COLD_ROCK_MAX_CHROMA_SAT: f32 = 0.15;
/// Chromaticity blend weight pulling neutral/cold rock diffuses toward warm terrain chroma.
const WARM_ARID_ROCK_CHROMA_BLEND: f32 = 0.70;
/// Mean linear luminance threshold below which cold cliff/rock diffuses (e.g. `CLIFF_06`,
/// `CLIFF_02`, granite shadows) lift so shaded rock never crushes to moonlight indigo.
const DARK_COLD_ROCK_MIN_MEAN_LUMA: f32 = 0.11;
/// Target mean linear luminance when lifting dark cliff/rock diffuses.
const DARK_COLD_ROCK_TARGET_LUMA: f32 = 0.13;
/// Mean linear luminance above which native-flora `PEBBLES_M_*` chalk-white stone diffuses
/// scale down toward natural Mediterranean limestone tones while leaving warm brown pebbles intact.
const NATIVE_PEBBLE_MAX_MEAN_LUMA: f32 = 0.18;
const NATIVE_PEBBLE_TARGET_LUMA: f32 = 0.14;
const NATIVE_PEBBLE_MIN_SCALE: f32 = 0.12;
const NATIVE_PEBBLE_WARM_CHROMA_BLEND: f32 = 0.45;
/// Warm tan-grey Mediterranean fallback linear RGB (chroma `[1.20, 0.97, 0.73]`) used when
/// `NativeFloraCookInput` carries no stage road/terrain mean color.
const NATIVE_PEBBLE_DEFAULT_WARM_RGB: [f32; 3] = [0.18, 0.145, 0.11];
const ROCK_DIFFUSE_EXCLUDE_TOKENS: &[&str] =
    &["DECAL", "ROAD", "ASPHALT", "TARMAC", "CONCRETE", "BRICK"];
/// Mean linear luminance above which pale neutral Houdini tree-leaf atlases
/// (e.g. `EUCALYPTUS_02_LEAVES` ~0.112, `TREE_02_LEAVES` ~0.257) shift olive-green without crushing.
const PALE_LEAF_MIN_MEAN_LUMA: f32 = 0.098;
/// Target mean linear luminance for calibrated pale neutral tree-leaf diffuses.
const PALE_LEAF_TARGET_LUMA: f32 = 0.082;
/// Minimum linear scale cap preventing pale leaf calibration from crushing bright foliage black.
const PALE_LEAF_MIN_SCALE: f32 = 0.52;
/// Upper linear `G/R` bound excluding already-vibrant green leaves (pines, oaks, palms).
const PALE_LEAF_MAX_G_OVER_R: f32 = 1.08;
/// Upper linear `R/G` bound excluding warm autumn/red/pink flowering canopies.
const PALE_LEAF_MAX_R_OVER_G: f32 = 1.35;
/// Mean linear luminance threshold below which ultra-dark non-snow `FoliageTwoSided` tree-leaf
/// atlases lift, leaving raw `ACACIA` (`0.076`), `MESQUITE` (`0.103`), and dark shrubs unbleached.
const DARK_FOLIAGE_LEAF_MIN_MEAN_LUMA: f32 = 0.045;
/// Target mean linear luminance when lifting ultra-dark non-snow tree-leaf atlases.
const DARK_FOLIAGE_LEAF_TARGET_LUMA: f32 = 0.068;
/// Safety multiplier cap preventing dark leaf lifts from amplifying compression noise.
const DARK_FOLIAGE_LEAF_MAX_SCALE: f32 = 3.0;
const DARK_FOLIAGE_LEAF_EXCLUDE_TOKENS: &[&str] = &[
    "BARK",
    "TRUNK",
    "WOOD",
    "ROOT",
    "STEM",
    "SNOW",
    "WINTER",
    "FROST",
    "ICE",
    "BLOSSOM",
    "SAKURA",
    "FLOWER",
    "FLOWERS",
    "AUTUMN",
    "MAPLE",
    "CHERRY",
    "JACARANDA",
    "BOUGAINVILLEA",
    "DEAD",
];
const DARK_FOLIAGE_LEAF_SPECIES_TOKENS: &[&str] = &["SYZYGIUM", "EUPHORBIA", "ACACIA", "MESQUITE"];
const DARK_FOLIAGE_LEAF_PART_TOKENS: &[&str] =
    &["LEAF", "LEAVES", "FOLIAGE", "FROND", "NEEDLE", "NEEDLES"];
/// Subtle silvery olive-green RGB multipliers applied to pale neutral tree-leaf diffuses.
const PALE_LEAF_OLIVE_CHROMA: [f32; 3] = [0.78, 1.12, 0.90];
const PALE_LEAF_EXCLUDE_TOKENS: &[&str] = &[
    "BLOSSOM",
    "SAKURA",
    "FLOWER",
    "FLOWERS",
    "AUTUMN",
    "MAPLE",
    "CHERRY",
    "JACARANDA",
    "BOUGAINVILLEA",
    "SNOW",
    "WINTER",
    "FROST",
    "ICE",
];

/// Mean linear luminance threshold above which pale silver-white native WRCG bush/shrub leaf
/// diffuses (e.g. `GREENSHRUB` 0.101, `NICOTIANA` 0.089, `SAGE` 0.159, `PAMPA` 0.338) scale
/// toward stock ACR shrub albedo (`T_BroomCreeper_A` ~0.058).
const BRIGHT_BUSH_LEAF_MAX_MEAN_LUMA: f32 = 0.065;
/// Target mean linear luminance for calibrated bright native bush/shrub leaf diffuses.
const BRIGHT_BUSH_LEAF_TARGET_LUMA: f32 = 0.056;
/// Default minimum linear scale cap so bush/shrub calibration avoids crushing leaves black.
const BRIGHT_BUSH_LEAF_DEFAULT_MIN_SCALE: f32 = 0.30;
/// Higher minimum scale cap for azalea atlases so vivid pink flower petals stay rich, not muddy.
const BRIGHT_BUSH_LEAF_AZALE_MIN_SCALE: f32 = 0.50;
/// Minimum linear scale cap for bright wheat-gold pampas grass plumes (`0.338 -> ~0.056`).
const BRIGHT_BUSH_LEAF_PAMPA_MIN_SCALE: f32 = 0.15;
const BRIGHT_BUSH_LEAF_EXCLUDE_TOKENS: &[&str] = &["SNOW", "BARK", "TRUNK", "WOOD", "ROOT", "STEM"];
/// Species whose bright canopy leaf rims (`> 0.068` linear) scale gently toward `0.058` preserving hue.
const BRIGHT_CROWN_SPECIES_TOKENS: &[&str] = &["SYZYGIUM", "KAURI", "WHEKITREE"];
const BRIGHT_CROWN_MAX_MEAN_LUMA: f32 = 0.068;
const BRIGHT_CROWN_TARGET_LUMA: f32 = 0.058;
const BRIGHT_CROWN_MIN_SCALE: f32 = 0.40;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DiffuseAdjustPlan {
    dark_organic_scale: Option<f32>,
    bush_leaf_scale: Option<f32>,
    compress_foliage_highlights: bool,
    rock_chroma_blend: Option<([f32; 3], f32)>,
    pale_leaf_tint_scale: Option<[f32; 3]>,
}

impl DiffuseAdjustPlan {
    fn is_empty(self) -> bool {
        self.dark_organic_scale.is_none()
            && self.bush_leaf_scale.is_none()
            && !self.compress_foliage_highlights
            && self.rock_chroma_blend.is_none()
            && self.pale_leaf_tint_scale.is_none()
    }
}

fn is_warm_arid_terrain_rgb(terrain_mean_linear_rgb: [f32; 3]) -> bool {
    let [r, g, b] = terrain_mean_linear_rgb;
    r.is_finite()
        && g.is_finite()
        && b.is_finite()
        && b > 1e-4
        && r > b * WARM_ARID_TERRAIN_RB_RATIO
}

fn is_known_cold_rock_vpath(up: &str) -> bool {
    up.contains("PEBBLES_GENERIC")
        || up.contains("WALES_ROCK")
        || up.contains("CLIFF_02")
        || up.contains("MEDITERRANEAN_NORDIC_ROCK")
        || up.contains("MEDITERRANEAN_NORDIC_CLIFF")
}

fn is_rock_or_cliff_diffuse_vpath(vpath: &str) -> bool {
    let up = vpath.to_ascii_uppercase();
    if has_any_token(&up, ROCK_DIFFUSE_EXCLUDE_TOKENS) {
        return false;
    }
    is_known_cold_rock_vpath(&up)
        || has_any_token(
            &up,
            &[
                "ROCK", "ROCKS", "BOULDER", "BOULDERS", "CLIFF", "CLIFFS", "PEBBLE", "PEBBLES",
            ],
        )
}

fn linear_terrain_chroma(rgb: [f32; 3]) -> Option<[f32; 3]> {
    let tr = rgb[0].max(0.0);
    let tg = rgb[1].max(0.0);
    let tb = rgb[2].max(0.0);
    let luma = linear_luma(tr, tg, tb);
    (luma > 1e-5).then_some([tr / luma, tg / luma, tb / luma])
}

fn is_dark_organic_diffuse_vpath(vpath: &str) -> bool {
    let up = vpath.to_ascii_uppercase();
    if has_any_token(&up, DARK_ORGANIC_EXCLUDE_TOKENS) {
        return false;
    }
    up.contains("WALL_BAMBOO")
        || up.contains("BAMBOO")
        || up.contains("THATCH")
        || up.contains("STICK0")
        || up.contains("STICK_")
        || up.contains("_STICK")
        || up.contains("REED_")
        || up.contains("_REED")
        || has_any_token(&up, &["REED", "STICK"])
}

fn is_bright_foliage_highlight_vpath(vpath: &str) -> bool {
    let up = vpath.to_ascii_uppercase();
    up.contains("BUSH_VEGETABLE") || has_any_token(&up, &["CROP", "CROPS", "MAIZE"])
}

fn is_pale_neutral_tree_leaf_vpath(vpath: &str) -> bool {
    let up = vpath.to_ascii_uppercase();
    up.contains("TREE/") && up.contains("LEAVES") && !has_any_token(&up, PALE_LEAF_EXCLUDE_TOKENS)
}

fn is_dark_foliage_leaf_vpath(vpath: &str) -> bool {
    let up = vpath.to_ascii_uppercase();
    if is_bright_foliage_highlight_vpath(&up)
        || has_any_token(&up, DARK_FOLIAGE_LEAF_EXCLUDE_TOKENS)
    {
        return false;
    }
    let has_leaf_part = has_any_token(&up, DARK_FOLIAGE_LEAF_PART_TOKENS);
    if !has_leaf_part {
        return false;
    }
    up.contains("TREE/")
        || DARK_FOLIAGE_LEAF_SPECIES_TOKENS
            .iter()
            .any(|tok| up.contains(tok))
}

fn is_bright_bush_leaf_vpath(vpath: &str) -> bool {
    let up = vpath.to_ascii_uppercase().replace('\\', "/");
    if BRIGHT_BUSH_LEAF_EXCLUDE_TOKENS
        .iter()
        .any(|tok| up.contains(tok))
    {
        return false;
    }
    up.contains("/BUSH/")
        || up.contains("SHRUB")
        || up.contains("NICOTIANA")
        || up.contains("SAGE")
        || up.contains("PAMPA")
        || up.contains("AZALE")
}

fn is_bright_crown_leaf_vpath(vpath: &str) -> bool {
    let up = vpath.to_ascii_uppercase();
    if has_any_token(&up, DARK_FOLIAGE_LEAF_EXCLUDE_TOKENS) {
        return false;
    }
    has_any_token(&up, DARK_FOLIAGE_LEAF_PART_TOKENS)
        && BRIGHT_CROWN_SPECIES_TOKENS
            .iter()
            .any(|tok| up.contains(tok))
}

fn should_check_diffuse_adjustment(
    vpath: &str,
    _terrain_mean_linear_rgb: Option<[f32; 3]>,
) -> bool {
    is_dark_organic_diffuse_vpath(vpath)
        || is_bright_foliage_highlight_vpath(vpath)
        || is_pale_neutral_tree_leaf_vpath(vpath)
        || is_bright_bush_leaf_vpath(vpath)
        || is_bright_crown_leaf_vpath(vpath)
        || is_dark_foliage_leaf_vpath(vpath)
        || is_rock_or_cliff_diffuse_vpath(vpath)
}

fn linear_luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn resolve_rock_adjustment(
    vpath: &str,
    mean_rgb: [f32; 3],
    mean_luma: f32,
    warm_rock_terrain: Option<[f32; 3]>,
    has_dark_scale: bool,
) -> (Option<([f32; 3], f32)>, Option<f32>) {
    let max_c = mean_rgb[0].max(mean_rgb[1]).max(mean_rgb[2]);
    let min_c = mean_rgb[0].min(mean_rgb[1]).min(mean_rgb[2]);
    let sat = if max_c > 1e-5 {
        (max_c - min_c) / max_c
    } else {
        0.0
    };
    let up = vpath.to_ascii_uppercase();
    let rock_chroma_blend = warm_rock_terrain
        .filter(|_| is_known_cold_rock_vpath(&up) || sat < COLD_ROCK_MAX_CHROMA_SAT)
        .and_then(|terr_rgb| {
            linear_terrain_chroma(terr_rgb).map(|c| (c, WARM_ARID_ROCK_CHROMA_BLEND))
        });
    let rock_lift =
        (!has_dark_scale && mean_luma > 1e-4 && mean_luma < DARK_COLD_ROCK_MIN_MEAN_LUMA)
            .then(|| (DARK_COLD_ROCK_TARGET_LUMA / mean_luma).min(DARK_ORGANIC_DIFFUSE_MAX_SCALE));
    (rock_chroma_blend, rock_lift)
}

fn compute_pale_leaf_tint_scale(mean_rgb: [f32; 3], mean_luma: f32) -> Option<[f32; 3]> {
    let [mr, mg, _] = mean_rgb;
    if mean_luma <= PALE_LEAF_MIN_MEAN_LUMA
        || mr <= 1e-4
        || mg <= 1e-4
        || mg > mr * PALE_LEAF_MAX_G_OVER_R
        || mr > mg * PALE_LEAF_MAX_R_OVER_G
    {
        return None;
    }
    let scale = (PALE_LEAF_TARGET_LUMA / mean_luma).clamp(PALE_LEAF_MIN_SCALE, 1.0);
    Some([
        scale * PALE_LEAF_OLIVE_CHROMA[0],
        scale * PALE_LEAF_OLIVE_CHROMA[1],
        scale * PALE_LEAF_OLIVE_CHROMA[2],
    ])
}

fn plan_native_pebble_diffuse_adjustment(
    rgba: &[u8],
    warm_ref_rgb: [f32; 3],
    is_snow: bool,
) -> DiffuseAdjustPlan {
    if is_snow {
        return DiffuseAdjustPlan::default();
    }
    let Some((mean_luma, _, _)) = measure_opaque_diffuse_stats(rgba, false, false) else {
        return DiffuseAdjustPlan::default();
    };
    if mean_luma <= NATIVE_PEBBLE_MAX_MEAN_LUMA {
        return DiffuseAdjustPlan::default();
    }
    let scale = (NATIVE_PEBBLE_TARGET_LUMA / mean_luma).clamp(NATIVE_PEBBLE_MIN_SCALE, 1.0);
    let rock_chroma_blend =
        linear_terrain_chroma(warm_ref_rgb).map(|c| (c, NATIVE_PEBBLE_WARM_CHROMA_BLEND));
    DiffuseAdjustPlan {
        dark_organic_scale: Some(scale),
        rock_chroma_blend,
        ..DiffuseAdjustPlan::default()
    }
}

fn plan_diffuse_adjustment_for_stage(
    vpath: &str,
    rgba: &[u8],
    terrain_mean_linear_rgb: Option<[f32; 3]>,
    is_snow: bool,
) -> DiffuseAdjustPlan {
    let mut plan = plan_diffuse_adjustment(vpath, rgba, terrain_mean_linear_rgb);
    if is_snow {
        plan.pale_leaf_tint_scale = None;
        plan.bush_leaf_scale = None;
        if is_dark_foliage_leaf_vpath(vpath)
            && !is_dark_organic_diffuse_vpath(vpath)
            && !is_rock_or_cliff_diffuse_vpath(vpath)
        {
            plan.dark_organic_scale = None;
        }
    }
    plan
}

fn compute_bright_crown_leaf_scale(mean_luma: f32) -> Option<f32> {
    (mean_luma > BRIGHT_CROWN_MAX_MEAN_LUMA)
        .then(|| (BRIGHT_CROWN_TARGET_LUMA / mean_luma).clamp(BRIGHT_CROWN_MIN_SCALE, 1.0))
}

fn compute_bright_bush_leaf_scale(vpath: &str, mean_luma: f32) -> Option<f32> {
    if mean_luma <= BRIGHT_BUSH_LEAF_MAX_MEAN_LUMA {
        return None;
    }
    let up = vpath.to_ascii_uppercase();
    let min_scale = if up.contains("AZALE") {
        BRIGHT_BUSH_LEAF_AZALE_MIN_SCALE
    } else if up.contains("PAMPA") {
        BRIGHT_BUSH_LEAF_PAMPA_MIN_SCALE
    } else {
        BRIGHT_BUSH_LEAF_DEFAULT_MIN_SCALE
    };
    Some((BRIGHT_BUSH_LEAF_TARGET_LUMA / mean_luma).clamp(min_scale, 1.0))
}

fn measure_opaque_diffuse_stats(
    rgba: &[u8],
    need_mean_rgb: bool,
    need_hist: bool,
) -> Option<(f32, [f32; 3], f32)> {
    let mut sum_luma = 0.0f64;
    let mut sum_rgb = [0.0f64; 3];
    let mut count = 0u64;
    let mut hist = [0u64; 1024];
    for px in rgba.as_chunks::<4>().0 {
        if px[3] < 128 {
            continue;
        }
        let r = srgb_to_linear(f32::from(px[0]) / 255.0);
        let g = srgb_to_linear(f32::from(px[1]) / 255.0);
        let b = srgb_to_linear(f32::from(px[2]) / 255.0);
        let l = linear_luma(r, g, b);
        if l <= DIFFUSE_LUMA_BLACK_EPS {
            continue;
        }
        sum_luma += f64::from(l);
        if need_mean_rgb {
            sum_rgb[0] += f64::from(r);
            sum_rgb[1] += f64::from(g);
            sum_rgb[2] += f64::from(b);
        }
        count += 1;
        if need_hist {
            hist[(l.clamp(0.0, 1.0) * 1023.0).round() as usize] += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let inv = 1.0 / count as f64;
    let mean_luma = (sum_luma * inv) as f32;
    let mean_rgb = [
        (sum_rgb[0] * inv) as f32,
        (sum_rgb[1] * inv) as f32,
        (sum_rgb[2] * inv) as f32,
    ];
    let p90 = if need_hist {
        let p90_rank = ((count as f64) * 0.90).ceil() as u64;
        let mut accum = 0u64;
        let mut val = 0.0f32;
        for (bin, &bin_count) in hist.iter().enumerate() {
            accum += bin_count;
            if accum >= p90_rank {
                val = bin as f32 / 1023.0;
                break;
            }
        }
        val
    } else {
        0.0
    };
    Some((mean_luma, mean_rgb, p90))
}

fn plan_diffuse_adjustment(
    vpath: &str,
    rgba: &[u8],
    terrain_mean_linear_rgb: Option<[f32; 3]>,
) -> DiffuseAdjustPlan {
    let check_dark = is_dark_organic_diffuse_vpath(vpath);
    let check_highlight = is_bright_foliage_highlight_vpath(vpath);
    let check_pale_leaf = is_pale_neutral_tree_leaf_vpath(vpath);
    let check_bush_leaf = is_bright_bush_leaf_vpath(vpath);
    let check_bright_crown = is_bright_crown_leaf_vpath(vpath);
    let check_dark_leaf = is_dark_foliage_leaf_vpath(vpath);
    let check_rock = is_rock_or_cliff_diffuse_vpath(vpath);
    let warm_rock_terrain = terrain_mean_linear_rgb
        .filter(|&rgb| is_warm_arid_terrain_rgb(rgb))
        .filter(|_| check_rock);
    if !check_dark
        && !check_highlight
        && !check_pale_leaf
        && !check_bush_leaf
        && !check_bright_crown
        && !check_dark_leaf
        && !check_rock
    {
        return DiffuseAdjustPlan::default();
    }
    let Some((mean_luma, mean_rgb, p90)) = measure_opaque_diffuse_stats(
        rgba,
        warm_rock_terrain.is_some() || check_pale_leaf,
        check_highlight,
    ) else {
        return DiffuseAdjustPlan::default();
    };
    let mut dark_organic_scale =
        (check_dark && mean_luma > 1e-4 && mean_luma < DARK_ORGANIC_DIFFUSE_MIN_MEAN_LUMA).then(
            || (DARK_ORGANIC_DIFFUSE_TARGET_LUMA / mean_luma).min(DARK_ORGANIC_DIFFUSE_MAX_SCALE),
        );
    let compress_foliage_highlights = check_highlight && p90 > FOLIAGE_HIGHLIGHT_P90_THRESHOLD;
    let rock_chroma_blend = if check_rock {
        let (blend, lift) = resolve_rock_adjustment(
            vpath,
            mean_rgb,
            mean_luma,
            warm_rock_terrain,
            dark_organic_scale.is_some(),
        );
        if let Some(s) = lift {
            dark_organic_scale = Some(s);
        }
        blend
    } else {
        None
    };
    let pale_leaf_tint_scale = (check_pale_leaf && !check_bright_crown)
        .then(|| compute_pale_leaf_tint_scale(mean_rgb, mean_luma))
        .flatten();
    let bush_leaf_scale = if check_bright_crown {
        compute_bright_crown_leaf_scale(mean_luma)
    } else if check_bush_leaf && pale_leaf_tint_scale.is_none() {
        compute_bright_bush_leaf_scale(vpath, mean_luma)
    } else {
        None
    };
    // Never lift pale neutral eucalyptus leaves or fight pale_leaf_tint_scale / bush_leaf_scale.
    if dark_organic_scale.is_none()
        && check_dark_leaf
        && pale_leaf_tint_scale.is_none()
        && bush_leaf_scale.is_none()
        && mean_luma > 1e-4
        && mean_luma < DARK_FOLIAGE_LEAF_MIN_MEAN_LUMA
    {
        dark_organic_scale =
            Some((DARK_FOLIAGE_LEAF_TARGET_LUMA / mean_luma).min(DARK_FOLIAGE_LEAF_MAX_SCALE));
    }
    DiffuseAdjustPlan {
        dark_organic_scale,
        bush_leaf_scale,
        compress_foliage_highlights,
        rock_chroma_blend,
        pale_leaf_tint_scale,
    }
}

fn apply_diffuse_adjustment(rgba: &mut [u8], plan: DiffuseAdjustPlan) {
    if plan.is_empty() {
        return;
    }
    let span = FOLIAGE_HIGHLIGHT_CAP - FOLIAGE_HIGHLIGHT_KNEE;
    for px in rgba.as_chunks_mut::<4>().0 {
        if px[3] < 64 {
            continue;
        }
        let mut r = srgb_to_linear(f32::from(px[0]) / 255.0);
        let mut g = srgb_to_linear(f32::from(px[1]) / 255.0);
        let mut b = srgb_to_linear(f32::from(px[2]) / 255.0);
        let l = linear_luma(r, g, b);
        if l <= DIFFUSE_LUMA_BLACK_EPS {
            continue;
        }
        if let Some(scale) = plan.dark_organic_scale {
            r = (r * scale).clamp(0.0, 1.0);
            g = (g * scale).clamp(0.0, 1.0);
            b = (b * scale).clamp(0.0, 1.0);
        }
        if let Some(scale) = plan.bush_leaf_scale {
            r = (r * scale).clamp(0.0, 1.0);
            g = (g * scale).clamp(0.0, 1.0);
            b = (b * scale).clamp(0.0, 1.0);
        }
        if let Some([rs, gs, bs]) = plan.pale_leaf_tint_scale {
            r = (r * rs).clamp(0.0, 1.0);
            g = (g * gs).clamp(0.0, 1.0);
            b = (b * bs).clamp(0.0, 1.0);
        }
        if plan.compress_foliage_highlights {
            let cur_l = linear_luma(r, g, b);
            if cur_l > FOLIAGE_HIGHLIGHT_KNEE {
                let excess = cur_l - FOLIAGE_HIGHLIGHT_KNEE;
                let target = FOLIAGE_HIGHLIGHT_KNEE + excess * span / (excess + span);
                let scale = target / cur_l;
                r = (r * scale).clamp(0.0, 1.0);
                g = (g * scale).clamp(0.0, 1.0);
                b = (b * scale).clamp(0.0, 1.0);
            }
        }
        if let Some((terr_chroma, blend)) = plan.rock_chroma_blend {
            let cur_l = linear_luma(r, g, b);
            if cur_l > 1e-5 {
                let keep = 1.0 - blend;
                r = (cur_l * ((r / cur_l) * keep + terr_chroma[0] * blend)).clamp(0.0, 1.0);
                g = (cur_l * ((g / cur_l) * keep + terr_chroma[1] * blend)).clamp(0.0, 1.0);
                b = (cur_l * ((b / cur_l) * keep + terr_chroma[2] * blend)).clamp(0.0, 1.0);
            }
        }
        px[0] = (linear_to_srgb(r) * 255.0).round() as u8;
        px[1] = (linear_to_srgb(g) * 255.0).round() as u8;
        px[2] = (linear_to_srgb(b) * 255.0).round() as u8;
    }
}

fn encode_adjusted_diffuse_ptx_mips(
    ptx: &PtxTexture,
    srgb_diffuse: bool,
    plan: DiffuseAdjustPlan,
    sharpen_alpha: bool,
) -> Result<(PixelFormat, u32, u32, bool, Vec<Texture2DMip>)> {
    if ptx.format == PtxFormat::Bc3 {
        let mut mips = Vec::with_capacity(ptx.mips.len());
        for mip in &ptx.mips {
            let mut rgba = decode_surface_rgba8(ptx.format, mip.width, mip.height, &mip.data)?;
            apply_diffuse_adjustment(&mut rgba, plan);
            let data = if sharpen_alpha {
                sharpen_houdini_foliage_alpha(&mut rgba);
                let src_bc3 = pack_rgba_alpha_as_bc3_source(&rgba, mip.width, mip.height);
                encode_rgba_to_bc3_with_source_alpha(&rgba, mip.width, mip.height, &src_bc3)?
            } else {
                encode_rgba_to_bc3_with_source_alpha(&rgba, mip.width, mip.height, &mip.data)?
            };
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
    apply_diffuse_adjustment(&mut rgba, plan);
    let (out_w, out_h, capped_rgba) =
        downsample_rgba8_to_max_dim(rgba, m0.width, m0.height, MAX_REENCODED_DIFFUSE_DIM);
    if has_meaningful_alpha_cutout(&capped_rgba) {
        let src_bc3 = pack_rgba_alpha_as_bc3_source(&capped_rgba, out_w, out_h);
        let mip0_data = encode_rgba_to_bc3_with_source_alpha(&capped_rgba, out_w, out_h, &src_bc3)?;
        let mut mips = vec![Texture2DMip {
            size_x: out_w as i32,
            size_y: out_h as i32,
            size_z: 1,
            data: mip0_data,
            storage: MipStorage::Inline,
        }];
        append_rgba_bc3_tail_mips(out_w, out_h, capped_rgba, false, &mut mips)?;
        return Ok((PixelFormat::Dxt5, out_w, out_h, srgb_diffuse, mips));
    }
    let mips = build_bc1_mip_chain(&capped_rgba, out_w, out_h)?;
    Ok((PixelFormat::Dxt1, out_w, out_h, srgb_diffuse, mips))
}

fn cook_merged_alpha_diffuse_ptx_bytes(
    input: &MergedAlphaPtxInput<'_>,
) -> Result<CookedTextureInfo> {
    let diff_ptx = read_ptx(input.diff_raw)
        .with_context(|| format!("Failed to parse diffuse PTX '{}'", input.diff_vpath))?;
    let alpha_ptx = read_ptx(input.alpha_raw)
        .with_context(|| format!("Failed to parse alpha PTX '{}'", input.alpha_vpath))?;
    if diff_ptx.mips.is_empty() || alpha_ptx.mips.is_empty() {
        bail!(
            "Merged alpha PTX pair ('{}', '{}') has 0 mips",
            input.diff_vpath,
            input.alpha_vpath
        );
    }
    let upper_vpath = input.diff_vpath.to_ascii_uppercase();
    let (_, tone) = classify_ptx_surface_cooking(&upper_vpath, true, input.is_snow);
    let adjust_plan = if matches!(tone, crate::pipeline::PtxToneMode::None) {
        if let Some(warm_rgb) = input.native_pebble_warm_rgb {
            let dm0 = &diff_ptx.mips[0];
            let rgba0 = decode_surface_rgba8(diff_ptx.format, dm0.width, dm0.height, &dm0.data)?;
            plan_native_pebble_diffuse_adjustment(&rgba0, warm_rgb, input.is_snow)
        } else if should_check_diffuse_adjustment(&upper_vpath, input.terrain_mean_linear_rgb) {
            let dm0 = &diff_ptx.mips[0];
            let rgba0 = decode_surface_rgba8(diff_ptx.format, dm0.width, dm0.height, &dm0.data)?;
            plan_diffuse_adjustment_for_stage(
                &upper_vpath,
                &rgba0,
                input.terrain_mean_linear_rgb,
                input.is_snow,
            )
        } else {
            DiffuseAdjustPlan::default()
        }
    } else {
        DiffuseAdjustPlan::default()
    };
    let sharpen_alpha = is_foliage_alpha_sharpen_vpath(&upper_vpath);
    let (out_w, out_h, mips) = build_merged_alpha_bc3_mips(
        &diff_ptx,
        &alpha_ptx,
        tone,
        input.road_albedo,
        adjust_plan,
        sharpen_alpha,
    )?;
    let object_name = merged_alpha_object_name(
        input.diff_vpath,
        input.alpha_vpath,
        input.diff_stem_override,
    );
    let package_path = format!("{}/{object_name}", input.tex_ue_base);
    let tex = Texture2DAsset::new(
        package_path.clone(),
        object_name.clone(),
        PixelFormat::Dxt5,
        out_w as i32,
        out_h as i32,
        true,
        mips,
    );
    tex.write_to_files(&input.tex_out_dir.join(format!("{object_name}.uasset")))?;
    Ok(CookedTextureInfo {
        package_path,
        object_name,
        is_diffuse: true,
        is_normal: false,
        is_orm: false,
        source_vpath: Some(merged_alpha_diffuse_key(
            input.diff_vpath,
            input.alpha_vpath,
        )),
    })
}

fn cook_diffuse_or_non_orm_ptx_mips(
    ptx: &PtxTexture,
    upper_vpath: &str,
    srgb_diffuse: bool,
    tone: crate::pipeline::PtxToneMode,
    is_surface_diffuse: bool,
    opts: &PtxCookOptions<'_>,
) -> Result<(PixelFormat, u32, u32, bool, Vec<Texture2DMip>)> {
    let check_soft_bc3 = srgb_diffuse
        && !is_surface_diffuse
        && matches!(tone, crate::pipeline::PtxToneMode::None)
        && ptx.format == PtxFormat::Bc3
        && is_foliage_alpha_sharpen_vpath(upper_vpath);
    let check_pebble = srgb_diffuse
        && !is_surface_diffuse
        && matches!(tone, crate::pipeline::PtxToneMode::None)
        && opts.native_pebble_warm_rgb.is_some();
    let check_adjust = !check_pebble
        && srgb_diffuse
        && !is_surface_diffuse
        && matches!(tone, crate::pipeline::PtxToneMode::None)
        && should_check_diffuse_adjustment(upper_vpath, opts.terrain_mean_linear_rgb);
    let (adjust_plan, needs_alpha_sharpen) = if check_pebble || check_adjust || check_soft_bc3 {
        let m0 = &ptx.mips[0];
        let mut rgba0 = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data)?;
        let plan = if let Some(warm_rgb) = opts.native_pebble_warm_rgb.filter(|_| check_pebble) {
            plan_native_pebble_diffuse_adjustment(&rgba0, warm_rgb, opts.is_snow)
        } else if check_adjust {
            plan_diffuse_adjustment_for_stage(
                upper_vpath,
                &rgba0,
                opts.terrain_mean_linear_rgb,
                opts.is_snow,
            )
        } else {
            DiffuseAdjustPlan::default()
        };
        let sharpen = check_soft_bc3 && sharpen_houdini_foliage_alpha(&mut rgba0);
        (plan, sharpen)
    } else {
        (DiffuseAdjustPlan::default(), false)
    };
    if adjust_plan.is_empty() && !needs_alpha_sharpen {
        cook_non_orm_ptx_mips(
            ptx,
            srgb_diffuse,
            tone,
            is_surface_diffuse,
            opts.road_albedo,
        )
    } else {
        encode_adjusted_diffuse_ptx_mips(ptx, true, adjust_plan, needs_alpha_sharpen)
    }
}

fn cook_ptx_bytes(
    role: TextureRole,
    vpath: &str,
    raw: &[u8],
    opts: &PtxCookOptions<'_>,
    stem_override: Option<&str>,
) -> Result<CookedTextureInfo> {
    let tex_out_dir = opts.tex_out_dir;
    let tex_ue_base = opts.tex_ue_base;
    let is_snow = opts.is_snow;
    let ptx = read_ptx(raw).with_context(|| format!("Failed to parse PTX '{vpath}'"))?;
    if ptx.mips.is_empty() {
        bail!("PTX '{vpath}' has 0 mips");
    }

    let clean_stem = stem_override.map_or_else(|| sanitize_ptx_stem(vpath), str::to_string);
    let object_name = format!("T_{clean_stem}");
    let package_path = format!("{tex_ue_base}/{object_name}");

    if role == TextureRole::StructureIor {
        let m0 = &ptx.mips[0];
        let rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data)?;
        let (out_w, out_h, orm_mips) =
            transcode_ior_ptx_to_orm_mips(&rgba, m0.width, m0.height, &clean_stem)?;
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
        return Ok(CookedTextureInfo {
            package_path: orm_pkg,
            object_name: orm_obj,
            is_diffuse: false,
            is_normal: false,
            is_orm: true,
            source_vpath: Some(vpath.to_string()),
        });
    }

    let is_normal = role == TextureRole::Normal;
    let is_diffuse = role == TextureRole::Diffuse;
    // Houdini leaf billboard/atlas normal maps (`*_LEAVES_BBNRM.PTX`) ship as `BC7`, whereas
    // `M_MasterMaskedSurfaces`'s `Texture Normal` sampler requires `PF_BC5` (`TC_NORMALMAP`,
    // `TEXTUREGROUP_WORLD_NORMAL_MAP`, `sRGB = false`). Flatten `_BBNRM` (and extreme `|xy|p90`
    // sphere-normals on foliage maps) toward `[128, 128, 255]` so non-SpeedTree shaders never
    // shade half of all cards pitch black.
    let upper_vpath = vpath.to_ascii_uppercase();
    let name_is_bbnrm = upper_vpath.contains("_BBNRM");
    if is_normal
        && (name_is_bbnrm || !matches!(ptx.format, PtxFormat::Bc5Snorm | PtxFormat::Bc5Unorm))
    {
        let m0 = &ptx.mips[0];
        let rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data)?;
        let (out_w, out_h, mut capped_rgba) =
            downsample_rgba8_to_max_dim(rgba, m0.width, m0.height, MAX_REENCODED_DIFFUSE_DIM);
        if should_flatten_bbnrm_normal(&upper_vpath, &capped_rgba) {
            flatten_normal_rgba_toward_up(&mut capped_rgba);
        }
        let mips = build_bc5_normal_mip_chain(&capped_rgba, out_w, out_h)?;
        let tex = Texture2DAsset::new(
            package_path.clone(),
            object_name.clone(),
            PixelFormat::Bc5,
            out_w as i32,
            out_h as i32,
            false,
            mips,
        );
        tex.write_to_files(&tex_out_dir.join(format!("{object_name}.uasset")))?;
        return Ok(CookedTextureInfo {
            package_path,
            object_name,
            is_diffuse: false,
            is_normal: true,
            is_orm: false,
            source_vpath: Some(vpath.to_string()),
        });
    }
    let (is_surface_diffuse, tone) =
        classify_ptx_surface_cooking(&upper_vpath, is_diffuse, is_snow);

    let (pixel_format, out_w, out_h, srgb, mips) = cook_diffuse_or_non_orm_ptx_mips(
        &ptx,
        &upper_vpath,
        is_diffuse && !is_normal,
        tone,
        is_surface_diffuse,
        opts,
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
    tex.write_to_files(&tex_out_dir.join(format!("{object_name}.uasset")))?;
    Ok(CookedTextureInfo {
        package_path,
        object_name,
        is_diffuse,
        is_normal,
        is_orm: false,
        source_vpath: Some(vpath.to_string()),
    })
}

/// Bundled inputs for cooking `.PRM` meshes directly from `StageSourceIr`.
pub(crate) struct PrmIrCookInput<'a> {
    pub pool: &'a rayon::ThreadPool,
    pub ir: &'a StageSourceIr,
    pub stage_name: &'a str,
    pub shift_m: [f32; 3],
    pub env_dir: &'a Path,
    pub env_ue_base: &'a str,
    pub donors: &'a DonorClonerPool,
    pub tex_lookup: &'a CookedTextureLookup,
    /// Shared matte terrain ORM (`T_<Stage>TerrainL`, `[255, 235, 0]`) bound on elevated road MICs.
    pub matte_orm: Option<&'a (String, String)>,
    /// Shared matte `PF_DXT5` foliage `NormalRoughness` bound on `M_SpeedTree` MICs.
    pub default_foliage_normal_roughness: Option<&'a (String, String)>,
    /// Shared flat normal (`T_<Stage>FlatNormal`) for elevated road slots without a source normal.
    pub flat_normal: Option<&'a (String, String)>,
    /// Pre-emitted shared `MI_<Stage>RoadSimple` reused by elevated procedural road actors so it is
    /// never overwritten by per-submesh elevated road MICs.
    pub shared_road_simple: Option<&'a StaticMeshMaterialRef>,
    /// V-coordinate scale applied to procedural road slots binding `shared_road_simple` (`0.5` for
    /// the detiled `2048x4096` strip, `1.0` fallback).
    pub road_simple_v_scale: f32,
    /// Unconformed raw terrain sampler used to partition ground vs bridge vs tunnel `.PRM` tris
    /// consistently with `RoadBakeScene::build`.
    pub terrain_sampler: Option<&'a TerrainSurfaceSampler>,
    /// Unconformed raw terrain heightfield paired with `terrain_sampler` for identical `sample_height_2m`
    /// fallback inside [`classify_prm_tri_zones_coherent`].
    pub raw_terrain: Option<&'a ExtractedTerrain>,
    /// Cooked multi-surface `RoadSimple` slots matching `RoadBakeScene::road_simple_material_slots()`.
    pub road_simple_slots: &'a [RoadSimpleCookedSlot],
    /// Baked `GravelOrDirt` `Section 1` triangles (WRCG world meters) used to clip intersecting
    /// horizontal `SplineSkinned` curb/gutter ribbons cleanly at mixed tarmac/gravel junctions.
    pub gravel_section1_tris: &'a [WorldTri],
    pub fallback_mat_pkg: &'a str,
    pub fallback_mat_obj: &'a str,
}

#[derive(Debug, Clone)]
struct ResolvedPrmSlot {
    mat_ref: StaticMeshMaterialRef,
    uv_scale: [f32; 2],
    uv_offset: [f32; 2],
    z_bias_m: f32,
    world_planar_uv_tile_m: Option<f32>,
}

/// Stock ACR 0.7 flowing water master material bound on `WATERFLOWMAP.PFX` rivers.
const STOCK_M_WATER_PKG: &str = "/Game/Environments/RallyShared/Materials/M_Water";
const STOCK_M_WATER_OBJ: &str = "M_Water";
/// `+8 mm` lift applied to `SplineSkinned` painted road-line ribbons to prevent Z-fighting.
const ROAD_LINE_Z_BIAS_M: f32 = 0.008;
/// `+12 mm` lift applied to `SplineSkinned` curb/gutter/sidewalk ribbons so they clear overlapping
/// `Section 1` and `section0_shoulder` road slabs cleanly.
const CURB_Z_BIAS_M: f32 = 0.012;
/// Minimum mean `|nz|` required for `SplineSkinned` curb/sidewalk ribbons so vertical walls
/// (e.g. `CONCRETE_GRID_CURVE_L.PSI`) never match.
const CURB_MIN_MEAN_ABS_NZ: f32 = 0.35;

fn prm_mean_abs_nz(asset: &ExtractedPrmAsset) -> Option<f32> {
    let mut sum_abs_nz = 0.0f64;
    let mut tri_count = 0usize;
    for section in &asset.prm.sections {
        let Some(lod0) = section.lods.first() else {
            continue;
        };
        let xf = section.transform;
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
                let nrm = (b - a).cross(c - a);
                let len = nrm.length();
                if len > 1e-6 && len.is_finite() {
                    sum_abs_nz += f64::from((nrm.z / len).abs());
                    tri_count += 1;
                }
            }
        }
    }
    (tri_count > 0).then(|| (sum_abs_nz / tri_count as f64) as f32)
}

fn is_spline_curb_ribbon(asset: &ExtractedPrmAsset) -> bool {
    if asset.kind != PrmSourceKind::SplineSkinned {
        return false;
    }
    let up = asset.virtual_path.to_ascii_uppercase();
    let matches_name = [
        "KERB",
        "CURB",
        "BORDER_ROAD",
        "SIDEWALK",
        "GUTTER",
        "DRAIN",
        "CANIVEAU",
    ]
    .iter()
    .any(|tok| up.contains(tok));
    matches_name && prm_mean_abs_nz(asset).is_none_or(|nz| nz > CURB_MIN_MEAN_ABS_NZ)
}

fn spline_ribbon_z_bias_m(
    asset: &ExtractedPrmAsset,
    extracted: Option<&ExtractedPbrMaterial>,
) -> f32 {
    if is_spline_road_line_ribbon(asset, extracted) {
        ROAD_LINE_Z_BIAS_M
    } else if is_spline_curb_ribbon(asset) {
        CURB_Z_BIAS_M
    } else {
        0.0
    }
}

fn prm_uses_junction_conformer(asset: &ExtractedPrmAsset) -> bool {
    asset.kind != PrmSourceKind::SplineSkinned
}

fn normal_xy_p90(rgba: &[u8]) -> f32 {
    let px_count = rgba.len() / 4;
    if px_count == 0 {
        return 0.0;
    }
    let step = (px_count / 4096).max(1);
    let mut mags = Vec::with_capacity(px_count / step + 1);
    for px in rgba.as_chunks::<4>().0.iter().step_by(step) {
        let nx = (f32::from(px[0]) / 127.5) - 1.0;
        let ny = (f32::from(px[1]) / 127.5) - 1.0;
        mags.push((nx * nx + ny * ny).sqrt());
    }
    mags.sort_by(f32::total_cmp);
    let idx = ((mags.len().saturating_sub(1)) * 9) / 10;
    mags[idx]
}

fn should_flatten_bbnrm_normal(upper_vpath: &str, rgba: &[u8]) -> bool {
    if upper_vpath.contains("_BBNRM") {
        return true;
    }
    let is_foliage_tex = ["LEAF", "LEAVES", "FOLIAGE", "BUSH", "GRASS", "PLANT"]
        .iter()
        .any(|t| upper_vpath.contains(t));
    is_foliage_tex && normal_xy_p90(rgba) > 0.70
}

fn flatten_normal_rgba_toward_up(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        px[0] = 128;
        px[1] = 128;
        px[2] = 255;
        px[3] = 255;
    }
}

fn is_powerline_or_cable_name(hay_upper: &str) -> bool {
    hay_upper.contains("HIGHVOLTAGE")
        || hay_upper.contains("HIGHTVOLTAGE")
        || hay_upper.contains("POWERLINE")
        || hay_upper.contains("SPAWNERLINES")
        || hay_upper.contains("CABLE")
}

fn is_spline_road_line_ribbon(
    asset: &ExtractedPrmAsset,
    extracted: Option<&ExtractedPbrMaterial>,
) -> bool {
    if asset.kind != PrmSourceKind::SplineSkinned {
        return false;
    }
    let hay = format!(
        "{} {} {}",
        asset.virtual_path,
        extracted.map_or("", |e| e.source_path.as_str()),
        extracted.map_or("", |e| e.shader.as_str())
    )
    .to_ascii_uppercase();
    if is_powerline_or_cable_name(&hay) {
        return false;
    }
    if ["LINE", "SOLID", "MARKING"].iter().any(|t| hay.contains(t)) {
        return true;
    }
    extracted.is_some_and(|e| e.alpha_tested && e.has_blend)
}

fn is_spline_cutout_or_line_hint(
    asset: &ExtractedPrmAsset,
    extracted: &ExtractedPbrMaterial,
) -> bool {
    let hay = format!(
        "{} {} {}",
        asset.virtual_path, extracted.source_path, extracted.shader
    )
    .to_ascii_uppercase();
    if is_powerline_or_cable_name(&hay) {
        return false;
    }
    [
        "LINE", "SOLID", "MARKING", "SIDEWALK", "CUTOUT", "FENCE", "NET", "ALPHA",
    ]
    .iter()
    .any(|t| hay.contains(t))
}

fn classify_spline_prm_archetype(
    asset: &ExtractedPrmAsset,
    extracted: &ExtractedPbrMaterial,
    has_emissive_tex: bool,
) -> DonorArchetype {
    if extracted.class == WrcgMaterialClass::Water {
        return DonorArchetype::Water;
    }
    if extracted.class == WrcgMaterialClass::Glass {
        return DonorArchetype::Glass;
    }
    if extracted.class == WrcgMaterialClass::Emissive || has_emissive_tex {
        return DonorArchetype::Emissive;
    }
    if extracted.alpha_tested
        || (extracted.has_blend && is_spline_cutout_or_line_hint(asset, extracted))
        || extracted.two_sided
    {
        return DonorArchetype::MaskedTwoSided;
    }
    DonorArchetype::Opaque
}

/// Rank `.PRM` assets for junction tuck priority from actual route-centerline proximity:
/// route-carrying slabs first, then closest to the racing line, then road primary over
/// `OFF_ROAD_*` aprons, then deterministic asset index. Returns `ranks[asset_idx]` (`0` = highest).
pub(crate) fn prm_junction_priorities(
    per_asset: &[(bool, Vec<WorldTri>)],
    route: &[RoutePoint],
) -> Vec<usize> {
    let mut metrics: Vec<(usize, bool, bool, f32)> = per_asset
        .iter()
        .enumerate()
        .map(|(idx, (is_primary, tris))| {
            let (route_carries, min_dist_m) = asset_route_proximity_m(tris, route);
            (idx, *is_primary, route_carries, min_dist_m)
        })
        .collect();
    metrics.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| a.3.total_cmp(&b.3))
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut ranks = vec![0usize; per_asset.len()];
    for (rank, &(idx, _, _, _)) in metrics.iter().enumerate() {
        ranks[idx] = rank;
    }
    ranks
}

/// Build a [`PrmJunctionConformer`] across all `.PRM` road/intersection assets so overlapping
/// secondary/branch `.PRM` ends tuck cleanly `-0.8 cm` beneath higher-priority road slabs on
/// BOTH visual and `BakedData` road meshes. Priority follows actual route-centerline coverage
/// and proximity (plus smooth junction matching) instead of blindly demoting every `OFF_ROAD_*`.
pub(crate) fn build_prm_junction_conformer(
    prm_assets: &[ExtractedPrmAsset],
    route: &[RoutePoint],
) -> PrmJunctionConformer {
    let per_asset: Vec<(bool, Vec<WorldTri>)> = prm_assets
        .iter()
        .map(|asset| {
            if asset.kind == PrmSourceKind::SplineSkinned {
                return (false, Vec::new());
            }
            let up = asset.virtual_path.to_ascii_uppercase();
            let is_primary = asset.kind == PrmSourceKind::Intersection || !up.contains("OFF_ROAD");
            let mut tris = Vec::new();
            for section in &asset.prm.sections {
                let Some(lod0) = section.lods.first() else {
                    continue;
                };
                let xf = section.transform;
                for sub in &lod0.submeshes {
                    let n = sub.positions.len();
                    for tri in sub.indices.as_chunks::<3>().0 {
                        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                        if i0 < n && i1 < n && i2 < n {
                            let a = xf
                                .transform_point3(Vec3::from_array(sub.positions[i0]))
                                .to_array();
                            let b = xf
                                .transform_point3(Vec3::from_array(sub.positions[i1]))
                                .to_array();
                            let c = xf
                                .transform_point3(Vec3::from_array(sub.positions[i2]))
                                .to_array();
                            tris.push((a, b, c));
                        }
                    }
                }
            }
            (is_primary, tris)
        })
        .collect();
    let ranks = prm_junction_priorities(&per_asset, route);
    PrmJunctionConformer::build_with_priorities(&per_asset, &ranks)
}

const CURB_GRAVEL_CLIP_XY_M: f32 = 2.20;
const CURB_GRAVEL_CLIP_DZ_M: f32 = 0.45;
const CURB_GRAVEL_TAPER_OUTER_M: f32 = 3.60;
const CURB_GRAVEL_TAPER_DROP_M: f32 = 0.16;
const CURB_GRAVEL_GRID_CELL_M: f32 = 2.0;

struct GravelSec1ClipGrid<'a> {
    tris: &'a [WorldTri],
    cells: HashMap<(i32, i32), Vec<u32>>,
}

impl<'a> GravelSec1ClipGrid<'a> {
    fn build(tris: &'a [WorldTri]) -> Option<Self> {
        if tris.is_empty() {
            return None;
        }
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (ti, &(a, b, c)) in tris.iter().enumerate() {
            let cx0 = (a[0].min(b[0]).min(c[0]) / CURB_GRAVEL_GRID_CELL_M).floor() as i32;
            let cx1 = (a[0].max(b[0]).max(c[0]) / CURB_GRAVEL_GRID_CELL_M).floor() as i32;
            let cy0 = (a[1].min(b[1]).min(c[1]) / CURB_GRAVEL_GRID_CELL_M).floor() as i32;
            let cy1 = (a[1].max(b[1]).max(c[1]) / CURB_GRAVEL_GRID_CELL_M).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    cells.entry((cx, cy)).or_default().push(ti as u32);
                }
            }
        }
        Some(Self { tris, cells })
    }

    fn min_xy_dist_to_gravel(&self, p: [f32; 3], max_xy_m: f32) -> Option<f32> {
        let cx0 = ((p[0] - max_xy_m) / CURB_GRAVEL_GRID_CELL_M).floor() as i32;
        let cx1 = ((p[0] + max_xy_m) / CURB_GRAVEL_GRID_CELL_M).floor() as i32;
        let cy0 = ((p[1] - max_xy_m) / CURB_GRAVEL_GRID_CELL_M).floor() as i32;
        let cy1 = ((p[1] + max_xy_m) / CURB_GRAVEL_GRID_CELL_M).floor() as i32;
        let max_d2 = max_xy_m * max_xy_m;
        let mut best_d2 = f32::INFINITY;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let Some(list) = self.cells.get(&(cx, cy)) else {
                    continue;
                };
                for &ti in list {
                    let &(a, b, c) = &self.tris[ti as usize];
                    let tz_min = a[2].min(b[2]).min(c[2]);
                    let tz_max = a[2].max(b[2]).max(c[2]);
                    if p[2] + CURB_GRAVEL_CLIP_DZ_M < tz_min
                        || p[2] - CURB_GRAVEL_CLIP_DZ_M > tz_max
                    {
                        continue;
                    }
                    let d2 = point_to_tri_xy_dist_sq(
                        p[0],
                        p[1],
                        [a[0], a[1]],
                        [b[0], b[1]],
                        [c[0], c[1]],
                    );
                    if d2 <= max_d2 && d2 < best_d2 {
                        best_d2 = d2;
                    }
                }
            }
        }
        best_d2.is_finite().then(|| best_d2.sqrt())
    }

    fn point_hits_gravel(&self, p: [f32; 3]) -> bool {
        self.min_xy_dist_to_gravel(p, CURB_GRAVEL_CLIP_XY_M)
            .is_some()
    }

    fn curb_vertex_taper_drop_m(&self, p: [f32; 3]) -> f32 {
        let Some(d) = self.min_xy_dist_to_gravel(p, CURB_GRAVEL_TAPER_OUTER_M) else {
            return 0.0;
        };
        if d >= CURB_GRAVEL_TAPER_OUTER_M {
            return 0.0;
        }
        let t = (d - CURB_GRAVEL_CLIP_XY_M) / (CURB_GRAVEL_TAPER_OUTER_M - CURB_GRAVEL_CLIP_XY_M);
        CURB_GRAVEL_TAPER_DROP_M * (1.0 - smoothstep01(t))
    }

    fn tri_hits_gravel(&self, a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> bool {
        let centroid = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        self.point_hits_gravel(centroid)
            || self.point_hits_gravel(a)
            || self.point_hits_gravel(b)
            || self.point_hits_gravel(c)
    }
}

/// Cook elevated `.PRM` road bridges, buried tunnel road floors, and `SplineSkinned` `.PRM`
/// meshes (walls, road lines, kerbs, sidewalks, rivers, tunnels, cables) into visual
/// `StaticMeshAsset` actors.
///
/// Ground-level procedural road triangles are baked directly into terrain tiles by
/// [`crate::road_bake::RoadBakeScene`]. Both `ElevatedBridge` and `BuriedTunnel` triangles are
/// emitted using the exact same [`classify_prm_tri_zones_coherent`] classifier against the raw
/// terrain heightfield so `Section 1 ∪ ElevatedBridge ∪ BuriedTunnel == 100%` of road triangles.
pub(crate) fn cook_ir_prm_meshes(
    input: &PrmIrCookInput<'_>,
) -> Result<(Vec<PlacedActorEntry>, usize)> {
    if input.ir.prm_assets.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let road_dir = input.env_dir.join("Meshes").join("Road");
    let road_mat_dir = input.env_dir.join("Materials").join("Road");
    fs::create_dir_all(&road_dir)?;
    fs::create_dir_all(&road_mat_dir)?;

    let fallback_ref = StaticMeshMaterialRef {
        package_path: input.fallback_mat_pkg.to_string(),
        asset_name: input.fallback_mat_obj.to_string(),
        slot_name: "RoadMat".to_string(),
        class_name: MaterialImportClass::MaterialInstanceConstant,
    };
    let conformer = build_prm_junction_conformer(&input.ir.prm_assets, &input.ir.route_centerline);
    let gravel_clip_grid = GravelSec1ClipGrid::build(input.gravel_section1_tris);
    let mat_ue_base = format!("{}/Materials/Road", input.env_ue_base);
    let plans: Vec<Vec<ElevatedSubmeshPlan<'_>>> = input
        .ir
        .prm_assets
        .iter()
        .map(|asset| {
            compute_elevated_submesh_plans(
                asset,
                input.terrain_sampler,
                input.raw_terrain,
                gravel_clip_grid.as_ref(),
            )
        })
        .collect();
    let mut mat_cache = RoadSimpleMaterialCache {
        donors: input.donors,
        out_dir: &road_mat_dir,
        ue_base: &mat_ue_base,
        stage_name: input.stage_name,
        matte_orm: input.matte_orm,
        flat_normal: input.flat_normal,
        shared_road_simple: input.shared_road_simple,
        road_simple_v_scale: input.road_simple_v_scale,
        cache: HashMap::new(),
        cloned_count: 0,
    };
    let mut pbr_cache =
        PbrMaterialCache::new(input.donors, road_mat_dir.clone(), mat_ue_base.clone())
            .with_default_matte_orm(input.matte_orm.cloned())
            .with_default_foliage_normal_roughness(input.default_foliage_normal_roughness.cloned());
    let mut resolved: Vec<HashMap<(usize, bool), ResolvedPrmSlot>> =
        Vec::with_capacity(plans.len());
    let cobble_tile_m = world_cobble_tile_m(input.ir.terrain_tiling);
    for (asset, plan) in input.ir.prm_assets.iter().zip(plans.iter()) {
        let mut slots: HashMap<(usize, bool), ResolvedPrmSlot> = HashMap::new();
        let mut seen: HashSet<(usize, bool)> = HashSet::new();
        for p in plan {
            let is_world_paving = asset
                .prm
                .materials
                .get(p.mat_idx)
                .is_some_and(|pm| is_world_space_paving_submesh(p.sub, pm));
            if !seen.insert((p.mat_idx, is_world_paving)) {
                continue;
            }
            let slot = resolve_prm_slot(
                asset,
                p.mat_idx,
                is_world_paving.then_some(cobble_tile_m),
                &mut mat_cache,
                &mut pbr_cache,
                input,
                &fallback_ref,
            )?;
            slots.insert((p.mat_idx, is_world_paving), slot);
        }
        resolved.push(slots);
    }
    let prm_materials_cloned = mat_cache.cloned_count + pbr_cache.cloned_count();
    let ctx = ElevatedCookCtx {
        stage_name: input.stage_name,
        shift_m: input.shift_m,
        env_ue_base: input.env_ue_base,
        road_dir: &road_dir,
        junction_conformer: &conformer,
        fallback_ref: &fallback_ref,
    };
    let count = input.ir.prm_assets.len();
    let cooked = input.pool.install(|| {
        (0..count)
            .into_par_iter()
            .filter_map(|idx| {
                cook_elevated_prm_actor(
                    idx,
                    &input.ir.prm_assets[idx],
                    &plans[idx],
                    &resolved[idx],
                    &ctx,
                )
            })
            .collect()
    });
    Ok((cooked, prm_materials_cloned))
}

struct ElevatedSubmeshPlan<'a> {
    xf: Mat4,
    mat_idx: usize,
    sub: &'a PrmSubmesh,
    indices: Vec<u32>,
    positions_override: Option<Vec<[f32; 3]>>,
}

fn clip_and_taper_curb_submesh(
    sub: &PrmSubmesh,
    xf: Mat4,
    grid: &GravelSec1ClipGrid<'_>,
) -> (Vec<u32>, Option<Vec<[f32; 3]>>) {
    let world: Vec<[f32; 3]> = sub
        .positions
        .iter()
        .map(|&p| xf.transform_point3(Vec3::from_array(p)).to_array())
        .collect();
    let mut kept = Vec::new();
    let mut referenced = vec![false; world.len()];
    for tri in sub.indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 < world.len()
            && i1 < world.len()
            && i2 < world.len()
            && !grid.tri_hits_gravel(world[i0], world[i1], world[i2])
        {
            kept.extend_from_slice(tri);
            referenced[i0] = true;
            referenced[i1] = true;
            referenced[i2] = true;
        }
    }
    if kept.is_empty() {
        return (kept, None);
    }
    let mut tapered: Option<Vec<[f32; 3]>> = None;
    let inv_xf = xf.inverse();
    let use_inv = xf != Mat4::IDENTITY && inv_xf.is_finite();
    for (vi, &is_ref) in referenced.iter().enumerate() {
        if !is_ref {
            continue;
        }
        let drop_m = grid.curb_vertex_taper_drop_m(world[vi]);
        if drop_m > 0.0 {
            let pos = tapered.get_or_insert_with(|| sub.positions.clone());
            if use_inv {
                let mut wp = world[vi];
                wp[2] -= drop_m;
                pos[vi] = inv_xf.transform_point3(Vec3::from_array(wp)).to_array();
            } else {
                pos[vi][2] -= drop_m;
            }
        }
    }
    (kept, tapered)
}

fn compute_elevated_submesh_plans<'a>(
    asset: &'a ExtractedPrmAsset,
    terrain_sampler: Option<&TerrainSurfaceSampler>,
    raw_terrain: Option<&ExtractedTerrain>,
    gravel_clip_grid: Option<&GravelSec1ClipGrid<'_>>,
) -> Vec<ElevatedSubmeshPlan<'a>> {
    let is_spline = asset.kind == PrmSourceKind::SplineSkinned;
    let clip_curb = is_spline && is_spline_curb_ribbon(asset) && gravel_clip_grid.is_some();
    let mut out = Vec::new();
    for section in &asset.prm.sections {
        let Some(lod0) = section.lods.first() else {
            continue;
        };
        let xf = section.transform;
        for sub in &lod0.submeshes {
            if sub.positions.is_empty() || sub.indices.len() < 3 {
                continue;
            }
            let (indices, positions_override): (Vec<u32>, Option<Vec<[f32; 3]>>) = if is_spline {
                if clip_curb && let Some(grid) = gravel_clip_grid {
                    clip_and_taper_curb_submesh(sub, xf, grid)
                } else {
                    (sub.indices.clone(), None)
                }
            } else if let (Some(sampler), Some(terrain)) = (terrain_sampler, raw_terrain) {
                let world: Vec<[f32; 3]> = sub
                    .positions
                    .iter()
                    .map(|&p| xf.transform_point3(Vec3::from_array(p)).to_array())
                    .collect();
                let mut valid_tris: Vec<[u32; 3]> = Vec::new();
                let mut world_tris: Vec<WorldTri> = Vec::new();
                for tri in sub.indices.as_chunks::<3>().0 {
                    let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    if i0 < world.len() && i1 < world.len() && i2 < world.len() {
                        valid_tris.push(*tri);
                        world_tris.push((world[i0], world[i1], world[i2]));
                    }
                }
                let zones = classify_prm_tri_zones_coherent(&world_tris, sampler, terrain);
                let mut kept = Vec::new();
                for (tri, zone) in valid_tris.into_iter().zip(zones) {
                    if matches!(zone, PrmTriZone::ElevatedBridge | PrmTriZone::BuriedTunnel) {
                        kept.extend_from_slice(&tri);
                    }
                }
                (kept, None)
            } else if let Some(sampler) = terrain_sampler {
                let world: Vec<[f32; 3]> = sub
                    .positions
                    .iter()
                    .map(|&p| xf.transform_point3(Vec3::from_array(p)).to_array())
                    .collect();
                let mut kept = Vec::new();
                for tri in sub.indices.as_chunks::<3>().0 {
                    let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    if i0 >= world.len() || i1 >= world.len() || i2 >= world.len() {
                        continue;
                    }
                    let cx = (world[i0][0] + world[i1][0] + world[i2][0]) / 3.0;
                    let cy = (world[i0][1] + world[i1][1] + world[i2][1]) / 3.0;
                    let cz = (world[i0][2] + world[i1][2] + world[i2][2]) / 3.0;
                    let keep = sampler
                        .sample_z(cx, cy)
                        .is_none_or(|tz| is_elevated_road_height(cz, tz));
                    if keep {
                        kept.extend_from_slice(tri);
                    }
                }
                (kept, None)
            } else {
                (sub.indices.clone(), None)
            };
            if !indices.is_empty() {
                out.push(ElevatedSubmeshPlan {
                    xf,
                    mat_idx: sub.material_index as usize,
                    sub,
                    indices,
                    positions_override,
                });
            }
        }
    }
    out
}

struct RoadSimpleMaterialCache<'a> {
    donors: &'a DonorClonerPool,
    out_dir: &'a Path,
    ue_base: &'a str,
    stage_name: &'a str,
    matte_orm: Option<&'a (String, String)>,
    flat_normal: Option<&'a (String, String)>,
    shared_road_simple: Option<&'a StaticMeshMaterialRef>,
    road_simple_v_scale: f32,
    cache: HashMap<(Option<String>, Option<String>), StaticMeshMaterialRef>,
    cloned_count: usize,
}

impl RoadSimpleMaterialCache<'_> {
    fn get_or_cook(
        &mut self,
        diffuse: Option<(&str, &str)>,
        normal: Option<(&str, &str)>,
    ) -> Result<Option<StaticMeshMaterialRef>> {
        if !self.donors.has_any() || (diffuse.is_none() && normal.is_none()) {
            return Ok(None);
        }
        let key = (
            diffuse.map(|(p, o)| format!("{p}::{o}")),
            normal.map(|(p, o)| format!("{p}::{o}")),
        );
        if let Some(existing) = self.cache.get(&key) {
            return Ok(Some(existing.clone()));
        }
        let idx = self.cache.len() + usize::from(self.shared_road_simple.is_some());
        let obj_name = if idx == 0 {
            format!("MI_{}RoadSimple", self.stage_name)
        } else {
            format!("MI_{}RoadSimple_{:02}", self.stage_name, idx + 1)
        };
        let pkg = format!("{}/{obj_name}", self.ue_base);
        let effective_normal = normal
            .map(|(p, o)| (p.to_string(), o.to_string()))
            .or_else(|| self.flat_normal.map(|(p, o)| (p.clone(), o.clone())));
        let req = TextureCloneRequest {
            target_package_path: pkg.clone(),
            target_object_name: obj_name.clone(),
            diffuse: diffuse.map(|(p, o)| (p.to_string(), o.to_string())),
            normal: effective_normal,
            orm: self.matte_orm.map(|(p, o)| (p.clone(), o.clone())),
            tint_rgba: Some([1.0, 1.0, 1.0, 1.0]),
            ..Default::default()
        };
        let out_uasset = self.out_dir.join(format!("{obj_name}.uasset"));
        if !self
            .donors
            .clone_and_write(DonorArchetype::Opaque, &req, &out_uasset)?
        {
            return Ok(None);
        }
        self.cloned_count += 1;
        let mat_ref = StaticMeshMaterialRef {
            package_path: pkg,
            asset_name: obj_name,
            slot_name: "RoadMat".to_string(),
            class_name: MaterialImportClass::MaterialInstanceConstant,
        };
        self.cache.insert(key, mat_ref.clone());
        Ok(Some(mat_ref))
    }
}

fn match_road_simple_slot<'a>(
    diff_uri: Option<&str>,
    road_simple_slots: &'a [RoadSimpleCookedSlot],
) -> Option<&'a RoadSimpleCookedSlot> {
    if road_simple_slots.is_empty() {
        return None;
    }
    if let Some(uri) = diff_uri {
        let key = normalize_vpath_key(uri);
        if let Some(found) = road_simple_slots
            .iter()
            .find(|s| !s.diffuse_uri_key.is_empty() && s.diffuse_uri_key == key)
        {
            return Some(found);
        }
    }
    road_simple_slots.first()
}

fn resolve_proc_prm_slot(
    diff_uri: Option<&str>,
    nrm_uri: Option<&str>,
    world_planar_uv_tile_m: Option<f32>,
    road_cache: &mut RoadSimpleMaterialCache<'_>,
    input: &PrmIrCookInput<'_>,
    fallback_ref: &StaticMeshMaterialRef,
) -> Result<ResolvedPrmSlot> {
    if world_planar_uv_tile_m.is_none()
        && let Some(matched) = match_road_simple_slot(diff_uri, input.road_simple_slots)
    {
        return Ok(ResolvedPrmSlot {
            mat_ref: matched.material_ref.clone(),
            uv_scale: [1.0, matched.v_scale],
            uv_offset: [0.0, 0.0],
            z_bias_m: 0.0,
            world_planar_uv_tile_m: None,
        });
    }
    if world_planar_uv_tile_m.is_some()
        && let Some(matched) = match_exact_road_simple_slot(diff_uri, input.road_simple_slots)
    {
        return Ok(ResolvedPrmSlot {
            mat_ref: matched.material_ref.clone(),
            uv_scale: [1.0, matched.v_scale],
            uv_offset: [0.0, 0.0],
            z_bias_m: 0.0,
            world_planar_uv_tile_m,
        });
    }
    if world_planar_uv_tile_m.is_none()
        && let Some(shared) = road_cache.shared_road_simple
    {
        return Ok(ResolvedPrmSlot {
            mat_ref: shared.clone(),
            uv_scale: [1.0, road_cache.road_simple_v_scale],
            uv_offset: [0.0, 0.0],
            z_bias_m: 0.0,
            world_planar_uv_tile_m: None,
        });
    }
    let diff = diff_uri.and_then(|u| input.tex_lookup.resolve(u));
    let nrm = nrm_uri.and_then(|u| input.tex_lookup.resolve(u));
    let mat_ref = road_cache
        .get_or_cook(diff, nrm)?
        .unwrap_or_else(|| fallback_ref.clone());
    Ok(ResolvedPrmSlot {
        mat_ref,
        uv_scale: [1.0, 1.0],
        uv_offset: [0.0, 0.0],
        z_bias_m: 0.0,
        world_planar_uv_tile_m,
    })
}

fn match_exact_road_simple_slot<'a>(
    diff_uri: Option<&str>,
    road_simple_slots: &'a [RoadSimpleCookedSlot],
) -> Option<&'a RoadSimpleCookedSlot> {
    let uri = diff_uri?;
    let key = normalize_vpath_key(uri);
    road_simple_slots
        .iter()
        .find(|s| !s.diffuse_uri_key.is_empty() && s.diffuse_uri_key == key)
}

fn resolve_spline_water_slot(
    ext: &ExtractedPbrMaterial,
    pbr_cache: &mut PbrMaterialCache<'_>,
    stage_name: &str,
    uv_scale: [f32; 2],
    uv_offset: [f32; 2],
) -> Result<ResolvedPrmSlot> {
    let stem = Path::new(&ext.source_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("River");
    let prefix = format!("MI_{stage_name}Water");
    let mat_ref = pbr_cache
        .get_or_cook(&CachedMaterialSpec {
            archetype: DonorArchetype::Water,
            name_hint: stem,
            prefix: &prefix,
            diffuse: None,
            normal: None,
            orm: None,
            emissive: None,
            emissive_color: None,
            tint_rgba: None,
            uv_tiling: None,
        })?
        .map_or_else(
            || StaticMeshMaterialRef {
                package_path: STOCK_M_WATER_PKG.to_string(),
                asset_name: STOCK_M_WATER_OBJ.to_string(),
                slot_name: "WaterMat".to_string(),
                class_name: MaterialImportClass::Material,
            },
            |(pkg, obj)| StaticMeshMaterialRef {
                package_path: pkg,
                asset_name: obj,
                slot_name: "WaterMat".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
        );
    Ok(ResolvedPrmSlot {
        mat_ref,
        uv_scale,
        uv_offset,
        z_bias_m: 0.0,
        world_planar_uv_tile_m: None,
    })
}

fn resolve_spline_prm_slot(
    asset: &ExtractedPrmAsset,
    ext: &ExtractedPbrMaterial,
    uris: (Option<&str>, Option<&str>, Option<&str>),
    pbr_cache: &mut PbrMaterialCache<'_>,
    input: &PrmIrCookInput<'_>,
    fallback_ref: &StaticMeshMaterialRef,
) -> Result<ResolvedPrmSlot> {
    let (diff_uri, nrm_uri, ior_uri) = uris;
    let (uv_scale, uv_offset) = compute_prm_slot_uv_tiling(false, Some(ext));
    let z_bias_m = spline_ribbon_z_bias_m(asset, Some(ext));
    if ext.class == WrcgMaterialClass::Water {
        return resolve_spline_water_slot(ext, pbr_cache, input.stage_name, uv_scale, uv_offset);
    }
    let diff = diff_uri.and_then(|vp| {
        if let Some(alpha_vp) = ext.alpha_map.as_deref().filter(|u| !u.trim().is_empty()) {
            let merged_key = merged_alpha_diffuse_key(vp, alpha_vp);
            if let Some(hit) = input.tex_lookup.resolve(&merged_key) {
                return Some(hit);
            }
        }
        input.tex_lookup.resolve(vp)
    });
    let is_bbnrm =
        ext.use_bbnrm() || nrm_uri.is_some_and(|vp| vp.to_ascii_uppercase().contains("_BBNRM"));
    let nrm = if is_bbnrm {
        input.flat_normal.map(|(p, o)| (p.as_str(), o.as_str()))
    } else {
        nrm_uri
            .and_then(|u| input.tex_lookup.resolve(u))
            .or_else(|| input.flat_normal.map(|(p, o)| (p.as_str(), o.as_str())))
    };
    let orm = ior_uri.and_then(|u| input.tex_lookup.resolve(u));
    let emissive = ext
        .emissive_map
        .as_deref()
        .and_then(|u| input.tex_lookup.resolve(u));
    let mut archetype = classify_spline_prm_archetype(asset, ext, emissive.is_some());
    let mut tint_rgba = [1.0, 1.0, 1.0, 1.0];
    let has_any_tex = diff.is_some()
        || nrm_uri.and_then(|u| input.tex_lookup.resolve(u)).is_some()
        || emissive.is_some();
    if archetype != DonorArchetype::Glass && !has_any_tex {
        // External untextured `.PMA` spline meshes (e.g. Sweden `HIGHTVOLTAGE_CABLES.PMA`,
        // `CABLE.PFX` with `DiffuseColor = (0,0,0,1)`) must emit a dedicated solid-tinted MIC
        // instead of falling back to the stage road material (`MI_<Stage>Road`).
        if ext.source_path.to_ascii_uppercase().ends_with(".PMA") {
            archetype = DonorArchetype::TintedOpaque;
            tint_rgba = ext.tint_rgba;
        } else {
            return Ok(ResolvedPrmSlot {
                mat_ref: fallback_ref.clone(),
                uv_scale,
                uv_offset,
                z_bias_m,
                world_planar_uv_tile_m: None,
            });
        }
    }
    let stem = Path::new(&ext.source_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("SplineMat");
    let prefix = format!("MI_{}Spline", input.stage_name);
    let emissive_color = (archetype == DonorArchetype::Emissive).then_some([3.0, 3.0, 3.0, 1.0]);
    let mat_ref = pbr_cache
        .get_or_cook(&CachedMaterialSpec {
            archetype,
            name_hint: stem,
            prefix: &prefix,
            diffuse: diff,
            normal: nrm,
            orm,
            emissive,
            emissive_color,
            tint_rgba: Some(tint_rgba),
            uv_tiling: None,
        })?
        .map_or_else(
            || fallback_ref.clone(),
            |(pkg, obj)| StaticMeshMaterialRef {
                package_path: pkg,
                asset_name: obj,
                slot_name: "RoadMat".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
        );
    Ok(ResolvedPrmSlot {
        mat_ref,
        uv_scale,
        uv_offset,
        z_bias_m,
        world_planar_uv_tile_m: None,
    })
}

fn resolve_prm_slot(
    asset: &ExtractedPrmAsset,
    mat_idx: usize,
    world_planar_uv_tile_m: Option<f32>,
    road_cache: &mut RoadSimpleMaterialCache<'_>,
    pbr_cache: &mut PbrMaterialCache<'_>,
    input: &PrmIrCookInput<'_>,
    fallback_ref: &StaticMeshMaterialRef,
) -> Result<ResolvedPrmSlot> {
    let prm_mat = asset.prm.materials.get(mat_idx);
    let extracted = asset.materials.get(mat_idx);
    let is_proc = prm_mat.is_some_and(wrcg_formats::prm::PrmMaterial::is_procedural_road);
    let uris = if is_proc && world_planar_uv_tile_m.is_some() {
        select_world_space_paving_texture_uris(prm_mat, extracted)
    } else {
        select_prm_texture_uris(prm_mat, extracted, is_proc)
    };
    if is_proc {
        return resolve_proc_prm_slot(
            uris.0,
            uris.1,
            world_planar_uv_tile_m,
            road_cache,
            input,
            fallback_ref,
        );
    }
    if let Some(ext) = extracted {
        return resolve_spline_prm_slot(asset, ext, uris, pbr_cache, input, fallback_ref);
    }
    let (uv_scale, uv_offset) = compute_prm_slot_uv_tiling(false, None);
    let z_bias_m = spline_ribbon_z_bias_m(asset, None);
    let diff = uris.0.and_then(|u| input.tex_lookup.resolve(u));
    let nrm = uris.1.and_then(|u| input.tex_lookup.resolve(u));
    let mat_ref = road_cache
        .get_or_cook(diff, nrm)?
        .unwrap_or_else(|| fallback_ref.clone());
    Ok(ResolvedPrmSlot {
        mat_ref,
        uv_scale,
        uv_offset,
        z_bias_m,
        world_planar_uv_tile_m: None,
    })
}

struct ElevatedCookCtx<'a> {
    stage_name: &'a str,
    shift_m: [f32; 3],
    env_ue_base: &'a str,
    road_dir: &'a Path,
    junction_conformer: &'a PrmJunctionConformer,
    fallback_ref: &'a StaticMeshMaterialRef,
}

fn cook_elevated_prm_actor(
    idx: usize,
    asset: &ExtractedPrmAsset,
    plan: &[ElevatedSubmeshPlan<'_>],
    resolved_slots: &HashMap<(usize, bool), ResolvedPrmSlot>,
    ctx: &ElevatedCookCtx<'_>,
) -> Option<PlacedActorEntry> {
    if plan.is_empty() {
        return None;
    }
    let origin_cm = compute_prm_world_origin_cm(&asset.prm, ctx.shift_m);
    let is_road = prm_uses_junction_conformer(asset);
    let mut lod_builder = StaticMeshLodBuilder::new(3);
    let mut mat_refs = Vec::new();
    let mut running_index = 0u32;
    let mut grouped: BTreeMap<(usize, bool), Vec<usize>> = BTreeMap::new();
    for (pi, p) in plan.iter().enumerate() {
        let is_world_paving = asset
            .prm
            .materials
            .get(p.mat_idx)
            .is_some_and(|pm| is_world_space_paving_submesh(p.sub, pm));
        grouped
            .entry((p.mat_idx, is_world_paving))
            .or_default()
            .push(pi);
    }
    for (slot_key, plan_indices) in grouped {
        let slot = resolved_slots.get(&slot_key);
        let mat_ref = slot.map_or(ctx.fallback_ref, |s| &s.mat_ref);
        let uv_scale = slot.map_or([1.0, 1.0], |s| s.uv_scale);
        let uv_offset = slot.map_or([0.0, 0.0], |s| s.uv_offset);
        let z_bias_m = slot.map_or(0.0, |s| s.z_bias_m);
        let world_planar_uv_tile_m = slot.and_then(|s| s.world_planar_uv_tile_m);
        let first = running_index;
        let mut tris = 0usize;
        for pi in plan_indices {
            let p = &plan[pi];
            let uvs = p.sub.uv0();
            let positions = p.positions_override.as_deref().unwrap_or(&p.sub.positions);
            tris += lod_builder_add_prm_submesh(
                &mut lod_builder,
                &PrmSubmeshTransform {
                    xf: p.xf,
                    shift_m: ctx.shift_m,
                    origin_cm,
                    uv_scale,
                    uv_offset,
                    z_bias_m,
                    world_planar_uv_tile_m,
                    junction_conformer: is_road.then_some((ctx.junction_conformer, idx)),
                },
                positions,
                &p.sub.normals,
                &uvs,
                &p.indices,
            );
        }
        if tris > 0 {
            let slot_idx = mat_refs.len() as i32;
            mat_refs.push(mat_ref.clone());
            lod_builder.add_section(slot_idx, first, tris as u32, true, true);
            running_index += (tris * 3) as u32;
        }
    }
    if running_index == 0 || mat_refs.is_empty() {
        return None;
    }
    let raw_stem = Path::new(&asset.virtual_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("prm");
    let tag = match asset.kind {
        PrmSourceKind::Road => "R",
        PrmSourceKind::Intersection => "I",
        PrmSourceKind::SplineSkinned => "S",
    };
    let clean = sanitize_ue_asset_token(raw_stem);
    let mesh_name = format!("SM_{}Prm_{tag}_{idx:03}_{clean}", ctx.stage_name);
    let pkg_path = format!("{}/Meshes/Road/{mesh_name}", ctx.env_ue_base);
    let actor_name = format!("WrcgPrm_{tag}_{idx:03}_{clean}");
    let lod = lod_builder.build();
    let body_setup = BodySetupAggGeom {
        collision_profile: "NoCollision".to_string(),
        ..Default::default()
    };
    let sm = StaticMeshAsset::new(
        pkg_path.clone(),
        mesh_name.clone(),
        mat_refs,
        vec![lod],
        body_setup,
    );
    sm.write_to_files(&ctx.road_dir.join(format!("{mesh_name}.uasset")))
        .ok()?;
    Some((actor_name, pkg_path, mesh_name, origin_cm))
}

const WORLD_PAVING_MEAN_VC_RED_MIN: f32 = 240.0;

fn is_world_paving_uri(uri: &str) -> bool {
    let name = uri
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(uri)
        .to_ascii_uppercase();
    !name.contains("UNPAVE")
        && ["COBBLE", "PAVING", "PAVE", "BRICK", "STONE"]
            .iter()
            .any(|tok| name.contains(tok))
}

fn is_world_space_paving_submesh(sub: &PrmSubmesh, mat: &wrcg_formats::prm::PrmMaterial) -> bool {
    if !mat.is_procedural_road()
        || sub.colors_raw.is_empty()
        || sub.colors_raw.len() != sub.positions.len()
    {
        return false;
    }
    let Some(world_uri) = mat.world_diffuse_map() else {
        return false;
    };
    if !is_world_paving_uri(world_uri) {
        return false;
    }
    let sum_r: u64 = sub.colors_raw.iter().map(|c| u64::from(c[0])).sum();
    (sum_r as f32 / sub.colors_raw.len() as f32) >= WORLD_PAVING_MEAN_VC_RED_MIN
}

fn prm_material_has_world_space_paving_submesh(
    asset: &ExtractedPrmAsset,
    mat_idx: usize,
    prm_mat: &wrcg_formats::prm::PrmMaterial,
) -> bool {
    asset.prm.sections.iter().any(|sec| {
        sec.lods.first().is_some_and(|lod0| {
            lod0.submeshes.iter().any(|sub| {
                sub.material_index as usize == mat_idx
                    && is_world_space_paving_submesh(sub, prm_mat)
            })
        })
    })
}

fn select_world_space_paving_texture_uris<'a>(
    prm_mat: Option<&'a wrcg_formats::prm::PrmMaterial>,
    extracted: Option<&'a ExtractedPbrMaterial>,
) -> (Option<&'a str>, Option<&'a str>, Option<&'a str>) {
    (
        prm_mat
            .and_then(wrcg_formats::prm::PrmMaterial::world_diffuse_map)
            .or_else(|| prm_mat.and_then(wrcg_formats::prm::PrmMaterial::road_space_diffuse_map))
            .or_else(|| extracted.and_then(|e| e.diffuse_map.as_deref())),
        prm_mat
            .and_then(wrcg_formats::prm::PrmMaterial::world_normal_map)
            .or_else(|| prm_mat.and_then(wrcg_formats::prm::PrmMaterial::road_space_normal_map))
            .or_else(|| extracted.and_then(|e| e.normal_map.as_deref())),
        prm_mat
            .and_then(wrcg_formats::prm::PrmMaterial::world_ior_map)
            .or_else(|| prm_mat.and_then(wrcg_formats::prm::PrmMaterial::road_space_ior_map))
            .or_else(|| extracted.and_then(|e| e.ior_map.as_deref())),
    )
}

pub(crate) fn select_prm_texture_uris<'a>(
    prm_mat: Option<&'a wrcg_formats::prm::PrmMaterial>,
    extracted: Option<&'a ExtractedPbrMaterial>,
    is_proc_road: bool,
) -> (Option<&'a str>, Option<&'a str>, Option<&'a str>) {
    if is_proc_road {
        // WRCG procedural roads bind `MaterialMap1/2` (`RS_*` road-space diffuse with wheel
        // tracks & edge wear) to `uv0` cross-section UVs; `MaterialWorldMap` (`WS_*`) is only
        // the world-space micro-grain detail layer. Always prefer the road-space layer so road
        // meshes and baked terrain overlays share the same dark asphalt, falling back to the
        // world layer only when no road-space texture is present.
        (
            prm_mat
                .and_then(wrcg_formats::prm::PrmMaterial::road_space_diffuse_map)
                .or_else(|| prm_mat.and_then(wrcg_formats::prm::PrmMaterial::world_diffuse_map))
                .or_else(|| extracted.and_then(|e| e.diffuse_map.as_deref())),
            prm_mat
                .and_then(wrcg_formats::prm::PrmMaterial::road_space_normal_map)
                .or_else(|| prm_mat.and_then(wrcg_formats::prm::PrmMaterial::world_normal_map))
                .or_else(|| extracted.and_then(|e| e.normal_map.as_deref())),
            prm_mat
                .and_then(wrcg_formats::prm::PrmMaterial::road_space_ior_map)
                .or_else(|| prm_mat.and_then(wrcg_formats::prm::PrmMaterial::world_ior_map))
                .or_else(|| extracted.and_then(|e| e.ior_map.as_deref())),
        )
    } else {
        (
            extracted
                .and_then(|e| e.diffuse_map.as_deref())
                .or_else(|| {
                    prm_mat.and_then(wrcg_formats::prm::PrmMaterial::road_space_diffuse_map)
                }),
            extracted.and_then(|e| e.normal_map.as_deref()).or_else(|| {
                prm_mat.and_then(wrcg_formats::prm::PrmMaterial::road_space_normal_map)
            }),
            extracted
                .and_then(|e| e.ior_map.as_deref())
                .or_else(|| prm_mat.and_then(wrcg_formats::prm::PrmMaterial::road_space_ior_map)),
        )
    }
}

pub(crate) fn compute_prm_slot_uv_tiling(
    is_proc_road: bool,
    extracted: Option<&ExtractedPbrMaterial>,
) -> ([f32; 2], [f32; 2]) {
    if is_proc_road {
        return ([1.0, 1.0], [0.0, 0.0]);
    }
    if let Some(ext) = extracted {
        let ux = if ext.uv_tiling[0].is_finite() && ext.uv_tiling[0].abs() > 1e-3 {
            ext.uv_tiling[0]
        } else {
            1.0
        };
        let uy = if ext.uv_tiling[1].is_finite() && ext.uv_tiling[1].abs() > 1e-3 {
            ext.uv_tiling[1]
        } else {
            1.0
        };
        let ox = if ext.uv_tiling[2].is_finite() {
            ext.uv_tiling[2]
        } else {
            0.0
        };
        let oy = if ext.uv_tiling[3].is_finite() {
            ext.uv_tiling[3]
        } else {
            0.0
        };
        ([ux, uy], [ox, oy])
    } else {
        ([1.0, 1.0], [0.0, 0.0])
    }
}

pub(crate) fn compute_prm_slot_uv_scale(
    is_proc_road: bool,
    extracted: Option<&ExtractedPbrMaterial>,
) -> [f32; 2] {
    compute_prm_slot_uv_tiling(is_proc_road, extracted).0
}

fn compute_prm_world_origin_cm(prm: &PrmFile, shift_m: [f32; 3]) -> [f64; 3] {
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

/// Maximum vertical distance (m) allowed between a prop collider and local terrain/route Z
/// before treating it as an off-world corrupt mesh and excluding it from `BakedData`.
pub(crate) const OFF_WORLD_PROP_MAX_DZ_M: f32 = 500.0;
/// Full-fidelity terrain collision keep radius (m) around any route point (plus behind-start).
pub(crate) const TERRAIN_COLLISION_ROUTE_RADIUS_M: f64 = 150.0;
/// Full-fidelity terrain collision keep radius (m) around any `.PRM` road collision triangle.
pub(crate) const TERRAIN_COLLISION_ROAD_RADIUS_M: f64 = 100.0;
const TERRAIN_COLLISION_CELL_M: f64 = 16.0;

/// Compact dilated 2D mask (WRCG XY meters) keeping 100% of full-resolution terrain collision
/// triangles near the route corridor, Service Park / start / finish, and `.PRM` road meshes.
pub(crate) struct TerrainCollisionCorridor {
    origin_x: f64,
    origin_y: f64,
    width: usize,
    height: usize,
    keep: Vec<bool>,
}

impl TerrainCollisionCorridor {
    pub(crate) fn from_route_and_prms(
        route: &[RoutePoint],
        prm_assets: &[ExtractedPrmAsset],
    ) -> Option<Self> {
        let mut route_cells: HashSet<(i32, i32)> = HashSet::new();
        let mut road_cells: HashSet<(i32, i32)> = HashSet::new();
        let mut min_cx = i32::MAX;
        let mut min_cy = i32::MAX;
        let mut max_cx = i32::MIN;
        let mut max_cy = i32::MIN;
        let mut insert_cell = |set: &mut HashSet<(i32, i32)>, x: f64, y: f64| {
            if !x.is_finite() || !y.is_finite() {
                return;
            }
            let cx = (x / TERRAIN_COLLISION_CELL_M).floor() as i32;
            let cy = (y / TERRAIN_COLLISION_CELL_M).floor() as i32;
            if set.insert((cx, cy)) {
                min_cx = min_cx.min(cx);
                min_cy = min_cy.min(cy);
                max_cx = max_cx.max(cx);
                max_cy = max_cy.max(cy);
            }
        };

        for rp in route {
            insert_cell(&mut route_cells, rp.pos.x, rp.pos.y);
        }
        // Explicitly seed a behind-start point (-25 m) so Service Park always keeps full terrain.
        if route.len() >= 2 {
            let d = route[1].pos - route[0].pos;
            let len = d.x.hypot(d.y);
            if len > 1e-4 {
                insert_cell(
                    &mut route_cells,
                    route[0].pos.x - (d.x / len) * 25.0,
                    route[0].pos.y - (d.y / len) * 25.0,
                );
            }
        }
        for asset in prm_assets {
            for phys in &asset.prm.phys_meshes {
                for v in &phys.positions {
                    insert_cell(&mut road_cells, f64::from(v[0]), f64::from(v[1]));
                }
            }
        }
        if route_cells.is_empty() && road_cells.is_empty() {
            return None;
        }

        let max_pad_cells = ((TERRAIN_COLLISION_ROUTE_RADIUS_M
            .max(TERRAIN_COLLISION_ROAD_RADIUS_M)
            + TERRAIN_COLLISION_CELL_M)
            / TERRAIN_COLLISION_CELL_M)
            .ceil() as i32;
        let ox_cell = min_cx.saturating_sub(max_pad_cells);
        let oy_cell = min_cy.saturating_sub(max_pad_cells);
        let width_i64 = i64::from(max_cx) - i64::from(min_cx) + 1 + 2 * i64::from(max_pad_cells);
        let height_i64 = i64::from(max_cy) - i64::from(min_cy) + 1 + 2 * i64::from(max_pad_cells);
        // Guard against corrupt outlier coordinates blowing up memory (> ~64 MiB grid).
        if width_i64 <= 0 || height_i64 <= 0 || width_i64.saturating_mul(height_i64) > 16_000_000 {
            return None;
        }
        let width = width_i64 as usize;
        let height = height_i64 as usize;
        let mut grid = Self {
            origin_x: f64::from(ox_cell) * TERRAIN_COLLISION_CELL_M,
            origin_y: f64::from(oy_cell) * TERRAIN_COLLISION_CELL_M,
            width,
            height,
            keep: vec![false; width * height],
        };
        grid.dilate_cells(
            &route_cells,
            ox_cell,
            oy_cell,
            TERRAIN_COLLISION_ROUTE_RADIUS_M,
        );
        grid.dilate_cells(
            &road_cells,
            ox_cell,
            oy_cell,
            TERRAIN_COLLISION_ROAD_RADIUS_M,
        );
        Some(grid)
    }

    fn dilate_cells(
        &mut self,
        cells: &HashSet<(i32, i32)>,
        ox_cell: i32,
        oy_cell: i32,
        radius_m: f64,
    ) {
        // Add cell half-diagonal so every point inside the exact Euclidean radius hits `true`.
        let eff_r = radius_m + TERRAIN_COLLISION_CELL_M * std::f64::consts::FRAC_1_SQRT_2;
        let r_cells = (eff_r / TERRAIN_COLLISION_CELL_M).ceil() as i32;
        let max_d2 = eff_r * eff_r;
        let mut offsets: Vec<(i32, i32)> = Vec::new();
        for dy in -r_cells..=r_cells {
            for dx in -r_cells..=r_cells {
                let mx = f64::from(dx) * TERRAIN_COLLISION_CELL_M;
                let my = f64::from(dy) * TERRAIN_COLLISION_CELL_M;
                if mx * mx + my * my <= max_d2 {
                    offsets.push((dx, dy));
                }
            }
        }
        let w = self.width as i32;
        let h = self.height as i32;
        for &(cx, cy) in cells {
            let bx = cx - ox_cell;
            let by = cy - oy_cell;
            for &(dx, dy) in &offsets {
                let gx = bx + dx;
                let gy = by + dy;
                if gx >= 0 && gy >= 0 && gx < w && gy < h {
                    self.keep[(gy as usize) * self.width + (gx as usize)] = true;
                }
            }
        }
    }

    #[inline]
    pub(crate) fn keeps_point(&self, p: [f32; 3]) -> bool {
        let gx = ((f64::from(p[0]) - self.origin_x) / TERRAIN_COLLISION_CELL_M).floor() as isize;
        let gy = ((f64::from(p[1]) - self.origin_y) / TERRAIN_COLLISION_CELL_M).floor() as isize;
        if gx < 0 || gy < 0 || (gx as usize) >= self.width || (gy as usize) >= self.height {
            return false;
        }
        self.keep[(gy as usize) * self.width + (gx as usize)]
    }

    #[inline]
    pub(crate) fn keeps_triangle(&self, p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> bool {
        self.keeps_point(p0) || self.keeps_point(p1) || self.keeps_point(p2)
    }
}

fn is_prop_z_sane(
    pos_wrcg_m: [f32; 3],
    surface_sampler: Option<&TerrainSurfaceSampler>,
    route_z_bounds: Option<[f32; 2]>,
) -> bool {
    let [x, y, z] = pos_wrcg_m;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return false;
    }
    if let Some(sampler) = surface_sampler
        && let Some(tz) = sampler.sample_z(x, y)
    {
        return (z - tz).abs() <= OFF_WORLD_PROP_MAX_DZ_M;
    }
    if let Some([min_z, max_z]) = route_z_bounds {
        return z >= min_z - OFF_WORLD_PROP_MAX_DZ_M && z <= max_z + OFF_WORLD_PROP_MAX_DZ_M;
    }
    true
}

fn compute_route_z_bounds(route: &[RoutePoint]) -> Option<[f32; 2]> {
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for rp in route {
        let z = rp.pos.z as f32;
        if z.is_finite() {
            min_z = min_z.min(z);
            max_z = max_z.max(z);
        }
    }
    (min_z.is_finite() && max_z.is_finite()).then_some([min_z, max_z])
}

/// Inputs for [`add_ir_collision_to_baked_builder`].
pub(crate) struct IrCollisionInput<'a> {
    pub ir: &'a StageSourceIr,
    pub stage_name: &'a str,
    pub route: &'a [RoutePoint],
    pub excluded_prop_indices: &'a HashSet<usize>,
    pub surface_sampler: Option<&'a TerrainSurfaceSampler>,
    pub shift_m: [f32; 3],
    pub region: AcrRegion,
}

struct PropColliderGuard<'a> {
    surface_sampler: Option<&'a TerrainSurfaceSampler>,
    route_z_bounds: Option<[f32; 2]>,
    shift_m: [f32; 3],
    route_ue_cm: Vec<[f64; 3]>,
}

/// Feed `.PRM` road collision and filtered prop colliders into [`BakedCollisionBuilder`].
pub(crate) fn add_ir_collision_to_baked_builder(
    builder: &mut BakedCollisionBuilder,
    input: &IrCollisionInput<'_>,
) -> Result<()> {
    let ir = input.ir;
    let stage_name = input.stage_name;
    let shift_m = input.shift_m;
    let region = input.region;
    let conformer = build_prm_junction_conformer(&ir.prm_assets, input.route);
    for (p_idx, prm_asset) in ir.prm_assets.iter().enumerate() {
        let conform_this = prm_asset.kind != PrmSourceKind::SplineSkinned;
        for (m_idx, phys) in prm_asset.prm.phys_meshes.iter().enumerate() {
            if phys.positions.is_empty() || phys.triangles.is_empty() {
                continue;
            }
            let tokens = phys.surface_tokens();
            let prm_upper = prm_asset.virtual_path.to_ascii_uppercase();
            let mut by_physmat: BTreeMap<&'static str, Vec<[u32; 3]>> = BTreeMap::new();
            for (t_idx, &tri) in phys.triangles.iter().enumerate() {
                let mat_id = phys.tri_materials.get(t_idx).copied().unwrap_or(0) as usize;
                let surf_token = tokens.get(mat_id).map_or("ASPHALT", String::as_str);
                let physmat = resolve_prm_road_physmat(surf_token, &prm_upper, region);
                by_physmat.entry(physmat).or_default().push(tri);
            }
            for (b_idx, (physmat, tris)) in by_physmat.into_iter().enumerate() {
                let mut remap: HashMap<u32, u32> = HashMap::new();
                let mut verts: Vec<[f32; 3]> = Vec::new();
                let mut indices: Vec<u32> = Vec::with_capacity(tris.len() * 3);
                let npos = phys.positions.len() as u32;
                for tri in tris {
                    if tri[0] >= npos || tri[1] >= npos || tri[2] >= npos {
                        continue;
                    }
                    for orig in tri {
                        let lv = *remap.entry(orig).or_insert_with(|| {
                            let idx = verts.len() as u32;
                            let raw_v = phys.positions[orig as usize];
                            let v = if conform_this {
                                conformer.conform_point(p_idx, raw_v)
                            } else {
                                raw_v
                            };
                            verts.push([v[0] - shift_m[0], v[1] - shift_m[1], v[2] - shift_m[2]]);
                            idx
                        });
                        indices.push(lv);
                    }
                }
                if indices.len() >= 3 {
                    let owner = format!(
                        "PersistentLevel.{stage_name}Road_{p_idx:03}_{m_idx:02}_{b_idx:02}"
                    );
                    builder.add_ue_mesh(owner, &verts, indices, physmat, true)?;
                }
            }
        }
    }

    add_ir_prop_colliders(builder, input)
}

/// Lateral clearance radius (cm) from the route centerline for the final prop-collider OBB guard.
pub(crate) const CORRIDOR_OBB_LATERAL_CM: f64 = 210.0;
/// Car-body vertical envelope min height above road surface (cm).
pub(crate) const CORRIDOR_CAR_MIN_Z_CM: f64 = 25.0;
/// Car-body vertical envelope max height above road surface (cm).
pub(crate) const CORRIDOR_CAR_MAX_Z_CM: f64 = 185.0;

fn build_prop_collider_guard<'a>(input: &'a IrCollisionInput<'a>) -> PropColliderGuard<'a> {
    let shift_m = input.shift_m;
    PropColliderGuard {
        surface_sampler: input.surface_sampler,
        route_z_bounds: compute_route_z_bounds(input.route),
        shift_m,
        route_ue_cm: input
            .route
            .iter()
            .map(|p| {
                [
                    (p.pos.x - f64::from(shift_m[0])) * 100.0,
                    -(p.pos.y - f64::from(shift_m[1])) * 100.0,
                    (p.pos.z - f64::from(shift_m[2])) * 100.0,
                ]
            })
            .collect(),
    }
}

fn should_skip_ir_prop_collider(
    ir: &StageSourceIr,
    excluded_prop_indices: &HashSet<usize>,
    guard: &PropColliderGuard<'_>,
    prop_idx: usize,
    prop: &PlacedPropInstance,
) -> bool {
    if excluded_prop_indices.contains(&prop_idx)
        || is_horizon_backdrop_token(&prop.node_name)
        || is_horizon_backdrop_token(&prop.psi_path)
        || crate::prop_cook::classify_breakable_prop(
            &prop.node_name,
            &prop.psi_path,
            ir.is_prop_dynamic(prop),
        )
        .is_some()
    {
        return true;
    }
    let p_t = prop.world_transform.w_axis;
    // Horizon backdrops kept past the 500 m sibling-stage corridor stay strictly visual-only.
    !prop_within_route_xy_cm(
        [p_t.x, p_t.y],
        guard.shift_m,
        &guard.route_ue_cm,
        HORIZON_COLLISION_MAX_ROUTE_DIST_CM,
    )
}

fn add_ir_prop_colliders(
    builder: &mut BakedCollisionBuilder,
    input: &IrCollisionInput<'_>,
) -> Result<()> {
    let ir = input.ir;
    let stage_name = input.stage_name;
    let region = input.region;
    let guard = build_prop_collider_guard(input);
    let mut corridor_rejected = 0usize;
    let mut off_world_rejected = 0usize;
    let mut snowbank_cells: BTreeMap<(i32, i32), SnowbankCellMesh> = BTreeMap::new();

    for (prop_idx, prop) in ir.prop_instances.iter().enumerate() {
        if should_skip_ir_prop_collider(ir, input.excluded_prop_indices, &guard, prop_idx, prop) {
            continue;
        }
        let p_t = prop.world_transform.w_axis;
        if !is_prop_z_sane(
            [p_t.x, p_t.y, p_t.z],
            guard.surface_sampler,
            guard.route_z_bounds,
        ) {
            off_world_rejected += 1;
            continue;
        }
        let physmat = classify_prop_physmat(prop, region);
        let is_snowbank = physmat == "PM_SurfaceSnowBankSweden";
        let will_try_tri_hulls = prop.has_triangle_mesh_collider
            && !is_foliage_hism_prop(&prop.node_name, &prop.psi_path)
            && ir.prop_catalog.contains_key(&prop.psi_path);
        let mut snowbank_hull_handled = false;
        if will_try_tri_hulls && let Some(asset) = ir.prop_catalog.get(&prop.psi_path) {
            let (rej, ow, handled) = add_prop_triangle_hulls(
                builder,
                asset,
                prop,
                stage_name,
                physmat,
                &guard,
                &mut snowbank_cells,
            )?;
            corridor_rejected += rej;
            off_world_rejected += ow;
            snowbank_hull_handled = is_snowbank && handled;
        }
        if !snowbank_hull_handled {
            for (c_idx, col) in prop.simple_colliders.iter().enumerate() {
                let owner = format!("PersistentLevel.{stage_name}Prop_{}_{c_idx}", prop.node_id);
                if !add_prop_simple_collider(
                    builder,
                    col,
                    owner,
                    physmat,
                    guard.shift_m,
                    &guard.route_ue_cm,
                )? {
                    corridor_rejected += 1;
                }
            }
        }
        if !will_try_tri_hulls
            && prop.simple_colliders.is_empty()
            && !is_foliage_hism_prop(&prop.node_name, &prop.psi_path)
            && is_solid_obstacle_without_phac(&prop.node_name, &prop.psi_path)
            && let Some(asset) = ir.prop_catalog.get(&prop.psi_path)
            && !add_prop_visual_bounds_fallback_collider(
                builder,
                asset,
                prop,
                stage_name,
                physmat,
                guard.shift_m,
                &guard.route_ue_cm,
            )?
        {
            corridor_rejected += 1;
        }
    }
    flush_snowbank_cells(builder, snowbank_cells, stage_name)?;
    if corridor_rejected > 0 {
        eprintln!(
            "[rust-exporter] corridor OBB guard rejected {corridor_rejected} road-encroaching prop colliders"
        );
    }
    if off_world_rejected > 0 {
        eprintln!(
            "[rust-exporter] filtered {off_world_rejected} off-world prop colliders (|z - terrain_z| > {OFF_WORLD_PROP_MAX_DZ_M:.0} m)"
        );
    }
    Ok(())
}

/// Returns `Ok(true)` if the collider was added, or `Ok(false)` if rejected by the corridor guard.
fn add_prop_simple_collider(
    builder: &mut BakedCollisionBuilder,
    col: &PropSimpleCollider,
    owner: String,
    physmat: &'static str,
    shift_m: [f32; 3],
    route_ue_cm: &[[f64; 3]],
) -> Result<bool> {
    match *col {
        PropSimpleCollider::Box {
            world_transform,
            half_extents,
        } => {
            let trs = wrcg_transform_to_ue_trs(world_transform, shift_m);
            let hx_cm = [
                (f64::from(half_extents[0].abs()) * trs.scale[0].abs() * 100.0).max(5.0) as f32,
                (f64::from(half_extents[1].abs()) * trs.scale[1].abs() * 100.0).max(5.0) as f32,
                (f64::from(half_extents[2].abs()) * trs.scale[2].abs() * 100.0).max(5.0) as f32,
            ];
            if obb_encroaches_route_corridor(trs.location_cm, trs.rotation_deg, hx_cm, route_ue_cm)
            {
                return Ok(false);
            }
            builder.add_box_collider(
                "None",
                owner,
                physmat,
                SimpleBoxCollider::from_half_extents(trs.location_cm, trs.rotation_deg, hx_cm),
            )?;
        }
        PropSimpleCollider::Capsule {
            world_transform,
            half_height,
            radius,
        } => {
            let trs = wrcg_transform_to_ue_trs(world_transform, shift_m);
            let r_scale = trs.scale[0].abs().max(trs.scale[1].abs());
            let r_cm = (f64::from(radius.abs()) * r_scale * 100.0).max(5.0) as f32;
            let hh_cm =
                (f64::from(half_height.abs()) * trs.scale[2].abs() * 100.0).max(10.0) as f32;
            if obb_encroaches_route_corridor(
                trs.location_cm,
                trs.rotation_deg,
                [r_cm, r_cm, hh_cm + r_cm],
                route_ue_cm,
            ) {
                return Ok(false);
            }
            builder.add_capsule_collider(
                "None",
                owner,
                physmat,
                SimpleCapsuleCollider::from_half_height(
                    trs.location_cm,
                    trs.rotation_deg,
                    r_cm,
                    hh_cm,
                ),
            )?;
        }
    }
    Ok(true)
}

const SNOWBANK_COLLIDER_CELL_M: f32 = 256.0;
const SNOWBANK_CELL_MAX_TRIS: usize = 16_000;

#[derive(Default)]
struct SnowbankCellMesh {
    verts: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

fn snowbank_cell_key(cx: f32, cy: f32) -> (i32, i32) {
    (
        (cx / SNOWBANK_COLLIDER_CELL_M).floor() as i32,
        (cy / SNOWBANK_COLLIDER_CELL_M).floor() as i32,
    )
}

fn build_simplified_box_hull_shifted(
    min: Vec3,
    max: Vec3,
    xform: Mat4,
    shift_m: [f32; 3],
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let center = (min + max) * 0.5;
    let half = (max - min) * 0.45;
    let lo = center - half;
    let hi = center + half;
    let corners = [
        Vec3::new(lo.x, lo.y, lo.z),
        Vec3::new(hi.x, lo.y, lo.z),
        Vec3::new(hi.x, hi.y, lo.z),
        Vec3::new(lo.x, hi.y, lo.z),
        Vec3::new(lo.x, lo.y, hi.z),
        Vec3::new(hi.x, lo.y, hi.z),
        Vec3::new(hi.x, hi.y, hi.z),
        Vec3::new(lo.x, hi.y, hi.z),
    ];
    let verts = corners
        .iter()
        .map(|&p| {
            let wp = xform.transform_point3(p);
            [wp.x - shift_m[0], wp.y - shift_m[1], wp.z - shift_m[2]]
        })
        .collect();
    let mut tris = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    if xform.determinant() < 0.0 {
        for tri in &mut tris {
            tri.swap(1, 2);
        }
    }
    (verts, tris)
}

fn append_hull_to_snowbank_cell(cell: &mut SnowbankCellMesh, verts: &[[f32; 3]], indices: &[u32]) {
    let base = cell.verts.len() as u32;
    cell.verts.extend_from_slice(verts);
    cell.indices.extend(indices.iter().map(|&i| base + i));
}

fn hull_positions_aabb(positions: &[[f32; 3]]) -> (Vec3, Vec3) {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for &p in positions {
        let v = Vec3::from_array(p);
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

fn flush_snowbank_cells(
    builder: &mut BakedCollisionBuilder,
    snowbank_cells: BTreeMap<(i32, i32), SnowbankCellMesh>,
    stage_name: &str,
) -> Result<()> {
    let max_indices = SNOWBANK_CELL_MAX_TRIS * 3;
    for ((cx, cy), mesh) in snowbank_cells {
        let total_indices = (mesh.indices.len() / 3) * 3;
        if total_indices < 3 {
            continue;
        }
        if total_indices <= max_indices {
            let owner = format!("PersistentLevel.{stage_name}SnowBank_{cx}_{cy}");
            builder.add_ue_mesh(
                owner,
                &mesh.verts,
                mesh.indices[..total_indices].to_vec(),
                "PM_SurfaceSnowBankSweden",
                false,
            )?;
            continue;
        }
        for (part, chunk) in mesh.indices[..total_indices]
            .chunks(max_indices)
            .enumerate()
        {
            let mut remap: HashMap<u32, u32> = HashMap::new();
            let mut sub_verts: Vec<[f32; 3]> = Vec::new();
            let mut sub_indices: Vec<u32> = Vec::with_capacity(chunk.len());
            for tri in chunk.as_chunks::<3>().0 {
                let (Some(&v0), Some(&v1), Some(&v2)) = (
                    mesh.verts.get(tri[0] as usize),
                    mesh.verts.get(tri[1] as usize),
                    mesh.verts.get(tri[2] as usize),
                ) else {
                    continue;
                };
                for (old_idx, v) in [(tri[0], v0), (tri[1], v1), (tri[2], v2)] {
                    let new_idx = *remap.entry(old_idx).or_insert_with(|| {
                        let id = sub_verts.len() as u32;
                        sub_verts.push(v);
                        id
                    });
                    sub_indices.push(new_idx);
                }
            }
            if sub_indices.len() >= 3 {
                let owner = format!("PersistentLevel.{stage_name}SnowBank_{cx}_{cy}_p{part}");
                builder.add_ue_mesh(
                    owner,
                    &sub_verts,
                    sub_indices,
                    "PM_SurfaceSnowBankSweden",
                    false,
                )?;
            }
        }
    }
    Ok(())
}

/// Add `.P3D` `PhAc` triangle-mesh collision hulls for a structural prop, returning
/// `(corridor_rejected, off_world_rejected, snowbank_hull_handled)`.
///
/// `PM_SurfaceSnowBankSweden` props unconditionally simplify to 12-triangle oriented box hulls
/// and merge spatially per `256 m` cell, split into `_p{part}` chunks strictly `<= 16,000` tris
/// (below stock `SwedenS1Vargasen`'s `20,328` max).
fn add_prop_triangle_hulls(
    builder: &mut BakedCollisionBuilder,
    asset: &ExtractedPropAsset,
    prop: &PlacedPropInstance,
    stage_name: &str,
    physmat: &'static str,
    guard: &PropColliderGuard<'_>,
    snowbank_cells: &mut BTreeMap<(i32, i32), SnowbankCellMesh>,
) -> Result<(usize, usize, bool)> {
    let mut rejected = 0usize;
    let mut off_world = 0usize;
    let mut snowbank_handled = false;
    let is_snowbank = physmat == "PM_SurfaceSnowBankSweden";
    let has_mesh_bbox = asset.mesh_bbox_min.is_finite()
        && asset.mesh_bbox_max.is_finite()
        && (asset.mesh_bbox_max - asset.mesh_bbox_min).min_element() > 1e-4;
    let mut snowbank_bbox_emitted = false;
    let hulls = extract_prop_world_collision_meshes(asset, prop.world_transform);
    for (h_idx, hull) in hulls.into_iter().enumerate() {
        if hull.positions.is_empty() || hull.triangles.is_empty() {
            continue;
        }
        if is_snowbank && has_mesh_bbox && snowbank_bbox_emitted {
            continue;
        }
        let inv_n = 1.0 / (hull.positions.len() as f32);
        let mut cx = 0.0f32;
        let mut cy = 0.0f32;
        let mut cz = 0.0f32;
        for p in &hull.positions {
            cx += p[0];
            cy += p[1];
            cz += p[2];
        }
        let centroid_w = [cx * inv_n, cy * inv_n, cz * inv_n];
        if !is_prop_z_sane(centroid_w, guard.surface_sampler, guard.route_z_bounds) {
            off_world += 1;
            if is_snowbank {
                snowbank_handled = true;
                if has_mesh_bbox {
                    snowbank_bbox_emitted = true;
                }
            }
            continue;
        }
        let (verts, tris): (Vec<[f32; 3]>, Vec<[u32; 3]>) = if is_snowbank {
            if has_mesh_bbox {
                snowbank_bbox_emitted = true;
                build_simplified_box_hull_shifted(
                    asset.mesh_bbox_min,
                    asset.mesh_bbox_max,
                    prop.world_transform,
                    guard.shift_m,
                )
            } else {
                let (hmin, hmax) = hull_positions_aabb(&hull.positions);
                build_simplified_box_hull_shifted(hmin, hmax, Mat4::IDENTITY, guard.shift_m)
            }
        } else {
            let verts = hull
                .positions
                .iter()
                .map(|p| {
                    [
                        p[0] - guard.shift_m[0],
                        p[1] - guard.shift_m[1],
                        p[2] - guard.shift_m[2],
                    ]
                })
                .collect();
            (verts, hull.triangles)
        };
        if mesh_encroaches_route_corridor(&verts, &tris, &guard.route_ue_cm) {
            rejected += 1;
            if is_snowbank {
                snowbank_handled = true;
            }
            continue;
        }
        let mut indices = Vec::with_capacity(tris.len() * 3);
        let npos = verts.len() as u32;
        for tri in tris {
            if tri[0] < npos && tri[1] < npos && tri[2] < npos {
                indices.extend_from_slice(&tri);
            }
        }
        if indices.len() >= 3 {
            if is_snowbank {
                snowbank_handled = true;
                let key = snowbank_cell_key(
                    centroid_w[0] - guard.shift_m[0],
                    centroid_w[1] - guard.shift_m[1],
                );
                let cell = snowbank_cells.entry(key).or_default();
                append_hull_to_snowbank_cell(cell, &verts, &indices);
            } else {
                let owner = format!(
                    "PersistentLevel.{stage_name}PropMesh_{}_{h_idx}",
                    prop.node_id
                );
                builder.add_ue_mesh(owner, &verts, indices, physmat, true)?;
            }
        }
    }
    Ok((rejected, off_world, snowbank_handled))
}

/// Returns `true` if an oriented bounding box (UE5 cm center, `FRotator` degrees, half-extents cm)
/// encroaches within `< 2.1 m` (`210 cm`) laterally of the car envelope (`z in 0.25..1.85 m` above
/// the road surface) at any point along `route_ue_cm`.
#[must_use]
pub(crate) fn obb_encroaches_route_corridor(
    center_cm: [f64; 3],
    rot_deg: [f64; 3],
    half_extents_cm: [f32; 3],
    route_ue_cm: &[[f64; 3]],
) -> bool {
    if route_ue_cm.is_empty() {
        return false;
    }
    let he = DVec3::new(
        f64::from(half_extents_cm[0].abs()),
        f64::from(half_extents_cm[1].abs()),
        f64::from(half_extents_cm[2].abs()),
    );
    let max_r = he.length();
    let cull_xy = max_r + CORRIDOR_OBB_LATERAL_CM + 50.0;
    let cull_xy2 = cull_xy * cull_xy;
    let center = DVec3::from_array(center_cm);
    let rot = ue_rotator_deg_to_mat3(rot_deg);
    let rot_inv = rot.transpose();

    for rp in route_ue_cm {
        let dx = rp[0] - center.x;
        let dy = rp[1] - center.y;
        if dx * dx + dy * dy > cull_xy2 {
            continue;
        }
        let z0 = rp[2] + CORRIDOR_CAR_MIN_Z_CM;
        let z1 = rp[2] + CORRIDOR_CAR_MAX_Z_CM;
        if center.z + max_r < z0 || center.z - max_r > z1 {
            continue;
        }
        // Sample 5 heights spanning `[z0, z1]` (40 cm spacing) and test the closest OBB point.
        for step in 0..=4 {
            let z = z0 + (z1 - z0) * (f64::from(step) * 0.25);
            let probe = DVec3::new(rp[0], rp[1], z);
            let local = rot_inv * (probe - center);
            let clamped = DVec3::new(
                local.x.clamp(-he.x, he.x),
                local.y.clamp(-he.y, he.y),
                local.z.clamp(-he.z, he.z),
            );
            let closest = center + rot * clamped;
            if closest.z >= z0
                && closest.z <= z1
                && (closest.x - rp[0]).hypot(closest.y - rp[1]) < CORRIDOR_OBB_LATERAL_CM
            {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if a shifted WRCG meter triangle-mesh collision hull encroaches within `< 2.1 m`
/// laterally of the car envelope (`z in 0.25..1.85 m` above road surface) along `route_ue_cm`.
#[must_use]
pub(crate) fn mesh_encroaches_route_corridor(
    verts_shifted_m: &[[f32; 3]],
    triangles: &[[u32; 3]],
    route_ue_cm: &[[f64; 3]],
) -> bool {
    if route_ue_cm.is_empty() || verts_shifted_m.is_empty() || triangles.is_empty() {
        return false;
    }
    let mut min_ue = DVec3::splat(f64::INFINITY);
    let mut max_ue = DVec3::splat(f64::NEG_INFINITY);
    for v in verts_shifted_m {
        let p = DVec3::new(
            f64::from(v[0]) * 100.0,
            -f64::from(v[1]) * 100.0,
            f64::from(v[2]) * 100.0,
        );
        min_ue = min_ue.min(p);
        max_ue = max_ue.max(p);
    }
    let pad = CORRIDOR_OBB_LATERAL_CM;
    let nearby_route: Vec<[f64; 3]> = route_ue_cm
        .iter()
        .copied()
        .filter(|rp| {
            rp[0] >= min_ue.x - pad
                && rp[0] <= max_ue.x + pad
                && rp[1] >= min_ue.y - pad
                && rp[1] <= max_ue.y + pad
                && max_ue.z >= rp[2] + CORRIDOR_CAR_MIN_Z_CM
                && min_ue.z <= rp[2] + CORRIDOR_CAR_MAX_Z_CM
        })
        .collect();
    if nearby_route.is_empty() {
        return false;
    }

    let n = verts_shifted_m.len();
    for tri in triangles {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= n || i1 >= n || i2 >= n {
            continue;
        }
        let to_ue = |v: [f32; 3]| {
            DVec3::new(
                f64::from(v[0]) * 100.0,
                -f64::from(v[1]) * 100.0,
                f64::from(v[2]) * 100.0,
            )
        };
        let a = to_ue(verts_shifted_m[i0]);
        let b = to_ue(verts_shifted_m[i1]);
        let c = to_ue(verts_shifted_m[i2]);
        let samples = [
            a,
            b,
            c,
            (a + b) * 0.5,
            (b + c) * 0.5,
            (c + a) * 0.5,
            (a + b + c) / 3.0,
        ];
        for rp in &nearby_route {
            let z0 = rp[2] + CORRIDOR_CAR_MIN_Z_CM;
            let z1 = rp[2] + CORRIDOR_CAR_MAX_Z_CM;
            for pt in samples {
                if pt.z >= z0
                    && pt.z <= z1
                    && (pt.x - rp[0]).hypot(pt.y - rp[1]) < CORRIDOR_OBB_LATERAL_CM
                {
                    return true;
                }
            }
        }
    }
    false
}

pub(crate) fn resolve_prm_road_physmat(
    surf_token: &str,
    prm_path_upper: &str,
    region: AcrRegion,
) -> &'static str {
    let tok_up = surf_token.to_ascii_uppercase();
    if tok_up.contains("KERB") || tok_up.contains("CURB") || prm_path_upper.contains("KERB") {
        "PM_SurfaceKerb"
    } else if tok_up.contains("COBBLE") || prm_path_upper.contains("COBBLE") {
        "PM_SurfaceCobblestones"
    } else if tok_up.contains("CONCRETE") || tok_up.contains("SLAB") {
        "PM_SurfaceConcrete"
    } else {
        wrcg_surface_to_regional_physmat(surf_token, region)
    }
}

/// Always non-solid even if paired with an obstacle word (e.g. `DECAL_ROCK_01`, `BANNER_WALL`).
const ALWAYS_NON_SOLID_TOKENS: &[&str] = &[
    "DECAL",
    "GRASS",
    "FLOWER",
    "LEAF",
    "LEAVES",
    "BUSH",
    "FERN",
    "TAPE",
    "NET",
    "CLOTH",
    "FLAG",
    "PUBLIC",
    "SPECTATOR",
    "MARSHAL",
    "CABLE",
    "WIRE",
];
/// Non-solid when paired only with light fixtures/posts (e.g. `SIGN_POST_01`, `LAMP_POST_01`),
/// but overridden by heavy bulk obstacles like `TIRESSTACK_GROUP_SIGN_02`.
const SECONDARY_NON_SOLID_TOKENS: &[&str] = &["BANNER", "SIGN", "ARROW", "TENT", "LIGHT", "LAMP"];
const STRONG_SOLID_TOKENS: &[&str] = &[
    "BOULDER",
    "ROCK",
    "ROCHER",
    "STONE",
    "PIERRE",
    "HAYBALE",
    "HAYSTACK",
    "HAYBALL",
    "BALE",
    "WALL",
    "MUR",
    "CONCRETE",
    "HINKELSTEIN",
    "BLOCK",
    "PLASTICBLOCKER",
    "BUILDING",
    "HOUSE",
    "HOUSES",
    "BARN",
    "HUT",
    "SHELTER",
    "CLIFF",
    "FENCE",
    "GATE",
    "RUBBLE",
    "BRICK",
    "BARREL",
    "CRATE",
    "CURB",
    "KERB",
    "SNOWBLOCK",
    "EMBARKMENT",
    "EMBANKMENT",
    "SMALLHIGHWAY",
    "STONEBARRIER",
    "GUARDRAIL",
    "PILLAR",
    "BRIDGE",
    "CONTAINER",
    "TIRE",
    "TIRES",
    "TIRESSTACK",
    "TIRESTACK",
    "TYRE",
    "TYRES",
    "TYRESTACK",
    "AMBULANCE",
    "COMBI",
    "CAR",
    "TRUCK",
    "VAN",
    "VEHICLE",
    "TRONC",
    "STUMP",
    "BOLLARD",
];
const LIGHT_SOLID_TOKENS: &[&str] = &["BARRIER", "POST", "POLE"];
const SOLID_COMPOUND_SUBSTRINGS: &[&str] = &[
    "HOUSESKENYA",
    "SNOWBLOCK",
    "SNOW_EMBARK",
    "SNOW_EMBANK",
    "SNOWEMBARK",
    "SNOWEMBANK",
    "TIRESSTACK",
    "TIRESTACK",
    "TYRESTACK",
    "STONEBARRIER",
    "SMALLHIGHWAY",
    "GUARDRAIL",
];

/// Returns `true` when a prop lacking explicit `PhAc` physics shapes is still a solid roadside
/// obstacle (boulders, rocks, haybales, concrete blocks, walls, buildings, barriers) that should
/// receive a conservative visual-bounds `SimpleBoxCollider` guarded by the corridor OBB check.
#[must_use]
pub(crate) fn is_solid_obstacle_without_phac(node_name: &str, psi_path: &str) -> bool {
    let combined = format!("{node_name} {psi_path}");
    if has_any_token(&combined, ALWAYS_NON_SOLID_TOKENS) {
        return false;
    }
    let hay_upper = combined.to_ascii_uppercase();
    if has_any_token(&combined, STRONG_SOLID_TOKENS)
        || SOLID_COMPOUND_SUBSTRINGS
            .iter()
            .any(|tok| hay_upper.contains(tok))
    {
        return true;
    }
    if has_any_token(&combined, SECONDARY_NON_SOLID_TOKENS) {
        return false;
    }
    has_any_token(&combined, LIGHT_SOLID_TOKENS)
}

fn is_large_structure_prop(node_name: &str, psi_path: &str) -> bool {
    const STRUCTURE_TOKENS: &[&str] = &[
        "BUILDING", "HOUSE", "HOUSES", "BARN", "CLIFF", "HUT", "SHELTER", "BRIDGE", "WALL", "MUR",
    ];
    let combined = format!("{node_name} {psi_path}");
    has_any_token(&combined, STRUCTURE_TOKENS)
        || combined.to_ascii_uppercase().contains("HOUSESKENYA")
}

fn add_prop_visual_bounds_fallback_collider(
    builder: &mut BakedCollisionBuilder,
    asset: &ExtractedPropAsset,
    prop: &PlacedPropInstance,
    stage_name: &str,
    physmat: &'static str,
    shift_m: [f32; 3],
    route_ue_cm: &[[f64; 3]],
) -> Result<bool> {
    let min = asset.mesh_bbox_min;
    let max = asset.mesh_bbox_max;
    if !min.is_finite() || !max.is_finite() {
        return Ok(true);
    }
    let ext = (max - min) * 0.5;
    // Half-extent cap: 40 m (<= 80 m span) for large buildings/cliffs, 25 m otherwise.
    let max_half_ext_m = if is_large_structure_prop(&prop.node_name, &prop.psi_path) {
        40.0
    } else {
        25.0
    };
    if ext.x <= 0.05 || ext.y <= 0.05 || ext.z <= 0.05 || ext.max_element() > max_half_ext_m {
        return Ok(true);
    }
    let local_center = (min + max) * 0.5;
    let world_center = prop.world_transform.transform_point3(local_center);
    let mut shifted_xform = prop.world_transform;
    shifted_xform.w_axis = glam::Vec4::new(world_center.x, world_center.y, world_center.z, 1.0);
    // Shrink visual bounds slightly (85%) so loose visual edges never create invisible walls.
    let col = PropSimpleCollider::Box {
        world_transform: shifted_xform,
        half_extents: [ext.x * 0.85, ext.y * 0.85, ext.z * 0.85],
    };
    let owner = format!("PersistentLevel.{stage_name}PropVisCol_{}", prop.node_id);
    add_prop_simple_collider(builder, &col, owner, physmat, shift_m, route_ue_cm)
}

fn classify_prop_physmat(prop: &PlacedPropInstance, region: AcrRegion) -> &'static str {
    let hay = format!("{} {}", prop.node_name, prop.psi_path).to_ascii_uppercase();
    if hay.contains("TREE")
        || hay.contains("PINE")
        || hay.contains("OAK")
        || hay.contains("BIRCH")
        || hay.contains("SPRUCE")
        || hay.contains("TRONC")
        || hay.contains("STUMP")
    {
        "PM_WallWoodTreeTrunks"
    } else if hay.contains("HAYBALE")
        || hay.contains("HAYSTACK")
        || hay.contains("HAYBALL")
        || hay.contains("BALE")
    {
        "PM_DynamicHay"
    } else if hay.contains("TIRE") || hay.contains("TYRE") {
        "PM_WallTire"
    } else if hay.contains("SNOWBLOCK")
        || hay.contains("SNOW_EMBARK")
        || hay.contains("SNOW_EMBANK")
        || hay.contains("SNOWEMBARK")
        || hay.contains("SNOWEMBANK")
    {
        "PM_SurfaceSnowBankSweden"
    } else if hay.contains("CONCRETE")
        || hay.contains("HINKELSTEIN")
        || hay.contains("BUILDING")
        || hay.contains("HOUSE")
        || hay.contains("BRIDGE")
        || hay.contains("WALL")
        || hay.contains("MUR")
        || hay.contains("BOLLARD")
    {
        "PM_WallConcrete"
    } else if hay.contains("BOULDER")
        || hay.contains("ROCK")
        || hay.contains("ROCHER")
        || hay.contains("STONE")
        || hay.contains("PIERRE")
    {
        "PM_WallRock"
    } else if hay.contains("POLE")
        || hay.contains("POST")
        || hay.contains("LAMP")
        || hay.contains("SIGN")
    {
        "PM_WallMetalPole"
    } else if hay.contains("GUARDRAIL")
        || hay.contains("RAIL")
        || hay.contains("AMBULANCE")
        || hay.contains("COMBI")
        || hay.contains("TRUCK")
        || hay.contains("VAN")
        || hay.contains("VEHICLE")
        || hay.contains("CAR")
    {
        "PM_WallMetalGuardrail"
    } else if hay.contains("BARRIER")
        || hay.contains("CONE")
        || hay.contains("PLASTIC")
        || hay.contains("PLASTICBLOCKER")
    {
        "PM_WallPlasticBarrier"
    } else if hay.contains("FENCE") || hay.contains("WOOD") {
        "PM_WallWoodFence"
    } else {
        wrcg_surface_to_regional_physmat(&prop.psi_path, region)
    }
}

/// Compute stage origin shift in WRCG meters as the mean position of `route`.
pub(crate) fn compute_route_shift(route: &[RoutePoint]) -> [f32; 3] {
    if route.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sz = 0.0;
    for p in route {
        sx += p.pos.x;
        sy += p.pos.y;
        sz += p.pos.z;
    }
    let n = route.len() as f64;
    [(sx / n) as f32, (sy / n) as f32, (sz / n) as f32]
}

struct HeightGridRef<'a> {
    heights: &'a [f32],
    width: usize,
    height: usize,
    origin_xy_m: [f32; 2],
    cell_m: f32,
}

/// Minimum pre-filter lateral clearance (meters) from route centerline for tall trees.
/// Deferred to `RouteCrownClearanceFilter` (`pipeline.rs`), which uses measured road half-width
/// plus trunk radius so roadside Mexico/Kenya trees survive without placing trunks on the road.
const MIN_TREE_ROUTE_CLEARANCE_M: f32 = 3.0;
/// Minimum pre-filter lateral clearance (meters) from route centerline for roadside shrubs/cacti.
/// Exact clearance is enforced by `RouteCrownClearanceFilter`.
const MIN_SHRUB_ROUTE_CLEARANCE_M: f32 = 2.2;
/// Fallback lateral clearance (meters) from route centerline for grass tufts when no measured
/// `RoadClearanceField` is available (actual road edge clearance uses [`GRASS_ROAD_EDGE_MARGIN_M`]).
const MIN_GRASS_ROUTE_CLEARANCE_M: f32 = 3.0;
/// Verge margin (meters) outside the measured `RoadClearanceField` road edge where roadside
/// grass is allowed to grow (restores median & shoulder tall dry grass).
const GRASS_ROAD_EDGE_MARGIN_M: f32 = 0.20;
const ROUTE_CLEAR_CELL_M: f32 = 16.0;

/// Maximum scale clamp applied to `.PWS` / `.PLM` roadside shrubs (prevents giant `17 m`
/// `SM_Boxthorn02` bushes from overhanging narrow gravel roads).
pub(crate) const MAX_PWS_SHRUB_SCALE: f64 = 1.35;
/// Maximum scale clamp applied to `.PWS` / `.PLM` trees (prevents oversized `11.7 m`-radius
/// `SM_Olivetree03` crowns from bridging narrow gravel tracks).
pub(crate) const MAX_PWS_TREE_SCALE: f64 = 1.65;

/// Clamp a non-grass vegetation scale by species category (shrub vs tree).
#[must_use]
pub(crate) fn cap_veg_scale(raw_scale: f64, species: &str) -> f64 {
    let (min_sc, max_sc) =
        if is_shrub_or_herbaceous_species(species) || is_woody_desert_shrub_token(species) {
            (MIN_PWS_SHRUB_SCALE, MAX_PWS_SHRUB_SCALE)
        } else {
            (0.35, MAX_PWS_TREE_SCALE)
        };
    raw_scale.clamp(min_sc, max_sc)
}

/// Clamp a non-grass vegetation scale and normalize stock ACR tree heights for the biome
/// (e.g. `0.52` on `CentralEurope` `SM_Blackmaple*` oaks so Baumholder trees stay `10–15 m`).
#[must_use]
pub(crate) fn cap_veg_scale_for_region(
    raw_scale: f64,
    species: &str,
    region: FoliageRegion,
    mesh_index: i32,
) -> f64 {
    let clamped = cap_veg_scale(raw_scale, species);
    if is_native_flora_species(species) {
        return clamped;
    }
    let (_, mesh_obj) = regional_tree_mesh(region, species, mesh_index.unsigned_abs() as usize);
    clamped * f64::from(stock_tree_height_scale_factor(region, mesh_obj))
}

/// Squared 2D Euclidean distance from point `(px, py)` to segment `(ax, ay)-(bx, by)`.
#[must_use]
pub(crate) fn point_to_segment_dist_sq_2d(
    px: f32,
    py: f32,
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
) -> f32 {
    let abx = bx - ax;
    let aby = by - ay;
    let len_sq = abx.mul_add(abx, aby * aby);
    if len_sq <= 1e-12 {
        return (px - ax).mul_add(px - ax, (py - ay) * (py - ay));
    }
    let t = ((px - ax).mul_add(abx, (py - ay) * aby) / len_sq).clamp(0.0, 1.0);
    let qx = abx.mul_add(t, ax);
    let qy = aby.mul_add(t, ay);
    (px - qx).mul_add(px - qx, (py - qy) * (py - qy))
}

fn build_route_segment_index(route: &[RoutePoint]) -> (RouteSegmentList, RouteSegmentCells) {
    let mut segs: RouteSegmentList = Vec::new();
    let mut cells: RouteSegmentCells = HashMap::new();
    let mut insert_seg = |a: [f32; 2], b: [f32; 2]| {
        let idx = segs.len();
        segs.push((a, b));
        let cx0 = (a[0].min(b[0]) / ROUTE_CLEAR_CELL_M).floor() as i32;
        let cx1 = (a[0].max(b[0]) / ROUTE_CLEAR_CELL_M).floor() as i32;
        let cy0 = (a[1].min(b[1]) / ROUTE_CLEAR_CELL_M).floor() as i32;
        let cy1 = (a[1].max(b[1]) / ROUTE_CLEAR_CELL_M).floor() as i32;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                cells.entry((cx, cy)).or_default().push(idx);
            }
        }
    };
    if route.len() == 1 {
        let p = [route[0].pos.x as f32, route[0].pos.y as f32];
        if p[0].is_finite() && p[1].is_finite() {
            insert_seg(p, p);
        }
    } else {
        for win in route.windows(2) {
            let a = [win[0].pos.x as f32, win[0].pos.y as f32];
            let b = [win[1].pos.x as f32, win[1].pos.y as f32];
            if a[0].is_finite() && a[1].is_finite() && b[0].is_finite() && b[1].is_finite() {
                insert_seg(a, b);
            }
        }
    }
    (segs, cells)
}

type RouteSegmentList = Vec<([f32; 2], [f32; 2])>;
type RouteSegmentCells = HashMap<(i32, i32), Vec<usize>>;

/// Elevation & route-corridor pre-filter rejecting underground/airborne vegetation placements
/// AND clearing trees (`>= 3.0 m`), shrubs (`>= 2.2 m`), and grass tufts (`>= 4.5 m`) away from
/// the active driving route centerline using exact point-to-segment distance. Final tree/shrub
/// clearance against measured road half-width is enforced by `RouteCrownClearanceFilter`.
pub(crate) struct VegetationZFilter<'a> {
    bounds_m: Option<(f32, f32)>,
    h2_grid: Option<HeightGridRef<'a>>,
    route_segments: Vec<([f32; 2], [f32; 2])>,
    route_seg_cells: HashMap<(i32, i32), Vec<usize>>,
}

impl<'a> VegetationZFilter<'a> {
    /// Build an elevation filter from `ExtractedTerrain`, optional 2 m height grid, and route.
    pub(crate) fn from_stage(
        terrain: Option<&'a ExtractedTerrain>,
        h2_grid: Option<&'a (Vec<f32>, usize, usize)>,
        route: &[RoutePoint],
    ) -> Self {
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        if let Some(et) = terrain {
            for p in &et.positions {
                if p[2].is_finite() {
                    min_z = min_z.min(p[2]);
                    max_z = max_z.max(p[2]);
                }
            }
            if !min_z.is_finite() {
                for &z in &et.heights_2m {
                    if z.is_finite() && z.abs() > 1e-3 {
                        min_z = min_z.min(z);
                        max_z = max_z.max(z);
                    }
                }
            }
        }
        if !min_z.is_finite()
            && let Some((grid, _, _)) = h2_grid
        {
            for &z in grid {
                if z.is_finite() && z.abs() > 1e-3 {
                    min_z = min_z.min(z);
                    max_z = max_z.max(z);
                }
            }
        }
        if !min_z.is_finite() {
            for rp in route {
                let z = rp.pos.z as f32;
                if z.is_finite() {
                    min_z = min_z.min(z);
                    max_z = max_z.max(z);
                }
            }
        }

        let bounds_m = (min_z.is_finite() && max_z.is_finite()).then_some((min_z, max_z));
        let grid_ref = if let Some(et) = terrain
            && et.height_2m_width >= 2
            && et.height_2m_height >= 2
            && et.heights_2m.len() >= et.height_2m_width * et.height_2m_height
        {
            Some(HeightGridRef {
                heights: et.heights_2m.as_slice(),
                width: et.height_2m_width,
                height: et.height_2m_height,
                origin_xy_m: et.origin_xy_m,
                cell_m: et.height_2m_cell_m.max(0.25),
            })
        } else if let Some((grid, w, h)) = h2_grid
            && *w >= 2
            && *h >= 2
            && grid.len() >= w * h
        {
            Some(HeightGridRef {
                heights: grid.as_slice(),
                width: *w,
                height: *h,
                origin_xy_m: [-2048.0, -2048.0],
                cell_m: 2.0,
            })
        } else {
            None
        };

        let (route_segments, route_seg_cells) = build_route_segment_index(route);
        Self {
            bounds_m,
            h2_grid: grid_ref,
            route_segments,
            route_seg_cells,
        }
    }

    /// Returns `true` if a foliage placement at WRCG `(x_m, y_m)` clears every driving route
    /// segment by at least `3.0 m` (tall trees), `2.2 m` (shrubs), or `3.0 m` (grass fallback
    /// when no `RoadClearanceField` is available).
    #[must_use]
    pub(crate) fn clears_route(&self, x_m: f32, y_m: f32, species: &str) -> bool {
        if self.route_segments.is_empty() {
            return true;
        }
        let lower = species.to_ascii_lowercase();
        let min_clear = if lower.contains("grass") || lower.contains("groundcover") {
            MIN_GRASS_ROUTE_CLEARANCE_M
        } else if is_shrub_or_herbaceous_species(&lower) || is_woody_desert_shrub_token(&lower) {
            MIN_SHRUB_ROUTE_CLEARANCE_M
        } else {
            MIN_TREE_ROUTE_CLEARANCE_M
        };
        let min_clear_sq = min_clear * min_clear;
        let cx = (x_m / ROUTE_CLEAR_CELL_M).floor() as i32;
        let cy = (y_m / ROUTE_CLEAR_CELL_M).floor() as i32;
        let cell_r = (MASKED_SEC0_BERM_HALF_GAP_MAX_M / MASKED_SEC0_BERM_CELL_M).ceil() as i32;
        for dy in -cell_r..=cell_r {
            for dx in -cell_r..=cell_r {
                if let Some(seg_indices) = self.route_seg_cells.get(&(cx + dx, cy + dy)) {
                    for &si in seg_indices {
                        let (a, b) = self.route_segments[si];
                        if point_to_segment_dist_sq_2d(x_m, y_m, a[0], a[1], b[0], b[1])
                            < min_clear_sq
                        {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Nearest 2D distance (m) to any driving route segment within `max_search_m`, expanding
    /// grid rings outward so nearby points exit immediately without scanning distant cells.
    #[must_use]
    pub(crate) fn nearest_route_dist_m(
        &self,
        x_m: f32,
        y_m: f32,
        max_search_m: f32,
        early_accept_m: f32,
    ) -> Option<f32> {
        if self.route_segments.is_empty() || !x_m.is_finite() || !y_m.is_finite() {
            return None;
        }
        let cx = (x_m / ROUTE_CLEAR_CELL_M).floor() as i32;
        let cy = (y_m / ROUTE_CLEAR_CELL_M).floor() as i32;
        let max_ring = (max_search_m / ROUTE_CLEAR_CELL_M).ceil() as i32;
        let max_sq = max_search_m * max_search_m;
        let early_sq = early_accept_m * early_accept_m;
        let mut best_sq = f32::INFINITY;
        for ring in 0..=max_ring {
            let min_possible = ((ring - 1).max(0) as f32) * ROUTE_CLEAR_CELL_M;
            if min_possible * min_possible >= best_sq {
                break;
            }
            for dy in -ring..=ring {
                for dx in -ring..=ring {
                    if dx.abs() != ring && dy.abs() != ring {
                        continue;
                    }
                    if let Some(seg_indices) = self.route_seg_cells.get(&(cx + dx, cy + dy)) {
                        for &si in seg_indices {
                            let (a, b) = self.route_segments[si];
                            let d2 = point_to_segment_dist_sq_2d(x_m, y_m, a[0], a[1], b[0], b[1]);
                            if d2 < best_sq {
                                best_sq = d2;
                                if best_sq <= early_sq {
                                    return Some(best_sq.sqrt());
                                }
                            }
                        }
                    }
                }
            }
        }
        (best_sq <= max_sq).then(|| best_sq.sqrt())
    }

    /// Closest 2D point on any driving route segment within `max_search_m`.
    #[must_use]
    pub(crate) fn nearest_route_point_xy(
        &self,
        x_m: f32,
        y_m: f32,
        max_search_m: f32,
    ) -> Option<[f32; 2]> {
        if self.route_segments.is_empty() || !x_m.is_finite() || !y_m.is_finite() {
            return None;
        }
        let cx = (x_m / ROUTE_CLEAR_CELL_M).floor() as i32;
        let cy = (y_m / ROUTE_CLEAR_CELL_M).floor() as i32;
        let max_ring = (max_search_m / ROUTE_CLEAR_CELL_M).ceil() as i32;
        let mut best_sq = max_search_m * max_search_m;
        let mut best_pt: Option<[f32; 2]> = None;
        for ring in 0..=max_ring {
            let min_possible = ((ring - 1).max(0) as f32) * ROUTE_CLEAR_CELL_M;
            if min_possible * min_possible > best_sq {
                break;
            }
            for dy in -ring..=ring {
                for dx in -ring..=ring {
                    if dx.abs() != ring && dy.abs() != ring {
                        continue;
                    }
                    if let Some(seg_indices) = self.route_seg_cells.get(&(cx + dx, cy + dy)) {
                        for &si in seg_indices {
                            let (a, b) = self.route_segments[si];
                            let abx = b[0] - a[0];
                            let aby = b[1] - a[1];
                            let len_sq = abx.mul_add(abx, aby * aby);
                            let t = if len_sq > 1e-12 {
                                ((x_m - a[0]).mul_add(abx, (y_m - a[1]) * aby) / len_sq)
                                    .clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let qx = abx.mul_add(t, a[0]);
                            let qy = aby.mul_add(t, a[1]);
                            let d2 = (x_m - qx).mul_add(x_m - qx, (y_m - qy) * (y_m - qy));
                            if d2 <= best_sq {
                                best_sq = d2;
                                best_pt = Some([qx, qy]);
                            }
                        }
                    }
                }
            }
        }
        best_pt
    }

    /// Returns `true` if a WRCG meter placement `(x_m, y_m, z_m)` has a valid terrain-seated Z.
    #[must_use]
    pub(crate) fn accepts(&self, x_m: f32, y_m: f32, z_m: f32) -> bool {
        if !x_m.is_finite() || !y_m.is_finite() || !z_m.is_finite() {
            return false;
        }
        if let Some((min_z, max_z)) = self.bounds_m {
            // Reject zero-fallback Z (`z == 0.0`) whenever stage terrain sits away from Z = 0.
            if z_m.abs() < 1e-3 && (min_z > 5.0 || max_z < -5.0) {
                return false;
            }
            if z_m < min_z - 5.0 || z_m > max_z + 20.0 {
                return false;
            }
            if let Some(ref grid) = self.h2_grid {
                let gx = ((x_m - grid.origin_xy_m[0]) / grid.cell_m).round() as isize;
                let gy = ((y_m - grid.origin_xy_m[1]) / grid.cell_m).round() as isize;
                if gx >= 0 && gy >= 0 && (gx as usize) < grid.width && (gy as usize) < grid.height {
                    let ground_z = grid.heights[gy as usize * grid.width + gx as usize];
                    if ground_z.is_finite()
                        && ground_z >= min_z - 5.0
                        && ground_z <= max_z + 20.0
                        && (z_m - ground_z).abs() > 10.0
                    {
                        return false;
                    }
                }
            }
        }
        true
    }
}

struct VegSeatQuery<'a> {
    sampler: Option<&'a TerrainSurfaceSampler>,
    wrcg_xy_m: [f32; 2],
    fallback_z_m: f32,
    shift_z_m: f32,
    species: &'a str,
    raw_name: &'a str,
    asset_uri: Option<&'a str>,
    is_grass: bool,
    scale_xy: f32,
    preserve_authored_z: bool,
}

fn is_vertical_tree_or_columnar_cactus(
    species: &str,
    raw_name: &str,
    asset_uri: Option<&str>,
) -> bool {
    if is_shrub_or_herbaceous_species(species) || is_woody_desert_shrub_token(species) {
        return false;
    }
    if is_native_flora_species(species) {
        let hay = format!("{species} {raw_name} {}", asset_uri.unwrap_or("")).to_ascii_uppercase();
        if [
            "ALOE",
            "AGAVE",
            "YUCCA",
            "PRICKY",
            "PRICKLY",
            "PALMETTO",
            "PAMPA",
            "ELEPHANTGRASS",
            "BAMBOO",
            "BANANAPLANT",
            "SHRUB",
            "BUSH",
            "GRASS",
            "FLOWER",
            "DANDELION",
            "MESQUITE_03",
        ]
        .iter()
        .any(|tok| hay.contains(tok))
        {
            return false;
        }
        return [
            "BAOBAB",
            "PALM",
            "ACACIA",
            "EUCALYPTUS",
            "CRYPTOMERIA",
            "GINKO",
            "GINKGO",
            "KAURI",
            "WHEKI",
            "SYZYGIUM",
            "CHERRY",
            "SAKURA",
            "EUPHORB",
            "TIPUANA",
            "MESQUITE",
            "CACTUS_MX",
            "SAGUAR",
            "CACTUS",
            "BANANATREE",
            "TREE_03_YELLOW",
            "ERABLE",
            "PINEJAPAN",
            "SIBERIANPINE",
            "TREE_SNOW",
            "EUROPEANLINDEN",
            "NIKAU",
            "BEECH",
        ]
        .iter()
        .any(|tok| hay.contains(tok));
    }
    true
}

fn estimated_tree_trunk_radius_m(species: &str, raw_name: &str, asset_uri: Option<&str>) -> f32 {
    let hay = format!("{species} {raw_name} {}", asset_uri.unwrap_or("")).to_ascii_uppercase();
    if hay.contains("ACACIA_DEAD") || hay.contains("BAOBAB") {
        0.78
    } else if hay.contains("MESQUITE") {
        0.54
    } else if hay.contains("SYZYGIUM") {
        0.42
    } else if hay.contains("CACTUS") || hay.contains("SAGUAR") {
        0.30
    } else {
        DEFAULT_TREE_TRUNK_RADIUS_M
    }
}

fn resolve_veg_placement_z_cm(q: &VegSeatQuery<'_>) -> f64 {
    if q.preserve_authored_z {
        return (f64::from(q.fallback_z_m) - f64::from(q.shift_z_m)) * 100.0;
    }
    if q.is_grass {
        return snap_foliage_z_to_terrain_cm(
            q.sampler,
            q.wrcg_xy_m[0],
            q.wrcg_xy_m[1],
            q.fallback_z_m,
            q.shift_z_m,
            true,
        );
    }
    if is_vertical_tree_or_columnar_cactus(q.species, q.raw_name, q.asset_uri) {
        let trunk_r_m = estimated_tree_trunk_radius_m(q.species, q.raw_name, q.asset_uri);
        let seated_z_m = compute_tree_root_seated_z(
            q.sampler,
            q.wrcg_xy_m[0],
            q.wrcg_xy_m[1],
            q.fallback_z_m,
            trunk_r_m,
            q.scale_xy,
        );
        return (f64::from(seated_z_m) - f64::from(q.shift_z_m)) * 100.0;
    }
    snap_groundcover_z_to_terrain_cm(
        q.sampler,
        q.wrcg_xy_m[0],
        q.wrcg_xy_m[1],
        q.fallback_z_m,
        q.shift_z_m,
        4.0,
    )
}

/// Extract foliage HISM instances directly from `StageSourceIr.prop_instances` when no legacy
/// `vegetation/instances.json` exists on disk.
/// Extract exotic native WRCG `.P3D` flora and stock ACR foliage instances from `.PLM` props.
/// Returns `species_key -> asset_uri` for referenced exotic native flora species.
pub(crate) fn extract_foliage_from_ir_props(
    ir: &StageSourceIr,
    foliage_region: FoliageRegion,
    shift_m: [f32; 3],
    z_filter: &VegetationZFilter<'_>,
    surface_sampler: Option<&TerrainSurfaceSampler>,
    grouped: &mut BTreeMap<(String, i32), Vec<[f64; 16]>>,
    foliage_out: &mut Vec<FoliageInstance>,
) -> BTreeMap<String, String> {
    let mut native_flora_uris = BTreeMap::new();
    for prop in &ir.prop_instances {
        let Some(species) = (if foliage_region != FoliageRegion::NordicSnow
            && is_native_beech_tree_uri(&prop.psi_path)
        {
            Some(native_beech_species_key(&prop.psi_path))
        } else {
            classify_foliage_hism_species_key(&prop.node_name, &prop.psi_path)
        }) else {
            continue;
        };
        let t = prop.world_transform.w_axis;
        if !z_filter.accepts(t.x, t.y, t.z) || !z_filter.clears_route(t.x, t.y, &species) {
            continue;
        }
        let is_native = is_native_flora_species(&species);
        if is_native && !prop.psi_path.trim().is_empty() {
            native_flora_uris
                .entry(species.clone())
                .or_insert_with(|| prop.psi_path.clone());
        }
        let trs = wrcg_transform_to_ue_trs(prop.world_transform, shift_m);
        let [x_cm, y_cm, _] = trs.location_cm;
        let yaw_deg = trs.rotation_deg[1];
        let (s, c) = yaw_deg.to_radians().sin_cos();
        let mesh_index = if is_native {
            0
        } else {
            (prop.node_id % 64) as i32
        };
        let raw_sc = (trs.scale[0].abs() + trs.scale[1].abs() + trs.scale[2].abs()) / 3.0;
        let sc = if species == "grass" {
            raw_sc.clamp(0.25, 2.0)
        } else {
            cap_veg_scale_for_region(raw_sc, &species, foliage_region, mesh_index)
        };
        let z_cm = resolve_veg_placement_z_cm(&VegSeatQuery {
            sampler: surface_sampler,
            wrcg_xy_m: [t.x, t.y],
            fallback_z_m: t.z,
            shift_z_m: shift_m[2],
            species: &species,
            raw_name: &prop.node_name,
            asset_uri: Some(prop.psi_path.as_str()),
            is_grass: species == "grass",
            scale_xy: sc as f32,
            preserve_authored_z: false,
        });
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
            species: species.clone(),
            mesh_index,
            position_cm: [x_cm, y_cm, z_cm],
            yaw_deg,
            scale: sc,
        });
        grouped.entry((species, mesh_index)).or_default().push(mat);
    }
    native_flora_uris
}

/// Placement context for PWS ground vegetation (biome roster, road footprint field, terrain Z).
pub(crate) struct PwsGrassPlacement<'a> {
    pub region: FoliageRegion,
    pub surface_sampler: Option<&'a TerrainSurfaceSampler>,
    pub road_clearance: Option<&'a RoadClearanceField>,
    pub vegetation_asset_uris: Option<&'a BTreeMap<u8, String>>,
    pub prop_obstacles: &'a [PropObstacleObb],
    pub inclined_wall_obbs: &'a [PropObstacleObb],
    pub terrain_layers: &'a [PlmTerrainLayer],
    pub is_gravel: bool,
}

const PWS_OBSTACLE_CELL_M: f64 = 16.0;
const PWS_OBSTACLE_PAD_M: f64 = 0.20;
const PWS_CLIFF_MIN_SPAN_M: f64 = 8.0;
const GRASS_MAX_CLEARANCE_RADIUS_M: f32 = 0.35;
const PWS_SPLAT_GRID_ORIGIN_M: f32 = -2048.0;
const PWS_SPLAT_GRID_CELL_M: f32 = 32.0;
const PWS_SPLAT_GRID_DIM: usize = 128;

struct PwsBlockedSplatGrid<'a> {
    splat_tiles: &'a [wrcg_formats::terrain_extract::PwsSplatTile],
    leaf_lookup: Vec<u32>,
    blocked_layers: [bool; 128],
}

impl<'a> PwsBlockedSplatGrid<'a> {
    fn build(terrain: &'a ExtractedTerrain, terrain_layers: &[PlmTerrainLayer]) -> Self {
        let mut blocked_layers = [false; 128];
        let mut has_blocked = false;
        for layer in terrain_layers {
            if crate::foliage_07::is_crop_field_layer(&layer.name.to_ascii_lowercase()) {
                blocked_layers[(layer.index & 0x7F) as usize] = true;
                has_blocked = true;
            }
        }
        if !has_blocked || terrain.splat_tiles.is_empty() {
            return Self {
                splat_tiles: &[],
                leaf_lookup: Vec::new(),
                blocked_layers,
            };
        }
        let mut leaf_lookup = vec![u32::MAX; PWS_SPLAT_GRID_DIM * PWS_SPLAT_GRID_DIM];
        let dim_i = PWS_SPLAT_GRID_DIM as i32;
        for (idx, tile) in terrain.splat_tiles.iter().enumerate() {
            if tile.splat.len() < PWS_SPLAT_DIM * PWS_SPLAT_DIM || tile.node.size_m <= 1e-3 {
                continue;
            }
            let n = tile.node;
            let cx0 = ((n.x0_m - PWS_SPLAT_GRID_ORIGIN_M) / PWS_SPLAT_GRID_CELL_M).floor() as i32;
            let cx1 = (((n.x0_m + n.size_m - PWS_SPLAT_GRID_ORIGIN_M) / PWS_SPLAT_GRID_CELL_M)
                .ceil() as i32)
                - 1;
            let cy0 = ((n.y0_m - PWS_SPLAT_GRID_ORIGIN_M) / PWS_SPLAT_GRID_CELL_M).floor() as i32;
            let cy1 = (((n.y0_m + n.size_m - PWS_SPLAT_GRID_ORIGIN_M) / PWS_SPLAT_GRID_CELL_M)
                .ceil() as i32)
                - 1;
            if cx1 < 0 || cy1 < 0 || cx0 >= dim_i || cy0 >= dim_i {
                continue;
            }
            let (ix0, ix1) = (cx0.max(0) as usize, cx1.min(dim_i - 1) as usize);
            let (iy0, iy1) = (cy0.max(0) as usize, cy1.min(dim_i - 1) as usize);
            for cy in iy0..=iy1 {
                let row = cy * PWS_SPLAT_GRID_DIM;
                for cx in ix0..=ix1 {
                    leaf_lookup[row + cx] = idx as u32;
                }
            }
        }
        Self {
            splat_tiles: &terrain.splat_tiles,
            leaf_lookup,
            blocked_layers,
        }
    }

    fn is_blocked(&self, wx: f32, wy: f32) -> bool {
        if self.leaf_lookup.is_empty() {
            return false;
        }
        let cx = ((wx - PWS_SPLAT_GRID_ORIGIN_M) / PWS_SPLAT_GRID_CELL_M).floor() as i32;
        let cy = ((wy - PWS_SPLAT_GRID_ORIGIN_M) / PWS_SPLAT_GRID_CELL_M).floor() as i32;
        let dim_i = PWS_SPLAT_GRID_DIM as i32;
        if cx < 0 || cy < 0 || cx >= dim_i || cy >= dim_i {
            return false;
        }
        let tile_idx = self.leaf_lookup[cy as usize * PWS_SPLAT_GRID_DIM + cx as usize];
        if tile_idx == u32::MAX {
            return false;
        }
        let tile = &self.splat_tiles[tile_idx as usize];
        let n = tile.node;
        let inv_tile = 1.0 / n.size_m.max(1e-3);
        let tx = ((wx - n.x0_m) * inv_tile).clamp(0.0, 1.0);
        let ty = ((wy - n.y0_m) * inv_tile).clamp(0.0, 1.0);
        let sx = (2 + (tx * 63.0).round() as usize).min(PWS_SPLAT_DIM - 1);
        let sy = (2 + ((1.0 - ty) * 63.0).round() as usize).min(PWS_SPLAT_DIM - 1);
        let [raw_l0, raw_l1, raw_w0] = tile.splat[sy * PWS_SPLAT_DIM + sx];
        if (raw_l0 & 0x80) != 0 {
            return false;
        }
        let dominant = if raw_w0 >= 128 || raw_l1 == 0xFF {
            raw_l0 & 0x7F
        } else {
            raw_l1 & 0x7F
        };
        self.blocked_layers[dominant as usize]
    }
}

fn insert_obb_cells(obstacles: &[PropObstacleObb], cells: &mut HashMap<(i32, i32), Vec<usize>>) {
    for (idx, obb) in obstacles.iter().enumerate() {
        let rx = obb.half_extents_m[0] * obb.axis_x_xy[0].abs()
            + obb.half_extents_m[1] * obb.axis_y_xy[0].abs()
            + PWS_OBSTACLE_PAD_M;
        let ry = obb.half_extents_m[0] * obb.axis_x_xy[1].abs()
            + obb.half_extents_m[1] * obb.axis_y_xy[1].abs()
            + PWS_OBSTACLE_PAD_M;
        let cx0 = ((obb.center_xy_m[0] - rx) / PWS_OBSTACLE_CELL_M).floor() as i32;
        let cx1 = ((obb.center_xy_m[0] + rx) / PWS_OBSTACLE_CELL_M).floor() as i32;
        let cy0 = ((obb.center_xy_m[1] - ry) / PWS_OBSTACLE_CELL_M).floor() as i32;
        let cy1 = ((obb.center_xy_m[1] + ry) / PWS_OBSTACLE_CELL_M).floor() as i32;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                cells.entry((cx, cy)).or_default().push(idx);
            }
        }
    }
}

fn obb_contains_xy(obb: &PropObstacleObb, wx: f64, wy: f64) -> bool {
    let dx = wx - obb.center_xy_m[0];
    let dy = wy - obb.center_xy_m[1];
    let lx = (dx * obb.axis_x_xy[0] + dy * obb.axis_x_xy[1]).abs();
    let ly = (dx * obb.axis_y_xy[0] + dy * obb.axis_y_xy[1]).abs();
    lx <= obb.half_extents_m[0] + PWS_OBSTACLE_PAD_M
        && ly <= obb.half_extents_m[1] + PWS_OBSTACLE_PAD_M
}

struct PwsPropObstacleGrid<'a> {
    obstacles: &'a [PropObstacleObb],
    cells: HashMap<(i32, i32), Vec<usize>>,
    inclined_walls: &'a [PropObstacleObb],
    inclined_wall_cells: HashMap<(i32, i32), Vec<usize>>,
}

impl<'a> PwsPropObstacleGrid<'a> {
    #[cfg(test)]
    fn build(obstacles: &'a [PropObstacleObb]) -> Self {
        Self::build_with_inclined_walls(obstacles, &[])
    }

    fn build_with_inclined_walls(
        obstacles: &'a [PropObstacleObb],
        inclined_walls: &'a [PropObstacleObb],
    ) -> Self {
        let mut cells = HashMap::new();
        insert_obb_cells(obstacles, &mut cells);
        let mut inclined_wall_cells = HashMap::new();
        insert_obb_cells(inclined_walls, &mut inclined_wall_cells);
        Self {
            obstacles,
            cells,
            inclined_walls,
            inclined_wall_cells,
        }
    }

    fn matching_inclined_wall(&self, wx: f64, wy: f64, z_m: f64) -> Option<&PropObstacleObb> {
        if self.inclined_walls.is_empty() {
            return None;
        }
        let cx = (wx / PWS_OBSTACLE_CELL_M).floor() as i32;
        let cy = (wy / PWS_OBSTACLE_CELL_M).floor() as i32;
        let indices = self.inclined_wall_cells.get(&(cx, cy))?;
        indices.iter().find_map(|&i| {
            let obb = &self.inclined_walls[i];
            if obb.min_z_m - 0.5 > z_m || obb.max_z_m + 0.5 < z_m {
                return None;
            }
            obb_contains_xy(obb, wx, wy).then_some(obb)
        })
    }

    fn is_on_inclined_wall(&self, wx: f64, wy: f64, z_m: f64) -> bool {
        self.matching_inclined_wall(wx, wy, z_m).is_some()
    }

    fn blocks_ground_veg(&self, wx: f64, wy: f64, gz: f64) -> bool {
        if self.obstacles.is_empty() {
            return false;
        }
        let cx = (wx / PWS_OBSTACLE_CELL_M).floor() as i32;
        let cy = (wy / PWS_OBSTACLE_CELL_M).floor() as i32;
        let Some(indices) = self.cells.get(&(cx, cy)) else {
            return false;
        };
        let on_inclined_wall = self.is_on_inclined_wall(wx, wy, gz);
        indices.iter().any(|&i| {
            let obb = &self.obstacles[i];
            let max_span_m = obb.half_extents_m[0].max(obb.half_extents_m[1]) * 2.0;
            if !obb.is_building && (max_span_m >= PWS_CLIFF_MIN_SPAN_M || on_inclined_wall) {
                return false;
            }
            if obb.min_z_m > gz + 1.0 || obb.max_z_m < gz - 0.5 {
                return false;
            }
            obb_contains_xy(obb, wx, wy)
        })
    }

    /// True when a tall tree trunk sits inside a building obstacle footprint (`obb.is_building`),
    /// preventing house-clipping trees without removing roadside trees next to cliffs/rocks/walls.
    fn blocks_tall_tree(&self, wx: f64, wy: f64, gz: f64) -> bool {
        if self.obstacles.is_empty() {
            return false;
        }
        let cx = (wx / PWS_OBSTACLE_CELL_M).floor() as i32;
        let cy = (wy / PWS_OBSTACLE_CELL_M).floor() as i32;
        let Some(indices) = self.cells.get(&(cx, cy)) else {
            return false;
        };
        indices.iter().any(|&i| {
            let obb = &self.obstacles[i];
            if !obb.is_building {
                return false;
            }
            if obb.min_z_m > gz + 1.5 || obb.max_z_m < gz - 0.5 {
                return false;
            }
            obb_contains_xy(obb, wx, wy)
        })
    }
}

struct PwsVegFilterCtx<'a> {
    type_names: BTreeMap<u8, &'a str>,
    shift_m: [f32; 3],
    z_filter: &'a VegetationZFilter<'a>,
    placement: &'a PwsGrassPlacement<'a>,
    obstacle_grid: PwsPropObstacleGrid<'a>,
    blocked_splat_grid: PwsBlockedSplatGrid<'a>,
    clamp_bounds: bool,
    bounds_xy: [f32; 4],
}

/// Tight road-edge clearance (m) for `.PWS` grass/dryplant tufts on Mediterranean gravel stages.
const GRAVEL_PWS_GRASS_ROAD_CLEAR_M: f32 = 0.18;

/// Optional `(base_clear_m, footprint_share)` override for `.PWS` grass/dryplant tufts on gravel
/// stages: `Mediterranean` keeps `0.18 m`, non-Portugal `uses_non_med_gravel_shoulder_clearance`
/// regions at low shoulder elevation (`dz < 0.58 m`) widen to `1.05 + 0.75 * radius`, and elevated
/// banks, `Portugal`, `AridDesert`, `Savanna`, and `EastAsia` return `None` to keep exact legacy
/// clearance (`GRASS_ROAD_EDGE_MARGIN_M` / `SPLAT_GRASS_ROAD_CLEAR_M + raw_foot.min(0.35)`).
fn gravel_pws_grass_road_clearance(
    region: FoliageRegion,
    road_clearance: Option<&RoadClearanceField>,
    pos_m: [f32; 3],
) -> Option<(f32, f32)> {
    if matches!(region, FoliageRegion::Mediterranean) {
        Some((GRAVEL_PWS_GRASS_ROAD_CLEAR_M, 0.0))
    } else if region != FoliageRegion::Portugal
        && uses_non_med_gravel_shoulder_clearance(region)
        && is_at_gravel_shoulder_elevation(road_clearance, pos_m[0], pos_m[1], pos_m[2])
    {
        Some((
            non_med_gravel_road_clear_m(region),
            SPLAT_GRASS_NON_MED_GRAVEL_FOOTPRINT_SHARE,
        ))
    } else {
        None
    }
}
/// Corridor radius (m) from the route centerline for native `DRYPLANT_MIDDLEPATCH*` flora cooking.
const DRYPLANT_NATIVE_MAX_DIST_M: f32 = 18.0;
/// Cap on native `DRYPLANT_MIDDLEPATCH*` HISM instances per stage.
const MAX_NATIVE_DRYPLANT_INSTANCES: usize = 80_000;
/// Outward push (m) toward the road applied to inclined-wall shrubs so crowns sit proud of masonry.
const INCLINED_WALL_SHRUB_PUSH_M: f32 = 0.48;
/// Minimum road-edge clearance (m) enforced when pushing inclined-wall shrubs toward the road.
const INCLINED_WALL_SHRUB_MIN_ROAD_CLEAR_M: f32 = 0.45;
const INCLINED_WALL_SHRUB_SCALE_BOOST: f64 = 1.25;
const INCLINED_WALL_SHRUB_MAX_BOOSTED_SCALE: f64 = 1.25;
const INCLINED_WALL_ROUTE_SEARCH_M: f32 = 40.0;

/// True when `species` is a natively cooked `DRYPLANT_MIDDLEPATCH*` grass patch (treated as
/// non-colliding roadside grass groundcover rather than a tree or woody shrub).
#[must_use]
pub(crate) fn is_native_dryplant_species(species: &str) -> bool {
    is_native_flora_species(species)
        && species
            .to_ascii_uppercase()
            .contains("DRYPLANT_MIDDLEPATCH")
}

fn is_native_dryplant_patch_uri(uri: &str) -> bool {
    let trimmed = uri.trim();
    if !has_mesh_asset_ext(trimmed) {
        return false;
    }
    let up = trimmed.to_ascii_uppercase().replace('\\', "/");
    !up.contains("BILLBOARD")
        && (up.contains("DRYPLANT_MIDDLEPATCH.PSI") || up.contains("DRYPLANT_MIDDLEPATCH_02.PSI"))
}

fn is_pws_dryplant_or_grass_tuft(raw_name: &str, asset_uri: Option<&str>, species: &str) -> bool {
    let matches_tok = |s: &str| {
        let up = s.to_ascii_uppercase();
        up.contains("DRYPLANT") || up.contains("GRASS_PACK") || up.contains("WEEDGRASS")
    };
    species == "grass"
        || is_native_dryplant_species(species)
        || matches_tok(raw_name)
        || asset_uri.is_some_and(matches_tok)
}

fn resolve_inclined_wall_shrub_push(
    inst_xy: [f32; 2],
    z_m: f32,
    obb: &PropObstacleObb,
    route_xy: Option<[f32; 2]>,
    road_clearance: Option<&RoadClearanceField>,
    base_scale: f64,
) -> ([f32; 2], f64) {
    let minor = if obb.half_extents_m[0] <= obb.half_extents_m[1] {
        obb.axis_x_xy
    } else {
        obb.axis_y_xy
    };
    let mut dir = [minor[0] as f32, minor[1] as f32];
    let dir_len = dir[0].hypot(dir[1]);
    if dir_len > 1e-4 {
        dir = [dir[0] / dir_len, dir[1] / dir_len];
    } else {
        dir = [1.0, 0.0];
    }
    if let Some(rxy) = route_xy {
        let to_road = [rxy[0] - inst_xy[0], rxy[1] - inst_xy[1]];
        let dot = dir[0] * to_road[0] + dir[1] * to_road[1];
        if dot.abs() > 1e-4 {
            if dot < 0.0 {
                dir = [-dir[0], -dir[1]];
            }
        } else {
            let rlen = to_road[0].hypot(to_road[1]);
            if rlen > 1e-4 {
                dir = [to_road[0] / rlen, to_road[1] / rlen];
            }
        }
    }
    let mut push_m = INCLINED_WALL_SHRUB_PUSH_M;
    if let Some(rc) = road_clearance.filter(|f| f.has_road) {
        let d0 = rc.sample_dist_3d_m(inst_xy[0], inst_xy[1], z_m);
        if d0.is_finite() && d0 < INCLINED_WALL_SHRUB_MIN_ROAD_CLEAR_M {
            push_m = 0.0;
        } else {
            let d_full = rc.sample_dist_3d_m(
                inst_xy[0] + dir[0] * push_m,
                inst_xy[1] + dir[1] * push_m,
                z_m,
            );
            if d_full.is_finite() && d_full < INCLINED_WALL_SHRUB_MIN_ROAD_CLEAR_M {
                let mut lo = 0.0f32;
                let mut hi = push_m;
                for _ in 0..12 {
                    let mid = f32::midpoint(lo, hi);
                    let dm = rc.sample_dist_3d_m(
                        inst_xy[0] + dir[0] * mid,
                        inst_xy[1] + dir[1] * mid,
                        z_m,
                    );
                    if !dm.is_finite() || dm >= INCLINED_WALL_SHRUB_MIN_ROAD_CLEAR_M {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                push_m = lo;
            }
        }
    }
    let pushed_xy = [inst_xy[0] + dir[0] * push_m, inst_xy[1] + dir[1] * push_m];
    let boosted_scale = base_scale.max(
        (base_scale * INCLINED_WALL_SHRUB_SCALE_BOOST).min(INCLINED_WALL_SHRUB_MAX_BOOSTED_SCALE),
    );
    (pushed_xy, boosted_scale)
}

fn is_pws_ground_veg_species(
    species: &str,
    is_section_d_tree: bool,
    raw_name: &str,
    asset_uri: Option<&str>,
) -> bool {
    species == "grass"
        || is_native_dryplant_species(species)
        || is_shrub_or_herbaceous_species(species)
        || is_woody_desert_shrub_token(species)
        || (!is_section_d_tree
            && (has_any_token(raw_name, &["WEED", "WEEDS", "HERB"])
                || asset_uri.is_some_and(|u| has_any_token(u, &["WEED", "WEEDS", "HERB"]))))
}

fn matching_pws_inst_inclined_wall<'a>(
    ctx: &'a PwsVegFilterCtx<'a>,
    species: &str,
    is_pws_grass: bool,
    inst: &wrcg_formats::terrain_extract::PwsVegetationInstance,
) -> Option<&'a PropObstacleObb> {
    let is_ground_veg = is_pws_grass
        || is_native_dryplant_species(species)
        || is_shrub_or_herbaceous_species(species)
        || is_woody_desert_shrub_token(species);
    if !is_ground_veg {
        return None;
    }
    ctx.obstacle_grid.matching_inclined_wall(
        f64::from(inst.x_m),
        f64::from(inst.y_m),
        f64::from(inst.z_m),
    )
}

struct PwsVegOutputPools<'a> {
    native_flora_uris: &'a mut BTreeMap<String, String>,
    deferred_tufts: &'a mut Vec<DeferredVegTuft>,
    deferred_woody_shrubs: &'a mut Vec<DeferredVegTuft>,
    deferred_dryplants: &'a mut Vec<DeferredVegTuft>,
    grouped: &'a mut BTreeMap<(String, i32), Vec<[f64; 16]>>,
    foliage_out: &'a mut Vec<FoliageInstance>,
}

fn pws_grass_or_dryplant_clears_road(
    inst: &wrcg_formats::terrain_extract::PwsVegetationInstance,
    ctx: &PwsVegFilterCtx<'_>,
    base_species: &str,
    raw_name: &str,
    asset_uri: Option<&str>,
    is_native_dryplant: bool,
) -> bool {
    let is_dryplant_or_grass_tuft =
        is_pws_dryplant_or_grass_tuft(raw_name, asset_uri, base_species);
    if (base_species == "grass" || is_native_dryplant)
        && let Some(rc) = ctx.placement.road_clearance.filter(|f| f.has_road)
    {
        let margin = if ctx.placement.is_gravel && is_dryplant_or_grass_tuft {
            gravel_pws_grass_road_clearance(
                ctx.placement.region,
                Some(rc),
                [inst.x_m, inst.y_m, inst.z_m],
            )
            .map_or(GRASS_ROAD_EDGE_MARGIN_M, |(base, _)| base)
        } else {
            GRASS_ROAD_EDGE_MARGIN_M
        };
        rc.sample_dist_3d_m(inst.x_m, inst.y_m, inst.z_m) >= margin
    } else if is_native_dryplant {
        ctx.z_filter.clears_route(inst.x_m, inst.y_m, "grass")
    } else {
        ctx.z_filter.clears_route(inst.x_m, inst.y_m, base_species)
    }
}

struct PwsInstResolveInput<'a> {
    inst: &'a wrcg_formats::terrain_extract::PwsVegetationInstance,
    raw_name: &'a str,
    is_pws_grass: bool,
    is_native: bool,
}

fn classify_pws_inst_species_with_corridor(
    inst: &wrcg_formats::terrain_extract::PwsVegetationInstance,
    ctx: &PwsVegFilterCtx<'_>,
    raw_name: &str,
    asset_uri: Option<&str>,
) -> Option<(String, bool)> {
    let mut base_species = classify_pws_veg_species(
        raw_name,
        asset_uri,
        inst.is_section_d_tree,
        ctx.placement.region,
    );
    if ctx.placement.is_gravel
        && ctx.placement.region == FoliageRegion::Mediterranean
        && let Some(uri) = asset_uri.filter(|u| is_native_dryplant_patch_uri(u))
    {
        base_species = native_flora_species_key(uri);
    }
    let is_native_dryplant = is_native_dryplant_species(&base_species);
    if is_native_dryplant
        && !ctx.z_filter.route_segments.is_empty()
        && ctx
            .z_filter
            .nearest_route_dist_m(
                inst.x_m,
                inst.y_m,
                DRYPLANT_NATIVE_MAX_DIST_M,
                DRYPLANT_NATIVE_MAX_DIST_M,
            )
            .is_none()
    {
        return None;
    }
    Some((base_species, is_native_dryplant))
}

fn resolve_pws_inst_placement(
    q: &PwsInstResolveInput<'_>,
    ctx: &PwsVegFilterCtx<'_>,
    species: &str,
    mapped_def: Option<&crate::foliage_07::GroundcoverSpeciesDef>,
) -> Option<([f32; 2], f64, bool)> {
    let mut sc =
        resolve_pws_final_veg_scale(q.inst, q.raw_name, species, mapped_def, q.is_native, ctx)?;
    let inclined_wall = matching_pws_inst_inclined_wall(ctx, species, q.is_pws_grass, q.inst);
    let on_inclined_wall = inclined_wall.is_some();
    let mut eff_xy = [q.inst.x_m, q.inst.y_m];
    if let Some(obb) = inclined_wall {
        let route_xy = ctx.z_filter.nearest_route_point_xy(
            q.inst.x_m,
            q.inst.y_m,
            INCLINED_WALL_ROUTE_SEARCH_M,
        );
        (eff_xy, sc) = resolve_inclined_wall_shrub_push(
            eff_xy,
            q.inst.z_m,
            obb,
            route_xy,
            ctx.placement.road_clearance,
            sc,
        );
    }
    Some((eff_xy, sc, on_inclined_wall))
}

fn process_pws_veg_instance(
    inst: &wrcg_formats::terrain_extract::PwsVegetationInstance,
    ctx: &PwsVegFilterCtx<'_>,
    pools: &mut PwsVegOutputPools<'_>,
) {
    let [min_x, max_x, min_y, max_y] = ctx.bounds_xy;
    if (ctx.clamp_bounds
        && (inst.x_m < min_x || inst.x_m > max_x || inst.y_m < min_y || inst.y_m > max_y))
        || !ctx.z_filter.accepts(inst.x_m, inst.y_m, inst.z_m)
    {
        return;
    }
    let raw_name = ctx.type_names.get(&inst.type_index).copied().unwrap_or("");
    let asset_uri = ctx
        .placement
        .vegetation_asset_uris
        .and_then(|m| m.get(&inst.type_index))
        .map(String::as_str);
    let Some((base_species, is_native_dryplant)) =
        classify_pws_inst_species_with_corridor(inst, ctx, raw_name, asset_uri)
    else {
        return;
    };
    if !pws_grass_or_dryplant_clears_road(
        inst,
        ctx,
        &base_species,
        raw_name,
        asset_uri,
        is_native_dryplant,
    ) || (is_pws_ground_veg_species(&base_species, inst.is_section_d_tree, raw_name, asset_uri)
        && ctx.blocked_splat_grid.is_blocked(inst.x_m, inst.y_m))
    {
        return;
    }
    let is_pws_grass = base_species == "grass";
    let is_native = is_native_flora_species(&base_species);
    if is_native && let Some(uri) = asset_uri.filter(|u| !u.trim().is_empty()) {
        pools
            .native_flora_uris
            .entry(base_species.clone())
            .or_insert_with(|| uri.to_string());
    }
    let seed = u32::from(inst.type_index).wrapping_mul(0x9E37_79B9)
        ^ inst.x_m.to_bits().rotate_left(7)
        ^ inst.y_m.to_bits();
    let mapped_def = is_pws_grass
        .then(|| pws_grass_species_def(ctx.placement.region, raw_name, seed))
        .flatten();
    let species = mapped_def.map_or(base_species.as_str(), |d| d.id);
    let mesh_index = if is_native {
        0
    } else {
        i32::from(inst.type_index)
    };
    let q = PwsInstResolveInput {
        inst,
        raw_name,
        is_pws_grass,
        is_native,
    };
    let Some((eff_xy, sc, on_inclined_wall)) =
        resolve_pws_inst_placement(&q, ctx, species, mapped_def)
    else {
        return;
    };
    let x_cm = (f64::from(eff_xy[0]) - f64::from(ctx.shift_m[0])) * 100.0;
    let y_cm = -(f64::from(eff_xy[1]) - f64::from(ctx.shift_m[1])) * 100.0;
    let z_cm = resolve_veg_placement_z_cm(&VegSeatQuery {
        sampler: ctx.placement.surface_sampler,
        wrcg_xy_m: eff_xy,
        fallback_z_m: inst.z_m,
        shift_z_m: ctx.shift_m[2],
        species,
        raw_name,
        asset_uri,
        is_grass: is_pws_grass,
        scale_xy: sc as f32,
        preserve_authored_z: on_inclined_wall,
    });
    let gz = z_cm / 100.0 + f64::from(ctx.shift_m[2]);
    if is_blocked_by_prop_obstacle(&ctx.obstacle_grid, species, is_pws_grass, inst, gz) {
        return;
    }
    let rec = PwsVegEmitRecord {
        species,
        is_pws_grass,
        mesh_index,
        xy_m: eff_xy,
        position_cm: [x_cm, y_cm, z_cm],
        yaw_deg: -f64::from(inst.yaw_deg),
        scale: sc,
    };
    emit_pws_veg_instance(&rec, pools);
}

fn is_blocked_by_prop_obstacle(
    obstacle_grid: &PwsPropObstacleGrid<'_>,
    species: &str,
    is_pws_grass: bool,
    inst: &wrcg_formats::terrain_extract::PwsVegetationInstance,
    gz: f64,
) -> bool {
    let is_ground_veg = is_pws_grass
        || is_native_dryplant_species(species)
        || is_shrub_or_herbaceous_species(species)
        || is_woody_desert_shrub_token(species);
    if is_ground_veg {
        obstacle_grid.blocks_ground_veg(f64::from(inst.x_m), f64::from(inst.y_m), gz)
    } else {
        obstacle_grid.blocks_tall_tree(f64::from(inst.x_m), f64::from(inst.y_m), gz)
    }
}

/// Extract full tall broadleaf/conifer trees (`.PWS` Section D), exotic native flora, and
/// groundcover shrubs/grass (`.PWS` tile trailers) directly from [`ExtractedTerrain`], mapped via
/// `.PLM` [`PlmVegetationType`] and sibling `::Mesh` asset URIs.
///
/// Returns `species_key -> asset_uri` for referenced exotic native flora species.
pub(crate) fn extract_vegetation_from_pws(
    terrain: &ExtractedTerrain,
    veg_types: &[PlmVegetationType],
    shift_m: [f32; 3],
    z_filter: &VegetationZFilter<'_>,
    placement: &PwsGrassPlacement<'_>,
    grouped: &mut BTreeMap<(String, i32), Vec<[f64; 16]>>,
    foliage_out: &mut Vec<FoliageInstance>,
) -> BTreeMap<String, String> {
    let type_names: BTreeMap<u8, &str> = veg_types
        .iter()
        .map(|vt| (vt.index, vt.name.as_str()))
        .collect();
    let [wx0, wy0, wsize] = terrain.mesh_window_m;
    let ctx = PwsVegFilterCtx {
        type_names,
        shift_m,
        z_filter,
        placement,
        obstacle_grid: PwsPropObstacleGrid::build_with_inclined_walls(
            placement.prop_obstacles,
            placement.inclined_wall_obbs,
        ),
        blocked_splat_grid: PwsBlockedSplatGrid::build(terrain, placement.terrain_layers),
        clamp_bounds: wsize > 16.0,
        bounds_xy: [wx0 + 4.0, wx0 + wsize - 4.0, wy0 + 4.0, wy0 + wsize - 4.0],
    };
    let mut native_flora_uris = BTreeMap::new();
    let mut deferred_tufts: Vec<DeferredVegTuft> = Vec::new();
    let mut deferred_woody_shrubs: Vec<DeferredVegTuft> = Vec::new();
    let mut deferred_dryplants: Vec<DeferredVegTuft> = Vec::new();
    let mut pools = PwsVegOutputPools {
        native_flora_uris: &mut native_flora_uris,
        deferred_tufts: &mut deferred_tufts,
        deferred_woody_shrubs: &mut deferred_woody_shrubs,
        deferred_dryplants: &mut deferred_dryplants,
        grouped,
        foliage_out,
    };
    for inst in terrain
        .vegetation_trees
        .iter()
        .chain(terrain.vegetation_ground.iter())
    {
        process_pws_veg_instance(inst, &ctx, &mut pools);
    }
    flush_capped_and_chunked_veg_tufts(
        deferred_tufts,
        z_filter,
        placement.road_clearance,
        grouped,
        foliage_out,
    );
    flush_capped_and_chunked_veg_pool(
        deferred_woody_shrubs,
        MAX_WOODY_SHRUB_INSTANCES,
        "woody shrub",
        z_filter,
        placement.road_clearance,
        grouped,
        foliage_out,
    );
    flush_capped_and_chunked_veg_pool(
        deferred_dryplants,
        MAX_NATIVE_DRYPLANT_INSTANCES,
        "native dryplant",
        z_filter,
        placement.road_clearance,
        grouped,
        foliage_out,
    );
    native_flora_uris
}

struct PwsVegEmitRecord<'a> {
    species: &'a str,
    is_pws_grass: bool,
    mesh_index: i32,
    xy_m: [f32; 2],
    position_cm: [f64; 3],
    yaw_deg: f64,
    scale: f64,
}

fn is_woody_shrub_species(species: &str) -> bool {
    if is_shrub_or_herbaceous_species(species)
        && species != ARID_TUFT_SPECIES
        && species != LOW_SCRUB_SPECIES
        && species != WINTER_SCRUB_SPECIES
    {
        return true;
    }
    is_native_flora_species(species) && is_woody_desert_shrub_token(species)
}

fn emit_pws_veg_instance(rec: &PwsVegEmitRecord<'_>, pools: &mut PwsVegOutputPools<'_>) {
    if !rec.is_pws_grass {
        if is_native_dryplant_species(rec.species) {
            pools.deferred_dryplants.push(DeferredVegTuft {
                species: rec.species.to_string(),
                mesh_index: rec.mesh_index,
                x_m: rec.xy_m[0],
                y_m: rec.xy_m[1],
                position_cm: rec.position_cm,
                yaw_deg: rec.yaw_deg,
                scale: rec.scale,
            });
            return;
        }
        if rec.species == ARID_TUFT_SPECIES || rec.species == LOW_SCRUB_SPECIES {
            pools.deferred_tufts.push(DeferredVegTuft {
                species: rec.species.to_string(),
                mesh_index: rec.mesh_index,
                x_m: rec.xy_m[0],
                y_m: rec.xy_m[1],
                position_cm: rec.position_cm,
                yaw_deg: rec.yaw_deg,
                scale: rec.scale,
            });
            return;
        }
        if is_woody_shrub_species(rec.species) {
            pools.deferred_woody_shrubs.push(DeferredVegTuft {
                species: rec.species.to_string(),
                mesh_index: rec.mesh_index,
                x_m: rec.xy_m[0],
                y_m: rec.xy_m[1],
                position_cm: rec.position_cm,
                yaw_deg: rec.yaw_deg,
                scale: rec.scale,
            });
            return;
        }
    }
    pools.foliage_out.push(FoliageInstance {
        species: rec.species.to_string(),
        mesh_index: rec.mesh_index,
        position_cm: rec.position_cm,
        yaw_deg: rec.yaw_deg,
        scale: rec.scale,
    });
    // Grass is emitted per-256m cell through `foliage_plan.grass_containers`; trees & shrubs
    // go directly into species HISM groups.
    if !rec.is_pws_grass {
        pools
            .grouped
            .entry((rec.species.to_string(), rec.mesh_index))
            .or_default()
            .push(yaw_scale_matrix(rec.position_cm, rec.yaw_deg, rec.scale));
    }
}

/// Hard budget for `arid_tuft` + `low_scrub` groundcover emitted through `WrcgVeg_*` HISMs.
pub(crate) const MAX_VEG_TUFT_INSTANCES: usize = 180_000;
/// Separate budget for woody shrubs (`"shrub"` and native desert woody shrub `.P3D` meshes) so
/// dense herbaceous `Weed_Seed` / `arid_tuft` carpets never starve hillside shrubs out of Tiers 1-3.
pub(crate) const MAX_WOODY_SHRUB_INSTANCES: usize = 120_000;
/// Roadside band (m) receiving 100% retention before thinning distant `arid_tuft`/`low_scrub`.
pub(crate) const VEG_TUFT_PRIORITY_DIST_M: f32 = 35.0;
/// Max instances per single `WrcgVeg_*` HISM component (keeps each component well under ~15 MiB).
pub(crate) const MAX_HISM_INSTANCES_PER_COMPONENT: usize = 100_000;
/// Stride divisible by 1..=6, 8, 10, 12 so chunked `mesh_index` keeps the exact same mesh variant.
const HISM_CHUNK_MESH_INDEX_STRIDE: i32 = 1200;

struct DeferredVegTuft {
    species: String,
    mesh_index: i32,
    x_m: f32,
    y_m: f32,
    position_cm: [f64; 3],
    yaw_deg: f64,
    scale: f64,
}

fn veg_tuft_priority_tier(
    x_m: f32,
    y_m: f32,
    z_filter: &VegetationZFilter<'_>,
    road_clearance: Option<&RoadClearanceField>,
) -> usize {
    let road_d = road_clearance
        .filter(|f| f.has_road)
        .map_or(f32::INFINITY, |f| f.sample_dist_m(x_m, y_m));
    if road_d <= VEG_TUFT_PRIORITY_DIST_M {
        return 0;
    }
    let route_d = z_filter
        .nearest_route_dist_m(x_m, y_m, 120.0, VEG_TUFT_PRIORITY_DIST_M)
        .unwrap_or(f32::INFINITY);
    let d = road_d.min(route_d);
    if d <= VEG_TUFT_PRIORITY_DIST_M {
        0
    } else if d <= 70.0 {
        1
    } else if d <= 120.0 {
        2
    } else {
        3
    }
}

fn flush_capped_and_chunked_veg_tufts(
    tufts: Vec<DeferredVegTuft>,
    z_filter: &VegetationZFilter<'_>,
    road_clearance: Option<&RoadClearanceField>,
    grouped: &mut BTreeMap<(String, i32), Vec<[f64; 16]>>,
    foliage_out: &mut Vec<FoliageInstance>,
) {
    flush_capped_and_chunked_veg_pool(
        tufts,
        MAX_VEG_TUFT_INSTANCES,
        "tuft/scrub",
        z_filter,
        road_clearance,
        grouped,
        foliage_out,
    );
}

fn flush_capped_and_chunked_veg_pool(
    mut tufts: Vec<DeferredVegTuft>,
    max_instances: usize,
    label: &str,
    z_filter: &VegetationZFilter<'_>,
    road_clearance: Option<&RoadClearanceField>,
    grouped: &mut BTreeMap<(String, i32), Vec<[f64; 16]>>,
    foliage_out: &mut Vec<FoliageInstance>,
) {
    if tufts.len() > max_instances {
        let has_ref =
            !z_filter.route_segments.is_empty() || road_clearance.is_some_and(|f| f.has_road);
        let original = tufts.len();
        if has_ref {
            let mut tiers = vec![3u8; tufts.len()];
            let mut counts = [0usize; 4];
            for (i, t) in tufts.iter().enumerate() {
                let tier = veg_tuft_priority_tier(t.x_m, t.y_m, z_filter, road_clearance);
                tiers[i] = tier as u8;
                counts[tier] += 1;
            }
            let caps = allocate_tier_caps(counts, max_instances);
            let mut seen = [0u64; 4];
            let mut cursor = 0usize;
            tufts.retain(|_| {
                let tier = tiers[cursor] as usize;
                cursor += 1;
                let total_u64 = counts[tier] as u64;
                let cap_u64 = caps[tier] as u64;
                if cap_u64 >= total_u64 {
                    return true;
                }
                if cap_u64 == 0 {
                    return false;
                }
                let prev = (seen[tier] * cap_u64) / total_u64;
                seen[tier] += 1;
                let next = (seen[tier] * cap_u64) / total_u64;
                next > prev
            });
            eprintln!(
                "[rust-exporter] veg {label} priority cap: {original} -> {} (max {max_instances}, tier counts {counts:?} -> caps {caps:?})",
                tufts.len()
            );
        } else {
            let total_u64 = original as u64;
            let cap_u64 = max_instances as u64;
            let mut seen = 0u64;
            tufts.retain(|_| {
                let prev = (seen * cap_u64) / total_u64;
                seen += 1;
                let next = (seen * cap_u64) / total_u64;
                next > prev
            });
        }
    }

    let mut chunk_counts: HashMap<(String, i32), usize> = HashMap::new();
    for t in tufts {
        let base_key = (t.species.clone(), t.mesh_index);
        let idx = chunk_counts.entry(base_key).or_default();
        let chunk_idx = (*idx / MAX_HISM_INSTANCES_PER_COMPONENT) as i32;
        *idx += 1;
        let chunked_mesh_idx = t
            .mesh_index
            .saturating_add(chunk_idx * HISM_CHUNK_MESH_INDEX_STRIDE);
        foliage_out.push(FoliageInstance {
            species: t.species.clone(),
            mesh_index: chunked_mesh_idx,
            position_cm: t.position_cm,
            yaw_deg: t.yaw_deg,
            scale: t.scale,
        });
        grouped
            .entry((t.species, chunked_mesh_idx))
            .or_default()
            .push(yaw_scale_matrix(t.position_cm, t.yaw_deg, t.scale));
    }
}

fn yaw_scale_matrix(pos_cm: [f64; 3], yaw_deg: f64, sc: f64) -> [f64; 16] {
    let (s, c) = yaw_deg.to_radians().sin_cos();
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
        pos_cm[0],
        pos_cm[1],
        pos_cm[2],
        1.0,
    ]
}

fn is_pws_pebble_slope_rejected(
    inst: &wrcg_formats::terrain_extract::PwsVegetationInstance,
    raw_name: &str,
    species: &str,
    surface_sampler: Option<&TerrainSurfaceSampler>,
) -> bool {
    if !(is_stone_or_pebble_groundcover(raw_name) || is_stone_or_pebble_groundcover(species)) {
        return false;
    }
    surface_sampler
        .and_then(|s| s.sample_z_and_normal(inst.x_m, inst.y_m))
        .is_some_and(|(_, normal)| normal[2] < GROUNDCOVER_STONE_MIN_NORMAL_Z)
}

fn resolve_pws_final_veg_scale(
    inst: &wrcg_formats::terrain_extract::PwsVegetationInstance,
    raw_name: &str,
    species: &str,
    mapped_def: Option<&crate::foliage_07::GroundcoverSpeciesDef>,
    is_native: bool,
    ctx: &PwsVegFilterCtx<'_>,
) -> Option<f64> {
    if is_pws_pebble_slope_rejected(inst, raw_name, species, ctx.placement.surface_sampler) {
        return None;
    }
    let gravel_tuft_clear = if ctx.placement.is_gravel
        && is_pws_dryplant_or_grass_tuft(
            raw_name,
            ctx.placement
                .vegetation_asset_uris
                .and_then(|m| m.get(&inst.type_index))
                .map(String::as_str),
            species,
        ) {
        gravel_pws_grass_road_clearance(
            ctx.placement.region,
            ctx.placement.road_clearance,
            [inst.x_m, inst.y_m, inst.z_m],
        )
    } else {
        None
    };
    let mut sc = resolve_pws_veg_scale_inner(&PwsVegScaleQuery {
        raw_scale: inst.scale,
        pos_m: [inst.x_m, inst.y_m, inst.z_m],
        species,
        mapped_def,
        road_clearance: ctx.placement.road_clearance,
        gravel_tuft_clear,
    })?;
    if (is_stone_or_pebble_groundcover(raw_name) || is_stone_or_pebble_groundcover(species))
        && let Some(field) = ctx.placement.road_clearance.filter(|f| f.has_road)
    {
        let clear = if is_stone_or_pebble_groundcover(raw_name) {
            groundcover_stone_or_pebble_clear_m(raw_name)
        } else {
            groundcover_stone_or_pebble_clear_m(species)
        };
        let dist = field.sample_dist_3d_m(inst.x_m, inst.y_m, inst.z_m);
        if dist.is_finite() && dist < clear {
            return None;
        }
    }
    if mapped_def.is_none() && !is_native {
        let (_, mesh_obj) =
            regional_tree_mesh(ctx.placement.region, species, usize::from(inst.type_index));
        sc *= f64::from(stock_tree_height_scale_factor(
            ctx.placement.region,
            mesh_obj,
        ));
    }
    Some(sc)
}

struct PwsVegScaleQuery<'a> {
    raw_scale: f32,
    pos_m: [f32; 3],
    species: &'a str,
    mapped_def: Option<&'a crate::foliage_07::GroundcoverSpeciesDef>,
    road_clearance: Option<&'a RoadClearanceField>,
    gravel_tuft_clear: Option<(f32, f32)>,
}

#[cfg(test)]
fn resolve_pws_veg_scale(
    raw_scale: f32,
    x_m: f32,
    y_m: f32,
    z_m: f32,
    species: &str,
    mapped_def: Option<&crate::foliage_07::GroundcoverSpeciesDef>,
    road_clearance: Option<&RoadClearanceField>,
) -> Option<f64> {
    resolve_pws_veg_scale_inner(&PwsVegScaleQuery {
        raw_scale,
        pos_m: [x_m, y_m, z_m],
        species,
        mapped_def,
        road_clearance,
        gravel_tuft_clear: None,
    })
}

fn resolve_pws_veg_scale_inner(q: &PwsVegScaleQuery<'_>) -> Option<f64> {
    let [x_m, y_m, z_m] = q.pos_m;
    if let Some(def) = q.mapped_def {
        let clamped =
            f64::from(q.raw_scale).clamp(f64::from(def.scale[0]), f64::from(def.scale[1]));
        if let Some(field) = q.road_clearance.filter(|f| f.has_road) {
            let dist = field.sample_dist_3d_m(x_m, y_m, z_m);
            let raw_foot = def.radius_m * clamped as f32;
            let clear = if is_stone_or_pebble_groundcover(def.id) {
                groundcover_stone_or_pebble_clear_m(def.id).max(SPLAT_GRASS_ROAD_CLEAR_M + raw_foot)
            } else if let Some((gravel_clear, foot_share)) = q.gravel_tuft_clear {
                gravel_clear + foot_share * raw_foot
            } else {
                SPLAT_GRASS_ROAD_CLEAR_M + raw_foot.min(GRASS_MAX_CLEARANCE_RADIUS_M)
            };
            if dist.is_finite() && dist < clear {
                return None;
            }
        }
        Some(clamped)
    } else {
        if let Some(field) = q.road_clearance.filter(|f| f.has_road) {
            let dist = field.sample_dist_3d_m(x_m, y_m, z_m);
            if is_stone_or_pebble_groundcover(q.species) {
                if dist.is_finite() && dist < groundcover_stone_or_pebble_clear_m(q.species) {
                    return None;
                }
            } else if is_shrub_or_herbaceous_species(q.species) && dist.is_finite() {
                let clear = q
                    .gravel_tuft_clear
                    .map_or(SPLAT_GRASS_ROAD_CLEAR_M, |(base, _)| base);
                if dist < clear {
                    return None;
                }
            }
        }
        Some(cap_veg_scale(f64::from(q.raw_scale), q.species))
    }
}

const PWS_CONIFER_TOKENS: &[&str] = &[
    "DOUGLAS", "CONIFER", "PINE", "SPRUCE", "FIR", "CEDAR", "CYPRESS", "LARCH",
];
const PWS_BROADLEAF_TOKENS: &[&str] = &[
    "MAPLE",
    "SPREADMAPLE",
    "OAK",
    "BIRCH",
    "SCHIMA",
    "BIGNAY",
    "ASH",
    "BEECH",
    "POPLAR",
    "WILLOW",
    "OLIVE",
    "TREE",
    "ALDER",
    "CHESTNUT",
];
const PWS_SHRUB_OVERRIDE_TOKENS: &[&str] = &[
    "AZALEA", "AZALE", "HAZEL", "CATKIN", "CATKINS", "ROSEMARY", "BRAMBLE", "FERN", "PATCH",
];
const PWS_TRUE_GRASS_TOKENS: &[&str] = &[
    "GRASS",
    "GRASSPACK",
    "CUTGRASS",
    "WILDGRASS",
    "FINGERGRASS",
    "ROUGHGRASS",
    "CLOVER",
    "REED",
    "MOSS",
];
const PWS_ARID_HERB_TOKENS: &[&str] = &[
    "FLOWER", "FLOWERS", "WEED", "HERB", "STRAW", "SAGE", "DRYPLANT", "PLANT", "PLANTS", "FERN",
];
const PWS_SHRUB_TOKENS: &[&str] = &["BUSH", "SHRUB", "HEDGE", "HEDGEROW", "BRAMBLE", "BOXTHORN"];

fn is_woody_desert_shrub_token(text: &str) -> bool {
    let up = text.to_ascii_uppercase();
    if up.contains("SAGE_SMALL") || up.contains("SMALL_SAGE") {
        return false;
    }
    up.contains("GREENSHRUB")
        || up.contains("DRYSHRUB")
        || up.contains("AZALEA_P")
        || up.contains("SAGEBRUSH")
        || up.contains("CRAPEMYRTLE")
        || has_any_token(text, &["SAGE", "MYRTLE"])
}

fn has_mesh_asset_ext(uri: &str) -> bool {
    Path::new(uri.trim())
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("psi") || ext.eq_ignore_ascii_case("p3d"))
}

const PWS_PSI_GRASS_TOKENS: &[&str] = &[
    "WEEDGRASS",
    "WILDGRASS",
    "GRASS",
    "FINGERGRASS",
    "WHEATFIELD",
];
const PWS_PSI_WOODY_BUSH_TOKENS: &[&str] = &["BUSH", "SHRUB", "ROSEMARY", "BRAMBLE", "AZALE"];

fn is_native_beech_tree_uri(uri: &str) -> bool {
    let trimmed = uri.trim();
    if !has_mesh_asset_ext(trimmed) {
        return false;
    }
    let up = trimmed.to_ascii_uppercase().replace('\\', "/");
    !up.contains("BILLBOARD")
        && !up.contains("BARE")
        && !up.contains("DEAD")
        && !up.contains("SNOW")
        && up.contains("/BEECH/")
        && up.contains("/TREE/")
}

fn native_beech_species_key(uri: &str) -> String {
    let key = native_flora_species_key(uri);
    if key == "native_flora:TREE" {
        "native_flora:BEECH_TREE".to_string()
    } else {
        key
    }
}

/// Route grass `.PSI` meshes (e.g. Greek `type=4` `"Grass_Bush"` -> `WEEDGRASS_01.PSI`) to
/// groundcover before checking `has_shrub_token` on the node name, while keeping woody bush
/// `.PSI` assets intact.
fn classify_pws_groundcover_psi(psi_stem: &str, region: FoliageRegion) -> Option<&'static str> {
    if psi_stem.is_empty()
        || PWS_PSI_WOODY_BUSH_TOKENS
            .iter()
            .any(|tok| psi_stem.contains(tok))
    {
        return None;
    }
    if PWS_PSI_GRASS_TOKENS
        .iter()
        .any(|tok| psi_stem.contains(tok))
    {
        return Some("grass");
    }
    if psi_stem.contains("DRYPLANT") {
        return Some(
            if matches!(region, FoliageRegion::AridDesert | FoliageRegion::Savanna) {
                ARID_TUFT_SPECIES
            } else {
                "grass"
            },
        );
    }
    None
}

/// Tight gravel-verge road-edge clearance (m) for small WRCG `PEBBLES_M_*` native groundcover.
const PEBBLE_NATIVE_ROAD_CLEAR_M: f32 = 0.35;

fn groundcover_stone_or_pebble_clear_m(name: &str) -> f32 {
    if name.to_ascii_uppercase().contains("PEBBLE") {
        PEBBLE_NATIVE_ROAD_CLEAR_M
    } else {
        GROUNDCOVER_STONE_ROAD_CLEAR_M
    }
}

fn is_pebble_psi_uri(uri: &str) -> bool {
    let up = uri.to_ascii_uppercase();
    up.contains("PEBBLES_M_") || up.contains("PEBBLE")
}

fn is_native_hazel_uri(uri: &str) -> bool {
    let trimmed = uri.trim();
    if !has_mesh_asset_ext(trimmed) {
        return false;
    }
    let up = trimmed.to_ascii_uppercase().replace('\\', "/");
    !up.contains("BILLBOARD")
        && !up.contains("BARE")
        && !up.contains("DEAD")
        && !up.contains("SNOW")
        && (up.contains("/HAZEL/") || up.contains("HAZEL_"))
}

fn classify_pws_native_override(
    type_name: &str,
    asset_uri: Option<&str>,
    region: FoliageRegion,
) -> Option<String> {
    if let Some(uri) = asset_uri.filter(|u| has_mesh_asset_ext(u) && is_pebble_psi_uri(u)) {
        return Some(native_flora_species_key(uri));
    }
    if !matches!(region, FoliageRegion::AridDesert | FoliageRegion::Savanna)
        && let Some(uri) = asset_uri.filter(|u| is_native_flower_uri(u))
    {
        return Some(native_flora_species_key(uri));
    }
    if is_exotic_native_flora_token(type_name)
        || asset_uri.is_some_and(is_exotic_native_flora_token)
    {
        let src = asset_uri
            .filter(|u| is_exotic_native_flora_token(u))
            .unwrap_or(type_name);
        return Some(native_flora_species_key(src));
    }
    if region != FoliageRegion::NordicSnow
        && let Some(uri) = asset_uri.filter(|u| is_native_beech_tree_uri(u))
    {
        return Some(native_beech_species_key(uri));
    }
    if region != FoliageRegion::NordicSnow
        && let Some(uri) = asset_uri.filter(|u| is_native_hazel_uri(u))
    {
        return Some(native_flora_species_key(uri));
    }
    None
}

fn classify_pws_veg_species(
    type_name: &str,
    asset_uri: Option<&str>,
    is_section_d_tree: bool,
    region: FoliageRegion,
) -> String {
    if let Some(native) = classify_pws_native_override(type_name, asset_uri, region) {
        return native;
    }
    let combined = match asset_uri {
        Some(uri) if !uri.trim().is_empty() => format!("{type_name} {uri}"),
        _ => type_name.to_string(),
    };
    let upper = combined.to_ascii_uppercase();
    let psi_upper = asset_uri
        .map_or("", str::trim)
        .to_ascii_uppercase()
        .replace('\\', "/");
    let psi_stem = psi_upper.rsplit('/').next().unwrap_or("");
    let is_tree_psi = psi_upper.contains("/TREE/");
    let is_shrub_override = !is_tree_psi && has_any_token(&combined, PWS_SHRUB_OVERRIDE_TOKENS);
    let has_shrub_token = has_any_token(&combined, PWS_SHRUB_TOKENS);
    let is_true_grass = has_any_token(&combined, PWS_TRUE_GRASS_TOKENS)
        || upper.contains("WILDGRASS")
        || upper.contains("CUTGRASS")
        || upper.contains("WEEDGRASS");
    let is_snow_bush = upper.contains("BUSHDEAD_SNOW")
        || (region == FoliageRegion::NordicSnow
            && (has_shrub_token
                || is_shrub_override
                || has_any_token(&combined, &["SCRUB", "BUSHDEAD"])));
    if !is_tree_psi
        && !is_snow_bush
        && let Some(sp) = classify_pws_groundcover_psi(psi_stem, region)
    {
        return sp.to_string();
    }
    if !is_shrub_override && !has_shrub_token && has_any_token(&combined, PWS_CONIFER_TOKENS) {
        return "pine".to_string();
    }
    if !is_shrub_override && !has_shrub_token && has_any_token(&combined, &["BIRCH", "ASPEN"]) {
        return "birch".to_string();
    }
    if !is_shrub_override
        && !has_shrub_token
        && (is_section_d_tree || has_any_token(&combined, PWS_BROADLEAF_TOKENS))
    {
        return "oak".to_string();
    }
    if is_snow_bush {
        return WINTER_SCRUB_SPECIES.to_string();
    }
    // Keep actual grass types (`GRASS_CUT`, `WILD_GRASS`, `ROUGH_GRASS`, `GRASSPACK`, etc.) inside
    // the 650k distance-prioritized `"grass"` pool on ALL biomes so they never balloon `WrcgVeg_*`.
    if is_true_grass {
        return "grass".to_string();
    }
    // Preserve native woody desert/Mediterranean shrubs (`GREENSHRUB*`, `SAGE*`, `MYRTLE*`,
    // `CRAPEMYRTLE*`, `AZALEA_P_*`, `DRYSHRUB*`) as real `.P3D` flora or full-size stock `SHRUBS`
    // instead of downgrading them to `ARID_TUFTS` grass tufts.
    if region != FoliageRegion::NordicSnow
        && (asset_uri.is_some_and(is_woody_desert_shrub_token)
            || is_woody_desert_shrub_token(type_name))
    {
        if let Some(uri) = asset_uri
            .filter(|u| has_mesh_asset_ext(u) && !u.to_ascii_uppercase().contains("BILLBOARD"))
        {
            return native_flora_species_key(uri);
        }
        return "shrub".to_string();
    }
    if is_shrub_override {
        return "shrub".to_string();
    }
    let is_herb_like = has_any_token(&combined, PWS_ARID_HERB_TOKENS)
        || upper.contains("DRY_PLANT")
        || upper.contains("DRYPLANT");
    if is_herb_like {
        return if matches!(region, FoliageRegion::AridDesert | FoliageRegion::Savanna) {
            ARID_TUFT_SPECIES.to_string()
        } else {
            "grass".to_string()
        };
    }
    if matches!(region, FoliageRegion::NordicSnow) {
        return WINTER_SCRUB_SPECIES.to_string();
    }
    if matches!(region, FoliageRegion::AridDesert | FoliageRegion::Savanna) {
        let explicit_tall = has_any_token(&combined, &["HEDGE", "HEDGEROW"])
            || (upper.contains("TALL") && has_any_token(&combined, &["BUSH", "SHRUB"]));
        return if explicit_tall {
            "shrub".to_string()
        } else {
            LOW_SCRUB_SPECIES.to_string()
        };
    }
    if has_any_token(&combined, PWS_SHRUB_TOKENS) {
        "shrub".to_string()
    } else {
        LOW_SCRUB_SPECIES.to_string()
    }
}

/// Inputs for cooking referenced exotic WRCG `.P3D` native flora meshes, MICs, and `.PTX` textures.
pub(crate) struct NativeFloraCookInput<'a> {
    pub pool: &'a rayon::ThreadPool,
    pub wrcg_fs: &'a WrcgFs,
    pub stage_name: &'a str,
    pub env_dir: &'a Path,
    pub env_ue_base: &'a str,
    pub donors: &'a DonorClonerPool,
    pub tex_lookup: &'a mut CookedTextureLookup,
    pub default_matte_orm: Option<&'a (String, String)>,
    pub default_foliage_normal_roughness: Option<&'a (String, String)>,
    pub is_snow: bool,
    pub road_albedo: f32,
    pub fallback_mat: (&'a str, &'a str),
}

/// Output of [`cook_native_flora_meshes`].
#[derive(Debug, Default)]
pub(crate) struct NativeFloraCookOutput {
    pub meshes: HashMap<String, CookedNativeFloraMesh>,
    pub textures_cooked: usize,
    pub orm_textures_cooked: usize,
    pub materials_cloned: usize,
}

struct LoadedNativeFlora {
    species_key: String,
    asset: ExtractedPropAsset,
    lod0: Vec<P3dRenderSection>,
    extra_lods: Vec<Vec<P3dRenderSection>>,
}

/// Load referenced exotic WRCG `.P3D` flora assets directly from `.PKG`, cook any missing `.PTX`
/// textures and bark/leaf MICs (`alpha_tested` -> `MaskedTwoSided`, solid bark -> `Opaque`), and
/// emit multi-LOD UE 5.6 `StaticMeshAsset`s (skipping `<= 8`-tri billboard LODs).
///
/// Any individual flora asset that fails to load logs a warning and is omitted so `pipeline_07`
/// falls back cleanly to the region's arid/savanna/stock tree instead of aborting the stage export.
pub(crate) fn cook_native_flora_meshes(
    input: &mut NativeFloraCookInput<'_>,
    native_flora_uris: &BTreeMap<String, String>,
) -> Result<NativeFloraCookOutput> {
    if native_flora_uris.is_empty() {
        return Ok(NativeFloraCookOutput::default());
    }
    let pkgs = input.wrcg_fs.open_pkg_collection().ok();
    let loaded = load_native_flora_assets(input.wrcg_fs, pkgs.as_ref(), native_flora_uris);
    if loaded.is_empty() {
        return Ok(NativeFloraCookOutput::default());
    }

    let mut alpha_cache: HashMap<String, Option<AlphaCoverageStats>> = HashMap::new();
    let (textures_cooked, orm_textures_cooked) =
        cook_native_flora_textures(input, pkgs.as_ref(), &loaded, &mut alpha_cache)?;

    let foliage_dir = input.env_dir.join("Foliage");
    let mat_dir = input.env_dir.join("Materials").join("Foliage");
    let mat_ue_base = format!("{}/Materials/Foliage", input.env_ue_base);
    fs::create_dir_all(&mat_dir)?;
    let mut mat_cache = PbrMaterialCache::new(input.donors, mat_dir, mat_ue_base)
        .with_default_matte_orm(input.default_matte_orm.cloned())
        .with_default_foliage_normal_roughness(input.default_foliage_normal_roughness.cloned());
    let mesh_ctx = NativeFloraMeshBuildCtx {
        wrcg_fs: input.wrcg_fs,
        pkgs: pkgs.as_ref(),
        tex_lookup: input.tex_lookup,
        foliage_dir: &foliage_dir,
        env_ue_base: input.env_ue_base,
        stage_name: input.stage_name,
        is_snow: input.is_snow,
        fallback_mat: input.fallback_mat,
    };
    let mut meshes = HashMap::new();
    let mut used_names = HashSet::new();
    for item in loaded {
        let stem_raw = item
            .species_key
            .get(..NATIVE_FLORA_SPECIES_PREFIX.len())
            .filter(|p| p.eq_ignore_ascii_case(NATIVE_FLORA_SPECIES_PREFIX))
            .map_or(item.species_key.as_str(), |_| {
                &item.species_key[NATIVE_FLORA_SPECIES_PREFIX.len()..]
            });
        let clean_stem: String = sanitize_ue_asset_token(stem_raw).chars().take(48).collect();
        let base_name = format!("SM_{}Flora_{clean_stem}", input.stage_name);
        let mesh_name = allocate_unique_asset_name(&mut used_names, &base_name);
        let mut caches = NativeFloraCookCaches {
            mat_cache: &mut mat_cache,
            alpha_cache: &mut alpha_cache,
        };
        match cook_native_flora_mesh_asset(
            &mesh_ctx,
            &item.species_key,
            &mesh_name,
            &item.asset,
            &item.lod0,
            item.extra_lods,
            &mut caches,
        ) {
            Ok(Some(cooked)) => {
                meshes.insert(cooked.species_key.clone(), cooked);
            }
            Ok(None) => {
                eprintln!(
                    "[rust-exporter] warning: native flora '{}' produced 0 valid triangles; falling back to regional stock tree",
                    item.species_key
                );
            }
            Err(err) => {
                eprintln!(
                    "[rust-exporter] warning: failed to cook native flora '{}': {err}; falling back to regional stock tree",
                    item.species_key
                );
            }
        }
    }
    let materials_cloned = mat_cache.cloned_count();
    eprintln!(
        "[rust-exporter] cooked {} / {} native WRCG flora meshes ({textures_cooked} textures, {orm_textures_cooked} ORM, {materials_cloned} MICs)",
        meshes.len(),
        native_flora_uris.len()
    );
    Ok(NativeFloraCookOutput {
        meshes,
        textures_cooked,
        orm_textures_cooked,
        materials_cloned,
    })
}

fn load_native_flora_assets(
    wrcg_fs: &WrcgFs,
    pkgs: Option<&wrcg_formats::pkg::PkgCollection>,
    native_flora_uris: &BTreeMap<String, String>,
) -> Vec<LoadedNativeFlora> {
    let mut loaded: Vec<LoadedNativeFlora> = Vec::with_capacity(native_flora_uris.len());
    for (species_key, uri) in native_flora_uris {
        let asset = match load_flora_p3d_asset_with_pkg(wrcg_fs, pkgs, uri) {
            Ok(a) => a,
            Err(err) => {
                eprintln!(
                    "[rust-exporter] warning: failed to load native flora '{species_key}' from '{uri}': {err}; falling back to regional stock tree"
                );
                continue;
            }
        };
        let raw_p3d = match wrcg_fs.read_bytes_with_pkg(&asset.p3d_path, pkgs) {
            Ok(b) => b,
            Err(err) => {
                eprintln!(
                    "[rust-exporter] warning: failed to read native flora P3D '{}' for '{species_key}': {err}; falling back to regional stock tree",
                    asset.p3d_path
                );
                continue;
            }
        };
        let Ok(model) = read_p3d(&raw_p3d) else {
            eprintln!(
                "[rust-exporter] warning: failed to parse native flora P3D '{}' for '{species_key}'; falling back to regional stock tree",
                asset.p3d_path
            );
            continue;
        };
        let lod0 = model.extract_lod_render_sections(0, &asset.psi_bindings_by_slot);
        if lod0.is_empty() {
            eprintln!(
                "[rust-exporter] warning: native flora '{}' ('{}') has empty LOD0; falling back to regional stock tree",
                species_key, asset.p3d_path
            );
            continue;
        }
        let mut raw_extra_lods = Vec::new();
        for level in [1u8, 2u8] {
            let secs = model.extract_lod_render_sections(level, &asset.psi_bindings_by_slot);
            if !secs.is_empty() {
                raw_extra_lods.push(secs);
            }
        }
        loaded.push(LoadedNativeFlora {
            species_key: species_key.clone(),
            asset,
            lod0,
            extra_lods: filter_native_flora_extra_lods(raw_extra_lods),
        });
    }
    loaded
}

fn allocate_unique_asset_name(used: &mut HashSet<String>, base: &str) -> String {
    if used.insert(base.to_ascii_uppercase()) {
        return base.to_string();
    }
    let mut suffix = 2u32;
    loop {
        let cand = format!("{base}_{suffix:02}");
        if used.insert(cand.to_ascii_uppercase()) {
            return cand;
        }
        suffix += 1;
    }
}

struct RawNativeFloraTextures {
    items: Vec<(TextureRole, String, Vec<u8>)>,
    alpha_items: Vec<(String, Vec<u8>, String, Vec<u8>)>,
    ss_items: Vec<(String, Vec<u8>)>,
}

fn load_native_flora_raw_textures(
    wrcg_fs: &WrcgFs,
    pkgs: Option<&wrcg_formats::pkg::PkgCollection>,
    tex_work: NativeFloraTextureWork,
) -> (RawNativeFloraTextures, BTreeSet<String>) {
    let items: Vec<(TextureRole, String, Vec<u8>)> = tex_work
        .work
        .into_iter()
        .filter_map(|(role, vpath)| {
            wrcg_fs
                .read_bytes_with_pkg(&vpath, pkgs)
                .ok()
                .map(|bytes| (role, vpath, bytes))
        })
        .collect();
    let alpha_items: Vec<(String, Vec<u8>, String, Vec<u8>)> = tex_work
        .alpha_pairs
        .into_values()
        .filter_map(|(diff_vp, alpha_vp)| {
            let diff_raw = wrcg_fs.read_bytes_with_pkg(&diff_vp, pkgs).ok()?;
            let alpha_raw = wrcg_fs.read_bytes_with_pkg(&alpha_vp, pkgs).ok()?;
            Some((diff_vp, diff_raw, alpha_vp, alpha_raw))
        })
        .collect();
    let ss_items: Vec<(String, Vec<u8>)> = tex_work
        .ss_diffs
        .into_iter()
        .filter_map(|diff_vp| {
            let cached = alpha_items
                .iter()
                .find(|(vp, _, _, _)| vp.eq_ignore_ascii_case(&diff_vp))
                .map(|(_, bytes, _, _)| bytes.clone());
            let bytes = cached.or_else(|| wrcg_fs.read_bytes_with_pkg(&diff_vp, pkgs).ok())?;
            Some((diff_vp, bytes))
        })
        .collect();
    (
        RawNativeFloraTextures {
            items,
            alpha_items,
            ss_items,
        },
        tex_work.pebble_diffs,
    )
}

fn cook_native_flora_ss_parallel(
    pool: &rayon::ThreadPool,
    ss_items: &[(String, Vec<u8>)],
    stem_map: &HashMap<String, String>,
    tex_out_dir: &Path,
    tex_ue_base: &str,
    is_snow: bool,
) -> Vec<CookedTextureInfo> {
    pool.install(|| {
        ss_items
            .par_iter()
            .filter_map(|(diff_vp, bytes)| {
                let stem = stem_map
                    .get(&normalize_vpath_key(diff_vp))
                    .map(String::as_str);
                cook_warmed_subsurface_ptx_bytes(
                    diff_vp,
                    bytes,
                    tex_out_dir,
                    tex_ue_base,
                    is_snow,
                    stem,
                )
                .ok()
            })
            .collect()
    })
}

fn cook_native_flora_textures(
    input: &mut NativeFloraCookInput<'_>,
    pkgs: Option<&wrcg_formats::pkg::PkgCollection>,
    loaded: &[LoadedNativeFlora],
    alpha_cache: &mut HashMap<String, Option<AlphaCoverageStats>>,
) -> Result<(usize, usize)> {
    let tex_work = collect_native_flora_texture_work(
        input.wrcg_fs,
        pkgs,
        loaded,
        input.tex_lookup,
        alpha_cache,
    );
    if tex_work.work.is_empty() && tex_work.alpha_pairs.is_empty() && tex_work.ss_diffs.is_empty() {
        return Ok((0, 0));
    }
    let tex_out_dir = input.env_dir.join("Textures");
    let tex_ue_base = format!("{}/Textures", input.env_ue_base);
    fs::create_dir_all(&tex_out_dir)?;
    let (raw, pebble_diffs) = load_native_flora_raw_textures(input.wrcg_fs, pkgs, tex_work);
    let flora_ptx_opts = PtxCookOptions {
        tex_out_dir: &tex_out_dir,
        tex_ue_base: &tex_ue_base,
        is_snow: input.is_snow,
        road_albedo: input.road_albedo,
        terrain_mean_linear_rgb: None,
        native_pebble_warm_rgb: None,
    };
    let pebble_ptx_opts = PtxCookOptions {
        native_pebble_warm_rgb: (!input.is_snow).then_some(NATIVE_PEBBLE_DEFAULT_WARM_RGB),
        ..flora_ptx_opts
    };
    let is_pebble_diff = |vp: &str| {
        pebble_diffs.contains(&normalize_vpath_key(vp))
            || vp.to_ascii_uppercase().contains("PEBBLES_M_")
    };
    if !input.is_snow && !pebble_diffs.is_empty() {
        eprintln!(
            "[rust-exporter] native flora pebble albedo calibration enabled for {} texture(s)",
            pebble_diffs.len()
        );
    }
    let stem_map = build_raw_ptx_stem_map(&raw.items, &raw.alpha_items, &raw.ss_items);
    let mut cooked: Vec<CookedTextureInfo> = input.pool.install(|| {
        raw.items
            .par_iter()
            .filter_map(|(role, vpath, bytes)| {
                let opts = if *role == TextureRole::Diffuse && is_pebble_diff(vpath) {
                    &pebble_ptx_opts
                } else {
                    &flora_ptx_opts
                };
                let stem = stem_map
                    .get(&normalize_vpath_key(vpath))
                    .map(String::as_str);
                cook_ptx_bytes(*role, vpath, bytes, opts, stem).ok()
            })
            .collect()
    });
    let (pebble_alpha, regular_alpha): (Vec<_>, Vec<_>) = raw
        .alpha_items
        .into_iter()
        .partition(|(diff_vp, _, _, _)| is_pebble_diff(diff_vp));
    cooked.extend(cook_alpha_diffuse_pairs_parallel(
        input.pool,
        &regular_alpha,
        &flora_ptx_opts,
        &stem_map,
    ));
    cooked.extend(cook_alpha_diffuse_pairs_parallel(
        input.pool,
        &pebble_alpha,
        &pebble_ptx_opts,
        &stem_map,
    ));
    cooked.extend(cook_native_flora_ss_parallel(
        input.pool,
        &raw.ss_items,
        &stem_map,
        &tex_out_dir,
        &tex_ue_base,
        input.is_snow,
    ));
    let mut orm_count = 0usize;
    for tex in &cooked {
        if tex.is_orm {
            orm_count += 1;
        }
        input.tex_lookup.insert(
            tex.source_vpath.as_deref(),
            &tex.package_path,
            &tex.object_name,
        );
    }
    Ok((cooked.len(), orm_count))
}

const FLORA_SUBSURFACE_MAX_DIM: u32 = 1024;

fn warm_subsurface_rgba8(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let in_r = f32::from(px[0]);
        let in_g = f32::from(px[1]);
        let in_b = f32::from(px[2]);
        let mut r = in_r * 0.65;
        let mut g = in_g * 0.70;
        let mut b = in_b * 0.42;
        // Mildly warm ultra-dark foliage atlases in backlit shadow without bleaching bush domes
        // or brightening pure-black cutout margins.
        let in_luma = 0.2126 * in_r + 0.7152 * in_g + 0.0722 * in_b;
        if in_luma > 4.0 && in_luma < 90.0 {
            let dark_t = ((90.0 - in_luma) / 90.0).clamp(0.0, 1.0);
            r = r.max(36.0 * dark_t + r * (1.0 - dark_t));
            g = g.max(35.0 * dark_t + g * (1.0 - dark_t));
            b = b.max(14.0 * dark_t + b * (1.0 - dark_t));
        }
        // Softly compress already-bright crop/vegetable leaves so jp_06 / ke_10 stay natural.
        let out_luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if out_luma > 170.0 {
            let target = 170.0 + (out_luma - 170.0) * 0.20;
            let scale = target / out_luma;
            r *= scale;
            g *= scale;
            b *= scale;
        }
        px[0] = r.round().clamp(0.0, 255.0) as u8;
        px[1] = g.round().clamp(0.0, 255.0) as u8;
        px[2] = b.round().clamp(0.0, 255.0) as u8;
        px[3] = 255;
    }
}

fn cook_warmed_subsurface_ptx_bytes(
    diff_vpath: &str,
    diff_raw: &[u8],
    tex_out_dir: &Path,
    tex_ue_base: &str,
    is_snow: bool,
    stem_override: Option<&str>,
) -> Result<CookedTextureInfo> {
    let ptx = read_ptx(diff_raw)
        .with_context(|| format!("Failed to parse flora diffuse PTX '{diff_vpath}' for SS"))?;
    let Some(m0) = ptx.mips.first() else {
        bail!("Flora diffuse PTX '{diff_vpath}' has 0 mips");
    };
    let rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data)?;
    let (out_w, out_h, mut warmed) =
        downsample_rgba8_to_max_dim(rgba, m0.width, m0.height, FLORA_SUBSURFACE_MAX_DIM);
    let upper_vpath = diff_vpath.to_ascii_uppercase();
    if is_snow {
        for px in warmed.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
    } else {
        if is_pale_neutral_tree_leaf_vpath(&upper_vpath) || is_bright_bush_leaf_vpath(&upper_vpath)
        {
            let plan = plan_diffuse_adjustment_for_stage(&upper_vpath, &warmed, None, is_snow);
            apply_diffuse_adjustment(&mut warmed, plan);
        }
        warm_subsurface_rgba8(&mut warmed);
    }
    let src_bc3 = pack_rgba_alpha_as_bc3_source(&warmed, out_w, out_h);
    let mip0 = encode_rgba_to_bc3_with_source_alpha(&warmed, out_w, out_h, &src_bc3)?;
    let mut mips = vec![Texture2DMip {
        size_x: out_w as i32,
        size_y: out_h as i32,
        size_z: 1,
        data: mip0,
        storage: MipStorage::Inline,
    }];
    append_rgba_bc3_tail_mips(out_w, out_h, warmed, false, &mut mips)?;
    let clean_stem = stem_override.map_or_else(|| sanitize_ptx_stem(diff_vpath), str::to_string);
    let object_name = format!("T_{clean_stem}_SS");
    let package_path = format!("{tex_ue_base}/{object_name}");
    Texture2DAsset::new(
        package_path.clone(),
        object_name.clone(),
        PixelFormat::Dxt5,
        out_w as i32,
        out_h as i32,
        true,
        mips,
    )
    .write_to_files(&tex_out_dir.join(format!("{object_name}.uasset")))?;
    Ok(CookedTextureInfo {
        package_path,
        object_name,
        is_diffuse: true,
        is_normal: false,
        is_orm: false,
        source_vpath: Some(subsurface_texture_key(diff_vpath)),
    })
}

type AlphaDiffusePairMap = BTreeMap<String, (String, String)>;

struct NativeFloraTextureWork {
    work: Vec<(TextureRole, String)>,
    alpha_pairs: AlphaDiffusePairMap,
    ss_diffs: Vec<String>,
    pebble_diffs: BTreeSet<String>,
}

fn collect_native_flora_texture_work(
    wrcg_fs: &WrcgFs,
    pkgs: Option<&wrcg_formats::pkg::PkgCollection>,
    loaded: &[LoadedNativeFlora],
    tex_lookup: &CookedTextureLookup,
    alpha_cache: &mut HashMap<String, Option<AlphaCoverageStats>>,
) -> NativeFloraTextureWork {
    let mut work: Vec<(TextureRole, String)> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut seen_ss: BTreeSet<String> = BTreeSet::new();
    let mut ss_diffs: Vec<String> = Vec::new();
    let mut pebble_diffs: BTreeSet<String> = BTreeSet::new();
    let mut non_pebble_diffs: BTreeSet<String> = BTreeSet::new();
    let mut alpha_pairs: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut queue = |role: TextureRole, uri: Option<&str>| {
        let Some(vpath) = uri.filter(|u| !u.trim().is_empty()) else {
            return;
        };
        if tex_lookup.resolve(vpath).is_some() {
            return;
        }
        if seen.insert(vpath.to_ascii_uppercase()) {
            work.push((role, vpath.to_string()));
        }
    };
    for item in loaded {
        let item_is_pebble = item.species_key.to_ascii_uppercase().contains("PEBBLE");
        for mat in item
            .asset
            .materials_by_pma
            .values()
            .chain(item.asset.materials_by_node.values())
        {
            let diff = mat.diffuse_map.as_deref().filter(|u| !u.trim().is_empty());
            let alpha = mat.alpha_map.as_deref().filter(|u| !u.trim().is_empty());
            if let Some(d) = diff {
                let d_key = normalize_vpath_key(d);
                if item_is_pebble {
                    pebble_diffs.insert(d_key);
                } else {
                    non_pebble_diffs.insert(d_key);
                }
            }
            if let (Some(d), Some(a)) = (diff, alpha) {
                let merged_key = merged_alpha_diffuse_key(d, a);
                if tex_lookup.resolve(&merged_key).is_none() {
                    alpha_pairs
                        .entry(normalize_vpath_key(&merged_key))
                        .or_insert_with(|| (d.to_string(), a.to_string()));
                }
            } else {
                queue(TextureRole::Diffuse, diff);
            }
            if let Some(d) = diff {
                let alpha_stats = if !mat.alpha_tested && is_foliage_or_plant_material_hint(mat) {
                    probe_ptx_alpha_coverage(wrcg_fs, pkgs, d, alpha_cache)
                } else {
                    None
                };
                if classify_native_flora_material_archetype_with_alpha(mat, alpha_stats)
                    == DonorArchetype::FoliageTwoSided
                    && tex_lookup.resolve(&subsurface_texture_key(d)).is_none()
                    && seen_ss.insert(normalize_vpath_key(d))
                {
                    ss_diffs.push(d.to_string());
                }
            }
            queue(TextureRole::Normal, mat.normal_map.as_deref());
            queue(TextureRole::StructureIor, mat.ior_map.as_deref());
            queue(TextureRole::Emissive, mat.emissive_map.as_deref());
        }
    }
    pebble_diffs.retain(|k| !non_pebble_diffs.contains(k));
    NativeFloraTextureWork {
        work,
        alpha_pairs,
        ss_diffs,
        pebble_diffs,
    }
}

/// Shared stage-wide terrain surface textures (`M_Simple` matte ORM, detail normal, flat normal,
/// and multi-surface `RoadSimple` slots).
#[derive(Debug, Clone, Default)]
pub(crate) struct StageTerrainSurfaceTextures {
    /// Shared `T_<Stage>TerrainL` (`16x16` DXT1 `[255, 235, 0]` = AO 1.0, Rough 0.92, Spec 0).
    pub matte_orm: Option<(String, String)>,
    /// Shared fallback `T_<Stage>TerrainDetailN*` detail normal map reference.
    pub detail_normal: Option<(String, String)>,
    /// Shared `T_<Stage>FlatNormal` for materials without a source normal map.
    pub flat_normal: Option<(String, String)>,
    /// Shared opaque `M_Simple` `MI_<Stage>RoadSimple` bound on Section 1 slot 0 and reused by
    /// elevated procedural road actors.
    pub road_simple_mat: Option<StaticMeshMaterialRef>,
    /// V-coordinate scale for meshes binding `road_simple_mat` (`0.5` for detiled `2048x4096`).
    pub road_simple_v_scale: f32,
    /// Per-surface cooked `RoadSimple` material slots (`0` = primary `MI_<Stage>RoadSimple`,
    /// `1..N` = `MI_<Stage>RoadSimple_01..`, plus optional trailing `MI_<Stage>RoadSimplePlanar`).
    pub road_simple_slots: Vec<RoadSimpleCookedSlot>,
    /// 1:1 parallel interior mean sRGB luma for each entry in `road_simple_slots` (used to gate
    /// `Material4 = RoadBlend` strictly to visually matching dark tarmac slots).
    pub road_simple_slot_lumas: Vec<f32>,
    /// All-pixel mean linear RGB of the stage's dominant `Section 1` road diffuse (`RS_*`),
    /// used to harmonize gravel/dirt decals without grass-dominated `.PWS` green shift.
    pub dominant_road_mean_linear_rgb: Option<[f32; 3]>,
}

/// Bundled inputs for cooking terrain tiles directly from a `.PWS` [`ExtractedTerrain`],
/// including per-tile inline BC1 albedo + BC5 normal and shared matte ORM.
pub(crate) struct ExtractedTerrainCookInput<'a> {
    pub pool: &'a rayon::ThreadPool,
    pub wrcg_fs: &'a WrcgFs,
    pub terrain: &'a ExtractedTerrain,
    pub prm_assets: &'a [ExtractedPrmAsset],
    pub cliff_footprints: &'a [([f32; 2], [f32; 2])],
    pub static_curb_tris: &'a [WorldTri],
    pub static_wall_tris: &'a [WorldTri],
    pub static_tunnel_portal_tris: &'a [WorldTri],
    pub terrain_layers: &'a [PlmTerrainLayer],
    pub terrain_tiling: f32,
    pub route: &'a [RoutePoint],
    pub shift_m: [f32; 3],
    pub stage_name: &'a str,
    pub env_dir: &'a Path,
    pub env_ue_base: &'a str,
    pub donors: &'a DonorClonerPool,
    pub road_albedo: f32,
    pub road_tile_resolution: u32,
    pub tyre_marks: bool,
    pub fallback_mat_pkg: &'a str,
    pub fallback_mat_obj: &'a str,
}

/// Output of [`cook_extracted_terrain_pass`].
pub(crate) struct ExtractedTerrainCookOutput {
    pub conformed_positions: Vec<[f32; 3]>,
    pub shoulder_conformer: Option<RoadShoulderConformer>,
    pub raw_surface_sampler: Option<TerrainSurfaceSampler>,
    pub surface_sampler: Option<TerrainSurfaceSampler>,
    pub surface_textures: StageTerrainSurfaceTextures,
    pub baked_tiles: Vec<TerrainTile>,
    pub section1_road_tris: Vec<WorldTri>,
    pub gravel_section1_road_tris: Vec<WorldTri>,
    pub tarmac_section1_road_tris: Vec<WorldTri>,
    pub terrain_actors: Vec<PlacedActorEntry>,
    pub albedo_tiles_baked: usize,
    pub tile_materials_cloned: usize,
    pub terrain_verts_conformed: usize,
    pub road_tiles: usize,
}

struct PreparedTerrainMesh {
    road_scene: RoadBakeScene,
    road_tris: Vec<WorldTri>,
    wall_curb_grid: Option<WallCurbProximityGrid>,
    shoulder_conformer: Option<RoadShoulderConformer>,
    raw_surface_sampler: TerrainSurfaceSampler,
    conformed_positions: Vec<[f32; 3]>,
    terrain_verts_conformed: usize,
    baked_tiles: Vec<TerrainTile>,
}

fn collect_prm_triangles(asset: &ExtractedPrmAsset, water_only: bool, out: &mut Vec<WorldTri>) {
    for section in &asset.prm.sections {
        let Some(lod0) = section.lods.first() else {
            continue;
        };
        let xf = section.transform;
        for sub in &lod0.submeshes {
            if water_only
                && asset
                    .materials
                    .get(sub.material_index as usize)
                    .is_none_or(|m| m.class != WrcgMaterialClass::Water)
            {
                continue;
            }
            let n = sub.positions.len();
            for tri in sub.indices.as_chunks::<3>().0 {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= n || i1 >= n || i2 >= n {
                    continue;
                }
                let a = xf
                    .transform_point3(Vec3::from_array(sub.positions[i0]))
                    .to_array();
                let b = xf
                    .transform_point3(Vec3::from_array(sub.positions[i1]))
                    .to_array();
                let c = xf
                    .transform_point3(Vec3::from_array(sub.positions[i2]))
                    .to_array();
                out.push((a, b, c));
            }
        }
    }
}

pub(crate) fn collect_wall_footprint_tris(prm_assets: &[ExtractedPrmAsset]) -> Vec<WorldTri> {
    let mut wall_tris = Vec::new();
    for asset in prm_assets {
        if asset.kind != PrmSourceKind::SplineSkinned {
            continue;
        }
        let up = asset.virtual_path.to_ascii_uppercase();
        let is_excluded = ["KERB", "CURB", "BARRIER"]
            .iter()
            .any(|tok| up.contains(tok));
        let is_wall_name = ["WALL", "TUNNEL", "STONEWALL"]
            .iter()
            .any(|tok| up.contains(tok));
        if is_excluded || !is_wall_name {
            continue;
        }
        collect_prm_triangles(asset, false, &mut wall_tris);
    }
    wall_tris
}

pub(crate) fn collect_curb_footprint_tris(prm_assets: &[ExtractedPrmAsset]) -> Vec<WorldTri> {
    let mut curb_tris = Vec::new();
    for asset in prm_assets {
        if is_spline_curb_ribbon(asset) {
            collect_prm_triangles(asset, false, &mut curb_tris);
        }
    }
    curb_tris
}

fn is_static_sidewalk_or_gutter_prop(
    node_name: &str,
    psi_path: &str,
    bmin: Vec3,
    bmax: Vec3,
) -> bool {
    let hay = format!("{node_name} {psi_path}").to_ascii_uppercase();
    if ["WALL", "GRID", "FENCE", "SIGN", "LAMP", "POLE"]
        .iter()
        .any(|tok| hay.contains(tok))
    {
        return false;
    }
    let matches_name = [
        "SIDEWALK",
        "GUTTER",
        "DRAIN",
        "CANIVEAU",
        "CURB",
        "KERB",
        "ROUNDABOUT",
    ]
    .iter()
    .any(|tok| hay.contains(tok));
    matches_name && (bmax.z - bmin.z) <= 1.2
}

fn push_local_bbox_quad(
    out: &mut Vec<WorldTri>,
    world_transform: Mat4,
    bmin: Vec3,
    bmax: Vec3,
    z: f32,
) {
    let p00 = world_transform
        .transform_point3(Vec3::new(bmin.x, bmin.y, z))
        .to_array();
    let p10 = world_transform
        .transform_point3(Vec3::new(bmax.x, bmin.y, z))
        .to_array();
    let p11 = world_transform
        .transform_point3(Vec3::new(bmax.x, bmax.y, z))
        .to_array();
    let p01 = world_transform
        .transform_point3(Vec3::new(bmin.x, bmax.y, z))
        .to_array();
    out.push((p00, p10, p11));
    out.push((p00, p11, p01));
}

fn is_static_tunnel_portal_prop(node_name: &str, psi_path: &str) -> bool {
    let hay = format!("{node_name} {psi_path}");
    has_any_token(&hay, &["TUNNEL", "TUNNELS"])
        && has_any_token(&hay, &["START", "END", "DOOR", "PORTAL"])
}

/// Collect world bottom/top bbox footprint quads of static `.PSI` tunnel portal props
/// (`TUNNEL_*_START`, `TUNNEL_*_END`, `TUNNEL_*_DOOR`, `TUNNEL_*_PORTAL`, e.g.
/// `IT_TUNNEL_01_START.PSI` at `fr_10`) so `RoadShoulderConformer` marks portal mouths as
/// `in_tunnel_zone = true`.
pub(crate) fn collect_static_tunnel_portal_tris(ir: &StageSourceIr) -> Vec<WorldTri> {
    let mut out = Vec::new();
    for inst in &ir.prop_instances {
        if !is_static_tunnel_portal_prop(&inst.node_name, &inst.psi_path) {
            continue;
        }
        let Some(asset) = ir.prop_catalog.get(&inst.psi_path) else {
            continue;
        };
        let bmin = asset.mesh_bbox_min;
        let bmax = asset.mesh_bbox_max;
        if !bmin.is_finite() || !bmax.is_finite() {
            continue;
        }
        push_local_bbox_quad(&mut out, inst.world_transform, bmin, bmax, bmin.z);
        push_local_bbox_quad(&mut out, inst.world_transform, bmin, bmax, bmax.z);
    }
    out
}

fn is_static_retaining_wall_prop(node_name: &str, psi_path: &str) -> bool {
    let hay = format!("{node_name} {psi_path}");
    let is_excluded = has_any_token(
        &hay,
        &[
            "KERB",
            "CURB",
            "BARRIER",
            "FENCE",
            "SIGN",
            "LAMP",
            "POLE",
            "GUARDRAIL",
            "FLAG",
            "BANNER",
            "POST",
            "LIGHT",
            "WIRE",
            "ADBOARD",
            "GRAFFITI",
            "POSTER",
            "DECAL",
        ],
    );
    !is_excluded && has_any_token(&hay, &["WALL", "STONEWALL"])
}

fn is_inclined_retaining_wall_prop(node_name: &str, psi_path: &str) -> bool {
    let hay = format!("{node_name} {psi_path}").to_ascii_uppercase();
    hay.contains("WALL") && hay.contains("INCLINED")
}

fn is_static_bridge_prop(node_name: &str, psi_path: &str) -> bool {
    let hay = format!("{node_name} {psi_path}");
    let is_excluded = has_any_token(
        &hay,
        &[
            "SIGN",
            "BANNER",
            "FLAG",
            "LIGHT",
            "LAMP",
            "POLE",
            "POST",
            "WIRE",
            "ADBOARD",
            "GRAFFITI",
            "POSTER",
            "DECAL",
            "SHADOW",
            "BARRIER",
            "FENCE",
            "GUARDRAIL",
        ],
    );
    !is_excluded && has_any_token(&hay, &["BRIDGE"])
}

fn pt3_bits_eq(a: [f32; 3], b: [f32; 3]) -> bool {
    a[0].to_bits() == b[0].to_bits()
        && a[1].to_bits() == b[1].to_bits()
        && a[2].to_bits() == b[2].to_bits()
}

fn is_bridge_quad_pair(c: &[WorldTri]) -> bool {
    pt3_bits_eq(c[0].0, c[1].0)
        && pt3_bits_eq(c[0].2, c[1].1)
        && pt3_bits_eq(c[2].0, c[3].0)
        && pt3_bits_eq(c[2].2, c[3].1)
}

fn is_wall_box_12(c: &[WorldTri]) -> bool {
    is_bridge_quad_pair(&c[..4])
        && pt3_bits_eq(c[4].0, c[0].0)
        && pt3_bits_eq(c[4].1, c[0].1)
        && pt3_bits_eq(c[4].2, c[2].1)
        && pt3_bits_eq(c[5].0, c[0].0)
        && pt3_bits_eq(c[5].1, c[2].1)
        && pt3_bits_eq(c[5].2, c[2].0)
        && pt3_bits_eq(c[6].0, c[0].1)
        && pt3_bits_eq(c[8].0, c[0].2)
        && pt3_bits_eq(c[10].0, c[1].2)
}

type WorldAabb = ([f32; 3], [f32; 3]);

fn split_static_wall_and_bridge_tris(tris: &[WorldTri]) -> (&[WorldTri], Vec<WorldAabb>) {
    let mut idx = 0usize;
    while idx + 12 <= tris.len() && is_wall_box_12(&tris[idx..idx + 12]) {
        idx += 12;
    }
    let (wall_tris, bridge_tris) = tris.split_at(idx);
    if bridge_tris.is_empty() || !bridge_tris.len().is_multiple_of(4) {
        return (tris, Vec::new());
    }
    let mut aabbs = Vec::with_capacity(bridge_tris.len() / 4);
    for chunk in bridge_tris.as_chunks::<4>().0 {
        if !is_bridge_quad_pair(chunk) {
            return (tris, Vec::new());
        }
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        for &(a, b, c) in chunk {
            for p in [a, b, c] {
                for k in 0..3 {
                    bmin[k] = bmin[k].min(p[k]);
                    bmax[k] = bmax[k].max(p[k]);
                }
            }
        }
        aabbs.push((bmin, bmax));
    }
    (wall_tris, aabbs)
}

/// Collect world footprint + vertical side quads of static `.PSI` retaining walls (`WALL_*`,
/// `JP_WALL_*`, `STONEWALL*`) followed by top/bottom bbox quad pairs of static bridge props
/// (`MC_BRIDGE_01`, etc.) so `prepare_conformed_terrain_mesh` splits them cleanly without
/// polluting `static_curb_tris` or tarmac `wall_curb_grid`.
pub(crate) fn collect_static_wall_footprint_tris(ir: &StageSourceIr) -> Vec<WorldTri> {
    let mut out = Vec::new();
    for inst in &ir.prop_instances {
        if !is_static_retaining_wall_prop(&inst.node_name, &inst.psi_path) {
            continue;
        }
        let Some(asset) = ir.prop_catalog.get(&inst.psi_path) else {
            continue;
        };
        let bmin = asset.mesh_bbox_min;
        let bmax = asset.mesh_bbox_max;
        if !bmin.is_finite() || !bmax.is_finite() || bmin.x > bmax.x || bmin.y > bmax.y {
            continue;
        }
        let xf = inst.world_transform;
        let corners = [
            xf.transform_point3(Vec3::new(bmin.x, bmin.y, bmin.z))
                .to_array(),
            xf.transform_point3(Vec3::new(bmax.x, bmin.y, bmin.z))
                .to_array(),
            xf.transform_point3(Vec3::new(bmax.x, bmax.y, bmin.z))
                .to_array(),
            xf.transform_point3(Vec3::new(bmin.x, bmax.y, bmin.z))
                .to_array(),
            xf.transform_point3(Vec3::new(bmin.x, bmin.y, bmax.z))
                .to_array(),
            xf.transform_point3(Vec3::new(bmax.x, bmin.y, bmax.z))
                .to_array(),
            xf.transform_point3(Vec3::new(bmax.x, bmax.y, bmax.z))
                .to_array(),
            xf.transform_point3(Vec3::new(bmin.x, bmax.y, bmax.z))
                .to_array(),
        ];
        out.push((corners[0], corners[1], corners[2]));
        out.push((corners[0], corners[2], corners[3]));
        out.push((corners[4], corners[5], corners[6]));
        out.push((corners[4], corners[6], corners[7]));
        for i in 0..4 {
            let j = (i + 1) % 4;
            out.push((corners[i], corners[j], corners[j + 4]));
            out.push((corners[i], corners[j + 4], corners[i + 4]));
        }
    }
    for inst in &ir.prop_instances {
        if !is_static_bridge_prop(&inst.node_name, &inst.psi_path) {
            continue;
        }
        let Some(asset) = ir.prop_catalog.get(&inst.psi_path) else {
            continue;
        };
        let bmin = asset.mesh_bbox_min;
        let bmax = asset.mesh_bbox_max;
        if !bmin.is_finite()
            || !bmax.is_finite()
            || bmin.x > bmax.x
            || bmin.y > bmax.y
            || bmin.z > bmax.z
        {
            continue;
        }
        push_local_bbox_quad(&mut out, inst.world_transform, bmin, bmax, bmin.z);
        push_local_bbox_quad(&mut out, inst.world_transform, bmin, bmax, bmax.z);
    }
    out
}

/// Collect world OBBs for inclined/battered retaining-wall props (`WALL_*_INCLINED*`, e.g.
/// `WALL_05_INCLINED_MIDDLE_{1..4}_IT.PSI`) so authored `.PWS` shrubs clinging to the stone wall
/// face survive `PwsPropObstacleGrid::blocks_ground_veg` and retain their authored `z_m`.
pub(crate) fn collect_inclined_wall_obbs(ir: &StageSourceIr) -> Vec<PropObstacleObb> {
    let mut out = Vec::new();
    for inst in &ir.prop_instances {
        if !is_inclined_retaining_wall_prop(&inst.node_name, &inst.psi_path) {
            continue;
        }
        let Some(asset) = ir.prop_catalog.get(&inst.psi_path) else {
            continue;
        };
        let bmin = asset.mesh_bbox_min;
        let bmax = asset.mesh_bbox_max;
        if !bmin.is_finite() || !bmax.is_finite() || bmin.x > bmax.x || bmin.y > bmax.y {
            continue;
        }
        let lc = (bmin + bmax) * 0.5;
        let lh = (bmax - bmin) * 0.5;
        let xf = inst.world_transform;
        let wc = xf.transform_point3(lc);
        let ax = xf.transform_vector3(Vec3::X);
        let ay = xf.transform_vector3(Vec3::Y);
        let az = xf.transform_vector3(Vec3::Z);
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
        let hz = f64::from(ax.z.abs() * lh.x + ay.z.abs() * lh.y + az.z.abs() * lh.z);
        out.push(PropObstacleObb {
            center_xy_m: [f64::from(wc.x), f64::from(wc.y)],
            axis_x_xy: [f64::from(ux.x), f64::from(ux.y)],
            axis_y_xy: [f64::from(uy.x), f64::from(uy.y)],
            half_extents_m: [hx, hy],
            min_z_m: f64::from(wc.z) - hz,
            max_z_m: f64::from(wc.z) + hz,
            is_building: false,
        });
    }
    out
}

/// Collect world bottom-face footprint triangles of static `.PSI` ground curb, sidewalk, and
/// gutter blocks (`CURB_CEMENT*`, `CONCRETE_BORDER*`, `JP_SIDEWALK_01*`, `GUTTER*`, `DRAIN*`,
/// `CANIVEAU*`) so `RoadShoulderConformer` never lifts terrain above them.
pub(crate) fn collect_static_curb_footprint_tris(ir: &StageSourceIr) -> Vec<WorldTri> {
    let mut out = Vec::new();
    for inst in &ir.prop_instances {
        let Some(asset) = ir.prop_catalog.get(&inst.psi_path) else {
            continue;
        };
        let bmin = asset.mesh_bbox_min;
        let bmax = asset.mesh_bbox_max;
        if !bmin.is_finite() || !bmax.is_finite() || bmin.z > 0.35 {
            continue;
        }
        if !is_static_curb_block_prop(&inst.node_name, &inst.psi_path)
            && !is_static_sidewalk_or_gutter_prop(&inst.node_name, &inst.psi_path, bmin, bmax)
        {
            continue;
        }
        push_local_bbox_quad(&mut out, inst.world_transform, bmin, bmax, bmin.z);
    }
    out
}

fn collect_tunnel_footprint_tris(prm_assets: &[ExtractedPrmAsset]) -> Vec<WorldTri> {
    let mut tunnel_tris = Vec::new();
    for asset in prm_assets {
        if asset.virtual_path.to_ascii_uppercase().contains("TUNNEL") {
            collect_prm_triangles(asset, false, &mut tunnel_tris);
        }
    }
    tunnel_tris
}

pub(crate) fn collect_river_footprint_tris(prm_assets: &[ExtractedPrmAsset]) -> Vec<WorldTri> {
    let mut river_tris = Vec::new();
    for asset in prm_assets {
        if asset.kind != PrmSourceKind::SplineSkinned {
            continue;
        }
        let has_water_mat = asset
            .materials
            .iter()
            .any(|m| m.class == WrcgMaterialClass::Water);
        if has_water_mat {
            collect_prm_triangles(asset, true, &mut river_tris);
        }
    }
    river_tris
}

const CLIFF_ROADSIDE_RADIUS_M: f64 = 8.0;
const CLIFF_MIN_SPAN_M: f32 = 1.0;
const CLIFF_LARGE_ROCK_MIN_SPAN_M: f32 = 2.0;

/// Collect world XY AABBs of roadside `CLIFF*`, `ROCK_ASSEMBLY*`, and large boulder/rock props
/// within `8 m` of the route centerline so `RoadShoulderConformer` never lifts terrain through them.
pub(crate) fn collect_roadside_cliff_aabbs(
    ir: &StageSourceIr,
    route: &[RoutePoint],
) -> Vec<([f32; 2], [f32; 2])> {
    if route.is_empty() || ir.prop_instances.is_empty() {
        return Vec::new();
    }
    let cell_m = CLIFF_ROADSIDE_RADIUS_M;
    let r2 = cell_m * cell_m;
    let mut route_grid: HashMap<(i32, i32), Vec<[f64; 2]>> = HashMap::new();
    for rp in route {
        if !rp.pos.x.is_finite() || !rp.pos.y.is_finite() {
            continue;
        }
        let cx = (rp.pos.x / cell_m).floor() as i32;
        let cy = (rp.pos.y / cell_m).floor() as i32;
        route_grid
            .entry((cx, cy))
            .or_default()
            .push([rp.pos.x, rp.pos.y]);
    }
    let mut out = Vec::new();
    for inst in &ir.prop_instances {
        let hay = format!("{} {}", inst.psi_path, inst.node_name).to_ascii_uppercase();
        let is_cliff =
            has_any_token(&hay, &["CLIFF", "BOULDER", "ROCHER"]) || hay.contains("ROCK_ASSEMBLY");
        let is_rock = !is_cliff && has_any_token(&hay, &["ROCK", "ROCKS"]);
        if !is_cliff && !is_rock {
            continue;
        }
        let Some(asset) = ir.prop_catalog.get(&inst.psi_path) else {
            continue;
        };
        let bmin = asset.mesh_bbox_min;
        let bmax = asset.mesh_bbox_max;
        if !bmin.is_finite() || !bmax.is_finite() || bmin.x > bmax.x || bmin.y > bmax.y {
            continue;
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for sx in [bmin.x, bmax.x] {
            for sy in [bmin.y, bmax.y] {
                for sz in [bmin.z, bmax.z] {
                    let wp = inst.world_transform.transform_point3(Vec3::new(sx, sy, sz));
                    min_x = min_x.min(wp.x);
                    min_y = min_y.min(wp.y);
                    max_x = max_x.max(wp.x);
                    max_y = max_y.max(wp.y);
                }
            }
        }
        if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
            continue;
        }
        let span = (max_x - min_x).max(max_y - min_y);
        let min_span = if is_cliff {
            CLIFF_MIN_SPAN_M
        } else {
            CLIFF_LARGE_ROCK_MIN_SPAN_M
        };
        if span < min_span {
            continue;
        }
        let cx0 = ((f64::from(min_x) - cell_m) / cell_m).floor() as i32;
        let cx1 = ((f64::from(max_x) + cell_m) / cell_m).floor() as i32;
        let cy0 = ((f64::from(min_y) - cell_m) / cell_m).floor() as i32;
        let cy1 = ((f64::from(max_y) + cell_m) / cell_m).floor() as i32;
        if (cx1 - cx0) > 32 || (cy1 - cy0) > 32 {
            continue;
        }
        let mut near_route = false;
        'search: for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let Some(pts) = route_grid.get(&(cx, cy)) else {
                    continue;
                };
                for &[px, py] in pts {
                    let dx = (f64::from(min_x) - px).max(0.0).max(px - f64::from(max_x));
                    let dy = (f64::from(min_y) - py).max(0.0).max(py - f64::from(max_y));
                    if dx * dx + dy * dy <= r2 {
                        near_route = true;
                        break 'search;
                    }
                }
            }
        }
        if near_route {
            out.push(([min_x, min_y], [max_x, max_y]));
        }
    }
    out
}

fn build_stage_shoulder_conformer(
    input: &ExtractedTerrainCookInput<'_>,
    road_scene: &RoadBakeScene,
    road_tris: &[WorldTri],
    wall_tris: &[WorldTri],
    curb_tris: &[WorldTri],
) -> Option<RoadShoulderConformer> {
    if road_tris.is_empty() {
        return None;
    }
    let river_tris = collect_river_footprint_tris(input.prm_assets);
    let buried_tunnel_tris = road_scene.buried_tunnel_world_tris();
    let mut tunnel_zone_tris = collect_tunnel_footprint_tris(input.prm_assets);
    tunnel_zone_tris.extend_from_slice(input.static_tunnel_portal_tris);
    let mut sc = RoadShoulderConformer::build(road_tris);
    if !wall_tris.is_empty() {
        sc = sc.with_wall_footprint_tris(wall_tris);
    }
    if !curb_tris.is_empty() {
        sc = sc.with_curb_footprints(curb_tris);
    }
    if !river_tris.is_empty() {
        sc = sc.with_river_footprints(&river_tris);
    }
    if !tunnel_zone_tris.is_empty() {
        sc = sc.with_tunnel_zone_tris(&tunnel_zone_tris);
    }
    if !buried_tunnel_tris.is_empty() {
        sc = sc.with_buried_tunnel_road_tris(buried_tunnel_tris);
    }
    if !input.cliff_footprints.is_empty() {
        sc = sc.with_cliff_footprints(input.cliff_footprints);
    }
    Some(sc)
}

fn filter_curb_tris_against_gravel(
    curb_tris: &mut Vec<WorldTri>,
    road_scene: &RoadBakeScene,
    raw_slots: &[crate::road_bake::RoadSimpleMaterialSlot<'_>],
) {
    let gravel_sec1_tris = collect_section1_world_tris_by_surface(road_scene, raw_slots, |class| {
        class == RoadSurfaceClass::GravelOrDirt
    });
    if let Some(clip_grid) = GravelSec1ClipGrid::build(&gravel_sec1_tris) {
        curb_tris.retain(|&(a, b, c)| !clip_grid.tri_hits_gravel(a, b, c));
    }
}

fn build_prepared_road_scene(
    input: &ExtractedTerrainCookInput<'_>,
    raw_surface_sampler: &TerrainSurfaceSampler,
    bridge_aabbs: &[([f32; 3], [f32; 3])],
) -> RoadBakeScene {
    let mut road_scene = if input.prm_assets.is_empty() {
        RoadBakeScene::default()
    } else {
        let conformer = build_prm_junction_conformer(input.prm_assets, input.route);
        RoadBakeScene::build(&RoadBakeSceneInput {
            prm_assets: input.prm_assets,
            route: input.route,
            terrain: input.terrain,
            raw_terrain_sampler: raw_surface_sampler,
            wrcg_fs: input.wrcg_fs,
            conformer: &conformer,
            road_albedo: input.road_albedo,
            tyre_marks: input.tyre_marks,
        })
    };
    if road_scene.has_masked_section1_outer_edges() {
        road_scene.clamp_masked_bridge_section1_u(bridge_aabbs, raw_surface_sampler);
    }
    if road_scene.surface_class() == RoadSurfaceClass::GravelOrDirt
        && crate::road_bake::GRAVEL_ROAD_CHROMA_HARMONIZE_STRENGTH > 0.0
    {
        road_scene = road_scene
            .with_terrain_mean_linear_rgb(compute_stage_pws_terrain_mean_linear_rgb(input.terrain));
    }
    road_scene
}

fn prepare_conformed_terrain_mesh(input: &ExtractedTerrainCookInput<'_>) -> PreparedTerrainMesh {
    let raw_surface_sampler = TerrainSurfaceSampler::build(
        &input.terrain.positions,
        &input.terrain.triangles,
        &input.terrain.tri_layers,
    );
    let (static_wall_tris, bridge_aabbs) =
        split_static_wall_and_bridge_tris(input.static_wall_tris);
    let mut road_scene = build_prepared_road_scene(input, &raw_surface_sampler, &bridge_aabbs);
    let wall_tris = collect_wall_footprint_tris(input.prm_assets);
    let mut curb_tris = collect_curb_footprint_tris(input.prm_assets);
    curb_tris.extend_from_slice(input.static_curb_tris);
    let has_section0_shoulder = road_scene.has_section0_shoulder();
    // Visual Section 0 stays 0.0 cm flush outside road borders. On tarmac stages with dropped
    // outer shoulders, include `section0_shoulder_tris` (`road_tris`) with a gentle `-1.5 cm`
    // recess beneath shoulders (`fr_09`/`es_06` zero poke-through). On mixed tarmac+gravel
    // stages, recess Section 0 only beneath non-masked `Tarmac` Section 1 triangles so gravel
    // junctions stay flush for Pass A/B. On masked `GravelOrDirt`/`Snow` stages, skip the `2.0 m`
    // base-grid recess pass completely so `0.5 m` adaptive tiles never inherit overhang craters.
    let (section1_tris, is_masked_outer_drape) = {
        let raw_slots = road_scene.road_simple_material_slots();
        // Clip gravel-overlapping curbs BEFORE both `wall_curb_grid` and `RoadShoulderConformer`
        // so deleted curbs neither dig a gutter trench into `s0` nor force false tarmac aprons.
        filter_curb_tris_against_gravel(&mut curb_tris, &road_scene, &raw_slots);
        let is_masked_outer_drape =
            road_scene.has_masked_section1_outer_edges() && !has_section0_shoulder;
        let sec1 = if is_masked_outer_drape {
            Vec::new()
        } else if road_scene.has_masked_section1_outer_edges() && has_section0_shoulder {
            collect_section1_world_tris_by_surface(&road_scene, &raw_slots, |class| {
                class == RoadSurfaceClass::Tarmac
            })
        } else {
            road_scene.section1_world_tris()
        };
        (sec1, is_masked_outer_drape)
    };
    // Keep walls + curbs in `wall_curb_grid` strictly for `pipeline_pkg` tarmac shoulder VC
    // clamping (`fr_09` concrete-sidewalk-bounded shoulder -> dark asphalt) and apron promotion;
    // `RoadBakeScene::build` no longer receives this grid so painted-green outer road border
    // columns stay dropped cleanly on concrete sidewalks (`fr_10`).
    let mut wall_curb_tris = wall_tris.clone();
    wall_curb_tris.extend_from_slice(static_wall_tris);
    wall_curb_tris.extend_from_slice(&curb_tris);
    let wall_curb_grid =
        (!wall_curb_tris.is_empty()).then(|| WallCurbProximityGrid::build(&wall_curb_tris));
    // Only ground-level road triangles conform the terrain (elevated bridges leave valleys intact).
    // Include retaining walls, concrete curbs, river channels, tunnel bores/portals, and roadside
    // cliffs so terrain never pokes through walls/cliffs, buries curbs/rivers, or hangs across tunnels.
    let road_tris = road_scene.ground_world_tris();
    let shoulder_conformer =
        build_stage_shoulder_conformer(input, &road_scene, &road_tris, &wall_tris, &curb_tris);
    let mut conformed_positions = input.terrain.positions.clone();
    let terrain_verts_conformed = if let Some(ref sc) = shoulder_conformer {
        input
            .pool
            .install(|| conform_terrain_with_conformer(&mut conformed_positions, sc))
    } else {
        0
    };
    let (sec1_conformer, visual_positions) = input.pool.install(|| {
        seat_visual_section0_for_road_edges(
            &conformed_positions,
            &input.terrain.triangles,
            &input.terrain.tri_layers,
            &section1_tris,
            &road_tris,
            has_section0_shoulder,
            is_masked_outer_drape,
        )
    });
    // Snap tarmac outer shoulder edges (`c0`/`c8`) flush onto the exact visual recessed Section 0
    // base grid BEFORE tile clipping so adjacent tiles match seamlessly.
    if road_scene.has_section0_shoulder() {
        let visual_sampler = TerrainSurfaceSampler::build(
            &visual_positions,
            &input.terrain.triangles,
            &input.terrain.tri_layers,
        );
        road_scene.conform_section0_shoulder_to_terrain(&visual_sampler);
    }
    let baked_tiles = bake_visual_terrain_tiles(
        input,
        &visual_positions,
        shoulder_conformer.as_ref(),
        sec1_conformer.as_ref(),
        &road_tris,
        &wall_tris,
    );
    PreparedTerrainMesh {
        road_scene,
        road_tris,
        wall_curb_grid,
        shoulder_conformer,
        raw_surface_sampler,
        conformed_positions,
        terrain_verts_conformed,
        baked_tiles,
    }
}

fn seat_visual_section0_for_road_edges<'a>(
    conformed_positions: &'a [[f32; 3]],
    triangles: &[[u32; 3]],
    tri_layers: &[u8],
    section1_tris: &[WorldTri],
    road_tris: &[WorldTri],
    has_section0_shoulder: bool,
    is_masked_outer_drape: bool,
) -> (
    Option<RoadShoulderConformer>,
    std::borrow::Cow<'a, [[f32; 3]]>,
) {
    if has_section0_shoulder && !road_tris.is_empty() {
        let sc1_only =
            (!section1_tris.is_empty()).then(|| RoadShoulderConformer::build(section1_tris));
        let sc_full = RoadShoulderConformer::build(road_tris);
        let mut vis = match sc1_only {
            Some(ref sc1) => sc1.build_visual_section0_terrain_positions(
                conformed_positions,
                triangles,
                tri_layers,
            ),
            None => conformed_positions.to_vec(),
        };
        recess_tarmac_outer_shoulder_vertices(
            &mut vis,
            conformed_positions,
            sc1_only.as_ref(),
            &sc_full,
        );
        return (Some(sc_full), std::borrow::Cow::Owned(vis));
    }
    if is_masked_outer_drape {
        return (None, std::borrow::Cow::Borrowed(conformed_positions));
    }
    let Some(sc1) =
        (!section1_tris.is_empty()).then(|| RoadShoulderConformer::build(section1_tris))
    else {
        return (None, std::borrow::Cow::Borrowed(conformed_positions));
    };
    let vis =
        sc1.build_visual_section0_terrain_positions(conformed_positions, triangles, tri_layers);
    (Some(sc1), std::borrow::Cow::Owned(vis))
}

const TARMAC_SHOULDER_RECESS_M: f32 = 0.007;
const VISUAL_ROAD_EDGE_BASE_RECESS_M: f32 = 0.018;

fn recess_tarmac_outer_shoulder_vertices(
    visual_positions: &mut [[f32; 3]],
    conformed_positions: &[[f32; 3]],
    sc1_only: Option<&RoadShoulderConformer>,
    sc_full: &RoadShoulderConformer,
) {
    visual_positions
        .par_iter_mut()
        .zip(conformed_positions.par_iter())
        .for_each(|(p, conf_p)| {
            let under_sec1 = sc1_only.is_some_and(|sc1| {
                sc1.eval_recessed_height(p[0], p[1], conf_p[2]) < conf_p[2] - 1e-5
            });
            if under_sec1 {
                return;
            }
            let full_z = sc_full.eval_recessed_height(p[0], p[1], conf_p[2]);
            if full_z < conf_p[2] - 1e-5 {
                let target_z = (full_z + VISUAL_ROAD_EDGE_BASE_RECESS_M - TARMAC_SHOULDER_RECESS_M)
                    .min(p[2] - TARMAC_SHOULDER_RECESS_M);
                if target_z < p[2] {
                    p[2] = target_z;
                }
            }
        });
}

fn bake_visual_terrain_tiles(
    input: &ExtractedTerrainCookInput<'_>,
    visual_positions: &[[f32; 3]],
    conformer: Option<&RoadShoulderConformer>,
    section1_conformer: Option<&RoadShoulderConformer>,
    road_tris: &[WorldTri],
    wall_tris: &[WorldTri],
) -> Vec<TerrainTile> {
    input.pool.install(|| {
        if input.terrain.has_fine_heights_05m() {
            bake_terrain_tiles_adaptive_05m(&AdaptiveTerrainBakeInput {
                terrain: input.terrain,
                visual_positions_2m_m: visual_positions,
                triangles_2m: &input.terrain.triangles,
                tri_layers_2m: &input.terrain.tri_layers,
                conformer,
                section1_conformer,
                road_tris_m: road_tris,
                wall_tris_m: wall_tris,
                cliff_footprints: input.cliff_footprints,
                shift_m: input.shift_m,
            })
        } else {
            bake_terrain_tiles_with_conformer(
                visual_positions,
                &input.terrain.triangles,
                &input.terrain.tri_layers,
                input.shift_m,
                conformer,
            )
        }
    })
}

fn empty_extracted_terrain_output(
    conformed_positions: Vec<[f32; 3]>,
    shoulder_conformer: Option<RoadShoulderConformer>,
    raw_surface_sampler: TerrainSurfaceSampler,
    terrain_verts_conformed: usize,
) -> ExtractedTerrainCookOutput {
    ExtractedTerrainCookOutput {
        conformed_positions,
        shoulder_conformer,
        raw_surface_sampler: Some(raw_surface_sampler),
        surface_sampler: None,
        surface_textures: StageTerrainSurfaceTextures::default(),
        baked_tiles: Vec::new(),
        section1_road_tris: Vec::new(),
        gravel_section1_road_tris: Vec::new(),
        tarmac_section1_road_tris: Vec::new(),
        terrain_actors: Vec::new(),
        albedo_tiles_baked: 0,
        tile_materials_cloned: 0,
        terrain_verts_conformed,
        road_tiles: 0,
    }
}

fn emit_terrain_tiles_and_horizon_skirt(
    baked_tiles: &[TerrainTile],
    tile_ctx: &TerrainTileBakeCtx<'_>,
) -> Result<Vec<PlacedActorEntry>> {
    let input = tile_ctx.input;
    let mut terrain_actors = input.pool.install(|| -> Result<Vec<PlacedActorEntry>> {
        baked_tiles
            .par_iter()
            .map(|tile| cook_single_extracted_terrain_tile(tile, tile_ctx))
            .collect()
    })?;
    if let Some(skirt_actor) =
        emit_distant_horizon_skirt_actor(input, tile_ctx.meshes_dir, tile_ctx.fallback_ref)?
    {
        terrain_actors.push(skirt_actor);
    }
    Ok(terrain_actors)
}

/// Mirrors `road_bake::MASKED_SEC1_FLUSH_PLATEAU_U`: outer translucent alpha fringe
/// (`0..0.092`) stays flush at `3 mm` clearance (Pass B floor `6 mm`, zero overhang craters),
/// while opaque interior (`>= 0.092`) ramps smoothly to `30 mm` clearance at `edge_u >= 0.165`.
const MASKED_SEC0_FLUSH_PLATEAU_U: f32 = 0.092;
const MASKED_SEC0_EDGE_MARGIN_M: f32 = 0.003;
const MASKED_SEC0_FRINGE_PASS_B_FLOOR_M: f32 = 0.006;
const MASKED_SEC0_INNER_MARGIN_M: f32 = 0.030;
const MASKED_SEC0_INNER_MARGIN_U: f32 = 0.165;
const MASKED_SEC0_TRI_TRIGGER_CLEAR_M: f32 = 0.004;
const MASKED_SEC0_TRI_TARGET_CLEAR_M: f32 = 0.006;
const MASKED_SEC0_TRI_MIN_EDGE_U: f32 = 0.0;
const MASKED_SEC0_TRI_MIN_IN_WEIGHT: f32 = 0.15;
const MASKED_SEC0_TRI_ITERS: usize = 6;
const MASKED_SEC0_OVERLAP_Z_CAP_M: f32 = 0.25;
const MASKED_SEC0_TRI_INITIAL_MAX_IN_DROP_M: f32 = 0.06;
const MASKED_SEC0_POST_REDRAPE_MAX_IN_DROP_M: f32 = 0.08;
const MASKED_SEC0_GRID_CELL_M: f32 = 4.0;
const MASKED_SEC0_BERM_EDGE_U_MAX: f32 = 0.05;
const MASKED_SEC0_BERM_HALF_GAP_MAX_M: f32 = 2.5;
const MASKED_SEC0_BERM_FULL_GAP_MAX_M: f32 = 3.5;
const MASKED_SEC0_BERM_OPPOSING_DOT_MAX: f32 = -0.70;
const MASKED_SEC0_HAIRPIN_GAP_MIN_TILE_TRIS: usize = 6;
const MASKED_SEC0_BERM_Z_WINDOW_M: f32 = 0.6;
const MASKED_SEC0_BERM_MIN_RISE_M: f32 = 0.01;
const MASKED_SEC0_BERM_MAX_DEPRESS_M: f32 = 0.18;
const MASKED_SEC0_BERM_CELL_M: f32 = 2.0;

fn masked_sec0_vertex_margin_m(edge_u: f32) -> f32 {
    if edge_u < MASKED_SEC0_FLUSH_PLATEAU_U {
        return MASKED_SEC0_EDGE_MARGIN_M;
    }
    let span = MASKED_SEC0_INNER_MARGIN_U - MASKED_SEC0_FLUSH_PLATEAU_U;
    let t = ((edge_u - MASKED_SEC0_FLUSH_PLATEAU_U) / span).clamp(0.0, 1.0);
    let s = t * t * (3.0 - 2.0 * t);
    MASKED_SEC0_EDGE_MARGIN_M + (MASKED_SEC0_INNER_MARGIN_M - MASKED_SEC0_EDGE_MARGIN_M) * s
}

struct MaskedSec1BaryTri {
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    edge_u: [f32; 3],
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    denom: f32,
}

impl MaskedSec1BaryTri {
    fn from_tri(tri: &Section1RoadTri) -> Option<Self> {
        let [a, b, c] = tri.pos;
        let denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        (denom.abs() > 1e-6).then_some(Self {
            a,
            b,
            c,
            edge_u: tri.edge_u,
            min_x: a[0].min(b[0]).min(c[0]),
            max_x: a[0].max(b[0]).max(c[0]),
            min_y: a[1].min(b[1]).min(c[1]),
            max_y: a[1].max(b[1]).max(c[1]),
            denom,
        })
    }

    fn plane_z(&self, x: f32, y: f32) -> f32 {
        let u = ((self.b[1] - self.c[1]) * (x - self.c[0])
            + (self.c[0] - self.b[0]) * (y - self.c[1]))
            / self.denom;
        let v = ((self.c[1] - self.a[1]) * (x - self.c[0])
            + (self.a[0] - self.c[0]) * (y - self.c[1]))
            / self.denom;
        let w = 1.0 - u - v;
        u * self.a[2] + v * self.b[2] + w * self.c[2]
    }

    fn barycentric_z_and_eu(&self, x: f32, y: f32) -> Option<(f32, f32)> {
        let u = ((self.b[1] - self.c[1]) * (x - self.c[0])
            + (self.c[0] - self.b[0]) * (y - self.c[1]))
            / self.denom;
        let v = ((self.c[1] - self.a[1]) * (x - self.c[0])
            + (self.a[0] - self.c[0]) * (y - self.c[1]))
            / self.denom;
        let w = 1.0 - u - v;
        if u >= -1e-4 && v >= -1e-4 && w >= -1e-4 {
            let z = u * self.a[2] + v * self.b[2] + w * self.c[2];
            let eu = u * self.edge_u[0] + v * self.edge_u[1] + w * self.edge_u[2];
            Some((z, eu))
        } else {
            None
        }
    }
}

fn s0_tri_barycentric(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    x: f32,
    y: f32,
) -> Option<[f32; 3]> {
    let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
    if denom.abs() <= 1e-6 {
        return None;
    }
    let w0 = ((p1[1] - p2[1]) * (x - p2[0]) + (p2[0] - p1[0]) * (y - p2[1])) / denom;
    let w1 = ((p2[1] - p0[1]) * (x - p2[0]) + (p0[0] - p2[0]) * (y - p2[1])) / denom;
    let w2 = 1.0 - w0 - w1;
    (w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4).then_some([w0, w1, w2])
}

fn seg_intersect_2d(
    p0: [f32; 2],
    p1: [f32; 2],
    q0: [f32; 2],
    q1: [f32; 2],
) -> Option<(f32, f32, f32)> {
    let rx = p1[0] - p0[0];
    let ry = p1[1] - p0[1];
    let sx = q1[0] - q0[0];
    let sy = q1[1] - q0[1];
    let denom = rx * sy - ry * sx;
    if denom.abs() <= 1e-7 {
        return None;
    }
    let qpx = q0[0] - p0[0];
    let qpy = q0[1] - p0[1];
    let t = (qpx * sy - qpy * sx) / denom;
    let u = (qpx * ry - qpy * rx) / denom;
    ((-1e-4..=1.0001).contains(&t) && (-1e-4..=1.0001).contains(&u)).then_some((
        p0[0] + t * rx,
        p0[1] + t * ry,
        u.clamp(0.0, 1.0),
    ))
}

struct MaskedSec0TileState {
    orig_wz: Vec<f32>,
    in_mask: Vec<bool>,
    min_allowed_z: Vec<f32>,
    in_opposing_hairpin_gap: Vec<bool>,
    in_tight_crotch: Vec<bool>,
    modified: Vec<bool>,
}

struct MaskedSec0HairpinGapMask {
    sec1_mask: Vec<bool>,
    in_opposing_hairpin_gap: Vec<bool>,
    in_tight_crotch: Vec<bool>,
}

fn opposing_hairpin_gap_tri_is_promotable(tri: [u32; 3], mask: &MaskedSec0HairpinGapMask) -> bool {
    let [a, b, c] = tri.map(|i| i as usize);
    let in_or_gap = |vi: usize| {
        mask.sec1_mask.get(vi).copied().unwrap_or(false)
            || mask
                .in_opposing_hairpin_gap
                .get(vi)
                .copied()
                .unwrap_or(false)
    };
    let is_gap = |vi: usize| {
        usize::from(
            mask.in_opposing_hairpin_gap
                .get(vi)
                .copied()
                .unwrap_or(false),
        )
    };
    in_or_gap(a) && in_or_gap(b) && in_or_gap(c) && (is_gap(a) + is_gap(b) + is_gap(c)) >= 2
}

fn has_promotable_opposing_hairpin_gap_tri(
    tile: &TerrainTile,
    mask: &MaskedSec0HairpinGapMask,
) -> bool {
    mask.in_opposing_hairpin_gap.iter().any(|&g| g)
        && tile
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|&&tri| opposing_hairpin_gap_tri_is_promotable(tri, mask))
            .take(MASKED_SEC0_HAIRPIN_GAP_MIN_TILE_TRIS)
            .count()
            >= MASKED_SEC0_HAIRPIN_GAP_MIN_TILE_TRIS
}

struct MaskedSec1Grid {
    tris: Vec<MaskedSec1BaryTri>,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

struct MaskedSec1OuterEdgeGrid {
    edges: Vec<([f32; 3], [f32; 3])>,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

fn build_masked_sec1_grid(masked_tris: &[Section1RoadTri]) -> MaskedSec1Grid {
    let mut tris = Vec::with_capacity(masked_tris.len());
    let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
    for raw in masked_tris {
        let Some(entry) = MaskedSec1BaryTri::from_tri(raw) else {
            continue;
        };
        let idx = tris.len() as u32;
        let cx0 = (entry.min_x / MASKED_SEC0_GRID_CELL_M).floor() as i32;
        let cx1 = (entry.max_x / MASKED_SEC0_GRID_CELL_M).floor() as i32;
        let cy0 = (entry.min_y / MASKED_SEC0_GRID_CELL_M).floor() as i32;
        let cy1 = (entry.max_y / MASKED_SEC0_GRID_CELL_M).floor() as i32;
        tris.push(entry);
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                cells.entry((cx, cy)).or_default().push(idx);
            }
        }
    }
    MaskedSec1Grid { tris, cells }
}

fn run_masked_sec0_vertex_pass(
    tile: &mut TerrainTile,
    state: &mut MaskedSec0TileState,
    tris: &[MaskedSec1BaryTri],
    grid: &HashMap<(i32, i32), Vec<u32>>,
    shift_m: [f32; 3],
    apply_clamp: bool,
) {
    for (vi, pos) in tile.positions_cm.iter_mut().enumerate() {
        let wx = pos[0] * 0.01 + shift_m[0];
        let wy = -pos[1] * 0.01 + shift_m[1];
        let wz = pos[2] * 0.01 + shift_m[2];
        let cx = (wx / MASKED_SEC0_GRID_CELL_M).floor() as i32;
        let cy = (wy / MASKED_SEC0_GRID_CELL_M).floor() as i32;
        let Some(cands) = grid.get(&(cx, cy)) else {
            continue;
        };
        let mut best_clamped: Option<f32> = None;
        let mut fringe_floor = f32::INFINITY;
        for &ti in cands {
            let Some((z_tri, eu)) = tris[ti as usize].barycentric_z_and_eu(wx, wy) else {
                continue;
            };
            if wz - z_tri > MASKED_SEC0_OVERLAP_Z_CAP_M {
                continue;
            }
            if eu < MASKED_SEC0_FLUSH_PLATEAU_U {
                fringe_floor = fringe_floor.min(z_tri - MASKED_SEC0_FRINGE_PASS_B_FLOOR_M);
            }
            state.in_mask[vi] = true;
            if !apply_clamp {
                continue;
            }
            let cand_clamped = (z_tri - masked_sec0_vertex_margin_m(eu))
                .max(state.orig_wz[vi] - MASKED_SEC0_OVERLAP_Z_CAP_M);
            best_clamped = Some(best_clamped.map_or(cand_clamped, |cur| cur.min(cand_clamped)));
        }
        if fringe_floor.is_finite() {
            state.min_allowed_z[vi] = fringe_floor;
        }
        if let Some(clamped) = best_clamped
            && clamped < wz - 1e-6
        {
            pos[2] = (clamped - shift_m[2]) * 100.0;
            state.modified[vi] = true;
        }
    }
}

#[derive(Clone, Copy)]
struct MaskedSec0TriClearanceCfg {
    iters: usize,
    min_edge_u: f32,
    trigger_clear_m: f32,
    target_clear_m: f32,
    include_s0_verts: bool,
    blame_only_above_plane: bool,
    allow_out_drop: bool,
    max_in_drop_m: f32,
}

fn evaluate_tri_pair_drop(
    s0_pos: [[f32; 3]; 3],
    s0_in: [bool; 3],
    s1: &MaskedSec1BaryTri,
    req_drop: &mut [f32],
    s0_idx: [usize; 3],
    cfg: MaskedSec0TriClearanceCfg,
) {
    let s1_pts = [s1.a, s1.b, s1.c];
    let mut samples: Vec<(f32, f32, f32, f32)> = Vec::with_capacity(19);
    for k in 0..3 {
        samples.push((s1_pts[k][0], s1_pts[k][1], s1_pts[k][2], s1.edge_u[k]));
        let kn = (k + 1) % 3;
        samples.push((
            f32::midpoint(s1_pts[k][0], s1_pts[kn][0]),
            f32::midpoint(s1_pts[k][1], s1_pts[kn][1]),
            f32::midpoint(s1_pts[k][2], s1_pts[kn][2]),
            f32::midpoint(s1.edge_u[k], s1.edge_u[kn]),
        ));
    }
    samples.push((
        (s1.a[0] + s1.b[0] + s1.c[0]) / 3.0,
        (s1.a[1] + s1.b[1] + s1.c[1]) / 3.0,
        (s1.a[2] + s1.b[2] + s1.c[2]) / 3.0,
        (s1.edge_u[0] + s1.edge_u[1] + s1.edge_u[2]) / 3.0,
    ));
    if cfg.include_s0_verts {
        for &p in &s0_pos {
            if let Some((zs1, eus1)) = s1.barycentric_z_and_eu(p[0], p[1]) {
                samples.push((p[0], p[1], zs1, eus1));
            }
        }
    }
    for i in 0..3 {
        let in_n = (i + 1) % 3;
        let p0 = [s0_pos[i][0], s0_pos[i][1]];
        let p1 = [s0_pos[in_n][0], s0_pos[in_n][1]];
        for j in 0..3 {
            let jn = (j + 1) % 3;
            let q0 = [s1_pts[j][0], s1_pts[j][1]];
            let q1 = [s1_pts[jn][0], s1_pts[jn][1]];
            if let Some((ix, iy, uq)) = seg_intersect_2d(p0, p1, q0, q1) {
                let zs1 = s1_pts[j][2] + uq * (s1_pts[jn][2] - s1_pts[j][2]);
                let eus1 = s1.edge_u[j] + uq * (s1.edge_u[jn] - s1.edge_u[j]);
                samples.push((ix, iy, zs1, eus1));
            }
        }
    }
    for (px, py, z_s1, eu_s1) in samples {
        if eu_s1 < cfg.min_edge_u {
            continue;
        }
        let Some(w) = s0_tri_barycentric(s0_pos[0], s0_pos[1], s0_pos[2], px, py) else {
            continue;
        };
        let z_s0 = w[0] * s0_pos[0][2] + w[1] * s0_pos[1][2] + w[2] * s0_pos[2][2];
        if z_s0 - z_s1 > MASKED_SEC0_OVERLAP_Z_CAP_M || z_s0 <= z_s1 - cfg.trigger_clear_m {
            continue;
        }
        let delta = z_s0 - (z_s1 - cfg.target_clear_m);
        if cfg.blame_only_above_plane {
            let excess = [0usize, 1, 2].map(|k| {
                let p = s0_pos[k];
                p[2] - (s1.plane_z(p[0], p[1]) - cfg.trigger_clear_m)
            });
            let allowed = |k: usize| excess[k] > 0.0 && (cfg.allow_out_drop || s0_in[k]);
            let sum_w: f32 = (0..3).filter(|&k| allowed(k)).map(|k| w[k].max(0.0)).sum();
            if sum_w > 1e-6 {
                for k in 0..3 {
                    if allowed(k) {
                        let p = s0_pos[k];
                        let vert_need =
                            (p[2] - (s1.plane_z(p[0], p[1]) - cfg.target_clear_m)).max(0.0);
                        let norm_w = (w[k].max(0.0) / sum_w).min(1.0);
                        let d_k = (delta * norm_w).min(vert_need);
                        req_drop[s0_idx[k]] = req_drop[s0_idx[k]].max(d_k);
                    }
                }
            }
            continue;
        }
        let sum_w_in: f32 = (0..3).filter(|&k| s0_in[k]).map(|k| w[k].max(0.0)).sum();
        if sum_w_in >= MASKED_SEC0_TRI_MIN_IN_WEIGHT {
            for k in 0..3 {
                if s0_in[k] {
                    let norm_w = (w[k].max(0.0) / sum_w_in).min(1.0);
                    let d_k = delta * norm_w;
                    req_drop[s0_idx[k]] = req_drop[s0_idx[k]].max(d_k);
                }
            }
        } else if cfg.allow_out_drop {
            let sum_w: f32 = w.iter().map(|wk| wk.max(0.0)).sum();
            if sum_w > 1e-6 {
                for k in 0..3 {
                    let norm_w = (w[k].max(0.0) / sum_w).min(1.0);
                    let d_k = delta * norm_w;
                    req_drop[s0_idx[k]] = req_drop[s0_idx[k]].max(d_k);
                }
            }
        }
    }
}

fn run_masked_sec0_tri_clearance_pass(
    tile: &mut TerrainTile,
    state: &mut MaskedSec0TileState,
    tris: &[MaskedSec1BaryTri],
    grid: &HashMap<(i32, i32), Vec<u32>>,
    shift_m: [f32; 3],
    cfg: MaskedSec0TriClearanceCfg,
) {
    let vn = tile.positions_cm.len();
    let mut req_drop = vec![0.0f32; vn];
    let mut cands = Vec::new();
    for _ in 0..cfg.iters {
        req_drop.fill(0.0);
        for tri in tile.indices.as_chunks::<3>().0 {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= vn || i1 >= vn || i2 >= vn {
                continue;
            }
            let s0_pos = [i0, i1, i2].map(|vi| {
                let p = tile.positions_cm[vi];
                [
                    p[0] * 0.01 + shift_m[0],
                    -p[1] * 0.01 + shift_m[1],
                    p[2] * 0.01 + shift_m[2],
                ]
            });
            let min_x = s0_pos[0][0].min(s0_pos[1][0]).min(s0_pos[2][0]);
            let max_x = s0_pos[0][0].max(s0_pos[1][0]).max(s0_pos[2][0]);
            let min_y = s0_pos[0][1].min(s0_pos[1][1]).min(s0_pos[2][1]);
            let max_y = s0_pos[0][1].max(s0_pos[1][1]).max(s0_pos[2][1]);
            let cx0 = (min_x / MASKED_SEC0_GRID_CELL_M).floor() as i32;
            let cx1 = (max_x / MASKED_SEC0_GRID_CELL_M).floor() as i32;
            let cy0 = (min_y / MASKED_SEC0_GRID_CELL_M).floor() as i32;
            let cy1 = (max_y / MASKED_SEC0_GRID_CELL_M).floor() as i32;
            cands.clear();
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    if let Some(list) = grid.get(&(cx, cy)) {
                        cands.extend_from_slice(list);
                    }
                }
            }
            if cands.is_empty() {
                continue;
            }
            cands.sort_unstable();
            cands.dedup();
            let s0_in = [state.in_mask[i0], state.in_mask[i1], state.in_mask[i2]];
            for &ti in &cands {
                let s1 = &tris[ti as usize];
                if s1.max_x < min_x || s1.min_x > max_x || s1.max_y < min_y || s1.min_y > max_y {
                    continue;
                }
                evaluate_tri_pair_drop(s0_pos, s0_in, s1, &mut req_drop, [i0, i1, i2], cfg);
            }
        }
        let mut any_moved = false;
        for (vi, &drop) in req_drop.iter().enumerate() {
            if drop <= 1e-6 || (!cfg.allow_out_drop && !state.in_mask[vi]) {
                continue;
            }
            let wz = tile.positions_cm[vi][2] * 0.01 + shift_m[2];
            let max_drop = if state.in_mask[vi] {
                cfg.max_in_drop_m
            } else {
                0.0
            };
            let target_wz = (wz - drop)
                .max(state.orig_wz[vi] - max_drop)
                .max(state.min_allowed_z[vi]);
            if target_wz < wz - 1e-6 {
                tile.positions_cm[vi][2] = (target_wz - shift_m[2]) * 100.0;
                state.modified[vi] = true;
                any_moved = true;
            }
        }
        if !any_moved {
            break;
        }
    }
}

fn build_masked_sec1_outer_edge_grid(tris: &[MaskedSec1BaryTri]) -> MaskedSec1OuterEdgeGrid {
    let mut edges = Vec::new();
    let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
    for tri in tris {
        let pts = [tri.a, tri.b, tri.c];
        for k in 0..3 {
            let kn = (k + 1) % 3;
            if tri.edge_u[k] > MASKED_SEC0_BERM_EDGE_U_MAX
                || tri.edge_u[kn] > MASKED_SEC0_BERM_EDGE_U_MAX
            {
                continue;
            }
            let a = pts[k];
            let b = pts[kn];
            let idx = edges.len() as u32;
            edges.push((a, b));
            let cx0 = (a[0].min(b[0]) / MASKED_SEC0_BERM_CELL_M).floor() as i32;
            let cx1 = (a[0].max(b[0]) / MASKED_SEC0_BERM_CELL_M).floor() as i32;
            let cy0 = (a[1].min(b[1]) / MASKED_SEC0_BERM_CELL_M).floor() as i32;
            let cy1 = (a[1].max(b[1]) / MASKED_SEC0_BERM_CELL_M).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    cells.entry((cx, cy)).or_default().push(idx);
                }
            }
        }
    }
    MaskedSec1OuterEdgeGrid { edges, cells }
}

fn closest_point_on_seg_xy_interp_z(px: f32, py: f32, a: [f32; 3], b: [f32; 3]) -> ([f32; 3], f32) {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    let t = if len2 > 1e-8 {
        (((px - a[0]) * abx + (py - a[1]) * aby) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cp = [a[0] + abx * t, a[1] + aby * t, a[2] + (b[2] - a[2]) * t];
    (cp, (cp[0] - px).hypot(cp[1] - py))
}

const TIGHT_CROTCH_CONCAVE_MAX_D1_M: f32 = 0.45;
const TIGHT_CROTCH_CONCAVE_MAX_SUM_M: f32 = 2.50;
const TIGHT_CROTCH_CONCAVE_DOT_MAX: f32 = -0.10;
const TIGHT_CROTCH_CONCAVE_MIN_SEP_M: f32 = 0.35;

fn is_tight_crotch_vertex(
    wxy: [f32; 2],
    p1: [f32; 3],
    d1: f32,
    nearby: &[([f32; 3], f32)],
) -> bool {
    if d1 > TIGHT_CROTCH_CONCAVE_MAX_D1_M {
        return false;
    }
    let v1 = [p1[0] - wxy[0], p1[1] - wxy[1]];
    nearby.iter().any(|&(p2, d2)| {
        if d1 + d2 > TIGHT_CROTCH_CONCAVE_MAX_SUM_M {
            return false;
        }
        if (p1[0] - p2[0]).hypot(p1[1] - p2[1]) < TIGHT_CROTCH_CONCAVE_MIN_SEP_M {
            return false;
        }
        let v2 = [p2[0] - wxy[0], p2[1] - wxy[1]];
        let dot = (v1[0] * v2[0] + v1[1] * v2[1]) / (d1 * d2);
        dot < TIGHT_CROTCH_CONCAVE_DOT_MAX
    })
}

fn run_masked_sec0_berm_flatten_pass(
    tile: &mut TerrainTile,
    state: &mut MaskedSec0TileState,
    edges: &[([f32; 3], [f32; 3])],
    edge_grid: &HashMap<(i32, i32), Vec<u32>>,
    shift_m: [f32; 3],
) {
    if edges.is_empty() {
        return;
    }
    let mut nearby: Vec<([f32; 3], f32)> = Vec::new();
    for (vi, pos) in tile.positions_cm.iter_mut().enumerate() {
        if state.in_mask[vi] {
            continue;
        }
        let wx = pos[0] * 0.01 + shift_m[0];
        let wy = -pos[1] * 0.01 + shift_m[1];
        let wz = pos[2] * 0.01 + shift_m[2];
        let cx = (wx / MASKED_SEC0_BERM_CELL_M).floor() as i32;
        let cy = (wy / MASKED_SEC0_BERM_CELL_M).floor() as i32;
        nearby.clear();
        let cell_r = (MASKED_SEC0_BERM_HALF_GAP_MAX_M / MASKED_SEC0_BERM_CELL_M).ceil() as i32;
        for dy in -cell_r..=cell_r {
            for dx in -cell_r..=cell_r {
                let Some(list) = edge_grid.get(&(cx + dx, cy + dy)) else {
                    continue;
                };
                for &ei in list {
                    let (a, b) = edges[ei as usize];
                    let (cp, d) = closest_point_on_seg_xy_interp_z(wx, wy, a, b);
                    if d > 1e-4
                        && d <= MASKED_SEC0_BERM_HALF_GAP_MAX_M
                        && (cp[2] - wz).abs() <= MASKED_SEC0_BERM_Z_WINDOW_M
                    {
                        nearby.push((cp, d));
                    }
                }
            }
        }
        let Some(&(p1, d1)) = nearby
            .iter()
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        else {
            continue;
        };
        if !state.in_tight_crotch.is_empty() && is_tight_crotch_vertex([wx, wy], p1, d1, &nearby) {
            state.in_tight_crotch[vi] = true;
        }
        let v1 = [p1[0] - wx, p1[1] - wy];
        let mut best_opposing: Option<([f32; 3], f32)> = None;
        for &(p2, d2) in &nearby {
            if d1 + d2 > MASKED_SEC0_BERM_FULL_GAP_MAX_M {
                continue;
            }
            let v2 = [p2[0] - wx, p2[1] - wy];
            let dot = (v1[0] * v2[0] + v1[1] * v2[1]) / (d1 * d2);
            if dot < MASKED_SEC0_BERM_OPPOSING_DOT_MAX
                && best_opposing.is_none_or(|(_, bd)| d2 < bd)
            {
                best_opposing = Some((p2, d2));
            }
        }
        let Some((p2, d2)) = best_opposing else {
            continue;
        };
        if !state.in_opposing_hairpin_gap.is_empty() {
            state.in_opposing_hairpin_gap[vi] = true;
        }
        let z_bridge = (d2 * p1[2] + d1 * p2[2]) / (d1 + d2);
        if wz > z_bridge + MASKED_SEC0_BERM_MIN_RISE_M {
            let target_wz = z_bridge.max(state.orig_wz[vi] - MASKED_SEC0_BERM_MAX_DEPRESS_M);
            if target_wz < wz - 1e-6 {
                pos[2] = (target_wz - shift_m[2]) * 100.0;
                state.modified[vi] = true;
            }
        }
    }
}

fn is_tile_border_pos_cm(pos_cm: [f32; 3], tile_x: i32, tile_y: i32, shift_m: [f32; 3]) -> bool {
    const EPS_M: f32 = 0.02;
    let wx = pos_cm[0] * 0.01 + shift_m[0];
    let wy = -pos_cm[1] * 0.01 + shift_m[1];
    let x0 = tile_x as f32 * TILE_SIZE_M;
    let y0 = tile_y as f32 * TILE_SIZE_M;
    (wx - x0).abs() <= EPS_M
        || (wx - (x0 + TILE_SIZE_M)).abs() <= EPS_M
        || (wy - y0).abs() <= EPS_M
        || (wy - (y0 + TILE_SIZE_M)).abs() <= EPS_M
}

fn sync_shared_tile_border_min_z(
    baked_tiles: &mut [TerrainTile],
    states: &mut [MaskedSec0TileState],
    shift_m: [f32; 3],
) {
    if baked_tiles.len() < 2 {
        return;
    }
    let mut border_min: HashMap<(i64, i64), (f32, bool)> = HashMap::new();
    for (tile, state) in baked_tiles.iter().zip(states.iter()) {
        for (vi, &pos) in tile.positions_cm.iter().enumerate() {
            if !is_tile_border_pos_cm(pos, tile.tile_x, tile.tile_y, shift_m) {
                continue;
            }
            let wx = pos[0] * 0.01 + shift_m[0];
            let wy = -pos[1] * 0.01 + shift_m[1];
            let wz = pos[2] * 0.01 + shift_m[2];
            let key = ((wx * 100.0).round() as i64, (wy * 100.0).round() as i64);
            let mod_flag = state.modified[vi];
            border_min
                .entry(key)
                .and_modify(|(mz, any_mod)| {
                    *mz = mz.min(wz);
                    *any_mod |= mod_flag;
                })
                .or_insert((wz, mod_flag));
        }
    }
    for (tile, state) in baked_tiles.iter_mut().zip(states.iter_mut()) {
        let (tx, ty) = (tile.tile_x, tile.tile_y);
        for (vi, pos) in tile.positions_cm.iter_mut().enumerate() {
            if !is_tile_border_pos_cm(*pos, tx, ty, shift_m) {
                continue;
            }
            let wx = pos[0] * 0.01 + shift_m[0];
            let wy = -pos[1] * 0.01 + shift_m[1];
            let wz = pos[2] * 0.01 + shift_m[2];
            let key = ((wx * 100.0).round() as i64, (wy * 100.0).round() as i64);
            if let Some(&(min_z, true)) = border_min.get(&key)
                && wz > min_z + 1e-6
            {
                pos[2] = (min_z - shift_m[2]) * 100.0;
                state.modified[vi] = true;
            }
        }
    }
}

fn recompute_modified_tile_normals(tile: &mut TerrainTile, modified: &[bool]) {
    let vn = tile.positions_cm.len();
    let mut recalc = vec![false; vn];
    for tri in tile.indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 < vn && i1 < vn && i2 < vn && (modified[i0] || modified[i1] || modified[i2]) {
            recalc[i0] = true;
            recalc[i1] = true;
            recalc[i2] = true;
        }
    }
    let mut accum = vec![Vec3::ZERO; vn];
    for tri in tile.indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vn || i1 >= vn || i2 >= vn || !(recalc[i0] || recalc[i1] || recalc[i2]) {
            continue;
        }
        let a = Vec3::from_array(tile.positions_cm[i0]);
        let b = Vec3::from_array(tile.positions_cm[i1]);
        let c = Vec3::from_array(tile.positions_cm[i2]);
        // Match `terrain.rs` UE5 Y-flipped winding: (c - a) x (b - a) points upward (+Z).
        let fnrm = (c - a).cross(b - a);
        accum[i0] += fnrm;
        accum[i1] += fnrm;
        accum[i2] += fnrm;
    }
    for (vi, &dirty) in recalc.iter().enumerate() {
        if !dirty {
            continue;
        }
        let mut n = accum[vi].normalize_or(Vec3::Z);
        if n.z < 0.0 {
            n = -n;
        }
        tile.normals[vi] = n.to_array();
    }
}

/// Eliminate `Section 0` poke-throughs and narrow opposing-hairpin-leg berms beneath
/// `Section 1` triangles (including opaque `WorldPave`/planar tris with `edge_u = 0.5`) in three passes:
/// 1. Pass A: clamp interior vertices to `z_tri - margin(edge_u)` (up to `0.25 m` drop, never
///    below `z_tri - margin`), keeping the translucent outer alpha fringe (`edge_u < 0.092`)
///    flush at `margin = 3 mm` and ramping smoothly to `30 mm` clearance at `edge_u >= 0.165`.
/// 2. Pass B: 6 triangle-vs-triangle clearance passes across all `edge_u >= 0.0` triangles using
///    normalized weights (`w / sum_w_in <= 1.0`, `IN`-only, `allow_out_drop = false`,
///    `blame_only_above_plane = true`, capped at `60 mm` drop) while enforcing
///    `min_allowed_z = s1_plane_z - 6 mm` on `edge_u < 0.092` fringe vertices.
/// 3. Pass C: flatten narrow (`<= 3.5 m`) `no_s1` berms trapped between opposing `edge_u <= 0.05`
///    outer road edges down to the linear bridge height (capped `-180 mm`, never lifts).
///
/// Syncs shared `128 m` tile border vertices to `min(z)` so adjacent tiles stay crack-free.
fn depress_section0_bulges_under_masked_section1_with_masks(
    baked_tiles: &mut [TerrainTile],
    masked_tris: &[Section1RoadTri],
    shift_m: [f32; 3],
) -> (usize, Vec<MaskedSec0HairpinGapMask>) {
    const INITIAL_CFG: MaskedSec0TriClearanceCfg = MaskedSec0TriClearanceCfg {
        iters: MASKED_SEC0_TRI_ITERS,
        min_edge_u: MASKED_SEC0_TRI_MIN_EDGE_U,
        trigger_clear_m: MASKED_SEC0_TRI_TRIGGER_CLEAR_M,
        target_clear_m: MASKED_SEC0_TRI_TARGET_CLEAR_M,
        include_s0_verts: false,
        blame_only_above_plane: true,
        allow_out_drop: false,
        max_in_drop_m: MASKED_SEC0_TRI_INITIAL_MAX_IN_DROP_M,
    };
    if baked_tiles.is_empty() || masked_tris.is_empty() {
        return (0, Vec::new());
    }
    let sec1_grid = build_masked_sec1_grid(masked_tris);
    if sec1_grid.tris.is_empty() {
        return (0, Vec::new());
    }
    let edge_grid = build_masked_sec1_outer_edge_grid(&sec1_grid.tris);
    let mut states: Vec<MaskedSec0TileState> = baked_tiles
        .iter()
        .map(|tile| {
            let vn = tile.positions_cm.len();
            let orig_wz = tile
                .positions_cm
                .iter()
                .map(|p| p[2] * 0.01 + shift_m[2])
                .collect();
            MaskedSec0TileState {
                orig_wz,
                in_mask: vec![false; vn],
                min_allowed_z: vec![f32::NEG_INFINITY; vn],
                in_opposing_hairpin_gap: vec![false; vn],
                in_tight_crotch: vec![false; vn],
                modified: vec![false; vn],
            }
        })
        .collect();
    for (tile, state) in baked_tiles.iter_mut().zip(states.iter_mut()) {
        run_masked_sec0_vertex_pass(
            tile,
            state,
            &sec1_grid.tris,
            &sec1_grid.cells,
            shift_m,
            true,
        );
        run_masked_sec0_tri_clearance_pass(
            tile,
            state,
            &sec1_grid.tris,
            &sec1_grid.cells,
            shift_m,
            INITIAL_CFG,
        );
    }
    sync_shared_tile_border_min_z(baked_tiles, &mut states, shift_m);
    for (tile, state) in baked_tiles.iter_mut().zip(states.iter_mut()) {
        run_masked_sec0_berm_flatten_pass(tile, state, &edge_grid.edges, &edge_grid.cells, shift_m);
    }
    sync_shared_tile_border_min_z(baked_tiles, &mut states, shift_m);
    let mut depressed_total = 0usize;
    let mut masks = Vec::with_capacity(states.len());
    for (tile, state) in baked_tiles.iter_mut().zip(states) {
        let hits = state.modified.iter().filter(|&&m| m).count();
        if hits > 0 {
            recompute_modified_tile_normals(tile, &state.modified);
            depressed_total += hits;
        }
        masks.push(MaskedSec0HairpinGapMask {
            sec1_mask: state.in_mask,
            in_opposing_hairpin_gap: state.in_opposing_hairpin_gap,
            in_tight_crotch: state.in_tight_crotch,
        });
    }
    (depressed_total, masks)
}

#[cfg(test)]
fn depress_section0_bulges_under_masked_section1(
    baked_tiles: &mut [TerrainTile],
    masked_tris: &[Section1RoadTri],
    shift_m: [f32; 3],
) -> usize {
    depress_section0_bulges_under_masked_section1_with_masks(baked_tiles, masked_tris, shift_m).0
}

/// Lightweight post-redrape Pass B only (`min_edge_u = 0.0`, `IN`-only, max drop `80 mm`,
/// 2 iterations): clears convex `Section 0` ridges slicing above re-draped `Section 1` triangles
/// without depressing `OUT` vertices or pushing `edge_u < 0.092` fringe vertices below `s1 - 6 mm`.
fn depress_section0_ridges_after_redrape(
    baked_tiles: &mut [TerrainTile],
    masked_tris: &[Section1RoadTri],
    shift_m: [f32; 3],
) -> usize {
    const POST_REDRAPE_CFG: MaskedSec0TriClearanceCfg = MaskedSec0TriClearanceCfg {
        iters: 2,
        min_edge_u: MASKED_SEC0_TRI_MIN_EDGE_U,
        trigger_clear_m: 0.0025,
        target_clear_m: 0.0035,
        include_s0_verts: true,
        blame_only_above_plane: true,
        allow_out_drop: false,
        max_in_drop_m: MASKED_SEC0_POST_REDRAPE_MAX_IN_DROP_M,
    };
    if baked_tiles.is_empty() || masked_tris.is_empty() {
        return 0;
    }
    let sec1_grid = build_masked_sec1_grid(masked_tris);
    if sec1_grid.tris.is_empty() {
        return 0;
    }
    let mut states: Vec<MaskedSec0TileState> = baked_tiles
        .iter()
        .map(|tile| {
            let vn = tile.positions_cm.len();
            let orig_wz = tile
                .positions_cm
                .iter()
                .map(|p| p[2] * 0.01 + shift_m[2])
                .collect();
            MaskedSec0TileState {
                orig_wz,
                in_mask: vec![false; vn],
                min_allowed_z: vec![f32::NEG_INFINITY; vn],
                in_opposing_hairpin_gap: Vec::new(),
                in_tight_crotch: Vec::new(),
                modified: vec![false; vn],
            }
        })
        .collect();
    for (tile, state) in baked_tiles.iter_mut().zip(states.iter_mut()) {
        run_masked_sec0_vertex_pass(
            tile,
            state,
            &sec1_grid.tris,
            &sec1_grid.cells,
            shift_m,
            false,
        );
        run_masked_sec0_tri_clearance_pass(
            tile,
            state,
            &sec1_grid.tris,
            &sec1_grid.cells,
            shift_m,
            POST_REDRAPE_CFG,
        );
    }
    sync_shared_tile_border_min_z(baked_tiles, &mut states, shift_m);
    let mut depressed_total = 0usize;
    for (tile, state) in baked_tiles.iter_mut().zip(states.iter()) {
        let hits = state.modified.iter().filter(|&&m| m).count();
        if hits > 0 {
            recompute_modified_tile_normals(tile, &state.modified);
            depressed_total += hits;
        }
    }
    depressed_total
}

fn finalize_masked_section1_and_section0_seating(
    road_scene: &mut RoadBakeScene,
    baked_tiles: &mut [TerrainTile],
    shift_m: [f32; 3],
) -> (
    TerrainSurfaceSampler,
    HashMap<(i32, i32), MaskedSec0HairpinGapMask>,
) {
    let mut surface_sampler =
        TerrainSurfaceSampler::build_from_rendered_tiles(baked_tiles, shift_m);
    let mut hairpin_gap_masks: HashMap<(i32, i32), MaskedSec0HairpinGapMask> = HashMap::new();
    if road_scene.has_masked_section1_outer_edges() {
        road_scene.conform_masked_section1_outer_edges_to_terrain(&surface_sampler);
        let all_sec1_tris = road_scene.section1_tris();
        let (depressed, masks) = depress_section0_bulges_under_masked_section1_with_masks(
            baked_tiles,
            all_sec1_tris,
            shift_m,
        );
        if road_scene.surface_class() == RoadSurfaceClass::GravelOrDirt {
            for (tile, mask) in baked_tiles.iter().zip(masks) {
                if has_promotable_opposing_hairpin_gap_tri(tile, &mask) {
                    hairpin_gap_masks.insert((tile.tile_x, tile.tile_y), mask);
                }
            }
        }
        if depressed > 0 {
            surface_sampler =
                TerrainSurfaceSampler::build_from_rendered_tiles(baked_tiles, shift_m);
            // Re-drape outer Section 1 edges once onto the final post-Pass-A/B/C Section 0
            // surface so rim vertices sit flush at +3 mm rather than hovering over depressed beds.
            road_scene.conform_masked_section1_outer_edges_to_terrain(&surface_sampler);
            road_scene.seat_masked_section1_overlapping_open_boundaries(&|x, y| {
                surface_sampler.sample_z(x, y)
            });
            let redraped_tris = road_scene.section1_tris();
            if depress_section0_ridges_after_redrape(baked_tiles, redraped_tris, shift_m) > 0 {
                surface_sampler =
                    TerrainSurfaceSampler::build_from_rendered_tiles(baked_tiles, shift_m);
            }
        } else {
            road_scene.seat_masked_section1_overlapping_open_boundaries(&|x, y| {
                surface_sampler.sample_z(x, y)
            });
        }
    }
    (surface_sampler, hairpin_gap_masks)
}

fn fallback_terrain_mat_ref(input: &ExtractedTerrainCookInput<'_>) -> StaticMeshMaterialRef {
    StaticMeshMaterialRef {
        package_path: input.fallback_mat_pkg.to_string(),
        asset_name: input.fallback_mat_obj.to_string(),
        slot_name: "TerrainMat".to_string(),
        class_name: MaterialImportClass::MaterialInstanceConstant,
    }
}

pub(crate) fn cook_extracted_terrain_pass(
    input: &ExtractedTerrainCookInput<'_>,
) -> Result<ExtractedTerrainCookOutput> {
    let mut prepared = prepare_conformed_terrain_mesh(input);
    if prepared.baked_tiles.is_empty() {
        return Ok(empty_extracted_terrain_output(
            prepared.conformed_positions,
            prepared.shoulder_conformer,
            prepared.raw_surface_sampler,
            prepared.terrain_verts_conformed,
        ));
    }
    let (surface_sampler, hairpin_gap_masks) = finalize_masked_section1_and_section0_seating(
        &mut prepared.road_scene,
        &mut prepared.baked_tiles,
        input.shift_m,
    );

    let (meshes_dir, tex_terrain_dir, mat_terrain_dir) = ensure_terrain_output_dirs(input.env_dir)?;
    let (layer_textures, layer_normals) = load_extracted_terrain_layer_maps(input);
    let planned = plan_extracted_terrain_tiles(&prepared, input.route, input.road_tile_resolution);
    let (tile_coords, tile_resolutions, road_tiles) = (
        planned.tile_coords,
        planned.tile_resolutions,
        planned.road_tiles,
    );
    let (
        mut surface_textures,
        tile_dominant_layers,
        detail_normals_by_layer,
        is_snow_terrain,
        service_park_terrain,
    ) = emit_stage_terrain_surface_textures(
        input,
        &prepared.road_scene,
        &prepared.road_tris,
        &tex_terrain_dir,
        &tile_coords,
    )?;
    let (albedo_counter, mat_counter) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let roadside_mean = service_park_terrain
        .as_ref()
        .and_then(|s| s.roadside_mean_linear_rgb);
    let global_color_intensity = populate_stage_road_simple_slots(
        input,
        &prepared.road_scene,
        &mut surface_textures,
        &mat_counter,
        roadside_mean,
        !hairpin_gap_masks.is_empty(),
    )?;
    let world_paving_overlay =
        emit_world_space_paving_overlay(input, &mut surface_textures, &mat_counter)?;
    let fallback_ref = fallback_terrain_mat_ref(input);
    let tile_ctx = TerrainTileBakeCtx {
        input,
        road_scene: &prepared.road_scene,
        road_tris: &prepared.road_tris,
        wall_curb_grid: prepared.wall_curb_grid.as_ref(),
        hairpin_gap_masks: &hairpin_gap_masks,
        service_park_terrain: service_park_terrain.as_ref(),
        tile_resolutions: &tile_resolutions,
        tile_dominant_layers: &tile_dominant_layers,
        detail_normals_by_layer: &detail_normals_by_layer,
        matte_orm: surface_textures.matte_orm.as_ref(),
        detail_normal_pair: surface_textures.detail_normal.as_ref(),
        flat_normal: surface_textures.flat_normal.as_ref(),
        is_snow: is_snow_terrain,
        road_simple_slots: &surface_textures.road_simple_slots,
        road_simple_slot_lumas: &surface_textures.road_simple_slot_lumas,
        world_paving_overlay: world_paving_overlay.as_ref(),
        global_color_intensity,
        layer_textures: &layer_textures,
        layer_normals: &layer_normals,
        meshes_dir: &meshes_dir,
        tex_terrain_dir: &tex_terrain_dir,
        mat_terrain_dir: &mat_terrain_dir,
        fallback_ref: &fallback_ref,
        albedo_counter: &albedo_counter,
        mat_counter: &mat_counter,
    };
    let terrain_actors = emit_terrain_tiles_and_horizon_skirt(&prepared.baked_tiles, &tile_ctx)?;
    let (gravel_section1_road_tris, tarmac_section1_road_tris) =
        split_gravel_and_tarmac_section1_tris(&prepared.road_scene);
    Ok(ExtractedTerrainCookOutput {
        conformed_positions: prepared.conformed_positions,
        shoulder_conformer: prepared.shoulder_conformer,
        raw_surface_sampler: Some(prepared.raw_surface_sampler),
        surface_sampler: Some(surface_sampler),
        surface_textures,
        baked_tiles: prepared.baked_tiles,
        section1_road_tris: prepared.road_scene.section1_world_tris(),
        gravel_section1_road_tris,
        tarmac_section1_road_tris,
        terrain_actors,
        albedo_tiles_baked: albedo_counter.load(Ordering::Relaxed),
        tile_materials_cloned: mat_counter.load(Ordering::Relaxed),
        terrain_verts_conformed: prepared.terrain_verts_conformed,
        road_tiles,
    })
}

fn split_gravel_and_tarmac_section1_tris(
    road_scene: &RoadBakeScene,
) -> (Vec<WorldTri>, Vec<WorldTri>) {
    let raw_slots = road_scene.road_simple_material_slots();
    (
        collect_section1_world_tris_by_surface(road_scene, &raw_slots, |c| {
            c == RoadSurfaceClass::GravelOrDirt
        }),
        collect_section1_world_tris_by_surface(road_scene, &raw_slots, |c| {
            c == RoadSurfaceClass::Tarmac
        }),
    )
}

fn collect_section1_world_tris_by_surface(
    road_scene: &RoadBakeScene,
    raw_slots: &[crate::road_bake::RoadSimpleMaterialSlot<'_>],
    predicate: impl Fn(RoadSurfaceClass) -> bool,
) -> Vec<WorldTri> {
    road_scene
        .section1_tris()
        .iter()
        .filter(|t| {
            raw_slots
                .get(usize::from(t.material_slot))
                .is_some_and(|s| predicate(s.surface_class))
        })
        .map(|t| (t.pos[0], t.pos[1], t.pos[2]))
        .collect()
}

struct PlannedTerrainTiles {
    tile_coords: Vec<(i32, i32)>,
    tile_resolutions: HashMap<(i32, i32), u32>,
    road_tiles: usize,
}

fn plan_extracted_terrain_tiles(
    prepared: &PreparedTerrainMesh,
    route: &[RoutePoint],
    road_tile_resolution: u32,
) -> PlannedTerrainTiles {
    let tile_coords: Vec<(i32, i32)> = prepared
        .baked_tiles
        .iter()
        .map(|t| (t.tile_x, t.tile_y))
        .collect();
    let tile_resolutions = plan_terrain_tile_albedo_resolutions(
        &tile_coords,
        route,
        &prepared.road_tris,
        road_tile_resolution,
    );
    let road_tiles = count_road_touching_tiles(
        &tile_coords,
        &prepared.road_tris,
        prepared.road_scene.verge_policy().fringe_m,
    );
    PlannedTerrainTiles {
        tile_coords,
        tile_resolutions,
        road_tiles,
    }
}

fn ensure_terrain_output_dirs(env_dir: &Path) -> Result<(PathBuf, PathBuf, PathBuf)> {
    let meshes_dir = env_dir.join("Meshes");
    let tex_terrain_dir = env_dir.join("Textures").join("Terrain");
    let mat_terrain_dir = env_dir.join("Materials").join("Terrain");
    fs::create_dir_all(&meshes_dir)?;
    fs::create_dir_all(&tex_terrain_dir)?;
    fs::create_dir_all(&mat_terrain_dir)?;
    Ok((meshes_dir, tex_terrain_dir, mat_terrain_dir))
}

fn load_extracted_terrain_layer_maps(
    input: &ExtractedTerrainCookInput<'_>,
) -> (
    BTreeMap<u8, DecodedTerrainLayerTexture>,
    BTreeMap<u8, DecodedTerrainLayerTexture>,
) {
    if input.terrain_layers.is_empty() {
        return (BTreeMap::new(), BTreeMap::new());
    }
    let pkgs = input.wrcg_fs.open_pkg_collection().ok();
    let diffs = load_terrain_layer_textures(input.wrcg_fs, pkgs.as_ref(), input.terrain_layers);
    let nrms =
        load_terrain_layer_normal_textures(input.wrcg_fs, pkgs.as_ref(), input.terrain_layers);
    (diffs, nrms)
}

fn emit_distant_horizon_skirt_actor(
    input: &ExtractedTerrainCookInput<'_>,
    meshes_dir: &Path,
    fallback_ref: &StaticMeshMaterialRef,
) -> Result<Option<PlacedActorEntry>> {
    let Some(skirt_tile) = build_distant_horizon_skirt_tile(input.terrain, input.shift_m, 3_000.0)
    else {
        return Ok(None);
    };
    let skirt_name = format!("SM_{}HorizonSkirt", input.stage_name);
    let skirt_pkg = format!("{}/Meshes/{skirt_name}", input.env_ue_base);
    let skirt_origin = terrain_tile_origin_cm(&skirt_tile);
    let skirt_sm = build_terrain_tile_static_mesh(
        &skirt_tile,
        skirt_origin,
        &skirt_pkg,
        &skirt_name,
        fallback_ref,
        None,
        None,
    );
    skirt_sm.write_to_files(&meshes_dir.join(format!("{skirt_name}.uasset")))?;
    Ok(Some((
        "WrcgTerrain_HorizonSkirt".to_string(),
        skirt_pkg,
        skirt_name,
        skirt_origin,
    )))
}

fn count_road_touching_tiles(
    tile_coords: &[(i32, i32)],
    road_tris: &[WorldTri],
    fringe_m: f32,
) -> usize {
    tile_coords
        .iter()
        .filter(|&&(tx, ty)| {
            tile_touches_road_geometry(
                [
                    tx as f32 * TILE_SIZE_M,
                    ty as f32 * TILE_SIZE_M,
                    TILE_SIZE_M,
                ],
                road_tris,
                fringe_m,
            )
        })
        .count()
}

type TerrainDetailTexturesOut = (
    StageTerrainSurfaceTextures,
    HashMap<(i32, i32), Option<u8>>,
    BTreeMap<u8, (String, String)>,
    bool,
    Option<ServiceParkTerrainSharedAssets>,
);

struct ServiceParkTerrainSharedAssets {
    layers: BTreeMap<u8, TerrainPbrLayerSpec>,
    valid_layer_ids: Vec<u8>,
    macro_var_mask: (String, String),
    roadside_layer_id: u8,
    roadside_mean_linear_rgb: Option<[f32; 3]>,
    roadside_is_olive: bool,
    layer_zero_id: Option<u8>,
    tarmac_layer_ids: [bool; 128],
    surface_class: RoadSurfaceClass,
}

const ROADSIDE_OLIVE_GREEN_FRAC_MAX: f32 = 0.015;
const ROADSIDE_OLIVE_MIN_GREEN_EXCESS: u8 = 4;

fn compute_rgba_green_over_red_frac(rgba: &[u8]) -> f32 {
    let pixels = rgba.as_chunks::<4>().0;
    if pixels.is_empty() {
        return 0.0;
    }
    let olive = pixels
        .iter()
        .filter(|px| px[1] > px[0].saturating_add(ROADSIDE_OLIVE_MIN_GREEN_EXCESS))
        .count();
    olive as f32 / pixels.len() as f32
}

const SERVICE_PARK_LAYER_MAX_DIM: u32 = 2048;
const SERVICE_PARK_ORM_DIM: u32 = 256;
const SERVICE_PARK_ROAD_DETAIL_DIM: u32 = 512;
const SERVICE_PARK_NONROAD_DETAIL_DIM: u32 = 256;
const SERVICE_PARK_FADE_OFFSET_CM: f32 = 12_000.0;
const SERVICE_PARK_FADE_LENGTH_CM: f32 = 15_000.0;
const SERVICE_PARK_WORLD_SIZE_TOKENS: &[&str] = &[
    "GRAVEL", "DIRT", "SOIL", "EARTH", "MUD", "SAND", "PEBBLE", "VERGE", "COBBLE",
];

fn terrain_tiling_size_delta_m(terrain_tiling: f32) -> f32 {
    let t = if terrain_tiling.is_finite() && terrain_tiling > 0.0 {
        terrain_tiling
    } else {
        4.0
    };
    ((t - 4.0) * 0.5).clamp(-0.6, 2.0)
}

fn world_cobble_tile_m(terrain_tiling: f32) -> f32 {
    (2.4 + terrain_tiling_size_delta_m(terrain_tiling)) * 1.12
}

fn service_park_layer_size_m(layer: &PlmTerrainLayer, terrain_tiling: f32) -> f32 {
    let hay = format!(
        "{} {} {}",
        layer.name,
        layer.physics_material.as_deref().unwrap_or(""),
        layer.diffuse_map.as_deref().unwrap_or("")
    );
    let delta = terrain_tiling_size_delta_m(terrain_tiling);
    if is_snow_terrain_layer(layer) || has_any_token(&hay, TERRAIN_HARD_ORM_LAYER_TOKENS) {
        3.0 + delta
    } else if is_road_splat_layer(layer) || has_any_token(&hay, SERVICE_PARK_WORLD_SIZE_TOKENS) {
        2.4 + delta
    } else {
        2.8 + delta
    }
}

const SERVICE_PARK_MAX_MEAN_LIN_LUMA: f32 = 0.175;
const SERVICE_PARK_TARGET_MEAN_LIN_LUMA: f32 = 0.160;
const SERVICE_PARK_MIXED_GRASS_MAX_MEAN_LIN_LUMA: f32 = 0.130;
const SERVICE_PARK_MIXED_GRASS_TARGET_MEAN_LIN_LUMA: f32 = 0.125;
const SERVICE_PARK_HIGHLIGHT_KNEE: f32 = 0.22;
const SERVICE_PARK_HIGHLIGHT_HEADROOM: f32 = 0.14;
const SERVICE_PARK_GRAVEL_ROADSIDE_CHROMA_BLEND: f32 = 0.78;
const SERVICE_PARK_OLIVE_GRASS_CHROMA_BLEND: f32 = 0.35;
const SERVICE_PARK_OLIVE_GRASS_LUMA_SCALE: f32 = 0.88;
const SERVICE_PARK_DARK_SNOW_MIN_LIN_LUMA: f32 = 0.45;
const SERVICE_PARK_DARK_SNOW_MAX_LIN_LUMA: f32 = 0.68;
const SERVICE_PARK_DARK_SNOW_TARGET_LIN_LUMA: f32 = 0.70;
const GRAVEL_STAGE_HARMONIZE_INCLUDE_TOKENS: &[&str] = &[
    "GRAVEL", "PEBBLE", "SAND", "DIRT", "SOIL", "EARTH", "TRACK", "ROAD", "MUD",
];
const GRAVEL_STAGE_HARMONIZE_EXCLUDE_TOKENS: &[&str] = &[
    "GRASS",
    "MOSS",
    "LEAF",
    "LEAVES",
    "WHEAT",
    "CROP",
    "ROCK",
    "CLIFF",
    "SNOW",
    "TARMAC",
    "ASPHALT",
    "COBBLE",
    "PAVE",
    "ORANGE",
    "TERRACOTTA",
    "SCARP",
];

/// Returns `true` for dry gravel/dirt/pebble/sand/soil terrain layers eligible for road chroma
/// harmonization on gravel stages, excluding grass, foliage, crop, rock, snow, ice, paved, and
/// natural red/orange/terracotta/scarp layers.
fn is_gravel_stage_harmonizable_layer(layer_name: &str, diffuse_uri: Option<&str>) -> bool {
    let stem = diffuse_uri
        .and_then(|u| u.rsplit(['/', '\\']).next())
        .unwrap_or("");
    let hay = format!("{layer_name} {stem}").to_ascii_uppercase();
    if GRAVEL_STAGE_HARMONIZE_EXCLUDE_TOKENS
        .iter()
        .any(|tok| hay.contains(tok))
        || has_any_token(&hay, &["ICE", "RED"])
    {
        return false;
    }
    GRAVEL_STAGE_HARMONIZE_INCLUDE_TOKENS
        .iter()
        .any(|tok| hay.contains(tok))
}

/// Computes the all-pixel mean linear RGB of an opaque RGBA8 texture.
/// WRCG road and terrain `.PTX` diffuse maps pack a heightmap in alpha, so alpha must be ignored.
fn compute_rgba_mean_linear_rgb(rgba: &[u8]) -> Option<[f32; 3]> {
    let chunks = rgba.as_chunks::<4>().0;
    if chunks.is_empty() {
        return None;
    }
    let mut sum = [0.0f64; 3];
    for px in chunks {
        sum[0] += f64::from(srgb_to_linear(f32::from(px[0]) / 255.0));
        sum[1] += f64::from(srgb_to_linear(f32::from(px[1]) / 255.0));
        sum[2] += f64::from(srgb_to_linear(f32::from(px[2]) / 255.0));
    }
    let inv = 1.0 / chunks.len() as f64;
    Some([
        (sum[0] * inv) as f32,
        (sum[1] * inv) as f32,
        (sum[2] * inv) as f32,
    ])
}

fn compute_rgba_mean_linear_chroma(rgba: &[u8]) -> Option<[f32; 3]> {
    compute_rgba_mean_linear_rgb(rgba).and_then(linear_terrain_chroma)
}

fn blend_rgba_linear_chroma(rgba: &mut [u8], target_chroma: [f32; 3], blend: f32, luma_scale: f32) {
    let keep = 1.0 - blend;
    for px in rgba.as_chunks_mut::<4>().0 {
        let r = srgb_to_linear(f32::from(px[0]) / 255.0);
        let g = srgb_to_linear(f32::from(px[1]) / 255.0);
        let b = srgb_to_linear(f32::from(px[2]) / 255.0);
        let cur_l = linear_luma(r, g, b);
        if cur_l <= 1e-5 {
            continue;
        }
        let out_l = cur_l * luma_scale;
        let nr = (out_l * ((r / cur_l) * keep + target_chroma[0] * blend)).clamp(0.0, 1.0);
        let ng = (out_l * ((g / cur_l) * keep + target_chroma[1] * blend)).clamp(0.0, 1.0);
        let nb = (out_l * ((b / cur_l) * keep + target_chroma[2] * blend)).clamp(0.0, 1.0);
        px[0] = (linear_to_srgb(nr) * 255.0).round() as u8;
        px[1] = (linear_to_srgb(ng) * 255.0).round() as u8;
        px[2] = (linear_to_srgb(nb) * 255.0).round() as u8;
    }
}

/// One-way warming chroma harmonization: pulls cooler gravel/dirt layers toward `target_chroma`,
/// leaving layers that are already as warm or warmer (e.g., terracotta/red soil) untouched.
fn harmonize_diffuse_chroma(rgba: &mut [u8], target_chroma: [f32; 3], blend: f32) {
    let Some(src_chroma) = compute_rgba_mean_linear_chroma(rgba) else {
        return;
    };
    let src_warmth = src_chroma[0] - src_chroma[2];
    let ref_warmth = target_chroma[0] - target_chroma[2];
    if src_warmth >= ref_warmth {
        return;
    }
    blend_rgba_linear_chroma(rgba, target_chroma, blend, 1.0);
}

fn is_non_roadside_mixed_grass_layer(layer_up: &str, is_roadside_layer: bool) -> bool {
    !is_roadside_layer
        && layer_up.contains("GRASS")
        && !layer_up.contains("DRY")
        && (layer_up.contains("GRAVEL") || layer_up.contains("DIRT") || layer_up.contains("PEBBLE"))
}

fn is_pure_non_dry_grass_layer(layer_name: &str) -> bool {
    let up = layer_name.to_ascii_uppercase();
    up.contains("GRASS")
        && !["DRY", "WHEAT", "GRAVEL", "SNOW", "STUBBLE"]
            .iter()
            .any(|tok| up.contains(tok))
}

fn nudge_yellow_grass_toward_plm_olive(
    rgba: &mut [u8],
    layer_name: &str,
    tint_rgba: [f32; 4],
) -> bool {
    if !is_pure_non_dry_grass_layer(layer_name) {
        return false;
    }
    let [cr, cg, cb, _] = tint_rgba;
    if !(cr.is_finite()
        && cg.is_finite()
        && cb.is_finite()
        && cr > 0.0
        && cb >= 0.0
        && cg > cr * 1.04
        && cg > cb * 1.4)
    {
        return false;
    }
    let Some(mean_rgb) = compute_rgba_mean_linear_rgb(rgba) else {
        return false;
    };
    if mean_rgb[0] <= mean_rgb[1] {
        return false;
    }
    let Some(target_chroma) = linear_terrain_chroma([
        srgb_to_linear(cr.clamp(0.0, 1.0)),
        srgb_to_linear(cg.clamp(0.0, 1.0)),
        srgb_to_linear(cb.clamp(0.0, 1.0)),
    ]) else {
        return false;
    };
    blend_rgba_linear_chroma(
        rgba,
        target_chroma,
        SERVICE_PARK_OLIVE_GRASS_CHROMA_BLEND,
        SERVICE_PARK_OLIVE_GRASS_LUMA_SCALE,
    );
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ServiceParkCalibMode {
    Dry,
    MixedGrass,
    SnowLayer,
    Skip,
}

fn calibrate_service_park_diffuse_albedo(rgba: &mut [u8], mode: ServiceParkCalibMode) {
    if mode == ServiceParkCalibMode::Skip || rgba.len() < 4 {
        return;
    }
    let mut sum_luma = 0.0f64;
    let mut count = 0u64;
    for px in rgba.as_chunks::<4>().0 {
        let l = linear_luma(
            srgb_to_linear(f32::from(px[0]) / 255.0),
            srgb_to_linear(f32::from(px[1]) / 255.0),
            srgb_to_linear(f32::from(px[2]) / 255.0),
        );
        sum_luma += f64::from(l);
        count += 1;
    }
    if count == 0 {
        return;
    }
    let mean_luma = (sum_luma / count as f64) as f32;
    let (scale, apply_highlight_knee) = match mode {
        ServiceParkCalibMode::Dry => {
            let s = if mean_luma > SERVICE_PARK_MAX_MEAN_LIN_LUMA {
                SERVICE_PARK_TARGET_MEAN_LIN_LUMA / mean_luma
            } else {
                1.0
            };
            (s, true)
        }
        ServiceParkCalibMode::MixedGrass => {
            let s = if mean_luma > SERVICE_PARK_MIXED_GRASS_MAX_MEAN_LIN_LUMA {
                SERVICE_PARK_MIXED_GRASS_TARGET_MEAN_LIN_LUMA / mean_luma
            } else {
                1.0
            };
            (s, true)
        }
        ServiceParkCalibMode::SnowLayer
            if (SERVICE_PARK_DARK_SNOW_MIN_LIN_LUMA..SERVICE_PARK_DARK_SNOW_MAX_LIN_LUMA)
                .contains(&mean_luma) =>
        {
            (SERVICE_PARK_DARK_SNOW_TARGET_LIN_LUMA / mean_luma, false)
        }
        _ => return,
    };
    let scaled = (scale - 1.0).abs() > 1e-6;
    if !scaled && !apply_highlight_knee {
        return;
    }
    for px in rgba.as_chunks_mut::<4>().0 {
        let mut r = srgb_to_linear(f32::from(px[0]) / 255.0) * scale;
        let mut g = srgb_to_linear(f32::from(px[1]) / 255.0) * scale;
        let mut b = srgb_to_linear(f32::from(px[2]) / 255.0) * scale;
        let mut touched = scaled;
        if apply_highlight_knee {
            let lum = linear_luma(r, g, b);
            if lum > SERVICE_PARK_HIGHLIGHT_KNEE {
                let excess = lum - SERVICE_PARK_HIGHLIGHT_KNEE;
                let new_lum = SERVICE_PARK_HIGHLIGHT_KNEE
                    + excess / (1.0 + excess / SERVICE_PARK_HIGHLIGHT_HEADROOM);
                let k = new_lum / lum;
                r *= k;
                g *= k;
                b *= k;
                touched = true;
            }
        }
        if touched {
            px[0] = (linear_to_srgb(r.clamp(0.0, 1.0)) * 255.0).round() as u8;
            px[1] = (linear_to_srgb(g.clamp(0.0, 1.0)) * 255.0).round() as u8;
            px[2] = (linear_to_srgb(b.clamp(0.0, 1.0)) * 255.0).round() as u8;
        }
    }
}

fn build_service_park_layer_orm_rgba(
    diff_rgba_opt: Option<(u32, u32, &[u8])>,
    nrm_rgba_opt: Option<(u32, u32, &[u8])>,
    rough_min: u8,
) -> (u32, Vec<u8>) {
    let dim = SERVICE_PARK_ORM_DIM;
    let dim_u = dim as usize;
    let mut out = vec![0u8; dim_u * dim_u * 4];
    let sampled_nrm = nrm_rgba_opt.map(|(nw, nh, nrm)| {
        let (sw, sh, buf) = downsample_normal_rgba8_to_max_dim(nrm.to_vec(), nw, nh, dim);
        let sw_u = sw.max(1) as usize;
        let sh_u = sh.max(1) as usize;
        let mut nz_sum = 0.0f64;
        for y in 0..dim_u {
            let sy = (y * sh_u / dim_u).min(sh_u - 1);
            for x in 0..dim_u {
                let sx = (x * sw_u / dim_u).min(sw_u - 1);
                let nz =
                    ((f32::from(buf[(sy * sw_u + sx) * 4 + 2]) - 127.5) / 127.5).clamp(0.0, 1.0);
                nz_sum += f64::from(nz);
            }
        }
        let mean_nz = (nz_sum / (dim_u * dim_u) as f64) as f32;
        (sw_u, sh_u, buf, mean_nz)
    });
    let sampled_diff = diff_rgba_opt.map(|(dw, dh, diff)| {
        let (sw, sh, buf) = downsample_rgba8_to_max_dim(diff.to_vec(), dw, dh, dim);
        let sw_u = sw.max(1) as usize;
        let sh_u = sh.max(1) as usize;
        let mut luma_sum = 0.0f64;
        for y in 0..dim_u {
            let sy = (y * sh_u / dim_u).min(sh_u - 1);
            for x in 0..dim_u {
                let sx = (x * sw_u / dim_u).min(sw_u - 1);
                let src = &buf[(sy * sw_u + sx) * 4..][..4];
                let l = linear_luma(
                    srgb_to_linear(f32::from(src[0]) / 255.0),
                    srgb_to_linear(f32::from(src[1]) / 255.0),
                    srgb_to_linear(f32::from(src[2]) / 255.0),
                );
                luma_sum += f64::from(l);
            }
        }
        let mean_luma = (luma_sum / (dim_u * dim_u) as f64) as f32;
        (sw_u, sh_u, buf, mean_luma)
    });
    let rough_min_f = f32::from(rough_min);
    let rough_max_f = f32::from(TERRAIN_ORM_ROUGH_MAX);
    for y in 0..dim_u {
        for x in 0..dim_u {
            let (ao, rough, nz_relief) = if let Some((sw_u, sh_u, ref buf, mean_nz)) = sampled_nrm {
                let sy = (y * sh_u / dim_u).min(sh_u - 1);
                let sx = (x * sw_u / dim_u).min(sw_u - 1);
                let src = &buf[(sy * sw_u + sx) * 4..][..4];
                let nz = ((f32::from(src[2]) - 127.5) / 127.5).clamp(0.0, 1.0);
                let ao = ((nz * 0.35 + 0.65) * 255.0).round().clamp(190.0, 255.0) as u8;
                let rough = (rough_min_f + (1.0 - nz) * 18.0)
                    .round()
                    .clamp(rough_min_f, rough_max_f) as u8;
                (ao, rough, (nz - mean_nz) * 20.0)
            } else {
                (255u8, rough_min, 0.0f32)
            };
            let luma_diff = if let Some((sw_u, sh_u, ref buf, mean_luma)) = sampled_diff {
                let sy = (y * sh_u / dim_u).min(sh_u - 1);
                let sx = (x * sw_u / dim_u).min(sw_u - 1);
                let src = &buf[(sy * sw_u + sx) * 4..][..4];
                let l = linear_luma(
                    srgb_to_linear(f32::from(src[0]) / 255.0),
                    srgb_to_linear(f32::from(src[1]) / 255.0),
                    srgb_to_linear(f32::from(src[2]) / 255.0),
                );
                l - mean_luma
            } else {
                0.0f32
            };
            let height = (127.0 + luma_diff * 220.0 + nz_relief)
                .round()
                .clamp(64.0, 196.0) as u8;
            let dst = &mut out[(y * dim_u + x) * 4..][..4];
            dst[0] = ao;
            dst[1] = rough;
            dst[2] = height;
            dst[3] = 255;
        }
    }
    (dim, out)
}

struct ServiceParkLayerEmitCtx<'a> {
    input: &'a ExtractedTerrainCookInput<'a>,
    tex_terrain_dir: &'a Path,
    flat_normal: Option<&'a (String, String)>,
    surface_class: RoadSurfaceClass,
    is_snow: bool,
    roadside_layer_id: Option<u8>,
    roadside_chroma: Option<[f32; 3]>,
}

fn emit_service_park_layer_normal(
    ctx: &ServiceParkLayerEmitCtx<'_>,
    id: u8,
    decoded_nrm: Option<&(u32, u32, Vec<u8>)>,
) -> Result<Option<(String, String)>> {
    let Some((nw, nh, nrgba)) = decoded_nrm else {
        return Ok(ctx.flat_normal.cloned());
    };
    let (out_nw, out_nh, out_nrgba) =
        downsample_normal_rgba8_to_max_dim(nrgba.clone(), *nw, *nh, SERVICE_PARK_LAYER_MAX_DIM);
    let n_obj = format!("T_{}TerrainLyr{id}_N", ctx.input.stage_name);
    let n_pkg = format!("{}/Textures/Terrain/{n_obj}", ctx.input.env_ue_base);
    let n_mips = build_bc5_normal_mip_chain(&out_nrgba, out_nw, out_nh)?;
    Texture2DAsset::new(
        n_pkg.clone(),
        n_obj.clone(),
        PixelFormat::Bc5,
        out_nw as i32,
        out_nh as i32,
        false,
        n_mips,
    )
    .write_to_files(&ctx.tex_terrain_dir.join(format!("{n_obj}.uasset")))?;
    Ok(Some((n_pkg, n_obj)))
}

/// Auto-detect and fix single-axis inverted tangent normal maps (Probe 16C) by correlating
/// `(nx, dh/dx)` and `(ny, dh/dy)` against the paired diffuse texture's alpha heightmap.
///
/// DirectX `-Y` normal maps expect negative correlation on both axes; when the alpha heightmap
/// has meaningful relief (`std > 10`) and the two axes strongly disagree (`|corr| > 0.25`,
/// opposite signs), flip the positively-correlated axis (`255 - ch`). Returns `(flipped_x, flipped_y)`.
fn fix_inverted_normal_axes_from_heightmap(
    nrm_rgba: &mut [u8],
    nw: u32,
    nh: u32,
    diff_rgba: &[u8],
    dw: u32,
    dh: u32,
) -> (bool, bool) {
    if nw < 4 || nh < 4 || dw < 4 || dh < 4 {
        return (false, false);
    }
    let grid = nw.min(nh).min(dw).min(dh).min(128) as usize;
    if grid < 4 {
        return (false, false);
    }
    let sample_h = |gx: usize, gy: usize| -> f64 {
        let sx = (gx * dw as usize / grid) % dw as usize;
        let sy = (gy * dh as usize / grid) % dh as usize;
        f64::from(diff_rgba[(sy * dw as usize + sx) * 4 + 3])
    };
    let n_samples = (grid * grid) as f64;
    let mut h_sum = 0.0f64;
    let mut h_sq = 0.0f64;
    for gy in 0..grid {
        for gx in 0..grid {
            let h = sample_h(gx, gy);
            h_sum += h;
            h_sq += h * h;
        }
    }
    let h_mean = h_sum / n_samples;
    let h_var = (h_sq / n_samples - h_mean * h_mean).max(0.0);
    if h_var.sqrt() <= 10.0 {
        return (false, false);
    }
    let (mut s_nx, mut s_dx, mut s_nx2, mut s_dx2, mut s_nxdx) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut s_ny, mut s_dy, mut s_ny2, mut s_dy2, mut s_nydy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for gy in 0..grid {
        let gy_p = (gy + 1) % grid;
        let gy_m = (gy + grid - 1) % grid;
        let ny_i = (gy * nh as usize / grid) % nh as usize;
        for gx in 0..grid {
            let gx_p = (gx + 1) % grid;
            let gx_m = (gx + grid - 1) % grid;
            let nx_i = (gx * nw as usize / grid) % nw as usize;
            let px = &nrm_rgba[(ny_i * nw as usize + nx_i) * 4..][..4];
            let nx = f64::from(px[0]) - 128.0;
            let ny = f64::from(px[1]) - 128.0;
            let dx = sample_h(gx_p, gy) - sample_h(gx_m, gy);
            let dy = sample_h(gx, gy_p) - sample_h(gx, gy_m);
            s_nx += nx;
            s_dx += dx;
            s_nx2 += nx * nx;
            s_dx2 += dx * dx;
            s_nxdx += nx * dx;
            s_ny += ny;
            s_dy += dy;
            s_ny2 += ny * ny;
            s_dy2 += dy * dy;
            s_nydy += ny * dy;
        }
    }
    let pearson = |sx: f64, sy: f64, sx2: f64, sy2: f64, sxy: f64| -> f64 {
        let cov = sxy - sx * sy / n_samples;
        let vx = (sx2 - sx * sx / n_samples).max(0.0);
        let vy = (sy2 - sy * sy / n_samples).max(0.0);
        let denom = (vx * vy).sqrt();
        if denom > 1e-6 { cov / denom } else { 0.0 }
    };
    let corr_x = pearson(s_nx, s_dx, s_nx2, s_dx2, s_nxdx);
    let corr_y = pearson(s_ny, s_dy, s_ny2, s_dy2, s_nydy);
    if corr_x.abs() <= 0.25 || corr_y.abs() <= 0.25 || corr_x * corr_y >= 0.0 {
        return (false, false);
    }
    let flip_x = corr_x > 0.0;
    let flip_y = corr_y > 0.0;
    for px in nrm_rgba.as_chunks_mut::<4>().0 {
        if flip_x {
            px[0] = 255 - px[0];
        }
        if flip_y {
            px[1] = 255 - px[1];
        }
    }
    (flip_x, flip_y)
}

struct EmittedServiceParkLayer {
    id: u8,
    spec: TerrainPbrLayerSpec,
    mean_linear_rgb: Option<[f32; 3]>,
    green_over_red_frac: f32,
}

fn decode_and_align_service_park_normal(
    stage_name: &str,
    layer_name: &str,
    id: u8,
    nrm_raw: Option<&[u8]>,
    diff_rgba: &[u8],
    diff_w: u32,
    diff_h: u32,
) -> Option<(u32, u32, Vec<u8>)> {
    let mut decoded_nrm = nrm_raw.and_then(|bytes| {
        let ptx = read_ptx(bytes).ok()?;
        let m0 = ptx.mips.first()?;
        if m0.width < 64 || m0.height < 64 {
            return None;
        }
        let rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data).ok()?;
        Some((m0.width, m0.height, rgba))
    });
    if let Some((nw, nh, ref mut nrgba)) = decoded_nrm {
        let (fx, fy) =
            fix_inverted_normal_axes_from_heightmap(nrgba, nw, nh, diff_rgba, diff_w, diff_h);
        if fx || fy {
            eprintln!(
                "[rust-exporter] auto-flipped inverted terrain normal axes ({stage_name}) L{id} '{layer_name}': flip_x={fx}, flip_y={fy}",
            );
        }
    }
    decoded_nrm
}

fn emit_single_service_park_layer(
    ctx: &ServiceParkLayerEmitCtx<'_>,
    layer: &PlmTerrainLayer,
    diff_raw: &[u8],
    nrm_raw: Option<&[u8]>,
) -> Result<Option<EmittedServiceParkLayer>> {
    let input = ctx.input;
    let tex_terrain_dir = ctx.tex_terrain_dir;
    let surface_class = ctx.surface_class;
    let id = layer.index & 0x7F;
    let Ok(diff_ptx) = read_ptx(diff_raw) else {
        return Ok(None);
    };
    let Some(dm0) = diff_ptx.mips.first() else {
        return Ok(None);
    };
    let Ok(diff_rgba) = decode_surface_rgba8(diff_ptx.format, dm0.width, dm0.height, &dm0.data)
    else {
        return Ok(None);
    };
    // Preserve raw diffuse heightmap alpha for normal-axis inversion detection before forcing 255.
    let decoded_nrm = decode_and_align_service_park_normal(
        input.stage_name,
        &layer.name,
        id,
        nrm_raw,
        &diff_rgba,
        dm0.width,
        dm0.height,
    );
    // Keep raw `.PTX` diffuse albedo (no `.PLM Color/0.502` tint!), harmonize overly bright
    // non-snow shoulders toward RoadSimple (~0.160 linear), gently lift dark snow layers toward
    // ~0.70 linear, and force opaque alpha.
    let (cw, ch, mut c_rgba) =
        downsample_rgba8_to_max_dim(diff_rgba, dm0.width, dm0.height, SERVICE_PARK_LAYER_MAX_DIM);
    for px in c_rgba.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    let layer_up = layer.name.to_ascii_uppercase();
    let is_roadside_layer = ctx.roadside_layer_id == Some(id);
    let calib_mode = if ctx.is_snow && layer_up.contains("SNOW") {
        ServiceParkCalibMode::SnowLayer
    } else if ctx.is_snow || layer_up.contains("SNOW") || layer_up.contains("ICE") {
        ServiceParkCalibMode::Skip
    } else if is_non_roadside_mixed_grass_layer(&layer_up, is_roadside_layer) {
        ServiceParkCalibMode::MixedGrass
    } else {
        ServiceParkCalibMode::Dry
    };
    calibrate_service_park_diffuse_albedo(&mut c_rgba, calib_mode);
    if calib_mode == ServiceParkCalibMode::Dry
        && !nudge_yellow_grass_toward_plm_olive(&mut c_rgba, &layer.name, layer.tint_rgba)
        && (is_roadside_layer
            || is_gravel_stage_harmonizable_layer(&layer.name, layer.diffuse_map.as_deref()))
        && let Some(target_chroma) = ctx.roadside_chroma
    {
        harmonize_diffuse_chroma(
            &mut c_rgba,
            target_chroma,
            SERVICE_PARK_GRAVEL_ROADSIDE_CHROMA_BLEND,
        );
    }
    let mean_linear_rgb = compute_rgba_mean_linear_rgb(&c_rgba);
    let green_over_red_frac = compute_rgba_green_over_red_frac(&c_rgba);
    let c_obj = format!("T_{}TerrainLyr{id}_C", input.stage_name);
    let c_pkg = format!("{}/Textures/Terrain/{c_obj}", input.env_ue_base);
    let c_mips = build_bc1_mip_chain(&c_rgba, cw, ch)?;
    Texture2DAsset::new(
        c_pkg.clone(),
        c_obj.clone(),
        PixelFormat::Dxt1,
        cw as i32,
        ch as i32,
        true,
        c_mips,
    )
    .write_to_files(&tex_terrain_dir.join(format!("{c_obj}.uasset")))?;

    let n_pair = emit_service_park_layer_normal(ctx, id, decoded_nrm.as_ref())?;

    let rough_min = terrain_tile_orm_roughness_min(Some(layer), surface_class);
    let nrm_slice = decoded_nrm
        .as_ref()
        .map(|(w, h, buf)| (*w, *h, buf.as_slice()));
    let (orm_dim, orm_rgba) =
        build_service_park_layer_orm_rgba(Some((cw, ch, c_rgba.as_slice())), nrm_slice, rough_min);
    let l_obj = format!("T_{}TerrainLyr{id}_L", input.stage_name);
    let l_pkg = format!("{}/Textures/Terrain/{l_obj}", input.env_ue_base);
    let l_pair =
        write_inline_bc1_tile_tex(&orm_rgba, orm_dim, false, &l_pkg, &l_obj, tex_terrain_dir)?;

    Ok(Some(EmittedServiceParkLayer {
        id,
        spec: TerrainPbrLayerSpec {
            color: Some((c_pkg, c_obj)),
            normal: n_pair,
            packed_orm: Some(l_pair),
            size_m: Some(service_park_layer_size_m(layer, input.terrain_tiling)),
            normal_intensity: Some(1.0),
        },
        mean_linear_rgb,
        green_over_red_frac,
    }))
}

struct RawServiceParkLayer<'a> {
    layer: &'a PlmTerrainLayer,
    diff_raw: Vec<u8>,
    nrm_raw: Option<Vec<u8>>,
}

fn load_service_park_raw_layers<'a>(
    input: &'a ExtractedTerrainCookInput<'_>,
) -> Vec<RawServiceParkLayer<'a>> {
    let pkgs = input.wrcg_fs.open_pkg_collection().ok();
    let mut seen_ids = HashSet::new();
    let mut raw_layers = Vec::new();
    for layer in input.terrain_layers {
        let id = layer.index & 0x7F;
        if !seen_ids.insert(id) {
            continue;
        }
        let Some(diff_uri) = layer.diffuse_map.as_deref() else {
            continue;
        };
        let diff_vp = wrcg_formats::values::resolve_data_uri(diff_uri).to_ascii_uppercase();
        let Ok(diff_raw) = input.wrcg_fs.read_bytes_with_pkg(&diff_vp, pkgs.as_ref()) else {
            continue;
        };
        let nrm_raw = layer
            .normal_map
            .as_deref()
            .filter(|uri| !is_bbnrm_uri(uri))
            .and_then(|uri| {
                let nvp = wrcg_formats::values::resolve_data_uri(uri).to_ascii_uppercase();
                input.wrcg_fs.read_bytes_with_pkg(&nvp, pkgs.as_ref()).ok()
            });
        raw_layers.push(RawServiceParkLayer {
            layer,
            diff_raw,
            nrm_raw,
        });
    }
    raw_layers
}

fn select_service_park_roadside_layer(
    terrain: &ExtractedTerrain,
    terrain_layers: &[PlmTerrainLayer],
    road_tris: &[WorldTri],
    valid_layer_ids: &[u8],
    surface_class: RoadSurfaceClass,
) -> u8 {
    match surface_class {
        RoadSurfaceClass::GravelOrDirt => {
            select_gravel_verge_layer(terrain, road_tris, valid_layer_ids, terrain_layers)
                .or_else(|| select_roadside_terrain_layer(terrain, road_tris, valid_layer_ids))
        }
        RoadSurfaceClass::Tarmac => {
            select_roadside_terrain_layer(terrain, road_tris, valid_layer_ids)
        }
        RoadSurfaceClass::Snow => {
            select_roadside_terrain_layer(terrain, road_tris, valid_layer_ids).or_else(|| {
                select_gravel_verge_layer(terrain, road_tris, valid_layer_ids, terrain_layers)
            })
        }
    }
    .unwrap_or(valid_layer_ids[0])
}

fn collect_tarmac_layer_ids(terrain_layers: &[PlmTerrainLayer]) -> [bool; 128] {
    let mut tarmac_layer_ids = [false; 128];
    for layer in terrain_layers {
        let hay = format!(
            "{} {} {}",
            layer.name,
            layer.diffuse_map.as_deref().unwrap_or(""),
            layer.physics_material.as_deref().unwrap_or("")
        )
        .to_ascii_uppercase();
        if hay.contains("TARMAC") || hay.contains("ASPHALT") {
            tarmac_layer_ids[(layer.index & 0x7F) as usize] = true;
        }
    }
    tarmac_layer_ids
}

struct CollectedServiceParkLayers {
    layers: BTreeMap<u8, TerrainPbrLayerSpec>,
    layer_mean_rgb: BTreeMap<u8, Option<[f32; 3]>>,
    layer_green_frac: BTreeMap<u8, f32>,
}

fn collect_emitted_service_park_layers(
    emitted: Vec<Option<EmittedServiceParkLayer>>,
) -> CollectedServiceParkLayers {
    let mut layers = BTreeMap::new();
    let mut layer_mean_rgb = BTreeMap::new();
    let mut layer_green_frac = BTreeMap::new();
    for item in emitted.into_iter().flatten() {
        layers.insert(item.id, item.spec);
        layer_mean_rgb.insert(item.id, item.mean_linear_rgb);
        layer_green_frac.insert(item.id, item.green_over_red_frac);
    }
    CollectedServiceParkLayers {
        layers,
        layer_mean_rgb,
        layer_green_frac,
    }
}

fn resolve_service_park_layer_zero_id(
    splat_tiles: &[wrcg_formats::terrain_extract::PwsSplatTile],
    terrain_layers: &[PlmTerrainLayer],
    valid_layer_ids: &[u8],
) -> Option<u8> {
    if !terrain_uses_pws_layer_zero(splat_tiles) {
        return None;
    }
    let available_ids: BTreeSet<u8> = valid_layer_ids.iter().copied().collect();
    if available_ids.contains(&0) {
        Some(0)
    } else {
        select_layer_zero_source_layer(terrain_layers, &available_ids)
    }
}

fn emit_service_park_terrain_shared_assets(
    input: &ExtractedTerrainCookInput<'_>,
    road_scene: &RoadBakeScene,
    road_tris: &[WorldTri],
    tex_terrain_dir: &Path,
    flat_normal: Option<&(String, String)>,
    is_snow: bool,
) -> Result<Option<ServiceParkTerrainSharedAssets>> {
    if !input.donors.has_service_park_terrain() || input.terrain_layers.is_empty() {
        return Ok(None);
    }
    let raw_layers = load_service_park_raw_layers(input);
    if raw_layers.is_empty() {
        return Ok(None);
    }
    let surface_class = if is_snow {
        RoadSurfaceClass::Snow
    } else {
        road_scene.surface_class()
    };
    let raw_valid_ids: Vec<u8> = raw_layers.iter().map(|r| r.layer.index & 0x7F).collect();
    let planned_roadside_id = select_service_park_roadside_layer(
        input.terrain,
        input.terrain_layers,
        road_tris,
        &raw_valid_ids,
        surface_class,
    );
    let roadside_chroma = (surface_class == RoadSurfaceClass::GravelOrDirt)
        .then(|| {
            road_scene
                .dominant_road_diffuse_rgba()
                .and_then(|(_, _, rgba)| compute_rgba_mean_linear_chroma(rgba))
        })
        .flatten();
    let emit_ctx = ServiceParkLayerEmitCtx {
        input,
        tex_terrain_dir,
        flat_normal,
        surface_class,
        is_snow,
        roadside_layer_id: Some(planned_roadside_id),
        roadside_chroma,
    };
    let emitted = input
        .pool
        .install(|| -> Result<Vec<Option<EmittedServiceParkLayer>>> {
            raw_layers
                .par_iter()
                .map(|raw| {
                    emit_single_service_park_layer(
                        &emit_ctx,
                        raw.layer,
                        &raw.diff_raw,
                        raw.nrm_raw.as_deref(),
                    )
                })
                .collect()
        })?;
    let CollectedServiceParkLayers {
        layers,
        layer_mean_rgb,
        layer_green_frac,
    } = collect_emitted_service_park_layers(emitted);
    if layers.is_empty() {
        return Ok(None);
    }
    let macro_var_mask =
        write_neutral_macro_mask_asset(input.stage_name, input.env_ue_base, tex_terrain_dir)?;
    let valid_layer_ids: Vec<u8> = layers.keys().copied().collect();
    let layer_zero_id = resolve_service_park_layer_zero_id(
        &input.terrain.splat_tiles,
        input.terrain_layers,
        &valid_layer_ids,
    );
    let roadside_layer_id = if layers.contains_key(&planned_roadside_id) {
        planned_roadside_id
    } else {
        select_service_park_roadside_layer(
            input.terrain,
            input.terrain_layers,
            road_tris,
            &valid_layer_ids,
            surface_class,
        )
    };
    let roadside_mean_linear_rgb = layer_mean_rgb.get(&roadside_layer_id).copied().flatten();
    let roadside_is_olive = layer_green_frac
        .get(&roadside_layer_id)
        .copied()
        .unwrap_or(0.0)
        > ROADSIDE_OLIVE_GREEN_FRAC_MAX;
    let tarmac_layer_ids = collect_tarmac_layer_ids(input.terrain_layers);
    Ok(Some(ServiceParkTerrainSharedAssets {
        layers,
        valid_layer_ids,
        macro_var_mask,
        roadside_layer_id,
        roadside_mean_linear_rgb,
        roadside_is_olive,
        layer_zero_id,
        tarmac_layer_ids,
        surface_class,
    }))
}

fn write_neutral_macro_mask_asset(
    stage_name: &str,
    env_ue_base: &str,
    tex_terrain_dir: &Path,
) -> Result<(String, String)> {
    let mask_obj = format!("T_{stage_name}TerrainMacroMask");
    let mask_pkg = format!("{env_ue_base}/Textures/Terrain/{mask_obj}");
    let mask_mips = build_neutral_macro_mask_bc1()?;
    Texture2DAsset::new(
        mask_pkg.clone(),
        mask_obj.clone(),
        PixelFormat::Dxt1,
        16,
        16,
        false,
        mask_mips,
    )
    .write_to_files(&tex_terrain_dir.join(format!("{mask_obj}.uasset")))?;
    Ok((mask_pkg, mask_obj))
}

fn emit_stage_terrain_surface_textures(
    input: &ExtractedTerrainCookInput<'_>,
    road_scene: &RoadBakeScene,
    road_tris: &[WorldTri],
    tex_terrain_dir: &Path,
    tile_coords: &[(i32, i32)],
) -> Result<TerrainDetailTexturesOut> {
    let matte_orm = if input.donors.has_any() {
        Some(emit_shared_terrain_matte_orm(
            input.stage_name,
            input.env_ue_base,
            tex_terrain_dir,
        )?)
    } else {
        None
    };
    let flat_normal = if input.donors.has_any() {
        Some(emit_shared_terrain_flat_normal(
            input.stage_name,
            input.env_ue_base,
            tex_terrain_dir,
        )?)
    } else {
        None
    };
    let tile_dominant_layers =
        compute_tile_dominant_offroad_layers(input.terrain, input.terrain_layers, tile_coords);
    let is_snow_terrain =
        is_snow_terrain_stage(road_scene, input.terrain_layers, &tile_dominant_layers);
    let service_park_terrain = emit_service_park_terrain_shared_assets(
        input,
        road_scene,
        road_tris,
        tex_terrain_dir,
        flat_normal.as_ref(),
        is_snow_terrain,
    )?;
    let detail_normals_by_layer =
        if service_park_terrain.is_none() && input.donors.has_detail_normal_terrain() {
            emit_per_layer_terrain_detail_normals(&TerrainDetailNormalEmitCtx {
                wrcg_fs: input.wrcg_fs,
                stage_name: input.stage_name,
                env_ue_base: input.env_ue_base,
                tex_terrain_dir,
                terrain_layers: input.terrain_layers,
                tile_dominant_layers: &tile_dominant_layers,
                flat_normal: flat_normal.as_ref(),
                is_snow: is_snow_terrain,
            })?
        } else {
            BTreeMap::new()
        };
    let detail_normal = detail_normals_by_layer
        .values()
        .next()
        .cloned()
        .or_else(|| flat_normal.clone());
    Ok((
        StageTerrainSurfaceTextures {
            matte_orm,
            detail_normal,
            flat_normal,
            road_simple_mat: None,
            road_simple_v_scale: 1.0,
            road_simple_slots: Vec::new(),
            road_simple_slot_lumas: Vec::new(),
            dominant_road_mean_linear_rgb: None,
        },
        tile_dominant_layers,
        detail_normals_by_layer,
        is_snow_terrain,
        service_park_terrain,
    ))
}

/// Maximum resolution for shared `T_<Stage>TerrainDetailN*` and `T_<Stage>RoadSimple{B,N}*`.
const TERRAIN_DETAIL_NORMAL_MAX_DIM: u32 = 2048;
const ROAD_SIMPLE_TEXTURE_MAX_DIM: u32 = 2048;
const ROAD_GRAVEL_NOISY_NORMAL_MEAN_DEV: f32 = 30.0;
const ROAD_GRAVEL_NORMAL_ATTENUATION: f32 = 0.55;

fn mean_abs_normal_x_dev(rgba: &[u8]) -> f32 {
    let pixels = rgba.as_chunks::<4>().0;
    if pixels.is_empty() {
        return 0.0;
    }
    let sum: f64 = pixels
        .iter()
        .map(|px| f64::from((f32::from(px[0]) - 128.0).abs()))
        .sum();
    (sum / pixels.len() as f64) as f32
}

fn attenuate_noisy_gravel_normal_rgba8(rgba: &mut [u8], surface_class: RoadSurfaceClass) -> bool {
    if surface_class != RoadSurfaceClass::GravelOrDirt
        || mean_abs_normal_x_dev(rgba) <= ROAD_GRAVEL_NOISY_NORMAL_MEAN_DEV
    {
        return false;
    }
    for px in rgba.as_chunks_mut::<4>().0 {
        let nx = (128.0 + (f32::from(px[0]) - 128.0) * ROAD_GRAVEL_NORMAL_ATTENUATION)
            .round()
            .clamp(0.0, 255.0);
        let ny = (128.0 + (f32::from(px[1]) - 128.0) * ROAD_GRAVEL_NORMAL_ATTENUATION)
            .round()
            .clamp(0.0, 255.0);
        let tx = (nx - 128.0) / 127.5;
        let ty = (ny - 128.0) / 127.5;
        let tz = (1.0 - tx * tx - ty * ty).max(0.0).sqrt();
        px[0] = nx as u8;
        px[1] = ny as u8;
        px[2] = (tz * 127.5 + 127.5).round().clamp(0.0, 255.0) as u8;
        px[3] = 255;
    }
    true
}

/// Flatten baked curb-bevel tilts (`-34°..+69°` sideways spikes) along the outer `u < 0.13` and
/// `u > 0.87` strips of non-planar tarmac `RoadSimpleN` textures while leaving interior columns
/// `u ∈ [0.13, 0.87]` bit-identical and preserving fine asphalt micro-grain.
fn debevel_tarmac_road_normal_edges(rgba: &mut [u8], w: u32, h: u32) {
    let width = w as usize;
    let height = h as usize;
    if width == 0 || height == 0 || rgba.len() < width * height * 4 {
        return;
    }
    let inv_w = 1.0 / width as f32;
    let inv_h = 1.0 / height as f64;
    for x in 0..width {
        let u = (x as f32 + 0.5) * inv_w;
        let edge_dist = u.min(1.0 - u);
        if edge_dist >= 0.13 {
            continue;
        }
        let taper = 1.0 - smoothstep01((edge_dist - 0.085) / 0.045);
        let mut sum_nx = 0.0f64;
        let mut sum_ny = 0.0f64;
        for y in 0..height {
            let off = (y * width + x) * 4;
            sum_nx += (f64::from(rgba[off]) - 127.5) / 127.5;
            sum_ny += (f64::from(rgba[off + 1]) - 127.5) / 127.5;
        }
        let mean_nx = (sum_nx * inv_h) as f32;
        let mean_ny = (sum_ny * inv_h) as f32;
        let max_nx = 0.16 + (1.0 - taper) * 0.84;
        let max_ny = 0.24 + (1.0 - taper) * 0.76;
        for y in 0..height {
            let off = (y * width + x) * 4;
            let nx =
                (((f32::from(rgba[off]) - 127.5) / 127.5) - taper * mean_nx).clamp(-max_nx, max_nx);
            let ny = (((f32::from(rgba[off + 1]) - 127.5) / 127.5) - taper * mean_ny)
                .clamp(-max_ny, max_ny);
            let nz = (1.0 - (nx * nx + ny * ny).min(0.99)).sqrt();
            rgba[off] = (nx * 127.5 + 127.5).round().clamp(0.0, 255.0) as u8;
            rgba[off + 1] = (ny * 127.5 + 127.5).round().clamp(0.0, 255.0) as u8;
            rgba[off + 2] = (nz * 127.5 + 127.5).round().clamp(0.0, 255.0) as u8;
            rgba[off + 3] = 255;
        }
    }
}

fn write_road_simple_normal_asset(
    ctx: &RoadSimpleSlotEmitInput<'_>,
    obj_suffix: &str,
    attenuate_gravel: bool,
    rnw: u32,
    rnh: u32,
    rnrgba: &[u8],
) -> Result<(String, String)> {
    let n_obj = format!("T_{}RoadSimpleN{obj_suffix}", ctx.input.stage_name);
    let n_pkg = format!("{}/Textures/Road/{n_obj}", ctx.input.env_ue_base);
    let attenuate_gravel_now = attenuate_gravel
        && ctx.surface_class == RoadSurfaceClass::GravelOrDirt
        && mean_abs_normal_x_dev(rnrgba) > ROAD_GRAVEL_NOISY_NORMAL_MEAN_DEV;
    let debevel_tarmac_now =
        !ctx.is_planar_intersection && ctx.surface_class == RoadSurfaceClass::Tarmac;
    let owned = (attenuate_gravel_now || debevel_tarmac_now).then(|| {
        let mut buf = rnrgba.to_vec();
        if attenuate_gravel_now {
            attenuate_noisy_gravel_normal_rgba8(&mut buf, ctx.surface_class);
        }
        if debevel_tarmac_now {
            debevel_tarmac_road_normal_edges(&mut buf, rnw, rnh);
        }
        buf
    });
    let n_mips = build_bc5_normal_mip_chain(owned.as_deref().unwrap_or(rnrgba), rnw, rnh)?;
    Texture2DAsset::new(
        n_pkg.clone(),
        n_obj.clone(),
        PixelFormat::Bc5,
        rnw as i32,
        rnh as i32,
        false,
        n_mips,
    )
    .write_to_files(&ctx.tex_road_dir.join(format!("{n_obj}.uasset")))?;
    Ok((n_pkg, n_obj))
}

const ROAD_SIMPLE_ORM_MAX_DIM: u32 = 1024;
const ROAD_ORM_ROUGH_MIN: u8 = 184;
const ROAD_ORM_ROUGH_MAX: u8 = 250;
const ROAD_GRAVEL_ORM_ROUGH_MIN: u8 = 237;
const ROAD_GRAVEL_ORM_ROUGH_MAX: u8 = 245;
const ROAD_TARMAC_ORM_ROUGH_MIN: u8 = 224;
const ROAD_TARMAC_ORM_ROUGH_MAX: u8 = 235;

fn road_simple_specular(surface_class: RoadSurfaceClass) -> f32 {
    match surface_class {
        RoadSurfaceClass::GravelOrDirt => 0.08,
        RoadSurfaceClass::Tarmac => 0.22,
        RoadSurfaceClass::Snow => 0.25,
    }
}

fn road_orm_roughness_bounds(surface_class: RoadSurfaceClass) -> (u8, u8) {
    match surface_class {
        RoadSurfaceClass::GravelOrDirt => (ROAD_GRAVEL_ORM_ROUGH_MIN, ROAD_GRAVEL_ORM_ROUGH_MAX),
        RoadSurfaceClass::Tarmac => (ROAD_TARMAC_ORM_ROUGH_MIN, ROAD_TARMAC_ORM_ROUGH_MAX),
        RoadSurfaceClass::Snow => (ROAD_ORM_ROUGH_MIN, ROAD_ORM_ROUGH_MAX),
    }
}

const ROAD_ORM_AO_MIN_SOFT: u8 = 185;
const ROAD_ORM_AO_MIN_TARMAC: u8 = 150;

fn road_orm_ao_floor(surface_class: RoadSurfaceClass) -> u8 {
    match surface_class {
        RoadSurfaceClass::GravelOrDirt | RoadSurfaceClass::Snow => ROAD_ORM_AO_MIN_SOFT,
        RoadSurfaceClass::Tarmac => ROAD_ORM_AO_MIN_TARMAC,
    }
}

fn clamp_road_orm_rgba8_for_surface(rgba: &mut [u8], surface_class: RoadSurfaceClass) {
    let (rough_min, rough_max) = road_orm_roughness_bounds(surface_class);
    let ao_min = u32::from(road_orm_ao_floor(surface_class));
    let ao_span = 255 - ao_min;
    for px in rgba.as_chunks_mut::<4>().0 {
        // Lift micro-AO linearly into [185..255] (gravel/dirt/snow) or [150..255] (tarmac) so
        // pebble crevices never crush pitch-black (`min R = 0/255`), matching terrain's [190..255].
        px[0] = (ao_min + (u32::from(px[0]) * ao_span + 127) / 255) as u8;
        px[1] = px[1].clamp(rough_min, rough_max);
        px[2] = 0;
        px[3] = 255;
    }
}

fn decode_clamped_road_orm_rgba(
    input: &ExtractedTerrainCookInput<'_>,
    pkgs: Option<&wrcg_formats::pkg::PkgCollection>,
    surface_class: RoadSurfaceClass,
    ior_uri: Option<&str>,
) -> Option<(u32, u32, Vec<u8>)> {
    let uri = ior_uri.filter(|u| !u.trim().is_empty())?;
    let raw = input.wrcg_fs.read_bytes_with_pkg(uri, pkgs).ok()?;
    let ptx = read_ptx(&raw).ok()?;
    let m0 = ptx.mips.first()?;
    let rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data).ok()?;
    let stem = Path::new(uri)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Road");
    let surface = SurfaceClass::classify(stem, "");
    let mut orm_rgba =
        transcode_ior_to_orm_rgba_with_hint(&rgba, surface, IorChannelLayout::KtAoRoughMetal, stem)
            .ok()?;
    clamp_road_orm_rgba8_for_surface(&mut orm_rgba, surface_class);
    Some((m0.width, m0.height, orm_rgba))
}

type CookedTextureAssetWithRgba = (Option<(String, String)>, Option<(u32, u32, Vec<u8>)>);

fn write_road_simple_orm_asset(
    input: &ExtractedTerrainCookInput<'_>,
    pkgs: Option<&wrcg_formats::pkg::PkgCollection>,
    tex_road_dir: &Path,
    obj_suffix: &str,
    surface_class: RoadSurfaceClass,
    ior_uri: Option<&str>,
    v_scale: f32,
) -> Result<CookedTextureAssetWithRgba> {
    let Some((orig_w, orig_h, orm_rgba)) =
        decode_clamped_road_orm_rgba(input, pkgs, surface_class, ior_uri)
    else {
        return Ok((None, None));
    };
    let (cw, ch, capped) =
        downsample_rgba8_to_max_dim(orm_rgba, orig_w, orig_h, ROAD_SIMPLE_ORM_MAX_DIM);
    let (out_w, out_h, final_rgba) = if (v_scale - 0.5).abs() < 1e-3 {
        let (hw, hh, half) =
            downsample_rgba8_to_max_dim(capped.clone(), cw, ch, ROAD_SIMPLE_ORM_MAX_DIM / 2);
        let stitched = stitch_road_simple_single_variant_bands(&half, hw, hh);
        (hw, hh * 2, stitched)
    } else {
        (cw, ch, capped.clone())
    };
    let mips = build_bc1_mip_chain(&final_rgba, out_w, out_h)?;
    let l_obj = format!("T_{}RoadSimpleL{obj_suffix}", input.stage_name);
    let l_pkg = format!("{}/Textures/Road/{l_obj}", input.env_ue_base);
    write_orm_texture_asset(l_pkg.clone(), &l_obj, out_w, out_h, mips, tex_road_dir)?;
    Ok((Some((l_pkg, l_obj)), Some((cw, ch, capped))))
}

/// Compute the mean linear RGB of a stage's `.PWS` macro albedo tiles (skipping near-black
/// void/border texels) for gravel road chroma harmonization.
pub(crate) fn compute_stage_pws_terrain_mean_linear_rgb(
    terrain: &ExtractedTerrain,
) -> Option<[f32; 3]> {
    if terrain.macro_color_tiles.is_empty() {
        return None;
    }
    let dim = PWS_COLOR_DIM as u32;
    let mut sum = [0.0f64; 3];
    let mut count = 0u64;
    for tile in &terrain.macro_color_tiles {
        let Ok(rgba) = decode_surface_rgba8(PtxFormat::Bc1, dim, dim, &tile.color_bc1) else {
            continue;
        };
        for px in rgba.as_chunks::<4>().0 {
            let r = srgb_to_linear(f32::from(px[0]) / 255.0);
            let g = srgb_to_linear(f32::from(px[1]) / 255.0);
            let b = srgb_to_linear(f32::from(px[2]) / 255.0);
            if linear_luma(r, g, b) <= DIFFUSE_LUMA_BLACK_EPS {
                continue;
            }
            sum[0] += f64::from(r);
            sum[1] += f64::from(g);
            sum[2] += f64::from(b);
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let inv = 1.0 / count as f64;
    Some([
        (sum[0] * inv) as f32,
        (sum[1] * inv) as f32,
        (sum[2] * inv) as f32,
    ])
}

struct RoadSimpleSlotEmitInput<'a> {
    input: &'a ExtractedTerrainCookInput<'a>,
    pkgs: Option<&'a wrcg_formats::pkg::PkgCollection>,
    tex_road_dir: &'a Path,
    mat_road_dir: &'a Path,
    slot_idx: usize,
    is_planar_intersection: bool,
    diffuse_uri: &'a str,
    ior_uri: Option<&'a str>,
    tire_map_rgba: Option<crate::road_bake::RoadTireMapRgba<'a>>,
    surface_class: RoadSurfaceClass,
    variant: crate::road_bake::RoadSimpleVariantRgba<'a>,
    surface_textures: &'a StageTerrainSurfaceTextures,
    terrain_mean_linear_rgb: Option<[f32; 3]>,
    roadside_mean_linear_rgb: Option<[f32; 3]>,
}

fn populate_stage_road_simple_slots(
    input: &ExtractedTerrainCookInput<'_>,
    road_scene: &RoadBakeScene,
    surface_textures: &mut StageTerrainSurfaceTextures,
    mat_counter: &AtomicUsize,
    roadside_mean_linear_rgb: Option<[f32; 3]>,
    emit_gravel_planar_slot: bool,
) -> Result<f32> {
    surface_textures.dominant_road_mean_linear_rgb = road_scene
        .dominant_road_diffuse_rgba()
        .and_then(|(_, _, rgba)| compute_rgba_mean_linear_rgb(rgba));
    let (road_slots, road_slot_lumas) = emit_stage_road_simple_materials(
        input,
        road_scene,
        surface_textures,
        roadside_mean_linear_rgb,
        emit_gravel_planar_slot,
    )?;
    if let Some(first_slot) = road_slots.first() {
        surface_textures.road_simple_mat = Some(first_slot.material_ref.clone());
        surface_textures.road_simple_v_scale = first_slot.v_scale;
        mat_counter.fetch_add(road_slots.len(), Ordering::Relaxed);
    }
    surface_textures.road_simple_slots = road_slots;
    surface_textures.road_simple_slot_lumas = road_slot_lumas;
    Ok(crate::road_bake::TERRAIN_GLOBAL_COLOR_INTENSITY)
}

struct PreparedRoadDiffuseStrip {
    b_pkg: String,
    b_obj: String,
    diff_dims: (u32, u32),
    diff_rgba: Vec<u8>,
    nrm_override: Option<(u32, u32, Vec<u8>)>,
    v_scale: f32,
}

fn preserve_asphalt_grass_moss_olive(rgba: &mut [u8], diffuse_uri: &str) {
    let up = diffuse_uri.to_ascii_uppercase();
    if !(up.contains("ASPHALT") && up.contains("GRASS")) {
        return;
    }
    for px in rgba.as_chunks_mut::<4>().0 {
        if px[1] > px[2] && px[0] > px[2] {
            let r = (srgb_to_linear(f32::from(px[0]) / 255.0) * 0.90).clamp(0.0, 1.0);
            let g = (srgb_to_linear(f32::from(px[1]) / 255.0) * 1.03).clamp(0.0, 1.0);
            px[0] = (linear_to_srgb(r) * 255.0).round() as u8;
            px[1] = (linear_to_srgb(g) * 255.0).round() as u8;
        }
    }
}

fn write_planar_road_simple_orm_asset(
    input: &ExtractedTerrainCookInput<'_>,
    tex_road_dir: &Path,
    obj_suffix: &str,
    surface_class: RoadSurfaceClass,
) -> Result<(String, String)> {
    let l_obj = format!("T_{}RoadSimpleL{obj_suffix}", input.stage_name);
    let l_pkg = format!("{}/Textures/Road/{l_obj}", input.env_ue_base);
    let rough_byte = match surface_class {
        RoadSurfaceClass::GravelOrDirt => 240u8,
        RoadSurfaceClass::Tarmac | RoadSurfaceClass::Snow => 235u8,
    };
    let rgba = [255u8, rough_byte, 0, 255].repeat(16 * 16);
    let mips = build_bc1_mip_chain(&rgba, 16, 16)?;
    write_orm_texture_asset(l_pkg.clone(), &l_obj, 16, 16, mips, tex_road_dir)?;
    Ok((l_pkg, l_obj))
}

const MASKED_ROAD_EDGE_BAND_GRAVEL: f32 = 0.095;
const MASKED_ROAD_EDGE_BAND_SNOW: f32 = 0.135;
const MASKED_ROAD_EDGE_RGB_FEATHER_U: f32 = 0.095;
const MASKED_ROAD_EDGE_RGB_FEATHER_STRENGTH: f32 = 0.45;

fn tileable_edge_hash(ix: u32, iy: u32, seed: u32) -> f32 {
    let mut h = ix.wrapping_mul(0x9E37_79B9)
        ^ iy.wrapping_mul(0x85EB_CA6B)
        ^ seed.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn periodic_edge_noise_2d(
    u_norm: f32,
    v_norm: f32,
    period_u: u32,
    period_v: u32,
    seed: u32,
) -> f32 {
    let xf = u_norm * period_u as f32;
    let yf = v_norm * period_v as f32;
    let ix0 = xf.floor().max(0.0) as u32;
    let ix1 = ix0 + 1;
    let fx = xf - xf.floor();
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let iy_raw = yf.floor() as i32;
    let fy = yf - yf.floor();
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let pv = period_v.max(1);
    let iy0 = iy_raw.rem_euclid(pv as i32) as u32;
    let iy1 = (iy0 + 1) % pv;
    let n00 = tileable_edge_hash(ix0, iy0, seed);
    let n10 = tileable_edge_hash(ix1, iy0, seed);
    let n01 = tileable_edge_hash(ix0, iy1, seed);
    let n11 = tileable_edge_hash(ix1, iy1, seed);
    let top = n00 + (n10 - n00) * sx;
    let bot = n01 + (n11 - n01) * sx;
    top + (bot - top) * sy
}

fn compute_edge_side_local_mean_luma(
    rgba: &[u8],
    w: usize,
    h: usize,
    edge_band: f32,
    right_side: bool,
) -> Vec<f32> {
    let mut row_means = vec![0.0f32; h];
    for (y, mean_out) in row_means.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        let mut count = 0u32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let on_side = if right_side { u >= 0.5 } else { u < 0.5 };
            if on_side && u.min(1.0 - u) < edge_band {
                let px = &rgba[(y * w + x) * 4..][..4];
                sum += f64::from(linear_luma(
                    srgb_to_linear(f32::from(px[0]) / 255.0),
                    srgb_to_linear(f32::from(px[1]) / 255.0),
                    srgb_to_linear(f32::from(px[2]) / 255.0),
                ));
                count += 1;
            }
        }
        if count > 0 {
            *mean_out = (sum / f64::from(count)) as f32;
        }
    }
    let window_r = (h / 16).max(4) as isize;
    let mut smoothed = vec![0.0f32; h];
    let hi = h as isize;
    for (y, out) in smoothed.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        let mut count = 0u32;
        for dy in -window_r..=window_r {
            let sy = (y as isize + dy).rem_euclid(hi) as usize;
            sum += row_means[sy];
            count += 1;
        }
        *out = sum / count as f32;
    }
    smoothed
}

fn apply_organic_road_edge_alpha_mask(
    rgba: &mut [u8],
    w: u32,
    h: u32,
    surface_class: RoadSurfaceClass,
    slot_idx: usize,
    shoulder_linear_rgb: Option<[f32; 3]>,
) {
    let edge_band = match surface_class {
        RoadSurfaceClass::GravelOrDirt => MASKED_ROAD_EDGE_BAND_GRAVEL,
        RoadSurfaceClass::Snow => MASKED_ROAD_EDGE_BAND_SNOW,
        RoadSurfaceClass::Tarmac => return,
    };
    let wu = w as usize;
    let hu = h as usize;
    if wu == 0 || hu == 0 || rgba.len() < wu * hu * 4 {
        return;
    }
    let left_mean = compute_edge_side_local_mean_luma(rgba, wu, hu, edge_band, false);
    let right_mean = compute_edge_side_local_mean_luma(rgba, wu, hu, edge_band, true);
    let slot_hash = (slot_idx as u32).wrapping_mul(0x85EB_CA6B)
        ^ (slot_idx as u32).rotate_left(13).wrapping_mul(0xC2B2_AE35);
    let valid_shoulder = (surface_class == RoadSurfaceClass::GravelOrDirt)
        .then_some(shoulder_linear_rgb)
        .flatten()
        .and_then(|rgb| {
            let l = linear_luma(rgb[0], rgb[1], rgb[2]);
            (rgb.iter().all(|c| c.is_finite() && *c >= 0.0) && l > 1e-5).then_some((rgb, l))
        });
    for y in 0..hu {
        let v_norm = (y as f32 + 0.5) / hu as f32;
        for x in 0..wu {
            let px = &mut rgba[(y * wu + x) * 4..][..4];
            if x < 2 || x + 2 >= wu {
                px[3] = 0;
                continue;
            }
            let u = (x as f32 + 0.5) / wu as f32;
            let edge_dist = u.min(1.0 - u);
            if edge_dist >= edge_band {
                px[3] = 255;
                continue;
            }
            let t = edge_dist / edge_band;
            let (side_seed, local_mean) = if u < 0.5 {
                (0x1357_9BDFu32 ^ slot_hash, left_mean[y])
            } else {
                (0x2468_ACE1u32 ^ slot_hash, right_mean[y])
            };
            let n_macro = periodic_edge_noise_2d(t, v_norm, 1, 5, side_seed);
            let n_mid = periodic_edge_noise_2d(t, v_norm, 2, 11, side_seed ^ 0x517C_C1B7);
            let n_fine = periodic_edge_noise_2d(t, v_norm, 4, 37, side_seed ^ 0x9E37_79B9);
            // Phase-modulated integer-V gravel lobes guarantee every 4 m foreground spans
            // multiple organic scallops with zero flat noise plateaus and exact V-wrap parity.
            let phase1 = tileable_edge_hash(0, 1, side_seed ^ 0x6A09_E667);
            let phase2 = tileable_edge_hash(1, 0, side_seed ^ 0xBB67_AE85);
            let lobe = (std::f32::consts::TAU * (11.0 * v_norm + phase1 + 0.18 * n_macro)).sin()
                * 0.14
                + (std::f32::consts::TAU * (19.0 * v_norm + phase2 + 0.30 * n_macro)).sin() * 0.09;
            let lin = [
                srgb_to_linear(f32::from(px[0]) / 255.0),
                srgb_to_linear(f32::from(px[1]) / 255.0),
                srgb_to_linear(f32::from(px[2]) / 255.0),
            ];
            let luma_px = linear_luma(lin[0], lin[1], lin[2]);
            let pebble_bias = ((luma_px - local_mean) * 0.45).clamp(-0.12, 0.14);
            let wobble = (n_macro * 0.08 + n_mid * 0.10 + lobe + n_fine * 0.08).clamp(-0.28, 0.28);
            let field = t * 0.90 - 0.02 + wobble + pebble_bias;
            if let Some(([sr, sg, sb], sl)) = valid_shoulder
                && edge_dist < MASKED_ROAD_EDGE_RGB_FEATHER_U
                && local_mean > 1e-5
            {
                let clamped_luma = sl.clamp(0.55 * local_mean, 1.30 * local_mean);
                let scale = clamped_luma / sl;
                let target = [
                    (sr * scale).clamp(0.0, 1.0),
                    (sg * scale).clamp(0.0, 1.0),
                    (sb * scale).clamp(0.0, 1.0),
                ];
                let blend = MASKED_ROAD_EDGE_RGB_FEATHER_STRENGTH
                    * (1.0 - smoothstep01(edge_dist / MASKED_ROAD_EDGE_RGB_FEATHER_U));
                for c in 0..3 {
                    let out_lin = (lin[c] * (1.0 - blend) + target[c] * blend).clamp(0.0, 1.0);
                    px[c] = (linear_to_srgb(out_lin) * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
            px[3] = (field.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
}

const DARK_SNOW_ROAD_DITHER_MAX_LUMA: f32 = 110.0;

fn build_rgba_bc3_mip_chain(
    rgba: &[u8],
    width: u32,
    height: u32,
    dither_alpha: bool,
) -> Result<Vec<Texture2DMip>> {
    let mip0_data = encode_bc3_mip_rgba(rgba, width, height, dither_alpha)?;
    let mut mips = vec![Texture2DMip {
        size_x: width as i32,
        size_y: height as i32,
        size_z: 1,
        data: mip0_data,
        storage: MipStorage::Inline,
    }];
    append_rgba_bc3_tail_mips(width, height, rgba.to_vec(), dither_alpha, &mut mips)?;
    Ok(mips)
}

fn is_masked_road_simple_slot(ctx: &RoadSimpleSlotEmitInput<'_>) -> bool {
    !ctx.is_planar_intersection
        && matches!(
            ctx.surface_class,
            RoadSurfaceClass::GravelOrDirt | RoadSurfaceClass::Snow
        )
}

fn uses_masked_road_surface_donor(ctx: &RoadSimpleSlotEmitInput<'_>) -> bool {
    is_masked_road_simple_slot(ctx)
        || (ctx.is_planar_intersection && ctx.surface_class == RoadSurfaceClass::GravelOrDirt)
}

type RoadSimpleDiffusePixels = (u32, u32, Vec<u8>, Option<(u32, u32, Vec<u8>)>, f32);

fn resolve_road_simple_diffuse_pixels(
    ctx: &RoadSimpleSlotEmitInput<'_>,
) -> RoadSimpleDiffusePixels {
    let variant = ctx.variant;
    let detiled = if ctx.is_planar_intersection {
        crate::road_bake::build_detiled_planar_road_simple_strip_for_surface_with_tire_map(
            &[variant],
            ROAD_SIMPLE_TEXTURE_MAX_DIM,
            ctx.surface_class,
            ctx.diffuse_uri,
            ctx.tire_map_rgba,
        )
    } else {
        crate::road_bake::build_detiled_road_simple_strip_for_surface_with_tire_map(
            &[variant],
            ROAD_SIMPLE_TEXTURE_MAX_DIM,
            ctx.surface_class,
            ctx.diffuse_uri,
            ctx.tire_map_rgba,
        )
    };
    if let Some(strip) = detiled {
        (
            strip.width,
            strip.height,
            strip.diffuse_rgba,
            strip.normal_rgba.map(|n| (strip.width, strip.height, n)),
            strip.v_scale,
        )
    } else {
        let (bw, bh, brgba) = downsample_rgba8_to_max_dim(
            variant.diffuse_rgba.to_vec(),
            variant.width,
            variant.height,
            ROAD_SIMPLE_TEXTURE_MAX_DIM,
        );
        (bw, bh, brgba, None, 1.0)
    }
}

fn write_road_simple_diffuse_strip(
    ctx: &RoadSimpleSlotEmitInput<'_>,
    obj_suffix: &str,
) -> Result<PreparedRoadDiffuseStrip> {
    let input = ctx.input;
    let (bw, bh, mut brgba, nrm_override, v_scale) = resolve_road_simple_diffuse_pixels(ctx);
    if ctx.surface_class == RoadSurfaceClass::GravelOrDirt
        && crate::road_bake::GRAVEL_ROAD_CHROMA_HARMONIZE_STRENGTH > 0.0
        && let Some(mean_rgb) = ctx.terrain_mean_linear_rgb
    {
        crate::road_bake::harmonize_gravel_road_with_terrain_chroma(
            &mut brgba,
            mean_rgb,
            crate::road_bake::GRAVEL_ROAD_CHROMA_HARMONIZE_STRENGTH,
        );
    }
    preserve_asphalt_grass_moss_olive(&mut brgba, ctx.diffuse_uri);
    let is_masked = is_masked_road_simple_slot(ctx);
    let uses_masked_donor = uses_masked_road_surface_donor(ctx);
    if is_masked {
        let shoulder_rgb = if ctx.surface_class == RoadSurfaceClass::GravelOrDirt {
            ctx.roadside_mean_linear_rgb.or(ctx.terrain_mean_linear_rgb)
        } else {
            ctx.terrain_mean_linear_rgb
        };
        apply_organic_road_edge_alpha_mask(
            &mut brgba,
            bw,
            bh,
            ctx.surface_class,
            ctx.slot_idx,
            shoulder_rgb,
        );
    } else if uses_masked_donor {
        // Keep `GravelOrDirt` `RoadSimplePlanar` solid opaque under `M_MasterMaskedSurfaces`.
        for px in brgba.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
    }
    let b_obj = format!("T_{}RoadSimpleB{obj_suffix}", input.stage_name);
    let b_pkg = format!("{}/Textures/Road/{b_obj}", input.env_ue_base);
    let dither_alpha = is_masked
        && (ctx.surface_class == RoadSurfaceClass::GravelOrDirt
            || (ctx.surface_class == RoadSurfaceClass::Snow
                && compute_road_interior_mean_srgb_luma(&brgba, bw, bh)
                    < DARK_SNOW_ROAD_DITHER_MAX_LUMA));
    let (b_fmt, b_mips) = if uses_masked_donor {
        (
            PixelFormat::Dxt5,
            build_rgba_bc3_mip_chain(&brgba, bw, bh, dither_alpha)?,
        )
    } else {
        (PixelFormat::Dxt1, build_bc1_mip_chain(&brgba, bw, bh)?)
    };
    Texture2DAsset::new(
        b_pkg.clone(),
        b_obj.clone(),
        b_fmt,
        bw as i32,
        bh as i32,
        true,
        b_mips,
    )
    .write_to_files(&ctx.tex_road_dir.join(format!("{b_obj}.uasset")))?;
    Ok(PreparedRoadDiffuseStrip {
        b_pkg,
        b_obj,
        diff_dims: (bw, bh),
        diff_rgba: brgba,
        nrm_override,
        v_scale,
    })
}

fn resolve_road_simple_normal_asset(
    ctx: &RoadSimpleSlotEmitInput<'_>,
    obj_suffix: &str,
    nrm_override: Option<(u32, u32, Vec<u8>)>,
) -> Result<CookedTextureAssetWithRgba> {
    if let Some((rnw, rnh, rnrgba)) = nrm_override {
        // `road_bake` already attenuated noisy gravel normals once on `strip.normal_rgba`.
        let pair = write_road_simple_normal_asset(ctx, obj_suffix, false, rnw, rnh, &rnrgba)?;
        return Ok((Some(pair), Some((rnw, rnh, rnrgba))));
    }
    if ctx.is_planar_intersection {
        // Never fall back to raw un-cropped road normals that carry curb-bevel edge spikes.
        return Ok((ctx.surface_textures.flat_normal.clone(), None));
    }
    if let Some((nw, nh, nrgba)) = ctx.variant.normal_rgba {
        let (rnw, rnh, mut rnrgba) =
            downsample_normal_rgba8_to_max_dim(nrgba.to_vec(), nw, nh, ROAD_SIMPLE_TEXTURE_MAX_DIM);
        let pair = write_road_simple_normal_asset(ctx, obj_suffix, true, rnw, rnh, &rnrgba)?;
        attenuate_noisy_gravel_normal_rgba8(&mut rnrgba, ctx.surface_class);
        return Ok((Some(pair), Some((rnw, rnh, rnrgba))));
    }
    Ok((ctx.surface_textures.flat_normal.clone(), None))
}

fn write_planar_cropped_road_simple_orm_asset(
    ctx: &RoadSimpleSlotEmitInput<'_>,
    obj_suffix: &str,
) -> Result<Option<(String, String)>> {
    let Some((orig_w, orig_h, orm_rgba)) =
        decode_clamped_road_orm_rgba(ctx.input, ctx.pkgs, ctx.surface_class, ctx.ior_uri)
    else {
        return Ok(None);
    };
    let Some((out_w, out_h, mut stitched)) =
        build_planar_road_simple_orm_strip(orig_w, orig_h, &orm_rgba, ROAD_SIMPLE_ORM_MAX_DIM)
    else {
        return Ok(None);
    };
    let (rough_min, rough_max) = road_orm_roughness_bounds(ctx.surface_class);
    let ao_min = road_orm_ao_floor(ctx.surface_class);
    for px in stitched.as_chunks_mut::<4>().0 {
        px[0] = px[0].max(ao_min);
        px[1] = px[1].clamp(rough_min, rough_max);
        px[2] = 0;
        px[3] = 255;
    }
    let mips = build_bc1_mip_chain(&stitched, out_w, out_h)?;
    let l_obj = format!("T_{}RoadSimpleL{obj_suffix}", ctx.input.stage_name);
    let l_pkg = format!("{}/Textures/Road/{l_obj}", ctx.input.env_ue_base);
    write_orm_texture_asset(l_pkg.clone(), &l_obj, out_w, out_h, mips, ctx.tex_road_dir)?;
    Ok(Some((l_pkg, l_obj)))
}

fn resolve_road_simple_orm_asset(
    ctx: &RoadSimpleSlotEmitInput<'_>,
    obj_suffix: &str,
    v_scale: f32,
) -> Result<CookedTextureAssetWithRgba> {
    if ctx.is_planar_intersection {
        if let Some(pair) = write_planar_cropped_road_simple_orm_asset(ctx, obj_suffix)? {
            return Ok((Some(pair), None));
        }
        return Ok((
            Some(write_planar_road_simple_orm_asset(
                ctx.input,
                ctx.tex_road_dir,
                obj_suffix,
                ctx.surface_class,
            )?),
            None,
        ));
    }
    let (pair_opt, raw_orm) = write_road_simple_orm_asset(
        ctx.input,
        ctx.pkgs,
        ctx.tex_road_dir,
        obj_suffix,
        ctx.surface_class,
        ctx.ior_uri,
        v_scale,
    )?;
    if let Some(pair) = pair_opt {
        return Ok((Some(pair), raw_orm));
    }
    if ctx.surface_class == RoadSurfaceClass::GravelOrDirt {
        return Ok((
            Some(write_planar_road_simple_orm_asset(
                ctx.input,
                ctx.tex_road_dir,
                obj_suffix,
                ctx.surface_class,
            )?),
            None,
        ));
    }
    Ok((ctx.surface_textures.matte_orm.clone(), None))
}

#[derive(Clone, Copy, Debug)]
struct RoadBlendSurfaceParams {
    outer_road_w: f32,
    extend_m: f32,
    layer_size_m: f32,
    splat_blur_sigma_m: f32,
    shoulder_falloff_exp: f32,
}

fn road_blend_surface_params(surface_class: RoadSurfaceClass) -> RoadBlendSurfaceParams {
    match surface_class {
        RoadSurfaceClass::GravelOrDirt => RoadBlendSurfaceParams {
            outer_road_w: 0.42,
            extend_m: 1.60,
            layer_size_m: 2.2,
            splat_blur_sigma_m: 1.2,
            shoulder_falloff_exp: 1.85,
        },
        RoadSurfaceClass::Snow => RoadBlendSurfaceParams {
            outer_road_w: 0.50,
            extend_m: 2.20,
            layer_size_m: 2.5,
            splat_blur_sigma_m: 1.6,
            shoulder_falloff_exp: 1.85,
        },
        RoadSurfaceClass::Tarmac => RoadBlendSurfaceParams {
            outer_road_w: 0.06,
            extend_m: 0.22,
            layer_size_m: 2.8,
            splat_blur_sigma_m: 1.2,
            shoulder_falloff_exp: 2.80,
        },
    }
}

const BRIGHT_CONCRETE_SLAB_MIN_SRGB_LUMA: f32 = 72.0;
const ROAD_BLEND_EDGE_INTERIOR_MAX_LUMA_DIFF: f32 = 18.0;

fn compute_road_interior_mean_srgb_luma(rgba: &[u8], width: u32, height: u32) -> f32 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return 0.0;
    }
    let x0 = w / 4;
    let x1 = x0 + (w / 2).max(1);
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in 0..h {
        let row = &rgba[y * w * 4..(y + 1) * w * 4];
        for x in x0..x1.min(w) {
            let px = &row[x * 4..][..4];
            sum +=
                0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

fn compute_road_outer_edge_mean_srgb_luma(rgba: &[u8], width: u32, height: u32) -> f32 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return 0.0;
    }
    let inv_w = 1.0 / w as f32;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in 0..h {
        let row = &rgba[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            let u = (x as f32 + 0.5) * inv_w;
            if !(0.04..=0.12).contains(&u.min(1.0 - u)) {
                continue;
            }
            let px = &row[x * 4..][..4];
            sum +=
                0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

fn should_skip_road_blend_for_tarmac(
    diffuse_uri: &str,
    interior_luma: f32,
    outer_edge_luma: f32,
) -> bool {
    let upper = diffuse_uri.to_ascii_uppercase();
    (outer_edge_luma - interior_luma) > ROAD_BLEND_EDGE_INTERIOR_MAX_LUMA_DIFF
        || ((upper.contains("PANZERPLATTE")
            || upper.contains("CONCRETE")
            || upper.contains("SLAB")
            || upper.contains("TARMAC"))
            && interior_luma >= BRIGHT_CONCRETE_SLAB_MIN_SRGB_LUMA)
}

const ROAD_BLEND_DIFF_DIM: u32 = 512;
const ROAD_BLEND_NOISE_AMP: f32 = 0.22;
const ROAD_BLEND_MAX_LUMA_DIFF: f32 = 15.0;
const ROAD_BLEND_MISMATCH_PAD_M: f32 = 2.20;

struct CookedRoadSimpleSlot {
    slot: RoadSimpleCookedSlot,
    interior_mean_srgb_luma: f32,
}

#[derive(Clone)]
struct TileRoadBlendChoice {
    slot_idx: usize,
    layer: TerrainPbrLayerSpec,
    params: RoadBlendSurfaceParams,
    mean_srgb_luma: f32,
}

/// Crop a stripe-free interior square from a road diffuse/normal strip and make it 100% seamless
/// along both axes via half-shifted cosine-border blending (re-normalizing normal vectors).
fn make_tileable_road_blend_patch(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    out_dim: u32,
    is_normal: bool,
) -> Vec<u8> {
    let sw = src_w.max(1) as usize;
    let sh = src_h.max(1) as usize;
    let d = out_dim.max(4) as usize;
    let x0 = sw / 4;
    let cw = (sw / 2).max(1);
    let ch = cw.min(sh).max(1);
    let y0 = (sh.saturating_sub(ch)) / 2;
    let mut base = vec![0u8; d * d * 4];
    for y in 0..d {
        let sy = (y0 + y * ch / d).min(sh - 1);
        for x in 0..d {
            let sx = (x0 + x * cw / d).min(sw - 1);
            let s = &src_rgba[(sy * sw + sx) * 4..][..4];
            let dst = &mut base[(y * d + x) * 4..][..4];
            dst.copy_from_slice(s);
        }
    }
    let border = (d / 6).max(2);
    let half = d / 2;
    let mut out = vec![0u8; d * d * 4];
    let edge_weight = |coord: usize| -> f32 {
        let dist = coord.min(d - 1 - coord);
        if dist >= border {
            0.0
        } else {
            let t = dist as f32 / border as f32;
            f32::midpoint(1.0, (std::f32::consts::PI * t).cos())
        }
    };
    for y in 0..d {
        let wy = edge_weight(y);
        for x in 0..d {
            let wx = edge_weight(x);
            let w = wx.max(wy);
            let a = &base[(y * d + x) * 4..][..4];
            let b = &base[(((y + half) % d) * d + ((x + half) % d)) * 4..][..4];
            let dst = &mut out[(y * d + x) * 4..][..4];
            if is_normal {
                let nx = (f32::from(a[0]) * (1.0 - w) + f32::from(b[0]) * w - 127.5) / 127.5;
                let ny = (f32::from(a[1]) * (1.0 - w) + f32::from(b[1]) * w - 127.5) / 127.5;
                let nz = (f32::from(a[2]) * (1.0 - w) + f32::from(b[2]) * w - 127.5) / 127.5;
                let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
                dst[0] = ((nx / len) * 127.5 + 127.5).round().clamp(0.0, 255.0) as u8;
                dst[1] = ((ny / len) * 127.5 + 127.5).round().clamp(0.0, 255.0) as u8;
                dst[2] = ((nz / len) * 127.5 + 127.5).round().clamp(0.0, 255.0) as u8;
                dst[3] = 255;
            } else {
                for ch in 0..3 {
                    dst[ch] = (f32::from(a[ch]) * (1.0 - w) + f32::from(b[ch]) * w)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
                dst[3] = 255;
            }
        }
    }
    out
}

/// Build packed ORM + centered heightmap (`R = AO`, `G = Roughness`, `B = height`) for
/// `M_ServiceParkTerrain` `Material4 = RoadSurface`. Gravel/dirt and snow sit proud (`148 ± 34`),
/// while tarmac centers at `118` (`[84, 158]`) so terrain pebbles/soil break naturally through
/// the bitumen edge during `MF_HeightBlendMaterialAttributes`.
fn build_road_blend_orm_rgba(
    diff_rgba: &[u8],
    diff_dim: u32,
    nrm_rgba_opt: Option<&[u8]>,
    ior_orm_opt: Option<&(u32, u32, Vec<u8>)>,
    surface_class: RoadSurfaceClass,
) -> (u32, Vec<u8>) {
    let dim = SERVICE_PARK_ORM_DIM;
    let dim_u = dim as usize;
    let d_u = diff_dim.max(1) as usize;
    let ao_min = f32::from(road_orm_ao_floor(surface_class));
    let (rough_min, rough_max) = road_orm_roughness_bounds(surface_class);
    let default_rough = match surface_class {
        RoadSurfaceClass::GravelOrDirt => 241u8,
        RoadSurfaceClass::Tarmac => 230u8,
        RoadSurfaceClass::Snow => 235u8,
    };
    let mut lumas = vec![0.0f32; dim_u * dim_u];
    let mut luma_sum = 0.0f64;
    let mut nz_vals = vec![1.0f32; dim_u * dim_u];
    let mut nz_sum = 0.0f64;
    for y in 0..dim_u {
        let sy = (y * d_u / dim_u).min(d_u - 1);
        for x in 0..dim_u {
            let sx = (x * d_u / dim_u).min(d_u - 1);
            let px = &diff_rgba[(sy * d_u + sx) * 4..][..4];
            let l = linear_luma(
                srgb_to_linear(f32::from(px[0]) / 255.0),
                srgb_to_linear(f32::from(px[1]) / 255.0),
                srgb_to_linear(f32::from(px[2]) / 255.0),
            );
            lumas[y * dim_u + x] = l;
            luma_sum += f64::from(l);
            if let Some(nrm) = nrm_rgba_opt {
                let npx = &nrm[(sy * d_u + sx) * 4..][..4];
                let nz = ((f32::from(npx[2]) - 127.5) / 127.5).clamp(0.0, 1.0);
                nz_vals[y * dim_u + x] = nz;
                nz_sum += f64::from(nz);
            }
        }
    }
    let count = (dim_u * dim_u) as f64;
    let mean_luma = (luma_sum / count) as f32;
    let mean_nz = if nrm_rgba_opt.is_some() {
        (nz_sum / count) as f32
    } else {
        1.0
    };
    let (height_center, height_min, height_max) = match surface_class {
        RoadSurfaceClass::Tarmac => (118.0, 84.0, 158.0),
        RoadSurfaceClass::GravelOrDirt | RoadSurfaceClass::Snow => (148.0, 114.0, 182.0),
    };
    let mut out = vec![0u8; dim_u * dim_u * 4];
    for y in 0..dim_u {
        for x in 0..dim_u {
            let idx = y * dim_u + x;
            let nz = nz_vals[idx];
            let (ao, rough) = if let Some((ow, oh, obuf)) = ior_orm_opt {
                let ox = (x * (*ow).max(1) as usize / dim_u).min((*ow).max(1) as usize - 1);
                let oy = (y * (*oh).max(1) as usize / dim_u).min((*oh).max(1) as usize - 1);
                let opx = &obuf[(oy * (*ow).max(1) as usize + ox) * 4..][..4];
                (opx[0].max(ao_min as u8), opx[1].clamp(rough_min, rough_max))
            } else {
                let ao = ((nz * 0.30 + 0.70) * 255.0).round().clamp(ao_min, 255.0) as u8;
                (ao, default_rough)
            };
            let height = (height_center + (lumas[idx] - mean_luma) * 260.0 + (nz - mean_nz) * 24.0)
                .round()
                .clamp(height_min, height_max) as u8;
            let dst = &mut out[idx * 4..][..4];
            dst[0] = ao;
            dst[1] = rough;
            dst[2] = height;
            dst[3] = 255;
        }
    }
    (dim, out)
}

fn emit_road_blend_layer_assets(
    ctx: &RoadSimpleSlotEmitInput<'_>,
    obj_suffix: &str,
    diff_dims: (u32, u32),
    diff_rgba: &[u8],
    nrm_rgba_opt: Option<&(u32, u32, Vec<u8>)>,
    ior_orm_opt: Option<&(u32, u32, Vec<u8>)>,
) -> Result<TerrainPbrLayerSpec> {
    let params = road_blend_surface_params(ctx.surface_class);
    let blend_diff = make_tileable_road_blend_patch(
        diff_rgba,
        diff_dims.0,
        diff_dims.1,
        ROAD_BLEND_DIFF_DIM,
        false,
    );
    let b_obj = format!("T_{}RoadBlendB{obj_suffix}", ctx.input.stage_name);
    let b_pkg = format!("{}/Textures/Road/{b_obj}", ctx.input.env_ue_base);
    let b_pair = write_inline_bc1_tile_tex(
        &blend_diff,
        ROAD_BLEND_DIFF_DIM,
        true,
        &b_pkg,
        &b_obj,
        ctx.tex_road_dir,
    )?;
    let (n_pair, blend_nrm) = if let Some((nw, nh, nbuf)) = nrm_rgba_opt {
        let patch = make_tileable_road_blend_patch(nbuf, *nw, *nh, ROAD_BLEND_DIFF_DIM, true);
        let n_obj = format!("T_{}RoadBlendN{obj_suffix}", ctx.input.stage_name);
        let n_pkg = format!("{}/Textures/Road/{n_obj}", ctx.input.env_ue_base);
        let pair = write_inline_bc5_tile_tex(
            &patch,
            ROAD_BLEND_DIFF_DIM,
            &n_pkg,
            &n_obj,
            ctx.tex_road_dir,
        )?;
        (Some(pair), Some(patch))
    } else {
        (ctx.surface_textures.flat_normal.clone(), None)
    };
    let (l_dim, l_rgba) = build_road_blend_orm_rgba(
        &blend_diff,
        ROAD_BLEND_DIFF_DIM,
        blend_nrm.as_deref(),
        ior_orm_opt,
        ctx.surface_class,
    );
    let l_obj = format!("T_{}RoadBlendL{obj_suffix}", ctx.input.stage_name);
    let l_pkg = format!("{}/Textures/Road/{l_obj}", ctx.input.env_ue_base);
    let l_pair =
        write_inline_bc1_tile_tex(&l_rgba, l_dim, false, &l_pkg, &l_obj, ctx.tex_road_dir)?;
    Ok(TerrainPbrLayerSpec {
        color: Some(b_pair),
        normal: n_pair,
        packed_orm: Some(l_pair),
        size_m: Some(params.layer_size_m),
        normal_intensity: Some(1.0),
    })
}

fn emit_single_road_simple_slot(
    ctx: &RoadSimpleSlotEmitInput<'_>,
) -> Result<Option<CookedRoadSimpleSlot>> {
    let input = ctx.input;
    let obj_suffix = if ctx.is_planar_intersection {
        "Planar".to_string()
    } else if ctx.slot_idx == 0 {
        String::new()
    } else {
        format!("_{:02}", ctx.slot_idx)
    };
    let PreparedRoadDiffuseStrip {
        b_pkg,
        b_obj,
        diff_dims,
        diff_rgba,
        nrm_override,
        v_scale,
    } = write_road_simple_diffuse_strip(ctx, &obj_suffix)?;

    let (nrm_pair, nrm_rgba_opt) =
        resolve_road_simple_normal_asset(ctx, &obj_suffix, nrm_override)?;
    let (orm_pair, ior_orm_opt) = resolve_road_simple_orm_asset(ctx, &obj_suffix, v_scale)?;
    let interior_mean_srgb_luma =
        compute_road_interior_mean_srgb_luma(&diff_rgba, diff_dims.0, diff_dims.1);
    let outer_edge_mean_srgb_luma =
        compute_road_outer_edge_mean_srgb_luma(&diff_rgba, diff_dims.0, diff_dims.1);
    let road_blend_layer = if !ctx.is_planar_intersection
        && ctx.surface_class == RoadSurfaceClass::Tarmac
        && !should_skip_road_blend_for_tarmac(
            ctx.diffuse_uri,
            interior_mean_srgb_luma,
            outer_edge_mean_srgb_luma,
        ) {
        Some(emit_road_blend_layer_assets(
            ctx,
            &obj_suffix,
            diff_dims,
            &diff_rgba,
            nrm_rgba_opt.as_ref(),
            ior_orm_opt.as_ref(),
        )?)
    } else {
        None
    };

    let mi_obj = format!("MI_{}RoadSimple{obj_suffix}", input.stage_name);
    let mi_pkg = format!("{}/Materials/Road/{mi_obj}", input.env_ue_base);
    let out_uasset = ctx.mat_road_dir.join(format!("{mi_obj}.uasset"));
    let wrote_masked = if uses_masked_road_surface_donor(ctx)
        && let Some((ref n_pkg, ref n_obj)) = nrm_pair
        && let Some((ref l_pkg, ref l_obj)) = orm_pair
    {
        input.donors.clone_masked_road_surface_and_write(
            &mi_pkg,
            &mi_obj,
            (&b_pkg, &b_obj),
            (n_pkg, n_obj),
            (l_pkg, l_obj),
            &out_uasset,
        )?
    } else {
        false
    };
    if !wrote_masked {
        let req = TextureCloneRequest {
            target_package_path: mi_pkg.clone(),
            target_object_name: mi_obj.clone(),
            diffuse: Some((b_pkg, b_obj)),
            normal: nrm_pair,
            orm: orm_pair,
            tint_rgba: Some([1.0, 1.0, 1.0, 1.0]),
            specular: Some(road_simple_specular(ctx.surface_class)),
            ..Default::default()
        };
        if !input
            .donors
            .clone_and_write(DonorArchetype::Opaque, &req, &out_uasset)?
        {
            return Ok(None);
        }
    }
    Ok(Some(CookedRoadSimpleSlot {
        slot: RoadSimpleCookedSlot {
            material_ref: StaticMeshMaterialRef {
                package_path: mi_pkg,
                asset_name: mi_obj,
                slot_name: "RoadMat".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
            v_scale,
            diffuse_uri_key: if ctx.is_planar_intersection {
                String::new()
            } else {
                normalize_vpath_key(ctx.diffuse_uri)
            },
            road_blend_layer,
            surface_class: ctx.surface_class,
        },
        interior_mean_srgb_luma,
    }))
}

struct RawRoadSimpleEmitCtx<'a> {
    input: &'a ExtractedTerrainCookInput<'a>,
    pkgs: Option<&'a wrcg_formats::pkg::PkgCollection>,
    tex_road_dir: &'a Path,
    mat_road_dir: &'a Path,
    surface_textures: &'a StageTerrainSurfaceTextures,
    terrain_mean_linear_rgb: Option<[f32; 3]>,
    roadside_mean_linear_rgb: Option<[f32; 3]>,
    emit_gravel_planar_slot: bool,
}

fn emit_road_simple_slots_from_raw(
    ctx: &RawRoadSimpleEmitCtx<'_>,
    raw_slots: Vec<crate::road_bake::RoadSimpleMaterialSlot<'_>>,
) -> Result<(Vec<RoadSimpleCookedSlot>, Vec<f32>)> {
    let gravel_planar_source = (ctx.emit_gravel_planar_slot
        && !raw_slots.iter().any(|s| s.is_planar_intersection))
    .then(|| {
        raw_slots
            .iter()
            .find(|s| s.surface_class == RoadSurfaceClass::GravelOrDirt)
            .or_else(|| raw_slots.first())
            .copied()
    })
    .flatten();
    let cap = raw_slots.len() + usize::from(gravel_planar_source.is_some());
    let mut out = Vec::with_capacity(cap);
    let mut lumas = Vec::with_capacity(cap);
    for (slot_idx, slot) in raw_slots.into_iter().enumerate() {
        if let Some(cooked) = emit_single_road_simple_slot(&RoadSimpleSlotEmitInput {
            input: ctx.input,
            pkgs: ctx.pkgs,
            tex_road_dir: ctx.tex_road_dir,
            mat_road_dir: ctx.mat_road_dir,
            slot_idx,
            is_planar_intersection: slot.is_planar_intersection,
            diffuse_uri: slot.diffuse_uri,
            ior_uri: slot.ior_uri,
            tire_map_rgba: slot.tire_map_rgba,
            surface_class: slot.surface_class,
            variant: slot.variant,
            surface_textures: ctx.surface_textures,
            terrain_mean_linear_rgb: ctx.terrain_mean_linear_rgb,
            roadside_mean_linear_rgb: ctx.roadside_mean_linear_rgb,
        })? {
            out.push(cooked.slot);
            lumas.push(cooked.interior_mean_srgb_luma);
        }
    }
    if let Some(slot) = gravel_planar_source
        && let Some(planar) = emit_single_road_simple_slot(&RoadSimpleSlotEmitInput {
            input: ctx.input,
            pkgs: ctx.pkgs,
            tex_road_dir: ctx.tex_road_dir,
            mat_road_dir: ctx.mat_road_dir,
            slot_idx: out.len(),
            is_planar_intersection: true,
            diffuse_uri: slot.diffuse_uri,
            ior_uri: slot.ior_uri,
            tire_map_rgba: slot.tire_map_rgba,
            surface_class: RoadSurfaceClass::GravelOrDirt,
            variant: slot.variant,
            surface_textures: ctx.surface_textures,
            terrain_mean_linear_rgb: ctx.terrain_mean_linear_rgb,
            roadside_mean_linear_rgb: ctx.roadside_mean_linear_rgb,
        })?
    {
        out.push(planar.slot);
        lumas.push(planar.interior_mean_srgb_luma);
    }
    Ok((out, lumas))
}

fn emit_stage_road_simple_materials(
    input: &ExtractedTerrainCookInput<'_>,
    road_scene: &RoadBakeScene,
    surface_textures: &StageTerrainSurfaceTextures,
    roadside_mean_linear_rgb: Option<[f32; 3]>,
    emit_gravel_planar_slot: bool,
) -> Result<(Vec<RoadSimpleCookedSlot>, Vec<f32>)> {
    if !input.donors.has_any() {
        return Ok((Vec::new(), Vec::new()));
    }
    let tex_road_dir = input.env_dir.join("Textures").join("Road");
    let mat_road_dir = input.env_dir.join("Materials").join("Road");
    let pkgs = input.wrcg_fs.open_pkg_collection().ok();
    let raw_slots = road_scene.road_simple_material_slots();
    let needs_terrain_mean = crate::road_bake::GRAVEL_ROAD_CHROMA_HARMONIZE_STRENGTH > 0.0
        || (roadside_mean_linear_rgb.is_none()
            && (road_scene.surface_class() == RoadSurfaceClass::GravelOrDirt
                || raw_slots
                    .iter()
                    .any(|s| s.surface_class == RoadSurfaceClass::GravelOrDirt)));
    let terrain_mean_linear_rgb = needs_terrain_mean
        .then(|| compute_stage_pws_terrain_mean_linear_rgb(input.terrain))
        .flatten();
    if !raw_slots.is_empty() {
        fs::create_dir_all(&tex_road_dir)?;
        fs::create_dir_all(&mat_road_dir)?;
        return emit_road_simple_slots_from_raw(
            &RawRoadSimpleEmitCtx {
                input,
                pkgs: pkgs.as_ref(),
                tex_road_dir: &tex_road_dir,
                mat_road_dir: &mat_road_dir,
                surface_textures,
                terrain_mean_linear_rgb,
                roadside_mean_linear_rgb,
                emit_gravel_planar_slot,
            },
            raw_slots,
        );
    }
    let Some((dw, dh, drgba)) = road_scene.dominant_road_diffuse_rgba() else {
        return Ok((Vec::new(), Vec::new()));
    };
    fs::create_dir_all(&tex_road_dir)?;
    fs::create_dir_all(&mat_road_dir)?;
    let variant = crate::road_bake::RoadSimpleVariantRgba {
        width: dw,
        height: dh,
        diffuse_rgba: drgba,
        normal_rgba: road_scene.dominant_road_normal_rgba(),
    };
    let mut out = Vec::new();
    let mut lumas = Vec::new();
    if let Some(cooked) = emit_single_road_simple_slot(&RoadSimpleSlotEmitInput {
        input,
        pkgs: pkgs.as_ref(),
        tex_road_dir: &tex_road_dir,
        mat_road_dir: &mat_road_dir,
        slot_idx: 0,
        is_planar_intersection: false,
        diffuse_uri: "",
        ior_uri: None,
        tire_map_rgba: None,
        surface_class: road_scene.surface_class(),
        variant,
        surface_textures,
        terrain_mean_linear_rgb,
        roadside_mean_linear_rgb,
    })? {
        let needs_planar = cooked.slot.road_blend_layer.is_some()
            || (emit_gravel_planar_slot
                && road_scene.surface_class() == RoadSurfaceClass::GravelOrDirt);
        out.push(cooked.slot);
        lumas.push(cooked.interior_mean_srgb_luma);
        if needs_planar
            && let Some(planar) = emit_single_road_simple_slot(&RoadSimpleSlotEmitInput {
                input,
                pkgs: pkgs.as_ref(),
                tex_road_dir: &tex_road_dir,
                mat_road_dir: &mat_road_dir,
                slot_idx: 1,
                is_planar_intersection: true,
                diffuse_uri: "",
                ior_uri: None,
                tire_map_rgba: None,
                surface_class: road_scene.surface_class(),
                variant,
                surface_textures,
                terrain_mean_linear_rgb,
                roadside_mean_linear_rgb,
            })?
        {
            out.push(planar.slot);
            lumas.push(planar.interior_mean_srgb_luma);
        }
    }
    Ok((out, lumas))
}

fn emit_shared_terrain_matte_orm(
    stage_name: &str,
    env_ue_base: &str,
    tex_terrain_dir: &Path,
) -> Result<(String, String)> {
    let obj = format!("T_{stage_name}TerrainL");
    let pkg = format!("{env_ue_base}/Textures/Terrain/{obj}");
    let rgba = [255u8, 235, 0, 255].repeat(16 * 16);
    let mips = build_bc1_mip_chain(&rgba, 16, 16)?;
    Texture2DAsset::new(
        pkg.clone(),
        obj.clone(),
        PixelFormat::Dxt1,
        16,
        16,
        false,
        mips,
    )
    .write_to_files(&tex_terrain_dir.join(format!("{obj}.uasset")))?;
    Ok((pkg, obj))
}

fn emit_shared_terrain_flat_normal(
    stage_name: &str,
    env_ue_base: &str,
    tex_terrain_dir: &Path,
) -> Result<(String, String)> {
    let obj = format!("T_{stage_name}FlatNormal");
    let pkg = format!("{env_ue_base}/Textures/Terrain/{obj}");
    let mips = build_flat_normal_bc5()?;
    Texture2DAsset::new(
        pkg.clone(),
        obj.clone(),
        PixelFormat::Bc5,
        16,
        16,
        false,
        mips,
    )
    .write_to_files(&tex_terrain_dir.join(format!("{obj}.uasset")))?;
    Ok((pkg, obj))
}

const SOFT_DETAIL_LAYER_TOKENS: &[&str] = &[
    "GRASS", "MOSS", "MEADOW", "SOIL", "DIRT", "EARTH", "SNOW", "SAND",
];
const HARD_CLIFF_LAYER_TOKENS: &[&str] = &[
    "ROCK", "CLIFF", "SCARP", "SCARPS", "BOULDER", "STONE", "GRAVEL", "PEBBLE",
];
const ROAD_SPLAT_LAYER_TOKENS: &[&str] = &["ROAD", "ASPHALT", "TARMAC", "CONCRETE", "PAVE"];

fn is_road_splat_layer(layer: &PlmTerrainLayer) -> bool {
    let hay = format!(
        "{} {}",
        layer.name,
        layer.physics_material.as_deref().unwrap_or("")
    );
    has_any_token(&hay, ROAD_SPLAT_LAYER_TOKENS)
}

fn compute_dominant_offroad_splat_layer(
    terrain: &ExtractedTerrain,
    road_layer_mask: &[bool; 128],
    bounds_m: [f32; 3],
) -> Option<u8> {
    const GRID: usize = 32;
    if terrain.splat_tiles.is_empty() {
        return None;
    }
    let [x0, y0, size] = bounds_m;
    let step = size / GRID as f32;
    let mut patch = [[0u8, 0u8, 255u8]; GRID * GRID];
    let mut touched = false;
    for tile in &terrain.splat_tiles {
        let n = tile.node;
        if n.x0_m >= x0 + size
            || n.x0_m + n.size_m <= x0
            || n.y0_m >= y0 + size
            || n.y0_m + n.size_m <= y0
            || tile.splat.len() < PWS_SPLAT_DIM * PWS_SPLAT_DIM
        {
            continue;
        }
        touched = true;
        let inv_tile = 1.0 / n.size_m.max(1e-3);
        let px0 = (((n.x0_m - x0) / step).floor().max(0.0) as usize).min(GRID);
        let px1 = (((n.x0_m + n.size_m - x0) / step).ceil().max(0.0) as usize).min(GRID);
        let py0 = (((n.y0_m - y0) / step).floor().max(0.0) as usize).min(GRID);
        let py1 = (((n.y0_m + n.size_m - y0) / step).ceil().max(0.0) as usize).min(GRID);
        for py in py0..py1 {
            let wy = y0 + (py as f32 + 0.5) * step;
            if wy < n.y0_m || wy > n.y0_m + n.size_m {
                continue;
            }
            let ty = ((wy - n.y0_m) * inv_tile).clamp(0.0, 1.0);
            let sy = (2 + ((1.0 - ty) * 63.0).round() as usize).min(PWS_SPLAT_DIM - 1);
            for px in px0..px1 {
                let wx = x0 + (px as f32 + 0.5) * step;
                if wx < n.x0_m || wx > n.x0_m + n.size_m {
                    continue;
                }
                let tx = ((wx - n.x0_m) * inv_tile).clamp(0.0, 1.0);
                let sx = (2 + (tx * 63.0).round() as usize).min(PWS_SPLAT_DIM - 1);
                patch[py * GRID + px] = tile.splat[sy * PWS_SPLAT_DIM + sx];
            }
        }
    }
    if !touched {
        return None;
    }
    let mut weights = [0.0f64; 128];
    for [raw_l0, raw_l1, raw_w0] in patch {
        if (raw_l0 & 0x80) != 0 {
            continue;
        }
        let l0 = (raw_l0 & 0x7F) as usize;
        let l1 = if raw_l1 == 0xFF {
            l0
        } else {
            (raw_l1 & 0x7F) as usize
        };
        let w0 = f64::from(raw_w0) / 255.0;
        weights[l0] += w0;
        weights[l1] += 1.0 - w0;
    }
    let mut best_non_road: Option<(u8, f64)> = None;
    let mut best_any: Option<(u8, f64)> = None;
    for (idx, &w) in weights.iter().enumerate() {
        if w <= 1e-6 {
            continue;
        }
        if best_any.is_none_or(|(_, bw)| w > bw) {
            best_any = Some((idx as u8, w));
        }
        if !road_layer_mask[idx] && best_non_road.is_none_or(|(_, bw)| w > bw) {
            best_non_road = Some((idx as u8, w));
        }
    }
    best_non_road.or(best_any).map(|(idx, _)| idx)
}

fn compute_tile_dominant_offroad_layers(
    terrain: &ExtractedTerrain,
    terrain_layers: &[PlmTerrainLayer],
    tile_coords: &[(i32, i32)],
) -> HashMap<(i32, i32), Option<u8>> {
    let mut road_mask = [false; 128];
    for layer in terrain_layers {
        if is_road_splat_layer(layer) {
            road_mask[(layer.index & 0x7F) as usize] = true;
        }
    }
    let mut out = HashMap::with_capacity(tile_coords.len());
    for &(tx, ty) in tile_coords {
        let bounds = [
            tx as f32 * TILE_SIZE_M,
            ty as f32 * TILE_SIZE_M,
            TILE_SIZE_M,
        ];
        out.insert(
            (tx, ty),
            compute_dominant_offroad_splat_layer(terrain, &road_mask, bounds),
        );
    }
    out
}

fn decode_native_layer_normal_ptx(
    wrcg_fs: &WrcgFs,
    pkgs: Option<&wrcg_formats::pkg::PkgCollection>,
    raw_uri: &str,
) -> Option<(u32, u32, Vec<u8>)> {
    let vpath = wrcg_formats::values::resolve_data_uri(raw_uri).to_ascii_uppercase();
    let raw = wrcg_fs.read_bytes_with_pkg(&vpath, pkgs).ok()?;
    let ptx = read_ptx(&raw).ok()?;
    let m0 = ptx.mips.first()?;
    if m0.width < 64 || m0.height < 64 {
        return None;
    }
    let rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data).ok()?;
    Some((m0.width, m0.height, rgba))
}

fn is_bbnrm_uri(uri: &str) -> bool {
    uri.to_ascii_uppercase().contains("_BBNRM")
}

fn select_soft_fallback_detail_normal_uri(terrain_layers: &[PlmTerrainLayer]) -> Option<&str> {
    for layer in terrain_layers {
        let Some(uri) = layer.normal_map.as_deref() else {
            continue;
        };
        if is_bbnrm_uri(uri) {
            continue;
        }
        let hay = format!("{} {uri}", layer.name);
        if has_any_token(&hay, SOFT_DETAIL_LAYER_TOKENS)
            && !has_any_token(&hay, HARD_CLIFF_LAYER_TOKENS)
        {
            return Some(uri);
        }
    }
    terrain_layers.iter().find_map(|layer| {
        let uri = layer.normal_map.as_deref()?;
        if is_bbnrm_uri(uri) {
            return None;
        }
        let hay = format!("{} {uri}", layer.name);
        (!has_any_token(&hay, HARD_CLIFF_LAYER_TOKENS)).then_some(uri)
    })
}

const SNOW_TERRAIN_DETAIL_NORMAL_STRENGTH: f32 = 0.28;
const TERRAIN_DETAIL_NORMAL_STRENGTH: f32 = 0.8;
const SNOW_DETAIL_NORMAL_MAX_MEAN_DEV: f32 = 12.0;

fn is_snow_terrain_layer(layer: &PlmTerrainLayer) -> bool {
    let hay = format!(
        "{} {} {}",
        layer.name,
        layer.physics_material.as_deref().unwrap_or(""),
        layer.normal_map.as_deref().unwrap_or("")
    );
    has_any_token(&hay, &["SNOW", "ICE"])
}

fn is_snow_terrain_stage(
    road_scene: &RoadBakeScene,
    terrain_layers: &[PlmTerrainLayer],
    tile_dominant_layers: &HashMap<(i32, i32), Option<u8>>,
) -> bool {
    if road_scene.surface_class() == RoadSurfaceClass::Snow {
        return true;
    }
    let snow_mask: HashSet<u8> = terrain_layers
        .iter()
        .filter(|l| is_snow_terrain_layer(l))
        .map(|l| l.index & 0x7F)
        .collect();
    if snow_mask.is_empty() {
        return false;
    }
    let mut total = 0usize;
    let mut snow_tiles = 0usize;
    for idx in tile_dominant_layers.values().copied().flatten() {
        total += 1;
        if snow_mask.contains(&idx) {
            snow_tiles += 1;
        }
    }
    total > 0 && snow_tiles * 2 > total
}

fn terrain_detail_normal_strength(is_snow: bool) -> f32 {
    if is_snow {
        SNOW_TERRAIN_DETAIL_NORMAL_STRENGTH
    } else {
        TERRAIN_DETAIL_NORMAL_STRENGTH
    }
}

struct TerrainDetailNormalEmitCtx<'a> {
    wrcg_fs: &'a WrcgFs,
    stage_name: &'a str,
    env_ue_base: &'a str,
    tex_terrain_dir: &'a Path,
    terrain_layers: &'a [PlmTerrainLayer],
    tile_dominant_layers: &'a HashMap<(i32, i32), Option<u8>>,
    flat_normal: Option<&'a (String, String)>,
    is_snow: bool,
}

fn decode_used_layer_normals(
    ctx: &TerrainDetailNormalEmitCtx<'_>,
    pkgs: Option<&wrcg_formats::pkg::PkgCollection>,
    used_layers: &BTreeSet<u8>,
    layer_by_idx: &HashMap<u8, &PlmTerrainLayer>,
) -> BTreeMap<u8, (u32, u32, Vec<u8>)> {
    let mut decoded = BTreeMap::new();
    for &idx in used_layers {
        let native_nrm = layer_by_idx
            .get(&idx)
            .and_then(|l| l.normal_map.as_deref())
            .filter(|uri| !is_bbnrm_uri(uri))
            .and_then(|uri| decode_native_layer_normal_ptx(ctx.wrcg_fs, pkgs, uri));
        if let Some(nrm) = native_nrm {
            decoded.insert(idx, nrm);
        }
    }
    decoded
}

fn emit_smoothest_snow_detail_normal(
    ctx: &TerrainDetailNormalEmitCtx<'_>,
    decoded_by_idx: &BTreeMap<u8, (u32, u32, Vec<u8>)>,
    layer_by_idx: &HashMap<u8, &PlmTerrainLayer>,
) -> Result<Option<(f32, (String, String))>> {
    if !ctx.is_snow {
        return Ok(None);
    }
    let Some(best_idx) = select_smoothest_snow_detail_layer(decoded_by_idx, layer_by_idx) else {
        return Ok(None);
    };
    let Some((sw, sh, srgba)) = decoded_by_idx.get(&best_idx) else {
        return Ok(None);
    };
    let obj = format!("T_{}TerrainDetailN_SmoothSnow", ctx.stage_name);
    let pair = write_terrain_detail_normal_asset_named(
        &obj,
        ctx.env_ue_base,
        ctx.tex_terrain_dir,
        Some((*sw, *sh, srgba.clone())),
    )?;
    Ok(Some((mean_abs_normal_x_dev(srgba), pair)))
}

fn emit_per_layer_terrain_detail_normals(
    ctx: &TerrainDetailNormalEmitCtx<'_>,
) -> Result<BTreeMap<u8, (String, String)>> {
    let used_layers: BTreeSet<u8> = ctx
        .tile_dominant_layers
        .values()
        .copied()
        .flatten()
        .collect();
    if used_layers.is_empty() {
        return Ok(BTreeMap::new());
    }
    let pkgs = ctx.wrcg_fs.open_pkg_collection().ok();
    let layer_by_idx: HashMap<u8, &PlmTerrainLayer> = ctx
        .terrain_layers
        .iter()
        .map(|l| (l.index & 0x7F, l))
        .collect();
    let mut decoded_by_idx =
        decode_used_layer_normals(ctx, pkgs.as_ref(), &used_layers, &layer_by_idx);
    let smoothest_snow_pair =
        emit_smoothest_snow_detail_normal(ctx, &decoded_by_idx, &layer_by_idx)?;
    let mut soft_fallback_cached: Option<Option<(String, String)>> = None;
    let mut out = BTreeMap::new();
    for idx in used_layers {
        if let Some((sw, sh, srgba)) = decoded_by_idx.remove(&idx) {
            let layer_is_hard_cliff = layer_by_idx.get(&idx).is_some_and(|l| {
                let hay = format!("{} {}", l.name, l.normal_map.as_deref().unwrap_or(""));
                !is_snow_terrain_layer(l) && has_any_token(&hay, HARD_CLIFF_LAYER_TOKENS)
            });
            let mean_dev = mean_abs_normal_x_dev(&srgba);
            if ctx.is_snow
                && !layer_is_hard_cliff
                && mean_dev > SNOW_DETAIL_NORMAL_MAX_MEAN_DEV
                && let Some((smooth_dev, ref pair)) = smoothest_snow_pair
                && smooth_dev < mean_dev
            {
                out.insert(idx, pair.clone());
                continue;
            }
            let det_obj = format!("T_{}TerrainDetailN_L{idx}", ctx.stage_name);
            let pair = write_terrain_detail_normal_asset_named(
                &det_obj,
                ctx.env_ue_base,
                ctx.tex_terrain_dir,
                Some((sw, sh, srgba)),
            )?;
            out.insert(idx, pair);
        } else {
            let fallback_pair = if let Some((_, ref pair)) = smoothest_snow_pair {
                Some(pair.clone())
            } else if let Some(ref cached) = soft_fallback_cached {
                cached.clone()
            } else {
                let decoded_soft = select_soft_fallback_detail_normal_uri(ctx.terrain_layers)
                    .and_then(|uri| {
                        decode_native_layer_normal_ptx(ctx.wrcg_fs, pkgs.as_ref(), uri)
                    });
                let pair = if let Some(soft) = decoded_soft {
                    let obj = format!("T_{}TerrainDetailN_SoftFallback", ctx.stage_name);
                    Some(write_terrain_detail_normal_asset_named(
                        &obj,
                        ctx.env_ue_base,
                        ctx.tex_terrain_dir,
                        Some(soft),
                    )?)
                } else {
                    ctx.flat_normal.cloned()
                };
                soft_fallback_cached = Some(pair.clone());
                pair
            };
            if let Some(pair) = fallback_pair {
                out.insert(idx, pair);
            }
        }
    }
    Ok(out)
}

fn select_smoothest_snow_detail_layer(
    decoded_by_idx: &BTreeMap<u8, (u32, u32, Vec<u8>)>,
    layer_by_idx: &HashMap<u8, &PlmTerrainLayer>,
) -> Option<u8> {
    let mut best_snow: Option<(u8, f32)> = None;
    let mut best_non_cliff: Option<(u8, f32)> = None;
    for (&idx, (_, _, rgba)) in decoded_by_idx {
        let dev = mean_abs_normal_x_dev(rgba);
        let layer = layer_by_idx.get(&idx).copied();
        if layer.is_some_and(is_snow_terrain_layer) && best_snow.is_none_or(|(_, bd)| dev < bd) {
            best_snow = Some((idx, dev));
        }
        let is_hard_cliff = layer.is_some_and(|l| {
            let hay = format!("{} {}", l.name, l.normal_map.as_deref().unwrap_or(""));
            has_any_token(&hay, HARD_CLIFF_LAYER_TOKENS)
        });
        if !is_hard_cliff && best_non_cliff.is_none_or(|(_, bd)| dev < bd) {
            best_non_cliff = Some((idx, dev));
        }
    }
    best_snow.or(best_non_cliff).map(|(idx, _)| idx)
}

fn write_terrain_detail_normal_asset_named(
    det_obj: &str,
    env_ue_base: &str,
    tex_terrain_dir: &Path,
    native_nrm: Option<(u32, u32, Vec<u8>)>,
) -> Result<(String, String)> {
    let det_pkg = format!("{env_ue_base}/Textures/Terrain/{det_obj}");

    // Preserve native `2048x2048` crispness for real WRCG normal maps (`TC_Normalmap`, `PF_BC5`,
    // `NeverStream = true`, all inline `0x48`). Only downsample (with tangent re-normalization) if
    // a source texture exceeds `2048`.
    let (det_w, det_h, det_mips) = if let Some((sw, sh, srgba)) = native_nrm {
        let (w, h, rgba) =
            downsample_normal_rgba8_to_max_dim(srgba, sw, sh, TERRAIN_DETAIL_NORMAL_MAX_DIM);
        let mips = build_bc5_normal_mip_chain(&rgba, w, h)?;
        (w, h, mips)
    } else {
        (16, 16, build_flat_normal_bc5()?)
    };
    let det_tex = Texture2DAsset::new(
        det_pkg.clone(),
        det_obj.to_string(),
        PixelFormat::Bc5,
        det_w as i32,
        det_h as i32,
        false,
        det_mips,
    );
    det_tex.write_to_files(&tex_terrain_dir.join(format!("{det_obj}.uasset")))?;
    Ok((det_pkg, det_obj.to_string()))
}

#[cfg(test)]
fn write_shared_terrain_detail_normal_asset(
    stage_name: &str,
    env_ue_base: &str,
    tex_terrain_dir: &Path,
    native_nrm: Option<(u32, u32, Vec<u8>)>,
) -> Result<(String, String)> {
    let det_obj = format!("T_{stage_name}TerrainDetailN");
    write_terrain_detail_normal_asset_named(&det_obj, env_ue_base, tex_terrain_dir, native_nrm)
}

struct TerrainTileBakeCtx<'a> {
    input: &'a ExtractedTerrainCookInput<'a>,
    road_scene: &'a RoadBakeScene,
    road_tris: &'a [WorldTri],
    wall_curb_grid: Option<&'a WallCurbProximityGrid>,
    hairpin_gap_masks: &'a HashMap<(i32, i32), MaskedSec0HairpinGapMask>,
    service_park_terrain: Option<&'a ServiceParkTerrainSharedAssets>,
    tile_resolutions: &'a HashMap<(i32, i32), u32>,
    tile_dominant_layers: &'a HashMap<(i32, i32), Option<u8>>,
    detail_normals_by_layer: &'a BTreeMap<u8, (String, String)>,
    matte_orm: Option<&'a (String, String)>,
    detail_normal_pair: Option<&'a (String, String)>,
    flat_normal: Option<&'a (String, String)>,
    is_snow: bool,
    road_simple_slots: &'a [RoadSimpleCookedSlot],
    road_simple_slot_lumas: &'a [f32],
    world_paving_overlay: Option<&'a WorldSpacePavingOverlay>,
    global_color_intensity: f32,
    layer_textures: &'a BTreeMap<u8, DecodedTerrainLayerTexture>,
    layer_normals: &'a BTreeMap<u8, DecodedTerrainLayerTexture>,
    meshes_dir: &'a Path,
    tex_terrain_dir: &'a Path,
    mat_terrain_dir: &'a Path,
    fallback_ref: &'a StaticMeshMaterialRef,
    albedo_counter: &'a AtomicUsize,
    mat_counter: &'a AtomicUsize,
}

/// Terrain detail albedo/normal repeat period (meters) matching legacy `terrain_bake` `period_m`.
const TERRAIN_DETAIL_REPEAT_M: f32 = 3.0;
/// Maximum dimension for per-tile linear ORM (`T_<Stage>TerrainL_<tx>_<ty>` BC1).
const TERRAIN_ORM_MAX_DIM: u32 = 256;
/// Minimum albedo tile dimension that bakes a dedicated per-tile ORM instead of sharing `matte_orm`.
const TERRAIN_ORM_PER_TILE_MIN_ALBEDO_DIM: u32 = 512;
/// Minimum linear roughness byte for soft terrain (gravel/dirt/grass/snow: `215 / 255 ≈ 0.84`).
const TERRAIN_ORM_ROUGH_MIN_SOFT: u8 = 215;
/// Minimum linear roughness byte for hard terrain (rock/cliff/tarmac: `195 / 255 ≈ 0.76`).
const TERRAIN_ORM_ROUGH_MIN_HARD: u8 = 195;
/// Minimum linear roughness byte for soft terrain on gravel stages (`235 / 255 ≈ 0.92`).
const TERRAIN_GRAVEL_ORM_ROUGH_MIN_SOFT: u8 = 235;
/// Minimum linear roughness byte for hard terrain on gravel stages (`220 / 255 ≈ 0.86`).
const TERRAIN_GRAVEL_ORM_ROUGH_MIN_HARD: u8 = 220;
const TERRAIN_ORM_ROUGH_MAX: u8 = 252;
const TERRAIN_HARD_ORM_LAYER_TOKENS: &[&str] =
    &["ROCK", "CLIFF", "SCARP", "SCARPS", "BOULDER", "STONE"];

fn terrain_section0_specular(surface_class: RoadSurfaceClass) -> f32 {
    match surface_class {
        RoadSurfaceClass::GravelOrDirt => 0.06,
        RoadSurfaceClass::Tarmac => 0.12,
        RoadSurfaceClass::Snow => 0.14,
    }
}

fn terrain_tile_orm_roughness_min(
    dominant_layer: Option<&PlmTerrainLayer>,
    surface_class: RoadSurfaceClass,
) -> u8 {
    let (soft_min, hard_min) = match surface_class {
        RoadSurfaceClass::GravelOrDirt => (
            TERRAIN_GRAVEL_ORM_ROUGH_MIN_SOFT,
            TERRAIN_GRAVEL_ORM_ROUGH_MIN_HARD,
        ),
        RoadSurfaceClass::Tarmac | RoadSurfaceClass::Snow => {
            (TERRAIN_ORM_ROUGH_MIN_SOFT, TERRAIN_ORM_ROUGH_MIN_HARD)
        }
    };
    if let Some(layer) = dominant_layer {
        if is_snow_terrain_layer(layer) {
            return soft_min;
        }
        let hay = format!(
            "{} {}",
            layer.name,
            layer.physics_material.as_deref().unwrap_or("")
        );
        if is_road_splat_layer(layer) || has_any_token(&hay, TERRAIN_HARD_ORM_LAYER_TOKENS) {
            return hard_min;
        }
        return soft_min;
    }
    match surface_class {
        RoadSurfaceClass::Tarmac => hard_min,
        RoadSurfaceClass::GravelOrDirt | RoadSurfaceClass::Snow => soft_min,
    }
}

fn clamp_terrain_orm_rgba8(rgba: &mut [u8], rough_min: u8) {
    for px in rgba.as_chunks_mut::<4>().0 {
        // Preserve R (crevice AO) while keeping roughness matte and metallic = 0.
        px[1] = px[1].clamp(rough_min, TERRAIN_ORM_ROUGH_MAX);
        px[2] = 0;
        px[3] = 255;
    }
}

fn resolve_terrain_tile_orm_asset(
    ctx: &TerrainTileBakeCtx<'_>,
    tile: &TerrainTile,
    dim: u32,
    nrm_dim: u32,
    orm_rgba: Vec<u8>,
    terrain_surface_class: RoadSurfaceClass,
) -> Result<Option<(String, String)>> {
    if dim < TERRAIN_ORM_PER_TILE_MIN_ALBEDO_DIM {
        return Ok(ctx.matte_orm.cloned());
    }
    let dominant_layer = ctx
        .tile_dominant_layers
        .get(&(tile.tile_x, tile.tile_y))
        .copied()
        .flatten()
        .and_then(|idx| {
            ctx.input
                .terrain_layers
                .iter()
                .find(|l| (l.index & 0x7F) == idx)
        });
    let rough_min = terrain_tile_orm_roughness_min(dominant_layer, terrain_surface_class);
    let (ow, _oh, mut orgba) =
        downsample_rgba8_to_max_dim(orm_rgba, nrm_dim, nrm_dim, TERRAIN_ORM_MAX_DIM);
    clamp_terrain_orm_rgba8(&mut orgba, rough_min);
    let tx_tok = tile_coord_token(tile.tile_x);
    let ty_tok = tile_coord_token(tile.tile_y);
    let orm_obj = format!("T_{}TerrainL_{tx_tok}_{ty_tok}", ctx.input.stage_name);
    let orm_pkg = format!("{}/Textures/Terrain/{orm_obj}", ctx.input.env_ue_base);
    Ok(Some(write_inline_bc1_tile_tex(
        &orgba,
        ow,
        false,
        &orm_pkg,
        &orm_obj,
        ctx.tex_terrain_dir,
    )?))
}

fn write_inline_bc1_tile_tex(
    rgba: &[u8],
    dim: u32,
    srgb: bool,
    pkg_path: &str,
    obj_name: &str,
    out_dir: &Path,
) -> Result<(String, String)> {
    let mips = build_bc1_mip_chain(rgba, dim, dim)?;
    let tex = Texture2DAsset::new(
        pkg_path.to_string(),
        obj_name.to_string(),
        PixelFormat::Dxt1,
        dim as i32,
        dim as i32,
        srgb,
        mips,
    );
    tex.write_to_files(&out_dir.join(format!("{obj_name}.uasset")))?;
    Ok((pkg_path.to_string(), obj_name.to_string()))
}

fn write_inline_bc5_tile_tex(
    rgba: &[u8],
    dim: u32,
    pkg_path: &str,
    obj_name: &str,
    out_dir: &Path,
) -> Result<(String, String)> {
    let mips = build_bc5_normal_mip_chain(rgba, dim, dim)?;
    let tex = Texture2DAsset::new(
        pkg_path.to_string(),
        obj_name.to_string(),
        PixelFormat::Bc5,
        dim as i32,
        dim as i32,
        false,
        mips,
    );
    tex.write_to_files(&out_dir.join(format!("{obj_name}.uasset")))?;
    Ok((pkg_path.to_string(), obj_name.to_string()))
}

struct ServiceParkTileBakeArgs<'a> {
    tile: &'a TerrainTile,
    tx_tok: &'a str,
    ty_tok: &'a str,
    bounds_m: [f32; 3],
    touches_road: bool,
    shoulder_tris: &'a [Section1RoadTri],
    padded_shoulder_tris: &'a [Section1RoadTri],
    clipped_sec1: &'a [Section1RoadTri],
    road_simple_slots: &'a [RoadSimpleCookedSlot],
    road_simple_slot_lumas: &'a [f32],
    road_tris: &'a [WorldTri],
    wall_curb_grid: Option<&'a WallCurbProximityGrid>,
    road_blend_slot: Option<TileRoadBlendChoice>,
    is_snow: bool,
    spt: &'a ServiceParkTerrainSharedAssets,
}

struct SecondaryShoulderBakeOut {
    mat_ref: StaticMeshMaterialRef,
    tris: Vec<Section1RoadTri>,
    vertex_colors: Vec<[[u8; 4]; 3]>,
}

struct ServiceParkTileBakeOut {
    mat_ref: StaticMeshMaterialRef,
    sec0_vc: Vec<[u8; 4]>,
    primary_shoulder_tris: Vec<Section1RoadTri>,
    shoulder_vc: Vec<[[u8; 4]; 3]>,
    secondary_shoulders: Vec<SecondaryShoulderBakeOut>,
    sec0_wall_apron: Vec<bool>,
    has_road_blend: bool,
}

fn road_blend_hash01(ix: i32, iy: i32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x27D4_EB2D) ^ (iy as u32).wrapping_mul(0x1656_67B1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn value_noise_2d(x: f32, y: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = smoothstep01(x - ix as f32);
    let fy = smoothstep01(y - iy as f32);
    let n00 = road_blend_hash01(ix, iy);
    let n10 = road_blend_hash01(ix + 1, iy);
    let n01 = road_blend_hash01(ix, iy + 1);
    let n11 = road_blend_hash01(ix + 1, iy + 1);
    let nx0 = n00 + (n10 - n00) * fx;
    let nx1 = n01 + (n11 - n01) * fx;
    (nx0 + (nx1 - nx0) * fy) * 2.0 - 1.0
}

/// Deterministic world-XY organic noise in `[-1.0, 1.0]` combining ~6.0 m, ~2.5 m, and ~1.1 m
/// octaves so adjacent terrain tiles and shoulder edges share identical road-border meandering.
fn road_blend_organic_noise(wx_m: f32, wy_m: f32) -> f32 {
    0.50 * value_noise_2d(wx_m / 6.0, wy_m / 6.0)
        + 0.30 * value_noise_2d(wx_m / 2.5, wy_m / 2.5)
        + 0.20 * value_noise_2d(wx_m / 1.1, wy_m / 1.1)
}

/// Road-blend `Material4` (`A` channel) weight on `section0_shoulder_tris`:
/// `1.0` strictly at inner edge `c1`/`c7` (`t_out = 0.0`, zero seam against `Section 1`),
/// easing out as `(1 - t)^shoulder_falloff_exp` to `(outer_road_w + ±0.22 * noise)` at `t_out = 1.0` (`c0`/`c8`).
fn compute_shoulder_road_blend_weight(
    wx_m: f32,
    wy_m: f32,
    t_out: f32,
    params: RoadBlendSurfaceParams,
) -> f32 {
    let t = t_out.clamp(0.0, 1.0);
    let falloff = (1.0 - t).powf(params.shoulder_falloff_exp);
    let base_w = params.outer_road_w + (1.0 - params.outer_road_w) * falloff;
    let noise_env = smoothstep01((t - 0.04) / 0.55);
    let noise = ROAD_BLEND_NOISE_AMP * road_blend_organic_noise(wx_m, wy_m) * noise_env;
    (base_w + noise).clamp(0.0, 1.0)
}

/// Road-blend `Material4` (`A` channel) weight on `Section 0` base terrain outside `Section 1`:
/// matches `compute_shoulder_road_blend_weight(..., t_out = 1.0)` continuously at `d = 0.0`,
/// and decays strictly to `0.0` at `d >= params.extend_m` so zero road ever leaks onto hills.
fn compute_sec0_road_blend_weight(
    wx_m: f32,
    wy_m: f32,
    dist_m: f32,
    params: RoadBlendSurfaceParams,
) -> f32 {
    if !dist_m.is_finite() || dist_m >= params.extend_m || params.extend_m <= 1e-4 {
        return 0.0;
    }
    let u = (dist_m.max(0.0) / params.extend_m).clamp(0.0, 1.0);
    let decay = 1.0 - smoothstep01(u);
    let edge_w = (params.outer_road_w
        + ROAD_BLEND_NOISE_AMP * road_blend_organic_noise(wx_m, wy_m))
    .clamp(0.0, 1.0);
    (edge_w * decay).clamp(0.0, 1.0)
}

/// Gentle 9-tap isotropic Gaussian blur (`[1,2,1; 2,4,2; 1,2,1] / 16`) over `.PWS` splat weights
/// so 1-cell 90° staircases (e.g. `se_06` snow hills) soften smoothly across vertices.
fn sample_blurred_pws_terrain_weights(
    splat_tiles: &[wrcg_formats::terrain_extract::PwsSplatTile],
    wx_m: f32,
    wy_m: f32,
    query_ids: [u8; 4],
    layer_zero_id: Option<u8>,
    sigma_m: f32,
) -> [f32; 4] {
    const TAPS: [(f32, f32, f32); 9] = [
        (-1.0, -1.0, 1.0 / 16.0),
        (0.0, -1.0, 2.0 / 16.0),
        (1.0, -1.0, 1.0 / 16.0),
        (-1.0, 0.0, 2.0 / 16.0),
        (0.0, 0.0, 4.0 / 16.0),
        (1.0, 0.0, 2.0 / 16.0),
        (-1.0, 1.0, 1.0 / 16.0),
        (0.0, 1.0, 2.0 / 16.0),
        (1.0, 1.0, 1.0 / 16.0),
    ];
    let mut sum = [0.0f32; 4];
    for (ox, oy, kw) in TAPS {
        let (_, w) = sample_pws_layer_weights_with_macro(
            splat_tiles,
            wx_m + ox * sigma_m,
            wy_m + oy * sigma_m,
            query_ids,
            layer_zero_id,
        );
        for i in 0..4 {
            sum[i] += w[i] * kw;
        }
    }
    let total: f32 = sum.iter().sum();
    if total > 1e-6 {
        let inv = 1.0 / total;
        sum.map(|v| v * inv)
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

fn point_to_segment_xy_dist_sq(px: f32, py: f32, a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    let t = if len2 > 1e-8 {
        (((px - a[0]) * abx + (py - a[1]) * aby) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = px - (a[0] + abx * t);
    let dy = py - (a[1] + aby * t);
    dx * dx + dy * dy
}

fn point_in_tri_xy(px: f32, py: f32, a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let d1 = (px - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (py - b[1]);
    let d2 = (px - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (py - c[1]);
    let d3 = (px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1]);
    let has_neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
    let has_pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
    !(has_neg && has_pos)
}

fn point_to_tri_xy_dist_sq(px: f32, py: f32, a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    if point_in_tri_xy(px, py, a, b, c) {
        return 0.0;
    }
    point_to_segment_xy_dist_sq(px, py, a, b)
        .min(point_to_segment_xy_dist_sq(px, py, b, c))
        .min(point_to_segment_xy_dist_sq(px, py, c, a))
}

struct LocalRoadEdgeDistField {
    tris_xy: Vec<[[f32; 2]; 3]>,
    grid: HashMap<(i32, i32), Vec<u32>>,
    cell_m: f32,
}

impl LocalRoadEdgeDistField {
    fn build(
        padded_shoulder: &[Section1RoadTri],
        road_tris: &[WorldTri],
        bounds_m: [f32; 3],
        pad_m: f32,
    ) -> Self {
        let cell_m = 4.0f32;
        let qmin_x = bounds_m[0] - pad_m;
        let qmax_x = bounds_m[0] + bounds_m[2] + pad_m;
        let qmin_y = bounds_m[1] - pad_m;
        let qmax_y = bounds_m[1] + bounds_m[2] + pad_m;
        let mut tris_xy: Vec<[[f32; 2]; 3]> = Vec::new();
        if padded_shoulder.is_empty() {
            for &(a, b, c) in road_tris {
                let min_x = a[0].min(b[0]).min(c[0]);
                let max_x = a[0].max(b[0]).max(c[0]);
                let min_y = a[1].min(b[1]).min(c[1]);
                let max_y = a[1].max(b[1]).max(c[1]);
                if max_x >= qmin_x && min_x <= qmax_x && max_y >= qmin_y && min_y <= qmax_y {
                    tris_xy.push([[a[0], a[1]], [b[0], b[1]], [c[0], c[1]]]);
                }
            }
        } else {
            tris_xy.extend(padded_shoulder.iter().map(|t| {
                [
                    [t.pos[0][0], t.pos[0][1]],
                    [t.pos[1][0], t.pos[1][1]],
                    [t.pos[2][0], t.pos[2][1]],
                ]
            }));
        }
        let mut grid: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (ti, tri) in tris_xy.iter().enumerate() {
            let cx0 = (tri[0][0].min(tri[1][0]).min(tri[2][0]) / cell_m).floor() as i32;
            let cx1 = (tri[0][0].max(tri[1][0]).max(tri[2][0]) / cell_m).floor() as i32;
            let cy0 = (tri[0][1].min(tri[1][1]).min(tri[2][1]) / cell_m).floor() as i32;
            let cy1 = (tri[0][1].max(tri[1][1]).max(tri[2][1]) / cell_m).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    grid.entry((cx, cy)).or_default().push(ti as u32);
                }
            }
        }
        Self {
            tris_xy,
            grid,
            cell_m,
        }
    }

    fn distance_m(&self, wx_m: f32, wy_m: f32, max_d_m: f32) -> f32 {
        if self.tris_xy.is_empty() {
            return f32::INFINITY;
        }
        let r = (max_d_m / self.cell_m).ceil() as i32;
        let cx = (wx_m / self.cell_m).floor() as i32;
        let cy = (wy_m / self.cell_m).floor() as i32;
        let mut best_d2 = max_d_m * max_d_m;
        let mut found = false;
        for dy in -r..=r {
            for dx in -r..=r {
                let Some(list) = self.grid.get(&(cx + dx, cy + dy)) else {
                    continue;
                };
                for &ti in list {
                    let t = &self.tris_xy[ti as usize];
                    let d2 = point_to_tri_xy_dist_sq(wx_m, wy_m, t[0], t[1], t[2]);
                    if d2 <= best_d2 {
                        best_d2 = d2;
                        found = true;
                        if best_d2 <= 1e-8 {
                            return 0.0;
                        }
                    }
                }
            }
        }
        if found { best_d2.sqrt() } else { f32::INFINITY }
    }
}

struct WorldPavingTri {
    pts_xy: [[f32; 2]; 3],
    slot_idx: u16,
    tile_m: f32,
}

struct WorldSpacePavingOverlay {
    tris: Vec<WorldPavingTri>,
    grid: HashMap<(i32, i32), Vec<u32>>,
    cell_m: f32,
}

impl WorldSpacePavingOverlay {
    fn rewrite_section1_tris(&self, tris: &mut [Section1RoadTri]) {
        for tri in tris {
            let cx = (tri.pos[0][0] + tri.pos[1][0] + tri.pos[2][0]) / 3.0;
            let cy = (tri.pos[0][1] + tri.pos[1][1] + tri.pos[2][1]) / 3.0;
            let gx = (cx / self.cell_m).floor() as i32;
            let gy = (cy / self.cell_m).floor() as i32;
            let Some(cands) = self.grid.get(&(gx, gy)) else {
                continue;
            };
            if let Some(hit) = cands
                .iter()
                .map(|&ti| &self.tris[ti as usize])
                .find(|pt| point_in_tri_xy(cx, cy, pt.pts_xy[0], pt.pts_xy[1], pt.pts_xy[2]))
            {
                tri.material_slot = hit.slot_idx;
                let inv = 1.0 / hit.tile_m.max(1e-3);
                for k in 0..3 {
                    tri.uv0[k] = [tri.pos[k][0] * inv, tri.pos[k][1] * inv];
                    tri.edge_u[k] = 0.5;
                }
            }
        }
    }
}

/// Cook dedicated `WS_*` `RoadSimpleCookedSlot`s for any `vc.R >= 240` world-space cobble/paving
/// submeshes (e.g. `pt_06` plazas) and index their triangles so ground `Section 1` UVs switch
/// to seamless planar world coordinates matching the terrain cobble scale.
fn emit_world_space_paving_overlay(
    input: &ExtractedTerrainCookInput<'_>,
    surface_textures: &mut StageTerrainSurfaceTextures,
    mat_counter: &AtomicUsize,
) -> Result<Option<WorldSpacePavingOverlay>> {
    if !input.donors.has_any() || input.prm_assets.is_empty() {
        return Ok(None);
    }
    let tile_m = world_cobble_tile_m(input.terrain_tiling);
    let pkgs = input.wrcg_fs.open_pkg_collection().ok();
    let tex_road_dir = input.env_dir.join("Textures").join("Road");
    let mat_road_dir = input.env_dir.join("Materials").join("Road");
    let mut slot_by_uri: HashMap<String, u16> = HashMap::new();
    let mut tris: Vec<WorldPavingTri> = Vec::new();
    for asset in input.prm_assets {
        if asset.kind == PrmSourceKind::SplineSkinned {
            continue;
        }
        for sec in &asset.prm.sections {
            let Some(lod0) = sec.lods.first() else {
                continue;
            };
            for sub in &lod0.submeshes {
                let Some(pm) = asset.prm.materials.get(sub.material_index as usize) else {
                    continue;
                };
                if !is_world_space_paving_submesh(sub, pm) {
                    continue;
                }
                let Some(diff_uri) = pm.world_diffuse_map() else {
                    continue;
                };
                let key = normalize_vpath_key(diff_uri);
                let slot_idx = if let Some(&existing) = slot_by_uri.get(&key) {
                    existing
                } else {
                    let Some(cooked) = cook_world_paving_slot(&WorldPavingSlotInput {
                        input,
                        pkgs: pkgs.as_ref(),
                        tex_road_dir: &tex_road_dir,
                        mat_road_dir: &mat_road_dir,
                        surface_textures,
                        idx: slot_by_uri.len(),
                        diff_uri,
                        nrm_uri: pm.world_normal_map(),
                        tile_m,
                    })?
                    else {
                        continue;
                    };
                    let idx = surface_textures.road_simple_slots.len() as u16;
                    surface_textures.road_simple_slots.push(cooked.slot);
                    surface_textures
                        .road_simple_slot_lumas
                        .push(cooked.interior_mean_srgb_luma);
                    mat_counter.fetch_add(1, Ordering::Relaxed);
                    slot_by_uri.insert(key, idx);
                    idx
                };
                let world_pts: Vec<[f32; 2]> = sub
                    .positions
                    .iter()
                    .map(|&p| {
                        let wp = sec.transform.transform_point3(Vec3::from_array(p));
                        [wp.x, wp.y]
                    })
                    .collect();
                for tri in sub.indices.as_chunks::<3>().0 {
                    let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    if i0 < world_pts.len() && i1 < world_pts.len() && i2 < world_pts.len() {
                        tris.push(WorldPavingTri {
                            pts_xy: [world_pts[i0], world_pts[i1], world_pts[i2]],
                            slot_idx,
                            tile_m,
                        });
                    }
                }
            }
        }
    }
    if tris.is_empty() {
        return Ok(None);
    }
    let cell_m = 16.0f32;
    let mut grid: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
    for (ti, tri) in tris.iter().enumerate() {
        let p = tri.pts_xy;
        let cx0 = (p[0][0].min(p[1][0]).min(p[2][0]) / cell_m).floor() as i32;
        let cx1 = (p[0][0].max(p[1][0]).max(p[2][0]) / cell_m).floor() as i32;
        let cy0 = (p[0][1].min(p[1][1]).min(p[2][1]) / cell_m).floor() as i32;
        let cy1 = (p[0][1].max(p[1][1]).max(p[2][1]) / cell_m).floor() as i32;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                grid.entry((cx, cy)).or_default().push(ti as u32);
            }
        }
    }
    Ok(Some(WorldSpacePavingOverlay { tris, grid, cell_m }))
}

struct WorldPavingSlotInput<'a> {
    input: &'a ExtractedTerrainCookInput<'a>,
    pkgs: Option<&'a wrcg_formats::pkg::PkgCollection>,
    tex_road_dir: &'a Path,
    mat_road_dir: &'a Path,
    surface_textures: &'a StageTerrainSurfaceTextures,
    idx: usize,
    diff_uri: &'a str,
    nrm_uri: Option<&'a str>,
    tile_m: f32,
}

fn write_world_paving_normal_asset(
    ctx: &WorldPavingSlotInput<'_>,
) -> Result<CookedTextureAssetWithRgba> {
    let input = ctx.input;
    let Some(n_uri) = ctx.nrm_uri else {
        return Ok((ctx.surface_textures.flat_normal.clone(), None));
    };
    let Some((nw, nh, nrgba)) = decode_native_layer_normal_ptx(input.wrcg_fs, ctx.pkgs, n_uri)
    else {
        return Ok((ctx.surface_textures.flat_normal.clone(), None));
    };
    let (rnw, rnh, rnrgba) =
        downsample_normal_rgba8_to_max_dim(nrgba, nw, nh, ROAD_SIMPLE_TEXTURE_MAX_DIM);
    let n_obj = format!("T_{}RoadWorldPaveN_{:02}", input.stage_name, ctx.idx);
    let n_pkg = format!("{}/Textures/Road/{n_obj}", input.env_ue_base);
    let n_mips = build_bc5_normal_mip_chain(&rnrgba, rnw, rnh)?;
    Texture2DAsset::new(
        n_pkg.clone(),
        n_obj.clone(),
        PixelFormat::Bc5,
        rnw as i32,
        rnh as i32,
        false,
        n_mips,
    )
    .write_to_files(&ctx.tex_road_dir.join(format!("{n_obj}.uasset")))?;
    Ok((Some((n_pkg, n_obj)), Some((rnw, rnh, rnrgba))))
}

fn cook_world_paving_slot(ctx: &WorldPavingSlotInput<'_>) -> Result<Option<CookedRoadSimpleSlot>> {
    let input = ctx.input;
    let Ok(diff_raw) = input.wrcg_fs.read_bytes_with_pkg(ctx.diff_uri, ctx.pkgs) else {
        return Ok(None);
    };
    let Ok(diff_ptx) = read_ptx(&diff_raw) else {
        return Ok(None);
    };
    let Some(dm0) = diff_ptx.mips.first() else {
        return Ok(None);
    };
    let Ok(diff_rgba) = decode_surface_rgba8(diff_ptx.format, dm0.width, dm0.height, &dm0.data)
    else {
        return Ok(None);
    };
    let (bw, bh, mut brgba) = downsample_rgba8_to_max_dim(
        diff_rgba,
        dm0.width,
        dm0.height,
        ROAD_SIMPLE_TEXTURE_MAX_DIM,
    );
    for px in brgba.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    fs::create_dir_all(ctx.tex_road_dir)?;
    fs::create_dir_all(ctx.mat_road_dir)?;
    let b_obj = format!("T_{}RoadWorldPaveB_{:02}", input.stage_name, ctx.idx);
    let b_pkg = format!("{}/Textures/Road/{b_obj}", input.env_ue_base);
    let b_mips = build_bc1_mip_chain(&brgba, bw, bh)?;
    Texture2DAsset::new(
        b_pkg.clone(),
        b_obj.clone(),
        PixelFormat::Dxt1,
        bw as i32,
        bh as i32,
        true,
        b_mips,
    )
    .write_to_files(&ctx.tex_road_dir.join(format!("{b_obj}.uasset")))?;
    let (n_pair, nrm_rgba_opt) = write_world_paving_normal_asset(ctx)?;
    // Match `M_ServiceParkTerrain` cobblestone ORM (AO floor 190 vs tarmac road 150) and
    // specular so plaza road paving aligns cleanly in brightness with surrounding terrain cobbles.
    let nrm_slice = nrm_rgba_opt
        .as_ref()
        .map(|(w, h, buf)| (*w, *h, buf.as_slice()));
    let (orm_dim, orm_rgba) = build_service_park_layer_orm_rgba(
        Some((bw, bh, brgba.as_slice())),
        nrm_slice,
        TERRAIN_ORM_ROUGH_MIN_HARD,
    );
    let l_obj = format!("T_{}RoadWorldPaveL_{:02}", input.stage_name, ctx.idx);
    let l_pkg = format!("{}/Textures/Road/{l_obj}", input.env_ue_base);
    let l_pair =
        write_inline_bc1_tile_tex(&orm_rgba, orm_dim, false, &l_pkg, &l_obj, ctx.tex_road_dir)?;
    let orm_pair = Some(l_pair);
    let mi_obj = format!("MI_{}RoadWorldPave_{:02}", input.stage_name, ctx.idx);
    let mi_pkg = format!("{}/Materials/Road/{mi_obj}", input.env_ue_base);
    let req = TextureCloneRequest {
        target_package_path: mi_pkg.clone(),
        target_object_name: mi_obj.clone(),
        diffuse: Some((b_pkg.clone(), b_obj.clone())),
        normal: n_pair.clone(),
        orm: orm_pair.clone(),
        tint_rgba: Some([1.0, 1.0, 1.0, 1.0]),
        specular: Some(terrain_section0_specular(RoadSurfaceClass::Tarmac)),
        ..Default::default()
    };
    if !input.donors.clone_and_write(
        DonorArchetype::Opaque,
        &req,
        &ctx.mat_road_dir.join(format!("{mi_obj}.uasset")),
    )? {
        return Ok(None);
    }
    let interior_mean_srgb_luma = compute_road_interior_mean_srgb_luma(&brgba, bw, bh);
    Ok(Some(CookedRoadSimpleSlot {
        slot: RoadSimpleCookedSlot {
            material_ref: StaticMeshMaterialRef {
                package_path: mi_pkg,
                asset_name: mi_obj,
                slot_name: "RoadMat".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
            v_scale: 1.0,
            diffuse_uri_key: normalize_vpath_key(ctx.diff_uri),
            road_blend_layer: Some(TerrainPbrLayerSpec {
                color: Some((b_pkg, b_obj)),
                normal: n_pair,
                packed_orm: orm_pair,
                size_m: Some(ctx.tile_m),
                normal_intensity: Some(1.0),
            }),
            surface_class: RoadSurfaceClass::Tarmac,
        },
        interior_mean_srgb_luma,
    }))
}

fn build_tile_road_blend_choice(
    slot_idx: usize,
    road_slots: &[RoadSimpleCookedSlot],
    road_slot_lumas: &[f32],
) -> Option<TileRoadBlendChoice> {
    let slot = road_slots.get(slot_idx)?;
    let layer = slot.road_blend_layer.clone()?;
    let mean_srgb_luma = road_slot_lumas.get(slot_idx).copied()?;
    let mut params = road_blend_surface_params(RoadSurfaceClass::Tarmac);
    if let Some(sz) = layer.size_m {
        params.layer_size_m = sz;
    }
    Some(TileRoadBlendChoice {
        slot_idx,
        layer,
        params,
        mean_srgb_luma,
    })
}

fn select_tile_road_blend_slot(
    clipped_sec1: &[Section1RoadTri],
    road_slots: &[RoadSimpleCookedSlot],
    road_slot_lumas: &[f32],
    is_snow: bool,
) -> Option<TileRoadBlendChoice> {
    // Restrict `Material4 = RoadBlend` strictly to non-snow `Tarmac` surfaces; gravel & snow
    // stages keep all 4 real `.PWS` terrain layers and use masked pebble/snow road edges instead.
    if is_snow {
        return None;
    }
    let is_tarmac_blend = |s: &RoadSimpleCookedSlot| {
        s.surface_class == RoadSurfaceClass::Tarmac && s.road_blend_layer.is_some()
    };
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for tri in clipped_sec1 {
        let idx = usize::from(tri.material_slot);
        if road_slots.get(idx).is_some_and(is_tarmac_blend) {
            *counts.entry(idx).or_insert(0) += 1;
        }
    }
    let best_idx = if let Some((i, _)) = counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
    {
        i
    } else if clipped_sec1.is_empty() && road_slots.first().is_some_and(is_tarmac_blend) {
        0
    } else {
        return None;
    };
    build_tile_road_blend_choice(best_idx, road_slots, road_slot_lumas)
}

struct PartitionedSection0Shoulders {
    primary: Vec<Section1RoadTri>,
    secondary: Vec<(usize, Vec<Section1RoadTri>)>,
}

/// Split a tile's `section0_shoulder_tris` (`s1`) so any incompatible-luma tarmac slot that has
/// its own `RoadBlend` layer emits a dedicated `_S{slot:02}` shoulder section bound to that
/// slot's matching `RoadBlend` texture, while skipped bright concrete slabs (`road_blend_layer =
/// None`) and compatible-luma slots stay in primary `s1`.
fn partition_section0_shoulders(
    shoulder_tris: &[Section1RoadTri],
    primary_choice: Option<&TileRoadBlendChoice>,
    road_slots: &[RoadSimpleCookedSlot],
    road_slot_lumas: &[f32],
) -> PartitionedSection0Shoulders {
    let Some(primary) = primary_choice else {
        return PartitionedSection0Shoulders {
            primary: shoulder_tris.to_vec(),
            secondary: Vec::new(),
        };
    };
    let mut primary_tris = Vec::with_capacity(shoulder_tris.len());
    let mut secondary_map: BTreeMap<usize, Vec<Section1RoadTri>> = BTreeMap::new();
    for &tri in shoulder_tris {
        let slot_idx = usize::from(tri.material_slot);
        if slot_idx != primary.slot_idx
            && let Some(slot) = road_slots.get(slot_idx)
            && slot.surface_class == RoadSurfaceClass::Tarmac
            && slot.road_blend_layer.is_some()
            && road_slot_lumas.get(slot_idx).is_some_and(|&sec_luma| {
                (sec_luma - primary.mean_srgb_luma).abs() > ROAD_BLEND_MAX_LUMA_DIFF
            })
        {
            secondary_map.entry(slot_idx).or_default().push(tri);
        } else {
            primary_tris.push(tri);
        }
    }
    PartitionedSection0Shoulders {
        primary: primary_tris,
        secondary: secondary_map.into_iter().collect(),
    }
}

const WALL_TARMAC_APRON_MAX_ROAD_DIST_M: f32 = 3.0;

fn sample_raw_pws_primary_layer(
    splat_tiles: &[wrcg_formats::terrain_extract::PwsSplatTile],
    wx_m: f32,
    wy_m: f32,
    layer_zero_id: Option<u8>,
) -> Option<u8> {
    let remap = |raw: u8| -> u8 {
        let id = raw & 0x7F;
        if id == 0 {
            layer_zero_id.unwrap_or(0)
        } else {
            id
        }
    };
    for tile in splat_tiles.iter().rev() {
        let n = tile.node;
        if wx_m < n.x0_m
            || wx_m > n.x0_m + n.size_m
            || wy_m < n.y0_m
            || wy_m > n.y0_m + n.size_m
            || tile.splat.len() < PWS_SPLAT_DIM * PWS_SPLAT_DIM
            || n.size_m <= 1e-4
        {
            continue;
        }
        let inv = 1.0 / n.size_m;
        let tx = ((wx_m - n.x0_m) * inv).clamp(0.0, 1.0);
        let ty = ((wy_m - n.y0_m) * inv).clamp(0.0, 1.0);
        let sx = (2 + (tx * 63.0).round() as usize).min(PWS_SPLAT_DIM - 1);
        let sy = (2 + ((1.0 - ty) * 63.0).round() as usize).min(PWS_SPLAT_DIM - 1);
        let [raw_l0, raw_l1, raw_w0] = tile.splat[sy * PWS_SPLAT_DIM + sx];
        if raw_l0 == 0xFF {
            continue;
        }
        let eff_l1 = if raw_l1 == 0xFF { raw_l0 } else { raw_l1 };
        let primary = if raw_w0 >= 128 { raw_l0 } else { eff_l1 };
        return Some(remap(primary));
    }
    None
}

fn is_wall_bounded_tarmac_apron_vertex(
    wx_m: f32,
    wy_m: f32,
    wz_m: f32,
    d_shoulder_m: f32,
    args: &ServiceParkTileBakeArgs<'_>,
    dist_fields: &ServiceParkRoadDistFields,
    splat_tiles: &[wrcg_formats::terrain_extract::PwsSplatTile],
) -> bool {
    if attenuate_mismatched_road_blend(
        1.0,
        wx_m,
        wy_m,
        dist_fields.mismatched_road_blend_fields.as_ref(),
    ) < 0.5
    {
        return false;
    }
    let Some(grid) = args.wall_curb_grid else {
        return false;
    };
    if !grid.is_near_xy_z(wx_m, wy_m, wz_m, WALL_CURB_TARMAC_EDGE_RADIUS_M) {
        return false;
    }
    if d_shoulder_m <= 1e-3 {
        return true;
    }
    if let Some(rf) = dist_fields.road_tris_dist.as_ref() {
        let d_road_m = rf.distance_m(wx_m, wy_m, WALL_TARMAC_APRON_MAX_ROAD_DIST_M);
        if d_road_m <= 1e-3 {
            return true;
        }
        return d_road_m <= WALL_TARMAC_APRON_MAX_ROAD_DIST_M
            && sample_raw_pws_primary_layer(splat_tiles, wx_m, wy_m, args.spt.layer_zero_id)
                .is_some_and(|id| args.spt.tarmac_layer_ids[usize::from(id)]);
    }
    false
}

fn stabilize_full_road_blend_tarmac_vc(
    vc: &mut [u8; 4],
    top4: [u8; 4],
    tarmac_layer_ids: &[bool; 128],
    w_road: f32,
) {
    if w_road < 0.99 {
        return;
    }
    // UE5 FColor BGRA8 = [B, G, R, A]: keep the underlying tarmac channel at 255 when A = 255 so
    // linear triangle interpolation toward a pure tarmac vertex never leaks weight onto Lyr0 grass.
    if tarmac_layer_ids[usize::from(top4[2] & 0x7F)] {
        vc[0] = 255;
    } else if tarmac_layer_ids[usize::from(top4[1] & 0x7F)] {
        vc[1] = 255;
    }
}

struct ShoulderVcParams<'a> {
    choice: Option<&'a TileRoadBlendChoice>,
    top4: [u8; 4],
    query_ids: [u8; 4],
    blur_sigma_m: f32,
    mismatched_road_blend_fields: Option<&'a (LocalRoadEdgeDistField, LocalRoadEdgeDistField)>,
}

fn compute_service_park_shoulder_vc_for_tris(
    shoulder_tris: &[Section1RoadTri],
    args: &ServiceParkTileBakeArgs<'_>,
    input: &ExtractedTerrainCookInput<'_>,
    params: &ShoulderVcParams<'_>,
) -> Vec<[[u8; 4]; 3]> {
    shoulder_tris
        .iter()
        .map(|tri| {
            let mut cols = [[0u8; 4]; 3];
            for (k, col_out) in cols.iter_mut().enumerate() {
                let wx_m = tri.pos[k][0];
                let wy_m = tri.pos[k][1];
                let t_out = tri.outer_weight[k].clamp(0.0, 1.0);
                let base_w = sample_blurred_pws_terrain_weights(
                    &input.terrain.splat_tiles,
                    wx_m,
                    wy_m,
                    params.query_ids,
                    args.spt.layer_zero_id,
                    params.blur_sigma_m,
                );
                if let Some(choice) = params.choice {
                    let wz_m = tri.pos[k][2];
                    let wall_or_curb_bounded = args.wall_curb_grid.is_some_and(|grid| {
                        grid.is_near_xy_z(wx_m, wy_m, wz_m, WALL_CURB_TARMAC_EDGE_RADIUS_M)
                    });
                    let mut w_road = if wall_or_curb_bounded {
                        1.0
                    } else {
                        compute_shoulder_road_blend_weight(wx_m, wy_m, t_out, choice.params)
                    };
                    if w_road > 0.0 {
                        w_road = attenuate_mismatched_road_blend(
                            w_road,
                            wx_m,
                            wy_m,
                            params.mismatched_road_blend_fields,
                        );
                    }
                    let keep = 1.0 - w_road;
                    let mut vc = encode_service_park_terrain_vc_bgra_with_macro(
                        0.0,
                        [base_w[0] * keep, base_w[1] * keep, base_w[2] * keep, w_road],
                    );
                    stabilize_full_road_blend_tarmac_vc(
                        &mut vc,
                        params.top4,
                        &args.spt.tarmac_layer_ids,
                        w_road,
                    );
                    *col_out = vc;
                } else {
                    let weights = [
                        (1.0 - t_out) + base_w[0] * t_out,
                        base_w[1] * t_out,
                        base_w[2] * t_out,
                        base_w[3] * t_out,
                    ];
                    *col_out = encode_service_park_terrain_vc_bgra_with_macro(0.0, weights);
                }
            }
            cols
        })
        .collect()
}

const ROAD_CORRIDOR_TOP4_RADIUS_M: f32 = 12.0;
const ROAD_CORRIDOR_TOP4_GRID: usize = 32;
const TARMAC_PROTECT_TOP4_GRID: usize = 64;

fn sample_pws_splat_pair(
    splat_tiles: &[wrcg_formats::terrain_extract::PwsSplatTile],
    wx: f32,
    wy: f32,
    layer_zero_id: Option<u8>,
) -> Option<(u8, u8, f64)> {
    let remap = |raw: u8| {
        let id = raw & 0x7F;
        if id == 0 {
            layer_zero_id.unwrap_or(0)
        } else {
            id
        }
    };
    for tile in splat_tiles.iter().rev() {
        let n = tile.node;
        if wx < n.x0_m
            || wx > n.x0_m + n.size_m
            || wy < n.y0_m
            || wy > n.y0_m + n.size_m
            || tile.splat.len() < PWS_SPLAT_DIM * PWS_SPLAT_DIM
            || n.size_m <= 1e-4
        {
            continue;
        }
        let inv = 1.0 / n.size_m;
        let tx = ((wx - n.x0_m) * inv).clamp(0.0, 1.0);
        let ty = ((wy - n.y0_m) * inv).clamp(0.0, 1.0);
        let sx = (2 + (tx * 63.0).round() as usize).min(PWS_SPLAT_DIM - 1);
        let sy = (2 + ((1.0 - ty) * 63.0).round() as usize).min(PWS_SPLAT_DIM - 1);
        let [raw_l0, raw_l1, raw_w0] = tile.splat[sy * PWS_SPLAT_DIM + sx];
        if (raw_l0 & 0x80) != 0 {
            return None;
        }
        let l0 = remap(raw_l0);
        let l1 = if raw_l1 == 0xFF { l0 } else { remap(raw_l1) };
        let w0 = f64::from(raw_w0) / 255.0;
        return Some((l0, l1, w0));
    }
    None
}

fn promote_pws_tarmac_layer_into_top3(
    top4: [u8; 4],
    bounds_m: [f32; 3],
    splat_tiles: &[wrcg_formats::terrain_extract::PwsSplatTile],
    spt: &ServiceParkTerrainSharedAssets,
) -> [u8; 4] {
    if splat_tiles.is_empty() {
        return top4;
    }
    let mut weights = [0.0f64; 128];
    let step = bounds_m[2] / TARMAC_PROTECT_TOP4_GRID as f32;
    for gy in 0..TARMAC_PROTECT_TOP4_GRID {
        let wy = bounds_m[1] + (gy as f32 + 0.5) * step;
        for gx in 0..TARMAC_PROTECT_TOP4_GRID {
            let wx = bounds_m[0] + (gx as f32 + 0.5) * step;
            if let Some((l0, l1, w0)) =
                sample_pws_splat_pair(splat_tiles, wx, wy, spt.layer_zero_id)
            {
                weights[usize::from(l0)] += w0;
                weights[usize::from(l1)] += 1.0 - w0;
            }
        }
    }
    let is_tarmac = |id: u8| spt.tarmac_layer_ids[usize::from(id & 0x7F)];
    let Some(tarmac_id) = spt
        .valid_layer_ids
        .iter()
        .copied()
        .filter(|&id| {
            is_tarmac(id) && weights[usize::from(id & 0x7F)] > 0.0 && !top4[..3].contains(&id)
        })
        .max_by(|&a, &b| {
            weights[usize::from(a & 0x7F)]
                .total_cmp(&weights[usize::from(b & 0x7F)])
                .then_with(|| b.cmp(&a))
        })
    else {
        return top4;
    };
    let Some(evict_slot) = [1usize, 2usize]
        .into_iter()
        .filter(|&s| !is_tarmac(top4[s]))
        .min_by(|&a, &b| {
            weights[usize::from(top4[a] & 0x7F)]
                .total_cmp(&weights[usize::from(top4[b] & 0x7F)])
                .then_with(|| b.cmp(&a))
        })
    else {
        return top4;
    };
    if evict_slot == 2 {
        [top4[0], top4[1], tarmac_id, top4[2]]
    } else {
        [top4[0], top4[2], tarmac_id, top4[1]]
    }
}

/// Keep `top4[0]` (`Material1`) and `top4[1]` (`Material2`, tile-dominant off-road layer) pinned
/// on gravel/snow road-touching tiles, and only swap `top4[2]` vs `top4[3]` so the layer with
/// higher road-corridor `.PWS` weight (within `12 m` of `road_tris`) avoids `Material4` (which
/// lacks exposed `Specular` / `AlbedoControls` / `Tint` / `BaseColorAOBlend` on
/// `MI_AlsaceServiceParkTerrain`) without causing off-road field checkerboard seams (`ee_08`).
fn prioritize_road_corridor_top4_layers(
    top4: [u8; 4],
    bounds_m: [f32; 3],
    splat_tiles: &[wrcg_formats::terrain_extract::PwsSplatTile],
    road_tris: &[WorldTri],
    layer_zero_id: Option<u8>,
) -> [u8; 4] {
    if road_tris.is_empty() || splat_tiles.is_empty() {
        return top4;
    }
    let field =
        LocalRoadEdgeDistField::build(&[], road_tris, bounds_m, ROAD_CORRIDOR_TOP4_RADIUS_M);
    let mut weights = [0.0f64; 128];
    let step = bounds_m[2] / ROAD_CORRIDOR_TOP4_GRID as f32;
    let mut any_hit = false;
    for gy in 0..ROAD_CORRIDOR_TOP4_GRID {
        let wy = bounds_m[1] + (gy as f32 + 0.5) * step;
        for gx in 0..ROAD_CORRIDOR_TOP4_GRID {
            let wx = bounds_m[0] + (gx as f32 + 0.5) * step;
            if field.distance_m(wx, wy, ROAD_CORRIDOR_TOP4_RADIUS_M) > ROAD_CORRIDOR_TOP4_RADIUS_M {
                continue;
            }
            if let Some((l0, l1, w0)) = sample_pws_splat_pair(splat_tiles, wx, wy, layer_zero_id) {
                weights[usize::from(l0)] += w0;
                weights[usize::from(l1)] += 1.0 - w0;
                any_hit = true;
            }
        }
    }
    if !any_hit {
        return top4;
    }
    if weights[usize::from(top4[3])] > weights[usize::from(top4[2])] {
        [top4[0], top4[1], top4[3], top4[2]]
    } else {
        top4
    }
}

fn find_planar_road_simple_slot(
    road_slots: &[RoadSimpleCookedSlot],
    surface_class: RoadSurfaceClass,
) -> Option<u16> {
    road_slots
        .iter()
        .position(|s| {
            s.surface_class == surface_class
                && s.material_ref.asset_name.ends_with("RoadSimplePlanar")
        })
        .map(|i| i as u16)
}

fn promote_section0_tris_to_planar_slot<F>(
    tile: &TerrainTile,
    mut should_promote: F,
    planar_slot: u16,
    planar_uv_tile_m: [f32; 2],
    shift_m: [f32; 3],
) -> (Option<TerrainTile>, Vec<Section1RoadTri>)
where
    F: FnMut(usize, [u32; 3]) -> bool,
{
    let tris = tile.indices.as_chunks::<3>().0;
    if !tris
        .iter()
        .enumerate()
        .any(|(ti, &tri)| should_promote(ti, tri))
    {
        return (None, Vec::new());
    }
    let inv_u = 1.0 / planar_uv_tile_m[0].max(1e-3);
    let inv_v = 1.0 / planar_uv_tile_m[1].max(1e-3);
    let mut kept_indices = Vec::with_capacity(tile.indices.len());
    let mut promoted = Vec::new();
    for (ti, &tri) in tris.iter().enumerate() {
        if should_promote(ti, tri) {
            let [a, b, c] = tri.map(|i| i as usize);
            let mut pos = [[0.0f32; 3]; 3];
            let mut nrm = [[0.0f32; 3]; 3];
            let mut uv0 = [[0.0f32; 2]; 3];
            for (k, vi) in [a, b, c].into_iter().enumerate() {
                let p = tile.positions_cm[vi];
                let wx = p[0] * 0.01 + shift_m[0];
                let wy = -p[1] * 0.01 + shift_m[1];
                let wz = p[2] * 0.01 + shift_m[2];
                pos[k] = [wx, wy, wz];
                let n = tile.normals[vi];
                let mut nw = Vec3::new(n[0], -n[1], n[2]).normalize_or(Vec3::Z);
                if nw.z < 0.0 {
                    nw = -nw;
                }
                nrm[k] = nw.to_array();
                uv0[k] = [wx * inv_u, wy * inv_v];
            }
            promoted.push(Section1RoadTri {
                pos,
                nrm,
                uv0,
                outer_weight: [0.0; 3],
                edge_u: [0.5; 3],
                material_slot: planar_slot,
            });
        } else {
            kept_indices.extend_from_slice(&tri);
        }
    }
    let filtered = TerrainTile {
        tile_x: tile.tile_x,
        tile_y: tile.tile_y,
        positions_cm: tile.positions_cm.clone(),
        normals: tile.normals.clone(),
        indices: kept_indices,
    };
    (Some(filtered), promoted)
}

/// Promote `Section 0` triangles where all 3 vertices are wall-bounded tarmac apron vertices
/// into `RoadSimplePlanar` (`Section 1`, `M_Simple` `Specular = 0.22`) using world-space planar
/// UVs matching `rescale_planar_section1_uvs`. Leaves `positions_cm` untouched so `sec0_vc`
/// indices stay 100% aligned, and returns `(None, Vec::new())` when no triangles qualify.
fn promote_wall_bounded_tarmac_apron_tris(
    tile: &TerrainTile,
    sec0_wall_apron: &[bool],
    planar_slot: u16,
    planar_uv_tile_m: [f32; 2],
    shift_m: [f32; 3],
) -> (Option<TerrainTile>, Vec<Section1RoadTri>) {
    if sec0_wall_apron.len() < tile.positions_cm.len() || !sec0_wall_apron.iter().any(|&flag| flag)
    {
        return (None, Vec::new());
    }
    promote_section0_tris_to_planar_slot(
        tile,
        |_ti, tri| {
            tri.into_iter()
                .all(|i| sec0_wall_apron.get(i as usize).copied().unwrap_or(false))
        },
        planar_slot,
        planar_uv_tile_m,
        shift_m,
    )
}

const HAIRPIN_GAP_PROMOTE_BFS_HOPS: usize = 3;

fn expand_opposing_hairpin_gap_vertices(
    tile: &TerrainTile,
    mask: &MaskedSec0HairpinGapMask,
    hops: usize,
) -> Vec<bool> {
    let vert_count = tile.positions_cm.len();
    let in_or_gap = |vi: usize| {
        mask.sec1_mask.get(vi).copied().unwrap_or(false)
            || mask
                .in_opposing_hairpin_gap
                .get(vi)
                .copied()
                .unwrap_or(false)
    };
    let mut expanded = vec![false; vert_count];
    for (vi, dst) in expanded.iter_mut().enumerate() {
        *dst = mask
            .in_opposing_hairpin_gap
            .get(vi)
            .copied()
            .unwrap_or(false);
    }
    let tris = tile.indices.as_chunks::<3>().0;
    for _ in 0..hops {
        let mut next = expanded.clone();
        let mut changed = false;
        for &tri in tris {
            let [a, b, c] = tri.map(|i| i as usize);
            if a >= vert_count || b >= vert_count || c >= vert_count {
                continue;
            }
            if !(in_or_gap(a) && in_or_gap(b) && in_or_gap(c)) {
                continue;
            }
            if expanded[a] || expanded[b] || expanded[c] {
                for vi in [a, b, c] {
                    if !next[vi] {
                        next[vi] = true;
                        changed = true;
                    }
                }
            }
        }
        expanded = next;
        if !changed {
            break;
        }
    }
    expanded
}

fn notch_third_vertex(tri: [u32; 3], promoted_verts: &[bool]) -> Option<usize> {
    let [a, b, c] = tri.map(|i| i as usize);
    let pa = promoted_verts.get(a).copied().unwrap_or(false);
    let pb = promoted_verts.get(b).copied().unwrap_or(false);
    let pc = promoted_verts.get(c).copied().unwrap_or(false);
    match (pa, pb, pc) {
        (false, true, true) => Some(a),
        (true, false, true) => Some(b),
        (true, true, false) => Some(c),
        _ => None,
    }
}

const HAIRPIN_NOTCH_SEAL_MIN_PINCH_TRIS: u32 = 3;

fn seal_hairpin_notch_tris(
    tile: &TerrainTile,
    mask: &MaskedSec0HairpinGapMask,
    promoted_tri: &mut [bool],
) {
    let vert_count = tile.positions_cm.len();
    let tris = tile.indices.as_chunks::<3>().0;
    let mut promoted_verts = vec![false; vert_count];
    for (ti, &tri) in tris.iter().enumerate() {
        if !promoted_tri[ti] {
            continue;
        }
        for vi in tri {
            let idx = vi as usize;
            if idx < vert_count {
                promoted_verts[idx] = true;
            }
        }
    }
    let mut pinch_tri_count = vec![0u32; vert_count];
    for (ti, &tri) in tris.iter().enumerate() {
        if promoted_tri[ti] {
            continue;
        }
        if let Some(u) = notch_third_vertex(tri, &promoted_verts)
            && u < vert_count
        {
            pinch_tri_count[u] += 1;
        }
    }
    for (ti, &tri) in tris.iter().enumerate() {
        if promoted_tri[ti] {
            continue;
        }
        if let Some(u) = notch_third_vertex(tri, &promoted_verts)
            && u < vert_count
            && mask.in_tight_crotch.get(u).copied().unwrap_or(false)
            && pinch_tri_count[u] >= HAIRPIN_NOTCH_SEAL_MIN_PINCH_TRIS
        {
            promoted_tri[ti] = true;
        }
    }
}

/// Promote narrow gravel `Section 0` wedge triangles trapped between opposing hairpin legs
/// (tile minimum `>= 6` core `gap_count >= 2` tris), expand 3 vertex-hops strictly within
/// `in_mask || gap`, then run one surgical notch-seal pass for 1-hop teeth sharing 2 promoted
/// vertices and a concave tight-crotch 3rd vertex with `>= 3` incident notch tris.
fn promote_opposing_hairpin_gap_tris(
    tile: &TerrainTile,
    mask: &MaskedSec0HairpinGapMask,
    planar_slot: u16,
    planar_uv_tile_m: [f32; 2],
    shift_m: [f32; 3],
) -> (Option<TerrainTile>, Vec<Section1RoadTri>) {
    if !has_promotable_opposing_hairpin_gap_tri(tile, mask) {
        return (None, Vec::new());
    }
    let expanded = expand_opposing_hairpin_gap_vertices(tile, mask, HAIRPIN_GAP_PROMOTE_BFS_HOPS);
    let in_or_gap = |vi: usize| {
        mask.sec1_mask.get(vi).copied().unwrap_or(false)
            || mask
                .in_opposing_hairpin_gap
                .get(vi)
                .copied()
                .unwrap_or(false)
    };
    let tris = tile.indices.as_chunks::<3>().0;
    let mut promoted_tri: Vec<bool> = tris
        .iter()
        .map(|&tri| {
            let [a, b, c] = tri.map(|i| i as usize);
            in_or_gap(a)
                && in_or_gap(b)
                && in_or_gap(c)
                && (expanded.get(a).copied().unwrap_or(false)
                    || expanded.get(b).copied().unwrap_or(false)
                    || expanded.get(c).copied().unwrap_or(false))
        })
        .collect();
    seal_hairpin_notch_tris(tile, mask, &mut promoted_tri);
    promote_section0_tris_to_planar_slot(
        tile,
        |ti, _| promoted_tri.get(ti).copied().unwrap_or(false),
        planar_slot,
        planar_uv_tile_m,
        shift_m,
    )
}

struct ServiceParkTileVertexColors {
    sec0_vc: Vec<[u8; 4]>,
    shoulder_vc: Vec<[[u8; 4]; 3]>,
    sec0_wall_apron: Vec<bool>,
}

const GRAVEL_FRINGE_INNER_M: f32 = 0.15;
const GRAVEL_FRINGE_OUTER_M: f32 = 0.85;

fn gravel_fringe_material1_weight(d_road_m: f32) -> f32 {
    if d_road_m <= GRAVEL_FRINGE_INNER_M {
        1.0
    } else if d_road_m >= GRAVEL_FRINGE_OUTER_M {
        0.0
    } else {
        1.0 - smoothstep01(
            (d_road_m - GRAVEL_FRINGE_INNER_M) / (GRAVEL_FRINGE_OUTER_M - GRAVEL_FRINGE_INNER_M),
        )
    }
}

fn build_mismatched_road_blend_sec1_fields_for_choice(
    clipped_sec1: &[Section1RoadTri],
    road_simple_slots: &[RoadSimpleCookedSlot],
    road_simple_slot_lumas: &[f32],
    bounds_m: [f32; 3],
    choice: Option<&TileRoadBlendChoice>,
) -> Option<(LocalRoadEdgeDistField, LocalRoadEdgeDistField)> {
    let choice = choice?;
    if clipped_sec1.is_empty() {
        return None;
    }
    let mut mismatched_tris: Vec<WorldTri> = Vec::new();
    let mut matched_tris: Vec<WorldTri> = Vec::new();
    for tri in clipped_sec1 {
        let slot_idx = usize::from(tri.material_slot);
        let Some(slot) = road_simple_slots.get(slot_idx) else {
            continue;
        };
        let world_tri = (tri.pos[0], tri.pos[1], tri.pos[2]);
        let is_matched = slot.surface_class == RoadSurfaceClass::Tarmac
            && slot.road_blend_layer.is_some()
            && road_simple_slot_lumas.get(slot_idx).is_some_and(|&luma| {
                (luma - choice.mean_srgb_luma).abs() <= ROAD_BLEND_MAX_LUMA_DIFF
            });
        if is_matched {
            matched_tris.push(world_tri);
        } else {
            mismatched_tris.push(world_tri);
        }
    }
    if mismatched_tris.is_empty() {
        return None;
    }
    let mismatched_field =
        LocalRoadEdgeDistField::build(&[], &mismatched_tris, bounds_m, ROAD_BLEND_MISMATCH_PAD_M);
    let matched_field =
        LocalRoadEdgeDistField::build(&[], &matched_tris, bounds_m, ROAD_BLEND_MISMATCH_PAD_M);
    Some((mismatched_field, matched_field))
}

fn build_mismatched_road_blend_sec1_fields(
    args: &ServiceParkTileBakeArgs<'_>,
) -> Option<(LocalRoadEdgeDistField, LocalRoadEdgeDistField)> {
    build_mismatched_road_blend_sec1_fields_for_choice(
        args.clipped_sec1,
        args.road_simple_slots,
        args.road_simple_slot_lumas,
        args.bounds_m,
        args.road_blend_slot.as_ref(),
    )
}

struct ServiceParkRoadDistFields {
    edge_dist: Option<LocalRoadEdgeDistField>,
    mismatched_road_blend_fields: Option<(LocalRoadEdgeDistField, LocalRoadEdgeDistField)>,
    road_tris_dist: Option<LocalRoadEdgeDistField>,
}

fn build_service_park_road_dist_fields(
    args: &ServiceParkTileBakeArgs<'_>,
    is_gravel_non_blend: bool,
) -> ServiceParkRoadDistFields {
    let edge_dist = args.road_blend_slot.as_ref().map(|choice| {
        LocalRoadEdgeDistField::build(
            args.padded_shoulder_tris,
            args.road_tris,
            args.bounds_m,
            choice.params.extend_m + 1.0,
        )
    });
    let mismatched_road_blend_fields = build_mismatched_road_blend_sec1_fields(args);
    let road_dist_pad_m = if args.road_blend_slot.is_some() && args.wall_curb_grid.is_some() {
        Some(WALL_TARMAC_APRON_MAX_ROAD_DIST_M)
    } else if is_gravel_non_blend {
        Some(GRAVEL_FRINGE_OUTER_M)
    } else {
        None
    };
    let road_tris_dist = road_dist_pad_m
        .map(|pad_m| LocalRoadEdgeDistField::build(&[], args.road_tris, args.bounds_m, pad_m));
    ServiceParkRoadDistFields {
        edge_dist,
        mismatched_road_blend_fields,
        road_tris_dist,
    }
}

fn compute_service_park_tile_vertex_colors(
    args: &ServiceParkTileBakeArgs<'_>,
    input: &ExtractedTerrainCookInput<'_>,
    top4: [u8; 4],
) -> ServiceParkTileVertexColors {
    let spt = args.spt;
    let is_gravel_non_blend = !args.is_snow
        && args.road_blend_slot.is_none()
        && spt.surface_class == RoadSurfaceClass::GravelOrDirt
        && !spt.roadside_is_olive;
    let blur_sigma_m = args
        .road_blend_slot
        .as_ref()
        .map_or(if args.is_snow { 1.6 } else { 1.2 }, |choice| {
            choice.params.splat_blur_sigma_m
        });
    let query_ids = if args.road_blend_slot.is_some() {
        // Reserve slot 3 (`A`) exclusively for `Material4 = RoadSurface` so terrain splats
        // never leak into the road-blend channel and `[w1, w2, w3]` always sum to 1.0 underneath.
        [top4[0], top4[1], top4[2], u8::MAX]
    } else {
        top4
    };
    let dist_fields = build_service_park_road_dist_fields(args, is_gravel_non_blend);
    let mut sec0_wall_apron = vec![false; args.tile.positions_cm.len()];
    let sec0_vc: Vec<[u8; 4]> = args
        .tile
        .positions_cm
        .iter()
        .enumerate()
        .map(|(vi, pos)| {
            let wx_m = pos[0] * 0.01 + input.shift_m[0];
            let wy_m = -pos[1] * 0.01 + input.shift_m[1];
            let wz_m = pos[2] * 0.01 + input.shift_m[2];
            let base_w = sample_blurred_pws_terrain_weights(
                &input.terrain.splat_tiles,
                wx_m,
                wy_m,
                query_ids,
                spt.layer_zero_id,
                blur_sigma_m,
            );
            if let (Some(choice), Some(field)) = (
                args.road_blend_slot.as_ref(),
                dist_fields.edge_dist.as_ref(),
            ) {
                let d_m = field.distance_m(wx_m, wy_m, choice.params.extend_m);
                let is_apron = is_wall_bounded_tarmac_apron_vertex(
                    wx_m,
                    wy_m,
                    wz_m,
                    d_m,
                    args,
                    &dist_fields,
                    &input.terrain.splat_tiles,
                );
                let mut w_road = if is_apron {
                    1.0
                } else {
                    compute_sec0_road_blend_weight(wx_m, wy_m, d_m, choice.params)
                };
                if w_road > 0.0 {
                    w_road = attenuate_mismatched_road_blend(
                        w_road,
                        wx_m,
                        wy_m,
                        dist_fields.mismatched_road_blend_fields.as_ref(),
                    );
                }
                if is_apron && w_road >= 0.99 {
                    sec0_wall_apron[vi] = true;
                }
                let keep = 1.0 - w_road;
                let mut vc = encode_service_park_terrain_vc_bgra_with_macro(
                    0.0,
                    [base_w[0] * keep, base_w[1] * keep, base_w[2] * keep, w_road],
                );
                stabilize_full_road_blend_tarmac_vc(&mut vc, top4, &spt.tarmac_layer_ids, w_road);
                vc
            } else {
                let mut vc = encode_service_park_terrain_vc_bgra_with_macro(0.0, base_w);
                if is_gravel_non_blend && let Some(field) = dist_fields.road_tris_dist.as_ref() {
                    apply_gravel_fringe_vc(
                        &mut vc,
                        field.distance_m(wx_m, wy_m, GRAVEL_FRINGE_OUTER_M),
                    );
                }
                vc
            }
        })
        .collect();
    let shoulder_vc =
        compute_primary_shoulder_vc(args, input, top4, query_ids, blur_sigma_m, &dist_fields);
    ServiceParkTileVertexColors {
        sec0_vc,
        shoulder_vc,
        sec0_wall_apron,
    }
}

fn compute_primary_shoulder_vc(
    args: &ServiceParkTileBakeArgs<'_>,
    input: &ExtractedTerrainCookInput<'_>,
    top4: [u8; 4],
    query_ids: [u8; 4],
    blur_sigma_m: f32,
    dist_fields: &ServiceParkRoadDistFields,
) -> Vec<[[u8; 4]; 3]> {
    compute_service_park_shoulder_vc_for_tris(
        args.shoulder_tris,
        args,
        input,
        &ShoulderVcParams {
            choice: args.road_blend_slot.as_ref(),
            top4,
            query_ids,
            blur_sigma_m,
            mismatched_road_blend_fields: dist_fields.mismatched_road_blend_fields.as_ref(),
        },
    )
}

fn attenuate_mismatched_road_blend(
    w_road: f32,
    wx_m: f32,
    wy_m: f32,
    fields: Option<&(LocalRoadEdgeDistField, LocalRoadEdgeDistField)>,
) -> f32 {
    let Some((mismatched_field, matched_field)) = fields else {
        return w_road;
    };
    let d_mis = mismatched_field.distance_m(wx_m, wy_m, 2.0);
    if !d_mis.is_finite() || d_mis >= 1.85 {
        return w_road;
    }
    let d_mat = matched_field.distance_m(wx_m, wy_m, 2.0);
    if !d_mat.is_finite() || d_mat >= 1.85 {
        // Strictly 0.0 for d_mis <= 1.45 m (covers full 1.0..1.35 m s1 shoulders), fading back
        // to w_road across [1.45, 1.85] m.
        let keep = smoothstep01((d_mis - 1.45) / 0.40);
        return w_road * keep;
    }
    // Voronoi junction blend: keep 1.0 when d_mat <= d_mis (preserving matched tarmac overlap
    // vertices such as pt_05) and drop to 0.0 by d_mat - d_mis >= 0.40 m.
    let keep = 1.0 - smoothstep01((d_mat - d_mis) / 0.40);
    w_road * keep
}

fn apply_gravel_fringe_vc(vc: &mut [u8; 4], d_road_m: f32) {
    let w_gravel = gravel_fringe_material1_weight(d_road_m);
    if w_gravel <= 0.0 {
        return;
    }
    let keep = 1.0 - w_gravel;
    let scale = |c: u8| (f32::from(c) * keep).round().clamp(0.0, 255.0) as u8;
    // UE5 FColor layout is [B, G, R, A]: keep R=255 (pinned Material1
    // gravel/dirt) and taper non-Material1 channels toward 0 across 0.15..0.85 m.
    vc[0] = scale(vc[0]);
    vc[1] = scale(vc[1]);
    vc[3] = scale(vc[3]);
}

fn select_service_park_tile_top4(
    args: &ServiceParkTileBakeArgs<'_>,
    splat_tiles: &[wrcg_formats::terrain_extract::PwsSplatTile],
) -> [u8; 4] {
    let spt = args.spt;
    let raw_top4 = select_tile_top4_layers(
        args.bounds_m,
        splat_tiles,
        &spt.valid_layer_ids,
        spt.roadside_layer_id,
        spt.layer_zero_id,
        args.touches_road,
    );
    if args.road_blend_slot.is_some() {
        promote_pws_tarmac_layer_into_top3(raw_top4, args.bounds_m, splat_tiles, spt)
    } else if args.touches_road {
        prioritize_road_corridor_top4_layers(
            raw_top4,
            args.bounds_m,
            splat_tiles,
            args.road_tris,
            spt.layer_zero_id,
        )
    } else {
        raw_top4
    }
}

fn clone_tile_service_park_material(
    mi_obj: String,
    layers: [TerrainPbrLayerSpec; 4],
    diff_pair: (String, String),
    nrm_pair: (String, String),
    macro_var_mask: (String, String),
    layer_specular: f32,
    ctx: &TerrainTileBakeCtx<'_>,
) -> Result<StaticMeshMaterialRef> {
    let mi_pkg = format!("{}/Materials/Terrain/{mi_obj}", ctx.input.env_ue_base);
    let req = ServiceParkTerrainCloneRequest {
        target_package_path: mi_pkg.clone(),
        target_object_name: mi_obj.clone(),
        layers,
        detail_color_map: Some(diff_pair),
        macro_normal: Some(nrm_pair),
        macro_var_mask: Some(macro_var_mask),
        fade_offset_cm: Some(SERVICE_PARK_FADE_OFFSET_CM),
        fade_length_cm: Some(SERVICE_PARK_FADE_LENGTH_CM),
        layer_specular: Some(layer_specular),
    };
    ctx.input.donors.clone_service_park_terrain_and_write(
        &req,
        &ctx.mat_terrain_dir.join(format!("{mi_obj}.uasset")),
    )?;
    ctx.mat_counter.fetch_add(1, Ordering::Relaxed);
    Ok(StaticMeshMaterialRef {
        package_path: mi_pkg,
        asset_name: mi_obj,
        slot_name: "TerrainMat".to_string(),
        class_name: MaterialImportClass::MaterialInstanceConstant,
    })
}

struct TileSharedMatMaps {
    layers: [TerrainPbrLayerSpec; 4],
    diff_pair: (String, String),
    nrm_pair: (String, String),
    layer_specular: f32,
}

fn bake_secondary_section0_shoulders(
    args: &ServiceParkTileBakeArgs<'_>,
    secondary_shoulders_in: &[(usize, Vec<Section1RoadTri>)],
    top4: [u8; 4],
    shared: &TileSharedMatMaps,
    ctx: &TerrainTileBakeCtx<'_>,
) -> Result<Vec<SecondaryShoulderBakeOut>> {
    let mut out = Vec::with_capacity(secondary_shoulders_in.len());
    if secondary_shoulders_in.is_empty() {
        return Ok(out);
    }
    let query_ids = if args.road_blend_slot.is_some() {
        [top4[0], top4[1], top4[2], u8::MAX]
    } else {
        top4
    };
    let blur_sigma_m = args
        .road_blend_slot
        .as_ref()
        .map_or(if args.is_snow { 1.6 } else { 1.2 }, |c| {
            c.params.splat_blur_sigma_m
        });
    for (sec_slot, sec_tris) in secondary_shoulders_in {
        let Some(sec_choice) = build_tile_road_blend_choice(
            *sec_slot,
            args.road_simple_slots,
            args.road_simple_slot_lumas,
        ) else {
            continue;
        };
        let sec_mismatch = build_mismatched_road_blend_sec1_fields_for_choice(
            args.clipped_sec1,
            args.road_simple_slots,
            args.road_simple_slot_lumas,
            args.bounds_m,
            Some(&sec_choice),
        );
        let sec_vc = compute_service_park_shoulder_vc_for_tris(
            sec_tris,
            args,
            ctx.input,
            &ShoulderVcParams {
                choice: Some(&sec_choice),
                top4,
                query_ids,
                blur_sigma_m,
                mismatched_road_blend_fields: sec_mismatch.as_ref(),
            },
        );
        let mut sec_layers = shared.layers.clone();
        sec_layers[3] = sec_choice.layer;
        let sec_mi_obj = format!(
            "MI_{}Terrain_{}_{}_S{:02}",
            ctx.input.stage_name, args.tx_tok, args.ty_tok, sec_slot
        );
        let sec_mat_ref = clone_tile_service_park_material(
            sec_mi_obj,
            sec_layers,
            shared.diff_pair.clone(),
            shared.nrm_pair.clone(),
            args.spt.macro_var_mask.clone(),
            shared.layer_specular,
            ctx,
        )?;
        out.push(SecondaryShoulderBakeOut {
            mat_ref: sec_mat_ref,
            tris: sec_tris.clone(),
            vertex_colors: sec_vc,
        });
    }
    Ok(out)
}

fn bake_service_park_terrain_tile_material(
    args: &ServiceParkTileBakeArgs<'_>,
    secondary_shoulders_in: &[(usize, Vec<Section1RoadTri>)],
    ctx: &TerrainTileBakeCtx<'_>,
) -> Result<ServiceParkTileBakeOut> {
    let input = ctx.input;
    let spt = args.spt;
    let top4 = select_service_park_tile_top4(args, &input.terrain.splat_tiles);
    let ServiceParkTileVertexColors {
        sec0_vc,
        shoulder_vc,
        sec0_wall_apron,
    } = compute_service_park_tile_vertex_colors(args, input, top4);

    let dim = if args.touches_road {
        SERVICE_PARK_ROAD_DETAIL_DIM
    } else {
        SERVICE_PARK_NONROAD_DETAIL_DIM
    };
    let nrm_dim = SERVICE_PARK_NONROAD_DETAIL_DIM;
    let mut rgba = input.terrain.bake_tile_albedo_rgba(
        args.bounds_m,
        dim,
        ctx.layer_textures,
        TERRAIN_DETAIL_REPEAT_M,
    );
    let (mut nrm_rgba, _orm_rgba) = input.terrain.bake_tile_normal_and_orm_rgba(
        args.bounds_m,
        nrm_dim,
        ctx.layer_normals,
        input.terrain_layers,
        TERRAIN_DETAIL_REPEAT_M,
    );
    ctx.road_scene
        .apply_tile_overlay(args.bounds_m, dim, nrm_dim, &mut rgba, &mut nrm_rgba);

    let tex_obj = format!(
        "T_{}Terrain_{}_{}",
        input.stage_name, args.tx_tok, args.ty_tok
    );
    let tex_pkg = format!("{}/Textures/Terrain/{tex_obj}", input.env_ue_base);
    let diff_pair =
        write_inline_bc1_tile_tex(&rgba, dim, true, &tex_pkg, &tex_obj, ctx.tex_terrain_dir)?;
    let nrm_obj = format!(
        "T_{}TerrainN_{}_{}",
        input.stage_name, args.tx_tok, args.ty_tok
    );
    let nrm_pkg = format!("{}/Textures/Terrain/{nrm_obj}", input.env_ue_base);
    let nrm_pair =
        write_inline_bc5_tile_tex(&nrm_rgba, nrm_dim, &nrm_pkg, &nrm_obj, ctx.tex_terrain_dir)?;
    ctx.albedo_counter.fetch_add(1, Ordering::Relaxed);

    let mut layers = [0usize, 1, 2, 3].map(|slot| {
        spt.layers
            .get(&top4[slot])
            .or_else(|| spt.layers.get(&spt.roadside_layer_id))
            .cloned()
            .unwrap_or_default()
    });
    if let Some(choice) = args.road_blend_slot.as_ref() {
        // Bind Material4 = tile's dominant Section 1 road surface for height+noise edge blending.
        layers[3] = choice.layer.clone();
    }
    let layer_specular = terrain_section0_specular(if ctx.is_snow {
        RoadSurfaceClass::Snow
    } else {
        ctx.road_scene.surface_class()
    });
    let mi_obj = format!(
        "MI_{}Terrain_{}_{}",
        input.stage_name, args.tx_tok, args.ty_tok
    );
    let shared = TileSharedMatMaps {
        layers,
        diff_pair,
        nrm_pair,
        layer_specular,
    };
    let mat_ref = clone_tile_service_park_material(
        mi_obj,
        shared.layers.clone(),
        shared.diff_pair.clone(),
        shared.nrm_pair.clone(),
        spt.macro_var_mask.clone(),
        shared.layer_specular,
        ctx,
    )?;
    let secondary_shoulders =
        bake_secondary_section0_shoulders(args, secondary_shoulders_in, top4, &shared, ctx)?;
    Ok(ServiceParkTileBakeOut {
        mat_ref,
        sec0_vc,
        primary_shoulder_tris: args.shoulder_tris.to_vec(),
        shoulder_vc,
        secondary_shoulders,
        sec0_wall_apron,
        has_road_blend: args.road_blend_slot.is_some(),
    })
}

fn bake_service_park_tile_for_ctx(
    tile: &TerrainTile,
    bounds_m: [f32; 3],
    clipped_sec0_shoulder: &[Section1RoadTri],
    clipped_sec1: &[Section1RoadTri],
    spt: &ServiceParkTerrainSharedAssets,
    ctx: &TerrainTileBakeCtx<'_>,
) -> Result<ServiceParkTileBakeOut> {
    let tx_tok = tile_coord_token(tile.tile_x);
    let ty_tok = tile_coord_token(tile.tile_y);
    let max_blend_extend_m = road_blend_surface_params(if ctx.is_snow {
        RoadSurfaceClass::Snow
    } else {
        RoadSurfaceClass::GravelOrDirt
    })
    .extend_m;
    let touches_road = !clipped_sec1.is_empty()
        || !clipped_sec0_shoulder.is_empty()
        || tile_touches_road_geometry(
            bounds_m,
            ctx.road_tris,
            ctx.road_scene
                .verge_policy()
                .fringe_m
                .max(max_blend_extend_m + 0.5),
        );
    let road_blend_slot = touches_road
        .then(|| {
            select_tile_road_blend_slot(
                clipped_sec1,
                ctx.road_simple_slots,
                ctx.road_simple_slot_lumas,
                ctx.is_snow,
            )
        })
        .flatten();
    let partitioned_shoulders = partition_section0_shoulders(
        clipped_sec0_shoulder,
        road_blend_slot.as_ref(),
        ctx.road_simple_slots,
        ctx.road_simple_slot_lumas,
    );
    let padded_shoulder = if let Some(choice) = road_blend_slot.as_ref() {
        let pad_m = choice.params.extend_m + 1.0;
        let padded_bounds = [
            bounds_m[0] - pad_m,
            bounds_m[1] - pad_m,
            bounds_m[2] + pad_m * 2.0,
        ];
        ctx.road_scene
            .clipped_section0_shoulder_tris_for_tile(padded_bounds)
    } else {
        Vec::new()
    };
    bake_service_park_terrain_tile_material(
        &ServiceParkTileBakeArgs {
            tile,
            tx_tok: &tx_tok,
            ty_tok: &ty_tok,
            bounds_m,
            touches_road,
            shoulder_tris: &partitioned_shoulders.primary,
            padded_shoulder_tris: &padded_shoulder,
            clipped_sec1,
            road_simple_slots: ctx.road_simple_slots,
            road_simple_slot_lumas: ctx.road_simple_slot_lumas,
            road_tris: ctx.road_tris,
            wall_curb_grid: ctx.wall_curb_grid,
            road_blend_slot,
            is_snow: ctx.is_snow,
            spt,
        },
        &partitioned_shoulders.secondary,
        ctx,
    )
}

fn promote_tile_planar_sec1_tris(
    tile: &TerrainTile,
    baked: &ServiceParkTileBakeOut,
    ctx: &TerrainTileBakeCtx<'_>,
    clipped_sec1: &mut Vec<Section1RoadTri>,
) -> Option<TerrainTile> {
    if baked.has_road_blend
        && let Some(planar_slot) =
            find_planar_road_simple_slot(ctx.road_simple_slots, RoadSurfaceClass::Tarmac)
    {
        let (ft, promoted) = promote_wall_bounded_tarmac_apron_tris(
            tile,
            &baked.sec0_wall_apron,
            planar_slot,
            ctx.road_scene.planar_uv_tile_m(),
            ctx.input.shift_m,
        );
        clipped_sec1.extend(promoted);
        ft
    } else if let Some(gap_mask) = ctx.hairpin_gap_masks.get(&(tile.tile_x, tile.tile_y))
        && let Some(planar_slot) =
            find_planar_road_simple_slot(ctx.road_simple_slots, RoadSurfaceClass::GravelOrDirt)
    {
        let (ft, promoted) = promote_opposing_hairpin_gap_tris(
            tile,
            gap_mask,
            planar_slot,
            ctx.road_scene.planar_uv_tile_m(),
            ctx.input.shift_m,
        );
        clipped_sec1.extend(promoted);
        ft
    } else {
        None
    }
}

struct ResolvedTileMaterials {
    mat_ref: StaticMeshMaterialRef,
    tile_uv_bounds: Option<([f32; 3], [f32; 3])>,
    section0_vc: Option<Vec<[u8; 4]>>,
    primary_shoulder_tris: Vec<Section1RoadTri>,
    shoulder_vc: Option<Vec<[[u8; 4]; 3]>>,
    secondary_shoulders: Vec<SecondaryShoulderBakeOut>,
    filtered_tile: Option<TerrainTile>,
}

fn resolve_terrain_tile_materials(
    tile: &TerrainTile,
    bounds_m: [f32; 3],
    has_macro: bool,
    clipped_sec0_shoulder: Vec<Section1RoadTri>,
    clipped_sec1: &mut Vec<Section1RoadTri>,
    ctx: &TerrainTileBakeCtx<'_>,
) -> Result<ResolvedTileMaterials> {
    if !has_macro {
        return Ok(ResolvedTileMaterials {
            mat_ref: ctx.fallback_ref.clone(),
            tile_uv_bounds: None,
            section0_vc: None,
            primary_shoulder_tris: clipped_sec0_shoulder,
            shoulder_vc: None,
            secondary_shoulders: Vec::new(),
            filtered_tile: None,
        });
    }
    if let Some(spt) = ctx.service_park_terrain {
        let baked = bake_service_park_tile_for_ctx(
            tile,
            bounds_m,
            &clipped_sec0_shoulder,
            clipped_sec1,
            spt,
            ctx,
        )?;
        let filtered_tile = promote_tile_planar_sec1_tris(tile, &baked, ctx, clipped_sec1);
        return Ok(ResolvedTileMaterials {
            mat_ref: baked.mat_ref,
            tile_uv_bounds: Some((bounds_m, ctx.input.shift_m)),
            section0_vc: Some(baked.sec0_vc),
            primary_shoulder_tris: baked.primary_shoulder_tris,
            shoulder_vc: Some(baked.shoulder_vc),
            secondary_shoulders: baked.secondary_shoulders,
            filtered_tile,
        });
    }
    let tx_tok = tile_coord_token(tile.tile_x);
    let ty_tok = tile_coord_token(tile.tile_y);
    let mat_ref = bake_terrain_tile_material(tile, &tx_tok, &ty_tok, bounds_m, ctx)?;
    Ok(ResolvedTileMaterials {
        mat_ref,
        tile_uv_bounds: Some((bounds_m, ctx.input.shift_m)),
        section0_vc: None,
        primary_shoulder_tris: clipped_sec0_shoulder,
        shoulder_vc: None,
        secondary_shoulders: Vec::new(),
        filtered_tile: None,
    })
}

fn cook_single_extracted_terrain_tile(
    tile: &TerrainTile,
    ctx: &TerrainTileBakeCtx<'_>,
) -> Result<PlacedActorEntry> {
    let input = ctx.input;
    let tx_tok = tile_coord_token(tile.tile_x);
    let ty_tok = tile_coord_token(tile.tile_y);
    let tile_name = format!("SM_{}Terrain_{tx_tok}_{ty_tok}", input.stage_name);
    let pkg_path = format!("{}/Meshes/{tile_name}", input.env_ue_base);
    let actor_name = format!("WrcgTerrain_{tx_tok}_{ty_tok}");
    let origin = terrain_tile_origin_cm(tile);

    let bounds_m = [
        tile.tile_x as f32 * TILE_SIZE_M,
        tile.tile_y as f32 * TILE_SIZE_M,
        TILE_SIZE_M,
    ];
    let has_macro = input.donors.has_any() && input.terrain.has_macro_color_for_bounds(bounds_m);
    let (clipped_sec0_shoulder, mut clipped_sec1) =
        if !ctx.road_simple_slots.is_empty() && has_macro {
            (
                ctx.road_scene
                    .clipped_section0_shoulder_tris_for_tile(bounds_m),
                ctx.road_scene.clipped_section1_tris_for_tile(bounds_m),
            )
        } else {
            (Vec::new(), Vec::new())
        };
    if let Some(overlay) = ctx.world_paving_overlay {
        overlay.rewrite_section1_tris(&mut clipped_sec1);
    }
    let resolved = resolve_terrain_tile_materials(
        tile,
        bounds_m,
        has_macro,
        clipped_sec0_shoulder,
        &mut clipped_sec1,
        ctx,
    )?;
    let effective_tile = resolved.filtered_tile.as_ref().unwrap_or(tile);
    let extra_shoulders: Vec<ExtraSection0Shoulder<'_>> = resolved
        .secondary_shoulders
        .iter()
        .map(|s| ExtraSection0Shoulder {
            material_ref: &s.mat_ref,
            tris: &s.tris,
            vertex_colors: &s.vertex_colors,
        })
        .collect();
    let sm = if !ctx.road_simple_slots.is_empty()
        && let Some(uv_bounds) = resolved.tile_uv_bounds
        && (!clipped_sec1.is_empty()
            || !resolved.primary_shoulder_tris.is_empty()
            || !extra_shoulders.is_empty())
    {
        build_two_section_terrain_tile_static_mesh(&TwoSectionTerrainMeshInput {
            tile: effective_tile,
            origin_cm: origin,
            package_path: &pkg_path,
            object_name: &tile_name,
            terrain_mat_ref: &resolved.mat_ref,
            road_slots: ctx.road_simple_slots,
            tile_uv_bounds: uv_bounds,
            section0_shoulder_tris: &resolved.primary_shoulder_tris,
            section1_tris: &clipped_sec1,
            section0_vertex_colors: resolved.section0_vc.as_deref(),
            section0_shoulder_vertex_colors: resolved.shoulder_vc.as_deref(),
            extra_section0_shoulders: &extra_shoulders,
        })
    } else {
        build_terrain_tile_static_mesh(
            effective_tile,
            origin,
            &pkg_path,
            &tile_name,
            &resolved.mat_ref,
            resolved.tile_uv_bounds,
            resolved.section0_vc.as_deref(),
        )
    };
    let uasset_path = ctx.meshes_dir.join(format!("{tile_name}.uasset"));
    sm.write_to_files(&uasset_path)?;
    Ok((actor_name, pkg_path, tile_name, origin))
}

fn bake_terrain_tile_material(
    tile: &TerrainTile,
    tx_tok: &str,
    ty_tok: &str,
    bounds_m: [f32; 3],
    ctx: &TerrainTileBakeCtx<'_>,
) -> Result<StaticMeshMaterialRef> {
    let input = ctx.input;
    let dim = ctx
        .tile_resolutions
        .get(&(tile.tile_x, tile.tile_y))
        .copied()
        .unwrap_or(256);
    // Legacy `terrain_bake` `period_m = 3.0` (128 m / 42.67 repeats, matching
    // `DetailNormalTiling 42.666668` on the tile MIC) keeps terrain detail frequency and
    // phase aligned with the detail normal map.
    let detail_repeat_m = TERRAIN_DETAIL_REPEAT_M;
    let mut rgba =
        input
            .terrain
            .bake_tile_albedo_rgba(bounds_m, dim, ctx.layer_textures, detail_repeat_m);
    let nrm_dim = (dim / 2).clamp(256, 2048);
    let (mut nrm_rgba, orm_rgba) = input.terrain.bake_tile_normal_and_orm_rgba(
        bounds_m,
        nrm_dim,
        ctx.layer_normals,
        input.terrain_layers,
        detail_repeat_m,
    );
    // Hybrid legacy Sando road-into-terrain bake: rasterize ground-level `.PRM` road + feathered
    // `0.8 m` union fringe + WRCG `vcol.A` edge fade + route tyre marks directly onto the tile.
    ctx.road_scene
        .apply_tile_overlay(bounds_m, dim, nrm_dim, &mut rgba, &mut nrm_rgba);
    let tex_obj = format!("T_{}Terrain_{tx_tok}_{ty_tok}", input.stage_name);
    let tex_pkg = format!("{}/Textures/Terrain/{tex_obj}", input.env_ue_base);
    let diff_pair =
        write_inline_bc1_tile_tex(&rgba, dim, true, &tex_pkg, &tex_obj, ctx.tex_terrain_dir)?;

    let nrm_obj = format!("T_{}TerrainN_{tx_tok}_{ty_tok}", input.stage_name);
    let nrm_pkg = format!("{}/Textures/Terrain/{nrm_obj}", input.env_ue_base);
    let nrm_pair =
        write_inline_bc5_tile_tex(&nrm_rgba, nrm_dim, &nrm_pkg, &nrm_obj, ctx.tex_terrain_dir)?;
    let terrain_surface_class = if ctx.is_snow {
        RoadSurfaceClass::Snow
    } else {
        ctx.road_scene.surface_class()
    };
    let orm_pair =
        resolve_terrain_tile_orm_asset(ctx, tile, dim, nrm_dim, orm_rgba, terrain_surface_class)?;
    ctx.albedo_counter.fetch_add(1, Ordering::Relaxed);

    let mi_obj = format!("MI_{}Terrain_{tx_tok}_{ty_tok}", input.stage_name);
    let mi_pkg = format!("{}/Materials/Terrain/{mi_obj}", input.env_ue_base);
    let tile_detail_normal = ctx
        .tile_dominant_layers
        .get(&(tile.tile_x, tile.tile_y))
        .copied()
        .flatten()
        .and_then(|idx| ctx.detail_normals_by_layer.get(&idx))
        .or(ctx.detail_normal_pair)
        .cloned();
    let req = TextureCloneRequest {
        target_package_path: mi_pkg.clone(),
        target_object_name: mi_obj.clone(),
        diffuse: Some(diff_pair),
        normal: Some(nrm_pair),
        orm: orm_pair,
        tint_rgba: Some([1.0, 1.0, 1.0, 1.0]),
        specular: Some(terrain_section0_specular(terrain_surface_class)),
        global_normal_texture: ctx.flat_normal.cloned(),
        detail_normal: tile_detail_normal.clone(),
        // DetailNormalTiling 42.67 (~3 m repeat per 128 m tile = `TILE_SIZE_M / TERRAIN_DETAIL_REPEAT_M`),
        // DetailNormalStrength 0.8 (0.28 on snow), Global_ColorIntensity unified with Section 1 via `TERRAIN_GLOBAL_COLOR_INTENSITY`.
        detail_normal_tiling: tile_detail_normal
            .as_ref()
            .map(|_| TILE_SIZE_M / TERRAIN_DETAIL_REPEAT_M),
        detail_normal_strength: tile_detail_normal
            .as_ref()
            .map(|_| terrain_detail_normal_strength(ctx.is_snow)),
        global_color_intensity: Some(ctx.global_color_intensity),
        ..Default::default()
    };
    input.donors.clone_and_write(
        DonorArchetype::TintedOpaque,
        &req,
        &ctx.mat_terrain_dir.join(format!("{mi_obj}.uasset")),
    )?;
    ctx.mat_counter.fetch_add(1, Ordering::Relaxed);

    Ok(StaticMeshMaterialRef {
        package_path: mi_pkg,
        asset_name: mi_obj,
        slot_name: "TerrainMat".to_string(),
        class_name: MaterialImportClass::MaterialInstanceConstant,
    })
}

/// Feed `.PWS` [`ExtractedTerrain`] triangles into [`BakedCollisionBuilder`], resolving each
/// triangle's `tri_layer` index through real `.PLM` [`PlmTerrainLayer`] names & physics materials
/// instead of a hardcoded `1/2/3/_` index table. When `corridor` is supplied, far off-corridor
/// triangles outside the full-fidelity keep mask are pruned (visual tiles remain 100% untouched).
pub(crate) fn collect_extracted_terrain_collision_with_layers(
    builder: &mut BakedCollisionBuilder,
    terrain: &ExtractedTerrain,
    terrain_layers: &[PlmTerrainLayer],
    corridor: Option<&TerrainCollisionCorridor>,
    stage_name: &str,
    shift_m: [f32; 3],
    region: AcrRegion,
) -> Result<()> {
    let default_surf = if matches!(region, AcrRegion::Sweden | AcrRegion::Livigno) {
        "snow"
    } else {
        "grass"
    };
    let mut layer_hints: HashMap<usize, String> = HashMap::with_capacity(terrain_layers.len());
    for layer in terrain_layers {
        // Classify strictly from physics_material / layer name (never diffuse_map paths, so
        // `ROADSIDE_GRASS.PTX` or stage folder tokens like `PANZER` never misclassify terrain).
        let hint = match layer.physics_material.as_deref().map(str::trim) {
            Some(pm) if !pm.is_empty() => pm.to_string(),
            _ => layer.name.clone(),
        };
        layer_hints.insert(layer.index as usize, hint);
    }

    let mut buckets: BTreeMap<(String, String), Vec<[u32; 3]>> = BTreeMap::new();
    let mut kept_tris = 0usize;
    let mut pruned_tris = 0usize;
    for (&tri, &raw_layer) in terrain.triangles.iter().zip(terrain.tri_layers.iter()) {
        if (raw_layer & 0x80) != 0 {
            continue;
        }
        let p0 = terrain.positions[tri[0] as usize];
        if let Some(mask) = corridor {
            let p1 = terrain.positions[tri[1] as usize];
            let p2 = terrain.positions[tri[2] as usize];
            if !mask.keeps_triangle(p0, p1, p2) {
                pruned_tris += 1;
                continue;
            }
        }
        kept_tris += 1;
        let layer_idx = (raw_layer & 0x7F) as usize;
        let physmat = if let Some(hint) = layer_hints.get(&layer_idx) {
            resolve_prm_road_physmat(hint, "", region).to_string()
        } else {
            let surf_hint = match layer_idx {
                1 => "dirt",
                2 => "gravel",
                3 => "rock",
                _ => default_surf,
            };
            wrcg_surface_to_regional_physmat(surf_hint, region).to_string()
        };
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
        buckets.entry(key).or_default().push(tri);
    }
    if pruned_tris > 0 {
        eprintln!(
            "[rust-exporter] terrain collision corridor pruning ({stage_name}): kept {kept_tris} tris, pruned {pruned_tris} off-corridor tris"
        );
    }
    add_grouped_collision_meshes(
        builder,
        stage_name,
        "TerrainCol",
        &terrain.positions,
        buckets,
        shift_m,
    )
}

/// Horizontal route distance (UE5 cm, `500 m`) beyond which horizon backdrop props are kept
/// visual-only (exempt from `BakedData` physics colliders).
const HORIZON_COLLISION_MAX_ROUTE_DIST_CM: f64 = 50_000.0;
const HORIZON_BACKDROP_TOKENS: &[&str] = &[
    "FAR_MOUNTAIN",
    "LANDSCAPES/",
    "LANDSCAPES\\",
    "PT_CITY",
    "CITY01",
    "CITY02",
    "HORIZON",
    "MARPLE_BILLBOARD_L",
];

fn is_horizon_backdrop_token(text: &str) -> bool {
    let up = text.to_ascii_uppercase();
    HORIZON_BACKDROP_TOKENS.iter().any(|tok| up.contains(tok))
}

fn prop_within_route_xy_cm(
    wrcg_xy_m: [f32; 2],
    shift_m: [f32; 3],
    route_ue_cm: &[[f64; 3]],
    max_dist_cm: f64,
) -> bool {
    if route_ue_cm.is_empty() {
        return true;
    }
    let px = (f64::from(wrcg_xy_m[0]) - f64::from(shift_m[0])) * 100.0;
    let py = -(f64::from(wrcg_xy_m[1]) - f64::from(shift_m[1])) * 100.0;
    let max_d2 = max_dist_cm * max_dist_cm;
    route_ue_cm.iter().any(|rp| {
        let dx = px - rp[0];
        let dy = py - rp[1];
        dx.mul_add(dx, dy * dy) <= max_d2
    })
}

/// Filter multi-stage `.PLM` IR assets (`.PRM` roads, props, decals, cloth fences) to those
/// within `corridor_m` horizontally of the active `route` centerline, while exempting distant
/// horizon/backdrop meshes (`FAR_MOUNTAIN`, `LANDSCAPES/`, `PT_CITY`, `CITY01/02`, `HORIZON`,
/// `MARPLE_BILLBOARD_L`) so vistas stay intact (emitted visual-only past 500 m).
///
/// Prevents sibling stages embedded in shared WRCG maps (e.g., `GB_WALESGB` / `gb_ss1`) from
/// inflating `.uasset` count, collision bloat, and VRAM with distant unvisited roads and props.
/// Returns `(prms_dropped, props_dropped)`.
pub(crate) fn filter_ir_to_active_stage_corridor(
    ir: &mut StageSourceIr,
    route: &[RoutePoint],
    corridor_m: f64,
) -> (usize, usize) {
    if route.is_empty() || !corridor_m.is_finite() || corridor_m <= 0.0 {
        return (0, 0);
    }
    let cell_m = corridor_m.max(50.0);
    let mut grid: HashMap<(i32, i32), Vec<[f64; 2]>> = HashMap::new();
    for rp in route {
        let cx = (rp.pos.x / cell_m).floor() as i32;
        let cy = (rp.pos.y / cell_m).floor() as i32;
        grid.entry((cx, cy)).or_default().push([rp.pos.x, rp.pos.y]);
    }
    let max_d2 = corridor_m * corridor_m;
    let near_route = |x: f64, y: f64| -> bool {
        let cx = (x / cell_m).floor() as i32;
        let cy = (y / cell_m).floor() as i32;
        let cell_r = (MASKED_SEC0_BERM_HALF_GAP_MAX_M / MASKED_SEC0_BERM_CELL_M).ceil() as i32;
        for dy in -cell_r..=cell_r {
            for dx in -cell_r..=cell_r {
                if let Some(pts) = grid.get(&(cx + dx, cy + dy))
                    && pts
                        .iter()
                        .any(|&[rx, ry]| (x - rx).mul_add(x - rx, (y - ry) * (y - ry)) <= max_d2)
                {
                    return true;
                }
            }
        }
        false
    };

    let prms_before = ir.prm_assets.len();
    ir.prm_assets.retain(|asset| {
        if is_horizon_backdrop_token(&asset.virtual_path) {
            return true;
        }
        for sec in &asset.prm.sections {
            let Some(lod0) = sec.lods.first() else {
                continue;
            };
            for sub in &lod0.submeshes {
                // Stride-sample vertices so large road slabs spanning the corridor are always kept.
                let step = (sub.positions.len() / 32).max(1);
                for pos in sub.positions.iter().step_by(step) {
                    let wp = sec.transform.transform_point3(Vec3::from_array(*pos));
                    if near_route(f64::from(wp.x), f64::from(wp.y)) {
                        return true;
                    }
                }
            }
        }
        false
    });
    let prms_dropped = prms_before.saturating_sub(ir.prm_assets.len());

    let props_before = ir.prop_instances.len();
    ir.prop_instances.retain(|p| {
        if is_horizon_backdrop_token(&p.node_name) || is_horizon_backdrop_token(&p.psi_path) {
            return true;
        }
        let t = p.world_transform.w_axis;
        near_route(f64::from(t.x), f64::from(t.y))
    });
    let props_dropped = props_before.saturating_sub(ir.prop_instances.len());

    ir.decals.retain(|d| {
        let t = d.world_transform.w_axis;
        near_route(f64::from(t.x), f64::from(t.y))
    });
    ir.cloth_fences.retain(|f| {
        f.points_wrcg_m
            .iter()
            .any(|p| near_route(f64::from(p[0]), f64::from(p[1])))
    });
    (prms_dropped, props_dropped)
}

/// Cooked stage UI textures emitted under `/Game/Environments/<Stage>/UI/`.
#[derive(Debug, Clone)]
pub(crate) struct CookedStageUiTextures {
    pub loading_wide: String,
    pub background: String,
    pub card: String,
    pub lobby: String,
    pub logo: Option<String>,
}

/// Find the matching discovered [`WrcgStageEntry`] for a `StageBuildConfig` (matching `slug`,
/// `stage_id`, or `wrcg_level`).
pub(crate) fn find_stage_inventory_entry(
    wrcg_fs: &WrcgFs,
    stage_cfg: &StageBuildConfig,
) -> Option<WrcgStageEntry> {
    let entries = discover_wrcg_stages(wrcg_fs).ok()?;
    let target_tag = stage_cfg
        .stage_id
        .as_deref()
        .map(|s| s.rsplit_once('/').map_or(s, |(_, rhs)| rhs));
    entries
        .iter()
        .find(|e| e.slug.eq_ignore_ascii_case(&stage_cfg.slug))
        .or_else(|| {
            entries.iter().find(|e| {
                e.level_folder.eq_ignore_ascii_case(&stage_cfg.wrcg_level)
                    && target_tag
                        .is_some_and(|tag| e.stage_tag.eq_ignore_ascii_case(tag) && !tag.is_empty())
            })
        })
        .or_else(|| {
            entries.iter().find(|e| {
                e.level_folder.eq_ignore_ascii_case(&stage_cfg.wrcg_level) && !e.is_reverse
            })
        })
        .or_else(|| {
            entries
                .iter()
                .find(|e| e.level_folder.eq_ignore_ascii_case(&stage_cfg.wrcg_level))
        })
        .cloned()
}

/// Decode the first available WRCG loading screen `.PTX` into mip-0 RGBA8 pixels.
pub(crate) fn load_stage_loading_ptx_rgba8(
    wrcg_fs: &WrcgFs,
    entry: Option<&WrcgStageEntry>,
) -> Option<(String, u32, u32, Vec<u8>)> {
    let candidates = entry.map_or_else(
        || vec![DEFAULT_LOADING_PTX_PATH.to_string()],
        resolve_stage_loading_ptx_path,
    );
    let pkgs = wrcg_fs.open_pkg_collection().ok();
    for vpath in candidates {
        let Ok(raw) = wrcg_fs.read_bytes_with_pkg(&vpath, pkgs.as_ref()) else {
            continue;
        };
        let Ok(ptx) = read_ptx(&raw) else {
            continue;
        };
        let Some(m0) = ptx.mips.first() else {
            continue;
        };
        if m0.width == 0 || m0.height == 0 {
            continue;
        }
        if let Ok(rgba) = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data) {
            return Some((vpath, m0.width, m0.height, rgba));
        }
    }
    None
}

/// Trim uniform black/near-black outer padding (WRCG stores top-left-aligned 16:9 loading photos
/// inside square `4096x4096` `.PTX` atlases with large pure-black bottom/right padding).
pub(crate) fn detect_active_content_rect(w: u32, h: u32, rgba: &[u8]) -> (u32, u32, u32, u32) {
    if w < 16 || h < 16 || rgba.len() < (w * h * 4) as usize {
        return (0, 0, w, h);
    }
    let is_bright = |x: u32, y: u32| -> bool {
        let o = ((y * w + x) * 4) as usize;
        rgba[o] > 8 || rgba[o + 1] > 8 || rgba[o + 2] > 8
    };
    let row_has_content = |y: u32| -> bool {
        let step = (w / 128).max(1);
        let mut x = 0;
        while x < w {
            if is_bright(x, y) {
                return true;
            }
            x += step;
        }
        false
    };
    let col_has_content = |x: u32| -> bool {
        let step = (h / 128).max(1);
        let mut y = 0;
        while y < h {
            if is_bright(x, y) {
                return true;
            }
            y += step;
        }
        false
    };
    let mut y0 = 0u32;
    while y0 + 1 < h && !row_has_content(y0) {
        y0 += 1;
    }
    let mut y1 = h;
    while y1 > y0 + 16 && !row_has_content(y1 - 1) {
        y1 -= 1;
    }
    let mut x0 = 0u32;
    while x0 + 1 < w && !col_has_content(x0) {
        x0 += 1;
    }
    let mut x1 = w;
    while x1 > x0 + 16 && !col_has_content(x1 - 1) {
        x1 -= 1;
    }
    let aw = x1.saturating_sub(x0);
    let ah = y1.saturating_sub(y0);
    if aw < w / 4 || ah < h / 4 {
        (0, 0, w, h)
    } else {
        (x0, y0, aw, ah)
    }
}

/// Factor darkening the mirrored, blurred ultrawide wings around loading screen / card artwork.
const UI_WING_DARKEN_FACTOR: f32 = 0.62;
const RALLY_LOGO_WIDTH: u32 = 500;
const RALLY_LOGO_HEIGHT: u32 = 223;
const LOADING_WIDE_WIDTH: u32 = 7680;
const LOADING_WIDE_HEIGHT: u32 = 2160;

fn resample_rect_rgba(
    src_w: u32,
    src_h: u32,
    rgba: &[u8],
    rect: (f64, f64, f64, f64),
    dst_w: u32,
    dst_h: u32,
    premultiply_alpha: bool,
) -> Vec<u8> {
    let (cx, cy, cw, ch) = rect;
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0u8; dw * dh * 4];
    let step_x = cw / f64::from(dst_w.max(1));
    let step_y = ch / f64::from(dst_h.max(1));
    let samples_x = if step_x > 1.5 {
        (step_x.ceil() as usize).min(4)
    } else {
        1
    };
    let samples_y = if step_y > 1.5 {
        (step_y.ceil() as usize).min(4)
    } else {
        1
    };
    let inv_n = 1.0 / ((samples_x * samples_y) as f64);
    for dy in 0..dh {
        for dx in 0..dw {
            let mut acc = [0.0f64; 4];
            for sy_i in 0..samples_y {
                let fy = cy + (dy as f64 + (sy_i as f64 + 0.5) / (samples_y as f64)) * step_y - 0.5;
                let y0 = (fy.floor() as isize).clamp(0, sh as isize - 1) as usize;
                let y1 = (y0 + 1).min(sh - 1);
                let ty = (fy - fy.floor()).clamp(0.0, 1.0);
                for sx_i in 0..samples_x {
                    let fx =
                        cx + (dx as f64 + (sx_i as f64 + 0.5) / (samples_x as f64)) * step_x - 0.5;
                    let x0 = (fx.floor() as isize).clamp(0, sw as isize - 1) as usize;
                    let x1 = (x0 + 1).min(sw - 1);
                    let tx = (fx - fx.floor()).clamp(0.0, 1.0);
                    let offs = [
                        (y0 * sw + x0) * 4,
                        (y0 * sw + x1) * 4,
                        (y1 * sw + x0) * 4,
                        (y1 * sw + x1) * 4,
                    ];
                    let weights = [
                        (1.0 - tx) * (1.0 - ty),
                        tx * (1.0 - ty),
                        (1.0 - tx) * ty,
                        tx * ty,
                    ];
                    if premultiply_alpha {
                        for (&o, &wt) in offs.iter().zip(weights.iter()) {
                            let a = f64::from(rgba[o + 3]) / 255.0;
                            acc[0] += f64::from(rgba[o]) * a * wt;
                            acc[1] += f64::from(rgba[o + 1]) * a * wt;
                            acc[2] += f64::from(rgba[o + 2]) * a * wt;
                            acc[3] += f64::from(rgba[o + 3]) * wt;
                        }
                    } else {
                        for (&o, &wt) in offs.iter().zip(weights.iter()) {
                            for c in 0..3 {
                                acc[c] += f64::from(rgba[o + c]) * wt;
                            }
                        }
                    }
                }
            }
            let d = (dy * dw + dx) * 4;
            if premultiply_alpha {
                let a = (acc[3] * inv_n).clamp(0.0, 255.0);
                if a > 0.5 {
                    let inv_a = 255.0 / a;
                    out[d] = (acc[0] * inv_n * inv_a).round().clamp(0.0, 255.0) as u8;
                    out[d + 1] = (acc[1] * inv_n * inv_a).round().clamp(0.0, 255.0) as u8;
                    out[d + 2] = (acc[2] * inv_n * inv_a).round().clamp(0.0, 255.0) as u8;
                    out[d + 3] = a.round().clamp(0.0, 255.0) as u8;
                }
            } else {
                out[d] = (acc[0] * inv_n).round().clamp(0.0, 255.0) as u8;
                out[d + 1] = (acc[1] * inv_n).round().clamp(0.0, 255.0) as u8;
                out[d + 2] = (acc[2] * inv_n).round().clamp(0.0, 255.0) as u8;
                out[d + 3] = 255;
            }
        }
    }
    out
}

fn mirror_index(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (len as isize - 1) * 2;
    let m = i.rem_euclid(period);
    if m < len as isize {
        m as usize
    } else {
        (period - m) as usize
    }
}

fn box_blur_rgb_3pass(rgba: &mut [u8], w: usize, h: usize, radius: usize) {
    if w == 0 || h == 0 || radius == 0 {
        return;
    }
    let mut tmp = vec![0f32; w * h * 3];
    let mut cur: Vec<f32> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])])
        .collect();
    let r = radius as isize;
    let inv_k = 1.0 / ((radius * 2 + 1) as f32);
    for _ in 0..3 {
        // Horizontal pass
        for y in 0..h {
            let row = y * w;
            let mut sum = [0.0f32; 3];
            for dx in -r..=r {
                let x = dx.clamp(0, w as isize - 1) as usize;
                let o = (row + x) * 3;
                sum[0] += cur[o];
                sum[1] += cur[o + 1];
                sum[2] += cur[o + 2];
            }
            for x in 0..w {
                let d = (row + x) * 3;
                tmp[d] = sum[0] * inv_k;
                tmp[d + 1] = sum[1] * inv_k;
                tmp[d + 2] = sum[2] * inv_k;
                let sub_x = (x as isize - r).clamp(0, w as isize - 1) as usize;
                let add_x = (x as isize + r + 1).clamp(0, w as isize - 1) as usize;
                let os = (row + sub_x) * 3;
                let oa = (row + add_x) * 3;
                for c in 0..3 {
                    sum[c] += cur[oa + c] - cur[os + c];
                }
            }
        }
        // Vertical pass
        for x in 0..w {
            let mut sum = [0.0f32; 3];
            for dy in -r..=r {
                let y = dy.clamp(0, h as isize - 1) as usize;
                let o = (y * w + x) * 3;
                sum[0] += tmp[o];
                sum[1] += tmp[o + 1];
                sum[2] += tmp[o + 2];
            }
            for y in 0..h {
                let d = (y * w + x) * 3;
                cur[d] = sum[0] * inv_k;
                cur[d + 1] = sum[1] * inv_k;
                cur[d + 2] = sum[2] * inv_k;
                let sub_y = (y as isize - r).clamp(0, h as isize - 1) as usize;
                let add_y = (y as isize + r + 1).clamp(0, h as isize - 1) as usize;
                let os = (sub_y * w + x) * 3;
                let oa = (add_y * w + x) * 3;
                for c in 0..3 {
                    sum[c] += tmp[oa + c] - tmp[os + c];
                }
            }
        }
    }
    for (dst, src) in rgba
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(cur.as_chunks::<3>().0)
    {
        dst[0] = src[0].round().clamp(0.0, 255.0) as u8;
        dst[1] = src[1].round().clamp(0.0, 255.0) as u8;
        dst[2] = src[2].round().clamp(0.0, 255.0) as u8;
        dst[3] = 255;
    }
}

fn smoothstep01(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Fit the full `active` rect cleanly inside `(dst_w * max_inner_frac, dst_h)` with zero crop,
/// filling outer ultrawide wings with horizontally mirrored, 3-pass box-blurred, `0.62×` darkened
/// edge extensions smoothly feathered across the seam.
pub(crate) fn pillarbox_blur_fit_rgba(
    src_w: u32,
    src_h: u32,
    rgba: &[u8],
    active: (u32, u32, u32, u32),
    dst_w: u32,
    dst_h: u32,
    max_inner_frac: f64,
) -> Vec<u8> {
    let (ax, ay, aw, ah) = active;
    let max_iw = (f64::from(dst_w) * max_inner_frac.clamp(0.1, 1.0))
        .round()
        .max(1.0);
    let max_ih = f64::from(dst_h.max(1));
    let src_ar = f64::from(aw.max(1)) / f64::from(ah.max(1));
    let box_ar = max_iw / max_ih;
    let (fit_w_f, fit_h_f) = if src_ar >= box_ar {
        (max_iw, (max_iw / src_ar).max(1.0))
    } else {
        ((max_ih * src_ar).max(1.0), max_ih)
    };
    let fit_w = (fit_w_f.round() as u32).clamp(1, dst_w);
    let fit_h = (fit_h_f.round() as u32).clamp(1, dst_h);
    let x0 = (dst_w - fit_w) / 2;
    let y0 = (dst_h - fit_h) / 2;

    // Build compact mirrored & 3-pass blurred wing canvas (~1/8 scale for fast bokeh).
    let blur_h = (dst_h / 8).clamp(32, 270);
    let blur_w =
        ((u64::from(dst_w) * u64::from(blur_h)) / u64::from(dst_h.max(1))).clamp(32, 1280) as u32;
    let bf_w = ((u64::from(fit_w) * u64::from(blur_w)) / u64::from(dst_w.max(1)))
        .clamp(2, u64::from(blur_w)) as u32;
    let bf_h = ((u64::from(fit_h) * u64::from(blur_h)) / u64::from(dst_h.max(1)))
        .clamp(2, u64::from(blur_h)) as u32;
    let bx0 = ((blur_w - bf_w) / 2) as isize;
    let by0 = ((blur_h - bf_h) / 2) as isize;
    let active_rect = (f64::from(ax), f64::from(ay), f64::from(aw), f64::from(ah));
    let small_center = resample_rect_rgba(src_w, src_h, rgba, active_rect, bf_w, bf_h, false);
    let mut blur_canvas = vec![0u8; (blur_w * blur_h * 4) as usize];
    for by in 0..blur_h {
        let sy = mirror_index(by as isize - by0, bf_h as usize);
        for bx in 0..blur_w {
            let sx = mirror_index(bx as isize - bx0, bf_w as usize);
            let s = (sy * bf_w as usize + sx) * 4;
            let d = (by as usize * blur_w as usize + bx as usize) * 4;
            blur_canvas[d..d + 4].copy_from_slice(&small_center[s..s + 4]);
        }
    }
    let radius = (blur_h as usize / 20).clamp(4, 14);
    box_blur_rgb_3pass(&mut blur_canvas, blur_w as usize, blur_h as usize, radius);
    for px in blur_canvas.as_chunks_mut::<4>().0 {
        px[0] = (f32::from(px[0]) * UI_WING_DARKEN_FACTOR)
            .round()
            .clamp(0.0, 255.0) as u8;
        px[1] = (f32::from(px[1]) * UI_WING_DARKEN_FACTOR)
            .round()
            .clamp(0.0, 255.0) as u8;
        px[2] = (f32::from(px[2]) * UI_WING_DARKEN_FACTOR)
            .round()
            .clamp(0.0, 255.0) as u8;
        px[3] = 255;
    }
    let mut out = resample_rect_rgba(
        blur_w,
        blur_h,
        &blur_canvas,
        (0.0, 0.0, f64::from(blur_w), f64::from(blur_h)),
        dst_w,
        dst_h,
        false,
    );

    // Composite full uncropped center image with narrow seam feathering.
    let center = resample_rect_rgba(src_w, src_h, rgba, active_rect, fit_w, fit_h, false);
    let feather_x = if x0 > 0 { (fit_w / 64).clamp(4, 64) } else { 0 };
    let feather_y = if y0 > 0 { (fit_h / 64).clamp(4, 32) } else { 0 };
    let dw = dst_w as usize;
    let cw = fit_w as usize;
    let ch = fit_h as usize;
    for cy in 0..ch {
        let ay_f = if feather_y > 0 {
            let d_edge = cy.min(ch - 1 - cy) as f32;
            smoothstep01(d_edge / feather_y as f32)
        } else {
            1.0
        };
        for cx in 0..cw {
            let ax_f = if feather_x > 0 {
                let d_edge = cx.min(cw - 1 - cx) as f32;
                smoothstep01(d_edge / feather_x as f32)
            } else {
                1.0
            };
            let w_c = ax_f * ay_f;
            let s = (cy * cw + cx) * 4;
            let d = ((y0 as usize + cy) * dw + (x0 as usize + cx)) * 4;
            if w_c >= 0.999 {
                out[d..d + 4].copy_from_slice(&center[s..s + 4]);
            } else {
                let w_bg = 1.0 - w_c;
                for c in 0..3 {
                    let v = f32::from(center[s + c]) * w_c + f32::from(out[d + c]) * w_bg;
                    out[d + c] = v.round().clamp(0.0, 255.0) as u8;
                }
                out[d + 3] = 255;
            }
        }
    }
    out
}

/// Crop `rgba` (`src_w x src_h`) within `active` `(x0, y0, aw, ah)` to exact aspect ratio
/// `dst_w / dst_h` (biasing vertical crop slightly upward to `0.30` for wide banners so horizons,
/// gantry signs, and rally roads stay framed instead of close-up foreground grass) and resample
/// with box-area averaging / bilinear interpolation. Zero squashing or stretching.
pub(crate) fn center_crop_resize_rgba(
    src_w: u32,
    src_h: u32,
    rgba: &[u8],
    active: (u32, u32, u32, u32),
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let (ax, ay, aw, ah) = active;
    let target_aspect = f64::from(dst_w) / f64::from(dst_h.max(1));
    let src_aspect = f64::from(aw.max(1)) / f64::from(ah.max(1));
    let (cx, cy, cw, ch) = if src_aspect > target_aspect {
        let crop_w = (f64::from(ah) * target_aspect).clamp(1.0, f64::from(aw));
        (
            f64::from(ax) + (f64::from(aw) - crop_w) * 0.5,
            f64::from(ay),
            crop_w,
            f64::from(ah),
        )
    } else {
        let crop_h = (f64::from(aw) / target_aspect).clamp(1.0, f64::from(ah));
        let y_bias = if target_aspect > src_aspect * 1.4 {
            0.30
        } else {
            0.50
        };
        (
            f64::from(ax),
            f64::from(ay) + (f64::from(ah) - crop_h) * y_bias,
            f64::from(aw),
            crop_h,
        )
    };
    resample_rect_rgba(src_w, src_h, rgba, (cx, cy, cw, ch), dst_w, dst_h, false)
}

/// Tight-crop transparent outer margins (`alpha > 8`) around a rally plate logo.
pub(crate) fn detect_alpha_content_rect(w: u32, h: u32, rgba: &[u8]) -> (u32, u32, u32, u32) {
    if w == 0 || h == 0 || rgba.len() < (w * h * 4) as usize {
        return (0, 0, w, h);
    }
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut found = false;
    for y in 0..h {
        let row = (y * w) as usize;
        for x in 0..w {
            if rgba[(row + x as usize) * 4 + 3] > 8 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                found = true;
            }
        }
    }
    if found {
        (min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)
    } else {
        (0, 0, w, h)
    }
}

fn downsample_rgba_premul_box_2x(src: &[u8], sw: u32, sh: u32) -> (u32, u32, Vec<u8>) {
    let dw = (sw / 2).max(1);
    let dh = (sh / 2).max(1);
    let mut out = vec![0u8; (dw * dh * 4) as usize];
    for dy in 0..dh {
        let y0 = (dy * 2).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        for dx in 0..dw {
            let x0 = (dx * 2).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let mut sum_rgb = [0.0f32; 3];
            let mut sum_a = 0.0f32;
            for (sx, sy) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
                let o = ((sy * sw + sx) * 4) as usize;
                let a = f32::from(src[o + 3]) / 255.0;
                sum_rgb[0] += f32::from(src[o]) * a;
                sum_rgb[1] += f32::from(src[o + 1]) * a;
                sum_rgb[2] += f32::from(src[o + 2]) * a;
                sum_a += f32::from(src[o + 3]);
            }
            let d = ((dy * dw + dx) * 4) as usize;
            let avg_a = sum_a * 0.25;
            if avg_a > 0.5 {
                let inv_a = 255.0 / avg_a;
                out[d] = (sum_rgb[0] * 0.25 * inv_a).round().clamp(0.0, 255.0) as u8;
                out[d + 1] = (sum_rgb[1] * 0.25 * inv_a).round().clamp(0.0, 255.0) as u8;
                out[d + 2] = (sum_rgb[2] * 0.25 * inv_a).round().clamp(0.0, 255.0) as u8;
                out[d + 3] = avg_a.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    (dw, dh, out)
}

/// Tight-crop transparent margins (`a > 8`), aspect-fit with subtle padding onto `dst_w x dst_h`
/// transparent canvas, and emit a full inline `PF_B8G8R8A8` mip chain down to `1x1` (9 mips for
/// `500x223`, matching native `T_RallyWales`).
pub(crate) fn build_rally_logo_bgra_mips(
    src_w: u32,
    src_h: u32,
    rgba: &[u8],
    dst_w: u32,
    dst_h: u32,
) -> Vec<Texture2DMip> {
    let (ax, ay, aw, ah) = detect_alpha_content_rect(src_w, src_h, rgba);
    let pad_x = (dst_w / 80).clamp(2, 8);
    let pad_y = (dst_h / 55).clamp(2, 6);
    let inner_w = dst_w.saturating_sub(pad_x * 2).max(1);
    let inner_h = dst_h.saturating_sub(pad_y * 2).max(1);
    let src_ar = f64::from(aw.max(1)) / f64::from(ah.max(1));
    let dst_ar = f64::from(inner_w) / f64::from(inner_h);
    let (fit_w, fit_h) = if src_ar >= dst_ar {
        (
            inner_w,
            ((f64::from(inner_w) / src_ar).round() as u32).clamp(1, inner_h),
        )
    } else {
        (
            ((f64::from(inner_h) * src_ar).round() as u32).clamp(1, inner_w),
            inner_h,
        )
    };
    let fitted = resample_rect_rgba(
        src_w,
        src_h,
        rgba,
        (f64::from(ax), f64::from(ay), f64::from(aw), f64::from(ah)),
        fit_w,
        fit_h,
        true,
    );
    let mut mip_rgba = vec![0u8; (dst_w * dst_h * 4) as usize];
    let ox = ((dst_w - fit_w) / 2) as usize;
    let oy = ((dst_h - fit_h) / 2) as usize;
    for y in 0..fit_h as usize {
        let src_row = y * fit_w as usize * 4;
        let dst_row = ((oy + y) * dst_w as usize + ox) * 4;
        mip_rgba[dst_row..dst_row + fit_w as usize * 4]
            .copy_from_slice(&fitted[src_row..src_row + fit_w as usize * 4]);
    }

    let mut mips = Vec::with_capacity(9);
    let mut cur_w = dst_w;
    let mut cur_h = dst_h;
    loop {
        mips.push(Texture2DMip {
            size_x: cur_w as i32,
            size_y: cur_h as i32,
            size_z: 1,
            data: rgba_to_bgra(mip_rgba.clone()),
            storage: MipStorage::Inline,
        });
        if cur_w == 1 && cur_h == 1 {
            break;
        }
        let (nw, nh, next_rgba) = downsample_rgba_premul_box_2x(&mip_rgba, cur_w, cur_h);
        cur_w = nw;
        cur_h = nh;
        mip_rgba = next_rgba;
    }
    mips
}

fn rally_logo_asset_name(entry: &WrcgStageEntry) -> String {
    let raw = if entry.country.trim().is_empty() {
        entry.country_code.as_str()
    } else {
        entry.country.as_str()
    };
    let clean: String = raw.chars().filter(char::is_ascii_alphanumeric).collect();
    let token = if clean.is_empty() { "Custom" } else { &clean };
    format!("T_Wrcg{token}Logo")
}

fn cook_stage_rally_logo_texture(
    wrcg_fs: &WrcgFs,
    entry: &WrcgStageEntry,
    ui_dir: &Path,
    ui_ue_base: &str,
) -> Result<Option<String>> {
    let Some(vpath) =
        resolve_rally_logo_ptx_path(wrcg_fs, &entry.country_code, Some(&entry.rally_name))
    else {
        return Ok(None);
    };
    let pkgs = wrcg_fs.open_pkg_collection().ok();
    let Ok(raw) = wrcg_fs.read_bytes_with_pkg(&vpath, pkgs.as_ref()) else {
        return Ok(None);
    };
    let Ok(ptx) = read_ptx(&raw) else {
        return Ok(None);
    };
    let Some(m0) = ptx.mips.first() else {
        return Ok(None);
    };
    if m0.width == 0 || m0.height == 0 {
        return Ok(None);
    }
    let Ok(rgba) = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data) else {
        return Ok(None);
    };
    let mips = build_rally_logo_bgra_mips(
        m0.width,
        m0.height,
        &rgba,
        RALLY_LOGO_WIDTH,
        RALLY_LOGO_HEIGHT,
    );
    let obj_name = rally_logo_asset_name(entry);
    let pkg_path = format!("{ui_ue_base}/{obj_name}");
    Texture2DAsset::new(
        &pkg_path,
        &obj_name,
        PixelFormat::B8G8R8A8,
        RALLY_LOGO_WIDTH as i32,
        RALLY_LOGO_HEIGHT as i32,
        true,
        mips,
    )
    .with_compression_settings(TC_EDITOR_ICON)
    .with_lod_group(TEXTUREGROUP_UI)
    .with_never_stream(true)
    .write_to_files(&ui_dir.join(format!("{obj_name}.uasset")))?;
    eprintln!(
        "[rust-exporter] rally logo artwork '{vpath}': {}x{} -> {pkg_path} ({RALLY_LOGO_WIDTH}x{RALLY_LOGO_HEIGHT}, 9 mips)",
        m0.width, m0.height
    );
    Ok(Some(pkg_path))
}

fn rgba_to_bgra(mut rgba: Vec<u8>) -> Vec<u8> {
    for px in rgba.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
    rgba
}

/// Cook real WRCG loading screen and menu UI textures into `/Game/Environments/<Stage>/UI/`:
/// - `T_<Stage>TrackBkgWide` (`7680x2160` `PF_DXT1` inline, `TEXTUREGROUP_UI = 16`, `NeverStream`,
///   full uncropped 16:9 artwork in center 50% + blurred/darkened mirrored ultrawide wings)
/// - `T_<Stage>_Background` (`1325x922` `PF_B8G8R8A8`, `TC_EditorIcon`, `TEXTUREGROUP_UI = 16`)
/// - `T_<Stage>_Card` (`1720x448` `PF_B8G8R8A8`, `TC_EditorIcon`, `TEXTUREGROUP_UI = 16`, pillarbox-blur)
/// - `T_<Stage>_Lobby` (`170x100` `PF_B8G8R8A8`, `TC_EditorIcon`, `TEXTUREGROUP_UI = 16`)
/// - `T_Wrcg<Country>Logo` (`500x223` `PF_B8G8R8A8`, 9 mips, when rally plate exists)
pub(crate) fn cook_stage_ui_textures(
    wrcg_fs: &WrcgFs,
    entry: Option<&WrcgStageEntry>,
    stage_name: &str,
    env_dir: &Path,
    env_ue_base: &str,
) -> Result<Option<CookedStageUiTextures>> {
    let Some((vpath, src_w, src_h, rgba)) = load_stage_loading_ptx_rgba8(wrcg_fs, entry) else {
        return Ok(None);
    };
    let active = detect_active_content_rect(src_w, src_h, &rgba);
    eprintln!(
        "[rust-exporter] loading UI artwork '{vpath}': {src_w}x{src_h} (active rect {}x{} at {},{})",
        active.2, active.3, active.0, active.1
    );
    let ui_dir = env_dir.join("UI");
    fs::create_dir_all(&ui_dir)?;
    let ui_ue_base = format!("{env_ue_base}/UI");

    let wide_obj = format!("T_{stage_name}TrackBkgWide");
    let wide_pkg = format!("{ui_ue_base}/{wide_obj}");
    let wide_rgba = pillarbox_blur_fit_rgba(
        src_w,
        src_h,
        &rgba,
        active,
        LOADING_WIDE_WIDTH,
        LOADING_WIDE_HEIGHT,
        0.5,
    );
    let wide_dxt1 = encode_rgba_to_bc1(&wide_rgba, LOADING_WIDE_WIDTH, LOADING_WIDE_HEIGHT)?;
    Texture2DAsset::new_ui_dxt1(
        &wide_pkg,
        &wide_obj,
        LOADING_WIDE_WIDTH,
        LOADING_WIDE_HEIGHT,
        wide_dxt1,
    )?
    .write_to_files(&ui_dir.join(format!("{wide_obj}.uasset")))?;

    let emit_bgra = |suffix: &str, img_rgba: Vec<u8>, w: u32, h: u32| -> Result<String> {
        let obj = format!("T_{stage_name}_{suffix}");
        let pkg = format!("{ui_ue_base}/{obj}");
        Texture2DAsset::new_ui_bgra8(&pkg, &obj, w, h, rgba_to_bgra(img_rgba))?
            .write_to_files(&ui_dir.join(format!("{obj}.uasset")))?;
        Ok(pkg)
    };

    let background_pkg = emit_bgra(
        "Background",
        center_crop_resize_rgba(src_w, src_h, &rgba, active, 1325, 922),
        1325,
        922,
    )?;
    let card_pkg = emit_bgra(
        "Card",
        pillarbox_blur_fit_rgba(src_w, src_h, &rgba, active, 1720, 448, 1.0),
        1720,
        448,
    )?;
    let lobby_pkg = emit_bgra(
        "Lobby",
        center_crop_resize_rgba(src_w, src_h, &rgba, active, 170, 100),
        170,
        100,
    )?;
    let logo_pkg = if let Some(stage_entry) = entry {
        cook_stage_rally_logo_texture(wrcg_fs, stage_entry, &ui_dir, &ui_ue_base)?
    } else {
        None
    };
    Ok(Some(CookedStageUiTextures {
        loading_wide: wide_pkg,
        background: background_pkg,
        card: card_pkg,
        lobby: lobby_pkg,
        logo: logo_pkg,
    }))
}

/// Inputs for writing the 12 native Kunos `DarkMatter` GI and precomputed sun-shadow packages
/// under `Content/Levels/{stage_name}BakedOcclusionTextures/`.
pub(crate) struct DmGiEmitInput<'a> {
    pub content_root: &'a Path,
    pub stage_name: &'a str,
    pub baked: &'a BakedDmGiOutput,
    pub preset: &'a DmBiomeLightingPreset,
}

/// Emit all 12 uncompressed inline `Texture2D` / `VolumeTexture` packages produced by
/// `dm_gi_bake::bake_dm_gi` and construct the matching [`BakedDmLightingSpec`] for `.umap` wiring.
pub(crate) fn emit_baked_dm_gi_packages(input: &DmGiEmitInput<'_>) -> Result<BakedDmLightingSpec> {
    let baked = input.baked;
    let [ix, iy] = baked.indirection_dims;
    let [ax, ay, az] = baked.atlas_dims;
    if ix == 0 || iy == 0 || ax == 0 || ay == 0 || az == 0 {
        bail!(
            "Cannot emit DarkMatter GI packages with zero dimension (ind={ix}x{iy}, atlas={ax}x{ay}x{az})"
        );
    }
    if !baked.height_atlas_g16.len().is_multiple_of(2) {
        bail!(
            "T_ProbeColumnsHeightAtlas_M G16 byte length {} is not even",
            baked.height_atlas_g16.len()
        );
    }

    let folder_name = format!("{}BakedOcclusionTextures", input.stage_name);
    let base_pkg = format!("/Game/Levels/{folder_name}");
    let out_dir = input.content_root.join("Levels").join(&folder_name);
    fs::create_dir_all(&out_dir)
        .with_context(|| format!("Failed to create {}", out_dir.display()))?;

    let ind_obj = "T_IndirectionTexture_M";
    let ind_pkg = format!("{base_pkg}/{ind_obj}");
    Texture2DAsset::new_bgra8_linear_inline(
        &ind_pkg,
        ind_obj,
        ix,
        iy,
        baked.indirection_bgra.clone(),
    )?
    .write_to_files(&out_dir.join(format!("{ind_obj}.uasset")))?;

    let height_obj = "T_ProbeColumnsHeightAtlas_M";
    let height_pkg = format!("{base_pkg}/{height_obj}");
    let height_u16: Vec<u16> = baked
        .height_atlas_g16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();
    Texture2DAsset::new_g16_inline(&height_pkg, height_obj, ax, ay, &height_u16)?
        .write_to_files(&out_dir.join(format!("{height_obj}.uasset")))?;

    let mut sh_texture_pkgs = [const { String::new() }; 6];
    let sh0_obj = "T_ProbesSHCoeff_0";
    let sh0_pkg = format!("{base_pkg}/{sh0_obj}");
    VolumeTextureAsset::new_float_rgba(&sh0_pkg, sh0_obj, ax, ay, az, baked.sh0_rgba16f.clone())?
        .write_to_files(&out_dir.join(format!("{sh0_obj}.uasset")))?;
    sh_texture_pkgs[0] = sh0_pkg;

    for (idx, voxels) in baked.sh1_to_5_bgra.iter().enumerate() {
        let slot = idx + 1;
        let obj = format!("T_ProbesSHCoeff_{slot}");
        let pkg = format!("{base_pkg}/{obj}");
        VolumeTextureAsset::new_bgra8(&pkg, &obj, ax, ay, az, voxels.clone())?
            .write_to_files(&out_dir.join(format!("{obj}.uasset")))?;
        sh_texture_pkgs[slot] = pkg;
    }

    let mut shadow_map_pkgs = [const { String::new() }; 4];
    for (idx, voxels) in baked.baked_shadows_bgra.iter().enumerate() {
        let obj = format!("T_BakedShadow_{idx}");
        let pkg = format!("{base_pkg}/{obj}");
        VolumeTextureAsset::new_bgra8(&pkg, &obj, ax, ay, az, voxels.clone())?
            .write_to_files(&out_dir.join(format!("{obj}.uasset")))?;
        shadow_map_pkgs[idx] = pkg;
    }

    let lods = baked.dm_num_brick_lods.clamp(1, 3) as usize;
    let preset = input.preset;
    let lhc = preset.skylight_lower_hemisphere_color;
    Ok(BakedDmLightingSpec {
        indirection_map_pkg: ind_pkg,
        probe_z_offset_map_pkg: height_pkg,
        sh_texture_pkgs,
        shadow_map_pkgs,
        dm_num_brick_lods: lods as i32,
        dm_global_bounds_min_cm: baked.dm_global_bounds_min_cm,
        dm_global_bounds_max_cm: baked.dm_global_bounds_max_cm,
        dm_height_scale_offset: [
            f64::from(baked.dm_height_scale_offset_cm[0]),
            f64::from(baked.dm_height_scale_offset_cm[1]),
        ],
        dm_sh_scale_offsets: baked
            .dm_sh_scale_offsets
            .map(|p| [f64::from(p[0]), f64::from(p[1])]),
        dm_irradiance_brick_sizes: baked.dm_irradiance_brick_size[..lods].to_vec(),
        dm_irradiance_brick_extents_cm: baked.dm_irradiance_brick_extent_cm[..lods]
            .iter()
            .map(|e| [f64::from(e[0]), f64::from(e[1]), f64::from(e[2])])
            .collect(),
        dm_occlusion_pow: preset.dm_occlusion_pow,
        dm_sky_bounce: preset.dm_sky_bounce,
        dm_sun_bounce: preset.dm_sun_bounce,
        skylight_intensity: preset.skylight_intensity,
        skylight_lower_hemisphere_color: [lhc[0], lhc[1], lhc[2], 1.0],
        sun_day_time: preset.sun_day_time,
        sun_time_range: [
            f64::from(preset.sun_time_range[0]),
            f64::from(preset.sun_time_range[1]),
        ],
        precomputed_shadows_global: 1.0,
        auto_exposure_bias: preset.auto_exposure_bias,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use wrcg_formats::terrain_extract::PwsVegetationInstance;

    #[test]
    fn extract_vegetation_from_pws_clamps_to_active_terrain_window() {
        let terrain = ExtractedTerrain {
            level: "TEST".into(),
            pws_path: "TEST.PWS".into(),
            origin_xy_m: [-2048.0, -2048.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 0,
            height_2m_height: 0,
            heights_2m: Vec::new(),
            positions: Vec::new(),
            triangles: Vec::new(),
            tri_layers: Vec::new(),
            mesh_window_m: [0.0, 0.0, 512.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 16,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            vegetation_trees: vec![
                // Inside active terrain window [4..508] x [4..508] -> KEPT
                PwsVegetationInstance {
                    type_index: 11,
                    is_section_d_tree: true,
                    x_m: 250.0,
                    y_m: 250.0,
                    z_m: 10.0,
                    yaw_deg: 30.0,
                    scale: 1.2,
                },
                // Beyond active terrain skirt (x = 520 > 508) -> CLAMPED OUT
                PwsVegetationInstance {
                    type_index: 11,
                    is_section_d_tree: true,
                    x_m: 520.0,
                    y_m: 250.0,
                    z_m: 10.0,
                    yaw_deg: 0.0,
                    scale: 1.0,
                },
                // Within 4 m skirt border (y = 2 < 4) -> CLAMPED OUT
                PwsVegetationInstance {
                    type_index: 18,
                    is_section_d_tree: true,
                    x_m: 100.0,
                    y_m: 2.0,
                    z_m: 10.0,
                    yaw_deg: 0.0,
                    scale: 1.0,
                },
            ],
            vegetation_ground: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
        };
        let veg_types = vec![
            PlmVegetationType {
                index: 11,
                name: "Douglas_Height_02".into(),
                min_scale: 0.8,
                max_scale: 1.4,
            },
            PlmVegetationType {
                index: 18,
                name: "Oak_2".into(),
                min_scale: 0.8,
                max_scale: 1.4,
            },
        ];

        let z_filter = VegetationZFilter::from_stage(Some(&terrain), None, &[]);
        let mut grouped = BTreeMap::new();
        let mut foliage = Vec::new();
        let placement = PwsGrassPlacement {
            region: FoliageRegion::CentralEurope,
            surface_sampler: None,
            road_clearance: None,
            vegetation_asset_uris: None,
            prop_obstacles: &[],
            inclined_wall_obbs: &[],
            terrain_layers: &[],
            is_gravel: false,
        };
        extract_vegetation_from_pws(
            &terrain,
            &veg_types,
            [0.0, 0.0, 0.0],
            &z_filter,
            &placement,
            &mut grouped,
            &mut foliage,
        );
        assert_eq!(foliage.len(), 1);
        assert_eq!(foliage[0].species, "pine");
        assert_eq!(grouped.values().map(Vec::len).sum::<usize>(), 1);
    }

    fn pws_grass_test_inputs() -> (ExtractedTerrain, Vec<PlmVegetationType>, RoadClearanceField) {
        let ground = |type_index: u8, x_m: f32, scale: f32| PwsVegetationInstance {
            type_index,
            is_section_d_tree: false,
            x_m,
            y_m: x_m,
            z_m: 10.0,
            yaw_deg: 0.0,
            scale,
        };
        let terrain = ExtractedTerrain {
            level: "TEST".into(),
            pws_path: "TEST.PWS".into(),
            origin_xy_m: [0.0, 0.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 0,
            height_2m_height: 0,
            heights_2m: Vec::new(),
            positions: Vec::new(),
            triangles: Vec::new(),
            tri_layers: Vec::new(),
            mesh_window_m: [0.0, 0.0, 512.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 16,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            vegetation_trees: Vec::new(),
            vegetation_ground: vec![
                // Root inside the road mask -> must be filtered out.
                ground(23, 250.0, 2.0),
                // Root clear of the road: raw scale 2.0 must clamp to target species range.
                ground(23, 260.0, 2.0),
                // Thick/reeds type must also map to compact/medium, never gc_ext_*.
                ground(24, 270.0, 3.0),
            ],
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
        };
        let veg_types = vec![
            PlmVegetationType {
                index: 23,
                name: "GRASS_CUT".into(),
                min_scale: 1.0,
                max_scale: 2.0,
            },
            PlmVegetationType {
                index: 24,
                name: "ThickGrass".into(),
                min_scale: 1.0,
                max_scale: 2.0,
            },
        ];
        // Build a 0.5 m field covering [240..300]^2 with the 250,250 cell on the road.
        let (origin, cell, width, height) = ([240.0f32, 240.0], 0.5f32, 120usize, 120usize);
        let mut dist_m = vec![10.0f32; width * height];
        let gx = ((250.0 - origin[0]) / cell).floor() as usize;
        let gy = ((250.0 - origin[1]) / cell).floor() as usize;
        dist_m[gy * width + gx] = 0.0;
        let road_field = RoadClearanceField {
            origin_m: origin,
            cell_m: cell,
            width,
            height,
            dist_m,
            curb_dist_m: Vec::new(),
            road_z_m: Vec::new(),
            has_road: true,
        };
        (terrain, veg_types, road_field)
    }

    #[test]
    fn pws_grass_maps_to_compact_species_clamps_scale_and_clears_road_footprint() {
        let (terrain, veg_types, road_field) = pws_grass_test_inputs();
        let z_filter = VegetationZFilter::from_stage(Some(&terrain), None, &[]);
        let mut grouped = BTreeMap::new();
        let mut foliage = Vec::new();
        extract_vegetation_from_pws(
            &terrain,
            &veg_types,
            [0.0, 0.0, 0.0],
            &z_filter,
            &PwsGrassPlacement {
                region: FoliageRegion::CentralEurope,
                surface_sampler: None,
                road_clearance: Some(&road_field),
                vegetation_asset_uris: None,
                prop_obstacles: &[],
                inclined_wall_obbs: &[],
                terrain_layers: &[],
                is_gravel: false,
            },
            &mut grouped,
            &mut foliage,
        );
        assert_eq!(
            foliage.len(),
            2,
            "on-road PWS grass root must be rejected, got {:?}",
            foliage.iter().map(|f| &f.species).collect::<Vec<_>>()
        );
        assert!(
            grouped.is_empty(),
            "PWS grass must not enter tree/shrub HISM groups"
        );
        for inst in &foliage {
            assert!(
                !inst.species.starts_with("gc_ext_"),
                "PWS grass must never map to giant gc_ext_* patch: {}",
                inst.species
            );
            let def = crate::foliage_07::regional_groundcover_def(
                FoliageRegion::CentralEurope,
                &inst.species,
            )
            .unwrap_or_else(|| panic!("unmapped PWS grass species {}", inst.species));
            assert!(
                inst.scale >= f64::from(def.scale[0]) - 1e-6
                    && inst.scale <= f64::from(def.scale[1]) + 1e-6,
                "PWS grass {} scale {} outside [{}, {}]",
                inst.species,
                inst.scale,
                def.scale[0],
                def.scale[1]
            );
        }
        let cut = foliage
            .iter()
            .find(|i| (i.position_cm[0] - 26000.0).abs() < 100.0)
            .expect("off-road GRASS_CUT kept");
        let def =
            crate::foliage_07::regional_groundcover_def(FoliageRegion::CentralEurope, &cut.species)
                .expect("known species");
        assert!(def.scale[1] <= 2.9 + 1e-5);
    }

    #[test]
    fn vegetation_z_filter_rejects_zero_fallback_and_heightfield_outliers() {
        let terrain = ExtractedTerrain {
            level: "PANZER".into(),
            pws_path: "PANZER.PWS".into(),
            origin_xy_m: [0.0, 0.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 4,
            height_2m_height: 4,
            heights_2m: vec![285.0; 16],
            positions: vec![[0.0, 0.0, 270.0], [10.0, 10.0, 305.0]],
            triangles: Vec::new(),
            tri_layers: Vec::new(),
            mesh_window_m: [0.0, 0.0, 512.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 1,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
        };
        let z_filter = VegetationZFilter::from_stage(Some(&terrain), None, &[]);

        // Valid tree sitting on 285 m terrain -> ACCEPTED
        assert!(z_filter.accepts(4.0, 4.0, 285.5));
        // Zero-fallback Z (`z = 0.0`, which would shift to -28,295 cm!) -> REJECTED
        assert!(!z_filter.accepts(4.0, 4.0, 0.0));
        // Underground outlier 15 m below local 285 m ground -> REJECTED
        assert!(!z_filter.accepts(4.0, 4.0, 270.0));
        // Airborne outlier 25 m above local 285 m ground -> REJECTED
        assert!(!z_filter.accepts(4.0, 4.0, 310.0));
        // Outside global terrain range `[265..325]` -> REJECTED
        assert!(!z_filter.accepts(50.0, 50.0, 250.0));
        assert!(!z_filter.accepts(50.0, 50.0, 340.0));
        assert!(!z_filter.accepts(4.0, 4.0, f32::NAN));
    }

    #[test]
    fn corridor_obb_guard_rejects_encroaching_building_and_keeps_roadside_and_overhead_colliders() {
        // Straight road along +X from x=0..100 m at y=0, z=0 (UE5 cm).
        let route_ue_cm: Vec<[f64; 3]> = (0..=100)
            .map(|i| [f64::from(i) * 100.0, 0.0, 0.0])
            .collect();

        // 1. Oversized building OBB centered 15.4 m off Corner #2 (like BATIMENT_DASAUTO with
        //    21.5 m half-extent protruding across the lane!) -> MUST BE REJECTED!
        assert!(obb_encroaches_route_corridor(
            [5000.0, 1540.0, 500.0],
            [0.0, 0.0, 0.0],
            [890.0, 2150.0, 1020.0],
            &route_ue_cm,
        ));

        // 2. Same building with corrected true half-extents (10.75 m -> closest edge at 4.65 m
        //    from centerline, safely outside 2.1 m corridor) -> KEPT!
        assert!(!obb_encroaches_route_corridor(
            [5000.0, 1540.0, 500.0],
            [0.0, 0.0, 0.0],
            [445.0, 1075.0, 510.0],
            &route_ue_cm,
        ));

        // 3. Rotated 45-deg wall whose corner pokes to 1.5 m from centerline -> REJECTED!
        assert!(obb_encroaches_route_corridor(
            [4000.0, 320.0, 100.0],
            [0.0, 45.0, 0.0],
            [260.0, 40.0, 120.0],
            &route_ue_cm,
        ));

        // 4. Roadside guardrail safely 2.8 m from centerline (half-thickness 20 cm -> edge at 2.6 m) -> KEPT!
        assert!(!obb_encroaches_route_corridor(
            [3000.0, 280.0, 80.0],
            [0.0, 0.0, 0.0],
            [400.0, 20.0, 60.0],
            &route_ue_cm,
        ));

        // 5. Overhead start arch spanning across the road at z in [320..520 cm] (above 185 cm) -> KEPT!
        assert!(!obb_encroaches_route_corridor(
            [2000.0, 0.0, 420.0],
            [0.0, 0.0, 0.0],
            [60.0, 500.0, 100.0],
            &route_ue_cm,
        ));

        // 6. Triangle-mesh hull encroaching into the lane at car height (z=1.0 m, y=0.8 m) -> REJECTED!
        let blocking_verts = [[50.0f32, 0.8, 0.5], [52.0, 0.8, 0.5], [51.0, 0.8, 1.5]];
        assert!(mesh_encroaches_route_corridor(
            &blocking_verts,
            &[[0, 1, 2]],
            &route_ue_cm,
        ));

        // 7. Triangle-mesh hull safely 3.5 m off centerline -> KEPT!
        let safe_verts = [[50.0f32, 3.5, 0.5], [52.0, 3.5, 0.5], [51.0, 3.5, 1.5]];
        assert!(!mesh_encroaches_route_corridor(
            &safe_verts,
            &[[0, 1, 2]],
            &route_ue_cm,
        ));
    }

    #[test]
    fn vegetation_route_clearance_enforces_tree_shrub_and_grass_corridors() {
        let route: Vec<RoutePoint> = (0..=40)
            .map(|i| RoutePoint {
                s_m: f64::from(i),
                pos: DVec3::new(f64::from(i), 0.0, 10.0),
            })
            .collect();
        let z_filter = VegetationZFilter::from_stage(None, None, &route);
        assert!(!z_filter.clears_route(20.0, 2.9, "oak"));
        assert!(!z_filter.clears_route(20.0, 2.9, "pine"));
        assert!(z_filter.clears_route(20.0, 3.1, "oak"));
        assert!(!z_filter.clears_route(20.0, 2.1, "shrub"));
        assert!(z_filter.clears_route(20.0, 2.3, "shrub"));
        assert!(!z_filter.clears_route(20.0, 0.5, "grass"));
        assert!(!z_filter.clears_route(20.0, 2.9, "grass"));
        assert!(z_filter.clears_route(20.0, 3.1, "grass"));
    }

    #[test]
    fn resolve_prm_road_physmat_maps_concrete_kerb_cobbles_and_regional_fallback() {
        assert_eq!(
            resolve_prm_road_physmat("KERB_PAINTED", "ROAD_01.PRM", AcrRegion::Alsace),
            "PM_SurfaceKerb"
        );
        assert_eq!(
            resolve_prm_road_physmat("COBBLE_OLD", "VILLAGE.PRM", AcrRegion::Alsace),
            "PM_SurfaceCobblestones"
        );
        assert_eq!(
            resolve_prm_road_physmat("CONCRETE", "ROAD_01.PRM", AcrRegion::Alsace),
            "PM_SurfaceConcrete"
        );
        assert_eq!(
            resolve_prm_road_physmat("ASPHALT", "DE_PANZER_ROAD_01.PRM", AcrRegion::Alsace),
            "PM_SurfaceTarmacSmooth"
        );
        assert_eq!(
            resolve_prm_road_physmat("GRAVEL", "GB_WALES_ROAD_01.PRM", AcrRegion::Wales),
            wrcg_surface_to_regional_physmat("GRAVEL", AcrRegion::Wales)
        );
    }

    #[test]
    fn solid_obstacle_visual_bounds_fallback_adds_boulder_and_guards_corridor() {
        use wrcg_formats::stage_extract::ExtractedPropAsset;

        assert!(is_solid_obstacle_without_phac(
            "ROCK_BOULDER_01",
            "ROCK.PSI"
        ));
        assert!(is_solid_obstacle_without_phac("HAYBALE_02", "PROPS.PSI"));
        assert!(is_solid_obstacle_without_phac(
            "CMN_HAYSTACK_ADAC",
            "PROPS.PSI"
        ));
        for (node, psi) in [
            ("HAYSTACK_04", "DATA:/PROPS/HAYSTACK.PSI"),
            ("CMN_HAYSTACK_ADAC", "DATA:/PROPS/CMN_HAYSTACK_ADAC.PSI"),
            (
                "CMN_WHITE_PLASTIC_HAYBALL",
                "DATA:/PROPS/CMN_WHITE_PLASTIC_HAYBALL.PSI",
            ),
            ("HAYBALE_02", "DATA:/PROPS/HAYBALE_02.PSI"),
        ] {
            let prop = PlacedPropInstance {
                node_id: 1,
                node_name: node.into(),
                psi_path: psi.into(),
                p3d_path: None,
                world_transform: Mat4::IDENTITY,
                materials: Vec::new(),
                simple_colliders: Vec::new(),
                has_triangle_mesh_collider: false,
                max_visible_distance: None,
                is_static_baked: false,
                custom_color: None,
                is_water: false,
            };
            assert_eq!(
                classify_prop_physmat(&prop, AcrRegion::Alsace),
                "PM_DynamicHay",
                "{node} must use PM_DynamicHay in BakedData"
            );
        }
        assert!(!is_solid_obstacle_without_phac("DECAL_SKID", "DECAL.PSI"));
        assert!(!is_solid_obstacle_without_phac("BANNER_WRC", "BANNER.PSI"));
        assert!(!is_solid_obstacle_without_phac("SIGN_POST_01", "SIGN.PSI"));
        assert!(!is_solid_obstacle_without_phac(
            "DECAL_ROCK_01",
            "DECAL.PSI"
        ));

        let route_ue_cm: Vec<[f64; 3]> =
            (0..=20).map(|i| [f64::from(i) * 100.0, 0.0, 0.0]).collect();
        let asset = ExtractedPropAsset {
            psi_path: "BOULDER_01.PSI".into(),
            p3d_path: "BOULDER_01.P3D".into(),
            psi_bindings: BTreeMap::new(),
            psi_bindings_by_slot: BTreeMap::new(),
            materials_by_node: BTreeMap::new(),
            materials_by_pma: BTreeMap::new(),
            mesh_bbox_min: Vec3::new(-1.0, -1.0, 0.0),
            mesh_bbox_max: Vec3::new(1.0, 1.0, 1.6),
            mesh_count: 1,
            phys_shapes: Vec::new(),
        };
        let mk_prop = |node_id: u32, y_m: f32| PlacedPropInstance {
            node_id,
            node_name: "ROCK_BOULDER_01".into(),
            psi_path: "BOULDER_01.PSI".into(),
            p3d_path: Some("BOULDER_01.P3D".into()),
            world_transform: Mat4::from_translation(Vec3::new(10.0, y_m, 0.0)),
            materials: Vec::new(),
            simple_colliders: Vec::new(),
            has_triangle_mesh_collider: false,
            max_visible_distance: None,
            is_static_baked: true,
            custom_color: None,
            is_water: false,
        };

        let mut builder = BakedCollisionBuilder::with_region(AcrRegion::Wales);
        // Safe roadside boulder 4.5 m off centerline -> accepted and added as SimpleBoxCollider.
        let kept_safe = add_prop_visual_bounds_fallback_collider(
            &mut builder,
            &asset,
            &mk_prop(1, 4.5),
            "Test",
            "PM_WallRock",
            [0.0, 0.0, 0.0],
            &route_ue_cm,
        )
        .unwrap();
        assert!(kept_safe);

        // Boulder sitting directly in the driving lane (`y = 0.5 m`) -> rejected by corridor guard!
        let kept_encroaching = add_prop_visual_bounds_fallback_collider(
            &mut builder,
            &asset,
            &mk_prop(2, 0.5),
            "Test",
            "PM_WallRock",
            [0.0, 0.0, 0.0],
            &route_ue_cm,
        )
        .unwrap();
        assert!(!kept_encroaching);
        let built = builder.build();
        assert_eq!(built.simple_colliders.len(), 1);
    }

    #[test]
    fn solid_obstacle_tokens_and_snowbank_physmat() {
        assert!(is_solid_obstacle_without_phac(
            "TIRESSTACK_GROUP_SIGN_02",
            "DATA:/PROPS/TIRESSTACK_GROUP_SIGN_02.PSI"
        ));
        assert!(is_solid_obstacle_without_phac(
            "HOUSESKENYA_01",
            "DATA:/PROPS/HOUSESKENYA_01.PSI"
        ));
        assert!(is_solid_obstacle_without_phac(
            "BRICK_RUBBLE_02",
            "DATA:/PROPS/BRICK_RUBBLE_02.PSI"
        ));
        assert!(is_solid_obstacle_without_phac(
            "SNOW_EMBARKMENT_05",
            "DATA:/PROPS/SNOW_EMBARKMENT_05.PSI"
        ));
        assert!(is_solid_obstacle_without_phac(
            "CONCRETE_METAL_FENCE_2_MIDDLE",
            "DATA:/PROPS/CONCRETE_METAL_FENCE_2_MIDDLE.PSI"
        ));
        for (node, psi, expected_pm) in [
            (
                "TIRESSTACK_GROUP_SIGN_02",
                "DATA:/PROPS/TIRESSTACK_GROUP_SIGN_02.PSI",
                "PM_WallTire",
            ),
            (
                "SNOW_EMBARKMENT_05",
                "DATA:/PROPS/SNOW_EMBARKMENT_05.PSI",
                "PM_SurfaceSnowBankSweden",
            ),
            (
                "SNOW_EMBANKMENT_04",
                "DATA:/PROPS/SNOW_EMBANKMENT_04.PSI",
                "PM_SurfaceSnowBankSweden",
            ),
            (
                "SNOWBLOCK_ROCK_01",
                "DATA:/PROPS/SNOWBLOCK_ROCK_01.PSI",
                "PM_SurfaceSnowBankSweden",
            ),
        ] {
            let prop = PlacedPropInstance {
                node_id: 9,
                node_name: node.into(),
                psi_path: psi.into(),
                p3d_path: None,
                world_transform: Mat4::IDENTITY,
                materials: Vec::new(),
                simple_colliders: Vec::new(),
                has_triangle_mesh_collider: false,
                max_visible_distance: None,
                is_static_baked: true,
                custom_color: None,
                is_water: false,
            };
            assert_eq!(
                classify_prop_physmat(&prop, AcrRegion::Sweden),
                expected_pm,
                "{node} must classify as {expected_pm}"
            );
        }
    }

    #[test]
    fn collect_extracted_terrain_collision_with_layers_maps_plm_layer_names() {
        use crate::bakeddata::acr07_phys_material_index;

        let terrain = ExtractedTerrain {
            level: "TEST".into(),
            pws_path: "TEST.PWS".into(),
            origin_xy_m: [0.0, 0.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 0,
            height_2m_height: 0,
            heights_2m: Vec::new(),
            positions: vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
            triangles: vec![[0, 1, 2]],
            tri_layers: vec![5],
            mesh_window_m: [0.0, 0.0, 256.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 1,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
        };
        let layers = vec![
            PlmTerrainLayer {
                index: 5,
                name: "Cobble_Village".into(),
                diffuse_map: Some("COBBLE_DIFF.PTX".into()),
                normal_map: None,
                physics_material: Some("COBBLESTONES".into()),
                roughness: 0.85,
                tint_rgba: [1.0, 1.0, 1.0, 1.0],
                specular: 0.35,
            },
            PlmTerrainLayer {
                index: 6,
                name: "Grass_Verge".into(),
                diffuse_map: Some("PANZER/ROADSIDE_GRASS_DIFF.PTX".into()),
                normal_map: None,
                physics_material: None,
                roughness: 0.9,
                tint_rgba: [1.0, 1.0, 1.0, 1.0],
                specular: 0.1,
            },
        ];
        let mut terrain = terrain;
        terrain.triangles.push([0, 1, 2]);
        terrain.tri_layers.push(6);
        let mut builder = BakedCollisionBuilder::with_region(AcrRegion::Alsace);
        collect_extracted_terrain_collision_with_layers(
            &mut builder,
            &terrain,
            &layers,
            None,
            "Test",
            [0.0, 0.0, 0.0],
            AcrRegion::Alsace,
        )
        .unwrap();
        let built = builder.build();
        assert_eq!(built.meshes.len(), 2);
        let expected_cobble = acr07_phys_material_index("PM_SurfaceCobblestones").unwrap() as i32;
        let expected_grass = acr07_phys_material_index("PM_SurfaceGrass").unwrap() as i32;
        let imports: Vec<i32> = built
            .meshes
            .iter()
            .map(|m| m.phys_material_import)
            .collect();
        assert!(imports.contains(&-(expected_cobble + 3)));
        assert!(
            imports.contains(&-(expected_grass + 3)),
            "diffuse path tokens PANZER/ROAD must not misclassify Grass_Verge: {imports:?}"
        );
    }

    #[test]
    fn terrain_collision_corridor_keeps_near_route_and_prunes_far_triangles() {
        let terrain = ExtractedTerrain {
            level: "TEST".into(),
            pws_path: "TEST.PWS".into(),
            origin_xy_m: [0.0, 0.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 0,
            height_2m_height: 0,
            heights_2m: Vec::new(),
            positions: vec![
                // Triangle 0: right on route (x = 10, y = 0) -> KEPT
                [10.0, 0.0, 0.0],
                [12.0, 0.0, 0.0],
                [10.0, 2.0, 0.0],
                // Triangle 1: 120 m off route (inside 150 m corridor) -> KEPT
                [10.0, 120.0, 0.0],
                [12.0, 120.0, 0.0],
                [10.0, 122.0, 0.0],
                // Triangle 2: 350 m off route (outside 150 m corridor) -> PRUNED
                [10.0, 350.0, 0.0],
                [12.0, 350.0, 0.0],
                [10.0, 352.0, 0.0],
                // Triangle 3: 20 m behind start (-20, 0) -> KEPT
                [-20.0, 0.0, 0.0],
                [-18.0, 0.0, 0.0],
                [-20.0, 2.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]],
            tri_layers: vec![0, 0, 0, 0],
            mesh_window_m: [0.0, 0.0, 512.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 1,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
        };
        let route = vec![
            RoutePoint {
                s_m: 0.0,
                pos: DVec3::new(0.0, 0.0, 0.0),
            },
            RoutePoint {
                s_m: 40.0,
                pos: DVec3::new(40.0, 0.0, 0.0),
            },
        ];
        let corridor = TerrainCollisionCorridor::from_route_and_prms(&route, &[]).unwrap();
        let mut builder = BakedCollisionBuilder::with_region(AcrRegion::Generic);
        collect_extracted_terrain_collision_with_layers(
            &mut builder,
            &terrain,
            &[],
            Some(&corridor),
            "Test",
            [0.0; 3],
            AcrRegion::Generic,
        )
        .unwrap();
        let built = builder.build();
        assert_eq!(built.total_triangles(), 3);
    }

    #[test]
    fn off_world_prop_z_filter_rejects_corrupt_negative_z_and_keeps_normal_props() {
        let route_bounds = Some([-10.0f32, 12.0f32]);
        assert!(!is_prop_z_sane([100.0, 200.0, -1349.6], None, route_bounds));
        assert!(!is_prop_z_sane([100.0, 200.0, -1869.7], None, route_bounds));
        assert!(!is_prop_z_sane(
            [100.0, 200.0, f32::NAN],
            None,
            route_bounds
        ));
        assert!(is_prop_z_sane([100.0, 200.0, 8.5], None, route_bounds));
        assert!(is_prop_z_sane([100.0, 200.0, -250.0], None, route_bounds));
    }

    #[test]
    fn shared_terrain_detail_normal_preserves_2048_bc5_never_stream() {
        let dir =
            std::env::temp_dir().join(format!("stage_studio_detnrm_test_{}", std::process::id()));
        let _ = stage_core::fs_ops::remove_dir_retry(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dim = 2048u32;
        let mut rgba = vec![128u8; (dim as usize) * (dim as usize) * 4];
        for px in rgba.as_chunks_mut::<4>().0 {
            px[0] = 150;
            px[1] = 110;
            px[2] = 250;
            px[3] = 255;
        }
        let (_, obj) = write_shared_terrain_detail_normal_asset(
            "Test",
            "/Game/Test",
            &dir,
            Some((dim, dim, rgba)),
        )
        .unwrap();
        let tex = Texture2DAsset::read_from_files(&dir.join(format!("{obj}.uasset"))).unwrap();
        assert_eq!((tex.size_x, tex.size_y), (2048, 2048));
        assert_eq!(tex.pixel_format, PixelFormat::Bc5);
        assert!(tex.never_stream);
        assert!(!tex.srgb);
        let _ = stage_core::fs_ops::remove_dir_retry(&dir);
    }

    #[test]
    fn junction_priorities_follow_route_coverage_instead_of_offroad_name_demotion() {
        let slab = |x0: f32| {
            vec![
                (
                    [x0, 0.0, 10.0],
                    [x0 + 10.0, 0.0, 10.0],
                    [x0 + 10.0, 6.0, 10.0],
                ),
                ([x0, 0.0, 10.0], [x0 + 10.0, 6.0, 10.0], [x0, 6.0, 10.0]),
            ]
        };
        let route_on_apron: Vec<RoutePoint> = (0..=30)
            .map(|i| RoutePoint {
                s_m: f64::from(i),
                pos: DVec3::new(5.0, 1.0 + f64::from(i) * 0.1, 10.0),
            })
            .collect();
        // Asset 0: ROAD_* off-route slab; Asset 1: OFF_ROAD_* apron carrying the route.
        let per_asset = vec![(true, slab(40.0)), (false, slab(0.0))];
        let ranks = prm_junction_priorities(&per_asset, &route_on_apron);
        assert_eq!(
            ranks,
            vec![1, 0],
            "route-carrying OFF_ROAD apron must outrank off-route ROAD slab"
        );

        // Same footprint carrying the route: primary ROAD wins the smooth-junction tie-break.
        let tied = vec![(false, slab(0.0)), (true, slab(0.0))];
        assert_eq!(prm_junction_priorities(&tied, &route_on_apron), vec![1, 0]);
    }

    #[test]
    fn center_crop_resize_trims_letterbox_and_inspects_real_panzerplatte_loading_ptx() {
        // Synthetic 16:9 content inside black top/bottom bars of a 64x64 square image.
        let mut sq = vec![0u8; 64 * 64 * 4];
        for y in 14..50 {
            for x in 0..64 {
                let o = (y * 64 + x) * 4;
                sq[o] = 200;
                sq[o + 1] = 100;
                sq[o + 2] = 50;
                sq[o + 3] = 255;
            }
        }
        let active = detect_active_content_rect(64, 64, &sq);
        assert_eq!(active, (0, 14, 64, 36));
        let cropped = center_crop_resize_rgba(64, 64, &sq, active, 32, 9);
        assert_eq!(cropped.len(), 32 * 9 * 4);
        assert!(cropped[0] > 180 && cropped[1] > 80 && cropped[3] == 255);

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let Ok(installs) = stage_core::config::InstallsConfig::load(&root) else {
            return;
        };
        if installs.validate().is_err() {
            return;
        }
        let wrcg_fs = WrcgFs::new(installs.wrcg, root.join("work").join("wrcg_fs"));
        let Ok(entries) = discover_wrcg_stages(&wrcg_fs) else {
            return;
        };
        let Some(entry) = entries
            .iter()
            .find(|e| e.level_folder.eq_ignore_ascii_case("SSS_DE_PANZERPLATTE"))
        else {
            return;
        };
        let Some((vpath, w, h, rgba)) = load_stage_loading_ptx_rgba8(&wrcg_fs, Some(entry)) else {
            return;
        };
        let rect = detect_active_content_rect(w, h, &rgba);
        let aspect = f64::from(rect.2) / f64::from(rect.3.max(1));
        assert!(
            (1.65..=1.90).contains(&aspect),
            "WRCG loading PTX '{vpath}' ({w}x{h}) active rect {rect:?} must trim bottom/right padding to ~16:9 (got aspect {aspect:.3})"
        );
        let wide = center_crop_resize_rgba(w, h, &rgba, rect, 384, 108);
        assert_eq!(wide.len(), 384 * 108 * 4);
        // Bottom row of the 32:9 banner must be real artwork, never trimmed black padding.
        let bot_row_avg: f64 = wide[(384 * 107 * 4)..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2]))
            .sum::<f64>()
            / (384.0 * 3.0);
        assert!(
            bot_row_avg > 15.0,
            "Cropped 32:9 loading banner bottom row must contain artwork, got avg luma {bot_row_avg:.1}"
        );
    }

    #[test]
    fn pillarbox_blur_loading_banner_preserves_center_and_darkens_wings() {
        // 160x90 synthetic 16:9 artwork: bright orange top strip, blue bottom strip,
        // vivid red left border, bright green right border.
        let (sw, sh) = (160u32, 90u32);
        let mut src = vec![0u8; (sw * sh * 4) as usize];
        for y in 0..sh {
            for x in 0..sw {
                let o = ((y * sw + x) * 4) as usize;
                let (r, g, b) = if x < 20 {
                    (220, 40, 40)
                } else if x >= sw - 20 {
                    (40, 220, 40)
                } else if y < sh / 2 {
                    (240, 180, 60)
                } else {
                    (60, 120, 240)
                };
                src[o] = r;
                src[o + 1] = g;
                src[o + 2] = b;
                src[o + 3] = 255;
            }
        }
        let (dw, dh) = (768u32, 216u32); // Exact 1:10 scale of 7680x2160.
        let out = pillarbox_blur_fit_rgba(sw, sh, &src, (0, 0, sw, sh), dw, dh, 0.5);
        assert_eq!(out.len(), (dw * dh * 4) as usize);
        let px = |x: u32, y: u32| -> [u8; 4] {
            let o = ((y * dw + x) * 4) as usize;
            [out[o], out[o + 1], out[o + 2], out[o + 3]]
        };
        // Center 50% (x = 192..576) preserves top orange & bottom blue uncropped.
        let top_mid = px(dw / 2, 10);
        let bot_mid = px(dw / 2, dh - 11);
        assert!(
            top_mid[0] > 220 && top_mid[1] > 160 && top_mid[2] < 80,
            "top={top_mid:?}"
        );
        assert!(bot_mid[2] > 220 && bot_mid[0] < 80, "bot={bot_mid:?}");
        // Left wing mirrors red edge and darkens it toward ~0.62x.
        let left_wing = px(180, dh / 2);
        let left_center = px(205, dh / 2);
        assert!(
            left_wing[0] > left_wing[1] && left_wing[0] < left_center[0],
            "wing={left_wing:?} center={left_center:?}"
        );
        // Right wing mirrors green edge and darkens it toward ~0.62x.
        let right_wing = px(dw - 181, dh / 2);
        let right_center = px(dw - 206, dh / 2);
        assert!(
            right_wing[1] > right_wing[0] && right_wing[1] < right_center[1],
            "wing={right_wing:?} center={right_center:?}"
        );
        // Card (1720x448 -> full height preserved inside center ~796px band).
        let card = pillarbox_blur_fit_rgba(sw, sh, &src, (0, 0, sw, sh), 1720, 448, 1.0);
        let card_top = (20usize * 1720 + 860) * 4;
        let card_bot = (428usize * 1720 + 860) * 4;
        assert!(card[card_top] > 220 && card[card_top + 2] < 80);
        assert!(card[card_bot + 2] > 220 && card[card_bot] < 80);
    }

    #[test]
    fn rally_logo_tight_crop_and_9_mip_bgra8_chain() {
        let (sw, sh) = (128u32, 64u32);
        let mut src = vec![0u8; (sw * sh * 4) as usize];
        // Opaque red/blue logo inside transparent outer margin (x=24..104, y=16..48).
        for y in 16..48 {
            for x in 24..104 {
                let o = ((y * sw + x) * 4) as usize;
                src[o] = 200; // R
                src[o + 1] = 40; // G
                src[o + 2] = 20; // B
                src[o + 3] = 255; // A
            }
        }
        assert_eq!(detect_alpha_content_rect(sw, sh, &src), (24, 16, 80, 32));
        let mips = build_rally_logo_bgra_mips(sw, sh, &src, RALLY_LOGO_WIDTH, RALLY_LOGO_HEIGHT);
        assert_eq!(mips.len(), 9, "500x223 logo must emit 9 mips down to 1x1");
        assert_eq!((mips[0].size_x, mips[0].size_y), (500, 223));
        assert_eq!((mips[8].size_x, mips[8].size_y), (1, 1));
        // Transparent outer corner.
        assert_eq!(mips[0].data[3], 0);
        // Center pixel is BGRA (B=20, G=40, R=200, A=255).
        let center_off = (111usize * 500 + 250) * 4;
        assert_eq!(mips[0].data[center_off], 20);
        assert_eq!(mips[0].data[center_off + 1], 40);
        assert_eq!(mips[0].data[center_off + 2], 200);
        assert_eq!(mips[0].data[center_off + 3], 255);

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let Ok(installs) = stage_core::config::InstallsConfig::load(&root) else {
            return;
        };
        if installs.validate().is_err() {
            return;
        }
        let wrcg_fs = WrcgFs::new(installs.wrcg, root.join("work").join("wrcg_fs"));
        let Some(vpath) = resolve_rally_logo_ptx_path(&wrcg_fs, "DE", Some("Rallye Deutschland"))
        else {
            return;
        };
        let pkgs = wrcg_fs.open_pkg_collection().ok();
        let raw = wrcg_fs
            .read_bytes_with_pkg(&vpath, pkgs.as_ref())
            .expect("read DE_FRONT.PTX");
        let ptx = read_ptx(&raw).expect("parse DE_FRONT.PTX");
        let m0 = ptx.mips.first().expect("mip0");
        let rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data)
            .expect("decode DE_FRONT.PTX");
        let de_mips = build_rally_logo_bgra_mips(m0.width, m0.height, &rgba, 500, 223);
        assert_eq!(de_mips.len(), 9);
        assert!(de_mips[0].data.as_chunks::<4>().0.iter().any(|p| p[3] == 0));
        assert!(
            de_mips[0]
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .any(|p| p[3] == 255)
        );
    }

    #[test]
    fn pws_exotic_flora_routes_via_name_or_uri_and_records_asset_map() {
        let mk_inst = |type_index: u8, x_m: f32, is_section_d_tree: bool| PwsVegetationInstance {
            type_index,
            is_section_d_tree,
            x_m,
            y_m: 120.0,
            z_m: 10.0,
            yaw_deg: 0.0,
            scale: 1.0,
        };
        let mk_type = |index: u8, name: &str| PlmVegetationType {
            index,
            name: name.into(),
            min_scale: 1.0,
            max_scale: 1.0,
        };
        let terrain = ExtractedTerrain {
            level: "EXOTIC_TEST".into(),
            pws_path: "EXOTIC.PWS".into(),
            mesh_window_m: [0.0, 0.0, 512.0],
            decoded_tile_count: 16,
            vegetation_trees: vec![
                mk_inst(1, 50.0, true),
                mk_inst(2, 60.0, true),
                mk_inst(3, 70.0, true),
                mk_inst(4, 80.0, true),
                mk_inst(5, 90.0, true),
                mk_inst(6, 100.0, true),
            ],
            vegetation_ground: vec![mk_inst(7, 110.0, false)],
            ..empty_test_extracted_terrain("EXOTIC_TEST", Vec::new())
        };
        let veg_types = vec![
            mk_type(1, "MESQUITE_01"),
            mk_type(2, "ACACIA"),
            mk_type(3, "BAOBAB"),
            mk_type(4, "BigTree_04"),
            mk_type(5, "OAK_01"),
            mk_type(6, "SPRUCE_01"),
            mk_type(7, "CACTUS_MX_01_01"),
        ];
        let asset_uris = BTreeMap::from([
            (1u8, r"WIN32\VEG\MESQUITE_01.PSI".into()),
            (2u8, r"WIN32\VEG\ACACIA.PSI".into()),
            (3u8, r"WIN32\VEG\BAOBAB.PSI".into()),
            (4u8, r"WIN32\VEG\EUPHORBE_CANDELABRE.PSI".into()),
            (5u8, r"WIN32\VEG\OAK_01.PSI".into()),
            (6u8, r"WIN32\VEG\SPRUCE_01.PSI".into()),
            (7u8, r"WIN32\VEG\CACTUS_MX_01_01.P3D".into()),
        ]);

        let z_filter = VegetationZFilter::from_stage(Some(&terrain), None, &[]);
        let mut grouped = BTreeMap::new();
        let mut foliage = Vec::new();
        let uri_map = extract_vegetation_from_pws(
            &terrain,
            &veg_types,
            [0.0, 0.0, 0.0],
            &z_filter,
            &PwsGrassPlacement {
                region: FoliageRegion::Savanna,
                surface_sampler: None,
                road_clearance: None,
                vegetation_asset_uris: Some(&asset_uris),
                prop_obstacles: &[],
                inclined_wall_obbs: &[],
                terrain_layers: &[],
                is_gravel: false,
            },
            &mut grouped,
            &mut foliage,
        );

        assert_eq!(uri_map.len(), 5);
        for (key, expected_uri) in [
            ("native_flora:MESQUITE_01", r"WIN32\VEG\MESQUITE_01.PSI"),
            ("native_flora:ACACIA", r"WIN32\VEG\ACACIA.PSI"),
            ("native_flora:BAOBAB", r"WIN32\VEG\BAOBAB.PSI"),
            (
                "native_flora:EUPHORBE_CANDELABRE",
                r"WIN32\VEG\EUPHORBE_CANDELABRE.PSI",
            ),
            (
                "native_flora:CACTUS_MX_01_01",
                r"WIN32\VEG\CACTUS_MX_01_01.P3D",
            ),
        ] {
            assert_eq!(uri_map.get(key).map(String::as_str), Some(expected_uri));
        }
        assert!(grouped.contains_key(&("native_flora:MESQUITE_01".into(), 0)));
        assert!(grouped.contains_key(&("native_flora:EUPHORBE_CANDELABRE".into(), 0)));
        assert!(grouped.contains_key(&("native_flora:CACTUS_MX_01_01".into(), 0)));
        assert!(grouped.contains_key(&("oak".into(), 5)));
        assert!(grouped.contains_key(&("pine".into(), 6)));
    }

    fn build_synthetic_ptx(fourcc: [u8; 4], mips: &[(u32, u32, &[u8])]) -> Vec<u8> {
        let mut head = vec![0u8; 60];
        head[0..12].copy_from_slice(b"PATX-SP2ENDI");
        head[40..44].copy_from_slice(&fourcc);
        head[44..48].copy_from_slice(&mips[0].0.to_le_bytes());
        head[48..52].copy_from_slice(&mips[0].1.to_le_bytes());
        head[52..56].copy_from_slice(&1u32.to_le_bytes());
        head[56..60].copy_from_slice(&(mips.len() as u32).to_le_bytes());

        let mut body = Vec::new();
        body.extend_from_slice(b"PA__");
        body.extend_from_slice(b"Head");
        body.extend_from_slice(&(head.len() as u32).to_le_bytes());
        body.extend_from_slice(&head);

        for &(_, _, data) in mips {
            let mut surf = Vec::new();
            surf.extend_from_slice(b"Surf");
            surf.extend_from_slice(b"Pixl");
            surf.extend_from_slice(&(data.len() as u32).to_le_bytes());
            surf.extend_from_slice(data);

            let mut levl = Vec::new();
            levl.extend_from_slice(b"Levl");
            levl.extend_from_slice(b"LIST");
            levl.extend_from_slice(&(surf.len() as u32).to_le_bytes());
            levl.extend_from_slice(&surf);

            body.extend_from_slice(b"LIST");
            body.extend_from_slice(&(levl.len() as u32).to_le_bytes());
            body.extend_from_slice(&levl);
        }

        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn merged_alpha_diffuse_cooks_pf_dxt5_with_cutout_and_bc7_normal_cooks_pf_bc5() {
        let tmp = std::env::temp_dir().join(format!(
            "stage_studio_alpha_merge_test_{}",
            std::process::id()
        ));
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // 8x8 DXT1 green leaf diffuse (two mips: 8x8 and 4x4) + BC4 alpha mask with top half
        // opaque (255) and bottom half transparent (0).
        let diff_rgba_8 = [40u8, 120, 30, 255].repeat(64);
        let diff_rgba_4 = [40u8, 120, 30, 255].repeat(16);
        let diff_bc1_8 = encode_rgba_to_bc1(&diff_rgba_8, 8, 8).unwrap();
        let diff_bc1_4 = encode_rgba_to_bc1(&diff_rgba_4, 4, 4).unwrap();
        let diff_ptx = build_synthetic_ptx(*b"DXT1", &[(8, 8, &diff_bc1_8), (4, 4, &diff_bc1_4)]);

        let mut alpha_bc4_8 = Vec::with_capacity(32);
        // Top row of 4x4 blocks opaque (255), bottom row transparent (0).
        alpha_bc4_8.extend_from_slice(&encode_bc4_block(&[255; 16]));
        alpha_bc4_8.extend_from_slice(&encode_bc4_block(&[255; 16]));
        alpha_bc4_8.extend_from_slice(&encode_bc4_block(&[0; 16]));
        alpha_bc4_8.extend_from_slice(&encode_bc4_block(&[0; 16]));
        let alpha_bc4_4 = encode_bc4_block(&[
            255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        let alpha_ptx =
            build_synthetic_ptx(*b"BC4 ", &[(8, 8, &alpha_bc4_8), (4, 4, &alpha_bc4_4)]);

        let diff_vp = "WIN32/VEG/MESQUITE_01_LEAVES_DIFF.PTX";
        let alpha_vp = "WIN32/VEG/MESQUITE_01_LEAVES_ALPHA.PTX";
        let info = cook_merged_alpha_diffuse_ptx_bytes(&MergedAlphaPtxInput {
            diff_vpath: diff_vp,
            diff_raw: &diff_ptx,
            alpha_vpath: alpha_vp,
            alpha_raw: &alpha_ptx,
            tex_out_dir: &tmp,
            tex_ue_base: "/Game/Test/Textures",
            is_snow: false,
            road_albedo: 1.0,
            terrain_mean_linear_rgb: None,
            native_pebble_warm_rgb: None,
            diff_stem_override: None,
        })
        .unwrap();

        let parsed =
            Texture2DAsset::read_from_files(&tmp.join(format!("{}.uasset", info.object_name)))
                .unwrap();
        assert_eq!(parsed.pixel_format, PixelFormat::Dxt5);
        assert!(parsed.srgb);
        assert_eq!(parsed.mips.len(), 4, "8x8 mip chain must extend to 1x1");
        let mip0_rgba = decode_surface_rgba8(PtxFormat::Bc3, 8, 8, &parsed.mips[0].data).unwrap();
        let transparent = mip0_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] < 85)
            .count();
        let opaque = mip0_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] >= 85)
            .count();
        assert_eq!(transparent, 32);
        assert_eq!(opaque, 32);

        // Lookup isolation: plain diffuse and raw alpha stems must not resolve to the merged key.
        let mut lookup = CookedTextureLookup::default();
        lookup.insert(
            info.source_vpath.as_deref(),
            &info.package_path,
            &info.object_name,
        );
        assert_eq!(
            lookup.resolve(&merged_alpha_diffuse_key(diff_vp, alpha_vp)),
            Some((info.package_path.as_str(), info.object_name.as_str()))
        );
        assert_eq!(lookup.resolve(diff_vp), None);
        assert_eq!(lookup.resolve(alpha_vp), None);

        // BC7-style/non-BC5 normal map must re-encode to PF_BC5 with TC_NORMALMAP & srgb=false.
        let nrm_rgba = [128u8, 128, 255, 255].repeat(16);
        let nrm_ptx = build_synthetic_ptx(*b"RGBA", &[(4, 4, &nrm_rgba)]);
        let nrm_info = cook_ptx_bytes(
            TextureRole::Normal,
            "WIN32/VEG/MESQUITE_01_LEAVES_BBNRM.PTX",
            &nrm_ptx,
            &PtxCookOptions {
                tex_out_dir: &tmp,
                tex_ue_base: "/Game/Test/Textures",
                is_snow: false,
                road_albedo: 1.0,
                terrain_mean_linear_rgb: None,
                native_pebble_warm_rgb: None,
            },
            None,
        )
        .unwrap();
        let nrm_tex =
            Texture2DAsset::read_from_files(&tmp.join(format!("{}.uasset", nrm_info.object_name)))
                .unwrap();
        assert_eq!(nrm_tex.pixel_format, PixelFormat::Bc5);
        assert_eq!(
            nrm_tex.compression_settings,
            ue_asset::texture2d::TC_NORMALMAP
        );
        assert!(!nrm_tex.srgb);
        assert!(nrm_info.is_normal);

        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn vegetation_route_clearance_uses_segment_distance_and_caps_shrub_tree_scale() {
        // Two vertices 20 m apart along y = 0: midpoint (10, 6.5) is 11.8 m from either vertex
        // (would leak under point-to-vertex!), yet only 6.5 m from the segment.
        let sparse_route = vec![
            RoutePoint {
                s_m: 0.0,
                pos: DVec3::new(0.0, 0.0, 10.0),
            },
            RoutePoint {
                s_m: 20.0,
                pos: DVec3::new(20.0, 0.0, 10.0),
            },
        ];
        let z_filter = VegetationZFilter::from_stage(None, None, &sparse_route);
        assert!(!z_filter.clears_route(10.0, 2.9, "oak"));
        assert!(z_filter.clears_route(10.0, 3.1, "oak"));
        assert!(!z_filter.clears_route(10.0, 2.1, "boxthorn"));
        assert!(z_filter.clears_route(10.0, 2.3, "boxthorn"));

        assert_eq!(
            resolve_pws_veg_scale(3.0, 0.0, 0.0, 0.0, "shrub", None, None),
            Some(MAX_PWS_SHRUB_SCALE)
        );
        assert_eq!(
            resolve_pws_veg_scale(3.0, 0.0, 0.0, 0.0, "oak", None, None),
            Some(MAX_PWS_TREE_SCALE)
        );
        assert_eq!(
            resolve_pws_veg_scale(0.1, 0.0, 0.0, 0.0, "oak", None, None),
            Some(0.35)
        );
        // CentralEurope SM_Blackmaple* scales normalize to 0.52x while other regions stay 1.0x.
        let ce_idx = (0..16)
            .find(|&i| {
                regional_tree_mesh(FoliageRegion::CentralEurope, "oak", i as usize)
                    .1
                    .contains("SM_Blackmaple")
            })
            .expect("CentralEurope oak roster includes SM_Blackmaple");
        assert!(
            (cap_veg_scale_for_region(1.0, "oak", FoliageRegion::CentralEurope, ce_idx) - 0.52)
                .abs()
                < 1e-6
        );
        assert!(
            (cap_veg_scale_for_region(1.0, "oak", FoliageRegion::NordicSnow, ce_idx) - 1.0).abs()
                < 1e-6
        );
        // Wall/curb exclusion rejects PWS shrubs at dist=0 and gc_stone within 1.20 m.
        let mut wall_field = RoadClearanceField {
            origin_m: [-4.0, -4.0],
            cell_m: 1.0,
            width: 8,
            height: 8,
            dist_m: vec![2.0; 64],
            curb_dist_m: Vec::new(),
            road_z_m: vec![0.0; 64],
            has_road: false,
        };
        let wall_tri = [([0.0, -2.0, -1.0], [0.0, 2.0, -1.0], [2.0, 0.0, 1.0])];
        wall_field.apply_wall_and_curb_exclusions(&wall_tri, &[]);
        assert_eq!(
            resolve_pws_veg_scale(1.0, 0.2, 0.0, 0.0, "shrub", None, Some(&wall_field)),
            None
        );
        assert!(
            resolve_pws_veg_scale(1.0, 3.0, 0.0, 0.0, "shrub", None, Some(&wall_field)).is_some()
        );
        let curb_field = RoadClearanceField {
            origin_m: [-4.0, -4.0],
            cell_m: 1.0,
            width: 8,
            height: 8,
            dist_m: vec![1.0; 64],
            curb_dist_m: Vec::new(),
            road_z_m: vec![0.0; 64],
            has_road: true,
        };
        assert_eq!(
            resolve_pws_veg_scale(1.0, 0.0, 0.0, 0.0, "gc_stone_01", None, Some(&curb_field)),
            None
        );
        let far_field = RoadClearanceField {
            dist_m: vec![1.5; 64],
            ..curb_field
        };
        assert!(
            resolve_pws_veg_scale(1.0, 0.0, 0.0, 0.0, "gc_stone_01", None, Some(&far_field))
                .is_some()
        );
    }

    #[test]
    fn real_mesquite_alpha_and_bbnrm_merge_cleanly() {
        let wrcg_root = Path::new(
            r"D:\SteamLibrary\steamapps\common\WRC Generations - The FIA WRC Official Game",
        );
        if !wrcg_root.join("WIN32").join("PKG").is_dir() {
            return;
        }
        let fs = WrcgFs::new(wrcg_root.to_path_buf(), PathBuf::from("."));
        let pkgs = fs.open_pkg_collection().ok();
        let pma_path = "WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/MESQUITE/PMA/MESQUITE_01_LEAVES.PMA";
        let pma_raw = fs.read_bytes_with_pkg(pma_path, pkgs.as_ref()).unwrap();
        let pma = wrcg_formats::p3d::read_pma(&pma_raw).unwrap();
        let mat = ExtractedPbrMaterial::from_pma(pma_path.to_string(), &pma);
        let diff_vp = mat.diffuse_map.as_deref().unwrap();
        let alpha_vp = mat.alpha_map.as_deref().unwrap();
        let nrm_vp = mat.normal_map.as_deref().unwrap();

        let diff_raw = fs.read_bytes_with_pkg(diff_vp, pkgs.as_ref()).unwrap();
        let alpha_raw = fs.read_bytes_with_pkg(alpha_vp, pkgs.as_ref()).unwrap();
        let nrm_raw = fs.read_bytes_with_pkg(nrm_vp, pkgs.as_ref()).unwrap();

        let tmp =
            std::env::temp_dir().join(format!("stage_studio_real_mesquite_{}", std::process::id()));
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let info = cook_merged_alpha_diffuse_ptx_bytes(&MergedAlphaPtxInput {
            diff_vpath: diff_vp,
            diff_raw: &diff_raw,
            alpha_vpath: alpha_vp,
            alpha_raw: &alpha_raw,
            tex_out_dir: &tmp,
            tex_ue_base: "/Game/Test/Textures",
            is_snow: false,
            road_albedo: 1.0,
            terrain_mean_linear_rgb: None,
            native_pebble_warm_rgb: None,
            diff_stem_override: None,
        })
        .unwrap();
        let parsed =
            Texture2DAsset::read_from_files(&tmp.join(format!("{}.uasset", info.object_name)))
                .unwrap();
        assert_eq!(parsed.pixel_format, PixelFormat::Dxt5);
        assert!(parsed.srgb);
        assert_eq!(
            parsed.mips.len(),
            12,
            "2048x2048 BC3 chain must extend down to 1x1"
        );
        // Verify mip 0 cuts cleanly at WRCG's 0.50 feather silhouette (raw ge124 = 0.093, stripping
        // the bloated mid[85..128) = 0.123 halo) and mip 5 retains leaflet coverage without vanishing.
        for (mip_idx, range) in [(0usize, 0.07..=0.13), (5usize, 0.05..=0.22)] {
            let mip = &parsed.mips[mip_idx];
            let rgba = decode_surface_rgba8(
                PtxFormat::Bc3,
                mip.size_x as u32,
                mip.size_y as u32,
                &mip.data,
            )
            .unwrap();
            let frac_ge85 = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|p| p[3] >= 85)
                .count() as f64
                / f64::from(mip.size_x * mip.size_y);
            assert!(
                range.contains(&frac_ge85),
                "unexpected mesquite mip {mip_idx} leaf coverage >=85: {frac_ge85:.3} (expected {range:?})"
            );
        }

        let nrm_info = cook_ptx_bytes(
            TextureRole::Normal,
            nrm_vp,
            &nrm_raw,
            &PtxCookOptions {
                tex_out_dir: &tmp,
                tex_ue_base: "/Game/Test/Textures",
                is_snow: false,
                road_albedo: 1.0,
                terrain_mean_linear_rgb: None,
                native_pebble_warm_rgb: None,
            },
            None,
        )
        .unwrap();
        let nrm_parsed =
            Texture2DAsset::read_from_files(&tmp.join(format!("{}.uasset", nrm_info.object_name)))
                .unwrap();
        assert_eq!(nrm_parsed.pixel_format, PixelFormat::Bc5);
        assert_eq!(
            nrm_parsed.compression_settings,
            ue_asset::texture2d::TC_NORMALMAP
        );
        assert!(!nrm_parsed.srgb);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn pws_veg_classification_routes_desert_scrub_snow_shrubs_and_unknowns_cleanly() {
        // Mexico unknown desert plants & sage/dry-plant types must NEVER become giant `SM_Boxthorn` "shrub"!
        assert_eq!(
            classify_pws_veg_species("DRY_PLANT_02", None, false, FoliageRegion::AridDesert),
            ARID_TUFT_SPECIES
        );
        assert_eq!(
            classify_pws_veg_species("SAGE_SMALL", None, false, FoliageRegion::AridDesert),
            ARID_TUFT_SPECIES
        );
        assert_eq!(
            classify_pws_veg_species(
                "MYSTERY_DESERT_WEED_01",
                None,
                false,
                FoliageRegion::AridDesert,
            ),
            ARID_TUFT_SPECIES
        );
        assert_eq!(
            classify_pws_veg_species(
                "MYSTERY_DESERT_01",
                Some("DATA:/VEG/MX_UNKNOWN_BUSH_01.PSI"),
                false,
                FoliageRegion::AridDesert,
            ),
            LOW_SCRUB_SPECIES
        );
        assert_eq!(
            classify_pws_veg_species(
                "MX_DESERT_ITEM",
                Some("DATA:/VEG/MX_FLOWERS_03.PSI"),
                false,
                FoliageRegion::AridDesert,
            ),
            ARID_TUFT_SPECIES
        );
        assert_eq!(
            classify_pws_veg_species(
                "UNKNOWN_GROUND_99",
                None,
                false,
                FoliageRegion::CentralEurope
            ),
            LOW_SCRUB_SPECIES
        );
        assert_eq!(
            classify_pws_veg_species("HEDGE_TALL_01", None, false, FoliageRegion::AridDesert),
            "shrub"
        );
        // Native snow-laden bush promoted to exotic flora (per #676), while generic snow bushes
        // still route to `WINTER_SCRUB_SPECIES` (zero green Boxthorn!).
        assert_eq!(
            classify_pws_veg_species("BUSHDEAD_SNOWLONG", None, false, FoliageRegion::NordicSnow),
            "native_flora:BUSHDEAD_SNOWLONG"
        );
        assert_eq!(
            classify_pws_veg_species("BUSH_02", None, false, FoliageRegion::NordicSnow),
            WINTER_SCRUB_SPECIES
        );
        // Shrub minimum scale lowered to `MIN_PWS_SHRUB_SCALE` (`0.20`).
        assert!((cap_veg_scale(0.05, "shrub") - MIN_PWS_SHRUB_SCALE).abs() < 1e-9);
        assert!((cap_veg_scale(0.05, LOW_SCRUB_SPECIES) - MIN_PWS_SHRUB_SCALE).abs() < 1e-9);
        assert!((cap_veg_scale(0.05, "oak") - 0.35).abs() < 1e-9);
    }

    #[test]
    fn dominant_offroad_splat_layer_picks_grass_tile_vs_cliff_tile_and_skips_cliff_fallback() {
        let make_splat_tile = |x0: f32, y0: f32, l0: u8, l1: u8, w0: u8| {
            wrcg_formats::terrain_extract::PwsSplatTile {
                node: wrcg_formats::terrain_extract::PwsNode {
                    index: 0,
                    level: 5,
                    x0_m: x0,
                    y0_m: y0,
                    size_m: TILE_SIZE_M,
                    offset: 0,
                    compressed_size: 1,
                },
                splat: vec![[l0, l1, w0]; PWS_SPLAT_DIM * PWS_SPLAT_DIM],
            }
        };
        let terrain = ExtractedTerrain {
            level: "JP".into(),
            pws_path: "JP.PWS".into(),
            origin_xy_m: [0.0, 0.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 0,
            height_2m_height: 0,
            heights_2m: Vec::new(),
            positions: Vec::new(),
            triangles: Vec::new(),
            tri_layers: Vec::new(),
            mesh_window_m: [0.0, 0.0, 256.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 2,
            macro_color_tiles: Vec::new(),
            splat_tiles: vec![
                // Tile (0,0): road layer 2 (60%) + grass layer 0 (40%) -> off-road dominant is grass 0.
                make_splat_tile(0.0, 0.0, 2, 0, 153),
                // Tile (1,0): cliff layer 1 (90%) + grass layer 0 (10%) -> dominant is cliff 1.
                make_splat_tile(TILE_SIZE_M, 0.0, 1, 0, 230),
            ],
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
        };
        let layers = vec![
            PlmTerrainLayer {
                index: 1,
                name: "RED_SCARPS".into(),
                physics_material: Some("ROCK".into()),
                diffuse_map: None,
                normal_map: Some("DATA:/TERRAIN/RED_SCARPS_NRM.PTX".into()),
                tint_rgba: [1.0; 4],
                roughness: 0.9,
                specular: 0.2,
            },
            PlmTerrainLayer {
                index: 0,
                name: "JP_GRASS".into(),
                physics_material: Some("GRASS".into()),
                diffuse_map: None,
                normal_map: Some("DATA:/TERRAIN/JP_GRASS_NRM.PTX".into()),
                tint_rgba: [1.0; 4],
                roughness: 0.92,
                specular: 0.2,
            },
            PlmTerrainLayer {
                index: 2,
                name: "ASPHALT_ROAD".into(),
                physics_material: Some("TARMAC".into()),
                diffuse_map: None,
                normal_map: None,
                tint_rgba: [1.0; 4],
                roughness: 0.85,
                specular: 0.2,
            },
        ];
        let dom = compute_tile_dominant_offroad_layers(&terrain, &layers, &[(0, 0), (1, 0)]);
        assert_eq!(dom.get(&(0, 0)), Some(&Some(0)));
        assert_eq!(dom.get(&(1, 0)), Some(&Some(1)));
        // Soft fallback must pick `JP_GRASS_NRM.PTX` and NEVER `RED_SCARPS_NRM.PTX`.
        assert_eq!(
            select_soft_fallback_detail_normal_uri(&layers),
            Some("DATA:/TERRAIN/JP_GRASS_NRM.PTX")
        );
    }

    fn empty_test_stage_ir() -> StageSourceIr {
        StageSourceIr {
            level: String::new(),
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
            prop_catalog: BTreeMap::new(),
            prop_instances: Vec::new(),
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

    fn make_spline_test_asset(
        vpath: &str,
        node_id: u32,
        mat: ExtractedPbrMaterial,
    ) -> ExtractedPrmAsset {
        ExtractedPrmAsset {
            virtual_path: vpath.into(),
            kind: PrmSourceKind::SplineSkinned,
            node_id: Some(node_id),
            materials: vec![mat],
            prm: PrmFile {
                sections: Vec::new(),
                materials: Vec::new(),
                phys_meshes: Vec::new(),
            },
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
        }
    }

    #[test]
    fn spline_prm_solid_pma_uv_offset_masked_z_bias_and_river_water_routing() {
        let solid_ext = ExtractedPbrMaterial {
            source_path: "DATA:/ROADS/LINES/SOLID.PMA".into(),
            shader: "DATA:/ENGINE/EFFECTS/GENERIC.PFX".into(),
            class: WrcgMaterialClass::PropOpaque,
            diffuse_map: Some("DATA:/ROADS/LINES/SOLID_DIFF.PTX".into()),
            normal_map: None,
            ior_map: None,
            emissive_map: None,
            alpha_map: None,
            tint_rgba: [1.0; 4],
            uv_tiling: [0.25, 1.0, 0.75, 0.0],
            alpha_tested: true,
            two_sided: false,
            has_blend: true,
            blend_bytes: vec![4, 1, 5, 0, 0],
            normal_space: wrcg_formats::stage_extract::PmaNormalSpace::Tangent,
        };
        let solid_asset = make_spline_test_asset(
            "DATA:/TRACKS/JP_SS1_ROAD_LINES_01.PRM",
            1,
            solid_ext.clone(),
        );
        assert_eq!(
            compute_prm_slot_uv_tiling(false, Some(&solid_ext)),
            ([0.25, 1.0], [0.75, 0.0])
        );
        assert_eq!(
            classify_spline_prm_archetype(&solid_asset, &solid_ext, false),
            DonorArchetype::MaskedTwoSided
        );
        assert!(is_spline_road_line_ribbon(&solid_asset, Some(&solid_ext)));

        // Sweden overhead powerline (`SPLINESPAWNERLINES`) must NOT get road-line Z-bias or Masked.
        let cable_ext = ExtractedPbrMaterial {
            source_path: "DATA:/PROPS/HIGHTVOLTAGE_CABLES.PMA".into(),
            shader: "DATA:/ENGINE/EFFECTS/CABLE.PFX".into(),
            class: WrcgMaterialClass::PropOpaque,
            alpha_tested: false,
            has_blend: false,
            blend_bytes: Vec::new(),
            ..solid_ext.clone()
        };
        let cable_asset = make_spline_test_asset(
            "DATA:/TRACKS/SPLINESPAWNERLINES_0.PRM",
            2,
            cable_ext.clone(),
        );
        assert!(!is_spline_road_line_ribbon(&cable_asset, Some(&cable_ext)));
        assert_eq!(
            classify_spline_prm_archetype(&cable_asset, &cable_ext, false),
            DonorArchetype::Opaque
        );

        // Japan `RIVERMATERIAL_02.PMA` (`WATERFLOWMAP.PFX`) resolves to stock `M_Water`.
        let river_ext = ExtractedPbrMaterial {
            source_path: "DATA:/WATER/RIVERMATERIAL_02.PMA".into(),
            shader: "DATA:/ENGINE/EFFECTS/SURFACES/PBR/WATERFLOWMAP.PFX".into(),
            class: WrcgMaterialClass::Water,
            alpha_tested: false,
            has_blend: true,
            ..solid_ext
        };
        let river_asset =
            make_spline_test_asset("DATA:/TRACKS/RIVER_SPAWNER_01.PRM", 3, river_ext.clone());
        assert_eq!(
            classify_spline_prm_archetype(&river_asset, &river_ext, false),
            DonorArchetype::Water
        );
        assert_river_prm_resolves_to_stock_m_water(&river_asset);
    }

    fn assert_river_prm_resolves_to_stock_m_water(river_asset: &ExtractedPrmAsset) {
        let dir =
            std::env::temp_dir().join(format!("stage_studio_prm_slot_{}", std::process::id()));
        let _ = stage_core::fs_ops::remove_dir_retry(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (donors, tex_lookup, ir) = (
            DonorClonerPool::open(&dir),
            CookedTextureLookup::default(),
            empty_test_stage_ir(),
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let input = PrmIrCookInput {
            pool: &pool,
            ir: &ir,
            stage_name: "Test",
            shift_m: [0.0; 3],
            env_dir: &dir,
            env_ue_base: "/Game/Test",
            donors: &donors,
            tex_lookup: &tex_lookup,
            matte_orm: None,
            default_foliage_normal_roughness: None,
            flat_normal: None,
            shared_road_simple: None,
            road_simple_v_scale: 1.0,
            terrain_sampler: None,
            raw_terrain: None,
            road_simple_slots: &[],
            gravel_section1_tris: &[],
            fallback_mat_pkg: "/Game/Fallback",
            fallback_mat_obj: "MI_Fallback",
        };
        let mut road_cache = RoadSimpleMaterialCache {
            donors: &donors,
            out_dir: &dir,
            ue_base: "/Game/Test/Materials/Road",
            stage_name: "Test",
            matte_orm: None,
            flat_normal: None,
            shared_road_simple: None,
            road_simple_v_scale: 1.0,
            cache: HashMap::new(),
            cloned_count: 0,
        };
        let mut pbr_cache =
            PbrMaterialCache::new(&donors, dir.clone(), "/Game/Test/Materials/Road".into());
        let fallback_ref = StaticMeshMaterialRef {
            package_path: "/Game/Fallback".into(),
            asset_name: "MI_Fallback".into(),
            slot_name: "RoadMat".into(),
            class_name: MaterialImportClass::MaterialInstanceConstant,
        };
        let resolved_river = resolve_prm_slot(
            river_asset,
            0,
            None,
            &mut road_cache,
            &mut pbr_cache,
            &input,
            &fallback_ref,
        )
        .unwrap();
        assert_eq!(resolved_river.mat_ref.package_path, STOCK_M_WATER_PKG);
        assert_eq!(resolved_river.mat_ref.asset_name, STOCK_M_WATER_OBJ);
        assert_eq!(
            resolved_river.mat_ref.class_name,
            MaterialImportClass::Material
        );
        assert_eq!(resolved_river.z_bias_m, 0.0);
        let _ = stage_core::fs_ops::remove_dir_retry(&dir);
    }

    #[test]
    fn collect_wall_footprint_tris_keeps_walls_and_tunnels_only() {
        let make_vertical = |vpath: &str| {
            let mut asset = make_spline_test_asset(
                vpath,
                1,
                ExtractedPbrMaterial {
                    source_path: "DATA:/TEST.PMA".into(),
                    shader: "DATA:/ENGINE/EFFECTS/GENERIC.PFX".into(),
                    class: WrcgMaterialClass::PropOpaque,
                    diffuse_map: None,
                    normal_map: None,
                    ior_map: None,
                    emissive_map: None,
                    alpha_map: None,
                    tint_rgba: [1.0; 4],
                    uv_tiling: [1.0, 1.0, 0.0, 0.0],
                    alpha_tested: false,
                    two_sided: false,
                    has_blend: false,
                    blend_bytes: Vec::new(),
                    normal_space: wrcg_formats::stage_extract::PmaNormalSpace::Tangent,
                },
            );
            asset.prm.sections.push(wrcg_formats::prm::PrmSection {
                transform: Mat4::IDENTITY,
                lods: vec![wrcg_formats::prm::PrmLod {
                    lod_index: 0,
                    submeshes: vec![PrmSubmesh {
                        geom_index: 0,
                        material_index: 0,
                        positions: vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 0.0, 2.0]],
                        normals: vec![[0.0, 1.0, 0.0]; 3],
                        uv_raw: vec![[0; 4]; 3],
                        tangents_raw: Vec::new(),
                        colors_raw: Vec::new(),
                        wet_raw: Vec::new(),
                        indices: vec![0, 1, 2],
                    }],
                }],
            });
            asset
        };
        let assets = vec![
            make_vertical("DATA:/TRACKS/RETAINING_WALL_01.PRM"),
            make_vertical("DATA:/TRACKS/STONEWALL_02.PRM"),
            make_vertical("DATA:/TRACKS/TUNNEL_03.PRM"),
            make_vertical("DATA:/TRACKS/KERB_04.PRM"),
            make_vertical("DATA:/TRACKS/BARRIER_05.PRM"),
            make_vertical("DATA:/TRACKS/BORDER_06.PRM"),
            make_vertical("DATA:/TRACKS/ROAD_EDGE_07.PRM"),
        ];
        let tris = collect_wall_footprint_tris(&assets);
        assert_eq!(tris.len(), 3);
    }

    #[test]
    fn spline_ribbons_skip_junction_conformer_and_get_expected_z_bias() {
        let mk = |kind: PrmSourceKind, path: &str| ExtractedPrmAsset {
            virtual_path: path.to_string(),
            kind,
            node_id: None,
            prm: PrmFile {
                sections: Vec::new(),
                materials: Vec::new(),
                phys_meshes: Vec::new(),
            },
            materials: Vec::new(),
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
        };
        let road = mk(PrmSourceKind::Road, "DATA:/ROADS/SS1_ROAD01.PRM");
        let lines = mk(
            PrmSourceKind::SplineSkinned,
            "DATA:/ROADS/SS1_ROAD08_LINES.PRM",
        );
        let kerb = mk(
            PrmSourceKind::SplineSkinned,
            "DATA:/ROADS/SS1_ROAD03_KERB.PRM",
        );
        let border = mk(
            PrmSourceKind::SplineSkinned,
            "DATA:/ROADS/BORDER_ROAD_SPAWNER_2248936750.PRM",
        );
        assert!(prm_uses_junction_conformer(&road));
        assert!(!prm_uses_junction_conformer(&lines));
        assert!(!prm_uses_junction_conformer(&kerb));
        assert!(!prm_uses_junction_conformer(&border));
        assert_eq!(spline_ribbon_z_bias_m(&lines, None), ROAD_LINE_Z_BIAS_M);
        assert_eq!(spline_ribbon_z_bias_m(&kerb, None), CURB_Z_BIAS_M);
        assert_eq!(spline_ribbon_z_bias_m(&border, None), CURB_Z_BIAS_M);
        assert_eq!(spline_ribbon_z_bias_m(&road, None), 0.0);
    }

    #[test]
    fn pws_grass_is_culled_inside_boulder_obstacle_obb_while_trees_stay() {
        let (mut terrain, veg_types, _) = pws_grass_test_inputs();
        terrain.vegetation_trees.push(PwsVegetationInstance {
            type_index: 23,
            is_section_d_tree: true,
            x_m: 260.0,
            y_m: 260.0,
            z_m: 10.0,
            yaw_deg: 0.0,
            scale: 1.0,
        });
        let boulder = PropObstacleObb {
            center_xy_m: [260.0, 260.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [2.0, 2.0],
            min_z_m: 9.8,
            max_z_m: 10.4,
            is_building: false,
        };
        let z_filter = VegetationZFilter::from_stage(Some(&terrain), None, &[]);
        let mut grouped = BTreeMap::new();
        let mut foliage = Vec::new();
        extract_vegetation_from_pws(
            &terrain,
            &veg_types,
            [0.0, 0.0, 0.0],
            &z_filter,
            &PwsGrassPlacement {
                region: FoliageRegion::EastAsia,
                surface_sampler: None,
                road_clearance: None,
                vegetation_asset_uris: None,
                prop_obstacles: &[boulder],
                inclined_wall_obbs: &[],
                terrain_layers: &[],
                is_gravel: false,
            },
            &mut grouped,
            &mut foliage,
        );
        // Grass at (260, 260) inside boulder is dropped; grass at (250, 250) and (270, 270) plus the tree stay.
        assert_eq!(foliage.len(), 3, "got {foliage:?}");
    }

    #[test]
    fn warm_subsurface_moderates_bush_dome_brightness_without_clipping() {
        let mut rgba = [100u8, 100, 100, 128];
        warm_subsurface_rgba8(&mut rgba);
        assert_eq!(rgba, [65, 70, 42, 255]);
        // Ultra-dark foliage shadow receives only a subtle warm floor (never +45% sky-white).
        let mut dark = [35u8, 38, 22, 255];
        warm_subsurface_rgba8(&mut dark);
        assert!(
            dark[0] >= 25 && dark[0] <= 40 && dark[1] >= 25 && dark[1] <= 40 && dark[2] <= 20,
            "got {dark:?}"
        );
        // Pure-black cutout bleed stays untouched.
        let mut black = [0u8, 0, 0, 0];
        warm_subsurface_rgba8(&mut black);
        assert_eq!(black, [0, 0, 0, 255]);
        // Bright crop/vegetable foliage stays attenuated instead of clipping chalk-white.
        let mut bright = [210u8, 220, 175, 255];
        warm_subsurface_rgba8(&mut bright);
        let luma = 0.2126 * f32::from(bright[0])
            + 0.7152 * f32::from(bright[1])
            + 0.0722 * f32::from(bright[2]);
        assert!(
            luma < 160.0,
            "bright leaf should stay natural and unbleached: {bright:?} (luma {luma:.1})"
        );
    }

    #[test]
    fn grass_types_stay_in_grass_pool_and_arid_tufts_cap_and_chunk_with_route_priority() {
        for (name, uri) in [
            ("GRASS_CUT", Some("DATA:/VEG/GRASSPACKBASE.PSI")),
            ("ROUGH_GRASS", Some("DATA:/VEG/GRASSFLUFFY_DRY01.PSI")),
            ("FINGERGRASS", Some("DATA:/VEG/GRASSFLUFFY.PSI")),
            ("WILD_GRASS", None),
            ("CUT_GRASS", None),
            ("GRASSPACK", None),
        ] {
            assert_eq!(
                classify_pws_veg_species(name, uri, false, FoliageRegion::Savanna),
                "grass",
                "{name} must stay inside 650k grass pool"
            );
            assert_eq!(
                classify_pws_veg_species(name, uri, false, FoliageRegion::AridDesert),
                "grass",
                "{name} must stay inside 650k grass pool"
            );
        }

        // 1.6M synthetic `arid_tuft` instances (20k roadside <= 35 m + 1.58M far > 120 m) must cap
        // <= 180k with 100% retention near route and chunk every HISM <= 100k.
        let route = vec![
            RoutePoint {
                s_m: 0.0,
                pos: DVec3::new(0.0, 0.0, 0.0),
            },
            RoutePoint {
                s_m: 1000.0,
                pos: DVec3::new(1000.0, 0.0, 0.0),
            },
        ];
        let z_filter = VegetationZFilter::from_stage(None, None, &route);
        let near_count = 20_000usize;
        let far_count = 1_580_000usize;
        let mut tufts = Vec::with_capacity(near_count + far_count);
        for i in 0..near_count {
            tufts.push(DeferredVegTuft {
                species: ARID_TUFT_SPECIES.into(),
                mesh_index: 23,
                x_m: (i as f32) * 0.05,
                y_m: 12.0,
                position_cm: [(i as f64) * 5.0, -1200.0, 0.0],
                yaw_deg: 0.0,
                scale: 1.0,
            });
        }
        for i in 0..far_count {
            tufts.push(DeferredVegTuft {
                species: ARID_TUFT_SPECIES.into(),
                mesh_index: 23,
                x_m: (i % 1000) as f32,
                y_m: 250.0,
                position_cm: [(i % 1000) as f64 * 100.0, -25_000.0, 0.0],
                yaw_deg: 0.0,
                scale: 1.0,
            });
        }
        let mut grouped = BTreeMap::new();
        let mut foliage_out = Vec::new();
        flush_capped_and_chunked_veg_tufts(tufts, &z_filter, None, &mut grouped, &mut foliage_out);
        let total_kept: usize = grouped.values().map(Vec::len).sum();
        assert_eq!(total_kept, MAX_VEG_TUFT_INSTANCES);
        assert_eq!(foliage_out.len(), MAX_VEG_TUFT_INSTANCES);
        let kept_near = foliage_out
            .iter()
            .filter(|f| f.position_cm[1].abs() < 2000.0)
            .count();
        assert_eq!(kept_near, near_count, "100% roadside retention within 35 m");
        assert!(
            grouped.len() >= 2,
            "180k tufts must split into >= 2 HISM components"
        );
        for ((sp, mesh_idx), mats) in &grouped {
            assert_eq!(sp, ARID_TUFT_SPECIES);
            assert!(
                mats.len() <= MAX_HISM_INSTANCES_PER_COMPONENT,
                "HISM chunk {mesh_idx} exceeded {MAX_HISM_INSTANCES_PER_COMPONENT}: {}",
                mats.len()
            );
            assert_eq!((*mesh_idx as usize) % 3, 23 % 3);
        }
    }

    #[test]
    fn spline_cable_without_textures_emits_solid_pma_mic_instead_of_road_fallback() {
        let Some(repo_root) = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3) else {
            panic!("expected repo root three levels above acr-builder");
        };
        let donors = DonorClonerPool::open(repo_root);
        let tmp =
            std::env::temp_dir().join(format!("acr_builder_cable_spline_{}", std::process::id()));
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let cable_ext = ExtractedPbrMaterial {
            source_path: "WIN32/GRAPH/RAILCLONE/PYLONS/PMA/HIGHTVOLTAGE_CABLES.PMA".into(),
            shader: "DATA:/EFFECTS/CABLE.PFX".into(),
            class: WrcgMaterialClass::PropOpaque,
            diffuse_map: None,
            normal_map: None,
            ior_map: None,
            emissive_map: None,
            alpha_map: None,
            tint_rgba: [0.0, 0.0, 0.0, 1.0],
            uv_tiling: [1.0, 1.0, 0.0, 0.0],
            alpha_tested: false,
            two_sided: false,
            has_blend: true,
            blend_bytes: vec![4, 1, 5, 0, 0],
            normal_space: wrcg_formats::stage_extract::PmaNormalSpace::Tangent,
        };
        let cable_asset = make_spline_test_asset(
            "COMMON/LEVELS/SE2_SWEDEN/SPLINEMESHSKINNERBUILDSTEP/SPLINESPAWNERLINES.1.PRM",
            1,
            cable_ext.clone(),
        );
        let tex_lookup = CookedTextureLookup::default();
        let ir = empty_test_stage_ir();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let input = PrmIrCookInput {
            pool: &pool,
            ir: &ir,
            tex_lookup: &tex_lookup,
            stage_name: "WrcgSeSS3",
            shift_m: [0.0; 3],
            env_dir: &tmp,
            env_ue_base: "/Game/Environments/WrcgSeSS3",
            donors: &donors,
            matte_orm: None,
            default_foliage_normal_roughness: None,
            flat_normal: None,
            shared_road_simple: None,
            road_simple_v_scale: 1.0,
            terrain_sampler: None,
            raw_terrain: None,
            road_simple_slots: &[],
            gravel_section1_tris: &[],
            fallback_mat_pkg: "/Game/Environments/WrcgSeSS3/Materials/MI_WrcgSeSS3Road",
            fallback_mat_obj: "MI_WrcgSeSS3Road",
        };
        let fallback_ref = StaticMeshMaterialRef {
            package_path: "/Game/Environments/WrcgSeSS3/Materials/MI_WrcgSeSS3Road".into(),
            asset_name: "MI_WrcgSeSS3Road".into(),
            slot_name: "RoadMat".into(),
            class_name: MaterialImportClass::MaterialInstanceConstant,
        };
        let mut pbr_cache = PbrMaterialCache::new(
            &donors,
            tmp.clone(),
            "/Game/Environments/WrcgSeSS3/Materials/Road".into(),
        );
        let slot = resolve_spline_prm_slot(
            &cable_asset,
            &cable_ext,
            (None, None, None),
            &mut pbr_cache,
            &input,
            &fallback_ref,
        )
        .unwrap();
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        assert_ne!(slot.mat_ref.asset_name, "MI_WrcgSeSS3Road");
        assert!(
            slot.mat_ref.asset_name.contains("HIGHTVOLTAGE_CABLES"),
            "got {}",
            slot.mat_ref.asset_name
        );
    }

    #[test]
    fn soft_fallback_detail_normal_rejects_bbnrm() {
        let layers = vec![
            PlmTerrainLayer {
                index: 0,
                name: "GrassBillboard".into(),
                diffuse_map: None,
                normal_map: Some("DATA:/VEG/GRASSPACKBASE_BB_BBNRM.PTX".into()),
                physics_material: None,
                tint_rgba: [1.0; 4],
                roughness: 0.9,
                specular: 0.0,
            },
            PlmTerrainLayer {
                index: 1,
                name: "SavannaSoil".into(),
                diffuse_map: None,
                normal_map: Some("DATA:/TERRAIN/SOIL_NRM.PTX".into()),
                physics_material: None,
                tint_rgba: [1.0; 4],
                roughness: 0.9,
                specular: 0.0,
            },
        ];
        assert_eq!(
            select_soft_fallback_detail_normal_uri(&layers),
            Some("DATA:/TERRAIN/SOIL_NRM.PTX")
        );
        assert_eq!(select_soft_fallback_detail_normal_uri(&layers[..1]), None);
    }

    #[test]
    fn native_flowers_route_to_native_flora_excluding_ortie_and_arid_biomes() {
        assert_eq!(
            classify_pws_veg_species(
                "Flower_01",
                Some("WIN32/GRAPH/VEG/FLOWERS/FL_FLOWERS/FLOWER.PSI"),
                false,
                FoliageRegion::CentralEurope
            ),
            "native_flora:FLOWER"
        );
        assert_eq!(
            classify_pws_veg_species(
                "Flower_02",
                Some("WIN32/GRAPH/VEG/FLOWERS/DANDELION/DANDELION.PSI"),
                false,
                FoliageRegion::CentralEurope
            ),
            "native_flora:DANDELION"
        );
        // JP BELLFLOWER actually points to ORTIE.PSI (nettle) -> must NOT become native flower.
        assert_ne!(
            classify_pws_veg_species(
                "BELLFLOWER",
                Some("WIN32/GRAPH/VEG/FLOWERS/ORTIE/ORTIE.PSI"),
                false,
                FoliageRegion::EastAsia
            ),
            "native_flora:ORTIE"
        );
        // AridDesert / Savanna stay clean.
        assert_eq!(
            classify_pws_veg_species(
                "Flower_01",
                Some("WIN32/GRAPH/VEG/FLOWERS/FL_FLOWERS/FLOWER.PSI"),
                false,
                FoliageRegion::AridDesert
            ),
            ARID_TUFT_SPECIES
        );
    }

    #[test]
    fn static_curb_footprint_tris_collect_bottom_face_only_for_curb_props() {
        let mut ir = empty_test_stage_ir();
        let make_asset = |psi: &str, min_z: f32| ExtractedPropAsset {
            psi_path: psi.to_string(),
            p3d_path: psi.replace(".PSI", ".P3D"),
            psi_bindings: BTreeMap::new(),
            psi_bindings_by_slot: BTreeMap::new(),
            materials_by_node: BTreeMap::new(),
            materials_by_pma: BTreeMap::new(),
            mesh_bbox_min: Vec3::new(-0.5, -0.15, min_z),
            mesh_bbox_max: Vec3::new(0.5, 0.15, 0.10),
            mesh_count: 1,
            phys_shapes: Vec::new(),
        };
        ir.prop_catalog.insert(
            "CURB_CEMENT_01.PSI".into(),
            make_asset("CURB_CEMENT_01.PSI", -0.013),
        );
        ir.prop_catalog
            .insert("ROCK_01.PSI".into(), make_asset("ROCK_01.PSI", -0.013));
        ir.prop_instances.push(PlacedPropInstance {
            node_id: 1,
            node_name: "CURB_01".into(),
            psi_path: "CURB_CEMENT_01.PSI".into(),
            p3d_path: Some("CURB_CEMENT_01.P3D".into()),
            world_transform: Mat4::from_translation(Vec3::new(10.0, 20.0, 5.0)),
            materials: Vec::new(),
            max_visible_distance: None,
            is_static_baked: true,
            custom_color: None,
            is_water: false,
            simple_colliders: Vec::new(),
            has_triangle_mesh_collider: false,
        });
        ir.prop_instances.push(PlacedPropInstance {
            node_id: 2,
            node_name: "ROCK_01".into(),
            psi_path: "ROCK_01.PSI".into(),
            p3d_path: Some("ROCK_01.P3D".into()),
            world_transform: Mat4::from_translation(Vec3::new(10.0, 20.0, 5.0)),
            materials: Vec::new(),
            max_visible_distance: None,
            is_static_baked: true,
            custom_color: None,
            is_water: false,
            simple_colliders: Vec::new(),
            has_triangle_mesh_collider: false,
        });
        let tris = collect_static_curb_footprint_tris(&ir);
        assert_eq!(tris.len(), 2);
        for (a, b, c) in tris {
            assert!((a[2] - 4.987).abs() < 1e-4);
            assert!((b[2] - 4.987).abs() < 1e-4);
            assert!((c[2] - 4.987).abs() < 1e-4);
        }
    }

    #[test]
    fn snowbank_colliders_use_12tri_boxes_dedup_simple_and_split_cells_at_16k() {
        let mut cells: BTreeMap<(i32, i32), SnowbankCellMesh> = BTreeMap::new();
        let verts_a = [[10.0, 10.0, 0.0], [11.0, 10.0, 0.0], [10.0, 11.0, 0.0]];
        let verts_b = [[200.0, 20.0, 0.0], [201.0, 20.0, 0.0], [200.0, 21.0, 0.0]];
        let verts_c = [[300.0, 20.0, 0.0], [301.0, 20.0, 0.0], [300.0, 21.0, 0.0]];
        let key_a = snowbank_cell_key(verts_a[0][0], verts_a[0][1]);
        let key_b = snowbank_cell_key(verts_b[0][0], verts_b[0][1]);
        let key_c = snowbank_cell_key(verts_c[0][0], verts_c[0][1]);
        assert_eq!(key_a, key_b);
        assert_ne!(key_a, key_c);
        append_hull_to_snowbank_cell(cells.entry(key_a).or_default(), &verts_a, &[0, 1, 2]);
        append_hull_to_snowbank_cell(cells.entry(key_b).or_default(), &verts_b, &[0, 1, 2]);
        append_hull_to_snowbank_cell(cells.entry(key_c).or_default(), &verts_c, &[0, 1, 2]);
        assert_eq!(cells.len(), 2);
        assert_eq!(cells[&key_a].indices, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(cells[&key_c].indices, vec![0, 1, 2]);

        let (box_verts, box_tris) = build_simplified_box_hull_shifted(
            Vec3::new(-1.0, -2.0, 0.0),
            Vec3::new(1.0, 2.0, 1.0),
            Mat4::from_translation(Vec3::new(10.0, 20.0, 30.0)),
            [10.0, 20.0, 30.0],
        );
        assert_eq!(box_verts.len(), 8);
        assert_eq!(box_tris.len(), 12);

        let mut builder = BakedCollisionBuilder::with_region(AcrRegion::Sweden);
        flush_snowbank_cells(&mut builder, cells, "WrcgSeSS3").unwrap();
        let baked = builder.build();
        assert_eq!(baked.meshes.len(), 2);

        // Over-budget cell (1,500 x 12 = 18,000 tris) splits strictly <= SNOWBANK_CELL_MAX_TRIS.
        let mut big_cells: BTreeMap<(i32, i32), SnowbankCellMesh> = BTreeMap::new();
        let box_indices: Vec<u32> = box_tris.iter().flat_map(|t| t.iter().copied()).collect();
        let big_cell = big_cells.entry((0, 0)).or_default();
        for _ in 0..1_500 {
            append_hull_to_snowbank_cell(big_cell, &box_verts, &box_indices);
        }
        let mut big_builder = BakedCollisionBuilder::with_region(AcrRegion::Sweden);
        flush_snowbank_cells(&mut big_builder, big_cells, "WrcgSeSS3").unwrap();
        let big_baked = big_builder.build();
        assert_eq!(big_baked.meshes.len(), 2);
        assert_eq!(
            big_baked.meshes[0].owner_sub_path,
            "PersistentLevel.WrcgSeSS3SnowBank_0_0_p0"
        );
        assert_eq!(
            big_baked.meshes[1].owner_sub_path,
            "PersistentLevel.WrcgSeSS3SnowBank_0_0_p1"
        );
        let tri_counts: Vec<usize> = big_baked
            .meshes
            .iter()
            .map(|m| m.indices.len() / 3)
            .collect();
        assert_eq!(tri_counts, vec![SNOWBANK_CELL_MAX_TRIS, 2_000]);
        for m in &big_baked.meshes {
            let nverts = m.vertex_count() as u32;
            assert!(m.indices.iter().all(|&i| i < nverts));
        }
    }

    #[test]
    fn snowbank_ir_prop_simplifies_to_12tri_box_and_dedups_simple_collider() {
        // Snowbank prop with a 160-tri hull + redundant Simple box MUST emit ONE 12-tri mesh
        // and ZERO Simple boxes; a box-only snowbank keeps its Simple box.
        let mut ir = empty_test_stage_ir();
        let mut positions = Vec::with_capacity(480);
        let mut triangles = Vec::with_capacity(160);
        for i in 0..160u32 {
            positions.push([i as f32 * 0.01, 0.0, 0.0]);
            positions.push([i as f32 * 0.01 + 0.01, 0.0, 0.0]);
            positions.push([i as f32 * 0.01, 0.1, 0.1]);
            let b = i * 3;
            triangles.push([b, b + 1, b + 2]);
        }
        let snow_psi = "DATA:/PROPS/SNOWBLOCK_05.PSI";
        ir.prop_catalog.insert(
            snow_psi.into(),
            ExtractedPropAsset {
                psi_path: snow_psi.into(),
                p3d_path: "DATA:/PROPS/SNOWBLOCK_05.P3D".into(),
                psi_bindings: BTreeMap::new(),
                psi_bindings_by_slot: BTreeMap::new(),
                materials_by_node: BTreeMap::new(),
                materials_by_pma: BTreeMap::new(),
                mesh_bbox_min: Vec3::new(-2.0, -1.0, 0.0),
                mesh_bbox_max: Vec3::new(2.0, 1.0, 1.2),
                mesh_count: 1,
                phys_shapes: vec![wrcg_formats::p3d::P3dPhysShape {
                    name: "hull0".into(),
                    local_matrix: Mat4::IDENTITY,
                    skin_width: 0.0,
                    kind: wrcg_formats::p3d::P3dPhysShapeKind::TriangleMesh {
                        positions,
                        triangles,
                        tri_materials: vec![0; 160],
                    },
                }],
            },
        );
        let xf_a = Mat4::from_translation(Vec3::new(50.0, 50.0, 10.0));
        let xf_b = Mat4::from_translation(Vec3::new(80.0, 50.0, 10.0));
        ir.prop_instances.push(PlacedPropInstance {
            node_id: 1,
            node_name: "SNOWBLOCK_05_A".into(),
            psi_path: snow_psi.into(),
            p3d_path: Some("DATA:/PROPS/SNOWBLOCK_05.P3D".into()),
            world_transform: xf_a,
            materials: Vec::new(),
            simple_colliders: vec![PropSimpleCollider::Box {
                world_transform: xf_a,
                half_extents: [2.0, 1.0, 0.6],
            }],
            has_triangle_mesh_collider: true,
            max_visible_distance: None,
            is_static_baked: true,
            custom_color: None,
            is_water: false,
        });
        ir.prop_instances.push(PlacedPropInstance {
            node_id: 2,
            node_name: "SNOWBLOCK_05_BOXONLY".into(),
            psi_path: snow_psi.into(),
            p3d_path: Some("DATA:/PROPS/SNOWBLOCK_05.P3D".into()),
            world_transform: xf_b,
            materials: Vec::new(),
            simple_colliders: vec![PropSimpleCollider::Box {
                world_transform: xf_b,
                half_extents: [2.0, 1.0, 0.6],
            }],
            has_triangle_mesh_collider: false,
            max_visible_distance: None,
            is_static_baked: true,
            custom_color: None,
            is_water: false,
        });
        let mut ir_builder = BakedCollisionBuilder::with_region(AcrRegion::Sweden);
        let empty_excl = HashSet::new();
        let ir_input = IrCollisionInput {
            ir: &ir,
            route: &[],
            surface_sampler: None,
            stage_name: "WrcgSeSS3",
            region: AcrRegion::Sweden,
            shift_m: [0.0, 0.0, 0.0],
            excluded_prop_indices: &empty_excl,
        };
        add_ir_prop_colliders(&mut ir_builder, &ir_input).unwrap();
        let ir_baked = ir_builder.build();
        assert_eq!(ir_baked.meshes.len(), 1);
        assert_eq!(ir_baked.meshes[0].indices.len() / 3, 12);
        assert_eq!(ir_baked.simple_colliders.len(), 1);
    }

    #[test]
    fn road_orm_clamp_enforces_surface_roughness_and_zero_metallic() {
        let mut snow = [142u8, 40, 210, 128, 220, 255, 80, 0];
        clamp_road_orm_rgba8_for_surface(&mut snow, RoadSurfaceClass::Snow);
        assert_eq!(snow, [224, 184, 0, 255, 245, 250, 0, 255]);

        let mut gravel = [180u8, 207, 99, 0, 200, 255, 50, 128];
        clamp_road_orm_rgba8_for_surface(&mut gravel, RoadSurfaceClass::GravelOrDirt);
        assert_eq!(gravel, [234, 237, 0, 255, 240, 245, 0, 255]);

        let mut tarmac = [160u8, 200, 40, 0, 190, 250, 10, 0];
        clamp_road_orm_rgba8_for_surface(&mut tarmac, RoadSurfaceClass::Tarmac);
        assert_eq!(tarmac, [216, 224, 0, 255, 228, 235, 0, 255]);

        assert!((road_simple_specular(RoadSurfaceClass::GravelOrDirt) - 0.08).abs() < 1e-6);
        assert!((road_simple_specular(RoadSurfaceClass::Tarmac) - 0.22).abs() < 1e-6);
        assert!((road_simple_specular(RoadSurfaceClass::Snow) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn gravel_normal_attenuation_and_snow_smooth_detail_selection() {
        // Mean |nx - 128| = 54.0 (> 30.0) simulates noisy MX gravel normal -> attenuated by 0.55x.
        let mut noisy = [182u8, 182, 180, 255, 74, 74, 180, 255];
        assert!(attenuate_noisy_gravel_normal_rgba8(
            &mut noisy,
            RoadSurfaceClass::GravelOrDirt
        ));
        let dev = mean_abs_normal_x_dev(&noisy);
        assert!(
            (dev - 30.0).abs() < 1.5,
            "expected ~29.7 mean |nx-128|, got {dev}"
        );
        // Tarmac normals and calm gravel normals stay untouched.
        let mut tarmac = [182u8, 182, 180, 255];
        assert!(!attenuate_noisy_gravel_normal_rgba8(
            &mut tarmac,
            RoadSurfaceClass::Tarmac
        ));
        let mut calm_gravel = [148u8, 128, 253, 255];
        assert!(!attenuate_noisy_gravel_normal_rgba8(
            &mut calm_gravel,
            RoadSurfaceClass::GravelOrDirt
        ));

        // Snow smooth detail selection prefers L12 (mean ~6) over footprint-noisy L3 (mean ~42).
        let l3 = PlmTerrainLayer {
            index: 3,
            name: "SNOW_FOOTPRINTS".into(),
            physics_material: Some("SNOW".into()),
            diffuse_map: None,
            normal_map: Some("DATA:/TERRAIN/SNOW_L3_N.PTX".into()),
            tint_rgba: [1.0; 4],
            roughness: 0.9,
            specular: 0.2,
        };
        let l12 = PlmTerrainLayer {
            index: 12,
            name: "SNOW_POWDER".into(),
            physics_material: Some("SNOW".into()),
            diffuse_map: None,
            normal_map: Some("DATA:/TERRAIN/SNOW_L12_N.PTX".into()),
            tint_rgba: [1.0; 4],
            roughness: 0.9,
            specular: 0.2,
        };
        let by_idx = HashMap::from([(3u8, &l3), (12u8, &l12)]);
        let decoded = BTreeMap::from([
            (
                3u8,
                (2u32, 1u32, vec![170u8, 128, 220, 255, 86, 128, 220, 255]),
            ),
            (
                12u8,
                (2u32, 1u32, vec![134u8, 128, 254, 255, 122, 128, 254, 255]),
            ),
        ]);
        assert_eq!(
            select_smoothest_snow_detail_layer(&decoded, &by_idx),
            Some(12)
        );
        assert!((terrain_detail_normal_strength(true) - 0.28).abs() < 1e-6);
        assert!((terrain_detail_normal_strength(false) - 0.8).abs() < 1e-6);
    }

    #[test]
    fn dark_foliage_leaf_leaves_acacia_mesquite_unbleached_and_spares_tree02() {
        // Raw ACACIA (~0.076 linear luma -> sRGB ~[78, 78, 60]) & MESQUITE (~0.103 linear luma
        // -> sRGB ~[90, 91, 68]) must NOT be lifted/bleached now that min/target is 0.045/0.068.
        let acacia = [78u8, 78, 60, 255, 0, 0, 0, 255];
        let acacia_vp =
            "DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/ACACIA/TEXTURES/ACACIA_LEAVES_DIFF.PTX";
        let acacia_plan = plan_diffuse_adjustment_for_stage(acacia_vp, &acacia, None, false);
        assert!(
            acacia_plan.dark_organic_scale.is_none(),
            "ACACIA (~0.076) must stay unbleached: {acacia_plan:?}"
        );
        let mesquite = [90u8, 91, 68, 255, 0, 0, 0, 255];
        let mesquite_vp =
            "DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/MESQUITE/TEXTURES/MESQUITE_LEAVES_DIFF.PTX";
        let mesquite_plan = plan_diffuse_adjustment_for_stage(mesquite_vp, &mesquite, None, false);
        assert!(
            mesquite_plan.dark_organic_scale.is_none(),
            "MESQUITE (~0.103) must stay unbleached: {mesquite_plan:?}"
        );
        // Ultra-dark leaf (~0.030 linear luma -> sRGB ~[49, 49, 42]) still lifts gently to ~0.068.
        let mut syz = [49u8, 49, 42, 255, 0, 0, 0, 255];
        let syz_vp =
            "DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/SYZYGIUM/TEXTURES/SYZYGIUM_LEAVES_DIFF.PTX";
        let syz_plan = plan_diffuse_adjustment_for_stage(syz_vp, &syz, None, false);
        assert!(syz_plan.dark_organic_scale.is_some());
        apply_diffuse_adjustment(&mut syz, syz_plan);
        let syz_luma = linear_luma(
            srgb_to_linear(f32::from(syz[0]) / 255.0),
            srgb_to_linear(f32::from(syz[1]) / 255.0),
            srgb_to_linear(f32::from(syz[2]) / 255.0),
        );
        assert!(
            (syz_luma - 0.068).abs() < 0.01,
            "expected ~0.068 linear luma for ultra-dark SYZYGIUM, got {syz_luma:.4}"
        );
        assert_eq!(&syz[4..8], &[0, 0, 0, 255]);
        assert!(plan_diffuse_adjustment_for_stage(acacia_vp, &syz, None, true).is_empty());

        // Estonia TREE_02_LEAVES Siberian pine (~0.257 linear luma -> sRGB ~[140, 140, 128])
        // shifts olive-green clamped to PALE_LEAF_MIN_SCALE (0.52), never crushing to black.
        let tree02_vp =
            "DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/TREE_02/TEXTURES/TREE_02_LEAVES_DIFF.PTX";
        let tree02 = [140u8, 140, 128, 255, 140, 140, 128, 255];
        let tree02_plan = plan_diffuse_adjustment_for_stage(tree02_vp, &tree02, None, false);
        let [tr, tg, tb] = tree02_plan
            .pale_leaf_tint_scale
            .expect("TREE_02_LEAVES shifts olive-green");
        assert!(
            (tr - PALE_LEAF_MIN_SCALE * PALE_LEAF_OLIVE_CHROMA[0]).abs() < 1e-4
                && (tg - PALE_LEAF_MIN_SCALE * PALE_LEAF_OLIVE_CHROMA[1]).abs() < 1e-4
                && (tb - PALE_LEAF_MIN_SCALE * PALE_LEAF_OLIVE_CHROMA[2]).abs() < 1e-4,
            "TREE_02_LEAVES must clamp at PALE_LEAF_MIN_SCALE={PALE_LEAF_MIN_SCALE}, got [{tr:.3}, {tg:.3}, {tb:.3}]"
        );

        // Semi-transparent edge pixel (a=80) now receives the same adjustment as opaque pixels.
        let mut edge = [49u8, 49, 42, 80, 49, 49, 42, 40];
        apply_diffuse_adjustment(&mut edge, syz_plan);
        assert!(edge[0] > 49, "a=80 must adjust to avoid seam: {edge:?}");
        assert_eq!(edge[4], 49, "a=40 must stay untouched: {edge:?}");

        // Vertical tree seating includes Sweden snow trees + NIKAU, excluding snow bushes/shrubs.
        assert!(is_vertical_tree_or_columnar_cactus(
            "native_flora:SIBERIANPINE",
            "",
            None
        ));
        assert!(is_vertical_tree_or_columnar_cactus(
            "native_flora:TREE_SNOW_02_BAKED",
            "",
            None
        ));
        assert!(is_vertical_tree_or_columnar_cactus(
            "native_flora:EUROPEANLINDEN",
            "",
            None
        ));
        assert!(is_vertical_tree_or_columnar_cactus(
            "native_flora:NIKAU",
            "",
            None
        ));
        assert!(!is_vertical_tree_or_columnar_cactus(
            "native_flora:BUSHDEAD_SNOWLONG",
            "",
            None
        ));
        assert!(!is_vertical_tree_or_columnar_cactus(
            "native_flora:NICOTIANAGLAUCA",
            "",
            None
        ));
    }

    #[test]
    fn dark_organic_diffuse_lift_brightens_bamboo_and_preserves_wood_fence_and_asphalt() {
        // WALL_BAMBOO_01 (~linear [0.101, 0.042, 0.014], luma ~0.053) + pure-black cutout + alpha 0.
        let mut bamboo = [
            89u8, 58, 31, 255, // visible woven bamboo
            0, 0, 0, 255, // pure-black cutout margin
            40, 20, 10, 0, // transparent texel
            89, 58, 31, 255,
        ];
        let plan_bamboo =
            plan_diffuse_adjustment("DATA:/PROPS/WALL_BAMBOO_01_DIFF.PTX", &bamboo, None);
        assert!(plan_bamboo.dark_organic_scale.is_some());
        apply_diffuse_adjustment(&mut bamboo, plan_bamboo);
        let lifted_r = srgb_to_linear(f32::from(bamboo[0]) / 255.0);
        let lifted_g = srgb_to_linear(f32::from(bamboo[1]) / 255.0);
        let lifted_b = srgb_to_linear(f32::from(bamboo[2]) / 255.0);
        let lifted_luma = linear_luma(lifted_r, lifted_g, lifted_b);
        assert!(
            (lifted_luma - 0.15).abs() < 0.01,
            "expected ~0.15 luma, got {lifted_luma}"
        );
        assert!(
            lifted_r > lifted_g && lifted_g > lifted_b,
            "hue order preserved"
        );
        assert_eq!(
            &bamboo[4..8],
            &[0, 0, 0, 255],
            "pure-black cutout untouched"
        );
        assert_eq!(
            &bamboo[8..12],
            &[40, 20, 10, 0],
            "transparent texel untouched"
        );

        // STICK diffuse also lifts from ~0.062 -> ~0.15.
        let mut stick = [69u8, 70, 70, 255, 0, 0, 0, 255];
        let plan_stick = plan_diffuse_adjustment("DATA:/PROPS/T_STICK_DIFF.PTX", &stick, None);
        assert!(plan_stick.dark_organic_scale.is_some());
        apply_diffuse_adjustment(&mut stick, plan_stick);
        let stick_luma = linear_luma(
            srgb_to_linear(f32::from(stick[0]) / 255.0),
            srgb_to_linear(f32::from(stick[1]) / 255.0),
            srgb_to_linear(f32::from(stick[2]) / 255.0),
        );
        assert!((stick_luma - 0.15).abs() < 0.01, "got {stick_luma}");

        // Already-normal WOOD_FENCE (luma ~0.17) stays untouched.
        let wood_fence = [115u8, 115, 115, 255, 115, 115, 115, 255];
        assert!(
            plan_diffuse_adjustment("DATA:/PROPS/T_WOOD_FENCE_DIFF.PTX", &wood_fence, None)
                .is_empty()
        );

        // Dark ASPHALT (luma ~0.04) stays untouched.
        let asphalt = [56u8, 56, 56, 255, 56, 56, 56, 255];
        assert!(
            plan_diffuse_adjustment("DATA:/PROPS/BAMBOO_ASPHALT_DIFF.PTX", &asphalt, None)
                .is_empty()
        );
        assert!(
            plan_diffuse_adjustment("DATA:/ROADS/ASPHALT_DARK_DIFF.PTX", &asphalt, None).is_empty()
        );
    }

    #[test]
    fn foliage_highlight_compression_calms_bright_bush_vegetable_and_crops() {
        // BUSH_VEGETABLE_01_TRANSPARENT bright greenish-yellow (sRGB [155, 168, 92], linear luma ~0.36).
        let mut bush = [
            155u8, 168, 92, 200, 155, 168, 92, 255, 80, 90, 40, 255, 155, 168, 92,
            50, // translucent leaf edge, alpha preserved
        ];
        let plan = plan_diffuse_adjustment(
            "DATA:/PROPS/BUSH_VEGETABLE_01_TRANSPARENT_DIFF.PTX",
            &bush,
            None,
        );
        assert!(plan.compress_foliage_highlights);
        assert!(plan.dark_organic_scale.is_none());
        apply_diffuse_adjustment(&mut bush, plan);
        let l0 = linear_luma(
            srgb_to_linear(f32::from(bush[0]) / 255.0),
            srgb_to_linear(f32::from(bush[1]) / 255.0),
            srgb_to_linear(f32::from(bush[2]) / 255.0),
        );
        assert!(
            l0 <= 0.19 && l0 > 0.14,
            "expected calm highlight ~0.16..0.19, got {l0}"
        );
        assert!(
            bush[1] > bush[0] && bush[0] > bush[2],
            "green-yellow hue preserved"
        );
        assert_eq!(bush[3], 200, "alpha preserved");
        assert_eq!(&bush[12..16], &[155, 168, 92, 50], "alpha < 128 untouched");

        // Normal-brightness bush (p90 <= 0.22) and non-target foliage stay untouched.
        let calm_bush = [110u8, 120, 60, 255, 110, 120, 60, 255];
        assert!(
            plan_diffuse_adjustment("DATA:/PROPS/BUSH_VEGETABLE_01_DIFF.PTX", &calm_bush, None)
                .is_empty()
        );
        assert!(is_bright_foliage_highlight_vpath(
            "DATA:/PROPS/MAIZE_01_DIFF.PTX"
        ));
        assert!(is_bright_foliage_highlight_vpath(
            "DATA:/PROPS/CROP_FIELD_DIFF.PTX"
        ));
        assert!(!is_bright_foliage_highlight_vpath(
            "DATA:/PROPS/MICROPHONE_DIFF.PTX"
        ));
    }

    #[test]
    fn warm_arid_rock_harmonization_tints_cold_rocks_and_lifts_cliff06_only_on_warm_stages() {
        let warm_mx = [0.305f32, 0.178, 0.082]; // r > b * 1.6
        let cool_temperate = [0.16f32, 0.18, 0.15]; // r <= b * 1.6

        // Neutral grey PEBBLES_GENERIC warms toward terrain chroma while preserving luminance.
        let mut pebbles = [181u8, 181, 181, 255, 181, 181, 181, 255];
        let luma_before = linear_luma(
            srgb_to_linear(f32::from(pebbles[0]) / 255.0),
            srgb_to_linear(f32::from(pebbles[1]) / 255.0),
            srgb_to_linear(f32::from(pebbles[2]) / 255.0),
        );
        let plan_pebbles = plan_diffuse_adjustment(
            "DATA:/PROPS/T_PEBBLES_GENERIC_01_DIFF.PTX",
            &pebbles,
            Some(warm_mx),
        );
        assert!(plan_pebbles.rock_chroma_blend.is_some());
        assert!(plan_pebbles.dark_organic_scale.is_none());
        apply_diffuse_adjustment(&mut pebbles, plan_pebbles);
        assert!(
            pebbles[0] > pebbles[1] && pebbles[1] > pebbles[2],
            "expected warm boulder shift, got {pebbles:?}"
        );
        let luma_after = linear_luma(
            srgb_to_linear(f32::from(pebbles[0]) / 255.0),
            srgb_to_linear(f32::from(pebbles[1]) / 255.0),
            srgb_to_linear(f32::from(pebbles[2]) / 255.0),
        );
        assert!((luma_after - luma_before).abs() < 0.02);

        // Dark MEDITERRANEAN_NORDIC_CLIFF_06 (including exact measured luma=0.087 sRGB 97/79/61)
        // lifts toward ~0.13 and warms strongly (0.58 blend).
        let mut cliff06 = [97u8, 79, 61, 255, 97, 79, 61, 255];
        let plan_cliff06 = plan_diffuse_adjustment(
            "DATA:/PROPS/T_MEDITERRANEAN_NORDIC_CLIFF_06_DIFF.PTX",
            &cliff06,
            Some(warm_mx),
        );
        assert_eq!(
            plan_cliff06.rock_chroma_blend.map(|(_, w)| w),
            Some(WARM_ARID_ROCK_CHROMA_BLEND)
        );
        assert!(plan_cliff06.dark_organic_scale.is_some());
        apply_diffuse_adjustment(&mut cliff06, plan_cliff06);
        let c6_luma = linear_luma(
            srgb_to_linear(f32::from(cliff06[0]) / 255.0),
            srgb_to_linear(f32::from(cliff06[1]) / 255.0),
            srgb_to_linear(f32::from(cliff06[2]) / 255.0),
        );
        assert!((c6_luma - 0.13).abs() < 0.015, "got {c6_luma}");

        // Cool arid rock (T_CLIFF_02_DIFF, r/b=1.38, luma=0.100) lifts to ~0.13 and warms.
        let mut cliff02 = [96u8, 88, 82, 255, 96, 88, 82, 255];
        let plan_cliff02 =
            plan_diffuse_adjustment("DATA:/PROPS/T_CLIFF_02_DIFF.PTX", &cliff02, Some(warm_mx));
        assert!(plan_cliff02.dark_organic_scale.is_some());
        assert!(plan_cliff02.rock_chroma_blend.is_some());
        apply_diffuse_adjustment(&mut cliff02, plan_cliff02);
        let c2_r = srgb_to_linear(f32::from(cliff02[0]) / 255.0);
        let c2_g = srgb_to_linear(f32::from(cliff02[1]) / 255.0);
        let c2_b = srgb_to_linear(f32::from(cliff02[2]) / 255.0);
        let c2_luma = linear_luma(c2_r, c2_g, c2_b);
        assert!((c2_luma - 0.13).abs() < 0.015, "got {c2_luma}");
        assert!(
            c2_r > c2_b * 2.0,
            "expected strong warm shift from r/b=1.38, got lin ({c2_r:.3},{c2_g:.3},{c2_b:.3})"
        );

        // Dark granite cliff on cool/neutral terrain lifts to ~0.13 without artificial orange tint.
        let mut granite = [88u8, 88, 92, 255, 88, 88, 92, 255];
        let plan_granite = plan_diffuse_adjustment(
            "DATA:/PROPS/T_GRANITE_CLIFF_01_DIFF.PTX",
            &granite,
            Some(cool_temperate),
        );
        assert!(plan_granite.dark_organic_scale.is_some());
        assert!(plan_granite.rock_chroma_blend.is_none());
        apply_diffuse_adjustment(&mut granite, plan_granite);
        let g_luma = linear_luma(
            srgb_to_linear(f32::from(granite[0]) / 255.0),
            srgb_to_linear(f32::from(granite[1]) / 255.0),
            srgb_to_linear(f32::from(granite[2]) / 255.0),
        );
        assert!((g_luma - 0.13).abs() < 0.015, "got {g_luma}");

        // Already-warm native MX rock, non-rock props, and bright rocks on cool stages stay untouched.
        let warm_native_rock = [141u8, 121, 98, 255, 141, 121, 98, 255];
        assert!(
            plan_diffuse_adjustment(
                "DATA:/PROPS/T_BROWN_ROCK_MX_DIFF.PTX",
                &warm_native_rock,
                Some(warm_mx)
            )
            .is_empty()
        );
        assert!(
            plan_diffuse_adjustment("DATA:/PROPS/T_SIGN_METAL_DIFF.PTX", &pebbles, Some(warm_mx))
                .is_empty()
        );
        assert!(
            plan_diffuse_adjustment(
                "DATA:/PROPS/T_PEBBLES_GENERIC_01_DIFF.PTX",
                &[181, 181, 181, 255],
                Some(cool_temperate)
            )
            .is_empty()
        );
    }

    #[test]
    fn pale_neutral_tree_leaf_triggers_only_above_threshold_with_safe_min_scale() {
        let euc_vp = "DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/EUCALYPTUS/TEXTURES/EUCALYPTUS_02_LEAVES_DIFF.PTX";
        // Darker leaf below 0.098 linear luma stays untouched.
        let dark_leaf = [80u8, 78, 60, 255, 80, 78, 60, 255];
        assert!(plan_diffuse_adjustment(euc_vp, &dark_leaf, None).is_empty());

        // Portugal EUCALYPTUS_02_LEAVES (~0.112 linear) triggers olive-green calibration
        // toward PALE_LEAF_TARGET_LUMA (0.082), keeping lush eucalyptus green.
        let euc_diff = [98u8, 95, 70, 255, 98, 95, 70, 255];
        let euc_plan = plan_diffuse_adjustment(euc_vp, &euc_diff, None);
        let [er, eg, eb] = euc_plan
            .pale_leaf_tint_scale
            .expect("EUCALYPTUS_02_LEAVES triggers olive calibration");
        assert!(
            eg > er && eg > eb && er >= PALE_LEAF_MIN_SCALE * PALE_LEAF_OLIVE_CHROMA[0] - 1e-4,
            "expected olive green eucalyptus tint >= min scale, got [{er:.3}, {eg:.3}, {eb:.3}]"
        );

        // Estonia TREE_02_LEAVES (~0.257 linear) triggers clamped at PALE_LEAF_MIN_SCALE (0.52).
        let tree02 = [140u8, 140, 128, 255, 140, 140, 128, 255];
        let t2_plan = plan_diffuse_adjustment(euc_vp, &tree02, None);
        let [rs, gs, bs] = t2_plan.pale_leaf_tint_scale.expect("TREE_02 triggers");
        assert!(
            gs >= PALE_LEAF_MIN_SCALE * PALE_LEAF_OLIVE_CHROMA[1] - 1e-4
                && rs >= PALE_LEAF_MIN_SCALE * PALE_LEAF_OLIVE_CHROMA[0] - 1e-4
                && bs >= PALE_LEAF_MIN_SCALE * PALE_LEAF_OLIVE_CHROMA[2] - 1e-4,
            "expected min scale >= {PALE_LEAF_MIN_SCALE}, got [{rs:.3}, {gs:.3}, {bs:.3}]"
        );

        // Already-green tree leaves, sakura blossoms, and autumn maples stay untouched;
        // silver-bright `NICOTIANA` bush skips `pale_leaf_tint_scale` and instead uses `bush_leaf_scale`.
        let green_pine = [75u8, 110, 52, 255, 75, 110, 52, 255];
        assert!(
            plan_diffuse_adjustment(
                "DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/PINE/TEXTURES/PINE_LEAVES_DIFF.PTX",
                &green_pine,
                None
            )
            .is_empty()
        );
        let nic_plan = plan_diffuse_adjustment(
            "DATA:/GRAPH/VEGETATIONS_HOUDINI/BUSH/NICOTIANA_GLAUCA/TEXTURES/NICOTIANAGLAUCA_BIGBUSH_LEAVES_DIFF.PTX",
            &[81, 84, 58, 255, 81, 84, 58, 255],
            None,
        );
        assert!(
            nic_plan.pale_leaf_tint_scale.is_none() && nic_plan.bush_leaf_scale.is_some(),
            "NICOTIANA (~0.089 linear) must scale via bush_leaf_scale without olive tint, got {nic_plan:?}"
        );
        assert!(
            plan_diffuse_adjustment(
                "DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/SAKURA/TEXTURES/SAKURA_LEAVES_DIFF.PTX",
                &[210, 150, 170, 255, 210, 150, 170, 255],
                None
            )
            .is_empty()
        );
        assert!(
            plan_diffuse_adjustment(
                "DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/MAPLE_AUTUMN/TEXTURES/MAPLE_AUTUMN_LEAVES_DIFF.PTX",
                &[160, 85, 40, 255, 160, 85, 40, 255],
                None
            )
            .is_empty()
        );
        // Snow/winter/frost/ice-dusted foliage and snow-stage runs stay completely untouched.
        let snow_dusted = [185u8, 186, 188, 255, 185, 186, 188, 255];
        for snow_vp in [
            "DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/PINE/TEXTURES/SNOW_PINE_LEAVES_DIFF.PTX",
            "DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/BIRCH/TEXTURES/WINTER_BIRCH_LEAVES_DIFF.PTX",
            "DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/OAK/TEXTURES/FROST_OAK_LEAVES_DIFF.PTX",
            "DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/SPRUCE/TEXTURES/ICE_SPRUCE_LEAVES_DIFF.PTX",
        ] {
            assert!(
                plan_diffuse_adjustment(snow_vp, &snow_dusted, None).is_empty(),
                "{snow_vp} must not be tinted olive-green"
            );
        }
        assert!(
            plan_diffuse_adjustment_for_stage(
                euc_vp,
                &[98, 95, 70, 255, 98, 95, 70, 255],
                None,
                true
            )
            .is_empty(),
            "snow stage must not calibrate pale leaves olive-green"
        );
    }

    #[test]
    fn compute_stage_pws_terrain_mean_linear_rgb_averages_macro_tiles_and_skips_black() {
        use wrcg_formats::terrain_extract::{PwsColorTile, PwsNode};
        let dim = PWS_COLOR_DIM as u32;
        let rgba = [150u8, 117, 81, 255].repeat((dim * dim) as usize);
        let bc1 = encode_rgba_to_bc1(&rgba, dim, dim).expect("bc1 encode");
        let terrain = ExtractedTerrain {
            level: "MX_TEST".into(),
            pws_path: String::new(),
            origin_xy_m: [0.0, 0.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 0,
            height_2m_height: 0,
            heights_2m: Vec::new(),
            positions: Vec::new(),
            triangles: Vec::new(),
            tri_layers: Vec::new(),
            mesh_window_m: [0.0, 0.0, 100.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 1,
            macro_color_tiles: vec![PwsColorTile {
                node: PwsNode {
                    index: 0,
                    level: 0,
                    x0_m: 0.0,
                    y0_m: 0.0,
                    size_m: 100.0,
                    offset: 0,
                    compressed_size: 0,
                },
                color_bc1: bc1,
            }],
            splat_tiles: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
        };
        let mean = compute_stage_pws_terrain_mean_linear_rgb(&terrain).expect("mean rgb");
        assert!(
            mean[0] > mean[1] && mean[1] > mean[2],
            "warm ochre order: {mean:?}"
        );
        assert!((mean[0] - srgb_to_linear(150.0 / 255.0)).abs() < 0.02);
        assert!((mean[1] - srgb_to_linear(117.0 / 255.0)).abs() < 0.02);
        assert!((mean[2] - srgb_to_linear(81.0 / 255.0)).abs() < 0.02);
    }

    fn flat_test_road_tri(
        pos: [[f32; 3]; 3],
        uv0: [[f32; 2]; 3],
        outer_weight: [f32; 3],
    ) -> Section1RoadTri {
        Section1RoadTri {
            pos,
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0,
            outer_weight,
            edge_u: uv0.map(|uv| uv[0].clamp(0.0, 1.0).min(1.0 - uv[0].clamp(0.0, 1.0))),
            material_slot: 0,
        }
    }

    fn build_welded_sec1_and_shoulder() -> ([Section1RoadTri; 2], [Section1RoadTri; 2]) {
        let uv_a = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
        let uv_b = [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let sec1 = [
            flat_test_road_tri(
                [
                    [120.0, 0.0, 10.05],
                    [136.0, 0.0, 10.05],
                    [136.0, 6.0, 10.05],
                ],
                uv_a,
                [0.0; 3],
            ),
            flat_test_road_tri(
                [
                    [120.0, 0.0, 10.05],
                    [136.0, 6.0, 10.05],
                    [120.0, 6.0, 10.05],
                ],
                uv_b,
                [0.0; 3],
            ),
        ];
        let raw_shoulder = [
            flat_test_road_tri(
                [
                    [120.0, 6.0, 10.05],
                    [136.0, 6.0, 10.05],
                    [136.0, 7.0, 10.05],
                ],
                uv_a,
                [0.0, 0.0, 1.0],
            ),
            flat_test_road_tri(
                [
                    [120.0, 6.0, 10.05],
                    [136.0, 7.0, 10.05],
                    [120.0, 7.0, 10.05],
                ],
                uv_b,
                [0.0, 1.0, 1.0],
            ),
        ];
        (sec1, raw_shoulder)
    }

    #[test]
    fn section1_outer_vertices_stay_welded_to_section0_shoulder_inner_edges() {
        use crate::road_bake::conform_shoulder_tris_to_terrain;

        // Terrain sits 18 cm below the road edge (the gap that previously tore the weld when
        // Section1OuterBoundarySnapMap dropped Section 1 without moving Section 0 shoulder).
        let t_pos = [
            [110.0f32, -20.0, 9.87],
            [150.0, -20.0, 9.87],
            [150.0, 20.0, 9.87],
            [110.0, 20.0, 9.87],
        ];
        let sampler = TerrainSurfaceSampler::build(&t_pos, &[[0u32, 1, 2], [0, 2, 3]], &[0u8, 0]);
        let (sec1, raw_shoulder) = build_welded_sec1_and_shoulder();
        let conformed_shoulder = conform_shoulder_tris_to_terrain(&raw_shoulder, &sampler);
        let tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![[0.0, 0.0, 987.0], [100.0, 0.0, 987.0], [0.0, -100.0, 987.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            indices: vec![0, 1, 2],
        };
        let slot = RoadSimpleCookedSlot {
            material_ref: StaticMeshMaterialRef {
                package_path: "/Game/Test/MI_Road".into(),
                asset_name: "MI_Road".into(),
                slot_name: "Road0".into(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
            v_scale: 1.0,
            diffuse_uri_key: "test_road".into(),
            road_blend_layer: None,
            surface_class: RoadSurfaceClass::GravelOrDirt,
        };
        let terrain_mat_ref = slot.material_ref.clone();
        let sm = build_two_section_terrain_tile_static_mesh(&TwoSectionTerrainMeshInput {
            tile: &tile,
            origin_cm: [0.0, 0.0, 0.0],
            package_path: "/Game/Test/SM_Tile",
            object_name: "SM_Tile",
            terrain_mat_ref: &terrain_mat_ref,
            road_slots: &[slot],
            tile_uv_bounds: ([0.0, 0.0, TILE_SIZE_M], [0.0, 0.0, 0.0]),
            section0_shoulder_tris: &conformed_shoulder,
            section1_tris: &sec1,
            section0_vertex_colors: None,
            section0_shoulder_vertex_colors: None,
            extra_section0_shoulders: &[],
        });
        let lod0 = &sm.lods[0];
        assert_eq!(lod0.sections.len(), 3);
        assert_eq!(lod0.sections[0].material_index, 0);
        assert!(lod0.sections[0].flags.cast_shadow());
        assert_eq!(lod0.sections[1].material_index, 0);
        assert!(!lod0.sections[1].flags.cast_shadow());
        assert_eq!(lod0.sections[2].material_index, 1);
        assert!(!lod0.sections[2].flags.cast_shadow());
        let seam_z = |sec: &ue_asset::static_mesh::StaticMeshSection| -> Vec<f32> {
            let range =
                sec.first_index as usize..(sec.first_index + sec.num_triangles * 3) as usize;
            lod0.indices[range]
                .iter()
                .map(|&idx| lod0.positions[idx as usize])
                .filter(|p| (p[1] + 600.0).abs() < 0.5)
                .map(|p| p[2] / 100.0)
                .collect()
        };
        let shoulder_inner_z = seam_z(&lod0.sections[1]);
        let road_outer_z = seam_z(&lod0.sections[2]);
        assert!(!shoulder_inner_z.is_empty() && !road_outer_z.is_empty());
        for &zr in &road_outer_z {
            assert!(
                shoulder_inner_z.iter().any(|&zs| (zr - zs).abs() < 1e-4),
                "Road outer Z {zr:.5} tore away from shoulder inner Z {shoulder_inner_z:?}"
            );
            assert!(
                (zr - 10.05).abs() < 1e-4,
                "Road outer Z must stay welded at 10.05 m (not dropped), got {zr:.5}"
            );
        }
    }

    #[test]
    fn curb_ribbon_matches_sidewalk_and_kerb_rejects_vertical_concrete_grid() {
        let mk_ribbon = |path: &str, positions: Vec<[f32; 3]>| ExtractedPrmAsset {
            virtual_path: path.to_string(),
            kind: PrmSourceKind::SplineSkinned,
            node_id: None,
            prm: PrmFile {
                sections: vec![wrcg_formats::prm::PrmSection {
                    transform: Mat4::IDENTITY,
                    lods: vec![wrcg_formats::prm::PrmLod {
                        lod_index: 0,
                        submeshes: vec![PrmSubmesh {
                            geom_index: 0,
                            material_index: 0,
                            positions,
                            normals: Vec::new(),
                            uv_raw: Vec::new(),
                            tangents_raw: Vec::new(),
                            colors_raw: Vec::new(),
                            wet_raw: Vec::new(),
                            indices: vec![0, 1, 2],
                        }],
                    }],
                }],
                materials: Vec::new(),
                phys_meshes: Vec::new(),
            },
            materials: Vec::new(),
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
        };
        let flat = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let vert = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 3.62]];
        let kerb = mk_ribbon("DATA:/ROADS/SS1_ROAD05_KERB.2080569025.PRM", flat.clone());
        let sidewalk = mk_ribbon("DATA:/ROADS/JP_SIDEWALK_01.PRM", flat.clone());
        let gutter = mk_ribbon("DATA:/ROADS/CANIVEAU_DRAIN_01.PRM", flat);
        let grid_wall = mk_ribbon("DATA:/ROADS/CONCRETE_GRID_CURVE_L.PRM", vert.clone());
        let vert_drain = mk_ribbon("DATA:/ROADS/DRAIN_WALL_01.PRM", vert);

        assert!((CURB_Z_BIAS_M - 0.012).abs() < 1e-6);
        assert!(is_spline_curb_ribbon(&kerb));
        assert!(is_spline_curb_ribbon(&sidewalk));
        assert!(is_spline_curb_ribbon(&gutter));
        assert!(!is_spline_curb_ribbon(&grid_wall));
        assert!(!is_spline_curb_ribbon(&vert_drain));
        assert_eq!(spline_ribbon_z_bias_m(&sidewalk, None), CURB_Z_BIAS_M);
        assert_eq!(
            collect_curb_footprint_tris(&[kerb, sidewalk, gutter, grid_wall, vert_drain]).len(),
            3
        );

        let mut ir = empty_test_stage_ir();
        let mk_asset = |psi: &str, max_z: f32| ExtractedPropAsset {
            psi_path: psi.into(),
            p3d_path: psi.replace(".PSI", ".P3D"),
            psi_bindings: BTreeMap::new(),
            psi_bindings_by_slot: BTreeMap::new(),
            materials_by_node: BTreeMap::new(),
            materials_by_pma: BTreeMap::new(),
            mesh_bbox_min: Vec3::new(-1.0, -0.5, 0.0),
            mesh_bbox_max: Vec3::new(1.0, 0.5, max_z),
            mesh_count: 1,
            phys_shapes: Vec::new(),
        };
        ir.prop_catalog.insert(
            "JP_SIDEWALK_01.PSI".into(),
            mk_asset("JP_SIDEWALK_01.PSI", 0.25),
        );
        ir.prop_catalog.insert(
            "CONCRETE_GRID_CURVE_L.PSI".into(),
            mk_asset("CONCRETE_GRID_CURVE_L.PSI", 3.62),
        );
        for (id, psi) in [(1, "JP_SIDEWALK_01.PSI"), (2, "CONCRETE_GRID_CURVE_L.PSI")] {
            ir.prop_instances.push(PlacedPropInstance {
                node_id: id,
                node_name: psi.into(),
                psi_path: psi.into(),
                p3d_path: Some(psi.replace(".PSI", ".P3D")),
                world_transform: Mat4::IDENTITY,
                materials: Vec::new(),
                max_visible_distance: None,
                is_static_baked: true,
                custom_color: None,
                is_water: false,
                simple_colliders: Vec::new(),
                has_triangle_mesh_collider: false,
            });
        }
        assert_eq!(collect_static_curb_footprint_tris(&ir).len(), 2);
    }

    #[test]
    fn tree_root_seating_sinks_downhill_perimeter_on_convex_ridge() {
        // 40-degree convex ridge peaking along x = 20 m at z = 10.0 m; drops symmetrically on both sides.
        let slope = 40.0f32.to_radians().tan();
        let ridge_z = |x: f32| 10.0 - (x - 20.0).abs() * slope;
        let xs = [18.0f32, 20.0, 22.0];
        let ys = [18.0f32, 20.0, 22.0];
        let mut pos = Vec::with_capacity(9);
        for &y in &ys {
            for &x in &xs {
                pos.push([x, y, ridge_z(x)]);
            }
        }
        let mut tris = Vec::new();
        for gy in 0..2u32 {
            for gx in 0..2u32 {
                let i = gy * 3 + gx;
                tris.push([i, i + 1, i + 4]);
                tris.push([i, i + 4, i + 3]);
            }
        }
        let sampler = TerrainSurfaceSampler::build(&pos, &tris, &vec![0u8; tris.len()]);
        let trunk_r = 0.50f32;
        let downhill_z = ridge_z(20.0 + trunk_r);
        let seated_cm = resolve_veg_placement_z_cm(&VegSeatQuery {
            sampler: Some(&sampler),
            wrcg_xy_m: [20.0, 20.0],
            fallback_z_m: 10.0,
            shift_z_m: 0.0,
            species: "native_flora:MESQUITE_01",
            raw_name: "Mesquite",
            asset_uri: Some("WIN32/VEG/MESQUITE_01.PSI"),
            is_grass: false,
            scale_xy: 1.0,
            preserve_authored_z: false,
        });
        let seated_m = (seated_cm / 100.0) as f32;
        assert!(
            seated_m <= downhill_z - 0.10,
            "tree base {seated_m:.3} m must sink below downhill perimeter {downhill_z:.3} m"
        );
        // Low woody desert shrub stays on -4 cm ground snap instead of deep tree root sink.
        let shrub_cm = resolve_veg_placement_z_cm(&VegSeatQuery {
            sampler: Some(&sampler),
            wrcg_xy_m: [20.0, 20.0],
            fallback_z_m: 10.0,
            shift_z_m: 0.0,
            species: "native_flora:GREENSHRUB_BIG",
            raw_name: "Azalea_p_05",
            asset_uri: Some("WIN32/VEG/GREENSHRUB_BIG.PSI"),
            is_grass: false,
            scale_xy: 1.0,
            preserve_authored_z: false,
        });
        assert!(((shrub_cm / 100.0) - 9.96).abs() < 0.01, "got {shrub_cm}");
    }

    fn empty_test_extracted_terrain(
        level: &str,
        vegetation_ground: Vec<PwsVegetationInstance>,
    ) -> ExtractedTerrain {
        ExtractedTerrain {
            level: level.into(),
            pws_path: format!("{level}.PWS"),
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
            vegetation_trees: Vec::new(),
            vegetation_ground,
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
        }
    }

    #[test]
    fn arid_woody_desert_shrubs_stay_woody_and_unstarved_by_260k_weed_tufts() {
        for (name, uri, expected) in [
            (
                "Azalea_p_05",
                Some("WIN32/VEG/GREENSHRUB_BIG.PSI"),
                "native_flora:GREENSHRUB_BIG",
            ),
            ("Sagebrush", Some("WIN32/VEG/SAGE.PSI"), "native_flora:SAGE"),
            ("Crapemyrtle", None, "shrub"),
            ("MYRTLE_03", None, "shrub"),
            ("Azalea_p_03", None, "shrub"),
        ] {
            assert_eq!(
                classify_pws_veg_species(name, uri, false, FoliageRegion::AridDesert),
                expected
            );
        }
        let route = vec![
            RoutePoint {
                s_m: 0.0,
                pos: DVec3::new(0.0, 0.0, 0.0),
            },
            RoutePoint {
                s_m: 1000.0,
                pos: DVec3::new(1000.0, 0.0, 0.0),
            },
        ];
        let z_filter = VegetationZFilter::from_stage(None, None, &route);
        let mk_inst = |type_index: u8, y_m: f32, x_m: f32| PwsVegetationInstance {
            type_index,
            is_section_d_tree: false,
            x_m,
            y_m,
            z_m: 0.0,
            yaw_deg: 0.0,
            scale: 1.0,
        };
        let mut veg_ground = Vec::with_capacity(262_000);
        for i in 0..260_000 {
            veg_ground.push(mk_inst(1, 20.0 + (i % 40) as f32, (i % 900) as f32));
        }
        for i in 0..1_000 {
            veg_ground.push(mk_inst(2, 55.0 + (i % 100) as f32, (i % 900) as f32));
            veg_ground.push(mk_inst(3, 130.0 + (i % 50) as f32, (i % 900) as f32));
        }
        let terrain = empty_test_extracted_terrain("MX", veg_ground);
        let mk_type = |index: u8, name: &str| PlmVegetationType {
            index,
            name: name.into(),
            min_scale: 0.5,
            max_scale: 1.5,
        };
        let veg_types = [
            mk_type(1, "Weed_Seed"),
            mk_type(2, "Azalea_p_05"),
            mk_type(3, "Sagebrush"),
        ];
        let uris = BTreeMap::from([
            (2u8, "WIN32/VEG/GREENSHRUB_BIG.PSI".into()),
            (3u8, "WIN32/VEG/SAGE.PSI".into()),
        ]);
        let (mut grouped, mut foliage) = (BTreeMap::new(), Vec::new());
        let out_uris = extract_vegetation_from_pws(
            &terrain,
            &veg_types,
            [0.0, 0.0, 0.0],
            &z_filter,
            &PwsGrassPlacement {
                region: FoliageRegion::AridDesert,
                surface_sampler: None,
                road_clearance: None,
                vegetation_asset_uris: Some(&uris),
                prop_obstacles: &[],
                inclined_wall_obbs: &[],
                terrain_layers: &[],
                is_gravel: false,
            },
            &mut grouped,
            &mut foliage,
        );
        assert!(out_uris.contains_key("native_flora:GREENSHRUB_BIG"));
        assert!(out_uris.contains_key("native_flora:SAGE"));
        let weeds: usize = grouped
            .iter()
            .filter(|((sp, _), _)| sp == ARID_TUFT_SPECIES)
            .map(|(_, v)| v.len())
            .sum();
        assert_eq!(weeds, MAX_VEG_TUFT_INSTANCES);
        assert_eq!(
            grouped
                .get(&("native_flora:GREENSHRUB_BIG".into(), 0))
                .map(Vec::len),
            Some(1_000)
        );
        assert_eq!(
            grouped.get(&("native_flora:SAGE".into(), 0)).map(Vec::len),
            Some(1_000)
        );
    }

    fn make_curb_spiked_road_rgba(w: usize, h: usize) -> (Vec<u8>, Vec<u8>) {
        let mut diffuse = vec![0u8; w * h * 4];
        let mut normal = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                let u = x as f32 / w as f32;
                let edge_spike = if (0.10..=0.90).contains(&u) {
                    128u8
                } else if u < 0.5 {
                    40u8
                } else {
                    215u8
                };
                diffuse[i..i + 4].copy_from_slice(&[92, 92, 95, 255]);
                normal[i..i + 4].copy_from_slice(&[edge_spike, 128, 255, 255]);
            }
        }
        (diffuse, normal)
    }

    fn assert_planar_road_textures(tex_road_dir: &Path) {
        for (name, fmt, srgb) in [
            ("T_WrcgJpTestRoadSimpleBPlanar", PixelFormat::Dxt1, true),
            ("T_WrcgJpTestRoadSimpleNPlanar", PixelFormat::Bc5, false),
            ("T_WrcgJpTestRoadSimpleLPlanar", PixelFormat::Dxt1, false),
        ] {
            let tex = Texture2DAsset::read_from_files(&tex_road_dir.join(format!("{name}.uasset")))
                .unwrap();
            assert_eq!(tex.pixel_format, fmt, "{name} format mismatch");
            assert_eq!(tex.srgb, srgb, "{name} srgb mismatch");
            assert!(tex.never_stream, "{name} must set NeverStream = true");
        }
    }

    fn test_planar_road_cook_input<'a>(
        pool: &'a rayon::ThreadPool,
        wrcg_fs: &'a WrcgFs,
        terrain: &'a ExtractedTerrain,
        tmp: &'a Path,
        donors: &'a DonorClonerPool,
    ) -> ExtractedTerrainCookInput<'a> {
        ExtractedTerrainCookInput {
            pool,
            wrcg_fs,
            terrain,
            prm_assets: &[],
            cliff_footprints: &[],
            static_curb_tris: &[],
            static_wall_tris: &[],
            static_tunnel_portal_tris: &[],
            terrain_layers: &[],
            terrain_tiling: 4.0,
            route: &[],
            shift_m: [0.0; 3],
            stage_name: "WrcgJpTest",
            env_dir: tmp,
            env_ue_base: "/Game/Environments/WrcgJpTest",
            donors,
            road_albedo: 1.0,
            road_tile_resolution: 256,
            tyre_marks: false,
            fallback_mat_pkg: "/Game/Test/MI_Fallback",
            fallback_mat_obj: "MI_Fallback",
        }
    }

    #[test]
    fn planar_road_simple_slot_emits_edge_free_textures_alongside_lane_slots() {
        let Some(repo_root) = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3) else {
            panic!("expected repo root three levels above acr-builder");
        };
        let donors = DonorClonerPool::open(repo_root);
        let tmp =
            std::env::temp_dir().join(format!("acr_builder_planar_road_{}", std::process::id()));
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let (tex_road_dir, mat_road_dir) = (
            tmp.join("Textures").join("Road"),
            tmp.join("Materials").join("Road"),
        );
        fs::create_dir_all(&tex_road_dir).unwrap();
        fs::create_dir_all(&mat_road_dir).unwrap();

        let (w, h) = (64usize, 64usize);
        let (diffuse, normal) = make_curb_spiked_road_rgba(w, h);
        let variant = crate::road_bake::RoadSimpleVariantRgba {
            width: w as u32,
            height: h as u32,
            diffuse_rgba: &diffuse,
            normal_rgba: Some((w as u32, h as u32, &normal)),
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let wrcg_fs = WrcgFs::new(tmp.clone(), tmp.clone());
        let terrain = empty_test_extracted_terrain("JP", Vec::new());
        let input = test_planar_road_cook_input(&pool, &wrcg_fs, &terrain, &tmp, &donors);
        let surface_textures = StageTerrainSurfaceTextures::default();
        let lane_uri = "DATA:/TEXTURES/RS_ASPHALT_01.PTX";
        let emit = |slot_idx: usize, is_planar_intersection: bool| {
            emit_single_road_simple_slot(&RoadSimpleSlotEmitInput {
                input: &input,
                pkgs: None,
                tex_road_dir: &tex_road_dir,
                mat_road_dir: &mat_road_dir,
                slot_idx,
                is_planar_intersection,
                diffuse_uri: lane_uri,
                ior_uri: None,
                tire_map_rgba: None,
                surface_class: RoadSurfaceClass::Tarmac,
                variant,
                surface_textures: &surface_textures,
                terrain_mean_linear_rgb: None,
                roadside_mean_linear_rgb: None,
            })
            .unwrap()
            .map(|c| c.slot)
        };
        let (lane0, planar) = (emit(0, false), emit(1, true));
        assert_planar_road_textures(&tex_road_dir);
        if let (Some(lane0), Some(planar)) = (lane0, planar) {
            assert_eq!(lane0.material_ref.asset_name, "MI_WrcgJpTestRoadSimple");
            assert_eq!(
                planar.material_ref.asset_name,
                "MI_WrcgJpTestRoadSimplePlanar"
            );
            assert_eq!(planar.diffuse_uri_key, "");
            let slots = [lane0.clone(), planar];
            assert_eq!(
                match_road_simple_slot(Some(lane_uri), &slots).map(|s| &s.material_ref.asset_name),
                Some(&lane0.material_ref.asset_name)
            );
            let (sec1_base, _) = build_welded_sec1_and_shoulder();
            let mut sec1 = sec1_base.to_vec();
            let mut planar_tri = sec1[0];
            planar_tri.material_slot = 1;
            sec1.push(planar_tri);
            let tile = TerrainTile {
                tile_x: 0,
                tile_y: 0,
                positions_cm: vec![[0.0, 0.0, 987.0], [100.0, 0.0, 987.0], [0.0, -100.0, 987.0]],
                normals: vec![[0.0, 0.0, 1.0]; 3],
                indices: vec![0, 1, 2],
            };
            let sm = build_two_section_terrain_tile_static_mesh(&TwoSectionTerrainMeshInput {
                tile: &tile,
                origin_cm: [0.0; 3],
                package_path: "/Game/Test/SM_PlanarTile",
                object_name: "SM_PlanarTile",
                terrain_mat_ref: &lane0.material_ref,
                road_slots: &slots,
                tile_uv_bounds: ([0.0, 0.0, TILE_SIZE_M], [0.0; 3]),
                section0_shoulder_tris: &[],
                section1_tris: &sec1,
                section0_vertex_colors: None,
                section0_shoulder_vertex_colors: None,
                extra_section0_shoulders: &[],
            });
            assert_eq!(sm.lods[0].sections.len(), 3);
            assert!(
                sm.material_imports
                    .iter()
                    .any(|m| m.asset_name == "MI_WrcgJpTestRoadSimplePlanar")
            );
        }
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn decode_road_texture_rgba8(path: &Path, fmt: PtxFormat) -> Vec<u8> {
        let tex = Texture2DAsset::read_from_files(path).unwrap();
        decode_surface_rgba8(fmt, tex.size_x as u32, tex.size_y as u32, &tex.mips[0].data).unwrap()
    }

    fn assert_snow_terrain_mic_roundtrip(
        donors: &DonorClonerPool,
        input: &ExtractedTerrainCookInput<'_>,
        mat_terrain: &Path,
        flat_normal: &(String, String),
    ) {
        let mi_terr = mat_terrain.join("MI_WrcgSeTestTerrain_0_0.uasset");
        let terr_req = TextureCloneRequest {
            target_package_path: format!(
                "{}/Materials/Terrain/MI_WrcgSeTestTerrain_0_0",
                input.env_ue_base
            ),
            target_object_name: "MI_WrcgSeTestTerrain_0_0".to_string(),
            global_normal_texture: Some(flat_normal.clone()),
            detail_normal: Some(flat_normal.clone()),
            detail_normal_tiling: Some(TILE_SIZE_M / TERRAIN_DETAIL_REPEAT_M),
            detail_normal_strength: Some(terrain_detail_normal_strength(true)),
            specular: Some(terrain_section0_specular(RoadSurfaceClass::Snow)),
            global_color_intensity: Some(crate::road_bake::TERRAIN_GLOBAL_COLOR_INTENSITY),
            ..Default::default()
        };
        assert!(
            donors
                .clone_and_write(DonorArchetype::TintedOpaque, &terr_req, &mi_terr)
                .unwrap()
        );
        let terr_params = ue_asset::material::MaterialInstanceCloner::open_donor(&mi_terr)
            .unwrap()
            .inspect_parameters();
        match terr_params.get("Simple_Normal_Texture_Global") {
            Some(ue_asset::material::MaterialParamValue::Texture { object_name, .. }) => {
                assert_eq!(object_name, &flat_normal.1);
            }
            other => panic!("expected flat global normal texture, got {other:?}"),
        }
        match terr_params.get("DetailNormalStrength") {
            Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) => {
                assert!((*value - 0.28).abs() < 1e-4, "expected 0.28, got {value}");
            }
            other => panic!("expected DetailNormalStrength=0.28, got {other:?}"),
        }
        match terr_params.get("Specular") {
            Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) => {
                assert!((*value - 0.14).abs() < 1e-4, "expected 0.14, got {value}");
            }
            other => panic!("expected Specular=0.14, got {other:?}"),
        }
        match terr_params.get("Global_ColorIntensity") {
            Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) => {
                let expected = crate::road_bake::TERRAIN_GLOBAL_COLOR_INTENSITY;
                assert!(
                    (*value - expected).abs() < 1e-4,
                    "expected {expected}, got {value}"
                );
            }
            other => panic!("expected Global_ColorIntensity scalar, got {other:?}"),
        }
    }

    fn assert_gravel_road_simple_mic_roundtrip(
        input: &ExtractedTerrainCookInput<'_>,
        tex_road: &Path,
        mat_road: &Path,
        flat_normal: (String, String),
    ) {
        let (w, h) = (32u32, 32u32);
        let diffuse = [148u8, 122, 92, 255].repeat((w * h) as usize);
        // Unit-length noisy tangent normal (`|nx - 128| == 54`) tests single-pass progressive
        // `18.0 + (mean - 18.0) * 0.10` attenuation (target `21.6`, quantized `~22.0`, not
        // double-attenuated `~18.4` or legacy `0.65x` `~35.1`).
        let normal: Vec<u8> = (0..(w * h))
            .flat_map(|i| {
                if (i & 1) == 0 {
                    [182u8, 128, 243, 255]
                } else {
                    [74, 128, 243, 255]
                }
            })
            .collect();
        let variant = crate::road_bake::RoadSimpleVariantRgba {
            width: w,
            height: h,
            diffuse_rgba: &diffuse,
            normal_rgba: Some((w, h, &normal)),
        };
        let surf_tex = StageTerrainSurfaceTextures {
            flat_normal: Some(flat_normal),
            ..Default::default()
        };
        let slot = emit_single_road_simple_slot(&RoadSimpleSlotEmitInput {
            input,
            pkgs: None,
            tex_road_dir: tex_road,
            mat_road_dir: mat_road,
            slot_idx: 0,
            is_planar_intersection: false,
            diffuse_uri: "DATA:/ROADS/RS_GRAVEL_01.PTX",
            ior_uri: None,
            tire_map_rgba: None,
            surface_class: RoadSurfaceClass::GravelOrDirt,
            variant,
            surface_textures: &surf_tex,
            terrain_mean_linear_rgb: None,
            roadside_mean_linear_rgb: None,
        })
        .unwrap()
        .expect("gravel RoadSimple slot")
        .slot;
        let road_cloner = ue_asset::material::MaterialInstanceCloner::open_donor(
            &mat_road.join(format!("{}.uasset", slot.material_ref.asset_name)),
        )
        .unwrap();
        let road_params = road_cloner.inspect_parameters();
        assert!(
            slot.road_blend_layer.is_none(),
            "gravel RoadSimple slot must not emit Material4 RoadBlend"
        );
        if input.donors.has_masked_road() {
            assert_eq!(
                road_cloner.parent_material().map(|(_, p)| p).as_deref(),
                Some("M_MasterMaskedSurfaces")
            );
            match road_params.get("Texture Color/Opacity") {
                Some(ue_asset::material::MaterialParamValue::Texture { object_name, .. }) => {
                    assert_eq!(object_name, "T_WrcgSeTestRoadSimpleB");
                }
                other => panic!("expected Texture Color/Opacity, got {other:?}"),
            }
            match road_params.get("Tiling") {
                Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) => {
                    assert!(
                        (*value - 1.0).abs() < 1e-4,
                        "expected Tiling=1.0, got {value}"
                    );
                }
                other => panic!("expected Tiling=1.0, got {other:?}"),
            }
        } else {
            match road_params.get("Specular") {
                Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) => {
                    assert!((*value - 0.08).abs() < 1e-4, "expected 0.08, got {value}");
                }
                other => panic!("expected Specular=0.08, got {other:?}"),
            }
        }
        assert_gravel_road_simple_textures(tex_road);
    }

    fn assert_gravel_road_simple_textures(tex_road: &Path) {
        let l_rgba = decode_road_texture_rgba8(
            &tex_road.join("T_WrcgSeTestRoadSimpleL.uasset"),
            PtxFormat::Bc1,
        );
        assert!(
            l_rgba[1] >= 237,
            "expected gravel ORM roughness >= 237, got {}",
            l_rgba[1]
        );
        let b_asset =
            Texture2DAsset::read_from_files(&tex_road.join("T_WrcgSeTestRoadSimpleB.uasset"))
                .unwrap();
        assert_eq!(b_asset.pixel_format, PixelFormat::Dxt5);
        assert!(b_asset.srgb);
        let b_rgba = decode_road_texture_rgba8(
            &tex_road.join("T_WrcgSeTestRoadSimpleB.uasset"),
            PtxFormat::Bc3,
        );
        let bw = b_asset.size_x as usize;
        let bh = b_asset.size_y as usize;
        let mut inner_luma_sum = 0.0f32;
        let mut inner_count = 0u32;
        for y in 0..bh {
            for x in 0..bw {
                let p = &b_rgba[(y * bw + x) * 4..][..4];
                if x < 2 || x + 2 >= bw {
                    assert_eq!(p[3], 0, "outer gravel edge ({x},{y}) must have alpha=0");
                }
                let u = (x as f32 + 0.5) / bw as f32;
                if (0.15..=0.85).contains(&u) {
                    assert_eq!(p[3], 255, "inner gravel track ({x},{y}) must stay opaque");
                    inner_luma_sum += linear_luma(
                        srgb_to_linear(f32::from(p[0]) / 255.0),
                        srgb_to_linear(f32::from(p[1]) / 255.0),
                        srgb_to_linear(f32::from(p[2]) / 255.0),
                    );
                    inner_count += 1;
                }
            }
        }
        let b_luma = inner_luma_sum / inner_count.max(1) as f32;
        // Authored gravel [148, 122, 92] (linear luma ~0.21 > 0.175) tames softly toward 0.160
        // (matching `M_ServiceParkTerrain` dry gravel verges; BC3 round-trip lands ~0.156).
        assert!(
            (0.15..=0.17).contains(&b_luma),
            "expected tamed gravel RoadSimpleB luma in [0.15, 0.17], got {b_luma:.4}"
        );
        let n_rgba = decode_road_texture_rgba8(
            &tex_road.join("T_WrcgSeTestRoadSimpleN.uasset"),
            PtxFormat::Bc5Unorm,
        );
        let n_dev = mean_abs_normal_x_dev(&n_rgba);
        let expected_dev = 18.0 + (54.0 - 18.0) * 0.10;
        assert!(
            (n_dev - expected_dev).abs() <= 1.0,
            "expected single-pass progressively attenuated gravel normal dev ~{expected_dev:.2}, got {n_dev:.2}"
        );
    }

    #[test]
    fn terrain_and_gravel_road_mics_roundtrip_flat_global_normal_snow_strength_and_matte_specular()
    {
        let Some(repo_root) = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3) else {
            panic!("expected repo root three levels above acr-builder");
        };
        let donors = DonorClonerPool::open(repo_root);
        if !donors.has_any() {
            return;
        }
        let tmp =
            std::env::temp_dir().join(format!("acr_builder_iter8_pbr_{}", std::process::id()));
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let (tex_terrain, mat_terrain, tex_road, mat_road) = (
            tmp.join("Textures").join("Terrain"),
            tmp.join("Materials").join("Terrain"),
            tmp.join("Textures").join("Road"),
            tmp.join("Materials").join("Road"),
        );
        for dir in [&tex_terrain, &mat_terrain, &tex_road, &mat_road] {
            fs::create_dir_all(dir).unwrap();
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let wrcg_fs = WrcgFs::new(tmp.clone(), tmp.clone());
        let terrain = empty_test_extracted_terrain("SE", Vec::new());
        let mut input = test_planar_road_cook_input(&pool, &wrcg_fs, &terrain, &tmp, &donors);
        input.stage_name = "WrcgSeTest";
        let flat_normal =
            emit_shared_terrain_flat_normal(input.stage_name, input.env_ue_base, &tex_terrain)
                .unwrap();

        // 1. Snow terrain MIC overrides Simple_Normal_Texture_Global = flat_normal and DetailNormalStrength = 0.28.
        assert_snow_terrain_mic_roundtrip(&donors, &input, &mat_terrain, &flat_normal);
        // 2. Gravel RoadSimple MIC sets Specular=0.08, Roughness>=0.93, tamed luma (~0.160), single-pass progressively attenuated N (~21.6).
        assert_gravel_road_simple_mic_roundtrip(&input, &tex_road, &mat_road, flat_normal);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn terrain_section0_specular_and_orm_clamp_enforce_matte_bounds() {
        assert!((terrain_section0_specular(RoadSurfaceClass::GravelOrDirt) - 0.06).abs() < 1e-6);
        assert!((terrain_section0_specular(RoadSurfaceClass::Tarmac) - 0.12).abs() < 1e-6);
        assert!((terrain_section0_specular(RoadSurfaceClass::Snow) - 0.14).abs() < 1e-6);

        let mk_layer = |name: &str, physmat: &str| PlmTerrainLayer {
            index: 1,
            name: name.to_string(),
            diffuse_map: None,
            normal_map: None,
            physics_material: Some(physmat.to_string()),
            tint_rgba: [1.0; 4],
            roughness: 0.9,
            specular: 0.5,
        };
        let grass = mk_layer("SAVANNA_GRASS", "Grass");
        let rock = mk_layer("CLIFF_FACE", "Rock");
        let asphalt = mk_layer("OLD_ASPHALT", "Asphalt");
        let snow_rock = mk_layer("SNOW_ROCK", "Snow");

        assert_eq!(
            terrain_tile_orm_roughness_min(Some(&grass), RoadSurfaceClass::Tarmac),
            TERRAIN_ORM_ROUGH_MIN_SOFT
        );
        assert_eq!(
            terrain_tile_orm_roughness_min(Some(&grass), RoadSurfaceClass::GravelOrDirt),
            TERRAIN_GRAVEL_ORM_ROUGH_MIN_SOFT
        );
        assert_eq!(
            terrain_tile_orm_roughness_min(Some(&rock), RoadSurfaceClass::GravelOrDirt),
            TERRAIN_GRAVEL_ORM_ROUGH_MIN_HARD
        );
        assert_eq!(
            terrain_tile_orm_roughness_min(Some(&asphalt), RoadSurfaceClass::GravelOrDirt),
            TERRAIN_GRAVEL_ORM_ROUGH_MIN_HARD
        );
        assert_eq!(
            terrain_tile_orm_roughness_min(Some(&rock), RoadSurfaceClass::Tarmac),
            TERRAIN_ORM_ROUGH_MIN_HARD
        );
        assert_eq!(
            terrain_tile_orm_roughness_min(Some(&snow_rock), RoadSurfaceClass::Tarmac),
            TERRAIN_ORM_ROUGH_MIN_SOFT
        );
        assert_eq!(
            terrain_tile_orm_roughness_min(None, RoadSurfaceClass::GravelOrDirt),
            TERRAIN_GRAVEL_ORM_ROUGH_MIN_SOFT
        );
        assert_eq!(
            terrain_tile_orm_roughness_min(None, RoadSurfaceClass::Snow),
            TERRAIN_ORM_ROUGH_MIN_SOFT
        );
        assert_eq!(
            terrain_tile_orm_roughness_min(None, RoadSurfaceClass::Tarmac),
            TERRAIN_ORM_ROUGH_MIN_HARD
        );

        let mut soft_orm = [170u8, 120, 99, 0, 238, 255, 42, 128];
        clamp_terrain_orm_rgba8(&mut soft_orm, TERRAIN_ORM_ROUGH_MIN_SOFT);
        assert_eq!(soft_orm, [170, 215, 0, 255, 238, 252, 0, 255]);

        let mut hard_orm = [182u8, 150, 77, 10, 210, 220, 0, 200];
        clamp_terrain_orm_rgba8(&mut hard_orm, TERRAIN_ORM_ROUGH_MIN_HARD);
        assert_eq!(hard_orm, [182, 195, 0, 255, 210, 220, 0, 255]);
    }

    fn assert_tile_mic_orm_and_specular(
        mat_terrain: &Path,
        asset_name: &str,
        expected_orm: &str,
        expected_specular: f32,
    ) {
        let params = ue_asset::material::MaterialInstanceCloner::open_donor(
            &mat_terrain.join(format!("{asset_name}.uasset")),
        )
        .unwrap()
        .inspect_parameters();
        match params.get("Simple_OcclRoughMet_Texture") {
            Some(ue_asset::material::MaterialParamValue::Texture { object_name, .. }) => {
                assert_eq!(object_name, expected_orm);
            }
            other => panic!("expected ORM texture {expected_orm}, got {other:?}"),
        }
        match params.get("Specular") {
            Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) => {
                assert!(
                    (*value - expected_specular).abs() < 1e-4,
                    "expected Specular={expected_specular}, got {value}"
                );
            }
            other => panic!("expected Specular={expected_specular}, got {other:?}"),
        }
    }

    fn assert_linear_bc1_orm_tex(path: &Path, expected_dim: u32, min_rough: u8) {
        let tex = Texture2DAsset::read_from_files(path).unwrap();
        assert_eq!(tex.pixel_format, PixelFormat::Dxt1);
        assert!(!tex.srgb);
        assert_eq!(tex.size_x, expected_dim as i32);
        assert_eq!(tex.size_y, expected_dim as i32);
        let rgba = decode_road_texture_rgba8(path, PtxFormat::Bc1);
        assert!(rgba[1] >= min_rough);
        assert_eq!(rgba[2], 0);
    }

    #[test]
    fn bake_terrain_tile_material_binds_per_tile_orm_on_near_tiles_and_shared_on_far() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("expected repo root three levels above acr-builder");
        let donors = DonorClonerPool::open(repo_root);
        if !donors.has_any() {
            return;
        }
        let tmp =
            std::env::temp_dir().join(format!("acr_builder_iter9_orm_{}", std::process::id()));
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let (tex_terrain, mat_terrain) = (
            tmp.join("Textures").join("Terrain"),
            tmp.join("Materials").join("Terrain"),
        );
        fs::create_dir_all(&tex_terrain).unwrap();
        fs::create_dir_all(&mat_terrain).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let wrcg_fs = WrcgFs::new(tmp.clone(), tmp.clone());
        let terrain = empty_test_extracted_terrain("KE", Vec::new());
        let mut input = test_planar_road_cook_input(&pool, &wrcg_fs, &terrain, &tmp, &donors);
        input.stage_name = "WrcgKeTest";
        let shared_orm =
            emit_shared_terrain_matte_orm(input.stage_name, input.env_ue_base, &tex_terrain)
                .unwrap();
        let flat_normal =
            emit_shared_terrain_flat_normal(input.stage_name, input.env_ue_base, &tex_terrain)
                .unwrap();
        let road_scene =
            RoadBakeScene::default().with_surface_class(RoadSurfaceClass::GravelOrDirt);
        let tile_resolutions = HashMap::from([((0, 0), 512u32), ((1, 0), 256u32)]);
        let (tile_dominant_layers, detail_normals_by_layer) = (HashMap::new(), BTreeMap::new());
        let (layer_textures, layer_normals) = (BTreeMap::new(), BTreeMap::new());
        let fallback_ref = StaticMeshMaterialRef {
            package_path: input.fallback_mat_pkg.to_string(),
            asset_name: input.fallback_mat_obj.to_string(),
            slot_name: "TerrainMat".to_string(),
            class_name: MaterialImportClass::MaterialInstanceConstant,
        };
        let (albedo_counter, mat_counter) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let ctx = TerrainTileBakeCtx {
            input: &input,
            road_scene: &road_scene,
            road_tris: &[],
            wall_curb_grid: None,
            hairpin_gap_masks: &HashMap::new(),
            service_park_terrain: None,
            tile_resolutions: &tile_resolutions,
            tile_dominant_layers: &tile_dominant_layers,
            detail_normals_by_layer: &detail_normals_by_layer,
            matte_orm: Some(&shared_orm),
            detail_normal_pair: None,
            flat_normal: Some(&flat_normal),
            is_snow: false,
            road_simple_slots: &[],
            road_simple_slot_lumas: &[],
            world_paving_overlay: None,
            global_color_intensity: crate::road_bake::TERRAIN_GLOBAL_COLOR_INTENSITY,
            layer_textures: &layer_textures,
            layer_normals: &layer_normals,
            meshes_dir: &tmp,
            tex_terrain_dir: &tex_terrain,
            mat_terrain_dir: &mat_terrain,
            fallback_ref: &fallback_ref,
            albedo_counter: &albedo_counter,
            mat_counter: &mat_counter,
        };
        assert_near_and_far_terrain_orm_tiles(&ctx, &tex_terrain, &mat_terrain, &shared_orm.1);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_near_and_far_terrain_orm_tiles(
        ctx: &TerrainTileBakeCtx<'_>,
        tex_terrain: &Path,
        mat_terrain: &Path,
        shared_orm_name: &str,
    ) {
        let mk_tile = |tx: i32, ty: i32| TerrainTile {
            tile_x: tx,
            tile_y: ty,
            positions_cm: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
        };
        // Near/mid tile (dim = 512) writes a dedicated linear 256x256 BC1 ORM texture and Specular=0.06.
        let near_mat =
            bake_terrain_tile_material(&mk_tile(0, 0), "P0", "P0", [0.0, 0.0, TILE_SIZE_M], ctx)
                .unwrap();
        assert_linear_bc1_orm_tex(
            &tex_terrain.join("T_WrcgKeTestTerrainL_P0_P0.uasset"),
            TERRAIN_ORM_MAX_DIM,
            TERRAIN_GRAVEL_ORM_ROUGH_MIN_SOFT,
        );
        assert_tile_mic_orm_and_specular(
            mat_terrain,
            &near_mat.asset_name,
            "T_WrcgKeTestTerrainL_P0_P0",
            0.06,
        );
        // Far low-res tile (dim = 256) reuses the shared matte ORM texture instead of baking a duplicate.
        let far_mat = bake_terrain_tile_material(
            &mk_tile(1, 0),
            "P1",
            "P0",
            [TILE_SIZE_M, 0.0, TILE_SIZE_M],
            ctx,
        )
        .unwrap();
        assert!(
            !tex_terrain
                .join("T_WrcgKeTestTerrainL_P1_P0.uasset")
                .exists()
        );
        assert_tile_mic_orm_and_specular(mat_terrain, &far_mat.asset_name, shared_orm_name, 0.06);
    }

    #[test]
    fn collect_tunnel_footprint_tris_includes_all_prm_kinds_with_tunnel_name() {
        let mk = |kind: PrmSourceKind, vpath: &str| {
            let mut asset = ExtractedPrmAsset {
                virtual_path: vpath.to_string(),
                kind,
                node_id: None,
                prm: PrmFile {
                    sections: Vec::new(),
                    materials: Vec::new(),
                    phys_meshes: Vec::new(),
                },
                materials: Vec::new(),
                phys_triangle_count: 0,
                surface_tokens: Vec::new(),
            };
            asset.prm.sections.push(wrcg_formats::prm::PrmSection {
                transform: Mat4::IDENTITY,
                lods: vec![wrcg_formats::prm::PrmLod {
                    lod_index: 0,
                    submeshes: vec![PrmSubmesh {
                        geom_index: 0,
                        material_index: 0,
                        positions: vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 4.0, 0.0]],
                        normals: vec![[0.0, 0.0, 1.0]; 3],
                        uv_raw: Vec::new(),
                        tangents_raw: Vec::new(),
                        colors_raw: Vec::new(),
                        wet_raw: Vec::new(),
                        indices: vec![0, 1, 2],
                    }],
                }],
            });
            asset
        };
        let assets = vec![
            mk(
                PrmSourceKind::SplineSkinned,
                "DATA:/TRACKS/FR_TUNNEL_01.PRM",
            ),
            mk(PrmSourceKind::Road, "DATA:/ROADS/TUNNEL_DECK_02.PRM"),
            mk(
                PrmSourceKind::Intersection,
                "DATA:/ROADS/IT_TUNNEL_01_START.PRM",
            ),
            mk(PrmSourceKind::Road, "DATA:/ROADS/SS1_ROAD01.PRM"),
        ];
        assert_eq!(collect_tunnel_footprint_tris(&assets).len(), 3);
    }

    #[test]
    fn collect_static_tunnel_portal_tris_emits_top_and_bottom_world_quads() {
        let mut ir = empty_test_stage_ir();
        let portal_path = "DATA:/PROPS/IT_TUNNEL_01_START.PSI".to_string();
        let light_path = "DATA:/PROPS/TUNNEL_01_LIGHT.PSI".to_string();
        let start_sign_path = "DATA:/PROPS/ROAD_START_SIGN.PSI".to_string();
        let mk_asset = |vpath: &str, bmin: Vec3, bmax: Vec3| ExtractedPropAsset {
            psi_path: vpath.to_string(),
            p3d_path: vpath.replace(".PSI", ".P3D"),
            psi_bindings: BTreeMap::new(),
            psi_bindings_by_slot: BTreeMap::new(),
            materials_by_node: BTreeMap::new(),
            materials_by_pma: BTreeMap::new(),
            mesh_bbox_min: bmin,
            mesh_bbox_max: bmax,
            mesh_count: 1,
            phys_shapes: Vec::new(),
        };
        ir.prop_catalog.insert(
            portal_path.clone(),
            mk_asset(
                &portal_path,
                Vec3::new(-4.0, -2.0, 0.0),
                Vec3::new(4.0, 2.0, 6.0),
            ),
        );
        ir.prop_catalog.insert(
            light_path.clone(),
            mk_asset(
                &light_path,
                Vec3::new(-0.5, -0.5, 0.0),
                Vec3::new(0.5, 0.5, 0.5),
            ),
        );
        ir.prop_catalog.insert(
            start_sign_path.clone(),
            mk_asset(
                &start_sign_path,
                Vec3::new(-1.0, -0.5, 0.0),
                Vec3::new(1.0, 0.5, 2.0),
            ),
        );
        let mk_inst = |node_id: u32, name: &str, path: &str, pos: Vec3| PlacedPropInstance {
            node_id,
            node_name: name.to_string(),
            psi_path: path.to_string(),
            p3d_path: Some(path.replace(".PSI", ".P3D")),
            world_transform: Mat4::from_translation(pos),
            materials: Vec::new(),
            simple_colliders: Vec::new(),
            has_triangle_mesh_collider: false,
            max_visible_distance: None,
            is_static_baked: true,
            custom_color: None,
            is_water: false,
        };
        ir.prop_instances.push(mk_inst(
            1,
            "IT_TUNNEL_01_START_01",
            &portal_path,
            Vec3::new(100.0, 50.0, 10.0),
        ));
        ir.prop_instances.push(mk_inst(
            2,
            "TUNNEL_01_LIGHT_01",
            &light_path,
            Vec3::new(100.0, 50.0, 15.0),
        ));
        ir.prop_instances.push(mk_inst(
            3,
            "ROAD_START_SIGN_01",
            &start_sign_path,
            Vec3::new(120.0, 50.0, 10.0),
        ));

        let tris = collect_static_tunnel_portal_tris(&ir);
        assert_eq!(tris.len(), 4, "expected bottom + top quads (4 tris)");
        let (mut min_z, mut max_z) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        for (a, b, c) in tris {
            for p in [a, b, c] {
                min_x = min_x.min(p[0]);
                max_x = max_x.max(p[0]);
                min_z = min_z.min(p[2]);
                max_z = max_z.max(p[2]);
            }
        }
        assert!((min_x - 96.0).abs() < 1e-4 && (max_x - 104.0).abs() < 1e-4);
        assert!((min_z - 10.0).abs() < 1e-4 && (max_z - 16.0).abs() < 1e-4);
    }

    #[test]
    fn sharpen_houdini_foliage_alpha_clips_mesquite_halo_boosts_azale_and_skips_binary() {
        // MESQUITE-style soft feather mask: mid-band a[85..127] >= 4%, opaque leaflets >= 144.
        let mut mesquite = Vec::with_capacity(20 * 4);
        for a in [
            0u8, 0, 85, 100, 112, 128, 144, 200, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
            255, 255,
        ] {
            mesquite.extend_from_slice(&[80, 90, 50, a]);
        }
        assert!(sharpen_houdini_foliage_alpha(&mut mesquite));
        let alpha_at = |buf: &[u8], i: usize| buf[i * 4 + 3];
        assert_eq!(alpha_at(&mesquite, 2), 0, "a=85 halo must clip to 0");
        assert_eq!(alpha_at(&mesquite, 3), 0, "a=100 halo must clip to 0");
        assert_eq!(alpha_at(&mesquite, 4), 0, "a=112 edge must clip to 0");
        assert_eq!(
            alpha_at(&mesquite, 6),
            255,
            "a=144 leaflet must be solid 255"
        );
        assert_eq!(
            alpha_at(&mesquite, 7),
            255,
            "a=200 leaflet must be solid 255"
        );

        // AZALE-style ultra-soft flower mask with p95 == 135: petals boost to 255, bg stays 0.
        let mut azale = Vec::with_capacity(20 * 4);
        for i in 0..20 {
            let a = if i < 2 {
                0
            } else if i < 5 {
                60
            } else {
                135
            };
            azale.extend_from_slice(&[180, 60, 90, a]);
        }
        assert!(sharpen_houdini_foliage_alpha(&mut azale));
        assert_eq!(alpha_at(&azale, 0), 0);
        assert_eq!(alpha_at(&azale, 4), 0, "a=60 background must clip to 0");
        assert_eq!(alpha_at(&azale, 19), 255, "a=135 petal must hit solid 255");

        // Already-binary stock cutout mask must remain untouched.
        let mut binary = [
            40u8, 80, 30, 0, 40, 80, 30, 255, 40, 80, 30, 0, 40, 80, 30, 255,
        ];
        let orig = binary;
        assert!(!sharpen_houdini_foliage_alpha(&mut binary));
        assert_eq!(binary, orig);
    }

    #[test]
    fn classify_pws_veg_species_keeps_azalea_patch_hazel_and_catkins_as_shrubs() {
        for (name, uri, expected) in [
            ("Azalea_Patch", None, "shrub"),
            (
                "Azalea_Patch",
                Some("DATA:/VEG/AZALEA_PATCH.PSI"),
                "native_flora:AZALEA_PATCH",
            ),
            ("Hazel", None, "shrub"),
            ("Catkins", None, "shrub"),
            ("Rosemary_01", None, "shrub"),
            ("Bramble_Dense", None, "shrub"),
            ("Fern_Cluster", None, "shrub"),
        ] {
            let sp = classify_pws_veg_species(name, uri, true, FoliageRegion::CentralEurope);
            assert_eq!(
                sp, expected,
                "{name} ({uri:?}) with is_section_d_tree=true must stay {expected} (not oak), got {sp}"
            );
        }
        assert_eq!(
            classify_pws_veg_species("Oak_01", None, true, FoliageRegion::CentralEurope),
            "oak"
        );
        assert_eq!(
            classify_pws_veg_species("Pine_01", None, true, FoliageRegion::CentralEurope),
            "pine"
        );
        // `TREE/HAZEL/HAZEL_02.PSI` cooks natively (`native_flora:HAZEL_02`) instead of falling back
        // to stock `SM_Blackmaple06` (`ee_05`), while non-override `/TREE/` assets keep tree routing.
        assert_eq!(
            classify_pws_veg_species(
                "Hazel_02",
                Some("DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/HAZEL/HAZEL_02.PSI"),
                true,
                FoliageRegion::CentralEurope
            ),
            "native_flora:HAZEL_02"
        );
        assert_eq!(
            classify_pws_veg_species(
                "TREE",
                Some(r"DATA:\GRAPH\VEGETATIONS_HOUDINI\TREE\EUROPEANASPEN\TREE.PSI"),
                true,
                FoliageRegion::TemperateRainforest
            ),
            "oak"
        );
        // Tile-trailer `/TREE/` records (`is_section_d_tree = false`) keep tree classification
        // instead of being demoted to `SM_Boxthorn01` shrubs (`fr_01` `type=6`).
        assert_eq!(
            classify_pws_veg_species(
                "Hazel_02",
                Some("DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/HAZEL/HAZEL_02.PSI"),
                false,
                FoliageRegion::CentralEurope
            ),
            "native_flora:HAZEL_02"
        );
        assert_eq!(
            classify_pws_veg_species(
                "Fern_02",
                Some("DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/MAPLE/MAPLE_02.PSI"),
                false,
                FoliageRegion::CentralEurope
            ),
            "oak"
        );
    }

    #[test]
    fn building_obstacle_blocks_tall_tree_while_low_boulder_keeps_tree() {
        let house = PropObstacleObb {
            center_xy_m: [10.0, 10.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [4.0, 3.0],
            min_z_m: 9.8,
            max_z_m: 16.0,
            is_building: true,
        };
        let boulder = PropObstacleObb {
            center_xy_m: [30.0, 10.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [2.0, 2.0],
            min_z_m: 9.8,
            max_z_m: 10.4,
            is_building: false,
        };
        let cliff = PropObstacleObb {
            center_xy_m: [60.0, 10.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [6.0, 6.0],
            min_z_m: 5.0,
            max_z_m: 20.0,
            is_building: false,
        };
        let thin_cliff_wall = PropObstacleObb {
            center_xy_m: [90.0, 10.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [2.61, 11.675],
            min_z_m: 5.0,
            max_z_m: 13.0,
            is_building: false,
        };
        let obstacles = [house, boulder, cliff, thin_cliff_wall];
        let grid = PwsPropObstacleGrid::build(&obstacles);
        assert!(grid.blocks_tall_tree(10.0, 10.0, 10.0));
        assert!(!grid.blocks_tall_tree(30.0, 10.0, 10.0));
        assert!(grid.blocks_ground_veg(30.0, 10.0, 10.0));
        assert!(
            !grid.blocks_tall_tree(60.0, 10.0, 10.0),
            "non-building cliff must never block tall trees"
        );
        assert!(
            !grid.blocks_ground_veg(60.0, 10.0, 10.0),
            "massive non-building cliff (span >= 8 m) must not wipe out ditch grass"
        );
        assert!(
            !grid.blocks_ground_veg(90.0, 10.0, 10.0),
            "thin 23.35 m x 5.22 m cliff wall (max_span >= 8 m) must not wipe out roadside groundcover"
        );
    }

    #[test]
    fn weedgrass_psi_and_native_beech_classify_correctly() {
        for name in ["Grass_Bush", "GrassBush", "Bush_04"] {
            assert_eq!(
                classify_pws_veg_species(
                    name,
                    Some("WIN32/GRAPH/VEG/BUSH/WEEDGRASS_01.PSI"),
                    false,
                    FoliageRegion::Mediterranean,
                ),
                "grass",
                "{name} backed by WEEDGRASS_01.PSI must route to grass"
            );
        }
        assert_eq!(
            classify_pws_veg_species(
                "Bush_04",
                Some("WIN32/GRAPH/VEG/DRYPLANT_01.PSI"),
                false,
                FoliageRegion::Mediterranean,
            ),
            "grass"
        );
        assert_eq!(
            classify_pws_veg_species(
                "Bush_04",
                Some("WIN32/GRAPH/VEG/DRYPLANT_01.PSI"),
                false,
                FoliageRegion::AridDesert,
            ),
            ARID_TUFT_SPECIES
        );
        assert_eq!(
            classify_pws_veg_species(
                "Bush_04",
                Some("WIN32/GRAPH/VEG/MY_WOODY_BUSH_01.PSI"),
                false,
                FoliageRegion::Mediterranean,
            ),
            "shrub"
        );
        // Autumn-orange native BEECH/TREE.PSI cooks natively on non-snow stages only.
        assert_eq!(
            classify_pws_veg_species(
                "BEECH",
                Some(r"DATA:\GRAPH\VEGETATIONS_HOUDINI\TREE\BEECH\TREE.PSI"),
                true,
                FoliageRegion::Mediterranean,
            ),
            "native_flora:BEECH_TREE"
        );
        assert_eq!(
            classify_pws_veg_species(
                "BEECH",
                Some(r"DATA:\GRAPH\VEGETATIONS_HOUDINI\TREE\BEECH\TREE.PSI"),
                true,
                FoliageRegion::NordicSnow,
            ),
            "oak"
        );
        assert_eq!(
            classify_pws_veg_species(
                "BEECH",
                Some(r"DATA:\GRAPH\VEGETATIONS_HOUDINI\TREE\BEECH\BEECH_BARE.PSI"),
                true,
                FoliageRegion::Mediterranean,
            ),
            "oak"
        );
        assert!(is_vertical_tree_or_columnar_cactus(
            "native_flora:BEECH_TREE",
            "BEECH",
            Some(r"DATA:\GRAPH\VEGETATIONS_HOUDINI\TREE\BEECH\TREE.PSI"),
        ));
    }

    #[test]
    fn select_service_park_roadside_layer_keeps_dominant_grass_verge_on_tarmac() {
        let mk_layer = |index: u8, name: &str, diff: &str| PlmTerrainLayer {
            index,
            name: name.to_string(),
            diffuse_map: Some(diff.to_string()),
            normal_map: None,
            physics_material: None,
            tint_rgba: [1.0; 4],
            roughness: 0.9,
            specular: 0.1,
        };
        let mut terrain = empty_test_extracted_terrain("DE_TEST", Vec::new());
        terrain.positions = vec![
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 20.0, 0.0],
        ];
        terrain.triangles = vec![[0, 1, 2], [1, 3, 2], [2, 3, 4]];
        terrain.tri_layers = vec![2, 2, 5];
        let road_tris = vec![([0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0])];
        let layers = [
            mk_layer(2, "Grass_2", "WIN32/TERRAIN/GRASS_2.PTX"),
            mk_layer(5, "Gravel_Thin", "WIN32/TERRAIN/GRAVEL_THIN.PTX"),
            mk_layer(7, "Dirt_Forest", "WIN32/TERRAIN/DIRT_FOREST.PTX"),
        ];
        assert_eq!(
            select_service_park_roadside_layer(
                &terrain,
                &layers,
                &road_tris,
                &[2, 5, 7],
                RoadSurfaceClass::Tarmac
            ),
            2,
            "tarmac stage must keep natural dominant roadside Grass_2 instead of pinning flat Gravel_Thin"
        );
        // Snow stages still prefer dominant roadside snow over gravel.
        let snow_layers = [
            mk_layer(2, "Snow_Soft", "WIN32/TERRAIN/SNOW_SOFT.PTX"),
            mk_layer(5, "Gravel_Thin", "WIN32/TERRAIN/GRAVEL_THIN.PTX"),
        ];
        let mut snow_terrain = terrain;
        snow_terrain.tri_layers = vec![2, 2, 5];
        assert_eq!(
            select_service_park_roadside_layer(
                &snow_terrain,
                &snow_layers,
                &road_tris,
                &[2, 5],
                RoadSurfaceClass::Snow
            ),
            2
        );
    }

    #[test]
    fn gravel_stage_harmonizable_layer_matches_soil_and_excludes_grass_rock_snow() {
        for (name, uri) in [
            (
                "Gravel_Thin_Grey",
                Some("WIN32/TERRAIN/GRAVEL_THIN_GREY.PTX"),
            ),
            ("Pebbles", Some("WIN32/TERRAIN/PEBBLES_01.PTX")),
            ("Dirt_Track", Some("WIN32/TERRAIN/DIRT_TRACK.PTX")),
            ("Service_Gravel", Some("DATA:/TERRAIN/SERVICE_GRAVEL.PTX")),
            ("Sand_Bank", None),
            ("Dry_Soil", None),
            ("Layered_Gravel", None),
            ("Road_Shoulder", None),
            ("Wet_Mud", None),
            ("Neutral_01", Some("DATA:/TERRAIN/ROCK/GR_GRAVEL_02.PTX")),
        ] {
            assert!(
                is_gravel_stage_harmonizable_layer(name, uri),
                "expected {name} ({uri:?}) to be harmonized on gravel stages"
            );
        }
        for (name, uri) in [
            ("Grass_01", Some("WIN32/TERRAIN/GRASS_01.PTX")),
            ("Rock_Cliff", Some("WIN32/TERRAIN/ROCK_CLIFF.PTX")),
            ("Snow", Some("WIN32/TERRAIN/SNOW_SOFT.PTX")),
            ("Ice_Patch", Some("WIN32/TERRAIN/ICE_01.PTX")),
            ("Moss_Floor", None),
            ("Forest_Leaves", None),
            ("Wheat_Field", None),
            ("Crop_Row", None),
            ("Tarmac_Old", None),
            ("Asphalt_Dirt", None),
            ("Cobblestone_Track", None),
            ("Paved_Gravel", None),
            ("Gravel_Grass_Blend", None),
            ("Red_Earth", None),
            ("orange_soil", None),
            ("Gravel_Red", None),
            ("Gravel_Thin_Red", None),
            ("Gravel_Scarp", None),
            ("Terracotta_Dirt", None),
        ] {
            assert!(
                !is_gravel_stage_harmonizable_layer(name, uri),
                "expected {name} ({uri:?}) to stay untouched on gravel stages"
            );
        }
    }

    #[test]
    fn collect_ir_texture_work_items_never_lets_diffuse_shadow_nrm_or_ior() {
        let mut ir = empty_test_stage_ir();
        let nrm_vp = "DATA:/TERRAIN/SNOW/TE_SNOW_ROUGH_BLUE_01_NRMIOR.PTX".to_string();
        let misfiled_nrm = "DATA:/PROPS/ROCK_01_NRM.PTX".to_string();
        let misfiled_ior = "DATA:/PROPS/ROCK_01_IOR.PTX".to_string();
        let diff_vp = "DATA:/PROPS/ROCK_01_DIFF.PTX".to_string();
        ir.textures_by_role.insert(
            TextureRole::Diffuse,
            vec![
                nrm_vp.clone(),
                misfiled_nrm.clone(),
                misfiled_ior.clone(),
                diff_vp.clone(),
            ],
        );
        ir.textures_by_role
            .insert(TextureRole::Normal, vec![nrm_vp.clone()]);
        let empty_needed = ReferencedIrTextures {
            vpaths: HashSet::new(),
            stems: HashSet::new(),
            alpha_pairs: BTreeMap::new(),
            ss_diffs: BTreeSet::new(),
            probe_ss_diffs: BTreeSet::new(),
        };
        let items = collect_ir_texture_work_items(&ir, &empty_needed);
        let role_of = |vp: &str| {
            items
                .iter()
                .find(|(_, p)| p == vp)
                .map(|(r, _)| *r)
                .expect("present")
        };
        assert_eq!(role_of(&nrm_vp), TextureRole::Normal);
        assert_eq!(role_of(&misfiled_nrm), TextureRole::Normal);
        assert_eq!(role_of(&misfiled_ior), TextureRole::StructureIor);
        assert_eq!(role_of(&diff_vp), TextureRole::Diffuse);
    }

    #[test]
    fn service_park_orm_emits_centered_height_and_calibrates_bright_non_snow_albedo() {
        let mean_lin_luma = |rgba: &[u8]| -> f32 {
            let chunks = rgba.as_chunks::<4>().0;
            chunks
                .iter()
                .map(|px| {
                    linear_luma(
                        srgb_to_linear(f32::from(px[0]) / 255.0),
                        srgb_to_linear(f32::from(px[1]) / 255.0),
                        srgb_to_linear(f32::from(px[2]) / 255.0),
                    )
                })
                .sum::<f32>()
                / chunks.len() as f32
        };
        // Checkerboard pebble contrast around bright ~0.35 linear luma.
        let mut bright_diff = Vec::with_capacity(16 * 16 * 4);
        for y in 0..16u32 {
            for x in 0..16u32 {
                let v = if (x + y) % 2 == 0 { 145u8 } else { 185u8 };
                bright_diff.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let mut skip_copy = bright_diff.clone();
        calibrate_service_park_diffuse_albedo(&mut skip_copy, ServiceParkCalibMode::Skip);
        assert_eq!(
            skip_copy, bright_diff,
            "ice/non-snow skipped layer stays untouched"
        );

        let mut dry_copy = bright_diff.clone();
        calibrate_service_park_diffuse_albedo(&mut dry_copy, ServiceParkCalibMode::Dry);
        let mean_lin = mean_lin_luma(&dry_copy);
        assert!(
            (mean_lin - SERVICE_PARK_TARGET_MEAN_LIN_LUMA).abs() < 0.01,
            "expected calibrated mean linear ~{SERVICE_PARK_TARGET_MEAN_LIN_LUMA}, got {mean_lin:.4}"
        );

        // Mild gravel below 0.175 (e.g. 0.165 linear) stays untouched.
        let mut mid = [113u8, 113, 113, 255].repeat(16);
        let mid_orig = mid.clone();
        calibrate_service_park_diffuse_albedo(&mut mid, ServiceParkCalibMode::Dry);
        assert_eq!(mid, mid_orig, "0.165 linear layer must remain untouched");

        // Warm-harmonize gravel/dirt terrain layers 55% toward golden road chroma while keeping 0.160 luma.
        let mut cool_gravel = [111u8, 111, 111, 255].repeat(16);
        let before_luma = mean_lin_luma(&cool_gravel);
        let warm_road = [190u8, 150, 95, 255].repeat(4);
        let road_chroma = compute_rgba_mean_linear_chroma(&warm_road).expect("road chroma");
        harmonize_diffuse_chroma(
            &mut cool_gravel,
            road_chroma,
            SERVICE_PARK_GRAVEL_ROADSIDE_CHROMA_BLEND,
        );
        let after_luma = mean_lin_luma(&cool_gravel);
        assert!(
            (after_luma - before_luma).abs() < 0.005,
            "chroma harmonization must preserve luminance: before={before_luma:.4} after={after_luma:.4}"
        );
        assert!(
            cool_gravel[0] > cool_gravel[2],
            "cool grey gravel must shift warmer toward road chroma: {:?}",
            &cool_gravel[..4]
        );

        // Dark cool-blue snow layer (0.609 linear like se_ss3 Lyr3) lifts toward 0.70 keeping hue.
        let mut dark_snow = [197u8, 206, 224, 255].repeat(16);
        let before_snow_luma = mean_lin_luma(&dark_snow);
        assert!(
            (0.58..0.64).contains(&before_snow_luma),
            "test fixture mean snow luma={before_snow_luma:.4}"
        );
        calibrate_service_park_diffuse_albedo(&mut dark_snow, ServiceParkCalibMode::SnowLayer);
        let after_snow_luma = mean_lin_luma(&dark_snow);
        assert!(
            (after_snow_luma - SERVICE_PARK_DARK_SNOW_TARGET_LIN_LUMA).abs() < 0.015,
            "expected lifted snow mean ~{SERVICE_PARK_DARK_SNOW_TARGET_LIN_LUMA}, got {after_snow_luma:.4}"
        );
        assert!(
            dark_snow[2] > dark_snow[0],
            "cool blue snow hue must be preserved: {:?}",
            &dark_snow[..4]
        );
        let mut bright_snow = [225u8, 227, 232, 255].repeat(16);
        let bright_snow_orig = bright_snow.clone();
        calibrate_service_park_diffuse_albedo(&mut bright_snow, ServiceParkCalibMode::SnowLayer);
        assert_eq!(bright_snow, bright_snow_orig, "0.75 snow stays untouched");

        let (dim, orm) = build_service_park_layer_orm_rgba(Some((16, 16, &dry_copy)), None, 195);
        assert_eq!(dim, SERVICE_PARK_ORM_DIM);
        let (mut min_h, mut max_h, mut sum_h) = (u8::MAX, u8::MIN, 0u64);
        for px in orm.as_chunks::<4>().0 {
            min_h = min_h.min(px[2]);
            max_h = max_h.max(px[2]);
            sum_h += u64::from(px[2]);
        }
        let mean_h = sum_h as f32 / (dim * dim) as f32;
        assert!(
            (mean_h - 127.0).abs() <= 2.0 && max_h > min_h && min_h >= 64 && max_h <= 196,
            "expected centered height with relief, got min={min_h} max={max_h} mean={mean_h:.2}"
        );
    }

    #[test]
    fn service_park_chroma_uses_all_pixels_and_only_warms_cool_layers() {
        // WRCG `.PTX` diffuse maps store a heightmap in alpha; low-alpha pixels must still count.
        let mut heightmap_alpha_road = Vec::new();
        for _ in 0..8 {
            // Half the texture has alpha < 128 and warmer ochre RGB.
            heightmap_alpha_road.extend_from_slice(&[210, 160, 100, 40]);
            heightmap_alpha_road.extend_from_slice(&[120, 118, 112, 220]);
        }
        let chroma = compute_rgba_mean_linear_chroma(&heightmap_alpha_road).expect("road chroma");
        let warm_only = compute_rgba_mean_linear_chroma(&[210, 160, 100, 255].repeat(8))
            .expect("warm half chroma");
        let cool_only = compute_rgba_mean_linear_chroma(&[120, 118, 112, 255].repeat(8))
            .expect("cool half chroma");
        let warmth = chroma[0] - chroma[2];
        assert!(
            warmth > (cool_only[0] - cool_only[2]) + 0.15
                && warmth < (warm_only[0] - warm_only[2]) - 0.15,
            "low-alpha heightmap pixels must participate in road linear chroma: got {warmth:.3}"
        );

        let target_road =
            compute_rgba_mean_linear_chroma(&[190, 150, 95, 255].repeat(4)).expect("target chroma");
        let mut cool_gravel = [108u8, 112, 120, 255].repeat(8);
        harmonize_diffuse_chroma(
            &mut cool_gravel,
            target_road,
            SERVICE_PARK_GRAVEL_ROADSIDE_CHROMA_BLEND,
        );
        let warmed = compute_rgba_mean_linear_chroma(&cool_gravel).expect("warmed chroma");
        assert!(
            warmed[0] - warmed[2] > 0.70 * (target_road[0] - target_road[2]),
            "cool gravel should pull strongly warmer toward road chroma: {warmed:?} vs {target_road:?}"
        );

        // Warm terracotta (`orange_soil`) is already warmer than the road and must not be cooled.
        let mut orange_soil = [175u8, 105, 62, 255].repeat(8);
        let orig_soil = orange_soil.clone();
        harmonize_diffuse_chroma(
            &mut orange_soil,
            target_road,
            SERVICE_PARK_GRAVEL_ROADSIDE_CHROMA_BLEND,
        );
        assert_eq!(
            orange_soil, orig_soil,
            "warm terracotta layer must not be cooled by road harmonization"
        );
    }

    #[test]
    fn service_park_highlight_knee_tames_bright_pebbles_without_touching_midtones() {
        // Mean linear luma (~0.170) stays below 0.175 while 10% bright pebble pixels peak at sRGB 213.
        let mut pebbles = Vec::with_capacity(20 * 4);
        for _ in 0..18 {
            pebbles.extend_from_slice(&[100, 98, 94, 255]);
        }
        pebbles.extend_from_slice(&[213, 213, 213, 255]);
        pebbles.extend_from_slice(&[213, 190, 160, 255]);
        calibrate_service_park_diffuse_albedo(&mut pebbles, ServiceParkCalibMode::Dry);
        assert_eq!(
            &pebbles[..4],
            &[100, 98, 94, 255],
            "~100 sRGB midtones must stay bit-for-bit untouched"
        );
        let neutral_peak = &pebbles[18 * 4..19 * 4];
        assert!(
            neutral_peak[0] >= 145
                && neutral_peak[0] <= 165
                && neutral_peak[0] == neutral_peak[1]
                && neutral_peak[1] == neutral_peak[2],
            "p99=213 bright pebbles should compress smoothly preserving hue, got {neutral_peak:?}"
        );
        let warm_peak = &pebbles[19 * 4..20 * 4];
        let warm_peak_lin = [
            srgb_to_linear(f32::from(warm_peak[0]) / 255.0),
            srgb_to_linear(f32::from(warm_peak[1]) / 255.0),
            srgb_to_linear(f32::from(warm_peak[2]) / 255.0),
        ];
        let warm_peak_lum = linear_luma(warm_peak_lin[0], warm_peak_lin[1], warm_peak_lin[2]);
        let orig_rg = srgb_to_linear(213.0 / 255.0) / srgb_to_linear(190.0 / 255.0);
        let new_rg = warm_peak_lin[0] / warm_peak_lin[1];
        assert!(
            warm_peak_lum < SERVICE_PARK_HIGHLIGHT_KNEE + SERVICE_PARK_HIGHLIGHT_HEADROOM
                && (new_rg - orig_rg).abs() < 0.03,
            "chromatic peak pebble must compress lum below asymptote while preserving R/G ratio: lum={warm_peak_lum:.4} orig={orig_rg:.3} new={new_rg:.3} px={warm_peak:?}"
        );
    }

    #[test]
    fn portugal_olive_grass_nudge_and_mixed_gravel_grass_cap() {
        // Non-roadside TE_Gravel_Grass clamps above 0.130 toward 0.125; roadside or Dry variant stays standard.
        assert!(is_non_roadside_mixed_grass_layer("TE_GRAVEL_GRASS", false));
        assert!(!is_non_roadside_mixed_grass_layer("TE_GRAVEL_GRASS", true));
        assert!(!is_non_roadside_mixed_grass_layer(
            "GRAVEL_DRY_GRASS",
            false
        ));

        let mut mixed_grass = [128u8, 128, 118, 255].repeat(16);
        calibrate_service_park_diffuse_albedo(&mut mixed_grass, ServiceParkCalibMode::MixedGrass);
        let mg_luma = linear_luma(
            srgb_to_linear(f32::from(mixed_grass[0]) / 255.0),
            srgb_to_linear(f32::from(mixed_grass[1]) / 255.0),
            srgb_to_linear(f32::from(mixed_grass[2]) / 255.0),
        );
        assert!(
            mg_luma <= SERVICE_PARK_MIXED_GRASS_MAX_MEAN_LIN_LUMA
                && (mg_luma - SERVICE_PARK_MIXED_GRASS_TARGET_MEAN_LIN_LUMA).abs() < 0.01,
            "expected mixed gravel-grass luma ~{SERVICE_PARK_MIXED_GRASS_TARGET_MEAN_LIN_LUMA}, got {mg_luma:.4}"
        );

        // Portugal L00 TE_Grass_1 raw yellow-shifted sRGB (~lin 0.1146, 0.1107, 0.0186) with olive PLM Color.
        let raw_px = [
            (linear_to_srgb(0.1146) * 255.0).round() as u8,
            (linear_to_srgb(0.1107) * 255.0).round() as u8,
            (linear_to_srgb(0.0186) * 255.0).round() as u8,
            255,
        ];
        let before_l = linear_luma(
            srgb_to_linear(f32::from(raw_px[0]) / 255.0),
            srgb_to_linear(f32::from(raw_px[1]) / 255.0),
            srgb_to_linear(f32::from(raw_px[2]) / 255.0),
        );
        let mut grass = raw_px.repeat(16);
        let plm_olive = [0.294, 0.322, 0.106, 1.0];
        assert!(nudge_yellow_grass_toward_plm_olive(
            &mut grass,
            "TE_Grass_1",
            plm_olive
        ));
        let after_rgb = [
            srgb_to_linear(f32::from(grass[0]) / 255.0),
            srgb_to_linear(f32::from(grass[1]) / 255.0),
            srgb_to_linear(f32::from(grass[2]) / 255.0),
        ];
        let after_l = linear_luma(after_rgb[0], after_rgb[1], after_rgb[2]);
        assert!(
            after_rgb[1] > after_rgb[0],
            "olive PLM nudge must shift yellow grass to G > R: {after_rgb:?}"
        );
        assert!(
            (after_l - before_l * SERVICE_PARK_OLIVE_GRASS_LUMA_SCALE).abs() < 0.005,
            "olive grass trim should scale luma by 0.88x: before={before_l:.4} after={after_l:.4}"
        );

        let mut dry_grass = raw_px.repeat(16);
        let dry_orig = dry_grass.clone();
        assert!(!nudge_yellow_grass_toward_plm_olive(
            &mut dry_grass,
            "Dry_Grass_01",
            plm_olive
        ));
        assert_eq!(dry_grass, dry_orig);

        let mut neutral_grass = raw_px.repeat(16);
        assert!(!nudge_yellow_grass_toward_plm_olive(
            &mut neutral_grass,
            "TE_Grass_1",
            [0.5, 0.5, 0.5, 1.0]
        ));
        assert_eq!(neutral_grass, dry_orig);
    }

    fn assert_bright_crown_leaf_calibration(
        make_rgba: &dyn Fn([u8; 3]) -> Vec<u8>,
        opaque_mean: &dyn Fn(&[u8]) -> f32,
    ) {
        // Bright SYZYGIUM/KAURI/WHEKITREE leaves (> 0.068) scale toward 0.058 preserving hue.
        for vp in [
            "WIN32/VEG/TREE/SYZYGIUM/T_SYZYGIUM_LEAVES_DIFF.PTX",
            "WIN32/VEG/TREE/KAURI/T_KAURI_LEAVES_DIFF.PTX",
            "WIN32/VEG/TREE/WHEKITREE/T_WHEKITREE_FROND_DIFF.PTX",
        ] {
            let mut crown = make_rgba([90, 105, 75]);
            let before_rgb = [
                srgb_to_linear(90.0 / 255.0),
                srgb_to_linear(105.0 / 255.0),
                srgb_to_linear(75.0 / 255.0),
            ];
            let crown_plan = plan_diffuse_adjustment_for_stage(vp, &crown, None, false);
            assert!(crown_plan.pale_leaf_tint_scale.is_none());
            assert!(crown_plan.bush_leaf_scale.is_some());
            apply_diffuse_adjustment(&mut crown, crown_plan);
            let crown_luma = opaque_mean(&crown);
            assert!(
                (crown_luma - BRIGHT_CROWN_TARGET_LUMA).abs() < 0.006,
                "{vp} expected ~{BRIGHT_CROWN_TARGET_LUMA}, got {crown_luma:.4}"
            );
            let after_r = srgb_to_linear(f32::from(crown[16]) / 255.0);
            let after_g = srgb_to_linear(f32::from(crown[17]) / 255.0);
            assert!(
                ((after_g / after_r) - (before_rgb[1] / before_rgb[0])).abs() < 0.08,
                "{vp} bright-crown calibration must preserve hue"
            );
            assert!(plan_diffuse_adjustment_for_stage(vp, &crown, None, true).is_empty());
        }
        assert!(
            plan_diffuse_adjustment_for_stage(
                "WIN32/VEG/TREE/SYZYGIUM/T_SYZYGIUM_BARK_DIFF.PTX",
                &make_rgba([120, 100, 80]),
                None,
                false,
            )
            .is_empty(),
            "SYZYGIUM bark must stay untouched"
        );
    }

    #[test]
    fn bright_bush_leaf_calibration_darkens_silver_shrubs_with_caps_and_snow_guard() {
        let make_rgba = |srgb: [u8; 3]| {
            let mut buf = Vec::with_capacity(16 * 4);
            for i in 0..16 {
                // Include transparent pixels to verify opaque-only mean gating (`alpha >= 128`).
                let a = if i < 4 { 0u8 } else { 255u8 };
                buf.extend_from_slice(&[srgb[0], srgb[1], srgb[2], a]);
            }
            buf
        };
        let opaque_mean = |rgba: &[u8]| -> f32 {
            let mut sum = 0.0f32;
            let mut n = 0usize;
            for px in rgba.as_chunks::<4>().0 {
                if px[3] >= 128 {
                    sum += linear_luma(
                        srgb_to_linear(f32::from(px[0]) / 255.0),
                        srgb_to_linear(f32::from(px[1]) / 255.0),
                        srgb_to_linear(f32::from(px[2]) / 255.0),
                    );
                    n += 1;
                }
            }
            sum / n as f32
        };

        // Green shrub ~0.101 -> ~0.056
        let mut shrub = make_rgba([90, 90, 90]);
        let shrub_vp = r"WIN32\VEG\BUSH\T_GREENSHRUB_AUTUMN_LEAVES_DIFF_A.PTX";
        let plan = plan_diffuse_adjustment_for_stage(shrub_vp, &shrub, None, false);
        apply_diffuse_adjustment(&mut shrub, plan);
        let shrub_luma = opaque_mean(&shrub);
        assert!(
            (shrub_luma - BRIGHT_BUSH_LEAF_TARGET_LUMA).abs() < 0.006,
            "GREENSHRUB expected ~{BRIGHT_BUSH_LEAF_TARGET_LUMA}, got {shrub_luma:.4}"
        );

        // Snow stage and SNOW token leave bushes untouched.
        let mut snow_shrub = make_rgba([90, 90, 90]);
        assert!(plan_diffuse_adjustment_for_stage(shrub_vp, &snow_shrub, None, true).is_empty());
        assert!(
            plan_diffuse_adjustment_for_stage(
                "WIN32/VEG/BUSH/BUSH_SNOW_LEAVES.PTX",
                &snow_shrub,
                None,
                false
            )
            .is_empty()
        );
        apply_diffuse_adjustment(&mut snow_shrub, DiffuseAdjustPlan::default());
        assert_eq!(snow_shrub[0], 90);

        // PAMPA (~0.338) scales toward ~0.056 with min scale cap lowered to 0.15; AZALE caps at 0.50.
        let pampa = make_rgba([157, 157, 157]);
        let mut pampa_copy = pampa.clone();
        let pampa_plan =
            plan_diffuse_adjustment_for_stage("WIN32/VEG/T_PAMPA_DIFF.PTX", &pampa, None, false);
        assert!(
            pampa_plan
                .bush_leaf_scale
                .is_some_and(|s| (BRIGHT_BUSH_LEAF_PAMPA_MIN_SCALE..0.25).contains(&s)),
            "PAMPA scale must drop below old 0.25 cap with floor 0.15, got {:?}",
            pampa_plan.bush_leaf_scale
        );
        apply_diffuse_adjustment(&mut pampa_copy, pampa_plan);
        let pampa_luma = opaque_mean(&pampa_copy);
        assert!(
            (pampa_luma - BRIGHT_BUSH_LEAF_TARGET_LUMA).abs() < 0.008,
            "PAMPA expected ~{BRIGHT_BUSH_LEAF_TARGET_LUMA}, got {pampa_luma:.4}"
        );

        assert_bright_crown_leaf_calibration(&make_rgba, &opaque_mean);

        let azale = make_rgba([157, 157, 157]);
        let azale_plan = plan_diffuse_adjustment_for_stage(
            "WIN32/VEG/AZALEA/T_AZALEA_LEAVES_DIFF.PTX",
            &azale,
            None,
            false,
        );
        assert_eq!(
            azale_plan.bush_leaf_scale,
            Some(BRIGHT_BUSH_LEAF_AZALE_MIN_SCALE)
        );
    }

    #[test]
    fn pws_blocked_splat_grid_drops_weeds_and_grass_inside_wheat_field() {
        let mk_veg = |type_index: u8, is_section_d_tree: bool, x_m: f32| PwsVegetationInstance {
            type_index,
            is_section_d_tree,
            x_m,
            y_m: 64.0,
            z_m: 10.0,
            yaw_deg: 0.0,
            scale: 1.0,
        };
        let mk_layer = |index: u8, name: &str| PlmTerrainLayer {
            index,
            name: name.into(),
            diffuse_map: None,
            normal_map: None,
            physics_material: None,
            tint_rgba: [1.0; 4],
            roughness: 0.9,
            specular: 0.1,
        };
        let terrain = ExtractedTerrain {
            level: "EE_TEST".into(),
            pws_path: "EE_TEST.PWS".into(),
            mesh_window_m: [0.0, 0.0, 256.0],
            decoded_tile_count: 1,
            splat_tiles: vec![wrcg_formats::terrain_extract::PwsSplatTile {
                node: wrcg_formats::terrain_extract::PwsNode {
                    index: 0,
                    level: 5,
                    x0_m: 0.0,
                    y0_m: 0.0,
                    size_m: TILE_SIZE_M,
                    offset: 0,
                    compressed_size: 1,
                },
                splat: vec![[3, 0, 220]; PWS_SPLAT_DIM * PWS_SPLAT_DIM],
            }],
            vegetation_trees: vec![mk_veg(3, true, 72.0)],
            vegetation_ground: vec![mk_veg(1, false, 64.0), mk_veg(2, false, 68.0)],
            ..empty_test_extracted_terrain("EE_TEST", Vec::new())
        };
        let layers = [mk_layer(0, "GRASS"), mk_layer(3, "WHEAT_FIELD")];
        let veg_types = [
            PlmVegetationType {
                index: 1,
                name: "GRASS_CUT_Field".into(),
                min_scale: 0.8,
                max_scale: 1.2,
            },
            PlmVegetationType {
                index: 2,
                name: "LEAFY_WEEDS_01".into(),
                min_scale: 0.8,
                max_scale: 1.2,
            },
            PlmVegetationType {
                index: 3,
                name: "Oak_01".into(),
                min_scale: 0.8,
                max_scale: 1.2,
            },
        ];
        let z_filter = VegetationZFilter::from_stage(Some(&terrain), None, &[]);
        let (mut grouped, mut foliage) = (BTreeMap::new(), Vec::new());
        extract_vegetation_from_pws(
            &terrain,
            &veg_types,
            [0.0, 0.0, 0.0],
            &z_filter,
            &PwsGrassPlacement {
                region: FoliageRegion::CentralEurope,
                surface_sampler: None,
                road_clearance: None,
                vegetation_asset_uris: None,
                prop_obstacles: &[],
                inclined_wall_obbs: &[],
                terrain_layers: &layers,
                is_gravel: false,
            },
            &mut grouped,
            &mut foliage,
        );
        assert_eq!(
            foliage.len(),
            1,
            "wheat field must block grass/weeds while keeping tall tree: {foliage:?}"
        );
        assert_eq!(foliage[0].species, "oak");

        // SNOW and PAVEMENT layers are NOT crop fields and must allow shrubs/winter twigs.
        let non_crop_layers = [mk_layer(0, "SNOW"), mk_layer(3, "PAVEMENT")];
        let snow_grid = PwsBlockedSplatGrid::build(&terrain, &non_crop_layers);
        assert!(!snow_grid.is_blocked(64.0, 64.0));
        let crop_grid = PwsBlockedSplatGrid::build(&terrain, &layers);
        assert!(crop_grid.is_blocked(64.0, 64.0));
    }

    #[test]
    fn pws_grass_caps_road_clearance_radius_at_035m() {
        let (origin, cell, width, height) = ([240.0f32, 240.0], 0.5f32, 40usize, 40usize);
        let mut dist_m = vec![0.55f32; width * height];
        dist_m[0] = 0.0;
        let field = RoadClearanceField {
            origin_m: origin,
            cell_m: cell,
            width,
            height,
            dist_m,
            curb_dist_m: Vec::new(),
            road_z_m: Vec::new(),
            has_road: true,
        };
        let def = crate::foliage_07::regional_groundcover_def(
            FoliageRegion::Mediterranean,
            "short_drygrass05",
        )
        .expect("short_drygrass05 exists");
        assert!(
            resolve_pws_veg_scale(
                1.0,
                250.0,
                250.0,
                10.0,
                "short_drygrass05",
                Some(def),
                Some(&field)
            )
            .is_some(),
            "0.55 m from road must keep grass when radius cap is 0.35 m (+0.10 m clear = 0.45 m)"
        );
    }

    #[test]
    fn debevel_tarmac_road_normal_edges_flattens_outer_bevels_and_keeps_interior() {
        let (w, h) = (100u32, 8u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        // Synthetic road strip: outer columns carry strong baked curb bevel tilt (-34° left, +69°
        // right peak spikes) plus fine vertical grain; interior u in [0.13, 0.87] carries grain.
        for y in 0..h {
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let grain_x = if y % 2 == 0 { 0.04f32 } else { -0.04f32 };
                let grain_y = if (x + y) % 2 == 0 { 0.05f32 } else { -0.05f32 };
                let nx = if u < 0.12 {
                    if y == 0 { -0.933 } else { -0.559 } // -69° spike / -34° tilt
                } else if u > 0.88 {
                    if y == 0 { 0.933 } else { 0.559 } // +69° spike / +34° tilt
                } else {
                    0.22 + grain_x
                };
                let ny = if u < 0.12 || u > 0.88 {
                    0.18 + grain_y
                } else {
                    0.08 + grain_y
                };
                let nz = (1.0 - (nx * nx + ny * ny).min(0.99)).sqrt();
                let off = ((y * w + x) * 4) as usize;
                rgba[off] = (nx * 127.5 + 127.5).round().clamp(0.0, 255.0) as u8;
                rgba[off + 1] = (ny * 127.5 + 127.5).round().clamp(0.0, 255.0) as u8;
                rgba[off + 2] = (nz * 127.5 + 127.5).round().clamp(0.0, 255.0) as u8;
                rgba[off + 3] = 255;
            }
        }
        let orig = rgba.clone();
        debevel_tarmac_road_normal_edges(&mut rgba, w, h);

        let sin_10_deg = 10.0f32.to_radians().sin();
        for &x in &[5usize, 94usize] {
            let mut seen_pos = false;
            let mut seen_neg = false;
            for y in 0..h as usize {
                let off = (y * w as usize + x) * 4;
                let nx = (f32::from(rgba[off]) - 127.5) / 127.5;
                assert!(
                    nx.abs() <= sin_10_deg,
                    "outer col x={x} y={y} retained excessive tilt nx={nx:.4}"
                );
                if nx > 0.01 {
                    seen_pos = true;
                }
                if nx < -0.01 {
                    seen_neg = true;
                }
            }
            assert!(
                seen_pos && seen_neg,
                "outer col x={x} lost micro-grain variation after debevel"
            );
        }
        // Interior u=0.50 (and entire [0.13, 0.87] band) must remain bit-identical.
        for x in 13..87usize {
            for y in 0..h as usize {
                let off = (y * w as usize + x) * 4;
                assert_eq!(
                    &rgba[off..off + 4],
                    &orig[off..off + 4],
                    "interior pixel ({x},{y}) was mutated"
                );
            }
        }
    }

    #[test]
    fn dark_concrete_asphalt_keeps_road_blend_while_panzerplatte_and_bright_concrete_skip() {
        // Dark asphalt tagged PANZERPLATTE (e.g. es_ss1 slot 0 luma 45.5, de B luma 43.5) keeps RoadBlendB.
        assert!(!should_skip_road_blend_for_tarmac(
            "DATA:/ROADS/DE_PANZERPLATTE_01.PTX",
            45.5,
            45.5,
        ));
        // Bright light-grey tarmac (`de_09` RoadSimple_05 `TARMAC_F_DIFF.PTX`, int_L = 75.39 >= 72.0,
        // edge_L = 60.90) skips RoadBlendB to prevent Material4 white halos.
        assert!(should_skip_road_blend_for_tarmac(
            "DATA:/GRAPH/ROADS_PROCEDURAL/TARMAC/TEXTURES/TARMAC_F_DIFF.PTX",
            75.39,
            60.90,
        ));
        // Mid-bright Panzerplatte concrete slab (int_L = 74.4 >= 72.0) skips RoadBlendB.
        assert!(should_skip_road_blend_for_tarmac(
            "DATA:/ROADS/RS_ASPHALT_PANZERPLATTE_02_01.PTX",
            74.4,
            74.4,
        ));
        // Mid-tone Panzerplatte asphalt below the 72.0 concrete threshold (65.0, 58.7) keeps RoadBlendB.
        assert!(!should_skip_road_blend_for_tarmac(
            "DATA:/ROADS/RS_ASPHALT_PANZERPLATTE_02_01.PTX",
            65.0,
            65.0,
        ));
        assert!(!should_skip_road_blend_for_tarmac(
            "DATA:/ROADS/RS_ASPHALT_PANZERPLATTE_02_01.PTX",
            58.7,
            58.7,
        ));
        // Light-grey concrete slabs (de_06/de_07 RoadSimple_02, int_L = 82.8 >= 72.0) skip RoadBlendB.
        assert!(should_skip_road_blend_for_tarmac(
            "DATA:/ROADS/DE_PANZERPLATTE_02.PTX",
            82.8,
            82.8,
        ));
        // Bright concrete slabs (de RoadSimple_01, int_L = 97.8 >= 72.0) skip RoadBlendB.
        assert!(should_skip_road_blend_for_tarmac(
            "DATA:/ROADS/DE_PANZERPLATTE_01.PTX",
            97.8,
            97.8,
        ));
        // Generic tarmac URI with bright outer edge (de_01 RoadSimple_04: 59.2 vs 81.9, +22.7 > 18.0) skips RoadBlendB.
        assert!(should_skip_road_blend_for_tarmac(
            "DATA:/ROADS/TARMAC_LARGE_A_DIFF.PTX",
            59.2,
            81.9,
        ));
        // Uniform generic asphalt (59.2 vs 63.0, +3.8 <= 18.0) keeps RoadBlendB.
        assert!(!should_skip_road_blend_for_tarmac(
            "DATA:/ROADS/TARMAC_LARGE_A_DIFF.PTX",
            59.2,
            63.0,
        ));
        assert!(should_skip_road_blend_for_tarmac(
            "data:/roads/rs_concrete_road.ptx",
            140.0,
            140.0,
        ));
        assert!(should_skip_road_blend_for_tarmac(
            "DATA:/ROADS/TANK_SLAB_02.PTX",
            140.0,
            140.0,
        ));
        // Dark asphalt road textures tagged CONCRETE/SLAB with matching edge keep RoadBlendB.
        assert!(!should_skip_road_blend_for_tarmac(
            "data:/roads/es_concrete_asphalt.ptx",
            45.5,
            55.0,
        ));
        assert!(!should_skip_road_blend_for_tarmac(
            "DATA:/ROADS/TANK_SLAB_DARK_02.PTX",
            45.5,
            45.5,
        ));
        assert!(!should_skip_road_blend_for_tarmac(
            "DATA:/ROADS/RS_ASPHALT_01.PTX",
            140.0,
            140.0,
        ));
        assert!(!should_skip_road_blend_for_tarmac(
            "DATA:/ROADS/RS_ASPHALT_01.PTX",
            140.0,
            120.0,
        ));
        // Interior luma crop ignores bright white outer edge lines on a dark asphalt strip,
        // while outer edge mean captures the u in [0.04..0.12] U [0.88..0.96] strips.
        let mut dark_striped = vec![0u8; 8 * 2 * 4];
        for y in 0..2usize {
            for x in 0..8usize {
                let px = if (2..6).contains(&x) {
                    [46, 45, 44, 255]
                } else {
                    [240, 240, 240, 255]
                };
                dark_striped[(y * 8 + x) * 4..][..4].copy_from_slice(&px);
            }
        }
        let interior_luma = compute_road_interior_mean_srgb_luma(&dark_striped, 8, 2);
        let outer_edge_luma = compute_road_outer_edge_mean_srgb_luma(&dark_striped, 8, 2);
        assert!(
            interior_luma < BRIGHT_CONCRETE_SLAB_MIN_SRGB_LUMA
                && (interior_luma - 45.12).abs() < 0.2,
            "interior luma must ignore white edge stripes, got {interior_luma}"
        );
        assert!(
            (outer_edge_luma - 240.0).abs() < 0.2,
            "outer edge luma must sample outer border strips, got {outer_edge_luma}"
        );
    }

    #[test]
    fn road_blend_material4_vc_is_continuous_zero_leak_and_blurs_snow_staircase() {
        let gravel = road_blend_surface_params(RoadSurfaceClass::GravelOrDirt);
        let snow = road_blend_surface_params(RoadSurfaceClass::Snow);
        let tarmac = road_blend_surface_params(RoadSurfaceClass::Tarmac);
        assert!((gravel.outer_road_w - 0.42).abs() < 1e-5);
        assert!((gravel.shoulder_falloff_exp - 1.85).abs() < 1e-5);
        assert!(
            (snow.outer_road_w - 0.50).abs() < 1e-5
                && (snow.shoulder_falloff_exp - 1.85).abs() < 1e-5
                && snow.extend_m > gravel.extend_m
        );
        assert!(
            (tarmac.outer_road_w - 0.06).abs() < 1e-5
                && (tarmac.extend_m - 0.22).abs() < 1e-5
                && (tarmac.shoulder_falloff_exp - 2.80).abs() < 1e-5
                && tarmac.extend_m < gravel.extend_m
        );

        // Inner edge c1/c7 (t_out = 0.0) must encode strictly A = 255 (100% Material4 road).
        for &(x, y) in &[(12.3f32, 45.6f32), (-88.1, 134.9), (200.0, -17.5)] {
            let w_inner = compute_shoulder_road_blend_weight(x, y, 0.0, gravel);
            let w_inner_tarmac = compute_shoulder_road_blend_weight(x, y, 0.0, tarmac);
            assert!(
                (w_inner - 1.0).abs() < 1e-6 && (w_inner_tarmac - 1.0).abs() < 1e-6,
                "inner seam drifted: gravel={w_inner} tarmac={w_inner_tarmac}"
            );
            let [_, _, r, a] =
                encode_service_park_terrain_vc_bgra_with_macro(0.0, [0.0, 0.0, 0.0, w_inner]);
            assert_eq!((r, a), (255, 255));

            // Outer edge c0/c8 (t_out = 1.0) must match Section 0 at d = 0.0 bit-for-bit.
            let w_outer_sh = compute_shoulder_road_blend_weight(x, y, 1.0, gravel);
            let w_outer_s0 = compute_sec0_road_blend_weight(x, y, 0.0, gravel);
            assert!(
                (w_outer_sh - w_outer_s0).abs() < 1e-6,
                "c0 seam discontinuity at ({x},{y}): shoulder={w_outer_sh} sec0={w_outer_s0}"
            );
            let wt_outer_sh = compute_shoulder_road_blend_weight(x, y, 1.0, tarmac);
            let wt_outer_s0 = compute_sec0_road_blend_weight(x, y, 0.0, tarmac);
            assert!(
                (wt_outer_sh - wt_outer_s0).abs() < 1e-6,
                "tarmac c0 seam discontinuity at ({x},{y}): shoulder={wt_outer_sh} sec0={wt_outer_s0}"
            );

            // Beyond extend_m must be strictly 0.0 (A = 0, zero leak onto hills).
            assert_eq!(
                compute_sec0_road_blend_weight(x, y, gravel.extend_m, gravel),
                0.0
            );
            assert_eq!(
                compute_sec0_road_blend_weight(x, y, tarmac.extend_m, tarmac),
                0.0
            );
            assert_eq!(compute_sec0_road_blend_weight(x, y, 20.0, snow), 0.0);
        }

        // Spatial 9-tap Gaussian blur softens a hard 1-cell snow boundary (layer 1 vs layer 2).
        let mut splat = vec![[1u8, 1u8, 255u8]; PWS_SPLAT_DIM * PWS_SPLAT_DIM];
        for y in 0..PWS_SPLAT_DIM {
            for x in 34..PWS_SPLAT_DIM {
                splat[y * PWS_SPLAT_DIM + x] = [2u8, 2u8, 255u8];
            }
        }
        let tiles = vec![wrcg_formats::terrain_extract::PwsSplatTile {
            node: wrcg_formats::terrain_extract::PwsNode {
                index: 0,
                level: 5,
                x0_m: 0.0,
                y0_m: 0.0,
                size_m: 128.0,
                offset: 0,
                compressed_size: 0,
            },
            splat,
        }];
        let boundary_w =
            sample_blurred_pws_terrain_weights(&tiles, 64.0, 64.0, [1, 2, 3, u8::MAX], None, 1.6);
        assert!(
            boundary_w[0] > 0.15 && boundary_w[0] < 0.85 && boundary_w[1] > 0.15,
            "expected softened boundary weights, got {boundary_w:?}"
        );
        assert!(
            (boundary_w[0] + boundary_w[1] + boundary_w[2] - 1.0).abs() < 1e-5
                && boundary_w[3] == 0.0,
            "road slot 3 must stay strictly zero under blur: {boundary_w:?}"
        );

        assert_road_blend_orm_height_invariants();
    }

    fn assert_road_blend_orm_height_invariants() {
        let mut diff = vec![120u8; 16 * 16 * 4];
        diff[0] = 20;
        diff[1] = 20;
        diff[2] = 20;
        diff[4] = 230;
        diff[5] = 230;
        diff[6] = 230;
        let (_, orm) =
            build_road_blend_orm_rgba(&diff, 16, None, None, RoadSurfaceClass::GravelOrDirt);
        let min_ao = orm.as_chunks::<4>().0.iter().map(|p| p[0]).min().unwrap();
        let mean_h: f32 = orm
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| f32::from(p[2]))
            .sum::<f32>()
            / (orm.len() / 4) as f32;
        assert!(min_ao >= 185, "expected RoadBlend AO >= 185, got {min_ao}");
        assert!(
            (140.0..=156.0).contains(&mean_h),
            "expected proud centered RoadBlend height ~148, got {mean_h}"
        );
        // Tarmac RoadBlend height sits lower (~118, clamp [84, 158]) so pebbles poke through.
        let (_, tarmac_orm) =
            build_road_blend_orm_rgba(&diff, 16, None, None, RoadSurfaceClass::Tarmac);
        let tarmac_mean_h: f32 = tarmac_orm
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| f32::from(p[2]))
            .sum::<f32>()
            / (tarmac_orm.len() / 4) as f32;
        assert!(
            (110.0..=126.0).contains(&tarmac_mean_h) && tarmac_mean_h < mean_h - 20.0,
            "expected tarmac RoadBlend height ~118 below gravel {mean_h}, got {tarmac_mean_h}"
        );
    }

    #[test]
    fn world_space_cobble_submesh_selects_ws_uris_and_planar_uvs() {
        let mut props = BTreeMap::new();
        props.insert(
            "MaterialMap1".to_string(),
            wrcg_formats::prm::PrmMatValue::Str("DATA:/ROADS/RS_COBBLE.PTX".to_string()),
        );
        props.insert(
            "MaterialWorldMap".to_string(),
            wrcg_formats::prm::PrmMatValue::Str(
                "DATA:/ROADS/WS_COBBLESTONE_SANDY_BROWN_01_DIFF.PTX".to_string(),
            ),
        );
        props.insert(
            "NormalWorldMap".to_string(),
            wrcg_formats::prm::PrmMatValue::Str(
                "DATA:/ROADS/WS_COBBLESTONE_SANDY_BROWN_01_NRM.PTX".to_string(),
            ),
        );
        props.insert(
            "MaterialIORWorldMap".to_string(),
            wrcg_formats::prm::PrmMatValue::Str(
                "DATA:/ROADS/WS_COBBLESTONE_SANDY_BROWN_01_IOR.PTX".to_string(),
            ),
        );
        let pm = wrcg_formats::prm::PrmMaterial {
            shader: "PROCEDURALROAD.PMA".to_string(),
            flags: 0,
            properties: props,
        };
        let sub = PrmSubmesh {
            geom_index: 0,
            material_index: 0,
            positions: vec![[0.0, 0.0, 0.0], [6.8, 0.0, 0.0], [0.0, 6.8, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uv_raw: vec![[0, 0, 0, 0], [410, 3686, 0, 0], [3277, 819, 0, 0]],
            tangents_raw: Vec::new(),
            colors_raw: vec![[255, 0, 0, 255]; 3],
            wet_raw: Vec::new(),
            indices: vec![0, 1, 2],
        };
        assert!(is_world_space_paving_submesh(&sub, &pm));
        let (d, n, o) = select_world_space_paving_texture_uris(Some(&pm), None);
        assert_eq!(
            d,
            Some("DATA:/ROADS/WS_COBBLESTONE_SANDY_BROWN_01_DIFF.PTX")
        );
        assert_eq!(n, Some("DATA:/ROADS/WS_COBBLESTONE_SANDY_BROWN_01_NRM.PTX"));
        assert_eq!(o, Some("DATA:/ROADS/WS_COBBLESTONE_SANDY_BROWN_01_IOR.PTX"));

        let tile_m = world_cobble_tile_m(6.0);
        assert!(
            (tile_m - 3.4 * 1.12).abs() < 1e-4,
            "expected ~12% bumped cobble tile size, got {tile_m}"
        );
        let span = tile_m * 2.0;
        let mut sec1 = [Section1RoadTri {
            pos: [[0.0, 0.0, 1.0], [span, 0.0, 1.0], [0.0, span, 1.0]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot: 0,
        }];
        let mut grid = HashMap::new();
        grid.insert((0, 0), vec![0u32]);
        let overlay = WorldSpacePavingOverlay {
            tris: vec![WorldPavingTri {
                pts_xy: [[0.0, 0.0], [span, 0.0], [0.0, span]],
                slot_idx: 2,
                tile_m,
            }],
            grid,
            cell_m: 16.0,
        };
        overlay.rewrite_section1_tris(&mut sec1);
        assert_eq!(sec1[0].material_slot, 2);
        assert!((sec1[0].uv0[1][0] - 2.0).abs() < 1e-4);
        assert!((sec1[0].uv0[2][1] - 2.0).abs() < 1e-4);
    }

    #[test]
    fn road_orm_ao_floor_lifts_gravel_to_185_and_tarmac_to_150() {
        let mut gravel = vec![0u8, 100, 99, 10, 255, 255, 12, 200];
        clamp_road_orm_rgba8_for_surface(&mut gravel, RoadSurfaceClass::GravelOrDirt);
        assert_eq!(gravel[0], 185);
        assert_eq!(gravel[1], ROAD_GRAVEL_ORM_ROUGH_MIN);
        assert_eq!(gravel[2], 0);
        assert_eq!(gravel[3], 255);
        assert_eq!(gravel[4], 255);
        assert_eq!(gravel[5], ROAD_GRAVEL_ORM_ROUGH_MAX);

        let mut tarmac = vec![0u8, 100, 50, 10];
        clamp_road_orm_rgba8_for_surface(&mut tarmac, RoadSurfaceClass::Tarmac);
        assert_eq!(tarmac[0], 150);
        assert_eq!(tarmac[1], ROAD_TARMAC_ORM_ROUGH_MIN);
    }

    #[test]
    fn corridor_filter_exempts_far_horizon_mountains_and_coastal_cities() {
        let route = vec![
            RoutePoint {
                pos: DVec3::new(0.0, 0.0, 0.0),
                s_m: 0.0,
            },
            RoutePoint {
                pos: DVec3::new(100.0, 0.0, 0.0),
                s_m: 100.0,
            },
        ];
        let mk_prop = |node: &str, psi: &str, x: f32| PlacedPropInstance {
            node_id: 1,
            node_name: node.to_string(),
            psi_path: psi.to_string(),
            p3d_path: None,
            world_transform: Mat4::from_translation(Vec3::new(x, 0.0, 0.0)),
            materials: Vec::new(),
            simple_colliders: Vec::new(),
            has_triangle_mesh_collider: false,
            max_visible_distance: None,
            is_static_baked: false,
            custom_color: None,
            is_water: false,
        };
        let mut ir = StageSourceIr {
            level: "FR_TEST".to_string(),
            plm_path: String::new(),
            plm_version: 0,
            plm_node_count: 0,
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::ZERO,
            route_info: wrcg_formats::stage_extract::RouteWindowInfo {
                spline_name: "SS1".to_string(),
                closed: false,
                control_point_count: 2,
                start_s_m: 0.0,
                end_s_m: 100.0,
                total_length_m: 100.0,
                start_marker: None,
                end_marker: None,
            },
            route_centerline: route.clone(),
            prm_assets: Vec::new(),
            prop_catalog: BTreeMap::new(),
            prop_instances: vec![
                mk_prop("FAR_MTN", "DATA:/LANDSCAPES/FR_FAR_MOUNTAIN_02.PSI", 5000.0),
                mk_prop("CITY", "DATA:/PROPS/PT_CITY01_SLOPE.PSI", 5000.0),
                mk_prop("SIBLING_BARREL", "DATA:/PROPS/BARREL_01.PSI", 5000.0),
            ],
            decals: Vec::new(),
            terrain_layers: Vec::new(),
            terrain_tiling: 4.0,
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
        };
        let (_, dropped) = filter_ir_to_active_stage_corridor(&mut ir, &route, 500.0);
        assert_eq!(dropped, 1, "only non-horizon sibling prop should be culled");
        let kept: Vec<&str> = ir
            .prop_instances
            .iter()
            .map(|p| p.psi_path.as_str())
            .collect();
        assert!(kept.contains(&"DATA:/LANDSCAPES/FR_FAR_MOUNTAIN_02.PSI"));
        assert!(kept.contains(&"DATA:/PROPS/PT_CITY01_SLOPE.PSI"));
        assert!(!prop_within_route_xy_cm(
            [5000.0, 0.0],
            [0.0; 3],
            &[[0.0, 0.0, 0.0]],
            HORIZON_COLLISION_MAX_ROUTE_DIST_CM
        ));
    }

    #[test]
    fn pebbles_birch_curb_tiling_and_inverted_normal_axis_autofix() {
        assert_eq!(
            classify_pws_veg_species(
                "PEBBLES",
                Some("DATA:/VEG/PEBBLES_M_06.PSI"),
                false,
                FoliageRegion::Savanna,
            ),
            native_flora_species_key("DATA:/VEG/PEBBLES_M_06.PSI")
        );
        assert!(
            (groundcover_stone_or_pebble_clear_m("native_flora:PEBBLES_M_06") - 0.35).abs() < 1e-5
        );
        assert_eq!(
            classify_pws_veg_species(
                "BIRCH_S_01",
                Some("DATA:/VEG/TREE/BIRCH/BIRCH_S_01.PSI"),
                true,
                FoliageRegion::CentralEurope,
            ),
            "birch"
        );
        assert!(is_static_sidewalk_or_gutter_prop(
            "CURB_CEMENT_01",
            "DATA:/PROPS/CURB_CEMENT_01_MIDDLE_01.PSI",
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.3),
        ));
        assert!(is_static_sidewalk_or_gutter_prop(
            "WrcgProp_01183_ROUNDABOUT_2",
            "DATA:/PROPS/ROUNDABOUT_2.PSI",
            Vec3::new(-2.0, -2.0, 0.0),
            Vec3::new(2.0, 2.0, 0.25),
        ));
        assert_eq!(SERVICE_PARK_LAYER_MAX_DIM, 2048);
        let gravel_layer = PlmTerrainLayer {
            index: 0,
            name: "Gravel".to_string(),
            diffuse_map: None,
            normal_map: None,
            physics_material: None,
            tint_rgba: [1.0; 4],
            roughness: 0.9,
            specular: 0.08,
        };
        assert!((service_park_layer_size_m(&gravel_layer, 4.0) - 2.4).abs() < 1e-5);
        assert!((service_park_layer_size_m(&gravel_layer, 6.0) - 3.4).abs() < 1e-5);

        // Synthetic heightmap with smooth periodic relief where X normal is flipped (+corr) and Y is DirectX (-corr).
        let dim = 32u32;
        let mut diff = vec![0u8; (dim * dim * 4) as usize];
        let mut nrm = vec![0u8; (dim * dim * 4) as usize];
        let h_at = |x: u32, y: u32| -> f32 {
            let ax = x as f32 / dim as f32 * std::f32::consts::TAU;
            let ay = y as f32 / dim as f32 * std::f32::consts::TAU;
            128.0 + 70.0 * ax.sin() + 70.0 * ay.sin()
        };
        for y in 0..dim {
            for x in 0..dim {
                let idx = ((y * dim + x) * 4) as usize;
                diff[idx + 3] = h_at(x, y).round().clamp(0.0, 255.0) as u8;
                let dhdx = h_at((x + 1) % dim, y) - h_at((x + dim - 1) % dim, y);
                let dhdy = h_at(x, (y + 1) % dim) - h_at(x, (y + dim - 1) % dim);
                // X intentionally inverted (+dhdx), Y correct DirectX -Y (-dhdy).
                nrm[idx] = (128.0 + dhdx * 2.0).round().clamp(0.0, 255.0) as u8;
                nrm[idx + 1] = (128.0 - dhdy * 2.0).round().clamp(0.0, 255.0) as u8;
                nrm[idx + 2] = 255;
                nrm[idx + 3] = 255;
            }
        }
        let orig_x = nrm[0];
        let orig_y = nrm[1];
        let (fx, fy) = fix_inverted_normal_axes_from_heightmap(&mut nrm, dim, dim, &diff, dim, dim);
        assert!(fx && !fy, "expected X-only flip, got fx={fx} fy={fy}");
        assert_eq!(nrm[0], 255 - orig_x);
        assert_eq!(nrm[1], orig_y);

        // Flat alpha must be left untouched.
        let flat_diff = vec![255u8; (dim * dim * 4) as usize];
        let (fx2, fy2) =
            fix_inverted_normal_axes_from_heightmap(&mut nrm, dim, dim, &flat_diff, dim, dim);
        assert!(!fx2 && !fy2);
    }

    fn mk_test_road_slot(surface_class: RoadSurfaceClass, has_blend: bool) -> RoadSimpleCookedSlot {
        RoadSimpleCookedSlot {
            material_ref: StaticMeshMaterialRef {
                package_path: "/Game/Test/MI_Road".to_string(),
                asset_name: "MI_Road".to_string(),
                slot_name: "RoadMat".to_string(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
            v_scale: 1.0,
            diffuse_uri_key: String::new(),
            road_blend_layer: has_blend.then(TerrainPbrLayerSpec::default),
            surface_class,
        }
    }

    #[test]
    fn road_blend_slot_activates_only_on_tarmac_and_never_leaks_world_pave_to_gravel() {
        let mk_tri = |slot: u16| Section1RoadTri {
            pos: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0; 2]; 3],
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot: slot,
        };
        let tarmac_slots = [mk_test_road_slot(RoadSurfaceClass::Tarmac, true)];
        let gravel_slots = [mk_test_road_slot(RoadSurfaceClass::GravelOrDirt, true)];
        let snow_slots = [mk_test_road_slot(RoadSurfaceClass::Snow, true)];
        let pt06_slots = [
            mk_test_road_slot(RoadSurfaceClass::GravelOrDirt, false),
            mk_test_road_slot(RoadSurfaceClass::Tarmac, true),
        ];

        assert!(select_tile_road_blend_slot(&[mk_tri(0)], &tarmac_slots, &[43.0], false).is_some());
        assert!(select_tile_road_blend_slot(&[], &tarmac_slots, &[43.0], false).is_some());
        assert!(select_tile_road_blend_slot(&[mk_tri(0)], &tarmac_slots, &[43.0], true).is_none());
        assert!(
            select_tile_road_blend_slot(&[mk_tri(0)], &gravel_slots, &[120.0], false).is_none()
        );
        assert!(select_tile_road_blend_slot(&[mk_tri(0)], &snow_slots, &[200.0], true).is_none());
        // On gravel stages carrying a cobble `WorldPave` slot (`pt_06`), empty-sec1 or gravel
        // tiles must never inherit slot 1's `Material4`, while cobble plaza tiles still do.
        assert!(select_tile_road_blend_slot(&[], &pt06_slots, &[120.0, 60.0], false).is_none());
        assert!(
            select_tile_road_blend_slot(&[mk_tri(0)], &pt06_slots, &[120.0, 60.0], false).is_none()
        );
        // `emit_single_road_simple_slot` is the single source of truth for URI+luma gating of
        // `road_blend_layer`; `select_tile_road_blend_slot` honors `road_blend_layer.is_some()`.
        let mut skipped_panzer = mk_test_road_slot(RoadSurfaceClass::Tarmac, false);
        skipped_panzer.diffuse_uri_key = "data:/roads/de_panzerplatte_01.ptx".to_string();
        let mut skipped_bright_concrete = mk_test_road_slot(RoadSurfaceClass::Tarmac, false);
        skipped_bright_concrete.diffuse_uri_key = "data:/roads/rs_concrete_01.ptx".to_string();
        let mut dark_concrete_asphalt = mk_test_road_slot(RoadSurfaceClass::Tarmac, true);
        dark_concrete_asphalt.diffuse_uri_key = "data:/roads/es_concrete_01.ptx".to_string();
        assert!(
            select_tile_road_blend_slot(&[mk_tri(0)], &[skipped_panzer], &[98.0], false).is_none()
        );
        assert!(
            select_tile_road_blend_slot(&[mk_tri(0)], &[skipped_bright_concrete], &[83.0], false)
                .is_none()
        );
        let dark_choice =
            select_tile_road_blend_slot(&[mk_tri(0)], &[dark_concrete_asphalt], &[43.0], false)
                .expect("dark concrete asphalt must keep RoadBlend");
        assert!((dark_choice.mean_srgb_luma - 43.0).abs() < 1e-4);
    }

    #[test]
    fn organic_road_edge_alpha_mask_feathers_organically_and_wraps_in_v() {
        for surface in [RoadSurfaceClass::GravelOrDirt, RoadSurfaceClass::Snow] {
            let (w, h) = (256u32, 256u32);
            let mut rgba = vec![140u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    // Varying pebble luminance along V and U so pebble_bias participates.
                    let lum = if ((x * 13 + y * 29) % 17) < 3 {
                        220u8
                    } else if ((x * 7 + y * 11) % 13) == 0 {
                        70u8
                    } else {
                        140u8
                    };
                    rgba[i] = lum;
                    rgba[i + 1] = lum;
                    rgba[i + 2] = lum;
                    rgba[i + 3] = 255;
                }
            }
            apply_organic_road_edge_alpha_mask(&mut rgba, w, h, surface, 0, None);
            let band = if surface == RoadSurfaceClass::Snow {
                MASKED_ROAD_EDGE_BAND_SNOW
            } else {
                MASKED_ROAD_EDGE_BAND_GRAVEL
            };
            let mut band_alphas = Vec::new();
            let mut below_clip = false;
            let mut above_clip = false;
            for y in 0..h {
                for x in 0..w {
                    let a = rgba[((y * w + x) * 4 + 3) as usize];
                    let u = (x as f32 + 0.5) / w as f32;
                    if x < 2 || x + 2 >= w {
                        assert_eq!(a, 0, "outermost 2 cols must be 0 at ({x},{y})");
                    } else if (0.15..=0.85).contains(&u) {
                        assert_eq!(a, 255, "inner road track must remain opaque at ({x},{y})");
                    } else if u.min(1.0 - u) < band {
                        band_alphas.push(a);
                        below_clip |= a < 85;
                        above_clip |= a > 85;
                    }
                }
            }
            assert!(
                below_clip && above_clip,
                "edge band must cross OpacityMaskClipValue=85 for {surface:?}"
            );
            let min_a = *band_alphas.iter().min().unwrap();
            let max_a = *band_alphas.iter().max().unwrap();
            assert!(
                max_a > min_a + 150,
                "expected organic variation across edge band"
            );

            // Check V-wrap continuity: seam delta |y=0 - y=h-1| stays on the same order as |y=0 - y=1|.
            let mut seam_max = 0i32;
            for x in 2..(w - 2) {
                let a0 = i32::from(rgba[(x * 4 + 3) as usize]);
                let alast = i32::from(rgba[(((h - 1) * w + x) * 4 + 3) as usize]);
                seam_max = seam_max.max((a0 - alast).abs());
            }
            let mut adj_max = 0i32;
            for y in 0..(h - 1) {
                for x in 2..(w - 2) {
                    let a0 = i32::from(rgba[((y * w + x) * 4 + 3) as usize]);
                    let a1 = i32::from(rgba[(((y + 1) * w + x) * 4 + 3) as usize]);
                    adj_max = adj_max.max((a0 - a1).abs());
                }
            }
            assert!(
                seam_max <= adj_max + 20,
                "V-wrap seam jump {seam_max} must match interior step {adj_max} for {surface:?}"
            );
        }
    }

    #[test]
    fn hazel_tree_psi_routes_to_native_flora_override() {
        assert_eq!(
            classify_pws_veg_species(
                "HAZEL_01",
                Some("WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/HAZEL/HAZEL_02.PSI"),
                true,
                FoliageRegion::CentralEurope,
            ),
            "native_flora:HAZEL_02"
        );
        assert_ne!(
            classify_pws_veg_species(
                "HAZEL_01",
                Some("WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/HAZEL/HAZEL_02.PSI"),
                true,
                FoliageRegion::NordicSnow,
            ),
            "native_flora:HAZEL_02"
        );
        assert_ne!(
            classify_pws_veg_species(
                "HAZEL_01",
                Some("WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/HAZEL/HAZEL_02_BARE.PSI"),
                true,
                FoliageRegion::CentralEurope,
            ),
            "native_flora:HAZEL_02_BARE"
        );
    }

    #[test]
    fn seat_visual_section0_recesses_tarmac_shoulders_and_keeps_gravel_uniform() {
        // 4x2 terrain grid spanning x = [0, 6], y = [0, 4] at z = 10.0.
        let mut pos = Vec::new();
        for iy in 0..=2 {
            for ix in 0..=3 {
                pos.push([ix as f32 * 2.0, iy as f32 * 2.0, 10.0]);
            }
        }
        let mut tris = Vec::new();
        for iy in 0..2u32 {
            for ix in 0..3u32 {
                let v00 = iy * 4 + ix;
                let v10 = v00 + 1;
                let v01 = v00 + 4;
                let v11 = v01 + 1;
                tris.push([v00, v10, v11]);
                tris.push([v00, v11, v01]);
            }
        }
        let layers = vec![0u8; tris.len()];
        let sec1_gravel = [
            ([0.5, 0.0, 10.0], [5.5, 0.0, 10.0], [5.5, 4.0, 10.0]),
            ([0.5, 0.0, 10.0], [5.5, 4.0, 10.0], [0.5, 4.0, 10.0]),
        ];
        let mut edge_pos = pos.clone();
        edge_pos[4] = [0.6, 2.0, 10.0]; // 0.1 m inside c0
        let (sc_masked, masked_vis) = seat_visual_section0_for_road_edges(
            &edge_pos,
            &tris,
            &layers,
            &sec1_gravel,
            &sec1_gravel,
            false,
            true,
        );
        assert!(sc_masked.is_none());
        assert!(
            matches!(masked_vis, std::borrow::Cow::Borrowed(_)),
            "masked outer-drape stages must skip 2.0 m recess pass with zero potholes"
        );
        for (i, (got, want)) in masked_vis.iter().zip(edge_pos.iter()).enumerate() {
            assert_eq!(
                got[2].to_bits(),
                want[2].to_bits(),
                "masked vertex {i} changed during 2.0 m pass: got {} want {}",
                got[2],
                want[2]
            );
        }

        // Tarmac: sec1 spans x = [2.5, 5.5]; shoulder extends to x = [0.5, 5.5].
        let sec1_tarmac = [
            ([2.5, 0.0, 10.0], [5.5, 0.0, 10.0], [5.5, 4.0, 10.0]),
            ([2.5, 0.0, 10.0], [5.5, 4.0, 10.0], [2.5, 4.0, 10.0]),
        ];
        let road_full = [
            ([0.5, 0.0, 10.0], [5.5, 0.0, 10.0], [5.5, 4.0, 10.0]),
            ([0.5, 0.0, 10.0], [5.5, 4.0, 10.0], [0.5, 4.0, 10.0]),
        ];
        let (sc_tarmac, tarmac_vis) = seat_visual_section0_for_road_edges(
            &pos,
            &tris,
            &layers,
            &sec1_tarmac,
            &road_full,
            true,
            false,
        );
        assert!(sc_tarmac.is_some());
        // Vertex (2,2) sits strictly under the tarmac outer shoulder (not sec1) -> -0.7 cm recess.
        assert!(
            (tarmac_vis[5][2] - 9.993).abs() < 1e-4,
            "expected tarmac shoulder vertex at -0.7 cm, got {}",
            tarmac_vis[5][2]
        );
        // Vertex (0,2) is outside the entire road -> stays 0.0 cm flush.
        assert!((tarmac_vis[4][2] - 10.0).abs() < 1e-5);
    }

    #[test]
    fn pws_pebbles_reject_steep_cliff_slopes_and_warm_chalk_white_diffuse() {
        let build_slope_sampler = |normal_z: f32| {
            let dz_dx = (1.0 - normal_z * normal_z).sqrt() / normal_z;
            let pos = [
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 10.0 * dz_dx],
                [10.0, 10.0, 10.0 * dz_dx],
                [0.0, 10.0, 0.0],
            ];
            let tris = [[0u32, 1, 2], [0, 2, 3]];
            TerrainSurfaceSampler::build(&pos, &tris, &[0u8, 0])
        };
        let inst = PwsVegetationInstance {
            x_m: 5.0,
            y_m: 5.0,
            z_m: 0.0,
            yaw_deg: 0.0,
            scale: 1.0,
            type_index: 1,
            is_section_d_tree: false,
        };
        let steep = build_slope_sampler(0.55);
        let gentle = build_slope_sampler(0.95);
        assert!(is_pws_pebble_slope_rejected(
            &inst,
            "PEBBLES",
            "native_flora:PEBBLES_M_01",
            Some(&steep),
        ));
        assert!(!is_pws_pebble_slope_rejected(
            &inst,
            "PEBBLES",
            "native_flora:PEBBLES_M_01",
            Some(&gentle),
        ));
        // Generic raw name still rejects when classified species is a native pebble.
        assert!(is_pws_pebble_slope_rejected(
            &inst,
            "SCATTER_01",
            "native_flora:PEBBLES_M_06",
            Some(&steep),
        ));
        // Non-stone vegetation is untouched by the pebble slope gate.
        assert!(!is_pws_pebble_slope_rejected(
            &inst,
            "BUSH_01",
            "shrub",
            Some(&steep),
        ));

        // Bright chalk-white limestone diffuse (> 0.18 linear) scales down toward 0.14 linear
        // and warms toward Mediterranean tan-grey without crushing to black.
        let mut chalk = [220u8, 222, 226, 255, 220, 222, 226, 255];
        let chalk_plan =
            plan_native_pebble_diffuse_adjustment(&chalk, NATIVE_PEBBLE_DEFAULT_WARM_RGB, false);
        assert!(!chalk_plan.is_empty());
        apply_diffuse_adjustment(&mut chalk, chalk_plan);
        let chalk_luma = linear_luma(
            srgb_to_linear(f32::from(chalk[0]) / 255.0),
            srgb_to_linear(f32::from(chalk[1]) / 255.0),
            srgb_to_linear(f32::from(chalk[2]) / 255.0),
        );
        assert!(
            (chalk_luma - NATIVE_PEBBLE_TARGET_LUMA).abs() < 0.015,
            "expected chalk pebble luma near 0.14, got {chalk_luma:.4} ({chalk:?})"
        );
        assert!(
            chalk[0] > chalk[1] && chalk[1] > chalk[2],
            "expected warmed tan-grey pebble chroma, got {chalk:?}"
        );
        // Snow stages leave bright pebbles untouched.
        assert!(
            plan_native_pebble_diffuse_adjustment(
                &[220, 222, 226, 255],
                NATIVE_PEBBLE_DEFAULT_WARM_RGB,
                true
            )
            .is_empty()
        );
        // Dark warm brown pebble (Kenya PEBBLES_M_06 style, luma ~0.126 <= 0.18) stays untouched.
        let warm_brown = [120u8, 95, 70, 255, 120, 95, 70, 255];
        assert!(
            plan_native_pebble_diffuse_adjustment(
                &warm_brown,
                NATIVE_PEBBLE_DEFAULT_WARM_RGB,
                false
            )
            .is_empty()
        );
    }

    #[test]
    fn post_bake_section0_bulge_depression_clamps_under_masked_sec1_and_matches_tile_borders() {
        let shift_m = [0.0, 0.0, 0.0];
        let mk_tile = |tile_x: i32, x_range: [f32; 2]| {
            let mut positions_cm = Vec::new();
            let mut normals = Vec::new();
            let xs = [
                x_range[0],
                f32::midpoint(x_range[0], x_range[1]),
                x_range[1],
            ];
            let ys = [0.0f32, 1.0, 2.0];
            for &y in &ys {
                for &x in &xs {
                    // Bulging +25 mm crest at y=1.0, flat z=10.0 elsewhere.
                    let z = if (y - 1.0).abs() < 1e-4 { 10.025 } else { 10.0 };
                    positions_cm.push([x * 100.0, -y * 100.0, z * 100.0]);
                    normals.push([0.0, 0.0, 1.0]);
                }
            }
            // Add a huge +150 mm spike on x_range[0] at y=1.0 only if we test clamping separately.
            let mut indices = Vec::new();
            for r in 0..2u32 {
                for c in 0..2u32 {
                    let i = r * 3 + c;
                    indices.extend_from_slice(&[i, i + 1, i + 4, i, i + 4, i + 3]);
                }
            }
            TerrainTile {
                tile_x,
                tile_y: 0,
                positions_cm,
                normals,
                indices,
            }
        };
        // Two tiles sharing border at x = 128.0 m.
        let mut tiles = vec![mk_tile(0, [126.0, 128.0]), mk_tile(1, [128.0, 130.0])];
        // Add a +120 mm bulge inside masked ribbon on tile 1 to verify max -80 mm bound.
        tiles[1].positions_cm[4][2] = 10.120 * 100.0;
        // Add a lower-deck hairpin triangle 5 m below terrain (must NOT depress terrain).
        // `edge_u` runs 0.0 at x=126.0 -> 0.08 at x=128.0 (translucent fringe on shared border,
        // capped at -8 mm) -> 0.12 at x=129.0 (opaque interior, capped at -80 mm) -> 0.16 at x=130.0.
        let masked_tris = vec![
            Section1RoadTri {
                pos: [
                    [126.0, 0.0, 10.003],
                    [130.0, 0.0, 10.003],
                    [130.0, 2.0, 10.003],
                ],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [0.16, 0.0], [0.16, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.16, 0.16],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [
                    [126.0, 0.0, 10.003],
                    [130.0, 2.0, 10.003],
                    [126.0, 2.0, 10.003],
                ],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [0.16, 1.0], [0.0, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.16, 0.0],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[125.0, -1.0, 5.0], [131.0, -1.0, 5.0], [128.0, 3.0, 5.0]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [0.16, 0.0], [0.08, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.16, 0.08],
                material_slot: 0,
            },
        ];
        let depressed =
            depress_section0_bulges_under_masked_section1(&mut tiles, &masked_tris, shift_m);
        assert!(depressed >= 4);
        // Shared border vertex at (128, 1.0): tile 0 col 2 row 1 (idx 5) == tile 1 col 0 row 1 (idx 3).
        // Pass A clamps eu=0.08 to s1 - 3 mm (10.000); Pass B floor keeps it >= s1 - 6 mm (9.997).
        let z_left = tiles[0].positions_cm[5][2] * 0.01;
        let z_right = tiles[1].positions_cm[3][2] * 0.01;
        let min_fringe_z = 10.003 - MASKED_SEC0_FRINGE_PASS_B_FLOOR_M;
        let max_fringe_z = 10.003 - masked_sec0_vertex_margin_m(0.08);
        assert!(
            z_left >= min_fringe_z - 1e-5
                && z_left <= max_fringe_z + 1e-5
                && z_left.to_bits() == z_right.to_bits(),
            "shared border in fringe (eu=0.08) must sit in [{min_fringe_z}, {max_fringe_z}] and match across tiles, got {z_left} vs {z_right}"
        );
        // Corner (126.0, 0.0) sits at edge_u = 0.0 inside masked_tris[0] (z = 10.003), staying
        // within [-6 mm, -3 mm] of s1 (zero poke, zero crater).
        let z_corner = tiles[0].positions_cm[0][2] * 0.01;
        assert!(
            z_corner >= min_fringe_z - 1e-5 && z_corner <= max_fringe_z + 1e-5,
            "corner at edge_u=0.0 must stay in [{min_fringe_z}, {max_fringe_z}], got {z_corner}"
        );
        // +120 mm bulge at opaque eu=0.12 clears cleanly under the 0.25 m cap (no residual poke).
        let z_cleared = tiles[1].positions_cm[4][2] * 0.01;
        let expected_cleared = 10.003 - masked_sec0_vertex_margin_m(0.12);
        assert!(
            (z_cleared - expected_cleared).abs() < 1e-4,
            "expected opaque eu=0.12 +120 mm bulge to seat at {expected_cleared}, got {z_cleared}"
        );
        // Recomputed normals on modified vertices remain unit +Z upward.
        assert!(tiles[0].normals[5][2] > 0.99);
    }

    #[test]
    fn tarmac_shoulder_vc_clamps_to_full_road_near_wall_and_feathers_in_open() {
        let wall_tris = vec![([10.0, -5.0, 9.5], [11.0, -5.0, 9.5], [11.0, 15.0, 14.0])];
        let grid = WallCurbProximityGrid::build(&wall_tris);
        let tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![[0.0, 0.0, 1000.0]],
            normals: vec![[0.0, 0.0, 1.0]],
            indices: Vec::new(),
        };
        let shoulder = [Section1RoadTri {
            // v0 = near wall (x=9.5, d=0.5 m), v1 = open (x=2.0, d=8.0 m), v2 = inner (t_out=0.0)
            pos: [[9.5, 5.0, 10.0], [2.0, 5.0, 10.0], [5.0, 5.0, 10.0]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[1.0, 0.0], [0.0, 0.0], [0.2, 0.0]],
            outer_weight: [1.0, 1.0, 0.0],
            edge_u: [0.0, 0.0, 0.2],
            material_slot: 0,
        }];
        let spt = ServiceParkTerrainSharedAssets {
            layers: BTreeMap::new(),
            valid_layer_ids: vec![0],
            roadside_layer_id: 0,
            roadside_mean_linear_rgb: None,
            roadside_is_olive: false,
            layer_zero_id: None,
            macro_var_mask: ("/Game/Test/Mask".into(), "Mask".into()),
            tarmac_layer_ids: [false; 128],
            surface_class: RoadSurfaceClass::Tarmac,
        };
        let terrain = empty_test_extracted_terrain("IT", Vec::new());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!("acr_builder_wall_vc_{}", std::process::id()));
        let wrcg_fs = WrcgFs::new(tmp.clone(), tmp.clone());
        let donors = DonorClonerPool::open(Path::new(env!("CARGO_MANIFEST_DIR")));
        let input = test_planar_road_cook_input(&pool, &wrcg_fs, &terrain, &tmp, &donors);
        let bp = road_blend_surface_params(RoadSurfaceClass::Tarmac);
        let ServiceParkTileVertexColors { shoulder_vc, .. } =
            compute_service_park_tile_vertex_colors(
                &ServiceParkTileBakeArgs {
                    tile: &tile,
                    tx_tok: "P0",
                    ty_tok: "P0",
                    bounds_m: [0.0, 0.0, 128.0],
                    touches_road: true,
                    shoulder_tris: &shoulder,
                    padded_shoulder_tris: &[],
                    clipped_sec1: &[],
                    road_simple_slots: &[],
                    road_simple_slot_lumas: &[],
                    road_tris: &[],
                    wall_curb_grid: Some(&grid),
                    road_blend_slot: Some(TileRoadBlendChoice {
                        slot_idx: 0,
                        layer: TerrainPbrLayerSpec::default(),
                        params: bp,
                        mean_srgb_luma: 43.0,
                    }),
                    is_snow: false,
                    spt: &spt,
                },
                &input,
                [0, 0, 0, 0],
            );
        // `encode_service_park_terrain_vc_bgra_with_macro` packs slot 3 (`w_road`) into BGRA[3].
        assert_eq!(
            shoulder_vc[0][0][3], 255,
            "wall-bounded tarmac shoulder vertex must clamp w_road = 1.0"
        );
        assert!(
            shoulder_vc[0][1][3] < 100,
            "open tarmac shoulder vertex must stay feathered (~0.18), got {}",
            shoulder_vc[0][1][3]
        );
    }

    #[test]
    fn inclined_retaining_wall_exempts_pws_ground_veg_and_preserves_authored_z() {
        let inclined_wall = PropObstacleObb {
            center_xy_m: [260.0, 260.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            // WALL_05_INCLINED_MIDDLE_2_IT.PSI: span = 6.16 m < PWS_CLIFF_MIN_SPAN_M (8.0 m).
            half_extents_m: [1.50, 3.08],
            min_z_m: 356.78,
            max_z_m: 362.22,
            is_building: false,
        };
        let house = PropObstacleObb {
            center_xy_m: [280.0, 260.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [3.0, 3.0],
            min_z_m: 356.0,
            max_z_m: 364.0,
            is_building: true,
        };
        let obstacles = [inclined_wall, house];
        let inclined_only = [inclined_wall];
        let grid = PwsPropObstacleGrid::build_with_inclined_walls(&obstacles, &inclined_only);
        assert!(
            !grid.blocks_ground_veg(260.0, 260.0, 356.63),
            "WALL_05_INCLINED_MIDDLE_2_IT.PSI (span=6.16 m) must not block wall-face ground veg"
        );
        assert!(
            grid.blocks_ground_veg(280.0, 260.0, 358.0),
            "buildings (is_building = true) must continue blocking ground veg"
        );
        // End-to-end check: wall-face AZALEA survives and keeps authored z_m = 356.63 instead of
        // snapping to the flat terrain surface at z = 358.50.
        let terrain = ExtractedTerrain {
            vegetation_ground: vec![PwsVegetationInstance {
                type_index: 18,
                x_m: 260.0,
                y_m: 260.0,
                z_m: 356.63,
                yaw_deg: 0.0,
                scale: 1.0,
                is_section_d_tree: false,
            }],
            ..empty_test_extracted_terrain("IT", Vec::new())
        };
        let veg_types = [PlmVegetationType {
            index: 18,
            name: "AZALEA".into(),
            min_scale: 0.8,
            max_scale: 1.2,
        }];
        let mut uris = BTreeMap::new();
        uris.insert(
            18u8,
            "WIN32/GRAPH/VEG/BUSH/NICOTIANAGLAUCA_BUSH1.PSI".into(),
        );
        let pos = [
            [250.0, 250.0, 358.5],
            [270.0, 250.0, 358.5],
            [270.0, 270.0, 358.5],
            [250.0, 270.0, 358.5],
        ];
        let sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2], [0, 2, 3]], &[0, 0]);
        let z_filter = VegetationZFilter::from_stage(Some(&terrain), None, &[]);
        let (mut grouped, mut foliage) = (BTreeMap::new(), Vec::new());
        extract_vegetation_from_pws(
            &terrain,
            &veg_types,
            [0.0, 0.0, 0.0],
            &z_filter,
            &PwsGrassPlacement {
                region: FoliageRegion::Mediterranean,
                surface_sampler: Some(&sampler),
                road_clearance: None,
                vegetation_asset_uris: Some(&uris),
                prop_obstacles: &[inclined_wall, house],
                inclined_wall_obbs: &[inclined_wall],
                terrain_layers: &[],
                is_gravel: false,
            },
            &mut grouped,
            &mut foliage,
        );
        assert_eq!(
            foliage.len(),
            1,
            "wall-face AZALEA must survive: {foliage:?}"
        );
        let got_z_m = foliage[0].position_cm[2] * 0.01;
        assert!(
            (got_z_m - 356.63).abs() < 1e-3,
            "wall-face AZALEA must keep authored z_m=356.63, got {got_z_m:.3}"
        );
    }

    #[test]
    fn depress_section0_pass_b_clears_concave_all_in_and_mixed_out_in_without_lowering_shoulder() {
        let shift_m = [0.0, 0.0, 0.0];
        let sample_z = |tile: &TerrainTile, x: f32, y: f32| {
            let [p0, p1, p2] = [0, 1, 2].map(|i| {
                let p = tile.positions_cm[i];
                [p[0] * 0.01, -p[1] * 0.01, p[2] * 0.01]
            });
            let w = s0_tri_barycentric(p0, p1, p2, x, y).unwrap();
            w[0] * p0[2] + w[1] * p1[2] + w[2] * p2[2]
        };
        // Case 1: ALL_IN_BELOW_S1_CONCAVE — all 3 Sec0 verts sit at 10.000 m, slightly below the
        // edges of a concave Sec1 fold (edge verts 10.005 m, interior valley midpoint at 9.985 m).
        let mut concave_tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![
                [0.0, 0.0, 1000.0],
                [200.0, 0.0, 1000.0],
                [100.0, -200.0, 1000.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            indices: vec![0, 1, 2],
        };
        let concave_s1 = vec![
            Section1RoadTri {
                pos: [[0.0, 0.0, 10.005], [1.0, 0.8, 9.985], [2.0, 0.0, 10.005]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.10, 0.0], [0.10, 0.5], [0.10, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.10, 0.10, 0.10],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[0.0, 0.0, 10.005], [2.0, 0.0, 10.005], [1.0, 2.0, 10.005]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.10, 0.0], [0.10, 1.0], [0.10, 0.5]],
                outer_weight: [0.0; 3],
                edge_u: [0.10, 0.10, 0.10],
                material_slot: 0,
            },
        ];
        depress_section0_bulges_under_masked_section1(
            std::slice::from_mut(&mut concave_tile),
            &concave_s1,
            shift_m,
        );
        let z_s0_mid = sample_z(&concave_tile, 1.0, 0.8);
        assert!(
            z_s0_mid <= 9.985 - MASKED_SEC0_TRI_TRIGGER_CLEAR_M + 1e-4,
            "ALL_IN concave valley must clear s1 by >= 4 mm, got {z_s0_mid:.4}"
        );

        // Case 2: MIXED_OUT_AND_IN — v0 is OUT (high shoulder at 10.04 m), v1/v2 are IN beneath s1.
        let mut mixed_tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![
                [0.0, 0.0, 1004.0],
                [200.0, 0.0, 1000.0],
                [200.0, -200.0, 1000.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            indices: vec![0, 1, 2],
        };
        // Extend c.y to 3.5 so v2 (2.0, 2.0) truly lies inside mixed_s1 while v0 (0.0, 0.0) stays OUT.
        let mixed_s1 = vec![Section1RoadTri {
            pos: [[0.8, -0.5, 10.003], [2.5, -0.5, 10.003], [2.5, 3.5, 10.003]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.06, 0.0], [0.12, 0.0], [0.12, 1.0]],
            outer_weight: [0.0; 3],
            edge_u: [0.06, 0.12, 0.12],
            material_slot: 0,
        }];
        depress_section0_bulges_under_masked_section1(
            std::slice::from_mut(&mut mixed_tile),
            &mixed_s1,
            shift_m,
        );
        assert!(
            (mixed_tile.positions_cm[0][2] * 0.01 - 10.04).abs() < 1e-5,
            "OUT shoulder vert must stay untouched when sum_w_in >= 0.15, got {}",
            mixed_tile.positions_cm[0][2] * 0.01
        );
        // Sample at s1's opaque centroid (1.933, 0.5) inside s0 (eu = 0.100 >= 0.092).
        let z_edge_sample = sample_z(&mixed_tile, 1.933, 0.5);
        assert!(
            z_edge_sample <= 10.003 - MASKED_SEC0_TRI_TRIGGER_CLEAR_M + 1e-3,
            "MIXED_OUT_AND_IN opaque interior sample must clear s1, got {z_edge_sample:.4}"
        );
    }

    #[test]
    fn depress_section0_pass_c_flattens_opposing_hairpin_berm_and_keeps_open_hillside() {
        let shift_m = [0.0, 0.0, 0.0];
        let mut tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![
                // v0: +0.08 m berm trapped midway between opposing edges at x=10.0 and x=11.0
                [1050.0, -500.0, 1008.0],
                // v1: open hillside outside single outer edge at x=8.0 (must stay untouched!)
                [800.0, -500.0, 1008.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 2],
            indices: Vec::new(),
        };
        let masked_tris = vec![
            // Left hairpin leg outer edge along x = 10.0, z = 10.00
            Section1RoadTri {
                pos: [[10.0, 0.0, 10.00], [10.0, 10.0, 10.00], [8.5, 5.0, 10.00]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [0.0, 1.0], [0.12, 0.5]],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.0, 0.12],
                material_slot: 0,
            },
            // Right hairpin leg outer edge along x = 11.0, z = 10.00
            Section1RoadTri {
                pos: [[11.0, 0.0, 10.00], [12.5, 5.0, 10.00], [11.0, 10.0, 10.00]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [0.12, 0.5], [0.0, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.12, 0.0],
                material_slot: 0,
            },
        ];
        depress_section0_bulges_under_masked_section1(
            std::slice::from_mut(&mut tile),
            &masked_tris,
            shift_m,
        );
        let z_berm = tile.positions_cm[0][2] * 0.01;
        let z_hill = tile.positions_cm[1][2] * 0.01;
        assert!(
            (z_berm - 10.00).abs() < 1e-4,
            "narrow hairpin berm must flatten to linear bridge 10.00 m, got {z_berm:.4}"
        );
        assert!(
            (z_hill - 10.08).abs() < 1e-4,
            "open hillside outside single edge must stay untouched at 10.08 m, got {z_hill:.4}"
        );
    }

    #[test]
    fn inclined_wall_shrub_pushes_outward_toward_road_without_encroaching_on_tarmac() {
        let obb = PropObstacleObb {
            center_xy_m: [10.0, 10.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [1.0, 4.0],
            min_z_m: 8.0,
            max_z_m: 14.0,
            is_building: false,
        };
        // Open clearance: shifts full +0.48 m toward the road (+X) and boosts scale by 1.25x (cap 1.25).
        let (pushed, sc) = resolve_inclined_wall_shrub_push(
            [10.0, 10.0],
            10.0,
            &obb,
            Some([15.0, 10.0]),
            None,
            0.9,
        );
        assert!((pushed[0] - 10.48).abs() < 1e-4 && (pushed[1] - 10.0).abs() < 1e-4);
        assert!((sc - 1.125).abs() < 1e-4);
        let (_, sc_capped) = resolve_inclined_wall_shrub_push(
            [10.0, 10.0],
            10.0,
            &obb,
            Some([15.0, 10.0]),
            None,
            1.15,
        );
        assert!((sc_capped - 1.25).abs() < 1e-4);

        // Tight road clearance (0.25 m cells): x=10.00 -> 0.65 m, x=10.25 -> 0.40 m (< 0.45 m).
        let (w, h) = (80usize, 80usize);
        let mut dist_m = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let wx = x as f32 * 0.25;
                dist_m[y * w + x] = (10.65 - wx).max(0.0);
            }
        }
        let field = RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 0.25,
            width: w,
            height: h,
            dist_m,
            curb_dist_m: Vec::new(),
            road_z_m: Vec::new(),
            has_road: true,
        };
        let (clamped_xy, _) = resolve_inclined_wall_shrub_push(
            [10.0, 10.0],
            10.0,
            &obb,
            Some([15.0, 10.0]),
            Some(&field),
            1.0,
        );
        assert!(
            field.sample_dist_3d_m(clamped_xy[0], clamped_xy[1], 10.0) >= 0.449,
            "pushed shrub must never encroach < 0.45 m onto tarmac, got x={}",
            clamped_xy[0]
        );
        assert!(
            clamped_xy[0] > 10.15 && clamped_xy[0] < 10.26,
            "expected partial clamp before x=10.25 cell boundary, got {}",
            clamped_xy[0]
        );
    }

    #[test]
    fn tarmac_wall_apron_clamps_raw_tarmac_splat_sec0_vertices_to_full_road() {
        let wall_tris = vec![([12.0, -5.0, 9.5], [13.0, -5.0, 9.5], [13.0, 15.0, 14.0])];
        let grid = WallCurbProximityGrid::build(&wall_tris);
        let road_tris = vec![([7.0, 0.0, 10.0], [9.0, 0.0, 10.0], [9.0, 10.0, 10.0])];
        // v0 at x=10.5 is 1.5 m from wall (<= 2.40 m) and 1.5 m from road (<= 3.0 m) on pure Tarmac.
        // v1 at x=10.5, y=20.0 is far from wall (open).
        let tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![[1050.0, -500.0, 1000.0], [1050.0, -2000.0, 1000.0]],
            normals: vec![[0.0, 0.0, 1.0]; 2],
            indices: Vec::new(),
        };
        let mut tarmac_ids = [false; 128];
        tarmac_ids[13] = true;
        let spt = ServiceParkTerrainSharedAssets {
            layers: BTreeMap::new(),
            valid_layer_ids: vec![1, 13],
            roadside_layer_id: 1,
            roadside_mean_linear_rgb: None,
            roadside_is_olive: false,
            layer_zero_id: None,
            macro_var_mask: ("/Game/Test/Mask".into(), "Mask".into()),
            tarmac_layer_ids: tarmac_ids,
            surface_class: RoadSurfaceClass::Tarmac,
        };
        let terrain = ExtractedTerrain {
            splat_tiles: vec![wrcg_formats::terrain_extract::PwsSplatTile {
                node: wrcg_formats::terrain_extract::PwsNode {
                    index: 0,
                    level: 5,
                    x0_m: 0.0,
                    y0_m: 0.0,
                    size_m: 64.0,
                    offset: 0,
                    compressed_size: 1,
                },
                splat: vec![[13u8, 13u8, 255u8]; 68 * 68],
            }],
            ..empty_test_extracted_terrain("IT", Vec::new())
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!("acr_builder_apron_vc_{}", std::process::id()));
        let wrcg_fs = WrcgFs::new(tmp.clone(), tmp.clone());
        let donors = DonorClonerPool::open(Path::new(env!("CARGO_MANIFEST_DIR")));
        let input = test_planar_road_cook_input(&pool, &wrcg_fs, &terrain, &tmp, &donors);
        let bp = road_blend_surface_params(RoadSurfaceClass::Tarmac);
        let ServiceParkTileVertexColors {
            sec0_vc,
            sec0_wall_apron,
            ..
        } = compute_service_park_tile_vertex_colors(
            &ServiceParkTileBakeArgs {
                tile: &tile,
                tx_tok: "P0",
                ty_tok: "P0",
                bounds_m: [0.0, 0.0, 128.0],
                touches_road: true,
                shoulder_tris: &[],
                padded_shoulder_tris: &[],
                clipped_sec1: &[],
                road_simple_slots: &[],
                road_simple_slot_lumas: &[],
                road_tris: &road_tris,
                wall_curb_grid: Some(&grid),
                road_blend_slot: Some(TileRoadBlendChoice {
                    slot_idx: 0,
                    layer: TerrainPbrLayerSpec::default(),
                    params: bp,
                    mean_srgb_luma: 43.0,
                }),
                is_snow: false,
                spt: &spt,
            },
            &input,
            [1, 13, 0, 0],
        );
        assert_eq!(
            sec0_vc[0][3], 255,
            "raw tarmac splat apron within 2.40 m of wall must clamp w_road = 1.0"
        );
        assert!(sec0_wall_apron[0]);
        assert!(!sec0_wall_apron[1]);
        assert_eq!(
            sec0_vc[1][3], 0,
            "open tarmac vertex far from wall and road (> 0.45 m) must remain w_road = 0.0"
        );
    }

    #[test]
    fn finalize_masked_section1_redrapes_outer_edge_after_section0_depression() {
        let shift_m = [0.0, 0.0, 0.0];
        // Build a 4x4 grid (x=0..3, y=0..3) with a +0.06 m ridge/berm along x=1.5..2.0
        // flanked by two opposing road outer edges at x=1.0 and x=2.5 (reproducing pt_02 crevice).
        let mut positions_cm = Vec::new();
        let mut normals = Vec::new();
        let xs = [0.0f32, 1.0, 1.75, 2.5, 4.0];
        let ys = [0.0f32, 2.0, 4.0];
        for &y in &ys {
            for &x in &xs {
                let z = if (x - 1.75).abs() < 1e-3 {
                    10.060
                } else {
                    10.000
                };
                positions_cm.push([x * 100.0, -y * 100.0, z * 100.0]);
                normals.push([0.0, 0.0, 1.0]);
            }
        }
        let mut indices = Vec::new();
        for r in 0..2u32 {
            for c in 0..4u32 {
                let i = r * 5 + c;
                indices.extend_from_slice(&[i, i + 1, i + 6, i, i + 6, i + 5]);
            }
        }
        let mut tiles = vec![TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm,
            normals,
            indices,
        }];
        let mut scene = RoadBakeScene::for_masked_seating_test(
            RoadSurfaceClass::GravelOrDirt,
            vec![
                // Left leg outer edge at x=1.0 (eu=0.0), inland edge at x=0.0 (eu=0.14)
                Section1RoadTri {
                    pos: [[0.0, 0.0, 10.00], [1.0, 0.0, 10.00], [1.0, 4.0, 10.00]],
                    nrm: [[0.0, 0.0, 1.0]; 3],
                    uv0: [[0.14, 0.0], [0.0, 0.0], [0.0, 1.0]],
                    outer_weight: [0.0; 3],
                    edge_u: [0.14, 0.0, 0.0],
                    material_slot: 0,
                },
                Section1RoadTri {
                    pos: [[0.0, 0.0, 10.00], [1.0, 4.0, 10.00], [0.0, 4.0, 10.00]],
                    nrm: [[0.0, 0.0, 1.0]; 3],
                    uv0: [[0.14, 0.0], [0.0, 1.0], [0.14, 1.0]],
                    outer_weight: [0.0; 3],
                    edge_u: [0.14, 0.0, 0.14],
                    material_slot: 0,
                },
                // Right leg outer edge at x=2.5 (eu=0.0), inland edge at x=4.0 (eu=0.14)
                Section1RoadTri {
                    pos: [[2.5, 0.0, 10.00], [4.0, 0.0, 10.00], [4.0, 4.0, 10.00]],
                    nrm: [[0.0, 0.0, 1.0]; 3],
                    uv0: [[0.0, 0.0], [0.14, 0.0], [0.14, 1.0]],
                    outer_weight: [0.0; 3],
                    edge_u: [0.0, 0.14, 0.14],
                    material_slot: 0,
                },
                Section1RoadTri {
                    pos: [[2.5, 0.0, 10.00], [4.0, 4.0, 10.00], [2.5, 4.0, 10.00]],
                    nrm: [[0.0, 0.0, 1.0]; 3],
                    uv0: [[0.0, 0.0], [0.14, 1.0], [0.0, 1.0]],
                    outer_weight: [0.0; 3],
                    edge_u: [0.0, 0.14, 0.0],
                    material_slot: 0,
                },
            ],
        );
        // Move left c0 vertex (x=1.0, y=2.0) initially over the +0.06 m ridge slope (so Step 1
        // lifts c0 to ~10.03+ m before Pass C flattens x=1.75 down to 10.00 m).
        let (final_sampler, _) =
            finalize_masked_section1_and_section0_seating(&mut scene, &mut tiles, shift_m);
        let c0_checks = scene.masked_section1_tris();
        let mut checked = 0usize;
        for tri in &c0_checks {
            for k in 0..3 {
                if tri.edge_u[k] <= 0.001 {
                    let p = tri.pos[k];
                    let z_s0 = final_sampler
                        .sample_z_and_normal(p[0], p[1])
                        .expect("s0 sample")
                        .0;
                    let gap = p[2] - z_s0;
                    assert!(
                        (0.0..=0.0035).contains(&gap),
                        "Section 1 c0 at ({:.2},{:.2}) must sit within +3.5 mm of depressed Section 0, got gap {:.4} m",
                        p[0],
                        p[1],
                        gap
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked >= 4);
    }

    fn road_edge_clip_eu_per_row(rgba: &[u8], w: u32, h: u32) -> Vec<f32> {
        let mut clips = Vec::with_capacity((h * 2) as usize);
        for y in 0..h {
            let mut left_eu = 0.0f32;
            for x in 0..(w / 2) {
                if rgba[((y * w + x) * 4 + 3) as usize] >= 85 {
                    left_eu = (x as f32 + 0.5) / w as f32;
                    break;
                }
            }
            let mut right_eu = 0.0f32;
            for dx in 0..(w / 2) {
                let x = w - 1 - dx;
                if rgba[((y * w + x) * 4 + 3) as usize] >= 85 {
                    right_eu = 1.0 - (x as f32 + 0.5) / w as f32;
                    break;
                }
            }
            clips.push(left_eu);
            clips.push(right_eu);
        }
        clips
    }

    fn min_v_slice_std(series: &[f32], win: usize) -> f32 {
        let n = series.len();
        let mut min_std = f32::INFINITY;
        for start in 0..n {
            let mut sum = 0.0f32;
            let mut sum2 = 0.0f32;
            for k in 0..win {
                let v = series[(start + k) % n];
                sum += v;
                sum2 += v * v;
            }
            let mean = sum / win as f32;
            min_std = min_std.min((sum2 / win as f32 - mean * mean).max(0.0).sqrt());
        }
        min_std
    }

    #[test]
    fn organic_road_edge_alpha_mask_tight_slots_differ_and_no_flat_v_plateau() {
        let (w, h) = (512u32, 512u32);
        let mk_strip = || {
            vec![180u8; (w * h * 4) as usize]
                .into_iter()
                .enumerate()
                .map(|(i, v)| if i % 4 == 3 { 255 } else { v })
                .collect::<Vec<u8>>()
        };
        let shoulder = [0.12f32, 0.10, 0.07];
        let mut strips = Vec::new();
        for slot_idx in 0..4usize {
            let mut buf = mk_strip();
            apply_organic_road_edge_alpha_mask(
                &mut buf,
                w,
                h,
                RoadSurfaceClass::GravelOrDirt,
                slot_idx,
                Some(shoulder),
            );
            strips.push(buf);
        }
        let alphas0: Vec<u8> = strips[0].iter().skip(3).step_by(4).copied().collect();
        let alphas1: Vec<u8> = strips[1].iter().skip(3).step_by(4).copied().collect();
        assert_ne!(
            alphas0, alphas1,
            "distinct slot_idx values must yield distinct cutout silhouettes"
        );
        let win = (h as usize * 4) / 10;
        for (slot_idx, rgba) in strips.iter().enumerate() {
            let clips = road_edge_clip_eu_per_row(rgba, w, h);
            let mut sorted = clips.clone();
            sorted.sort_by(f32::total_cmp);
            let p50 = sorted[sorted.len() / 2];
            let max_eu = *sorted.last().unwrap();
            assert!(
                (0.015..=0.045).contains(&p50),
                "slot {slot_idx} p50 clip eu={p50:.4} outside [0.015, 0.045]"
            );
            assert!(
                max_eu <= 0.070,
                "slot {slot_idx} max clip eu={max_eu:.4} exceeds 0.070"
            );
            let left_series: Vec<f32> = clips.iter().step_by(2).copied().collect();
            let right_series: Vec<f32> = clips.iter().skip(1).step_by(2).copied().collect();
            let min_std =
                min_v_slice_std(&left_series, win).min(min_v_slice_std(&right_series, win));
            assert!(
                min_std >= 0.008,
                "slot {slot_idx} min 40% V-slice std={min_std:.5} indicates flat plateau"
            );
        }
        // Gravel outer RGB feather softens pixels toward shoulder inside u < 0.085, while interior stays 180.
        let outer_px = &strips[0][(10 * w as usize + 6) * 4..][..4];
        let inner_px = &strips[0][(10 * w as usize + (w as usize / 2)) * 4..][..4];
        assert!(outer_px[0] < 180 && outer_px[2] < outer_px[0]);
        assert_eq!(&inner_px[..3], &[180, 180, 180]);
        // Snow RGB stays untouched by shoulder feather.
        let mut snow = mk_strip();
        apply_organic_road_edge_alpha_mask(
            &mut snow,
            w,
            h,
            RoadSurfaceClass::Snow,
            0,
            Some(shoulder),
        );
        let snow_outer = &snow[(10 * w as usize + 6) * 4..][..4];
        assert_eq!(&snow_outer[..3], &[180, 180, 180]);
    }

    #[test]
    fn wall_bounded_tarmac_apron_promotion_moves_only_full_apron_tris_to_planar_slot() {
        let tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            // 4 verts: v0, v1, v2 are apron (true); v3 is outside wall (false).
            positions_cm: vec![
                [1000.0, -2000.0, 500.0],
                [1200.0, -2000.0, 500.0],
                [1000.0, -2400.0, 500.0],
                [1400.0, -2400.0, 500.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            // tri 0 = (0,1,2) -> 3/3 apron (promote); tri 1 = (1,3,2) -> 2/3 apron (keep in Sec0).
            indices: vec![0, 1, 2, 1, 3, 2],
        };
        let apron = [true, true, true, false];
        let tile_uv = [4.0f32, 5.0f32];
        let (filtered, promoted) =
            promote_wall_bounded_tarmac_apron_tris(&tile, &apron, 2, tile_uv, [0.0, 0.0, 0.0]);
        let filtered = filtered.expect("must return filtered Section 0 tile");
        assert_eq!(filtered.indices, vec![1, 3, 2]);
        assert_eq!(filtered.positions_cm.len(), tile.positions_cm.len());
        assert_eq!(promoted.len(), 1);
        assert_eq!(promoted[0].material_slot, 2);
        assert_eq!(promoted[0].edge_u, [0.5; 3]);
        assert!((promoted[0].uv0[0][0] - 10.0 / 4.0).abs() < 1e-5);
        assert!((promoted[0].uv0[0][1] - 20.0 / 5.0).abs() < 1e-5);
        assert!((promoted[0].uv0[1][0] - 12.0 / 4.0).abs() < 1e-5);
        assert!((promoted[0].uv0[2][1] - 24.0 / 5.0).abs() < 1e-5);

        let (none_filtered, none_promoted) = promote_wall_bounded_tarmac_apron_tris(
            &tile,
            &[true, false, true, false],
            2,
            tile_uv,
            [0.0; 3],
        );
        assert!(none_filtered.is_none());
        assert!(none_promoted.is_empty());
    }

    #[test]
    fn non_tarmac_top4_ordering_promotes_road_corridor_gravel_out_of_material4() {
        // Build a 128x128 tile where layer 11 (`Gravel_2`) dominates within 12 m of the road
        // (y in [0, 12]), while layer 5 (`FarGrass`) dominates the rest of the tile so raw top4
        // places 11 in slot 3 (`Material4`).
        let mut splat = vec![[5u8, 5u8, 255u8]; PWS_SPLAT_DIM * PWS_SPLAT_DIM];
        for sy in 0..PWS_SPLAT_DIM {
            // Note PWS row inversion: ty = 1 - (sy - 2) / 63, so small wy -> large sy.
            if sy >= 54 {
                for sx in 0..PWS_SPLAT_DIM {
                    splat[sy * PWS_SPLAT_DIM + sx] = [11u8, 11u8, 255u8];
                }
            }
        }
        let splat_tiles = vec![wrcg_formats::terrain_extract::PwsSplatTile {
            node: wrcg_formats::terrain_extract::PwsNode {
                index: 0,
                level: 5,
                x0_m: 0.0,
                y0_m: 0.0,
                size_m: 128.0,
                offset: 0,
                compressed_size: 1,
            },
            splat,
        }];
        let road_tris = vec![([0.0, 2.0, 0.0], [128.0, 2.0, 0.0], [128.0, 6.0, 0.0])];
        let ordered = prioritize_road_corridor_top4_layers(
            [1, 5, 7, 11],
            [0.0, 0.0, 128.0],
            &splat_tiles,
            &road_tris,
            None,
        );
        assert_eq!(ordered[0], 1, "slot 0 (roadside_layer_id) stays pinned");
        assert_eq!(
            ordered[1], 5,
            "slot 1 (Material2, dominant off-road layer) must stay pinned to prevent ee_08 seams: {ordered:?}"
        );
        assert_eq!(
            ordered[2], 11,
            "roadside Gravel_2 (11) must swap from Material4 into Material3: {ordered:?}"
        );
        assert_eq!(
            ordered[3], 7,
            "displaced Material3 layer moves into Material4: {ordered:?}"
        );
    }

    #[test]
    fn post_redrape_pass_b_clears_convex_ridge_without_hovering_c0() {
        let shift_m = [0.0, 0.0, 0.0];
        // Section 0 forms a 2x2 quad grid over x=[0, 2, 4], y=[0, 2, 4] with an interior ridge
        // vertex at (2, 2) (eu = 0.030 >= 0.025) poking +10 mm above a flat +3 mm re-draped
        // Section 1 band, keeping the outer c0 edge at x=0.0 flush at +3.0 mm.
        let mut positions_cm = Vec::new();
        let mut normals = Vec::new();
        let xs = [0.0f32, 2.0, 4.0];
        let ys = [0.0f32, 2.0, 4.0];
        for &y in &ys {
            for &x in &xs {
                let z = if (x - 2.0).abs() < 1e-3 && (y - 2.0).abs() < 1e-3 {
                    10.013
                } else {
                    10.000
                };
                positions_cm.push([x * 100.0, -y * 100.0, z * 100.0]);
                normals.push([0.0, 0.0, 1.0]);
            }
        }
        let mut indices = Vec::new();
        for r in 0..2u32 {
            for c in 0..2u32 {
                let i = r * 3 + c;
                indices.extend_from_slice(&[i, i + 1, i + 4, i, i + 4, i + 3]);
            }
        }
        let mut tiles = vec![TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm,
            normals,
            indices,
        }];
        let redraped_tris = vec![
            Section1RoadTri {
                pos: [[0.0, 0.0, 10.003], [4.0, 0.0, 10.003], [4.0, 4.0, 10.003]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [0.24, 0.0], [0.24, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.24, 0.24],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[0.0, 0.0, 10.003], [4.0, 4.0, 10.003], [0.0, 4.0, 10.003]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [0.24, 1.0], [0.0, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.24, 0.0],
                material_slot: 0,
            },
        ];
        let moved = depress_section0_ridges_after_redrape(&mut tiles, &redraped_tris, shift_m);
        assert!(moved >= 1);
        let z_ridge = tiles[0].positions_cm[4][2] * 0.01;
        assert!(
            (9.999..10.0005).contains(&z_ridge),
            "convex ridge poking above opaque eu>=0.092 Section 1 must drop to ~9.9995 m, got {z_ridge:.4}"
        );
        for c0_idx in [0usize, 3, 6] {
            let z_c0 = tiles[0].positions_cm[c0_idx][2] * 0.01;
            let gap = 10.003 - z_c0;
            assert!(
                (0.0029..=0.0031).contains(&gap),
                "c0 vertex {c0_idx} must stay flush at +3.0 mm without hovering cliff, got gap {gap:.4} m"
            );
        }
    }

    #[test]
    fn post_redrape_pass_b_never_depresses_out_verts_or_reopens_c0_hover() {
        let shift_m = [0.0, 0.0, 0.0];
        // Grid spans x=[-1.0, 0.0, 1.0, 3.0], y=[0.0, 2.0, 4.0].
        // Road covers x=[0.0, 3.0] with c0 at x=0.0 (edge_u=0.0) and interior x=3.0 (edge_u=0.09).
        // x=-1.0 is strictly OUT outside c0 (elevated slightly at 10.020 m so a straddling
        // triangle chord slices above Section 1 at 10.003 m).
        // Interior IN vertex at (1.0, 2.0) (edge_u=0.12) pokes +60 mm (10.063 m) -> must cap at
        // 45 mm drop (10.018 m), while all OUT verts at x=-1.0 move 0.0 mm and c0 stays +3.0 mm.
        let xs = [-1.0f32, 0.0, 1.0, 3.0];
        let ys = [0.0f32, 2.0, 4.0];
        let mut positions_cm = Vec::new();
        let mut normals = Vec::new();
        for &y in &ys {
            for &x in &xs {
                let z = if x < -0.5 {
                    10.020
                } else if (x - 1.0).abs() < 1e-3 && (y - 2.0).abs() < 1e-3 {
                    10.063
                } else {
                    10.000
                };
                positions_cm.push([x * 100.0, -y * 100.0, z * 100.0]);
                normals.push([0.0, 0.0, 1.0]);
            }
        }
        let mut indices = Vec::new();
        for r in 0..2u32 {
            for c in 0..3u32 {
                let i = r * 4 + c;
                indices.extend_from_slice(&[i, i + 1, i + 5, i, i + 5, i + 4]);
            }
        }
        let mut tiles = vec![TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm,
            normals,
            indices,
        }];
        let redraped_tris = vec![
            Section1RoadTri {
                pos: [[0.0, 0.0, 10.003], [3.0, 0.0, 10.003], [3.0, 4.0, 10.003]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [0.36, 0.0], [0.36, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.36, 0.36],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[0.0, 0.0, 10.003], [3.0, 4.0, 10.003], [0.0, 4.0, 10.003]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [0.36, 1.0], [0.0, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.36, 0.0],
                material_slot: 0,
            },
        ];
        let moved = depress_section0_ridges_after_redrape(&mut tiles, &redraped_tris, shift_m);
        assert!(moved >= 1);
        for out_idx in [0usize, 4, 8] {
            let z_out = tiles[0].positions_cm[out_idx][2] * 0.01;
            assert!(
                (z_out - 10.020).abs() < 1e-6,
                "OUT vertex {out_idx} outside c0 must move 0.0 mm, got {z_out:.5}"
            );
        }
        for c0_idx in [1usize, 5, 9] {
            let z_c0 = tiles[0].positions_cm[c0_idx][2] * 0.01;
            let gap = 10.003 - z_c0;
            assert!(
                gap <= 0.0035,
                "c0 vertex {c0_idx} must stay within +3.5 mm, got gap {gap:.5} m"
            );
        }
        let z_in = tiles[0].positions_cm[6][2] * 0.01;
        assert!(
            (9.999..=10.0005).contains(&z_in),
            "IN interior +60 mm poke must clear under 80 mm post-redrape cap, got z={z_in:.5}"
        );
    }

    fn test_service_park_shared_assets(
        surface_class: RoadSurfaceClass,
        layer_zero_id: Option<u8>,
    ) -> ServiceParkTerrainSharedAssets {
        ServiceParkTerrainSharedAssets {
            layers: BTreeMap::new(),
            valid_layer_ids: vec![1, 2, 3],
            roadside_layer_id: 1,
            roadside_mean_linear_rgb: None,
            roadside_is_olive: false,
            layer_zero_id,
            macro_var_mask: ("/Game/Test/Mask".into(), "Mask".into()),
            tarmac_layer_ids: [false; 128],
            surface_class,
        }
    }

    #[test]
    fn gravel_fringe_suppresses_non_material1_channels_only_on_gravel_non_blend() {
        let road_tris = vec![
            ([0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [20.0, 10.0, 0.0]),
            ([0.0, 0.0, 0.0], [20.0, 10.0, 0.0], [0.0, 10.0, 0.0]),
        ];
        // Distances above y=10.0: 0.0 m, 0.15 m, 0.50 m, 0.85 m, 1.50 m.
        let tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![
                [1000.0, -900.0, 0.0],
                [1000.0, -1015.0, 0.0],
                [1000.0, -1050.0, 0.0],
                [1000.0, -1085.0, 0.0],
                [1000.0, -1150.0, 0.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 5],
            indices: Vec::new(),
        };
        let terrain = ExtractedTerrain {
            splat_tiles: vec![test_uniform_splat_tile(128.0 / 2.0, [2u8, 3u8, 160u8])],
            ..empty_test_extracted_terrain("PT", Vec::new())
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let tmp =
            std::env::temp_dir().join(format!("acr_builder_gravel_fringe_{}", std::process::id()));
        let wrcg_fs = WrcgFs::new(tmp.clone(), tmp.clone());
        let donors = DonorClonerPool::open(Path::new(env!("CARGO_MANIFEST_DIR")));
        let input = test_planar_road_cook_input(&pool, &wrcg_fs, &terrain, &tmp, &donors);
        let run_case = |surface_class: RoadSurfaceClass, is_snow: bool| {
            let spt = test_service_park_shared_assets(surface_class, None);
            compute_service_park_tile_vertex_colors(
                &ServiceParkTileBakeArgs {
                    tile: &tile,
                    tx_tok: "P0",
                    ty_tok: "P0",
                    bounds_m: [0.0, 0.0, 128.0],
                    touches_road: true,
                    shoulder_tris: &[],
                    padded_shoulder_tris: &[],
                    clipped_sec1: &[],
                    road_simple_slots: &[],
                    road_simple_slot_lumas: &[],
                    road_tris: &road_tris,
                    wall_curb_grid: None,
                    road_blend_slot: None,
                    is_snow,
                    spt: &spt,
                },
                &input,
                [1, 2, 3, 4],
            )
            .sec0_vc
        };
        let gravel_vc = run_case(RoadSurfaceClass::GravelOrDirt, false);
        // BGRA layout: [B, G, R, A].
        assert_eq!(gravel_vc[0], [0, 0, 255, 0], "inside road must be pure M1");
        assert_eq!(
            gravel_vc[1],
            [0, 0, 255, 0],
            "d_road=0.15 m must remain pure M1"
        );
        let far = gravel_vc[4];
        assert!(
            far[1] > 100 && far[0] > 50,
            "far vertex must keep grass/B weights: {far:?}"
        );
        assert_eq!(gravel_vc[3], far, "d_road=0.85 m must be untouched");
        assert_eq!(gravel_vc[2][2], 255, "mid fringe keeps R=255");
        assert!(
            gravel_vc[2][1] > 0 && gravel_vc[2][1] < far[1],
            "d_road=0.50 m must smoothly taper G: {:?} vs {far:?}",
            gravel_vc[2]
        );
        // Snow and Tarmac (even without road_blend_slot) must remain untouched at d_road=0.0 m.
        assert_eq!(
            run_case(RoadSurfaceClass::Snow, true)[0],
            far,
            "snow must not apply gravel fringe"
        );
        assert_eq!(
            run_case(RoadSurfaceClass::Tarmac, false)[0],
            far,
            "tarmac must not apply gravel fringe"
        );
    }

    fn test_uniform_splat_tile(
        size_m: f32,
        pixel: [u8; 3],
    ) -> wrcg_formats::terrain_extract::PwsSplatTile {
        wrcg_formats::terrain_extract::PwsSplatTile {
            node: wrcg_formats::terrain_extract::PwsNode {
                index: 0,
                level: 5,
                x0_m: 0.0,
                y0_m: 0.0,
                size_m,
                offset: 0,
                compressed_size: 1,
            },
            splat: vec![pixel; PWS_SPLAT_DIM * PWS_SPLAT_DIM],
        }
    }

    #[test]
    fn tarmac_wall_apron_promotes_vertex_inside_road_tris_with_non_tarmac_splat() {
        let wall_tris = vec![([12.0, -5.0, 9.5], [13.0, -5.0, 9.5], [13.0, 15.0, 14.0])];
        let grid = WallCurbProximityGrid::build(&wall_tris);
        // Road triangle spans x=[8.0, 11.5], y=[0.0, 10.0], containing v0=(10.5, 5.0) strictly inside
        // (d_road_m == 0.0) while d_shoulder_m > 1e-3 and raw .PWS base is non-tarmac (layer 2).
        let road_tris = vec![([8.0, 0.0, 10.0], [11.5, 0.0, 10.0], [11.5, 10.0, 10.0])];
        let tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![[1050.0, -500.0, 1000.0], [1050.0, -2000.0, 1000.0]],
            normals: vec![[0.0, 0.0, 1.0]; 2],
            indices: Vec::new(),
        };
        let mut tarmac_ids = [false; 128];
        tarmac_ids[13] = true;
        let spt = ServiceParkTerrainSharedAssets {
            layers: BTreeMap::new(),
            valid_layer_ids: vec![1, 2, 13],
            roadside_layer_id: 1,
            roadside_mean_linear_rgb: None,
            roadside_is_olive: false,
            layer_zero_id: None,
            macro_var_mask: ("/Game/Test/Mask".into(), "Mask".into()),
            tarmac_layer_ids: tarmac_ids,
            surface_class: RoadSurfaceClass::Tarmac,
        };
        let terrain = ExtractedTerrain {
            splat_tiles: vec![wrcg_formats::terrain_extract::PwsSplatTile {
                node: wrcg_formats::terrain_extract::PwsNode {
                    index: 0,
                    level: 5,
                    x0_m: 0.0,
                    y0_m: 0.0,
                    size_m: 64.0,
                    offset: 0,
                    compressed_size: 1,
                },
                splat: vec![[2u8, 2u8, 255u8]; PWS_SPLAT_DIM * PWS_SPLAT_DIM],
            }],
            ..empty_test_extracted_terrain("IT", Vec::new())
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "acr_builder_apron_inside_road_{}",
            std::process::id()
        ));
        let wrcg_fs = WrcgFs::new(tmp.clone(), tmp.clone());
        let donors = DonorClonerPool::open(Path::new(env!("CARGO_MANIFEST_DIR")));
        let input = test_planar_road_cook_input(&pool, &wrcg_fs, &terrain, &tmp, &donors);
        let bp = road_blend_surface_params(RoadSurfaceClass::Tarmac);
        let ServiceParkTileVertexColors {
            sec0_vc,
            sec0_wall_apron,
            ..
        } = compute_service_park_tile_vertex_colors(
            &ServiceParkTileBakeArgs {
                tile: &tile,
                tx_tok: "P0",
                ty_tok: "P0",
                bounds_m: [0.0, 0.0, 128.0],
                touches_road: true,
                shoulder_tris: &[],
                padded_shoulder_tris: &[],
                clipped_sec1: &[],
                road_simple_slots: &[],
                road_simple_slot_lumas: &[],
                road_tris: &road_tris,
                wall_curb_grid: Some(&grid),
                road_blend_slot: Some(TileRoadBlendChoice {
                    slot_idx: 0,
                    layer: TerrainPbrLayerSpec::default(),
                    params: bp,
                    mean_srgb_luma: 43.0,
                }),
                is_snow: false,
                spt: &spt,
            },
            &input,
            [1, 2, 13, 0],
        );
        assert!(
            sec0_wall_apron[0],
            "vertex inside road_tris near retaining wall must be promoted even with non-tarmac .PWS"
        );
        assert_eq!(sec0_vc[0][3], 255);
        assert!(!sec0_wall_apron[1]);
        assert_eq!(sec0_vc[1][3], 0);
    }

    #[test]
    fn tarmac_tile_top4_preserves_pws_asphalt_layer_when_road_blend_reserves_slot3() {
        // 128x128 tile where Lyr0 (grass) is pinned roadside, Lyr2 (mulch) and Lyr1 (moss)
        // dominate, and Lyr3 (grey asphalt) occupies a ~5% plaza (ranked 4th, evicted by slot 3).
        let mut splat = vec![[2u8, 2u8, 255u8]; PWS_SPLAT_DIM * PWS_SPLAT_DIM];
        for sy in 2..PWS_SPLAT_DIM - 2 {
            for sx in 2..PWS_SPLAT_DIM - 2 {
                if sy < 30 {
                    splat[sy * PWS_SPLAT_DIM + sx] = [1u8, 1u8, 255u8];
                } else if sy >= 60 && sx < 26 {
                    splat[sy * PWS_SPLAT_DIM + sx] = [3u8, 3u8, 255u8];
                }
            }
        }
        let splat_tiles = vec![wrcg_formats::terrain_extract::PwsSplatTile {
            node: wrcg_formats::terrain_extract::PwsNode {
                index: 0,
                level: 5,
                x0_m: 0.0,
                y0_m: 0.0,
                size_m: 128.0,
                offset: 0,
                compressed_size: 1,
            },
            splat,
        }];
        let mut tarmac_ids = [false; 128];
        tarmac_ids[3] = true;
        let spt = ServiceParkTerrainSharedAssets {
            layers: BTreeMap::new(),
            valid_layer_ids: vec![0, 1, 2, 3],
            roadside_layer_id: 0,
            roadside_mean_linear_rgb: None,
            roadside_is_olive: false,
            layer_zero_id: None,
            macro_var_mask: ("/Game/Test/Mask".into(), "Mask".into()),
            tarmac_layer_ids: tarmac_ids,
            surface_class: RoadSurfaceClass::Tarmac,
        };
        let bp = road_blend_surface_params(RoadSurfaceClass::Tarmac);
        let tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            // v0 lies on pure road edge (d_road = 0 -> w_road = 1.0); v1 lies outside (> 0.45 m).
            positions_cm: vec![[500.0, -500.0, 1000.0], [5000.0, -5000.0, 1000.0]],
            normals: vec![[0.0, 0.0, 1.0]; 2],
            indices: Vec::new(),
        };
        let road_tris = vec![([4.0, 0.0, 10.0], [6.0, 0.0, 10.0], [6.0, 10.0, 10.0])];
        let args = ServiceParkTileBakeArgs {
            tile: &tile,
            tx_tok: "P0",
            ty_tok: "P6",
            bounds_m: [0.0, 0.0, 128.0],
            touches_road: true,
            shoulder_tris: &[],
            padded_shoulder_tris: &[],
            clipped_sec1: &[],
            road_simple_slots: &[],
            road_simple_slot_lumas: &[],
            road_tris: &road_tris,
            wall_curb_grid: None,
            road_blend_slot: Some(TileRoadBlendChoice {
                slot_idx: 0,
                layer: TerrainPbrLayerSpec::default(),
                params: bp,
                mean_srgb_luma: 43.0,
            }),
            is_snow: false,
            spt: &spt,
        };
        let top4 = select_service_park_tile_top4(&args, &splat_tiles);
        assert_eq!(top4[0], 0);
        assert_eq!(top4[1], 2, "higher-weight mulch stays in slot 1");
        assert_eq!(top4[2], 3, "PWS asphalt Lyr3 must be promoted into slot 2");
        assert_eq!(
            top4[3], 1,
            "lowest-weight non-tarmac Lyr1 moves into evicted slot 3"
        );

        // When no PWS tarmac layer is present on a tile, leave raw top4 untouched.
        let mulch_only = vec![wrcg_formats::terrain_extract::PwsSplatTile {
            node: splat_tiles[0].node,
            splat: vec![[2u8, 2u8, 255u8]; PWS_SPLAT_DIM * PWS_SPLAT_DIM],
        }];
        let untouched = select_service_park_tile_top4(&args, &mulch_only);
        assert_eq!(untouched[..3], [0, 2, 1]);

        assert_wall_apron_preserves_tarmac_channel(args, splat_tiles);
    }

    fn assert_wall_apron_preserves_tarmac_channel(
        args: ServiceParkTileBakeArgs<'_>,
        splat_tiles: Vec<wrcg_formats::terrain_extract::PwsSplatTile>,
    ) {
        // Verify w_road = 1.0 (is_apron near retaining wall) preserves B=255 (when top4[2] is
        // tarmac) and G=255 (when top4[1] is tarmac) so interpolation to a pure Lyr3 vertex never
        // leaks weight onto Lyr0 green grass.
        let wall_tris = vec![([6.0, 0.0, 9.5], [7.0, 0.0, 9.5], [7.0, 10.0, 14.0])];
        let wall_grid = WallCurbProximityGrid::build(&wall_tris);
        let apron_args = ServiceParkTileBakeArgs {
            wall_curb_grid: Some(&wall_grid),
            ..args
        };
        let terrain_b = ExtractedTerrain {
            splat_tiles,
            ..empty_test_extracted_terrain("JP", Vec::new())
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "acr_builder_jp_asphalt_halo_{}",
            std::process::id()
        ));
        let wrcg_fs = WrcgFs::new(tmp.clone(), tmp.clone());
        let donors = DonorClonerPool::open(Path::new(env!("CARGO_MANIFEST_DIR")));
        let input = test_planar_road_cook_input(&pool, &wrcg_fs, &terrain_b, &tmp, &donors);
        let vc_b = compute_service_park_tile_vertex_colors(&apron_args, &input, [0, 2, 3, 1]);
        assert!(vc_b.sec0_wall_apron[0]);
        assert_eq!(vc_b.sec0_vc[0], [255, 0, 255, 255]);
        let vc_g = compute_service_park_tile_vertex_colors(&apron_args, &input, [0, 3, 2, 1]);
        assert_eq!(vc_g.sec0_vc[0], [0, 255, 255, 255]);
    }

    fn opposing_hairpin_gap_fixture() -> (Vec<[f32; 3]>, u32, u32, Vec<Section1RoadTri>) {
        // 5-row strip between opposing hairpin legs at x=10 and x=11:
        // row k has (in legA at x=9.5, gap at x=10.5, in legB at x=11.5).
        let mut positions_cm = Vec::new();
        for row in 0..5 {
            let y = -(row as f32 * 200.0);
            positions_cm.push([950.0, y, 1000.0]);
            positions_cm.push([1050.0, y, 1000.0]);
            positions_cm.push([1150.0, y, 1000.0]);
        }
        let outside_a = positions_cm.len() as u32;
        positions_cm.push([700.0, -200.0, 1000.0]);
        let outside_b = positions_cm.len() as u32;
        positions_cm.push([700.0, -400.0, 1000.0]);
        let masked_tris = vec![
            Section1RoadTri {
                pos: [[10.0, -1.0, 10.00], [10.0, 9.0, 10.00], [8.5, 9.0, 10.00]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [0.0, 1.0], [0.12, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.0, 0.12],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[10.0, -1.0, 10.00], [8.5, 9.0, 10.00], [8.5, -1.0, 10.00]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [0.12, 1.0], [0.12, 0.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.12, 0.12],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[11.0, -1.0, 10.00], [12.5, 9.0, 10.00], [11.0, 9.0, 10.00]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [0.12, 1.0], [0.0, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.12, 0.0],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[11.0, -1.0, 10.00], [12.5, -1.0, 10.00], [12.5, 9.0, 10.00]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [0.12, 0.0], [0.12, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.12, 0.12],
                material_slot: 0,
            },
        ];
        (positions_cm, outside_a, outside_b, masked_tris)
    }

    #[test]
    fn opposing_hairpin_gap_promotion_requires_two_gap_verts_and_six_tris() {
        let shift_m = [0.0, 0.0, 0.0];
        let (positions_cm, outside_a, outside_b, masked_tris) = opposing_hairpin_gap_fixture();
        // Small 4-tri curve tile (mx_02/ee_05 pattern): must NOT promote.
        let mut small_tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: positions_cm.clone(),
            normals: vec![[0.0, 0.0, 1.0]; positions_cm.len()],
            indices: vec![
                1, 4, 3, // gap, gap, in (2 gap verts)
                1, 2, 4, // gap, in, gap (2 gap verts)
                4, 7, 6, // gap, gap, in (2 gap verts)
                4, 5, 7, // gap, in, gap (2 gap verts)
                0, 1, 3, // in, gap, in (1 gap vert -> never promote)
                outside_a, 0, outside_b,
            ],
        };
        let (_dep, small_masks) = depress_section0_bulges_under_masked_section1_with_masks(
            std::slice::from_mut(&mut small_tile),
            &masked_tris,
            shift_m,
        );
        let small_mask = &small_masks[0];
        assert!(!opposing_hairpin_gap_tri_is_promotable(
            [0, 1, 3],
            small_mask
        ));
        assert!(opposing_hairpin_gap_tri_is_promotable(
            [1, 4, 3],
            small_mask
        ));
        assert!(!has_promotable_opposing_hairpin_gap_tri(
            &small_tile,
            small_mask
        ));
        let (small_ft, small_promoted) =
            promote_opposing_hairpin_gap_tris(&small_tile, small_mask, 2, [4.0, 5.0], shift_m);
        assert!(small_ft.is_none() && small_promoted.is_empty());

        // Full 6+ promotable-tri hairpin seam (pt_02 / ee_05 / ee_09 pattern): expands 3 vertex-
        // hops strictly within `in_mask || gap` so `gap_count == 1` and nearby `in_mask` fringe
        // tris move into opaque planar Section 1 while tris beyond 3 hops and outside tris stay.
        let mut chain_positions = positions_cm;
        let h1 = chain_positions.len() as u32;
        chain_positions.push([900.0, 0.0, 1000.0]);
        let h2 = chain_positions.len() as u32;
        chain_positions.push([900.0, -200.0, 1000.0]);
        let h1_b = chain_positions.len() as u32;
        chain_positions.push([880.0, -200.0, 1000.0]);
        let h3 = chain_positions.len() as u32;
        chain_positions.push([900.0, -400.0, 1000.0]);
        let h4 = chain_positions.len() as u32;
        chain_positions.push([900.0, -600.0, 1000.0]);
        let h5 = chain_positions.len() as u32;
        chain_positions.push([900.0, -800.0, 1000.0]);
        let mut tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            normals: vec![[0.0, 0.0, 1.0]; chain_positions.len()],
            positions_cm: chain_positions,
            indices: vec![
                0, 1, 3, // 1 gap vert -> promoted (hop 0 -> 1)
                1, 4, 3, // core 2 gap verts -> promoted
                1, 2, 4, // core 2 gap verts -> promoted
                4, 7, 6, // core 2 gap verts -> promoted
                4, 5, 7, // core 2 gap verts -> promoted
                7, 10, 9, // core 2 gap verts -> promoted
                7, 8, 10, // core 2 gap verts -> promoted
                0, 3, h1, // in_mask hop 1 -> 2 -> promoted
                h1, h2, h1_b, // in_mask hop 2 -> 3 -> promoted
                h2, h3, h4, // in_mask touching hop-3 vert h2 -> promoted
                h3, h4, h5, // in_mask beyond 3 hops -> stays in Section 0
                outside_a, 0, outside_b, // outside vertices -> never promoted
                outside_a, 1, h1, // gap vert paired with outside -> never promoted
            ],
        };
        let (_depressed, masks) = depress_section0_bulges_under_masked_section1_with_masks(
            std::slice::from_mut(&mut tile),
            &masked_tris,
            shift_m,
        );
        let mask = &masks[0];
        assert!(has_promotable_opposing_hairpin_gap_tri(&tile, mask));
        let (filtered, promoted) =
            promote_opposing_hairpin_gap_tris(&tile, mask, 2, [4.0, 5.0], shift_m);
        let filtered = filtered.expect("must return filtered Section 0 tile");
        assert_eq!(
            filtered.indices,
            vec![h3, h4, h5, outside_a, 0, outside_b, outside_a, 1, h1]
        );
        assert_eq!(promoted.len(), 10);
        for tri in &promoted {
            assert_eq!(tri.material_slot, 2);
            assert_eq!(tri.edge_u, [0.5; 3]);
            assert_eq!(tri.outer_weight, [0.0; 3]);
        }
        assert!((promoted[0].uv0[0][0] - 9.5 / 4.0).abs() < 1e-5);
        assert!((promoted[0].uv0[1][0] - 10.5 / 4.0).abs() < 1e-5);
        assert!((promoted[1].uv0[1][1] - 2.0 / 5.0).abs() < 1e-5);
    }

    fn notched_hairpin_fixture() -> (TerrainTile, Vec<Section1RoadTri>, [u32; 4], Vec<u32>) {
        let (mut positions_cm, _outside_a, _outside_b, mut masked_tris) =
            opposing_hairpin_gap_fixture();
        // Leg B outer x=12.50 boundary plus perpendicular flange at (12.80, 3.30)-(14.00, 3.30)
        // forming a ~102 deg concave pocket (dot = -0.21) without hitting -0.70 opposing-gap cutoff.
        let tri = |pos| Section1RoadTri {
            pos,
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0, 0.0], [0.0, 1.0], [0.12, 1.0]],
            outer_weight: [0.0; 3],
            edge_u: [0.0, 0.0, 0.12],
            material_slot: 0,
        };
        masked_tris.push(tri([
            [12.5, -1.0, 10.0],
            [12.5, 9.0, 10.0],
            [11.5, 9.0, 10.0],
        ]));
        masked_tris.push(tri([
            [12.8, 3.3, 10.0],
            [14.0, 3.3, 10.0],
            [14.0, 3.2, 10.0],
        ]));
        let mut push = |p| {
            let idx = positions_cm.len() as u32;
            positions_cm.push(p);
            idx
        };
        let v_crotch_sealed = push([1265.0, -400.0, 1010.0]); // +10 cm checks no Pass C flatten
        let v_crotch_pinch2 = push([1265.0, -260.0, 1000.0]); // concave, only 2 tris
        let v_non_crotch_pinch3 = push([800.0, -400.0, 1000.0]); // non-crotch, 3 tris
        let v_straight_edge = push([1256.0, -700.0, 1000.0]); // 0.06 m off straight edge
        let kept_tris = [
            [2, 5, v_crotch_pinch2],
            [5, 8, v_crotch_pinch2],
            [3, 6, v_non_crotch_pinch3],
            [6, 9, v_non_crotch_pinch3],
            [3, 9, v_non_crotch_pinch3],
        ];
        let indices: Vec<u32> = [
            [1, 4, 3],
            [1, 2, 4],
            [4, 7, 6],
            [4, 5, 7],
            [7, 10, 9],
            [7, 8, 10],
            [10, 11, 13],
            [2, 5, v_crotch_sealed],
            [5, 8, v_crotch_sealed],
            [8, 11, v_crotch_sealed],
        ]
        .into_iter()
        .chain(kept_tris)
        .flatten()
        .collect();
        let tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            normals: vec![[0.0, 0.0, 1.0]; positions_cm.len()],
            positions_cm,
            indices,
        };
        (
            tile,
            masked_tris,
            [
                v_crotch_sealed,
                v_crotch_pinch2,
                v_non_crotch_pinch3,
                v_straight_edge,
            ],
            kept_tris.into_iter().flatten().collect(),
        )
    }

    #[test]
    fn opposing_hairpin_gap_promotion_seals_tight_crotch_and_pinched_notch_tris() {
        let shift_m = [0.0, 0.0, 0.0];
        let (
            mut tile,
            masked_tris,
            [
                v_crotch_sealed,
                v_crotch_pinch2,
                v_non_crotch_pinch3,
                v_straight_edge,
            ],
            expected_kept,
        ) = notched_hairpin_fixture();
        let (_depressed, masks) = depress_section0_bulges_under_masked_section1_with_masks(
            std::slice::from_mut(&mut tile),
            &masked_tris,
            shift_m,
        );
        let mask = &masks[0];
        for v in [v_crotch_sealed, v_crotch_pinch2] {
            let vi = v as usize;
            assert!(
                !mask.sec1_mask[vi]
                    && !mask.in_opposing_hairpin_gap[vi]
                    && mask.in_tight_crotch[vi]
            );
        }
        assert!((tile.positions_cm[v_crotch_sealed as usize][2] - 1010.0).abs() < 1e-4);
        assert!(
            !mask.sec1_mask[v_non_crotch_pinch3 as usize]
                && !mask.in_opposing_hairpin_gap[v_non_crotch_pinch3 as usize]
                && !mask.in_tight_crotch[v_non_crotch_pinch3 as usize]
        );
        assert!(!mask.in_tight_crotch[v_straight_edge as usize]);
        let (filtered, promoted) =
            promote_opposing_hairpin_gap_tris(&tile, mask, 2, [4.0, 5.0], shift_m);
        assert_eq!(
            filtered
                .expect("must return filtered Section 0 tile")
                .indices,
            expected_kept
        );
        assert_eq!(promoted.len(), 10);

        let concave = [([0.0, 0.25, 10.0], 0.25), ([0.40, -0.45, 10.0], 0.602)];
        assert!(is_tight_crotch_vertex(
            [0.0, 0.0],
            [0.0, 0.25, 10.0],
            0.25,
            &concave
        ));
        let straight = [([0.0, 0.25, 10.0], 0.25), ([0.40, 0.25, 10.0], 0.472)];
        assert!(!is_tight_crotch_vertex(
            [0.0, 0.0],
            [0.0, 0.25, 10.0],
            0.25,
            &straight
        ));
        let close_straight = [([0.0, 0.06, 10.0], 0.06), ([0.50, 0.06, 10.0], 0.504)];
        assert!(!is_tight_crotch_vertex(
            [0.0, 0.0],
            [0.0, 0.06, 10.0],
            0.06,
            &close_straight
        ));
    }

    #[test]
    fn pt02_opposing_hairpin_gap_promotes_at_2p64m_without_single_ribbon_spillover() {
        let shift_m = [0.0, 0.0, 0.0];
        // v0 = (-0.05, 0.0) in 2.0 m cell (-1, 0):
        //   p1 = (-0.22, 0.0) -> d1 = 0.17 m, v1 = (-1.0, 0.0).
        //   p2 = (-0.05 + 2.47 * 0.74, 2.47 * sqrt(1 - 0.74^2)) -> d2 = 2.47 m, sum = 2.64 m, dot = -0.74.
        // v1 = (-0.05, 10.0) in cell (-1, 5): d1 = 0.17 m, d2 = 2.15 m across cell boundary (cx=-1 -> cx=+1).
        // v2 = (-3.0, 0.0): single-ribbon outside edge (must never promote).
        let cos_t = 0.74f32;
        let sin_t = (1.0f32 - cos_t * cos_t).sqrt();
        let vx0 = -0.05f32;
        let p2 = [vx0 + 2.47 * cos_t, 2.47 * sin_t];
        let tang = [-sin_t, cos_t];
        let mut tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![
                [vx0 * 100.0, 0.0, 1005.0],
                [vx0 * 100.0, -1000.0, 1005.0],
                [-300.0, 0.0, 1005.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            indices: Vec::new(),
        };
        let masked_tris = vec![
            // Left outer edge at x = -0.22 spanning y = [-2.0, 12.0].
            Section1RoadTri {
                pos: [[-0.22, -2.0, 10.0], [-0.22, 12.0, 10.0], [-1.72, 5.0, 10.0]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0; 2]; 3],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.0, 0.12],
                material_slot: 0,
            },
            // Right angled opposing outer edge centered at p2 (dot = -0.74, d1+d2 = 2.64 m).
            Section1RoadTri {
                pos: [
                    [p2[0] - tang[0] * 0.6, p2[1] - tang[1] * 0.6, 10.0],
                    [p2[0] + tang[0] * 0.6, p2[1] + tang[1] * 0.6, 10.0],
                    [p2[0] + cos_t * 1.5, p2[1] + sin_t * 1.5, 10.0],
                ],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0; 2]; 3],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.0, 0.12],
                material_slot: 0,
            },
            // Cross-cell opposing outer edge at x = 2.10 (cx = +1 vs v1's cx = -1).
            Section1RoadTri {
                pos: [[2.10, 8.5, 10.0], [3.60, 10.0, 10.0], [2.10, 11.5, 10.0]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0; 2]; 3],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.12, 0.0],
                material_slot: 0,
            },
        ];
        let (_depressed, masks) = depress_section0_bulges_under_masked_section1_with_masks(
            std::slice::from_mut(&mut tile),
            &masked_tris,
            shift_m,
        );
        let mask = &masks[0];
        assert!(
            mask.in_opposing_hairpin_gap[0],
            "pt_02 geometry (d1=0.17, d2=2.47, sum=2.64, dot=-0.74) must promote"
        );
        assert!(
            mask.in_opposing_hairpin_gap[1],
            "cross-cell opposing edge (cx=-1 to cx=+1, dx=2) must promote"
        );
        assert!(
            !mask.in_opposing_hairpin_gap[2],
            "single-ribbon outside vertex must have zero spillover"
        );
        assert!((tile.positions_cm[0][2] * 0.01 - 10.00).abs() < 1e-4);
        assert!((tile.positions_cm[2][2] * 0.01 - 10.05).abs() < 1e-5);
    }

    #[test]
    fn masked_sec0_clamps_fringe_pokes_protects_flush_and_recesses_worldpave() {
        let shift_m = [0.0, 0.0, 0.0];
        // Case A: +240 mm snow poke at eu=0.03 drops cleanly to s1 - [3..6] mm (zero poke, zero
        // crater), an isolated already-flush region at s1 - 4 mm moves 0.0 mm, OUT neighbor moves
        // 0.0 mm, and WorldPave interior (eu=0.5) recesses cleanly to s1 - 30 mm.
        let mut fringe_tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![
                [0.0, 0.0, 1024.3],
                [100.0, 0.0, 1002.5],
                [-100.0, 0.0, 1005.0],
                [0.0, -100.0, 1002.5],
                [500.0, 0.0, 1002.0],
                [1000.0, 0.0, 999.9],
                [1100.0, 0.0, 999.9],
                [1000.0, -100.0, 999.9],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 8],
            indices: vec![0, 1, 3, 2, 0, 3, 5, 6, 7],
        };
        let fringe_s1 = vec![
            Section1RoadTri {
                pos: [
                    [-0.2, -0.2, 10.003],
                    [1.5, -0.2, 10.003],
                    [0.5, 1.5, 10.003],
                ],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0; 2]; 3],
                outer_weight: [0.0; 3],
                edge_u: [0.02, 0.04, 0.03],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[4.0, -1.0, 10.003], [6.0, -1.0, 10.003], [5.0, 1.0, 10.003]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0; 2]; 3],
                outer_weight: [0.0; 3],
                edge_u: [0.5; 3],
                material_slot: 1,
            },
            Section1RoadTri {
                pos: [
                    [9.5, -0.5, 10.003],
                    [11.5, -0.5, 10.003],
                    [10.5, 1.5, 10.003],
                ],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0; 2]; 3],
                outer_weight: [0.0; 3],
                edge_u: [0.02, 0.04, 0.03],
                material_slot: 0,
            },
        ];
        depress_section0_bulges_under_masked_section1(
            std::slice::from_mut(&mut fringe_tile),
            &fringe_s1,
            shift_m,
        );
        let z_poke = fringe_tile.positions_cm[0][2] * 0.01;
        assert!(
            (9.997 - 1e-4..=10.000 + 1e-4).contains(&z_poke),
            "eu=0.03 +240 mm snow poke must clamp flush to s1 - [3..6] mm, got {z_poke:.4}"
        );
        let z_flush = fringe_tile.positions_cm[5][2] * 0.01;
        assert!(
            (z_flush - 9.999).abs() < 1e-5,
            "already-flush vertex (s1 - 4 mm) must move 0.0 mm, got {z_flush:.5}"
        );
        let z_out = fringe_tile.positions_cm[2][2] * 0.01;
        assert!(
            (z_out - 10.050).abs() < 1e-5,
            "OUT vertex must never drop with allow_out_drop=false, got {z_out:.5}"
        );
        let z_worldpave = fringe_tile.positions_cm[4][2] * 0.01;
        assert!(
            (z_worldpave - 9.973).abs() < 1e-4,
            "WorldPave (eu=0.5) must recess cleanly to s1 - 30 mm (9.973), got {z_worldpave:.4}"
        );
    }

    #[test]
    fn masked_sec0_normalizes_tri_pair_drop_weights() {
        // Direct check of evaluate_tri_pair_drop weight normalization (no 1/w_in cratering).
        // At s1=(0.4, 0.4), w_s0 = [0.20, 0.40, 0.40]: old 1/sum_w_in_sq amplified delta=0.012 m by
        // 5x into a 0.060 m crater; normalized w/sum_w_in keeps req_drop[0] == delta (0.012 m).
        let s1 = MaskedSec1BaryTri::from_tri(&Section1RoadTri {
            pos: [[0.2, 0.4, 10.000], [0.4, 0.4, 10.000], [0.2, 0.6, 10.000]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0; 2]; 3],
            outer_weight: [0.0; 3],
            edge_u: [0.12, 0.12, 0.12],
            material_slot: 0,
        })
        .unwrap();
        let mut req_drop = [0.0f32; 3];
        evaluate_tri_pair_drop(
            [[0.0, 0.0, 10.006], [1.0, 0.0, 10.006], [0.0, 1.0, 10.006]],
            [true, false, false],
            &s1,
            &mut req_drop,
            [0, 1, 2],
            MaskedSec0TriClearanceCfg {
                iters: 1,
                min_edge_u: MASKED_SEC0_TRI_MIN_EDGE_U,
                trigger_clear_m: MASKED_SEC0_TRI_TRIGGER_CLEAR_M,
                target_clear_m: MASKED_SEC0_TRI_TARGET_CLEAR_M,
                include_s0_verts: false,
                blame_only_above_plane: false,
                allow_out_drop: false,
                max_in_drop_m: MASKED_SEC0_OVERLAP_Z_CAP_M,
            },
        );
        assert!(
            (req_drop[0] - 0.012).abs() < 1e-4,
            "normalized weight drop must stay delta=0.012 m (not 5x=0.060 m), got {:.4}",
            req_drop[0]
        );
        assert_eq!(req_drop[1], 0.0);
        assert_eq!(req_drop[2], 0.0);
    }

    #[test]
    fn post_redrape_pass_b_clamps_opaque_and_fringe_snow_pokes_with_floor() {
        let shift_m = [0.0, 0.0, 0.0];
        // Both opaque snow poke (+16 mm at eu=0.12) and fringe snow poke (+17 mm at eu=0.06)
        // clear cleanly post-redrape without pushing eu=0.06 below s1 - 6 mm (9.997 m).
        let mut snow_tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![
                [0.0, 0.0, 1000.0],
                [100.0, 0.0, 1002.0],
                [200.0, 0.0, 1001.9],
                [300.0, 0.0, 1000.0],
                [0.0, -200.0, 1000.0],
                [100.0, -200.0, 1000.0],
                [200.0, -200.0, 1000.0],
                [300.0, -200.0, 1000.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 8],
            indices: vec![0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6],
        };
        let snow_s1 = vec![
            Section1RoadTri {
                pos: [[0.0, 0.0, 10.003], [3.0, 0.0, 10.003], [3.0, 2.0, 10.003]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0; 2]; 3],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.18, 0.18],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[0.0, 0.0, 10.003], [3.0, 2.0, 10.003], [0.0, 2.0, 10.003]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0; 2]; 3],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.18, 0.0],
                material_slot: 0,
            },
        ];
        depress_section0_ridges_after_redrape(
            std::slice::from_mut(&mut snow_tile),
            &snow_s1,
            shift_m,
        );
        let z_snow_opaque = snow_tile.positions_cm[2][2] * 0.01;
        let z_snow_fringe = snow_tile.positions_cm[1][2] * 0.01;
        assert!(
            z_snow_opaque <= 10.0005,
            "opaque eu=0.12 +16 mm snow poke must clear cleanly post-redrape, got {z_snow_opaque:.4}"
        );
        assert!(
            (9.997 - 1e-4..=10.0005).contains(&z_snow_fringe),
            "fringe eu=0.06 snow poke must clear cleanly without dropping below 9.997 m, got {z_snow_fringe:.4}"
        );
    }

    #[test]
    fn olive_roadside_material1_skips_gravel_fringe_while_warm_material1_keeps_it() {
        // Genuine green/olive pixels (G - R >= 5) trigger >1.5%, while neutral speckle (G - R = +1..+4)
        // on warm tan gravel (MX Lyr0_C) stays 0.0%.
        let mut olive_rgba = vec![0u8; 200 * 4];
        for (i, px) in olive_rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *px = if i < 9 {
                [110, 115, 90, 255]
            } else {
                [150, 130, 100, 255]
            };
        }
        let mut warm_speckle_rgba = [150u8, 128, 96, 255].repeat(200);
        for px in warm_speckle_rgba.as_chunks_mut::<4>().0.iter_mut().take(40) {
            *px = [120, 124, 96, 255];
        }
        let olive_frac = compute_rgba_green_over_red_frac(&olive_rgba);
        let warm_frac = compute_rgba_green_over_red_frac(&warm_speckle_rgba);
        assert!((olive_frac - 0.045).abs() < 1e-5);
        assert_eq!(warm_frac, 0.0);

        let road_tris = vec![([0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [20.0, 10.0, 0.0])];
        let tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![[1000.0, -200.0, 0.0], [1000.0, -1500.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 2],
            indices: Vec::new(),
        };
        let mut splat = vec![[2u8, 3u8, 180u8]; PWS_SPLAT_DIM * PWS_SPLAT_DIM];
        splat[0] = [2u8, 3u8, 180u8];
        let terrain = ExtractedTerrain {
            splat_tiles: vec![wrcg_formats::terrain_extract::PwsSplatTile {
                node: wrcg_formats::terrain_extract::PwsNode {
                    index: 0,
                    level: 5,
                    x0_m: 0.0,
                    y0_m: 0.0,
                    size_m: 128.0,
                    offset: 0,
                    compressed_size: 1,
                },
                splat,
            }],
            ..empty_test_extracted_terrain("MX", Vec::new())
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let tmp =
            std::env::temp_dir().join(format!("acr_builder_olive_fringe_{}", std::process::id()));
        let wrcg_fs = WrcgFs::new(tmp.clone(), tmp.clone());
        let donors = DonorClonerPool::open(Path::new(env!("CARGO_MANIFEST_DIR")));
        let input = test_planar_road_cook_input(&pool, &wrcg_fs, &terrain, &tmp, &donors);
        let run = |roadside_is_olive: bool| {
            let spt = ServiceParkTerrainSharedAssets {
                layers: BTreeMap::new(),
                valid_layer_ids: vec![1, 2, 3],
                roadside_layer_id: 1,
                roadside_mean_linear_rgb: None,
                roadside_is_olive,
                layer_zero_id: None,
                macro_var_mask: ("/Game/Test/Mask".into(), "Mask".into()),
                tarmac_layer_ids: [false; 128],
                surface_class: RoadSurfaceClass::GravelOrDirt,
            };
            compute_service_park_tile_vertex_colors(
                &ServiceParkTileBakeArgs {
                    tile: &tile,
                    tx_tok: "P0",
                    ty_tok: "P0",
                    bounds_m: [0.0, 0.0, 128.0],
                    touches_road: true,
                    shoulder_tris: &[],
                    padded_shoulder_tris: &[],
                    clipped_sec1: &[],
                    road_simple_slots: &[],
                    road_simple_slot_lumas: &[],
                    road_tris: &road_tris,
                    wall_curb_grid: None,
                    road_blend_slot: None,
                    is_snow: false,
                    spt: &spt,
                },
                &input,
                [1, 2, 3, 4],
            )
            .sec0_vc
        };
        let olive_vc = run(olive_frac > ROADSIDE_OLIVE_GREEN_FRAC_MAX);
        let warm_vc = run(warm_frac > ROADSIDE_OLIVE_GREEN_FRAC_MAX);
        assert_eq!(
            olive_vc[0], olive_vc[1],
            "olive Material1 (>1.5% G>R) must skip gravel_fringe_material1_weight override"
        );
        assert_eq!(
            warm_vc[0],
            [0, 0, 255, 0],
            "warm Material1 (0.0% G>R) must keep pure M1 gravel fringe"
        );
    }

    #[test]
    fn disambiguate_ptx_stems_resolves_bark_and_infested_collisions_deterministically() {
        let a = "WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/CRYPTOMERIAJAPONICA/TEXTURES/BARK_DIFF.PTX";
        let b = "WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/GINKO/TEXTURES/BARK_DIFF.PTX";
        let c = "WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/ERABLE/TEXTURES/INFESTEDTREEBARK_DIFF.PTX";
        let d = "WIN32/GRAPH/VEGETATIONS_HOUDINI/BUSH/ERABLE/TEXTURES/INFESTEDTREEBARK_DIFF.PTX";
        let u = "WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/CEDAR/TEXTURES/UNIQUE_LEAF_DIFF.PTX";
        let m1 = build_disambiguated_ptx_stems([a, b, c, d, u]);
        let m2 = build_disambiguated_ptx_stems([u, d, b, c, a]);
        assert_eq!(m1, m2, "disambiguation must be order-independent");
        assert_eq!(m1[&normalize_vpath_key(a)], "CRYPTOMERIAJAPONICA_BARK_DIFF");
        assert_eq!(m1[&normalize_vpath_key(b)], "GINKO_BARK_DIFF");
        assert_eq!(
            m1[&normalize_vpath_key(c)],
            "TREE_ERABLE_INFESTEDTREEBARK_DIFF"
        );
        assert_eq!(
            m1[&normalize_vpath_key(d)],
            "BUSH_ERABLE_INFESTEDTREEBARK_DIFF"
        );
        assert_eq!(
            m1[&normalize_vpath_key(u)],
            "UNIQUE_LEAF_DIFF",
            "unambiguous stem must stay unchanged"
        );
        let all_upper: HashSet<String> = m1.values().map(|s| s.to_ascii_uppercase()).collect();
        assert_eq!(all_upper.len(), 5, "all UE5 object names must be unique");
    }

    #[test]
    fn curb_bounded_tarmac_shoulder_clamps_to_full_asphalt_while_open_side_feathers() {
        // Mirrors fr_09 (P0_M4): no retaining walls, concrete sidewalk/curb strictly along x = 10.0.
        let curb_tris = vec![([10.0, -5.0, 9.8], [12.0, -5.0, 9.8], [12.0, 15.0, 10.15])];
        let grid = WallCurbProximityGrid::build(&curb_tris);
        let tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![[0.0, 0.0, 1000.0]],
            normals: vec![[0.0, 0.0, 1.0]],
            indices: Vec::new(),
        };
        let shoulder = [Section1RoadTri {
            // v0 = curb-bounded right outer edge (0.35 m from sidewalk), v1 = open left outer edge,
            // v2 = inner white paint line (t_out = 0.0).
            pos: [[9.65, 5.0, 10.0], [3.0, 5.0, 10.0], [6.5, 5.0, 10.0]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[1.0, 0.0], [0.0, 0.0], [0.2, 0.0]],
            outer_weight: [1.0, 1.0, 0.0],
            edge_u: [0.0, 0.0, 0.2],
            material_slot: 0,
        }];
        let spt = ServiceParkTerrainSharedAssets {
            layers: BTreeMap::new(),
            valid_layer_ids: vec![0, 2, 6],
            roadside_layer_id: 0,
            roadside_mean_linear_rgb: None,
            roadside_is_olive: false,
            layer_zero_id: None,
            macro_var_mask: ("/Game/Test/Mask".into(), "Mask".into()),
            tarmac_layer_ids: [false; 128],
            surface_class: RoadSurfaceClass::Tarmac,
        };
        let terrain = empty_test_extracted_terrain("FR", Vec::new());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let tmp =
            std::env::temp_dir().join(format!("acr_builder_fr09_curb_vc_{}", std::process::id()));
        let wrcg_fs = WrcgFs::new(tmp.clone(), tmp.clone());
        let donors = DonorClonerPool::open(Path::new(env!("CARGO_MANIFEST_DIR")));
        let input = test_planar_road_cook_input(&pool, &wrcg_fs, &terrain, &tmp, &donors);
        let bp = road_blend_surface_params(RoadSurfaceClass::Tarmac);
        let ServiceParkTileVertexColors { shoulder_vc, .. } =
            compute_service_park_tile_vertex_colors(
                &ServiceParkTileBakeArgs {
                    tile: &tile,
                    tx_tok: "P0",
                    ty_tok: "M4",
                    bounds_m: [0.0, 0.0, 128.0],
                    touches_road: true,
                    shoulder_tris: &shoulder,
                    padded_shoulder_tris: &[],
                    clipped_sec1: &[],
                    road_simple_slots: &[],
                    road_simple_slot_lumas: &[],
                    road_tris: &[],
                    wall_curb_grid: Some(&grid),
                    road_blend_slot: Some(TileRoadBlendChoice {
                        slot_idx: 0,
                        layer: TerrainPbrLayerSpec::default(),
                        params: bp,
                        mean_srgb_luma: 43.0,
                    }),
                    is_snow: false,
                    spt: &spt,
                },
                &input,
                [0, 2, 6, 0],
            );
        assert_eq!(
            shoulder_vc[0][0][3], 255,
            "curb-bounded fr_09 right shoulder must stay pure Material4 asphalt (A=255)"
        );
        assert!(
            shoulder_vc[0][1][3] < 100,
            "open opposite tarmac shoulder must remain feathered, got {}",
            shoulder_vc[0][1][3]
        );
    }

    fn decode_bc3_alpha_block(block: &[u8]) -> [u8; 16] {
        let a0 = block[0];
        let a1 = block[1];
        let mut pal = [0u8; 8];
        pal[0] = a0;
        pal[1] = a1;
        if a0 > a1 {
            for i in 1..=6 {
                pal[i + 1] =
                    (((7 - i) as u16 * u16::from(a0) + i as u16 * u16::from(a1)) / 7) as u8;
            }
        } else {
            for i in 1..=4 {
                pal[i + 1] =
                    (((5 - i) as u16 * u16::from(a0) + i as u16 * u16::from(a1)) / 5) as u8;
            }
            pal[6] = 0;
            pal[7] = 255;
        }
        let mut bits = 0u64;
        for (i, &b) in block[2..8].iter().enumerate() {
            bits |= u64::from(b) << (i * 8);
        }
        let mut out = [0u8; 16];
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = pal[((bits >> (i * 3)) & 7) as usize];
        }
        out
    }

    #[test]
    fn bayer4x4_alpha_dither_is_binary_preserves_mean_and_keeps_downsampling_undithered() {
        for alpha in [0u8, 8, 9, 64, 128, 192, 244, 245, 255] {
            let mut rgba = vec![120u8; 8 * 8 * 4];
            for px in rgba.as_chunks_mut::<4>().0 {
                px[3] = alpha;
            }
            apply_bayer4x4_alpha_dither(&mut rgba, 8, 8);
            let mut sum = 0u64;
            for px in rgba.as_chunks::<4>().0 {
                assert!(px[3] == 0 || px[3] == 255, "non-binary alpha {}", px[3]);
                sum += u64::from(px[3]);
            }
            if alpha <= 8 {
                assert_eq!(sum, 0);
            } else if alpha >= 245 {
                assert_eq!(sum, 64 * 255);
            } else {
                let mean = sum as f32 / 64.0;
                assert!(
                    (mean - f32::from(alpha)).abs() <= 16.0,
                    "alpha={alpha} mean={mean}"
                );
            }
        }

        // Constant alpha=128 across 16x16: mip0 AND mip1 AND mip2 must stay strictly {0, 255}
        // with exact 8/16 (50%) coverage in every 4x4 block, proving cur_rgba stayed un-dithered.
        let mut strip = vec![60u8; 16 * 16 * 4];
        for px in strip.as_chunks_mut::<4>().0 {
            px[3] = 128;
        }
        let dithered_mips = build_rgba_bc3_mip_chain(&strip, 16, 16, true).expect("bc3 dither");
        assert!(dithered_mips.len() >= 3);
        for mip in &dithered_mips[..3] {
            let blocks = mip.data.as_chunks::<16>().0;
            assert_ne!(blocks.len(), 0);
            for blk in blocks {
                let alphas = decode_bc3_alpha_block(&blk[..8]);
                assert!(
                    alphas.iter().all(|&a| a == 0 || a == 255),
                    "mip {}x{} produced non-binary alpha {alphas:?}",
                    mip.size_x,
                    mip.size_y
                );
                let ones = alphas
                    .iter()
                    .fold(0usize, |acc, &a| acc + usize::from(a == 255));
                assert_eq!(
                    ones, 8,
                    "mip {}x{} lost un-dithered 50% coverage (got {ones}/16)",
                    mip.size_x, mip.size_y
                );
            }
        }

        // Non-dithered path preserves intermediate alpha (not binarized).
        let smooth_mips = build_rgba_bc3_mip_chain(&strip, 16, 16, false).expect("bc3 smooth");
        let smooth_a = decode_bc3_alpha_block(&smooth_mips[0].data[..8]);
        assert!(smooth_a.iter().all(|&a| (126..=130).contains(&a)));
    }

    #[test]
    fn split_static_wall_and_bridge_tris_isolates_bridge_aabbs_and_rejects_signs() {
        let mk_asset = |vpath: &str, bmin: Vec3, bmax: Vec3| ExtractedPropAsset {
            psi_path: vpath.to_string(),
            p3d_path: vpath.replace(".PSI", ".P3D"),
            psi_bindings: BTreeMap::new(),
            psi_bindings_by_slot: BTreeMap::new(),
            materials_by_node: BTreeMap::new(),
            materials_by_pma: BTreeMap::new(),
            mesh_bbox_min: bmin,
            mesh_bbox_max: bmax,
            mesh_count: 1,
            phys_shapes: Vec::new(),
        };
        let mk_inst = |node_id: u32, name: &str, path: &str, pos: Vec3| PlacedPropInstance {
            node_id,
            node_name: name.to_string(),
            psi_path: path.to_string(),
            p3d_path: Some(path.replace(".PSI", ".P3D")),
            world_transform: Mat4::from_translation(pos),
            materials: Vec::new(),
            simple_colliders: Vec::new(),
            has_triangle_mesh_collider: false,
            max_visible_distance: None,
            is_static_baked: true,
            custom_color: None,
            is_water: false,
        };
        let mut ir = empty_test_stage_ir();
        ir.prop_catalog.insert(
            "DATA:/PROPS/WALL_01.PSI".to_string(),
            mk_asset(
                "DATA:/PROPS/WALL_01.PSI",
                Vec3::new(-1.0, -2.0, 0.0),
                Vec3::new(1.0, 2.0, 3.0),
            ),
        );
        ir.prop_catalog.insert(
            "DATA:/PROPS/MC_BRIDGE_01.PSI".to_string(),
            mk_asset(
                "DATA:/PROPS/MC_BRIDGE_01.PSI",
                Vec3::new(-4.0, -5.0, -18.0),
                Vec3::new(4.0, 5.0, 0.87),
            ),
        );
        ir.prop_catalog.insert(
            "DATA:/PROPS/BRIDGE_SIGN_01.PSI".to_string(),
            mk_asset(
                "DATA:/PROPS/BRIDGE_SIGN_01.PSI",
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 2.0),
            ),
        );
        ir.prop_instances.push(mk_inst(
            1,
            "WrcgProp_0001_WALL_01",
            "DATA:/PROPS/WALL_01.PSI",
            Vec3::new(10.0, 0.0, 0.0),
        ));
        ir.prop_instances.push(mk_inst(
            2,
            "WrcgProp_01360_MC_BRIDGE_01",
            "DATA:/PROPS/MC_BRIDGE_01.PSI",
            Vec3::new(100.0, 50.0, 20.0),
        ));
        ir.prop_instances.push(mk_inst(
            3,
            "WrcgProp_01361_BRIDGE_SIGN_01",
            "DATA:/PROPS/BRIDGE_SIGN_01.PSI",
            Vec3::ZERO,
        ));

        let raw_tris = collect_static_wall_footprint_tris(&ir);
        assert_eq!(raw_tris.len(), 16, "12 wall tris + 4 bridge quad tris");
        let (wall_only, bridge_aabbs) = split_static_wall_and_bridge_tris(&raw_tris);
        assert_eq!(wall_only.len(), 12);
        assert_eq!(bridge_aabbs.len(), 1);
        assert_eq!(bridge_aabbs[0], ([96.0, 45.0, 2.0], [104.0, 55.0, 20.87]));

        // Arbitrary hand-written triangles remain untouched as wall tris with zero bridges.
        let custom = [([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])];
        let (w_custom, b_custom) = split_static_wall_and_bridge_tris(&custom);
        assert_eq!(w_custom.len(), 1);
        assert_eq!(b_custom, []);
    }

    #[test]
    fn opposing_hairpin_single_curve_bend_minus_0p60_is_rejected() {
        let shift_m = [0.0, 0.0, 0.0];
        let cos_t = 0.60f32;
        let sin_t = (1.0f32 - cos_t * cos_t).sqrt();
        let vx0 = -0.05f32;
        let p2 = [vx0 + 2.0 * cos_t, 2.0 * sin_t];
        let tang = [-sin_t, cos_t];
        let mut tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![[vx0 * 100.0, 0.0, 1005.0]],
            normals: vec![[0.0, 0.0, 1.0]],
            indices: Vec::new(),
        };
        let masked_tris = vec![
            Section1RoadTri {
                pos: [[-0.22, -2.0, 10.0], [-0.22, 2.0, 10.0], [-1.72, 0.0, 10.0]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0; 2]; 3],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.0, 0.12],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [
                    [p2[0] - tang[0] * 0.6, p2[1] - tang[1] * 0.6, 10.0],
                    [p2[0] + tang[0] * 0.6, p2[1] + tang[1] * 0.6, 10.0],
                    [p2[0] + cos_t * 1.5, p2[1] + sin_t * 1.5, 10.0],
                ],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0; 2]; 3],
                outer_weight: [0.0; 3],
                edge_u: [0.0, 0.0, 0.12],
                material_slot: 0,
            },
        ];
        let (_depressed, masks) = depress_section0_bulges_under_masked_section1_with_masks(
            std::slice::from_mut(&mut tile),
            &masked_tris,
            shift_m,
        );
        assert!(
            !masks[0].in_opposing_hairpin_gap[0],
            "dot = -0.60 single-curve bend must be rejected under -0.70 threshold"
        );
    }

    #[test]
    fn masked_sec0_initial_pass_b_skips_sub_plane_in_mask_vert_and_caps_drop_at_60mm() {
        let shift_m = [0.0, 0.0, 0.0];
        // Case 1 (pt_02 s0[11032]): mixed tri with lone IN vertex already below flat s1 (9.975 m)
        // and an OUT neighbor elevated +220 mm above s1. Must NOT crater the IN vertex.
        let mut mixed_tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![
                [0.0, 0.0, 1022.0],
                [100.0, 0.0, 997.5],
                [0.0, -100.0, 998.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            indices: vec![0, 1, 2],
        };
        let flat_s1 = vec![Section1RoadTri {
            pos: [[0.6, -0.2, 10.0], [1.4, -0.2, 10.0], [1.0, 0.5, 10.0]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0; 2]; 3],
            outer_weight: [0.0; 3],
            edge_u: [0.12; 3],
            material_slot: 0,
        }];
        depress_section0_bulges_under_masked_section1(
            std::slice::from_mut(&mut mixed_tile),
            &flat_s1,
            shift_m,
        );
        assert!(
            (mixed_tile.positions_cm[1][2] * 0.01 - 9.975).abs() < 1e-5,
            "sub-plane IN vertex must not be cratered by elevated OUT neighbor, got {:.4}",
            mixed_tile.positions_cm[1][2] * 0.01
        );
        assert!(
            (mixed_tile.positions_cm[0][2] * 0.01 - 10.220).abs() < 1e-5,
            "OUT vertex must remain untouched, got {:.4}",
            mixed_tile.positions_cm[0][2] * 0.01
        );

        // Case 2: steep concave s1 dip triggers > 100 mm Pass B demand on v2; INITIAL_CFG caps
        // the initial Pass B per-vertex drop at MASKED_SEC0_TRI_INITIAL_MAX_IN_DROP_M (0.06 m).
        let mut concave_tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![
                [0.0, 0.0, 1000.0],
                [200.0, 0.0, 1000.0],
                [100.0, -200.0, 1000.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            indices: vec![0, 1, 2],
        };
        let deep_concave_s1 = vec![
            Section1RoadTri {
                pos: [[0.0, 0.0, 10.005], [1.0, 0.8, 9.900], [2.0, 0.0, 10.005]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0; 2]; 3],
                outer_weight: [0.0; 3],
                edge_u: [0.10; 3],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[0.0, 0.0, 10.005], [2.0, 0.0, 10.005], [1.0, 2.0, 10.005]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0; 2]; 3],
                outer_weight: [0.0; 3],
                edge_u: [0.10; 3],
                material_slot: 0,
            },
        ];
        depress_section0_bulges_under_masked_section1(
            std::slice::from_mut(&mut concave_tile),
            &deep_concave_s1,
            shift_m,
        );
        let z_capped = concave_tile.positions_cm[2][2] * 0.01;
        let expected_floor = 10.000 - MASKED_SEC0_TRI_INITIAL_MAX_IN_DROP_M;
        assert!(
            (z_capped - expected_floor).abs() < 1e-4,
            "initial Pass B must cap IN drop at 0.06 m ({expected_floor:.4}), got {z_capped:.4}"
        );
    }

    #[test]
    fn masked_sec0_pass_a_clamps_poke_and_caps_at_overlap_limit() {
        let shift_m = [0.0, 0.0, 0.0];
        let flat_s1 = vec![Section1RoadTri {
            pos: [[0.6, -0.2, 10.0], [1.4, -0.2, 10.0], [1.0, 0.5, 10.0]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0; 2]; 3],
            outer_weight: [0.0; 3],
            edge_u: [0.12; 3],
            material_slot: 0,
        }];
        // Pass A clamps a +200 mm IN poke down to s1 - margin(0.12), and caps a +240 mm
        // IN poke at MASKED_SEC0_OVERLAP_Z_CAP_M (0.25 m) below orig_wz (9.9900 m).
        let mut poke_tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![[100.0, 0.0, 1020.0]],
            normals: vec![[0.0, 0.0, 1.0]],
            indices: Vec::new(),
        };
        depress_section0_bulges_under_masked_section1(
            std::slice::from_mut(&mut poke_tile),
            &flat_s1,
            shift_m,
        );
        let z_poke = poke_tile.positions_cm[0][2] * 0.01;
        let expected_poke = 10.000 - masked_sec0_vertex_margin_m(0.12);
        assert!(
            (z_poke - expected_poke).abs() < 1e-4,
            "Pass A must clamp +200 mm poke to {expected_poke:.4}, got {z_poke:.4}"
        );
        let mut capped_poke_tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![[100.0, 0.0, 1024.0]],
            normals: vec![[0.0, 0.0, 1.0]],
            indices: Vec::new(),
        };
        depress_section0_bulges_under_masked_section1(
            std::slice::from_mut(&mut capped_poke_tile),
            &flat_s1,
            shift_m,
        );
        let z_capped_poke = capped_poke_tile.positions_cm[0][2] * 0.01;
        let expected_capped_poke = 10.240 - MASKED_SEC0_OVERLAP_Z_CAP_M;
        assert!(
            (z_capped_poke - expected_capped_poke).abs() < 1e-4,
            "Pass A must cap +240 mm poke at {expected_capped_poke:.4}, got {z_capped_poke:.4}"
        );
    }

    struct RoadSimpleSlotTestEnv {
        tmp: PathBuf,
        tex_road: PathBuf,
        mat_road: PathBuf,
        donors: DonorClonerPool,
        surf_tex: StageTerrainSurfaceTextures,
    }

    impl RoadSimpleSlotTestEnv {
        fn new(tag: &str) -> Self {
            let Some(repo_root) = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3) else {
                panic!("expected repo root three levels above acr-builder");
            };
            let donors = DonorClonerPool::open(repo_root);
            let tmp =
                std::env::temp_dir().join(format!("acr_builder_{tag}_{}", std::process::id()));
            let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
            let (tex_terrain, tex_road, mat_road) = (
                tmp.join("Textures").join("Terrain"),
                tmp.join("Textures").join("Road"),
                tmp.join("Materials").join("Road"),
            );
            for dir in [&tex_terrain, &tex_road, &mat_road] {
                fs::create_dir_all(dir).unwrap();
            }
            let flat_normal =
                emit_shared_terrain_flat_normal("WrcgPtTest", "/Game/Test", &tex_terrain).unwrap();
            let surf_tex = StageTerrainSurfaceTextures {
                flat_normal: Some(flat_normal),
                ..Default::default()
            };
            Self {
                tmp,
                tex_road,
                mat_road,
                donors,
                surf_tex,
            }
        }

        fn emit(
            &self,
            stage_name: &'static str,
            surface_class: RoadSurfaceClass,
            is_planar_intersection: bool,
            rgba: [u8; 4],
            diffuse_uri: &str,
        ) -> Option<RoadSimpleCookedSlot> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            let wrcg_fs = WrcgFs::new(self.tmp.clone(), self.tmp.clone());
            let terrain = empty_test_extracted_terrain("PT", Vec::new());
            let mut input =
                test_planar_road_cook_input(&pool, &wrcg_fs, &terrain, &self.tmp, &self.donors);
            input.stage_name = stage_name;
            let (w, h) = (64u32, 64u32);
            let diffuse = rgba.repeat((w * h) as usize);
            let variant = crate::road_bake::RoadSimpleVariantRgba {
                width: w,
                height: h,
                diffuse_rgba: &diffuse,
                normal_rgba: None,
            };
            emit_single_road_simple_slot(&RoadSimpleSlotEmitInput {
                input: &input,
                pkgs: None,
                tex_road_dir: &self.tex_road,
                mat_road_dir: &self.mat_road,
                slot_idx: 0,
                is_planar_intersection,
                diffuse_uri,
                ior_uri: None,
                tire_map_rgba: None,
                surface_class,
                variant,
                surface_textures: &self.surf_tex,
                terrain_mean_linear_rgb: None,
                roadside_mean_linear_rgb: None,
            })
            .unwrap()
            .map(|c| c.slot)
        }
    }

    impl Drop for RoadSimpleSlotTestEnv {
        fn drop(&mut self) {
            let _ = stage_core::fs_ops::remove_dir_retry(&self.tmp);
        }
    }

    #[test]
    fn road_simple_dither_gravel_vs_bright_snow() {
        let env = RoadSimpleSlotTestEnv::new("iter21_road_dither");
        // Masked GravelOrDirt enables Bayer 4x4 BC3 dithering (strictly binary {0, 255}).
        let gravel_slot = env.emit(
            "WrcgGravelDither",
            RoadSurfaceClass::GravelOrDirt,
            false,
            [148, 122, 92, 255],
            "DATA:/ROADS/RS_GRAVEL_01.PTX",
        );
        let gravel_tex_path = env.tex_road.join("T_WrcgGravelDitherRoadSimpleB.uasset");
        let gravel_asset = Texture2DAsset::read_from_files(&gravel_tex_path).unwrap();
        assert_eq!(gravel_asset.pixel_format, PixelFormat::Dxt5);
        let gravel_decoded = decode_road_texture_rgba8(&gravel_tex_path, PtxFormat::Bc3);
        let gravel_alphas: Vec<u8> = gravel_decoded
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[3])
            .collect();
        assert!(
            gravel_alphas.iter().all(|&a| a == 0 || a == 255),
            "masked GravelOrDirt must emit Bayer-dithered binary alpha"
        );
        assert!(gravel_alphas.contains(&0) && gravel_alphas.contains(&255));

        // Bright Snow (luma >= 110) stays un-dithered (retains intermediate alpha 8 < a < 245).
        let _snow_slot = env.emit(
            "WrcgSnowBright",
            RoadSurfaceClass::Snow,
            false,
            [220, 224, 232, 255],
            "DATA:/ROADS/RS_SNOW_01.PTX",
        );
        let snow_tex_path = env.tex_road.join("T_WrcgSnowBrightRoadSimpleB.uasset");
        let snow_asset = Texture2DAsset::read_from_files(&snow_tex_path).unwrap();
        assert_eq!(snow_asset.pixel_format, PixelFormat::Dxt5);
        let snow_decoded = decode_road_texture_rgba8(&snow_tex_path, PtxFormat::Bc3);
        assert!(
            snow_decoded
                .as_chunks::<4>()
                .0
                .iter()
                .any(|p| p[3] > 8 && p[3] < 245),
            "bright Snow (luma >= 110) must stay un-dithered"
        );

        if env.donors.has_masked_road() {
            let slot = gravel_slot.expect("masked gravel slot");
            let cloner = ue_asset::material::MaterialInstanceCloner::open_donor(
                &env.mat_road
                    .join(format!("{}.uasset", slot.material_ref.asset_name)),
            )
            .unwrap();
            assert_eq!(
                cloner.parent_material().map(|(_, p)| p).as_deref(),
                Some("M_MasterMaskedSurfaces")
            );
        }
    }

    #[test]
    fn road_simple_planar_gravel_uses_masked_donor_and_tarmac_stays_opaque() {
        let env = RoadSimpleSlotTestEnv::new("iter21_road_planar");
        // GravelOrDirt RoadSimplePlanar uses M_MasterMaskedSurfaces with solid opaque PF_DXT5.
        let gravel_planar = env.emit(
            "WrcgGravelPlanar",
            RoadSurfaceClass::GravelOrDirt,
            true,
            [148, 122, 92, 255],
            "DATA:/ROADS/RS_GRAVEL_01.PTX",
        );
        let gp_tex_path = env
            .tex_road
            .join("T_WrcgGravelPlanarRoadSimpleBPlanar.uasset");
        let gp_asset = Texture2DAsset::read_from_files(&gp_tex_path).unwrap();
        assert_eq!(gp_asset.pixel_format, PixelFormat::Dxt5);
        let gp_decoded = decode_road_texture_rgba8(&gp_tex_path, PtxFormat::Bc3);
        assert!(
            gp_decoded.as_chunks::<4>().0.iter().all(|p| p[3] == 255),
            "GravelOrDirt RoadSimplePlanar must stay solid opaque alpha=255"
        );

        // Tarmac RoadSimplePlanar stays on DonorArchetype::Opaque (PF_DXT1 + M_Simple).
        let tarmac_planar = env.emit(
            "WrcgTarmacPlanar",
            RoadSurfaceClass::Tarmac,
            true,
            [100, 100, 100, 255],
            "DATA:/ROADS/RS_ASPHALT_01.PTX",
        );
        let tp_tex_path = env
            .tex_road
            .join("T_WrcgTarmacPlanarRoadSimpleBPlanar.uasset");
        let tp_asset = Texture2DAsset::read_from_files(&tp_tex_path).unwrap();
        assert_eq!(tp_asset.pixel_format, PixelFormat::Dxt1);

        if env.donors.has_masked_road() {
            let slot = gravel_planar.expect("masked gravel planar slot");
            let cloner = ue_asset::material::MaterialInstanceCloner::open_donor(
                &env.mat_road
                    .join(format!("{}.uasset", slot.material_ref.asset_name)),
            )
            .unwrap();
            assert_eq!(
                cloner.parent_material().map(|(_, p)| p).as_deref(),
                Some("M_MasterMaskedSurfaces")
            );
        }
        if env.donors.has_any() {
            let slot = tarmac_planar.expect("tarmac planar slot");
            let cloner = ue_asset::material::MaterialInstanceCloner::open_donor(
                &env.mat_road
                    .join(format!("{}.uasset", slot.material_ref.asset_name)),
            )
            .unwrap();
            assert_ne!(
                cloner.parent_material().map(|(_, p)| p).as_deref(),
                Some("M_MasterMaskedSurfaces")
            );
        }
    }

    #[test]
    fn non_med_gravel_pws_clearance_targets_low_shoulders_without_touching_banks_or_other_regions()
    {
        let field = RoadClearanceField {
            origin_m: [-4.0, -4.0],
            cell_m: 1.0,
            width: 8,
            height: 8,
            dist_m: vec![1.30; 64],
            curb_dist_m: Vec::new(),
            road_z_m: vec![10.0; 64],
            has_road: true,
        };
        let low_pos = [0.0, 0.0, 10.35];
        let bank_pos = [0.0, 0.0, 10.80];
        const { assert!(0.35 < crate::foliage_07::NON_MED_GRAVEL_SHOULDER_MAX_DZ_M) };
        const { assert!(0.80 >= crate::foliage_07::NON_MED_GRAVEL_SHOULDER_MAX_DZ_M) };

        let ce_low =
            gravel_pws_grass_road_clearance(FoliageRegion::CentralEurope, Some(&field), low_pos);
        assert_eq!(
            ce_low,
            Some((
                non_med_gravel_road_clear_m(FoliageRegion::CentralEurope),
                SPLAT_GRASS_NON_MED_GRAVEL_FOOTPRINT_SHARE
            ))
        );
        assert_eq!(
            gravel_pws_grass_road_clearance(FoliageRegion::CentralEurope, Some(&field), bank_pos),
            None
        );
        assert_eq!(
            gravel_pws_grass_road_clearance(FoliageRegion::Portugal, Some(&field), low_pos),
            None
        );
        assert_eq!(
            gravel_pws_grass_road_clearance(FoliageRegion::AridDesert, Some(&field), low_pos),
            None
        );
        assert_eq!(
            gravel_pws_grass_road_clearance(FoliageRegion::Mediterranean, Some(&field), low_pos),
            Some((GRAVEL_PWS_GRASS_ROAD_CLEAR_M, 0.0))
        );

        let def = crate::foliage_07::GroundcoverSpeciesDef {
            id: "test_weed",
            kind: crate::foliage_07::GroundcoverKind::Grass,
            mesh_package: "",
            mesh_object: "",
            override_materials: &[],
            scale: [1.0, 1.0],
            radius_m: 0.40,
            height_m: 0.30,
            max_slope_deg: 60.0,
            cull_start_cm: 0,
            cull_end_cm: 0,
            sink_cm: 0.0,
            weights: [1.0; 5],
            verge_weight: 0.0,
            verge_mix_weight: 0.0,
            variants: &[],
        };
        // At dist = 1.30 m, 1.05 + 0.75 * 0.40 = 1.35 m culls low-shoulder weeds while bank grass
        // and Portugal/AridDesert keep the non-override 0.10 + min(0.40, 0.35) = 0.45 m clearance.
        assert_eq!(
            resolve_pws_veg_scale_inner(&PwsVegScaleQuery {
                raw_scale: 1.0,
                pos_m: low_pos,
                species: "grass",
                mapped_def: Some(&def),
                road_clearance: Some(&field),
                gravel_tuft_clear: ce_low,
            }),
            None
        );
        assert!(
            resolve_pws_veg_scale_inner(&PwsVegScaleQuery {
                raw_scale: 1.0,
                pos_m: bank_pos,
                species: "grass",
                mapped_def: Some(&def),
                road_clearance: Some(&field),
                gravel_tuft_clear: gravel_pws_grass_road_clearance(
                    FoliageRegion::CentralEurope,
                    Some(&field),
                    bank_pos,
                ),
            })
            .is_some()
        );
    }

    fn mixed_tarmac_gravel_fixture() -> ([RoadSimpleCookedSlot; 2], [Section1RoadTri; 4]) {
        let mk_slot = |surface_class: RoadSurfaceClass, has_blend: bool| RoadSimpleCookedSlot {
            material_ref: StaticMeshMaterialRef {
                package_path: "/Game/Test/M".into(),
                asset_name: "M".into(),
                slot_name: "S".into(),
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
            v_scale: 1.0,
            diffuse_uri_key: String::new(),
            road_blend_layer: has_blend.then(TerrainPbrLayerSpec::default),
            surface_class,
        };
        let mk_tri = |pos: [[f32; 3]; 3], material_slot: u16| Section1RoadTri {
            pos,
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0; 2]; 3],
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot,
        };
        let slots = [
            mk_slot(RoadSurfaceClass::Tarmac, true),
            mk_slot(RoadSurfaceClass::GravelOrDirt, false),
        ];
        // Tarmac covers x in [1, 3] and [7, 9]; gravel overlaps x in [1, 6].
        let clipped_sec1 = [
            mk_tri([[1.0, 0.0, 10.0], [3.0, 0.0, 10.0], [2.0, 10.0, 10.0]], 0),
            mk_tri([[7.0, 0.0, 10.0], [9.0, 0.0, 10.0], [8.0, 10.0, 10.0]], 0),
            mk_tri([[1.0, 0.0, 10.0], [6.0, 0.0, 10.0], [6.0, 10.0, 10.0]], 1),
            mk_tri([[1.0, 0.0, 10.0], [6.0, 10.0, 10.0], [1.0, 10.0, 10.0]], 1),
        ];
        (slots, clipped_sec1)
    }

    #[test]
    fn mixed_tarmac_gravel_attenuates_road_blend_under_overlapping_gravel() {
        let tmp = std::env::temp_dir().join(format!(
            "acr_builder_pt05_mixed_road_blend_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp);
        let wrcg_fs = WrcgFs::new(tmp.clone(), tmp.clone());
        let donors = DonorClonerPool::open(Path::new(env!("CARGO_MANIFEST_DIR")));
        let terrain = ExtractedTerrain {
            splat_tiles: vec![test_uniform_splat_tile(128.0, [1u8, 2u8, 200u8])],
            ..empty_test_extracted_terrain("PT", Vec::new())
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let input = test_planar_road_cook_input(&pool, &wrcg_fs, &terrain, &tmp, &donors);
        let bp = road_blend_surface_params(RoadSurfaceClass::Tarmac);
        let mut spt = test_service_park_shared_assets(RoadSurfaceClass::Tarmac, Some(1));
        spt.valid_layer_ids.push(4);
        let tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            // v0 = (5, 5) under gravel only; v1 = (2, 5) tarmac+gravel overlap; v2 = (8, 5) tarmac only.
            positions_cm: vec![
                [500.0, -500.0, 1000.0],
                [200.0, -500.0, 1000.0],
                [800.0, -500.0, 1000.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            indices: Vec::new(),
        };
        let road_tris = vec![
            ([1.0, 0.0, 10.0], [9.0, 0.0, 10.0], [9.0, 10.0, 10.0]),
            ([1.0, 0.0, 10.0], [9.0, 10.0, 10.0], [1.0, 10.0, 10.0]),
        ];
        let (slots, clipped_sec1, curb_wall_grid, shoulder_tris) = mixed_tarmac_gravel_curb_setup();
        let eval = |sec1: &[Section1RoadTri],
                    sl: &[RoadSimpleCookedSlot],
                    wall_grid: Option<&WallCurbProximityGrid>| {
            compute_service_park_tile_vertex_colors(
                &ServiceParkTileBakeArgs {
                    tile: &tile,
                    tx_tok: "P8",
                    ty_tok: "P10",
                    bounds_m: [0.0, 0.0, 128.0],
                    touches_road: true,
                    shoulder_tris: &shoulder_tris,
                    padded_shoulder_tris: &[],
                    clipped_sec1: sec1,
                    road_simple_slots: sl,
                    road_simple_slot_lumas: &[43.0, 120.0],
                    road_tris: &road_tris,
                    wall_curb_grid: wall_grid,
                    road_blend_slot: Some(TileRoadBlendChoice {
                        slot_idx: 0,
                        layer: TerrainPbrLayerSpec::default(),
                        params: bp,
                        mean_srgb_luma: 43.0,
                    }),
                    is_snow: false,
                    spt: &spt,
                },
                &input,
                [1, 2, 3, 4],
            )
        };
        // Compare with the same curb wall grid so v0 starts at A=255 (not 0 from negative verge
        // noise at outer_road_w=0.06, amp=0.22) and v1 stays at its open-verge non-zero weight.
        let pure = eval(&[], &[], Some(&curb_wall_grid));
        assert!(pure.sec0_vc[0][3] > 0 && pure.sec0_vc[1][3] > 0 && pure.sec0_vc[2][3] > 0);
        let mixed = eval(&clipped_sec1, &slots, Some(&curb_wall_grid));
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        assert_eq!(mixed.sec0_vc[0][3], 0);
        assert!(!mixed.sec0_wall_apron[0]);
        assert_eq!(mixed.shoulder_vc[0][0][3], 0);
        assert_eq!(mixed.shoulder_vc[0][2][3], 255);
        assert_eq!(mixed.sec0_vc[1][3], pure.sec0_vc[1][3]);
        assert_eq!(mixed.sec0_vc[2][3], 255);
    }

    fn panzer_mismatched_blend_fixture() -> (
        [RoadSimpleCookedSlot; 3],
        [f32; 3],
        [Section1RoadTri; 6],
        Vec<WorldTri>,
        WallCurbProximityGrid,
    ) {
        let mk_tri = |pos: [[f32; 3]; 3], material_slot: u16| Section1RoadTri {
            pos,
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0; 2]; 3],
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot,
        };
        // Slot 0 = dark tarmac (L=43), Slot 1 = skipped bright concrete (L=98),
        // Slot 2 = brighter tarmac _05 (L=75, |75 - 43| = 32 > 15).
        let slots = [
            mk_test_road_slot(RoadSurfaceClass::Tarmac, true),
            mk_test_road_slot(RoadSurfaceClass::Tarmac, false),
            mk_test_road_slot(RoadSurfaceClass::Tarmac, true),
        ];
        let clipped_sec1 = [
            mk_tri([[0.0, 0.0, 10.0], [6.0, 0.0, 10.0], [6.0, 10.0, 10.0]], 0),
            mk_tri([[0.0, 0.0, 10.0], [6.0, 10.0, 10.0], [0.0, 10.0, 10.0]], 0),
            mk_tri(
                [[20.0, 0.0, 10.0], [26.0, 0.0, 10.0], [26.0, 10.0, 10.0]],
                1,
            ),
            mk_tri(
                [[20.0, 0.0, 10.0], [26.0, 10.0, 10.0], [20.0, 10.0, 10.0]],
                1,
            ),
            mk_tri(
                [[40.0, 0.0, 10.0], [46.0, 0.0, 10.0], [46.0, 10.0, 10.0]],
                2,
            ),
            mk_tri(
                [[40.0, 0.0, 10.0], [46.0, 10.0, 10.0], [40.0, 10.0, 10.0]],
                2,
            ),
        ];
        let road_tris = vec![
            ([0.0, 0.0, 10.0], [6.0, 0.0, 10.0], [6.0, 10.0, 10.0]),
            ([20.0, 0.0, 10.0], [26.0, 0.0, 10.0], [26.0, 10.0, 10.0]),
            ([40.0, 0.0, 10.0], [46.0, 0.0, 10.0], [46.0, 10.0, 10.0]),
        ];
        // Curb walls sit within 2.40 m of BOTH dark tarmac v0 and concrete v1.
        let curb_wall_tris = [
            ([2.0, 4.0, 10.0], [5.0, 4.0, 10.0], [5.0, 4.5, 10.5]),
            ([22.0, 4.0, 10.0], [27.5, 4.0, 10.0], [27.5, 4.5, 10.5]),
        ];
        (
            slots,
            [43.0, 98.0, 75.0],
            clipped_sec1,
            road_tris,
            WallCurbProximityGrid::build(&curb_wall_tris),
        )
    }

    #[test]
    fn mismatched_bright_concrete_slab_zeros_dark_road_blend_on_shoulder_and_sec0() {
        let tmp = std::env::temp_dir().join(format!(
            "acr_builder_panzer_mismatched_blend_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp);
        let wrcg_fs = WrcgFs::new(tmp.clone(), tmp.clone());
        let donors = DonorClonerPool::open(Path::new(env!("CARGO_MANIFEST_DIR")));
        let terrain = ExtractedTerrain {
            splat_tiles: vec![test_uniform_splat_tile(128.0, [1u8, 2u8, 200u8])],
            ..empty_test_extracted_terrain("DE", Vec::new())
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let input = test_planar_road_cook_input(&pool, &wrcg_fs, &terrain, &tmp, &donors);
        let bp = road_blend_surface_params(RoadSurfaceClass::Tarmac);
        let mut spt = test_service_park_shared_assets(RoadSurfaceClass::Tarmac, Some(1));
        spt.valid_layer_ids.push(4);
        let (slots, slot_lumas, clipped_sec1, road_tris, curb_wall_grid) =
            panzer_mismatched_blend_fixture();
        // v0 = dark tarmac (3, 5), v1 = concrete s0 verge (27.35, 5), v2 = _05 s0 verge (47.35, 5)
        let tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![
                [300.0, -500.0, 1000.0],
                [2735.0, -500.0, 1000.0],
                [4735.0, -500.0, 1000.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            indices: Vec::new(),
        };
        let shoulder_tris = [Section1RoadTri {
            pos: [[3.0, 5.0, 10.0], [27.35, 5.0, 10.0], [47.35, 5.0, 10.0]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0; 2]; 3],
            outer_weight: [0.0, 1.0, 1.0],
            edge_u: [0.0; 3],
            material_slot: 0,
        }];
        let out = compute_service_park_tile_vertex_colors(
            &ServiceParkTileBakeArgs {
                tile: &tile,
                tx_tok: "P0",
                ty_tok: "P0",
                bounds_m: [0.0, 0.0, 128.0],
                touches_road: true,
                shoulder_tris: &shoulder_tris,
                padded_shoulder_tris: &[],
                clipped_sec1: &clipped_sec1,
                road_simple_slots: &slots,
                road_simple_slot_lumas: &slot_lumas,
                road_tris: &road_tris,
                wall_curb_grid: Some(&curb_wall_grid),
                road_blend_slot: Some(TileRoadBlendChoice {
                    slot_idx: 0,
                    layer: TerrainPbrLayerSpec::default(),
                    params: bp,
                    mean_srgb_luma: 43.0,
                }),
                is_snow: false,
                spt: &spt,
            },
            &input,
            [1, 2, 3, 4],
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        assert!(out.sec0_vc[0][3] > 0 && out.sec0_wall_apron[0]);
        assert!(out.shoulder_vc[0][0][3] > 0);
        // Full 1.35 m s1 shoulder and s0 beside bright concrete _01 and _05 must be strictly 0.
        assert_eq!(out.sec0_vc[1][3], 0);
        assert!(!out.sec0_wall_apron[1]);
        assert_eq!(out.shoulder_vc[0][1][3], 0);
        assert_eq!(out.sec0_vc[2][3], 0);
        assert_eq!(out.shoulder_vc[0][2][3], 0);
    }

    fn mixed_tarmac_gravel_curb_setup() -> (
        [RoadSimpleCookedSlot; 2],
        [Section1RoadTri; 4],
        WallCurbProximityGrid,
        [Section1RoadTri; 1],
    ) {
        let (slots, clipped_sec1) = mixed_tarmac_gravel_fixture();
        // Curb wall sits within 2.40 m of BOTH gravel-only v0 (5, 5) and tarmac-only v2 (8, 5).
        let curb_wall_tris = [
            ([4.8, 4.0, 10.0], [8.2, 4.0, 10.0], [8.2, 4.5, 10.5]),
            ([4.8, 4.0, 10.0], [8.2, 4.5, 10.5], [4.8, 4.5, 10.5]),
        ];
        let curb_wall_grid = WallCurbProximityGrid::build(&curb_wall_tris);
        let shoulder_tris = [Section1RoadTri {
            pos: [[5.0, 5.0, 10.0], [2.0, 5.0, 10.0], [8.0, 5.0, 10.0]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0; 2]; 3],
            outer_weight: [1.0, 0.0, 0.0],
            edge_u: [0.0; 3],
            material_slot: 0,
        }];
        (slots, clipped_sec1, curb_wall_grid, shoulder_tris)
    }

    #[test]
    fn spline_curb_ribbon_clips_tris_intersecting_gravel_section1() {
        let mk_curb = |positions: Vec<[f32; 3]>, indices: Vec<u32>| ExtractedPrmAsset {
            virtual_path: "DATA:/ROADS/PT2_SS4_ROAD21_KERB_3899918303.PRM".into(),
            kind: PrmSourceKind::SplineSkinned,
            node_id: None,
            prm: PrmFile {
                materials: Vec::new(),
                phys_meshes: Vec::new(),
                sections: vec![wrcg_formats::prm::PrmSection {
                    transform: Mat4::IDENTITY,
                    lods: vec![wrcg_formats::prm::PrmLod {
                        lod_index: 0,
                        submeshes: vec![PrmSubmesh {
                            geom_index: 0,
                            material_index: 0,
                            positions,
                            normals: Vec::new(),
                            uv_raw: Vec::new(),
                            tangents_raw: Vec::new(),
                            colors_raw: Vec::new(),
                            wet_raw: Vec::new(),
                            indices,
                        }],
                    }],
                }],
            },
            materials: Vec::new(),
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
        };
        let gravel_tris = [([0.0, -1.0, 10.0], [2.0, -1.0, 10.0], [1.0, 2.0, 10.0])];
        let curb = mk_curb(
            vec![
                // Tri A (0..3): crosses gravel at dz = +0.08 m -> drop.
                [0.0, 0.0, 10.08],
                [2.0, 0.0, 10.08],
                [0.0, 1.0, 10.08],
                // Tri B (3..6): far from gravel in XY -> keep with zero taper drop.
                [10.0, 0.0, 10.08],
                [12.0, 0.0, 10.08],
                [10.0, 1.0, 10.08],
                // Tri C (6..9): directly above gravel at +1.20 m -> keep with zero taper drop.
                [0.0, 0.0, 11.20],
                [2.0, 0.0, 11.20],
                [0.0, 1.0, 11.20],
                // Tri D (9..12): 2.00 m from gravel (inside 2.20 m clip radius) -> drop.
                [4.0, -1.0, 10.08],
                [4.8, -1.0, 10.08],
                [4.4, -2.0, 10.08],
                // Tri E (12..15): midpoint vertex at d = 2.90 m (taper -0.08 m), outer at d = 4.00 m.
                [4.9, -1.0, 10.08],
                [6.0, -1.0, 10.08],
                [5.5, -2.0, 10.08],
            ],
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
        );
        assert!(is_spline_curb_ribbon(&curb));
        let grid = GravelSec1ClipGrid::build(&gravel_tris).expect("non-empty gravel grid");
        assert!((grid.curb_vertex_taper_drop_m([4.20, -1.0, 10.08]) - 0.16).abs() < 1e-5);
        assert!((grid.curb_vertex_taper_drop_m([4.90, -1.0, 10.08]) - 0.08).abs() < 1e-5);
        assert_eq!(grid.curb_vertex_taper_drop_m([5.60, -1.0, 10.08]), 0.0);
        assert_eq!(grid.curb_vertex_taper_drop_m([10.0, 0.0, 10.08]), 0.0);
        assert_eq!(grid.curb_vertex_taper_drop_m([4.90, -1.0, 11.20]), 0.0);

        let clipped_plans = compute_elevated_submesh_plans(&curb, None, None, Some(&grid));
        assert_eq!(clipped_plans.len(), 1);
        assert_eq!(clipped_plans[0].indices, vec![3, 4, 5, 6, 7, 8, 12, 13, 14]);
        let tapered = clipped_plans[0]
            .positions_override
            .as_ref()
            .expect("surviving curb vertex in 2.20..3.60 m band must taper underground");
        assert!((tapered[12][2] - 10.00).abs() < 1e-5);
        assert!((tapered[13][2] - 10.08).abs() < 1e-5);
        assert!((tapered[3][2] - 10.08).abs() < 1e-5);

        // Empty gravel list keeps all curb triangles untouched (pure tarmac stages).
        let unclipped_plans = compute_elevated_submesh_plans(&curb, None, None, None);
        assert_eq!(
            unclipped_plans[0].indices,
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        );
        assert!(unclipped_plans[0].positions_override.is_none());

        // All-clipped curb ribbon produces zero submesh plans so no empty actor is emitted.
        let fully_covered = mk_curb(
            vec![[0.0, 0.0, 10.08], [2.0, 0.0, 10.08], [0.0, 1.0, 10.08]],
            vec![0, 1, 2],
        );
        assert!(compute_elevated_submesh_plans(&fully_covered, None, None, Some(&grid)).is_empty());
    }

    fn assert_mixed_shoulder_mesh_layout(
        road_slots: &[RoadSimpleCookedSlot],
        part: &PartitionedSection0Shoulders,
        sec1_tri: Section1RoadTri,
    ) {
        let tile = TerrainTile {
            tile_x: 0,
            tile_y: 0,
            positions_cm: vec![[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, -100.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            indices: vec![0, 1, 2],
        };
        let mut sec_mat = road_slots[0].material_ref.clone();
        sec_mat.asset_name = "MI_Terrain_0_0_S05".to_string();
        let (sec_vc, prim_vc, base_vc) = (
            [[[0u8, 0, 0, 255]; 3]],
            vec![[[0u8, 0, 0, 255]; 3]; 3],
            vec![[0u8, 0, 255, 0]; 3],
        );
        let sm = build_two_section_terrain_tile_static_mesh(&TwoSectionTerrainMeshInput {
            tile: &tile,
            origin_cm: [0.0; 3],
            package_path: "/Game/Test/SM_MixedShoulder",
            object_name: "SM_MixedShoulder",
            terrain_mat_ref: &sec_mat,
            road_slots,
            tile_uv_bounds: ([0.0, 0.0, 20.0], [0.0; 3]),
            section0_shoulder_tris: &part.primary,
            section1_tris: &[sec1_tri],
            section0_vertex_colors: Some(&base_vc),
            section0_shoulder_vertex_colors: Some(&prim_vc),
            extra_section0_shoulders: &[ExtraSection0Shoulder {
                material_ref: &sec_mat,
                tris: &part.secondary[0].1,
                vertex_colors: &sec_vc,
            }],
        });
        let lod = &sm.lods[0];
        assert_eq!(lod.sections.len(), 4);
        assert_eq!(
            lod.sections
                .iter()
                .map(|s| (s.material_index, s.flags.cast_shadow()))
                .collect::<Vec<_>>(),
            vec![(0, true), (0, false), (1, false), (2, false)]
        );
        assert_eq!(sm.material_imports.len(), 3);
        assert_eq!(sm.material_imports[1].asset_name, "MI_Terrain_0_0_S05");
    }

    #[test]
    fn mixed_luma_tarmac_tile_partitions_secondary_shoulder_and_keeps_concrete_in_primary() {
        let mk_tri = |slot: u16, x: f32, y: f32| Section1RoadTri {
            pos: [[x, y, 0.0], [x + 1.0, y, 0.0], [x, y + 1.0, 0.0]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            outer_weight: [0.0, 0.0, 1.0],
            edge_u: [0.5; 3],
            material_slot: slot,
        };
        let slot_with_blend = |name: &str| {
            let mut s = mk_test_road_slot(RoadSurfaceClass::Tarmac, true);
            s.material_ref.asset_name = name.to_string();
            s
        };
        let road_slots = vec![
            slot_with_blend("MI_RoadSimple"),
            mk_test_road_slot(RoadSurfaceClass::Tarmac, false),
            slot_with_blend("MI_RoadSimple_02"),
            mk_test_road_slot(RoadSurfaceClass::Tarmac, false),
            mk_test_road_slot(RoadSurfaceClass::Tarmac, false),
            slot_with_blend("MI_RoadSimple_05"),
        ];
        let lumas = [43.7_f32, 95.0, 49.0, 92.0, 90.0, 74.4];
        let clipped_sec1 = vec![
            mk_tri(0, 0.0, 0.0),
            mk_tri(0, 1.0, 0.0),
            mk_tri(1, 3.0, 0.0),
            mk_tri(5, 10.0, 0.0),
        ];
        let primary_choice = select_tile_road_blend_slot(&clipped_sec1, &road_slots, &lumas, false)
            .expect("dark slot 0 must win primary road blend");
        assert_eq!(primary_choice.slot_idx, 0);

        let shoulders = vec![
            mk_tri(0, 0.0, 1.0),
            mk_tri(1, 3.0, 1.0), // skipped bright concrete -> stays in primary (`A = 0`)
            mk_tri(2, 5.0, 1.0), // compatible luma (|49.0 - 43.7| <= 15) -> stays in primary
            mk_tri(5, 10.0, 1.0), // light asphalt with own RoadBlend_05 -> secondary bucket 5
        ];
        let part =
            partition_section0_shoulders(&shoulders, Some(&primary_choice), &road_slots, &lumas);
        assert_eq!(
            part.primary
                .iter()
                .map(|t| t.material_slot)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(part.secondary.len(), 1);
        assert_eq!(part.secondary[0].0, 5);
        assert_eq!(part.secondary[0].1.len(), 1);

        let sec_choice = build_tile_road_blend_choice(5, &road_slots, &lumas)
            .expect("slot 5 must build secondary RoadBlend choice");
        let sec_mismatch = build_mismatched_road_blend_sec1_fields_for_choice(
            &clipped_sec1,
            &road_slots,
            &lumas,
            [0.0, 0.0, 20.0],
            Some(&sec_choice),
        );
        assert!(
            attenuate_mismatched_road_blend(1.0, 10.2, 1.2, sec_mismatch.as_ref()) > 0.99,
            "slot 5 shoulder far from dark slot 0 must preserve full RoadBlendB_05 alpha"
        );
        let prim_mismatch = build_mismatched_road_blend_sec1_fields_for_choice(
            &clipped_sec1,
            &road_slots,
            &lumas,
            [0.0, 0.0, 20.0],
            Some(&primary_choice),
        );
        assert_eq!(
            attenuate_mismatched_road_blend(1.0, 3.2, 1.2, prim_mismatch.as_ref()),
            0.0,
            "skipped bright concrete slot 1 must remain A=0 in primary s1"
        );
        assert_mixed_shoulder_mesh_layout(&road_slots, &part, mk_tri(0, 0.0, 0.0));
    }
}
