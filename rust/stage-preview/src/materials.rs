//! UE 5.6 `MaterialInstanceConstant` -> diffuse & normal `Texture2DAsset` resolution,
//! BCn/BGRA8 decoding (with automatic BC5 UNORM vs SNORM detection), alpha-masked / two-sided
//! surface classification, and stylized procedural fallbacks.

use crate::supernova::{
    DECAL_ACTOR_KEY_PREFIX, LayeredMaterialData, LayeredSpec, ResolvedMicChain,
    build_deferred_decal_error_rgba, build_layered_spec, classify_chain_profile, collect_mic_chain,
    finalize_layered_data,
};
use anyhow::Result;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use ue_asset::package::UAssetHeader;
use ue_asset::texture2d::{PixelFormat, Texture2DAsset, Texture2DMip};
use wrcg_formats::ptx::{PtxFormat, decode_surface_rgba8};

/// Rasterizer culling & alpha-test behavior for a resolved material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurfaceBlend {
    #[default]
    OpaqueSingleSided,
    OpaqueTwoSided,
    MaskedTwoSided,
}

impl SurfaceBlend {
    pub const fn is_masked(self) -> bool {
        matches!(self, Self::MaskedTwoSided)
    }

    pub const fn is_two_sided(self) -> bool {
        matches!(self, Self::OpaqueTwoSided | Self::MaskedTwoSided)
    }
}

/// Specialized preview shading profile inferred from the ACR 0.7 master material chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurfaceProfile {
    #[default]
    StandardPbr,
    /// `Water_Material` / `Water_FarMesh` — Fresnel sky-reflective water shader.
    Water,
    /// `M_AsphaltMaster_Adv` / `M_RoadSurface_Layered` — exact roughness remap + `Base_Tint`.
    RoadBaseAsphalt,
    /// `MI_MunsterAsphalt1Side_ServicePark` / `RoadSide` — `UV0.U ∈ [0.18..1.00]` asphalt -> gravel -> `Material1`.
    RoadSideTrim,
    /// `M_ServiceParkTerrain` (`MI_WalesTerrainServicePark` / `MI_AlsaceServiceParkTerrain`) —
    /// 4-layer world-space XY tiling + `MF_Terrain4MatBlendVC` BGRA sequential lerp + `DetailColorMap`.
    ServiceParkTerrain,
    /// `M_MasterDecals` (`MD_DeferredDecal`) illegally bound on a `StaticMeshComponent` —
    /// rendered as UE 5.6 `WorldGridMaterial`-inspired magenta/gray checkerboard warning.
    DeferredDecalError,
    /// Legitimate `DecalActor` (`NewDecalComponent`) alpha-blended surface projection.
    ProjectedDecal,
}

impl SurfaceProfile {
    pub const fn shader_code(self) -> u32 {
        match self {
            Self::StandardPbr => 0,
            Self::Water => 1,
            Self::RoadBaseAsphalt => 2,
            Self::RoadSideTrim => 3,
            Self::ServiceParkTerrain => 4,
            Self::DeferredDecalError => 5,
            Self::ProjectedDecal => 6,
        }
    }

    pub const fn is_layered(self) -> bool {
        matches!(
            self,
            Self::RoadBaseAsphalt | Self::RoadSideTrim | Self::ServiceParkTerrain
        )
    }
}

/// Decoded RGBA8 image produced from a cooked UE 5.6 `Texture2DAsset`.
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub is_srgb: bool,
}

/// Decoded material ready for GPU upload.
#[derive(Debug, Clone)]
pub struct MaterialData {
    pub key: String,
    pub diffuse_rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub normal_rgba: Option<Vec<u8>>,
    pub normal_width: u32,
    pub normal_height: u32,
    pub normal_strength: f32,
    pub emissive_rgba: Option<Vec<u8>>,
    pub emissive_width: u32,
    pub emissive_height: u32,
    pub emissive_color: [f32; 3],
    pub is_srgb: bool,
    pub base_color_tint: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub blend: SurfaceBlend,
    pub surface_profile: SurfaceProfile,
    pub layered: Option<Box<LayeredMaterialData>>,
    pub is_fallback: bool,
}

impl MaterialData {
    pub fn has_normal_map(&self) -> bool {
        self.normal_rgba.is_some()
            || self.layered.as_ref().is_some_and(|l| {
                l.layers.iter().any(|layer| layer.normal.is_some()) || l.macro_normal.is_some()
            })
    }
}

/// Format a UE 5.6 `FName(index, number)` tuple into its full string (`"{base}_{num-1}"` when `num > 0`).
pub fn format_fname(header: &UAssetHeader, fname: (i32, i32)) -> Option<String> {
    let base = header.name_at(fname.0)?;
    if fname.1 > 0 {
        Some(format!("{base}_{}", fname.1 - 1))
    } else {
        Some(base.to_string())
    }
}

/// Resolve a negative `FPackageIndex` import into `(package_path, object_name)` with full `FName` numbering.
pub fn resolve_import_asset_path(
    header: &UAssetHeader,
    import_index: i32,
) -> Option<(String, String)> {
    if import_index >= 0 {
        return None;
    }
    let imp = header.imports.get((-import_index - 1) as usize)?;
    let obj = format_fname(header, imp.object_name)?;
    let pkg = if imp.outer_index < 0 {
        header
            .imports
            .get((-imp.outer_index - 1) as usize)
            .and_then(|o| format_fname(header, o.object_name))
            .unwrap_or_default()
    } else {
        String::new()
    };
    if pkg.is_empty() {
        return None;
    }
    Some((pkg, obj))
}

/// Convert a UE `/Game/...` package path into a local `<content_root>/....uasset` path.
pub fn ue_package_to_uasset_path(content_root: &Path, ue_package_path: &str) -> Option<PathBuf> {
    let trimmed = ue_package_path.trim();
    let rel = trimmed
        .strip_prefix("/Game/")
        .or_else(|| trimmed.strip_prefix("/game/"))?;
    if rel.is_empty() {
        return None;
    }
    let mut path = content_root.to_path_buf();
    for seg in rel.split('/').filter(|s| !s.is_empty()) {
        path.push(seg);
    }
    Some(path.with_extension("uasset"))
}

/// Resolve a set of unique UE material keys (package paths, `decal_actor:` keys, or proxy hints)
/// into GPU-ready [`MaterialData`] entries in parallel, decoding every unique `Texture2DAsset` once.
pub fn resolve_materials_parallel(
    content_root: &Path,
    material_keys: &[String],
    max_tex_dim: u32,
) -> Vec<MaterialData> {
    let specs: Vec<ParsedMaterialSpec> = material_keys
        .par_iter()
        .map(|key| inspect_material_key(content_root, key))
        .collect();

    // Deduplicate all referenced local Texture2D paths (including all 4 terrain/road layers).
    let unique_tex_jobs: Vec<(PathBuf, bool)> = {
        let mut seen = HashSet::new();
        let mut list = Vec::new();
        for spec in &specs {
            for (path_opt, is_normal) in [
                (&spec.diffuse_tex_path, false),
                (&spec.normal_tex_path, true),
                (&spec.emissive_tex_path, false),
            ] {
                if let Some(p) = path_opt
                    && seen.insert((p.clone(), is_normal))
                {
                    list.push((p.clone(), is_normal));
                }
            }
            if let Some(ref layered) = spec.layered_spec {
                layered.collect_decode_jobs(&mut seen, &mut list);
            }
        }
        list
    };

    let decoded_textures: HashMap<(PathBuf, bool), Arc<DecodedImage>> = unique_tex_jobs
        .par_iter()
        .filter_map(|(path, is_normal)| {
            decode_ue_texture2d(path, max_tex_dim, *is_normal)
                .ok()
                .map(|img| ((path.clone(), *is_normal), Arc::new(img)))
        })
        .collect();

    let mut warned_layers = HashSet::new();
    specs
        .into_iter()
        .map(|spec| build_material_data(spec, &decoded_textures, &mut warned_layers))
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParentBlendHint {
    Unknown,
    ExplicitOpaque,
    OpaqueTwoSided,
    MaskedTwoSided,
}

struct ParsedMaterialSpec {
    key: String,
    diffuse_tex_path: Option<PathBuf>,
    normal_tex_path: Option<PathBuf>,
    emissive_tex_path: Option<PathBuf>,
    base_color_tint: [f32; 4],
    emissive_color: [f32; 3],
    roughness: f32,
    metallic: f32,
    normal_strength: f32,
    name_blend: SurfaceBlend,
    parent_blend: ParentBlendHint,
    surface_profile: SurfaceProfile,
    has_primary_tint: bool,
    layered_spec: Option<LayeredSpec>,
}

fn inspect_material_key(content_root: &Path, key: &str) -> ParsedMaterialSpec {
    let (is_decal_actor, ue_pkg) = match key.strip_prefix(DECAL_ACTOR_KEY_PREFIX) {
        Some(stripped) => (true, stripped),
        None => (false, key),
    };

    let mut spec = ParsedMaterialSpec {
        key: key.to_string(),
        diffuse_tex_path: None,
        normal_tex_path: None,
        emissive_tex_path: None,
        base_color_tint: [1.0, 1.0, 1.0, 1.0],
        emissive_color: [0.0, 0.0, 0.0],
        roughness: 0.78,
        metallic: 0.0,
        normal_strength: 1.0,
        name_blend: if is_decal_actor {
            SurfaceBlend::OpaqueTwoSided
        } else {
            classify_blend_from_name(ue_pkg)
        },
        parent_blend: ParentBlendHint::Unknown,
        surface_profile: if is_decal_actor {
            SurfaceProfile::ProjectedDecal
        } else if is_water_material_name(ue_pkg) {
            SurfaceProfile::Water
        } else {
            SurfaceProfile::StandardPbr
        },
        has_primary_tint: false,
        layered_spec: None,
    };

    let Some(chain) = collect_mic_chain(content_root, ue_pkg) else {
        return spec;
    };

    let (parent_blend, chain_profile) = classify_chain_profile(ue_pkg, is_decal_actor, &chain);
    spec.parent_blend = parent_blend;
    if chain_profile != SurfaceProfile::StandardPbr {
        spec.surface_profile = chain_profile;
    }

    apply_merged_chain_params(&chain, &mut spec);
    spec.layered_spec = build_layered_spec(spec.surface_profile, &chain);
    spec
}

fn apply_merged_chain_params(chain: &ResolvedMicChain, spec: &mut ParsedMaterialSpec) {
    let mut best_diffuse: Option<(u8, PathBuf)> = None;
    let mut best_normal: Option<(u8, PathBuf)> = None;
    let mut best_emissive: Option<(u8, PathBuf)> = None;

    for (name, (path_opt, obj)) in &chain.textures {
        let Some(path) = path_opt.as_ref() else {
            continue;
        };
        update_best_tex(
            &mut best_diffuse,
            score_diffuse_texture_candidate(name, obj),
            path,
        );
        update_best_tex(
            &mut best_normal,
            score_normal_texture_candidate(name, obj),
            path,
        );
        update_best_tex(
            &mut best_emissive,
            score_emissive_texture_candidate(name, obj),
            path,
        );
    }

    for (name, val) in &chain.vectors {
        apply_vector_param(name, *val, spec);
    }
    for (name, val) in &chain.scalars {
        apply_scalar_param(name, *val, spec);
    }

    if best_diffuse.is_none() {
        for (path, obj) in &chain.fallback_imports {
            update_best_tex(
                &mut best_diffuse,
                score_diffuse_texture_candidate("", obj),
                path,
            );
        }
    }
    if best_normal.is_none() {
        for (path, obj) in &chain.fallback_imports {
            update_best_tex(
                &mut best_normal,
                score_normal_texture_candidate("", obj),
                path,
            );
        }
    }

    spec.diffuse_tex_path = best_diffuse.map(|(_, p)| p);
    spec.normal_tex_path = best_normal.map(|(_, p)| p);
    spec.emissive_tex_path = best_emissive.map(|(_, p)| p);
}

fn update_best_tex(slot: &mut Option<(u8, PathBuf)>, rank: Option<u8>, path: &Path) {
    if let Some(r) = rank
        && slot.as_ref().is_none_or(|(best_r, _)| r > *best_r)
    {
        *slot = Some((r, path.to_path_buf()));
    }
}

fn apply_vector_param(name: &str, value: [f32; 4], spec: &mut ParsedMaterialSpec) {
    if !value[0].is_finite() || !value[1].is_finite() || !value[2].is_finite() {
        return;
    }
    let low = name.to_ascii_lowercase();
    if low.contains("emissive") {
        let max_c = value[0].max(value[1]).max(value[2]);
        if max_c > 0.01 {
            spec.emissive_color = [
                value[0].clamp(0.0, 6.0),
                value[1].clamp(0.0, 6.0),
                value[2].clamp(0.0, 6.0),
            ];
        }
        return;
    }
    let is_primary = low == "simple_basecolortintmultiply"
        || low == "base_tint"
        || low == "basecolormultiply"
        || low == "diffusecolor"
        || low == "layer1color";
    let is_secondary = low == "base_tint_exterior"
        || low == "color"
        || low == "tint"
        || low == "basecolor"
        || low == "base_color";
    if is_primary || is_secondary {
        if spec.has_primary_tint && !is_primary {
            return;
        }
        let rgb_sum = value[0] + value[1] + value[2];
        if rgb_sum > 0.01 {
            spec.base_color_tint = [
                value[0].clamp(0.0, 4.0),
                value[1].clamp(0.0, 4.0),
                value[2].clamp(0.0, 4.0),
                1.0,
            ];
            if is_primary {
                spec.has_primary_tint = true;
            }
        }
    }
}

fn apply_scalar_param(name: &str, value: f32, spec: &mut ParsedMaterialSpec) {
    if !value.is_finite() {
        return;
    }
    let low = name.to_ascii_lowercase();
    if low == "roughness" || low.ends_with("roughness") {
        spec.roughness = value.clamp(0.08, 0.98);
    } else if low == "metallic" || low.ends_with("metallic") {
        spec.metallic = value.clamp(0.0, 1.0);
    } else if low == "normalstrength" || low == "normal_strength" {
        spec.normal_strength = value.clamp(0.0, 2.5);
    }
}

/// Detect whether a material package/object name refers to a water surface (`Water_FarMesh`,
/// `Water_Material`, `M_Water`), excluding non-water props like troughs or wheel-splash particles.
pub(crate) fn is_water_material_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    if low.contains("watertrough")
        || low.contains("watersplash")
        || low.contains("waterdrop")
        || low.contains("watersmoke")
        || low.contains("watertank")
    {
        return false;
    }
    low.contains("water_farmesh")
        || low.contains("water_material")
        || low.contains("watermaterial")
        || low.contains("/m_water")
        || low.ends_with("m_water")
        || low.contains("mi_water")
        || low.contains("_water_surface")
}

fn classify_blend_from_name(name: &str) -> SurfaceBlend {
    let low = name.to_ascii_lowercase();
    if low.starts_with("proxy:") {
        return if low == "proxy:grass_blade" {
            SurfaceBlend::OpaqueTwoSided
        } else {
            SurfaceBlend::OpaqueSingleSided
        };
    }
    if low.contains("masked")
        || low.contains("decal")
        || low.contains("alpha")
        || low.contains("cutout")
        || low.contains("smallfences")
        || low.contains("chainlink")
        || low.contains("squaresnet")
        || low.contains("fence")
        || low.contains("_net")
        || low.contains("leaf")
        || low.contains("leaves")
        || low.contains("foliage")
        || low.contains("grate")
    {
        return SurfaceBlend::MaskedTwoSided;
    }
    if low.contains("twosided")
        || low.contains("two_sided")
        || low.contains("flag")
        || low.contains("banner")
        || low.contains("cloth")
        || low.contains("tape")
        || low.contains("tent")
    {
        return SurfaceBlend::OpaqueTwoSided;
    }
    SurfaceBlend::OpaqueSingleSided
}

const fn upgrade_blend(a: SurfaceBlend, b: SurfaceBlend) -> SurfaceBlend {
    match (a, b) {
        (SurfaceBlend::MaskedTwoSided, _) | (_, SurfaceBlend::MaskedTwoSided) => {
            SurfaceBlend::MaskedTwoSided
        }
        (SurfaceBlend::OpaqueTwoSided, _) | (_, SurfaceBlend::OpaqueTwoSided) => {
            SurfaceBlend::OpaqueTwoSided
        }
        (SurfaceBlend::OpaqueSingleSided, SurfaceBlend::OpaqueSingleSided) => {
            SurfaceBlend::OpaqueSingleSided
        }
    }
}

/// Score how likely a `(param_name, tex_object_name)` pair represents a diffuse/albedo texture.
/// Supports official ACR 0.7 `M_Simple` (`Simple_BaseColor_Texture`), `M_MasterMaskedSurfaces`
/// (`Texture Color/Opacity`), `M_MasterDecals` (`ColorOpacity`), `M_AsphaltMaster_Adv`
/// (`Base_TexColor`), `M_RoadSurface_Layered` (`Layer1_BaseColor`), and `M_Terrain` (`Color`).
pub(crate) fn score_diffuse_texture_candidate(param_name: &str, obj_name: &str) -> Option<u8> {
    let p = param_name.to_ascii_lowercase();
    let o = obj_name.to_ascii_lowercase();

    let is_non_diffuse = p.contains("normal")
        || p.contains("nrm")
        || p.contains("rough")
        || p.contains("occl")
        || p.contains("orm")
        || p.contains("packed")
        || p.contains("metal")
        || p.contains("ao/")
        || p.contains("mask")
        || p.contains("splat")
        || p.contains("height")
        || p.contains("detail")
        || p.contains("emissive")
        || o.ends_with("_n")
        || o.ends_with("_nrm")
        || o.ends_with("_normal")
        || o.ends_with("_l")
        || o.ends_with("_orm")
        || o.ends_with("_packed")
        || o.ends_with("_ior")
        || o.ends_with("_ior_l")
        || o.ends_with("_emi")
        || o.ends_with("_emissive")
        || o.ends_with("_mask")
        || o.contains("normal")
        || o.contains("detailn")
        || o.contains("terrainn")
        || o.ends_with("terrainl")
        || o.ends_with("roadsimplen")
        || o.ends_with("roadsimplel");
    if is_non_diffuse {
        return None;
    }

    if p == "layer1_basecolor"
        || p.contains("basecolor")
        || p.contains("base_texcolor")
        || p.contains("color/opacity")
        || p == "coloropacity"
        || p.contains("albedo")
        || p.contains("diffuse")
    {
        return Some(100);
    }
    if p == "color" || p.contains("colormap") || p.contains("colortexture") {
        return Some(92);
    }
    if o.ends_with("_b")
        || o.ends_with("_bo")
        || o.ends_with("_c")
        || o.ends_with("_d")
        || o.ends_with("_diff")
        || o.ends_with("_albedo")
        || o.ends_with("_bc")
        || o.ends_with("simpleb")
        || o.contains("_diff")
        || o.contains("albedo")
        || o.contains("terrainb")
        || o.contains("terrainc")
    {
        return Some(80);
    }
    if p.contains("color") || p.contains("tex") {
        return Some(60);
    }
    if !o.is_empty() {
        return Some(30);
    }
    None
}

/// Score how likely a `(param_name, tex_object_name)` pair represents a primary tangent normal map.
pub(crate) fn score_normal_texture_candidate(param_name: &str, obj_name: &str) -> Option<u8> {
    let p = param_name.to_ascii_lowercase();
    let o = obj_name.to_ascii_lowercase();

    // Skip secondary detail/global micro-normals so primary base normal wins.
    if p.contains("detail") || p.contains("global") || o.contains("detailn") {
        return None;
    }
    if p == "simple_normal_texture"
        || p == "texture normal"
        || p == "normal"
        || p == "base_texnormal"
        || p == "layer1_normal"
        || p == "normalmap"
        || p == "normaltexture"
    {
        return Some(100);
    }
    if p.contains("normal") || p.contains("nrm") {
        return Some(80);
    }
    if o.ends_with("_n")
        || o.ends_with("_nrm")
        || o.ends_with("_normal")
        || o.ends_with("roadsimplen")
        || o.ends_with("terrainn")
        || o.contains("terrainn_")
    {
        return Some(65);
    }
    None
}

/// Score how likely a `(param_name, tex_object_name)` pair represents an emissive map
/// (e.g. official ACR 0.7 `Simple_Emissive_Texture` on streetlamps and lit windows).
pub(crate) fn score_emissive_texture_candidate(param_name: &str, obj_name: &str) -> Option<u8> {
    let p = param_name.to_ascii_lowercase();
    let o = obj_name.to_ascii_lowercase();
    if p == "simple_emissive_texture" || p == "emissive" || p.contains("emissive") {
        return Some(100);
    }
    if o.ends_with("_emi") || o.ends_with("_emissive") {
        return Some(80);
    }
    None
}

/// Read a cooked UE 5.6 `Texture2DAsset` and decode its best mip `<= max_tex_dim` into RGBA8.
/// For `PF_BC5` normal maps, automatically distinguishes `BC5_UNORM` vs `BC5_SNORM`.
pub fn decode_ue_texture2d(
    uasset_path: &Path,
    max_tex_dim: u32,
    is_normal: bool,
) -> Result<DecodedImage> {
    let tex = Texture2DAsset::read_from_files(uasset_path)?;
    let mip = select_best_mip(&tex.mips, max_tex_dim)
        .ok_or_else(|| anyhow::anyhow!("Texture2D {} has no valid mips", uasset_path.display()))?;
    let ptx_fmt =
        pixel_format_to_ptx(&tex.pixel_format, &mip.data, is_normal).ok_or_else(|| {
            anyhow::anyhow!(
                "Unsupported Texture2D pixel format {:?} in {}",
                tex.pixel_format,
                uasset_path.display()
            )
        })?;

    let w = mip.size_x.max(1) as u32;
    let h = mip.size_y.max(1) as u32;
    let rgba = decode_surface_rgba8(ptx_fmt, w, h, &mip.data)?;
    Ok(DecodedImage {
        rgba,
        width: w,
        height: h,
        is_srgb: !is_normal && tex.srgb,
    })
}

fn pixel_format_to_ptx(pf: &PixelFormat, mip_bytes: &[u8], is_normal: bool) -> Option<PtxFormat> {
    match pf {
        PixelFormat::Dxt1 => Some(PtxFormat::Bc1),
        PixelFormat::Dxt5 => Some(PtxFormat::Bc3),
        PixelFormat::Bc5 => {
            if is_normal {
                Some(detect_bc5_format(mip_bytes))
            } else {
                Some(PtxFormat::Bc5Unorm)
            }
        }
        PixelFormat::Bc7 => Some(PtxFormat::Bc7),
        PixelFormat::B8G8R8A8 => Some(PtxFormat::Bgra8),
        PixelFormat::Other(name) => match name.as_str() {
            "PF_R8G8B8A8" => Some(PtxFormat::Rgba8),
            "PF_DXT3" => Some(PtxFormat::Bc2),
            "PF_BC4" => Some(PtxFormat::Bc4),
            "PF_FloatRGBA" => Some(PtxFormat::Rgba16f),
            _ => None,
        },
    }
}

/// Detect whether raw `PF_BC5` normal-map blocks use signed (`BC5_SNORM`, neutral endpoints near `0`)
/// or unsigned (`BC5_UNORM`, neutral endpoints near `128`) encoding.
pub(crate) fn detect_bc5_format(mip_bytes: &[u8]) -> PtxFormat {
    let blocks = mip_bytes.as_chunks::<16>().0;
    if blocks.is_empty() {
        return PtxFormat::Bc5Unorm;
    }
    let step = (blocks.len() / 128).max(1);
    let mut unorm_dist = 0u64;
    let mut snorm_dist = 0u64;
    for blk in blocks.iter().step_by(step) {
        for &byte in &[blk[0], blk[1], blk[8], blk[9]] {
            unorm_dist += u64::from(byte.abs_diff(128));
            snorm_dist += u64::from((byte as i8).unsigned_abs());
        }
    }
    if snorm_dist < unorm_dist {
        PtxFormat::Bc5Snorm
    } else {
        PtxFormat::Bc5Unorm
    }
}

fn select_best_mip(mips: &[Texture2DMip], max_dim: u32) -> Option<&Texture2DMip> {
    let cap = max_dim.max(16) as i32;
    mips.iter()
        .find(|m| {
            !m.data.is_empty() && m.size_x > 0 && m.size_y > 0 && m.size_x <= cap && m.size_y <= cap
        })
        .or_else(|| {
            mips.iter()
                .rev()
                .find(|m| !m.data.is_empty() && m.size_x > 0 && m.size_y > 0)
        })
}

/// Detect whether a decoded RGBA8 diffuse image contains meaningful cutout transparency (`alpha < 240`).
pub(crate) fn has_meaningful_alpha_cutout(rgba: &[u8]) -> bool {
    let pixels = rgba.as_chunks::<4>().0;
    if pixels.is_empty() {
        return false;
    }
    let transparent_count = pixels.iter().filter(|px| px[3] < 240).count();
    transparent_count >= 16 && transparent_count * 200 >= pixels.len()
}

/// Detect a bimodal cutout alpha mask (both true transparent `< 32` and solid opaque `> 224`
/// regions), avoiding false positives from diffuse textures that pack roughness/height into alpha.
pub(crate) fn has_binary_alpha_cutout(rgba: &[u8]) -> bool {
    let pixels = rgba.as_chunks::<4>().0;
    if pixels.is_empty() {
        return false;
    }
    let transparent = pixels.iter().filter(|px| px[3] < 32).count();
    let opaque = pixels.iter().filter(|px| px[3] > 224).count();
    transparent >= 16
        && opaque >= 16
        && transparent * 200 >= pixels.len()
        && opaque * 200 >= pixels.len()
}

/// Resolve the final [`SurfaceBlend`] for a textured material.
///
/// Explicit opaque masters (`M_Simple`, `M_Terrain`, `M_Road`) ignore diffuse alpha unless the
/// material name itself identifies a cutout prop (e.g. legacy `MI_DE_FENCE` / `MI_Decal_*`),
/// because WRCG diffuse textures frequently pack smoothness or height in the alpha channel.
pub(crate) fn resolve_textured_blend(
    parent_blend: ParentBlendHint,
    name_blend: SurfaceBlend,
    rgba: &[u8],
) -> SurfaceBlend {
    if parent_blend == ParentBlendHint::MaskedTwoSided {
        return SurfaceBlend::MaskedTwoSided;
    }
    if name_blend == SurfaceBlend::MaskedTwoSided {
        return if has_meaningful_alpha_cutout(rgba) {
            SurfaceBlend::MaskedTwoSided
        } else {
            SurfaceBlend::OpaqueTwoSided
        };
    }
    match parent_blend {
        ParentBlendHint::ExplicitOpaque => {
            if name_blend == SurfaceBlend::OpaqueTwoSided {
                SurfaceBlend::OpaqueTwoSided
            } else {
                SurfaceBlend::OpaqueSingleSided
            }
        }
        ParentBlendHint::OpaqueTwoSided => {
            if has_binary_alpha_cutout(rgba) {
                SurfaceBlend::MaskedTwoSided
            } else {
                SurfaceBlend::OpaqueTwoSided
            }
        }
        ParentBlendHint::Unknown => {
            if has_binary_alpha_cutout(rgba) {
                SurfaceBlend::MaskedTwoSided
            } else {
                name_blend
            }
        }
        ParentBlendHint::MaskedTwoSided => SurfaceBlend::MaskedTwoSided,
    }
}

fn build_water_material(
    key: String,
    normal: (Option<Vec<u8>>, u32, u32),
    normal_strength: f32,
) -> MaterialData {
    MaterialData {
        key,
        diffuse_rgba: vec![20, 74, 102, 255],
        width: 1,
        height: 1,
        normal_rgba: normal.0,
        normal_width: normal.1,
        normal_height: normal.2,
        normal_strength,
        emissive_rgba: None,
        emissive_width: 1,
        emissive_height: 1,
        emissive_color: [0.0, 0.0, 0.0],
        is_srgb: true,
        base_color_tint: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.08,
        metallic: 0.02,
        blend: SurfaceBlend::OpaqueTwoSided,
        surface_profile: SurfaceProfile::Water,
        layered: None,
        is_fallback: false,
    }
}

fn build_transparent_decal_fallback(key: String, normal_strength: f32) -> MaterialData {
    MaterialData {
        key,
        diffuse_rgba: vec![0, 0, 0, 0],
        width: 1,
        height: 1,
        normal_rgba: None,
        normal_width: 1,
        normal_height: 1,
        normal_strength,
        emissive_rgba: None,
        emissive_width: 1,
        emissive_height: 1,
        emissive_color: [0.0, 0.0, 0.0],
        is_srgb: true,
        base_color_tint: [1.0, 1.0, 1.0, 0.0],
        roughness: 0.85,
        metallic: 0.0,
        blend: SurfaceBlend::OpaqueTwoSided,
        surface_profile: SurfaceProfile::ProjectedDecal,
        layered: None,
        is_fallback: true,
    }
}

fn build_deferred_decal_error_material(key: String) -> MaterialData {
    eprintln!(
        "[stage-preview] WARN StaticMeshComponent binds MD_DeferredDecal material '{key}' (UE5 WorldGridMaterial fallback!)"
    );
    let (rgba, width, height) = build_deferred_decal_error_rgba(64);
    MaterialData {
        key,
        diffuse_rgba: rgba,
        width,
        height,
        normal_rgba: None,
        normal_width: 1,
        normal_height: 1,
        normal_strength: 1.0,
        emissive_rgba: None,
        emissive_width: 1,
        emissive_height: 1,
        emissive_color: [0.25, 0.0, 0.22],
        is_srgb: true,
        base_color_tint: [1.0, 1.0, 1.0, 1.0],
        roughness: 0.85,
        metallic: 0.0,
        blend: SurfaceBlend::OpaqueSingleSided,
        surface_profile: SurfaceProfile::DeferredDecalError,
        layered: None,
        is_fallback: true,
    }
}

fn build_layered_material(
    spec: ParsedMaterialSpec,
    lspec: &LayeredSpec,
    decoded_textures: &HashMap<(PathBuf, bool), Arc<DecodedImage>>,
    warned_layers: &mut HashSet<String>,
) -> MaterialData {
    let layered = finalize_layered_data(
        &spec.key,
        spec.surface_profile,
        lspec,
        decoded_textures,
        warned_layers,
    );
    let has_any_tex =
        layered.layers.iter().any(|l| l.color.is_some()) || layered.macro_color.is_some();
    MaterialData {
        key: spec.key,
        diffuse_rgba: vec![128, 128, 128, 255],
        width: 1,
        height: 1,
        normal_rgba: None,
        normal_width: 1,
        normal_height: 1,
        normal_strength: spec.normal_strength,
        emissive_rgba: None,
        emissive_width: 1,
        emissive_height: 1,
        emissive_color: [0.0, 0.0, 0.0],
        is_srgb: true,
        base_color_tint: spec.base_color_tint,
        roughness: spec.roughness,
        metallic: spec.metallic,
        blend: SurfaceBlend::OpaqueSingleSided,
        surface_profile: spec.surface_profile,
        layered: Some(Box::new(layered)),
        is_fallback: !has_any_tex,
    }
}

fn build_material_data(
    spec: ParsedMaterialSpec,
    decoded_textures: &HashMap<(PathBuf, bool), Arc<DecodedImage>>,
    warned_layers: &mut HashSet<String>,
) -> MaterialData {
    if spec.surface_profile == SurfaceProfile::DeferredDecalError {
        return build_deferred_decal_error_material(spec.key);
    }
    if let Some(lspec) = spec.layered_spec.clone() {
        return build_layered_material(spec, &lspec, decoded_textures, warned_layers);
    }

    let normal = spec
        .normal_tex_path
        .as_ref()
        .and_then(|p| decoded_textures.get(&(p.clone(), true)))
        .map_or((None, 1, 1), |img| {
            (Some(img.rgba.clone()), img.width, img.height)
        });

    if spec.surface_profile == SurfaceProfile::Water {
        return build_water_material(spec.key, normal, spec.normal_strength);
    }

    let (normal_rgba, normal_width, normal_height) = normal;
    let (emissive_rgba, emissive_width, emissive_height) = spec
        .emissive_tex_path
        .as_ref()
        .and_then(|p| decoded_textures.get(&(p.clone(), false)))
        .map_or((None, 1, 1), |img| {
            (Some(img.rgba.clone()), img.width, img.height)
        });

    let emissive_color = if emissive_rgba.is_some()
        && spec.emissive_color[0] <= 0.01
        && spec.emissive_color[1] <= 0.01
        && spec.emissive_color[2] <= 0.01
    {
        [1.8, 1.8, 1.8]
    } else {
        spec.emissive_color
    };

    if let Some(ref tex_path) = spec.diffuse_tex_path
        && let Some(img) = decoded_textures.get(&(tex_path.clone(), false))
    {
        let blend = if spec.surface_profile == SurfaceProfile::ProjectedDecal {
            SurfaceBlend::OpaqueTwoSided
        } else {
            resolve_textured_blend(spec.parent_blend, spec.name_blend, &img.rgba)
        };
        return MaterialData {
            key: spec.key,
            diffuse_rgba: img.rgba.clone(),
            width: img.width,
            height: img.height,
            normal_rgba,
            normal_width,
            normal_height,
            normal_strength: spec.normal_strength,
            emissive_rgba,
            emissive_width,
            emissive_height,
            emissive_color,
            is_srgb: true,
            base_color_tint: spec.base_color_tint,
            roughness: spec.roughness,
            metallic: spec.metallic,
            blend,
            surface_profile: spec.surface_profile,
            layered: None,
            is_fallback: false,
        };
    }

    // External stock DecalActor textures missing on disk stay transparent instead of stamping gray checkers.
    if spec.surface_profile == SurfaceProfile::ProjectedDecal {
        return build_transparent_decal_fallback(spec.key, spec.normal_strength);
    }

    build_procedural_fallback_material(
        spec,
        (normal_rgba, normal_width, normal_height),
        (emissive_rgba, emissive_width, emissive_height),
        emissive_color,
    )
}

fn build_procedural_fallback_material(
    spec: ParsedMaterialSpec,
    normal: (Option<Vec<u8>>, u32, u32),
    emissive: (Option<Vec<u8>>, u32, u32),
    emissive_color: [f32; 3],
) -> MaterialData {
    let (base_rgb, roughness, fallback_blend) = semantic_fallback_style(&spec.key);
    let (rgba, width, height) = build_procedural_rgba(&spec.key, base_rgb, 64);
    let fallback_parent_blend = match spec.parent_blend {
        ParentBlendHint::MaskedTwoSided => SurfaceBlend::MaskedTwoSided,
        ParentBlendHint::OpaqueTwoSided => SurfaceBlend::OpaqueTwoSided,
        ParentBlendHint::ExplicitOpaque | ParentBlendHint::Unknown => {
            SurfaceBlend::OpaqueSingleSided
        }
    };
    MaterialData {
        key: spec.key,
        diffuse_rgba: rgba,
        width,
        height,
        normal_rgba: normal.0,
        normal_width: normal.1,
        normal_height: normal.2,
        normal_strength: spec.normal_strength,
        emissive_rgba: emissive.0,
        emissive_width: emissive.1,
        emissive_height: emissive.2,
        emissive_color,
        is_srgb: true,
        base_color_tint: spec.base_color_tint,
        roughness,
        metallic: spec.metallic,
        blend: upgrade_blend(
            upgrade_blend(spec.name_blend, fallback_parent_blend),
            fallback_blend,
        ),
        surface_profile: spec.surface_profile,
        layered: None,
        is_fallback: true,
    }
}

fn semantic_fallback_style(hint: &str) -> ([u8; 3], f32, SurfaceBlend) {
    let low = hint.to_ascii_lowercase();
    if low == "proxy:bark" {
        ([92, 68, 48], 0.92, SurfaceBlend::OpaqueSingleSided)
    } else if low == "proxy:conifer_leaf" {
        ([42, 78, 44], 0.88, SurfaceBlend::OpaqueSingleSided)
    } else if low == "proxy:broadleaf_leaf" {
        ([64, 102, 46], 0.86, SurfaceBlend::OpaqueSingleSided)
    } else if low == "proxy:shrub_leaf" {
        ([82, 104, 52], 0.88, SurfaceBlend::OpaqueSingleSided)
    } else if low == "proxy:grass_blade" {
        ([96, 122, 56], 0.90, SurfaceBlend::OpaqueTwoSided)
    } else if low == "proxy:spectator_jacket" {
        ([224, 68, 42], 0.72, SurfaceBlend::OpaqueSingleSided)
    } else if low == "proxy:spectator_pants" {
        ([44, 56, 78], 0.86, SurfaceBlend::OpaqueSingleSided)
    } else if low == "proxy:spectator_head" {
        ([214, 174, 144], 0.78, SurfaceBlend::OpaqueSingleSided)
    } else if low.contains("road") || low.contains("asphalt") || low.contains("tarmac") {
        ([68, 70, 74], 0.72, SurfaceBlend::OpaqueSingleSided)
    } else if low.contains("snow") || low.contains("ice") {
        ([216, 224, 234], 0.65, SurfaceBlend::OpaqueSingleSided)
    } else if low.contains("terrain") || low.contains("grass") || low.contains("meadow") {
        ([92, 114, 70], 0.90, SurfaceBlend::OpaqueSingleSided)
    } else if low.contains("gravel") || low.contains("dirt") || low.contains("mud") {
        ([132, 112, 86], 0.88, SurfaceBlend::OpaqueSingleSided)
    } else if low.contains("tree")
        || low.contains("pine")
        || low.contains("oak")
        || low.contains("bush")
        || low.contains("foliage")
        || low.contains("veg")
    {
        ([58, 98, 48], 0.86, SurfaceBlend::OpaqueSingleSided)
    } else if low.contains("barrier")
        || low.contains("tape")
        || low.contains("banner")
        || low.contains("sign")
    {
        ([196, 68, 52], 0.55, SurfaceBlend::OpaqueSingleSided)
    } else if low.contains("concrete")
        || low.contains("building")
        || low.contains("wall")
        || low.contains("bridge")
    {
        ([148, 145, 138], 0.82, SurfaceBlend::OpaqueSingleSided)
    } else if low.contains("cloth") || low.contains("fence") {
        ([118, 126, 132], 0.68, SurfaceBlend::OpaqueTwoSided)
    } else {
        let hash = fnv1a_32(low.as_bytes());
        let r = 115 + ((hash & 0x3F) as u8);
        let g = 112 + (((hash >> 6) & 0x3F) as u8);
        let b = 104 + (((hash >> 12) & 0x3F) as u8);
        ([r, g, b], 0.78, SurfaceBlend::OpaqueSingleSided)
    }
}

fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h = 0x811C_9DC5u32;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn build_procedural_rgba(hint: &str, base_rgb: [u8; 3], dim: u32) -> (Vec<u8>, u32, u32) {
    let is_proxy_organic = hint.starts_with("proxy:");
    let tile = (dim / 8).max(1);
    let mut out = Vec::with_capacity((dim as usize) * (dim as usize) * 4);
    for y in 0..dim {
        for x in 0..dim {
            let scale = if is_proxy_organic {
                // Organic vertical-shaded subtle noise for stylized trees/shrubs/bark
                let h = fnv1a_32(&[x as u8, y as u8, 0x3A]);
                let jitter = ((h & 0x1F) as f32 / 31.0 - 0.5) * 0.16;
                let v_grad = 1.08 - 0.20 * (y as f32 / dim.max(1) as f32);
                v_grad + jitter
            } else {
                let odd = ((x / tile) + (y / tile)) % 2 == 1;
                if odd { 0.90 } else { 1.06 }
            };
            out.push((f32::from(base_rgb[0]) * scale).clamp(0.0, 255.0) as u8);
            out.push((f32::from(base_rgb[1]) * scale).clamp(0.0, 255.0) as u8);
            out.push((f32::from(base_rgb[2]) * scale).clamp(0.0, 255.0) as u8);
            out.push(255);
        }
    }
    (out, dim, dim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supernova::compute_image_luma_stddev;
    use ue_asset::material::MaterialInstanceCloner;

    #[test]
    fn diffuse_and_normal_scoring_handles_all_acr07_master_materials() {
        assert_eq!(
            score_diffuse_texture_candidate("Simple_BaseColor_Texture", "T_MonBolStoneWallB_B"),
            Some(100)
        );
        assert_eq!(
            score_diffuse_texture_candidate("Texture Color/Opacity", "T_SmallFencesA_BO"),
            Some(100)
        );
        assert_eq!(
            score_diffuse_texture_candidate("ColorOpacity", "T_AlsaceTrimDecal_C"),
            Some(100)
        );
        assert_eq!(
            score_diffuse_texture_candidate("Base_TexColor", "T_Road_DIFF"),
            Some(100)
        );
        assert_eq!(
            score_diffuse_texture_candidate("Layer1_BaseColor", "T_WalesGravel_B"),
            Some(100)
        );
        assert_eq!(
            score_diffuse_texture_candidate("Layer1_Packed", "T_WalesGravel_L"),
            None
        );
        assert_eq!(
            score_diffuse_texture_candidate("Base_TexPacked", "T_Asphalt_L"),
            None
        );
        assert_eq!(
            score_diffuse_texture_candidate("Simple_Emissive_Texture", "T_Lamp_EMI"),
            None
        );
        assert_eq!(
            score_emissive_texture_candidate("Simple_Emissive_Texture", "T_Lamp_EMI"),
            Some(100)
        );
        assert_eq!(
            score_normal_texture_candidate("Layer1_Normal", "T_WalesGravel_N"),
            Some(100)
        );
        assert_eq!(
            score_normal_texture_candidate("Base_TexNormal", "T_Asphalt_N"),
            Some(100)
        );
        assert_eq!(
            score_diffuse_texture_candidate("Color", "T_Terrain_0y0"),
            Some(92)
        );
        assert_eq!(
            score_diffuse_texture_candidate("Simple_Normal_Texture", "T_Road_N"),
            None
        );
        assert_eq!(
            score_diffuse_texture_candidate("Texture AO/Rough/Metal", "T_SmallFencesA_L"),
            None
        );

        assert_eq!(
            score_normal_texture_candidate("Simple_Normal_Texture", "T_MonBolStoneWallB_N"),
            Some(100)
        );
        assert_eq!(
            score_normal_texture_candidate("Texture Normal", "T_SmallFencesA_N"),
            Some(100)
        );
        assert_eq!(
            score_normal_texture_candidate("Normal", "T_AlsaceTrimDecal_N"),
            Some(100)
        );
        assert_eq!(
            score_normal_texture_candidate("Simple_Normal_Texture_Detail", "T_Detail_N"),
            None
        );
    }

    #[test]
    fn bc5_auto_detection_distinguishes_unorm_from_snorm_normals() {
        // UNORM neutral normal block: endpoints near 128
        let mut unorm_blk = [0u8; 16];
        unorm_blk[0] = 132;
        unorm_blk[1] = 124;
        unorm_blk[8] = 129;
        unorm_blk[9] = 127;
        assert_eq!(detect_bc5_format(&unorm_blk), PtxFormat::Bc5Unorm);

        // SNORM neutral normal block: signed endpoints near 0 (0..10 or 246..255)
        let mut snorm_blk = [0u8; 16];
        snorm_blk[0] = 6;
        snorm_blk[1] = 250; // -6i8
        snorm_blk[8] = 3;
        snorm_blk[9] = 253; // -3i8
        assert_eq!(detect_bc5_format(&snorm_blk), PtxFormat::Bc5Snorm);
    }

    #[test]
    fn alpha_cutout_and_masked_parent_classification() {
        let opaque = vec![255u8; 64 * 64 * 4];
        assert!(!has_meaningful_alpha_cutout(&opaque));

        let mut cutout = vec![255u8; 64 * 64 * 4];
        for px in cutout.as_chunks_mut::<4>().0.iter_mut().take(128) {
            px[3] = 0;
        }
        assert!(has_meaningful_alpha_cutout(&cutout));

        assert_eq!(
            classify_blend_from_name("/Game/Props/MasterMaterials/M_MasterMaskedSurfaces"),
            SurfaceBlend::MaskedTwoSided
        );
        assert_eq!(
            classify_blend_from_name(
                "/Game/Environments/AlsaceShared/DecalMaterial/M_MasterDecals"
            ),
            SurfaceBlend::MaskedTwoSided
        );
        assert_eq!(
            classify_blend_from_name("MI_Prop_WRC_Flag"),
            SurfaceBlend::OpaqueTwoSided
        );
        assert_eq!(
            classify_blend_from_name("/Game/Materials/General/Masters/M_Simple"),
            SurfaceBlend::OpaqueSingleSided
        );
        assert_eq!(
            classify_blend_from_name("proxy:conifer_leaf"),
            SurfaceBlend::OpaqueSingleSided
        );
        assert_eq!(
            classify_blend_from_name("proxy:grass_blade"),
            SurfaceBlend::OpaqueTwoSided
        );

        // Regression: M_Simple road/terrain diffuse maps often pack smoothness/height in alpha
        // (values ~40..120) and must NEVER be promoted to MaskedTwoSided.
        let mut smoothness_alpha = vec![200u8; 64 * 64 * 4];
        for px in smoothness_alpha.as_chunks_mut::<4>().0 {
            px[3] = 75;
        }
        assert_eq!(
            resolve_textured_blend(
                ParentBlendHint::ExplicitOpaque,
                SurfaceBlend::OpaqueSingleSided,
                &smoothness_alpha,
            ),
            SurfaceBlend::OpaqueSingleSided
        );
        // Official M_MasterMaskedSurfaces stays MaskedTwoSided regardless of name.
        assert_eq!(
            resolve_textured_blend(
                ParentBlendHint::MaskedTwoSided,
                SurfaceBlend::OpaqueSingleSided,
                &opaque,
            ),
            SurfaceBlend::MaskedTwoSided
        );
        // Legacy M_Simple fence with binary cutout alpha stays MaskedTwoSided.
        assert_eq!(
            resolve_textured_blend(
                ParentBlendHint::ExplicitOpaque,
                classify_blend_from_name("MI_DE_FENCE"),
                &cutout,
            ),
            SurfaceBlend::MaskedTwoSided
        );
    }

    #[test]
    fn supernova_water_emissive_and_official_acr07_donors_resolve_cleanly() {
        assert!(is_water_material_name(
            "/Game/Environments/AlsaceShared/WaterMaterial/Water_FarMesh"
        ));
        assert!(is_water_material_name(
            "/Game/Environments/AlsaceShared/WaterMaterial/Water_Material"
        ));
        assert!(!is_water_material_name(
            "/Game/Props/AlsaceProps/WaterTroughB/MI_WaterTroughB"
        ));
        assert!(!is_water_material_name(
            "/Game/Effects/Vehicles/WheelWater/MI_WaterSplash_2"
        ));

        let donor_root = Path::new("../../work/acr/acr07-donors/acr/Content");
        if donor_root.is_dir() {
            let asphalt = inspect_material_key(
                donor_root,
                "/Game/Environments/AlsaceS2Munster/AsphaltMaterial/MI_MunsterAsphalt1",
            );
            assert_eq!(asphalt.parent_blend, ParentBlendHint::ExplicitOpaque);
            assert_eq!(asphalt.surface_profile, SurfaceProfile::RoadBaseAsphalt);
            assert!((asphalt.base_color_tint[0] - 0.5).abs() < 0.05);

            let gravel = inspect_material_key(
                donor_root,
                "/Game/Environments/WalesS4HafrenSouth/GravelMaterial/MI_WalesS4HafrenSouthGravelRoad1",
            );
            assert_eq!(gravel.parent_blend, ParentBlendHint::ExplicitOpaque);
            assert_eq!(gravel.surface_profile, SurfaceProfile::RoadBaseAsphalt);
            let gravel_ls = gravel
                .layered_spec
                .expect("M_RoadSurface_Layered must produce layered spec");
            assert!(gravel_ls.is_gravel_layered);
            assert!(
                gravel_ls.albedo_controls[0] < 0.5,
                "un-neutralized Wales gravel must expose Layer1AlbedoControls darkening, got {:?}",
                gravel_ls.albedo_controls
            );

            let alsace_terrain = inspect_material_key(
                donor_root,
                "/Game/Environments/AlsaceShared/AlsaceServicePark/MI_AlsaceServiceParkTerrain",
            );
            assert_eq!(
                alsace_terrain.surface_profile,
                SurfaceProfile::ServiceParkTerrain
            );
            let alsace_ls = alsace_terrain
                .layered_spec
                .expect("MI_AlsaceServiceParkTerrain must produce layered spec");
            assert!(alsace_ls.layers[0].blend_contrast > 0.0);
            assert!(alsace_ls.blending_noise[0] > 0.0);

            let gravel_side = inspect_material_key(
                donor_root,
                "/Game/Environments/WalesShared/WalesServicePark/MI_WalesServiceParkRoadside",
            );
            assert_eq!(gravel_side.surface_profile, SurfaceProfile::RoadSideTrim);
            let gravel_side_ls = gravel_side
                .layered_spec
                .expect("MI_WalesServiceParkRoadside must produce layered spec");
            assert!(gravel_side_ls.is_gravel_layered);

            let road_side = inspect_material_key(
                donor_root,
                "/Game/Environments/AlsaceShared/AlsaceServicePark/MI_MunsterAsphalt1Side_ServicePark",
            );
            assert_eq!(road_side.surface_profile, SurfaceProfile::RoadSideTrim);

            let sp_terrain = inspect_material_key(
                donor_root,
                "/Game/Environments/WalesShared/WalesServicePark/MI_WalesTerrainServicePark",
            );
            assert_eq!(
                sp_terrain.surface_profile,
                SurfaceProfile::ServiceParkTerrain
            );

            let lamp = inspect_material_key(
                donor_root,
                "/Game/Props/MonteCarloProps/MonBolStreetLampB/MI_MonBolStreetLampB",
            );
            assert!(
                lamp.emissive_color[0] > 1.0 && lamp.emissive_color[0] > lamp.emissive_color[2],
                "expected warm sodium emissive on MI_MonBolStreetLampB, got {:?}",
                lamp.emissive_color
            );

            let water_mats = resolve_materials_parallel(
                donor_root,
                &["/Game/Environments/AlsaceShared/WaterMaterial/Water_FarMesh".to_string()],
                256,
            );
            assert_eq!(water_mats.len(), 1);
            assert_eq!(water_mats[0].surface_profile, SurfaceProfile::Water);
            assert_eq!(water_mats[0].blend, SurfaceBlend::OpaqueTwoSided);
            assert!(water_mats[0].roughness < 0.15);
        }
    }

    #[test]
    fn supernova_3tier_chain_service_park_terrain_and_decal_guard() {
        // Verify 3-tier MIC parent chain (RoadSide -> RoadTrim -> RoadBase) & M_ServiceParkTerrain
        // + MD_DeferredDecal guard against real cooked panzerplatte_rust assets when present.
        let cooked_root =
            Path::new("../../work/acr/rust-builds/panzerplatte_rust/legacy/acr/Content");
        if cooked_root.is_dir() {
            let road_side_key = "/Game/Environments/WrcgDePanzerplatteRust/Materials/Road/MI_WrcgDePanzerplatteRustRoadSide_01_WS_ASPHALT_PANZERPLATTE_01_DIFF";
            let road_side_uasset = ue_package_to_uasset_path(cooked_root, road_side_key).unwrap();
            if road_side_uasset.is_file() {
                let rs = inspect_material_key(cooked_root, road_side_key);
                assert_eq!(rs.surface_profile, SurfaceProfile::RoadSideTrim);
                let lspec = rs
                    .layered_spec
                    .expect("RoadSideTrim must build layered spec");
                assert!(
                    lspec.layers[0].color_path.is_some(),
                    "RoadSide must inherit Base_TexColor through 3-tier parent chain"
                );
                assert!(
                    lspec.layers[2].color_path.is_some(),
                    "RoadSide must resolve Material1Color external terrain layer"
                );
            }

            let terr_key = "/Game/Environments/WrcgDePanzerplatteRust/Materials/Terrain/MI_WrcgDePanzerplatteRustTerrain_M5_P0";
            if ue_package_to_uasset_path(cooked_root, terr_key).is_some_and(|p| p.is_file()) {
                let tm = inspect_material_key(cooked_root, terr_key);
                assert_eq!(tm.surface_profile, SurfaceProfile::ServiceParkTerrain);
                let lspec = tm
                    .layered_spec
                    .expect("M_ServiceParkTerrain must build layered spec");
                for (i, layer) in lspec.layers.iter().enumerate() {
                    assert!(
                        layer.color_path.is_some(),
                        "ServiceParkTerrain layer {} missing Color texture",
                        i + 1
                    );
                }
                assert!(lspec.macro_color_path.is_some());
            }

            // MD_DeferredDecal guard: same M_MasterDecals MIC must be DeferredDecalError on a
            // StaticMeshComponent and ProjectedDecal when tagged by DecalActor.
            let decal_dir =
                cooked_root.join("Environments/WrcgDePanzerplatteRust/Decals/Materials");
            if let Some(first_decal) = std::fs::read_dir(&decal_dir).ok().and_then(|it| {
                it.flatten().find(|e| {
                    e.path()
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("uasset"))
                })
            }) {
                let stem = first_decal
                    .path()
                    .file_stem()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                let pkg =
                    format!("/Game/Environments/WrcgDePanzerplatteRust/Decals/Materials/{stem}");
                let bad_sm = inspect_material_key(cooked_root, &pkg);
                assert_eq!(bad_sm.surface_profile, SurfaceProfile::DeferredDecalError);
                let good_da =
                    inspect_material_key(cooked_root, &format!("{DECAL_ACTOR_KEY_PREFIX}{pkg}"));
                assert_eq!(good_da.surface_profile, SurfaceProfile::ProjectedDecal);
            }
        }

        // Verify luminance variance check distinguishes flat vs textured terrain layers.
        let flat_rgba = vec![96u8; 32 * 32 * 4];
        assert!(compute_image_luma_stddev(&flat_rgba) < 1e-4);
        let mut varied_rgba = vec![0u8; 32 * 32 * 4];
        for (i, px) in varied_rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = if i % 2 == 0 { 40 } else { 200 };
            *px = [v, v, v, 255];
        }
        assert!(compute_image_luma_stddev(&varied_rgba) > 0.25);
    }

    #[test]
    fn vivid_monbol_stone_wall_tent_tints_preserve_zero_channels() {
        // Verify vivid saturated tent/barrier tints (0.0 channels!) are preserved without washing out.
        let mut vivid_spec = inspect_material_key(Path::new("nonexistent"), "MI_Tent_Blue");
        apply_vector_param(
            "Simple_BaseColorTintMultiply",
            [0.0, 0.286, 0.828, 1.0],
            &mut vivid_spec,
        );
        assert_eq!(vivid_spec.base_color_tint[0], 0.0);
        assert!((vivid_spec.base_color_tint[1] - 0.286).abs() < 1e-5);
        assert!((vivid_spec.base_color_tint[2] - 0.828).abs() < 1e-5);

        let mut orange_spec = inspect_material_key(Path::new("nonexistent"), "MI_Tent_Orange");
        apply_vector_param(
            "Simple_BaseColorTintMultiply",
            [1.0, 0.839, 0.090, 1.0],
            &mut orange_spec,
        );
        // AlbedoControls (Contrast/Brightness/Saturation) must NEVER overwrite base_color_tint.
        apply_vector_param(
            "Layer1AlbedoControls",
            [0.1, 1.0, 0.1, 0.0],
            &mut orange_spec,
        );
        assert!((orange_spec.base_color_tint[0] - 1.0).abs() < 1e-5);
        assert!((orange_spec.base_color_tint[1] - 0.839).abs() < 1e-5);
        assert!((orange_spec.base_color_tint[2] - 0.090).abs() < 1e-5);

        // End-to-end binary seam check: clone official MI_MonBolStoneWallB with a vivid blue
        // tent tint and confirm inspect_material_key reads back exact unwashed RGB.
        let stone_wall_donor = find_monbol_stone_wall_donor();
        if let Some(donor_path) = stone_wall_donor {
            let cloner = MaterialInstanceCloner::open_donor(&donor_path).unwrap();
            let req = ue_asset::material::TextureCloneRequest {
                target_package_path: "/Game/Test/MI_TentBlue".to_string(),
                target_object_name: "MI_TentBlue".to_string(),
                tint_rgba: Some([0.0, 0.286, 0.828, 1.0]),
                ..Default::default()
            };
            let (uasset, uexp) = cloner.clone_for_textures(&req).unwrap();
            let tmp_root = std::env::temp_dir().join("stage_preview_tent_tint_test");
            let test_dir = tmp_root.join("Test");
            std::fs::create_dir_all(&test_dir).unwrap();
            let out_uasset = test_dir.join("MI_TentBlue.uasset");
            std::fs::write(&out_uasset, uasset).unwrap();
            std::fs::write(out_uasset.with_extension("uexp"), uexp).unwrap();

            let parsed = inspect_material_key(&tmp_root, "/Game/Test/MI_TentBlue");
            assert_eq!(parsed.parent_blend, ParentBlendHint::ExplicitOpaque);
            assert_eq!(parsed.base_color_tint[0], 0.0);
            assert!((parsed.base_color_tint[1] - 0.286).abs() < 1e-3);
            assert!((parsed.base_color_tint[2] - 0.828).abs() < 1e-3);
            let _ = stage_core::fs_ops::remove_dir_retry(&tmp_root);
        }
    }

    fn find_monbol_stone_wall_donor() -> Option<PathBuf> {
        for base in [
            "../../work/acr/native-material-resources",
            "../../work/acr/native-compat",
        ] {
            let dir = Path::new(base);
            if !dir.is_dir() {
                continue;
            }
            for entry in walkdir::WalkDir::new(dir).into_iter().flatten() {
                if entry.file_name() == "MI_MonBolStoneWallB.uasset" {
                    return Some(entry.into_path());
                }
            }
        }
        None
    }

    #[test]
    fn ue_package_path_maps_to_content_uasset() {
        let root = Path::new("legacy/acr/Content");
        assert_eq!(
            ue_package_to_uasset_path(root, "/Game/Environments/Stage/Meshes/SM_Road"),
            Some(PathBuf::from(
                "legacy/acr/Content/Environments/Stage/Meshes/SM_Road.uasset"
            ))
        );
        assert_eq!(
            ue_package_to_uasset_path(root, "/Script/Engine/StaticMesh"),
            None
        );
    }
}
