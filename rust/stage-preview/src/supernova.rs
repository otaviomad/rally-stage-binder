//! UE 5.6 Supernova material-chain resolution (`M_ServiceParkTerrain`, `M_AsphaltMaster_Adv`,
//! `MI_MunsterAsphalt1Side_ServicePark`, `MD_DeferredDecal` guard, and `DecalActor` resolution).

use crate::materials::{
    DecodedImage, ParentBlendHint, SurfaceProfile, is_water_material_name,
    resolve_import_asset_path, ue_package_to_uasset_path,
};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use ue_asset::material::{MaterialInstanceCloner, MaterialParamValue};
use ue_asset::package::UAssetHeader;

/// Material key prefix emitted by `scene.rs` for legitimate `DecalActor` (`NewDecalComponent`)
/// placements so `M_MasterDecals` renders as projected decals while any `StaticMeshComponent`
/// binding `M_MasterDecals` triggers the UE5 `WorldGridMaterial` diagnostic checkerboard.
pub const DECAL_ACTOR_KEY_PREFIX: &str = "decal_actor:";

/// One PBR texture layer inside a Supernova layered shader (`M_ServiceParkTerrain` layers 1..4
/// or `M_AsphaltMaster_Adv` / `M_RoadSurface_Layered` / `RoadSide` Base/Trim/ExternalTerrain slots).
#[derive(Debug, Clone)]
pub struct LayeredLayerData {
    pub color: Option<Arc<DecodedImage>>,
    pub normal: Option<Arc<DecodedImage>>,
    pub packed_orm: Option<Arc<DecodedImage>>,
    pub size_m: f32,
    pub normal_intensity: f32,
    pub blend_contrast: f32,
    pub source_name: String,
    pub is_missing_or_flat: bool,
}

impl Default for LayeredLayerData {
    fn default() -> Self {
        Self {
            color: None,
            normal: None,
            packed_orm: None,
            size_m: 2.5,
            normal_intensity: 1.0,
            blend_contrast: 0.5,
            source_name: String::new(),
            is_missing_or_flat: false,
        }
    }
}

/// Full multi-layer texture & parameter payload for Supernova UE 5.6 terrain & road shaders.
#[derive(Debug, Clone)]
pub struct LayeredMaterialData {
    pub layers: [LayeredLayerData; 4],
    pub macro_color: Option<Arc<DecodedImage>>,
    pub macro_normal: Option<Arc<DecodedImage>>,
    pub color_luminosity: f32,
    pub fade_offset_cm: f32,
    pub fade_length_cm: f32,
    pub base_tiling: f32,
    /// `[Base_RoughnessRemapMin, Base_RoughnessRemapMax, Base_RoughnessPower, Base_RoughnessMultiply]`
    /// (or `[Layer1RoughnessMin, Layer1RoughnessMax, 1.0, 1.0]` for `M_RoadSurface_Layered`).
    pub roughness_remap: [f32; 4],
    /// `[BlendingNoiseContrast, BlendingNoiseMultiply, BlendingNoiseTiling1, BlendingNoiseTiling2]`
    pub blending_noise: [f32; 4],
    /// Primary layer albedo controls (`Layer1AlbedoControls` or `Material1AlbedoControls`):
    /// `[brightness_mul, contrast_pow, saturation, 0]`.
    pub albedo_controls: [f32; 4],
    /// Secondary layer albedo controls (`Layer2AlbedoControls` on `M_RoadSurface_Layered`).
    pub secondary_albedo_controls: [f32; 4],
    /// Secondary tint (`Layer2Color` on `M_RoadSurface_Layered` or `Material1Tint` on terrain/roadside).
    pub secondary_tint: [f32; 4],
    pub use_ws_planar_uv: bool,
    pub is_gravel_layered: bool,
}

impl Default for LayeredMaterialData {
    fn default() -> Self {
        Self {
            layers: std::array::from_fn(|_| LayeredLayerData::default()),
            macro_color: None,
            macro_normal: None,
            color_luminosity: 1.0,
            fade_offset_cm: 4_500.0,
            fade_length_cm: 8_000.0,
            base_tiling: 1.0,
            roughness_remap: [0.0, 1.0, 1.0, 1.0],
            blending_noise: [1.8, 0.8, 0.003, 0.001],
            albedo_controls: [1.0, 1.0, 1.0, 0.0],
            secondary_albedo_controls: [1.0, 1.0, 1.0, 0.0],
            secondary_tint: [1.0, 1.0, 1.0, 1.0],
            use_ws_planar_uv: true,
            is_gravel_layered: false,
        }
    }
}

/// Merged parameters & ancestor chain resolved by walking local UE 5.6 MIC `Parent` links
/// (e.g. `RoadSide -> RoadTrim -> RoadBase -> M_AsphaltMaster_Adv`).
#[derive(Debug, Default)]
pub(crate) struct ResolvedMicChain {
    /// Ancestor `(package_path, object_name)` pairs from leaf up to stock master material.
    pub ancestors: Vec<(String, String)>,
    /// Merged texture params: `param_name -> (Option<local_uasset_path>, object_name)`.
    pub textures: HashMap<String, (Option<PathBuf>, String)>,
    /// Merged vector params (child overrides parent).
    pub vectors: HashMap<String, [f32; 4]>,
    /// Merged scalar params (child overrides parent).
    pub scalars: HashMap<String, f32>,
    /// Direct imports fallback from the leaf (and ancestors) for untagged textures.
    pub fallback_imports: Vec<(PathBuf, String)>,
}

/// Pending texture paths discovered for a layered Supernova material before parallel decoding.
#[derive(Debug, Clone)]
pub(crate) struct LayeredLayerSpec {
    pub color_path: Option<PathBuf>,
    pub normal_path: Option<PathBuf>,
    pub packed_path: Option<PathBuf>,
    pub size_m: f32,
    pub normal_intensity: f32,
    pub blend_contrast: f32,
    pub expected_present: bool,
    pub slot_label: String,
    pub source_name: String,
}

#[derive(Debug, Clone)]
pub(crate) struct LayeredSpec {
    pub layers: [LayeredLayerSpec; 4],
    pub macro_color_path: Option<PathBuf>,
    pub macro_normal_path: Option<PathBuf>,
    pub color_luminosity: f32,
    pub fade_offset_cm: f32,
    pub fade_length_cm: f32,
    pub base_tiling: f32,
    pub roughness_remap: [f32; 4],
    pub blending_noise: [f32; 4],
    pub albedo_controls: [f32; 4],
    pub secondary_albedo_controls: [f32; 4],
    pub secondary_tint: [f32; 4],
    pub use_ws_planar_uv: bool,
    pub is_gravel_layered: bool,
}

impl LayeredSpec {
    pub(crate) fn collect_decode_jobs(
        &self,
        seen: &mut HashSet<(PathBuf, bool)>,
        out: &mut Vec<(PathBuf, bool)>,
    ) {
        for layer in &self.layers {
            push_job(layer.color_path.as_ref(), false, seen, out);
            push_job(layer.normal_path.as_ref(), true, seen, out);
            push_job(layer.packed_path.as_ref(), false, seen, out);
        }
        push_job(self.macro_color_path.as_ref(), false, seen, out);
        push_job(self.macro_normal_path.as_ref(), true, seen, out);
    }
}

fn push_job(
    path: Option<&PathBuf>,
    is_normal: bool,
    seen: &mut HashSet<(PathBuf, bool)>,
    out: &mut Vec<(PathBuf, bool)>,
) {
    if let Some(p) = path
        && seen.insert((p.clone(), is_normal))
    {
        out.push((p.clone(), is_normal));
    }
}

/// Walk local UE 5.6 MIC `Parent` links (up to 6 tiers with cycle guard) and merge all
/// `Texture`, `Vector`, and `Scalar` parameters base-first so child overrides win cleanly.
pub(crate) fn collect_mic_chain(
    content_root: &Path,
    ue_pkg_path: &str,
) -> Option<ResolvedMicChain> {
    let mut visited: HashSet<PathBuf> = HashSet::new();
    let mut cloners: Vec<(String, MaterialInstanceCloner)> = Vec::new();
    let mut ancestors: Vec<(String, String)> = Vec::new();

    let mut cur_pkg = ue_pkg_path.to_string();
    for _ in 0..6 {
        let Some(uasset_path) = ue_package_to_uasset_path(content_root, &cur_pkg) else {
            break;
        };
        if !uasset_path.is_file() || !visited.insert(uasset_path.clone()) {
            break;
        }
        let Ok(cloner) = MaterialInstanceCloner::open_donor(&uasset_path) else {
            break;
        };

        let parent_imports = collect_material_parent_imports(&cloner.header);
        let next_local_parent = parent_imports.iter().find_map(|(pkg, _obj)| {
            ue_package_to_uasset_path(content_root, pkg)
                .filter(|p| p.is_file() && !visited.contains(p))
                .map(|_| pkg.clone())
        });
        for pair in parent_imports {
            ancestors.push(pair);
        }
        cloners.push((cur_pkg, cloner));

        match next_local_parent {
            Some(next_pkg) => cur_pkg = next_pkg,
            None => break,
        }
    }

    if cloners.is_empty() {
        return None;
    }

    let mut merged = ResolvedMicChain {
        ancestors,
        ..ResolvedMicChain::default()
    };

    // Apply oldest ancestor first -> leaf child last so overrides follow UE5 MIC inheritance.
    for (_pkg, cloner) in cloners.iter().rev() {
        let params = cloner.inspect_parameters();
        for (name, val) in params {
            match val {
                MaterialParamValue::Texture {
                    import_index,
                    package_path,
                    object_name,
                    ..
                } => {
                    let (resolved_pkg, resolved_obj) =
                        resolve_import_asset_path(&cloner.header, import_index)
                            .unwrap_or((package_path, object_name));
                    let local_path = ue_package_to_uasset_path(content_root, &resolved_pkg)
                        .filter(|p| p.is_file());
                    merged.textures.insert(name, (local_path, resolved_obj));
                }
                MaterialParamValue::Vector { value, .. } => {
                    merged.vectors.insert(name, value);
                }
                MaterialParamValue::Scalar { value, .. } => {
                    merged.scalars.insert(name, value);
                }
            }
        }
        for (idx, imp) in cloner.header.imports.iter().enumerate() {
            let cls = cloner.header.name_at(imp.class_name.0).unwrap_or("");
            if cls != "Texture2D" && cls != "Texture" {
                continue;
            }
            if let Some((pkg, obj)) = resolve_import_asset_path(&cloner.header, -(idx as i32 + 1))
                && let Some(p) = ue_package_to_uasset_path(content_root, &pkg)
                && p.is_file()
            {
                merged.fallback_imports.push((p, obj));
            }
        }
    }

    Some(merged)
}

fn collect_material_parent_imports(header: &UAssetHeader) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (idx, imp) in header.imports.iter().enumerate() {
        let cls = header.name_at(imp.class_name.0).unwrap_or("");
        if cls != "Material" && cls != "MaterialInstanceConstant" && cls != "MaterialInterface" {
            continue;
        }
        let Some((pkg, obj)) = resolve_import_asset_path(header, -(idx as i32 + 1)) else {
            continue;
        };
        if pkg.starts_with("/Script/") || obj.starts_with("Default__") {
            continue;
        }
        out.push((pkg, obj));
    }
    out
}

#[derive(Clone, Copy)]
enum ChainDomainHint {
    None,
    Water,
    MasterDecal,
    ServiceParkTerrain,
    RoadSideTrim,
    RoadBase,
}

fn scan_chain_domain_and_blend(
    key: &str,
    chain: &ResolvedMicChain,
) -> (ParentBlendHint, ChainDomainHint) {
    let mut hint = ParentBlendHint::Unknown;
    let mut domain = if is_water_material_name(key) {
        ChainDomainHint::Water
    } else {
        ChainDomainHint::None
    };

    let key_low = key.to_ascii_lowercase();
    if key_low.contains("alsaceserviceparkterrain") || key_low.contains("terrainservicepark") {
        domain = ChainDomainHint::ServiceParkTerrain;
    } else if key_low.contains("roadside")
        || key_low.contains("gravelside")
        || key_low.contains("side_servicepark")
    {
        domain = ChainDomainHint::RoadSideTrim;
    }

    for (pkg, obj) in &chain.ancestors {
        let full = format!("{pkg}/{obj}");
        if is_water_material_name(&full) {
            domain = ChainDomainHint::Water;
            continue;
        }
        let low = full.to_ascii_lowercase();
        if low.contains("m_masterdecals") || low.contains("deferreddecal") {
            domain = ChainDomainHint::MasterDecal;
        } else if low.contains("m_serviceparkterrain")
            || low.contains("terrainservicepark")
            || low.contains("alsaceserviceparkterrain")
        {
            domain = ChainDomainHint::ServiceParkTerrain;
        } else if low.contains("side_servicepark")
            || low.contains("sidefirstchild")
            || low.contains("roadside")
            || low.contains("gravelside")
            || low.contains("roadtrim")
        {
            if !matches!(domain, ChainDomainHint::ServiceParkTerrain) {
                domain = ChainDomainHint::RoadSideTrim;
            }
        } else if (low.contains("m_asphaltmaster")
            || low.contains("m_roadsurface_layered")
            || low.contains("gravelroad"))
            && matches!(domain, ChainDomainHint::None)
        {
            domain = ChainDomainHint::RoadBase;
        } else {
            hint = refine_parent_blend_hint(hint, &low);
        }
    }
    (hint, domain)
}

fn refine_parent_blend_hint(cur: ParentBlendHint, low: &str) -> ParentBlendHint {
    if low.contains("masked")
        || low.contains("alpha")
        || low.contains("cutout")
        || low.contains("foliage")
    {
        ParentBlendHint::MaskedTwoSided
    } else if (low.contains("twosided") || low.contains("two_sided"))
        && cur != ParentBlendHint::MaskedTwoSided
    {
        ParentBlendHint::OpaqueTwoSided
    } else if cur == ParentBlendHint::Unknown
        && (low.contains("m_simple")
            || low.contains("m_terrain")
            || low.contains("m_road")
            || low.contains("m_masteropaque")
            || low.contains("m_landscape"))
    {
        ParentBlendHint::ExplicitOpaque
    } else {
        cur
    }
}

/// Classify `(ParentBlendHint, SurfaceProfile)` from the full resolved MIC ancestor chain.
pub(crate) fn classify_chain_profile(
    key: &str,
    is_decal_actor: bool,
    chain: &ResolvedMicChain,
) -> (ParentBlendHint, SurfaceProfile) {
    if is_decal_actor {
        return (
            ParentBlendHint::OpaqueTwoSided,
            SurfaceProfile::ProjectedDecal,
        );
    }
    let (hint, domain) = scan_chain_domain_and_blend(key, chain);
    match domain {
        ChainDomainHint::MasterDecal => (
            ParentBlendHint::ExplicitOpaque,
            SurfaceProfile::DeferredDecalError,
        ),
        ChainDomainHint::Water => (ParentBlendHint::OpaqueTwoSided, SurfaceProfile::Water),
        ChainDomainHint::ServiceParkTerrain => (
            ParentBlendHint::ExplicitOpaque,
            SurfaceProfile::ServiceParkTerrain,
        ),
        ChainDomainHint::RoadSideTrim => (
            ParentBlendHint::ExplicitOpaque,
            SurfaceProfile::RoadSideTrim,
        ),
        ChainDomainHint::RoadBase => {
            let prof = if chain.textures.contains_key("Trim_TexColor")
                || (chain.textures.contains_key("Layer1_BaseColor")
                    && chain.textures.contains_key("Material1Color"))
            {
                SurfaceProfile::RoadSideTrim
            } else {
                SurfaceProfile::RoadBaseAsphalt
            };
            (ParentBlendHint::ExplicitOpaque, prof)
        }
        ChainDomainHint::None => classify_from_param_fallback(hint, chain),
    }
}

fn classify_from_param_fallback(
    hint: ParentBlendHint,
    chain: &ResolvedMicChain,
) -> (ParentBlendHint, SurfaceProfile) {
    if chain.textures.contains_key("Trim_TexColor")
        || (chain.textures.contains_key("Layer1_BaseColor")
            && chain.textures.contains_key("Material1Color"))
    {
        return (
            ParentBlendHint::ExplicitOpaque,
            SurfaceProfile::RoadSideTrim,
        );
    }
    if chain.textures.contains_key("Base_TexColor")
        || chain.textures.contains_key("Layer1_BaseColor")
    {
        return (
            ParentBlendHint::ExplicitOpaque,
            SurfaceProfile::RoadBaseAsphalt,
        );
    }
    if chain.textures.contains_key("Material1Color")
        && chain.textures.contains_key("Material2Color")
    {
        return (
            ParentBlendHint::ExplicitOpaque,
            SurfaceProfile::ServiceParkTerrain,
        );
    }
    (hint, SurfaceProfile::StandardPbr)
}

/// Build the pending layered decode specification for `ServiceParkTerrain`, `RoadBaseAsphalt`,
/// or `RoadSideTrim` from the merged 3-tier MIC parameter maps.
pub(crate) fn build_layered_spec(
    profile: SurfaceProfile,
    chain: &ResolvedMicChain,
) -> Option<LayeredSpec> {
    match profile {
        SurfaceProfile::ServiceParkTerrain => Some(build_service_park_terrain_spec(chain)),
        SurfaceProfile::RoadBaseAsphalt | SurfaceProfile::RoadSideTrim => {
            Some(build_asphalt_road_spec(profile, chain))
        }
        _ => None,
    }
}

fn tex_path(chain: &ResolvedMicChain, name: &str) -> Option<PathBuf> {
    chain.textures.get(name).and_then(|(p, _)| p.clone())
}

fn scalar_or(chain: &ResolvedMicChain, name: &str, default: f32) -> f32 {
    chain
        .scalars
        .get(name)
        .copied()
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn tex_obj_name(chain: &ResolvedMicChain, name: &str) -> String {
    chain
        .textures
        .get(name)
        .map(|(_, obj)| obj.clone())
        .unwrap_or_default()
}

fn vector_or(chain: &ResolvedMicChain, name: &str, default: [f32; 4]) -> [f32; 4] {
    chain
        .vectors
        .get(name)
        .copied()
        .filter(|v| v.iter().all(|c| c.is_finite()))
        .unwrap_or(default)
}

fn build_service_park_terrain_spec(chain: &ResolvedMicChain) -> LayeredSpec {
    // Official MI_AlsaceServiceParkTerrain default contrasts are [0.5, 1.0, 2.0, 1.0];
    // cooked stages override them (e.g. 0.40 soft blend in #230).
    let default_contrasts = [0.5f32, 1.0, 2.0, 1.0];
    let layers = std::array::from_fn(|i| {
        let n = i + 1;
        let color_slot = format!("Material{n}Color");
        LayeredLayerSpec {
            color_path: tex_path(chain, &color_slot),
            normal_path: tex_path(chain, &format!("Material{n}Normal")),
            packed_path: tex_path(chain, &format!("Material{n}Packed")),
            size_m: scalar_or(chain, &format!("Material{n}Size"), 2.5).clamp(0.15, 100.0),
            normal_intensity: scalar_or(chain, &format!("Material{n}NormalIntensity"), 1.0)
                .clamp(0.0, 3.0),
            blend_contrast: scalar_or(
                chain,
                &format!("Material{n}BlendContrast"),
                default_contrasts[i],
            )
            .clamp(0.10, 4.0),
            expected_present: true,
            source_name: tex_obj_name(chain, &color_slot),
            slot_label: color_slot,
        }
    });

    let fade_length = chain
        .scalars
        .get("Fade Lenght")
        .or_else(|| chain.scalars.get("Fade Length"))
        .copied()
        .filter(|v| v.is_finite())
        .unwrap_or(8_000.0)
        .max(100.0);

    let blending_noise = [
        scalar_or(chain, "BlendingNoiseContrast", 1.8).clamp(0.1, 8.0),
        scalar_or(chain, "BlendingNoiseMultiply", 0.8).clamp(0.0, 2.0),
        scalar_or(chain, "BlendingNoiseTiling1", 0.003).clamp(0.0001, 0.1),
        scalar_or(chain, "BlendingNoiseTiling2", 0.001).clamp(0.0001, 0.1),
    ];

    let albedo_controls = vector_or(chain, "Material1AlbedoControls", [1.0, 1.0, 1.0, 0.0]);
    let mat1_tint = vector_or(chain, "Material1Tint", [1.0, 1.0, 1.0, 1.0]);

    LayeredSpec {
        layers,
        macro_color_path: tex_path(chain, "DetailColorMap"),
        macro_normal_path: tex_path(chain, "MacroNormal"),
        color_luminosity: scalar_or(chain, "Color_Luminosity", 1.0).clamp(0.05, 8.0),
        fade_offset_cm: scalar_or(chain, "Fade Offset", 4_500.0).max(0.0),
        fade_length_cm: fade_length,
        base_tiling: 1.0,
        roughness_remap: [0.0, 1.0, 1.0, 1.0],
        blending_noise,
        albedo_controls,
        secondary_albedo_controls: [1.0, 1.0, 1.0, 0.0],
        secondary_tint: [
            mat1_tint[0].clamp(0.0, 4.0),
            mat1_tint[1].clamp(0.0, 4.0),
            mat1_tint[2].clamp(0.0, 4.0),
            1.0,
        ],
        use_ws_planar_uv: true,
        is_gravel_layered: false,
    }
}

fn is_gravel_layered_chain(chain: &ResolvedMicChain) -> bool {
    chain.textures.contains_key("Layer1_BaseColor")
        || chain.vectors.contains_key("Layer1AlbedoControls")
        || chain.ancestors.iter().any(|(p, o)| {
            let s = format!("{p}/{o}").to_ascii_lowercase();
            s.contains("m_roadsurface_layered")
                || s.contains("gravelroad")
                || s.contains("walesserviceparkroadside")
        })
}

fn road_layer_spec(
    chain: &ResolvedMicChain,
    slots: [&str; 3],
    fallback_slots: Option<[&str; 3]>,
    size_m: f32,
    normal_intensity: f32,
    expected_present: bool,
) -> LayeredLayerSpec {
    let pick = |i: usize| {
        tex_path(chain, slots[i]).or_else(|| fallback_slots.and_then(|fb| tex_path(chain, fb[i])))
    };
    let mut source_name = tex_obj_name(chain, slots[0]);
    if source_name.is_empty()
        && let Some(fb) = fallback_slots
    {
        source_name = tex_obj_name(chain, fb[0]);
    }
    LayeredLayerSpec {
        color_path: pick(0),
        normal_path: pick(1),
        packed_path: pick(2),
        size_m,
        normal_intensity,
        blend_contrast: 0.5,
        expected_present,
        slot_label: slots[0].to_string(),
        source_name,
    }
}

fn build_road_layer_slots(
    profile: SurfaceProfile,
    chain: &ResolvedMicChain,
    is_gravel: bool,
    base_tiling: f32,
) -> [LayeredLayerSpec; 4] {
    let base_nrm = if is_gravel {
        scalar_or(chain, "Layer1NormalIntensity", 1.0).clamp(0.0, 3.0)
    } else {
        scalar_or(chain, "Base_NormalStrength", 1.0).clamp(0.0, 3.0)
    };
    let trim_nrm = if is_gravel {
        scalar_or(chain, "Layer2NormalIntensity", 1.0).clamp(0.0, 3.0)
    } else {
        1.0
    };
    let ext_size_m = scalar_or(chain, "Material1Size", 2.5).clamp(0.15, 100.0);
    let ext_nrm = scalar_or(chain, "Material1NormalIntensity", 1.0).clamp(0.0, 3.0);

    let (p0, fb0, p1, fb1) = if is_gravel {
        (
            ["Layer1_BaseColor", "Layer1_Normal", "Layer1_Packed"],
            ["Base_TexColor", "Base_TexNormal", "Base_TexPacked"],
            ["Layer2_BaseColor", "Layer2_Normal", "Layer2_Packed"],
            ["Trim_TexColor", "Trim_TexNormal", "Trim_TexPacked"],
        )
    } else {
        (
            ["Base_TexColor", "Base_TexNormal", "Base_TexPacked"],
            ["Layer1_BaseColor", "Layer1_Normal", "Layer1_Packed"],
            ["Trim_TexColor", "Trim_TexNormal", "Trim_TexPacked"],
            ["Layer2_BaseColor", "Layer2_Normal", "Layer2_Packed"],
        )
    };

    [
        road_layer_spec(chain, p0, Some(fb0), base_tiling, base_nrm, true),
        road_layer_spec(chain, p1, Some(fb1), 2.0, trim_nrm, false),
        road_layer_spec(
            chain,
            ["Material1Color", "Material1Normal", "Material1Packed"],
            None,
            ext_size_m,
            ext_nrm,
            profile == SurfaceProfile::RoadSideTrim,
        ),
        LayeredLayerSpec {
            color_path: None,
            normal_path: None,
            packed_path: None,
            size_m: 2.5,
            normal_intensity: 1.0,
            blend_contrast: 0.5,
            expected_present: false,
            slot_label: "Unused".to_string(),
            source_name: String::new(),
        },
    ]
}

fn build_asphalt_road_spec(profile: SurfaceProfile, chain: &ResolvedMicChain) -> LayeredSpec {
    let is_gravel = is_gravel_layered_chain(chain);
    let base_tiling = scalar_or(chain, "BaseTiling", 1.0).clamp(0.05, 32.0);
    let roughness_remap = if is_gravel {
        [
            scalar_or(chain, "Layer1RoughnessMin", 0.0).clamp(-1.0, 1.0),
            scalar_or(chain, "Layer1RoughnessMax", 1.0).clamp(0.0, 2.0),
            1.0,
            1.0,
        ]
    } else {
        [
            scalar_or(chain, "Base_RoughnessRemapMin", 0.0).clamp(0.0, 1.0),
            scalar_or(chain, "Base_RoughnessRemapMax", 1.0).clamp(0.0, 2.0),
            scalar_or(chain, "Base_RoughnessPower", 1.0).clamp(0.05, 8.0),
            scalar_or(chain, "Base_RoughnessMultiply", 1.0).clamp(0.05, 4.0),
        ]
    };

    let albedo_controls = if is_gravel {
        vector_or(chain, "Layer1AlbedoControls", [1.0, 1.0, 1.0, 0.0])
    } else {
        vector_or(chain, "Material1AlbedoControls", [1.0, 1.0, 1.0, 0.0])
    };
    let secondary_albedo_controls = if is_gravel {
        vector_or(chain, "Layer2AlbedoControls", [1.0, 1.0, 1.0, 0.0])
    } else {
        [1.0, 1.0, 1.0, 0.0]
    };
    let sec_tint = if is_gravel {
        vector_or(chain, "Layer2Color", [1.0, 1.0, 1.0, 1.0])
    } else {
        vector_or(chain, "Material1Tint", [1.0, 1.0, 1.0, 1.0])
    };

    LayeredSpec {
        layers: build_road_layer_slots(profile, chain, is_gravel, base_tiling),
        macro_color_path: None,
        macro_normal_path: None,
        color_luminosity: 1.0,
        fade_offset_cm: 4_500.0,
        fade_length_cm: 8_000.0,
        base_tiling,
        roughness_remap,
        blending_noise: [1.8, 0.8, 0.003, 0.001],
        albedo_controls,
        secondary_albedo_controls,
        secondary_tint: [
            sec_tint[0].clamp(0.0, 4.0),
            sec_tint[1].clamp(0.0, 4.0),
            sec_tint[2].clamp(0.0, 4.0),
            1.0,
        ],
        use_ws_planar_uv: !is_gravel,
        is_gravel_layered: is_gravel,
    }
}

/// Assemble decoded [`LayeredMaterialData`] from the shared `Arc<DecodedImage>` texture cache,
/// running flat/missing luminance variance checks on `ServiceParkTerrain` layers.
pub(crate) fn finalize_layered_data(
    key: &str,
    profile: SurfaceProfile,
    spec: &LayeredSpec,
    decoded: &HashMap<(PathBuf, bool), Arc<DecodedImage>>,
    warned_layers: &mut HashSet<String>,
) -> LayeredMaterialData {
    let mut layers = std::array::from_fn(|i| {
        let ls = &spec.layers[i];
        let color = ls
            .color_path
            .as_ref()
            .and_then(|p| decoded.get(&(p.clone(), false)).cloned());
        let normal = ls
            .normal_path
            .as_ref()
            .and_then(|p| decoded.get(&(p.clone(), true)).cloned());
        let packed_orm = ls
            .packed_path
            .as_ref()
            .and_then(|p| decoded.get(&(p.clone(), false)).cloned());

        let mut is_missing_or_flat = false;
        if profile == SurfaceProfile::ServiceParkTerrain && ls.expected_present {
            match color.as_ref() {
                None => {
                    is_missing_or_flat = true;
                    let wkey = format!("missing:{}", ls.slot_label);
                    if warned_layers.insert(wkey) {
                        eprintln!(
                            "[stage-preview] WARN terrain layer {} in {} is MISSING on disk",
                            ls.slot_label, key
                        );
                    }
                }
                Some(img) => {
                    let std = compute_image_luma_stddev(&img.rgba);
                    if img.width <= 4 || img.height <= 4 || std < 3.0 / 255.0 {
                        is_missing_or_flat = true;
                        let tag = ls
                            .color_path
                            .as_ref()
                            .map_or_else(|| ls.slot_label.clone(), |p| p.display().to_string());
                        if warned_layers.insert(tag.clone()) {
                            eprintln!(
                                "[stage-preview] WARN terrain layer {} ({}) is FLAT (dim={}x{}, luma_std={:.4})",
                                ls.slot_label, tag, img.width, img.height, std
                            );
                        }
                    }
                }
            }
        }

        LayeredLayerData {
            color,
            normal,
            packed_orm,
            size_m: ls.size_m,
            normal_intensity: ls.normal_intensity,
            blend_contrast: ls.blend_contrast,
            source_name: ls.source_name.clone(),
            is_missing_or_flat,
        }
    });

    // Supply realistic gravel-trim & earthy-verge fallbacks on RoadSideTrim when stock external
    // trim textures live in game .ucas so UV0.U > 0.18 gravel/mud bleed still shows unmistakably.
    if profile == SurfaceProfile::RoadSideTrim {
        if layers[1].color.is_none() {
            layers[1].color = Some(build_procedural_gravel_trim_image());
        }
        if layers[2].color.is_none() {
            layers[2].color = Some(build_procedural_verge_dirt_image());
        }
    }

    LayeredMaterialData {
        layers,
        macro_color: spec
            .macro_color_path
            .as_ref()
            .and_then(|p| decoded.get(&(p.clone(), false)).cloned()),
        macro_normal: spec
            .macro_normal_path
            .as_ref()
            .and_then(|p| decoded.get(&(p.clone(), true)).cloned()),
        color_luminosity: spec.color_luminosity,
        fade_offset_cm: spec.fade_offset_cm,
        fade_length_cm: spec.fade_length_cm,
        base_tiling: spec.base_tiling,
        roughness_remap: spec.roughness_remap,
        blending_noise: spec.blending_noise,
        albedo_controls: spec.albedo_controls,
        secondary_albedo_controls: spec.secondary_albedo_controls,
        secondary_tint: spec.secondary_tint,
        use_ws_planar_uv: spec.use_ws_planar_uv,
        is_gravel_layered: spec.is_gravel_layered,
    }
}

/// Compute normalized `[0..1]` luminance standard deviation across a decoded RGBA8 image.
pub(crate) fn compute_image_luma_stddev(rgba: &[u8]) -> f32 {
    let pixels = rgba.as_chunks::<4>().0;
    if pixels.is_empty() {
        return 0.0;
    }
    let step = (pixels.len() / 4096).max(1);
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut count = 0u64;
    for px in pixels.iter().step_by(step) {
        let l = (0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]))
            / 255.0;
        sum += l;
        sum_sq += l * l;
        count += 1;
    }
    if count == 0 {
        return 0.0;
    }
    let mean = sum / (count as f64);
    let var = (sum_sq / (count as f64) - mean * mean).max(0.0);
    var.sqrt() as f32
}

/// Build an unmistakable UE 5.6 `WorldGridMaterial`-inspired magenta/gray diagnostic checkerboard
/// for any `StaticMeshComponent` illegally binding an `MD_DeferredDecal` (`M_MasterDecals`) material.
pub(crate) fn build_deferred_decal_error_rgba(dim: u32) -> (Vec<u8>, u32, u32) {
    let tile = (dim / 8).max(1);
    let mut out = Vec::with_capacity((dim as usize) * (dim as usize) * 4);
    for y in 0..dim {
        for x in 0..dim {
            let odd = ((x / tile) + (y / tile)) % 2 == 1;
            let c: [u8; 4] = if odd {
                [235, 36, 200, 255]
            } else {
                [92, 92, 102, 255]
            };
            out.extend_from_slice(&c);
        }
    }
    (out, dim, dim)
}

fn build_procedural_gravel_trim_image() -> Arc<DecodedImage> {
    let dim = 64u32;
    let mut rgba = Vec::with_capacity((dim * dim * 4) as usize);
    for y in 0..dim {
        for x in 0..dim {
            let h = hash_2d(x, y, 0x51);
            let pebble = ((h & 0x3F) as f32 / 63.0 - 0.5) * 44.0;
            let r = (124.0 + pebble).clamp(0.0, 255.0) as u8;
            let g = (114.0 + pebble * 0.92).clamp(0.0, 255.0) as u8;
            let b = (96.0 + pebble * 0.85).clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }
    Arc::new(DecodedImage {
        rgba,
        width: dim,
        height: dim,
        is_srgb: true,
    })
}

fn build_procedural_verge_dirt_image() -> Arc<DecodedImage> {
    let dim = 64u32;
    let mut rgba = Vec::with_capacity((dim * dim * 4) as usize);
    for y in 0..dim {
        for x in 0..dim {
            let h = hash_2d(x, y, 0x93);
            let grain = ((h & 0x3F) as f32 / 63.0 - 0.5) * 34.0;
            let r = (102.0 + grain).clamp(0.0, 255.0) as u8;
            let g = (84.0 + grain * 0.88).clamp(0.0, 255.0) as u8;
            let b = (58.0 + grain * 0.72).clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }
    Arc::new(DecodedImage {
        rgba,
        width: dim,
        height: dim,
        is_srgb: true,
    })
}

fn hash_2d(x: u32, y: u32, salt: u8) -> u32 {
    let mut h = 0x811C_9DC5u32;
    for b in [x as u8, y as u8, salt] {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}
