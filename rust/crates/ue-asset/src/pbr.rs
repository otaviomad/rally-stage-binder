use anyhow::{Result, bail};
use std::collections::BTreeMap;

use crate::material::MaterialCloneSpec;

/// Official Supernova ACR 0.7 master material hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AcrMasterMaterial {
    /// Advanced road asphalt shader (`M_AsphaltMaster_Adv`): dual base/variation PBR,
    /// puddle mask, dynamic tyre rubbering, rain wetness, and weather snow.
    AsphaltMasterAdv,
    /// Layered road/gravel surface shader (`M_RoadSurface_Layered`).
    RoadSurfaceLayered,
    /// 9-layer splat terrain shader (`M_TerrainMaster_light`).
    TerrainMasterLight,
    /// Standard opaque prop/structure shader (`M_Simple`).
    SimpleOpaque,
    /// Two-sided alpha-tested prop/fence/foliage card shader (`M_Simple`, masked).
    SimpleMasked,
    /// Weather-reactive snow-enabled prop/structure shader (`M_Simple`, `EnableSnowLayer`).
    SimpleSnow,
    /// Emissive night-lit prop/window/lamp shader (`M_Simple`, emissive).
    SimpleEmissive,
    /// World-space parallax/skid decal shader (`M_MasterDecals_WorldSpace`).
    MasterDecalsWorldSpace,
    /// Water surface shader (`M_Water`).
    Water,
    /// `SpeedTree` foliage shader with wind & snow buildup (`M_SpeedTree`).
    SpeedTree,
    /// Interactive RVT-tinted grass shader (`M_GrassNew`).
    GrassNew,
    /// World Partition distant proxy HLOD shader (`M_TrackHLOD`).
    TrackHlod,
}

/// Canonical texture parameter names expected by each ACR 0.7 master material.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MasterTextureParams {
    pub base_color: &'static str,
    pub normal: &'static str,
    pub orm: &'static str,
    pub detail_normal: Option<&'static str>,
}

impl AcrMasterMaterial {
    /// Exact Unreal master material asset name in official ACR 0.7 packages.
    pub const fn master_name(self) -> &'static str {
        match self {
            Self::AsphaltMasterAdv => "M_AsphaltMaster_Adv",
            Self::RoadSurfaceLayered => "M_RoadSurface_Layered",
            Self::TerrainMasterLight => "M_TerrainMaster_light",
            Self::SimpleOpaque | Self::SimpleMasked | Self::SimpleSnow | Self::SimpleEmissive => {
                "M_Simple"
            }
            Self::MasterDecalsWorldSpace => "M_MasterDecals_WorldSpace",
            Self::Water => "M_Water",
            Self::SpeedTree => "M_SpeedTree",
            Self::GrassNew => "M_GrassNew",
            Self::TrackHlod => "M_TrackHLOD",
        }
    }

    /// Default ACR 0.7 UE package path for this master or shared template parent.
    pub const fn default_parent_path(self) -> &'static str {
        match self {
            Self::AsphaltMasterAdv => {
                "/Game/Environments/RallyShared/Materials/Roads/M_AsphaltMaster_Adv"
            }
            Self::RoadSurfaceLayered => {
                "/Game/Environments/RallyShared/Materials/Roads/M_RoadSurface_Layered"
            }
            Self::TerrainMasterLight => {
                "/Game/Environments/RallyShared/Materials/Terrain/M_TerrainMaster_light"
            }
            Self::SimpleOpaque | Self::SimpleMasked | Self::SimpleSnow | Self::SimpleEmissive => {
                "/Game/Environments/RallyShared/Materials/Simple/M_Simple"
            }
            Self::MasterDecalsWorldSpace => {
                "/Game/Environments/RallyShared/Materials/Decals/M_MasterDecals_WorldSpace"
            }
            Self::Water => "/Game/Environments/RallyShared/Materials/Water/M_Water",
            Self::SpeedTree => "/Game/Environments/RallyShared/Materials/Foliage/M_SpeedTree",
            Self::GrassNew => "/Game/Environments/RallyShared/Materials/Foliage/M_GrassNew",
            Self::TrackHlod => "/Game/Environments/RallyShared/HLODLayers/MI_TrackHLOD",
        }
    }

    /// Official ACR 0.7 texture parameter names for `_B`, `_N`, `_L` (ORM), and optional detail normal.
    pub const fn texture_param_names(self) -> MasterTextureParams {
        match self {
            Self::AsphaltMasterAdv | Self::RoadSurfaceLayered => MasterTextureParams {
                base_color: "Base_TexColor",
                normal: "Base_TexNormal",
                orm: "Base_TexPacked",
                detail_normal: Some("Detail_TexNormal"),
            },
            Self::TerrainMasterLight => MasterTextureParams {
                base_color: "Color",
                normal: "Normal",
                orm: "Packed",
                detail_normal: None,
            },
            Self::SimpleOpaque | Self::SimpleMasked | Self::SimpleSnow | Self::SimpleEmissive => {
                MasterTextureParams {
                    base_color: "Simple_BaseColor_Texture",
                    normal: "Simple_Normal_Texture",
                    orm: "Simple_OcclRoughMet_Texture",
                    detail_normal: Some("Simple_Normal_Texture_Detail"),
                }
            }
            Self::MasterDecalsWorldSpace => MasterTextureParams {
                base_color: "BaseColor",
                normal: "Normal",
                orm: "ORM",
                detail_normal: None,
            },
            Self::Water | Self::SpeedTree | Self::GrassNew | Self::TrackHlod => {
                MasterTextureParams {
                    base_color: "BaseColor",
                    normal: "Normal",
                    orm: "Packed",
                    detail_normal: None,
                }
            }
        }
    }

    /// True if this master supports dynamic rain wetness and puddles.
    pub const fn supports_dynamic_wetness(self) -> bool {
        matches!(
            self,
            Self::AsphaltMasterAdv | Self::RoadSurfaceLayered | Self::TerrainMasterLight
        )
    }

    /// True if this master participates in dynamic weather snow buildup (`EnableSnowLayer`).
    pub const fn supports_snow_layer(self) -> bool {
        matches!(
            self,
            Self::AsphaltMasterAdv
                | Self::RoadSurfaceLayered
                | Self::TerrainMasterLight
                | Self::SimpleSnow
                | Self::SpeedTree
                | Self::GrassNew
        )
    }

    /// True if this master uses alpha-test opacity masking.
    pub const fn is_masked(self) -> bool {
        matches!(self, Self::SimpleMasked | Self::SpeedTree | Self::GrassNew)
    }

    /// True if this master renders two-sided geometry.
    pub const fn is_two_sided(self) -> bool {
        matches!(self, Self::SimpleMasked | Self::SpeedTree | Self::GrassNew)
    }

    /// True if this master is an `M_Simple` variant accepting `Simple_Use_*_Texture` switches.
    pub const fn uses_simple_orm_switches(self) -> bool {
        matches!(
            self,
            Self::SimpleOpaque | Self::SimpleMasked | Self::SimpleSnow | Self::SimpleEmissive
        )
    }
}

/// Optional explicit domain override when classifying a WRCG `.PMA`/`.PRM` material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MaterialDomainHint {
    #[default]
    Auto,
    RoadAsphalt,
    RoadGravel,
    Terrain,
    Decal,
    Water,
    Tree,
    Grass,
    Hlod,
    Prop,
}

/// Semantic hints extracted from a WRCG `.PMA` / `.PRM` shader definition.
#[derive(Debug, Clone, Copy, Default)]
pub struct WrcgMaterialHints<'a> {
    pub material_name: &'a str,
    pub effect: &'a str,
    pub domain: MaterialDomainHint,
    pub alpha_tested: bool,
    pub emissive: bool,
    pub snow_enabled: bool,
}

/// Classify a WRCG `.PMA` / `.PRM` material into the appropriate official ACR 0.7 master material.
pub fn classify_wrcg_material(hints: &WrcgMaterialHints<'_>) -> AcrMasterMaterial {
    match hints.domain {
        MaterialDomainHint::RoadAsphalt => return AcrMasterMaterial::AsphaltMasterAdv,
        MaterialDomainHint::RoadGravel => return AcrMasterMaterial::RoadSurfaceLayered,
        MaterialDomainHint::Terrain => return AcrMasterMaterial::TerrainMasterLight,
        MaterialDomainHint::Decal => return AcrMasterMaterial::MasterDecalsWorldSpace,
        MaterialDomainHint::Water => return AcrMasterMaterial::Water,
        MaterialDomainHint::Tree => return AcrMasterMaterial::SpeedTree,
        MaterialDomainHint::Grass => return AcrMasterMaterial::GrassNew,
        MaterialDomainHint::Hlod => return AcrMasterMaterial::TrackHlod,
        MaterialDomainHint::Prop => return classify_simple_variant(hints),
        MaterialDomainHint::Auto => {}
    }

    let name_tokens = tokenize_identifier(hints.material_name);
    let eff_tokens = tokenize_identifier(hints.effect);

    if has_token(&name_tokens, &["hlod", "trackhlod"]) || has_token(&eff_tokens, &["hlod"]) {
        return AcrMasterMaterial::TrackHlod;
    }
    if has_token(&name_tokens, &["water", "river", "lake", "pond"])
        || has_token(&eff_tokens, &["water"])
    {
        return AcrMasterMaterial::Water;
    }
    if has_token(
        &name_tokens,
        &["decal", "decals", "skid", "tiremark", "tyremark", "patch"],
    ) || has_token(&eff_tokens, &["decal", "decals"])
    {
        return AcrMasterMaterial::MasterDecalsWorldSpace;
    }
    if has_token(&name_tokens, &["terrain", "landscape", "splat"])
        || has_token(&eff_tokens, &["terrain", "splat"])
    {
        return AcrMasterMaterial::TerrainMasterLight;
    }
    if has_token(&name_tokens, &["grass", "groundcover", "meadow", "clover"])
        || has_token(&eff_tokens, &["grass"])
    {
        return AcrMasterMaterial::GrassNew;
    }
    if has_token(
        &name_tokens,
        &[
            "speedtree",
            "tree",
            "trees",
            "pine",
            "blackpine",
            "birch",
            "silverbirch",
            "spruce",
            "oak",
            "foliage",
            "leaf",
            "leaves",
            "bark",
            "bush",
            "hedge",
        ],
    ) || has_token(&eff_tokens, &["foliage", "vegetation", "tree", "leaf"])
    {
        return AcrMasterMaterial::SpeedTree;
    }
    if has_token(&name_tokens, &["asphalt", "tarmac", "bitumen", "paved"])
        || has_token(&eff_tokens, &["asphalt", "tarmac"])
    {
        return AcrMasterMaterial::AsphaltMasterAdv;
    }
    if has_token(&name_tokens, &["gravel", "dirt", "mud", "road"])
        || has_token(&eff_tokens, &["road", "gravel"])
    {
        return AcrMasterMaterial::RoadSurfaceLayered;
    }

    classify_simple_variant(hints)
}

const fn classify_simple_variant(hints: &WrcgMaterialHints<'_>) -> AcrMasterMaterial {
    if hints.emissive {
        AcrMasterMaterial::SimpleEmissive
    } else if hints.alpha_tested {
        AcrMasterMaterial::SimpleMasked
    } else if hints.snow_enabled {
        AcrMasterMaterial::SimpleSnow
    } else {
        AcrMasterMaterial::SimpleOpaque
    }
}

/// Split an identifier (`PascalCase`, `camelCase`, `snake_case`, paths) into lowercase tokens so
/// substrings like `"pine"` inside `"AlpineRoof"` do not cause false positives.
fn tokenize_identifier(input: &str) -> Vec<String> {
    let chars: Vec<char> = input.chars().collect();
    let mut tokens = Vec::new();
    let mut current = String::new();

    for (i, &ch) in chars.iter().enumerate() {
        if !ch.is_ascii_alphanumeric() {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            continue;
        }
        let prev_is_lower = i > 0 && chars[i - 1].is_ascii_lowercase();
        let next_is_lower = i + 1 < chars.len() && chars[i + 1].is_ascii_lowercase();
        let prev_is_upper = i > 0 && chars[i - 1].is_ascii_uppercase();
        if ch.is_ascii_uppercase()
            && !current.is_empty()
            && (prev_is_lower || (prev_is_upper && next_is_lower))
        {
            tokens.push(std::mem::take(&mut current));
        }
        current.push(ch.to_ascii_lowercase());
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn has_token(tokens: &[String], needles: &[&str]) -> bool {
    tokens
        .iter()
        .any(|tok| needles.iter().any(|needle| tok == needle))
}

/// Physical surface category used to calibrate WRCG `_IOR` -> ACR 0.7 Linear ORM `_L` transcoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurfaceClass {
    Asphalt,
    Gravel,
    Snow,
    Foliage,
    Metal,
    Wood,
    Stone,
}

/// Per-surface calibration curve converting WRCG `_IOR` channels into ACR 0.7 Linear ORM `_L`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceCalibration {
    /// Minimum physically plausible roughness `[0.0, 1.0]`.
    pub roughness_min: f32,
    /// Maximum physically plausible roughness `[0.0, 1.0]`.
    pub roughness_max: f32,
    /// Multiplicative roughness adjustment before clamping.
    pub roughness_scale: f32,
    /// Additive roughness bias before clamping.
    pub roughness_bias: f32,
    /// Minimum AO floor `[0.0, 1.0]` preventing crushed blacks in UE5 skylight.
    pub ao_floor: f32,
    /// Blend strength of source AO against white (`1.0`).
    pub ao_strength: f32,
    /// Metallic multiplier (`1.0` for metals, `0.0` for pure dielectrics).
    pub metallic_scale: f32,
    /// Threshold below which noisy dielectric metallic readings clamp to `0.0`.
    pub metallic_threshold: f32,
}

impl SurfaceClass {
    /// Return the physically calibrated ORM parameters for this surface class.
    pub const fn calibration(self) -> SurfaceCalibration {
        match self {
            Self::Asphalt => SurfaceCalibration {
                roughness_min: 0.35,
                roughness_max: 0.88,
                roughness_scale: 0.95,
                roughness_bias: 0.04,
                ao_floor: 0.25,
                ao_strength: 0.85,
                metallic_scale: 0.0,
                metallic_threshold: 1.0,
            },
            Self::Gravel => SurfaceCalibration {
                roughness_min: 0.65,
                roughness_max: 0.96,
                roughness_scale: 0.90,
                roughness_bias: 0.12,
                ao_floor: 0.22,
                ao_strength: 0.90,
                metallic_scale: 0.0,
                metallic_threshold: 1.0,
            },
            Self::Snow => SurfaceCalibration {
                roughness_min: 0.25,
                roughness_max: 0.78,
                roughness_scale: 0.85,
                roughness_bias: 0.05,
                ao_floor: 0.35,
                ao_strength: 0.75,
                metallic_scale: 0.0,
                metallic_threshold: 1.0,
            },
            Self::Foliage => SurfaceCalibration {
                roughness_min: 0.48,
                roughness_max: 0.90,
                roughness_scale: 0.90,
                roughness_bias: 0.08,
                ao_floor: 0.30,
                ao_strength: 0.80,
                metallic_scale: 0.0,
                metallic_threshold: 1.0,
            },
            Self::Metal => SurfaceCalibration {
                roughness_min: 0.12,
                roughness_max: 0.65,
                roughness_scale: 0.95,
                roughness_bias: 0.0,
                ao_floor: 0.20,
                ao_strength: 0.90,
                metallic_scale: 1.0,
                metallic_threshold: 0.05,
            },
            Self::Wood => SurfaceCalibration {
                roughness_min: 0.55,
                roughness_max: 0.92,
                roughness_scale: 0.92,
                roughness_bias: 0.08,
                ao_floor: 0.22,
                ao_strength: 0.85,
                metallic_scale: 0.0,
                metallic_threshold: 1.0,
            },
            Self::Stone => SurfaceCalibration {
                roughness_min: 0.58,
                roughness_max: 0.95,
                roughness_scale: 0.92,
                roughness_bias: 0.10,
                ao_floor: 0.20,
                ao_strength: 0.90,
                metallic_scale: 0.0,
                metallic_threshold: 1.0,
            },
        }
    }

    /// Infer a `SurfaceClass` from WRCG material and effect names.
    pub fn classify(material_name: &str, effect: &str) -> Self {
        let name_tokens = tokenize_identifier(material_name);
        let eff_tokens = tokenize_identifier(effect);

        if has_token(&name_tokens, &["snow", "ice", "frost", "glacier"])
            || has_token(&eff_tokens, &["snow"])
        {
            Self::Snow
        } else if has_token(
            &name_tokens,
            &[
                "metal",
                "steel",
                "iron",
                "alum",
                "aluminum",
                "chrome",
                "guardrail",
                "armco",
                "sign",
                "pole",
                "lamp",
            ],
        ) || has_token(&eff_tokens, &["metal"])
        {
            Self::Metal
        } else if has_token(
            &name_tokens,
            &[
                "foliage",
                "grass",
                "tree",
                "leaf",
                "leaves",
                "bush",
                "hedge",
                "pine",
                "blackpine",
                "birch",
                "silverbirch",
                "moss",
            ],
        ) || has_token(&eff_tokens, &["foliage", "grass", "vegetation"])
        {
            Self::Foliage
        } else if has_token(&name_tokens, &["asphalt", "tarmac", "bitumen", "paved"])
            || has_token(&eff_tokens, &["asphalt", "tarmac"])
        {
            Self::Asphalt
        } else if has_token(
            &name_tokens,
            &["gravel", "dirt", "mud", "sand", "earth", "soil"],
        ) || has_token(&eff_tokens, &["gravel", "dirt"])
        {
            Self::Gravel
        } else if has_token(
            &name_tokens,
            &["wood", "timber", "plank", "log", "bark", "crate"],
        ) || has_token(&eff_tokens, &["wood"])
        {
            Self::Wood
        } else {
            Self::Stone
        }
    }
}

/// Source channel layout for Kylotonn / WRCG `_IOR` (`StructureMap`) textures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IorChannelLayout {
    /// Standard KT Engine `_IOR` / `StructureMap`:
    /// `R = Smoothness/Gloss` (`roughness = 1 - R`), `G = Metallic`, `B = Ambient Occlusion`.
    #[default]
    KtGlossMetalAo,
    /// Direct roughness variant: `R = Roughness`, `G = Metallic`, `B = Ambient Occlusion`.
    RoughnessMetalAo,
}

/// Transcode a WRCG `_IOR` (`StructureMap`) RGBA8 buffer in memory into ACR 0.7 Linear ORM `_L`
/// RGBA8 (`R = Ambient Occlusion`, `G = Roughness`, `B = Metallic`, `A = 255`) using the standard
/// KT Engine gloss/metal/AO layout and per-surface physical calibration.
pub fn transcode_ior_to_orm_rgba(ior_rgba: &[u8], surface: SurfaceClass) -> Result<Vec<u8>> {
    transcode_ior_to_orm_rgba_with_layout(ior_rgba, surface, IorChannelLayout::KtGlossMetalAo)
}

/// Transcode a WRCG `_IOR` RGBA8 buffer into ACR 0.7 Linear ORM `_L` (`R = AO`, `G = Roughness`,
/// `B = Metallic`, `A = 255`) with an explicit source [`IorChannelLayout`].
pub fn transcode_ior_to_orm_rgba_with_layout(
    ior_rgba: &[u8],
    surface: SurfaceClass,
    layout: IorChannelLayout,
) -> Result<Vec<u8>> {
    if !ior_rgba.len().is_multiple_of(4) {
        bail!(
            "IOR RGBA buffer length {} is not a multiple of 4",
            ior_rgba.len()
        );
    }

    let cal = surface.calibration();
    let mut out = Vec::with_capacity(ior_rgba.len());

    for px in ior_rgba.as_chunks::<4>().0 {
        let src_r = f32::from(px[0]) / 255.0;
        let src_g = f32::from(px[1]) / 255.0;
        let src_b = f32::from(px[2]) / 255.0;

        let raw_roughness = match layout {
            IorChannelLayout::KtGlossMetalAo => 1.0 - src_r,
            IorChannelLayout::RoughnessMetalAo => src_r,
        };

        let ao = (1.0 - cal.ao_strength * (1.0 - src_b)).clamp(cal.ao_floor, 1.0);
        let roughness = (raw_roughness * cal.roughness_scale + cal.roughness_bias)
            .clamp(cal.roughness_min, cal.roughness_max);
        let metallic = if src_g < cal.metallic_threshold {
            0.0
        } else {
            (src_g * cal.metallic_scale).clamp(0.0, 1.0)
        };

        out.push(f32_to_unorm8(ao));
        out.push(f32_to_unorm8(roughness));
        out.push(f32_to_unorm8(metallic));
        out.push(255u8);
    }

    Ok(out)
}

/// Normalize a tangent-space normal map's `(R, G)` channels for UE5 `_N` (BC5 / RGBA8),
/// applying optional Y-handedness inversion (`flip_y = true` converts between DirectX Y-down
/// and OpenGL Y-up), clamping `(nx, ny)` to the unit disk, and reconstructing unit-length
/// tangent-space `Z` (`B`) matching UE5's `MF_DeriveNormalBChannel`.
pub fn normalize_tangent_normal_rg(r: u8, g: u8, flip_y: bool) -> [u8; 3] {
    let mut nx = (f32::from(r) / 255.0) * 2.0 - 1.0;
    let ny_raw = (f32::from(g) / 255.0) * 2.0 - 1.0;
    let mut ny = if flip_y { -ny_raw } else { ny_raw };

    let xy_len_sq = nx * nx + ny * ny;
    if xy_len_sq > 1.0 {
        let inv_len = xy_len_sq.sqrt().recip();
        nx *= inv_len;
        ny *= inv_len;
    }
    let nz = (1.0 - (nx * nx + ny * ny)).max(0.0).sqrt();

    [
        f32_to_unorm8(nx * 0.5 + 0.5),
        f32_to_unorm8(ny * 0.5 + 0.5),
        f32_to_unorm8(nz * 0.5 + 0.5),
    ]
}

/// Apply [`normalize_tangent_normal_rg`] across an entire RGBA8 normal-map buffer in place,
/// preserving alpha (`A = 255`).
pub fn normalize_tangent_normal_buffer_rgba(rgba: &mut [u8], flip_y: bool) -> Result<()> {
    if !rgba.len().is_multiple_of(4) {
        bail!(
            "Normal RGBA buffer length {} is not a multiple of 4",
            rgba.len()
        );
    }
    for px in rgba.as_chunks_mut::<4>().0 {
        let [nr, ng, nb] = normalize_tangent_normal_rg(px[0], px[1], flip_y);
        px[0] = nr;
        px[1] = ng;
        px[2] = nb;
        px[3] = 255;
    }
    Ok(())
}

/// Texture asset reference `(package_path, object_name)` for PBR material compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureAssetRef {
    pub package_path: String,
    pub object_name: String,
}

impl TextureAssetRef {
    pub fn new(package_path: impl Into<String>, object_name: impl Into<String>) -> Self {
        Self {
            package_path: package_path.into(),
            object_name: object_name.into(),
        }
    }
}

/// High-level semantic PBR material builder that emits a UE 5.6 [`MaterialCloneSpec`]
/// wired to official ACR 0.7 master texture slots (`_B`, `_N`, `_L`), static switches
/// (`Simple_Use_Occlusion_Texture`, `Simple_Use_Roughness_Texture`, `Simple_Use_Metallic_Texture`),
/// and optional scalar/vector overrides.
#[derive(Debug, Clone)]
pub struct PbrMaterialBuilder {
    pub master: AcrMasterMaterial,
    pub surface: SurfaceClass,
    pub target_package_path: String,
    pub target_object_name: String,
    pub base_color_b: Option<TextureAssetRef>,
    pub normal_n: Option<TextureAssetRef>,
    pub orm_l: Option<TextureAssetRef>,
    pub detail_normal: Option<TextureAssetRef>,
    pub use_occlusion_texture: bool,
    pub use_roughness_texture: bool,
    pub use_metallic_texture: bool,
    pub scalar_overrides: BTreeMap<String, f32>,
    pub vector_overrides: BTreeMap<String, [f32; 4]>,
    pub extra_switches: BTreeMap<String, bool>,
}

impl PbrMaterialBuilder {
    pub fn new(
        master: AcrMasterMaterial,
        surface: SurfaceClass,
        target_package_path: impl Into<String>,
        target_object_name: impl Into<String>,
    ) -> Self {
        Self {
            master,
            surface,
            target_package_path: target_package_path.into(),
            target_object_name: target_object_name.into(),
            base_color_b: None,
            normal_n: None,
            orm_l: None,
            detail_normal: None,
            use_occlusion_texture: false,
            use_roughness_texture: false,
            use_metallic_texture: false,
            scalar_overrides: BTreeMap::new(),
            vector_overrides: BTreeMap::new(),
            extra_switches: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn with_base_color(mut self, tex: TextureAssetRef) -> Self {
        self.base_color_b = Some(tex);
        self
    }

    #[must_use]
    pub fn with_normal(mut self, tex: TextureAssetRef) -> Self {
        self.normal_n = Some(tex);
        self
    }

    /// Bind a Linear ORM `_L` (`R=AO, G=Roughness, B=Metallic`) texture and automatically enable
    /// `Simple_Use_Occlusion_Texture`, `Simple_Use_Roughness_Texture`, and (for metallic surfaces
    /// or when explicitly requested) `Simple_Use_Metallic_Texture`.
    #[must_use]
    pub fn with_orm(mut self, tex: TextureAssetRef) -> Self {
        self.orm_l = Some(tex);
        self.use_occlusion_texture = true;
        self.use_roughness_texture = true;
        self.use_metallic_texture = self.surface == SurfaceClass::Metal;
        self
    }

    /// Explicitly override the three `M_Simple` ORM channel switches.
    #[must_use]
    pub fn with_orm_switches(mut self, occlusion: bool, roughness: bool, metallic: bool) -> Self {
        self.use_occlusion_texture = occlusion;
        self.use_roughness_texture = roughness;
        self.use_metallic_texture = metallic;
        self
    }

    #[must_use]
    pub fn with_detail_normal(mut self, tex: TextureAssetRef, tiling: f32, strength: f32) -> Self {
        self.detail_normal = Some(tex);
        self.scalar_overrides
            .insert("DetailNormalTiling".to_string(), tiling);
        self.scalar_overrides
            .insert("DetailNormalStrength".to_string(), strength);
        self
    }

    #[must_use]
    pub fn with_scalar(mut self, name: impl Into<String>, value: f32) -> Self {
        self.scalar_overrides.insert(name.into(), value);
        self
    }

    #[must_use]
    pub fn with_vector(mut self, name: impl Into<String>, rgba: [f32; 4]) -> Self {
        self.vector_overrides.insert(name.into(), rgba);
        self
    }

    #[must_use]
    pub fn with_switch(mut self, name: impl Into<String>, enabled: bool) -> Self {
        self.extra_switches.insert(name.into(), enabled);
        self
    }

    /// Compile this semantic PBR description into a binary-cloner [`MaterialCloneSpec`].
    pub fn build_clone_spec(&self) -> Result<MaterialCloneSpec> {
        if self.target_package_path.is_empty() || self.target_object_name.is_empty() {
            bail!("PbrMaterialBuilder requires non-empty target package path and object name");
        }

        let params = self.master.texture_param_names();
        let mut spec = MaterialCloneSpec {
            target_package_path: self.target_package_path.clone(),
            target_object_name: self.target_object_name.clone(),
            scalar_overrides: self.scalar_overrides.clone(),
            vector_overrides: self.vector_overrides.clone(),
            static_switch_overrides: self.extra_switches.clone(),
            ..Default::default()
        };

        if let Some(ref b) = self.base_color_b {
            spec.texture_overrides.insert(
                params.base_color.to_string(),
                (b.package_path.clone(), b.object_name.clone()),
            );
        }
        if let Some(ref n) = self.normal_n {
            spec.texture_overrides.insert(
                params.normal.to_string(),
                (n.package_path.clone(), n.object_name.clone()),
            );
        }
        if let Some(ref l) = self.orm_l {
            spec.texture_overrides.insert(
                params.orm.to_string(),
                (l.package_path.clone(), l.object_name.clone()),
            );
        }
        if let (Some(detail_param), Some(detail_tex)) = (params.detail_normal, &self.detail_normal)
        {
            spec.texture_overrides.insert(
                detail_param.to_string(),
                (
                    detail_tex.package_path.clone(),
                    detail_tex.object_name.clone(),
                ),
            );
        }

        if self.master.uses_simple_orm_switches() {
            spec.static_switch_overrides.insert(
                "Simple_Use_Occlusion_Texture".to_string(),
                self.use_occlusion_texture,
            );
            spec.static_switch_overrides.insert(
                "Simple_Use_Roughness_Texture".to_string(),
                self.use_roughness_texture,
            );
            spec.static_switch_overrides.insert(
                "Simple_Use_Metallic_Texture".to_string(),
                self.use_metallic_texture,
            );
        }
        if self.master.supports_snow_layer() {
            spec.static_switch_overrides
                .entry("EnableSnowLayer".to_string())
                .or_insert(true);
        }
        if self.master.supports_dynamic_wetness() {
            spec.static_switch_overrides
                .entry("Wet_Enabled".to_string())
                .or_insert(true);
        }
        if self.master == AcrMasterMaterial::GrassNew {
            spec.static_switch_overrides
                .entry("UseRVTBaseColor".to_string())
                .or_insert(true);
            spec.static_switch_overrides
                .entry("InteractiveGrass - Enabled".to_string())
                .or_insert(true);
        }
        if self.master == AcrMasterMaterial::TrackHlod {
            spec.static_switch_overrides
                .entry("Fuzzy Effect".to_string())
                .or_insert(true);
            spec.scalar_overrides
                .entry("Fuzzy - Distance Fade".to_string())
                .or_insert(22_000.0);
        }

        Ok(spec)
    }
}

fn f32_to_unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_routes_every_official_acr07_master_family() {
        let auto = |material_name, effect| WrcgMaterialHints {
            material_name,
            effect,
            ..Default::default()
        };
        let cases = [
            (
                auto("MAT_Asphalt_MainRoad", "RoadAsphalt"),
                AcrMasterMaterial::AsphaltMasterAdv,
                "M_AsphaltMaster_Adv",
            ),
            (
                auto("MAT_Gravel_Stage01", "RoadLayered"),
                AcrMasterMaterial::RoadSurfaceLayered,
                "M_RoadSurface_Layered",
            ),
            (
                auto("Terrain_Tile_0y0", "TerrainSplat"),
                AcrMasterMaterial::TerrainMasterLight,
                "M_TerrainMaster_light",
            ),
            (
                auto("StoneWall_A", "StandardProp"),
                AcrMasterMaterial::SimpleOpaque,
                "M_Simple",
            ),
            (
                WrcgMaterialHints {
                    alpha_tested: true,
                    ..auto("MetalFenceNet", "StandardProp")
                },
                AcrMasterMaterial::SimpleMasked,
                "M_Simple",
            ),
            (
                WrcgMaterialHints {
                    snow_enabled: true,
                    ..auto("AlpineRoof", "StandardProp")
                },
                AcrMasterMaterial::SimpleSnow,
                "M_Simple",
            ),
            (
                WrcgMaterialHints {
                    emissive: true,
                    ..auto("VillageWindowNight", "StandardProp")
                },
                AcrMasterMaterial::SimpleEmissive,
                "M_Simple",
            ),
            (
                auto("Asphalt_Decal_Skid01", "WorldDecal"),
                AcrMasterMaterial::MasterDecalsWorldSpace,
                "M_MasterDecals_WorldSpace",
            ),
            (
                auto("MountainRiver_Surface", "WaterShader"),
                AcrMasterMaterial::Water,
                "M_Water",
            ),
            (
                auto("NorwaySpruce_Bark", "TreeFoliage"),
                AcrMasterMaterial::SpeedTree,
                "M_SpeedTree",
            ),
            (
                auto("WildGrass_Meadow", "GrassBlade"),
                AcrMasterMaterial::GrassNew,
                "M_GrassNew",
            ),
            (
                auto("TrackHLOD_Cell_0_0", "HLODProxy"),
                AcrMasterMaterial::TrackHlod,
                "M_TrackHLOD",
            ),
        ];

        for (hints, expected_variant, expected_master_name) in cases {
            let actual = classify_wrcg_material(&hints);
            assert_eq!(actual, expected_variant);
            assert_eq!(actual.master_name(), expected_master_name);
        }
    }

    #[test]
    fn ior_to_orm_channel_mapping_roughness_bounds_and_metallic_preservation() {
        // Test across all surface classes with extreme gloss (0 & 255), metallic (0 & 230), AO (0 & 255)
        let input = [
            // px0: gloss=255 (mirror smooth -> raw rough 0.0), metal=230, ao=0
            255u8, 230, 0, 255,
            // px1: gloss=0 (fully rough -> raw rough 1.0), metal=128, ao=255
            0, 128, 255, 255,
            // px2: gloss=128 (mid smooth -> raw rough ~0.5), metal=10 (noise), ao=128
            128, 10, 128, 255,
        ];

        for surface in [
            SurfaceClass::Asphalt,
            SurfaceClass::Gravel,
            SurfaceClass::Snow,
            SurfaceClass::Foliage,
            SurfaceClass::Metal,
            SurfaceClass::Wood,
            SurfaceClass::Stone,
        ] {
            let cal = surface.calibration();
            let orm = transcode_ior_to_orm_rgba(&input, surface).unwrap();
            assert_eq!(orm.len(), input.len());

            for px in orm.as_chunks::<4>().0 {
                let ao = f32::from(px[0]) / 255.0;
                let rough = f32::from(px[1]) / 255.0;
                let metal = f32::from(px[2]) / 255.0;
                let alpha = px[3];

                assert_eq!(alpha, 255);
                assert!(
                    ao >= cal.ao_floor - (1.0 / 255.0) && ao <= 1.0,
                    "{surface:?} AO {ao} out of [{}, 1.0]",
                    cal.ao_floor
                );
                assert!(
                    rough >= cal.roughness_min - (1.0 / 255.0)
                        && rough <= cal.roughness_max + (1.0 / 255.0),
                    "{surface:?} roughness {rough} out of [{}, {}]",
                    cal.roughness_min,
                    cal.roughness_max
                );
                if surface == SurfaceClass::Metal {
                    assert!(metal <= 1.0);
                } else {
                    assert_eq!(px[2], 0, "{surface:?} dielectric must clamp metallic to 0");
                }
            }

            // Monotonicity: px1 (gloss=0 -> rough) must be rougher than or equal to px0 (gloss=255 -> smooth),
            // and px1 (ao=255) must have higher AO than px0 (ao=0).
            assert!(orm[5] >= orm[1], "{surface:?} roughness inversion violated");
            assert!(orm[4] > orm[0], "{surface:?} AO monotonicity violated");
        }

        // Verify Metal preserves strong metallic signal (230 -> 230) and suppresses sub-threshold noise (10 -> 0)
        let metal_orm = transcode_ior_to_orm_rgba(&input, SurfaceClass::Metal).unwrap();
        assert_eq!(metal_orm[2], 230, "Metal pixel metallic must be preserved");
        assert_eq!(metal_orm[6], 128, "Mid-metallic value must be preserved");
        assert_eq!(
            metal_orm[10], 0,
            "Sub-threshold metallic noise (10/255 < 0.05) must clamp to 0"
        );

        // Verify RoughnessMetalAo layout reverses gloss inversion
        let direct_orm = transcode_ior_to_orm_rgba_with_layout(
            &[255, 200, 255, 255, 0, 200, 255, 255],
            SurfaceClass::Metal,
            IorChannelLayout::RoughnessMetalAo,
        )
        .unwrap();
        assert!(direct_orm[1] > direct_orm[5]);
        assert!(transcode_ior_to_orm_rgba(&[0, 0, 0], SurfaceClass::Asphalt).is_err());
    }

    #[test]
    fn tangent_normal_flip_y_and_z_reconstruction_are_unit_length() {
        // Flat normal (128, 128) -> Z near 1.0 (255)
        let flat = normalize_tangent_normal_rg(128, 128, false);
        assert_eq!(flat[2], 255);

        // Tilted normal with Y flip: DirectX green=64 (-0.5) -> OpenGL/UE green=191 (+0.5)
        let dx_to_ue = normalize_tangent_normal_rg(128, 64, true);
        let unchanged = normalize_tangent_normal_rg(128, 64, false);
        assert_eq!(dx_to_ue[0], unchanged[0]);
        assert_eq!(dx_to_ue[1], 191);
        assert_eq!(dx_to_ue[2], unchanged[2]);

        // Verify unit length across interior and out-of-disk corner inputs (255, 255)
        for &(r, g) in &[(128, 128), (192, 128), (64, 192), (255, 255), (0, 0)] {
            let [nr, ng, nb] = normalize_tangent_normal_rg(r, g, true);
            let nx = (f32::from(nr) / 255.0) * 2.0 - 1.0;
            let ny = (f32::from(ng) / 255.0) * 2.0 - 1.0;
            let nz = (f32::from(nb) / 255.0) * 2.0 - 1.0;
            assert!(nz >= -1e-3, "tangent Z must stay in upper hemisphere");
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!(
                (len - 1.0).abs() < 0.02,
                "reconstructed normal ({nx}, {ny}, {nz}) len={len} not unit length for ({r}, {g})"
            );
        }

        let mut buf = vec![128, 64, 0, 0, 255, 255, 0, 12];
        normalize_tangent_normal_buffer_rgba(&mut buf, true).unwrap();
        assert_eq!(buf[1], 191);
        assert_eq!(buf[3], 255);
        assert_eq!(buf[7], 255);
        assert!(normalize_tangent_normal_buffer_rgba(&mut [0, 0, 0], true).is_err());
    }

    #[test]
    fn pbr_material_builder_wires_simple_master_textures_and_switches() {
        let simple_spec = PbrMaterialBuilder::new(
            AcrMasterMaterial::SimpleSnow,
            SurfaceClass::Metal,
            "/Game/Environments/Stage/Materials/MI_Guardrail",
            "MI_Guardrail",
        )
        .with_base_color(TextureAssetRef::new(
            "/Game/Environments/Stage/Textures/T_Guardrail_B",
            "T_Guardrail_B",
        ))
        .with_normal(TextureAssetRef::new(
            "/Game/Environments/Stage/Textures/T_Guardrail_N",
            "T_Guardrail_N",
        ))
        .with_orm(TextureAssetRef::new(
            "/Game/Environments/Stage/Textures/T_Guardrail_L",
            "T_Guardrail_L",
        ))
        .with_detail_normal(
            TextureAssetRef::new(
                "/Game/Environments/RallyShared/Textures/T_MetalMicro_N",
                "T_MetalMicro_N",
            ),
            8.0,
            0.35,
        )
        .build_clone_spec()
        .unwrap();

        assert_eq!(
            simple_spec
                .texture_overrides
                .get("Simple_BaseColor_Texture")
                .map(|(_, o)| o.as_str()),
            Some("T_Guardrail_B")
        );
        assert_eq!(
            simple_spec
                .texture_overrides
                .get("Simple_Normal_Texture")
                .map(|(_, o)| o.as_str()),
            Some("T_Guardrail_N")
        );
        assert_eq!(
            simple_spec
                .texture_overrides
                .get("Simple_OcclRoughMet_Texture")
                .map(|(_, o)| o.as_str()),
            Some("T_Guardrail_L")
        );
        assert_eq!(
            simple_spec
                .texture_overrides
                .get("Simple_Normal_Texture_Detail")
                .map(|(_, o)| o.as_str()),
            Some("T_MetalMicro_N")
        );
        assert_eq!(
            simple_spec
                .static_switch_overrides
                .get("Simple_Use_Occlusion_Texture"),
            Some(&true)
        );
        assert_eq!(
            simple_spec
                .static_switch_overrides
                .get("Simple_Use_Roughness_Texture"),
            Some(&true)
        );
        assert_eq!(
            simple_spec
                .static_switch_overrides
                .get("Simple_Use_Metallic_Texture"),
            Some(&true)
        );
        assert_eq!(
            simple_spec.static_switch_overrides.get("EnableSnowLayer"),
            Some(&true)
        );
    }

    #[test]
    fn pbr_material_builder_wires_road_master_wetness_and_snow() {
        let road_spec = PbrMaterialBuilder::new(
            AcrMasterMaterial::AsphaltMasterAdv,
            SurfaceClass::Asphalt,
            "/Game/Environments/Stage/Materials/MI_RoadAsphalt",
            "MI_RoadAsphalt",
        )
        .with_base_color(TextureAssetRef::new(
            "/Game/Environments/Stage/Textures/T_Road_B",
            "T_Road_B",
        ))
        .with_normal(TextureAssetRef::new(
            "/Game/Environments/Stage/Textures/T_Road_N",
            "T_Road_N",
        ))
        .with_orm(TextureAssetRef::new(
            "/Game/Environments/Stage/Textures/T_Road_L",
            "T_Road_L",
        ))
        .build_clone_spec()
        .unwrap();

        assert!(road_spec.texture_overrides.contains_key("Base_TexColor"));
        assert!(road_spec.texture_overrides.contains_key("Base_TexNormal"));
        assert!(road_spec.texture_overrides.contains_key("Base_TexPacked"));
        assert_eq!(
            road_spec.static_switch_overrides.get("Wet_Enabled"),
            Some(&true)
        );
        assert_eq!(
            road_spec.static_switch_overrides.get("EnableSnowLayer"),
            Some(&true)
        );
        assert!(
            !road_spec
                .static_switch_overrides
                .contains_key("Simple_Use_Metallic_Texture")
        );
    }
}
