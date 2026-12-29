use anyhow::{Result, bail};
use std::collections::BTreeMap;

use crate::material::MaterialCloneSpec;
use crate::texture2d::{MipStorage, PixelFormat, Texture2DAsset, Texture2DMip};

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
            Self::Water => "/Game/Environments/RallyShared/Materials/M_Water",
            Self::SpeedTree => "/Game/Environments/RallyShared/Materials/Foliage/M_SpeedTree",
            Self::GrassNew => "/Game/Environments/RallyShared/Materials/Foliage/M_GrassNew",
            Self::TrackHlod => "/Game/Environments/RallyShared/HLODLayers/MI_TrackHLOD",
        }
    }

    /// Official ACR 0.7 texture parameter names for `_B`, `_N`, `_L` (ORM), and optional detail normal.
    pub const fn texture_param_names(self) -> MasterTextureParams {
        match self {
            Self::AsphaltMasterAdv => MasterTextureParams {
                base_color: "Base_TexColor",
                normal: "Base_TexNormal",
                orm: "Base_TexPacked",
                detail_normal: Some("Detail_TexNormal"),
            },
            Self::RoadSurfaceLayered => MasterTextureParams {
                base_color: "Layer1_BaseColor",
                normal: "Layer1_Normal",
                orm: "Layer1_Packed",
                detail_normal: None,
            },
            Self::TerrainMasterLight => MasterTextureParams {
                base_color: "Color",
                normal: "Normal",
                orm: "Packed",
                detail_normal: None,
            },
            Self::SimpleOpaque | Self::SimpleSnow | Self::SimpleEmissive => MasterTextureParams {
                base_color: "Simple_BaseColor_Texture",
                normal: "Simple_Normal_Texture",
                orm: "Simple_OcclRoughMet_Texture",
                detail_normal: Some("Simple_Normal_Texture_Detail"),
            },
            Self::SimpleMasked => MasterTextureParams {
                base_color: "Texture Color/Opacity",
                normal: "Texture Normal",
                orm: "Texture AO/Rough/Metal",
                detail_normal: None,
            },
            Self::MasterDecalsWorldSpace => MasterTextureParams {
                base_color: "ColorOpacity",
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
    ///
    /// Measured WRCG `_IOR` (`StructureMap`) samples across asphalt, gravel, stone, metal, wood
    /// and fabric textures pack `R = AO`, `G = Roughness`, `B = Metallic`. Asphalt source `B` is
    /// a puddle/wetness mask rather than metallic, so non-decal [`SurfaceClass::Asphalt`] emits a
    /// fixed `165` (`0.65`) `SpecMask` matching official ACR `T_AlsaceAsphalt1_L`; only
    /// [`SurfaceClass::Metal`] preserves true metallic source values, while natural `Wood` (bark,
    /// planks, bamboo, reed, thatch) and `Stone`/rock cliffs stay matte and dielectric
    /// (`roughness_min: 0.68` / `0.65`, `metallic_scale: 0.0`).
    ///
    /// `ao_floor` / `ao_strength` lift source occlusion into ACR's clean skylight range
    /// (`T_AlsaceAsphalt1_L` mean AO `~0.95`) so dark source masks never crush props black.
    pub const fn calibration(self) -> SurfaceCalibration {
        match self {
            Self::Asphalt => SurfaceCalibration {
                roughness_min: 0.82,
                roughness_max: 0.98,
                roughness_scale: 1.0,
                roughness_bias: 0.02,
                ao_floor: 0.74,
                ao_strength: 1.0,
                metallic_scale: 0.0,
                metallic_threshold: 1.0,
            },
            Self::Gravel => SurfaceCalibration {
                roughness_min: 0.55,
                roughness_max: 0.98,
                roughness_scale: 1.0,
                roughness_bias: 0.02,
                ao_floor: 0.82,
                ao_strength: 1.0,
                metallic_scale: 0.0,
                metallic_threshold: 1.0,
            },
            Self::Snow => SurfaceCalibration {
                roughness_min: 0.35,
                roughness_max: 0.92,
                roughness_scale: 0.85,
                roughness_bias: 0.15,
                ao_floor: 0.82,
                ao_strength: 1.0,
                metallic_scale: 0.0,
                metallic_threshold: 1.0,
            },
            Self::Foliage => SurfaceCalibration {
                roughness_min: 0.45,
                roughness_max: 0.95,
                roughness_scale: 0.90,
                roughness_bias: 0.08,
                ao_floor: 0.84,
                ao_strength: 1.0,
                metallic_scale: 0.0,
                metallic_threshold: 1.0,
            },
            Self::Metal => SurfaceCalibration {
                roughness_min: 0.04,
                roughness_max: 0.95,
                roughness_scale: 1.0,
                roughness_bias: 0.0,
                ao_floor: 0.88,
                ao_strength: 1.0,
                metallic_scale: 1.0,
                metallic_threshold: 0.05,
            },
            Self::Wood => SurfaceCalibration {
                roughness_min: 0.68,
                roughness_max: 0.95,
                roughness_scale: 1.0,
                roughness_bias: 0.0,
                ao_floor: 0.85,
                ao_strength: 1.0,
                metallic_scale: 0.0,
                metallic_threshold: 1.0,
            },
            Self::Stone => SurfaceCalibration {
                roughness_min: 0.65,
                roughness_max: 0.95,
                roughness_scale: 1.0,
                roughness_bias: 0.0,
                ao_floor: 0.88,
                ao_strength: 1.0,
                metallic_scale: 0.0,
                metallic_threshold: 1.0,
            },
        }
    }

    /// Infer a `SurfaceClass` from WRCG material and effect names.
    pub fn classify(material_name: &str, effect: &str) -> Self {
        let name_tokens = tokenize_identifier(material_name);
        let eff_tokens = tokenize_identifier(effect);
        let name_upper = material_name.to_ascii_uppercase();
        let eff_upper = effect.to_ascii_uppercase();

        if has_token(&name_tokens, &["snow", "ice", "frost", "glacier"])
            || has_token(&eff_tokens, &["snow"])
        {
            Self::Snow
        } else if has_organic_wood_or_reed_token(&name_tokens) {
            Self::Wood
        } else if has_token(
            &name_tokens,
            &[
                "metal",
                "steel",
                "iron",
                "alum",
                "aluminum",
                "chrome",
                "mirror",
                "reflector",
                "silver",
                "stainless",
                "brass",
                "copper",
                "bronze",
                "metallic",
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
        } else if name_upper.contains("ASPHALT")
            || name_upper.contains("TARMAC")
            || eff_upper.contains("ASPHALT")
            || eff_upper.contains("TARMAC")
            || has_token(&name_tokens, &["asphalt", "tarmac", "bitumen", "paved"])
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
            &[
                "wood", "timber", "plank", "planks", "log", "logs", "crate", "crates",
            ],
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
    /// Measured WRCG `_IOR` / `StructureMap` layout:
    /// `R = Ambient Occlusion`, `G = Roughness`, `B = Metallic`.
    #[default]
    KtAoRoughMetal,
    /// Alternate direct layout: `R = Roughness`, `G = Metallic`, `B = Ambient Occlusion`.
    RoughnessMetalAo,
}

/// Transcode a WRCG `_IOR` (`StructureMap`) RGBA8 buffer in memory into ACR 0.7 Linear ORM `_L`
/// RGBA8 (`R = Ambient Occlusion`, `G = Roughness`, `B = Metallic`, `A = 255`) using the measured
/// WRCG `R = AO, G = Roughness, B = Metallic` layout and per-surface physical calibration.
pub fn transcode_ior_to_orm_rgba(ior_rgba: &[u8], surface: SurfaceClass) -> Result<Vec<u8>> {
    transcode_ior_to_orm_rgba_with_layout(ior_rgba, surface, IorChannelLayout::KtAoRoughMetal)
}

/// Transcode a WRCG `_IOR` RGBA8 buffer into ACR 0.7 Linear ORM `_L` (`R = AO`, `G = Roughness`,
/// `B = Metallic / SpecMask`, `A = 255`) with an explicit source [`IorChannelLayout`].
///
/// Measured WRCG `_IOR` channels carry real roughness variation in `G` (not `1 - R`), occlusion
/// in `R`, and metallic in `B`. `G` is calibrated without flattening into a narrow clamp so dry
/// asphalt keeps genuine micro-roughness around official ACR `T_AlsaceAsphalt1_L` mean
/// `[AO ~0.95, Rough ~0.88-0.92, SpecMask ~0.65]`. `R (AO)` is lifted by `ao_floor`/`ao_strength`
/// into clean skylight range, `B` is fixed `165` (`0.65` `SpecMask`) for [`SurfaceClass::Asphalt`]
/// (discarding its wet/puddle mask), true metallic `src_b` is preserved on `Metal`/`Wood`
/// props with metal sub-parts, and dielectric-only classes (`Gravel`/`Snow`/`Foliage`/`Stone`)
/// emit `B = 0` — except when the fallback `Stone` class receives a texture buffer (`>= 16`
/// pixels) where `>= 10%` of texels carry both strong metallic (`> 200`) and glossy roughness
/// (`< 64`), which auto-promotes to [`SurfaceClass::Metal`] so unnamed chrome/mirror assets keep
/// their authored reflectivity.
pub fn transcode_ior_to_orm_rgba_with_layout(
    ior_rgba: &[u8],
    surface: SurfaceClass,
    layout: IorChannelLayout,
) -> Result<Vec<u8>> {
    transcode_ior_to_orm_rgba_with_hint(ior_rgba, surface, layout, "")
}

/// Variant of [`transcode_ior_to_orm_rgba_with_layout`] that accepts an asset/texture name or
/// path hint so explicit dielectric stone/masonry textures never auto-promote to
/// [`SurfaceClass::Metal`] and decal textures (`TARMAC_DECAL_*`, `*_PUDDLE_*`, `*_POTHOLE_*`)
/// always emit strictly dielectric `B = 0`.
pub fn transcode_ior_to_orm_rgba_with_hint(
    ior_rgba: &[u8],
    surface: SurfaceClass,
    layout: IorChannelLayout,
    asset_hint: &str,
) -> Result<Vec<u8>> {
    transcode_ior_to_orm_rgba_with_options(ior_rgba, surface, layout, asset_hint, false)
}

/// Full variant of [`transcode_ior_to_orm_rgba_with_hint`] with an explicit `force_decal` flag.
/// When `force_decal` is `true` (or `asset_hint` identifies a decal/puddle/pothole texture),
/// output `B` is forced to `0` (strictly dielectric) so `M_AsphaltMaster_Adv`'s `165` wet-mask
/// value never leaks into `M_MasterDecals`'s Metallic slot.
pub fn transcode_ior_to_orm_rgba_with_options(
    ior_rgba: &[u8],
    surface: SurfaceClass,
    layout: IorChannelLayout,
    asset_hint: &str,
    force_decal: bool,
) -> Result<Vec<u8>> {
    if !ior_rgba.len().is_multiple_of(4) {
        bail!(
            "IOR RGBA buffer length {} is not a multiple of 4",
            ior_rgba.len()
        );
    }

    let is_decal = force_decal || has_decal_token(asset_hint);
    let effective_surface = if !is_decal
        && surface == SurfaceClass::Stone
        && !has_dielectric_stone_token(asset_hint)
        && has_substantial_metallic_pixels(ior_rgba, layout)
    {
        SurfaceClass::Metal
    } else {
        surface
    };
    let cal = effective_surface.calibration();
    let mut out = Vec::with_capacity(ior_rgba.len());

    for px in ior_rgba.as_chunks::<4>().0 {
        let src_r = f32::from(px[0]) / 255.0;
        let src_g = f32::from(px[1]) / 255.0;
        let src_b = f32::from(px[2]) / 255.0;
        let (src_ao, raw_roughness, src_metallic) = match layout {
            IorChannelLayout::KtAoRoughMetal => (src_r, src_g, src_b),
            IorChannelLayout::RoughnessMetalAo => (src_b, src_r, src_g),
        };

        let roughness = (raw_roughness * cal.roughness_scale + cal.roughness_bias)
            .clamp(cal.roughness_min, cal.roughness_max);
        let ao = (cal.ao_floor + (1.0 - cal.ao_floor) * cal.ao_strength * src_ao)
            .clamp(cal.ao_floor.min(1.0), 1.0);
        let b_channel = if is_decal {
            0u8
        } else {
            match effective_surface {
                SurfaceClass::Asphalt => 165u8,
                SurfaceClass::Gravel
                | SurfaceClass::Snow
                | SurfaceClass::Foliage
                | SurfaceClass::Wood
                | SurfaceClass::Stone => 0u8,
                SurfaceClass::Metal => {
                    if src_metallic < cal.metallic_threshold {
                        0u8
                    } else {
                        f32_to_unorm8((src_metallic * cal.metallic_scale).clamp(0.0, 1.0))
                    }
                }
            }
        };

        out.push(f32_to_unorm8(ao));
        out.push(f32_to_unorm8(roughness));
        out.push(b_channel);
        out.push(255u8);
    }

    Ok(out)
}

/// Minimum pixel count (one 4x4 BC1 block) before statistical metallic auto-promotion applies,
/// keeping scalar point-sample calls on explicit dielectric classes deterministic.
const MIN_AUTO_METAL_PIXELS: usize = 16;

const ORGANIC_WOOD_OR_REED_TOKENS: &[&str] = &[
    "bark", "trunk", "trunks", "branch", "branches", "bamboo", "reed", "reeds", "thatch",
];

const DECAL_TOKENS: &[&str] = &[
    "decal",
    "decals",
    "puddle",
    "pothole",
    "skid",
    "tiremark",
    "tyremark",
    "asphaltslice",
];

const DIELECTRIC_STONE_TOKENS: &[&str] = &[
    "concrete", "rock", "cliff", "stone", "brick", "plaster", "curb", "wall", "kerb", "masonry",
    "cement",
];

fn has_organic_wood_or_reed_token(tokens: &[String]) -> bool {
    has_token(tokens, ORGANIC_WOOD_OR_REED_TOKENS)
        || tokens.iter().any(|tok| {
            tok.trim_end_matches(|c: char| c.is_ascii_digit())
                .ends_with("bark")
        })
}

fn has_decal_token(asset_hint: &str) -> bool {
    if asset_hint.is_empty() {
        return false;
    }
    if asset_hint.to_ascii_uppercase().contains("DECAL") {
        return true;
    }
    let tokens = tokenize_identifier(asset_hint);
    has_token(&tokens, DECAL_TOKENS)
}

fn has_dielectric_stone_token(asset_hint: &str) -> bool {
    if asset_hint.is_empty() {
        return false;
    }
    let tokens = tokenize_identifier(asset_hint);
    has_token(&tokens, DIELECTRIC_STONE_TOKENS)
}

fn has_substantial_metallic_pixels(ior_rgba: &[u8], layout: IorChannelLayout) -> bool {
    let pixels = ior_rgba.as_chunks::<4>().0;
    if pixels.len() < MIN_AUTO_METAL_PIXELS {
        return false;
    }
    let glossy_metallic = pixels
        .iter()
        .filter(|px| {
            let (rough_byte, metal_byte) = match layout {
                IorChannelLayout::KtAoRoughMetal => (px[1], px[2]),
                IorChannelLayout::RoughnessMetalAo => (px[0], px[1]),
            };
            metal_byte > 200 && rough_byte < 64
        })
        .count();
    glossy_metallic * 10 >= pixels.len()
}

/// Build a 4×4 inline BC1 (`PF_DXT1`, `srgb = false`) neutral matte dielectric Linear ORM `_L`
/// texture (`R = 255` clean AO, `G = 211` matte roughness ~0.83, `B = 0` non-metallic) to bind
/// whenever a prop/flag/fence material has no source `_IOR` map (preventing inheritance of dark or
/// metallic stock donor `_L` textures like `T_SmallFencesA_L`).
pub fn build_neutral_matte_orm_bc1(
    package_path: impl Into<String>,
    object_name: impl Into<String>,
) -> Texture2DAsset {
    // RGB565 endpoints: c0 = (r5=31, g6=52, b5=0) = 0xFE80 -> (R=255, G=211, B=0);
    // c1 = 0xFE60 (< c0 so BC1 stays in 4-color opaque mode), all 16 texels pick index 0 (c0).
    let block: [u8; 8] = [0x80, 0xFE, 0x60, 0xFE, 0x00, 0x00, 0x00, 0x00];
    let mips = [4, 2, 1]
        .into_iter()
        .map(|dim| Texture2DMip {
            size_x: dim,
            size_y: dim,
            size_z: 1,
            data: block.to_vec(),
            storage: MipStorage::Inline,
        })
        .collect();
    Texture2DAsset::new(
        package_path,
        object_name,
        PixelFormat::Dxt1,
        4,
        4,
        false,
        mips,
    )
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
    fn ior_to_orm_maps_measured_ao_roughness_metallic_channels() {
        // Measured WRCG `_IOR` layout: R = AO, G = Roughness, B = Metallic.
        // px0: AO=255, rough=64, metal=0; px1: AO=0, rough=220, metal=230; px2: AO=128, rough=128, metal=10
        let input = [255u8, 64, 0, 255, 0, 220, 230, 255, 128, 128, 10, 255];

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
                let rough = f32::from(px[1]) / 255.0;
                assert_eq!(px[3], 255, "{surface:?} must emit opaque ORM alpha");
                assert!(
                    px[0] >= (cal.ao_floor * 255.0).floor() as u8,
                    "{surface:?} AO {} fell below calibrated floor {}",
                    px[0],
                    cal.ao_floor
                );
                assert!(
                    rough >= cal.roughness_min - (1.0 / 255.0)
                        && rough <= cal.roughness_max + (1.0 / 255.0),
                    "{surface:?} roughness {rough} out of [{}, {}]",
                    cal.roughness_min,
                    cal.roughness_max
                );
            }

            // Roughness must follow source G monotonically (not flat-clamped from `1 - R`).
            assert!(
                orm[5] > orm[1] && orm[5] > orm[9],
                "{surface:?} roughness must track source G variation: {orm:?}"
            );
            // AO must follow source R above the floor.
            assert!(
                orm[0] > orm[8] && orm[8] > orm[4],
                "{surface:?} AO must track source R above floor: {orm:?}"
            );
            match surface {
                SurfaceClass::Asphalt => {
                    assert_eq!(orm[2], 165, "Asphalt R pixel must carry 165 SpecMask");
                    assert_eq!(orm[6], 165, "Asphalt G pixel must carry 165 SpecMask");
                    assert_eq!(orm[10], 165, "Asphalt wet/puddle B source must be ignored");
                }
                SurfaceClass::Gravel
                | SurfaceClass::Snow
                | SurfaceClass::Foliage
                | SurfaceClass::Wood
                | SurfaceClass::Stone => {
                    assert_eq!(orm[2], 0);
                    assert_eq!(orm[6], 0);
                    assert_eq!(orm[10], 0);
                }
                SurfaceClass::Metal => {
                    assert_eq!(
                        orm[2], 0,
                        "sub-threshold source B metallic noise clamps to 0"
                    );
                    assert_eq!(
                        orm[6], 230,
                        "{surface:?} must preserve true metallic source B"
                    );
                    assert_eq!(orm[10], 0, "10/255 < 0.05 metallic noise clamps to 0");
                }
            }
        }
    }

    #[test]
    fn asphalt_ior_to_orm_matches_official_mean_and_preserves_variation() {
        // Realistic dry Panzerplatte asphalt active `_IOR` samples (G ~ 190..255, R ~ 170..255,
        // B wet/puddle mask 0..239): target official ACR `T_AlsaceAsphalt1_L` mean
        // [AO ~0.95, Rough ~0.88-0.92, SpecMask 0.65] with genuine micro-variation.
        let asphalt_src = [
            170u8, 190, 0, 255, 205, 215, 90, 255, 230, 238, 180, 255, 255, 255, 239, 255,
        ];
        let asphalt_orm = transcode_ior_to_orm_rgba(&asphalt_src, SurfaceClass::Asphalt).unwrap();
        let ao_mean = [0usize, 4, 8, 12]
            .iter()
            .map(|&o| f32::from(asphalt_orm[o]) / 255.0)
            .sum::<f32>()
            / 4.0;
        let rough_mean = [1usize, 5, 9, 13]
            .iter()
            .map(|&o| f32::from(asphalt_orm[o]) / 255.0)
            .sum::<f32>()
            / 4.0;
        assert!(
            (0.93..=0.98).contains(&ao_mean),
            "asphalt AO mean {ao_mean} must match official ~0.95"
        );
        assert!(
            (0.88..=0.92).contains(&rough_mean),
            "asphalt roughness mean {rough_mean} must match official ~0.88-0.92"
        );
        let g_values: Vec<u8> = asphalt_orm
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[1])
            .collect();
        assert!(
            g_values.windows(2).all(|w| w[1] > w[0]),
            "asphalt roughness must preserve source micro-variation, got {g_values:?}"
        );
        assert!(
            g_values[3] - g_values[0] >= 40,
            "asphalt roughness range must not be flat-clamped, got {g_values:?}"
        );
        assert!(
            asphalt_orm.as_chunks::<4>().0.iter().all(|px| px[2] == 165),
            "dry asphalt SpecMask must stay fixed 0.65 (165) regardless of source B puddle mask"
        );
    }

    #[test]
    fn asphaltslice_decal_stem_classifies_as_matte_asphalt() {
        assert_eq!(
            SurfaceClass::classify("DECAL_ASPHALTSLICE_01_IOR_L", ""),
            SurfaceClass::Asphalt,
            "ASPHALTSLICE must never token-fall-through to Stone"
        );
        assert_eq!(
            SurfaceClass::classify("T_DECAL_ASPHALTSLICE_02_DIFF", ""),
            SurfaceClass::Asphalt
        );
        assert_eq!(
            SurfaceClass::classify("TARMACROAD_PATCH_01_L", ""),
            SurfaceClass::Asphalt
        );
        let cal = SurfaceClass::Asphalt.calibration();
        assert!(cal.roughness_min >= 0.75);
        // Real ASPHALTSLICE glossy spot (source G=56 -> 0.22) must clamp to matte >= 0.75.
        let orm = transcode_ior_to_orm_rgba(&[246, 56, 0, 255], SurfaceClass::Asphalt).unwrap();
        assert!(
            f32::from(orm[1]) / 255.0 >= 0.75,
            "ASPHALTSLICE matte roughness must be >= 0.75, got {}",
            orm[1]
        );
    }

    #[test]
    fn ior_to_orm_ao_floor_alternate_layout_and_neutral_bc1_helper() {
        // Regression for black start arch: dark source AO (`R = 0`) still emits clean lifted AO,
        // never crushed black (dielectric `_IOR.B == 0` is metallic=0, not AO).
        let arch_orm = transcode_ior_to_orm_rgba(&[0, 200, 0, 255], SurfaceClass::Stone).unwrap();
        assert!(
            arch_orm[0] >= 220,
            "Stone AO floor must lift R=0 to clean skylight, got {}",
            arch_orm[0]
        );
        assert_eq!(arch_orm[2], 0);
        let white_ao = transcode_ior_to_orm_rgba(&[255, 200, 0, 255], SurfaceClass::Stone).unwrap();
        assert_eq!(white_ao[0], 255);

        // Natural cliff rocks (`Stone`) stay matte (>= 0.65) and dielectric (metallic == 0).
        let cliff_cal = SurfaceClass::Stone.calibration();
        assert!((cliff_cal.roughness_min - 0.65).abs() < 1e-6);
        assert_eq!(cliff_cal.metallic_scale, 0.0);
        let cliff_orm =
            transcode_ior_to_orm_rgba(&[220, 40, 255, 255], SurfaceClass::Stone).unwrap();
        assert!(
            f32::from(cliff_orm[1]) / 255.0 >= 0.65 - (1.0 / 255.0),
            "Stone roughness must clamp to >= 0.65 matte, got {}",
            cliff_orm[1]
        );
        assert_eq!(cliff_orm[2], 0, "Stone must never emit metallic specular");

        // Alternate `RoughnessMetalAo` layout: R=roughness, G=metallic, B=AO.
        let direct_orm = transcode_ior_to_orm_rgba_with_layout(
            &[255, 200, 64, 255, 0, 0, 64, 255],
            SurfaceClass::Metal,
            IorChannelLayout::RoughnessMetalAo,
        )
        .unwrap();
        assert!(direct_orm[1] > direct_orm[5]);
        assert_eq!(
            direct_orm[2], 200,
            "G must map to Metallic in alternate layout"
        );
        assert_eq!(direct_orm[6], 0);
        assert!(direct_orm[0] > 224, "B must lift AO in alternate layout");
        assert_eq!(direct_orm[0], direct_orm[4]);
        assert!(transcode_ior_to_orm_rgba(&[0, 0, 0], SurfaceClass::Asphalt).is_err());

        // Verify 4x4 neutral matte ORM BC1 helper
        let neutral = build_neutral_matte_orm_bc1(
            "/Game/Environments/Test/Textures/T_TestDefaultMatteL",
            "T_TestDefaultMatteL",
        );
        assert_eq!(neutral.pixel_format, PixelFormat::Dxt1);
        assert!(!neutral.srgb);
        assert_eq!((neutral.size_x, neutral.size_y), (4, 4));
        let bin = neutral.to_bytes().unwrap();
        assert!(bin.ubulk.is_none());
        let rt = Texture2DAsset::from_bytes(&bin.uasset, &bin.uexp, None).unwrap();
        assert_eq!(rt.pixel_format, PixelFormat::Dxt1);
        assert!(!rt.srgb);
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
    fn mirror_and_auto_promoted_stone_preserve_chrome_metallic_and_gloss() {
        for name in [
            "MIRROR_03_JAPAN",
            "MIRROR_01_SMALL",
            "RoadReflector_01",
            "Silver_Trim",
            "Stainless_Rail",
            "Brass_Fitting",
            "Copper_Pipe",
            "Bronze_Plaque",
            "Metallic_Cap",
        ] {
            assert_eq!(
                SurfaceClass::classify(name, ""),
                SurfaceClass::Metal,
                "{name} must classify as Metal"
            );
        }
        assert!((SurfaceClass::Metal.calibration().roughness_min - 0.04).abs() < 1e-6);

        // Synthetic 16-pixel `MIRROR_03_JAPAN_IOR`: 6 chrome lens texels (R=255, G=18, B=255)
        // and 10 matte housing texels (R=255, G=180, B=0).
        let mut mirror_ior = Vec::with_capacity(16 * 4);
        for i in 0..16 {
            if i < 6 {
                mirror_ior.extend_from_slice(&[255, 18, 255, 255]);
            } else {
                mirror_ior.extend_from_slice(&[255, 180, 0, 255]);
            }
        }

        for class in [
            SurfaceClass::classify("MIRROR_03_JAPAN", ""),
            SurfaceClass::Stone,
        ] {
            let orm = transcode_ior_to_orm_rgba(&mirror_ior, class).unwrap();
            let px = orm.as_chunks::<4>().0;
            for (i, &out) in px.iter().enumerate() {
                if i < 6 {
                    assert_eq!(out[2], 255, "{class:?} lens pixel {i} must keep B==255");
                    assert!(
                        out[1] <= 25,
                        "{class:?} lens pixel {i} must stay glossy (G<=25), got {}",
                        out[1]
                    );
                } else {
                    assert_eq!(
                        out[2], 0,
                        "{class:?} housing pixel {i} must stay dielectric"
                    );
                    assert_eq!(out[1], 180, "{class:?} housing pixel {i} keeps roughness");
                }
            }
        }

        // Rough Stone texture with high mask byte in B (G=200, B=255) stays matte dielectric.
        let rough_stone = [220u8, 200, 255, 255].repeat(16);
        let rough_orm = transcode_ior_to_orm_rgba(&rough_stone, SurfaceClass::Stone).unwrap();
        assert!(rough_orm.as_chunks::<4>().0.iter().all(|p| p[2] == 0));
        assert!(rough_orm.as_chunks::<4>().0.iter().all(|p| p[1] >= 165));

        // Explicit dielectric stone/masonry asset hints never auto-promote even when glossy.
        let concrete_orm = transcode_ior_to_orm_rgba_with_hint(
            &mirror_ior,
            SurfaceClass::Stone,
            IorChannelLayout::KtAoRoughMetal,
            "CONCRETE_WALL_01_IOR",
        )
        .unwrap();
        assert!(concrete_orm.as_chunks::<4>().0.iter().all(|p| p[2] == 0));
        assert!(concrete_orm.as_chunks::<4>().0.iter().all(|p| p[1] >= 165));

        // Sparse metallic noise (<10%) in Stone stays matte dielectric.
        let mut mostly_stone = [255u8, 18, 0, 255].repeat(15);
        mostly_stone.extend_from_slice(&[255, 18, 255, 255]); // 1/16 = 6.25%
        let stone_orm = transcode_ior_to_orm_rgba(&mostly_stone, SurfaceClass::Stone).unwrap();
        assert!(stone_orm.as_chunks::<4>().0.iter().all(|p| p[2] == 0));
        assert!(stone_orm.as_chunks::<4>().0.iter().all(|p| p[1] >= 165));

        // Asphalt never auto-promotes even when every texel has high puddle-mask B=255.
        let asphalt_ior = [240u8, 220, 255, 255].repeat(16);
        let asphalt_orm = transcode_ior_to_orm_rgba(&asphalt_ior, SurfaceClass::Asphalt).unwrap();
        assert!(asphalt_orm.as_chunks::<4>().0.iter().all(|p| p[2] == 165));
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

    #[test]
    fn bark_wood_and_reed_assets_stay_dielectric_matte() {
        for name in [
            "T_ACACIA_BARK_IOR_L",
            "T_BARK_IOR_L",
            "T_EUPHORBEBARK2_IOR_L",
            "T_WOOD_FENCE_IOR_L",
            "T_BARN_WOOD_PLANKS_IOR_L",
            "WALL_BAMBOO_01",
            "REED_FENCE_01",
            "THATCH_ROOF_01",
            "PINE_TRUNK_01",
            "DRY_BRANCH_02",
            "BAMBOO_POLE_01",
        ] {
            let class = SurfaceClass::classify(name, "");
            assert_eq!(class, SurfaceClass::Wood, "{name} must classify as Wood");
            let cal = class.calibration();
            assert_eq!(cal.metallic_scale, 0.0);
            assert!((cal.roughness_min - 0.68).abs() < 1e-6);

            let orm = transcode_ior_to_orm_rgba_with_hint(
                &[180, 40, 230, 255].repeat(16),
                class,
                IorChannelLayout::KtAoRoughMetal,
                name,
            )
            .unwrap();
            for px in orm.as_chunks::<4>().0 {
                assert_eq!(px[2], 0, "{name} must emit strictly dielectric B == 0");
                assert!(
                    f32::from(px[1]) / 255.0 >= 0.68 - (1.0 / 255.0),
                    "{name} roughness {} must stay >= 0.68",
                    px[1]
                );
            }
        }
        assert_ne!(
            SurfaceClass::classify("SNOW_EMBARKMENT_05", ""),
            SurfaceClass::Wood
        );
    }

    #[test]
    fn decal_orm_forces_dielectric_zero_metallic() {
        let wet_src = [220u8, 60, 255, 255].repeat(16);

        // Explicit force_decal=true on TARMac/Asphalt puddle with empty hint forces B == 0.
        let forced = transcode_ior_to_orm_rgba_with_options(
            &wet_src,
            SurfaceClass::Asphalt,
            IorChannelLayout::KtAoRoughMetal,
            "TARMAC_DECAL_PUDDLE_01",
            true,
        )
        .unwrap();
        assert!(forced.as_chunks::<4>().0.iter().all(|px| px[2] == 0));
        assert!(
            forced
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| f32::from(px[1]) / 255.0 >= 0.80)
        );

        // Hint-based detection also protects existing callers (`pipeline_07`/`pipeline_pkg`).
        for hint in [
            "TARMAC_DECAL_PUDDLE_01",
            "TARMAC_DECAL_POTHOLE_08_IOR",
            "DECAL_ASPHALTSLICE_01_IOR",
        ] {
            let class = SurfaceClass::classify(hint, "");
            let orm = transcode_ior_to_orm_rgba_with_hint(
                &wet_src,
                class,
                IorChannelLayout::KtAoRoughMetal,
                hint,
            )
            .unwrap();
            assert!(
                orm.as_chunks::<4>().0.iter().all(|px| px[2] == 0),
                "{hint} decal ORM must never write B=165 or metallic"
            );
        }

        // Non-decal Stone with force_decal=true also skips Metal auto-promotion.
        let forced_stone = transcode_ior_to_orm_rgba_with_options(
            &[255, 18, 255, 255].repeat(16),
            SurfaceClass::Stone,
            IorChannelLayout::KtAoRoughMetal,
            "",
            true,
        )
        .unwrap();
        assert!(forced_stone.as_chunks::<4>().0.iter().all(|px| px[2] == 0));
    }
}
