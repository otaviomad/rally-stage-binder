use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::package::{FullImportEntry, UAssetHeader};

/// `M_AsphaltMaster_Adv` roadside trim mask UV transform parameter (`[scale_u, scale_v, offset_u, _]`).
const ROADSIDE_TRIM_MASK_UV_PARAM: &str = "TrimMaskUV";
/// Donor `TrimMaskUV` window mapped from Section B `UV0.U` (`0.19` inner seam -> `1.0` outer
/// edge) verified against `T_AlsaceAsphalt1FlatGravel1_TRIM`: inner
/// `0.19*0.30+0.13 = 0.187` (R=254/G=233 pure asphalt), thin mid gravel trim, outer
/// `1.0*0.30+0.13 = 0.43` (R=0/G=3 100% external terrain `Material1`).
const ROADSIDE_TRIM_MASK_UV: [f32; 4] = [0.30, 0.15, 0.13, 0.0];
/// `M_ServiceParkTerrain::Color_Luminosity` multiplies `Material1..4` albedo too; `1.0` preserves
/// WRCG authored PBR brightness (e.g. pale `Gravel_Thin` `[155, 134, 111]`) now that vertex colors
/// emit `R = 255` (pure 4-layer PBR, zero `DetailColorMap`/`MacroBase` bleed-through).
const SERVICE_PARK_TERRAIN_COLOR_LUMINOSITY: f32 = 1.0;
/// Maximum allowed `NearSpecular` / `FarSpecular` on `M_ServiceParkTerrain` clones so macro
/// hills stay matte (stock Wales/Alsace donors ship `0.05`).
const SERVICE_PARK_TERRAIN_MAX_MACRO_SPECULAR: f32 = 0.08;
/// Maximum allowed `Material1..4NormalIntensity` on `M_ServiceParkTerrain` / roadside clones so
/// donors shipping `2.0` (e.g. `MI_AlsaceServiceParkTerrain::Material4NormalIntensity`) never
/// create a sudden dark bump-contrast step against adjacent layers.
const TERRAIN_MAX_NORMAL_INTENSITY: f32 = 1.0;
/// Stock neutral mask texture bound by official zero-VT `ServicePark` roadside MICs.
const NEUTRAL_MASK_PLACEHOLDER: (&str, &str) = (
    "/Game/Props/MasterMaterials/VT_Placeholder_M",
    "VT_Placeholder_M",
);
/// All `M_SpeedTree` wind/ripple motion scalars exposed by stock ACR foliage donors
/// (e.g. `/Game/Foliage/Trees/Olivetree/MI_Olivetree01OliveleafMat`). Zeroing these prevents
/// vertex-shader wind shearing on WRCG `.P3D` foliage meshes that lack `SpeedTree` wind weights.
pub const SPEED_TREE_WIND_SCALARS: &[&str] = &[
    "SharedBend",
    "SharedOscillation",
    "SharedSpeed",
    "SharedTurbulence",
    "Branch1Bend",
    "Branch1Oscillation",
    "Branch1Speed",
    "Branch1Turbulence",
    "Branch2Bend",
    "Branch2Oscillation",
    "Branch2Speed",
    "Branch2Turbulence",
    "RippleSpeed",
    "RippleShimmer",
];

/// Request to clone a stock ACR `M_SpeedTree` (`MSM_TwoSidedFoliage`, `BLEND_Masked`, `TwoSided`)
/// material instance such as `/Game/Foliage/Trees/Olivetree/MI_Olivetree01OliveleafMat`.
#[derive(Debug, Clone, Default)]
pub struct FoliageTwoSidedCloneRequest {
    pub target_package_path: String,
    pub target_object_name: String,
    /// `ColorOpacity` (`PF_DXT5` sRGB: RGB albedo, A opacity cutout mask).
    pub color_opacity: Option<(String, String)>,
    /// `NormalRoughness` (`PF_DXT5` linear `SRGB = false`: RGB tangent-space normal, A roughness/gloss).
    pub normal_roughness: Option<(String, String)>,
    /// `Subsurface` (`PF_DXT5` sRGB backlight transmission color).
    pub subsurface: Option<(String, String)>,
    /// When `true`, zeroes every present scalar in [`SPEED_TREE_WIND_SCALARS`].
    pub disable_wind: bool,
    /// Optional `AO Min` scalar override (donor default `0.05`).
    pub ao_min: Option<f32>,
    /// Optional `AO Max` scalar override (donor default `1.0`).
    pub ao_max: Option<f32>,
    /// Optional `AO Pow Pre` scalar override (donor default `2.10` on `MI_Olivetree01OliveleafMat`).
    pub ao_pow_pre: Option<f32>,
}

/// Request to clone a stock ACR river/stream/pond water `MaterialInstanceConstant`.
///
/// Supports both:
/// - `M_Water`-parented donors (e.g. `MI_LoutrakiOcean`, zero `WaterZone`/`WaterInfoTexture`
///   dependency, SSR + `TLM_Surface` Fresnel reflection, animated wave normals), exposing
///   `WaterColor`, `WaveSize`, `*WaveStrength`, `WaterAbsorbingCoefficent`,
///   `WaterScatteringCoefficent`, and `WaterPhaseG` (note ACR's exact spelling without `i`).
/// - `Water_Material`-parented donors (e.g. `Water_FarMesh`, `MSM_SingleLayerWater`,
///   `UseWaterInfoTexture = false`, `UseFixedZ = true`), exposing `Absorption`.
#[derive(Debug, Clone, PartialEq)]
pub struct WaterSurfaceCloneRequest {
    pub target_package_path: String,
    pub target_object_name: String,
    /// Linear RGBA water tint (`WaterColor` on `M_Water` donors).
    /// Defaults to murky green-grey river water `[0.038, 0.056, 0.044, 1.0]`.
    pub water_color: Option<[f32; 4]>,
    /// Beer-Lambert absorption vector (`Absorption` on `Water_Material` donors).
    /// Defaults to `[12.0, 18.0, 38.0, 20.0]` for desaturated murky green-grey river water.
    pub absorption: Option<[f32; 4]>,
    /// Wave pattern repeat size in cm (`WaveSize` on `M_Water` donors; default `550.0`).
    pub wave_size_cm: Option<f32>,
    /// Global wave normal strength (`GlobalWaveStrength` on `M_Water`; default `0.60`).
    pub global_wave_strength: Option<f32>,
    /// Near wave normal strength (`NearWaveStrength` on `M_Water`; default `0.70`).
    pub near_wave_strength: Option<f32>,
    /// Mid wave normal strength (`MidWaveStrength` on `M_Water`; default `0.50`).
    pub mid_wave_strength: Option<f32>,
    /// Far wave normal strength (`FarWaveStrength` on `M_Water`; default `0.35`).
    pub far_wave_strength: Option<f32>,
    /// Absorption coefficient (`WaterAbsorbingCoefficent` on `M_Water`; default `1.8`).
    pub absorbing_coefficient: Option<f32>,
    /// Scattering coefficient (`WaterScatteringCoefficent` on `M_Water`; default `0.035`).
    pub scattering_coefficient: Option<f32>,
    /// Henyey-Greenstein phase anisotropy (`WaterPhaseG` on `M_Water`; default `0.75`).
    pub phase_g: Option<f32>,
}

impl Default for WaterSurfaceCloneRequest {
    fn default() -> Self {
        Self::natural_river("", "")
    }
}

impl WaterSurfaceCloneRequest {
    /// Preset for non-ice rivers, streams, and ponds: natural desaturated green-grey river tint,
    /// restrained scattering (zero neon-cyan pool-liner glow), gentle stream ripples, and Fresnel
    /// sky/environment reflection without any `WaterZone` / `WaterInfoTexture` dependency.
    #[must_use]
    pub fn natural_river(
        target_package_path: impl Into<String>,
        target_object_name: impl Into<String>,
    ) -> Self {
        Self {
            target_package_path: target_package_path.into(),
            target_object_name: target_object_name.into(),
            water_color: Some([0.038, 0.056, 0.044, 1.0]),
            absorption: Some([12.0, 18.0, 38.0, 20.0]),
            wave_size_cm: Some(550.0),
            global_wave_strength: Some(0.60),
            near_wave_strength: Some(0.70),
            mid_wave_strength: Some(0.50),
            far_wave_strength: Some(0.35),
            absorbing_coefficient: Some(1.8),
            scattering_coefficient: Some(0.035),
            phase_g: Some(0.75),
        }
    }
}

/// Request to clone a stock ACR `M_MasterGlassSimple` (`MSM_ThinTranslucent`,
/// `BLEND_TranslucentGreyTransmittance`) material instance such as
/// `/Game/Props/MonteCarloBuildings/MonBolHotelA/MI_MonBolHotelAGlass` (exposes `Color`,
/// `Opacity`, `NoiseTiling`) or `/Game/Props/AlsaceProps/LightPoleB/MI_LightPoleBGlass`
/// (exposes `Metal`, `Opacity`, `Refraction`, `Specular`).
#[derive(Debug, Clone, Default)]
pub struct GlassCloneRequest {
    pub target_package_path: String,
    pub target_object_name: String,
    /// Optional linear glass tint (`Color`, present on `MI_MonBolHotelAGlass`).
    pub color: Option<[f32; 4]>,
    /// Optional translucency opacity (`Opacity`, present on both donors).
    pub opacity: Option<f32>,
    /// Optional noise tiling (`NoiseTiling`, present on `MI_MonBolHotelAGlass`).
    pub noise_tiling: Option<f32>,
    /// Optional metallic factor (`Metal`, present on `MI_LightPoleBGlass`).
    pub metal: Option<f32>,
    /// Optional IOR (`Refraction`, present on `MI_LightPoleBGlass`).
    pub refraction: Option<f32>,
    /// Optional specular (`Specular`, present on `MI_LightPoleBGlass`).
    pub specular: Option<f32>,
}

/// Request to clone a world-Z-up snow-rock donor such as `MI_SweVarWarehouseGProps02`
/// (`Parent = M_MasterBuildings`, cooked `EnableSnowLayer = true` + `WorldAligned VPW = false`),
/// patching `Tex Color` / `Tex Normal` / `Tex Packed` and neutralizing `Color Mult` and
/// `AlbedoControls` while preserving the cooked snow-layer shader permutation.
#[derive(Debug, Clone)]
pub struct SnowRockCloneRequest {
    pub target_package_path: String,
    pub target_object_name: String,
    /// `Tex Color` base-color texture `(package_path, object_name)`.
    pub base_color: (String, String),
    /// Optional `Tex Normal` texture `(package_path, object_name)`.
    pub normal: Option<(String, String)>,
    /// Optional `Tex Packed` ORM texture `(package_path, object_name)`.
    pub packed_orm: Option<(String, String)>,
}

/// Request to clone a zero-VT, zero-VC per-pixel world-up snow rock donor such as
/// `/Game/Props/MonteCarloProps/MonSisCliffs/MI_MonSisCliffParent` (`EnableMat3 = true`,
/// `Mat3_AdditionalBlendFromTop = true`, `EnableTerrainMaterialBlend = false`,
/// `VertexPaintBlend_Enable = false`).
///
/// Binds the rock's own `.P3D` `UV0` PBR maps to `Mat1` (and mirrors them onto `Mat2` as a
/// safe fallback) while projecting a cool powdery Nordic snow cap onto world `+Z` faces via
/// `Mat3` in world space (`Mat3Size` in meters).
#[derive(Debug, Clone)]
pub struct WorldUpSnowRockCloneRequest {
    pub target_package_path: String,
    pub target_object_name: String,
    /// Rock base-color texture (`Mat1_BaseColor(B)` and fallback `Mat2_BaseColor(B)`).
    pub rock_base_color: (String, String),
    /// Optional rock normal texture (`Mat1_Normal(N)` and fallback `Mat2_Normal(N)`).
    pub rock_normal: Option<(String, String)>,
    /// Optional rock ORM packed texture (`Mat1_Packed(L)` and fallback `Mat2_Packed(L)`).
    pub rock_packed_orm: Option<(String, String)>,
    /// World-up snow cap base-color texture (`Mat3TextureColor`).
    pub snow_base_color: (String, String),
    /// Optional world-up snow cap normal texture (`Mat3TextureNormal`).
    pub snow_normal: Option<(String, String)>,
    /// Optional world-up snow cap ORM packed texture (`Mat3TexturePacked`).
    pub snow_packed_orm: Option<(String, String)>,
    /// World-space snow cap repeat size in meters (`Mat3Size`; default `3.0`).
    pub snow_size_m: Option<f32>,
    /// `Mat3_AdditionalBlendFromTop_Amount` (default `1.10`).
    pub snow_blend_amount: Option<f32>,
    /// `Mat3_AdditionalBlendFromTop_Sharpness` (default `5.5`).
    pub snow_blend_sharpness: Option<f32>,
}
/// Exact `ExpressionGUID` for `M_Simple`'s `Specular` scalar parameter, extracted from cooked
/// `MI_WalesGravelScatter.uexp` (also compiled into `MI_ItaLivPoles` and `MI_MonBolStoneWallB`).
const M_SIMPLE_SPECULAR_EXPRESSION_GUID: [u8; 16] = [
    0x52, 0xad, 0xc3, 0x21, 0x17, 0x1c, 0xc2, 0x4d, 0xbd, 0xcc, 0x3d, 0xb4, 0x5a, 0xe3, 0x50, 0x07,
];
/// Exact `FMaterialParameterInfo` names of the two world-space terrain mask slots in official
/// `M_AsphaltMaster_Adv` / `M_RoadSurface_Layered` donors (`MI_WalesServiceParkRoadside`,
/// `MI_MunsterAsphalt1Side_ServicePark`): UE appends the ` (T2d)` type suffix to the `FName`.
const ROADSIDE_TERRAIN_MASK_PARAMS: [&str; 2] = ["MasksA (T2d)", "MasksB (T2d)"];

/// Specification for cloning a donor UE 5.6 `MaterialInstanceConstant` in pure binary.
#[derive(Debug, Clone, Default)]
pub struct MaterialCloneSpec {
    /// Target UE package path (e.g. `"/Game/Environments/MyStage/Materials/MI_Road"`).
    pub target_package_path: String,
    /// Target UE object name (e.g. `"MI_Road"`).
    pub target_object_name: String,
    /// Texture parameter overrides: `param_name -> (target_tex_package_path, target_tex_object_name)`.
    pub texture_overrides: BTreeMap<String, (String, String)>,
    /// Direct donor texture import replacements by donor texture object name:
    /// `donor_tex_object_name -> (target_tex_package_path, target_tex_object_name)`.
    pub texture_import_replacements: BTreeMap<String, (String, String)>,
    /// Scalar parameter overrides: `param_name -> f32`.
    pub scalar_overrides: BTreeMap<String, f32>,
    /// Scalar parameters to insert into `ScalarParameterValues` when absent from the donor `.uexp`
    /// (e.g. `Specular` on `M_Simple` donors such as `MI_ItaLivPoles` / `MI_MonBolStoneWallB`).
    pub scalar_inserts: BTreeMap<String, f32>,
    /// Vector (`FLinearColor`) parameter overrides: `param_name -> [r, g, b, a]`.
    pub vector_overrides: BTreeMap<String, [f32; 4]>,
    /// Static switch parameter settings (e.g. `Simple_Use_Occlusion_Texture`, `EnableSnowLayer`).
    pub static_switch_overrides: BTreeMap<String, bool>,
    /// Optional parent `MaterialInstanceConstant` `(package_path, object_name)` override.
    /// Retargets the donor's parent MIC import in-place without modifying the cooked shader tail,
    /// enabling multi-tier inheritance (e.g. `RoadSide -> RoadTrimMid -> RoadBase`).
    pub parent_override: Option<(String, String)>,
}

/// One PBR ground/road layer (`Color`, `Normal`, `Packed` ORM + world repeat size in meters)
/// for `M_ServiceParkTerrain` and `MI_MunsterAsphalt1Side_ServicePark`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TerrainPbrLayerSpec {
    pub color: Option<(String, String)>,
    pub normal: Option<(String, String)>,
    pub packed_orm: Option<(String, String)>,
    /// World-space repeat size in meters (e.g. `2.0..3.5`).
    pub size_m: Option<f32>,
    /// Normal map intensity multiplier (default `1.0`).
    pub normal_intensity: Option<f32>,
}

/// Request to clone `MI_WalesTerrainServicePark` (or `MI_AlsaceServiceParkTerrain`, parent
/// `M_ServiceParkTerrain`) into a zero-VT 4-layer world-space terrain `MaterialInstanceConstant`.
///
/// Verified `MF_Terrain4MatBlendVC` contract (`WalesServicePark.umap` + `AlsaceServicePark.umap`):
/// - `UV0 ∈ [0..1] × [0..1]` maps per-tile `DetailColorMap` + `MacroNormal` + `T_MacroVarMask`.
/// - `Material1..4` tile in world space (`MaterialNSize` meters).
/// - `FColorVertexBuffer` BGRA `[B, G, R, A]` sequential blend OVER the macro `DetailColorMap` base:
///   `R=G=B=A=0` renders macro `DetailColorMap` (distant hills); `R` blends `Material1` over macro,
///   `G` blends `Material2`, `B` blends `Material3`, `A` blends `Material4`.
///   Use [`encode_service_park_terrain_vc_bgra`] (sets `R = 255` so close-up terrain always renders
///   100% razor-sharp world-space `Material1..4` with zero blurry `DetailColorMap` bleed-through).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ServiceParkTerrainCloneRequest {
    pub target_package_path: String,
    pub target_object_name: String,
    /// Top 4 ground PBR layers (`[0]=Material1` base, `[1]=Material2` via VC.R,
    /// `[2]=Material3` via VC.G, `[3]=Material4` via VC.B).
    pub layers: [TerrainPbrLayerSpec; 4],
    /// Per-tile macro albedo texture (`DetailColorMap`, sampled via `UV0 ∈ [0..1]`).
    pub detail_color_map: Option<(String, String)>,
    /// Per-tile macro `PF_BC5` normal texture (`MacroNormal`, sampled via `UV0 ∈ [0..1]`).
    pub macro_normal: Option<(String, String)>,
    /// Optional per-tile macro variation mask (`T_MacroVarMask`, sampled via `UV0 ∈ [0..1]`).
    pub macro_var_mask: Option<(String, String)>,
    /// Distance (cm) where near 4-layer PBR begins fading to macro (`Fade Offset`, default `13_500.0`).
    pub fade_offset_cm: Option<f32>,
    /// Distance (cm) over which near-to-far fade completes (`Fade Lenght`, default `15_000.0`).
    pub fade_length_cm: Option<f32>,
    /// Optional stage-wide specular override applied to every present `MaterialNSpecular` and
    /// `MaterialNSpecularMask` (default `None` uses matte [`TerrainLayerStyle::for_layer`] values).
    pub layer_specular: Option<f32>,
}

/// Request to clone a 2-tier zero-VT gravel road + roadside verge blend MIC from
/// `MI_WalesServiceParkGravelRoad` (base, `M_RoadSurface_Layered`) and
/// `MI_WalesServiceParkRoadside` (leaf, `parent_override = Some(base)`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GravelRoadsideTrimCloneRequest {
    pub target_package_path: String,
    pub target_object_name: String,
    /// Optional parent MIC `(package_path, object_name)` override (retargets `Parent` import).
    pub parent_override: Option<(String, String)>,
    /// Primary gravel road surface (`Layer1_*`, also mirrored to `Layer2/3` when `secondary_gravel` is empty).
    pub gravel_base: TerrainPbrLayerSpec,
    /// Optional secondary verge/coarse gravel (`Layer2_*` / `Layer3_*`).
    pub secondary_gravel: TerrainPbrLayerSpec,
    /// External terrain ground layer (`Material1{Color,Normal,Packed}`, `Material1Size`).
    pub external_terrain: TerrainPbrLayerSpec,
    /// Matched `Material1Specular` & `Material1SpecularMask` (default `0.08`, matching matte terrain).
    pub material1_specular: Option<f32>,
}

/// Request to clone a zero-VT roadside blend `MaterialInstanceConstant` from
/// `MI_MunsterAsphalt1Side_ServicePark` (leaf) or `MI_MunsterAsphalt1SideFirstChildOuter` (mid).
///
/// Verified `SM_AlsaceServiceParkTerrain` contract: `TrimExternalBlend = true`,
/// `TrimExternalBlendUseVC = false`, `EnableMaterial2..9 = false`, `UseGlobalTileNormal = false`.
/// The roadside blend runs across `UV0.U` (`~0.18` asphalt -> `1.0` external terrain `Material1`),
/// with zero Virtual Textures required. Use `parent_override` to chain
/// `RoadSide (ServicePark) -> RoadTrimMid (FirstChildOuter) -> RoadBase (MI_MunsterAsphalt1)`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AsphaltRoadsideTrimCloneRequest {
    pub target_package_path: String,
    pub target_object_name: String,
    /// Optional parent MIC `(package_path, object_name)` override (retargets `Parent` import).
    pub parent_override: Option<(String, String)>,
    /// Optional asphalt road textures (applied when donor exposes `Base_Tex*`).
    pub asphalt: TerrainPbrLayerSpec,
    /// Optional gravel verge trim textures (applied when donor exposes `Trim_Tex*`).
    pub trim_gravel: TerrainPbrLayerSpec,
    /// External terrain ground layer (`Material1{Color,Normal,Packed}`, `Material1Size`).
    pub external_terrain: TerrainPbrLayerSpec,
    /// Optional road `Base_Tint` / `Base_Tint_Exterior` override (default `[0.85, 0.85, 0.85, 0.0]`,
    /// matching official `MI_MunsterAsphalt1`'s `Base_Tint.A = 0.0`).
    pub asphalt_tint: Option<[f32; 4]>,
}

/// Convert normalized 4-layer terrain splat weights `[w1, w2, w3, w4]` into UE5
/// `FColorVertexBuffer` BGRA8 `[B, G, R, A]` for `M_ServiceParkTerrain` (`MF_Terrain4MatBlendVC`).
///
/// Backward-compatible wrapper over [`encode_service_park_terrain_vc_bgra_with_macro`] with
/// `w_macro = 0.0` (so `R = 255` completely replaces the blurry `DetailColorMap` base with
/// razor-sharp `Material1..4`).
pub fn encode_service_park_terrain_vc_bgra(weights: [f32; 4]) -> [u8; 4] {
    encode_service_park_terrain_vc_bgra_with_macro(0.0, weights)
}

/// Convert normalized 5-channel terrain splat weights `w_macro + [w1, w2, w3, w4]` into UE5
/// `FColorVertexBuffer` BGRA8 `[B, G, R, A]` for `M_ServiceParkTerrain` (`MF_Terrain4MatBlendVC`).
///
/// Binary-verified against `WalesServicePark.umap` and `AlsaceServicePark.umap`:
/// `MF_Terrain4MatBlendVC` evaluates `lerp(lerp(lerp(lerp(Macro, M1, R), M2, G), M3, B), M4, A)`.
/// Setting `A = w4`, `B = w3 / (w_macro + w1 + w2 + w3)`, `G = w2 / (w_macro + w1 + w2)`,
/// `R = w1 / (w_macro + w1)` reproduces the exact linear blend
/// `w_macro * Macro + w1 * M1 + w2 * M2 + w3 * M3 + w4 * M4` across all 5 channels.
/// Out-of-top-4 / `.PWS` Layer 0 weights ride the `DetailColorMap` macro channel (`w_macro`), and
/// `w_macro = 0` keeps `R = 255` (pure `Material1`) backward-compatible.
pub fn encode_service_park_terrain_vc_bgra_with_macro(w_macro: f32, weights: [f32; 4]) -> [u8; 4] {
    let macro_w = if w_macro.is_finite() {
        w_macro.max(0.0)
    } else {
        0.0
    };
    let layers = weights.map(|w| if w.is_finite() { w.max(0.0) } else { 0.0 });
    let sum = macro_w + layers[0] + layers[1] + layers[2] + layers[3];
    if sum <= 1e-6 {
        // Pure Material1 (R = 255), never blurry DetailColorMap (R = 0).
        return [0, 0, 255, 0];
    }
    let inv = 1.0 / sum;
    let m = macro_w * inv;
    let [w1, w2, w3, w4] = layers.map(|w| w * inv);
    let a = w4.clamp(0.0, 1.0);
    let denom3 = m + w1 + w2 + w3;
    let b = if denom3 > 1e-6 {
        (w3 / denom3).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let denom2 = m + w1 + w2;
    let g = if denom2 > 1e-6 {
        (w2 / denom2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let denom1 = m + w1;
    let r = if denom1 > 1e-6 {
        (w1 / denom1).clamp(0.0, 1.0)
    } else if m <= 1e-6 {
        // Macro share is zero: emit R=255 so the chain replaces `DetailColorMap` completely
        // (pure Material2..4 still evaluate exactly because G/B/A renormalize over M1..).
        1.0
    } else {
        0.0
    };
    let to_u8 = |v: f32| (v * 255.0).round().clamp(0.0, 255.0) as u8;
    // UE5 FColor layout in memory is BGRA8: [B, G, R, A].
    [to_u8(b), to_u8(g), to_u8(r), to_u8(a)]
}

/// Discovered parameter binding inside a cooked UE 5.6 `MaterialInstanceConstant` `.uexp`.
#[derive(Debug, Clone, PartialEq)]
pub enum MaterialParamValue {
    Scalar {
        offset: usize,
        value: f32,
    },
    Vector {
        offset: usize,
        value: [f32; 4],
    },
    Texture {
        offset: usize,
        import_index: i32,
        package_path: String,
        object_name: String,
    },
}

/// Discovered texture parameter slot names inside a donor `MaterialInstanceConstant`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DonorTextureSlots {
    pub base_color: Option<String>,
    pub normal: Option<String>,
    pub orm: Option<String>,
    pub emissive: Option<String>,
}

/// High-level request for cloning any official ACR 0.7 donor `MaterialInstanceConstant`
/// (Opaque `M_Simple`, Masked `M_MasterMaskedSurfaces`, Decal `M_MasterDecals`, Asphalt
/// `M_AsphaltMaster_Adv`, Gravel `M_RoadSurface_Layered`, `Water_Material`, or Emissive `M_Simple`)
/// with optional diffuse/normal/ORM/emissive textures and optional tint/tiling overrides.
#[derive(Debug, Clone, Default)]
pub struct TextureCloneRequest {
    pub target_package_path: String,
    pub target_object_name: String,
    /// Optional diffuse / base-color `(package_path, object_name)`.
    pub diffuse: Option<(String, String)>,
    /// Optional normal map `(package_path, object_name)`. When `None`, donor's default normal is kept.
    pub normal: Option<(String, String)>,
    /// Optional Linear ORM `_L` `(package_path, object_name)`. When `None`, donor's default ORM is kept.
    pub orm: Option<(String, String)>,
    /// Optional emissive map `(package_path, object_name)` for night lamps/windows.
    pub emissive: Option<(String, String)>,
    /// Optional emissive color multiplier `[r, g, b, a]` (e.g. `[6.0, 5.0, 3.0, 1.0]`).
    pub emissive_color: Option<[f32; 4]>,
    /// Optional RGBA tint (`[1.0, 1.0, 1.0, 1.0]` neutralizes non-unit donor tints like `0.48`, `0.5`, `1.4`, `2.4`).
    pub tint_rgba: Option<[f32; 4]>,
    /// Optional UV tiling scalar applied when the donor exposes a tiling parameter.
    pub uv_tiling: Option<f32>,
    /// Optional `Global_ColorIntensity` scalar override (`None` normalizes to `1.0`).
    /// Terrain tile `M_Simple` materials use `1.5` to match legacy `MI_Terrain_*`.
    pub global_color_intensity: Option<f32>,
    /// Optional detail normal map `(package_path, object_name)` bound to `Simple_Normal_Texture_Detail`
    /// on donors with `Simple_Use_Detail_Normal = true` (e.g. `MI_MonBolStoneWallB`).
    pub detail_normal: Option<(String, String)>,
    /// Optional `DetailNormalTiling` scalar (e.g. `32.0` for close-up terrain micro-detail).
    pub detail_normal_tiling: Option<f32>,
    /// Optional `DetailNormalStrength` scalar (e.g. `0.85`). When both `detail_normal` and
    /// `detail_normal_strength` are `None` on a `DetailNormalStrength`-bearing donor (such as
    /// `MI_MonBolStoneWallB`), `DetailNormalStrength` is forced to `0.0` so stone-wall detail
    /// normals never bleed onto smooth props.
    pub detail_normal_strength: Option<f32>,
    /// Optional `Simple_Normal_Texture_Global` override `(package_path, object_name)` on donors
    /// that expose it (e.g. `MI_MonBolStoneWallB`). When `None`, the donor's binding is preserved.
    pub global_normal_texture: Option<(String, String)>,
    /// Optional `Specular` scalar override on `M_Simple` and `M_MasterDecals` donors. Patches
    /// in-place when present (e.g. `MI_WalesGravelScatter`) or inserts a new
    /// `FScalarParameterValue` entry when absent (e.g. `MI_ItaLivPoles`, `MI_MonBolStoneWallB`,
    /// `MI_SaverneMeshDecals0203Drainage1`).
    pub specular: Option<f32>,
    /// Optional decal `RoughnessMin` override (default `0.0` on `M_MasterDecals` donors).
    pub decal_roughness_min: Option<f32>,
    /// Optional decal `RoughnessMax` override (default `1.0` on `M_MasterDecals` donors).
    /// Puddles/wet decals keep the official matte `MI_AsphaltPuddleIrregular_00` baseline so
    /// dynamic weather wetness, not a hardcoded gloss clamp, drives reflections.
    pub decal_roughness_max: Option<f32>,
    /// Optional secondary gravel layer (`Layer2_*` / `Layer3_*`) when cloning `M_RoadSurface_Layered`.
    pub secondary_layer: Option<TerrainPbrLayerSpec>,
}

/// Pure-Rust binary UE 5.6 `MaterialInstanceConstant` donor cloner & inspector.
/// Updates `FolderName`, `NameMap`, `ImportMap` texture references, and scalar/vector/texture
/// parameter overrides in-place while preserving the stock cooked shader resource tail byte-for-byte!
#[derive(Debug, Clone)]
pub struct MaterialInstanceCloner {
    pub header: UAssetHeader,
    pub raw_uexp: Vec<u8>,
}

impl MaterialInstanceCloner {
    pub fn open_donor(uasset_path: &Path) -> Result<Self> {
        let uasset = fs::read(uasset_path)
            .with_context(|| format!("Failed to read donor {}", uasset_path.display()))?;
        let uexp_path = uasset_path.with_extension("uexp");
        let uexp = fs::read(&uexp_path)
            .with_context(|| format!("Failed to read donor {}", uexp_path.display()))?;
        Self::from_donor_bytes(&uasset, uexp)
    }

    pub fn from_donor_bytes(uasset: &[u8], uexp: Vec<u8>) -> Result<Self> {
        let header = UAssetHeader::parse(uasset)?;
        if header.exports.is_empty() {
            bail!("Donor MaterialInstanceConstant has no exports");
        }
        Ok(Self {
            header,
            raw_uexp: uexp,
        })
    }

    /// Return the donor's parent `Material` or `MaterialInstanceConstant` `(package_path, object_name)`.
    pub fn parent_material(&self) -> Option<(String, String)> {
        for imp in &self.header.imports {
            let cls = self.header.name_at(imp.class_name.0).unwrap_or("");
            let obj = self.header.name_at(imp.object_name.0).unwrap_or("");
            if (cls == "Material" || cls == "MaterialInstanceConstant")
                && !obj.starts_with("Default__")
            {
                let pkg = if imp.outer_index < 0 {
                    self.header
                        .imports
                        .get((-imp.outer_index - 1) as usize)
                        .and_then(|o| self.header.name_at(o.object_name.0))
                        .unwrap_or("")
                        .to_string()
                } else {
                    String::new()
                };
                return Some((pkg, obj.to_string()));
            }
        }
        None
    }

    /// Resolve this donor's canonical base-color, normal, and ORM texture parameter names across
    /// all official ACR 0.7 master archetypes (`M_Simple`, `M_MasterMaskedSurfaces`, `M_MasterDecals`,
    /// `M_TerrainMaster_light`, `M_AsphaltMaster_Adv`).
    pub fn resolve_texture_slots(&self) -> DonorTextureSlots {
        let params = self.inspect_parameters();
        let find_tex = |candidates: &[&str]| -> Option<String> {
            candidates.iter().find_map(|&name| {
                matches!(params.get(name), Some(MaterialParamValue::Texture { .. }))
                    .then(|| name.to_string())
            })
        };
        DonorTextureSlots {
            base_color: find_tex(&[
                "Simple_BaseColor_Texture",
                "Texture Color/Opacity",
                "ColorOpacity",
                "Base_TexColor",
                "Layer1_BaseColor",
                "Color",
                "BaseColor",
            ]),
            normal: find_tex(&[
                "Simple_Normal_Texture",
                "Texture Normal",
                "Normal",
                "NormalRoughness",
                "Base_TexNormal",
                "Layer1_Normal",
            ]),
            orm: find_tex(&[
                "Simple_OcclRoughMet_Texture",
                "Texture AO/Rough/Metal",
                "ORM",
                "Base_TexPacked",
                "Layer1_Packed",
                "Packed",
            ]),
            emissive: find_tex(&["Simple_Emissive_Texture", "EmissiveTexture", "Emissive"]),
        }
    }

    /// Build a [`MaterialCloneSpec`] tailored to this donor's actual parameter names, skipping
    /// omitted optional textures (`normal`/`orm`/`emissive = None`) cleanly and normalizing donor
    /// tint/intensity multipliers (`Simple_BaseColorTintMultiply`, `BaseColorMultiply`, `Base_Tint`,
    /// `Base_Tint_Exterior`, `Global_ColorIntensity`).
    pub fn build_clone_spec_for_textures(&self, req: &TextureCloneRequest) -> MaterialCloneSpec {
        let params = self.inspect_parameters();
        let slots = self.resolve_texture_slots();
        let mut spec = MaterialCloneSpec {
            target_package_path: req.target_package_path.clone(),
            target_object_name: req.target_object_name.clone(),
            ..Default::default()
        };

        if let (Some(slot), Some(tex)) = (slots.base_color, req.diffuse.as_ref()) {
            spec.texture_overrides.insert(slot, tex.clone());
        }
        if let (Some(slot), Some(tex)) = (slots.normal, req.normal.as_ref()) {
            spec.texture_overrides.insert(slot, tex.clone());
        }
        if let (Some(slot), Some(tex)) = (slots.orm, req.orm.as_ref()) {
            spec.texture_overrides.insert(slot, tex.clone());
        }
        if let (Some(slot), Some(tex)) = (slots.emissive, req.emissive.as_ref()) {
            spec.texture_overrides.insert(slot, tex.clone());
        }
        if let Some(emissive_rgba) = req.emissive_color
            && matches!(
                params.get("Simple_Emissive_Color"),
                Some(MaterialParamValue::Vector { .. })
            )
        {
            spec.vector_overrides
                .insert("Simple_Emissive_Color".to_string(), emissive_rgba);
        }

        let is_asphalt_master = self
            .parent_material()
            .is_some_and(|(_, p)| p == "M_AsphaltMaster_Adv")
            || params.contains_key("BaseVariation_TexColor");
        let is_gravel_master = self
            .parent_material()
            .is_some_and(|(_, p)| p == "M_RoadSurface_Layered")
            || params.contains_key("Layer1_BaseColor");
        let is_decal_master = self
            .parent_material()
            .is_some_and(|(_, p)| p.contains("MasterDecals"))
            || (params.contains_key("ColorOpacity") && params.contains_key("AlbedoControls"));
        if is_asphalt_master {
            apply_asphalt_master_overrides(&mut spec, &params, req);
        } else if is_gravel_master {
            apply_gravel_master_overrides(&mut spec, &params, req);
        } else {
            let tint = req.tint_rgba.unwrap_or([1.0, 1.0, 1.0, 1.0]);
            for tint_param in [
                "Simple_BaseColorTintMultiply",
                "BaseColorMultiply",
                "Base_Tint",
                "Base_Tint_Exterior",
                "DiffuseColor",
            ] {
                if matches!(
                    params.get(tint_param),
                    Some(MaterialParamValue::Vector { .. })
                ) {
                    spec.vector_overrides.insert(tint_param.to_string(), tint);
                }
            }
            if is_decal_master {
                apply_decal_master_overrides(&mut spec, &params, &self.header, &self.raw_uexp, req);
            }
        }
        if matches!(
            params.get("Global_ColorIntensity"),
            Some(MaterialParamValue::Scalar { .. })
        ) {
            spec.scalar_overrides.insert(
                "Global_ColorIntensity".to_string(),
                req.global_color_intensity.unwrap_or(1.0),
            );
        }
        if let Some(specular) = req.specular {
            if matches!(
                params.get("Specular"),
                Some(MaterialParamValue::Scalar { .. })
            ) {
                spec.scalar_overrides
                    .insert("Specular".to_string(), specular);
            } else if is_decal_master
                || self.parent_material().is_some_and(|(_, p)| p == "M_Simple")
            {
                spec.scalar_inserts.insert("Specular".to_string(), specular);
            }
        }
        apply_detail_normal_and_tiling_overrides(
            &mut spec,
            &params,
            req,
            is_asphalt_master || is_gravel_master,
        );
        spec
    }

    /// Clone this donor for the requested textures/tint/tiling in a single call.
    pub fn clone_for_textures(&self, req: &TextureCloneRequest) -> Result<(Vec<u8>, Vec<u8>)> {
        let spec = self.build_clone_spec_for_textures(req);
        self.clone_binary(&spec)
    }

    /// Return `true` if this donor uses `M_SpeedTree` (`MSM_TwoSidedFoliage`).
    pub fn is_speed_tree_foliage(&self) -> bool {
        self.parent_material()
            .is_some_and(|(_, p)| p == "M_SpeedTree")
            || {
                let params = self.inspect_parameters();
                params.contains_key("ColorOpacity") && params.contains_key("Subsurface")
            }
    }

    /// Return `true` if this donor uses `M_MasterGlassSimple` (`MSM_ThinTranslucent`).
    pub fn is_glass_master(&self) -> bool {
        self.parent_material()
            .is_some_and(|(_, p)| p == "M_MasterGlassSimple")
    }

    /// Return `true` if this donor uses ACR's `M_Water` or UE's `Water_Material`.
    pub fn is_water_master(&self) -> bool {
        self.parent_material()
            .is_some_and(|(_, p)| p == "M_Water" || p == "Water_Material")
    }

    /// Build a [`MaterialCloneSpec`] for a stock ACR `M_Water` (e.g. `MI_LoutrakiOcean`) or
    /// `Water_Material` (`Water_FarMesh`) donor, overriding only parameters present in the donor.
    pub fn build_water_surface_spec(&self, req: &WaterSurfaceCloneRequest) -> MaterialCloneSpec {
        let params = self.inspect_parameters();
        let mut spec = MaterialCloneSpec {
            target_package_path: req.target_package_path.clone(),
            target_object_name: req.target_object_name.clone(),
            ..Default::default()
        };
        if let Some(color) = req.water_color
            && matches!(
                params.get("WaterColor"),
                Some(MaterialParamValue::Vector { .. })
            )
        {
            spec.vector_overrides
                .insert("WaterColor".to_string(), color);
        }
        if let Some(absorption) = req.absorption
            && matches!(
                params.get("Absorption"),
                Some(MaterialParamValue::Vector { .. })
            )
        {
            spec.vector_overrides
                .insert("Absorption".to_string(), absorption);
        }
        for (name, val_opt) in [
            ("WaveSize", req.wave_size_cm),
            ("GlobalWaveStrength", req.global_wave_strength),
            ("NearWaveStrength", req.near_wave_strength),
            ("MidWaveStrength", req.mid_wave_strength),
            ("FarWaveStrength", req.far_wave_strength),
            // Exact parameter names inside ACR's `M_Water` omit the second `i`.
            ("WaterAbsorbingCoefficent", req.absorbing_coefficient),
            ("WaterScatteringCoefficent", req.scattering_coefficient),
            ("WaterPhaseG", req.phase_g),
        ] {
            if let Some(val) = val_opt
                && matches!(params.get(name), Some(MaterialParamValue::Scalar { .. }))
            {
                spec.scalar_overrides.insert(name.to_string(), val);
            }
        }
        spec
    }

    /// Clone a stock ACR `M_Water` or `Water_Material` river/stream/pond donor in a single call.
    pub fn clone_water_surface(
        &self,
        req: &WaterSurfaceCloneRequest,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let spec = self.build_water_surface_spec(req);
        self.clone_binary(&spec)
    }

    /// Return the `Subsurface` texture parameter name when present (e.g. `M_SpeedTree` donors).
    pub fn subsurface_slot(&self) -> Option<String> {
        matches!(
            self.inspect_parameters().get("Subsurface"),
            Some(MaterialParamValue::Texture { .. })
        )
        .then(|| "Subsurface".to_string())
    }

    /// Zero every present `M_SpeedTree` wind/ripple scalar parameter on `spec`.
    pub fn zero_speed_tree_wind(
        spec: &mut MaterialCloneSpec,
        params: &BTreeMap<String, MaterialParamValue>,
    ) {
        for &name in SPEED_TREE_WIND_SCALARS {
            if matches!(params.get(name), Some(MaterialParamValue::Scalar { .. })) {
                spec.scalar_overrides.insert(name.to_string(), 0.0);
            }
        }
    }

    /// Build a [`MaterialCloneSpec`] for a stock ACR `M_SpeedTree` foliage donor such as
    /// `MI_Olivetree01OliveleafMat`, overriding `ColorOpacity`, `NormalRoughness`, `Subsurface`,
    /// optional `AO Min`/`AO Max`, and optionally zeroing all wind/ripple motion scalars.
    ///
    /// Note: verified against `MI_Olivetree01OliveleafMat.uexp` that `CameraFadeEnable` is a
    /// `StaticSwitchParameter` (`true` at offset `1400`) backed by the compiled shader map —
    /// left untouched because no `CameraFadeEnable = false` donor permutation exists in
    /// `work/acr/`, and `Camera Fade Start` / `Camera Fade End` are absent from the donor's
    /// `ScalarParameterValues` override array (and `OpacityMaskClipValue = 0.3333` sits in
    /// `BasePropertyOverrides` at offset `1372`).
    pub fn build_foliage_two_sided_spec(
        &self,
        req: &FoliageTwoSidedCloneRequest,
    ) -> MaterialCloneSpec {
        let params = self.inspect_parameters();
        let mut spec = MaterialCloneSpec {
            target_package_path: req.target_package_path.clone(),
            target_object_name: req.target_object_name.clone(),
            ..Default::default()
        };
        for (slot, tex_opt) in [
            ("ColorOpacity", req.color_opacity.as_ref()),
            ("NormalRoughness", req.normal_roughness.as_ref()),
            ("Subsurface", req.subsurface.as_ref()),
        ] {
            if let Some(tex) = tex_opt
                && matches!(params.get(slot), Some(MaterialParamValue::Texture { .. }))
            {
                spec.texture_overrides.insert(slot.to_string(), tex.clone());
            }
        }
        if req.disable_wind {
            Self::zero_speed_tree_wind(&mut spec, &params);
        }
        for (name, val_opt) in [
            ("AO Min", req.ao_min),
            ("AO Max", req.ao_max),
            ("AO Pow Pre", req.ao_pow_pre),
        ] {
            if let Some(val) = val_opt
                && matches!(params.get(name), Some(MaterialParamValue::Scalar { .. }))
            {
                spec.scalar_overrides.insert(name.to_string(), val);
            }
        }
        spec
    }

    /// Clone a stock ACR `M_SpeedTree` foliage donor in a single call.
    pub fn clone_foliage_two_sided(
        &self,
        req: &FoliageTwoSidedCloneRequest,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let spec = self.build_foliage_two_sided_spec(req);
        self.clone_binary(&spec)
    }

    /// Build a [`MaterialCloneSpec`] for a stock ACR `M_MasterGlassSimple` donor such as
    /// `MI_MonBolHotelAGlass` or `MI_LightPoleBGlass`, overriding only parameters present in the donor.
    pub fn build_glass_spec(&self, req: &GlassCloneRequest) -> MaterialCloneSpec {
        let params = self.inspect_parameters();
        let mut spec = MaterialCloneSpec {
            target_package_path: req.target_package_path.clone(),
            target_object_name: req.target_object_name.clone(),
            ..Default::default()
        };
        if let Some(color) = req.color
            && matches!(params.get("Color"), Some(MaterialParamValue::Vector { .. }))
        {
            spec.vector_overrides.insert("Color".to_string(), color);
        }
        for (name, val_opt) in [
            ("Opacity", req.opacity),
            ("NoiseTiling", req.noise_tiling),
            ("Metal", req.metal),
            ("Refraction", req.refraction),
            ("Specular", req.specular),
        ] {
            if let Some(val) = val_opt
                && matches!(params.get(name), Some(MaterialParamValue::Scalar { .. }))
            {
                spec.scalar_overrides.insert(name.to_string(), val);
            }
        }
        spec
    }

    /// Clone a stock ACR `M_MasterGlassSimple` donor in a single call.
    pub fn clone_glass(&self, req: &GlassCloneRequest) -> Result<(Vec<u8>, Vec<u8>)> {
        let spec = self.build_glass_spec(req);
        self.clone_binary(&spec)
    }

    /// Build a [`MaterialCloneSpec`] for a world-Z-up snow-rock donor (`MI_SweVarWarehouseGProps02`,
    /// `M_MasterBuildings` with cooked `EnableSnowLayer = true` + `WorldAligned VPW = false`),
    /// patching `Tex Color` / `Tex Normal` / `Tex Packed` and neutralizing `Color Mult` and
    /// `AlbedoControls` when present on the donor.
    pub fn build_snow_rock_spec(&self, req: &SnowRockCloneRequest) -> MaterialCloneSpec {
        let params = self.inspect_parameters();
        let mut spec = MaterialCloneSpec {
            target_package_path: req.target_package_path.clone(),
            target_object_name: req.target_object_name.clone(),
            ..Default::default()
        };
        for (slot, tex_opt) in [
            ("Tex Color", Some(&req.base_color)),
            ("Tex Normal", req.normal.as_ref()),
            ("Tex Packed", req.packed_orm.as_ref()),
        ] {
            if let Some(tex) = tex_opt
                && matches!(params.get(slot), Some(MaterialParamValue::Texture { .. }))
            {
                spec.texture_overrides.insert(slot.to_string(), tex.clone());
            }
        }
        for (name, neutral) in [
            ("Color Mult", [1.0, 1.0, 1.0, 1.0]),
            ("AlbedoControls", [1.0, 1.0, 1.0, 0.0]),
        ] {
            if matches!(params.get(name), Some(MaterialParamValue::Vector { .. })) {
                spec.vector_overrides.insert(name.to_string(), neutral);
            }
        }
        spec
    }

    /// Clone a world-Z-up snow-rock donor (`MI_SweVarWarehouseGProps02`) in a single call,
    /// preserving its cooked `EnableSnowLayer = true` static-switch shader tail byte-for-byte.
    pub fn clone_snow_rock(&self, req: &SnowRockCloneRequest) -> Result<(Vec<u8>, Vec<u8>)> {
        let spec = self.build_snow_rock_spec(req);
        self.clone_binary(&spec)
    }

    /// Return `true` if this donor exposes `Mat3` world-up top-blending parameters
    /// (e.g. `MI_MonSisCliffParent`, zero-VT / zero-VC per-pixel world-up snow rock).
    pub fn is_world_up_snow_rock_donor(&self) -> bool {
        let params = self.inspect_parameters();
        params.contains_key("Mat1_BaseColor(B)")
            && params.contains_key("Mat3TextureColor")
            && params.contains_key("Mat3_AdditionalBlendFromTop_Amount")
            && params.contains_key("Mat3_AdditionalBlendFromTop_Sharpness")
    }

    /// Build a [`MaterialCloneSpec`] for a zero-VT, zero-VC per-pixel world-up snow rock donor
    /// (`MI_MonSisCliffParent`), binding the rock's own `.P3D` `UV0` maps onto `Mat1` (and
    /// mirroring onto `Mat2`) and the powdery Nordic snow cap onto world-space `Mat3`.
    pub fn build_world_up_snow_rock_spec(
        &self,
        req: &WorldUpSnowRockCloneRequest,
    ) -> MaterialCloneSpec {
        let params = self.inspect_parameters();
        let mut spec = MaterialCloneSpec {
            target_package_path: req.target_package_path.clone(),
            target_object_name: req.target_object_name.clone(),
            ..Default::default()
        };
        apply_two_tileable_world_up_snow_overrides(&mut spec, &params, req);
        spec
    }

    /// Clone a zero-VT per-pixel world-up snow rock donor (`MI_MonSisCliffParent`) in a single
    /// call, preserving its cooked static switches (`EnableMat3 = true`,
    /// `Mat3_AdditionalBlendFromTop = true`, `EnableTerrainMaterialBlend = false`,
    /// `VertexPaintBlend_Enable = false`) and shader tail byte-for-byte.
    pub fn clone_world_up_snow_rock(
        &self,
        req: &WorldUpSnowRockCloneRequest,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let spec = self.build_world_up_snow_rock_spec(req);
        self.clone_binary(&spec)
    }

    /// Return `true` if this donor is a zero-VT `M_MasterMaskedSurfaces` material instance
    /// suitable for masked road overlays (e.g. `MI_MetalConstructionFenceAOpacity`:
    /// `Texture Color/Opacity`, `Texture Normal`, `Texture AO/Rough/Metal`, `Tiling`,
    /// zero Virtual Textures, zero `PM_WallMetalPole`).
    pub fn is_masked_road_donor(&self) -> bool {
        if self
            .parent_material()
            .is_none_or(|(_, p)| p != "M_MasterMaskedSurfaces")
        {
            return false;
        }
        if self
            .header
            .names
            .iter()
            .any(|n| n.contains("VT_") || n.contains("VirtualTexture"))
        {
            return false;
        }
        let params = self.inspect_parameters();
        matches!(
            params.get("Texture Color/Opacity"),
            Some(MaterialParamValue::Texture { .. })
        ) && matches!(
            params.get("Texture Normal"),
            Some(MaterialParamValue::Texture { .. })
        ) && matches!(
            params.get("Texture AO/Rough/Metal"),
            Some(MaterialParamValue::Texture { .. })
        ) && matches!(
            params.get("Tiling"),
            Some(MaterialParamValue::Scalar { .. })
        )
    }

    /// Clone a zero-VT `M_MasterMaskedSurfaces` donor (e.g. `MI_MetalConstructionFenceAOpacity`)
    /// into a masked road overlay MIC, binding the three PBR texture slots, forcing `Tiling = 1.0`,
    /// leaving `OpacityPowerClose/Far` at `1.0` and `Simple_BaseColorTintMultiply = [1,1,1,1]`
    /// when present, and keeping the cooked `.uexp` shader tail byte-identical.
    pub fn clone_masked_road_surface(
        &self,
        package_path: &str,
        asset_name: &str,
        base_color_tex: (&str, &str),
        normal_tex: (&str, &str),
        orm_tex: (&str, &str),
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        self.clone_masked_road_surface_with_specular(
            package_path,
            asset_name,
            base_color_tex,
            normal_tex,
            orm_tex,
            None,
        )
    }

    /// Variant of [`Self::clone_masked_road_surface`] that optionally overrides or inserts
    /// `Global_SpecularIntensity` (verified live scalar on `M_MasterMaskedSurfaces`, default
    /// `1.0` -> UE5 `Specular = 0.50`) so gravel/dirt road overlays match `Section 0` matte
    /// Fresnel (`0.16` -> `0.08`) while snow overlays stay untouched (`None`).
    pub fn clone_masked_road_surface_with_specular(
        &self,
        package_path: &str,
        asset_name: &str,
        base_color_tex: (&str, &str),
        normal_tex: (&str, &str),
        orm_tex: (&str, &str),
        global_specular_intensity: Option<f32>,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        if !self.is_masked_road_donor() {
            bail!(
                "Donor is not a zero-VT M_MasterMaskedSurfaces masked road donor with Color/Normal/ORM + Tiling slots"
            );
        }
        let params = self.inspect_parameters();
        let mut spec = MaterialCloneSpec {
            target_package_path: package_path.to_string(),
            target_object_name: asset_name.to_string(),
            ..Default::default()
        };
        spec.texture_overrides.insert(
            "Texture Color/Opacity".to_string(),
            (base_color_tex.0.to_string(), base_color_tex.1.to_string()),
        );
        spec.texture_overrides.insert(
            "Texture Normal".to_string(),
            (normal_tex.0.to_string(), normal_tex.1.to_string()),
        );
        spec.texture_overrides.insert(
            "Texture AO/Rough/Metal".to_string(),
            (orm_tex.0.to_string(), orm_tex.1.to_string()),
        );
        spec.scalar_overrides.insert("Tiling".to_string(), 1.0);
        if let Some(spec_intensity) = global_specular_intensity {
            if matches!(
                params.get("Global_SpecularIntensity"),
                Some(MaterialParamValue::Scalar { .. })
            ) {
                spec.scalar_overrides
                    .insert("Global_SpecularIntensity".to_string(), spec_intensity);
            } else {
                spec.scalar_inserts
                    .insert("Global_SpecularIntensity".to_string(), spec_intensity);
            }
        }
        for name in ["OpacityPowerClose", "OpacityPowerFar"] {
            if matches!(params.get(name), Some(MaterialParamValue::Scalar { .. })) {
                spec.scalar_overrides.insert(name.to_string(), 1.0);
            }
        }
        if matches!(
            params.get("Simple_BaseColorTintMultiply"),
            Some(MaterialParamValue::Vector { .. })
        ) {
            spec.vector_overrides.insert(
                "Simple_BaseColorTintMultiply".to_string(),
                [1.0, 1.0, 1.0, 1.0],
            );
        }
        self.clone_binary(&spec)
    }

    /// Build a [`MaterialCloneSpec`] for a zero-VT 4-layer world-space terrain MIC cloned from
    /// `MI_WalesTerrainServicePark` or `MI_AlsaceServiceParkTerrain` (`M_ServiceParkTerrain`).
    ///
    /// Neutralizes Wales/Alsace macro luminosity, flow/slope tints, and per-layer albedo dimming
    /// so any WRCG stage's top 4 ground PBR layers and per-tile macro albedo/normal render cleanly.
    pub fn build_service_park_terrain_spec(
        &self,
        req: &ServiceParkTerrainCloneRequest,
    ) -> MaterialCloneSpec {
        let params = self.inspect_parameters();
        let mut spec = MaterialCloneSpec {
            target_package_path: req.target_package_path.clone(),
            target_object_name: req.target_object_name.clone(),
            ..Default::default()
        };

        for (i, layer) in req.layers.iter().enumerate() {
            let n = i + 1;
            let mut style = TerrainLayerStyle::for_layer(n);
            if let Some(specular) = req.layer_specular {
                style.specular = specular;
            }
            apply_numbered_terrain_layer(&mut spec, &params, n, layer, style);
        }

        // Bind far-zone T_Near_{C,N,L} to Material1 so distant hills match the stage instead of Alsace grass.
        let base_layer = &req.layers[0];
        for (slot, tex_opt) in [
            ("T_Near_C", base_layer.color.as_ref()),
            ("T_Near_N", base_layer.normal.as_ref()),
            ("T_Near_L", base_layer.packed_orm.as_ref()),
            ("DetailColorMap", req.detail_color_map.as_ref()),
            ("MacroNormal", req.macro_normal.as_ref()),
            ("T_MacroVarMask", req.macro_var_mask.as_ref()),
        ] {
            if let Some(tex) = tex_opt
                && matches!(params.get(slot), Some(MaterialParamValue::Texture { .. }))
            {
                spec.texture_overrides.insert(slot.to_string(), tex.clone());
            }
        }

        let neutral_scalars: [(&str, f32); 10] = [
            ("Color_Luminosity", SERVICE_PARK_TERRAIN_COLOR_LUMINOSITY),
            ("Color_Desaturation", 0.0),
            ("Hue Intensity", 0.0),
            ("Flow Mask Intensity", 0.0),
            ("Slope Mask Intensity", 0.0),
            ("Fade Offset", req.fade_offset_cm.unwrap_or(13_500.0)),
            ("Fade Lenght", req.fade_length_cm.unwrap_or(15_000.0)),
            ("BlendingNoiseContrast", 0.65),
            ("BlendingNoiseMultiply", 0.8),
            ("BlendingNoiseTiling1", 0.003),
        ];
        for (name, val) in neutral_scalars {
            if matches!(params.get(name), Some(MaterialParamValue::Scalar { .. })) {
                spec.scalar_overrides.insert(name.to_string(), val);
            }
        }
        for name in ["NearSpecular", "FarSpecular"] {
            if let Some(MaterialParamValue::Scalar { value, .. }) = params.get(name)
                && *value > SERVICE_PARK_TERRAIN_MAX_MACRO_SPECULAR
            {
                spec.scalar_overrides
                    .insert(name.to_string(), SERVICE_PARK_TERRAIN_MAX_MACRO_SPECULAR);
            }
        }
        spec
    }

    /// Clone `MI_WalesTerrainServicePark` / `MI_AlsaceServiceParkTerrain` in a single call.
    pub fn clone_service_park_terrain(
        &self,
        req: &ServiceParkTerrainCloneRequest,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let spec = self.build_service_park_terrain_spec(req);
        self.clone_binary(&spec)
    }

    /// Build a [`MaterialCloneSpec`] for a zero-VT roadside trim blend MIC cloned from
    /// `MI_MunsterAsphalt1Side_ServicePark` (leaf) or `MI_MunsterAsphalt1SideFirstChildOuter` (mid).
    pub fn build_asphalt_roadside_trim_spec(
        &self,
        req: &AsphaltRoadsideTrimCloneRequest,
    ) -> MaterialCloneSpec {
        let params = self.inspect_parameters();
        let mut spec = MaterialCloneSpec {
            target_package_path: req.target_package_path.clone(),
            target_object_name: req.target_object_name.clone(),
            parent_override: req.parent_override.clone(),
            ..Default::default()
        };

        // Optional road asphalt slots (present when donor is MI_MunsterAsphalt1).
        let dummy_tex_req = TextureCloneRequest {
            diffuse: req.asphalt.color.clone(),
            normal: req.asphalt.normal.clone(),
            orm: req.asphalt.packed_orm.clone(),
            uv_tiling: req.asphalt.size_m,
            tint_rgba: req.asphalt_tint,
            ..Default::default()
        };
        if params.contains_key("Base_TexColor") {
            for (slot, tex_opt) in [
                ("Base_TexColor", req.asphalt.color.as_ref()),
                ("Base_TexNormal", req.asphalt.normal.as_ref()),
                ("Base_TexPacked", req.asphalt.packed_orm.as_ref()),
            ] {
                if let Some(tex) = tex_opt
                    && matches!(params.get(slot), Some(MaterialParamValue::Texture { .. }))
                {
                    spec.texture_overrides.insert(slot.to_string(), tex.clone());
                }
            }
            apply_asphalt_master_overrides(&mut spec, &params, &dummy_tex_req);
        }

        // Gravel verge trim slots (present on MI_MunsterAsphalt1SideFirstChildOuter).
        for (slot, tex_opt) in [
            ("Trim_TexColor", req.trim_gravel.color.as_ref()),
            ("Trim_TexNormal", req.trim_gravel.normal.as_ref()),
            ("Trim_TexPacked", req.trim_gravel.packed_orm.as_ref()),
        ] {
            if let Some(tex) = tex_opt
                && matches!(params.get(slot), Some(MaterialParamValue::Texture { .. }))
            {
                spec.texture_overrides.insert(slot.to_string(), tex.clone());
            }
        }
        if let Some(tint) = req.asphalt_tint
            && matches!(
                params.get("Base_Tint_Exterior"),
                Some(MaterialParamValue::Vector { .. })
            )
        {
            spec.vector_overrides
                .insert("Base_Tint_Exterior".to_string(), tint);
        }
        // Section B `UV0.U` (`0.19..1.00`) mapped through donor `[0.30, 0.15, 0.13, 0.0]` hits
        // pure asphalt at the inner seam (`0.187`), thin gravel mid-blend, and 100% external
        // terrain `Material1` at the outer edge (`0.43`) so a thin rim feathers into crisp PBR ground.
        if matches!(
            params.get(ROADSIDE_TRIM_MASK_UV_PARAM),
            Some(MaterialParamValue::Vector { .. })
        ) {
            spec.vector_overrides.insert(
                ROADSIDE_TRIM_MASK_UV_PARAM.to_string(),
                ROADSIDE_TRIM_MASK_UV,
            );
        }

        // External terrain Layer 1 slots (matched bit-for-bit to M_ServiceParkTerrain's Material1).
        apply_numbered_terrain_layer(
            &mut spec,
            &params,
            1,
            &req.external_terrain,
            TerrainLayerStyle::for_layer(1),
        );
        spec
    }

    /// Clone `MI_MunsterAsphalt1Side_ServicePark` / `MI_MunsterAsphalt1SideFirstChildOuter` in one call.
    pub fn clone_asphalt_roadside_trim(
        &self,
        req: &AsphaltRoadsideTrimCloneRequest,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let spec = self.build_asphalt_roadside_trim_spec(req);
        self.clone_binary(&spec)
    }

    /// Build a [`MaterialCloneSpec`] for a 2-tier zero-VT gravel road + roadside verge blend MIC
    /// cloned from `MI_WalesServiceParkGravelRoad` (base) or `MI_WalesServiceParkRoadside` (leaf).
    pub fn build_gravel_roadside_trim_spec(
        &self,
        req: &GravelRoadsideTrimCloneRequest,
    ) -> MaterialCloneSpec {
        let params = self.inspect_parameters();
        let mut spec = MaterialCloneSpec {
            target_package_path: req.target_package_path.clone(),
            target_object_name: req.target_object_name.clone(),
            parent_override: req.parent_override.clone(),
            ..Default::default()
        };

        if params.contains_key("Layer1_BaseColor") {
            let dummy = TextureCloneRequest {
                diffuse: req.gravel_base.color.clone(),
                normal: req.gravel_base.normal.clone(),
                orm: req.gravel_base.packed_orm.clone(),
                secondary_layer: Some(req.secondary_gravel.clone()),
                ..Default::default()
            };
            for (slot, tex_opt) in [
                ("Layer1_BaseColor", req.gravel_base.color.as_ref()),
                ("Layer1_Normal", req.gravel_base.normal.as_ref()),
                ("Layer1_Packed", req.gravel_base.packed_orm.as_ref()),
            ] {
                if let Some(tex) = tex_opt
                    && matches!(params.get(slot), Some(MaterialParamValue::Texture { .. }))
                {
                    spec.texture_overrides.insert(slot.to_string(), tex.clone());
                }
            }
            apply_gravel_master_overrides(&mut spec, &params, &dummy);
        }

        // Rebind `Base_Tex*` (`T_AlsaceAsphalt1FlatGravel1_*` on `MI_WalesServiceParkRoadside`)
        // to the stage's gravel/verge layer so stock Alsace road textures never bleed through.
        let base_or_ext = if req.gravel_base.color.is_some() {
            &req.gravel_base
        } else {
            &req.external_terrain
        };
        for (slot, tex_opt) in [
            ("Base_TexColor", base_or_ext.color.as_ref()),
            ("Base_TexNormal", base_or_ext.normal.as_ref()),
            ("Base_TexPacked", base_or_ext.packed_orm.as_ref()),
            ("Grass3Color", req.external_terrain.color.as_ref()),
            ("Grass3Normal", req.external_terrain.normal.as_ref()),
            ("Grass3Packed", req.external_terrain.packed_orm.as_ref()),
            ("Grass Normal", req.external_terrain.normal.as_ref()),
        ] {
            if let Some(tex) = tex_opt
                && matches!(params.get(slot), Some(MaterialParamValue::Texture { .. }))
            {
                spec.texture_overrides.insert(slot.to_string(), tex.clone());
            }
        }
        if matches!(
            params.get("Base_Tint_Exterior"),
            Some(MaterialParamValue::Vector { .. })
        ) {
            spec.vector_overrides
                .insert("Base_Tint_Exterior".to_string(), [1.0, 1.0, 1.0, 0.0]);
        }
        // Donor `MasksA (T2d)`/`MasksB (T2d)` (`MI_WalesServiceParkRoadside` NameMap indices 36/37)
        // are Hafren South world-space terrain masks (`T_HafrenSouth1101_M1/M2`); bind the stock
        // neutral placeholder used by every official zero-VT ServicePark roadside
        // (`MI_MunsterAsphalt1Side_ServicePark`) so no unrelated Wales mask patches appear on any stage.
        for slot in ROADSIDE_TERRAIN_MASK_PARAMS {
            if matches!(params.get(slot), Some(MaterialParamValue::Texture { .. })) {
                spec.texture_overrides.insert(
                    slot.to_string(),
                    (
                        NEUTRAL_MASK_PLACEHOLDER.0.to_string(),
                        NEUTRAL_MASK_PLACEHOLDER.1.to_string(),
                    ),
                );
            }
        }

        // Rebind ALL `Material1..9` on `MI_WalesServiceParkRoadside` to `req.external_terrain`
        // and neutralize `AlbedoControls`/`RoughMin`/`RoughMax` so donor `MasksA`/`MasksB`
        // (`T_HafrenSouth1101_M1/M2`) can NEVER bleed stock CoarseRocks/AlsaceGreenGrass2 patches!
        let style = TerrainLayerStyle {
            specular: req.material1_specular.unwrap_or(0.08),
            ..Default::default()
        };
        for layer_n in 1..=9usize {
            apply_numbered_terrain_layer(&mut spec, &params, layer_n, &req.external_terrain, style);
            for (suffix, val) in [("RoughMin", 0.0f32), ("RoughMax", 1.0)] {
                let key = format!("Material{layer_n}{suffix}");
                if matches!(params.get(&key), Some(MaterialParamValue::Scalar { .. })) {
                    spec.scalar_overrides.insert(key, val);
                }
            }
        }
        spec
    }

    /// Clone `MI_WalesServiceParkGravelRoad` or `MI_WalesServiceParkRoadside` in one call.
    pub fn clone_gravel_roadside_trim(
        &self,
        req: &GravelRoadsideTrimCloneRequest,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let spec = self.build_gravel_roadside_trim_spec(req);
        self.clone_binary(&spec)
    }

    /// Inspect all scalar, vector, and texture parameter entries in the donor `.uexp`.
    pub fn inspect_parameters(&self) -> BTreeMap<String, MaterialParamValue> {
        let mut out = BTreeMap::new();
        // MaterialInstanceConstant properties live in the prefix of .uexp (well before the cooked shader tail).
        let scan_limit = self.raw_uexp.len().min(16_384);
        if scan_limit < 22 {
            return out;
        }

        // In UE 5.6 unversioned MIC properties, every Scalar/Vector/Texture parameter element is a
        // 3-slot struct (`ParameterInfo`, `ParameterValue`, `ExpressionGUID`) whose outer
        // `UnversionedHeader` is `00 07` (non-zero value) or `80 07 <mask>` (zero-masked value),
        // immediately followed by `FMaterialParameterInfo` (`00 07` + Name(8B) + Association(1B) + Index(4B)).
        // StaticSwitch parameters use a 4-slot outer header (`00 0B` / `80 0B`) and are excluded so
        // booleans are never misclassified as floats, and shader-blob bytes without a valid outer
        // header are rejected.
        for pos in 2..scan_limit.saturating_sub(20) {
            if self.raw_uexp[pos] != 0x00 || self.raw_uexp[pos + 1] != 0x07 {
                continue;
            }
            let outer_is_3slot_nonzero =
                self.raw_uexp[pos - 2] == 0x00 && self.raw_uexp[pos - 1] == 0x07;
            let outer_is_3slot_zero_masked = pos >= 3
                && self.raw_uexp[pos - 3] == 0x80
                && self.raw_uexp[pos - 2] == 0x07
                && (self.raw_uexp[pos - 1] & 0x01) == 0;
            if !outer_is_3slot_nonzero && !outer_is_3slot_zero_masked {
                continue;
            }
            let name_idx = LittleEndian::read_i32(&self.raw_uexp[pos + 2..pos + 6]);
            let name_num = LittleEndian::read_i32(&self.raw_uexp[pos + 6..pos + 10]);
            let assoc = self.raw_uexp[pos + 10];
            let layer_idx = LittleEndian::read_i32(&self.raw_uexp[pos + 11..pos + 15]);
            if name_num != 0 || assoc > 2 || !(-1..=64).contains(&layer_idx) {
                continue;
            }
            let Some(param_name) = self.header.name_at(name_idx) else {
                continue;
            };
            // Skip zero-masked parameter values (`mask & 0x02 != 0`): no value bytes exist to patch in-place.
            if outer_is_3slot_zero_masked && (self.raw_uexp[pos - 1] & 0x02) != 0 {
                continue;
            }
            let val_pos = pos + 15;
            if val_pos + 20 > self.raw_uexp.len() {
                continue;
            }

            let maybe_imp = LittleEndian::read_i32(&self.raw_uexp[val_pos..val_pos + 4]);
            if let Some((pkg, obj)) = self.resolve_texture_import(maybe_imp) {
                out.insert(
                    param_name.to_string(),
                    MaterialParamValue::Texture {
                        offset: val_pos,
                        import_index: maybe_imp,
                        package_path: pkg,
                        object_name: obj,
                    },
                );
                continue;
            }

            let is_vector = is_vector_param_slot(&self.raw_uexp, val_pos, &self.header);
            if is_vector && val_pos + 32 <= self.raw_uexp.len() {
                let r =
                    f32::from_bits(LittleEndian::read_u32(&self.raw_uexp[val_pos..val_pos + 4]));
                let g = f32::from_bits(LittleEndian::read_u32(
                    &self.raw_uexp[val_pos + 4..val_pos + 8],
                ));
                let b = f32::from_bits(LittleEndian::read_u32(
                    &self.raw_uexp[val_pos + 8..val_pos + 12],
                ));
                let a = f32::from_bits(LittleEndian::read_u32(
                    &self.raw_uexp[val_pos + 12..val_pos + 16],
                ));
                out.insert(
                    param_name.to_string(),
                    MaterialParamValue::Vector {
                        offset: val_pos,
                        value: [r, g, b, a],
                    },
                );
            } else {
                let v =
                    f32::from_bits(LittleEndian::read_u32(&self.raw_uexp[val_pos..val_pos + 4]));
                out.insert(
                    param_name.to_string(),
                    MaterialParamValue::Scalar {
                        offset: val_pos,
                        value: v,
                    },
                );
            }
        }
        out
    }

    fn resolve_texture_import(&self, import_index: i32) -> Option<(String, String)> {
        if import_index >= 0 {
            return None;
        }
        let imp = self.header.imports.get((-import_index - 1) as usize)?;
        let cls = self.header.name_at(imp.class_name.0)?;
        if cls != "Texture2D" && cls != "Texture" && cls != "TextureCube" {
            return None;
        }
        let obj = self.header.name_at(imp.object_name.0)?.to_string();
        let pkg = if imp.outer_index < 0 {
            self.header
                .imports
                .get((-imp.outer_index - 1) as usize)
                .and_then(|o| self.header.name_at(o.object_name.0))
                .unwrap_or("")
                .to_string()
        } else {
            String::new()
        };
        Some((pkg, obj))
    }

    /// Clone the donor `MaterialInstanceConstant` into a new pure-binary `.uasset` + `.uexp` pair.
    /// Preserves the stock cooked shader resource tail byte-for-byte intact!
    pub fn clone_binary(&self, spec: &MaterialCloneSpec) -> Result<(Vec<u8>, Vec<u8>)> {
        if spec.target_package_path.is_empty() || spec.target_object_name.is_empty() {
            bail!(
                "MaterialCloneSpec requires non-empty target_package_path and target_object_name"
            );
        }

        let mut header = self.header.clone();
        let mut uexp = self.raw_uexp.clone();
        let params = self.inspect_parameters();

        // 1. Update FolderName and Export[0].ObjectName without shifting existing export-data NameMap indices!
        let old_folder = header.folder_name.clone();
        header.folder_name.clone_from(&spec.target_package_path);

        // Update old folder name in NameMap if present outside export-data prefix, else add new name
        if let Some(old_f_idx) = header.find_name(&old_folder) {
            if old_f_idx >= header.names_referenced_from_export_data_count {
                header.names[old_f_idx as usize].clone_from(&spec.target_package_path);
            } else {
                header.add_header_name(&spec.target_package_path);
            }
        } else {
            header.add_header_name(&spec.target_package_path);
        }

        let old_obj_idx = header.exports[0].object_name.0;
        if old_obj_idx >= header.names_referenced_from_export_data_count
            && (old_obj_idx as usize) < header.names.len()
        {
            header.names[old_obj_idx as usize].clone_from(&spec.target_object_name);
        } else {
            let new_obj_idx = header.add_header_name(&spec.target_object_name);
            header.exports[0].object_name = (new_obj_idx, 0);
        }

        // 1b. Optional Parent MIC retarget (preserves cooked shader tail byte-for-byte)
        if let Some((parent_pkg, parent_obj)) = &spec.parent_override {
            retarget_parent_import(&mut header, parent_pkg, parent_obj)?;
        }

        // 2. Apply texture overrides (cloning shared import slots so siblings never alias).
        apply_texture_overrides(
            &mut header,
            &mut uexp,
            &params,
            &spec.texture_overrides,
            &self.header.folder_name,
        )?;

        // 3. Apply direct donor texture import replacements (by donor Texture2D object name)
        for (donor_obj, (new_pkg, new_obj)) in &spec.texture_import_replacements {
            let mut matched = false;
            for idx in 0..header.imports.len() {
                let imp_cls = header
                    .name_at(header.imports[idx].class_name.0)
                    .unwrap_or("");
                let imp_obj = header
                    .name_at(header.imports[idx].object_name.0)
                    .unwrap_or("");
                if (imp_cls == "Texture2D" || imp_cls == "Texture") && imp_obj == donor_obj {
                    let import_index = -(idx as i32 + 1);
                    retarget_texture_import(&mut header, import_index, new_pkg, new_obj)?;
                    matched = true;
                }
            }
            if !matched {
                bail!(
                    "Donor texture import '{}' not found in '{}'",
                    donor_obj,
                    self.header.folder_name
                );
            }
        }

        // 4-6. Apply scalar/vector overrides and insert absent scalar parameters (after all
        // in-place patches so cached `params` offsets stay valid).
        apply_scalar_and_vector_overrides(
            &mut header,
            &mut uexp,
            &params,
            spec,
            &self.header.folder_name,
        )?;

        // Enforce UE 5.6 NameMap prefix invariant
        if header.names_referenced_from_export_data_count > header.names.len() as i32 {
            header.names_referenced_from_export_data_count = header.names.len() as i32;
        }

        // Serialize .uasset with exact updated TotalHeaderSize, SerialOffset, and BulkDataStartOffset
        let uasset = header.serialize(uexp.len());
        Ok((uasset, uexp))
    }

    pub fn clone_to_files(&self, spec: &MaterialCloneSpec, out_uasset: &Path) -> Result<()> {
        let (uasset, uexp) = self.clone_binary(spec)?;
        if let Some(parent) = out_uasset.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_uasset, &uasset)?;
        fs::write(out_uasset.with_extension("uexp"), &uexp)?;
        Ok(())
    }
}

fn apply_asphalt_master_overrides(
    spec: &mut MaterialCloneSpec,
    params: &BTreeMap<String, MaterialParamValue>,
    req: &TextureCloneRequest,
) {
    // Override BaseVariation_Tex* alongside Base_Tex* so donor Munster crack variation never bleeds through.
    for (param_name, tex_opt) in [
        ("BaseVariation_TexColor", req.diffuse.as_ref()),
        ("BaseVariation_TexNormal", req.normal.as_ref()),
        ("BaseVariation_TexPacked", req.orm.as_ref()),
    ] {
        if let Some(tex) = tex_opt
            && matches!(
                params.get(param_name),
                Some(MaterialParamValue::Texture { .. })
            )
        {
            spec.texture_overrides
                .insert(param_name.to_string(), tex.clone());
        }
    }

    let base_tiling = req.uv_tiling.unwrap_or(1.0);
    // Neutralize all Munster dry-surface overlays (patches, grime, oil stains, macro variation,
    // persistent tyre marks, grooves) while PRESERVING the official Supernova roughness/specular
    // response curve (`Base_RoughnessRemapMin/Max/Power/Multiply`, `Base_SpecMaskPower/Multiply`)
    // and micro-normal strength. Flattening those params previously raised specular by ~13.8x.
    let neutralized_scalars: [(&str, f32); 14] = [
        ("Patches_Quantity", 0.0),
        ("Grime_BlendMultiply", 0.0),
        ("OilStains_DistributionWidth", 0.0),
        ("MacroVariation_LargeMultiply", 0.0),
        ("MacroVariation_RoughnessMin", 0.0),
        ("MacroVariation_RoughnessMax", 0.0),
        ("AsphaltTyreMarks_PersistentTyreMarksIntensity", 0.0),
        ("AsphaltTyreMarks_MacroNormalMaskAmount", 0.0),
        ("AsphaltTyreMarks_VertexColorRemapMiddleValue", 0.0),
        ("Grooves_LargeGrain_DistributionWidth2", 0.0),
        ("BaseContrast", 0.0),
        ("BaseTiling", base_tiling),
        ("Base_NormalStrength", 2.0),
        ("BaseVariation_NormalStrength", 2.0),
    ];
    // Official `MI_MunsterAsphalt1` roughness/specular curve (preserved explicitly for any
    // `M_AsphaltMaster_Adv` donor so the calibrated ORM `_L` SpecMask (B~0.65) yields ~0.047).
    let preserved_scalars: [(&str, f32); 6] = [
        ("Base_RoughnessRemapMin", -3.0),
        ("Base_RoughnessRemapMax", 2.0),
        ("Base_RoughnessPower", 3.0),
        ("Base_RoughnessMultiply", 1.03),
        ("Base_SpecMaskPower", 8.0),
        ("Base_SpecMaskMultiply", 1.3),
    ];
    for (name, val) in neutralized_scalars.into_iter().chain(preserved_scalars) {
        if matches!(params.get(name), Some(MaterialParamValue::Scalar { .. })) {
            spec.scalar_overrides.insert(name.to_string(), val);
        }
    }

    // Neutralize vertex-color-driven macro/wet modulation (`MacroFeaturesVCControl`) because
    // emitted `.PRM` road meshes carry no painted vertex-color streams; missing VC must never
    // skew macro variation or wetness on the calibrated asphalt surface.
    if matches!(
        params.get("MacroFeaturesVCControl"),
        Some(MaterialParamValue::Vector { .. })
    ) {
        spec.vector_overrides
            .insert("MacroFeaturesVCControl".to_string(), [0.0, 0.0, 0.0, 0.0]);
    }

    let tint = req.tint_rgba.unwrap_or([0.85, 0.85, 0.85, 0.0]);
    for tint_param in ["Base_Tint", "Base_Tint_Exterior"] {
        if matches!(
            params.get(tint_param),
            Some(MaterialParamValue::Vector { .. })
        ) {
            spec.vector_overrides.insert(tint_param.to_string(), tint);
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TerrainLayerStyle {
    blend_contrast: f32,
    specular: f32,
}

impl TerrainLayerStyle {
    /// Soft per-slot blend contrast (near stock `MI_WalesTerrainServicePark`'s `0.0` contrast
    /// and `BlendingNoiseContrast = 1.0` so vertex-color gradients stay smooth) with matte
    /// terrain specular (`NearSpecular = 0.05`, `FarSpecular = 0.05`, `Material1Specular = 0.10`).
    fn for_layer(layer_num: usize) -> Self {
        match layer_num {
            1 => Self {
                blend_contrast: 0.10,
                specular: 0.06,
            },
            2 => Self {
                blend_contrast: 0.15,
                specular: 0.06,
            },
            3 => Self {
                blend_contrast: 0.15,
                specular: 0.08,
            },
            4 => Self {
                blend_contrast: 0.22,
                specular: 0.10,
            },
            _ => Self::default(),
        }
    }
}

impl Default for TerrainLayerStyle {
    fn default() -> Self {
        Self {
            blend_contrast: 0.15,
            specular: 0.08,
        }
    }
}

fn apply_gravel_master_overrides(
    spec: &mut MaterialCloneSpec,
    params: &BTreeMap<String, MaterialParamValue>,
    req: &TextureCloneRequest,
) {
    let sec = req.secondary_layer.as_ref();
    let sec_color = sec.and_then(|s| s.color.as_ref()).or(req.diffuse.as_ref());
    let sec_normal = sec.and_then(|s| s.normal.as_ref()).or(req.normal.as_ref());
    let sec_orm = sec.and_then(|s| s.packed_orm.as_ref()).or(req.orm.as_ref());

    for layer_n in [2usize, 3usize] {
        for (suffix, tex_opt) in [
            ("BaseColor", sec_color),
            ("Normal", sec_normal),
            ("Packed", sec_orm),
        ] {
            let key = format!("Layer{layer_n}_{suffix}");
            if let Some(tex) = tex_opt
                && matches!(params.get(&key), Some(MaterialParamValue::Texture { .. }))
            {
                spec.texture_overrides.insert(key, tex.clone());
            }
        }
    }

    for layer_n in 1..=3usize {
        for (suffix, vec_val) in [
            ("AlbedoControls", [1.0, 1.0, 1.0, 0.0]),
            ("Color", [1.0, 1.0, 1.0, 1.0]),
        ] {
            let key = format!("Layer{layer_n}{suffix}");
            if matches!(params.get(&key), Some(MaterialParamValue::Vector { .. })) {
                spec.vector_overrides.insert(key, vec_val);
            }
        }
        for (suffix, scalar_val) in [
            ("RoughnessMin", 0.0f32),
            ("RoughnessMax", 1.0),
            ("NormalIntensity", 1.0),
            ("MacroHeightmapColorDelta", 0.0),
            ("MacroHeightmapRoughnessDelta", 0.0),
            ("MacroHeightmapSpecularDelta", 0.0),
        ] {
            let key = format!("Layer{layer_n}{suffix}");
            if matches!(params.get(&key), Some(MaterialParamValue::Scalar { .. })) {
                spec.scalar_overrides.insert(key, scalar_val);
            }
        }
    }

    for (name, val) in [
        ("PDOBoostAmount", 0.0f32),
        ("PDOMultiply", 0.0),
        ("ProcNormalIntensity", 1.0),
        ("IdealTrajectoryColorControl", 0.0),
    ] {
        if matches!(params.get(name), Some(MaterialParamValue::Scalar { .. })) {
            spec.scalar_overrides.insert(name.to_string(), val);
        }
    }
}

fn apply_decal_master_overrides(
    spec: &mut MaterialCloneSpec,
    params: &BTreeMap<String, MaterialParamValue>,
    header: &UAssetHeader,
    uexp: &[u8],
    req: &TextureCloneRequest,
) {
    if matches!(
        params.get("AlbedoControls"),
        Some(MaterialParamValue::Vector { .. })
    ) {
        spec.vector_overrides
            .insert("AlbedoControls".to_string(), [1.0, 1.0, 1.0, 0.0]);
    }
    let has_scalar = |name: &str| {
        matches!(params.get(name), Some(MaterialParamValue::Scalar { .. }))
            || find_zero_masked_scalar(header, uexp, name).is_some()
    };
    let r_min = req.decal_roughness_min.unwrap_or(0.0);
    let r_max = req.decal_roughness_max.unwrap_or(1.0);
    if has_scalar("RoughnessMin") {
        spec.scalar_overrides
            .insert("RoughnessMin".to_string(), r_min);
    }
    if has_scalar("RoughnessMax") {
        spec.scalar_overrides
            .insert("RoughnessMax".to_string(), r_max);
    }
}

fn apply_two_tileable_world_up_snow_overrides(
    spec: &mut MaterialCloneSpec,
    params: &BTreeMap<String, MaterialParamValue>,
    req: &WorldUpSnowRockCloneRequest,
) {
    let set_tex = |spec: &mut MaterialCloneSpec, slot: &str, tex: Option<&(String, String)>| {
        if let Some(t) = tex
            && matches!(params.get(slot), Some(MaterialParamValue::Texture { .. }))
        {
            spec.texture_overrides.insert(slot.to_string(), t.clone());
        }
    };
    let set_scalar = |spec: &mut MaterialCloneSpec, name: &str, val: f32| {
        if matches!(params.get(name), Some(MaterialParamValue::Scalar { .. })) {
            spec.scalar_overrides.insert(name.to_string(), val);
        }
    };
    let set_vec = |spec: &mut MaterialCloneSpec, name: &str, rgba: [f32; 4]| {
        if matches!(params.get(name), Some(MaterialParamValue::Vector { .. })) {
            spec.vector_overrides.insert(name.to_string(), rgba);
        }
    };

    // Rock base on Mat1 (`.P3D` UV0) and mirrored on Mat2 as a safe fallback.
    for prefix in ["Mat1", "Mat2"] {
        set_tex(
            spec,
            &format!("{prefix}_BaseColor(B)"),
            Some(&req.rock_base_color),
        );
        set_tex(
            spec,
            &format!("{prefix}_Normal(N)"),
            req.rock_normal.as_ref(),
        );
        set_tex(
            spec,
            &format!("{prefix}_Packed(L)"),
            req.rock_packed_orm.as_ref(),
        );
        set_scalar(spec, &format!("{prefix}_UVTiling"), 1.0);
        set_scalar(spec, &format!("{prefix}_NormalStrength"), 1.0);
        set_scalar(spec, &format!("{prefix}Specular1"), 0.08);
        set_scalar(spec, &format!("{prefix}_RoughnessMin"), 0.72);
        set_scalar(spec, &format!("{prefix}_RoughnessMax"), 0.96);
        set_vec(spec, &format!("{prefix}_TintMult"), [1.0, 1.0, 1.0, 0.0]);
        set_vec(
            spec,
            &format!("{prefix}_AlbedoControls"),
            [1.0, 1.0, 1.0, 0.0],
        );
        set_vec(
            spec,
            &format!("{prefix}_ColorVariationTintMult"),
            [1.0, 1.0, 1.0, 0.0],
        );
    }
    set_scalar(spec, "Mat1_DetailNormal_Strength", 0.0);
    set_scalar(spec, "BaseColorIntensity", 1.0);

    // World-up powdery Nordic snow cap on Mat3 (world-space XY projection; Mat3Size in meters).
    set_tex(spec, "Mat3TextureColor", Some(&req.snow_base_color));
    set_tex(spec, "Mat3TextureNormal", req.snow_normal.as_ref());
    set_tex(spec, "Mat3TexturePacked", req.snow_packed_orm.as_ref());
    set_scalar(spec, "Mat3Size", req.snow_size_m.unwrap_or(3.0));
    set_scalar(
        spec,
        "Mat3_AdditionalBlendFromTop_Amount",
        req.snow_blend_amount.unwrap_or(1.10),
    );
    set_scalar(
        spec,
        "Mat3_AdditionalBlendFromTop_Sharpness",
        req.snow_blend_sharpness.unwrap_or(5.5),
    );
    set_scalar(spec, "Mat3Specular1", 0.06);
    set_scalar(spec, "Mat3NormalIntensity", 1.25);
    set_scalar(spec, "Mat3RoughnessMin", 0.84);
    set_scalar(spec, "Mat3RoughnessMax", 0.98);
    set_scalar(spec, "Mat3AOPower", 0.5);
    set_scalar(spec, "SnowLayer_VerticalNormalContribution", 0.0);
    set_vec(spec, "Mat3Tint", [1.0, 1.0, 1.0, 0.0]);
    set_vec(spec, "Mat3AlbedoControls", [1.0, 1.0, 1.0, 0.0]);
}

fn apply_numbered_terrain_layer(
    spec: &mut MaterialCloneSpec,
    params: &BTreeMap<String, MaterialParamValue>,
    layer_num: usize,
    layer: &TerrainPbrLayerSpec,
    style: TerrainLayerStyle,
) {
    let color_key = format!("Material{layer_num}Color");
    let normal_key = format!("Material{layer_num}Normal");
    let packed_key = format!("Material{layer_num}Packed");
    for (key, tex_opt) in [
        (color_key, layer.color.as_ref()),
        (normal_key, layer.normal.as_ref()),
        (packed_key, layer.packed_orm.as_ref()),
    ] {
        if let Some(tex) = tex_opt
            && matches!(params.get(&key), Some(MaterialParamValue::Texture { .. }))
        {
            spec.texture_overrides.insert(key, tex.clone());
        }
    }

    let normal_intensity = match layer.normal_intensity {
        Some(v) if v.is_finite() => v.clamp(0.0, TERRAIN_MAX_NORMAL_INTENSITY),
        _ => TERRAIN_MAX_NORMAL_INTENSITY,
    };
    for (suffix, val) in [
        ("Size", layer.size_m.unwrap_or(2.5)),
        ("NormalIntensity", normal_intensity),
        ("BlendContrast", style.blend_contrast),
        ("Specular", style.specular),
        ("SpecularMask", style.specular),
        ("BaseColorAOBlend", 0.50),
    ] {
        let key = format!("Material{layer_num}{suffix}");
        if matches!(params.get(&key), Some(MaterialParamValue::Scalar { .. })) {
            spec.scalar_overrides.insert(key, val);
        }
    }
    let albedo_key = format!("Material{layer_num}AlbedoControls");
    if matches!(
        params.get(&albedo_key),
        Some(MaterialParamValue::Vector { .. })
    ) {
        spec.vector_overrides
            .insert(albedo_key, [1.0, 1.0, 1.0, 0.0]);
    }
    let tint_key = format!("Material{layer_num}Tint");
    if matches!(
        params.get(&tint_key),
        Some(MaterialParamValue::Vector { .. })
    ) {
        spec.vector_overrides.insert(tint_key, [1.0, 1.0, 1.0, 0.0]);
    }
}

fn retarget_parent_import(header: &mut UAssetHeader, new_pkg: &str, new_obj: &str) -> Result<()> {
    let parent_idx = header
        .imports
        .iter()
        .enumerate()
        .find_map(|(i, imp)| {
            let cls = header.name_at(imp.class_name.0).unwrap_or("");
            let obj = header.name_at(imp.object_name.0).unwrap_or("");
            ((cls == "MaterialInstanceConstant" || cls == "Material")
                && !obj.starts_with("Default__"))
            .then_some(-(i as i32 + 1))
        })
        .context("Donor MaterialInstanceConstant has no Parent import to retarget")?;
    retarget_texture_import(header, parent_idx, new_pkg, new_obj)
}

fn apply_texture_overrides(
    header: &mut UAssetHeader,
    uexp: &mut [u8],
    params: &BTreeMap<String, MaterialParamValue>,
    texture_overrides: &BTreeMap<String, (String, String)>,
    donor_folder: &str,
) -> Result<()> {
    let mut import_ref_counts: BTreeMap<i32, usize> = BTreeMap::new();
    for val in params.values() {
        if let MaterialParamValue::Texture { import_index, .. } = val {
            *import_ref_counts.entry(*import_index).or_insert(0) += 1;
        }
    }
    for (param_name, (new_pkg, new_obj)) in texture_overrides {
        let Some(MaterialParamValue::Texture {
            offset,
            import_index,
            ..
        }) = params.get(param_name)
        else {
            bail!(
                "Texture parameter '{param_name}' not found in donor MaterialInstanceConstant '{donor_folder}'"
            );
        };
        let remaining = import_ref_counts.get(import_index).copied().unwrap_or(0);
        if remaining > 1 {
            let template_idx = usize::try_from(-(*import_index) - 1)
                .ok()
                .filter(|&i| i < header.imports.len())
                .with_context(|| format!("Texture import index {import_index} out of bounds"))?;
            let new_imp = append_or_reuse_texture_import(header, template_idx, new_pkg, new_obj);
            LittleEndian::write_i32(&mut uexp[*offset..*offset + 4], new_imp);
            add_export_create_before_ser_dep(header, 0, new_imp);
            if new_imp != *import_index {
                if let Some(count) = import_ref_counts.get_mut(import_index) {
                    *count -= 1;
                }
                *import_ref_counts.entry(new_imp).or_insert(0) += 1;
            }
        } else {
            retarget_texture_import(header, *import_index, new_pkg, new_obj)?;
        }
    }
    Ok(())
}

fn ensure_package_import(header: &mut UAssetHeader, new_pkg: &str) -> i32 {
    let existing_pkg = header.imports.iter().enumerate().find_map(|(i, imp)| {
        (imp.outer_index == 0
            && header.name_at(imp.class_name.0) == Some("Package")
            && header.name_at(imp.object_name.0) == Some(new_pkg))
        .then_some(-(i as i32 + 1))
    });
    if let Some(pkg_ref) = existing_pkg {
        return pkg_ref;
    }
    let n_core = header.add_header_name("/Script/CoreUObject");
    let n_pkg = header.add_header_name("Package");
    let new_pkg_name_idx = header.add_header_name(new_pkg);
    let imp_ref = -(header.imports.len() as i32 + 1);
    header
        .imports
        .push(FullImportEntry::new(n_core, n_pkg, 0, new_pkg_name_idx));
    imp_ref
}

fn append_or_reuse_texture_import(
    header: &mut UAssetHeader,
    template_idx: usize,
    new_pkg: &str,
    new_obj: &str,
) -> i32 {
    let template = header.imports[template_idx].clone();
    let outer_ref = ensure_package_import(header, new_pkg);
    if let Some(existing) = header.imports.iter().enumerate().find_map(|(i, imp)| {
        (imp.outer_index == outer_ref
            && imp.class_package == template.class_package
            && imp.class_name == template.class_name
            && imp.object_name.1 == 0
            && header.name_at(imp.object_name.0) == Some(new_obj))
        .then_some(-(i as i32 + 1))
    }) {
        return existing;
    }
    let new_obj_name_idx = header.add_header_name(new_obj);
    let imp_ref = -(header.imports.len() as i32 + 1);
    header.imports.push(FullImportEntry {
        class_package: template.class_package,
        class_name: template.class_name,
        outer_index: outer_ref,
        object_name: (new_obj_name_idx, 0),
        b_import_optional: template.b_import_optional,
    });
    imp_ref
}

fn add_export_create_before_ser_dep(header: &mut UAssetHeader, export_idx: usize, dep_ref: i32) {
    let Some(exp) = header.exports.get(export_idx) else {
        return;
    };
    if exp.first_export_dependency < 0 {
        return;
    }
    let first = exp.first_export_dependency as usize;
    let sbs = exp.ser_before_ser_deps.max(0) as usize;
    let cbs = exp.create_before_ser_deps.max(0) as usize;
    let sbc = exp.ser_before_create_deps.max(0) as usize;
    let cbc = exp.create_before_create_deps.max(0) as usize;
    let total = sbs + cbs + sbc + cbc;
    if first + total > header.preload_dependencies.len() {
        return;
    }
    if header.preload_dependencies[first + sbs..first + sbs + cbs].contains(&dep_ref) {
        return;
    }
    if header.exports.len() == 1 && first + total == header.preload_dependencies.len() {
        header
            .preload_dependencies
            .insert(first + sbs + cbs, dep_ref);
        header.exports[export_idx].create_before_ser_deps += 1;
    } else {
        let mut slice = header.preload_dependencies[first..first + total].to_vec();
        slice.insert(sbs + cbs, dep_ref);
        let new_first = header.preload_dependencies.len() as i32;
        header.preload_dependencies.extend_from_slice(&slice);
        header.exports[export_idx].first_export_dependency = new_first;
        header.exports[export_idx].create_before_ser_deps += 1;
    }
}

fn retarget_texture_import(
    header: &mut UAssetHeader,
    import_index: i32,
    new_pkg: &str,
    new_obj: &str,
) -> Result<()> {
    if import_index >= 0 {
        bail!("Expected negative import index, got {import_index}");
    }
    let idx = (-import_index - 1) as usize;
    if idx >= header.imports.len() {
        bail!("Texture import index {import_index} out of bounds");
    }
    let outer_idx = header.imports[idx].outer_index;

    let new_obj_name_idx = header.add_header_name(new_obj);
    let outer_refcount = if outer_idx < 0 {
        header
            .imports
            .iter()
            .filter(|imp| imp.outer_index == outer_idx)
            .count()
    } else {
        0
    };
    header.imports[idx].object_name = (new_obj_name_idx, 0);
    if outer_idx < 0 && outer_refcount == 1 {
        let oidx = (-outer_idx - 1) as usize;
        if oidx < header.imports.len() {
            let new_pkg_name_idx = header.add_header_name(new_pkg);
            header.imports[oidx].object_name = (new_pkg_name_idx, 0);
        }
    } else {
        // Reuse or append a dedicated outer Package import so sibling imports are never mutated.
        header.imports[idx].outer_index = ensure_package_import(header, new_pkg);
    }
    Ok(())
}

/// Heuristic to distinguish a 16-byte `FLinearColor` (`VectorParameterValue`) from a 4-byte `f32`
/// (`ScalarParameterValue`) by checking whether all 4 floats are finite normal-range color values
/// and whether the next parameter struct header aligns at +32 vs +20.
fn is_vector_param_slot(uexp: &[u8], val_pos: usize, header: &UAssetHeader) -> bool {
    // Check if +20 immediately starts another valid FMaterialParameterInfo (`00 07` or `80 07 02`)
    let starts_param_at = |p: usize| -> bool {
        if p + 17 <= uexp.len()
            && uexp[p] == 0x00
            && uexp[p + 1] == 0x07
            && uexp[p + 2] == 0x00
            && uexp[p + 3] == 0x07
        {
            let ni = LittleEndian::read_i32(&uexp[p + 4..p + 8]);
            return header.name_at(ni).is_some();
        }
        if p + 18 <= uexp.len()
            && uexp[p] == 0x80
            && uexp[p + 1] == 0x07
            && uexp[p + 3] == 0x00
            && uexp[p + 4] == 0x07
        {
            let ni = LittleEndian::read_i32(&uexp[p + 5..p + 9]);
            return header.name_at(ni).is_some();
        }
        false
    };

    if starts_param_at(val_pos + 20) {
        return false;
    }
    if starts_param_at(val_pos + 32) {
        return true;
    }
    // Check if 4 consecutive f32s look like a LinearColor (all finite, reasonable range, alpha in
    // [0, 100] to cover SingleLayerWater vectors like `Water_FarMesh::Absorption = [10, 20, 50, 20]`).
    if val_pos + 32 <= uexp.len() {
        let f0 = f32::from_bits(LittleEndian::read_u32(&uexp[val_pos..val_pos + 4]));
        let f1 = f32::from_bits(LittleEndian::read_u32(&uexp[val_pos + 4..val_pos + 8]));
        let f2 = f32::from_bits(LittleEndian::read_u32(&uexp[val_pos + 8..val_pos + 12]));
        let f3 = f32::from_bits(LittleEndian::read_u32(&uexp[val_pos + 12..val_pos + 16]));
        if f0.is_finite()
            && f1.is_finite()
            && f2.is_finite()
            && f3.is_finite()
            && (-1000.0..=1000.0).contains(&f0)
            && (-1000.0..=1000.0).contains(&f1)
            && (-1000.0..=1000.0).contains(&f2)
            && (0.0..=100.0).contains(&f3)
            && (f0.abs() > 1e-6 || f0 == 0.0)
            && (f1.abs() > 1e-6 || f1 == 0.0)
            && (f2.abs() > 1e-6 || f2 == 0.0)
            && (f3.abs() > 1e-6 || f3 == 0.0)
        {
            return true;
        }
    }
    false
}

fn apply_detail_normal_and_tiling_overrides(
    spec: &mut MaterialCloneSpec,
    params: &BTreeMap<String, MaterialParamValue>,
    req: &TextureCloneRequest,
    is_asphalt_master: bool,
) {
    if let Some(tex) = req.detail_normal.as_ref()
        && matches!(
            params.get("Simple_Normal_Texture_Detail"),
            Some(MaterialParamValue::Texture { .. })
        )
    {
        spec.texture_overrides
            .insert("Simple_Normal_Texture_Detail".to_string(), tex.clone());
    }
    if let Some(tex) = req.global_normal_texture.as_ref()
        && matches!(
            params.get("Simple_Normal_Texture_Global"),
            Some(MaterialParamValue::Texture { .. })
        )
    {
        spec.texture_overrides
            .insert("Simple_Normal_Texture_Global".to_string(), tex.clone());
    }
    if let Some(tiling) = req.detail_normal_tiling
        && matches!(
            params.get("DetailNormalTiling"),
            Some(MaterialParamValue::Scalar { .. })
        )
    {
        spec.scalar_overrides
            .insert("DetailNormalTiling".to_string(), tiling);
    }
    if let Some(strength) = req.detail_normal_strength {
        if matches!(
            params.get("DetailNormalStrength"),
            Some(MaterialParamValue::Scalar { .. })
        ) {
            spec.scalar_overrides
                .insert("DetailNormalStrength".to_string(), strength);
        }
    } else if req.detail_normal.is_none()
        && matches!(
            params.get("DetailNormalStrength"),
            Some(MaterialParamValue::Scalar { .. })
        )
    {
        // Prevent donor stone-wall detail normals (`MI_MonBolStoneWallB` `T_xgixbbt_2K_N`) from
        // stamping rocky bumps onto smooth tents, vans, and barriers when no detail normal is requested.
        spec.scalar_overrides
            .insert("DetailNormalStrength".to_string(), 0.0);
    }
    if !is_asphalt_master && let Some(tiling) = req.uv_tiling {
        let candidates: &[&str] = if req.detail_normal_tiling.is_some() {
            &["BaseTiling", "UVTiling", "Tiling"]
        } else {
            &["BaseTiling", "UVTiling", "Tiling", "DetailNormalTiling"]
        };
        for tile_param in candidates {
            if matches!(
                params.get(*tile_param),
                Some(MaterialParamValue::Scalar { .. })
            ) {
                spec.scalar_overrides
                    .insert((*tile_param).to_string(), tiling);
                break;
            }
        }
    }
}

const SCALAR_PARAM_ENTRY_BYTES: usize = 37;

fn apply_scalar_and_vector_overrides(
    header: &mut UAssetHeader,
    uexp: &mut Vec<u8>,
    params: &BTreeMap<String, MaterialParamValue>,
    spec: &MaterialCloneSpec,
    donor_folder: &str,
) -> Result<()> {
    let mut deferred_zero_scalars = Vec::new();
    for (param_name, &new_val) in &spec.scalar_overrides {
        if let Some(MaterialParamValue::Scalar { offset, .. }) = params.get(param_name) {
            LittleEndian::write_u32(&mut uexp[*offset..*offset + 4], new_val.to_bits());
        } else if find_zero_masked_scalar(header, uexp, param_name).is_some() {
            deferred_zero_scalars.push((param_name.as_str(), new_val));
        } else {
            bail!("Scalar parameter '{param_name}' not found in donor '{donor_folder}'");
        }
    }
    for (param_name, &rgba) in &spec.vector_overrides {
        if let Some(MaterialParamValue::Vector { offset, .. }) = params.get(param_name) {
            for (k, &c) in rgba.iter().enumerate() {
                LittleEndian::write_u32(
                    &mut uexp[*offset + k * 4..*offset + (k + 1) * 4],
                    c.to_bits(),
                );
            }
        } else {
            bail!("Vector parameter '{param_name}' not found in donor '{donor_folder}'");
        }
    }
    for (param_name, new_val) in deferred_zero_scalars {
        if new_val != 0.0 {
            unmask_zero_scalar_parameter(header, uexp, param_name, new_val, donor_folder)?;
        }
    }
    if !spec.scalar_inserts.is_empty() {
        insert_scalar_parameters(header, uexp, &spec.scalar_inserts, donor_folder)?;
    }
    Ok(())
}

/// Materialize a UE 5.6 unversioned zero-masked scalar parameter (`80 07 <mask>` with bit `0x02`
/// set and omitted `0.0f32` bytes) so non-zero overrides such as `RoughnessMin = 0.90` serialize
/// in-place without duplicating the entry or losing its original `ExpressionGUID`.
fn unmask_zero_scalar_parameter(
    header: &mut UAssetHeader,
    uexp: &mut Vec<u8>,
    param_name: &str,
    new_val: f32,
    donor_folder: &str,
) -> Result<()> {
    let hit = find_zero_masked_scalar(header, uexp, param_name).with_context(|| {
        format!("Zero-masked scalar parameter '{param_name}' vanished in donor '{donor_folder}'")
    })?;
    let val_bytes = new_val.to_bits().to_le_bytes();
    uexp.splice(hit.val_pos..hit.val_pos, val_bytes);
    let new_mask = hit.mask & !0x02;
    let delta = if new_mask == 0 {
        uexp.splice(hit.hdr_pos..hit.hdr_pos + 3, [0x00, 0x07]);
        3i64
    } else {
        uexp[hit.hdr_pos + 2] = new_mask;
        4i64
    };
    header.exports[0].serial_size += delta;
    Ok(())
}

fn insert_scalar_parameters(
    header: &mut UAssetHeader,
    uexp: &mut Vec<u8>,
    inserts: &BTreeMap<String, f32>,
    donor_folder: &str,
) -> Result<()> {
    let (count_off, insert_off) = find_scalar_parameter_array(header, uexp).with_context(|| {
        format!("Could not locate ScalarParameterValues array in donor '{donor_folder}'")
    })?;
    for (param_name, &value) in inserts {
        let count = LittleEndian::read_u32(&uexp[count_off..count_off + 4]);
        if scalar_array_contains_name(header, uexp, insert_off, count, param_name) {
            bail!(
                "Scalar parameter '{param_name}' already exists in donor '{donor_folder}' (cannot insert duplicate)"
            );
        }
        let name_idx = insert_export_name(header, param_name);
        let guid = if param_name == "Specular" {
            M_SIMPLE_SPECULAR_EXPRESSION_GUID
        } else {
            [0u8; 16]
        };
        let mut entry = [0u8; SCALAR_PARAM_ENTRY_BYTES];
        entry[0..4].copy_from_slice(&[0x00, 0x07, 0x00, 0x07]);
        LittleEndian::write_i32(&mut entry[4..8], name_idx);
        // entry[8..12] = Name.Number (0)
        entry[12] = 0x02; // EMaterialParameterAssociation::GlobalParameter
        LittleEndian::write_i32(&mut entry[13..17], -1);
        LittleEndian::write_u32(&mut entry[17..21], value.to_bits());
        entry[21..37].copy_from_slice(&guid);

        uexp.splice(insert_off..insert_off, entry);
        LittleEndian::write_u32(&mut uexp[count_off..count_off + 4], count + 1);
        header.exports[0].serial_size += SCALAR_PARAM_ENTRY_BYTES as i64;
    }
    Ok(())
}

fn is_texture_import(header: &UAssetHeader, import_index: i32) -> bool {
    if import_index >= 0 {
        return false;
    }
    let Ok(idx) = usize::try_from(-i64::from(import_index) - 1) else {
        return false;
    };
    let Some(imp) = header.imports.get(idx) else {
        return false;
    };
    matches!(
        header.name_at(imp.class_name.0),
        Some("Texture2D" | "Texture" | "TextureCube")
    )
}

struct ZeroMaskedScalarHit {
    hdr_pos: usize,
    val_pos: usize,
    mask: u8,
}

fn find_zero_masked_scalar(
    header: &UAssetHeader,
    uexp: &[u8],
    target: &str,
) -> Option<ZeroMaskedScalarHit> {
    let (_, start) = find_scalar_parameter_array(header, uexp)?;
    let count = LittleEndian::read_u32(&uexp[start - 4..start]);
    walk_scalar_parameter_array(header, uexp, start, count, Some(target)).and_then(|(_, hit)| hit)
}

fn walk_scalar_parameter_array(
    header: &UAssetHeader,
    uexp: &[u8],
    start: usize,
    count: u32,
    target: Option<&str>,
) -> Option<(bool, Option<ZeroMaskedScalarHit>)> {
    let mut p = start;
    let mut found = false;
    let mut zero_hit = None;
    for _ in 0..count {
        let hdr_pos = p;
        let (mask, hdr_len) = if p + 4 <= uexp.len() && uexp[p] == 0x00 && uexp[p + 1] == 0x07 {
            (0u8, 2usize)
        } else if p + 5 <= uexp.len()
            && uexp[p] == 0x80
            && uexp[p + 1] == 0x07
            && (uexp[p + 2] & 0x01) == 0
        {
            (uexp[p + 2], 3usize)
        } else {
            return None;
        };
        p += hdr_len;
        if p + 15 > uexp.len() || uexp[p] != 0x00 || uexp[p + 1] != 0x07 {
            return None;
        }
        let name_idx = LittleEndian::read_i32(&uexp[p + 2..p + 6]);
        let name_num = LittleEndian::read_i32(&uexp[p + 6..p + 10]);
        let assoc = uexp[p + 10];
        let layer_idx = LittleEndian::read_i32(&uexp[p + 11..p + 15]);
        if name_num != 0 || assoc > 2 || !(-1..=64).contains(&layer_idx) {
            return None;
        }
        let name = header.name_at(name_idx)?;
        let is_target = target == Some(name);
        if is_target {
            found = true;
        }
        p += 15;
        if (mask & 0x02) == 0 {
            if p + 4 > uexp.len() {
                return None;
            }
            let raw_i32 = LittleEndian::read_i32(&uexp[p..p + 4]);
            if is_texture_import(header, raw_i32) {
                return None;
            }
            p += 4;
        } else if is_target && hdr_len == 3 {
            zero_hit = Some(ZeroMaskedScalarHit {
                hdr_pos,
                val_pos: p,
                mask,
            });
        }
        if (mask & 0x04) == 0 {
            if p + 16 > uexp.len() {
                return None;
            }
            p += 16;
        }
    }
    Some((found, zero_hit))
}

fn find_scalar_parameter_array(header: &UAssetHeader, uexp: &[u8]) -> Option<(usize, usize)> {
    let limit = uexp.len().min(256).saturating_sub(20);
    for pos in 5..limit {
        if uexp[pos + 1] != 0x07 || (uexp[pos] != 0x00 && uexp[pos] != 0x80) {
            continue;
        }
        let count_off = pos - 4;
        let count = LittleEndian::read_u32(&uexp[count_off..pos]);
        if (1..=512).contains(&count)
            && walk_scalar_parameter_array(header, uexp, pos, count, None).is_some()
        {
            return Some((count_off, pos));
        }
    }
    None
}

fn scalar_array_contains_name(
    header: &UAssetHeader,
    uexp: &[u8],
    start: usize,
    count: u32,
    target: &str,
) -> bool {
    walk_scalar_parameter_array(header, uexp, start, count, Some(target)).is_some_and(|(f, _)| f)
}

/// Insert `name` inside the `NamesReferencedFromExportDataCount` prefix, shifting header `FName`
/// indices cleanly so all import/export object references remain exact.
fn insert_export_name(header: &mut UAssetHeader, name: &str) -> i32 {
    let split = header
        .names_referenced_from_export_data_count
        .clamp(0, header.names.len() as i32) as usize;
    let existing = header.find_name(name);
    if let Some(idx) = existing
        && idx < split as i32
    {
        return idx;
    }
    if let Some(idx) = existing {
        let moved = header.names.remove(idx as usize);
        header.names.insert(split, moved);
        let remap = |n: &mut i32| {
            if *n == idx {
                *n = split as i32;
            } else if *n >= split as i32 && *n < idx {
                *n += 1;
            }
        };
        for imp in &mut header.imports {
            remap(&mut imp.class_package.0);
            remap(&mut imp.class_name.0);
            remap(&mut imp.object_name.0);
        }
        for exp in &mut header.exports {
            remap(&mut exp.object_name.0);
        }
    } else {
        header.names.insert(split, name.to_string());
        let shift = |n: &mut i32| {
            if *n >= split as i32 {
                *n += 1;
            }
        };
        for imp in &mut header.imports {
            shift(&mut imp.class_package.0);
            shift(&mut imp.class_name.0);
            shift(&mut imp.object_name.0);
        }
        for exp in &mut header.exports {
            shift(&mut exp.object_name.0);
        }
    }
    header.names_referenced_from_export_data_count = (split + 1) as i32;
    split as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::package::{FullExportEntry, verify_package_identity};
    use std::path::PathBuf;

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

    #[test]
    fn oracle_clone_road_material_preserves_shader_tail_and_updates_textures() {
        let root = workspace_root();
        let mat_path = root.join(
            "work/acr/mods/selected_stages/legacy/acr/Content/Environments/WrcgDePanzerplatte/Materials/MI_WrcgRoadSimple.uasset",
        );
        if !mat_path.is_file() {
            return;
        }

        let cloner = MaterialInstanceCloner::open_donor(&mat_path).unwrap();
        let params = cloner.inspect_parameters();
        assert!(params.contains_key("Simple_BaseColor_Texture"));
        assert!(params.contains_key("Simple_Normal_Texture"));
        assert!(params.contains_key("Simple_OcclRoughMet_Texture"));

        let mut spec = MaterialCloneSpec {
            target_package_path: "/Game/Environments/TestStage/Materials/MI_CustomRoad".to_string(),
            target_object_name: "MI_CustomRoad".to_string(),
            ..Default::default()
        };
        spec.texture_overrides.insert(
            "Simple_BaseColor_Texture".to_string(),
            (
                "/Game/Environments/TestStage/Textures/T_CustomRoad_B".to_string(),
                "T_CustomRoad_B".to_string(),
            ),
        );
        spec.texture_overrides.insert(
            "Simple_Normal_Texture".to_string(),
            (
                "/Game/Environments/TestStage/Textures/T_CustomRoad_N".to_string(),
                "T_CustomRoad_N".to_string(),
            ),
        );

        let (out_uasset, out_uexp) = cloner.clone_binary(&spec).unwrap();
        // Stock cooked shader resource tail (and entire .uexp since only imports changed!) is 100% byte-identical
        assert_eq!(out_uexp, cloner.raw_uexp);

        // Verify cloned .uasset header & updated texture references
        let cloned = MaterialInstanceCloner::from_donor_bytes(&out_uasset, out_uexp).unwrap();
        assert_eq!(cloned.header.folder_name, spec.target_package_path);
        let cloned_params = cloned.inspect_parameters();
        match cloned_params.get("Simple_BaseColor_Texture") {
            Some(MaterialParamValue::Texture {
                package_path,
                object_name,
                ..
            }) => {
                assert_eq!(
                    package_path,
                    "/Game/Environments/TestStage/Textures/T_CustomRoad_B"
                );
                assert_eq!(object_name, "T_CustomRoad_B");
            }
            other => panic!("Expected Texture param, got {other:?}"),
        }

        // Verify package identity check passes
        let tmp = std::env::temp_dir().join("ue_asset_mat_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Environments/TestStage/Materials/MI_CustomRoad.uasset");
        cloner.clone_to_files(&spec, &dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn oracle_clone_decal_material_matches_real_vector_and_scalar_overrides() {
        let root = workspace_root();
        let decals_dir = root.join(
            "work/acr/mods/selected_stages/legacy/acr/Content/Environments/WrcgDePanzerplatte/Decals/Materials",
        );
        let donor_path = decals_dir.join("MI_Decal_ASPHALT_DECAL_ROAD_PATCH3_100_100_100.uasset");
        let oracle_path = decals_dir.join("MI_Decal_ASPHALT_DECAL_ROAD_PATCH3_44_44_44.uexp");
        if !donor_path.is_file() || !oracle_path.is_file() {
            return;
        }

        let cloner = MaterialInstanceCloner::open_donor(&donor_path).unwrap();
        let params = cloner.inspect_parameters();
        assert!(params.contains_key("BaseColorMultiply"));
        assert!(params.contains_key("NormalStrength"));

        let oracle_uexp = fs::read(&oracle_path).unwrap();
        let oracle_r = f32::from_bits(LittleEndian::read_u32(&oracle_uexp[325..329]));

        let mut spec = MaterialCloneSpec {
            target_package_path:
                "/Game/Environments/WrcgDePanzerplatte/Decals/Materials/MI_Decal_ASPHALT_DECAL_ROAD_PATCH3_44_44_44"
                    .to_string(),
            target_object_name: "MI_Decal_ASPHALT_DECAL_ROAD_PATCH3_44_44_44".to_string(),
            ..Default::default()
        };
        spec.vector_overrides.insert(
            "BaseColorMultiply".to_string(),
            [oracle_r, oracle_r, oracle_r, 0.0],
        );

        let (_uasset, out_uexp) = cloner.clone_binary(&spec).unwrap();
        // Exact byte-for-byte match against real cooked UE 5.6 oracle MI_Decal_*_44_44_44.uexp!
        assert_eq!(out_uexp, oracle_uexp);

        // Also test scalar override round-trip
        spec.scalar_overrides
            .insert("NormalStrength".to_string(), 1.75);
        let (u2, e2) = cloner.clone_binary(&spec).unwrap();
        let c2 = MaterialInstanceCloner::from_donor_bytes(&u2, e2).unwrap();
        match c2.inspect_parameters().get("NormalStrength") {
            Some(MaterialParamValue::Scalar { value, .. }) => {
                assert!((*value - 1.75).abs() < 1e-6);
            }
            other => panic!("Expected Scalar NormalStrength, got {other:?}"),
        }
    }

    #[test]
    fn oracle_clone_all_official_acr07_material_donors() {
        let root = workspace_root();
        let base = root.join(
            "work/acr/native-material-resources/051ebfc90e5830f13a9de15d7ec7e0ab5dedfc9b337366596e3daf5ef73ce26c/legacy/acr/Content",
        );
        if !base.is_dir() {
            return;
        }
        let cases: &[(&str, &str, &str, &str, &str, bool)] = &[
            (
                "Props/LivignoProps/ItaLivPoles/MI_ItaLivPoles.uasset",
                "M_Simple",
                "Simple_BaseColor_Texture",
                "Simple_Normal_Texture",
                "Simple_OcclRoughMet_Texture",
                false,
            ),
            (
                "Props/MonteCarloProps/MOnBolStoneWallB/MI_MonBolStoneWallB.uasset",
                "M_Simple",
                "Simple_BaseColor_Texture",
                "Simple_Normal_Texture",
                "Simple_OcclRoughMet_Texture",
                true,
            ),
            (
                "Props/Fences/SmallFencesA/MI_SmallFencesAMetalSquaresNet.uasset",
                "M_MasterMaskedSurfaces",
                "Texture Color/Opacity",
                "Texture Normal",
                "Texture AO/Rough/Metal",
                true,
            ),
            (
                "Environments/AlsaceS4Saverne/DecalMaterialInstances/MI_SaverneMeshDecals0203Drainage1.uasset",
                "M_MasterDecals",
                "ColorOpacity",
                "Normal",
                "ORM",
                true,
            ),
        ];

        let tmp = std::env::temp_dir().join("ue_asset_official_donors_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);

        for (idx, &(rel, exp_parent, exp_diff, exp_nrm, exp_orm, has_tint)) in
            cases.iter().enumerate()
        {
            verify_official_donor_case(
                &base.join(rel),
                &tmp,
                idx,
                (exp_parent, exp_diff, exp_nrm, exp_orm, has_tint),
            );
        }
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn verify_official_donor_case(
        donor_path: &Path,
        tmp: &Path,
        idx: usize,
        expected: (&str, &str, &str, &str, bool),
    ) {
        let (exp_parent, exp_diff, exp_nrm, exp_orm, has_tint) = expected;
        let cloner = MaterialInstanceCloner::open_donor(donor_path).unwrap();
        let (_parent_pkg, parent_obj) = cloner.parent_material().expect("donor missing parent");
        assert_eq!(parent_obj, exp_parent);

        let slots = cloner.resolve_texture_slots();
        assert_eq!(slots.base_color.as_deref(), Some(exp_diff));
        assert_eq!(slots.normal.as_deref(), Some(exp_nrm));
        assert_eq!(slots.orm.as_deref(), Some(exp_orm));

        // 1. Diffuse-only clone (missing optional normal & ORM must keep donor defaults cleanly)
        let orig_params = cloner.inspect_parameters();
        let orig_nrm_obj = match orig_params.get(exp_nrm) {
            Some(MaterialParamValue::Texture { object_name, .. }) => object_name.clone(),
            other => panic!("missing donor normal {exp_nrm}: {other:?}"),
        };
        let diff_only_req = TextureCloneRequest {
            target_package_path: format!("/Game/Test/Materials/MI_OfficialDiffOnly_{idx}"),
            target_object_name: format!("MI_OfficialDiffOnly_{idx}"),
            diffuse: Some((
                format!("/Game/Test/Textures/T_CustomDiff_{idx}"),
                format!("T_CustomDiff_{idx}"),
            )),
            normal: None,
            orm: None,
            tint_rgba: Some([1.0, 1.0, 1.0, 1.0]),
            uv_tiling: None,
            ..Default::default()
        };
        let (u1, e1) = cloner.clone_for_textures(&diff_only_req).unwrap();
        let c1 = MaterialInstanceCloner::from_donor_bytes(&u1, e1).unwrap();
        assert!(c1.header.names_referenced_from_export_data_count <= c1.header.names.len() as i32);
        let p1 = c1.inspect_parameters();
        match p1.get(exp_diff) {
            Some(MaterialParamValue::Texture { object_name, .. }) => {
                assert_eq!(object_name, &format!("T_CustomDiff_{idx}"));
            }
            other => panic!("unexpected diffuse param: {other:?}"),
        }
        match p1.get(exp_nrm) {
            Some(MaterialParamValue::Texture { object_name, .. }) => {
                assert_eq!(object_name, &orig_nrm_obj, "donor default normal mutated");
            }
            other => panic!("unexpected normal param: {other:?}"),
        }
        if has_tint {
            let tint_val = p1
                .get("Simple_BaseColorTintMultiply")
                .or_else(|| p1.get("BaseColorMultiply"));
            assert_eq!(
                tint_val.map(|v| match v {
                    MaterialParamValue::Vector { value, .. } => *value,
                    _ => [0.0; 4],
                }),
                Some([1.0, 1.0, 1.0, 1.0])
            );
        }

        // 2. Full diffuse + normal + ORM clone & package identity check
        let full_req = TextureCloneRequest {
            target_package_path: format!("/Game/Test/Materials/MI_OfficialFull_{idx}"),
            target_object_name: format!("MI_OfficialFull_{idx}"),
            diffuse: Some((
                format!("/Game/Test/Textures/T_FullB_{idx}"),
                format!("T_FullB_{idx}"),
            )),
            normal: Some((
                format!("/Game/Test/Textures/T_FullN_{idx}"),
                format!("T_FullN_{idx}"),
            )),
            orm: Some((
                format!("/Game/Test/Textures/T_FullL_{idx}"),
                format!("T_FullL_{idx}"),
            )),
            tint_rgba: Some([0.9, 0.95, 1.0, 1.0]),
            uv_tiling: Some(4.0),
            ..Default::default()
        };
        let dst = tmp.join(format!(
            "acr/Content/Test/Materials/MI_OfficialFull_{idx}.uasset"
        ));
        let full_spec = cloner.build_clone_spec_for_textures(&full_req);
        cloner.clone_to_files(&full_spec, &dst).unwrap();
        verify_package_identity(tmp, &dst).unwrap();
    }

    fn vec4_approx_eq(actual: [f32; 4], expected: [f32; 4]) -> bool {
        actual
            .iter()
            .zip(expected.iter())
            .all(|(a, b)| (a - b).abs() < 1e-4)
    }

    #[test]
    fn oracle_clone_supernova_asphalt_and_gravel_donors() {
        let base = workspace_root().join("work/acr/acr07-donors/acr/Content");
        if !base.is_dir() {
            return;
        }
        let tmp = std::env::temp_dir().join("ue_asset_supernova_road_donors_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);

        // 1. M_AsphaltMaster_Adv (MI_MunsterAsphalt1) — Base_TexColor/Normal/Packed + Base_Tint normalization
        let asphalt_path =
            base.join("Environments/AlsaceS2Munster/AsphaltMaterial/MI_MunsterAsphalt1.uasset");
        if asphalt_path.is_file() {
            let cloner = MaterialInstanceCloner::open_donor(&asphalt_path).unwrap();
            assert_eq!(cloner.parent_material().unwrap().1, "M_AsphaltMaster_Adv");
            let slots = cloner.resolve_texture_slots();
            assert_eq!(slots.base_color.as_deref(), Some("Base_TexColor"));
            assert_eq!(slots.normal.as_deref(), Some("Base_TexNormal"));
            assert_eq!(slots.orm.as_deref(), Some("Base_TexPacked"));

            let req = TextureCloneRequest {
                target_package_path: "/Game/Test/Supernova/MI_StageAsphalt".to_string(),
                target_object_name: "MI_StageAsphalt".to_string(),
                diffuse: Some(("/Game/Test/T_Road_B".to_string(), "T_Road_B".to_string())),
                normal: Some(("/Game/Test/T_Road_N".to_string(), "T_Road_N".to_string())),
                orm: Some(("/Game/Test/T_Road_L".to_string(), "T_Road_L".to_string())),
                tint_rgba: Some([1.0, 1.0, 1.0, 1.0]),
                uv_tiling: Some(2.5),
                ..Default::default()
            };
            let dst = tmp.join("acr/Content/Test/Supernova/MI_StageAsphalt.uasset");
            cloner
                .clone_to_files(&cloner.build_clone_spec_for_textures(&req), &dst)
                .unwrap();
            verify_package_identity(&tmp, &dst).unwrap();
            let rt = MaterialInstanceCloner::open_donor(&dst).unwrap();
            let params = rt.inspect_parameters();
            assert!(matches!(
                params.get("Base_Tint"),
                Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [1.0, 1.0, 1.0, 1.0])
            ));
            assert!(matches!(
                params.get("BaseTiling"),
                Some(MaterialParamValue::Scalar { value, .. }) if (*value - 2.5).abs() < 1e-5
            ));
        }

        // 2. M_RoadSurface_Layered (MI_WalesS4HafrenSouthGravelRoad1) — Layer1_BaseColor/Normal/Packed
        let gravel_path = base.join(
            "Environments/WalesS4HafrenSouth/GravelMaterial/MI_WalesS4HafrenSouthGravelRoad1.uasset",
        );
        if gravel_path.is_file() {
            let cloner = MaterialInstanceCloner::open_donor(&gravel_path).unwrap();
            assert_eq!(cloner.parent_material().unwrap().1, "M_RoadSurface_Layered");
            let slots = cloner.resolve_texture_slots();
            assert_eq!(slots.base_color.as_deref(), Some("Layer1_BaseColor"));
            assert_eq!(slots.normal.as_deref(), Some("Layer1_Normal"));
            assert_eq!(slots.orm.as_deref(), Some("Layer1_Packed"));
            let req = TextureCloneRequest {
                target_package_path: "/Game/Test/Supernova/MI_StageGravel".to_string(),
                target_object_name: "MI_StageGravel".to_string(),
                diffuse: Some((
                    "/Game/Test/T_Gravel_B".to_string(),
                    "T_Gravel_B".to_string(),
                )),
                ..Default::default()
            };
            let dst = tmp.join("acr/Content/Test/Supernova/MI_StageGravel.uasset");
            cloner
                .clone_to_files(&cloner.build_clone_spec_for_textures(&req), &dst)
                .unwrap();
            verify_package_identity(&tmp, &dst).unwrap();
        }

        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn oracle_clone_supernova_water_and_emissive_donors() {
        let base = workspace_root().join("work/acr/acr07-donors/acr/Content");
        if !base.is_dir() {
            return;
        }
        let tmp = std::env::temp_dir().join("ue_asset_supernova_fx_donors_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);

        // 3. Water_Material (Water_FarMesh)
        let water_path = base.join("Environments/AlsaceShared/WaterMaterial/Water_FarMesh.uasset");
        if water_path.is_file() {
            let cloner = MaterialInstanceCloner::open_donor(&water_path).unwrap();
            assert_eq!(cloner.parent_material().unwrap().1, "Water_Material");
            let req = TextureCloneRequest {
                target_package_path: "/Game/Test/Supernova/MI_StageWater".to_string(),
                target_object_name: "MI_StageWater".to_string(),
                ..Default::default()
            };
            let dst = tmp.join("acr/Content/Test/Supernova/MI_StageWater.uasset");
            cloner
                .clone_to_files(&cloner.build_clone_spec_for_textures(&req), &dst)
                .unwrap();
            verify_package_identity(&tmp, &dst).unwrap();
        }

        // 4. Emissive M_Simple (MI_MonBolStreetLampA) — Simple_Emissive_Texture + Simple_Emissive_Color
        let lamp_path =
            base.join("Props/MonteCarloProps/MonBolStreetLampA/MI_MonBolStreetLampA.uasset");
        if lamp_path.is_file() {
            let cloner = MaterialInstanceCloner::open_donor(&lamp_path).unwrap();
            assert_eq!(cloner.parent_material().unwrap().1, "M_Simple");
            let slots = cloner.resolve_texture_slots();
            assert_eq!(slots.emissive.as_deref(), Some("Simple_Emissive_Texture"));
            let req = TextureCloneRequest {
                target_package_path: "/Game/Test/Supernova/MI_StageLamp".to_string(),
                target_object_name: "MI_StageLamp".to_string(),
                diffuse: Some(("/Game/Test/T_Lamp_B".to_string(), "T_Lamp_B".to_string())),
                emissive: Some(("/Game/Test/T_Lamp_E".to_string(), "T_Lamp_E".to_string())),
                emissive_color: Some([8.0, 6.0, 2.5, 1.0]),
                ..Default::default()
            };
            let dst = tmp.join("acr/Content/Test/Supernova/MI_StageLamp.uasset");
            cloner
                .clone_to_files(&cloner.build_clone_spec_for_textures(&req), &dst)
                .unwrap();
            verify_package_identity(&tmp, &dst).unwrap();
            let rt = MaterialInstanceCloner::open_donor(&dst).unwrap();
            let params = rt.inspect_parameters();
            assert!(matches!(
                params.get("Simple_Emissive_Texture"),
                Some(MaterialParamValue::Texture { object_name, .. }) if object_name == "T_Lamp_E"
            ));
            assert!(matches!(
                params.get("Simple_Emissive_Color"),
                Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [8.0, 6.0, 2.5, 1.0])
            ));
        }

        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn oracle_clone_chainlink_masked_and_neutralized_asphalt() {
        let root = workspace_root();
        let donors = root.join("work/acr/acr07-donors/acr/Content");
        let tmp = std::env::temp_dir().join("ue_asset_visual_overhaul_mics_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);

        // 1. Non-metallic two-sided masked donor: MI_ChainlinkFenceANet
        let fence_path = donors.join("Props/Walls/ChainlinkFenceA/MI_ChainlinkFenceANet.uasset");
        if fence_path.is_file() {
            let cloner = MaterialInstanceCloner::open_donor(&fence_path).unwrap();
            assert_eq!(
                cloner.parent_material().unwrap().1,
                "M_MasterMaskedSurfaces"
            );
            let slots = cloner.resolve_texture_slots();
            assert_eq!(slots.base_color.as_deref(), Some("Texture Color/Opacity"));
            assert_eq!(slots.normal.as_deref(), Some("Texture Normal"));
            assert_eq!(slots.orm.as_deref(), Some("Texture AO/Rough/Metal"));
            let req = TextureCloneRequest {
                target_package_path: "/Game/Test/Overhaul/MI_FlagBE".to_string(),
                target_object_name: "MI_FlagBE".to_string(),
                diffuse: Some(("/Game/Test/T_FlagBE".to_string(), "T_FlagBE".to_string())),
                normal: Some(("/Game/Test/T_FlagN".to_string(), "T_FlagN".to_string())),
                orm: Some((
                    "/Game/Test/T_DefaultMatteL".to_string(),
                    "T_DefaultMatteL".to_string(),
                )),
                ..Default::default()
            };
            let dst = tmp.join("acr/Content/Test/Overhaul/MI_FlagBE.uasset");
            cloner
                .clone_to_files(&cloner.build_clone_spec_for_textures(&req), &dst)
                .unwrap();
            verify_package_identity(&tmp, &dst).unwrap();
            let rt = MaterialInstanceCloner::open_donor(&dst).unwrap();
            let params = rt.inspect_parameters();
            assert!(matches!(
                params.get("Texture AO/Rough/Metal"),
                Some(MaterialParamValue::Texture { object_name, .. }) if object_name == "T_DefaultMatteL"
            ));
        }

        // 2. Neutralized M_AsphaltMaster_Adv (MI_MunsterAsphalt1) overrides BaseVariation_Tex* + scalars
        let asphalt_path =
            donors.join("Environments/AlsaceS2Munster/AsphaltMaterial/MI_MunsterAsphalt1.uasset");
        if asphalt_path.is_file() {
            let cloner = MaterialInstanceCloner::open_donor(&asphalt_path).unwrap();
            let req = TextureCloneRequest {
                target_package_path: "/Game/Test/Overhaul/MI_CleanAsphalt".to_string(),
                target_object_name: "MI_CleanAsphalt".to_string(),
                diffuse: Some(("/Game/Test/T_Road_B".to_string(), "T_Road_B".to_string())),
                normal: Some(("/Game/Test/T_Road_N".to_string(), "T_Road_N".to_string())),
                orm: Some(("/Game/Test/T_Road_L".to_string(), "T_Road_L".to_string())),
                ..Default::default()
            };
            let dst = tmp.join("acr/Content/Test/Overhaul/MI_CleanAsphalt.uasset");
            cloner
                .clone_to_files(&cloner.build_clone_spec_for_textures(&req), &dst)
                .unwrap();
            verify_package_identity(&tmp, &dst).unwrap();
            let rt = MaterialInstanceCloner::open_donor(&dst).unwrap();
            assert_neutralized_asphalt_params(&rt.inspect_parameters());
        }

        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_neutralized_asphalt_params(params: &BTreeMap<String, MaterialParamValue>) {
        assert!(matches!(
            params.get("BaseVariation_TexColor"),
            Some(MaterialParamValue::Texture { object_name, .. }) if object_name == "T_Road_B"
        ));
        assert!(matches!(
            params.get("BaseVariation_TexPacked"),
            Some(MaterialParamValue::Texture { object_name, .. }) if object_name == "T_Road_L"
        ));
        for zeroed in [
            "Patches_Quantity",
            "Grime_BlendMultiply",
            "OilStains_DistributionWidth",
            "MacroVariation_LargeMultiply",
            "MacroVariation_RoughnessMin",
            "MacroVariation_RoughnessMax",
            "AsphaltTyreMarks_PersistentTyreMarksIntensity",
            "AsphaltTyreMarks_MacroNormalMaskAmount",
            "AsphaltTyreMarks_VertexColorRemapMiddleValue",
            "Grooves_LargeGrain_DistributionWidth2",
            "BaseContrast",
        ] {
            assert!(
                matches!(params.get(zeroed), Some(MaterialParamValue::Scalar { value, .. }) if value.abs() < 1e-5),
                "expected {zeroed} == 0.0, got {:?}",
                params.get(zeroed)
            );
        }
        // Official MI_MunsterAsphalt1 roughness/specular curve MUST be preserved (never flattened).
        for (name, expected) in [
            ("Base_RoughnessRemapMin", -3.0f32),
            ("Base_RoughnessRemapMax", 2.0),
            ("Base_RoughnessPower", 3.0),
            ("Base_RoughnessMultiply", 1.03),
            ("Base_SpecMaskPower", 8.0),
            ("Base_SpecMaskMultiply", 1.3),
        ] {
            assert!(
                matches!(params.get(name), Some(MaterialParamValue::Scalar { value, .. }) if (*value - expected).abs() < 1e-4),
                "expected {name} == {expected}, got {:?}",
                params.get(name)
            );
        }
        for restored in ["Base_NormalStrength", "BaseVariation_NormalStrength"] {
            assert!(
                matches!(params.get(restored), Some(MaterialParamValue::Scalar { value, .. }) if (*value - 2.0).abs() < 1e-5),
                "expected {restored} == 2.0, got {:?}",
                params.get(restored)
            );
        }
        assert!(
            matches!(
                params.get("Wet_Max"),
                Some(MaterialParamValue::Scalar { value, .. }) if *value > 0.1
            ),
            "dynamic Wet_Max must stay live, got {:?}",
            params.get("Wet_Max")
        );
        assert!(
            matches!(
                params.get("MacroFeaturesVCControl"),
                Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [0.0, 0.0, 0.0, 0.0])
            ),
            "MacroFeaturesVCControl must be neutralized"
        );
        assert!(matches!(
            params.get("Base_Tint"),
            Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [0.85, 0.85, 0.85, 0.0])
        ));
    }

    #[test]
    fn oracle_clone_terrain_detail_normal_on_stone_wall() {
        let root = workspace_root();
        let tmp = std::env::temp_dir().join("ue_asset_terrain_detail_normal_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);

        if let Some(wall_path) = find_stone_wall_donor(&root) {
            let cloner = MaterialInstanceCloner::open_donor(&wall_path).unwrap();
            let req = TextureCloneRequest {
                target_package_path: "/Game/Test/Overhaul/MI_TerrainDetail".to_string(),
                target_object_name: "MI_TerrainDetail".to_string(),
                diffuse: Some((
                    "/Game/Test/T_Terrain_0_0".to_string(),
                    "T_Terrain_0_0".to_string(),
                )),
                detail_normal: Some((
                    "/Game/Test/T_GravelMicro_N".to_string(),
                    "T_GravelMicro_N".to_string(),
                )),
                detail_normal_tiling: Some(32.0),
                detail_normal_strength: Some(0.85),
                ..Default::default()
            };
            let dst = tmp.join("acr/Content/Test/Overhaul/MI_TerrainDetail.uasset");
            cloner
                .clone_to_files(&cloner.build_clone_spec_for_textures(&req), &dst)
                .unwrap();
            verify_package_identity(&tmp, &dst).unwrap();
            let rt = MaterialInstanceCloner::open_donor(&dst).unwrap();
            let params = rt.inspect_parameters();
            assert!(matches!(
                params.get("Simple_Normal_Texture_Detail"),
                Some(MaterialParamValue::Texture { object_name, .. }) if object_name == "T_GravelMicro_N"
            ));
            assert!(matches!(
                params.get("DetailNormalTiling"),
                Some(MaterialParamValue::Scalar { value, .. }) if (*value - 32.0).abs() < 1e-4
            ));
            assert!(matches!(
                params.get("DetailNormalStrength"),
                Some(MaterialParamValue::Scalar { value, .. }) if (*value - 0.85).abs() < 1e-4
            ));
        }

        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_texture_param(
        params: &BTreeMap<String, MaterialParamValue>,
        name: &str,
        expected_pkg: &str,
        expected_obj: &str,
    ) -> i32 {
        match params.get(name) {
            Some(MaterialParamValue::Texture {
                import_index,
                package_path,
                object_name,
                ..
            }) => {
                assert_eq!(package_path, expected_pkg, "{name} package mismatch");
                assert_eq!(object_name, expected_obj, "{name} object mismatch");
                *import_index
            }
            other => panic!("unexpected {name}: {other:?}"),
        }
    }

    #[test]
    fn clone_shared_texture_import_isolates_sibling_parameter() {
        let root = workspace_root();
        let Some(wall_path) = find_stone_wall_donor(&root) else {
            return;
        };
        let cloner = MaterialInstanceCloner::open_donor(&wall_path).unwrap();
        let donor_params = cloner.inspect_parameters();
        let (orig_detail_imp, orig_global_imp, orig_global_obj, orig_global_pkg) = match (
            donor_params.get("Simple_Normal_Texture_Detail"),
            donor_params.get("Simple_Normal_Texture_Global"),
        ) {
            (
                Some(MaterialParamValue::Texture {
                    import_index: d_imp,
                    ..
                }),
                Some(MaterialParamValue::Texture {
                    import_index: g_imp,
                    object_name: g_obj,
                    package_path: g_pkg,
                    ..
                }),
            ) => (*d_imp, *g_imp, g_obj.clone(), g_pkg.clone()),
            other => panic!("expected shared Detail & Global normal params, got {other:?}"),
        };
        assert_eq!(orig_detail_imp, orig_global_imp);

        // 1. Overriding only Detail must append a fresh Package+Texture2D import pair and leave
        //    Global's import untouched.
        let mut spec = MaterialCloneSpec {
            target_package_path: "/Game/Test/Shared/MI_TerrainIsolated".into(),
            target_object_name: "MI_TerrainIsolated".into(),
            ..Default::default()
        };
        spec.texture_overrides.insert(
            "Simple_Normal_Texture_Detail".into(),
            (
                "/Game/Test/Shared/T_DetailGrass_N".into(),
                "T_DetailGrass_N".into(),
            ),
        );
        let (ua, ue) = cloner.clone_binary(&spec).unwrap();
        let rt = MaterialInstanceCloner::from_donor_bytes(&ua, ue).unwrap();
        let rt_params = rt.inspect_parameters();
        assert_eq!(
            rt.header.imports.len(),
            cloner.header.imports.len() + 2,
            "expected one new Package + one new Texture2D import"
        );
        let new_detail_imp = assert_texture_param(
            &rt_params,
            "Simple_Normal_Texture_Detail",
            "/Game/Test/Shared/T_DetailGrass_N",
            "T_DetailGrass_N",
        );
        assert_ne!(new_detail_imp, orig_global_imp);
        assert_eq!(
            assert_texture_param(
                &rt_params,
                "Simple_Normal_Texture_Global",
                &orig_global_pkg,
                &orig_global_obj,
            ),
            orig_global_imp
        );
        let exp0 = &rt.header.exports[0];
        let cbs_start = (exp0.first_export_dependency + exp0.ser_before_ser_deps) as usize;
        let cbs_end = cbs_start + exp0.create_before_ser_deps as usize;
        assert!(
            rt.header.preload_dependencies[cbs_start..cbs_end].contains(&new_detail_imp),
            "appended import {new_detail_imp} missing from Export[0] create_before_ser_deps"
        );
        assert_eq!(
            exp0.create_before_ser_deps,
            cloner.header.exports[0].create_before_ser_deps + 1
        );

        // 2. Overriding BOTH Detail and Global to distinct textures must bind each to its own asset.
        spec.texture_overrides.insert(
            "Simple_Normal_Texture_Global".into(),
            (
                "/Game/Test/Shared/T_GlobalMacro_N".into(),
                "T_GlobalMacro_N".into(),
            ),
        );
        let (ua2, ue2) = cloner.clone_binary(&spec).unwrap();
        let rt2 = MaterialInstanceCloner::from_donor_bytes(&ua2, ue2).unwrap();
        let p2 = rt2.inspect_parameters();
        assert_texture_param(
            &p2,
            "Simple_Normal_Texture_Detail",
            "/Game/Test/Shared/T_DetailGrass_N",
            "T_DetailGrass_N",
        );
        assert_texture_param(
            &p2,
            "Simple_Normal_Texture_Global",
            "/Game/Test/Shared/T_GlobalMacro_N",
            "T_GlobalMacro_N",
        );
    }

    fn find_stone_wall_donor(root: &Path) -> Option<PathBuf> {
        let nc = root.join("work/acr/native-compat");
        let entries = fs::read_dir(nc).ok()?;
        for e in entries.flatten() {
            let cand = e
                .path()
                .join("legacy/acr/Content/Props/MonteCarloProps/MOnBolStoneWallB/MI_MonBolStoneWallB.uasset");
            if cand.is_file() {
                return Some(cand);
            }
        }
        None
    }

    #[test]
    fn encode_service_park_terrain_vc_recovers_normalized_4layer_weights() {
        let cases: &[[f32; 4]] = &[
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.25, 0.25, 0.25, 0.25],
            [0.45, 0.30, 0.15, 0.10],
            [0.10, 0.0, 0.40, 0.50],
        ];
        for &w in cases {
            let [b, g, r, a] = encode_service_park_terrain_vc_bgra(w);
            assert_eq!(
                r, 255,
                "R must be 255 to replace blurry Macro DetailColorMap"
            );
            let (rf, gf, bf, af) = (
                f32::from(r) / 255.0,
                f32::from(g) / 255.0,
                f32::from(b) / 255.0,
                f32::from(a) / 255.0,
            );
            // Evaluate sequential blend: lerp(lerp(lerp(lerp(Macro, M1, R), M2, G), M3, B), M4, A)
            let macro_w = (1.0 - af) * (1.0 - bf) * (1.0 - gf) * (1.0 - rf);
            assert!(
                macro_w.abs() < 1e-6,
                "Macro bleed must be 0.0, got {macro_w}"
            );
            let eff = [
                (1.0 - af) * (1.0 - bf) * (1.0 - gf) * rf,
                (1.0 - af) * (1.0 - bf) * gf,
                (1.0 - af) * bf,
                af,
            ];
            for k in 0..4 {
                assert!(
                    (eff[k] - w[k]).abs() < 0.01,
                    "weight[{k}] mismatch for {w:?}: got {eff:?} from BGRA=[{b},{g},{r},{a}]"
                );
            }
        }
    }

    #[test]
    fn encode_service_park_terrain_vc_recovers_5channel_macro_and_keeps_zero_macro_backward_compatible()
     {
        let cases: &[(f32, [f32; 4])] = &[
            (0.30, [0.35, 0.20, 0.10, 0.05]),
            (0.40, [0.25, 0.20, 0.10, 0.05]),
            (0.25, [0.75, 0.0, 0.0, 0.0]),
            (0.0, [0.0, 1.0, 0.0, 0.0]),
            (0.0, [0.0, 0.0, 0.0, 1.0]),
            (0.5, [0.0, 0.0, 0.0, 0.0]),
        ];
        for &(w_macro, layer_w) in cases {
            let total = w_macro + layer_w.iter().sum::<f32>();
            let expected = [
                w_macro / total,
                layer_w[0] / total,
                layer_w[1] / total,
                layer_w[2] / total,
                layer_w[3] / total,
            ];
            let [b, g, r, a] = encode_service_park_terrain_vc_bgra_with_macro(w_macro, layer_w);
            let (rf, gf, bf, af) = (
                f32::from(r) / 255.0,
                f32::from(g) / 255.0,
                f32::from(b) / 255.0,
                f32::from(a) / 255.0,
            );
            // Evaluate sequential blend: lerp(lerp(lerp(lerp(Macro, M1, R), M2, G), M3, B), M4, A)
            let eff = [
                (1.0 - af) * (1.0 - bf) * (1.0 - gf) * (1.0 - rf),
                (1.0 - af) * (1.0 - bf) * (1.0 - gf) * rf,
                (1.0 - af) * (1.0 - bf) * gf,
                (1.0 - af) * bf,
                af,
            ];
            for k in 0..5 {
                assert!(
                    (eff[k] - expected[k]).abs() < 0.012,
                    "5-channel weight[{k}] mismatch for macro={w_macro} layers={layer_w:?}: got {eff:?} expected {expected:?} from BGRA=[{b},{g},{r},{a}]"
                );
            }
        }

        // Backward compatibility: w_macro = 0 keeps R = 255 (pure Material1..4 over DetailColorMap).
        for layers in [[1.0, 0.0, 0.0, 0.0], [0.0, 0.25, 0.5, 0.25]] {
            let [_, _, r, _] = encode_service_park_terrain_vc_bgra_with_macro(0.0, layers);
            assert_eq!(r, 255, "w_macro=0 must keep R=255 for {layers:?}");
        }
        assert_eq!(
            encode_service_park_terrain_vc_bgra_with_macro(0.4, [0.0; 4]),
            [0, 0, 0, 0],
            "pure macro weight must emit all-zero BGRA (R=G=B=0 -> 100% DetailColorMap)"
        );
        assert_eq!(
            encode_service_park_terrain_vc_bgra_with_macro(0.0, [0.0; 4]),
            [0, 0, 255, 0]
        );
    }

    #[test]
    fn asphalt_clone_preserves_dynamic_wetness_on_every_preset() {
        let donor = workspace_root().join(
            "work/acr/acr07-donors/acr/Content/Environments/AlsaceS2Munster/AsphaltMaterial/MI_MunsterAsphalt1.uasset",
        );
        if !donor.is_file() {
            return;
        }
        let cloner = MaterialInstanceCloner::open_donor(&donor).unwrap();
        let donor_params = cloner.inspect_parameters();
        assert!(
            matches!(donor_params.get("Wet_Max"), Some(MaterialParamValue::Scalar { value, .. }) if *value > 0.1)
        );
        let make_req = || TextureCloneRequest {
            target_package_path: "/Game/Test/Weather/MI_Asphalt".into(),
            target_object_name: "MI_Asphalt".into(),
            diffuse: Some(("/Game/Test/T_Road_B".into(), "T_Road_B".into())),
            normal: Some(("/Game/Test/T_Road_N".into(), "T_Road_N".into())),
            orm: Some(("/Game/Test/T_Road_L".into(), "T_Road_L".into())),
            tint_rgba: Some([0.85, 0.85, 0.85, 1.0]),
            ..Default::default()
        };
        let (u, e) = cloner.clone_for_textures(&make_req()).unwrap();
        let cloned_rt = MaterialInstanceCloner::from_donor_bytes(&u, e).unwrap();
        let cloned = cloned_rt.inspect_parameters();
        for name in [
            "Wet_Max",
            "Wet_Porosity",
            "Wet_PuddleMaskIntensity",
            "Wet_PuddleHeightMask",
        ] {
            assert!(
                cloned.get(name) == donor_params.get(name),
                "dynamic {name} must stay live, got {:?}",
                cloned.get(name)
            );
        }
        assert!(matches!(
            cloned.get("Base_NormalStrength"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 2.0).abs() < 1e-5
        ));
        assert!(matches!(
            cloned.get("BaseVariation_NormalStrength"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 2.0).abs() < 1e-5
        ));
        assert!(matches!(
            cloned.get("MacroFeaturesVCControl"),
            Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [0.0, 0.0, 0.0, 0.0])
        ));
    }

    #[test]
    fn oracle_clone_service_park_terrain_zero_vt_4layer() {
        let donors = workspace_root().join("work/acr/acr07-donors/acr/Content/Environments");
        let donor_path =
            donors.join("WalesShared/WalesServicePark/MI_WalesTerrainServicePark.uasset");
        if !donor_path.is_file() {
            return;
        }
        let cloner = MaterialInstanceCloner::open_donor(&donor_path).unwrap();
        assert_eq!(cloner.parent_material().unwrap().1, "M_ServiceParkTerrain");

        let make_layer = |idx: usize, size_m: f32| TerrainPbrLayerSpec {
            color: Some((
                format!("/Game/Test/Terrain/T_Layer{idx}_C"),
                format!("T_Layer{idx}_C"),
            )),
            normal: Some((
                format!("/Game/Test/Terrain/T_Layer{idx}_N"),
                format!("T_Layer{idx}_N"),
            )),
            packed_orm: Some((
                format!("/Game/Test/Terrain/T_Layer{idx}_L"),
                format!("T_Layer{idx}_L"),
            )),
            size_m: Some(size_m),
            normal_intensity: Some(1.25),
        };
        let req = ServiceParkTerrainCloneRequest {
            target_package_path: "/Game/Test/Terrain/MI_StageTerrain_0_0".to_string(),
            target_object_name: "MI_StageTerrain_0_0".to_string(),
            layers: [
                make_layer(1, 2.0),
                make_layer(2, 2.5),
                make_layer(3, 3.0),
                make_layer(4, 3.5),
            ],
            detail_color_map: Some((
                "/Game/Test/Terrain/T_TileMacro_0_0_C".to_string(),
                "T_TileMacro_0_0_C".to_string(),
            )),
            macro_normal: Some((
                "/Game/Test/Terrain/T_TileMacro_0_0_N".to_string(),
                "T_TileMacro_0_0_N".to_string(),
            )),
            macro_var_mask: None,
            fade_offset_cm: Some(4_500.0),
            fade_length_cm: Some(8_000.0),
            layer_specular: None,
        };

        let tmp = std::env::temp_dir().join("ue_asset_service_park_terrain_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Test/Terrain/MI_StageTerrain_0_0.uasset");
        let spec = cloner.build_service_park_terrain_spec(&req);
        cloner.clone_to_files(&spec, &dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let rt = MaterialInstanceCloner::open_donor(&dst).unwrap();
        let params = rt.inspect_parameters();
        assert_service_park_terrain_params(&params);
        assert_macro_specular_matte(&params);
        for name in [
            "Material1AlbedoControls",
            "Material2AlbedoControls",
            "Material3AlbedoControls",
            "Material4AlbedoControls",
            "Material2Tint",
            "Material3Tint",
        ] {
            assert!(
                matches!(
                    params.get(name),
                    Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [1.0, 1.0, 1.0, 0.0])
                ),
                "expected {name} neutralized to [1, 1, 1, 0], got {:?}",
                params.get(name)
            );
        }
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_macro_specular_matte(params: &BTreeMap<String, MaterialParamValue>) {
        for name in ["NearSpecular", "FarSpecular"] {
            assert!(
                matches!(
                    params.get(name),
                    Some(MaterialParamValue::Scalar { value, .. })
                        if *value <= SERVICE_PARK_TERRAIN_MAX_MACRO_SPECULAR + 1e-6
                ),
                "expected {name} <= {SERVICE_PARK_TERRAIN_MAX_MACRO_SPECULAR}, got {:?}",
                params.get(name)
            );
        }
    }

    #[test]
    fn oracle_clone_asphalt_roadside_trim_3tier_zero_vt() {
        let donors = workspace_root().join("work/acr/acr07-donors/acr/Content/Environments");
        let mid_donor = donors
            .join("AlsaceS2Munster/AsphaltMaterial/MI_MunsterAsphalt1SideFirstChildOuter.uasset");
        let leaf_donor =
            donors.join("AlsaceShared/AlsaceServicePark/MI_MunsterAsphalt1Side_ServicePark.uasset");
        if !mid_donor.is_file() || !leaf_donor.is_file() {
            return;
        }

        let tmp = std::env::temp_dir().join("ue_asset_asphalt_roadside_trim_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);

        // Tier 1 (Mid): MI_MunsterAsphalt1SideFirstChildOuter -> Parent = MI_StageRoadBase
        let mid_cloner = MaterialInstanceCloner::open_donor(&mid_donor).unwrap();
        let mid_req = AsphaltRoadsideTrimCloneRequest {
            target_package_path: "/Game/Test/Roads/MI_StageRoadTrimMid".to_string(),
            target_object_name: "MI_StageRoadTrimMid".to_string(),
            parent_override: Some((
                "/Game/Test/Roads/MI_StageRoadBase".to_string(),
                "MI_StageRoadBase".to_string(),
            )),
            trim_gravel: TerrainPbrLayerSpec {
                color: Some((
                    "/Game/Test/Roads/T_VergeGravel_C".to_string(),
                    "T_VergeGravel_C".to_string(),
                )),
                normal: Some((
                    "/Game/Test/Roads/T_VergeGravel_N".to_string(),
                    "T_VergeGravel_N".to_string(),
                )),
                packed_orm: Some((
                    "/Game/Test/Roads/T_VergeGravel_L".to_string(),
                    "T_VergeGravel_L".to_string(),
                )),
                ..Default::default()
            },
            asphalt_tint: Some([0.85, 0.85, 0.85, 1.0]),
            ..Default::default()
        };
        let mid_dst = tmp.join("acr/Content/Test/Roads/MI_StageRoadTrimMid.uasset");
        mid_cloner
            .clone_to_files(
                &mid_cloner.build_asphalt_roadside_trim_spec(&mid_req),
                &mid_dst,
            )
            .unwrap();
        verify_package_identity(&tmp, &mid_dst).unwrap();
        let mid_rt = MaterialInstanceCloner::open_donor(&mid_dst).unwrap();
        assert_eq!(
            mid_rt.parent_material(),
            Some((
                "/Game/Test/Roads/MI_StageRoadBase".to_string(),
                "MI_StageRoadBase".to_string()
            ))
        );
        assert!(matches!(
            mid_rt.inspect_parameters().get("Trim_TexColor"),
            Some(MaterialParamValue::Texture { object_name, .. }) if object_name == "T_VergeGravel_C"
        ));
        assert!(
            matches!(
                mid_rt.inspect_parameters().get(ROADSIDE_TRIM_MASK_UV_PARAM),
                Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, ROADSIDE_TRIM_MASK_UV)
            ),
            "RoadTrim TrimMaskUV must reach the mask's 100% Material1 zone at UV0.U = 1.0"
        );
        assert!(
            (ROADSIDE_TRIM_MASK_UV[0] - 0.30).abs() < 1e-6,
            "RoadTrim TrimMaskUV must preserve donor scale 0.30, got {ROADSIDE_TRIM_MASK_UV:?}"
        );
        let mask_u = |uv0_u: f32| uv0_u * ROADSIDE_TRIM_MASK_UV[0] + ROADSIDE_TRIM_MASK_UV[2];
        let seam_mask = mask_u(0.19);
        assert!(
            (seam_mask - 0.187).abs() < 1e-4,
            "Section B inner seam must sample pure asphalt (R=254/G=233 at maskU=0.187), got {seam_mask}"
        );
        let outer_mask = mask_u(1.0);
        assert!(
            (outer_mask - 0.43).abs() < 1e-4,
            "Section B outer edge must sample pure terrain Material1 (R=0/G=3 at maskU=0.43), got {outer_mask}"
        );

        verify_roadside_leaf_clone(&leaf_donor, &tmp);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn verify_roadside_leaf_clone(leaf_donor: &Path, tmp: &Path) {
        let leaf_cloner = MaterialInstanceCloner::open_donor(leaf_donor).unwrap();
        let leaf_req = AsphaltRoadsideTrimCloneRequest {
            target_package_path: "/Game/Test/Roads/MI_StageRoadSide".to_string(),
            target_object_name: "MI_StageRoadSide".to_string(),
            parent_override: Some((
                "/Game/Test/Roads/MI_StageRoadTrimMid".to_string(),
                "MI_StageRoadTrimMid".to_string(),
            )),
            external_terrain: TerrainPbrLayerSpec {
                color: Some((
                    "/Game/Test/Terrain/T_Layer1_C".to_string(),
                    "T_Layer1_C".to_string(),
                )),
                normal: Some((
                    "/Game/Test/Terrain/T_Layer1_N".to_string(),
                    "T_Layer1_N".to_string(),
                )),
                packed_orm: Some((
                    "/Game/Test/Terrain/T_Layer1_L".to_string(),
                    "T_Layer1_L".to_string(),
                )),
                size_m: Some(2.5),
                normal_intensity: Some(1.0),
            },
            ..Default::default()
        };
        let leaf_dst = tmp.join("acr/Content/Test/Roads/MI_StageRoadSide.uasset");
        leaf_cloner
            .clone_to_files(
                &leaf_cloner.build_asphalt_roadside_trim_spec(&leaf_req),
                &leaf_dst,
            )
            .unwrap();
        verify_package_identity(tmp, &leaf_dst).unwrap();
        let leaf_rt = MaterialInstanceCloner::open_donor(&leaf_dst).unwrap();
        assert_eq!(
            leaf_rt.parent_material(),
            Some((
                "/Game/Test/Roads/MI_StageRoadTrimMid".to_string(),
                "MI_StageRoadTrimMid".to_string()
            ))
        );
        let leaf_params = leaf_rt.inspect_parameters();
        assert!(matches!(
            leaf_params.get("Material1Color"),
            Some(MaterialParamValue::Texture { object_name, .. }) if object_name == "T_Layer1_C"
        ));
        assert!(matches!(
            leaf_params.get("Material1Size"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 2.5).abs() < 1e-4
        ));
        assert!(matches!(
            leaf_params.get("Material1Tint"),
            Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [1.0, 1.0, 1.0, 0.0])
        ));
    }

    #[test]
    fn oracle_clone_alsace_service_park_terrain_all_four_layers_soft_blend() {
        let donor_path = workspace_root().join(
            "work/acr/acr07-donors/acr/Content/Environments/AlsaceShared/AlsaceServicePark/MI_AlsaceServiceParkTerrain.uasset",
        );
        if !donor_path.is_file() {
            return;
        }
        let cloner = MaterialInstanceCloner::open_donor(&donor_path).unwrap();
        let make_layer = |idx: usize| TerrainPbrLayerSpec {
            color: Some((format!("/Game/Test/T_L{idx}_C"), format!("T_L{idx}_C"))),
            normal: Some((format!("/Game/Test/T_L{idx}_N"), format!("T_L{idx}_N"))),
            packed_orm: Some((format!("/Game/Test/T_L{idx}_L"), format!("T_L{idx}_L"))),
            size_m: Some(2.5),
            normal_intensity: Some(if idx == 4 { 2.0 } else { 1.0 }),
        };
        let req = ServiceParkTerrainCloneRequest {
            target_package_path: "/Game/Test/Terrain/MI_AlsaceClone_0_0".to_string(),
            target_object_name: "MI_AlsaceClone_0_0".to_string(),
            layers: [make_layer(1), make_layer(2), make_layer(3), make_layer(4)],
            detail_color_map: Some(("/Game/Test/T_Macro_C".into(), "T_Macro_C".into())),
            macro_normal: Some(("/Game/Test/T_Macro_N".into(), "T_Macro_N".into())),
            macro_var_mask: Some(("/Game/Test/T_NeutralMask".into(), "T_NeutralMask".into())),
            ..Default::default()
        };
        let (ua, ue) = cloner.clone_service_park_terrain(&req).unwrap();
        let rt = MaterialInstanceCloner::from_donor_bytes(&ua, ue).unwrap();
        let params = rt.inspect_parameters();
        for (name, expected) in [
            ("Material1Size", 2.5f32),
            ("Material2Size", 2.5),
            ("Material3Size", 2.5),
            ("Material4Size", 2.5),
            ("Material1BlendContrast", 0.10),
            ("Material2BlendContrast", 0.15),
            ("Material3BlendContrast", 0.15),
            ("Material4BlendContrast", 0.22),
            ("Material1Specular", 0.06),
            ("Material1SpecularMask", 0.06),
            ("Material2Specular", 0.06),
            ("Material2SpecularMask", 0.06),
            ("Material3Specular", 0.08),
            ("Material3SpecularMask", 0.08),
            ("Material1NormalIntensity", TERRAIN_MAX_NORMAL_INTENSITY),
            ("Material2NormalIntensity", TERRAIN_MAX_NORMAL_INTENSITY),
            ("Material3NormalIntensity", TERRAIN_MAX_NORMAL_INTENSITY),
            ("Material4NormalIntensity", TERRAIN_MAX_NORMAL_INTENSITY),
            ("BlendingNoiseContrast", 0.65),
            ("Color_Luminosity", 1.0),
            ("Fade Offset", 13_500.0),
            ("Fade Lenght", 15_000.0),
        ] {
            assert!(
                matches!(params.get(name), Some(MaterialParamValue::Scalar { value, .. }) if (*value - expected).abs() < 1e-4),
                "expected {name} == {expected}, got {:?}",
                params.get(name)
            );
        }
        for name in [
            "Material1AlbedoControls",
            "Material1Tint",
            "Material2AlbedoControls",
            "Material3AlbedoControls",
        ] {
            assert!(
                matches!(
                    params.get(name),
                    Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [1.0, 1.0, 1.0, 0.0])
                ),
                "expected {name} neutralized to [1, 1, 1, 0], got {:?}",
                params.get(name)
            );
        }
        assert_macro_specular_matte(&params);
        assert!(matches!(
            params.get("T_MacroVarMask"),
            Some(MaterialParamValue::Texture { object_name, .. }) if object_name == "T_NeutralMask"
        ));

        let mut override_req = req;
        override_req.layer_specular = Some(0.10);
        let (oua, oue) = cloner.clone_service_park_terrain(&override_req).unwrap();
        let ort = MaterialInstanceCloner::from_donor_bytes(&oua, oue).unwrap();
        let op = ort.inspect_parameters();
        for name in [
            "Material1Specular",
            "Material1SpecularMask",
            "Material2Specular",
            "Material2SpecularMask",
            "Material3Specular",
            "Material3SpecularMask",
        ] {
            assert!(
                matches!(op.get(name), Some(MaterialParamValue::Scalar { value, .. }) if (*value - 0.10).abs() < 1e-4),
                "expected override {name} == 0.10, got {:?}",
                op.get(name)
            );
        }
    }

    #[test]
    fn oracle_clone_gravel_road_neutralized_and_2tier_roadside_trim() {
        let donors = workspace_root().join("work/acr/acr07-donors/acr/Content/Environments");
        let base_donor =
            donors.join("WalesShared/WalesServicePark/MI_WalesServiceParkGravelRoad.uasset");
        let leaf_donor =
            donors.join("WalesShared/WalesServicePark/MI_WalesServiceParkRoadside.uasset");
        if !base_donor.is_file() || !leaf_donor.is_file() {
            return;
        }
        let base_c = MaterialInstanceCloner::open_donor(&base_donor).unwrap();
        let leaf_c = MaterialInstanceCloner::open_donor(&leaf_donor).unwrap();
        let gravel = TerrainPbrLayerSpec {
            color: Some(("/Game/Test/T_Gravel_C".into(), "T_Gravel_C".into())),
            normal: Some(("/Game/Test/T_Gravel_N".into(), "T_Gravel_N".into())),
            packed_orm: Some(("/Game/Test/T_Gravel_L".into(), "T_Gravel_L".into())),
            size_m: Some(2.5),
            normal_intensity: Some(1.0),
        };
        let verge = TerrainPbrLayerSpec {
            color: Some(("/Game/Test/T_Verge_C".into(), "T_Verge_C".into())),
            normal: Some(("/Game/Test/T_Verge_N".into(), "T_Verge_N".into())),
            packed_orm: Some(("/Game/Test/T_Verge_L".into(), "T_Verge_L".into())),
            size_m: Some(2.5),
            normal_intensity: Some(1.0),
        };
        let (bu, be) = base_c
            .clone_gravel_roadside_trim(&GravelRoadsideTrimCloneRequest {
                target_package_path: "/Game/Test/MI_GravelBase".into(),
                target_object_name: "MI_GravelBase".into(),
                gravel_base: gravel,
                secondary_gravel: verge.clone(),
                ..Default::default()
            })
            .unwrap();
        let brt = MaterialInstanceCloner::from_donor_bytes(&bu, be).unwrap();
        let bp = brt.inspect_parameters();
        for (name, expected) in [
            ("Layer1RoughnessMin", 0.0f32),
            ("Layer1RoughnessMax", 1.0),
            ("PDOBoostAmount", 0.0),
            ("ProcNormalIntensity", 1.0),
        ] {
            assert!(
                matches!(bp.get(name), Some(MaterialParamValue::Scalar { value, .. }) if (*value - expected).abs() < 1e-4),
                "expected {name} == {expected}, got {:?}",
                bp.get(name)
            );
        }
        assert!(matches!(
            bp.get("Layer1AlbedoControls"),
            Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [1.0, 1.0, 1.0, 0.0])
        ));
        assert!(matches!(
            bp.get("Layer2_BaseColor"),
            Some(MaterialParamValue::Texture { object_name, .. }) if object_name == "T_Verge_C"
        ));

        let (lu, le) = leaf_c
            .clone_gravel_roadside_trim(&GravelRoadsideTrimCloneRequest {
                target_package_path: "/Game/Test/MI_GravelSide".into(),
                target_object_name: "MI_GravelSide".into(),
                parent_override: Some(("/Game/Test/MI_GravelBase".into(), "MI_GravelBase".into())),
                external_terrain: verge,
                ..Default::default()
            })
            .unwrap();
        assert_gravel_roadside_leaf_neutralized(&lu, le);
    }

    fn assert_gravel_roadside_leaf_neutralized(lu: &[u8], le: Vec<u8>) {
        let lrt = MaterialInstanceCloner::from_donor_bytes(lu, le).unwrap();
        assert_eq!(
            lrt.parent_material(),
            Some(("/Game/Test/MI_GravelBase".into(), "MI_GravelBase".into()))
        );
        let lp = lrt.inspect_parameters();
        for (slot, obj) in [
            ("Material1Color", "T_Verge_C"),
            ("Base_TexColor", "T_Verge_C"),
            ("Material2Color", "T_Verge_C"),
            ("Grass3Color", "T_Verge_C"),
            ("Grass Normal", "T_Verge_N"),
        ] {
            assert!(
                matches!(lp.get(slot), Some(MaterialParamValue::Texture { object_name, .. }) if object_name == obj),
                "expected {slot} == {obj}, got {:?}",
                lp.get(slot)
            );
        }
        assert!(matches!(
            lp.get("Material1Specular"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 0.08).abs() < 1e-4
        ));
        assert!(matches!(
            lp.get("Material2AlbedoControls"),
            Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [1.0, 1.0, 1.0, 0.0])
        ));
        assert!(matches!(
            lp.get("Material2RoughMin"),
            Some(MaterialParamValue::Scalar { value, .. }) if value.abs() < 1e-4
        ));
        assert!(matches!(
            lp.get("Base_Tint_Exterior"),
            Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [1.0, 1.0, 1.0, 0.0])
        ));
        for slot in ROADSIDE_TERRAIN_MASK_PARAMS {
            assert!(
                matches!(
                    lp.get(slot),
                    Some(MaterialParamValue::Texture { package_path, object_name, .. })
                        if object_name == "VT_Placeholder_M"
                            && package_path == "/Game/Props/MasterMaterials/VT_Placeholder_M"
                ),
                "expected {slot} == /Game/Props/MasterMaterials/VT_Placeholder_M:VT_Placeholder_M, got {:?}",
                lp.get(slot)
            );
        }
    }

    #[test]
    fn m_master_decals_specular_and_roughness_overrides_roundtrip() {
        let root = workspace_root();
        let decal_donor = root.join(
            "work/acr/native-material-resources/051ebfc90e5830f13a9de15d7ec7e0ab5dedfc9b337366596e3daf5ef73ce26c/legacy/acr/Content/Environments/AlsaceS4Saverne/DecalMaterialInstances/MI_SaverneMeshDecals0203Drainage1.uasset",
        );
        if !decal_donor.is_file() {
            return;
        }
        let cloner = MaterialInstanceCloner::open_donor(&decal_donor).unwrap();
        assert!(!cloner.inspect_parameters().contains_key("Specular"));
        let req = TextureCloneRequest {
            target_package_path: "/Game/Test/MI_DryDecal".into(),
            target_object_name: "MI_DryDecal".into(),
            diffuse: Some(("/Game/Test/T_Decal_B".into(), "T_Decal_B".into())),
            normal: Some(("/Game/Test/T_FlatNormal".into(), "T_FlatNormal".into())),
            orm: Some(("/Game/Test/T_MatteL".into(), "T_MatteL".into())),
            specular: Some(0.08),
            decal_roughness_min: Some(0.90),
            decal_roughness_max: Some(1.25),
            ..Default::default()
        };
        let (ua, ue) = cloner.clone_for_textures(&req).unwrap();
        let rt = MaterialInstanceCloner::from_donor_bytes(&ua, ue).unwrap();
        assert!(rt.header.find_name("Specular").is_some());
        let p = rt.inspect_parameters();
        assert!(matches!(
            p.get("Specular"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 0.08).abs() < 1e-4
        ));
        assert!(matches!(
            p.get("RoughnessMin"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 0.90).abs() < 1e-4
        ));
        assert!(matches!(
            p.get("RoughnessMax"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 1.25).abs() < 1e-4
        ));
        assert!(matches!(
            p.get("Normal"),
            Some(MaterialParamValue::Texture { object_name, .. }) if object_name == "T_FlatNormal"
        ));
        assert!(matches!(
            p.get("ORM"),
            Some(MaterialParamValue::Texture { object_name, .. }) if object_name == "T_MatteL"
        ));
    }

    #[test]
    fn oracle_clone_tinted_opaque_zeroes_stone_detail_and_decal_neutralizes_albedo() {
        let root = workspace_root();
        if let Some(wall_path) = find_stone_wall_donor(&root) {
            let wall_c = MaterialInstanceCloner::open_donor(&wall_path).unwrap();
            let (ua, ue) = wall_c
                .clone_for_textures(&TextureCloneRequest {
                    target_package_path: "/Game/Test/MI_SmoothTent".into(),
                    target_object_name: "MI_SmoothTent".into(),
                    diffuse: Some(("/Game/Test/T_Tent_B".into(), "T_Tent_B".into())),
                    ..Default::default()
                })
                .unwrap();
            let rt = MaterialInstanceCloner::from_donor_bytes(&ua, ue).unwrap();
            assert!(matches!(
                rt.inspect_parameters().get("DetailNormalStrength"),
                Some(MaterialParamValue::Scalar { value, .. }) if value.abs() < 1e-5
            ));
        }

        let decal_donor = root.join(
            "work/acr/native-material-resources/051ebfc90e5830f13a9de15d7ec7e0ab5dedfc9b337366596e3daf5ef73ce26c/legacy/acr/Content/Environments/AlsaceS2Munster/Decals/MI_SaverneMeshDecals0203Drainage1.uasset",
        );
        if decal_donor.is_file() {
            let dc = MaterialInstanceCloner::open_donor(&decal_donor).unwrap();
            let (ua, ue) = dc
                .clone_for_textures(&TextureCloneRequest {
                    target_package_path: "/Game/Test/MI_RoadSkid".into(),
                    target_object_name: "MI_RoadSkid".into(),
                    diffuse: Some(("/Game/Test/T_Skid_B".into(), "T_Skid_B".into())),
                    ..Default::default()
                })
                .unwrap();
            let rt = MaterialInstanceCloner::from_donor_bytes(&ua, ue).unwrap();
            let p = rt.inspect_parameters();
            assert!(matches!(
                p.get("AlbedoControls"),
                Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [1.0, 1.0, 1.0, 0.0])
            ));
            assert!(matches!(
                p.get("RoughnessMax"),
                Some(MaterialParamValue::Scalar { value, .. }) if (*value - 1.0).abs() < 1e-4
            ));
        }
    }

    fn synthetic_shared_texture_header() -> UAssetHeader {
        let names = vec![
            "/Script/CoreUObject".to_string(),
            "Package".to_string(),
            "/Script/Engine".to_string(),
            "Texture2D".to_string(),
            "/Game/Test/T_SharedA".to_string(),
            "T_SharedA".to_string(),
            "/Game/Test/T_OtherC".to_string(),
            "T_OtherC".to_string(),
            "MI_Test".to_string(),
        ];
        let mut imports: Vec<FullImportEntry> =
            (0..11).map(|_| FullImportEntry::new(0, 1, 0, 0)).collect();
        // -12: Package /Game/Test/T_SharedA, -13: Texture2D T_SharedA
        imports.push(FullImportEntry::new(0, 1, 0, 4));
        imports.push(FullImportEntry::new(2, 3, -12, 5));
        // -14: Package /Game/Test/T_OtherC, -15: Texture2D T_OtherC
        imports.push(FullImportEntry::new(0, 1, 0, 6));
        imports.push(FullImportEntry::new(2, 3, -14, 7));

        UAssetHeader {
            folder_name: "/Game/Test/MI_Test".to_string(),
            package_flags: 0,
            names,
            names_referenced_from_export_data_count: 9,
            imports,
            exports: vec![FullExportEntry {
                class_index: 0,
                super_index: 0,
                template_index: 0,
                outer_index: 0,
                object_name: (8, 0),
                object_flags: 0,
                serial_size: 12,
                serial_offset: 0,
                b_forced_export: 0,
                b_not_for_client: 0,
                b_not_for_server: 0,
                b_is_inherited_instance: 0,
                package_flags: 0,
                b_not_always_loaded_for_editor_game: 0,
                b_is_asset: 1,
                b_generate_public_hash: 0,
                first_export_dependency: 0,
                ser_before_ser_deps: 0,
                create_before_ser_deps: 2,
                ser_before_create_deps: 0,
                create_before_create_deps: 0,
            }],
            preload_dependencies: vec![-13, -15],
            data_resources: Vec::new(),
            trailing_null_bytes: 0,
        }
    }

    #[test]
    fn apply_texture_overrides_preserves_shared_import_refcounts() {
        let mut header = synthetic_shared_texture_header();
        let mut uexp = [0u8; 12];
        LittleEndian::write_i32(&mut uexp[0..4], -13);
        LittleEndian::write_i32(&mut uexp[4..8], -13);
        LittleEndian::write_i32(&mut uexp[8..12], -15);
        let mut params = BTreeMap::new();
        params.insert(
            "param_A".to_string(),
            MaterialParamValue::Texture {
                offset: 0,
                import_index: -13,
                package_path: "/Game/Test/T_SharedA".to_string(),
                object_name: "T_SharedA".to_string(),
            },
        );
        params.insert(
            "param_B".to_string(),
            MaterialParamValue::Texture {
                offset: 4,
                import_index: -13,
                package_path: "/Game/Test/T_SharedA".to_string(),
                object_name: "T_SharedA".to_string(),
            },
        );
        let mut overrides = BTreeMap::new();
        overrides.insert(
            "param_A".to_string(),
            ("/Game/Test/T_SharedA".to_string(), "T_SharedA".to_string()),
        );
        overrides.insert(
            "param_B".to_string(),
            ("/Game/Test/T_NewB".to_string(), "T_NewB".to_string()),
        );

        // Case 1: param_A reuses -13 (same target); param_B must keep refcount on -13 == 2 and
        // allocate a fresh Texture2D import instead of retargeting -13 under param_A.
        let mut h1 = header.clone();
        let mut u1 = uexp;
        apply_texture_overrides(&mut h1, &mut u1, &params, &overrides, "MI_Test").unwrap();
        let imp_a = LittleEndian::read_i32(&u1[0..4]);
        let imp_b = LittleEndian::read_i32(&u1[4..8]);
        assert_eq!(imp_a, -13);
        assert_eq!(imp_b, -17);
        assert_eq!(
            h1.name_at(h1.imports[(-imp_a - 1) as usize].object_name.0),
            Some("T_SharedA")
        );
        assert_eq!(
            h1.name_at(h1.imports[(-imp_b - 1) as usize].object_name.0),
            Some("T_NewB")
        );
        assert!(h1.preload_dependencies.contains(&imp_b));

        // Case 2: param_A reuses -15 (previously held only by param_C); param_C must see
        // refcount[-15] == 2 and allocate a fresh import instead of mutating param_A's -15.
        params.insert(
            "param_C".to_string(),
            MaterialParamValue::Texture {
                offset: 8,
                import_index: -15,
                package_path: "/Game/Test/T_OtherC".to_string(),
                object_name: "T_OtherC".to_string(),
            },
        );
        let mut overrides2 = BTreeMap::new();
        overrides2.insert(
            "param_A".to_string(),
            ("/Game/Test/T_OtherC".to_string(), "T_OtherC".to_string()),
        );
        overrides2.insert(
            "param_C".to_string(),
            ("/Game/Test/T_NewC".to_string(), "T_NewC".to_string()),
        );
        apply_texture_overrides(&mut header, &mut uexp, &params, &overrides2, "MI_Test").unwrap();
        let imp_a2 = LittleEndian::read_i32(&uexp[0..4]);
        let imp_c2 = LittleEndian::read_i32(&uexp[8..12]);
        assert_eq!(imp_a2, -15);
        assert_eq!(imp_c2, -17);
        assert_eq!(
            header.name_at(header.imports[(-imp_a2 - 1) as usize].object_name.0),
            Some("T_OtherC")
        );
        assert_eq!(
            header.name_at(header.imports[(-imp_c2 - 1) as usize].object_name.0),
            Some("T_NewC")
        );
    }

    fn synthetic_m_water_donor() -> MaterialInstanceCloner {
        let scalar_names = [
            "WaveSize",
            "GlobalWaveStrength",
            "NearWaveStrength",
            "MidWaveStrength",
            "FarWaveStrength",
            "WaterAbsorbingCoefficent",
            "WaterScatteringCoefficent",
            "WaterPhaseG",
        ];
        let mut names: Vec<String> = scalar_names.iter().map(|s| (*s).to_string()).collect();
        let water_color_idx = names.len() as i32;
        names.push("WaterColor".to_string());
        let pkg_core = names.len() as i32;
        names.push("/Script/CoreUObject".to_string());
        let cls_pkg = names.len() as i32;
        names.push("Package".to_string());
        let pkg_engine = names.len() as i32;
        names.push("/Script/Engine".to_string());
        let cls_mat = names.len() as i32;
        names.push("Material".to_string());
        let pkg_m_water = names.len() as i32;
        names.push("/Game/Environments/RallyShared/Materials/M_Water".to_string());
        let obj_m_water = names.len() as i32;
        names.push("M_Water".to_string());
        let obj_mi = names.len() as i32;
        names.push("MI_LoutrakiOcean".to_string());
        let names_ref_count = (water_color_idx + 1).max(0);

        let imports = vec![
            FullImportEntry::new(pkg_core, cls_pkg, 0, pkg_m_water),
            FullImportEntry::new(pkg_engine, cls_mat, -1, obj_m_water),
        ];

        let mut uexp = Vec::new();
        let init_scalars = [3_000.0_f32, 1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 1.0];
        for (i, &val) in init_scalars.iter().enumerate() {
            uexp.extend_from_slice(&[0x00, 0x07, 0x00, 0x07]);
            uexp.extend_from_slice(&(i as i32).to_le_bytes());
            uexp.extend_from_slice(&0i32.to_le_bytes());
            uexp.push(0x02);
            uexp.extend_from_slice(&(-1i32).to_le_bytes());
            uexp.extend_from_slice(&val.to_le_bytes());
            uexp.extend_from_slice(&[0xAA; 16]);
        }
        // Vector parameter: WaterColor = [0.03814, 0.130685, 0.197917, 1.0]
        uexp.extend_from_slice(&[0x00, 0x07, 0x00, 0x07]);
        uexp.extend_from_slice(&water_color_idx.to_le_bytes());
        uexp.extend_from_slice(&0i32.to_le_bytes());
        uexp.push(0x02);
        uexp.extend_from_slice(&(-1i32).to_le_bytes());
        for c in [0.038_14_f32, 0.130_685, 0.197_917, 1.0] {
            uexp.extend_from_slice(&c.to_le_bytes());
        }
        uexp.extend_from_slice(&[0xBB; 16]);
        uexp.extend_from_slice(&0x9E2A_83C1u32.to_le_bytes());

        let header = UAssetHeader {
            folder_name: "/Game/Environments/GreeceS4Loutraki/TerrainMaterial/MI_LoutrakiOcean"
                .to_string(),
            package_flags: 0,
            names,
            names_referenced_from_export_data_count: names_ref_count,
            imports,
            exports: vec![FullExportEntry {
                class_index: 0,
                super_index: 0,
                template_index: 0,
                outer_index: 0,
                object_name: (obj_mi, 0),
                object_flags: 0,
                serial_size: (uexp.len() - 4) as i64,
                serial_offset: 0,
                b_forced_export: 0,
                b_not_for_client: 0,
                b_not_for_server: 0,
                b_is_inherited_instance: 0,
                package_flags: 0,
                b_not_always_loaded_for_editor_game: 0,
                b_is_asset: 1,
                b_generate_public_hash: 0,
                first_export_dependency: 0,
                ser_before_ser_deps: 0,
                create_before_ser_deps: 0,
                ser_before_create_deps: 0,
                create_before_create_deps: 0,
            }],
            preload_dependencies: Vec::new(),
            data_resources: Vec::new(),
            trailing_null_bytes: 0,
        };
        MaterialInstanceCloner {
            header,
            raw_uexp: uexp,
        }
    }

    #[test]
    fn water_surface_cloner_roundtrips_m_water_and_water_far_mesh() {
        let donor = synthetic_m_water_donor();
        assert!(donor.is_water_master());
        let req = WaterSurfaceCloneRequest::natural_river(
            "/Game/Environments/Test/Materials/MI_RiverWater",
            "MI_RiverWater",
        );
        let (ua, ue) = donor.clone_water_surface(&req).unwrap();
        let rt = MaterialInstanceCloner::from_donor_bytes(&ua, ue).unwrap();
        let params = rt.inspect_parameters();
        assert!(matches!(
            params.get("WaterColor"),
            Some(MaterialParamValue::Vector { value, .. })
                if vec4_approx_eq(*value, [0.038, 0.056, 0.044, 1.0])
        ));
        assert!(matches!(
            params.get("WaveSize"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 550.0).abs() < 1e-3
        ));
        assert!(matches!(
            params.get("WaterAbsorbingCoefficent"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 1.8).abs() < 1e-4
        ));
        assert!(matches!(
            params.get("WaterScatteringCoefficent"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 0.035).abs() < 1e-4
        ));
        assert!(matches!(
            params.get("WaterPhaseG"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 0.75).abs() < 1e-4
        ));

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let far_mesh_path = repo_root.join(
            "work/acr/acr07-donors/acr/Content/Environments/AlsaceShared/WaterMaterial/Water_FarMesh.uasset",
        );
        if far_mesh_path.is_file() {
            let wf = MaterialInstanceCloner::open_donor(&far_mesh_path).unwrap();
            assert!(wf.is_water_master());
            let (wf_ua, wf_ue) = wf.clone_water_surface(&req).unwrap();
            let wf_rt = MaterialInstanceCloner::from_donor_bytes(&wf_ua, wf_ue).unwrap();
            let wf_params = wf_rt.inspect_parameters();
            assert!(matches!(
                wf_params.get("Absorption"),
                Some(MaterialParamValue::Vector { value, .. })
                    if vec4_approx_eq(*value, [12.0, 18.0, 38.0, 20.0])
            ));
        }
    }

    #[test]
    fn simple_normal_texture_global_overrides_when_some_and_preserves_donor_when_none() {
        let Some(wall_path) = find_stone_wall_donor(&workspace_root()) else {
            return;
        };
        let cloner = MaterialInstanceCloner::open_donor(&wall_path).unwrap();
        let orig_params = cloner.inspect_parameters();
        let (orig_pkg, orig_obj) = match orig_params.get("Simple_Normal_Texture_Global") {
            Some(MaterialParamValue::Texture {
                package_path,
                object_name,
                ..
            }) => (package_path.clone(), object_name.clone()),
            other => panic!("expected donor Simple_Normal_Texture_Global, got {other:?}"),
        };

        // 1. None preserves donor binding unchanged
        let keep_req = TextureCloneRequest {
            target_package_path: "/Game/Test/Iter8/MI_KeepGlobal".into(),
            target_object_name: "MI_KeepGlobal".into(),
            detail_normal: Some(("/Game/Test/Iter8/T_Detail_N".into(), "T_Detail_N".into())),
            ..Default::default()
        };
        let (u1, e1) = cloner.clone_for_textures(&keep_req).unwrap();
        let rt1 = MaterialInstanceCloner::from_donor_bytes(&u1, e1).unwrap();
        let p1 = rt1.inspect_parameters();
        assert_texture_param(&p1, "Simple_Normal_Texture_Global", &orig_pkg, &orig_obj);
        assert_texture_param(
            &p1,
            "Simple_Normal_Texture_Detail",
            "/Game/Test/Iter8/T_Detail_N",
            "T_Detail_N",
        );

        // 2. Some overrides Simple_Normal_Texture_Global cleanly without disturbing Detail
        let override_req = TextureCloneRequest {
            target_package_path: "/Game/Test/Iter8/MI_FlatGlobal".into(),
            target_object_name: "MI_FlatGlobal".into(),
            detail_normal: Some(("/Game/Test/Iter8/T_Detail_N".into(), "T_Detail_N".into())),
            global_normal_texture: Some(("/Game/Test/Iter8/T_Flat_N".into(), "T_Flat_N".into())),
            ..Default::default()
        };
        let tmp = std::env::temp_dir().join("ue_asset_iter8_global_normal_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Test/Iter8/MI_FlatGlobal.uasset");
        cloner
            .clone_to_files(&cloner.build_clone_spec_for_textures(&override_req), &dst)
            .unwrap();
        verify_package_identity(&tmp, &dst).unwrap();
        let rt2 = MaterialInstanceCloner::open_donor(&dst).unwrap();
        let p2 = rt2.inspect_parameters();
        assert_texture_param(
            &p2,
            "Simple_Normal_Texture_Global",
            "/Game/Test/Iter8/T_Flat_N",
            "T_Flat_N",
        );
        assert_texture_param(
            &p2,
            "Simple_Normal_Texture_Detail",
            "/Game/Test/Iter8/T_Detail_N",
            "T_Detail_N",
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn m_simple_specular_roundtrips_in_place_and_when_inserted() {
        let root = workspace_root();
        let tmp = std::env::temp_dir().join("ue_asset_iter8_specular_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);

        // 1. In-place patch on MI_WalesGravelScatter (already defines Specular = 0.20)
        let gravel_path =
            root.join("work/acr/acr07-donors/acr/Content/Props/Rocks/MI_WalesGravelScatter.uasset");
        if gravel_path.is_file() {
            let gc = MaterialInstanceCloner::open_donor(&gravel_path).unwrap();
            let req = TextureCloneRequest {
                target_package_path: "/Game/Test/Iter8/MI_GravelSpec".into(),
                target_object_name: "MI_GravelSpec".into(),
                specular: Some(0.08),
                ..Default::default()
            };
            let (ua, ue) = gc.clone_for_textures(&req).unwrap();
            assert_eq!(ue.len(), gc.raw_uexp.len(), "in-place patch must keep len");
            let rt = MaterialInstanceCloner::from_donor_bytes(&ua, ue).unwrap();
            assert!(matches!(
                rt.inspect_parameters().get("Specular"),
                Some(MaterialParamValue::Scalar { value, .. }) if (*value - 0.08).abs() < 1e-6
            ));
        }

        // 2. Insert into MI_ItaLivPoles & MI_MonBolStoneWallB (neither defines Specular originally)
        let poles_path = root.join(
            "work/acr/native-material-resources/051ebfc90e5830f13a9de15d7ec7e0ab5dedfc9b337366596e3daf5ef73ce26c/legacy/acr/Content/Props/LivignoProps/ItaLivPoles/MI_ItaLivPoles.uasset",
        );
        for (tag, donor_opt, target_spec) in [
            ("Poles", poles_path.is_file().then_some(poles_path), 0.08f32),
            ("Wall", find_stone_wall_donor(&root), 0.28f32),
        ] {
            if let Some(donor_path) = donor_opt {
                assert_specular_inserted_donor(&tmp, tag, &donor_path, target_spec);
            }
        }
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_specular_inserted_donor(tmp: &Path, tag: &str, donor_path: &Path, target_spec: f32) {
        let cloner = MaterialInstanceCloner::open_donor(donor_path).unwrap();
        let orig_params = cloner.inspect_parameters();
        assert!(!orig_params.contains_key("Specular"));
        let orig_parent = cloner.parent_material();
        let orig_serial_size = cloner.header.exports[0].serial_size;
        let orig_nref = cloner.header.names_referenced_from_export_data_count;

        let req = TextureCloneRequest {
            target_package_path: format!("/Game/Test/Iter8/MI_{tag}Spec"),
            target_object_name: format!("MI_{tag}Spec"),
            diffuse: Some((format!("/Game/Test/Iter8/T_{tag}_B"), format!("T_{tag}_B"))),
            global_normal_texture: Some((
                format!("/Game/Test/Iter8/T_{tag}_FlatN"),
                format!("T_{tag}_FlatN"),
            )),
            specular: Some(target_spec),
            ..Default::default()
        };
        let dst = tmp.join(format!("acr/Content/Test/Iter8/MI_{tag}Spec.uasset"));
        cloner
            .clone_to_files(&cloner.build_clone_spec_for_textures(&req), &dst)
            .unwrap();
        verify_package_identity(tmp, &dst).unwrap();

        let rt = MaterialInstanceCloner::open_donor(&dst).unwrap();
        assert_eq!(rt.parent_material(), orig_parent);
        assert_eq!(
            rt.header.name_at(rt.header.exports[0].object_name.0),
            Some(format!("MI_{tag}Spec").as_str())
        );
        assert_eq!(
            rt.header.exports[0].serial_size,
            orig_serial_size + SCALAR_PARAM_ENTRY_BYTES as i64
        );
        assert_eq!(
            rt.raw_uexp.len(),
            cloner.raw_uexp.len() + SCALAR_PARAM_ENTRY_BYTES
        );
        assert_eq!(
            rt.header.names_referenced_from_export_data_count,
            orig_nref + 1
        );
        let spec_idx = rt
            .header
            .find_name("Specular")
            .expect("Specular name missing");
        assert!(spec_idx < rt.header.names_referenced_from_export_data_count);
        let rt_params = rt.inspect_parameters();
        assert!(matches!(
            rt_params.get("Specular"),
            Some(MaterialParamValue::Scalar { value, .. })
                if (*value - target_spec).abs() < 1e-6
        ));
        assert_texture_param(
            &rt_params,
            "Simple_BaseColor_Texture",
            &format!("/Game/Test/Iter8/T_{tag}_B"),
            &format!("T_{tag}_B"),
        );
        if orig_params.contains_key("Simple_Normal_Texture_Global") {
            assert_texture_param(
                &rt_params,
                "Simple_Normal_Texture_Global",
                &format!("/Game/Test/Iter8/T_{tag}_FlatN"),
                &format!("T_{tag}_FlatN"),
            );
        }
        assert!(
            rt.raw_uexp[SCALAR_PARAM_ENTRY_BYTES..]
                .windows(25)
                .any(|w| w == b"FMaterialShaderMapContent")
        );
    }

    #[test]
    fn foliage_two_sided_ao_pow_pre_roundtrips() {
        let leaf_path = workspace_root().join(
            "work/acr/acr07-donors/acr/Content/Foliage/Trees/Olivetree/MI_Olivetree01OliveleafMat.uasset",
        );
        if !leaf_path.is_file() {
            return;
        }
        let cloner = MaterialInstanceCloner::open_donor(&leaf_path).unwrap();
        let orig_pow = match cloner.inspect_parameters().get("AO Pow Pre") {
            Some(MaterialParamValue::Scalar { value, .. }) => *value,
            other => panic!("expected donor AO Pow Pre scalar, got {other:?}"),
        };
        assert!(
            (orig_pow - 2.10).abs() < 1e-3,
            "unexpected donor AO Pow Pre {orig_pow}"
        );

        // 1. None keeps donor 2.10
        let (u1, e1) = cloner
            .clone_foliage_two_sided(&FoliageTwoSidedCloneRequest {
                target_package_path: "/Game/Test/Iter8/MI_LeafDefault".into(),
                target_object_name: "MI_LeafDefault".into(),
                ao_min: Some(0.58),
                ..Default::default()
            })
            .unwrap();
        let p1 = MaterialInstanceCloner::from_donor_bytes(&u1, e1)
            .unwrap()
            .inspect_parameters();
        assert!(matches!(
            p1.get("AO Pow Pre"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - orig_pow).abs() < 1e-4
        ));
        assert!(matches!(
            p1.get("AO Min"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 0.58).abs() < 1e-4
        ));

        // 2. Some overrides AO Pow Pre cleanly alongside AO Min / AO Max
        let (u2, e2) = cloner
            .clone_foliage_two_sided(&FoliageTwoSidedCloneRequest {
                target_package_path: "/Game/Test/Iter8/MI_LeafLifted".into(),
                target_object_name: "MI_LeafLifted".into(),
                ao_min: Some(0.58),
                ao_max: Some(1.0),
                ao_pow_pre: Some(1.10),
                ..Default::default()
            })
            .unwrap();
        let p2 = MaterialInstanceCloner::from_donor_bytes(&u2, e2)
            .unwrap()
            .inspect_parameters();
        assert!(matches!(
            p2.get("AO Pow Pre"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 1.10).abs() < 1e-4
        ));
        assert!(matches!(
            p2.get("AO Min"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 0.58).abs() < 1e-4
        ));
        assert!(matches!(
            p2.get("AO Max"),
            Some(MaterialParamValue::Scalar { value, .. }) if (*value - 1.0).abs() < 1e-4
        ));
    }

    #[test]
    fn find_scalar_parameter_array_rejects_vector_and_texture_arrays() {
        let leaf_path = workspace_root().join(
            "work/acr/acr07-donors/acr/Content/Foliage/Trees/Olivetree/MI_Olivetree01OliveleafMat.uasset",
        );
        if !leaf_path.is_file() {
            return;
        }
        let cloner = MaterialInstanceCloner::open_donor(&leaf_path).unwrap();
        let header = &cloner.header;
        let tex_imp = cloner
            .inspect_parameters()
            .values()
            .find_map(|v| match v {
                MaterialParamValue::Texture { import_index, .. } => Some(*import_index),
                _ => None,
            })
            .expect("donor texture import");
        let name_idx = header.find_name("AO Min").unwrap_or(0);

        let push_info = |buf: &mut Vec<u8>, ni: i32| {
            buf.extend_from_slice(&[0x00, 0x07, 0x00, 0x07]);
            buf.extend_from_slice(&ni.to_le_bytes());
            buf.extend_from_slice(&0i32.to_le_bytes());
            buf.push(0x02);
            buf.extend_from_slice(&(-1i32).to_le_bytes());
        };

        // 2-element VectorParameterValues (stride +16 value +16 guid): must return None.
        let mut vec_uexp = vec![0u8; 4];
        vec_uexp.extend_from_slice(&2u32.to_le_bytes());
        for _ in 0..2 {
            push_info(&mut vec_uexp, name_idx);
            for c in [1.0f32, 0.5, 0.25, 1.0] {
                vec_uexp.extend_from_slice(&c.to_bits().to_le_bytes());
            }
            vec_uexp.extend_from_slice(&[0u8; 16]);
        }
        assert_eq!(find_scalar_parameter_array(header, &vec_uexp), None);

        // 1-element TextureParameterValues (4B Texture2D import ref + 16B guid): must return None.
        let mut tex_uexp = vec![0u8; 4];
        tex_uexp.extend_from_slice(&1u32.to_le_bytes());
        push_info(&mut tex_uexp, name_idx);
        tex_uexp.extend_from_slice(&tex_imp.to_le_bytes());
        tex_uexp.extend_from_slice(&[0u8; 16]);
        assert_eq!(find_scalar_parameter_array(header, &tex_uexp), None);

        // 2-element ScalarParameterValues (4B float + 16B guid): must locate array cleanly.
        let second_name_idx = header.find_name("AO Max").unwrap_or(name_idx);
        let mut scalar_uexp = vec![0u8; 4];
        scalar_uexp.extend_from_slice(&2u32.to_le_bytes());
        for (ni, val) in [(name_idx, 0.58f32), (second_name_idx, 1.0f32)] {
            push_info(&mut scalar_uexp, ni);
            scalar_uexp.extend_from_slice(&val.to_bits().to_le_bytes());
            scalar_uexp.extend_from_slice(&[0u8; 16]);
        }
        assert_eq!(
            find_scalar_parameter_array(header, &scalar_uexp),
            Some((4, 8))
        );
        if let Some(second_name) = header.name_at(second_name_idx) {
            assert!(scalar_array_contains_name(
                header,
                &scalar_uexp,
                8,
                2,
                second_name
            ));
        }
    }

    fn assert_service_park_terrain_params(params: &BTreeMap<String, MaterialParamValue>) {
        for (slot, expected_obj) in [
            ("Material1Color", "T_Layer1_C"),
            ("Material2Normal", "T_Layer2_N"),
            ("Material3Packed", "T_Layer3_L"),
            ("Material4Color", "T_Layer4_C"),
            ("DetailColorMap", "T_TileMacro_0_0_C"),
            ("MacroNormal", "T_TileMacro_0_0_N"),
            ("T_Near_C", "T_Layer1_C"),
        ] {
            assert!(
                matches!(params.get(slot), Some(MaterialParamValue::Texture { object_name, .. }) if object_name == expected_obj),
                "expected {slot} == {expected_obj}, got {:?}",
                params.get(slot)
            );
        }
        for (name, expected) in [
            ("Color_Luminosity", 1.0f32),
            ("Color_Desaturation", 0.0),
            ("Hue Intensity", 0.0),
            ("Flow Mask Intensity", 0.0),
            ("Slope Mask Intensity", 0.0),
            ("BlendingNoiseContrast", 0.65),
            ("Material1Size", 2.0),
            ("Material2Size", 2.5),
            ("Material3Size", 3.0),
            ("Fade Offset", 4_500.0),
            ("Fade Lenght", 8_000.0),
            ("Material1Specular", 0.06),
            ("Material2Specular", 0.06),
            ("Material2SpecularMask", 0.06),
            ("Material1NormalIntensity", TERRAIN_MAX_NORMAL_INTENSITY),
            ("Material3NormalIntensity", TERRAIN_MAX_NORMAL_INTENSITY),
        ] {
            assert!(
                matches!(params.get(name), Some(MaterialParamValue::Scalar { value, .. }) if (*value - expected).abs() < 1e-4),
                "expected {name} == {expected}, got {:?}",
                params.get(name)
            );
        }
    }

    fn build_synthetic_snow_rock_uexp() -> Vec<u8> {
        let mut uexp = Vec::new();
        // VectorParameterValues: Color Mult + AlbedoControls (non-unit donor values).
        for (name_idx, rgba) in [(8i32, [0.6f32, 0.7, 0.8, 1.0]), (9, [1.3, 0.9, 1.0, 0.0])] {
            uexp.extend_from_slice(&[0x00, 0x07, 0x00, 0x07]);
            uexp.extend_from_slice(&name_idx.to_le_bytes());
            uexp.extend_from_slice(&0i32.to_le_bytes());
            uexp.push(0x02);
            uexp.extend_from_slice(&(-1i32).to_le_bytes());
            for c in rgba {
                uexp.extend_from_slice(&c.to_le_bytes());
            }
            uexp.extend_from_slice(&[0xAA; 16]);
        }
        // TextureParameterValues: Tex Color (-4), Tex Normal (-6), Tex Packed (-8).
        for (name_idx, imp_ref) in [(5i32, -4i32), (6, -6), (7, -8)] {
            uexp.extend_from_slice(&[0x00, 0x07, 0x00, 0x07]);
            uexp.extend_from_slice(&name_idx.to_le_bytes());
            uexp.extend_from_slice(&0i32.to_le_bytes());
            uexp.push(0x02);
            uexp.extend_from_slice(&(-1i32).to_le_bytes());
            uexp.extend_from_slice(&imp_ref.to_le_bytes());
            uexp.extend_from_slice(&[0xCC; 16]);
        }
        // Sentinel representing cooked StaticSwitchParameter(EnableSnowLayer = true) + shader map tail.
        uexp.extend_from_slice(&[0x00, 0x0B, 0x00, 0x07]);
        uexp.extend_from_slice(&10i32.to_le_bytes());
        uexp.extend_from_slice(&0i32.to_le_bytes());
        uexp.push(0x02);
        uexp.extend_from_slice(&(-1i32).to_le_bytes());
        uexp.push(1); // EnableSnowLayer = true
        uexp.extend_from_slice(b"FMaterialShaderMapContent");
        uexp.extend_from_slice(&0x9E2A_83C1u32.to_le_bytes());
        uexp
    }

    fn synthetic_snow_rock_donor() -> MaterialInstanceCloner {
        let mut names = vec![
            "/Script/CoreUObject".to_string(),
            "/Script/Engine".to_string(),
            "Package".to_string(),
            "Material".to_string(),
            "Texture2D".to_string(),
            "Tex Color".to_string(),
            "Tex Normal".to_string(),
            "Tex Packed".to_string(),
            "Color Mult".to_string(),
            "AlbedoControls".to_string(),
            "EnableSnowLayer".to_string(),
        ];
        let names_ref_count = names.len() as i32;
        let push_name = |ns: &mut Vec<String>, s: &str| -> i32 {
            let idx = ns.len() as i32;
            ns.push(s.to_string());
            idx
        };
        let parent_pkg = push_name(&mut names, "/Game/Props/MasterMaterials/M_MasterBuildings");
        let parent_obj = push_name(&mut names, "M_MasterBuildings");
        let tex_c_pkg = push_name(&mut names, "/Game/Props/Sweden/T_Donor_C");
        let tex_c_obj = push_name(&mut names, "T_Donor_C");
        let tex_n_pkg = push_name(&mut names, "/Game/Props/Sweden/T_Donor_N");
        let tex_n_obj = push_name(&mut names, "T_Donor_N");
        let tex_p_pkg = push_name(&mut names, "/Game/Props/Sweden/T_Donor_P");
        let tex_p_obj = push_name(&mut names, "T_Donor_P");
        let obj_mi = push_name(&mut names, "MI_SweVarWarehouseGProps02");

        let imports = vec![
            FullImportEntry::new(0, 2, 0, parent_pkg),
            FullImportEntry::new(1, 3, -1, parent_obj),
            FullImportEntry::new(0, 2, 0, tex_c_pkg),
            FullImportEntry::new(1, 4, -3, tex_c_obj),
            FullImportEntry::new(0, 2, 0, tex_n_pkg),
            FullImportEntry::new(1, 4, -5, tex_n_obj),
            FullImportEntry::new(0, 2, 0, tex_p_pkg),
            FullImportEntry::new(1, 4, -7, tex_p_obj),
        ];

        let uexp = build_synthetic_snow_rock_uexp();
        let header = UAssetHeader {
            folder_name: "/Game/Props/Sweden/MI_SweVarWarehouseGProps02".to_string(),
            package_flags: 0,
            names,
            names_referenced_from_export_data_count: names_ref_count,
            imports,
            exports: vec![FullExportEntry {
                class_index: 0,
                super_index: 0,
                template_index: 0,
                outer_index: 0,
                object_name: (obj_mi, 0),
                object_flags: 0,
                serial_size: (uexp.len() - 4) as i64,
                serial_offset: 0,
                b_forced_export: 0,
                b_not_for_client: 0,
                b_not_for_server: 0,
                b_is_inherited_instance: 0,
                package_flags: 0,
                b_not_always_loaded_for_editor_game: 0,
                b_is_asset: 1,
                b_generate_public_hash: 0,
                first_export_dependency: 0,
                ser_before_ser_deps: 0,
                create_before_ser_deps: 0,
                ser_before_create_deps: 0,
                create_before_create_deps: 0,
            }],
            preload_dependencies: Vec::new(),
            data_resources: Vec::new(),
            trailing_null_bytes: 0,
        };
        MaterialInstanceCloner {
            header,
            raw_uexp: uexp,
        }
    }

    #[test]
    fn snow_rock_cloner_patches_slots_neutralizes_vectors_and_preserves_snow_tail() {
        let donor = synthetic_snow_rock_donor();
        let tail_len = 4 + 4 + 4 + 1 + 4 + 1 + b"FMaterialShaderMapContent".len() + 4;
        let orig_tail = donor.raw_uexp[donor.raw_uexp.len() - tail_len..].to_vec();

        let (ua, ue) = donor
            .clone_snow_rock(&SnowRockCloneRequest {
                target_package_path: "/Game/Environments/Sweden/Materials/MI_SnowBoulder_01"
                    .to_string(),
                target_object_name: "MI_SnowBoulder_01".to_string(),
                base_color: (
                    "/Game/Environments/Sweden/Textures/T_Boulder_C".to_string(),
                    "T_Boulder_C".to_string(),
                ),
                normal: Some((
                    "/Game/Environments/Sweden/Textures/T_Boulder_N".to_string(),
                    "T_Boulder_N".to_string(),
                )),
                packed_orm: Some((
                    "/Game/Environments/Sweden/Textures/T_Boulder_L".to_string(),
                    "T_Boulder_L".to_string(),
                )),
            })
            .unwrap();
        let rt = MaterialInstanceCloner::from_donor_bytes(&ua, ue).unwrap();
        assert_eq!(
            rt.parent_material(),
            Some((
                "/Game/Props/MasterMaterials/M_MasterBuildings".to_string(),
                "M_MasterBuildings".to_string()
            ))
        );
        let params = rt.inspect_parameters();
        assert_texture_param(
            &params,
            "Tex Color",
            "/Game/Environments/Sweden/Textures/T_Boulder_C",
            "T_Boulder_C",
        );
        assert_texture_param(
            &params,
            "Tex Normal",
            "/Game/Environments/Sweden/Textures/T_Boulder_N",
            "T_Boulder_N",
        );
        assert_texture_param(
            &params,
            "Tex Packed",
            "/Game/Environments/Sweden/Textures/T_Boulder_L",
            "T_Boulder_L",
        );
        assert!(matches!(
            params.get("Color Mult"),
            Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [1.0, 1.0, 1.0, 1.0])
        ));
        assert!(matches!(
            params.get("AlbedoControls"),
            Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [1.0, 1.0, 1.0, 0.0])
        ));
        assert_eq!(
            &rt.raw_uexp[rt.raw_uexp.len() - tail_len..],
            orig_tail.as_slice()
        );

        // Optional normal/packed_orm = None leaves donor bindings untouched.
        let (ua2, ue2) = donor
            .clone_snow_rock(&SnowRockCloneRequest {
                target_package_path: "/Game/Environments/Sweden/Materials/MI_SnowBoulder_02"
                    .to_string(),
                target_object_name: "MI_SnowBoulder_02".to_string(),
                base_color: (
                    "/Game/Environments/Sweden/Textures/T_Boulder2_C".to_string(),
                    "T_Boulder2_C".to_string(),
                ),
                normal: None,
                packed_orm: None,
            })
            .unwrap();
        let p2 = MaterialInstanceCloner::from_donor_bytes(&ua2, ue2)
            .unwrap()
            .inspect_parameters();
        assert_texture_param(
            &p2,
            "Tex Color",
            "/Game/Environments/Sweden/Textures/T_Boulder2_C",
            "T_Boulder2_C",
        );
        assert_texture_param(
            &p2,
            "Tex Normal",
            "/Game/Props/Sweden/T_Donor_N",
            "T_Donor_N",
        );
        assert_texture_param(
            &p2,
            "Tex Packed",
            "/Game/Props/Sweden/T_Donor_P",
            "T_Donor_P",
        );
    }

    #[test]
    fn oracle_clone_mon_sis_cliff_world_up_snow_rock_zero_vt() {
        let donor_path = workspace_root().join(
            "work/acr/acr07-donors/acr/Content/Props/MonteCarloProps/MonSisCliffs/MI_MonSisCliffParent.uasset",
        );
        if !donor_path.is_file() {
            return;
        }
        let donor = MaterialInstanceCloner::open_donor(&donor_path).unwrap();
        assert!(donor.is_world_up_snow_rock_donor());

        let req = WorldUpSnowRockCloneRequest {
            target_package_path: "/Game/Test/Props/Materials/MI_SnowBoulderWorldUp".to_string(),
            target_object_name: "MI_SnowBoulderWorldUp".to_string(),
            rock_base_color: (
                "/Game/Test/Textures/T_Rock_B".to_string(),
                "T_Rock_B".to_string(),
            ),
            rock_normal: Some((
                "/Game/Test/Textures/T_Rock_N".to_string(),
                "T_Rock_N".to_string(),
            )),
            rock_packed_orm: Some((
                "/Game/Test/Textures/T_Rock_L".to_string(),
                "T_Rock_L".to_string(),
            )),
            snow_base_color: (
                "/Game/Test/Textures/T_RockSnowCapB".to_string(),
                "T_RockSnowCapB".to_string(),
            ),
            snow_normal: Some((
                "/Game/Test/Textures/T_RockSnowCapN".to_string(),
                "T_RockSnowCapN".to_string(),
            )),
            snow_packed_orm: Some((
                "/Game/Test/Textures/T_RockSnowCapL".to_string(),
                "T_RockSnowCapL".to_string(),
            )),
            snow_size_m: None,
            snow_blend_amount: None,
            snow_blend_sharpness: None,
        };
        let (ua, ue) = donor.clone_world_up_snow_rock(&req).unwrap();
        // Only imports + scalar/vector values change; cooked switches & shader tail stay intact.
        assert_eq!(ue.len(), donor.raw_uexp.len());
        assert_eq!(&ue[2200..], &donor.raw_uexp[2200..]);

        let tmp = std::env::temp_dir().join("ue_asset_mon_sis_world_up_snow_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Test/Props/Materials/MI_SnowBoulderWorldUp.uasset");
        donor
            .clone_to_files(&donor.build_world_up_snow_rock_spec(&req), &dst)
            .unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let rt = MaterialInstanceCloner::from_donor_bytes(&ua, ue).unwrap();
        assert!(
            !rt.header
                .names
                .iter()
                .any(|n| n.contains("VT_") || n.contains("VirtualTexture")),
            "cloned MI_MonSisCliffParent must have zero VT references"
        );
        let params = rt.inspect_parameters();
        assert_world_up_snow_rock_params(&params);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_world_up_snow_rock_params(params: &BTreeMap<String, MaterialParamValue>) {
        for (slot, exp_pkg, exp_obj) in [
            (
                "Mat1_BaseColor(B)",
                "/Game/Test/Textures/T_Rock_B",
                "T_Rock_B",
            ),
            ("Mat1_Normal(N)", "/Game/Test/Textures/T_Rock_N", "T_Rock_N"),
            ("Mat1_Packed(L)", "/Game/Test/Textures/T_Rock_L", "T_Rock_L"),
            (
                "Mat2_BaseColor(B)",
                "/Game/Test/Textures/T_Rock_B",
                "T_Rock_B",
            ),
            ("Mat2_Normal(N)", "/Game/Test/Textures/T_Rock_N", "T_Rock_N"),
            ("Mat2_Packed(L)", "/Game/Test/Textures/T_Rock_L", "T_Rock_L"),
            (
                "Mat3TextureColor",
                "/Game/Test/Textures/T_RockSnowCapB",
                "T_RockSnowCapB",
            ),
            (
                "Mat3TextureNormal",
                "/Game/Test/Textures/T_RockSnowCapN",
                "T_RockSnowCapN",
            ),
            (
                "Mat3TexturePacked",
                "/Game/Test/Textures/T_RockSnowCapL",
                "T_RockSnowCapL",
            ),
            (
                "Global_AO_Texture",
                "/Game/Props/MasterMaterials/T_placeholder_G",
                "T_placeholder_G",
            ),
            (
                "Global_ColorVar_Texture",
                "/Game/Props/MasterMaterials/T_Placeholder_M",
                "T_Placeholder_M",
            ),
            (
                "Global_Normal(N)",
                "/Game/Props/MasterMaterials/T_Placeholder_N",
                "T_Placeholder_N",
            ),
        ] {
            assert_texture_param(params, slot, exp_pkg, exp_obj);
        }
        for (name, expected) in [
            ("BaseColorIntensity", 1.0f32),
            ("Mat1_UVTiling", 1.0),
            ("Mat1_NormalStrength", 1.0),
            ("Mat1_DetailNormal_Strength", 0.0),
            ("Mat2_UVTiling", 1.0),
            ("Mat2_NormalStrength", 1.0),
            ("Mat3Size", 3.0),
            ("Mat3_AdditionalBlendFromTop_Amount", 1.10),
            ("Mat3_AdditionalBlendFromTop_Sharpness", 5.5),
            ("Mat3Specular1", 0.06),
            ("Mat3NormalIntensity", 1.25),
        ] {
            assert!(
                matches!(params.get(name), Some(MaterialParamValue::Scalar { value, .. }) if (*value - expected).abs() < 1e-4),
                "expected {name} == {expected}, got {:?}",
                params.get(name)
            );
        }
        for name in [
            "Mat1_AlbedoControls",
            "Mat1_ColorVariationTintMult",
            "Mat2_AlbedoControls",
            "Mat2_ColorVariationTintMult",
            "Mat3AlbedoControls",
            "Mat3Tint",
        ] {
            assert!(
                matches!(params.get(name), Some(MaterialParamValue::Vector { value, .. }) if vec4_approx_eq(*value, [1.0, 1.0, 1.0, 0.0])),
                "expected {name} == [1, 1, 1, 0], got {:?}",
                params.get(name)
            );
        }
    }

    #[test]
    fn oracle_clone_metal_construction_fence_masked_road_zero_vt() {
        let donor_path = workspace_root().join(
            "work/acr/acr07-donors/acr/Content/Props/Misc/MetalConstructionFenceA/MI_MetalConstructionFenceAOpacity.uasset",
        );
        if !donor_path.is_file() {
            return;
        }
        let donor = MaterialInstanceCloner::open_donor(&donor_path).unwrap();
        assert_eq!(donor.parent_material().unwrap().1, "M_MasterMaskedSurfaces");
        assert!(donor.is_masked_road_donor());
        assert!(
            !donor
                .header
                .names
                .iter()
                .any(|n| n.contains("PM_WallMetalPole"))
        );

        let (ua, ue) = donor
            .clone_masked_road_surface(
                "/Game/Test/Materials/MI_MaskedRoad",
                "MI_MaskedRoad",
                ("/Game/Test/Textures/T_RoadB", "T_RoadB"),
                ("/Game/Test/Textures/T_RoadN", "T_RoadN"),
                ("/Game/Test/Textures/T_RoadL", "T_RoadL"),
            )
            .unwrap();
        assert_eq!(ue.len(), donor.raw_uexp.len());
        assert_eq!(&ue[0x130..], &donor.raw_uexp[0x130..]);

        let tmp = std::env::temp_dir().join("ue_asset_masked_road_fence_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Test/Materials/MI_MaskedRoad.uasset");
        fs::create_dir_all(dst.parent().unwrap()).unwrap();
        fs::write(&dst, &ua).unwrap();
        fs::write(dst.with_extension("uexp"), &ue).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let rt = MaterialInstanceCloner::from_donor_bytes(&ua, ue).unwrap();
        assert!(rt.is_masked_road_donor());
        assert!(
            !rt.header
                .names
                .iter()
                .any(|n| n.contains("VT_") || n.contains("VirtualTexture")),
            "cloned MI_MetalConstructionFenceAOpacity must have zero VT references"
        );
        let params = rt.inspect_parameters();
        for (slot, exp_pkg, exp_obj) in [
            (
                "Texture Color/Opacity",
                "/Game/Test/Textures/T_RoadB",
                "T_RoadB",
            ),
            ("Texture Normal", "/Game/Test/Textures/T_RoadN", "T_RoadN"),
            (
                "Texture AO/Rough/Metal",
                "/Game/Test/Textures/T_RoadL",
                "T_RoadL",
            ),
        ] {
            assert_texture_param(&params, slot, exp_pkg, exp_obj);
        }
        assert!(
            matches!(params.get("Tiling"), Some(MaterialParamValue::Scalar { value, .. }) if (*value - 1.0).abs() < 1e-4),
            "expected Tiling == 1.0, got {:?}",
            params.get("Tiling")
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }
}
