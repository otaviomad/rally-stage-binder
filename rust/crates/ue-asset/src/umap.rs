use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

use crate::package::{FullExportEntry, FullImportEntry, PACKAGE_TAG, UAssetHeader, write_fstring};
use crate::properties::{PropertyValue, read_unversioned_properties, write_unversioned_properties};
use crate::usmap::Usmap;
use crate::world_partition::{ReflectionCaptureSpec, WeatherOcclusionSpec};

/// Specification for adding a `StaticMeshActor` + `StaticMeshComponent` pair to a `.umap`.
#[derive(Debug, Clone)]
pub struct StaticMeshActorSpec {
    pub actor_name: String,
    pub component_name: String,
    pub mesh_package_path: String,
    pub mesh_asset_name: String,
    /// World location in UE cm `[x, y, z]`.
    pub location: [f64; 3],
    /// World rotation in degrees `[pitch, yaw, roll]`.
    pub rotation: [f64; 3],
    /// World scale `[sx, sy, sz]`.
    pub scale: [f64; 3],
    /// Optional draw distance (`LDMaxDrawDistance` & `CachedMaxDrawDistance`, in cm). `0.0` = unbounded.
    pub max_draw_distance: f32,
    /// Optional `OverrideMaterials`: list of `(material_package_path, material_asset_name)`.
    pub override_materials: Vec<(String, String)>,
    /// Optional `RuntimeVirtualTextures`: list of stock RVT `(package_path, asset_name)` pairs
    /// that this component renders into (RVT-only terrain writers).
    pub runtime_virtual_textures: Vec<(String, String)>,
    /// Optional `ERuntimeVirtualTextureMainPassType` enum entry name (e.g. `"Never"` renders
    /// the component only into its Runtime Virtual Textures, never into the main pass).
    pub rvt_render_pass_type: Option<&'static str>,
    /// Whether `StaticMeshComponent` casts shadows (`CastShadow`, `bCastDynamicShadow`,
    /// `bCastStaticShadow`). Defaults to `true`; when `false`, all three shadow flags are
    /// explicitly emitted as `false` (eliminating floating road-edge and L-junction shadows).
    pub cast_shadow: bool,
    /// When `true`, emits `BodyInstance { CollisionEnabled: NoCollision (0),
    /// CollisionProfileName: "NoCollision" }` on `StaticMeshComponent` so visual meshes never
    /// attach a Chaos AABB collider that blocks Photo Mode cameras.
    pub no_collision: bool,
    /// Whether `StaticMeshComponent` receives deferred decals (`bReceivesDecals`). Defaults to
    /// `true`; set `false` on vertical props, guardrails, barriers, signs, and fences so road
    /// decals never bleed vertically onto roadside furniture.
    pub receives_decals: bool,
}

impl StaticMeshActorSpec {
    pub fn new(
        actor_name: impl Into<String>,
        mesh_package_path: impl Into<String>,
        mesh_asset_name: impl Into<String>,
    ) -> Self {
        Self {
            actor_name: actor_name.into(),
            component_name: "StaticMeshComponent0".to_string(),
            mesh_package_path: mesh_package_path.into(),
            mesh_asset_name: mesh_asset_name.into(),
            location: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            max_draw_distance: 0.0,
            override_materials: Vec::new(),
            runtime_virtual_textures: Vec::new(),
            rvt_render_pass_type: None,
            cast_shadow: true,
            no_collision: false,
            receives_decals: true,
        }
    }
}

/// Specification for emitting an ACR 0.7 destructible/movable `BC_PhysicsActor_C`
/// (`/Game/Data/Environments/Common/BC_PhysicsActor`) with its Blueprint-created
/// `PhysicsActor` (`PhysicsActorComponent`) SCS subobject and `StaticMeshComponent0` root.
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicsActorSpec {
    pub actor_name: String,
    pub mesh_package_path: String,
    pub mesh_asset_name: String,
    /// World location in UE cm `[x, y, z]`.
    pub location: [f64; 3],
    /// World rotation in degrees `[pitch, yaw, roll]`.
    pub rotation: [f64; 3],
    /// World scale `[sx, sy, sz]`.
    pub scale: [f64; 3],
    /// Optional draw distance (`LDMaxDrawDistance` & `CachedMaxDrawDistance`, in cm). `0.0` = unbounded.
    pub max_draw_distance: f32,
    /// Optional `OverrideMaterials`: list of `(material_package_path, material_asset_name)`.
    pub override_materials: Vec<(String, String)>,
    /// Optional mass override in kg (`BodyInstance.bOverrideMass = true`, `MassInKgOverride`).
    pub mass_kg_override: Option<f32>,
    /// Optional physical material override `(package_path, asset_name)`
    /// (e.g. `("/Game/Data/Gameplay/PhysicalMaterials/PM_WallWood", "PM_WallWood")`).
    pub phys_material: Option<(String, String)>,
    /// Whether `StaticMeshComponent0` receives deferred decals (defaults to `false`).
    pub receives_decals: bool,
}

impl PhysicsActorSpec {
    pub fn new(
        actor_name: impl Into<String>,
        mesh_package_path: impl Into<String>,
        mesh_asset_name: impl Into<String>,
    ) -> Self {
        Self {
            actor_name: actor_name.into(),
            mesh_package_path: mesh_package_path.into(),
            mesh_asset_name: mesh_asset_name.into(),
            location: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            max_draw_distance: 0.0,
            override_materials: Vec::new(),
            mass_kg_override: None,
            phys_material: None,
            receives_decals: false,
        }
    }
}

/// Calibrated `SkyLightComponent::Intensity` after neutralizing donor baked GI probes
/// (`DMNumBrickLODs = 0`), restoring natural ACR contrast without unoccluded blowout.
pub const CALIBRATED_SKYLIGHT_INTENSITY: f32 = 1.05;
/// Calibrated `SkyLightComponent::LowerHemisphereColor` (linear RGBA) restoring shadow depth
/// under trees, cliffs, and vehicles when donor `DMSHTextures` are stripped.
pub const CALIBRATED_SKYLIGHT_LOWER_HEMISPHERE_COLOR: [f32; 4] = [0.14, 0.14, 0.14, 1.0];
/// Calibrated `PostProcessSettings::AutoExposureBias` EV eliminating +0.65 EV highlight blowout
/// on unoccluded sunlit gravel, asphalt, and snow.
pub const CALIBRATED_AUTO_EXPOSURE_BIAS: f32 = 0.35;

/// Complete specification for wiring native per-stage Kunos `DarkMatter` GI (`DMSHTextures`)
/// and `PrecomputedShadowsMaps` onto `BC_DMSky_*`'s `Sun`, `Captured Scene Sky Light`, and
/// `PostProcess` components.
#[derive(Debug, Clone, PartialEq)]
pub struct BakedDmLightingSpec {
    pub indirection_map_pkg: String,
    pub probe_z_offset_map_pkg: String,
    pub sh_texture_pkgs: [String; 6],
    pub shadow_map_pkgs: [String; 4],
    pub dm_num_brick_lods: i32,
    pub dm_global_bounds_min_cm: [f64; 3],
    pub dm_global_bounds_max_cm: [f64; 3],
    pub dm_height_scale_offset: [f64; 2],
    pub dm_sh_scale_offsets: [[f64; 2]; 9],
    pub dm_irradiance_brick_sizes: Vec<[i32; 3]>,
    pub dm_irradiance_brick_extents_cm: Vec<[f64; 3]>,
    pub dm_occlusion_pow: f32,
    pub dm_sky_bounce: f32,
    pub dm_sun_bounce: f32,
    pub skylight_intensity: f32,
    pub skylight_lower_hemisphere_color: [f32; 4],
    pub sun_day_time: f32,
    pub sun_time_range: [f64; 2],
    pub precomputed_shadows_global: f32,
    pub auto_exposure_bias: f32,
}

/// Summary returned by [`UmapBuilder::apply_baked_dm_lighting`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BakedDmLightingReport {
    pub cubemap_skylight_neutralized: bool,
    pub post_process_patched: bool,
    pub indirection_map_ref: i32,
    pub probe_z_offset_map_ref: i32,
    pub sh_texture_refs: [i32; 6],
    pub shadow_map_refs: [i32; 4],
}

/// UE5 `EAdditiveFoggyCloudyAdditiveBlendMode` for `DayPhaseAndWeatherBasedFloat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum FoggyCloudyBlendMode {
    #[default]
    Add = 0,
    Min = 1,
    Max = 2,
}

/// UE5 `DayPhaseBasedFloat` driving input on `BC_DMSky_*` (e.g. `Rayleigh Scattering Scale`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DayPhaseFloatSpec {
    pub sunrise: f32,
    pub day: f32,
    pub sunset: f32,
    pub night: f32,
}

/// UE5 `DayPhaseAndWeatherBasedFloat` driving input on `BC_DMSky_*` (e.g. `Overall Intensity`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DayPhaseWeatherFloatSpec {
    pub foggy_cloudy_blend_mode: FoggyCloudyBlendMode,
    pub foggy_additive: f32,
    pub cloudy_additive: f32,
    pub sunrise: f32,
    pub day: f32,
    pub sunset: f32,
    pub night: f32,
}

/// UE5 `DayPhaseAndWeatherBasedLinearColor` driving input on `BC_DMSky_*`
/// (e.g. `Sky Light Color Multiplier`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DayPhaseWeatherLinearColorSpec {
    pub foggy_additive: [f32; 4],
    pub cloudy_additive: [f32; 4],
    pub sunrise: [f32; 4],
    pub day: [f32; 4],
    pub sunset: [f32; 4],
    pub night: [f32; 4],
}

/// Complete stage atmosphere, fog altitude, MPC dust, exposure, and regional crowd manager patch
/// applied onto the official ACR 0.7 Wales donor spine inside `PersistentLevel`.
#[derive(Debug, Clone, PartialEq)]
pub struct StageAtmospherePatchSpec {
    pub latitude: f64,
    pub longitude: f64,
    pub month: i32,
    pub day: i32,
    /// UTC timezone offset in hours (`BC_DMSky_*::Time Zone`).
    pub time_zone_hours: f64,
    /// Regional `Cloud Coverage` & `Local Cloud Coverage` (e.g. `0.18` arid, `0.22` med, `0.35` temperate).
    pub cloud_coverage: f64,
    /// Regional `Fog` amount (e.g. `0.25` arid, `0.32` med, `0.45` snow, `0.50` temperate).
    pub fog_amount: f64,
    /// `BC_DMSky_*::PostProcess.Settings.AutoExposureBias` (EV; calibrated default `0.35`).
    pub auto_exposure_bias: f32,
    /// Lowest road/stage Z in UE cm. Places `HeightFog` `-6,800 cm` below stage floor (matching
    /// official Wales `-68 m` & Munster `-69 m`) and shifts cloud heights relative to `Z = 0`.
    pub stage_min_z_cm: f64,
    /// `BC_PerTrackGraphicsSettings_C.MPCs` `TrackDustType` (`0.0` tarmac, `1.0` gravel).
    pub track_dust_type: f32,
    /// Optional verified stock `BC_CrowdSystemManager_<Region>_C` suffix (`"Alsace"`, `"Autumn"`,
    /// `"Greece"`, `"Sweden"`, `"Wales"`, `"Winter"`).
    pub crowd_manager_region: Option<String>,
    /// `BC_WeatherActor_C.weather_data.global_wetness` (`0.0` dry stages; donor Wales `0.10`
    /// must not leak onto dry stages while `M_AsphaltMaster_Adv` `Wet_*` params stay live for
    /// dynamic weather).
    pub global_wetness: f32,
    /// Optional `BC_DMSky_*::SkyAtmosphere.MieScatteringScale` override (`0.012` Wales donor,
    /// `0.0072` stock Greece, `0.0028` arid MX/KE/AR). `None` preserves the donor value.
    pub mie_scattering_scale: Option<f32>,
    /// Optional `BC_DMSky_*::SkyAtmosphere.MieAnisotropy` override (`0.75` Wales/Greece donor,
    /// `0.50` arid, `0.55` med, `0.62` temperate/alpine). `None` preserves the donor value.
    pub mie_anisotropy: Option<f32>,
    /// Optional `BC_DMSky_*::SkyAtmosphere.HeightFogContribution` override (`4.124` Wales donor,
    /// `3.011` stock Greece, `1.0` arid). `None` preserves the donor value.
    pub height_fog_contribution: Option<f32>,
    /// Optional `BC_DMSky_Candidate_C::"Weather Fog  Range"` (`Vector2D` `[min, max]`, `f64`).
    /// Driving input read by `Tick::Set Variables Controlled by Weather()`.
    pub weather_fog_range: Option<[f64; 2]>,
    /// Optional `BC_DMSky_Candidate_C::"Weather Cloudy Range"` (`Vector2D` `[min, max]`, `f64`).
    pub weather_cloudy_range: Option<[f64; 2]>,
    /// Optional `BC_DMSky_Candidate_C::"Rayleigh Scattering Scale"` (`DayPhaseBasedFloat`).
    pub rayleigh_scattering_scale: Option<DayPhaseFloatSpec>,
    /// Optional `BC_DMSky_Candidate_C::"Overall Intensity"` (`DayPhaseAndWeatherBasedFloat`).
    pub overall_intensity: Option<DayPhaseWeatherFloatSpec>,
    /// Optional `BC_DMSky_Candidate_C::"Overall Intensity Internal"` (`Double`) initial state so
    /// frame 0 before weather tick does not retain donor `2.0`.
    pub overall_intensity_internal: Option<f64>,
    /// Optional `BC_DMSky_Candidate_C::"Sky Light Color Multiplier"`
    /// (`DayPhaseAndWeatherBasedLinearColor`) for subtle warm shadow fill on arid/med stages.
    pub sky_light_color_multiplier: Option<DayPhaseWeatherLinearColorSpec>,
    /// Optional `BC_DMSky_Candidate_C::"Sky Light Lower Hemisphere Tint (Capture Based)"`
    /// (`LinearColor` `[R, G, B, A]`).
    pub lower_hemisphere_tint: Option<[f32; 4]>,
    /// Optional `BC_DMSky_Candidate_C::"Exposure Brightness Range"` (`FloatRange`, inclusive
    /// `[lower, upper]`).
    pub exposure_brightness_range: Option<[f32; 2]>,
    /// Optional `BC_WeatherActor_C.weather_data.global_gloominess` (`0.0..=1.0`).
    pub global_gloominess: Option<f32>,
    /// Optional `BC_WeatherActor_C.weather_data.global_fogginess` (`0.0..=1.0`).
    pub global_fogginess: Option<f32>,
    /// Optional time of day in UDS `0.0..=2400.0` format (e.g. `1200.0` midday).
    /// Patches both `BC_DMSky_Candidate_C."Time Of Day"` (`Double`) and
    /// `BC_WeatherActor_C.weather_data.global_day_time` (`Float`).
    pub time_of_day: Option<f32>,
}

impl Default for StageAtmospherePatchSpec {
    fn default() -> Self {
        Self {
            latitude: 0.0,
            longitude: 0.0,
            month: 6,
            day: 21,
            time_zone_hours: 0.0,
            cloud_coverage: 0.55,
            fog_amount: 1.05,
            auto_exposure_bias: CALIBRATED_AUTO_EXPOSURE_BIAS,
            stage_min_z_cm: 0.0,
            track_dust_type: 0.0,
            crowd_manager_region: None,
            global_wetness: 0.0,
            mie_scattering_scale: None,
            mie_anisotropy: None,
            height_fog_contribution: None,
            weather_fog_range: None,
            weather_cloudy_range: None,
            rayleigh_scattering_scale: None,
            overall_intensity: None,
            overall_intensity_internal: None,
            sky_light_color_multiplier: None,
            lower_hemisphere_tint: None,
            exposure_brightness_range: None,
            global_gloominess: None,
            global_fogginess: None,
            time_of_day: None,
        }
    }
}

/// Specification for emitting an official ACR 0.7 `BC_CrowdManagedAmbientSound_C` OBB
/// (`/Game/Data/Crowd/Audio/BC_CrowdManagedAmbientSound`).
#[derive(Debug, Clone, PartialEq)]
pub struct CrowdAmbientSoundSpec {
    pub actor_name: String,
    /// OBB world center in UE5 cm `[x, y, z]`.
    pub center_cm: [f64; 3],
    /// OBB yaw in degrees.
    pub yaw_deg: f64,
    /// OBB half-extents in UE5 cm `[hx, hy, hz]`.
    pub half_extent_cm: [f64; 3],
    /// Spectator group size driving FMOD crowd roar intensity.
    pub group_size: i32,
}

/// ACR 0.7 Marshal Blueprint archetype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarshalKind {
    StartSequence,
    EndSequence,
    Roadside,
}

/// Specification for emitting an official ACR 0.7 Marshal actor (`BC_StopMarshalStartSequence_C`,
/// `BC_StopMarshalEndSequence_C`, or `BC_Marshal_C`).
#[derive(Debug, Clone, PartialEq)]
pub struct MarshalActorSpec {
    pub actor_name: String,
    pub kind: MarshalKind,
    /// World location in UE5 cm `[x, y, z]`.
    pub location_cm: [f64; 3],
    /// Facing yaw in degrees.
    pub yaw_deg: f64,
}

/// Specification for adding a native UE 5.6 / ACR 0.7 `DecalActor` + `NewDecalComponent`
/// (`DecalComponent`) pair to a `.umap`.
///
/// In UE5, `DecalComponent` projects along its local `-X` axis (for flat road decals, use
/// `rotation = [-90.0, yaw_deg, roll_deg]` so local `-X` points straight down `-Z`), and its
/// CDO `DecalSize` half-extents default to `[128.0, 256.0, 256.0]` cm (`X` = projection
/// half-depth, `Y`/`Z` = footprint half-extents).
#[derive(Debug, Clone, PartialEq)]
pub struct DecalActorSpec {
    pub actor_name: String,
    /// Decal `MaterialInstanceConstant` package path (e.g.
    /// `"/Game/Environments/MyStage/Materials/MI_Decal_001"`).
    pub material_package_path: String,
    /// Decal `MaterialInstanceConstant` object name (e.g. `"MI_Decal_001"`).
    pub material_asset_name: String,
    /// World location in UE cm `[x, y, z]`.
    pub location: [f64; 3],
    /// World rotation in degrees `[pitch, yaw, roll]` (for ground projection, `pitch ≈ -90.0`).
    pub rotation: [f64; 3],
    /// Component `RelativeScale3D` (`[1.0, 1.0, 1.0]` when sizing via `decal_size_cm`).
    pub scale: [f64; 3],
    /// Optional `DecalSize` half-extents in cm `[depth_x, half_y, half_z]`.
    /// When `None`, leaves UE5 CDO default `[128.0, 256.0, 256.0]` cm (scaled by `scale`).
    pub decal_size_cm: Option<[f64; 3]>,
    /// Decal draw sort order (`SortOrder`, emitted when non-zero; higher draws on top).
    pub sort_order: i32,
    /// Optional `FadeScreenSize` culling threshold (default `Some(0.0005)` in [`DecalActorSpec::new`]
    /// so road decals stay visible at rally camera distances; `None` leaves UE5 default).
    pub fade_screen_size: Option<f32>,
    /// Optional `DecalColor` (`FLinearColor` `[r, g, b, a]`).
    pub decal_color: Option<[f32; 4]>,
}

impl DecalActorSpec {
    pub fn new(
        actor_name: impl Into<String>,
        material_package_path: impl Into<String>,
        material_asset_name: impl Into<String>,
    ) -> Self {
        Self {
            actor_name: actor_name.into(),
            material_package_path: material_package_path.into(),
            material_asset_name: material_asset_name.into(),
            location: [0.0, 0.0, 0.0],
            rotation: [-90.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            decal_size_cm: None,
            sort_order: 0,
            fade_screen_size: Some(0.0005),
            decal_color: None,
        }
    }
}

/// UE5 `EComponentMobility` selection for cooked HISM components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HismMobility {
    #[default]
    Static,
    Movable,
}

/// UE5 `BodyInstance` collision mode for cooked HISM components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HismCollisionMode {
    /// Emits `NoCollision` (`CollisionEnabled=NoCollision`, `CollisionProfileName="NoCollision"`,
    /// `bGenerateOverlapEvents=false`, `bCanEverAffectNavigation=false`).
    #[default]
    NoCollision,
    /// Leaves component `BodyInstance` at engine CDO default.
    Default,
}

/// Render, lighting, mobility, and collision flags emitted onto cooked
/// `HierarchicalInstancedStaticMeshComponent` exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HismRenderFlags {
    pub cast_shadow: bool,
    pub affect_distance_field_lighting: bool,
    pub evaluate_world_position_offset: bool,
    pub collision: HismCollisionMode,
    pub mobility: HismMobility,
}

impl Default for HismRenderFlags {
    fn default() -> Self {
        Self::grass_or_shrub()
    }
}

impl HismRenderFlags {
    /// Default for grass & low shrubs: zero shadows, zero mesh distance-field lighting,
    /// `NoCollision`, and `Static` mobility.
    pub const fn grass_or_shrub() -> Self {
        Self {
            cast_shadow: false,
            affect_distance_field_lighting: false,
            evaluate_world_position_offset: true,
            collision: HismCollisionMode::NoCollision,
            mobility: HismMobility::Static,
        }
    }

    /// Default for tall trees: shadows enabled, no distance-field lighting, `NoCollision`,
    /// and `Static` mobility (trunk collision lives in `BakedSimpleCollisionData`).
    pub const fn tree() -> Self {
        Self {
            cast_shadow: true,
            affect_distance_field_lighting: false,
            evaluate_world_position_offset: true,
            collision: HismCollisionMode::NoCollision,
            mobility: HismMobility::Static,
        }
    }

    /// Disable World Position Offset evaluation (`bEvaluateWorldPositionOffset = false`) so
    /// custom 1-UV `.P3D` flora never receives wind/bend vertex displacement.
    #[must_use]
    pub const fn without_wpo(mut self) -> Self {
        self.evaluate_world_position_offset = false;
        self
    }
}

/// Specification for adding an `Actor` + `HierarchicalInstancedStaticMeshComponent` (HISM) pair
/// to a `.umap`, accepting raw binary HISM `Extras` bytes from `acr-builder::hism`.
#[derive(Debug, Clone)]
pub struct HismActorSpec {
    pub actor_name: String,
    pub component_name: String,
    pub mesh_package_path: String,
    pub mesh_asset_name: String,
    pub override_materials: Vec<(String, String)>,
    pub sorted_instances: Vec<i32>,
    pub instance_reorder_table: Vec<i32>,
    pub num_built_instances: i32,
    pub instance_count_to_render: i32,
    pub occlusion_layer_num_nodes: i32,
    pub built_instance_bounds_min: [f64; 3],
    pub built_instance_bounds_max: [f64; 3],
    pub mesh_bounds_origin: [f64; 3],
    pub mesh_bounds_extent: [f64; 3],
    pub mesh_bounds_radius: f64,
    pub start_cull_distance: i32,
    pub end_cull_distance: i32,
    /// Render, shadow, distance-field, collision, and mobility flags for the HISM component.
    pub render_flags: HismRenderFlags,
    /// Raw trailing binary HISM `Extras` payload (`PerInstanceSMData`, `PerInstanceSMCustomData`,
    /// `ClusterTree`) serialized by `acr_builder::hism::HismExtras::to_bytes()`.
    pub hism_extras: Vec<u8>,
}

/// Specification for adding a generic UE 5.6 `Actor` + root `SceneComponent` subclass pair
/// (e.g. `RuntimeVirtualTextureVolume`, `BoxReflectionCapture`, `WorldPartitionHLOD`,
/// `WeatherOcclusionVolume`, `BC_DMSky_*`, or gameplay sublevel actors) to a `.umap`.
#[derive(Debug, Clone)]
pub struct GenericActorSpec {
    pub actor_name: String,
    pub actor_class_package: String,
    pub actor_class_name: String,
    pub component_name: String,
    pub component_class_package: String,
    pub component_class_name: String,
    pub location: [f64; 3],
    pub rotation: [f64; 3],
    pub scale: [f64; 3],
    pub actor_properties: BTreeMap<String, PropertyValue>,
    pub component_properties: BTreeMap<String, PropertyValue>,
    pub extra_component_deps: Vec<i32>,
}

/// Additional mesh entry (body, accessory, or prop) inside
/// `CrowdSystemSpawnElementData.AdditionalMeshes` (`CrowdSystemMeshSpawnData`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrowdAdditionalMeshSpec {
    /// Mesh `RepresentationId` (e.g. `"CrowdSpringMale01"`, `"CrowdSpringFemale01"`,
    /// `"RainHat"`, `"CameraA1"`, `"Umbrella"`, `"Smoke"`).
    pub representation_id: String,
    /// Optional per-mesh customization slots (`CustomizationsIds`), e.g.
    /// `("Clothes", 3)`, `("HatColors", 1)`, `("Color", 2)`.
    pub customizations: Vec<(String, i32)>,
}

/// Verified ACR 0.7 crowd add-mesh prop kind (`AdditionalMeshes`).
///
/// The `FName` values match the keys of `DA_CrowdStandardAddMeshGroup.AdditionalMeshes`
/// (`CameraA1`, `Chair`, `Flag`, `FlagBigLongPole`, `FlagLongPole`, `Phone`, `Smoke`), with
/// `None` as the disabled default. Stock ACR 0.7 cells always emit `"None"` for
/// `AttributesMap["PropType"]` while props live exclusively in `AdditionalMeshes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CrowdPropType {
    #[default]
    None,
    Chair,
    Smoke,
    Phone,
    CameraA1,
    Flag,
    FlagLongPole,
    FlagBigLongPole,
}

impl CrowdPropType {
    /// Exact `PropType` `AttributesMap` value / `RepresentationId` `FName` for this kind.
    #[must_use]
    pub const fn attribute_value(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Chair => "Chair",
            Self::Smoke => "Smoke",
            Self::Phone => "Phone",
            Self::CameraA1 => "CameraA1",
            Self::Flag => "Flag",
            Self::FlagLongPole => "FlagLongPole",
            Self::FlagBigLongPole => "FlagBigLongPole",
        }
    }

    /// `AdditionalMeshes` `RepresentationId` for this prop kind, or `None` when disabled.
    #[must_use]
    pub const fn add_mesh_representation_id(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            _ => Some(self.attribute_value()),
        }
    }
}

/// Single spectator entry inside an official ACR 0.7 `BC_CrowdSystemSpawnerBakedActor_C`
/// (`CrowdSystemSpawnData.Elements`).
#[derive(Debug, Clone, PartialEq)]
pub struct CrowdElementSpec {
    /// LOCAL offset relative to the spawner's `Root` component in UE5 cm `[x, y, z]`.
    pub location_cm: [f64; 3],
    /// LOCAL facing yaw relative to the spawner's `Root` component in degrees.
    pub yaw_deg: f64,
    /// Uniform scale (typically `0.95..1.05`).
    pub scale: f64,
    /// Verified ACR 0.7 `RepresentationId` (e.g. `"CrowdSpringMale01"` /
    /// `"CrowdSpringFemale01"` for `CrowdSetup`, or `"Head004"`..`"Head014"` for
    /// `HighResCrowdSetup`).
    pub representation_id: String,
    /// Element-level `CustomizationsIds` map (e.g. `[("Skin", 0..3), ("Clothes", 0..10)]`
    /// for `CrowdSetup`).
    pub element_customizations: Vec<(String, i32)>,
    /// Verified ACR 0.7 body & optional accessory meshes (`CrowdSystemMeshSpawnData`), each
    /// with optional per-mesh `CustomizationsIds`. Always emitted as an array (even when empty).
    pub additional_meshes: Vec<CrowdAdditionalMeshSpec>,
    /// Animation bucket index (`0` in official ACR 0.7).
    pub animation_bucket_id: i32,
    /// Optional ground slope in degrees (`SlopeDegrees`). Omitted when `None` (matches
    /// `CrowdSetup`); emitted when `Some` (matches `HighResCrowdSetup`).
    pub slope_degrees: Option<f32>,
    /// Retained for upstream metadata; `AttributesMap` always emits `"None"` for `LookAtTrack`
    /// and `LookAtStage` to match stock ACR 0.7 cells and working legacy exports.
    pub look_at_track: bool,
    /// Retained for upstream metadata and prop classification; `AttributesMap` always emits
    /// `"None"` for `PropType` while props live exclusively in `AdditionalMeshes`.
    pub prop_type: CrowdPropType,
}

/// Specification for emitting an official ACR 0.7 `BC_CrowdSystemSpawnerBakedActor_C`
/// (`/Game/Data/Crowd/Blueprints/BC_CrowdSystemSpawnerBakedActor`).
#[derive(Debug, Clone, PartialEq)]
pub struct CrowdSpawnerSpec {
    pub actor_name: String,
    /// Spawner `Root` world location in UE5 cm `[x, y, z]`.
    pub location_cm: [f64; 3],
    /// Spawner `Root` world yaw in degrees.
    pub yaw_deg: f64,
    /// Crowd setup tag (`"CrowdSetup"` or `"HighResCrowdSetup"`). Empty defaults to
    /// `"CrowdSetup"`.
    pub setup_tag: String,
    /// Optional `MaxLookAtStageSplineTravelDistance` in cm. Defaults to `200.0` for
    /// `"CrowdSetup"` and `2000.0` for `"HighResCrowdSetup"`.
    pub max_look_at_travel_cm: Option<f32>,
    /// Individual baked crowd spectator entries (transforms are LOCAL to `Root`).
    pub elements: Vec<CrowdElementSpec>,
}

/// Night stage lighting archetype (`PointLight` or directional `SpotLight`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NightLightKind {
    Point,
    Spot {
        inner_cone_deg: f32,
        outer_cone_deg: f32,
    },
}

/// Specification for emitting an official UE 5.6 / ACR 0.7 stage night light (`PointLight` or
/// `SpotLight`, e.g. street lamps, start/finish gantry floodlights, service park floodlights).
#[derive(Debug, Clone, PartialEq)]
pub struct NightLightSpec {
    pub actor_name: String,
    pub kind: NightLightKind,
    /// World location in UE5 cm `[x, y, z]`.
    pub location_cm: [f64; 3],
    /// World rotation in degrees `[pitch, yaw, roll]` (for `SpotLight`, e.g. `[-75.0, yaw, 0.0]`).
    pub rotation_deg: [f64; 3],
    /// Light intensity (candelas/lumens).
    pub intensity: f32,
    /// Attenuation radius in cm (e.g. `1_800.0` = 18 m).
    pub attenuation_radius_cm: f32,
    /// `FColor` `[B, G, R, A]` (e.g. `[180, 220, 255, 255]` for warm streetlamp).
    pub color_bgra: [u8; 4],
    /// Optional color temperature in Kelvin (`Some(3200.0)` for warm sodium/halogen).
    pub temperature_k: Option<f32>,
    /// Max draw distance in cm (`0.0` = unbounded).
    pub max_draw_distance_cm: f32,
    pub cast_shadows: bool,
}

/// Stock ACR 0.7 limbo staging floor mesh (`30 m × 30 m` static collider paired with `AcrTargetPoint`).
pub const LIMBO_PLANE_MESH_PKG: &str = "/Game/Environments/Limbo/Meshes/SM_LimboPlane";
pub const LIMBO_PLANE_MESH_NAME: &str = "SM_LimboPlane";
/// Stock ACR 0.7 physical material override applied to `SM_LimboPlane`.
pub const LIMBO_PLANE_PHYSMAT_PKG: &str =
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceConcrete";
pub const LIMBO_PLANE_PHYSMAT_NAME: &str = "PM_SurfaceConcrete";
pub const LIMBO_PLANE_ACTOR_NAME: &str = "SM_LimboPlane";
pub const LIMBO_PLANE_BELOW_TARGET_CM: f64 = 300.0;
pub const DEFAULT_LIMBO_PLANE_Z_CM: f64 = -200_000.0;

/// Resolved world-space transforms (UE5 Z-up cm, yaw degrees) for official ACR 0.7 spine actors
/// (`PhysicsWorldBounds`, `BC_PlayerStartsManager_C`, `BC_CompleStartTargetPoint_C`,
/// `BC_QuickStartTargetPoint_C`, `ServiceParkTargetPoint`, `BC_RefuelZoneTargetPoint_C`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageSpineAnchors {
    pub start_location_cm: [f64; 3],
    pub start_yaw_deg: f64,
    pub service_park_location_cm: [f64; 3],
    pub service_park_yaw_deg: f64,
    pub refuel_zone_location_cm: [f64; 3],
    pub refuel_zone_yaw_deg: f64,
}

impl StageSpineAnchors {
    /// Legacy geometric fallback placing `ServiceParkTargetPoint` and `BC_RefuelZoneTargetPoint_C`
    /// `20 m` straight behind `start_location_cm`. Prefer [`Self`] resolved against actual
    /// `BakedData` collision geometry.
    #[must_use]
    pub fn fallback_behind_start(start_location_cm: [f64; 3], start_yaw_deg: f64) -> Self {
        let yaw_rad = start_yaw_deg.to_radians();
        let behind_start_cm = [
            start_location_cm[0] - yaw_rad.cos() * 2_000.0,
            start_location_cm[1] - yaw_rad.sin() * 2_000.0,
            start_location_cm[2],
        ];
        Self {
            start_location_cm,
            start_yaw_deg,
            service_park_location_cm: behind_start_cm,
            service_park_yaw_deg: start_yaw_deg,
            refuel_zone_location_cm: behind_start_cm,
            refuel_zone_yaw_deg: start_yaw_deg,
        }
    }
}

/// Canonical Kunos DM / ACR 0.7 singleton manager & spine actor class names preserved when
/// stripping an official ACR 0.7 `.umap` (e.g. `WalesS4HafrenSouth.umap`) into a clean stage spine.
const ACR07_SPINE_KEEP_CLASSES: &[&str] = &[
    "WorldSettings",
    "WorldDataLayers",
    "GameConfigurator",
    "Brush",
    "DefaultPhysicsVolume",
    "PhysicsWorldBounds",
    "AcrTargetPoint",
    "ServiceParkTargetPoint",
    "BC_RefuelZoneTargetPoint_C",
    "BC_TrackAvatar_C",
    "BC_PhysicsAvatar_C",
    "BC_PlayerStartsManager_C",
    "BC_PhysicsActorsManager_C",
    "BP_CollisionInspector_C",
    "BC_CarDestructionManager_C",
    "BC_DynamicSurfaceManager_C",
    "BC_InteractiveGrassManager_C",
    "BC_WeatherActor_C",
    "BC_EnvironmentLightsManager_C",
    "BC_CockpitLighting_C",
    "BC_DynamicReflection_C",
    "BC_CameraGraphicsSettings_C",
    "BC_PerTrackGraphicsSettings_C",
    "BC_ReplayController_C",
    "BC_ReplayManager_C",
    "BC_TapesManager_C",
    "BC_VehicleParticlesManager_C",
    "BC_SkidManager_C",
    "BC_EnvAudioManager_C",
    "BC_DMSky_Candidate_C",
    "BC_DMSky_CandidateGreece_C",
];

fn is_acr07_spine_keep_class(cls_name: &str) -> bool {
    ACR07_SPINE_KEEP_CLASSES.contains(&cls_name)
        || cls_name.starts_with("BC_CrowdSystemManager_")
        || cls_name.starts_with("BC_DMSky_")
}

/// Pure-Rust binary UE 5.6 `.umap`/`.uexp` level composer.
/// Loads a donor `.umap`/`.uexp`, preserves all untargeted exports byte-for-byte,
/// enforces the UE 5.6 `NameMap` prefix invariant (`NamesReferencedFromExportDataCount`),
/// and appends `StaticMeshActor` / `HISM` exports while updating `PersistentLevel::Actors`.
#[derive(Debug, Clone)]
pub struct UmapBuilder {
    pub header: UAssetHeader,
    /// Per-export raw binary payloads (1:1 with `header.exports`).
    /// Untargeted donor exports remain completely untouched and byte-identical.
    pub exports_data: Vec<Vec<u8>>,
    pub persistent_level_export_idx: usize,
    pub world_export_idx: Option<usize>,
    /// Newly added actor export refs that must be appended to `PersistentLevel`'s
    /// `CreateBeforeSerializationDependencies` in `header.preload_dependencies`.
    added_level_actors: Vec<i32>,
    /// Original donor `(package_path, world_name)` captured by `set_target_package` so
    /// `prepare_acr07_stage_spine` can retarget lingering donor `FSoftObjectPath`s and
    /// `WorldPartitionLevelStreamingPolicy.SourceWorldAssetPath`.
    donor_level_package: Option<(String, String)>,
}

impl UmapBuilder {
    /// Open a cooked UE 5.6 donor `.umap` + sibling `.uexp`.
    pub fn open_donor(umap_path: &Path) -> Result<Self> {
        let umap = fs::read(umap_path)
            .with_context(|| format!("Failed to read donor {}", umap_path.display()))?;
        let uexp_path = umap_path.with_extension("uexp");
        let uexp = fs::read(&uexp_path)
            .with_context(|| format!("Failed to read donor {}", uexp_path.display()))?;
        Self::from_donor_bytes(&umap, &uexp)
    }

    /// Parse a cooked UE 5.6 donor `.umap` + `.uexp` from memory.
    pub fn from_donor_bytes(umap: &[u8], uexp: &[u8]) -> Result<Self> {
        let header = UAssetHeader::parse(umap)?;
        if header.exports.is_empty() {
            bail!("Donor .umap has no exports");
        }

        let total_hdr = umap.len() as i64;
        let mut exports_data = Vec::with_capacity(header.exports.len());
        let mut persistent_level_export_idx = None;
        let mut world_export_idx = None;

        for (i, exp) in header.exports.iter().enumerate() {
            let start = (exp.serial_offset - total_hdr).max(0) as usize;
            let len = exp.serial_size.max(0) as usize;
            if start + len > uexp.len() {
                bail!(
                    "Export[{i}] range {start}..{} exceeds .uexp len {}",
                    start + len,
                    uexp.len()
                );
            }
            exports_data.push(uexp[start..start + len].to_vec());

            let cls_name = resolve_import_name(&header, exp.class_index);
            let obj_name = header.name_at(exp.object_name.0);
            if cls_name == Some("Level") || obj_name == Some("PersistentLevel") {
                persistent_level_export_idx = Some(i);
            } else if cls_name == Some("World") {
                world_export_idx = Some(i);
            }
        }

        let persistent_level_export_idx =
            persistent_level_export_idx.context("Donor .umap missing PersistentLevel export")?;

        Ok(Self {
            header,
            exports_data,
            persistent_level_export_idx,
            world_export_idx,
            added_level_actors: Vec::new(),
            donor_level_package: None,
        })
    }

    /// Retarget the cloned `.umap` to a new UE package path (e.g. `"/Game/Levels/WrcgMyStage"`)
    /// and world object name (e.g. `"WrcgMyStage"`).
    pub fn set_target_package(&mut self, target_package_path: &str, target_world_name: &str) {
        let old_pkg = self.header.folder_name.clone();
        let old_world = self.current_world_name();
        if old_pkg != target_package_path || old_world != target_world_name {
            self.donor_level_package
                .get_or_insert_with(|| (old_pkg.clone(), old_world.clone()));
        }
        self.header.folder_name = target_package_path.to_string();
        let target_pkg_idx = self.ensure_name(target_package_path);
        let target_world_idx = self.ensure_name(target_world_name);
        if let Some(wi) = self.world_export_idx {
            self.header.exports[wi].object_name = (target_world_idx, 0);
        }
        self.retarget_donor_level_refs(&old_pkg, &old_world, target_pkg_idx, target_world_idx);
        self.reset_wp_streaming_policies_to_empty(target_pkg_idx, target_world_idx);
    }

    fn current_world_name(&self) -> String {
        self.world_export_idx
            .and_then(|wi| {
                self.header
                    .name_at(self.header.exports[wi].object_name.0)
                    .map(str::to_string)
            })
            .unwrap_or_else(|| {
                self.header
                    .folder_name
                    .rsplit('/')
                    .next()
                    .unwrap_or(&self.header.folder_name)
                    .to_string()
            })
    }

    fn reset_wp_streaming_policies_to_empty(&mut self, target_pkg_idx: i32, target_world_idx: i32) {
        let empty = build_empty_streaming_policy_payload(target_pkg_idx, target_world_idx);
        for (idx, exp) in self.header.exports.iter().enumerate() {
            if resolve_import_name(&self.header, exp.class_index)
                == Some("WorldPartitionLevelStreamingPolicy")
            {
                self.exports_data[idx].clone_from(&empty);
            }
        }
    }

    fn retarget_donor_level_refs(
        &mut self,
        old_pkg: &str,
        old_world: &str,
        target_pkg_idx: i32,
        target_world_idx: i32,
    ) {
        if old_pkg == self.header.folder_name && old_world == self.current_world_name() {
            return;
        }
        let (Some(old_pkg_idx), Some(old_world_idx)) = (
            self.header.find_name(old_pkg),
            self.header.find_name(old_world),
        ) else {
            return;
        };
        if old_pkg_idx == target_pkg_idx && old_world_idx == target_world_idx {
            return;
        }
        let mut needle = [0u8; 16];
        needle[0..4].copy_from_slice(&old_pkg_idx.to_le_bytes());
        needle[8..12].copy_from_slice(&old_world_idx.to_le_bytes());
        let mut replacement = [0u8; 16];
        replacement[0..4].copy_from_slice(&target_pkg_idx.to_le_bytes());
        replacement[8..12].copy_from_slice(&target_world_idx.to_le_bytes());

        for (idx, exp) in self.header.exports.iter().enumerate() {
            if matches!(
                resolve_import_name(&self.header, exp.class_index),
                Some(
                    "WorldPartitionLevelStreamingDynamic"
                        | "WorldPartitionRuntimeLevelStreamingCell"
                        | "WorldPartitionRuntimeCellDataSpatialHash"
                        | "WorldPartitionLevelStreamingPolicy"
                )
            ) {
                continue;
            }
            let payload = &mut self.exports_data[idx];
            replace_bytes_exact_16(payload, needle, replacement);
        }
    }

    /// Ensure `name` exists in `NameMap` and satisfies the UE 5.6 prefix invariant
    /// (`index < NamesReferencedFromExportDataCount`). Appends without shifting any existing indices!
    pub fn ensure_name(&mut self, name: &str) -> i32 {
        let idx = self.header.add_header_name(name);
        if self.header.names_referenced_from_export_data_count <= idx {
            self.header.names_referenced_from_export_data_count = self.header.names.len() as i32;
        }
        idx
    }

    /// Find or append an import in `ImportMap`, returning its negative `FPackageIndex`.
    pub fn ensure_import(
        &mut self,
        class_package: &str,
        class_name: &str,
        outer_index: i32,
        object_name: &str,
    ) -> i32 {
        for (i, imp) in self.header.imports.iter().enumerate() {
            if imp.outer_index == outer_index
                && self.header.name_at(imp.class_package.0) == Some(class_package)
                && self.header.name_at(imp.class_name.0) == Some(class_name)
                && self.header.name_at(imp.object_name.0) == Some(object_name)
            {
                return -(i as i32 + 1);
            }
        }
        let cp = self.ensure_name(class_package);
        let cn = self.ensure_name(class_name);
        let on = self.ensure_name(object_name);
        self.header
            .imports
            .push(FullImportEntry::new(cp, cn, outer_index, on));
        -(self.header.imports.len() as i32)
    }

    /// Find or append an import in `ImportMap` with an explicit UE5 `FName` number
    /// (e.g. `("T_BakedShadow", 1)` for `T_BakedShadow_0`), returning its negative `FPackageIndex`.
    fn ensure_import_with_number(
        &mut self,
        class_package: &str,
        class_name: &str,
        outer_index: i32,
        object_name_base: &str,
        object_name_number: i32,
    ) -> i32 {
        for (i, imp) in self.header.imports.iter().enumerate() {
            if imp.outer_index == outer_index
                && imp.object_name.1 == object_name_number
                && self.header.name_at(imp.class_package.0) == Some(class_package)
                && self.header.name_at(imp.class_name.0) == Some(class_name)
                && self.header.name_at(imp.object_name.0) == Some(object_name_base)
            {
                return -(i as i32 + 1);
            }
        }
        let cp = self.ensure_name(class_package);
        let cn = self.ensure_name(class_name);
        let on = self.ensure_name(object_name_base);
        self.header.imports.push(FullImportEntry {
            class_package: (cp, 0),
            class_name: (cn, 0),
            outer_index,
            object_name: (on, object_name_number),
            b_import_optional: 0,
        });
        -(self.header.imports.len() as i32)
    }

    /// Find or append a `(Package, Asset)` import pair splitting UE5 trailing numeric suffixes
    /// (`T_ProbesSHCoeff_0` -> `("T_ProbesSHCoeff", 1)`), matching stock ACR 0.7 imports.
    fn ensure_numbered_asset_import(
        &mut self,
        class_package: &str,
        class_name: &str,
        asset_package_path: &str,
    ) -> Result<i32> {
        let Some(asset_name) = asset_package_path.rsplit('/').next() else {
            bail!("Invalid asset package path '{asset_package_path}'");
        };
        if !asset_package_path.starts_with('/') || asset_name.is_empty() {
            bail!("Invalid asset package path '{asset_package_path}'");
        }
        let (pkg_base, pkg_num) = crate::volume_texture::split_ue_fname(asset_package_path);
        let (obj_base, obj_num) = crate::volume_texture::split_ue_fname(asset_name);
        let pkg_imp =
            self.ensure_import_with_number("/Script/CoreUObject", "Package", 0, pkg_base, pkg_num);
        Ok(self.ensure_import_with_number(class_package, class_name, pkg_imp, obj_base, obj_num))
    }

    /// Find or append a `(Package, Asset)` import pair and return the asset's negative `FPackageIndex`.
    pub fn ensure_asset_import(
        &mut self,
        class_package: &str,
        class_name: &str,
        asset_package_path: &str,
        asset_object_name: &str,
    ) -> i32 {
        let pkg_imp = self.ensure_import("/Script/CoreUObject", "Package", 0, asset_package_path);
        self.ensure_import(class_package, class_name, pkg_imp, asset_object_name)
    }

    /// Strip an official ACR 0.7 stage `.umap` (e.g. `WalesS4HafrenSouth.umap`) down to a clean
    /// Kunos DM stage spine:
    /// - Preserves `WorldSettings` (with `DefaultGameMode = BC_GameMode_C`), the 23 required Kunos DM
    ///   singleton scene managers, `PhysicsWorldBounds`, and service/start target points verbatim.
    /// - Removes all donor visual/prop/HLOD/foliage/WP actors from `PersistentLevel::Actors`.
    /// - Preserves `WorldSettings.WorldPartition` with an emptied `WorldPartitionRuntimeSpatialHash`
    ///   (all donor streaming cells stripped) so `UWorld::GetDataLayerManager()` stays non-null for
    ///   `FsmActionLoadRaceDataLayers` while zero donor `_Generated_` cells ever stream.
    /// - Retargets `BC_TrackAvatar_C.BakedData` to `baked_data_pkg` / `baked_data_obj`.
    ///
    /// Returns the number of spine actors kept in `PersistentLevel::Actors`.
    pub fn prepare_acr07_stage_spine(
        &mut self,
        baked_data_pkg: &str,
        baked_data_obj: &str,
    ) -> Result<usize> {
        // 1. Retarget BC_TrackAvatar_C.BakedData FSoftObjectPath (PackageName + AssetName FNames)
        let new_pkg_idx = self.ensure_name(baked_data_pkg);
        let new_obj_idx = self.ensure_name(baked_data_obj);
        if let Some((avatar_idx, old_pkg_idx, old_obj_idx)) = self.find_track_avatar_baked_names() {
            let mut needle = [0u8; 16];
            needle[0..4].copy_from_slice(&old_pkg_idx.to_le_bytes());
            needle[8..12].copy_from_slice(&old_obj_idx.to_le_bytes());
            let mut replacement = [0u8; 16];
            replacement[0..4].copy_from_slice(&new_pkg_idx.to_le_bytes());
            replacement[8..12].copy_from_slice(&new_obj_idx.to_le_bytes());
            let payload = &mut self.exports_data[avatar_idx];
            if let Some(pos) = payload.windows(16).position(|w| w == needle) {
                payload[pos..pos + 16].copy_from_slice(&replacement);
            }
        }

        // 2. Preserve WorldSettings.WorldPartition & WorldDataLayers (required for
        //    UWorld::GetDataLayerManager() in FsmActionLoadRaceDataLayers), but clear
        //    WorldPartitionRuntimeSpatialHash, reset WorldPartitionLevelStreamingPolicy to the
        //    empty LimboLevel layout (zero SubObjectsToCellRemapping), and strip all donor
        //    streaming cell / cell-data / dynamic-streaming exports so zero donor
        //    /Game/Levels/<Donor> actors or _Generated_ cells ever load at (0, 0, 0).
        let target_pkg = self.header.folder_name.clone();
        let target_world = self.current_world_name();
        let target_pkg_idx = self.ensure_name(&target_pkg);
        let target_world_idx = self.ensure_name(&target_world);
        let mut removed_roots = Vec::new();
        let empty_policy = build_empty_streaming_policy_payload(target_pkg_idx, target_world_idx);
        for (idx, exp) in self.header.exports.iter().enumerate() {
            match resolve_import_name(&self.header, exp.class_index) {
                Some("WorldPartitionRuntimeSpatialHash") => {
                    // Empty UE 5.6 unversioned header (is_last=true, 0 slots) + bHasGuid=0i32.
                    self.exports_data[idx] = vec![0x00, 0x01, 0x00, 0x00, 0x00, 0x00];
                }
                Some("WorldPartitionLevelStreamingPolicy") => {
                    self.exports_data[idx].clone_from(&empty_policy);
                }
                Some("WorldPartitionLevelStreamingDynamic") => {
                    // Empty UE 5.6 unversioned header (0 slots) + bHasGuid=0i32 so even a
                    // World-outered export can never reference donor `/Game/Levels/<Donor>`.
                    self.exports_data[idx] = vec![0x00, 0x01, 0x00, 0x00, 0x00, 0x00];
                    removed_roots.push((idx + 1) as i32);
                }
                Some(
                    "WorldPartitionRuntimeLevelStreamingCell"
                    | "WorldPartitionRuntimeCellDataSpatialHash",
                ) => {
                    removed_roots.push((idx + 1) as i32);
                }
                _ => {}
            }
        }
        if let Some((old_pkg, old_world)) = self.donor_level_package.clone() {
            self.retarget_donor_level_refs(&old_pkg, &old_world, target_pkg_idx, target_world_idx);
        }

        // 3. Filter PersistentLevel::Actors to keep only the canonical ACR 0.7 Kunos DM spine
        let current_actors = self.level_actors()?;
        let mut kept = Vec::new();
        for actor_ref in current_actors {
            if actor_ref <= 0 {
                continue;
            }
            let Some(exp) = self.header.exports.get((actor_ref - 1) as usize) else {
                continue;
            };
            let cls_name = resolve_import_name(&self.header, exp.class_index).unwrap_or("");
            if is_acr07_spine_keep_class(cls_name) {
                kept.push(actor_ref);
            } else {
                removed_roots.push(actor_ref);
            }
        }
        if kept.is_empty() {
            bail!("Donor .umap has no ACR 0.7 spine actors");
        }
        let level_bytes = &mut self.exports_data[self.persistent_level_export_idx];
        let (arr_off, old_count) = locate_level_actors_array(level_bytes)?;
        let mut replacement = Vec::with_capacity(4 + kept.len() * 4);
        replacement.extend_from_slice(&(kept.len() as i32).to_le_bytes());
        for &a in &kept {
            replacement.extend_from_slice(&a.to_le_bytes());
        }
        level_bytes.splice(arr_off..arr_off + 4 + old_count * 4, replacement);

        // 4. Strip all removed donor actors (and orphaned subobjects / WorldPartition) from
        //    PersistentLevel::create_before_ser_deps and all surviving exports' preload deps so
        //    UE 5.6 EDL never instantiates orphaned Wales donor actors or missing stock textures,
        //    then empty the dead foliage HISM/ReplaceableFoliageISMC bulk instance tails in-place
        //    without shifting any export index.
        let removed = strip_removed_exports_from_preload_deps(&mut self.header, &removed_roots);
        strip_dead_hism_bulk_tails(&self.header, &mut self.exports_data, &removed);
        Ok(kept.len())
    }

    /// Reposition official ACR 0.7 spine actors (e.g. from `WalesS4HafrenSouth.umap`) from their
    /// donor world coordinates onto the target stage:
    /// - `PhysicsWorldBounds` -> `[0.0, 0.0, 0.0]`
    /// - `BC_PlayerStartsManager_C` -> `start_location_cm` with `[0.0, start_yaw_deg, 0.0]`
    /// - `ServiceParkTargetPoint` & `BC_RefuelZoneTargetPoint_C` -> offset `-2000 cm` behind start
    ///   along `-start_yaw_deg` with `[0.0, start_yaw_deg, 0.0]`
    ///
    /// Patches `RelativeLocation` (and `RelativeRotation` where applicable) on each actor's root
    /// component export while preserving trailing binary bytes verbatim; safely skips any component
    /// whose schema or trailer cannot be parsed losslessly. Returns the number of repositioned actors.
    pub fn reposition_spine_actors(
        &mut self,
        start_location_cm: [f64; 3],
        start_yaw_deg: f64,
        usmap: &Usmap,
    ) -> Result<usize> {
        let anchors = StageSpineAnchors::fallback_behind_start(start_location_cm, start_yaw_deg);
        self.reposition_spine_actors_with_anchors(&anchors, usmap)
    }

    /// Reposition official ACR 0.7 spine actors onto resolved, `BakedData`-verified stage anchors:
    /// - `PhysicsWorldBounds` -> `[0.0, 0.0, 0.0]`
    /// - `BC_PlayerStartsManager_C` / `BC_CompleStartTargetPoint_C` / `BC_QuickStartTargetPoint_C`
    ///   -> `anchors.start_location_cm` with `[0.0, anchors.start_yaw_deg, 0.0]`
    /// - `ServiceParkTargetPoint` -> `anchors.service_park_location_cm` with `service_park_yaw_deg`
    /// - `BC_RefuelZoneTargetPoint_C` -> `anchors.refuel_zone_location_cm` with `refuel_zone_yaw_deg`
    ///
    /// Patches `RelativeLocation` (and `RelativeRotation` where applicable) on each actor's root
    /// component export while preserving trailing binary bytes verbatim; safely skips any component
    /// whose schema or trailer cannot be parsed losslessly. Returns the number of repositioned actors.
    pub fn reposition_spine_actors_with_anchors(
        &mut self,
        anchors: &StageSpineAnchors,
        usmap: &Usmap,
    ) -> Result<usize> {
        let start_rot = [0.0, anchors.start_yaw_deg, 0.0];
        let sp_rot = [0.0, anchors.service_park_yaw_deg, 0.0];
        let refuel_rot = [0.0, anchors.refuel_zone_yaw_deg, 0.0];

        let actors = self.level_actors()?;
        let mut repositioned = 0usize;

        for actor_ref in actors {
            if actor_ref <= 0 {
                continue;
            }
            let actor_idx = (actor_ref - 1) as usize;
            let Some(exp) = self.header.exports.get(actor_idx) else {
                continue;
            };
            let cls_name = resolve_import_name(&self.header, exp.class_index)
                .unwrap_or("")
                .to_string();

            let (target_loc, target_rot) = match cls_name.as_str() {
                "PhysicsWorldBounds" => ([0.0, 0.0, 0.0], None),
                "BC_PlayerStartsManager_C"
                | "BC_CompleStartTargetPoint_C"
                | "BC_QuickStartTargetPoint_C" => (anchors.start_location_cm, Some(start_rot)),
                "ServiceParkTargetPoint" => (anchors.service_park_location_cm, Some(sp_rot)),
                "BC_RefuelZoneTargetPoint_C" => (anchors.refuel_zone_location_cm, Some(refuel_rot)),
                _ => continue,
            };

            let Some(comp_idx) = self.find_actor_root_component_idx(actor_ref, &cls_name, usmap)
            else {
                continue;
            };

            if self.patch_component_transform(comp_idx, target_loc, target_rot, usmap) {
                repositioned += 1;
            }
        }

        Ok(repositioned)
    }

    fn find_actor_root_component_idx(
        &self,
        actor_ref: i32,
        actor_cls: &str,
        usmap: &Usmap,
    ) -> Option<usize> {
        let actor_idx = (actor_ref - 1) as usize;
        let payload = self.exports_data.get(actor_idx)?;
        if usmap.get_schema(actor_cls).is_some() {
            let mut pos = 0usize;
            if let Ok(props) = read_unversioned_properties(payload, &mut pos, usmap, actor_cls)
                && let Some(PropertyValue::Object(root_ref)) = props.get("RootComponent")
                && *root_ref > 0
            {
                let idx = (*root_ref - 1) as usize;
                if idx < self.exports_data.len() {
                    return Some(idx);
                }
            }
        }

        // Fallback: first child export owned by `actor_ref` whose exact schema carries `RelativeLocation`.
        for (idx, exp) in self.header.exports.iter().enumerate() {
            if exp.outer_index != actor_ref {
                continue;
            }
            let comp_cls = resolve_import_name(&self.header, exp.class_index).unwrap_or("");
            if usmap.get_schema(comp_cls).is_none() {
                continue;
            }
            if usmap
                .flattened_properties(comp_cls)
                .iter()
                .any(|(name, _, _)| name == "RelativeLocation")
            {
                return Some(idx);
            }
        }
        None
    }

    fn patch_component_transform(
        &mut self,
        comp_idx: usize,
        location_cm: [f64; 3],
        rotation_deg: Option<[f64; 3]>,
        usmap: &Usmap,
    ) -> bool {
        let Some(comp_exp) = self.header.exports.get(comp_idx) else {
            return false;
        };
        let Some(comp_cls) =
            resolve_import_name(&self.header, comp_exp.class_index).map(str::to_string)
        else {
            return false;
        };
        if usmap.get_schema(&comp_cls).is_none() {
            return false;
        }
        let schema = comp_cls.as_str();
        let Some(payload) = self.exports_data.get(comp_idx) else {
            return false;
        };

        let mut pos = 0usize;
        let Ok(mut props) = read_unversioned_properties(payload, &mut pos, usmap, schema) else {
            return false;
        };
        if pos > payload.len() {
            return false;
        }
        let tail = &payload[pos..];
        // Confirm `pos` landed cleanly on `UObject::Serialize`'s `bHasGuid == 0` word.
        if tail.len() < 4 || tail[0..4] != [0, 0, 0, 0] {
            return false;
        }

        props.insert(
            "RelativeLocation".to_string(),
            PropertyValue::Vector3(location_cm),
        );
        if let Some(rot) = rotation_deg {
            props.insert("RelativeRotation".to_string(), PropertyValue::Rotator(rot));
        }

        let mut new_payload = Vec::with_capacity(payload.len() + 64);
        if write_unversioned_properties(&mut new_payload, usmap, schema, &props).is_err() {
            return false;
        }
        let new_prop_end = new_payload.len();
        new_payload.extend_from_slice(tail);

        // Verify the rewritten property block round-trips cleanly back to the exact tail offset.
        let mut check_pos = 0usize;
        let Ok(check_props) =
            read_unversioned_properties(&new_payload, &mut check_pos, usmap, schema)
        else {
            return false;
        };
        if check_pos != new_prop_end
            || check_props.get("RelativeLocation") != Some(&PropertyValue::Vector3(location_cm))
        {
            return false;
        }

        self.exports_data[comp_idx] = new_payload;
        true
    }

    /// Patch the existing spine `BC_DMSky_*` actor (e.g. `BC_DMSky_Candidate_C` in
    /// `WalesS4HafrenSouth.umap`) with true stage GPS latitude/longitude and calendar date so sun
    /// angle and twilight match the real rally location.
    ///
    /// Preserves the cooked `AActor` tail verbatim and verifies round-trip parsing before committing.
    /// Returns `Ok(true)` if a `BC_DMSky_*` export was found and patched, `Ok(false)` otherwise.
    pub fn patch_dm_sky_location(
        &mut self,
        latitude: f64,
        longitude: f64,
        month: i32,
        day: i32,
        usmap: &Usmap,
    ) -> Result<bool> {
        let Some((sky_idx, sky_cls)) = self.header.exports.iter().enumerate().find_map(|(i, e)| {
            let cls = resolve_import_name(&self.header, e.class_index)?;
            cls.starts_with("BC_DMSky_").then(|| (i, cls.to_string()))
        }) else {
            return Ok(false);
        };

        let schema = require_usmap_schema(usmap, &sky_cls)?;
        let payload = &self.exports_data[sky_idx];
        let mut pos = 0usize;
        let mut props = read_unversioned_properties(payload, &mut pos, usmap, schema)
            .with_context(|| format!("Failed to parse {sky_cls} properties"))?;
        if pos > payload.len() {
            bail!("{sky_cls} parsed past payload end");
        }
        let tail = &payload[pos..];
        if tail.len() < 4 || tail[0..4] != [0, 0, 0, 0] {
            bail!("{sky_cls} did not terminate on bHasGuid == 0 boundary");
        }

        props.insert("Latitude".to_string(), PropertyValue::Double(latitude));
        props.insert("Longitude".to_string(), PropertyValue::Double(longitude));
        props.insert("Month".to_string(), PropertyValue::Int32(month));
        props.insert("Day".to_string(), PropertyValue::Int32(day));

        let mut new_payload = Vec::with_capacity(payload.len() + 32);
        write_unversioned_properties(&mut new_payload, usmap, schema, &props)?;
        let prop_end = new_payload.len();
        new_payload.extend_from_slice(tail);

        let mut check_pos = 0usize;
        let check = read_unversioned_properties(&new_payload, &mut check_pos, usmap, schema)?;
        if check_pos != prop_end
            || check.get("Latitude") != Some(&PropertyValue::Double(latitude))
            || check.get("Longitude") != Some(&PropertyValue::Double(longitude))
        {
            bail!("{sky_cls} round-trip verification failed after GPS patch");
        }

        self.exports_data[sky_idx] = new_payload;
        Ok(true)
    }

    /// Patch the official ACR 0.7 Wales donor spine atmosphere, `ExponentialHeightFog` altitude,
    /// `BC_PerTrackGraphicsSettings_C` `TrackDustType` MPC, and `BC_CrowdSystemManager_<Region>_C`
    /// for a shifted custom WRCG stage. Returns the number of spine objects patched.
    pub fn patch_stage_atmosphere(
        &mut self,
        spec: &StageAtmospherePatchSpec,
        usmap: &Usmap,
    ) -> Result<usize> {
        let mut patched = 0usize;
        if self.patch_dm_sky_atmosphere(spec, usmap)? {
            patched += 1;
        }
        if self.patch_height_fog_altitude(spec.stage_min_z_cm - 6_800.0, usmap)? {
            patched += 1;
        }
        if self.patch_per_track_mpc_dust(spec.track_dust_type, usmap)? {
            patched += 1;
        }
        if let Some(ref region) = spec.crowd_manager_region
            && self.retarget_crowd_system_manager_region(region)
        {
            patched += 1;
        }
        if self.patch_weather_data(spec, usmap)? {
            patched += 1;
        }
        if self.patch_dm_sky_post_process(spec.auto_exposure_bias, usmap)? {
            patched += 1;
        }
        Ok(patched)
    }

    /// Calibrate `BC_DMSky_*::PostProcess` (`PostProcessComponent::Settings.AutoExposureBias`)
    /// so unoccluded scenes do not blow out sunlit gravel, asphalt, and snow highlights.
    fn patch_dm_sky_post_process(
        &mut self,
        auto_exposure_bias: f32,
        usmap: &Usmap,
    ) -> Result<bool> {
        let Some(sky_actor_ref) = self.header.exports.iter().enumerate().find_map(|(i, e)| {
            let cls = resolve_import_name(&self.header, e.class_index)?;
            cls.starts_with("BC_DMSky_").then_some((i + 1) as i32)
        }) else {
            return Ok(false);
        };
        let Some(pp_idx) = self.header.exports.iter().enumerate().find_map(|(i, e)| {
            (e.outer_index == sky_actor_ref
                && resolve_import_name(&self.header, e.class_index) == Some("PostProcessComponent"))
            .then_some(i)
        }) else {
            return Ok(false);
        };
        let payload = &self.exports_data[pp_idx];
        let mut pos = 0usize;
        let mut props =
            read_unversioned_properties(payload, &mut pos, usmap, "PostProcessComponent")
                .context("Failed to parse PostProcessComponent")?;
        let tail = &payload[pos..];
        if tail.len() < 4 || tail[0..4] != [0, 0, 0, 0] {
            bail!("PostProcessComponent did not terminate on bHasGuid == 0");
        }
        let pp_schema = usmap.flattened_properties("PostProcessSettings");
        let has_override_flag = pp_schema
            .iter()
            .any(|(name, _, _)| name == "bOverride_AutoExposureBias");
        let has_override_curve_flag = pp_schema
            .iter()
            .any(|(name, _, _)| name == "bOverride_AutoExposureBiasCurve");
        let Some(PropertyValue::Struct {
            struct_type,
            fields,
        }) = props.get_mut("Settings")
        else {
            return Ok(false);
        };
        if struct_type != "PostProcessSettings" {
            return Ok(false);
        }
        fields.insert(
            "AutoExposureBias".to_string(),
            PropertyValue::Float(auto_exposure_bias),
        );
        if has_override_flag {
            fields.insert(
                "bOverride_AutoExposureBias".to_string(),
                PropertyValue::Bool(true),
            );
        }
        if has_override_curve_flag {
            fields.insert(
                "bOverride_AutoExposureBiasCurve".to_string(),
                PropertyValue::Bool(false),
            );
        }

        let mut new_payload = Vec::with_capacity(payload.len() + 32);
        write_unversioned_properties(&mut new_payload, usmap, "PostProcessComponent", &props)?;
        let prop_end = new_payload.len();
        new_payload.extend_from_slice(tail);

        let mut check_pos = 0usize;
        let check = read_unversioned_properties(
            &new_payload,
            &mut check_pos,
            usmap,
            "PostProcessComponent",
        )?;
        let (check_bias, check_override, check_curve_override) = match check.get("Settings") {
            Some(PropertyValue::Struct { fields, .. }) => (
                fields.get("AutoExposureBias"),
                fields.get("bOverride_AutoExposureBias"),
                fields.get("bOverride_AutoExposureBiasCurve"),
            ),
            _ => (None, None, None),
        };
        if check_pos != prop_end
            || !matches!(
                check_bias,
                Some(PropertyValue::Float(v)) if (*v - auto_exposure_bias).abs() < 1e-5
            )
            || (has_override_flag && check_override != Some(&PropertyValue::Bool(true)))
            || (has_override_curve_flag
                && check_curve_override != Some(&PropertyValue::Bool(false)))
        {
            bail!(
                "PostProcessComponent round-trip verification failed after AutoExposureBias patch"
            );
        }
        self.exports_data[pp_idx] = new_payload;
        Ok(true)
    }

    /// Patch `BC_WeatherActor_C.weather_data.global_wetness` (and optionally `global_gloominess`,
    /// `global_fogginess`, and `global_day_time`) while preserving every other `WeatherData` field
    /// and the export tail byte-for-byte. Returns `true` if patched.
    fn patch_weather_data(
        &mut self,
        spec: &StageAtmospherePatchSpec,
        usmap: &Usmap,
    ) -> Result<bool> {
        let wetness = spec.global_wetness;
        let gloominess = spec.global_gloominess;
        let fogginess = spec.global_fogginess;
        let day_time = spec.time_of_day;
        for (label, opt) in [
            ("global_gloominess", gloominess),
            ("global_fogginess", fogginess),
        ] {
            if let Some(v) = opt
                && (!v.is_finite() || !(0.0..=1.0).contains(&v))
            {
                bail!("WeatherData.{label} must be finite within 0.0..=1.0, got {v}");
            }
        }
        if let Some(t) = day_time
            && (!t.is_finite() || !(0.0..=2400.0).contains(&t))
        {
            bail!("WeatherData.global_day_time must be finite within 0.0..=2400.0, got {t}");
        }
        let Some((idx, weather_cls)) = self.header.exports.iter().enumerate().find_map(|(i, e)| {
            let cls = resolve_import_name(&self.header, e.class_index)?;
            (cls == "BC_WeatherActor_C").then(|| (i, cls.to_string()))
        }) else {
            return Ok(false);
        };
        if usmap.get_schema(&weather_cls).is_none() {
            return Ok(false);
        }
        let payload = &self.exports_data[idx];
        let mut pos = 0usize;
        let mut props = read_unversioned_properties(payload, &mut pos, usmap, &weather_cls)
            .with_context(|| format!("Failed to parse {weather_cls} properties"))?;
        let tail = &payload[pos..];
        if tail.len() < 4 || tail[0..4] != [0, 0, 0, 0] {
            bail!("{weather_cls} did not terminate on bHasGuid == 0 boundary");
        }
        let Some(PropertyValue::Struct {
            struct_type,
            fields,
        }) = props.get_mut("weather_data")
        else {
            return Ok(false);
        };
        if struct_type != "WeatherData" || !fields.contains_key("global_wetness") {
            return Ok(false);
        }
        fields.insert("global_wetness".to_string(), PropertyValue::Float(wetness));
        if let Some(g) = gloominess {
            fields.insert("global_gloominess".to_string(), PropertyValue::Float(g));
        }
        if let Some(f) = fogginess {
            fields.insert("global_fogginess".to_string(), PropertyValue::Float(f));
        }
        if let Some(t) = day_time {
            fields.insert("global_day_time".to_string(), PropertyValue::Float(t));
        }

        let mut new_payload = Vec::with_capacity(payload.len() + 32);
        write_unversioned_properties(&mut new_payload, usmap, &weather_cls, &props)?;
        let prop_end = new_payload.len();
        new_payload.extend_from_slice(tail);

        let mut check_pos = 0usize;
        let check = read_unversioned_properties(&new_payload, &mut check_pos, usmap, &weather_cls)?;
        let Some(PropertyValue::Struct {
            fields: check_fields,
            ..
        }) = check.get("weather_data")
        else {
            bail!("{weather_cls} round-trip missing weather_data struct");
        };
        let wetness_ok = matches!(
            check_fields.get("global_wetness"),
            Some(PropertyValue::Float(v)) if (*v - wetness).abs() < 1e-6
        );
        let gloom_ok = gloominess.is_none_or(|g| {
            matches!(
                check_fields.get("global_gloominess"),
                Some(PropertyValue::Float(v)) if (*v - g).abs() < 1e-6
            )
        });
        let fog_ok = fogginess.is_none_or(|f| {
            matches!(
                check_fields.get("global_fogginess"),
                Some(PropertyValue::Float(v)) if (*v - f).abs() < 1e-6
            )
        });
        let day_time_ok = day_time.is_none_or(|t| {
            matches!(
                check_fields.get("global_day_time"),
                Some(PropertyValue::Float(v)) if (*v - t).abs() < 1e-4
            )
        });
        if check_pos != prop_end || !wetness_ok || !gloom_ok || !fog_ok || !day_time_ok {
            bail!("{weather_cls} round-trip verification failed after weather_data patch");
        }
        self.exports_data[idx] = new_payload;
        Ok(true)
    }

    fn patch_dm_sky_atmosphere(
        &mut self,
        spec: &StageAtmospherePatchSpec,
        usmap: &Usmap,
    ) -> Result<bool> {
        let Some((sky_idx, sky_cls)) = self.header.exports.iter().enumerate().find_map(|(i, e)| {
            let cls = resolve_import_name(&self.header, e.class_index)?;
            cls.starts_with("BC_DMSky_").then(|| (i, cls.to_string()))
        }) else {
            return Ok(false);
        };
        let schema = require_usmap_schema(usmap, &sky_cls)?;
        let payload = &self.exports_data[sky_idx];
        let mut pos = 0usize;
        let mut props = read_unversioned_properties(payload, &mut pos, usmap, schema)
            .with_context(|| format!("Failed to parse {sky_cls} properties"))?;
        let tail = &payload[pos..];
        if tail.len() < 4 || tail[0..4] != [0, 0, 0, 0] {
            bail!("{sky_cls} did not terminate on bHasGuid == 0 boundary");
        }

        props.insert("Latitude".to_string(), PropertyValue::Double(spec.latitude));
        props.insert(
            "Longitude".to_string(),
            PropertyValue::Double(spec.longitude),
        );
        props.insert("Month".to_string(), PropertyValue::Int32(spec.month));
        props.insert("Day".to_string(), PropertyValue::Int32(spec.day));
        props.insert(
            "Time Zone".to_string(),
            PropertyValue::Double(spec.time_zone_hours),
        );
        props.insert(
            "Cloud Coverage".to_string(),
            PropertyValue::Double(spec.cloud_coverage),
        );
        props.insert(
            "Local Cloud Coverage".to_string(),
            PropertyValue::Double(spec.cloud_coverage),
        );
        props.insert("Fog".to_string(), PropertyValue::Double(spec.fog_amount));
        props.insert(
            "Cloud Bottom World Height".to_string(),
            PropertyValue::Double(spec.stage_min_z_cm + 143_600.0),
        );
        props.insert(
            "Cloud Top World Height".to_string(),
            PropertyValue::Double(spec.stage_min_z_cm + 213_600.0),
        );
        props.insert(
            "Volumetric Cloud Shadow Altitude".to_string(),
            PropertyValue::Double(spec.stage_min_z_cm + 161_100.0),
        );

        apply_uds_driving_inputs(&mut props, spec, &sky_cls)?;

        let sky_actor_ref = (sky_idx + 1) as i32;
        let haze_patch = SkyAtmosphereHazePatch {
            mie_scattering_scale: spec.mie_scattering_scale,
            mie_anisotropy: spec.mie_anisotropy,
            height_fog_contribution: spec.height_fog_contribution,
        };
        let wants_haze = !haze_patch.is_empty();
        if wants_haze {
            let prev_haze = self.read_sky_atmosphere_haze(sky_actor_ref, usmap)?;
            let cache_patch = UdsSkyCachePatch {
                height_fog_contribution: haze_patch.height_fog_contribution,
                mie_anisotropy: haze_patch.mie_anisotropy,
                mie_scattering_scale: haze_patch.mie_scattering_scale,
                ..Default::default()
            };
            let _ = apply_uds_sky_cache_patch(&mut props, cache_patch, prev_haze, &sky_cls)?;
        }

        let filtered = filter_schema_props(usmap, schema, &props);
        let mut new_payload = Vec::with_capacity(payload.len() + 256);
        write_unversioned_properties(&mut new_payload, usmap, schema, &filtered)?;
        let prop_end = new_payload.len();
        new_payload.extend_from_slice(tail);

        let mut check_pos = 0usize;
        let check = read_unversioned_properties(&new_payload, &mut check_pos, usmap, schema)?;
        if check_pos != prop_end {
            bail!("{sky_cls} round-trip verification failed after atmosphere patch");
        }
        verify_uds_driving_inputs(&check, spec, &sky_cls)?;
        if wants_haze {
            let cache_patch = UdsSkyCachePatch {
                height_fog_contribution: haze_patch.height_fog_contribution,
                mie_anisotropy: haze_patch.mie_anisotropy,
                mie_scattering_scale: haze_patch.mie_scattering_scale,
                ..Default::default()
            };
            verify_uds_sky_cache_patch(&check, cache_patch, &sky_cls)?;
        }
        self.exports_data[sky_idx] = new_payload;
        if wants_haze {
            let _ = self.patch_sky_atmosphere_component(sky_actor_ref, haze_patch, usmap)?;
        }
        Ok(true)
    }

    fn read_sky_atmosphere_haze(
        &self,
        sky_actor_ref: i32,
        usmap: &Usmap,
    ) -> Result<UdsSkyCachePatch> {
        let Some(atmo_idx) = self.header.exports.iter().enumerate().find_map(|(i, e)| {
            (e.outer_index == sky_actor_ref
                && resolve_import_name(&self.header, e.class_index)
                    == Some("SkyAtmosphereComponent"))
            .then_some(i)
        }) else {
            return Ok(UdsSkyCachePatch::default());
        };
        let payload = &self.exports_data[atmo_idx];
        let mut pos = 0usize;
        let props = read_unversioned_properties(payload, &mut pos, usmap, "SkyAtmosphereComponent")
            .context("Failed to parse SkyAtmosphereComponent")?;
        Ok(UdsSkyCachePatch {
            mie_scattering_scale: match props.get("MieScatteringScale") {
                Some(PropertyValue::Float(v)) => Some(*v),
                _ => None,
            },
            mie_anisotropy: match props.get("MieAnisotropy") {
                Some(PropertyValue::Float(v)) => Some(*v),
                _ => None,
            },
            height_fog_contribution: match props.get("HeightFogContribution") {
                Some(PropertyValue::Float(v)) => Some(*v),
                _ => None,
            },
            ..Default::default()
        })
    }

    fn read_skylight_cache_baseline(
        &self,
        comp_idx: usize,
        usmap: &Usmap,
    ) -> Result<UdsSkyCachePatch> {
        let payload = &self.exports_data[comp_idx];
        let mut pos = 0usize;
        let props = read_unversioned_properties(payload, &mut pos, usmap, "SkyLightComponent")
            .context("Failed to parse SkyLightComponent")?;
        Ok(UdsSkyCachePatch {
            skylight_intensity: match props.get("Intensity") {
                Some(PropertyValue::Float(v)) => Some(*v),
                _ => None,
            },
            lower_hemisphere_color: match props.get("LowerHemisphereColor") {
                Some(PropertyValue::LinearColor(c)) => Some(*c),
                _ => None,
            },
            ..Default::default()
        })
    }

    fn patch_dm_sky_uds_cache(
        &mut self,
        patch: UdsSkyCachePatch,
        expected_components: UdsSkyCachePatch,
        usmap: &Usmap,
    ) -> Result<bool> {
        if patch.is_empty() {
            return Ok(false);
        }
        let Some((sky_idx, sky_cls)) = self.header.exports.iter().enumerate().find_map(|(i, e)| {
            let cls = resolve_import_name(&self.header, e.class_index)?;
            cls.starts_with("BC_DMSky_").then(|| (i, cls.to_string()))
        }) else {
            return Ok(false);
        };
        let schema = require_usmap_schema(usmap, &sky_cls)?;
        let payload = &self.exports_data[sky_idx];
        let mut pos = 0usize;
        let mut props = read_unversioned_properties(payload, &mut pos, usmap, schema)
            .with_context(|| format!("Failed to parse {sky_cls} properties"))?;
        let tail = &payload[pos..];
        if tail.len() < 4 || tail[0..4] != [0, 0, 0, 0] {
            bail!("{sky_cls} did not terminate on bHasGuid == 0 boundary");
        }
        if !apply_uds_sky_cache_patch(&mut props, patch, expected_components, &sky_cls)? {
            return Ok(false);
        }

        let mut new_payload = Vec::with_capacity(payload.len() + 32);
        write_unversioned_properties(&mut new_payload, usmap, schema, &props)?;
        let prop_end = new_payload.len();
        new_payload.extend_from_slice(tail);

        let mut check_pos = 0usize;
        let check = read_unversioned_properties(&new_payload, &mut check_pos, usmap, schema)?;
        if check_pos != prop_end {
            bail!("{sky_cls} round-trip verification failed after UDS cache patch");
        }
        verify_uds_sky_cache_patch(&check, patch, &sky_cls)?;
        self.exports_data[sky_idx] = new_payload;
        Ok(true)
    }

    /// Override `SkyAtmosphereComponent` haze properties (`MieScatteringScale`, `MieAnisotropy`,
    /// and/or `HeightFogContribution`) owned by `sky_actor_ref`, preserving every other property
    /// and the export tail byte-for-byte.
    fn patch_sky_atmosphere_component(
        &mut self,
        sky_actor_ref: i32,
        haze: SkyAtmosphereHazePatch,
        usmap: &Usmap,
    ) -> Result<bool> {
        validate_sky_atmosphere_haze_patch(haze)?;
        let Some(atmo_idx) = self.header.exports.iter().enumerate().find_map(|(i, e)| {
            (e.outer_index == sky_actor_ref
                && resolve_import_name(&self.header, e.class_index)
                    == Some("SkyAtmosphereComponent"))
            .then_some(i)
        }) else {
            return Ok(false);
        };
        let payload = &self.exports_data[atmo_idx];
        let mut pos = 0usize;
        let mut props =
            read_unversioned_properties(payload, &mut pos, usmap, "SkyAtmosphereComponent")
                .context("Failed to parse SkyAtmosphereComponent")?;
        let tail = &payload[pos..];
        if tail.len() < 4 || tail[0..4] != [0, 0, 0, 0] {
            bail!("SkyAtmosphereComponent did not terminate on bHasGuid == 0 boundary");
        }
        for (key, val) in [
            ("MieScatteringScale", haze.mie_scattering_scale),
            ("MieAnisotropy", haze.mie_anisotropy),
            ("HeightFogContribution", haze.height_fog_contribution),
        ] {
            if let Some(v) = val {
                props.insert(key.to_string(), PropertyValue::Float(v));
            }
        }

        let mut new_payload = Vec::with_capacity(payload.len() + 32);
        write_unversioned_properties(&mut new_payload, usmap, "SkyAtmosphereComponent", &props)?;
        let prop_end = new_payload.len();
        new_payload.extend_from_slice(tail);

        let mut check_pos = 0usize;
        let check = read_unversioned_properties(
            &new_payload,
            &mut check_pos,
            usmap,
            "SkyAtmosphereComponent",
        )?;
        if check_pos != prop_end {
            bail!("SkyAtmosphereComponent round-trip verification failed");
        }
        for (key, expected, tol) in [
            ("MieScatteringScale", haze.mie_scattering_scale, 1e-6),
            ("MieAnisotropy", haze.mie_anisotropy, 1e-5),
            ("HeightFogContribution", haze.height_fog_contribution, 1e-5),
        ] {
            if let Some(want) = expected
                && !matches!(
                    check.get(key),
                    Some(PropertyValue::Float(v)) if (*v - want).abs() <= tol
                )
            {
                bail!("SkyAtmosphereComponent {key} round-trip mismatch");
            }
        }
        self.exports_data[atmo_idx] = new_payload;
        Ok(true)
    }

    fn patch_height_fog_altitude(&mut self, fog_z_cm: f64, usmap: &Usmap) -> Result<bool> {
        let Some(fog_idx) = self.header.exports.iter().enumerate().find_map(|(i, e)| {
            (resolve_import_name(&self.header, e.class_index)
                == Some("ExponentialHeightFogComponent"))
            .then_some(i)
        }) else {
            return Ok(false);
        };
        let payload = &self.exports_data[fog_idx];
        let mut pos = 0usize;
        let mut props =
            read_unversioned_properties(payload, &mut pos, usmap, "ExponentialHeightFogComponent")
                .context("Failed to parse ExponentialHeightFogComponent")?;
        let tail = &payload[pos..];
        if tail.len() < 4 || tail[0..4] != [0, 0, 0, 0] {
            bail!("ExponentialHeightFogComponent did not terminate on bHasGuid == 0");
        }
        let mut loc = match props.get("RelativeLocation") {
            Some(PropertyValue::Vector3(v)) => *v,
            _ => [0.0, 0.0, 0.0],
        };
        loc[2] = fog_z_cm;
        props.insert("RelativeLocation".to_string(), PropertyValue::Vector3(loc));

        let mut new_payload = Vec::with_capacity(payload.len() + 32);
        write_unversioned_properties(
            &mut new_payload,
            usmap,
            "ExponentialHeightFogComponent",
            &props,
        )?;
        let prop_end = new_payload.len();
        new_payload.extend_from_slice(tail);

        let mut check_pos = 0usize;
        let _ = read_unversioned_properties(
            &new_payload,
            &mut check_pos,
            usmap,
            "ExponentialHeightFogComponent",
        )?;
        if check_pos != prop_end {
            bail!("ExponentialHeightFogComponent round-trip verification failed");
        }
        self.exports_data[fog_idx] = new_payload;
        Ok(true)
    }

    fn patch_per_track_mpc_dust(&mut self, track_dust_type: f32, usmap: &Usmap) -> Result<bool> {
        let Some(idx) = self.header.exports.iter().enumerate().find_map(|(i, e)| {
            (resolve_import_name(&self.header, e.class_index)
                == Some("BC_PerTrackGraphicsSettings_C"))
            .then_some(i)
        }) else {
            return Ok(false);
        };
        if usmap.get_schema("BC_PerTrackGraphicsSettings_C").is_none() {
            return Ok(false);
        }
        let dust_name_idx = self.ensure_name("TrackDustType");
        let payload = &self.exports_data[idx];
        let mut pos = 0usize;
        let mut props =
            read_unversioned_properties(payload, &mut pos, usmap, "BC_PerTrackGraphicsSettings_C")
                .context("Failed to parse BC_PerTrackGraphicsSettings_C")?;
        let tail = &payload[pos..];
        if tail.len() < 4 || tail[0..4] != [0, 0, 0, 0] {
            bail!("BC_PerTrackGraphicsSettings_C did not terminate on bHasGuid == 0");
        }

        let mut updated = false;
        if let Some(PropertyValue::Array(mpcs)) = props.get_mut("MPCs") {
            for entry in mpcs {
                if let PropertyValue::Struct { fields, .. } = entry
                    && let Some(PropertyValue::Map(floats)) = fields.get_mut("FloatValues")
                {
                    for (k, v) in floats.iter_mut() {
                        if let PropertyValue::Name { index, .. } = k
                            && *index == dust_name_idx
                        {
                            *v = PropertyValue::Float(track_dust_type);
                            updated = true;
                        }
                    }
                }
            }
        }
        if !updated {
            return Ok(false);
        }

        let mut new_payload = Vec::with_capacity(payload.len() + 32);
        write_unversioned_properties(
            &mut new_payload,
            usmap,
            "BC_PerTrackGraphicsSettings_C",
            &props,
        )?;
        let prop_end = new_payload.len();
        new_payload.extend_from_slice(tail);

        let mut check_pos = 0usize;
        let _ = read_unversioned_properties(
            &new_payload,
            &mut check_pos,
            usmap,
            "BC_PerTrackGraphicsSettings_C",
        )?;
        if check_pos != prop_end {
            bail!("BC_PerTrackGraphicsSettings_C round-trip verification failed");
        }
        self.exports_data[idx] = new_payload;
        Ok(true)
    }

    fn retarget_crowd_system_manager_region(&mut self, region: &str) -> bool {
        const VALID_REGIONS: &[&str] = &["Alsace", "Autumn", "Greece", "Sweden", "Wales", "Winter"];
        if region == "Wales" || !VALID_REGIONS.contains(&region) {
            return false;
        }
        let replacements = [
            (
                "/Game/Data/Crowd/Blueprints/BC_CrowdSystemManager_Wales",
                format!("/Game/Data/Crowd/Blueprints/BC_CrowdSystemManager_{region}"),
            ),
            (
                "BC_CrowdSystemManager_Wales_C",
                format!("BC_CrowdSystemManager_{region}_C"),
            ),
            (
                "Default__BC_CrowdSystemManager_Wales_C",
                format!("Default__BC_CrowdSystemManager_{region}_C"),
            ),
        ];
        let mut changed = false;
        for (old_s, new_s) in replacements {
            for name in &mut self.header.names {
                if name == old_s {
                    name.clone_from(&new_s);
                    changed = true;
                }
            }
        }
        changed
    }

    /// Neutralize donor-stage baked occlusion/irradiance volumes inside `BC_DMSky_*` so a custom
    /// stage shifted to `Z ≈ 0 m` never samples Wales's underground `T_BakedShadow_0..3` mountain
    /// shadows or `T_ProbesSHCoeff_0..5` irradiance probes (`Z ∈ [+370..+410 m]`):
    /// - `Sun` (`DirectionalLightComponent`): `bUsePrecomputedShadows = false`,
    ///   `PrecomputedShadowsGlobal = 0.0`, removes `PrecomputedShadowsMaps` and strips their
    ///   import refs from `Sun`'s `create_before_ser_deps`.
    /// - `Captured Scene Sky Light` & `Cubemap Sky Light` (`SkyLightComponent`):
    ///   `DMNumBrickLODs = 0`, removes `DMIndirectionMap`, `DMProbeZOffsetMap`, `DMSHTextures`,
    ///   `DMSHScaleOffsets`, `DMGlobalBounds`, `DMIrradianceBrickSize`, `DMIrradianceBrickExtent`,
    ///   `DMHeightScaleOffset`, and strips their probe import refs from `create_before_ser_deps`.
    ///
    /// Returns the number of sky lighting components neutralized (typically `3`).
    pub fn neutralize_donor_baked_lighting(&mut self, usmap: &Usmap) -> Result<usize> {
        let Some(sky_actor_ref) = self.header.exports.iter().enumerate().find_map(|(i, e)| {
            let cls = resolve_import_name(&self.header, e.class_index)?;
            cls.starts_with("BC_DMSky_").then_some((i + 1) as i32)
        }) else {
            return Ok(0);
        };

        let targets: Vec<(usize, String)> = self
            .header
            .exports
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                if e.outer_index != sky_actor_ref {
                    return None;
                }
                let cls = resolve_import_name(&self.header, e.class_index)?;
                let name = self.header.name_at(e.object_name.0)?;
                if (cls == "DirectionalLightComponent" && name == "Sun")
                    || cls == "SkyLightComponent"
                {
                    Some((i, cls.to_string()))
                } else {
                    None
                }
            })
            .collect();

        let mut patched = 0usize;
        let mut neutralized_skylight_prev = None;
        for (comp_idx, cls) in targets {
            let removed_deps = if cls == "DirectionalLightComponent" {
                self.neutralize_sun_component(comp_idx, usmap)?
            } else {
                let is_captured = self
                    .header
                    .name_at(self.header.exports[comp_idx].object_name.0)
                    == Some("Captured Scene Sky Light");
                if is_captured {
                    neutralized_skylight_prev =
                        Some(self.read_skylight_cache_baseline(comp_idx, usmap)?);
                }
                self.neutralize_skylight_component(comp_idx, usmap)?
            };
            if !removed_deps.is_empty() {
                strip_deps_from_single_export(&mut self.header, comp_idx, &removed_deps);
            }
            patched += 1;
        }
        if let Some(prev) = neutralized_skylight_prev {
            let cache_patch = UdsSkyCachePatch {
                skylight_intensity: prev
                    .skylight_intensity
                    .map(|_| CALIBRATED_SKYLIGHT_INTENSITY),
                lower_hemisphere_color: prev
                    .lower_hemisphere_color
                    .map(|_| CALIBRATED_SKYLIGHT_LOWER_HEMISPHERE_COLOR),
                ..Default::default()
            };
            let _ = self.patch_dm_sky_uds_cache(cache_patch, prev, usmap)?;
        }
        Ok(patched)
    }

    fn neutralize_sun_component(&mut self, comp_idx: usize, usmap: &Usmap) -> Result<HashSet<i32>> {
        let payload = &self.exports_data[comp_idx];
        let mut pos = 0usize;
        let mut props =
            read_unversioned_properties(payload, &mut pos, usmap, "DirectionalLightComponent")
                .context("Failed to parse Sun DirectionalLightComponent")?;
        let tail = &payload[pos..];
        if tail.len() < 4 || tail[0..4] != [0, 0, 0, 0] {
            bail!("Sun DirectionalLightComponent did not terminate on bHasGuid == 0");
        }

        let mut removed_deps = HashSet::new();
        if let Some(PropertyValue::Array(items)) = props.remove("PrecomputedShadowsMaps") {
            for item in items {
                if let PropertyValue::Object(r) = item
                    && r < 0
                {
                    removed_deps.insert(r);
                }
            }
        }
        props.insert(
            "bUsePrecomputedShadows".to_string(),
            PropertyValue::Bool(false),
        );
        props.insert(
            "PrecomputedShadowsGlobal".to_string(),
            PropertyValue::Float(0.0),
        );

        let mut new_payload = Vec::with_capacity(payload.len());
        write_unversioned_properties(&mut new_payload, usmap, "DirectionalLightComponent", &props)?;
        let prop_end = new_payload.len();
        new_payload.extend_from_slice(tail);

        let mut check_pos = 0usize;
        let check = read_unversioned_properties(
            &new_payload,
            &mut check_pos,
            usmap,
            "DirectionalLightComponent",
        )?;
        if check_pos != prop_end
            || check.get("bUsePrecomputedShadows") != Some(&PropertyValue::Bool(false))
        {
            bail!("Sun DirectionalLightComponent round-trip verification failed");
        }
        self.exports_data[comp_idx] = new_payload;
        Ok(removed_deps)
    }

    fn neutralize_skylight_component(
        &mut self,
        comp_idx: usize,
        usmap: &Usmap,
    ) -> Result<HashSet<i32>> {
        let payload = &self.exports_data[comp_idx];
        let mut pos = 0usize;
        let mut props = read_unversioned_properties(payload, &mut pos, usmap, "SkyLightComponent")
            .context("Failed to parse SkyLightComponent")?;
        let tail = &payload[pos..];
        if tail.len() < 4 || tail[0..4] != [0, 0, 0, 0] {
            bail!("SkyLightComponent did not terminate on bHasGuid == 0");
        }

        let mut removed_deps = HashSet::new();
        for key in ["DMIndirectionMap", "DMProbeZOffsetMap"] {
            if let Some(PropertyValue::Object(r)) = props.remove(key)
                && r < 0
            {
                removed_deps.insert(r);
            }
        }
        if let Some(PropertyValue::Array(items)) = props.remove("DMSHTextures") {
            for item in items {
                if let PropertyValue::Object(r) = item
                    && r < 0
                {
                    removed_deps.insert(r);
                }
            }
        }
        for key in [
            "DMSHScaleOffsets",
            "DMGlobalBounds",
            "DMIrradianceBrickSize",
            "DMIrradianceBrickExtent",
            "DMHeightScaleOffset",
        ] {
            props.remove(key);
        }
        props.insert("DMNumBrickLODs".to_string(), PropertyValue::Int32(0));
        // Calibrate unoccluded real-time SkyLight fill on the component that defines it
        // (`Captured Scene Sky Light`), leaving `Cubemap Sky Light` untouched.
        if props.contains_key("Intensity") {
            props.insert(
                "Intensity".to_string(),
                PropertyValue::Float(CALIBRATED_SKYLIGHT_INTENSITY),
            );
        }
        if props.contains_key("LowerHemisphereColor") {
            props.insert(
                "LowerHemisphereColor".to_string(),
                PropertyValue::LinearColor(CALIBRATED_SKYLIGHT_LOWER_HEMISPHERE_COLOR),
            );
        }

        let mut new_payload = Vec::with_capacity(payload.len());
        write_unversioned_properties(&mut new_payload, usmap, "SkyLightComponent", &props)?;
        let prop_end = new_payload.len();
        new_payload.extend_from_slice(tail);

        let mut check_pos = 0usize;
        let check =
            read_unversioned_properties(&new_payload, &mut check_pos, usmap, "SkyLightComponent")?;
        if check_pos != prop_end || check.get("DMNumBrickLODs") != Some(&PropertyValue::Int32(0)) {
            bail!("SkyLightComponent round-trip verification failed");
        }
        if props.contains_key("Intensity")
            && !matches!(
                check.get("Intensity"),
                Some(PropertyValue::Float(v)) if (*v - CALIBRATED_SKYLIGHT_INTENSITY).abs() < 1e-5
            )
        {
            bail!("SkyLightComponent round-trip verification failed for Intensity");
        }
        if props.contains_key("LowerHemisphereColor")
            && check.get("LowerHemisphereColor")
                != Some(&PropertyValue::LinearColor(
                    CALIBRATED_SKYLIGHT_LOWER_HEMISPHERE_COLOR,
                ))
        {
            bail!("SkyLightComponent round-trip verification failed for LowerHemisphereColor");
        }
        self.exports_data[comp_idx] = new_payload;
        Ok(removed_deps)
    }

    /// Wire native per-stage Kunos `DarkMatter` GI (`DMSHTextures`) and `PrecomputedShadowsMaps`
    /// onto `BC_DMSky_*`'s `Sun`, `Captured Scene Sky Light`, and `PostProcess` exports while
    /// keeping `Cubemap Sky Light` neutralized (`DMNumBrickLODs = 0`).
    pub fn apply_baked_dm_lighting(
        &mut self,
        usmap: &Usmap,
        spec: &BakedDmLightingSpec,
    ) -> Result<BakedDmLightingReport> {
        validate_baked_dm_spec(spec)?;
        let Some(sky_actor_ref) = self.header.exports.iter().enumerate().find_map(|(i, e)| {
            let cls = resolve_import_name(&self.header, e.class_index)?;
            cls.starts_with("BC_DMSky_").then_some((i + 1) as i32)
        }) else {
            bail!("BC_DMSky_* actor export not found in .umap");
        };

        let mut sun_idx = None;
        let mut captured_idx = None;
        let mut cubemap_idx = None;
        for (i, e) in self.header.exports.iter().enumerate() {
            if e.outer_index != sky_actor_ref {
                continue;
            }
            let Some(cls) = resolve_import_name(&self.header, e.class_index) else {
                continue;
            };
            let Some(name) = self.header.name_at(e.object_name.0) else {
                continue;
            };
            match (cls, name) {
                ("DirectionalLightComponent", "Sun") => sun_idx = Some(i),
                ("SkyLightComponent", "Captured Scene Sky Light") => captured_idx = Some(i),
                ("SkyLightComponent", "Cubemap Sky Light") => cubemap_idx = Some(i),
                _ => {}
            }
        }
        let sun_idx = sun_idx.context("BC_DMSky_* missing Sun DirectionalLightComponent")?;
        let captured_idx =
            captured_idx.context("BC_DMSky_* missing Captured Scene Sky Light component")?;

        let prev_skylight = self.read_skylight_cache_baseline(captured_idx, usmap)?;
        let (ind_ref, height_ref, sh_refs, shadow_refs) =
            self.register_dm_lighting_imports(spec)?;

        self.patch_sun_baked_shadows(sun_idx, &shadow_refs, spec, usmap)?;
        self.patch_skylight_baked_gi(captured_idx, ind_ref, height_ref, &sh_refs, spec, usmap)?;
        let _ = self.patch_dm_sky_uds_cache(
            UdsSkyCachePatch {
                skylight_intensity: Some(spec.skylight_intensity),
                lower_hemisphere_color: Some(spec.skylight_lower_hemisphere_color),
                ..Default::default()
            },
            prev_skylight,
            usmap,
        )?;

        let cubemap_skylight_neutralized = if let Some(ci) = cubemap_idx {
            let removed = self.neutralize_skylight_component(ci, usmap)?;
            if !removed.is_empty() {
                strip_deps_from_single_export(&mut self.header, ci, &removed);
            }
            true
        } else {
            false
        };

        let post_process_patched =
            self.patch_dm_sky_post_process(spec.auto_exposure_bias, usmap)?;

        Ok(BakedDmLightingReport {
            cubemap_skylight_neutralized,
            post_process_patched,
            indirection_map_ref: ind_ref,
            probe_z_offset_map_ref: height_ref,
            sh_texture_refs: sh_refs,
            shadow_map_refs: shadow_refs,
        })
    }

    fn register_dm_lighting_imports(
        &mut self,
        spec: &BakedDmLightingSpec,
    ) -> Result<(i32, i32, [i32; 6], [i32; 4])> {
        let ind_ref = self.ensure_numbered_asset_import(
            "/Script/Engine",
            "Texture2D",
            &spec.indirection_map_pkg,
        )?;
        let height_ref = self.ensure_numbered_asset_import(
            "/Script/Engine",
            "Texture2D",
            &spec.probe_z_offset_map_pkg,
        )?;
        let mut sh_refs = [0i32; 6];
        for (dst, pkg) in sh_refs.iter_mut().zip(&spec.sh_texture_pkgs) {
            *dst = self.ensure_numbered_asset_import("/Script/Engine", "VolumeTexture", pkg)?;
        }
        let mut shadow_refs = [0i32; 4];
        for (dst, pkg) in shadow_refs.iter_mut().zip(&spec.shadow_map_pkgs) {
            *dst = self.ensure_numbered_asset_import("/Script/Engine", "VolumeTexture", pkg)?;
        }
        Ok((ind_ref, height_ref, sh_refs, shadow_refs))
    }

    fn patch_sun_baked_shadows(
        &mut self,
        comp_idx: usize,
        shadow_refs: &[i32; 4],
        spec: &BakedDmLightingSpec,
        usmap: &Usmap,
    ) -> Result<()> {
        let payload = &self.exports_data[comp_idx];
        let mut pos = 0usize;
        let mut props =
            read_unversioned_properties(payload, &mut pos, usmap, "DirectionalLightComponent")
                .context("Failed to parse Sun DirectionalLightComponent")?;
        let tail = &payload[pos..];
        if tail.len() < 4 || tail[0..4] != [0, 0, 0, 0] {
            bail!("Sun DirectionalLightComponent did not terminate on bHasGuid == 0");
        }

        let mut removed_deps = HashSet::new();
        if let Some(PropertyValue::Array(items)) = props.remove("PrecomputedShadowsMaps") {
            for item in items {
                if let PropertyValue::Object(r) = item
                    && r < 0
                {
                    removed_deps.insert(r);
                }
            }
        }
        props.insert(
            "bUsePrecomputedShadows".to_string(),
            PropertyValue::Bool(true),
        );
        props.insert(
            "PrecomputedShadowsGlobal".to_string(),
            PropertyValue::Float(spec.precomputed_shadows_global),
        );
        props.insert(
            "PrecomputedShadowsDayTime".to_string(),
            PropertyValue::Float(spec.sun_day_time),
        );
        props.insert(
            "PrecomputedShadowsTimeRange".to_string(),
            PropertyValue::Vector2(spec.sun_time_range),
        );
        props.insert(
            "PrecomputedShadowsMaps".to_string(),
            PropertyValue::Array(
                shadow_refs
                    .iter()
                    .copied()
                    .map(PropertyValue::Object)
                    .collect(),
            ),
        );

        let mut new_payload = Vec::with_capacity(payload.len() + 64);
        write_unversioned_properties(&mut new_payload, usmap, "DirectionalLightComponent", &props)?;
        let prop_end = new_payload.len();
        new_payload.extend_from_slice(tail);

        let mut check_pos = 0usize;
        let check = read_unversioned_properties(
            &new_payload,
            &mut check_pos,
            usmap,
            "DirectionalLightComponent",
        )?;
        if check_pos != prop_end
            || check.get("bUsePrecomputedShadows") != Some(&PropertyValue::Bool(true))
        {
            bail!("Sun DirectionalLightComponent round-trip verification failed");
        }
        self.exports_data[comp_idx] = new_payload;
        if !removed_deps.is_empty() {
            strip_deps_from_single_export(&mut self.header, comp_idx, &removed_deps);
        }
        append_export_cbs_deps(&mut self.header, comp_idx, shadow_refs);
        Ok(())
    }

    fn patch_skylight_baked_gi(
        &mut self,
        comp_idx: usize,
        ind_ref: i32,
        height_ref: i32,
        sh_refs: &[i32; 6],
        spec: &BakedDmLightingSpec,
        usmap: &Usmap,
    ) -> Result<()> {
        let payload = &self.exports_data[comp_idx];
        let mut pos = 0usize;
        let mut props = read_unversioned_properties(payload, &mut pos, usmap, "SkyLightComponent")
            .context("Failed to parse Captured Scene Sky Light")?;
        let tail = &payload[pos..];
        if tail.len() < 4 || tail[0..4] != [0, 0, 0, 0] {
            bail!("Captured Scene Sky Light did not terminate on bHasGuid == 0");
        }

        let mut removed_deps = HashSet::new();
        for key in ["DMIndirectionMap", "DMProbeZOffsetMap"] {
            if let Some(PropertyValue::Object(r)) = props.remove(key)
                && r < 0
            {
                removed_deps.insert(r);
            }
        }
        if let Some(PropertyValue::Array(items)) = props.remove("DMSHTextures") {
            for item in items {
                if let PropertyValue::Object(r) = item
                    && r < 0
                {
                    removed_deps.insert(r);
                }
            }
        }
        apply_skylight_dm_props(&mut props, ind_ref, height_ref, sh_refs, spec);

        let mut new_payload = Vec::with_capacity(payload.len() + 256);
        write_unversioned_properties(&mut new_payload, usmap, "SkyLightComponent", &props)?;
        let prop_end = new_payload.len();
        new_payload.extend_from_slice(tail);

        let mut check_pos = 0usize;
        let check =
            read_unversioned_properties(&new_payload, &mut check_pos, usmap, "SkyLightComponent")?;
        if check_pos != prop_end
            || check.get("DMNumBrickLODs") != Some(&PropertyValue::Int32(spec.dm_num_brick_lods))
            || check.get("DMIndirectionMap") != Some(&PropertyValue::Object(ind_ref))
            || check.get("DMProbeZOffsetMap") != Some(&PropertyValue::Object(height_ref))
        {
            bail!("Captured Scene Sky Light round-trip verification failed");
        }
        self.exports_data[comp_idx] = new_payload;
        if !removed_deps.is_empty() {
            strip_deps_from_single_export(&mut self.header, comp_idx, &removed_deps);
        }
        let added_deps = [
            ind_ref, height_ref, sh_refs[0], sh_refs[1], sh_refs[2], sh_refs[3], sh_refs[4],
            sh_refs[5],
        ];
        append_export_cbs_deps(&mut self.header, comp_idx, &added_deps);
        Ok(())
    }

    /// Emit an official ACR 0.7 road-corridor `BoxReflectionCapture` + `BoxReflectionCaptureComponent`
    /// pair (`bRelight`, `bBoxCenterFollowsCamera`, `BoxTransitionDistance`,
    /// `BoxTransitionMultiplierXAxis`) registered in `PersistentLevel::Actors` & `preload_dependencies`.
    pub fn add_box_reflection_capture(
        &mut self,
        spec: &ReflectionCaptureSpec,
        usmap: &Usmap,
    ) -> Result<(i32, i32)> {
        let comp_ref = (self.header.exports.len() + 2) as i32;
        let mut actor_props = BTreeMap::new();
        actor_props.insert(
            "CaptureComponent".to_string(),
            PropertyValue::Object(comp_ref),
        );

        let mut comp_props = BTreeMap::new();
        comp_props.insert("bRelight".to_string(), PropertyValue::Bool(spec.relight));
        comp_props.insert(
            "bBoxCenterFollowsCamera".to_string(),
            PropertyValue::Bool(spec.box_center_follows_camera),
        );
        comp_props.insert(
            "BoxTransitionDistance".to_string(),
            PropertyValue::Float(spec.box_transition_distance),
        );
        comp_props.insert(
            "BoxTransitionMultiplierXAxis".to_string(),
            PropertyValue::Float(spec.box_transition_multiplier_x_axis),
        );

        let generic = GenericActorSpec {
            actor_name: spec.actor_name.clone(),
            actor_class_package: "/Script/Engine".to_string(),
            actor_class_name: "BoxReflectionCapture".to_string(),
            component_name: "NewReflectionComponent".to_string(),
            component_class_package: "/Script/Engine".to_string(),
            component_class_name: "BoxReflectionCaptureComponent".to_string(),
            location: spec.location,
            rotation: [0.0, spec.yaw_deg, 0.0],
            scale: spec.scale,
            actor_properties: actor_props,
            component_properties: comp_props,
            extra_component_deps: Vec::new(),
        };
        self.add_generic_actor(&generic, usmap)
    }

    /// Emit an official ACR 0.7 `WeatherOcclusionVolume` (`/Script/dmenvironment`) + `BoxComponent`
    /// shielding tunnels, underpasses, and covered bridges from rain and snow.
    pub fn add_weather_occlusion_volume(
        &mut self,
        spec: &WeatherOcclusionSpec,
        usmap: &Usmap,
    ) -> Result<(i32, i32)> {
        let comp_ref = (self.header.exports.len() + 2) as i32;
        let mut actor_props = BTreeMap::new();
        actor_props.insert(
            "CollisionComponent".to_string(),
            PropertyValue::Object(comp_ref),
        );

        let mut comp_props = BTreeMap::new();
        comp_props.insert(
            "BoxExtent".to_string(),
            PropertyValue::Vector3(spec.extent_cm),
        );

        let generic = GenericActorSpec {
            actor_name: spec.actor_name.clone(),
            actor_class_package: "/Script/dmenvironment".to_string(),
            actor_class_name: "WeatherOcclusionVolume".to_string(),
            component_name: "CollisionComp".to_string(),
            component_class_package: "/Script/Engine".to_string(),
            component_class_name: "BoxComponent".to_string(),
            location: spec.location,
            rotation: spec.rotation,
            scale: [1.0, 1.0, 1.0],
            actor_properties: actor_props,
            component_properties: comp_props,
            extra_component_deps: Vec::new(),
        };
        self.add_generic_actor(&generic, usmap)
    }

    /// Emit an official ACR 0.7 4-subobject `BC_CrowdSystemSpawnerBakedActor_C`
    /// (`/Game/Data/Crowd/Blueprints/BC_CrowdSystemSpawnerBakedActor`) matching official
    /// Wales/Alsace cells:
    /// - Actor (`RF_Transactional`) with `BakedSpawnData` (`SetupTag`, LOCAL `Elements`,
    ///   `MaxLookAtStageVariation = 45.0`, `MaxLookAtStageSplineTravelDistance = 2000.0`),
    ///   `SpawnerComponent`, `CrowdAnimation`, `CrowdRuntime`, `RootComponent`, and `Tags`.
    /// - 4 mandatory DSO subobjects (`RF_Transactional | RF_DefaultSubObject`, templates parented
    ///   under `Default__BC_CrowdSystemSpawnerBakedActor_C`):
    ///   1. `"Crowd Animation"` (`CrowdSystemAnimation`)
    ///   2. `"Mass Spawner Component"` (`CrowdSystemMassSpawnerComponent`)
    ///   3. `"Crowd Runtime"` (`CrowdSystemRuntime`, `BoundsRadius = max_local_r + 150.0`)
    ///   4. `"Root"` (`SceneComponent`, world `RelativeLocation` & `RelativeRotation`).
    ///
    /// Returns `(actor_export_ref, root_component_export_ref)` (1-based `FPackageIndex`).
    pub fn add_crowd_spawner(
        &mut self,
        spec: &CrowdSpawnerSpec,
        usmap: &Usmap,
    ) -> Result<(i32, i32)> {
        let imp = self.ensure_crowd_spawner_imports();
        let setup_tag = if spec.setup_tag.is_empty() {
            "CrowdSetup"
        } else {
            spec.setup_tag.as_str()
        };
        let is_crowd_setup = setup_tag == "CrowdSetup";
        let max_look_at_travel_cm =
            spec.max_look_at_travel_cm
                .unwrap_or(if is_crowd_setup { 200.0 } else { 2_000.0 });
        let setup_tag_idx = self.ensure_name(setup_tag);
        let tag_idx = self.ensure_name(&format!("CrowdSystemSpawnerPCG_{}", spec.actor_name));
        let (elements_arr, bounds_radius) =
            self.build_crowd_spawn_elements(&spec.elements, is_crowd_setup);

        let level_ref = (self.persistent_level_export_idx + 1) as i32;
        let base_idx = self.header.exports.len() as i32;
        let actor_ref = base_idx + 1;
        let anim_ref = base_idx + 2;
        let spawner_ref = base_idx + 3;
        let runtime_ref = base_idx + 4;
        let root_ref = base_idx + 5;

        let actor_props = build_crowd_actor_properties(
            setup_tag_idx,
            tag_idx,
            elements_arr,
            max_look_at_travel_cm,
            (anim_ref, spawner_ref, runtime_ref, root_ref),
        );

        let actor_schema = require_usmap_schema(usmap, "BC_CrowdSystemSpawnerBakedActor_C")?;
        let actor_props = filter_schema_props(usmap, actor_schema, &actor_props);
        let mut actor_payload = Vec::new();
        write_unversioned_properties(&mut actor_payload, usmap, actor_schema, &actor_props)?;
        write_cooked_actor_tail(&mut actor_payload, &spec.actor_name);

        // Exact ACR 0.7 EDL preload order: cbs=4 [spawner, anim, runtime, root],
        // sbc=6 [actor_cls, actor_tmpl, root_tmpl, spawner_tmpl, anim_tmpl, runtime_tmpl],
        // cbc=1 [level_ref].
        let actor_first_dep = self.header.preload_dependencies.len() as i32;
        for dep in [
            spawner_ref,
            anim_ref,
            runtime_ref,
            root_ref,
            imp.actor_cls,
            imp.actor_tmpl,
            imp.root_tmpl,
            imp.spawner_tmpl,
            imp.anim_tmpl,
            imp.runtime_tmpl,
            level_ref,
        ] {
            self.header.preload_dependencies.push(dep);
        }
        let actor_name_idx = self.ensure_name(&spec.actor_name);
        let mut actor_entry = build_export_entry(ExportEntryParams {
            class_index: imp.actor_cls,
            template_index: imp.actor_tmpl,
            outer_index: level_ref,
            object_name_idx: actor_name_idx,
            object_flags: 0x0000_0008,
            serial_size: actor_payload.len(),
            first_dep: actor_first_dep,
            create_before_ser_deps: 4,
        });
        actor_entry.b_not_for_server = 1;
        actor_entry.ser_before_create_deps = 6;
        let actual_actor = self.add_raw_export(actor_entry, actor_payload, true)?;
        debug_assert_eq!(actual_actor, actor_ref);

        let actual_root =
            self.push_crowd_spawner_subobjects(&imp, actual_actor, bounds_radius, spec, usmap)?;
        debug_assert_eq!(actual_root, root_ref);
        Ok((actual_actor, actual_root))
    }

    fn push_crowd_spawner_subobjects(
        &mut self,
        imp: &CrowdSpawnerImports,
        actor_ref: i32,
        bounds_radius: f32,
        spec: &CrowdSpawnerSpec,
        usmap: &Usmap,
    ) -> Result<i32> {
        let _ = self.push_crowd_dso_component(
            "Crowd Animation",
            "CrowdSystemAnimation",
            (imp.anim_cls, imp.anim_tmpl, actor_ref),
            &BTreeMap::new(),
            usmap,
        )?;
        let _ = self.push_crowd_dso_component(
            "Mass Spawner Component",
            "CrowdSystemMassSpawnerComponent",
            (imp.spawner_cls, imp.spawner_tmpl, actor_ref),
            &BTreeMap::new(),
            usmap,
        )?;
        let mut rt_props = BTreeMap::new();
        rt_props.insert(
            "BoundsRadius".to_string(),
            PropertyValue::Float(bounds_radius),
        );
        let _ = self.push_crowd_dso_component(
            "Crowd Runtime",
            "CrowdSystemRuntime",
            (imp.runtime_cls, imp.runtime_tmpl, actor_ref),
            &rt_props,
            usmap,
        )?;
        let mut root_props = BTreeMap::new();
        if vec3_ne(spec.location_cm, [0.0, 0.0, 0.0]) {
            root_props.insert(
                "RelativeLocation".to_string(),
                PropertyValue::Vector3(spec.location_cm),
            );
        }
        let rot = [0.0, spec.yaw_deg, 0.0];
        if vec3_ne(rot, [0.0, 0.0, 0.0]) {
            root_props.insert("RelativeRotation".to_string(), PropertyValue::Rotator(rot));
        }
        self.push_crowd_dso_component(
            "Root",
            "SceneComponent",
            (imp.root_cls, imp.root_tmpl, actor_ref),
            &root_props,
            usmap,
        )
    }

    fn ensure_crowd_spawner_imports(&mut self) -> CrowdSpawnerImports {
        const BP_PKG: &str = "/Game/Data/Crowd/Blueprints/BC_CrowdSystemSpawnerBakedActor";
        const BP_CLS: &str = "BC_CrowdSystemSpawnerBakedActor_C";

        let acr_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/acr");
        let engine_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/Engine");
        let bp_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, BP_PKG);
        let actor_cls =
            self.ensure_import("/Script/Engine", "BlueprintGeneratedClass", bp_pkg, BP_CLS);
        let actor_tmpl = self.ensure_import(
            BP_PKG,
            BP_CLS,
            bp_pkg,
            "Default__BC_CrowdSystemSpawnerBakedActor_C",
        );

        let anim_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            acr_pkg,
            "CrowdSystemAnimation",
        );
        let anim_tmpl = self.ensure_import(
            "/Script/acr",
            "CrowdSystemAnimation",
            actor_tmpl,
            "Crowd Animation",
        );
        let spawner_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            acr_pkg,
            "CrowdSystemMassSpawnerComponent",
        );
        let spawner_tmpl = self.ensure_import(
            "/Script/acr",
            "CrowdSystemMassSpawnerComponent",
            actor_tmpl,
            "Mass Spawner Component",
        );
        let runtime_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            acr_pkg,
            "CrowdSystemRuntime",
        );
        let runtime_tmpl = self.ensure_import(
            "/Script/acr",
            "CrowdSystemRuntime",
            actor_tmpl,
            "Crowd Runtime",
        );
        let root_cls =
            self.ensure_import("/Script/CoreUObject", "Class", engine_pkg, "SceneComponent");
        let root_tmpl = self.ensure_import("/Script/Engine", "SceneComponent", actor_tmpl, "Root");

        CrowdSpawnerImports {
            actor_cls,
            actor_tmpl,
            anim_cls,
            anim_tmpl,
            spawner_cls,
            spawner_tmpl,
            runtime_cls,
            runtime_tmpl,
            root_cls,
            root_tmpl,
        }
    }

    fn build_crowd_spawn_elements(
        &mut self,
        elements: &[CrowdElementSpec],
        include_look_at_stage: bool,
    ) -> (Vec<PropertyValue>, f32) {
        let attr_names = CrowdAttrNames {
            prop_type: self.ensure_name("PropType"),
            look_at_track: self.ensure_name("LookAtTrack"),
            look_at_stage: include_look_at_stage.then(|| self.ensure_name("LookAtStage")),
            none: self.ensure_name("None"),
        };

        let mut out = Vec::with_capacity(elements.len());
        let mut max_r = 0.0f64;
        for el in elements {
            let r =
                (el.location_cm[0].powi(2) + el.location_cm[1].powi(2) + el.location_cm[2].powi(2))
                    .sqrt();
            max_r = max_r.max(r);
            out.push(self.build_single_crowd_spawn_element(el, attr_names));
        }
        (out, (max_r as f32) + 150.0)
    }

    fn build_crowd_customizations_map(&mut self, entries: &[(String, i32)]) -> PropertyValue {
        let pairs = entries
            .iter()
            .map(|(k, v)| {
                let k_idx = self.ensure_name(k);
                (
                    PropertyValue::Name {
                        index: k_idx,
                        number: 0,
                    },
                    PropertyValue::Int32(*v),
                )
            })
            .collect();
        PropertyValue::Map(pairs)
    }

    fn build_single_crowd_spawn_element(
        &mut self,
        el: &CrowdElementSpec,
        attr_names: CrowdAttrNames,
    ) -> PropertyValue {
        let rep_idx = self.ensure_name(&el.representation_id);
        let add_meshes: Vec<PropertyValue> = el
            .additional_meshes
            .iter()
            .map(|mesh| {
                let m_idx = self.ensure_name(&mesh.representation_id);
                let cust_map = self.build_crowd_customizations_map(&mesh.customizations);
                let mut mf = BTreeMap::new();
                mf.insert(
                    "RepresentationId".to_string(),
                    PropertyValue::Name {
                        index: m_idx,
                        number: 0,
                    },
                );
                mf.insert("CustomizationsIds".to_string(), cust_map);
                PropertyValue::Struct {
                    struct_type: "CrowdSystemMeshSpawnData".to_string(),
                    fields: mf,
                }
            })
            .collect();
        let elem_customizations = self.build_crowd_customizations_map(&el.element_customizations);

        let mut elem_fields = BTreeMap::new();
        elem_fields.insert(
            "Transform".to_string(),
            build_crowd_transform_prop(el.location_cm, el.yaw_deg, el.scale),
        );
        elem_fields.insert(
            "RepresentationId".to_string(),
            PropertyValue::Name {
                index: rep_idx,
                number: 0,
            },
        );
        // Always emit AdditionalMeshes (even when empty) to match official ACR 0.7 CrowdSetup.
        elem_fields.insert(
            "AdditionalMeshes".to_string(),
            PropertyValue::Array(add_meshes),
        );
        elem_fields.insert(
            "AnimationBucketID".to_string(),
            PropertyValue::Int32(el.animation_bucket_id),
        );
        elem_fields.insert("CustomizationsIds".to_string(), elem_customizations);
        elem_fields.insert(
            "Attributes".to_string(),
            build_crowd_attributes_prop(attr_names),
        );
        if let Some(slope) = el.slope_degrees {
            elem_fields.insert(
                "SlopeDegrees".to_string(),
                PropertyValue::Optional(Some(Box::new(PropertyValue::Float(slope)))),
            );
        }
        PropertyValue::Struct {
            struct_type: "CrowdSystemSpawnElementData".to_string(),
            fields: elem_fields,
        }
    }

    fn push_crowd_dso_component(
        &mut self,
        comp_name: &str,
        preferred_schema: &str,
        refs: (i32, i32, i32),
        props: &BTreeMap<String, PropertyValue>,
        usmap: &Usmap,
    ) -> Result<i32> {
        let (cls, tmpl, actor_ref) = refs;
        let schema = require_usmap_schema(usmap, preferred_schema)?;
        let filtered = filter_schema_props(usmap, schema, props);
        let mut payload = Vec::new();
        write_unversioned_properties(&mut payload, usmap, schema, &filtered)?;
        payload.extend_from_slice(&0i32.to_le_bytes());
        payload.extend_from_slice(&0i32.to_le_bytes());

        // Exact ACR 0.7 DSO preload order: sbc=2 [tmpl, cls], cbc=1 [actor_ref].
        let first_dep = self.header.preload_dependencies.len() as i32;
        self.header.preload_dependencies.push(tmpl);
        self.header.preload_dependencies.push(cls);
        self.header.preload_dependencies.push(actor_ref);
        let name_idx = self.ensure_name(comp_name);
        let mut entry = build_export_entry(ExportEntryParams {
            class_index: cls,
            template_index: tmpl,
            outer_index: actor_ref,
            object_name_idx: name_idx,
            object_flags: 0x0004_0008,
            serial_size: payload.len(),
            first_dep,
            create_before_ser_deps: 0,
        });
        entry.b_not_for_server = 1;
        self.add_raw_export(entry, payload, false)
    }

    /// Emit an official ACR 0.7 `BC_CrowdManagedAmbientSound_C` crowd audio OBB actor
    /// (`/Game/Data/Crowd/Audio/BC_CrowdManagedAmbientSound`) + `AudioComponent`
    /// (`ManagedAudioComponent`), matching official `WalesS4HafrenSouth` cells byte-for-byte.
    pub fn add_crowd_ambient_sound(
        &mut self,
        spec: &CrowdAmbientSoundSpec,
        usmap: &Usmap,
    ) -> Result<(i32, i32)> {
        const BP_PKG: &str = "/Game/Data/Crowd/Audio/BC_CrowdManagedAmbientSound";
        const BP_CLS: &str = "BC_CrowdManagedAmbientSound_C";

        let acr_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/acr");
        let bp_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, BP_PKG);
        let actor_cls =
            self.ensure_import("/Script/Engine", "BlueprintGeneratedClass", bp_pkg, BP_CLS);
        let actor_tmpl = self.ensure_import(
            BP_PKG,
            BP_CLS,
            bp_pkg,
            "Default__BC_CrowdManagedAmbientSound_C",
        );
        let audio_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            acr_pkg,
            "ManagedAudioComponent",
        );
        let audio_tmpl = self.ensure_import(
            "/Script/acr",
            "ManagedAudioComponent",
            actor_tmpl,
            "AudioComponent",
        );

        let level_ref = (self.persistent_level_export_idx + 1) as i32;
        let actor_ref = (self.header.exports.len() + 1) as i32;
        let audio_ref = (self.header.exports.len() + 2) as i32;

        let tag_idx = self.ensure_name("CrowdAudioGenerated");
        let actor_props = build_crowd_ambient_sound_props(spec, audio_ref, tag_idx);

        let schema = require_usmap_schema(usmap, BP_CLS)?;
        let filtered = filter_schema_props(usmap, schema, &actor_props);
        let mut actor_payload = Vec::new();
        write_unversioned_properties(&mut actor_payload, usmap, schema, &filtered)?;
        write_cooked_actor_tail(&mut actor_payload, &spec.actor_name);

        // Exact official 9XYW preload order: cbs=1 [audio_ref], sbc=3 [cls, tmpl, audio_tmpl], cbc=1 [level_ref]
        let actor_first_dep = self.header.preload_dependencies.len() as i32;
        for dep in [audio_ref, actor_cls, actor_tmpl, audio_tmpl, level_ref] {
            self.header.preload_dependencies.push(dep);
        }
        let actor_name_idx = self.ensure_name(&spec.actor_name);
        let mut actor_entry = build_export_entry(ExportEntryParams {
            class_index: actor_cls,
            template_index: actor_tmpl,
            outer_index: level_ref,
            object_name_idx: actor_name_idx,
            object_flags: 0x0000_0008,
            serial_size: actor_payload.len(),
            first_dep: actor_first_dep,
            create_before_ser_deps: 1,
        });
        actor_entry.b_not_for_server = 1;
        actor_entry.ser_before_create_deps = 3;
        let actual_actor = self.add_raw_export(actor_entry, actor_payload, true)?;
        debug_assert_eq!(actual_actor, actor_ref);

        let mut comp_props = BTreeMap::new();
        comp_props.insert(
            "RelativeLocation".to_string(),
            PropertyValue::Vector3(spec.center_cm),
        );
        let actual_audio = self.push_crowd_dso_component(
            "AudioComponent",
            "ManagedAudioComponent",
            (audio_cls, audio_tmpl, actor_ref),
            &comp_props,
            usmap,
        )?;
        debug_assert_eq!(actual_audio, audio_ref);
        Ok((actual_actor, actual_audio))
    }

    /// Emit an official ACR 0.7 Marshal actor (`BC_StopMarshalStartSequence_C`,
    /// `BC_StopMarshalEndSequence_C`, or `BC_Marshal_C`) + `BodySkeletalMesh` DSO root component.
    pub fn add_marshal_actor(
        &mut self,
        spec: &MarshalActorSpec,
        usmap: &Usmap,
    ) -> Result<(i32, i32)> {
        // Emit verified `BC_Marshal_C` (171 slots in `bin/acr_stage.usmap`) for all marshal
        // placements: `BC_StopMarshalEndSequence_C` is absent from `.usmap`, and
        // `BC_StopMarshalStartSequence_C` expects full SCS `MarshalStartSequence->Config`.
        let (bp_pkg_str, bp_cls_str) = match spec.kind {
            MarshalKind::StartSequence | MarshalKind::EndSequence | MarshalKind::Roadside => {
                ("/Game/Data/Marshals/Blueprints/BC_Marshal", "BC_Marshal_C")
            }
        };
        let acr_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/acr");
        let bp_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, bp_pkg_str);
        let actor_cls = self.ensure_import(
            "/Script/Engine",
            "BlueprintGeneratedClass",
            bp_pkg,
            bp_cls_str,
        );
        let actor_tmpl = self.ensure_import(
            bp_pkg_str,
            bp_cls_str,
            bp_pkg,
            &format!("Default__{bp_cls_str}"),
        );
        let body_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            acr_pkg,
            "CrowdSkeletalMeshComponent",
        );
        let body_tmpl = self.ensure_import(
            "/Script/acr",
            "CrowdSkeletalMeshComponent",
            actor_tmpl,
            "BodySkeletalMesh",
        );

        let level_ref = (self.persistent_level_export_idx + 1) as i32;
        let actor_ref = (self.header.exports.len() + 1) as i32;
        let body_ref = (self.header.exports.len() + 2) as i32;

        let mut actor_props = BTreeMap::new();
        actor_props.insert(
            "BodySkeletalMesh".to_string(),
            PropertyValue::Object(body_ref),
        );
        actor_props.insert("RootComponent".to_string(), PropertyValue::Object(body_ref));
        let schema = require_usmap_schema(usmap, bp_cls_str)?;
        let filtered = filter_schema_props(usmap, schema, &actor_props);
        let mut actor_payload = Vec::new();
        write_unversioned_properties(&mut actor_payload, usmap, schema, &filtered)?;
        write_cooked_actor_tail(&mut actor_payload, &spec.actor_name);

        let actor_first_dep = self.header.preload_dependencies.len() as i32;
        for dep in [body_ref, actor_cls, actor_tmpl, body_tmpl, level_ref] {
            self.header.preload_dependencies.push(dep);
        }
        let actor_name_idx = self.ensure_name(&spec.actor_name);
        let mut actor_entry = build_export_entry(ExportEntryParams {
            class_index: actor_cls,
            template_index: actor_tmpl,
            outer_index: level_ref,
            object_name_idx: actor_name_idx,
            object_flags: 0x0000_0008,
            serial_size: actor_payload.len(),
            first_dep: actor_first_dep,
            create_before_ser_deps: 1,
        });
        actor_entry.b_not_for_server = 1;
        actor_entry.ser_before_create_deps = 3;
        let actual_actor = self.add_raw_export(actor_entry, actor_payload, true)?;
        debug_assert_eq!(actual_actor, actor_ref);

        let mut body_props = BTreeMap::new();
        body_props.insert(
            "RelativeLocation".to_string(),
            PropertyValue::Vector3(spec.location_cm),
        );
        body_props.insert(
            "RelativeRotation".to_string(),
            PropertyValue::Rotator([0.0, spec.yaw_deg, 0.0]),
        );
        let actual_body = self.push_crowd_dso_component(
            "BodySkeletalMesh",
            "CrowdSkeletalMeshComponent",
            (body_cls, body_tmpl, actor_ref),
            &body_props,
            usmap,
        )?;
        debug_assert_eq!(actual_body, body_ref);
        Ok((actual_actor, actual_body))
    }

    /// Emit a native UE 5.6 / ACR 0.7 `DecalActor` + `NewDecalComponent` (`DecalComponent`)
    /// matching official `WalesS4HafrenSouth.umap` and working `WrcgDePanzerplatte.umap`:
    /// - `DecalActor` (`RF_Transactional`, `Decal`, `RootComponent`, `cbs=1 [comp]`, `sbc=2`, `cbc=1`)
    /// - `NewDecalComponent` (`RF_DefaultSubObject | RF_Transactional`, `DecalMaterial`,
    ///   optional `SortOrder`, `FadeScreenSize`, `DecalSize`, `DecalColor`, transform,
    ///   `cbs=1 [mat_imp]`, `sbc=2 [cls, tmpl]`, `cbc=1 [actor]`, 8-byte zero tail).
    ///
    /// Returns `(actor_export_ref, decal_component_export_ref)` (1-based `FPackageIndex`).
    pub fn add_decal_actor(&mut self, spec: &DecalActorSpec, usmap: &Usmap) -> Result<(i32, i32)> {
        let comp_ref = (self.header.exports.len() + 2) as i32;
        let mat_imp = self.ensure_asset_import(
            "/Script/Engine",
            "MaterialInstanceConstant",
            &spec.material_package_path,
            &spec.material_asset_name,
        );

        let mut actor_props = BTreeMap::new();
        actor_props.insert("Decal".to_string(), PropertyValue::Object(comp_ref));

        let mut comp_props = BTreeMap::new();
        comp_props.insert("DecalMaterial".to_string(), PropertyValue::Object(mat_imp));
        if spec.sort_order != 0 {
            comp_props.insert(
                "SortOrder".to_string(),
                PropertyValue::Int32(spec.sort_order),
            );
        }
        if let Some(fade) = spec.fade_screen_size {
            comp_props.insert("FadeScreenSize".to_string(), PropertyValue::Float(fade));
        }
        if let Some(size_cm) = spec.decal_size_cm {
            comp_props.insert("DecalSize".to_string(), PropertyValue::Vector3(size_cm));
        }
        if let Some(rgba) = spec.decal_color {
            comp_props.insert("DecalColor".to_string(), PropertyValue::LinearColor(rgba));
        }

        let generic = GenericActorSpec {
            actor_name: spec.actor_name.clone(),
            actor_class_package: "/Script/Engine".to_string(),
            actor_class_name: "DecalActor".to_string(),
            component_name: "NewDecalComponent".to_string(),
            component_class_package: "/Script/Engine".to_string(),
            component_class_name: "DecalComponent".to_string(),
            location: spec.location,
            rotation: spec.rotation,
            scale: spec.scale,
            actor_properties: actor_props,
            component_properties: comp_props,
            extra_component_deps: vec![mat_imp],
        };
        self.add_generic_actor(&generic, usmap)
    }

    /// Emit an official UE 5.6 / ACR 0.7 night stage light (`PointLight` or `SpotLight`) with
    /// physically calibrated intensity, attenuation radius, color/temperature, and draw-distance culling.
    pub fn add_night_light(&mut self, spec: &NightLightSpec, usmap: &Usmap) -> Result<(i32, i32)> {
        let comp_ref = (self.header.exports.len() + 2) as i32;
        let (actor_cls, comp_cls, comp_prop_key, comp_name) = match spec.kind {
            NightLightKind::Point => (
                "PointLight",
                "PointLightComponent",
                "PointLightComponent",
                "LightComponent0",
            ),
            NightLightKind::Spot { .. } => (
                "SpotLight",
                "SpotLightComponent",
                "SpotLightComponent",
                "LightComponent0",
            ),
        };

        let mut actor_props = BTreeMap::new();
        actor_props.insert(comp_prop_key.to_string(), PropertyValue::Object(comp_ref));
        actor_props.insert(
            "LightComponent".to_string(),
            PropertyValue::Object(comp_ref),
        );

        let mut comp_props = BTreeMap::new();
        let candelas = usmap.enum_value("ELightUnits", "Candelas").unwrap_or(1) as u8;
        let movable = usmap
            .enum_value("EComponentMobility", "Movable")
            .unwrap_or(2) as u8;
        comp_props.insert("IntensityUnits".to_string(), PropertyValue::Byte(candelas));
        comp_props.insert("Mobility".to_string(), PropertyValue::Byte(movable));
        comp_props.insert(
            "Intensity".to_string(),
            PropertyValue::Float(spec.intensity),
        );
        comp_props.insert(
            "AttenuationRadius".to_string(),
            PropertyValue::Float(spec.attenuation_radius_cm),
        );
        comp_props.insert(
            "LightColor".to_string(),
            PropertyValue::Color(spec.color_bgra),
        );
        comp_props.insert(
            "CastShadows".to_string(),
            PropertyValue::Bool(spec.cast_shadows),
        );
        if let Some(temp_k) = spec.temperature_k {
            comp_props.insert("bUseTemperature".to_string(), PropertyValue::Bool(true));
            comp_props.insert("Temperature".to_string(), PropertyValue::Float(temp_k));
        }
        if spec.max_draw_distance_cm > 0.0 {
            comp_props.insert(
                "MaxDrawDistance".to_string(),
                PropertyValue::Float(spec.max_draw_distance_cm),
            );
        }
        if let NightLightKind::Spot {
            inner_cone_deg,
            outer_cone_deg,
        } = spec.kind
        {
            comp_props.insert(
                "InnerConeAngle".to_string(),
                PropertyValue::Float(inner_cone_deg),
            );
            comp_props.insert(
                "OuterConeAngle".to_string(),
                PropertyValue::Float(outer_cone_deg),
            );
        }

        let generic = GenericActorSpec {
            actor_name: spec.actor_name.clone(),
            actor_class_package: "/Script/Engine".to_string(),
            actor_class_name: actor_cls.to_string(),
            component_name: comp_name.to_string(),
            component_class_package: "/Script/Engine".to_string(),
            component_class_name: comp_cls.to_string(),
            location: spec.location_cm,
            rotation: spec.rotation_deg,
            scale: [1.0, 1.0, 1.0],
            actor_properties: actor_props,
            component_properties: comp_props,
            extra_component_deps: Vec::new(),
        };
        self.add_generic_actor(&generic, usmap)
    }

    fn find_track_avatar_baked_names(&self) -> Option<(usize, i32, i32)> {
        let avatar_idx = self.header.exports.iter().enumerate().find_map(|(i, e)| {
            (resolve_import_name(&self.header, e.class_index) == Some("BC_TrackAvatar_C"))
                .then_some(i)
        })?;
        let old_pkg_idx = self
            .header
            .names
            .iter()
            .position(|n| n.starts_with("/Game/Environments/") && n.ends_with("BakedData"))?
            as i32;
        let old_obj_idx =
            self.header
                .names
                .iter()
                .position(|n| n.starts_with("DA_") && n.ends_with("BakedData"))? as i32;
        Some((avatar_idx, old_pkg_idx, old_obj_idx))
    }

    /// Read the current `PersistentLevel::Actors` export references (`FPackageIndex` values).
    pub fn level_actors(&self) -> Result<Vec<i32>> {
        let level_bytes = &self.exports_data[self.persistent_level_export_idx];
        let (arr_off, count) = locate_level_actors_array(level_bytes)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let p = arr_off + 4 + i * 4;
            out.push(LittleEndian::read_i32(&level_bytes[p..p + 4]));
        }
        Ok(out)
    }

    /// Append a 1-based actor export reference into `PersistentLevel::Actors` and schedule it
    /// for `PersistentLevel`'s `CreateBeforeSerializationDependencies`.
    fn register_level_actor(&mut self, actor_export_ref: i32) -> Result<()> {
        let level_bytes = &mut self.exports_data[self.persistent_level_export_idx];
        let (arr_off, count) = locate_level_actors_array(level_bytes)?;
        let new_count = (count + 1) as i32;
        LittleEndian::write_i32(&mut level_bytes[arr_off..arr_off + 4], new_count);
        let insert_pos = arr_off + 4 + count * 4;
        level_bytes.splice(insert_pos..insert_pos, actor_export_ref.to_le_bytes());
        self.added_level_actors.push(actor_export_ref);
        Ok(())
    }

    /// Add a raw export entry and payload, optionally registering it in `PersistentLevel::Actors`.
    /// Returns the 1-based `FPackageIndex` of the newly added export.
    pub fn add_raw_export(
        &mut self,
        mut entry: FullExportEntry,
        payload: Vec<u8>,
        register_as_level_actor: bool,
    ) -> Result<i32> {
        entry.serial_size = payload.len() as i64;
        self.header.exports.push(entry);
        self.exports_data.push(payload);
        let export_ref = self.header.exports.len() as i32;
        if register_as_level_actor {
            self.register_level_actor(export_ref)?;
        }
        Ok(export_ref)
    }

    /// Add a `StaticMeshActor` + `StaticMeshComponent` pair (terrain tile or prop) with transform,
    /// draw distance, and optional `OverrideMaterials`, and register it in `PersistentLevel::Actors`.
    /// Returns `(actor_export_ref, component_export_ref)` (1-based `FPackageIndex`).
    pub fn add_static_mesh_actor(
        &mut self,
        spec: &StaticMeshActorSpec,
        usmap: &Usmap,
    ) -> Result<(i32, i32)> {
        let engine_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/Engine");
        let sma_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            engine_pkg,
            "StaticMeshActor",
        );
        let sma_tmpl = self.ensure_import(
            "/Script/Engine",
            "StaticMeshActor",
            engine_pkg,
            "Default__StaticMeshActor",
        );
        let smc_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            engine_pkg,
            "StaticMeshComponent",
        );
        let smc_tmpl = self.ensure_import(
            "/Script/Engine",
            "StaticMeshComponent",
            sma_tmpl,
            "StaticMeshComponent0",
        );

        let mesh_imp = self.ensure_asset_import(
            "/Script/Engine",
            "StaticMesh",
            &spec.mesh_package_path,
            &spec.mesh_asset_name,
        );
        let override_mat_imps = self.ensure_material_imports(&spec.override_materials);
        let rvt_imps: Vec<i32> = spec
            .runtime_virtual_textures
            .iter()
            .map(|(pkg, obj)| {
                self.ensure_asset_import("/Script/Engine", "RuntimeVirtualTexture", pkg, obj)
            })
            .collect();

        let actor_name_idx = self.ensure_name(&spec.actor_name);
        let comp_name_idx = self.ensure_name(&spec.component_name);
        let level_ref = (self.persistent_level_export_idx + 1) as i32;
        let actor_ref = (self.header.exports.len() + 1) as i32;
        let comp_ref = (self.header.exports.len() + 2) as i32;

        let mut actor_props = BTreeMap::new();
        actor_props.insert(
            "StaticMeshComponent".to_string(),
            PropertyValue::Object(comp_ref),
        );
        actor_props.insert("RootComponent".to_string(), PropertyValue::Object(comp_ref));
        let mut actor_payload = Vec::new();
        write_unversioned_properties(&mut actor_payload, usmap, "StaticMeshActor", &actor_props)?;
        write_cooked_actor_tail(&mut actor_payload, &spec.actor_name);

        let no_collision_name = spec.no_collision.then(|| self.ensure_name("NoCollision"));
        let comp_payload = build_static_mesh_component_payload(
            spec,
            mesh_imp,
            &override_mat_imps,
            &rvt_imps,
            no_collision_name,
            usmap,
        )?;

        let actor_first_dep = self.push_actor_deps(comp_ref, sma_cls, sma_tmpl, level_ref);
        let (comp_first_dep, comp_create_before_ser) = self.push_component_deps(
            mesh_imp,
            &override_mat_imps,
            &rvt_imps,
            smc_cls,
            smc_tmpl,
            actor_ref,
        );

        let actor_entry = build_export_entry(ExportEntryParams {
            class_index: sma_cls,
            template_index: sma_tmpl,
            outer_index: level_ref,
            object_name_idx: actor_name_idx,
            object_flags: 0x0000_0008,
            serial_size: actor_payload.len(),
            first_dep: actor_first_dep,
            create_before_ser_deps: 1,
        });
        let comp_entry = build_export_entry(ExportEntryParams {
            class_index: smc_cls,
            template_index: smc_tmpl,
            outer_index: actor_ref,
            object_name_idx: comp_name_idx,
            object_flags: 0x0004_0008,
            serial_size: comp_payload.len(),
            first_dep: comp_first_dep,
            create_before_ser_deps: comp_create_before_ser,
        });

        let actual_actor_ref = self.add_raw_export(actor_entry, actor_payload, true)?;
        let actual_comp_ref = self.add_raw_export(comp_entry, comp_payload, false)?;
        debug_assert_eq!(actual_actor_ref, actor_ref);
        debug_assert_eq!(actual_comp_ref, comp_ref);
        Ok((actual_actor_ref, actual_comp_ref))
    }

    /// Emit an official ACR 0.7 destructible/movable `BC_PhysicsActor_C`
    /// (`/Game/Data/Environments/Common/BC_PhysicsActor`) matching stock `AlsaceS2Munster` and
    /// legacy `WrcgDePanzerplatte.umap`:
    /// - Actor (`bCanBeInCluster = false`, `RootComponent = StaticMeshComponent0`,
    ///   `BlueprintCreatedComponents = [PhysicsActor]`)
    /// - `PhysicsActor` (`PhysicsActorComponent`, `CreationMethod = SimpleConstructionScript`,
    ///   `bNetAddressable = true`, `UCSSerializationIndex = 0`, `RF_NoFlags`)
    /// - `StaticMeshComponent0` (`StaticMesh`, optional `OverrideMaterials`,
    ///   `LDMaxDrawDistance`/`CachedMaxDrawDistance`, `BodyInstance` mass/phys-mat overrides)
    ///
    /// Returns `(actor_export_ref, static_mesh_component_export_ref)` (1-based `FPackageIndex`).
    pub fn add_physics_actor(
        &mut self,
        spec: &PhysicsActorSpec,
        usmap: &Usmap,
    ) -> Result<(i32, i32)> {
        let imp = self.ensure_physics_actor_imports();
        let mesh_imp = self.ensure_asset_import(
            "/Script/Engine",
            "StaticMesh",
            &spec.mesh_package_path,
            &spec.mesh_asset_name,
        );
        let override_mat_imps = self.ensure_material_imports(&spec.override_materials);
        let phys_mat_imp = spec.phys_material.as_ref().map(|(pkg, obj)| {
            self.ensure_asset_import("/Script/Engine", "PhysicalMaterial", pkg, obj)
        });

        let level_ref = (self.persistent_level_export_idx + 1) as i32;
        let actor_ref = (self.header.exports.len() + 1) as i32;
        let phys_ref = (self.header.exports.len() + 2) as i32;
        let smc_ref = (self.header.exports.len() + 3) as i32;

        let actor_payload =
            build_physics_actor_payload(&spec.actor_name, phys_ref, smc_ref, usmap)?;
        let phys_payload = build_physics_actor_comp_payload(usmap)?;
        let smc_payload = build_physics_actor_smc_payload(
            spec,
            mesh_imp,
            &override_mat_imps,
            phys_mat_imp,
            usmap,
        )?;

        let actor_first_dep = self.header.preload_dependencies.len() as i32;
        for dep in [
            phys_ref,
            smc_ref,
            imp.actor_cls,
            imp.actor_tmpl,
            imp.smc_tmpl,
            level_ref,
        ] {
            self.header.preload_dependencies.push(dep);
        }
        let phys_first_dep = self.header.preload_dependencies.len() as i32;
        for dep in [imp.phys_tmpl, imp.phys_cls, actor_ref] {
            self.header.preload_dependencies.push(dep);
        }
        let extra_smc_deps: Vec<i32> = phys_mat_imp.into_iter().collect();
        let (smc_first_dep, smc_cbs) = self.push_component_deps(
            mesh_imp,
            &override_mat_imps,
            &extra_smc_deps,
            imp.smc_cls,
            imp.smc_tmpl,
            actor_ref,
        );

        let mut actor_entry = build_export_entry(ExportEntryParams {
            class_index: imp.actor_cls,
            template_index: imp.actor_tmpl,
            outer_index: level_ref,
            object_name_idx: self.ensure_name(&spec.actor_name),
            object_flags: 0x0000_0008,
            serial_size: actor_payload.len(),
            first_dep: actor_first_dep,
            create_before_ser_deps: 2,
        });
        actor_entry.ser_before_create_deps = 3;
        let phys_entry = build_export_entry(ExportEntryParams {
            class_index: imp.phys_cls,
            template_index: imp.phys_tmpl,
            outer_index: actor_ref,
            object_name_idx: self.ensure_name("PhysicsActor"),
            object_flags: 0x0000_0000,
            serial_size: phys_payload.len(),
            first_dep: phys_first_dep,
            create_before_ser_deps: 0,
        });
        let smc_entry = build_export_entry(ExportEntryParams {
            class_index: imp.smc_cls,
            template_index: imp.smc_tmpl,
            outer_index: actor_ref,
            object_name_idx: self.ensure_name("StaticMeshComponent0"),
            object_flags: 0x0004_0008,
            serial_size: smc_payload.len(),
            first_dep: smc_first_dep,
            create_before_ser_deps: smc_cbs,
        });

        let actual_actor = self.add_raw_export(actor_entry, actor_payload, true)?;
        let actual_phys = self.add_raw_export(phys_entry, phys_payload, false)?;
        let actual_smc = self.add_raw_export(smc_entry, smc_payload, false)?;
        debug_assert_eq!(actual_actor, actor_ref);
        debug_assert_eq!(actual_phys, phys_ref);
        debug_assert_eq!(actual_smc, smc_ref);
        Ok((actual_actor, actual_smc))
    }

    fn ensure_physics_actor_imports(&mut self) -> PhysicsActorImports {
        const BP_PKG: &str = "/Game/Data/Environments/Common/BC_PhysicsActor";
        const BP_CLS: &str = "BC_PhysicsActor_C";

        let engine_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/Engine");
        let acr_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/acr");
        let bp_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, BP_PKG);
        let actor_cls =
            self.ensure_import("/Script/Engine", "BlueprintGeneratedClass", bp_pkg, BP_CLS);
        let actor_tmpl = self.ensure_import(BP_PKG, BP_CLS, bp_pkg, "Default__BC_PhysicsActor_C");
        let phys_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            acr_pkg,
            "PhysicsActorComponent",
        );
        let phys_tmpl = self.ensure_import(
            "/Script/acr",
            "PhysicsActorComponent",
            actor_cls,
            "PhysicsActor_GEN_VARIABLE",
        );
        let smc_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            engine_pkg,
            "StaticMeshComponent",
        );
        let smc_tmpl = self.ensure_import(
            "/Script/CoreUObject",
            "Object",
            actor_tmpl,
            "StaticMeshComponent0",
        );
        PhysicsActorImports {
            actor_cls,
            actor_tmpl,
            phys_cls,
            phys_tmpl,
            smc_cls,
            smc_tmpl,
        }
    }

    /// Emit a hidden, shadowless `StaticMeshActor` backed by a Chaos ground-support slab mesh
    /// (from `static_mesh::build_chaos_support_slabs_mesh`) configured to block `PhysicsBody`
    /// while ignoring `Vehicle`, `Pawn`, `Camera`, and `Destructible` — matching legacy
    /// `BC_WrcgPhysicsSupport_*` collision channels so knocked-down `BC_PhysicsActor_C` props
    /// rest and slide on road/terrain without affecting Kunos DM car physics.
    ///
    /// Returns `(actor_export_ref, static_mesh_component_export_ref)` (1-based `FPackageIndex`).
    pub fn add_hidden_physics_support_actor(
        &mut self,
        actor_name: &str,
        mesh_package_path: &str,
        mesh_asset_name: &str,
        usmap: &Usmap,
    ) -> Result<(i32, i32)> {
        let engine_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/Engine");
        let sma_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            engine_pkg,
            "StaticMeshActor",
        );
        let sma_tmpl = self.ensure_import(
            "/Script/Engine",
            "StaticMeshActor",
            engine_pkg,
            "Default__StaticMeshActor",
        );
        let smc_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            engine_pkg,
            "StaticMeshComponent",
        );
        let smc_tmpl = self.ensure_import(
            "/Script/CoreUObject",
            "Object",
            sma_tmpl,
            "StaticMeshComponent0",
        );
        let mesh_imp = self.ensure_asset_import(
            "/Script/Engine",
            "StaticMesh",
            mesh_package_path,
            mesh_asset_name,
        );

        let actor_name_idx = self.ensure_name(actor_name);
        let comp_name_idx = self.ensure_name("StaticMeshComponent0");
        let level_ref = (self.persistent_level_export_idx + 1) as i32;
        let actor_ref = (self.header.exports.len() + 1) as i32;
        let comp_ref = (self.header.exports.len() + 2) as i32;

        let mut actor_props = BTreeMap::new();
        actor_props.insert("bHidden".to_string(), PropertyValue::Bool(true));
        actor_props.insert(
            "StaticMeshComponent".to_string(),
            PropertyValue::Object(comp_ref),
        );
        actor_props.insert("RootComponent".to_string(), PropertyValue::Object(comp_ref));
        let mut actor_payload = Vec::new();
        write_unversioned_properties(&mut actor_payload, usmap, "StaticMeshActor", &actor_props)?;
        write_cooked_actor_tail(&mut actor_payload, actor_name);

        let comp_payload = self.build_physics_support_smc_payload(mesh_imp, usmap)?;

        let actor_first_dep = self.push_actor_deps(comp_ref, sma_cls, sma_tmpl, level_ref);
        let (comp_first_dep, comp_cbs) =
            self.push_component_deps(mesh_imp, &[], &[], smc_cls, smc_tmpl, actor_ref);

        let actor_entry = build_export_entry(ExportEntryParams {
            class_index: sma_cls,
            template_index: sma_tmpl,
            outer_index: level_ref,
            object_name_idx: actor_name_idx,
            object_flags: 0x0000_0008,
            serial_size: actor_payload.len(),
            first_dep: actor_first_dep,
            create_before_ser_deps: 1,
        });
        let comp_entry = build_export_entry(ExportEntryParams {
            class_index: smc_cls,
            template_index: smc_tmpl,
            outer_index: actor_ref,
            object_name_idx: comp_name_idx,
            object_flags: 0x0004_0008,
            serial_size: comp_payload.len(),
            first_dep: comp_first_dep,
            create_before_ser_deps: comp_cbs,
        });

        let actual_actor = self.add_raw_export(actor_entry, actor_payload, true)?;
        let actual_comp = self.add_raw_export(comp_entry, comp_payload, false)?;
        debug_assert_eq!(actual_actor, actor_ref);
        debug_assert_eq!(actual_comp, comp_ref);
        Ok((actual_actor, actual_comp))
    }

    /// Read the Z coordinate (`cm`) of the donor spine's kept `AcrTargetPoint` (`"LimboTargetPoint"`).
    #[must_use]
    pub fn find_limbo_target_point_z_cm(&self, usmap: &Usmap) -> Option<f64> {
        let actors = self.level_actors().ok()?;
        for actor_ref in actors {
            if actor_ref <= 0 {
                continue;
            }
            let actor_idx = (actor_ref - 1) as usize;
            let exp = self.header.exports.get(actor_idx)?;
            let cls = resolve_import_name(&self.header, exp.class_index)?;
            if cls != "AcrTargetPoint" {
                continue;
            }
            let comp_idx = self.find_actor_root_component_idx(actor_ref, cls, usmap)?;
            let comp_exp = self.header.exports.get(comp_idx)?;
            let comp_cls = resolve_import_name(&self.header, comp_exp.class_index)?;
            let payload = self.exports_data.get(comp_idx)?;
            let mut pos = 0usize;
            if let Ok(props) = read_unversioned_properties(payload, &mut pos, usmap, comp_cls)
                && let Some(PropertyValue::Vector3(loc)) = props.get("RelativeLocation")
            {
                return Some(loc[2]);
            }
        }
        None
    }

    /// Resolve the `SM_LimboPlane` world Z (`cm`) from the donor `AcrTargetPoint` (`-300 cm`),
    /// falling back to [`DEFAULT_LIMBO_PLANE_Z_CM`]. Shared by both the `PersistentLevel` actor
    /// and the `DA_*BakedData` collision quad so their elevations always match.
    #[must_use]
    pub fn resolve_limbo_plane_z_cm(&self, usmap: &Usmap) -> f64 {
        self.find_limbo_target_point_z_cm(usmap)
            .map_or(DEFAULT_LIMBO_PLANE_Z_CM, |z| {
                z - LIMBO_PLANE_BELOW_TARGET_CM
            })
    }

    /// Emit stock ACR 0.7's `SM_LimboPlane` staging floor (`DontCullCollider`, `PM_SurfaceConcrete`,
    /// `ComponentTags = ["Limbo"]`) directly into `PersistentLevel`, mirroring `LimboLevel.umap`
    /// verbatim.
    ///
    /// Official stage levels place `SM_LimboPlane` inside a World Partition cell `300 cm` below
    /// `AcrTargetPoint` (`-200_000 cm` in `WalesS4HafrenSouth`, `-100_000 cm` in `SwedenS1Vargasen`);
    /// stripping donor WP cells removes it and strands spawned cars in 1g free-fall during
    /// `dmphysics` stabilization. Idempotent if `SM_LimboPlane` is already present.
    pub fn add_limbo_plane_actor(&mut self, usmap: &Usmap) -> Result<(i32, i32)> {
        if let Some((actor_ref, comp_ref)) = self.find_existing_limbo_plane_actor() {
            return Ok((actor_ref, comp_ref));
        }
        let z_cm = self.resolve_limbo_plane_z_cm(usmap);

        let engine_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/Engine");
        let sma_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            engine_pkg,
            "StaticMeshActor",
        );
        let sma_tmpl = self.ensure_import(
            "/Script/Engine",
            "StaticMeshActor",
            engine_pkg,
            "Default__StaticMeshActor",
        );
        let smc_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            engine_pkg,
            "StaticMeshComponent",
        );
        let smc_tmpl = self.ensure_import(
            "/Script/Engine",
            "StaticMeshComponent",
            sma_tmpl,
            "StaticMeshComponent0",
        );
        let mesh_imp = self.ensure_asset_import(
            "/Script/Engine",
            "StaticMesh",
            LIMBO_PLANE_MESH_PKG,
            LIMBO_PLANE_MESH_NAME,
        );
        let phys_mat_imp = self.ensure_asset_import(
            "/Script/dmphysics",
            "DMPhysicalMaterial",
            LIMBO_PLANE_PHYSMAT_PKG,
            LIMBO_PLANE_PHYSMAT_NAME,
        );

        let dont_cull_idx = self.ensure_name("DontCullCollider");
        let limbo_tag_idx = self.ensure_name("Limbo");
        let actor_name_idx = self.ensure_name(LIMBO_PLANE_ACTOR_NAME);
        let comp_name_idx = self.ensure_name("StaticMeshComponent0");
        let level_ref = (self.persistent_level_export_idx + 1) as i32;
        let actor_ref = (self.header.exports.len() + 1) as i32;
        let comp_ref = (self.header.exports.len() + 2) as i32;

        let (actor_payload, comp_payload) = build_limbo_plane_payloads(
            comp_ref,
            mesh_imp,
            phys_mat_imp,
            dont_cull_idx,
            limbo_tag_idx,
            z_cm,
            usmap,
        )?;

        let actor_first_dep = self.push_actor_deps(comp_ref, sma_cls, sma_tmpl, level_ref);
        let (comp_first_dep, comp_cbs) =
            self.push_component_deps(mesh_imp, &[], &[phys_mat_imp], smc_cls, smc_tmpl, actor_ref);

        let actor_entry = build_export_entry(ExportEntryParams {
            class_index: sma_cls,
            template_index: sma_tmpl,
            outer_index: level_ref,
            object_name_idx: actor_name_idx,
            object_flags: 0x0000_0008,
            serial_size: actor_payload.len(),
            first_dep: actor_first_dep,
            create_before_ser_deps: 1,
        });
        let comp_entry = build_export_entry(ExportEntryParams {
            class_index: smc_cls,
            template_index: smc_tmpl,
            outer_index: actor_ref,
            object_name_idx: comp_name_idx,
            object_flags: 0x0004_0008,
            serial_size: comp_payload.len(),
            first_dep: comp_first_dep,
            create_before_ser_deps: comp_cbs,
        });

        let actual_actor = self.add_raw_export(actor_entry, actor_payload, true)?;
        let actual_comp = self.add_raw_export(comp_entry, comp_payload, false)?;
        debug_assert_eq!(actual_actor, actor_ref);
        debug_assert_eq!(actual_comp, comp_ref);
        Ok((actual_actor, actual_comp))
    }

    fn find_existing_limbo_plane_actor(&self) -> Option<(i32, i32)> {
        for actor_ref in self.level_actors().ok()? {
            if actor_ref <= 0 {
                continue;
            }
            let exp = self.header.exports.get((actor_ref - 1) as usize)?;
            let name = self.header.names.get(exp.object_name.0 as usize)?;
            if name != LIMBO_PLANE_ACTOR_NAME {
                continue;
            }
            let comp_ref = self
                .header
                .exports
                .iter()
                .enumerate()
                .find(|(_, c)| c.outer_index == actor_ref)
                .map_or(0, |(idx, _)| (idx + 1) as i32);
            return Some((actor_ref, comp_ref));
        }
        None
    }

    fn build_physics_support_smc_payload(
        &mut self,
        mesh_imp: i32,
        usmap: &Usmap,
    ) -> Result<Vec<u8>> {
        let custom_idx = self.ensure_name("Custom");
        let obj_world_static = usmap
            .enum_value("ECollisionChannel", "ECC_WorldStatic")
            .unwrap_or(0) as u8;
        let col_qp = usmap
            .enum_value("ECollisionEnabled", "QueryAndPhysics")
            .unwrap_or(3) as u8;
        let resp_ignore = usmap
            .enum_value("ECollisionResponse", "ECR_Ignore")
            .unwrap_or(0) as u8;
        let resp_block = usmap
            .enum_value("ECollisionResponse", "ECR_Block")
            .unwrap_or(2) as u8;
        let mobility_static = usmap
            .enum_value("EComponentMobility", "Static")
            .unwrap_or(0) as u8;

        let channel_rules = [
            ("WorldStatic", resp_block),
            ("WorldDynamic", resp_block),
            ("Pawn", resp_ignore),
            ("Visibility", resp_block),
            ("Camera", resp_ignore),
            ("PhysicsBody", resp_block),
            ("Vehicle", resp_ignore),
            ("Destructible", resp_ignore),
        ];
        let resp_array: Vec<PropertyValue> = channel_rules
            .into_iter()
            .map(|(ch_name, resp)| {
                let ch_idx = self.ensure_name(ch_name);
                let mut ch_fields = BTreeMap::new();
                ch_fields.insert(
                    "Channel".to_string(),
                    PropertyValue::Name {
                        index: ch_idx,
                        number: 0,
                    },
                );
                ch_fields.insert("Response".to_string(), PropertyValue::Byte(resp));
                PropertyValue::Struct {
                    struct_type: "ResponseChannel".to_string(),
                    fields: ch_fields,
                }
            })
            .collect();
        let mut resp_struct = BTreeMap::new();
        resp_struct.insert(
            "ResponseArray".to_string(),
            PropertyValue::Array(resp_array),
        );

        let mut body_fields = BTreeMap::new();
        body_fields.insert(
            "ObjectType".to_string(),
            PropertyValue::Byte(obj_world_static),
        );
        body_fields.insert("CollisionEnabled".to_string(), PropertyValue::Byte(col_qp));
        body_fields.insert(
            "CollisionProfileName".to_string(),
            PropertyValue::Name {
                index: custom_idx,
                number: 0,
            },
        );
        body_fields.insert(
            "CollisionResponses".to_string(),
            PropertyValue::Struct {
                struct_type: "CollisionResponse".to_string(),
                fields: resp_struct,
            },
        );
        body_fields.insert("bSimulatePhysics".to_string(), PropertyValue::Bool(false));

        let mut comp_props = BTreeMap::new();
        comp_props.insert("StaticMesh".to_string(), PropertyValue::Object(mesh_imp));
        comp_props.insert("bHiddenInGame".to_string(), PropertyValue::Bool(true));
        comp_props.insert("CastShadow".to_string(), PropertyValue::Bool(false));
        comp_props.insert("bCastDynamicShadow".to_string(), PropertyValue::Bool(false));
        comp_props.insert("bCastStaticShadow".to_string(), PropertyValue::Bool(false));
        comp_props.insert("bReceivesDecals".to_string(), PropertyValue::Bool(false));
        comp_props.insert(
            "bGenerateOverlapEvents".to_string(),
            PropertyValue::Bool(false),
        );
        comp_props.insert("Mobility".to_string(), PropertyValue::Byte(mobility_static));
        comp_props.insert(
            "BodyInstance".to_string(),
            PropertyValue::Struct {
                struct_type: "BodyInstance".to_string(),
                fields: body_fields,
            },
        );

        let mut comp_payload = Vec::new();
        write_unversioned_properties(&mut comp_payload, usmap, "StaticMeshComponent", &comp_props)?;
        for word in [0i32, 0, 0, 1, 0] {
            comp_payload.extend_from_slice(&word.to_le_bytes());
        }
        Ok(comp_payload)
    }

    /// Add an `Actor` + `HierarchicalInstancedStaticMeshComponent` (HISM) pair using raw HISM
    /// binary `Extras` bytes from `acr-builder::hism`, and register the actor in `PersistentLevel`.
    /// Returns `(actor_export_ref, hism_component_export_ref)` (1-based `FPackageIndex`).
    pub fn add_hism_actor(&mut self, spec: &HismActorSpec, usmap: &Usmap) -> Result<(i32, i32)> {
        let engine_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/Engine");
        let actor_cls = self.ensure_import("/Script/CoreUObject", "Class", engine_pkg, "Actor");
        let actor_tmpl =
            self.ensure_import("/Script/Engine", "Actor", engine_pkg, "Default__Actor");
        let hism_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            engine_pkg,
            "HierarchicalInstancedStaticMeshComponent",
        );
        let hism_tmpl = self.ensure_import(
            "/Script/Engine",
            "HierarchicalInstancedStaticMeshComponent",
            engine_pkg,
            "Default__HierarchicalInstancedStaticMeshComponent",
        );

        let mesh_imp = self.ensure_asset_import(
            "/Script/Engine",
            "StaticMesh",
            &spec.mesh_package_path,
            &spec.mesh_asset_name,
        );
        let override_mat_imps = self.ensure_material_imports(&spec.override_materials);

        let actor_name_idx = self.ensure_name(&spec.actor_name);
        let comp_name_idx = self.ensure_name(&spec.component_name);
        let collision_names = if spec.render_flags.collision == HismCollisionMode::NoCollision {
            Some(HismCollisionNames {
                no_collision: self.ensure_name("NoCollision"),
                visibility: self.ensure_name("Visibility"),
                camera: self.ensure_name("Camera"),
            })
        } else {
            None
        };
        let level_ref = (self.persistent_level_export_idx + 1) as i32;
        let actor_ref = (self.header.exports.len() + 1) as i32;
        let comp_ref = (self.header.exports.len() + 2) as i32;

        let mut actor_props = BTreeMap::new();
        actor_props.insert("RootComponent".to_string(), PropertyValue::Object(comp_ref));
        actor_props.insert(
            "InstanceComponents".to_string(),
            PropertyValue::Array(vec![PropertyValue::Object(comp_ref)]),
        );
        let mut actor_payload = Vec::new();
        write_unversioned_properties(&mut actor_payload, usmap, "Actor", &actor_props)?;
        write_cooked_actor_tail(&mut actor_payload, &spec.actor_name);

        let hism_payload = build_hism_component_payload(
            spec,
            mesh_imp,
            &override_mat_imps,
            collision_names,
            usmap,
        )?;

        let actor_first_dep = self.push_actor_deps(comp_ref, actor_cls, actor_tmpl, level_ref);
        let (comp_first_dep, comp_create_before_ser) = self.push_component_deps(
            mesh_imp,
            &override_mat_imps,
            &[],
            hism_cls,
            hism_tmpl,
            actor_ref,
        );

        let actor_entry = build_export_entry(ExportEntryParams {
            class_index: actor_cls,
            template_index: actor_tmpl,
            outer_index: level_ref,
            object_name_idx: actor_name_idx,
            object_flags: 0x0000_0008,
            serial_size: actor_payload.len(),
            first_dep: actor_first_dep,
            create_before_ser_deps: 1,
        });
        let comp_entry = build_export_entry(ExportEntryParams {
            class_index: hism_cls,
            template_index: hism_tmpl,
            outer_index: actor_ref,
            object_name_idx: comp_name_idx,
            object_flags: 0x0000_0008,
            serial_size: hism_payload.len(),
            first_dep: comp_first_dep,
            create_before_ser_deps: comp_create_before_ser,
        });

        let actual_actor_ref = self.add_raw_export(actor_entry, actor_payload, true)?;
        let actual_comp_ref = self.add_raw_export(comp_entry, hism_payload, false)?;
        debug_assert_eq!(actual_actor_ref, actor_ref);
        debug_assert_eq!(actual_comp_ref, comp_ref);
        Ok((actual_actor_ref, actual_comp_ref))
    }

    /// Add a generic `Actor` + root component pair (used by World Partition for
    /// `RuntimeVirtualTextureVolume`, `BoxReflectionCapture`, `WorldPartitionHLOD`, `BC_DMSky_*`,
    /// `WeatherOcclusionVolume`, and Gameplay sublevel actors).
    /// Returns `(actor_export_ref, component_export_ref)` (1-based `FPackageIndex`).
    pub fn add_generic_actor(
        &mut self,
        spec: &GenericActorSpec,
        usmap: &Usmap,
    ) -> Result<(i32, i32)> {
        let is_blueprint =
            spec.actor_class_name.ends_with("_C") || spec.actor_class_package.starts_with("/Game/");
        let (cls_pkg, cls_type) = if is_blueprint {
            ("/Script/Engine", "BlueprintGeneratedClass")
        } else {
            ("/Script/CoreUObject", "Class")
        };
        let actor_pkg = self.ensure_import(
            "/Script/CoreUObject",
            "Package",
            0,
            &spec.actor_class_package,
        );
        let actor_cls = self.ensure_import(cls_pkg, cls_type, actor_pkg, &spec.actor_class_name);
        let actor_tmpl = self.ensure_import(
            &spec.actor_class_package,
            &spec.actor_class_name,
            actor_pkg,
            &format!("Default__{}", spec.actor_class_name),
        );

        let comp_pkg = self.ensure_import(
            "/Script/CoreUObject",
            "Package",
            0,
            &spec.component_class_package,
        );
        let comp_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            comp_pkg,
            &spec.component_class_name,
        );
        let is_native_dso = !is_blueprint && spec.actor_class_name != "Actor";
        let (comp_tmpl, comp_flags) = if is_native_dso {
            (
                self.ensure_import(
                    "/Script/CoreUObject",
                    "Object",
                    actor_tmpl,
                    &spec.component_name,
                ),
                0x0004_0008, // RF_DefaultSubObject | RF_Transactional
            )
        } else {
            (
                self.ensure_import(
                    &spec.component_class_package,
                    &spec.component_class_name,
                    comp_pkg,
                    &format!("Default__{}", spec.component_class_name),
                ),
                0x0000_0008, // RF_Transactional
            )
        };

        let actor_name_idx = self.ensure_name(&spec.actor_name);
        let comp_name_idx = self.ensure_name(&spec.component_name);
        let level_ref = (self.persistent_level_export_idx + 1) as i32;
        let actor_ref = (self.header.exports.len() + 1) as i32;
        let comp_ref = (self.header.exports.len() + 2) as i32;

        let (actor_payload, comp_payload) = build_generic_actor_payloads(spec, comp_ref, usmap)?;

        let actor_first_dep = self.push_actor_deps(comp_ref, actor_cls, actor_tmpl, level_ref);
        let comp_first_dep = self.header.preload_dependencies.len() as i32;
        for &dep in &spec.extra_component_deps {
            self.header.preload_dependencies.push(dep);
        }
        self.header.preload_dependencies.push(comp_cls);
        self.header.preload_dependencies.push(comp_tmpl);
        self.header.preload_dependencies.push(actor_ref);

        let actor_entry = build_export_entry(ExportEntryParams {
            class_index: actor_cls,
            template_index: actor_tmpl,
            outer_index: level_ref,
            object_name_idx: actor_name_idx,
            object_flags: 0x0000_0008,
            serial_size: actor_payload.len(),
            first_dep: actor_first_dep,
            create_before_ser_deps: 1,
        });
        let comp_entry = build_export_entry(ExportEntryParams {
            class_index: comp_cls,
            template_index: comp_tmpl,
            outer_index: actor_ref,
            object_name_idx: comp_name_idx,
            object_flags: comp_flags,
            serial_size: comp_payload.len(),
            first_dep: comp_first_dep,
            create_before_ser_deps: spec.extra_component_deps.len() as i32,
        });

        let actual_actor_ref = self.add_raw_export(actor_entry, actor_payload, true)?;
        let actual_comp_ref = self.add_raw_export(comp_entry, comp_payload, false)?;
        debug_assert_eq!(actual_actor_ref, actor_ref);
        debug_assert_eq!(actual_comp_ref, comp_ref);
        Ok((actual_actor_ref, actual_comp_ref))
    }

    fn ensure_material_imports(&mut self, materials: &[(String, String)]) -> Vec<PropertyValue> {
        let mut out = Vec::with_capacity(materials.len());
        for (mpkg, mobj) in materials {
            if mpkg.is_empty() || mobj.is_empty() {
                // Null element preserves the StaticMesh's default material at that slot index.
                out.push(PropertyValue::Object(0));
            } else {
                let mimp = self.ensure_asset_import(
                    "/Script/Engine",
                    "MaterialInstanceConstant",
                    mpkg,
                    mobj,
                );
                out.push(PropertyValue::Object(mimp));
            }
        }
        out
    }

    fn push_actor_deps(
        &mut self,
        comp_ref: i32,
        actor_cls: i32,
        actor_tmpl: i32,
        level_ref: i32,
    ) -> i32 {
        let first_dep = self.header.preload_dependencies.len() as i32;
        self.header.preload_dependencies.push(comp_ref);
        self.header.preload_dependencies.push(actor_cls);
        self.header.preload_dependencies.push(actor_tmpl);
        self.header.preload_dependencies.push(level_ref);
        first_dep
    }

    fn push_component_deps(
        &mut self,
        mesh_imp: i32,
        override_mat_imps: &[PropertyValue],
        extra_imps: &[i32],
        comp_cls: i32,
        comp_tmpl: i32,
        actor_ref: i32,
    ) -> (i32, i32) {
        let first_dep = self.header.preload_dependencies.len() as i32;
        self.header.preload_dependencies.push(mesh_imp);
        let mut create_before_ser = 1i32;
        for m in override_mat_imps {
            if let PropertyValue::Object(mimp) = m {
                self.header.preload_dependencies.push(*mimp);
                create_before_ser += 1;
            }
        }
        for &imp in extra_imps {
            self.header.preload_dependencies.push(imp);
            create_before_ser += 1;
        }
        self.header.preload_dependencies.push(comp_cls);
        self.header.preload_dependencies.push(comp_tmpl);
        self.header.preload_dependencies.push(actor_ref);
        (first_dep, create_before_ser)
    }

    /// Serialize the composed level into valid UE 5.6 `.umap` + `.uexp` binaries.
    pub fn to_bytes(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        if self.header.exports.len() != self.exports_data.len() {
            bail!(
                "Export table ({}) and payload vec ({}) length mismatch",
                self.header.exports.len(),
                self.exports_data.len()
            );
        }
        let mut header = self.header.clone();
        if !self.added_level_actors.is_empty() {
            append_persistent_level_preload_deps(
                &mut header,
                self.persistent_level_export_idx,
                &self.added_level_actors,
            );
        }
        let total_uexp_payload: usize = self.exports_data.iter().map(Vec::len).sum();
        let mut uexp = Vec::with_capacity(total_uexp_payload + 4);
        for (exp, payload) in header.exports.iter_mut().zip(self.exports_data.iter()) {
            exp.serial_size = payload.len() as i64;
            uexp.extend_from_slice(payload);
        }
        uexp.extend_from_slice(&PACKAGE_TAG.to_le_bytes());

        let umap = header.serialize(uexp.len());
        Ok((umap, uexp))
    }

    /// Write `.umap` and sibling `.uexp` to disk.
    pub fn write_to_files(&self, out_umap: &Path) -> Result<()> {
        let (umap, uexp) = self.to_bytes()?;
        if let Some(parent) = out_umap.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_umap, &umap)?;
        fs::write(out_umap.with_extension("uexp"), &uexp)?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct CrowdSpawnerImports {
    actor_cls: i32,
    actor_tmpl: i32,
    anim_cls: i32,
    anim_tmpl: i32,
    spawner_cls: i32,
    spawner_tmpl: i32,
    runtime_cls: i32,
    runtime_tmpl: i32,
    root_cls: i32,
    root_tmpl: i32,
}

#[derive(Clone, Copy)]
struct ExportEntryParams {
    class_index: i32,
    template_index: i32,
    outer_index: i32,
    object_name_idx: i32,
    object_flags: u32,
    serial_size: usize,
    first_dep: i32,
    create_before_ser_deps: i32,
}

fn build_export_entry(params: ExportEntryParams) -> FullExportEntry {
    FullExportEntry {
        class_index: params.class_index,
        super_index: 0,
        template_index: params.template_index,
        outer_index: params.outer_index,
        object_name: (params.object_name_idx, 0),
        object_flags: params.object_flags,
        serial_size: params.serial_size as i64,
        serial_offset: 0,
        b_forced_export: 0,
        b_not_for_client: 0,
        b_not_for_server: 0,
        b_is_inherited_instance: 0,
        package_flags: 0,
        b_not_always_loaded_for_editor_game: 0,
        b_is_asset: 0,
        b_generate_public_hash: 0,
        first_export_dependency: params.first_dep,
        ser_before_ser_deps: 0,
        create_before_ser_deps: params.create_before_ser_deps,
        ser_before_create_deps: 2,
        create_before_create_deps: 1,
    }
}

/// Require an exact `.usmap` schema entry before serializing unversioned properties.
///
/// Falling back to `"Actor"` / `"SceneComponent"` on a subclass shifts slot indices and causes
/// fatal `FAsyncArchive::Serialize` stream-desync crashes in UE 5.6!
pub(crate) fn require_usmap_schema<'a>(usmap: &Usmap, class_name: &'a str) -> Result<&'a str> {
    if usmap.get_schema(class_name).is_none() || usmap.flattened_properties(class_name).is_empty() {
        bail!(
            "Missing or empty .usmap schema '{class_name}' — refusing parent-class fallback to prevent unversioned property stream desync"
        );
    }
    Ok(class_name)
}

fn build_generic_actor_payloads(
    spec: &GenericActorSpec,
    comp_ref: i32,
    usmap: &Usmap,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let actor_schema = require_usmap_schema(usmap, &spec.actor_class_name)?;
    let mut actor_props = spec.actor_properties.clone();
    actor_props.insert("RootComponent".to_string(), PropertyValue::Object(comp_ref));
    let actor_props = filter_schema_props(usmap, actor_schema, &actor_props);
    let mut actor_payload = Vec::new();
    write_unversioned_properties(&mut actor_payload, usmap, actor_schema, &actor_props)?;
    write_cooked_actor_tail(&mut actor_payload, &spec.actor_name);

    let comp_schema = require_usmap_schema(usmap, &spec.component_class_name)?;
    let mut comp_props = spec.component_properties.clone();
    if vec3_ne(spec.location, [0.0, 0.0, 0.0]) {
        comp_props.insert(
            "RelativeLocation".to_string(),
            PropertyValue::Vector3(spec.location),
        );
    }
    if vec3_ne(spec.rotation, [0.0, 0.0, 0.0]) {
        comp_props.insert(
            "RelativeRotation".to_string(),
            PropertyValue::Rotator(spec.rotation),
        );
    }
    if vec3_ne(spec.scale, [1.0, 1.0, 1.0]) {
        comp_props.insert(
            "RelativeScale3D".to_string(),
            PropertyValue::Vector3(spec.scale),
        );
    }
    let comp_props = filter_schema_props(usmap, comp_schema, &comp_props);
    let mut comp_payload = Vec::new();
    write_unversioned_properties(&mut comp_payload, usmap, comp_schema, &comp_props)?;
    comp_payload.extend_from_slice(&0i32.to_le_bytes());
    comp_payload.extend_from_slice(&0i32.to_le_bytes());
    Ok((actor_payload, comp_payload))
}

fn vec3_ne(a: [f64; 3], b: [f64; 3]) -> bool {
    a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-9)
}

pub(crate) fn filter_schema_props(
    usmap: &Usmap,
    schema_name: &str,
    props: &BTreeMap<String, PropertyValue>,
) -> BTreeMap<String, PropertyValue> {
    let schema_props = usmap.flattened_properties(schema_name);
    let mut out = BTreeMap::new();
    for (name, arr_idx, prop_type) in &schema_props {
        let key = if *arr_idx == 0 {
            name.clone()
        } else {
            format!("{name}[{arr_idx}]")
        };
        if let Some(val) = props.get(&key) {
            let mut probe = Vec::new();
            let mut single = BTreeMap::new();
            single.insert(key.clone(), val.clone());
            // Verify value matches the .usmap slot's binary type before emitting
            let _ = prop_type;
            if write_unversioned_properties(&mut probe, usmap, schema_name, &single).is_ok() {
                out.insert(key, val.clone());
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
struct PhysicsActorImports {
    actor_cls: i32,
    actor_tmpl: i32,
    phys_cls: i32,
    phys_tmpl: i32,
    smc_cls: i32,
    smc_tmpl: i32,
}

fn build_physics_actor_payload(
    actor_name: &str,
    phys_ref: i32,
    smc_ref: i32,
    usmap: &Usmap,
) -> Result<Vec<u8>> {
    let actor_schema = require_usmap_schema(usmap, "BC_PhysicsActor_C")?;
    let mut actor_props = BTreeMap::new();
    actor_props.insert("PhysicsActor".to_string(), PropertyValue::Object(phys_ref));
    actor_props.insert(
        "StaticMeshComponent".to_string(),
        PropertyValue::Object(smc_ref),
    );
    actor_props.insert("bCanBeInCluster".to_string(), PropertyValue::Bool(false));
    actor_props.insert("RootComponent".to_string(), PropertyValue::Object(smc_ref));
    actor_props.insert(
        "BlueprintCreatedComponents".to_string(),
        PropertyValue::Array(vec![PropertyValue::Object(phys_ref)]),
    );
    let actor_props = filter_schema_props(usmap, actor_schema, &actor_props);
    let mut actor_payload = Vec::new();
    write_unversioned_properties(&mut actor_payload, usmap, actor_schema, &actor_props)?;
    write_cooked_actor_tail(&mut actor_payload, actor_name);
    Ok(actor_payload)
}

fn build_physics_actor_comp_payload(usmap: &Usmap) -> Result<Vec<u8>> {
    let phys_schema = require_usmap_schema(usmap, "PhysicsActorComponent")?;
    let creation_scs = usmap
        .enum_value("EComponentCreationMethod", "SimpleConstructionScript")
        .unwrap_or(1) as u8;
    let mut phys_props = BTreeMap::new();
    phys_props.insert("UCSSerializationIndex".to_string(), PropertyValue::Int32(0));
    phys_props.insert("bNetAddressable".to_string(), PropertyValue::Bool(true));
    phys_props.insert(
        "CreationMethod".to_string(),
        PropertyValue::Byte(creation_scs),
    );
    let phys_props = filter_schema_props(usmap, phys_schema, &phys_props);
    let mut phys_payload = Vec::new();
    write_unversioned_properties(&mut phys_payload, usmap, phys_schema, &phys_props)?;
    phys_payload.extend_from_slice(&0i32.to_le_bytes());
    phys_payload.extend_from_slice(&0i32.to_le_bytes());
    Ok(phys_payload)
}

fn build_physics_actor_smc_payload(
    spec: &PhysicsActorSpec,
    mesh_imp: i32,
    override_mat_imps: &[PropertyValue],
    phys_mat_imp: Option<i32>,
    usmap: &Usmap,
) -> Result<Vec<u8>> {
    const DEFAULT_MAX_ANGULAR_VELOCITY: f32 = 3_599.999_8;
    let mut comp_props = BTreeMap::new();
    comp_props.insert("StaticMesh".to_string(), PropertyValue::Object(mesh_imp));
    if !override_mat_imps.is_empty() {
        comp_props.insert(
            "OverrideMaterials".to_string(),
            PropertyValue::Array(override_mat_imps.to_vec()),
        );
    }
    if spec.max_draw_distance > 0.0 {
        comp_props.insert(
            "LDMaxDrawDistance".to_string(),
            PropertyValue::Float(spec.max_draw_distance),
        );
        comp_props.insert(
            "CachedMaxDrawDistance".to_string(),
            PropertyValue::Float(spec.max_draw_distance),
        );
    }
    if !spec.receives_decals {
        comp_props.insert("bReceivesDecals".to_string(), PropertyValue::Bool(false));
    }
    let mut body_fields = BTreeMap::new();
    body_fields.insert(
        "MaxAngularVelocity".to_string(),
        PropertyValue::Float(DEFAULT_MAX_ANGULAR_VELOCITY),
    );
    if let Some(mass_kg) = spec.mass_kg_override {
        body_fields.insert("bOverrideMass".to_string(), PropertyValue::Bool(true));
        body_fields.insert(
            "MassInKgOverride".to_string(),
            PropertyValue::Float(mass_kg),
        );
    }
    if let Some(pm_imp) = phys_mat_imp {
        body_fields.insert(
            "PhysMaterialOverride".to_string(),
            PropertyValue::Object(pm_imp),
        );
    }
    comp_props.insert(
        "BodyInstance".to_string(),
        PropertyValue::Struct {
            struct_type: "BodyInstance".to_string(),
            fields: body_fields,
        },
    );
    if vec3_ne(spec.location, [0.0, 0.0, 0.0]) {
        comp_props.insert(
            "RelativeLocation".to_string(),
            PropertyValue::Vector3(spec.location),
        );
    }
    if vec3_ne(spec.rotation, [0.0, 0.0, 0.0]) {
        comp_props.insert(
            "RelativeRotation".to_string(),
            PropertyValue::Rotator(spec.rotation),
        );
    }
    if vec3_ne(spec.scale, [1.0, 1.0, 1.0]) {
        comp_props.insert(
            "RelativeScale3D".to_string(),
            PropertyValue::Vector3(spec.scale),
        );
    }

    let mut comp_payload = Vec::new();
    write_unversioned_properties(&mut comp_payload, usmap, "StaticMeshComponent", &comp_props)?;
    for word in [0i32, 0, 0, 1, 0] {
        comp_payload.extend_from_slice(&word.to_le_bytes());
    }
    Ok(comp_payload)
}

fn build_limbo_plane_payloads(
    comp_ref: i32,
    mesh_imp: i32,
    phys_mat_imp: i32,
    dont_cull_idx: i32,
    limbo_tag_idx: i32,
    z_cm: f64,
    usmap: &Usmap,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut actor_props = BTreeMap::new();
    actor_props.insert(
        "StaticMeshComponent".to_string(),
        PropertyValue::Object(comp_ref),
    );
    actor_props.insert("RootComponent".to_string(), PropertyValue::Object(comp_ref));
    actor_props.insert(
        "Tags".to_string(),
        PropertyValue::Array(vec![PropertyValue::Name {
            index: dont_cull_idx,
            number: 0,
        }]),
    );
    let mut actor_payload = Vec::new();
    write_unversioned_properties(&mut actor_payload, usmap, "StaticMeshActor", &actor_props)?;
    write_cooked_actor_tail(&mut actor_payload, LIMBO_PLANE_ACTOR_NAME);

    let mut body_fields = BTreeMap::new();
    body_fields.insert(
        "PhysMaterialOverride".to_string(),
        PropertyValue::Object(phys_mat_imp),
    );
    let mut comp_props = BTreeMap::new();
    comp_props.insert("StaticMesh".to_string(), PropertyValue::Object(mesh_imp));
    comp_props.insert(
        "BodyInstance".to_string(),
        PropertyValue::Struct {
            struct_type: "BodyInstance".to_string(),
            fields: body_fields,
        },
    );
    comp_props.insert(
        "RelativeLocation".to_string(),
        PropertyValue::Vector3([0.0, 0.0, z_cm]),
    );
    comp_props.insert(
        "ComponentTags".to_string(),
        PropertyValue::Array(vec![PropertyValue::Name {
            index: limbo_tag_idx,
            number: 0,
        }]),
    );
    let mut comp_payload = Vec::new();
    write_unversioned_properties(&mut comp_payload, usmap, "StaticMeshComponent", &comp_props)?;
    for word in [0i32, 0, 0, 1, 0] {
        comp_payload.extend_from_slice(&word.to_le_bytes());
    }
    Ok((actor_payload, comp_payload))
}

fn build_static_mesh_component_payload(
    spec: &StaticMeshActorSpec,
    mesh_imp: i32,
    override_mat_imps: &[PropertyValue],
    rvt_imps: &[i32],
    no_collision_name: Option<i32>,
    usmap: &Usmap,
) -> Result<Vec<u8>> {
    let mut comp_props = BTreeMap::new();
    comp_props.insert("StaticMesh".to_string(), PropertyValue::Object(mesh_imp));
    if !override_mat_imps.is_empty() {
        comp_props.insert(
            "OverrideMaterials".to_string(),
            PropertyValue::Array(override_mat_imps.to_vec()),
        );
    }
    if !rvt_imps.is_empty() {
        comp_props.insert(
            "RuntimeVirtualTextures".to_string(),
            PropertyValue::Array(
                rvt_imps
                    .iter()
                    .copied()
                    .map(PropertyValue::Object)
                    .collect(),
            ),
        );
    }
    if let Some(pass_name) = spec.rvt_render_pass_type {
        let pass = usmap
            .enum_value("ERuntimeVirtualTextureMainPassType", pass_name)
            .unwrap_or(0) as u8;
        comp_props.insert(
            "VirtualTextureRenderPassType".to_string(),
            PropertyValue::Byte(pass),
        );
    }
    if spec.max_draw_distance > 0.0 {
        comp_props.insert(
            "LDMaxDrawDistance".to_string(),
            PropertyValue::Float(spec.max_draw_distance),
        );
        comp_props.insert(
            "CachedMaxDrawDistance".to_string(),
            PropertyValue::Float(spec.max_draw_distance),
        );
    }
    if !spec.cast_shadow {
        comp_props.insert("CastShadow".to_string(), PropertyValue::Bool(false));
        comp_props.insert("bCastDynamicShadow".to_string(), PropertyValue::Bool(false));
        comp_props.insert("bCastStaticShadow".to_string(), PropertyValue::Bool(false));
    }
    if !spec.receives_decals {
        comp_props.insert("bReceivesDecals".to_string(), PropertyValue::Bool(false));
    }
    if let Some(no_col_idx) = no_collision_name {
        let col_none = usmap
            .enum_value("ECollisionEnabled", "NoCollision")
            .unwrap_or(0) as u8;
        let mut body_fields = BTreeMap::new();
        body_fields.insert(
            "CollisionEnabled".to_string(),
            PropertyValue::Byte(col_none),
        );
        body_fields.insert(
            "CollisionProfileName".to_string(),
            PropertyValue::Name {
                index: no_col_idx,
                number: 0,
            },
        );
        comp_props.insert(
            "BodyInstance".to_string(),
            PropertyValue::Struct {
                struct_type: "BodyInstance".to_string(),
                fields: body_fields,
            },
        );
    }
    if vec3_ne(spec.location, [0.0, 0.0, 0.0]) {
        comp_props.insert(
            "RelativeLocation".to_string(),
            PropertyValue::Vector3(spec.location),
        );
    }
    if vec3_ne(spec.rotation, [0.0, 0.0, 0.0]) {
        comp_props.insert(
            "RelativeRotation".to_string(),
            PropertyValue::Rotator(spec.rotation),
        );
    }
    if vec3_ne(spec.scale, [1.0, 1.0, 1.0]) {
        comp_props.insert(
            "RelativeScale3D".to_string(),
            PropertyValue::Vector3(spec.scale),
        );
    }

    let mut comp_payload = Vec::new();
    write_unversioned_properties(&mut comp_payload, usmap, "StaticMeshComponent", &comp_props)?;
    for word in [0i32, 0, 0, 1, 0] {
        comp_payload.extend_from_slice(&word.to_le_bytes());
    }
    Ok(comp_payload)
}

#[derive(Clone, Copy)]
struct HismCollisionNames {
    no_collision: i32,
    visibility: i32,
    camera: i32,
}

fn apply_hism_render_flags(
    hism_props: &mut BTreeMap<String, PropertyValue>,
    flags: HismRenderFlags,
    collision_names: Option<HismCollisionNames>,
    usmap: &Usmap,
) {
    hism_props.insert(
        "CastShadow".to_string(),
        PropertyValue::Bool(flags.cast_shadow),
    );
    hism_props.insert(
        "bAffectDistanceFieldLighting".to_string(),
        PropertyValue::Bool(flags.affect_distance_field_lighting),
    );
    if !flags.evaluate_world_position_offset {
        hism_props.insert(
            "bEvaluateWorldPositionOffset".to_string(),
            PropertyValue::Bool(false),
        );
    }
    let mobility_entry = match flags.mobility {
        HismMobility::Static => "Static",
        HismMobility::Movable => "Movable",
    };
    let mobility_val = usmap
        .enum_value("EComponentMobility", mobility_entry)
        .unwrap_or(match flags.mobility {
            HismMobility::Static => 0,
            HismMobility::Movable => 2,
        }) as u8;
    hism_props.insert("Mobility".to_string(), PropertyValue::Byte(mobility_val));

    if let Some(names) = collision_names {
        let obj_world_static = usmap
            .enum_value("ECollisionChannel", "ECC_WorldStatic")
            .unwrap_or(0) as u8;
        let col_none = usmap
            .enum_value("ECollisionEnabled", "NoCollision")
            .unwrap_or(0) as u8;
        let resp_ignore = usmap
            .enum_value("ECollisionResponse", "ECR_Ignore")
            .unwrap_or(0) as u8;

        let make_resp = |channel_idx: i32| {
            let mut ch_fields = BTreeMap::new();
            ch_fields.insert(
                "Channel".to_string(),
                PropertyValue::Name {
                    index: channel_idx,
                    number: 0,
                },
            );
            ch_fields.insert("Response".to_string(), PropertyValue::Byte(resp_ignore));
            PropertyValue::Struct {
                struct_type: "ResponseChannel".to_string(),
                fields: ch_fields,
            }
        };

        let mut resp_struct = BTreeMap::new();
        resp_struct.insert(
            "ResponseArray".to_string(),
            PropertyValue::Array(vec![make_resp(names.visibility), make_resp(names.camera)]),
        );

        let mut body_fields = BTreeMap::new();
        body_fields.insert(
            "ObjectType".to_string(),
            PropertyValue::Byte(obj_world_static),
        );
        body_fields.insert(
            "CollisionEnabled".to_string(),
            PropertyValue::Byte(col_none),
        );
        body_fields.insert(
            "CollisionProfileName".to_string(),
            PropertyValue::Name {
                index: names.no_collision,
                number: 0,
            },
        );
        body_fields.insert(
            "CollisionResponses".to_string(),
            PropertyValue::Struct {
                struct_type: "CollisionResponse".to_string(),
                fields: resp_struct,
            },
        );

        hism_props.insert(
            "BodyInstance".to_string(),
            PropertyValue::Struct {
                struct_type: "BodyInstance".to_string(),
                fields: body_fields,
            },
        );
        hism_props.insert(
            "bGenerateOverlapEvents".to_string(),
            PropertyValue::Bool(false),
        );
        hism_props.insert(
            "bCanEverAffectNavigation".to_string(),
            PropertyValue::Bool(false),
        );
    }
}

fn build_hism_component_payload(
    spec: &HismActorSpec,
    mesh_imp: i32,
    override_mat_imps: &[PropertyValue],
    collision_names: Option<HismCollisionNames>,
    usmap: &Usmap,
) -> Result<Vec<u8>> {
    let mut hism_props = BTreeMap::new();
    hism_props.insert(
        "SortedInstances".to_string(),
        PropertyValue::Array(
            spec.sorted_instances
                .iter()
                .copied()
                .map(PropertyValue::Int32)
                .collect(),
        ),
    );
    hism_props.insert(
        "NumBuiltInstances".to_string(),
        PropertyValue::Int32(spec.num_built_instances),
    );
    hism_props.insert(
        "BuiltInstanceBounds".to_string(),
        PropertyValue::Box {
            min: spec.built_instance_bounds_min,
            max: spec.built_instance_bounds_max,
            is_valid: 1,
        },
    );
    hism_props.insert(
        "InstanceCountToRender".to_string(),
        PropertyValue::Int32(spec.instance_count_to_render),
    );
    hism_props.insert(
        "OcclusionLayerNumNodes".to_string(),
        PropertyValue::Int32(spec.occlusion_layer_num_nodes),
    );
    let mut mesh_bounds_fields = BTreeMap::new();
    mesh_bounds_fields.insert(
        "Origin".to_string(),
        PropertyValue::Vector3(spec.mesh_bounds_origin),
    );
    mesh_bounds_fields.insert(
        "BoxExtent".to_string(),
        PropertyValue::Vector3(spec.mesh_bounds_extent),
    );
    mesh_bounds_fields.insert(
        "SphereRadius".to_string(),
        PropertyValue::Double(spec.mesh_bounds_radius),
    );
    hism_props.insert(
        "CacheMeshExtendedBounds".to_string(),
        PropertyValue::Struct {
            struct_type: "BoxSphereBounds".to_string(),
            fields: mesh_bounds_fields,
        },
    );
    hism_props.insert(
        "InstanceReorderTable".to_string(),
        PropertyValue::Array(
            spec.instance_reorder_table
                .iter()
                .copied()
                .map(PropertyValue::Int32)
                .collect(),
        ),
    );
    if spec.start_cull_distance > 0 {
        hism_props.insert(
            "InstanceStartCullDistance".to_string(),
            PropertyValue::Int32(spec.start_cull_distance),
        );
    }
    if spec.end_cull_distance > 0 {
        hism_props.insert(
            "InstanceEndCullDistance".to_string(),
            PropertyValue::Int32(spec.end_cull_distance),
        );
    }
    hism_props.insert("StaticMesh".to_string(), PropertyValue::Object(mesh_imp));
    if !override_mat_imps.is_empty() {
        hism_props.insert(
            "OverrideMaterials".to_string(),
            PropertyValue::Array(override_mat_imps.to_vec()),
        );
    }
    apply_hism_render_flags(&mut hism_props, spec.render_flags, collision_names, usmap);

    let mut hism_payload = Vec::new();
    write_unversioned_properties(
        &mut hism_payload,
        usmap,
        "HierarchicalInstancedStaticMeshComponent",
        &hism_props,
    )?;
    for word in [0i32, 0, 0, 1, 0, 1] {
        hism_payload.extend_from_slice(&word.to_le_bytes());
    }
    hism_payload.extend_from_slice(&spec.hism_extras);
    Ok(hism_payload)
}

/// Write the mandatory UE 5.6 / ACR 0.7 cooked `AActor::Serialize` trailer:
/// `bHasGuid=0 (i32)`, `1i32`, `FString(label)`, deterministic `ActorGuid (16B)`,
/// and zeroed `ActorInstanceGuid (16B)`.
pub(crate) fn write_cooked_actor_tail(out: &mut Vec<u8>, actor_label: &str) {
    out.extend_from_slice(&0i32.to_le_bytes());
    out.extend_from_slice(&1i32.to_le_bytes());
    write_fstring(out, actor_label);
    let mut h1: u64 = 0xCBF2_9CE4_8422_2325;
    let mut h2: u64 = 0x8422_2325_CBF2_9CE4;
    for &b in actor_label.as_bytes() {
        h1 = (h1 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
        h2 = (h2 ^ u64::from(b.wrapping_add(0x5A))).wrapping_mul(0x0000_0100_0000_01B3);
    }
    out.extend_from_slice(&h1.to_le_bytes());
    out.extend_from_slice(&h2.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]);
}

fn strip_deps_from_single_export(
    header: &mut UAssetHeader,
    export_idx: usize,
    removed: &HashSet<i32>,
) {
    let exp = &mut header.exports[export_idx];
    if exp.first_export_dependency < 0 {
        return;
    }
    let first_u = exp.first_export_dependency as usize;
    let sbs = exp.ser_before_ser_deps.max(0) as usize;
    let cbs = exp.create_before_ser_deps.max(0) as usize;
    let sbc = exp.ser_before_create_deps.max(0) as usize;
    let cbc = exp.create_before_create_deps.max(0) as usize;
    let total = sbs + cbs + sbc + cbc;
    if first_u + total > header.preload_dependencies.len() {
        return;
    }
    let slice = &header.preload_dependencies[first_u..first_u + total];
    let sbs_slice = &slice[..sbs];
    let cbs_slice = &slice[sbs..sbs + cbs];
    let tail_slice = &slice[sbs + cbs..];
    if !sbs_slice.iter().any(|d| removed.contains(d))
        && !cbs_slice.iter().any(|d| removed.contains(d))
    {
        return;
    }
    let sbs_kept: Vec<i32> = sbs_slice
        .iter()
        .copied()
        .filter(|d| !removed.contains(d))
        .collect();
    let cbs_kept: Vec<i32> = cbs_slice
        .iter()
        .copied()
        .filter(|d| !removed.contains(d))
        .collect();
    let mut compacted = Vec::with_capacity(sbs_kept.len() + cbs_kept.len() + tail_slice.len());
    compacted.extend_from_slice(&sbs_kept);
    compacted.extend_from_slice(&cbs_kept);
    compacted.extend_from_slice(tail_slice);
    header.preload_dependencies[first_u..first_u + compacted.len()].copy_from_slice(&compacted);
    exp.ser_before_ser_deps = sbs_kept.len() as i32;
    exp.create_before_ser_deps = cbs_kept.len() as i32;
}

/// Build a 27-byte empty UE 5.6 `WorldPartitionLevelStreamingPolicy` mirroring stock
/// `LimboLevel.umap` `EXP[14]` (`SourceWorldAssetPath` = target level, `0` remapping entries,
/// `bShouldMergeStreamingSourceInfo = true`, `bHasGuid = 0`).
fn build_empty_streaming_policy_payload(target_pkg_idx: i32, target_world_idx: i32) -> Vec<u8> {
    let mut out = Vec::with_capacity(27);
    // Slot 0 (`SourceWorldAssetPath`) + Slot 11 (`bShouldMergeStreamingSourceInfo`).
    out.extend_from_slice(&0x0200u16.to_le_bytes());
    out.extend_from_slice(&0x030au16.to_le_bytes());
    // `FTopLevelAssetPath` slots 0 (`PackageName`) and 1 (`AssetName`).
    out.extend_from_slice(&0x0500u16.to_le_bytes());
    out.extend_from_slice(&target_pkg_idx.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());
    out.extend_from_slice(&target_world_idx.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());
    out.push(1u8); // bShouldMergeStreamingSourceInfo = true
    out.extend_from_slice(&0i32.to_le_bytes()); // bHasGuid = 0
    debug_assert_eq!(out.len(), 27);
    out
}

fn replace_bytes_exact_16(buf: &mut [u8], needle: [u8; 16], replacement: [u8; 16]) {
    if buf.len() < 16 {
        return;
    }
    let mut i = 0usize;
    while i + 16 <= buf.len() {
        if buf[i..i + 16] == needle {
            buf[i..i + 16].copy_from_slice(&replacement);
            i += 16;
        } else {
            i += 1;
        }
    }
}

fn expand_removed_exports(header: &UAssetHeader, removed_roots: &[i32]) -> HashSet<i32> {
    let mut removed: HashSet<i32> = removed_roots.iter().copied().collect();
    loop {
        let mut added = false;
        for (i, exp) in header.exports.iter().enumerate() {
            let exp_ref = (i + 1) as i32;
            if !removed.contains(&exp_ref)
                && exp.outer_index > 0
                && removed.contains(&exp.outer_index)
            {
                removed.insert(exp_ref);
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    removed
}

fn strip_removed_exports_from_preload_deps(
    header: &mut UAssetHeader,
    removed_roots: &[i32],
) -> HashSet<i32> {
    if removed_roots.is_empty() {
        return HashSet::new();
    }
    let removed = expand_removed_exports(header, removed_roots);

    for (idx, exp) in header.exports.iter_mut().enumerate() {
        let exp_ref = (idx + 1) as i32;
        if removed.contains(&exp_ref) || exp.first_export_dependency < 0 {
            continue;
        }
        let first_u = exp.first_export_dependency as usize;
        let sbs = exp.ser_before_ser_deps.max(0) as usize;
        let cbs = exp.create_before_ser_deps.max(0) as usize;
        let sbc = exp.ser_before_create_deps.max(0) as usize;
        let cbc = exp.create_before_create_deps.max(0) as usize;
        let total = sbs + cbs + sbc + cbc;
        if first_u + total > header.preload_dependencies.len() {
            continue;
        }
        let slice = &header.preload_dependencies[first_u..first_u + total];
        let sbs_slice = &slice[..sbs];
        let cbs_slice = &slice[sbs..sbs + cbs];
        let tail_slice = &slice[sbs + cbs..];
        if !sbs_slice.iter().any(|d| removed.contains(d))
            && !cbs_slice.iter().any(|d| removed.contains(d))
        {
            continue;
        }
        let sbs_kept: Vec<i32> = sbs_slice
            .iter()
            .copied()
            .filter(|d| !removed.contains(d))
            .collect();
        let cbs_kept: Vec<i32> = cbs_slice
            .iter()
            .copied()
            .filter(|d| !removed.contains(d))
            .collect();
        let mut compacted = Vec::with_capacity(sbs_kept.len() + cbs_kept.len() + tail_slice.len());
        compacted.extend_from_slice(&sbs_kept);
        compacted.extend_from_slice(&cbs_kept);
        compacted.extend_from_slice(tail_slice);
        header.preload_dependencies[first_u..first_u + compacted.len()].copy_from_slice(&compacted);
        exp.ser_before_ser_deps = sbs_kept.len() as i32;
        exp.create_before_ser_deps = cbs_kept.len() as i32;
    }
    removed
}

/// Locate the trailing UE 5.6 `[PerInstanceSMData | PerInstanceSMCustomData | ClusterTree]`
/// bulk payload offset inside a cooked `HierarchicalInstancedStaticMeshComponent` or
/// `ReplaceableFoliageISMC` export. Returns `Some(offset)` pointing to `bCooked` (`1i32`).
fn find_dead_hism_bulk_tail(buf: &[u8]) -> Option<usize> {
    const EMPTY_HISM_TAIL_LEN: usize = 32;
    if buf.len() <= EMPTY_HISM_TAIL_LEN + 2 {
        return None;
    }
    let max_nodes = (buf.len() - 12) / 64;
    for node_count in 0..=max_nodes {
        let node_span = 8 + node_count * 64;
        if node_span + 16 > buf.len() {
            break;
        }
        let cluster_off = buf.len() - node_span;
        if LittleEndian::read_i32(&buf[cluster_off..cluster_off + 4]) != 64
            || LittleEndian::read_i32(&buf[cluster_off + 4..cluster_off + 8]) != node_count as i32
        {
            continue;
        }
        if LittleEndian::read_u32(&buf[cluster_off - 4..cluster_off]) != 0 {
            continue;
        }
        let custom_end = cluster_off - 4;
        let max_custom = custom_end / 4;
        for custom_count in 0..=max_custom {
            let custom_span = 8 + custom_count * 4;
            if custom_span + 12 > custom_end {
                break;
            }
            let custom_off = custom_end - custom_span;
            if LittleEndian::read_i32(&buf[custom_off..custom_off + 4]) != 4
                || LittleEndian::read_i32(&buf[custom_off + 4..custom_off + 8])
                    != custom_count as i32
            {
                continue;
            }
            let max_inst = custom_off / 128;
            for inst_count in 0..=max_inst {
                let inst_span = 12 + inst_count * 128;
                if inst_span > custom_off {
                    break;
                }
                let inst_off = custom_off - inst_span;
                if inst_off >= 2
                    && LittleEndian::read_i32(&buf[inst_off..inst_off + 4]) == 1
                    && LittleEndian::read_i32(&buf[inst_off + 4..inst_off + 8]) == 128
                    && LittleEndian::read_i32(&buf[inst_off + 8..inst_off + 12])
                        == inst_count as i32
                {
                    return Some(inst_off);
                }
            }
        }
    }
    None
}

/// Replace the bulk instance arrays (`PerInstanceSMData`, `PerInstanceSMCustomData`,
/// `ClusterTree`) on provably dead donor HISM / `ReplaceableFoliageISMC` exports with valid empty
/// headers (`0` instances, `0` custom floats, `0` cluster nodes). Preserves every export index
/// verbatim so zero `FPackageIndex` references inside kept exports can ever shift.
fn strip_dead_hism_bulk_tails(
    header: &UAssetHeader,
    exports_data: &mut [Vec<u8>],
    removed: &HashSet<i32>,
) -> usize {
    const EMPTY_HISM_TAIL: [i32; 8] = [1, 128, 0, 4, 0, 0, 64, 0];
    if removed.is_empty() {
        return 0;
    }
    let mut referenced_by_kept = HashSet::new();
    for (idx, exp) in header.exports.iter().enumerate() {
        let exp_ref = (idx + 1) as i32;
        if removed.contains(&exp_ref) {
            continue;
        }
        for dep in [
            exp.class_index,
            exp.super_index,
            exp.template_index,
            exp.outer_index,
        ] {
            if dep > 0 {
                referenced_by_kept.insert(dep);
            }
        }
        if exp.first_export_dependency >= 0 {
            let first_u = exp.first_export_dependency as usize;
            let total = (exp.ser_before_ser_deps.max(0)
                + exp.create_before_ser_deps.max(0)
                + exp.ser_before_create_deps.max(0)
                + exp.create_before_create_deps.max(0)) as usize;
            if first_u + total <= header.preload_dependencies.len() {
                for &dep in &header.preload_dependencies[first_u..first_u + total] {
                    if dep > 0 {
                        referenced_by_kept.insert(dep);
                    }
                }
            }
        }
    }

    let mut saved_bytes = 0usize;
    for (idx, exp) in header.exports.iter().enumerate() {
        let exp_ref = (idx + 1) as i32;
        if !removed.contains(&exp_ref) || referenced_by_kept.contains(&exp_ref) {
            continue;
        }
        if !matches!(
            resolve_import_name(header, exp.class_index),
            Some("HierarchicalInstancedStaticMeshComponent" | "ReplaceableFoliageISMC")
        ) {
            continue;
        }
        let payload = &mut exports_data[idx];
        let Some(tail_off) = find_dead_hism_bulk_tail(payload) else {
            continue;
        };
        let old_tail_len = payload.len() - tail_off;
        if old_tail_len <= EMPTY_HISM_TAIL.len() * 4 {
            continue;
        }
        payload.truncate(tail_off);
        for word in EMPTY_HISM_TAIL {
            payload.extend_from_slice(&word.to_le_bytes());
        }
        saved_bytes += old_tail_len - EMPTY_HISM_TAIL.len() * 4;
    }
    saved_bytes
}

/// Relocate `PersistentLevel`'s preload-dependency slice to the end of `header.preload_dependencies`
/// with all newly added actor export refs inserted into `create_before_ser_deps` (required by UE 5.6 EDL).
fn append_persistent_level_preload_deps(
    header: &mut UAssetHeader,
    level_idx: usize,
    added_actors: &[i32],
) {
    append_export_cbs_deps(header, level_idx, added_actors);
}

/// Relocate an export's preload-dependency slice to the end of `header.preload_dependencies`
/// with `added_deps` appended into its `create_before_ser_deps` window.
fn append_export_cbs_deps(header: &mut UAssetHeader, export_idx: usize, added_deps: &[i32]) {
    let exp = &header.exports[export_idx];
    let first = exp.first_export_dependency.max(0) as usize;
    let sbs = exp.ser_before_ser_deps.max(0) as usize;
    let cbs = exp.create_before_ser_deps.max(0) as usize;
    let sbc = exp.ser_before_create_deps.max(0) as usize;
    let cbc = exp.create_before_create_deps.max(0) as usize;
    let total = sbs + cbs + sbc + cbc;
    let slice = if first + total <= header.preload_dependencies.len() {
        header.preload_dependencies[first..first + total].to_vec()
    } else {
        Vec::new()
    };

    let existing_cbs = if sbs + cbs <= slice.len() {
        &slice[sbs..sbs + cbs]
    } else {
        &[]
    };
    let to_add: Vec<i32> = added_deps
        .iter()
        .copied()
        .filter(|d| !existing_cbs.contains(d))
        .collect();
    if to_add.is_empty() {
        return;
    }

    let new_first = header.preload_dependencies.len() as i32;
    let split_cbs_end = (sbs + cbs).min(slice.len());
    header
        .preload_dependencies
        .extend_from_slice(&slice[..split_cbs_end]);
    header.preload_dependencies.extend_from_slice(&to_add);
    if split_cbs_end < slice.len() {
        header
            .preload_dependencies
            .extend_from_slice(&slice[split_cbs_end..]);
    }
    header.exports[export_idx].first_export_dependency = new_first;
    header.exports[export_idx].create_before_ser_deps += to_add.len() as i32;
}

fn apply_skylight_dm_props(
    props: &mut BTreeMap<String, PropertyValue>,
    ind_ref: i32,
    height_ref: i32,
    sh_refs: &[i32; 6],
    spec: &BakedDmLightingSpec,
) {
    props.insert(
        "Intensity".to_string(),
        PropertyValue::Float(spec.skylight_intensity),
    );
    props.insert(
        "LowerHemisphereColor".to_string(),
        PropertyValue::LinearColor(spec.skylight_lower_hemisphere_color),
    );
    props.insert(
        "DMNumBrickLODs".to_string(),
        PropertyValue::Int32(spec.dm_num_brick_lods),
    );
    props.insert(
        "DMGlobalBounds".to_string(),
        PropertyValue::Box {
            min: spec.dm_global_bounds_min_cm,
            max: spec.dm_global_bounds_max_cm,
            is_valid: 1,
        },
    );
    props.insert(
        "DMHeightScaleOffset".to_string(),
        PropertyValue::Vector2(spec.dm_height_scale_offset),
    );
    props.insert(
        "DMIrradianceBrickSize".to_string(),
        PropertyValue::Array(
            spec.dm_irradiance_brick_sizes
                .iter()
                .copied()
                .map(PropertyValue::IntVector)
                .collect(),
        ),
    );
    props.insert(
        "DMIrradianceBrickExtent".to_string(),
        PropertyValue::Array(
            spec.dm_irradiance_brick_extents_cm
                .iter()
                .copied()
                .map(PropertyValue::Vector3)
                .collect(),
        ),
    );
    props.insert(
        "DMSHScaleOffsets".to_string(),
        PropertyValue::Array(
            spec.dm_sh_scale_offsets
                .iter()
                .copied()
                .map(PropertyValue::Vector2)
                .collect(),
        ),
    );
    props.insert(
        "DMOcclusionPow".to_string(),
        PropertyValue::Float(spec.dm_occlusion_pow),
    );
    props.insert(
        "DMSkyBounce".to_string(),
        PropertyValue::Float(spec.dm_sky_bounce),
    );
    props.insert(
        "DMSunBounce".to_string(),
        PropertyValue::Float(spec.dm_sun_bounce),
    );
    props.insert(
        "DMIndirectionMap".to_string(),
        PropertyValue::Object(ind_ref),
    );
    props.insert(
        "DMProbeZOffsetMap".to_string(),
        PropertyValue::Object(height_ref),
    );
    props.insert(
        "DMSHTextures".to_string(),
        PropertyValue::Array(sh_refs.iter().copied().map(PropertyValue::Object).collect()),
    );
}

// Verified Ultra Dynamic Sky 8.1C cache indices in Wales donor `BC_DMSky_Candidate_C`.
const UDS_CACHE_IDX_HEIGHT_FOG_CONTRIBUTION: usize = 44;
const UDS_CACHE_IDX_SKYLIGHT_INTENSITY: usize = 54;
const UDS_CACHE_IDX_LOWER_HEMISPHERE_COLOR: usize = 55;
const UDS_CACHE_IDX_MIE_ANISOTROPY: usize = 57;
const UDS_CACHE_IDX_MIE_SCATTERING_SCALE: usize = 58;

const UDS_WALES_BASELINE_HEIGHT_FOG_CONTRIBUTION: f64 = 4.123_964_473_437_465;
const UDS_WALES_BASELINE_SKYLIGHT_INTENSITY: f64 = 1.5;
const UDS_WALES_BASELINE_MIE_ANISOTROPY: f64 = 0.75;
const UDS_WALES_BASELINE_MIE_SCATTERING_SCALE: f64 = 0.011_997_600_143_051_148;
const UDS_WALES_BASELINE_LOWER_HEMISPHERE_COLOR: [f32; 4] =
    [0.345_528_1, 0.326_976_72, 0.311_777_77, 1.0];

#[derive(Debug, Clone, Copy, Default)]
struct SkyAtmosphereHazePatch {
    mie_scattering_scale: Option<f32>,
    mie_anisotropy: Option<f32>,
    height_fog_contribution: Option<f32>,
}

impl SkyAtmosphereHazePatch {
    const fn is_empty(self) -> bool {
        self.mie_scattering_scale.is_none()
            && self.mie_anisotropy.is_none()
            && self.height_fog_contribution.is_none()
    }
}

fn validate_sky_atmosphere_haze_patch(haze: SkyAtmosphereHazePatch) -> Result<()> {
    if let Some(v) = haze.mie_scattering_scale
        && (!v.is_finite() || v < 0.0)
    {
        bail!("MieScatteringScale must be finite and >= 0.0, got {v}");
    }
    if let Some(v) = haze.mie_anisotropy
        && (!v.is_finite() || !(-0.999..=0.999).contains(&v))
    {
        bail!("MieAnisotropy must be finite and in -0.999..=0.999, got {v}");
    }
    if let Some(v) = haze.height_fog_contribution
        && (!v.is_finite() || v < 0.0)
    {
        bail!("HeightFogContribution must be finite and >= 0.0, got {v}");
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, Default)]
struct UdsSkyCachePatch {
    height_fog_contribution: Option<f32>,
    skylight_intensity: Option<f32>,
    mie_anisotropy: Option<f32>,
    mie_scattering_scale: Option<f32>,
    lower_hemisphere_color: Option<[f32; 4]>,
}

impl UdsSkyCachePatch {
    const fn is_empty(self) -> bool {
        self.height_fog_contribution.is_none()
            && self.skylight_intensity.is_none()
            && self.mie_anisotropy.is_none()
            && self.mie_scattering_scale.is_none()
            && self.lower_hemisphere_color.is_none()
    }
}

struct UdsFloatSlotPatch {
    label: &'static str,
    index: usize,
    target: f64,
    current_component: Option<f64>,
    donor_baseline: f64,
    tol: f64,
}

fn float_matches_uds_baseline(value: f64, slot: &UdsFloatSlotPatch) -> bool {
    (value - slot.donor_baseline).abs() <= slot.tol
        || (value - slot.target).abs() <= slot.tol
        || slot
            .current_component
            .is_some_and(|cur| (value - cur).abs() <= slot.tol)
}

fn color_matches_f32(a: [f32; 4], b: [f32; 4], tol: f32) -> bool {
    (a[0] - b[0]).abs() <= tol
        && (a[1] - b[1]).abs() <= tol
        && (a[2] - b[2]).abs() <= tol
        && (a[3] - b[3]).abs() <= tol
}

fn color_matches_uds_baseline(
    value: [f32; 4],
    target: [f32; 4],
    current_component: Option<[f32; 4]>,
) -> bool {
    const TOL: f32 = 1e-3;
    color_matches_f32(value, UDS_WALES_BASELINE_LOWER_HEMISPHERE_COLOR, TOL)
        || color_matches_f32(value, target, TOL)
        || current_component.is_some_and(|cur| color_matches_f32(value, cur, TOL))
}

fn validate_uds_version(props: &BTreeMap<String, PropertyValue>, sky_cls: &str) -> Result<()> {
    match props.get("UDS Version") {
        Some(PropertyValue::Str(v)) if v.starts_with("8.1") => Ok(()),
        other => bail!(
            "{sky_cls} has unsupported or missing UDS Version ({other:?}); refusing to patch cached array indices"
        ),
    }
}

fn build_uds_float_slots(
    patch: UdsSkyCachePatch,
    expected_components: UdsSkyCachePatch,
) -> Vec<UdsFloatSlotPatch> {
    let mut slots = Vec::with_capacity(4);
    if let Some(hfc) = patch.height_fog_contribution {
        slots.push(UdsFloatSlotPatch {
            label: "HeightFogContribution",
            index: UDS_CACHE_IDX_HEIGHT_FOG_CONTRIBUTION,
            target: f64::from(hfc),
            current_component: expected_components.height_fog_contribution.map(f64::from),
            donor_baseline: UDS_WALES_BASELINE_HEIGHT_FOG_CONTRIBUTION,
            tol: 1e-3,
        });
    }
    if let Some(intensity) = patch.skylight_intensity {
        slots.push(UdsFloatSlotPatch {
            label: "SkyLight.Intensity",
            index: UDS_CACHE_IDX_SKYLIGHT_INTENSITY,
            target: f64::from(intensity),
            current_component: expected_components.skylight_intensity.map(f64::from),
            donor_baseline: UDS_WALES_BASELINE_SKYLIGHT_INTENSITY,
            tol: 1e-3,
        });
    }
    if let Some(aniso) = patch.mie_anisotropy {
        slots.push(UdsFloatSlotPatch {
            label: "MieAnisotropy",
            index: UDS_CACHE_IDX_MIE_ANISOTROPY,
            target: f64::from(aniso),
            current_component: expected_components.mie_anisotropy.map(f64::from),
            donor_baseline: UDS_WALES_BASELINE_MIE_ANISOTROPY,
            tol: 1e-4,
        });
    }
    if let Some(mie) = patch.mie_scattering_scale {
        slots.push(UdsFloatSlotPatch {
            label: "MieScatteringScale",
            index: UDS_CACHE_IDX_MIE_SCATTERING_SCALE,
            target: f64::from(mie),
            current_component: expected_components.mie_scattering_scale.map(f64::from),
            donor_baseline: UDS_WALES_BASELINE_MIE_SCATTERING_SCALE,
            tol: 1e-5,
        });
    }
    slots
}

fn apply_uds_float_cache_slots(
    props: &mut BTreeMap<String, PropertyValue>,
    slots: &[UdsFloatSlotPatch],
    sky_cls: &str,
    changing_indices: &mut Vec<usize>,
) -> Result<()> {
    if slots.is_empty() {
        return Ok(());
    }
    for key in ["Cached Floats Old", "Cached Floats New"] {
        let Some(PropertyValue::Array(items)) = props.get(key) else {
            bail!("{sky_cls} missing expected {key} array");
        };
        for slot in slots {
            match items.get(slot.index) {
                Some(PropertyValue::Double(v)) if float_matches_uds_baseline(*v, slot) => {}
                other => bail!(
                    "{sky_cls} {key}[{}] ({}) value {other:?} does not match expected component {:?}, donor baseline {}, or target {}",
                    slot.index,
                    slot.label,
                    slot.current_component,
                    slot.donor_baseline,
                    slot.target
                ),
            }
        }
    }
    let old_len = match props.get("Cached Floats Old") {
        Some(PropertyValue::Array(items)) => items.len(),
        _ => 0,
    };
    let new_len = match props.get("Cached Floats New") {
        Some(PropertyValue::Array(items)) => items.len(),
        _ => 0,
    };
    if old_len != new_len {
        bail!("{sky_cls} Cached Floats Old len ({old_len}) != New len ({new_len})");
    }
    for slot in slots {
        for key in ["Cached Floats Old", "Cached Floats New"] {
            if let Some(PropertyValue::Array(items)) = props.get_mut(key) {
                items[slot.index] = PropertyValue::Double(slot.target);
            }
        }
        changing_indices.push(slot.index);
        if slot.index == UDS_CACHE_IDX_SKYLIGHT_INTENSITY
            && let Some(cur) = props.get("Sky Light Intensity Internal")
        {
            match cur {
                PropertyValue::Double(v) if float_matches_uds_baseline(*v, slot) => {
                    props.insert(
                        "Sky Light Intensity Internal".to_string(),
                        PropertyValue::Double(slot.target),
                    );
                }
                other => bail!(
                    "{sky_cls} Sky Light Intensity Internal {other:?} does not match expected component {:?}, donor baseline {}, or target {}",
                    slot.current_component,
                    slot.donor_baseline,
                    slot.target
                ),
            }
        }
    }
    Ok(())
}

fn apply_uds_color_cache_slot(
    props: &mut BTreeMap<String, PropertyValue>,
    target: [f32; 4],
    current_component: Option<[f32; 4]>,
    sky_cls: &str,
    changing_indices: &mut Vec<usize>,
) -> Result<()> {
    let idx = UDS_CACHE_IDX_LOWER_HEMISPHERE_COLOR;
    for key in ["Cached Colors Old", "Cached Colors New"] {
        let Some(PropertyValue::Array(items)) = props.get(key) else {
            bail!("{sky_cls} missing expected {key} array");
        };
        match items.get(idx) {
            Some(PropertyValue::LinearColor(c))
                if color_matches_uds_baseline(*c, target, current_component) => {}
            other => bail!(
                "{sky_cls} {key}[{idx}] (LowerHemisphereColor) value {other:?} does not match expected component {current_component:?}, donor baseline {UDS_WALES_BASELINE_LOWER_HEMISPHERE_COLOR:?}, or target {target:?}"
            ),
        }
    }
    let old_len = match props.get("Cached Colors Old") {
        Some(PropertyValue::Array(items)) => items.len(),
        _ => 0,
    };
    let new_len = match props.get("Cached Colors New") {
        Some(PropertyValue::Array(items)) => items.len(),
        _ => 0,
    };
    if old_len != new_len {
        bail!("{sky_cls} Cached Colors Old len ({old_len}) != New len ({new_len})");
    }
    for key in ["Cached Colors Old", "Cached Colors New"] {
        if let Some(PropertyValue::Array(items)) = props.get_mut(key) {
            items[idx] = PropertyValue::LinearColor(target);
        }
    }
    changing_indices.push(idx);
    Ok(())
}

/// Exact `.usmap` slot names for `BC_DMSky_Candidate_C` runtime driving inputs read every frame
/// by `Tick::Set Variables Controlled by Weather()` and `Cache Properties()`.
/// NOTE: `"Weather Fog  Range"` has an intentional double space in Ultra Dynamic Sky.
const UDS_PROP_OVERALL_INTENSITY: &str = "Overall Intensity";
const UDS_PROP_OVERALL_INTENSITY_INTERNAL: &str = "Overall Intensity Internal";
const UDS_PROP_TIME_OF_DAY: &str = "Time Of Day";
const UDS_PROP_SKY_LIGHT_COLOR_MULTIPLIER: &str = "Sky Light Color Multiplier";
const UDS_PROP_LOWER_HEMISPHERE_TINT: &str = "Sky Light Lower Hemisphere Tint (Capture Based)";
const UDS_PROP_RAYLEIGH_SCATTERING_SCALE: &str = "Rayleigh Scattering Scale";
const UDS_PROP_EXPOSURE_BRIGHTNESS_RANGE: &str = "Exposure Brightness Range";
const UDS_PROP_WEATHER_FOG_RANGE: &str = "Weather Fog  Range";
const UDS_PROP_WEATHER_CLOUDY_RANGE: &str = "Weather Cloudy Range";
/// `ERangeBoundTypes::Inclusive` (`inner: Byte`).
const UE_RANGE_BOUND_INCLUSIVE: u8 = 1;

fn build_day_phase_weather_linear_color_prop(
    spec: DayPhaseWeatherLinearColorSpec,
) -> PropertyValue {
    let mut fields = BTreeMap::new();
    for (name, rgba) in [
        ("FoggyAdditive", spec.foggy_additive),
        ("CloudyAdditive", spec.cloudy_additive),
        ("Sunrise", spec.sunrise),
        ("Day", spec.day),
        ("Sunset", spec.sunset),
        ("Night", spec.night),
    ] {
        fields.insert(name.to_string(), PropertyValue::LinearColor(rgba));
    }
    PropertyValue::Struct {
        struct_type: "DayPhaseAndWeatherBasedLinearColor".to_string(),
        fields,
    }
}

fn apply_uds_intensity_and_color_inputs(
    props: &mut BTreeMap<String, PropertyValue>,
    spec: &StageAtmospherePatchSpec,
    sky_cls: &str,
) -> Result<()> {
    if let Some(time_of_day) = spec.time_of_day {
        if !time_of_day.is_finite() || !(0.0..=2400.0).contains(&time_of_day) {
            bail!(
                "{sky_cls}::{UDS_PROP_TIME_OF_DAY} must be finite within 0.0..=2400.0, got {time_of_day}"
            );
        }
        props.insert(
            UDS_PROP_TIME_OF_DAY.to_string(),
            PropertyValue::Double(f64::from(time_of_day)),
        );
    }
    if let Some(internal) = spec.overall_intensity_internal {
        if !internal.is_finite() || internal < 0.0 {
            bail!(
                "{sky_cls}::{UDS_PROP_OVERALL_INTENSITY_INTERNAL} must be finite and >= 0, got {internal}"
            );
        }
        props.insert(
            UDS_PROP_OVERALL_INTENSITY_INTERNAL.to_string(),
            PropertyValue::Double(internal),
        );
    }
    if let Some(mult) = spec.sky_light_color_multiplier {
        let additives = [mult.foggy_additive, mult.cloudy_additive];
        let phases = [mult.sunrise, mult.day, mult.sunset, mult.night];
        if additives.iter().flatten().any(|v| !v.is_finite())
            || phases.iter().flatten().any(|v| !v.is_finite() || *v < 0.0)
        {
            bail!("{sky_cls}::{UDS_PROP_SKY_LIGHT_COLOR_MULTIPLIER} invalid value {mult:?}");
        }
        props.insert(
            UDS_PROP_SKY_LIGHT_COLOR_MULTIPLIER.to_string(),
            build_day_phase_weather_linear_color_prop(mult),
        );
    }
    Ok(())
}

fn verify_sky_light_color_multiplier(
    props: &BTreeMap<String, PropertyValue>,
    expected: DayPhaseWeatherLinearColorSpec,
    sky_cls: &str,
) -> Result<()> {
    let Some(PropertyValue::Struct {
        struct_type,
        fields,
    }) = props.get(UDS_PROP_SKY_LIGHT_COLOR_MULTIPLIER)
    else {
        bail!("{sky_cls}::{UDS_PROP_SKY_LIGHT_COLOR_MULTIPLIER} missing after round-trip");
    };
    if struct_type != "DayPhaseAndWeatherBasedLinearColor" {
        bail!(
            "{sky_cls}::{UDS_PROP_SKY_LIGHT_COLOR_MULTIPLIER} unexpected struct_type {struct_type}"
        );
    }
    for (name, want) in [
        ("FoggyAdditive", expected.foggy_additive),
        ("CloudyAdditive", expected.cloudy_additive),
        ("Sunrise", expected.sunrise),
        ("Day", expected.day),
        ("Sunset", expected.sunset),
        ("Night", expected.night),
    ] {
        match fields.get(name) {
            Some(PropertyValue::LinearColor(c)) if color_matches_f32(*c, want, 1e-6) => {}
            other => bail!(
                "{sky_cls}::{UDS_PROP_SKY_LIGHT_COLOR_MULTIPLIER}.{name} mismatch: got {other:?}, expected {want:?}"
            ),
        }
    }
    Ok(())
}

fn build_day_phase_float_prop(spec: DayPhaseFloatSpec) -> PropertyValue {
    let mut fields = BTreeMap::new();
    fields.insert("Sunrise".to_string(), PropertyValue::Float(spec.sunrise));
    fields.insert("Day".to_string(), PropertyValue::Float(spec.day));
    fields.insert("Sunset".to_string(), PropertyValue::Float(spec.sunset));
    fields.insert("Night".to_string(), PropertyValue::Float(spec.night));
    PropertyValue::Struct {
        struct_type: "DayPhaseBasedFloat".to_string(),
        fields,
    }
}

fn build_day_phase_weather_float_prop(spec: DayPhaseWeatherFloatSpec) -> PropertyValue {
    let mut fields = BTreeMap::new();
    fields.insert(
        "FoggyCloudyBlendMode".to_string(),
        PropertyValue::Int32(spec.foggy_cloudy_blend_mode as i32),
    );
    fields.insert(
        "FoggyAdditive".to_string(),
        PropertyValue::Float(spec.foggy_additive),
    );
    fields.insert(
        "CloudyAdditive".to_string(),
        PropertyValue::Float(spec.cloudy_additive),
    );
    fields.insert("Sunrise".to_string(), PropertyValue::Float(spec.sunrise));
    fields.insert("Day".to_string(), PropertyValue::Float(spec.day));
    fields.insert("Sunset".to_string(), PropertyValue::Float(spec.sunset));
    fields.insert("Night".to_string(), PropertyValue::Float(spec.night));
    PropertyValue::Struct {
        struct_type: "DayPhaseAndWeatherBasedFloat".to_string(),
        fields,
    }
}

fn build_float_range_bound(value: f32) -> PropertyValue {
    let mut fields = BTreeMap::new();
    fields.insert(
        "Type".to_string(),
        PropertyValue::Byte(UE_RANGE_BOUND_INCLUSIVE),
    );
    fields.insert("Value".to_string(), PropertyValue::Float(value));
    PropertyValue::Struct {
        struct_type: "FloatRangeBound".to_string(),
        fields,
    }
}

fn build_float_range_prop(bounds: [f32; 2]) -> PropertyValue {
    let mut fields = BTreeMap::new();
    fields.insert("LowerBound".to_string(), build_float_range_bound(bounds[0]));
    fields.insert("UpperBound".to_string(), build_float_range_bound(bounds[1]));
    PropertyValue::Struct {
        struct_type: "FloatRange".to_string(),
        fields,
    }
}

fn validate_non_negative_range_f64(label: &str, range: [f64; 2]) -> Result<()> {
    if !range[0].is_finite() || !range[1].is_finite() || range[0] < 0.0 || range[0] > range[1] {
        bail!("{label} must satisfy 0.0 <= min <= max (finite), got {range:?}");
    }
    Ok(())
}

fn apply_uds_driving_inputs(
    props: &mut BTreeMap<String, PropertyValue>,
    spec: &StageAtmospherePatchSpec,
    sky_cls: &str,
) -> Result<()> {
    if let Some(fog_range) = spec.weather_fog_range {
        validate_non_negative_range_f64(
            &format!("{sky_cls}::{UDS_PROP_WEATHER_FOG_RANGE}"),
            fog_range,
        )?;
        props.insert(
            UDS_PROP_WEATHER_FOG_RANGE.to_string(),
            PropertyValue::Vector2(fog_range),
        );
    }
    if let Some(cloudy_range) = spec.weather_cloudy_range {
        validate_non_negative_range_f64(
            &format!("{sky_cls}::{UDS_PROP_WEATHER_CLOUDY_RANGE}"),
            cloudy_range,
        )?;
        props.insert(
            UDS_PROP_WEATHER_CLOUDY_RANGE.to_string(),
            PropertyValue::Vector2(cloudy_range),
        );
    }
    if let Some(rayleigh) = spec.rayleigh_scattering_scale {
        let vals = [
            rayleigh.sunrise,
            rayleigh.day,
            rayleigh.sunset,
            rayleigh.night,
        ];
        if vals.iter().any(|v| !v.is_finite() || *v < 0.0) {
            bail!(
                "{sky_cls}::{UDS_PROP_RAYLEIGH_SCATTERING_SCALE} values must be finite and >= 0, got {rayleigh:?}"
            );
        }
        props.insert(
            UDS_PROP_RAYLEIGH_SCATTERING_SCALE.to_string(),
            build_day_phase_float_prop(rayleigh),
        );
    }
    if let Some(intensity) = spec.overall_intensity {
        let phases = [
            intensity.sunrise,
            intensity.day,
            intensity.sunset,
            intensity.night,
        ];
        if phases.iter().any(|v| !v.is_finite() || *v < 0.0)
            || !intensity.foggy_additive.is_finite()
            || !intensity.cloudy_additive.is_finite()
        {
            bail!("{sky_cls}::{UDS_PROP_OVERALL_INTENSITY} invalid value {intensity:?}");
        }
        props.insert(
            UDS_PROP_OVERALL_INTENSITY.to_string(),
            build_day_phase_weather_float_prop(intensity),
        );
    }
    if let Some(tint) = spec.lower_hemisphere_tint {
        if tint.iter().any(|v| !v.is_finite() || *v < 0.0) {
            bail!(
                "{sky_cls}::{UDS_PROP_LOWER_HEMISPHERE_TINT} values must be finite and >= 0, got {tint:?}"
            );
        }
        props.insert(
            UDS_PROP_LOWER_HEMISPHERE_TINT.to_string(),
            PropertyValue::LinearColor(tint),
        );
    }
    if let Some(ev_range) = spec.exposure_brightness_range {
        if !ev_range[0].is_finite() || !ev_range[1].is_finite() || ev_range[0] > ev_range[1] {
            bail!(
                "{sky_cls}::{UDS_PROP_EXPOSURE_BRIGHTNESS_RANGE} must satisfy min <= max (finite), got {ev_range:?}"
            );
        }
        props.insert(
            UDS_PROP_EXPOSURE_BRIGHTNESS_RANGE.to_string(),
            build_float_range_prop(ev_range),
        );
    }
    apply_uds_intensity_and_color_inputs(props, spec, sky_cls)
}

fn verify_struct_float_field(
    fields: &BTreeMap<String, PropertyValue>,
    field: &str,
    expected: f32,
    label: &str,
) -> Result<()> {
    match fields.get(field) {
        Some(PropertyValue::Float(v)) if (*v - expected).abs() <= 1e-6 => Ok(()),
        other => bail!("{label}.{field} round-trip mismatch: got {other:?}, expected {expected}"),
    }
}

fn verify_float_range_bound(
    parent: &BTreeMap<String, PropertyValue>,
    bound_name: &str,
    expected: f32,
    sky_cls: &str,
) -> Result<()> {
    let Some(PropertyValue::Struct {
        struct_type,
        fields,
    }) = parent.get(bound_name)
    else {
        bail!(
            "{sky_cls}::{UDS_PROP_EXPOSURE_BRIGHTNESS_RANGE}.{bound_name} missing after round-trip"
        );
    };
    if struct_type != "FloatRangeBound" {
        bail!("{sky_cls}::{bound_name} unexpected struct_type {struct_type}");
    }
    if fields.get("Type") != Some(&PropertyValue::Byte(UE_RANGE_BOUND_INCLUSIVE)) {
        bail!(
            "{sky_cls}::{bound_name}.Type expected Inclusive ({UE_RANGE_BOUND_INCLUSIVE}), got {:?}",
            fields.get("Type")
        );
    }
    verify_struct_float_field(fields, "Value", expected, bound_name)
}

fn verify_uds_driving_inputs(
    props: &BTreeMap<String, PropertyValue>,
    spec: &StageAtmospherePatchSpec,
    sky_cls: &str,
) -> Result<()> {
    for (key, expected) in [
        (UDS_PROP_WEATHER_FOG_RANGE, spec.weather_fog_range),
        (UDS_PROP_WEATHER_CLOUDY_RANGE, spec.weather_cloudy_range),
    ] {
        if let Some([ex, ey]) = expected {
            match props.get(key) {
                Some(PropertyValue::Vector2([x, y]))
                    if (*x - ex).abs() <= 1e-9 && (*y - ey).abs() <= 1e-9 => {}
                other => bail!(
                    "{sky_cls}::{key} round-trip mismatch: got {other:?}, expected [{ex}, {ey}]"
                ),
            }
        }
    }
    if let Some(rayleigh) = spec.rayleigh_scattering_scale {
        let Some(PropertyValue::Struct {
            struct_type,
            fields,
        }) = props.get(UDS_PROP_RAYLEIGH_SCATTERING_SCALE)
        else {
            bail!("{sky_cls}::{UDS_PROP_RAYLEIGH_SCATTERING_SCALE} missing after round-trip");
        };
        if struct_type != "DayPhaseBasedFloat" {
            bail!(
                "{sky_cls}::{UDS_PROP_RAYLEIGH_SCATTERING_SCALE} unexpected struct_type {struct_type}"
            );
        }
        for (name, val) in [
            ("Sunrise", rayleigh.sunrise),
            ("Day", rayleigh.day),
            ("Sunset", rayleigh.sunset),
            ("Night", rayleigh.night),
        ] {
            verify_struct_float_field(fields, name, val, UDS_PROP_RAYLEIGH_SCATTERING_SCALE)?;
        }
    }
    if let Some(intensity) = spec.overall_intensity {
        let Some(PropertyValue::Struct {
            struct_type,
            fields,
        }) = props.get(UDS_PROP_OVERALL_INTENSITY)
        else {
            bail!("{sky_cls}::{UDS_PROP_OVERALL_INTENSITY} missing after round-trip");
        };
        if struct_type != "DayPhaseAndWeatherBasedFloat" {
            bail!("{sky_cls}::{UDS_PROP_OVERALL_INTENSITY} unexpected struct_type {struct_type}");
        }
        if fields.get("FoggyCloudyBlendMode")
            != Some(&PropertyValue::Int32(
                intensity.foggy_cloudy_blend_mode as i32,
            ))
        {
            bail!(
                "{sky_cls}::{UDS_PROP_OVERALL_INTENSITY}.FoggyCloudyBlendMode mismatch: got {:?}",
                fields.get("FoggyCloudyBlendMode")
            );
        }
        for (name, val) in [
            ("FoggyAdditive", intensity.foggy_additive),
            ("CloudyAdditive", intensity.cloudy_additive),
            ("Sunrise", intensity.sunrise),
            ("Day", intensity.day),
            ("Sunset", intensity.sunset),
            ("Night", intensity.night),
        ] {
            verify_struct_float_field(fields, name, val, UDS_PROP_OVERALL_INTENSITY)?;
        }
    }
    if let Some(tint) = spec.lower_hemisphere_tint {
        match props.get(UDS_PROP_LOWER_HEMISPHERE_TINT) {
            Some(PropertyValue::LinearColor(c)) if color_matches_f32(*c, tint, 1e-6) => {}
            other => bail!(
                "{sky_cls}::{UDS_PROP_LOWER_HEMISPHERE_TINT} round-trip mismatch: got {other:?}, expected {tint:?}"
            ),
        }
    }
    if let Some([lo, hi]) = spec.exposure_brightness_range {
        let Some(PropertyValue::Struct {
            struct_type,
            fields,
        }) = props.get(UDS_PROP_EXPOSURE_BRIGHTNESS_RANGE)
        else {
            bail!("{sky_cls}::{UDS_PROP_EXPOSURE_BRIGHTNESS_RANGE} missing after round-trip");
        };
        if struct_type != "FloatRange" {
            bail!(
                "{sky_cls}::{UDS_PROP_EXPOSURE_BRIGHTNESS_RANGE} unexpected struct_type {struct_type}"
            );
        }
        verify_float_range_bound(fields, "LowerBound", lo, sky_cls)?;
        verify_float_range_bound(fields, "UpperBound", hi, sky_cls)?;
    }
    verify_uds_intensity_and_color_inputs(props, spec, sky_cls)
}

fn verify_uds_intensity_and_color_inputs(
    props: &BTreeMap<String, PropertyValue>,
    spec: &StageAtmospherePatchSpec,
    sky_cls: &str,
) -> Result<()> {
    if let Some(time_of_day) = spec.time_of_day {
        let expected = f64::from(time_of_day);
        match props.get(UDS_PROP_TIME_OF_DAY) {
            Some(PropertyValue::Double(v)) if (*v - expected).abs() <= 1e-4 => {}
            other => bail!(
                "{sky_cls}::{UDS_PROP_TIME_OF_DAY} round-trip mismatch: got {other:?}, expected {expected}"
            ),
        }
    }
    if let Some(internal) = spec.overall_intensity_internal {
        match props.get(UDS_PROP_OVERALL_INTENSITY_INTERNAL) {
            Some(PropertyValue::Double(v)) if (*v - internal).abs() <= 1e-6 => {}
            other => bail!(
                "{sky_cls}::{UDS_PROP_OVERALL_INTENSITY_INTERNAL} round-trip mismatch: got {other:?}, expected {internal}"
            ),
        }
    }
    if let Some(mult) = spec.sky_light_color_multiplier {
        verify_sky_light_color_multiplier(props, mult, sky_cls)?;
    }
    Ok(())
}

fn apply_uds_sky_cache_patch(
    props: &mut BTreeMap<String, PropertyValue>,
    patch: UdsSkyCachePatch,
    expected_components: UdsSkyCachePatch,
    sky_cls: &str,
) -> Result<bool> {
    if patch.is_empty() {
        return Ok(false);
    }
    let has_any_cache = [
        "Cached Floats Old",
        "Cached Floats New",
        "Cached Colors Old",
        "Cached Colors New",
    ]
    .iter()
    .any(|k| props.contains_key(*k));
    if !has_any_cache {
        return Ok(false);
    }
    validate_uds_version(props, sky_cls)?;

    let float_slots = build_uds_float_slots(patch, expected_components);
    let mut changing_indices = Vec::with_capacity(5);
    apply_uds_float_cache_slots(props, &float_slots, sky_cls, &mut changing_indices)?;
    if let Some(lhc) = patch.lower_hemisphere_color {
        apply_uds_color_cache_slot(
            props,
            lhc,
            expected_components.lower_hemisphere_color,
            sky_cls,
            &mut changing_indices,
        )?;
    }

    if let Some(PropertyValue::Array(changing)) = props.get_mut("Cached Value Changing") {
        for idx in changing_indices {
            if let Some(slot) = changing.get_mut(idx) {
                *slot = PropertyValue::Bool(false);
            }
        }
    }
    Ok(true)
}

fn verify_uds_sky_cache_patch(
    props: &BTreeMap<String, PropertyValue>,
    patch: UdsSkyCachePatch,
    sky_cls: &str,
) -> Result<()> {
    let has_any_cache = [
        "Cached Floats Old",
        "Cached Floats New",
        "Cached Colors Old",
        "Cached Colors New",
    ]
    .iter()
    .any(|k| props.contains_key(*k));
    if !has_any_cache {
        return Ok(());
    }
    let float_checks = [
        (
            UDS_CACHE_IDX_HEIGHT_FOG_CONTRIBUTION,
            patch.height_fog_contribution.map(f64::from),
            1e-5,
            "HeightFogContribution",
        ),
        (
            UDS_CACHE_IDX_SKYLIGHT_INTENSITY,
            patch.skylight_intensity.map(f64::from),
            1e-5,
            "SkyLight.Intensity",
        ),
        (
            UDS_CACHE_IDX_MIE_ANISOTROPY,
            patch.mie_anisotropy.map(f64::from),
            1e-5,
            "MieAnisotropy",
        ),
        (
            UDS_CACHE_IDX_MIE_SCATTERING_SCALE,
            patch.mie_scattering_scale.map(f64::from),
            1e-6,
            "MieScatteringScale",
        ),
    ];
    for (idx, maybe_target, tol, label) in float_checks {
        let Some(target) = maybe_target else {
            continue;
        };
        for key in ["Cached Floats Old", "Cached Floats New"] {
            let ok = match props.get(key) {
                Some(PropertyValue::Array(items)) => matches!(
                    items.get(idx),
                    Some(PropertyValue::Double(v)) if (*v - target).abs() <= tol
                ),
                _ => false,
            };
            if !ok {
                bail!("{sky_cls} {key}[{idx}] ({label}) round-trip mismatch");
            }
        }
        if idx == UDS_CACHE_IDX_SKYLIGHT_INTENSITY
            && let Some(val) = props.get("Sky Light Intensity Internal")
            && !matches!(val, PropertyValue::Double(v) if (*v - target).abs() <= tol)
        {
            bail!("{sky_cls} Sky Light Intensity Internal round-trip mismatch");
        }
        if let Some(PropertyValue::Array(changing)) = props.get("Cached Value Changing")
            && idx < changing.len()
            && changing[idx] != PropertyValue::Bool(false)
        {
            bail!("{sky_cls} Cached Value Changing[{idx}] ({label}) was not cleared");
        }
    }
    if let Some(target) = patch.lower_hemisphere_color {
        let idx = UDS_CACHE_IDX_LOWER_HEMISPHERE_COLOR;
        for key in ["Cached Colors Old", "Cached Colors New"] {
            let ok = match props.get(key) {
                Some(PropertyValue::Array(items)) => matches!(
                    items.get(idx),
                    Some(PropertyValue::LinearColor(c)) if color_matches_f32(*c, target, 1e-5)
                ),
                _ => false,
            };
            if !ok {
                bail!("{sky_cls} {key}[{idx}] (LowerHemisphereColor) round-trip mismatch");
            }
        }
        if let Some(PropertyValue::Array(changing)) = props.get("Cached Value Changing")
            && idx < changing.len()
            && changing[idx] != PropertyValue::Bool(false)
        {
            bail!("{sky_cls} Cached Value Changing[{idx}] (LowerHemisphereColor) was not cleared");
        }
    }
    Ok(())
}

fn validate_baked_dm_spec(spec: &BakedDmLightingSpec) -> Result<()> {
    if spec.dm_num_brick_lods < 1 {
        bail!(
            "BakedDmLightingSpec requires dm_num_brick_lods >= 1, got {}",
            spec.dm_num_brick_lods
        );
    }
    let lods = spec.dm_num_brick_lods as usize;
    if spec.dm_irradiance_brick_sizes.len() != lods {
        bail!(
            "BakedDmLightingSpec dm_irradiance_brick_sizes len {} != dm_num_brick_lods {lods}",
            spec.dm_irradiance_brick_sizes.len()
        );
    }
    if spec.dm_irradiance_brick_extents_cm.len() != lods {
        bail!(
            "BakedDmLightingSpec dm_irradiance_brick_extents_cm len {} != dm_num_brick_lods {lods}",
            spec.dm_irradiance_brick_extents_cm.len()
        );
    }
    for pkg in [
        spec.indirection_map_pkg.as_str(),
        spec.probe_z_offset_map_pkg.as_str(),
    ]
    .into_iter()
    .chain(spec.sh_texture_pkgs.iter().map(String::as_str))
    .chain(spec.shadow_map_pkgs.iter().map(String::as_str))
    {
        if !pkg.starts_with('/') || pkg.ends_with('/') {
            bail!("BakedDmLightingSpec contains invalid package path '{pkg}'");
        }
    }
    Ok(())
}

fn resolve_import_name(header: &UAssetHeader, index: i32) -> Option<&str> {
    if index < 0 {
        let imp = header.imports.get((-index - 1) as usize)?;
        header.name_at(imp.object_name.0)
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct CrowdAttrNames {
    prop_type: i32,
    look_at_track: i32,
    look_at_stage: Option<i32>,
    none: i32,
}

fn build_crowd_actor_properties(
    setup_tag_idx: i32,
    tag_idx: i32,
    elements_arr: Vec<PropertyValue>,
    max_look_at_travel_cm: f32,
    comp_refs: (i32, i32, i32, i32),
) -> BTreeMap<String, PropertyValue> {
    let (anim_ref, spawner_ref, runtime_ref, root_ref) = comp_refs;
    let mut spawn_data = BTreeMap::new();
    spawn_data.insert(
        "SetupTag".to_string(),
        PropertyValue::Name {
            index: setup_tag_idx,
            number: 0,
        },
    );
    if !elements_arr.is_empty() {
        spawn_data.insert("Elements".to_string(), PropertyValue::Array(elements_arr));
    }
    spawn_data.insert(
        "MaxLookAtStageVariation".to_string(),
        PropertyValue::Float(45.0),
    );
    spawn_data.insert(
        "MaxLookAtStageSplineTravelDistance".to_string(),
        PropertyValue::Float(max_look_at_travel_cm),
    );

    let mut actor_props = BTreeMap::new();
    actor_props.insert(
        "BakedSpawnData".to_string(),
        PropertyValue::Struct {
            struct_type: "CrowdSystemSpawnData".to_string(),
            fields: spawn_data,
        },
    );
    actor_props.insert(
        "SpawnerComponent".to_string(),
        PropertyValue::Object(spawner_ref),
    );
    actor_props.insert(
        "CrowdAnimation".to_string(),
        PropertyValue::Object(anim_ref),
    );
    actor_props.insert(
        "CrowdRuntime".to_string(),
        PropertyValue::Object(runtime_ref),
    );
    actor_props.insert("RootComponent".to_string(), PropertyValue::Object(root_ref));
    actor_props.insert(
        "Tags".to_string(),
        PropertyValue::Array(vec![PropertyValue::Name {
            index: tag_idx,
            number: 0,
        }]),
    );
    actor_props
}

fn build_crowd_ambient_sound_props(
    spec: &CrowdAmbientSoundSpec,
    audio_ref: i32,
    tag_idx: i32,
) -> BTreeMap<String, PropertyValue> {
    let (sy, cy) = (spec.yaw_deg * 0.5).to_radians().sin_cos();
    let hx = spec.half_extent_cm[0].abs().max(50.0);
    let hy = spec.half_extent_cm[1].abs().max(50.0);
    let hz = spec.half_extent_cm[2].abs().max(50.0);
    let max_xy = hx.hypot(hy);

    let mut obb_fields = BTreeMap::new();
    obb_fields.insert("Center".to_string(), PropertyValue::Vector3(spec.center_cm));
    obb_fields.insert(
        "Rotation".to_string(),
        PropertyValue::Quat([0.0, 0.0, sy, cy]),
    );
    obb_fields.insert("Extent".to_string(), PropertyValue::Vector3([hx, hy, hz]));

    let mut actor_props = BTreeMap::new();
    actor_props.insert(
        "Box".to_string(),
        PropertyValue::Box {
            min: [
                spec.center_cm[0] - max_xy,
                spec.center_cm[1] - max_xy,
                spec.center_cm[2] - hz,
            ],
            max: [
                spec.center_cm[0] + max_xy,
                spec.center_cm[1] + max_xy,
                spec.center_cm[2] + hz,
            ],
            is_valid: 1,
        },
    );
    actor_props.insert("bUseOrientedBox".to_string(), PropertyValue::Bool(true));
    actor_props.insert(
        "OrientedBox".to_string(),
        PropertyValue::Struct {
            struct_type: "CrowdAudioOrientedBox".to_string(),
            fields: obb_fields,
        },
    );
    actor_props.insert(
        "GroupSize".to_string(),
        PropertyValue::Int32(spec.group_size.max(1)),
    );
    actor_props.insert(
        "AudioComponent".to_string(),
        PropertyValue::Object(audio_ref),
    );
    actor_props.insert(
        "RootComponent".to_string(),
        PropertyValue::Object(audio_ref),
    );
    actor_props.insert(
        "Tags".to_string(),
        PropertyValue::Array(vec![PropertyValue::Name {
            index: tag_idx,
            number: 0,
        }]),
    );
    actor_props
}

fn build_crowd_transform_prop(location_cm: [f64; 3], yaw_deg: f64, scale: f64) -> PropertyValue {
    let (sy, cy) = (yaw_deg * 0.5).to_radians().sin_cos();
    let mut fields = BTreeMap::new();
    fields.insert(
        "Rotation".to_string(),
        PropertyValue::Quat([0.0, 0.0, sy, cy]),
    );
    fields.insert(
        "Translation".to_string(),
        PropertyValue::Vector3(location_cm),
    );
    fields.insert(
        "Scale3D".to_string(),
        PropertyValue::Vector3([scale, scale, scale]),
    );
    PropertyValue::Struct {
        struct_type: "Transform".to_string(),
        fields,
    }
}

fn build_crowd_attributes_prop(names: CrowdAttrNames) -> PropertyValue {
    // Stock ACR 0.7 cells (Wales/Greece) and working legacy exports emit "None" for
    // PropType, LookAtTrack, and LookAtStage (zero "True" entries); props such as Chair
    // and Smoke are carried solely in AdditionalMeshes.
    let mut pairs = vec![
        (
            PropertyValue::Name {
                index: names.prop_type,
                number: 0,
            },
            PropertyValue::Name {
                index: names.none,
                number: 0,
            },
        ),
        (
            PropertyValue::Name {
                index: names.look_at_track,
                number: 0,
            },
            PropertyValue::Name {
                index: names.none,
                number: 0,
            },
        ),
    ];
    if let Some(look_at_stage) = names.look_at_stage {
        pairs.push((
            PropertyValue::Name {
                index: look_at_stage,
                number: 0,
            },
            PropertyValue::Name {
                index: names.none,
                number: 0,
            },
        ));
    }
    let mut fields = BTreeMap::new();
    fields.insert("AttributesMap".to_string(), PropertyValue::Map(pairs));
    PropertyValue::Struct {
        struct_type: "CrowdSystemAttributes".to_string(),
        fields,
    }
}

/// Locate the `ULevel::Actors` (`TArray<AActor*>`) count offset inside `PersistentLevel` export bytes.
/// Anchors on the `URL.Protocol` (`07 00 00 00 "unreal\0"`) that immediately follows `Actors` in `ULevel::Serialize`.
fn locate_level_actors_array(level_bytes: &[u8]) -> Result<(usize, usize)> {
    const UNREAL_URL_PROTO: &[u8] = b"\x07\x00\x00\x00unreal\x00";
    let proto_pos = level_bytes
        .windows(UNREAL_URL_PROTO.len())
        .position(|w| w == UNREAL_URL_PROTO)
        .context("Failed to locate ULevel URL.Protocol ('unreal') in PersistentLevel export")?;

    // Walk backwards from proto_pos to find `count: i32` such that `arr_off + 4 + count * 4 == proto_pos`
    // and every element is a plausible FPackageIndex (0..=1_000_000).
    // Preceded by UObject::Serialize `bHasGuid == 0` (4 zero bytes) right before `arr_off`.
    // Keep the LARGEST match preceded by `bHasGuid == 0` because a null actor entry (0) inside
    // `Actors` followed by an export index equal to the remaining tail length would otherwise
    // create a spurious smaller suffix match!
    let mut best_with_guid: Option<(usize, usize)> = None;
    let mut best_any: Option<(usize, usize)> = None;
    for count in 0..=200_000usize {
        let needed = 4 + count * 4;
        if needed > proto_pos {
            break;
        }
        let arr_off = proto_pos - needed;
        let stored_cnt = LittleEndian::read_i32(&level_bytes[arr_off..arr_off + 4]);
        if stored_cnt as usize != count {
            continue;
        }
        // Validate every actor entry is non-negative and plausible
        let mut all_valid = true;
        for i in 0..count {
            let v = LittleEndian::read_i32(&level_bytes[arr_off + 4 + i * 4..arr_off + 8 + i * 4]);
            if !(0..=1_000_000).contains(&v) {
                all_valid = false;
                break;
            }
        }
        if !all_valid {
            continue;
        }
        if arr_off >= 4 && LittleEndian::read_i32(&level_bytes[arr_off - 4..arr_off]) == 0 {
            best_with_guid = Some((arr_off, count));
        }
        best_any = Some((arr_off, count));
    }

    best_with_guid
        .or(best_any)
        .context("Failed to locate ULevel::Actors array in PersistentLevel export")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::package::verify_package_identity;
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
    fn oracle_umap_roundtrip_and_compose_static_mesh_and_hism() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(donor_path) = find_limbo_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();

        let orig_umap = fs::read(&donor_path).unwrap();
        let orig_uexp = fs::read(donor_path.with_extension("uexp")).unwrap();

        // 1. Exact untargeted round-trip on real donor LimboLevel.umap
        let mut builder = UmapBuilder::from_donor_bytes(&orig_umap, &orig_uexp).unwrap();
        let orig_export_count = builder.header.exports.len();
        let orig_actors = builder.level_actors().unwrap();
        assert_eq!(orig_actors.len(), 6);

        let (rt_umap, rt_uexp) = builder.to_bytes().unwrap();
        assert_eq!(
            rt_uexp, orig_uexp,
            "donor .uexp must round-trip byte-for-byte"
        );
        assert_eq!(
            rt_umap.len(),
            orig_umap.len(),
            "donor .umap header size must match"
        );

        // 2. Retarget + add StaticMeshActor + add HISM actor
        builder.set_target_package("/Game/Levels/WrcgRustTestStage", "WrcgRustTestStage");

        let mut sm_spec = StaticMeshActorSpec::new(
            "TerrainTile_0_0",
            "/Game/Environments/WrcgDePanzerplatte/Meshes/SM_WrcgDePanzerplatteTerrain_0_0",
            "SM_WrcgDePanzerplatteTerrain_0_0",
        );
        sm_spec.location = [12800.0, -6400.0, 250.0];
        sm_spec.max_draw_distance = 150_000.0;
        sm_spec.override_materials.push((
            "/Game/Environments/WrcgDePanzerplatte/Materials/Terrain/MI_Terrain_0y0".to_string(),
            "MI_Terrain_0y0".to_string(),
        ));
        let (sm_actor_ref, sm_comp_ref) = builder.add_static_mesh_actor(&sm_spec, &usmap).unwrap();
        assert_eq!(sm_actor_ref as usize, orig_export_count + 1);
        assert_eq!(sm_comp_ref as usize, orig_export_count + 2);

        let hism_spec = HismActorSpec {
            actor_name: "WrcgVeg_TestPine".to_string(),
            component_name: "HISM_SM_TestPine".to_string(),
            mesh_package_path: "/Game/Environments/Test/SM_TestPine".to_string(),
            mesh_asset_name: "SM_TestPine".to_string(),
            override_materials: Vec::new(),
            sorted_instances: vec![0, 1],
            instance_reorder_table: vec![0, 1],
            num_built_instances: 2,
            instance_count_to_render: 2,
            occlusion_layer_num_nodes: 1,
            built_instance_bounds_min: [-100.0, -100.0, 0.0],
            built_instance_bounds_max: [100.0, 100.0, 500.0],
            mesh_bounds_origin: [0.0, 0.0, 250.0],
            mesh_bounds_extent: [50.0, 50.0, 250.0],
            mesh_bounds_radius: 260.0,
            start_cull_distance: 25_000,
            end_cull_distance: 50_000,
            render_flags: HismRenderFlags::tree(),
            hism_extras: vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x00, 0x00, 0x00],
        };
        let (hism_actor_ref, hism_comp_ref) = builder.add_hism_actor(&hism_spec, &usmap).unwrap();
        assert_eq!(hism_actor_ref as usize, orig_export_count + 3);
        assert_eq!(hism_comp_ref as usize, orig_export_count + 4);

        // Write to temp dir & verify package identity
        let tmp = std::env::temp_dir().join("ue_asset_umap_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgRustTestStage.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        // Reload and verify untargeted exports are still 100% byte-identical and new actors registered
        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        assert_eq!(
            reloaded.header.folder_name,
            "/Game/Levels/WrcgRustTestStage"
        );
        assert_eq!(
            reloaded.header.names_referenced_from_export_data_count as usize,
            reloaded.header.names.len()
        );
        assert_eq!(reloaded.header.exports.len(), orig_export_count + 4);

        let new_actors = reloaded.level_actors().unwrap();
        assert_eq!(new_actors.len(), orig_actors.len() + 2);
        assert_eq!(new_actors[orig_actors.len()], sm_actor_ref);
        assert_eq!(new_actors[orig_actors.len() + 1], hism_actor_ref);

        // Every untargeted donor export (all except PersistentLevel) must be byte-for-byte identical
        for i in 0..orig_export_count {
            if i != reloaded.persistent_level_export_idx {
                assert_eq!(
                    reloaded.exports_data[i], builder.exports_data[i],
                    "untargeted export {i} mutated"
                );
            }
        }
        // Verify raw HISM extras tail survived intact
        assert!(
            reloaded.exports_data[(hism_comp_ref - 1) as usize].ends_with(&hism_spec.hism_extras)
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn oracle_parse_full_cooked_panzerplatte_umap_header_and_actors() {
        let root = workspace_root();
        let path = root.join(
            "work/acr/mods/selected_stages/legacy/acr/Content/Levels/WrcgDePanzerplatte.umap",
        );
        if !path.is_file() {
            return;
        }
        let umap = UmapBuilder::open_donor(&path).unwrap();
        assert_eq!(umap.header.folder_name, "/Game/Levels/WrcgDePanzerplatte");
        let actors = umap.level_actors().unwrap();
        assert!(
            actors.len() > 1000,
            "expected >1000 actors, got {}",
            actors.len()
        );
    }

    fn assert_spine_actor_preserved(builder: &UmapBuilder, class_name: &str) {
        let actor_ref = builder
            .header
            .exports
            .iter()
            .enumerate()
            .find_map(|(i, e)| {
                (resolve_import_name(&builder.header, e.class_index) == Some(class_name))
                    .then_some((i + 1) as i32)
            })
            .unwrap_or_else(|| panic!("donor umap must contain {class_name}"));
        assert!(
            builder.level_actors().unwrap().contains(&actor_ref),
            "{class_name} must remain in PersistentLevel::Actors for FsmActionLoadRaceDataLayers"
        );
        let pl_exp = &builder.header.exports[builder.persistent_level_export_idx];
        let sbs = pl_exp.ser_before_ser_deps.max(0) as usize;
        let cbs = pl_exp.create_before_ser_deps.max(0) as usize;
        let first = pl_exp.first_export_dependency as usize;
        let cbs_slice = &builder.header.preload_dependencies[first + sbs..first + sbs + cbs];
        assert!(
            cbs_slice.contains(&actor_ref),
            "{class_name} must remain in PersistentLevel::create_before_ser_deps"
        );
    }

    #[test]
    fn oracle_acr07_spine_strips_wales_retargets_baked_data_and_updates_preload_deps() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let nc = root.join("work/acr/native-compat");
        let mut wales_path = None;
        if let Ok(entries) = fs::read_dir(&nc) {
            for e in entries.flatten() {
                let cand = e
                    .path()
                    .join("templates/acr/Content/Levels/WalesS4HafrenSouth.umap");
                if cand.is_file() {
                    wales_path = Some(cand);
                    break;
                }
            }
        }
        let Some(wales_path) = wales_path else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        let orig_actor_count = builder.level_actors().unwrap().len();
        builder.set_target_package("/Game/Levels/WrcgSpineTest", "WrcgSpineTest");
        let kept = builder
            .prepare_acr07_stage_spine(
                "/Game/Environments/WrcgSpineTest/DataAssets/DA_WrcgSpineTestBakedData",
                "DA_WrcgSpineTestBakedData",
            )
            .unwrap();
        assert!(
            kept >= 20 && kept < orig_actor_count,
            "expected >=20 Kunos DM spine actors and fewer than original {orig_actor_count}, got {kept}"
        );
        assert_spine_actor_preserved(&builder, "WorldDataLayers");
        assert_spine_actor_preserved(&builder, "GameConfigurator");
        let hash_idx = builder
            .header
            .exports
            .iter()
            .position(|e| {
                resolve_import_name(&builder.header, e.class_index)
                    == Some("WorldPartitionRuntimeSpatialHash")
            })
            .expect("donor umap must contain WorldPartitionRuntimeSpatialHash");
        assert_eq!(
            builder.exports_data[hash_idx],
            vec![0x00, 0x01, 0x00, 0x00, 0x00, 0x00]
        );

        let sm_spec = StaticMeshActorSpec::new(
            "SpineTestTile_0",
            "/Game/Environments/WrcgSpineTest/Meshes/SM_Test",
            "SM_Test",
        );
        let (actor_ref, comp_ref) = builder.add_static_mesh_actor(&sm_spec, &usmap).unwrap();

        // Verify cooked AActor tail (1i32 + FString + 32B GUIDs) & 20B StaticMeshComponent tail
        let actor_bytes = &builder.exports_data[(actor_ref - 1) as usize];
        assert!(
            actor_bytes.len() >= 40 + "SpineTestTile_0".len(),
            "AActor export missing cooked UE 5.6 actor tail"
        );
        let comp_bytes = &builder.exports_data[(comp_ref - 1) as usize];
        let expected_smc_tail: Vec<u8> = [0i32, 0, 0, 1, 0]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        assert!(
            comp_bytes.ends_with(&expected_smc_tail),
            "StaticMeshComponent missing 20-byte UE 5.6 trailer"
        );

        let (umap_bytes, uexp_bytes) = builder.to_bytes().unwrap();
        let reloaded = UmapBuilder::from_donor_bytes(&umap_bytes, &uexp_bytes).unwrap();
        let pl_exp = &reloaded.header.exports[reloaded.persistent_level_export_idx];
        let first = pl_exp.first_export_dependency as usize;
        let cbs_end = first + (pl_exp.ser_before_ser_deps + pl_exp.create_before_ser_deps) as usize;
        assert!(
            reloaded.header.preload_dependencies[first..cbs_end].contains(&actor_ref),
            "PersistentLevel create_before_ser_deps must contain newly added actor ref {actor_ref}"
        );
    }

    fn find_wales_donor(root: &Path) -> Option<PathBuf> {
        let nc = root.join("work/acr/native-compat");
        let entries = fs::read_dir(&nc).ok()?;
        for e in entries.flatten() {
            let cand = e
                .path()
                .join("templates/acr/Content/Levels/WalesS4HafrenSouth.umap");
            if cand.is_file() {
                return Some(cand);
            }
        }
        None
    }

    fn read_spine_component_props(
        reloaded: &UmapBuilder,
        actor_ref: i32,
        cls: &str,
        usmap: &Usmap,
    ) -> BTreeMap<String, PropertyValue> {
        let comp_idx = reloaded
            .find_actor_root_component_idx(actor_ref, cls, usmap)
            .expect("spine actor must have root component");
        let comp_cls = resolve_import_name(
            &reloaded.header,
            reloaded.header.exports[comp_idx].class_index,
        )
        .unwrap_or("SceneComponent");
        let schema = if usmap.get_schema(comp_cls).is_some() {
            comp_cls
        } else {
            "SceneComponent"
        };
        let mut pos = 0usize;
        read_unversioned_properties(&reloaded.exports_data[comp_idx], &mut pos, usmap, schema)
            .unwrap()
    }

    #[test]
    fn oracle_reposition_spine_actors_moves_wales_spine_to_stage_start() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder
            .prepare_acr07_stage_spine(
                "/Game/Environments/WrcgSpineTest/DataAssets/DA_WrcgSpineTestBakedData",
                "DA_WrcgSpineTestBakedData",
            )
            .unwrap();

        let start_loc = [12_345.0, -6_789.0, 420.0];
        let start_yaw = 90.0;
        let moved = builder
            .reposition_spine_actors(start_loc, start_yaw, &usmap)
            .unwrap();
        assert!(
            moved >= 3,
            "expected at least 3 Wales spine actors repositioned, got {moved}"
        );

        let (umap_bytes, uexp_bytes) = builder.to_bytes().unwrap();
        let reloaded = UmapBuilder::from_donor_bytes(&umap_bytes, &uexp_bytes).unwrap();
        let mut checked = [false; 3];

        for actor_ref in reloaded.level_actors().unwrap() {
            if actor_ref <= 0 {
                continue;
            }
            let actor_idx = (actor_ref - 1) as usize;
            let cls = resolve_import_name(
                &reloaded.header,
                reloaded.header.exports[actor_idx].class_index,
            )
            .unwrap_or("");
            if !matches!(
                cls,
                "PhysicsWorldBounds"
                    | "BC_PlayerStartsManager_C"
                    | "ServiceParkTargetPoint"
                    | "BC_RefuelZoneTargetPoint_C"
            ) {
                continue;
            }
            let props = read_spine_component_props(&reloaded, actor_ref, cls, &usmap);
            let Some(PropertyValue::Vector3(loc)) = props.get("RelativeLocation") else {
                panic!("repositioned {cls} missing RelativeLocation");
            };
            match cls {
                "PhysicsWorldBounds" => {
                    assert_eq!(*loc, [0.0, 0.0, 0.0]);
                    checked[0] = true;
                }
                "BC_PlayerStartsManager_C" => {
                    assert_eq!(*loc, start_loc);
                    assert_eq!(
                        props.get("RelativeRotation"),
                        Some(&PropertyValue::Rotator([0.0, start_yaw, 0.0]))
                    );
                    checked[1] = true;
                }
                "ServiceParkTargetPoint" | "BC_RefuelZoneTargetPoint_C" => {
                    assert!((loc[0] - start_loc[0]).abs() < 1e-6);
                    assert!((loc[1] - (start_loc[1] - 2_000.0)).abs() < 1e-6);
                    assert!((loc[2] - start_loc[2]).abs() < 1e-6);
                    checked[2] = true;
                }
                _ => {}
            }
        }
        assert!(
            checked.iter().all(|&c| c),
            "Not all target spine classes repositioned: {checked:?}"
        );
    }

    #[test]
    fn oracle_reposition_spine_actors_with_anchors_sets_distinct_sp_and_start_targets() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder
            .prepare_acr07_stage_spine(
                "/Game/Environments/WrcgAnchorTest/DataAssets/DA_WrcgAnchorTestBakedData",
                "DA_WrcgAnchorTestBakedData",
            )
            .unwrap();

        let anchors = StageSpineAnchors {
            start_location_cm: [10_000.0, -5_000.0, 215.0],
            start_yaw_deg: 25.0,
            service_park_location_cm: [8_100.0, -4_200.0, 485.0],
            service_park_yaw_deg: 52.5,
            refuel_zone_location_cm: [8_350.0, -4_050.0, 490.0],
            refuel_zone_yaw_deg: 48.0,
        };
        builder
            .reposition_spine_actors_with_anchors(&anchors, &usmap)
            .unwrap();

        let (umap_bytes, uexp_bytes) = builder.to_bytes().unwrap();
        let reloaded = UmapBuilder::from_donor_bytes(&umap_bytes, &uexp_bytes).unwrap();
        let mut seen = [false; 4];
        for actor_ref in reloaded.level_actors().unwrap() {
            if actor_ref <= 0 {
                continue;
            }
            let cls = resolve_import_name(
                &reloaded.header,
                reloaded.header.exports[(actor_ref - 1) as usize].class_index,
            )
            .unwrap_or("");
            match cls {
                "PhysicsWorldBounds" => {
                    let props = read_spine_component_props(&reloaded, actor_ref, cls, &usmap);
                    assert_eq!(
                        props.get("RelativeLocation"),
                        Some(&PropertyValue::Vector3([0.0, 0.0, 0.0]))
                    );
                    seen[0] = true;
                }
                "BC_PlayerStartsManager_C" => {
                    let props = read_spine_component_props(&reloaded, actor_ref, cls, &usmap);
                    assert_eq!(
                        props.get("RelativeLocation"),
                        Some(&PropertyValue::Vector3(anchors.start_location_cm))
                    );
                    assert_eq!(
                        props.get("RelativeRotation"),
                        Some(&PropertyValue::Rotator([0.0, anchors.start_yaw_deg, 0.0]))
                    );
                    seen[1] = true;
                }
                "ServiceParkTargetPoint" => {
                    let props = read_spine_component_props(&reloaded, actor_ref, cls, &usmap);
                    assert_eq!(
                        props.get("RelativeLocation"),
                        Some(&PropertyValue::Vector3(anchors.service_park_location_cm))
                    );
                    assert_eq!(
                        props.get("RelativeRotation"),
                        Some(&PropertyValue::Rotator([
                            0.0,
                            anchors.service_park_yaw_deg,
                            0.0
                        ]))
                    );
                    seen[2] = true;
                }
                "BC_RefuelZoneTargetPoint_C" => {
                    let props = read_spine_component_props(&reloaded, actor_ref, cls, &usmap);
                    assert_eq!(
                        props.get("RelativeLocation"),
                        Some(&PropertyValue::Vector3(anchors.refuel_zone_location_cm))
                    );
                    assert_eq!(
                        props.get("RelativeRotation"),
                        Some(&PropertyValue::Rotator([
                            0.0,
                            anchors.refuel_zone_yaw_deg,
                            0.0
                        ]))
                    );
                    seen[3] = true;
                }
                _ => {}
            }
        }
        assert!(
            seen.iter().all(|&s| s),
            "Missing expected repositioned spine actors: {seen:?}"
        );
    }

    #[test]
    fn oracle_add_limbo_plane_actor_matches_stock_limbo_level() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder
            .prepare_acr07_stage_spine(
                "/Game/Environments/WrcgLimboTest/DataAssets/DA_WrcgLimboTestBakedData",
                "DA_WrcgLimboTestBakedData",
            )
            .unwrap();

        let target_z = builder
            .find_limbo_target_point_z_cm(&usmap)
            .expect("WalesS4 donor must keep AcrTargetPoint");
        assert!((target_z - (-199_700.0)).abs() < 1e-3);

        let (actor_ref, comp_ref) = builder.add_limbo_plane_actor(&usmap).unwrap();
        // Second call must be idempotent.
        assert_eq!(
            builder.add_limbo_plane_actor(&usmap).unwrap(),
            (actor_ref, comp_ref)
        );

        let (umap_bytes, uexp_bytes) = builder.to_bytes().unwrap();
        let reloaded = UmapBuilder::from_donor_bytes(&umap_bytes, &uexp_bytes).unwrap();
        assert!(reloaded.level_actors().unwrap().contains(&actor_ref));

        let actor_exp = &reloaded.header.exports[(actor_ref - 1) as usize];
        let comp_exp = &reloaded.header.exports[(comp_ref - 1) as usize];
        assert_eq!(
            reloaded.header.names[actor_exp.object_name.0 as usize],
            LIMBO_PLANE_ACTOR_NAME
        );
        assert_eq!(comp_exp.outer_index, actor_ref);

        let mut apos = 0usize;
        let actor_props = read_unversioned_properties(
            &reloaded.exports_data[(actor_ref - 1) as usize],
            &mut apos,
            &usmap,
            "StaticMeshActor",
        )
        .unwrap();
        assert_eq!(
            actor_props.get("StaticMeshComponent"),
            Some(&PropertyValue::Object(comp_ref))
        );
        assert_eq!(
            actor_props.get("RootComponent"),
            Some(&PropertyValue::Object(comp_ref))
        );
        assert_single_name_tag(&reloaded, &actor_props, "Tags", "DontCullCollider");

        let mut cpos = 0usize;
        let comp_props = read_unversioned_properties(
            &reloaded.exports_data[(comp_ref - 1) as usize],
            &mut cpos,
            &usmap,
            "StaticMeshComponent",
        )
        .unwrap();
        assert_eq!(
            comp_props.get("RelativeLocation"),
            Some(&PropertyValue::Vector3([0.0, 0.0, target_z - 300.0]))
        );
        let (mesh_imp, pm_imp) = assert_limbo_plane_imports(&reloaded, &comp_props);
        assert_single_name_tag(&reloaded, &comp_props, "ComponentTags", "Limbo");

        assert_eq!(comp_exp.create_before_ser_deps, 2);
        let dep_start = comp_exp.first_export_dependency as usize;
        assert_eq!(
            &reloaded.header.preload_dependencies[dep_start..dep_start + 2],
            &[mesh_imp, pm_imp]
        );
        assert_eq!(
            &reloaded.exports_data[(comp_ref - 1) as usize][cpos..],
            &[0u8; 12]
                .into_iter()
                .chain(1i32.to_le_bytes())
                .chain(0i32.to_le_bytes())
                .collect::<Vec<_>>()[..]
        );
    }

    fn assert_limbo_plane_imports(
        reloaded: &UmapBuilder,
        comp_props: &BTreeMap<String, PropertyValue>,
    ) -> (i32, i32) {
        let Some(PropertyValue::Object(mesh_imp)) = comp_props.get("StaticMesh") else {
            panic!("SM_LimboPlane component missing StaticMesh");
        };
        assert_eq!(
            resolve_import_name(&reloaded.header, *mesh_imp),
            Some(LIMBO_PLANE_MESH_NAME)
        );
        let Some(PropertyValue::Struct { fields, .. }) = comp_props.get("BodyInstance") else {
            panic!("SM_LimboPlane component missing BodyInstance");
        };
        let Some(PropertyValue::Object(pm_imp)) = fields.get("PhysMaterialOverride") else {
            panic!("SM_LimboPlane BodyInstance missing PhysMaterialOverride");
        };
        assert_eq!(
            resolve_import_name(&reloaded.header, *pm_imp),
            Some(LIMBO_PLANE_PHYSMAT_NAME)
        );
        let pm_entry = &reloaded.header.imports[(-*pm_imp - 1) as usize];
        assert_eq!(
            reloaded.header.names[pm_entry.class_package.0 as usize],
            "/Script/dmphysics"
        );
        assert_eq!(
            reloaded.header.names[pm_entry.class_name.0 as usize],
            "DMPhysicalMaterial"
        );
        (*mesh_imp, *pm_imp)
    }

    fn assert_single_name_tag(
        reloaded: &UmapBuilder,
        props: &BTreeMap<String, PropertyValue>,
        key: &str,
        expected: &str,
    ) {
        let Some(PropertyValue::Array(tags)) = props.get(key) else {
            panic!("missing {key}");
        };
        assert_eq!(tags.len(), 1);
        let Some(PropertyValue::Name { index, .. }) = tags.first() else {
            panic!("{key} element must be FName");
        };
        assert_eq!(reloaded.header.names[*index as usize], expected);
    }

    #[test]
    fn oracle_prepare_acr07_stage_spine_strips_all_donor_level_refs() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder.set_target_package("/Game/Levels/WrcgTestStage", "WrcgTestStage");
        builder
            .prepare_acr07_stage_spine(
                "/Game/Environments/WrcgTestStage/DataAssets/DA_WrcgTestStageBakedData",
                "DA_WrcgTestStageBakedData",
            )
            .unwrap();
        builder.add_limbo_plane_actor(&usmap).unwrap();

        let (umap_bytes, uexp_bytes) = builder.to_bytes().unwrap();
        let reloaded = UmapBuilder::from_donor_bytes(&umap_bytes, &uexp_bytes).unwrap();
        let donor_pkg_idx = reloaded
            .header
            .find_name("/Game/Levels/WalesS4HafrenSouth")
            .unwrap();
        let donor_world_idx = reloaded.header.find_name("WalesS4HafrenSouth").unwrap();
        let target_pkg_idx = reloaded
            .header
            .find_name("/Game/Levels/WrcgTestStage")
            .unwrap();
        let target_world_idx = reloaded.header.find_name("WrcgTestStage").unwrap();

        let mut donor_needle = [0u8; 16];
        donor_needle[0..4].copy_from_slice(&donor_pkg_idx.to_le_bytes());
        donor_needle[8..12].copy_from_slice(&donor_world_idx.to_le_bytes());
        let mut target_needle = [0u8; 16];
        target_needle[0..4].copy_from_slice(&target_pkg_idx.to_le_bytes());
        target_needle[8..12].copy_from_slice(&target_world_idx.to_le_bytes());

        assert_wp_policy_and_preload_clean(&reloaded, target_pkg_idx, target_world_idx);
        assert_kept_exports_retargeted(&reloaded, donor_needle, target_needle, &usmap);

        // Verify dead Wales donor foliage HISM/ReplaceableFoliageISMC tails were stripped with
        // valid empty headers, preserved donor export count (+2 for add_limbo_plane_actor),
        // zero dangling refs, and >20 MiB savings.
        let orig = UmapBuilder::open_donor(&wales_path).unwrap();
        let (_orig_umap, orig_uexp) = orig.to_bytes().unwrap();
        assert_eq!(reloaded.header.exports.len(), orig.header.exports.len() + 2);
        let saved_bytes = orig_uexp.len().saturating_sub(uexp_bytes.len());
        assert!(
            saved_bytes > 20 * 1024 * 1024,
            "expected >20 MiB dead HISM savings, got {saved_bytes} bytes"
        );
        for exp in &reloaded.header.exports {
            for r in [
                exp.class_index,
                exp.super_index,
                exp.template_index,
                exp.outer_index,
            ] {
                if r > 0 {
                    assert!((r as usize) <= reloaded.header.exports.len());
                } else if r < 0 {
                    assert!(((-r) as usize) <= reloaded.header.imports.len());
                }
            }
            if exp.first_export_dependency >= 0 {
                let f = exp.first_export_dependency as usize;
                let tot = (exp.ser_before_ser_deps.max(0)
                    + exp.create_before_ser_deps.max(0)
                    + exp.ser_before_create_deps.max(0)
                    + exp.create_before_create_deps.max(0)) as usize;
                assert!(f + tot <= reloaded.header.preload_dependencies.len());
                for &d in &reloaded.header.preload_dependencies[f..f + tot] {
                    if d > 0 {
                        assert!((d as usize) <= reloaded.header.exports.len());
                    } else if d < 0 {
                        assert!(((-d) as usize) <= reloaded.header.imports.len());
                    }
                }
            }
        }
        let mut emptied_hisims = 0usize;
        for (idx, exp) in reloaded.header.exports.iter().enumerate() {
            if matches!(
                resolve_import_name(&reloaded.header, exp.class_index),
                Some("HierarchicalInstancedStaticMeshComponent" | "ReplaceableFoliageISMC")
            ) {
                let payload = &reloaded.exports_data[idx];
                assert!(
                    payload.ends_with(
                        &[1i32, 128, 0, 4, 0, 0, 64, 0]
                            .into_iter()
                            .flat_map(i32::to_le_bytes)
                            .collect::<Vec<u8>>()
                    ),
                    "dead HISM export[{}] missing valid empty bulk tail",
                    idx + 1
                );
                emptied_hisims += 1;
            }
        }
        assert!(
            emptied_hisims >= 200,
            "expected >=200 emptied dead HISM/ReplaceableFoliageISMC exports, got {emptied_hisims}"
        );
    }

    fn assert_wp_policy_and_preload_clean(
        reloaded: &UmapBuilder,
        target_pkg_idx: i32,
        target_world_idx: i32,
    ) {
        let banned: HashSet<i32> = reloaded
            .header
            .exports
            .iter()
            .enumerate()
            .filter_map(|(idx, exp)| {
                matches!(
                    resolve_import_name(&reloaded.header, exp.class_index),
                    Some(
                        "WorldPartitionLevelStreamingDynamic"
                            | "WorldPartitionRuntimeLevelStreamingCell"
                            | "WorldPartitionRuntimeCellDataSpatialHash"
                    )
                )
                .then_some((idx + 1) as i32)
            })
            .collect();
        assert!(
            !banned.is_empty(),
            "donor must contain WP streaming exports"
        );

        let mut policy_count = 0usize;
        for (idx, exp) in reloaded.header.exports.iter().enumerate() {
            let exp_ref = (idx + 1) as i32;
            let cls = resolve_import_name(&reloaded.header, exp.class_index);
            if cls == Some("WorldPartitionLevelStreamingPolicy") {
                policy_count += 1;
                let expected =
                    build_empty_streaming_policy_payload(target_pkg_idx, target_world_idx);
                assert_eq!(reloaded.exports_data[idx], expected);
                assert_eq!(expected.len(), 27);
            }
            if banned.contains(&exp_ref) || exp.first_export_dependency < 0 {
                continue;
            }
            let first = exp.first_export_dependency as usize;
            let total = exp.ser_before_ser_deps.max(0) as usize
                + exp.create_before_ser_deps.max(0) as usize;
            for dep in &reloaded.header.preload_dependencies[first..first + total] {
                assert!(
                    !banned.contains(dep),
                    "kept export {idx} ({cls:?}) still preload-depends on banned WP export {dep}"
                );
            }
        }
        assert_eq!(policy_count, 1);
    }

    fn assert_kept_exports_retargeted(
        reloaded: &UmapBuilder,
        donor_needle: [u8; 16],
        target_needle: [u8; 16],
        usmap: &Usmap,
    ) {
        let mut kept: HashSet<i32> = reloaded
            .level_actors()
            .unwrap()
            .into_iter()
            .filter(|&r| r > 0)
            .collect();
        kept.insert((reloaded.persistent_level_export_idx + 1) as i32);
        if let Some(wi) = reloaded.world_export_idx {
            kept.insert((wi + 1) as i32);
        }
        for (idx, exp) in reloaded.header.exports.iter().enumerate() {
            if matches!(
                resolve_import_name(&reloaded.header, exp.class_index),
                Some(
                    "WorldPartition"
                        | "WorldPartitionLevelStreamingPolicy"
                        | "WorldPartitionRuntimeSpatialHash"
                        | "WorldDataLayers"
                        | "GameConfigurator"
                )
            ) {
                kept.insert((idx + 1) as i32);
            }
        }
        loop {
            let mut added = false;
            for (idx, exp) in reloaded.header.exports.iter().enumerate() {
                let r = (idx + 1) as i32;
                if !kept.contains(&r) && exp.outer_index > 0 && kept.contains(&exp.outer_index) {
                    kept.insert(r);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }

        let mut seen_classes = HashSet::new();
        let mut saw_volumetric_cloud = false;
        for &exp_ref in &kept {
            let idx = (exp_ref - 1) as usize;
            let cls =
                resolve_import_name(&reloaded.header, reloaded.header.exports[idx].class_index)
                    .unwrap_or("");
            seen_classes.insert(cls);
            let data = &reloaded.exports_data[idx];
            assert!(
                !data.windows(16).any(|w| w == donor_needle),
                "kept export {idx} ({cls}) still holds donor FTopLevelAssetPath"
            );
            if cls == "VolumetricCloudComponent" {
                saw_volumetric_cloud = true;
                assert!(
                    data.windows(16).any(|w| w == target_needle),
                    "VolumetricCloudComponent must point to target stage world"
                );
            }
        }
        assert!(
            saw_volumetric_cloud,
            "VolumetricCloudComponent must be kept"
        );
        for required in [
            "WorldDataLayers",
            "GameConfigurator",
            "WorldPartition",
            "AcrTargetPoint",
        ] {
            assert!(seen_classes.contains(required), "missing {required}");
        }
        assert!(
            reloaded
                .find_limbo_target_point_z_cm(usmap)
                .is_some_and(|z| (z - (-199_700.0)).abs() < 1e-3)
        );
        assert!(reloaded.find_existing_limbo_plane_actor().is_some());
    }

    #[test]
    fn static_mesh_actor_transform_and_multi_slot_override_materials_roundtrip() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(donor_path) = find_limbo_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&donor_path).unwrap();
        builder.set_target_package(
            "/Game/Levels/WrcgPropTransformTest",
            "WrcgPropTransformTest",
        );

        let mut spec = StaticMeshActorSpec::new(
            "PropArch_01",
            "/Game/Environments/Test/Props/SM_ArchStart",
            "SM_ArchStart",
        );
        spec.location = [-58_520.25, 14_310.5, 3_100.75];
        spec.rotation = [-4.25, 137.5, 2.75];
        spec.scale = [1.25, -0.85, 1.5];
        spec.max_draw_distance = 75_000.0;
        spec.cast_shadow = false;
        spec.override_materials = vec![
            (
                "/Game/Environments/Test/Materials/MI_ArchFrame".to_string(),
                "MI_ArchFrame".to_string(),
            ),
            (
                "/Game/Environments/Test/Materials/MI_ArchBanner".to_string(),
                "MI_ArchBanner".to_string(),
            ),
            (
                "/Game/Environments/Test/Materials/MI_ArchNet".to_string(),
                "MI_ArchNet".to_string(),
            ),
        ];

        let (_actor_ref, comp_ref) = builder.add_static_mesh_actor(&spec, &usmap).unwrap();

        let tmp = std::env::temp_dir().join("ue_asset_sm_actor_xform_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgPropTransformTest.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        let comp_bytes = &reloaded.exports_data[(comp_ref - 1) as usize];
        let mut pos = 0usize;
        let props =
            read_unversioned_properties(comp_bytes, &mut pos, &usmap, "StaticMeshComponent")
                .unwrap();

        assert_eq!(
            props.get("RelativeLocation"),
            Some(&PropertyValue::Vector3(spec.location))
        );
        assert_eq!(
            props.get("RelativeRotation"),
            Some(&PropertyValue::Rotator(spec.rotation))
        );
        assert_eq!(
            props.get("RelativeScale3D"),
            Some(&PropertyValue::Vector3(spec.scale))
        );
        assert_eq!(
            props.get("LDMaxDrawDistance"),
            Some(&PropertyValue::Float(75_000.0))
        );
        assert_eq!(
            props.get("CachedMaxDrawDistance"),
            Some(&PropertyValue::Float(75_000.0))
        );
        assert_eq!(props.get("CastShadow"), Some(&PropertyValue::Bool(false)));
        match props.get("OverrideMaterials") {
            Some(PropertyValue::Array(mats)) => {
                assert_eq!(mats.len(), 3);
                for item in mats {
                    assert!(matches!(item, PropertyValue::Object(r) if *r < 0));
                }
            }
            other => panic!("expected 3 OverrideMaterials, got {other:?}"),
        }
        let expected_tail: Vec<u8> = [0i32, 0, 0, 1, 0]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        assert_eq!(&comp_bytes[pos..], expected_tail.as_slice());

        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn oracle_supernova_runtime_actors_on_wales_spine() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder.set_target_package("/Game/Levels/WrcgSupernovaActors", "WrcgSupernovaActors");
        builder
            .prepare_acr07_stage_spine(
                "/Game/Environments/WrcgSupernovaActors/DataAssets/DA_WrcgSupernovaActorsBakedData",
                "DA_WrcgSupernovaActorsBakedData",
            )
            .unwrap();

        assert!(
            builder
                .patch_dm_sky_location(49.612, 7.318, 8, 22, &usmap)
                .unwrap()
        );
        let (refl_actor, refl_comp) = builder
            .add_box_reflection_capture(
                &ReflectionCaptureSpec::new("RoadRefl_001", [5_000.0, 200.0, 350.0], 18.5),
                &usmap,
            )
            .unwrap();
        let (occ_actor, occ_comp) = builder
            .add_weather_occlusion_volume(
                &WeatherOcclusionSpec {
                    actor_name: "TunnelWeatherOcc_001".to_string(),
                    location: [12_000.0, -500.0, 300.0],
                    rotation: [0.0, 45.0, 0.0],
                    extent_cm: [2_500.0, 900.0, 500.0],
                },
                &usmap,
            )
            .unwrap();
        let (crowd_actor, crowd_root) = builder
            .add_crowd_spawner(&sample_highres_crowd_spawner_spec("CrowdZone_001"), &usmap)
            .unwrap();
        assert_eq!(builder.neutralize_donor_baked_lighting(&usmap).unwrap(), 3);
        let (light_actor, light_comp) = builder
            .add_night_light(
                &NightLightSpec {
                    actor_name: "StartFloodLight_001".to_string(),
                    kind: NightLightKind::Spot {
                        inner_cone_deg: 28.0,
                        outer_cone_deg: 55.0,
                    },
                    location_cm: [100.0, 400.0, 650.0],
                    rotation_deg: [-75.0, 12.0, 0.0],
                    intensity: 8_500.0,
                    attenuation_radius_cm: 2_400.0,
                    color_bgra: [190, 230, 255, 255],
                    temperature_k: Some(3_400.0),
                    max_draw_distance_cm: 35_000.0,
                    cast_shadows: false,
                },
                &usmap,
            )
            .unwrap();

        let tmp = std::env::temp_dir().join("ue_asset_supernova_actors_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgSupernovaActors.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        verify_supernova_actors_reloaded(
            &reloaded,
            &usmap,
            [refl_actor, occ_actor, crowd_actor, light_actor],
            (refl_comp, occ_comp, light_comp),
        );
        verify_crowd_spawner_four_subobjects(&reloaded, crowd_actor, crowd_root, &usmap);
        verify_neutralized_baked_lighting(&reloaded, &usmap);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn sample_highres_crowd_spawner_spec(actor_name: &str) -> CrowdSpawnerSpec {
        CrowdSpawnerSpec {
            actor_name: actor_name.to_string(),
            location_cm: [8_000.0, 1_100.0, 210.0],
            yaw_deg: -90.0,
            setup_tag: "HighResCrowdSetup".to_string(),
            max_look_at_travel_cm: None,
            elements: vec![CrowdElementSpec {
                location_cm: [200.0, 50.0, 0.0],
                yaw_deg: 15.0,
                scale: 1.0,
                representation_id: "Head008".to_string(),
                element_customizations: Vec::new(),
                additional_meshes: vec![
                    CrowdAdditionalMeshSpec {
                        representation_id: "RainHat".to_string(),
                        customizations: vec![("HatColors".to_string(), 1)],
                    },
                    CrowdAdditionalMeshSpec {
                        representation_id: "CrowdSpringMale01".to_string(),
                        customizations: vec![("Clothes".to_string(), 4)],
                    },
                ],
                animation_bucket_id: 0,
                slope_degrees: Some(3.5),
                look_at_track: false,
                prop_type: CrowdPropType::None,
            }],
        }
    }

    fn verify_crowd_spawner_four_subobjects(
        reloaded: &UmapBuilder,
        crowd_actor: i32,
        crowd_root: i32,
        usmap: &Usmap,
    ) {
        let mut ap = 0usize;
        let aprops = read_unversioned_properties(
            &reloaded.exports_data[(crowd_actor - 1) as usize],
            &mut ap,
            usmap,
            "BC_CrowdSystemSpawnerBakedActor_C",
        )
        .unwrap();
        assert_eq!(
            aprops.get("RootComponent"),
            Some(&PropertyValue::Object(crowd_root))
        );
        assert!(aprops.contains_key("SpawnerComponent"));
        assert!(aprops.contains_key("CrowdAnimation"));
        assert!(aprops.contains_key("CrowdRuntime"));
        match aprops.get("BakedSpawnData") {
            Some(PropertyValue::Struct { fields, .. }) => {
                match fields.get("SetupTag") {
                    Some(PropertyValue::Name { index, .. }) => {
                        assert_eq!(reloaded.header.name_at(*index), Some("HighResCrowdSetup"));
                    }
                    other => panic!("unexpected SetupTag: {other:?}"),
                }
                match fields.get("Elements") {
                    Some(PropertyValue::Array(els)) => assert_eq!(els.len(), 1),
                    other => panic!("unexpected Elements: {other:?}"),
                }
            }
            other => panic!("missing BakedSpawnData: {other:?}"),
        }

        let children: Vec<&str> = reloaded
            .header
            .exports
            .iter()
            .filter(|e| e.outer_index == crowd_actor)
            .map(|e| {
                assert_eq!(e.object_flags, 0x0004_0008);
                reloaded.header.name_at(e.object_name.0).unwrap()
            })
            .collect();
        assert_eq!(
            children,
            vec![
                "Crowd Animation",
                "Mass Spawner Component",
                "Crowd Runtime",
                "Root",
            ]
        );
    }

    fn verify_neutralized_baked_lighting(reloaded: &UmapBuilder, usmap: &Usmap) {
        let mut checked_sun = false;
        let mut checked_skylights = 0usize;
        for (i, exp) in reloaded.header.exports.iter().enumerate() {
            let cls = resolve_import_name(&reloaded.header, exp.class_index).unwrap_or("");
            let name = reloaded.header.name_at(exp.object_name.0).unwrap_or("");
            if cls == "DirectionalLightComponent" && name == "Sun" {
                let mut p = 0usize;
                let props = read_unversioned_properties(
                    &reloaded.exports_data[i],
                    &mut p,
                    usmap,
                    "DirectionalLightComponent",
                )
                .unwrap();
                assert_eq!(
                    props.get("bUsePrecomputedShadows"),
                    Some(&PropertyValue::Bool(false))
                );
                assert!(!props.contains_key("PrecomputedShadowsMaps"));
                checked_sun = true;
            } else if cls == "SkyLightComponent" {
                let mut p = 0usize;
                let props = read_unversioned_properties(
                    &reloaded.exports_data[i],
                    &mut p,
                    usmap,
                    "SkyLightComponent",
                )
                .unwrap();
                assert_eq!(props.get("DMNumBrickLODs"), Some(&PropertyValue::Int32(0)));
                for banned in [
                    "DMIndirectionMap",
                    "DMProbeZOffsetMap",
                    "DMSHTextures",
                    "DMGlobalBounds",
                ] {
                    assert!(
                        !props.contains_key(banned),
                        "SkyLight still contains baked probe field {banned}"
                    );
                }
                if props.contains_key("Intensity") {
                    assert!(
                        matches!(
                            props.get("Intensity"),
                            Some(PropertyValue::Float(v)) if (*v - CALIBRATED_SKYLIGHT_INTENSITY).abs() < 1e-5
                        ),
                        "Captured SkyLight Intensity must be calibrated to {CALIBRATED_SKYLIGHT_INTENSITY}"
                    );
                }
                if props.contains_key("LowerHemisphereColor") {
                    assert_eq!(
                        props.get("LowerHemisphereColor"),
                        Some(&PropertyValue::LinearColor(
                            CALIBRATED_SKYLIGHT_LOWER_HEMISPHERE_COLOR
                        ))
                    );
                }
                checked_skylights += 1;
            }
        }
        assert!(checked_sun, "Sun DirectionalLightComponent not found");
        assert_eq!(checked_skylights, 2, "expected 2 SkyLightComponents");
    }

    fn verify_supernova_actors_reloaded(
        reloaded: &UmapBuilder,
        usmap: &Usmap,
        actor_refs: [i32; 4],
        comp_refs: (i32, i32, i32),
    ) {
        let (refl_comp, occ_comp, light_comp) = comp_refs;
        let actors = reloaded.level_actors().unwrap();
        for aref in actor_refs {
            assert!(
                actors.contains(&aref),
                "actor ref {aref} missing from PersistentLevel"
            );
        }
        let pl = &reloaded.header.exports[reloaded.persistent_level_export_idx];
        let dep_start = pl.first_export_dependency as usize;
        let cbs_end = dep_start + (pl.ser_before_ser_deps + pl.create_before_ser_deps) as usize;
        for aref in actor_refs {
            assert!(
                reloaded.header.preload_dependencies[dep_start..cbs_end].contains(&aref),
                "actor ref {aref} missing from PersistentLevel preload_dependencies"
            );
        }

        // Verify GPS patched on BC_DMSky_Candidate_C
        let sky_idx = reloaded
            .header
            .exports
            .iter()
            .position(|e| {
                resolve_import_name(&reloaded.header, e.class_index)
                    .is_some_and(|c| c.starts_with("BC_DMSky_"))
            })
            .expect("BC_DMSky missing");
        let mut p = 0usize;
        let sky_props = read_unversioned_properties(
            &reloaded.exports_data[sky_idx],
            &mut p,
            usmap,
            "BC_DMSky_Candidate_C",
        )
        .unwrap();
        assert_eq!(
            sky_props.get("Latitude"),
            Some(&PropertyValue::Double(49.612))
        );
        assert_eq!(
            sky_props.get("Longitude"),
            Some(&PropertyValue::Double(7.318))
        );
        assert_eq!(sky_props.get("Month"), Some(&PropertyValue::Int32(8)));
        assert_eq!(sky_props.get("Day"), Some(&PropertyValue::Int32(22)));

        // Verify DSO template parentage & RF_DefaultSubObject on BoxReflectionCapture,
        // WeatherOcclusionVolume, and SpotLight components!
        assert_dso_component_template(
            reloaded,
            refl_comp,
            "NewReflectionComponent",
            "Default__BoxReflectionCapture",
        );
        assert_dso_component_template(
            reloaded,
            occ_comp,
            "CollisionComp",
            "Default__WeatherOcclusionVolume",
        );
        assert_dso_component_template(
            reloaded,
            light_comp,
            "LightComponent0",
            "Default__SpotLight",
        );

        // Verify BoxReflectionCaptureComponent, WeatherOcclusion BoxComponent, SpotLightComponent
        let mut rp = 0usize;
        let rprops = read_unversioned_properties(
            &reloaded.exports_data[(refl_comp - 1) as usize],
            &mut rp,
            usmap,
            "BoxReflectionCaptureComponent",
        )
        .unwrap();
        assert_eq!(rprops.get("bRelight"), Some(&PropertyValue::Bool(true)));
        assert_eq!(
            rprops.get("RelativeScale3D"),
            Some(&PropertyValue::Vector3([3_000.0, 1_150.0, 2_500.0]))
        );
        assert_eq!(
            &reloaded.exports_data[(refl_comp - 1) as usize][rp..],
            &[0u8; 8]
        );

        let mut op = 0usize;
        let oprops = read_unversioned_properties(
            &reloaded.exports_data[(occ_comp - 1) as usize],
            &mut op,
            usmap,
            "BoxComponent",
        )
        .unwrap();
        assert_eq!(
            oprops.get("BoxExtent"),
            Some(&PropertyValue::Vector3([2_500.0, 900.0, 500.0]))
        );
        assert_eq!(
            &reloaded.exports_data[(occ_comp - 1) as usize][op..],
            &[0u8; 8]
        );

        verify_supernova_light_component(reloaded, light_comp, usmap);
    }

    fn verify_supernova_light_component(reloaded: &UmapBuilder, light_comp: i32, usmap: &Usmap) {
        let mut lp = 0usize;
        let lprops = read_unversioned_properties(
            &reloaded.exports_data[(light_comp - 1) as usize],
            &mut lp,
            usmap,
            "SpotLightComponent",
        )
        .unwrap();
        assert_eq!(
            lprops.get("Intensity"),
            Some(&PropertyValue::Float(8_500.0))
        );
        assert_eq!(
            lprops.get("IntensityUnits"),
            Some(&PropertyValue::Byte(
                usmap.enum_value("ELightUnits", "Candelas").unwrap_or(1) as u8
            ))
        );
        assert_eq!(
            lprops.get("Mobility"),
            Some(&PropertyValue::Byte(
                usmap
                    .enum_value("EComponentMobility", "Movable")
                    .unwrap_or(2) as u8
            ))
        );
        assert_eq!(lprops.get("CastShadows"), Some(&PropertyValue::Bool(false)));
        assert_eq!(
            lprops.get("OuterConeAngle"),
            Some(&PropertyValue::Float(55.0))
        );
        assert_eq!(
            lprops.get("LightColor"),
            Some(&PropertyValue::Color([190, 230, 255, 255]))
        );
        assert_eq!(
            &reloaded.exports_data[(light_comp - 1) as usize][lp..],
            &[0u8; 8]
        );
    }

    fn assert_dso_component_template(
        umap: &UmapBuilder,
        comp_ref: i32,
        expected_name: &str,
        expected_outer_tmpl: &str,
    ) {
        let exp = &umap.header.exports[(comp_ref - 1) as usize];
        assert_eq!(umap.header.name_at(exp.object_name.0), Some(expected_name));
        assert_eq!(exp.object_flags, 0x0004_0008);
        assert!(exp.template_index < 0);
        let tmpl = &umap.header.imports[(-exp.template_index - 1) as usize];
        assert_eq!(
            umap.header.name_at(tmpl.class_package.0),
            Some("/Script/CoreUObject")
        );
        assert_eq!(umap.header.name_at(tmpl.class_name.0), Some("Object"));
        assert_eq!(umap.header.name_at(tmpl.object_name.0), Some(expected_name));
        assert_eq!(
            resolve_import_name(&umap.header, tmpl.outer_index),
            Some(expected_outer_tmpl)
        );
    }

    #[test]
    fn oracle_wales_spine_strips_removed_donor_preload_deps_and_emits_hism_flags() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        let orig_actors: HashSet<i32> = builder
            .level_actors()
            .unwrap()
            .into_iter()
            .filter(|&r| r > 0)
            .collect();

        builder.set_target_package("/Game/Levels/WrcgSpineCleanTest", "WrcgSpineCleanTest");
        builder
            .prepare_acr07_stage_spine(
                "/Game/Environments/WrcgSpineCleanTest/DA_WrcgSpineCleanTestBakedData",
                "DA_WrcgSpineCleanTestBakedData",
            )
            .unwrap();

        let kept_actors: HashSet<i32> = builder.level_actors().unwrap().into_iter().collect();
        let removed_actors: HashSet<i32> = orig_actors.difference(&kept_actors).copied().collect();
        assert!(
            removed_actors.len() > 500,
            "expected >500 removed Wales donor actors, got {}",
            removed_actors.len()
        );

        let pl = &builder.header.exports[builder.persistent_level_export_idx];
        let dep_start = pl.first_export_dependency as usize;
        let dep_end = dep_start + (pl.ser_before_ser_deps + pl.create_before_ser_deps) as usize;
        for &dep in &builder.header.preload_dependencies[dep_start..dep_end] {
            assert!(
                !removed_actors.contains(&dep),
                "removed donor actor {dep} leaked in PersistentLevel preload_dependencies"
            );
        }

        // Emit grass HISM (CastShadow=false, NoCollision, Static) & tree HISM (CastShadow=true)
        let make_hism = |name: &str, flags: HismRenderFlags| HismActorSpec {
            actor_name: name.to_string(),
            component_name: format!("HISM_{name}"),
            mesh_package_path: "/Game/Foliage/GroundCover/WildGrass/SM_WildGrassServicePark"
                .to_string(),
            mesh_asset_name: "SM_WildGrassServicePark".to_string(),
            override_materials: Vec::new(),
            sorted_instances: vec![0, 1],
            instance_reorder_table: vec![0, 1],
            num_built_instances: 2,
            instance_count_to_render: 2,
            occlusion_layer_num_nodes: 1,
            built_instance_bounds_min: [-100.0, -100.0, 0.0],
            built_instance_bounds_max: [100.0, 100.0, 200.0],
            mesh_bounds_origin: [0.0, 0.0, 25.0],
            mesh_bounds_extent: [45.0, 45.0, 35.0],
            mesh_bounds_radius: 65.0,
            start_cull_distance: 10_000,
            end_cull_distance: 15_000,
            render_flags: flags,
            hism_extras: vec![0x01, 0x02, 0x03, 0x04],
        };
        let (_, grass_comp) = builder
            .add_hism_actor(
                &make_hism("PCGGrass_Test", HismRenderFlags::grass_or_shrub()),
                &usmap,
            )
            .unwrap();
        let (_, tree_comp) = builder
            .add_hism_actor(&make_hism("WrcgVeg_Tree", HismRenderFlags::tree()), &usmap)
            .unwrap();
        let (_, native_no_wpo_comp) = builder
            .add_hism_actor(
                &make_hism("WrcgVeg_NativeNoWpo", HismRenderFlags::tree().without_wpo()),
                &usmap,
            )
            .unwrap();

        let tmp = std::env::temp_dir().join("ue_asset_spine_hism_flags_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgSpineCleanTest.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        assert_hism_flags_reloaded(&reloaded, grass_comp, false, None, &usmap);
        assert_hism_flags_reloaded(&reloaded, tree_comp, true, None, &usmap);
        assert_hism_flags_reloaded(&reloaded, native_no_wpo_comp, true, Some(false), &usmap);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_hism_flags_reloaded(
        umap: &UmapBuilder,
        comp_ref: i32,
        expected_cast_shadow: bool,
        expected_eval_wpo: Option<bool>,
        usmap: &Usmap,
    ) {
        let payload = &umap.exports_data[(comp_ref - 1) as usize];
        let mut pos = 0usize;
        let props = read_unversioned_properties(
            payload,
            &mut pos,
            usmap,
            "HierarchicalInstancedStaticMeshComponent",
        )
        .unwrap();
        assert_eq!(
            props.get("CastShadow"),
            Some(&PropertyValue::Bool(expected_cast_shadow))
        );
        assert_eq!(
            props.get("bAffectDistanceFieldLighting"),
            Some(&PropertyValue::Bool(false))
        );
        assert_eq!(
            props.get("bEvaluateWorldPositionOffset"),
            expected_eval_wpo.map(PropertyValue::Bool).as_ref()
        );
        assert_eq!(props.get("Mobility"), Some(&PropertyValue::Byte(0)));
        assert_eq!(
            props.get("bGenerateOverlapEvents"),
            Some(&PropertyValue::Bool(false))
        );
        assert_eq!(
            props.get("bCanEverAffectNavigation"),
            Some(&PropertyValue::Bool(false))
        );
        match props.get("BodyInstance") {
            Some(PropertyValue::Struct { fields, .. }) => {
                assert_eq!(
                    fields.get("CollisionEnabled"),
                    Some(&PropertyValue::Byte(0))
                );
                match fields.get("CollisionProfileName") {
                    Some(PropertyValue::Name { index, .. }) => {
                        assert_eq!(umap.header.name_at(*index), Some("NoCollision"));
                    }
                    other => panic!("expected NoCollision profile name, got {other:?}"),
                }
            }
            other => panic!("expected BodyInstance struct, got {other:?}"),
        }
    }

    #[test]
    fn static_mesh_actor_no_collision_body_instance_round_trips() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder.set_target_package("/Game/Levels/WrcgNoColTest", "WrcgNoColTest");

        let mut no_col_spec = StaticMeshActorSpec::new(
            "WrcgVisual_NoCol_001",
            "/Game/Environments/WrcgNoColTest/Meshes/SM_Road",
            "SM_Road",
        );
        no_col_spec.no_collision = true;
        no_col_spec.cast_shadow = false;
        no_col_spec.receives_decals = false;
        let (_, no_col_comp) = builder.add_static_mesh_actor(&no_col_spec, &usmap).unwrap();

        let default_spec = StaticMeshActorSpec::new(
            "WrcgVisual_DefaultCol_001",
            "/Game/Environments/WrcgNoColTest/Meshes/SM_Prop",
            "SM_Prop",
        );
        assert!(!default_spec.no_collision);
        assert!(default_spec.cast_shadow);
        assert!(default_spec.receives_decals);
        let (_, default_comp) = builder
            .add_static_mesh_actor(&default_spec, &usmap)
            .unwrap();

        let tmp = std::env::temp_dir().join("ue_asset_static_mesh_no_collision_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgNoColTest.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        let mut pos = 0usize;
        let no_col_props = read_unversioned_properties(
            &reloaded.exports_data[(no_col_comp - 1) as usize],
            &mut pos,
            &usmap,
            "StaticMeshComponent",
        )
        .unwrap();
        assert_eq!(
            no_col_props.get("CastShadow"),
            Some(&PropertyValue::Bool(false))
        );
        assert_eq!(
            no_col_props.get("bCastDynamicShadow"),
            Some(&PropertyValue::Bool(false))
        );
        assert_eq!(
            no_col_props.get("bCastStaticShadow"),
            Some(&PropertyValue::Bool(false))
        );
        assert_eq!(
            no_col_props.get("bReceivesDecals"),
            Some(&PropertyValue::Bool(false))
        );
        match no_col_props.get("BodyInstance") {
            Some(PropertyValue::Struct { fields, .. }) => {
                assert_eq!(
                    fields.get("CollisionEnabled"),
                    Some(&PropertyValue::Byte(0))
                );
                match fields.get("CollisionProfileName") {
                    Some(PropertyValue::Name { index, .. }) => {
                        assert_eq!(reloaded.header.name_at(*index), Some("NoCollision"));
                    }
                    other => panic!("unexpected CollisionProfileName: {other:?}"),
                }
            }
            other => panic!("missing NoCollision BodyInstance: {other:?}"),
        }

        let mut default_pos = 0usize;
        let default_props = read_unversioned_properties(
            &reloaded.exports_data[(default_comp - 1) as usize],
            &mut default_pos,
            &usmap,
            "StaticMeshComponent",
        )
        .unwrap();
        assert!(!default_props.contains_key("BodyInstance"));
        assert!(!default_props.contains_key("CastShadow"));
        assert!(!default_props.contains_key("bCastDynamicShadow"));
        assert!(!default_props.contains_key("bCastStaticShadow"));
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn crowd_oracle_std_elements() -> Vec<CrowdElementSpec> {
        vec![
            CrowdElementSpec {
                location_cm: [100.0, -40.0, 0.0],
                yaw_deg: 10.0,
                scale: 1.0,
                representation_id: "CrowdSpringMale01".to_string(),
                element_customizations: vec![("Skin".to_string(), 2), ("Clothes".to_string(), 7)],
                additional_meshes: Vec::new(),
                animation_bucket_id: 0,
                slope_degrees: None,
                look_at_track: false,
                prop_type: CrowdPropType::None,
            },
            CrowdElementSpec {
                location_cm: [140.0, -60.0, 0.0],
                yaw_deg: 20.0,
                scale: 1.0,
                representation_id: "CrowdSpringMale01".to_string(),
                element_customizations: vec![("Skin".to_string(), 1), ("Clothes".to_string(), 3)],
                additional_meshes: vec![CrowdAdditionalMeshSpec {
                    representation_id: "Chair".to_string(),
                    customizations: Vec::new(),
                }],
                animation_bucket_id: 0,
                slope_degrees: None,
                look_at_track: true,
                prop_type: CrowdPropType::Chair,
            },
            CrowdElementSpec {
                location_cm: [160.0, -40.0, 0.0],
                yaw_deg: 25.0,
                scale: 1.0,
                representation_id: "CrowdSpringFemale01".to_string(),
                element_customizations: vec![("Skin".to_string(), 2), ("Clothes".to_string(), 4)],
                additional_meshes: vec![CrowdAdditionalMeshSpec {
                    representation_id: "Smoke".to_string(),
                    customizations: Vec::new(),
                }],
                animation_bucket_id: 0,
                slope_degrees: None,
                look_at_track: true,
                prop_type: CrowdPropType::Smoke,
            },
        ]
    }

    #[test]
    fn crowd_spawner_dual_setup_and_preload_deps_oracle() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder.set_target_package("/Game/Levels/WrcgCrowdOracle", "WrcgCrowdOracle");

        let (crowd_actor, _) = builder
            .add_crowd_spawner(
                &CrowdSpawnerSpec {
                    actor_name: "CrowdZone_Std_001".to_string(),
                    location_cm: [2_500.0, 600.0, 120.0],
                    yaw_deg: 45.0,
                    setup_tag: String::new(),
                    max_look_at_travel_cm: None,
                    elements: crowd_oracle_std_elements(),
                },
                &usmap,
            )
            .unwrap();

        let (hires_actor, _) = builder
            .add_crowd_spawner(
                &CrowdSpawnerSpec {
                    actor_name: "CrowdZone_HiRes_001".to_string(),
                    location_cm: [4_500.0, -300.0, 150.0],
                    yaw_deg: -30.0,
                    setup_tag: "HighResCrowdSetup".to_string(),
                    max_look_at_travel_cm: None,
                    elements: vec![CrowdElementSpec {
                        location_cm: [180.0, 75.0, 0.0],
                        yaw_deg: -15.0,
                        scale: 1.02,
                        representation_id: "Head008".to_string(),
                        element_customizations: Vec::new(),
                        additional_meshes: vec![
                            CrowdAdditionalMeshSpec {
                                representation_id: "RainHat".to_string(),
                                customizations: vec![("HatColors".to_string(), 2)],
                            },
                            CrowdAdditionalMeshSpec {
                                representation_id: "CrowdSpringMale01".to_string(),
                                customizations: vec![("Clothes".to_string(), 5)],
                            },
                        ],
                        animation_bucket_id: 0,
                        slope_degrees: Some(3.5),
                        look_at_track: false,
                        prop_type: CrowdPropType::None,
                    }],
                },
                &usmap,
            )
            .unwrap();

        let tmp = std::env::temp_dir().join("ue_asset_crowd_dual_oracle_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgCrowdOracle.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        assert_crowd_edl_and_server_flags(&reloaded, crowd_actor);
        assert_crowd_edl_and_server_flags(&reloaded, hires_actor);
        assert_crowd_setup_payload(&reloaded, crowd_actor, &usmap);
        assert_highres_crowd_payload(&reloaded, hires_actor, &usmap);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_crowd_edl_and_server_flags(umap: &UmapBuilder, actor_ref: i32) {
        let actor_idx = (actor_ref - 1) as usize;
        let actor = &umap.header.exports[actor_idx];
        assert_eq!(actor.b_not_for_server, 1);
        assert_eq!(actor.create_before_ser_deps, 4);
        assert_eq!(actor.ser_before_create_deps, 6);
        assert_eq!(actor.create_before_create_deps, 1);

        let anim_ref = actor_ref + 1;
        let spawner_ref = actor_ref + 2;
        let runtime_ref = actor_ref + 3;
        let root_ref = actor_ref + 4;
        let level_ref = (umap.persistent_level_export_idx + 1) as i32;

        let dep_start = actor.first_export_dependency as usize;
        let deps = &umap.header.preload_dependencies[dep_start..dep_start + 11];
        assert_eq!(&deps[0..4], &[spawner_ref, anim_ref, runtime_ref, root_ref]);
        let sbc_names: Vec<&str> = deps[4..10]
            .iter()
            .map(|&idx| resolve_import_name(&umap.header, idx).unwrap())
            .collect();
        assert_eq!(
            sbc_names,
            vec![
                "BC_CrowdSystemSpawnerBakedActor_C",
                "Default__BC_CrowdSystemSpawnerBakedActor_C",
                "Root",
                "Mass Spawner Component",
                "Crowd Animation",
                "Crowd Runtime",
            ]
        );
        assert_eq!(deps[10], level_ref);

        for sub_ref in [anim_ref, spawner_ref, runtime_ref, root_ref] {
            let sub = &umap.header.exports[(sub_ref - 1) as usize];
            assert_eq!(sub.b_not_for_server, 1);
            assert_eq!(sub.object_flags, 0x0004_0008);
            assert_eq!(sub.create_before_ser_deps, 0);
            assert_eq!(sub.ser_before_create_deps, 2);
            assert_eq!(sub.create_before_create_deps, 1);
            let s = sub.first_export_dependency as usize;
            assert_eq!(
                &umap.header.preload_dependencies[s..s + 3],
                &[sub.template_index, sub.class_index, actor_ref]
            );
        }
    }

    fn decode_name_int_map(umap: &UmapBuilder, val: Option<&PropertyValue>) -> Vec<(String, i32)> {
        let Some(PropertyValue::Map(entries)) = val else {
            panic!("expected Map, got {val:?}");
        };
        entries
            .iter()
            .map(|(k, v)| match (k, v) {
                (PropertyValue::Name { index, .. }, PropertyValue::Int32(n)) => {
                    (umap.header.name_at(*index).unwrap().to_string(), *n)
                }
                other => panic!("unexpected map entry: {other:?}"),
            })
            .collect()
    }

    fn decode_name_name_map(
        umap: &UmapBuilder,
        val: Option<&PropertyValue>,
    ) -> Vec<(String, String)> {
        let Some(PropertyValue::Map(entries)) = val else {
            panic!("expected Map, got {val:?}");
        };
        entries
            .iter()
            .map(|(k, v)| match (k, v) {
                (PropertyValue::Name { index: ki, .. }, PropertyValue::Name { index: vi, .. }) => (
                    umap.header.name_at(*ki).unwrap().to_string(),
                    umap.header.name_at(*vi).unwrap().to_string(),
                ),
                other => panic!("unexpected attr map entry: {other:?}"),
            })
            .collect()
    }

    fn assert_crowd_setup_payload(umap: &UmapBuilder, actor_ref: i32, usmap: &Usmap) {
        let mut pos = 0usize;
        let props = read_unversioned_properties(
            &umap.exports_data[(actor_ref - 1) as usize],
            &mut pos,
            usmap,
            "BC_CrowdSystemSpawnerBakedActor_C",
        )
        .unwrap();
        let Some(PropertyValue::Struct { fields: sd, .. }) = props.get("BakedSpawnData") else {
            panic!("missing BakedSpawnData");
        };
        assert_eq!(
            sd.get("MaxLookAtStageSplineTravelDistance"),
            Some(&PropertyValue::Float(200.0))
        );
        match sd.get("SetupTag") {
            Some(PropertyValue::Name { index, .. }) => {
                assert_eq!(umap.header.name_at(*index), Some("CrowdSetup"));
            }
            other => panic!("unexpected SetupTag: {other:?}"),
        }
        let Some(PropertyValue::Array(els)) = sd.get("Elements") else {
            panic!("missing Elements");
        };
        assert_eq!(els.len(), 3, "expected plain + Chair + Smoke elements");
        let PropertyValue::Struct { fields: el, .. } = &els[0] else {
            panic!("expected element struct");
        };
        assert_eq!(
            decode_name_int_map(umap, el.get("CustomizationsIds")),
            vec![("Skin".to_string(), 2), ("Clothes".to_string(), 7)]
        );
        assert_eq!(
            el.get("AdditionalMeshes"),
            Some(&PropertyValue::Array(Vec::new()))
        );
        assert!(!el.contains_key("SlopeDegrees"));
        let Some(PropertyValue::Struct { fields: attrs, .. }) = el.get("Attributes") else {
            panic!("missing Attributes");
        };
        assert_eq!(
            decode_name_name_map(umap, attrs.get("AttributesMap")),
            vec![
                ("PropType".to_string(), "None".to_string()),
                ("LookAtTrack".to_string(), "None".to_string()),
                ("LookAtStage".to_string(), "None".to_string()),
            ]
        );
        for (elem_idx, expected_prop) in [(1usize, "Chair"), (2usize, "Smoke")] {
            let PropertyValue::Struct { fields: el, .. } = &els[elem_idx] else {
                panic!("expected element struct");
            };
            let Some(PropertyValue::Array(add_meshes)) = el.get("AdditionalMeshes") else {
                panic!("missing AdditionalMeshes");
            };
            assert_eq!(add_meshes.len(), 1);
            let PropertyValue::Struct { fields: mesh, .. } = &add_meshes[0] else {
                panic!("expected mesh struct");
            };
            match mesh.get("RepresentationId") {
                Some(PropertyValue::Name { index, .. }) => {
                    assert_eq!(umap.header.name_at(*index), Some(expected_prop));
                }
                other => panic!("unexpected RepresentationId: {other:?}"),
            }
            let Some(PropertyValue::Struct { fields: attrs, .. }) = el.get("Attributes") else {
                panic!("missing Attributes");
            };
            assert_eq!(
                decode_name_name_map(umap, attrs.get("AttributesMap")),
                vec![
                    ("PropType".to_string(), "None".to_string()),
                    ("LookAtTrack".to_string(), "None".to_string()),
                    ("LookAtStage".to_string(), "None".to_string()),
                ]
            );
        }
    }

    fn assert_highres_crowd_payload(umap: &UmapBuilder, actor_ref: i32, usmap: &Usmap) {
        let mut pos = 0usize;
        let props = read_unversioned_properties(
            &umap.exports_data[(actor_ref - 1) as usize],
            &mut pos,
            usmap,
            "BC_CrowdSystemSpawnerBakedActor_C",
        )
        .unwrap();
        let Some(PropertyValue::Struct { fields: sd, .. }) = props.get("BakedSpawnData") else {
            panic!("missing BakedSpawnData");
        };
        assert_eq!(
            sd.get("MaxLookAtStageSplineTravelDistance"),
            Some(&PropertyValue::Float(2_000.0))
        );
        match sd.get("SetupTag") {
            Some(PropertyValue::Name { index, .. }) => {
                assert_eq!(umap.header.name_at(*index), Some("HighResCrowdSetup"));
            }
            other => panic!("unexpected SetupTag: {other:?}"),
        }
        let Some(PropertyValue::Array(els)) = sd.get("Elements") else {
            panic!("missing Elements");
        };
        let PropertyValue::Struct { fields: el, .. } = &els[0] else {
            panic!("expected element struct");
        };
        assert_eq!(
            el.get("SlopeDegrees"),
            Some(&PropertyValue::Optional(Some(Box::new(
                PropertyValue::Float(3.5)
            ))))
        );
        let Some(PropertyValue::Array(meshes)) = el.get("AdditionalMeshes") else {
            panic!("missing AdditionalMeshes");
        };
        assert_eq!(meshes.len(), 2);
        let PropertyValue::Struct { fields: m0, .. } = &meshes[0] else {
            panic!("expected mesh 0 struct");
        };
        let PropertyValue::Struct { fields: m1, .. } = &meshes[1] else {
            panic!("expected mesh 1 struct");
        };
        assert_eq!(
            decode_name_int_map(umap, m0.get("CustomizationsIds")),
            vec![("HatColors".to_string(), 2)]
        );
        assert_eq!(
            decode_name_int_map(umap, m1.get("CustomizationsIds")),
            vec![("Clothes".to_string(), 5)]
        );
        let Some(PropertyValue::Struct { fields: attrs, .. }) = el.get("Attributes") else {
            panic!("missing Attributes");
        };
        assert_eq!(
            decode_name_name_map(umap, attrs.get("AttributesMap")),
            vec![
                ("PropType".to_string(), "None".to_string()),
                ("LookAtTrack".to_string(), "None".to_string()),
            ]
        );
    }

    #[test]
    fn decal_actor_round_trips_matching_acr07_wales_and_panzerplatte_oracle() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder.set_target_package("/Game/Levels/WrcgDecalOracle", "WrcgDecalOracle");

        let mut spec = DecalActorSpec::new(
            "WrcgDecal_ROADBLEND_0001",
            "/Game/Environments/WrcgDecalOracle/Materials/MI_Decal_RoadBlend",
            "MI_Decal_RoadBlend",
        );
        spec.location = [12_345.0, -678.5, 210.25];
        spec.rotation = [-90.0, 42.5, 0.0];
        spec.scale = [0.25, 1.5, 1.25];
        spec.decal_size_cm = Some([128.0, 300.0, 220.0]);
        spec.sort_order = 3;
        spec.fade_screen_size = Some(0.0005);
        spec.decal_color = Some([1.0, 0.95, 0.9, 1.0]);

        let (decal_actor, decal_comp) = builder.add_decal_actor(&spec, &usmap).unwrap();

        let tmp = std::env::temp_dir().join("ue_asset_decal_actor_oracle_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgDecalOracle.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        assert_decal_actor_reloaded(&reloaded, decal_actor, decal_comp, &spec, &usmap);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_decal_actor_reloaded(
        umap: &UmapBuilder,
        actor_ref: i32,
        comp_ref: i32,
        spec: &DecalActorSpec,
        usmap: &Usmap,
    ) {
        let level_ref = (umap.persistent_level_export_idx + 1) as i32;
        let actor_exp = &umap.header.exports[(actor_ref - 1) as usize];
        assert_eq!(
            resolve_import_name(&umap.header, actor_exp.class_index),
            Some("DecalActor")
        );
        assert_eq!(
            resolve_import_name(&umap.header, actor_exp.template_index),
            Some("Default__DecalActor")
        );
        assert_eq!(actor_exp.object_flags, 0x0000_0008);
        assert_eq!(actor_exp.b_not_for_server, 0);
        assert_eq!(actor_exp.create_before_ser_deps, 1);
        assert_eq!(actor_exp.ser_before_create_deps, 2);
        assert_eq!(actor_exp.create_before_create_deps, 1);
        let af = actor_exp.first_export_dependency as usize;
        assert_eq!(
            &umap.header.preload_dependencies[af..af + 4],
            &[
                comp_ref,
                actor_exp.class_index,
                actor_exp.template_index,
                level_ref,
            ]
        );

        let mut ap = 0usize;
        let aprops = read_unversioned_properties(
            &umap.exports_data[(actor_ref - 1) as usize],
            &mut ap,
            usmap,
            "DecalActor",
        )
        .unwrap();
        assert_eq!(aprops.get("Decal"), Some(&PropertyValue::Object(comp_ref)));
        assert_eq!(
            aprops.get("RootComponent"),
            Some(&PropertyValue::Object(comp_ref))
        );
        assert_decal_component_reloaded(umap, actor_ref, comp_ref, spec, usmap);
    }

    fn assert_decal_component_reloaded(
        umap: &UmapBuilder,
        actor_ref: i32,
        comp_ref: i32,
        spec: &DecalActorSpec,
        usmap: &Usmap,
    ) {
        let comp_exp = &umap.header.exports[(comp_ref - 1) as usize];
        assert_eq!(
            umap.header.name_at(comp_exp.object_name.0),
            Some("NewDecalComponent")
        );
        assert_eq!(
            resolve_import_name(&umap.header, comp_exp.class_index),
            Some("DecalComponent")
        );
        assert_eq!(
            resolve_import_name(&umap.header, comp_exp.template_index),
            Some("NewDecalComponent")
        );
        assert_eq!(comp_exp.object_flags, 0x0004_0008);
        assert_eq!(comp_exp.b_not_for_server, 0);
        assert_eq!(comp_exp.create_before_ser_deps, 1);
        assert_eq!(comp_exp.ser_before_create_deps, 2);
        assert_eq!(comp_exp.create_before_create_deps, 1);

        let comp_bytes = &umap.exports_data[(comp_ref - 1) as usize];
        let mut cp = 0usize;
        let cprops =
            read_unversioned_properties(comp_bytes, &mut cp, usmap, "DecalComponent").unwrap();
        assert_eq!(&comp_bytes[cp..], &[0u8; 8]);
        let Some(PropertyValue::Object(mat_imp)) = cprops.get("DecalMaterial") else {
            panic!("missing DecalMaterial");
        };
        assert_eq!(
            resolve_import_name(&umap.header, *mat_imp),
            Some(spec.material_asset_name.as_str())
        );
        let cf = comp_exp.first_export_dependency as usize;
        assert_eq!(
            &umap.header.preload_dependencies[cf..cf + 4],
            &[
                *mat_imp,
                comp_exp.class_index,
                comp_exp.template_index,
                actor_ref
            ]
        );
        assert_eq!(
            cprops.get("SortOrder"),
            Some(&PropertyValue::Int32(spec.sort_order))
        );
        assert_eq!(
            cprops.get("FadeScreenSize"),
            Some(&PropertyValue::Float(0.0005))
        );
        assert_eq!(
            cprops.get("DecalSize"),
            Some(&PropertyValue::Vector3([128.0, 300.0, 220.0]))
        );
        assert_eq!(
            cprops.get("DecalColor"),
            Some(&PropertyValue::LinearColor([1.0, 0.95, 0.9, 1.0]))
        );
        assert_eq!(
            cprops.get("RelativeLocation"),
            Some(&PropertyValue::Vector3(spec.location))
        );
        assert_eq!(
            cprops.get("RelativeRotation"),
            Some(&PropertyValue::Rotator(spec.rotation))
        );
        assert_eq!(
            cprops.get("RelativeScale3D"),
            Some(&PropertyValue::Vector3(spec.scale))
        );
    }

    #[test]
    fn all_emitted_acr07_actor_and_component_classes_exist_in_shipped_usmap() {
        const EMITTED_CLASSES: &[&str] = &[
            "StaticMeshActor",
            "StaticMeshComponent",
            "HierarchicalInstancedStaticMeshComponent",
            "DecalActor",
            "DecalComponent",
            "BoxReflectionCapture",
            "BoxReflectionCaptureComponent",
            "PointLight",
            "PointLightComponent",
            "SpotLight",
            "SpotLightComponent",
            "WeatherOcclusionVolume",
            "BC_CrowdSystemSpawnerBakedActor_C",
            "CrowdSystemAnimation",
            "BC_CrowdManagedAmbientSound_C",
            "AudioComponent",
            "BC_Marshal_C",
            "BC_StopMarshalStartSequence_C",
            "CrowdSkeletalMeshComponent",
            "SplinesActor",
            "DMSplineComponent",
            "DMSplineMetadata",
            "RaceSector",
            "BoxComponent",
            "SplineLocationsComponent",
            "BC_StartSequenceTrigger_C",
            "BC_EndSequenceTrigger_C",
            "BC_CompleStartTargetPoint_C",
            "BC_ReplayCamerasActor_C",
            "TvCameraComponent",
            "PacenoteSetupActor",
            "SceneComponent",
        ];
        let usmap_path = workspace_root().join("bin/acr_stage.usmap");
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        for &cls in EMITTED_CLASSES {
            assert!(
                require_usmap_schema(&usmap, cls).is_ok(),
                "Emitted ACR 0.7 class '{cls}' is missing or empty in shipped bin/acr_stage.usmap!"
            );
        }
        assert!(
            require_usmap_schema(&usmap, "BC_StopMarshalEndSequence_C").is_err(),
            "missing schema must return Err rather than silently falling back to Actor"
        );
    }

    #[test]
    fn stage_atmosphere_patch_crowd_audio_and_marshals_round_trip() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder.set_target_package("/Game/Levels/WrcgAtmoOracle", "WrcgAtmoOracle");

        let patched = builder
            .patch_stage_atmosphere(
                &StageAtmospherePatchSpec {
                    latitude: 49.612,
                    longitude: 7.318,
                    month: 8,
                    day: 22,
                    time_zone_hours: 1.0,
                    cloud_coverage: 0.55,
                    fog_amount: 1.05,
                    auto_exposure_bias: CALIBRATED_AUTO_EXPOSURE_BIAS,
                    stage_min_z_cm: -1_200.0,
                    track_dust_type: 0.0,
                    crowd_manager_region: Some("Alsace".to_string()),
                    global_wetness: 0.0,
                    mie_scattering_scale: None,
                    height_fog_contribution: None,
                    ..Default::default()
                },
                &usmap,
            )
            .unwrap();
        assert_eq!(patched, 6);

        let (audio_actor, audio_comp) = builder
            .add_crowd_ambient_sound(
                &CrowdAmbientSoundSpec {
                    actor_name: "CrowdAudio_001".to_string(),
                    center_cm: [3_000.0, 900.0, 150.0],
                    yaw_deg: 25.0,
                    half_extent_cm: [800.0, 300.0, 250.0],
                    group_size: 12,
                },
                &usmap,
            )
            .unwrap();
        let (marshal_actor, marshal_comp) = builder
            .add_marshal_actor(
                &MarshalActorSpec {
                    actor_name: "StopMarshalStart_0".to_string(),
                    kind: MarshalKind::StartSequence,
                    location_cm: [0.0, 450.0, 0.0],
                    yaw_deg: -90.0,
                },
                &usmap,
            )
            .unwrap();

        let tmp = std::env::temp_dir().join("ue_asset_atmo_audio_marshal_oracle_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgAtmoOracle.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        assert_atmosphere_audio_marshal_reloaded(
            &reloaded,
            (audio_actor, audio_comp, marshal_actor, marshal_comp),
            &usmap,
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_atmosphere_audio_marshal_reloaded(
        reloaded: &UmapBuilder,
        refs: (i32, i32, i32, i32),
        usmap: &Usmap,
    ) {
        let (audio_actor, audio_comp, marshal_actor, marshal_comp) = refs;
        assert!(
            reloaded
                .header
                .names
                .iter()
                .any(|n| n == "BC_CrowdSystemManager_Alsace_C")
        );
        let fog_idx = reloaded
            .header
            .exports
            .iter()
            .position(|e| {
                resolve_import_name(&reloaded.header, e.class_index)
                    == Some("ExponentialHeightFogComponent")
            })
            .unwrap();
        let mut p = 0usize;
        let fog_props = read_unversioned_properties(
            &reloaded.exports_data[fog_idx],
            &mut p,
            usmap,
            "ExponentialHeightFogComponent",
        )
        .unwrap();
        assert_eq!(
            fog_props.get("RelativeLocation"),
            Some(&PropertyValue::Vector3([0.0, 0.0, -8_000.0]))
        );
        for r in [audio_actor, audio_comp, marshal_actor, marshal_comp] {
            assert_eq!(
                reloaded.header.exports[(r - 1) as usize].b_not_for_server,
                1
            );
        }
        let weather_idx = reloaded
            .header
            .exports
            .iter()
            .position(|e| {
                resolve_import_name(&reloaded.header, e.class_index) == Some("BC_WeatherActor_C")
            })
            .expect("BC_WeatherActor_C export");
        let mut wp = 0usize;
        let weather_payload = &reloaded.exports_data[weather_idx];
        let weather_props =
            read_unversioned_properties(weather_payload, &mut wp, usmap, "BC_WeatherActor_C")
                .unwrap();
        assert!(
            weather_props
                .get("weather_data")
                .is_some_and(|v| matches!(
                    v,
                    PropertyValue::Struct { fields, .. }
                        if matches!(fields.get("global_wetness"), Some(PropertyValue::Float(w)) if w.abs() < 1e-6)
                )),
            "reloaded BC_WeatherActor_C must keep global_wetness == 0.0"
        );
        assert_eq!(&weather_payload[wp..wp + 4], &[0, 0, 0, 0]);
        let pp_idx = reloaded
            .header
            .exports
            .iter()
            .position(|e| {
                resolve_import_name(&reloaded.header, e.class_index) == Some("PostProcessComponent")
            })
            .expect("PostProcessComponent export");
        let mut pp_pos = 0usize;
        let pp_props = read_unversioned_properties(
            &reloaded.exports_data[pp_idx],
            &mut pp_pos,
            usmap,
            "PostProcessComponent",
        )
        .unwrap();
        let PropertyValue::Struct { fields, .. } = pp_props.get("Settings").unwrap() else {
            panic!("PostProcessComponent Settings must be a struct");
        };
        assert!(
            matches!(
                fields.get("AutoExposureBias"),
                Some(PropertyValue::Float(v)) if (*v - CALIBRATED_AUTO_EXPOSURE_BIAS).abs() < 1e-5
            ),
            "reloaded AutoExposureBias must be calibrated to {CALIBRATED_AUTO_EXPOSURE_BIAS}"
        );
    }

    fn read_sky_atmo_props(
        builder: &UmapBuilder,
        atmo_idx: usize,
        usmap: &Usmap,
    ) -> (BTreeMap<String, PropertyValue>, Vec<u8>) {
        let payload = &builder.exports_data[atmo_idx];
        let mut pos = 0usize;
        let props = read_unversioned_properties(payload, &mut pos, usmap, "SkyAtmosphereComponent")
            .unwrap();
        (props, payload[pos..].to_vec())
    }

    #[test]
    fn sky_atmosphere_component_patch_round_trips_mie_and_height_fog() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder.set_target_package("/Game/Levels/WrcgSkyAtmoOracle", "WrcgSkyAtmoOracle");
        let atmo_idx = builder
            .header
            .exports
            .iter()
            .position(|e| {
                resolve_import_name(&builder.header, e.class_index)
                    == Some("SkyAtmosphereComponent")
            })
            .expect("donor SkyAtmosphereComponent export");
        let (orig_props, orig_tail) = read_sky_atmo_props(&builder, atmo_idx, &usmap);
        let orig_rayleigh = orig_props.get("RayleighScatteringScale").cloned();
        let orig_hfc = match orig_props.get("HeightFogContribution") {
            Some(PropertyValue::Float(v)) => *v,
            other => panic!("expected donor HeightFogContribution float, got {other:?}"),
        };
        assert!(matches!(
            orig_props.get("MieScatteringScale"),
            Some(PropertyValue::Float(v)) if (*v - 0.012).abs() < 1e-4
        ));
        assert!(
            (orig_hfc - 4.124).abs() < 1e-2,
            "expected Wales donor HeightFogContribution ~= 4.124, got {orig_hfc}"
        );

        let partial = builder
            .patch_stage_atmosphere(
                &StageAtmospherePatchSpec {
                    mie_scattering_scale: Some(0.0072),
                    ..Default::default()
                },
                &usmap,
            )
            .unwrap();
        assert_eq!(partial, 5);
        let (partial_props, _) = read_sky_atmo_props(&builder, atmo_idx, &usmap);
        assert!(matches!(
            partial_props.get("MieScatteringScale"),
            Some(PropertyValue::Float(v)) if (*v - 0.0072).abs() < 1e-6
        ));
        assert!(matches!(
            partial_props.get("HeightFogContribution"),
            Some(PropertyValue::Float(v)) if (*v - orig_hfc).abs() < 1e-5
        ));

        let full = builder
            .patch_stage_atmosphere(
                &StageAtmospherePatchSpec {
                    mie_scattering_scale: Some(0.0058),
                    height_fog_contribution: Some(2.60),
                    ..Default::default()
                },
                &usmap,
            )
            .unwrap();
        assert_eq!(full, 5);

        let tmp = std::env::temp_dir().join("ue_asset_sky_atmo_patch_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgSkyAtmoOracle.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();
        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        let (props, tail) = read_sky_atmo_props(&reloaded, atmo_idx, &usmap);
        assert_eq!(tail, orig_tail);
        assert_eq!(props.get("RayleighScatteringScale"), orig_rayleigh.as_ref());
        assert_sky_atmo_float(&props, "MieScatteringScale", 0.0058, 1e-6);
        assert_sky_atmo_float(&props, "MieAnisotropy", 0.75, 1e-5);
        assert_sky_atmo_float(&props, "HeightFogContribution", 2.60, 1e-5);
        let sky_idx = reloaded
            .header
            .exports
            .iter()
            .position(|e| {
                resolve_import_name(&reloaded.header, e.class_index)
                    .is_some_and(|c| c.starts_with("BC_DMSky_"))
            })
            .expect("BC_DMSky_* export");
        let (sky_props, _) = read_bc_dm_sky_props(&reloaded, sky_idx, &usmap);
        assert_uds_float_slot(&sky_props, UDS_CACHE_IDX_MIE_SCATTERING_SCALE, 0.0058, 1e-6);
        assert_uds_float_slot(
            &sky_props,
            UDS_CACHE_IDX_HEIGHT_FOG_CONTRIBUTION,
            2.60,
            1e-5,
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_sky_atmo_float(
        props: &BTreeMap<String, PropertyValue>,
        key: &str,
        expected: f32,
        tol: f32,
    ) {
        assert!(
            matches!(props.get(key), Some(PropertyValue::Float(v)) if (*v - expected).abs() < tol),
            "{key} expected {expected}, got {:?}",
            props.get(key)
        );
    }

    fn read_bc_dm_sky_props(
        builder: &UmapBuilder,
        sky_idx: usize,
        usmap: &Usmap,
    ) -> (BTreeMap<String, PropertyValue>, Vec<u8>) {
        let sky_cls =
            resolve_import_name(&builder.header, builder.header.exports[sky_idx].class_index)
                .expect("BC_DMSky_* class name");
        let payload = &builder.exports_data[sky_idx];
        let mut pos = 0usize;
        let props = read_unversioned_properties(payload, &mut pos, usmap, sky_cls).unwrap();
        (props, payload[pos..].to_vec())
    }

    fn assert_uds_float_slot(
        props: &BTreeMap<String, PropertyValue>,
        idx: usize,
        expected: f64,
        tol: f64,
    ) {
        for key in ["Cached Floats Old", "Cached Floats New"] {
            let Some(PropertyValue::Array(items)) = props.get(key) else {
                panic!("missing {key}");
            };
            assert!(
                matches!(
                    items.get(idx),
                    Some(PropertyValue::Double(v)) if (*v - expected).abs() <= tol
                ),
                "{key}[{idx}] got {:?}, expected {expected}",
                items.get(idx)
            );
        }
        let Some(PropertyValue::Array(changing)) = props.get("Cached Value Changing") else {
            panic!("missing Cached Value Changing");
        };
        assert_eq!(changing.get(idx), Some(&PropertyValue::Bool(false)));
    }

    fn assert_uds_color_slot(
        props: &BTreeMap<String, PropertyValue>,
        idx: usize,
        expected: [f32; 4],
        tol: f32,
    ) {
        for key in ["Cached Colors Old", "Cached Colors New"] {
            let Some(PropertyValue::Array(items)) = props.get(key) else {
                panic!("missing {key}");
            };
            assert!(
                matches!(
                    items.get(idx),
                    Some(PropertyValue::LinearColor(c)) if color_matches_f32(*c, expected, tol)
                ),
                "{key}[{idx}] got {:?}, expected {expected:?}",
                items.get(idx)
            );
        }
        let Some(PropertyValue::Array(changing)) = props.get("Cached Value Changing") else {
            panic!("missing Cached Value Changing");
        };
        assert_eq!(changing.get(idx), Some(&PropertyValue::Bool(false)));
    }

    fn sample_uds_cache_dm_spec(intensity: f32, lhc: [f32; 4], ev: f32) -> BakedDmLightingSpec {
        let base = "/Game/Levels/WrcgUdsCacheOracleBakedOcclusionTextures";
        BakedDmLightingSpec {
            indirection_map_pkg: format!("{base}/T_IndirectionTexture_M"),
            probe_z_offset_map_pkg: format!("{base}/T_ProbeColumnsHeightAtlas_M"),
            sh_texture_pkgs: std::array::from_fn(|i| format!("{base}/T_ProbesSHCoeff_{i}")),
            shadow_map_pkgs: std::array::from_fn(|i| format!("{base}/T_BakedShadow_{i}")),
            dm_num_brick_lods: 2,
            dm_global_bounds_min_cm: [-10_000.0, -10_000.0, -1_000.0],
            dm_global_bounds_max_cm: [10_000.0, 10_000.0, 5_000.0],
            dm_height_scale_offset: [6_000.0, -1_000.0],
            dm_sh_scale_offsets: std::array::from_fn(|_| [1.0, 0.0]),
            dm_irradiance_brick_sizes: vec![[8, 8, 4], [8, 8, 4]],
            dm_irradiance_brick_extents_cm: vec![
                [1_400.0, 1_400.0, 4_000.0],
                [5_600.0, 5_600.0, 4_000.0],
            ],
            dm_occlusion_pow: 1.3,
            dm_sky_bounce: 0.5,
            dm_sun_bounce: 0.5,
            skylight_intensity: intensity,
            skylight_lower_hemisphere_color: lhc,
            sun_day_time: 1_100.0,
            sun_time_range: [600.0, 1_800.0],
            precomputed_shadows_global: 1.0,
            auto_exposure_bias: ev,
        }
    }

    fn get_uds_slot<'a>(
        props: &'a BTreeMap<String, PropertyValue>,
        key: &str,
        idx: usize,
    ) -> Option<&'a PropertyValue> {
        match props.get(key) {
            Some(PropertyValue::Array(items)) => items.get(idx),
            _ => None,
        }
    }

    fn verify_uds_cache_and_pp_reloaded(
        reloaded: &UmapBuilder,
        usmap: &Usmap,
        sky_idx: usize,
        pp_idx: usize,
        orig_sky: &BTreeMap<String, PropertyValue>,
        orig_sky_tail: &[u8],
    ) {
        let (sky_props, sky_tail) = read_bc_dm_sky_props(reloaded, sky_idx, usmap);
        assert_eq!(sky_tail, orig_sky_tail);
        assert_uds_float_slot(
            &sky_props,
            UDS_CACHE_IDX_HEIGHT_FOG_CONTRIBUTION,
            2.60,
            1e-5,
        );
        assert_uds_float_slot(&sky_props, UDS_CACHE_IDX_SKYLIGHT_INTENSITY, 1.47, 1e-5);
        assert_uds_float_slot(&sky_props, UDS_CACHE_IDX_MIE_SCATTERING_SCALE, 0.0058, 1e-6);
        assert_uds_color_slot(
            &sky_props,
            UDS_CACHE_IDX_LOWER_HEMISPHERE_COLOR,
            [0.58, 0.58, 0.54, 1.0],
            1e-5,
        );
        assert!(matches!(
            sky_props.get("Sky Light Intensity Internal"),
            Some(PropertyValue::Double(v)) if (*v - 1.47).abs() <= 1e-5
        ));
        assert_eq!(
            get_uds_slot(&sky_props, "Cached Floats Old", 43),
            get_uds_slot(orig_sky, "Cached Floats Old", 43)
        );
        assert_eq!(
            get_uds_slot(&sky_props, "Cached Colors Old", 59),
            get_uds_slot(orig_sky, "Cached Colors Old", 59)
        );

        let mut pp_pos = 0usize;
        let pp_props = read_unversioned_properties(
            &reloaded.exports_data[pp_idx],
            &mut pp_pos,
            usmap,
            "PostProcessComponent",
        )
        .unwrap();
        let PropertyValue::Struct { fields, .. } = pp_props.get("Settings").unwrap() else {
            panic!("PostProcessComponent Settings must be a struct");
        };
        assert!(matches!(
            fields.get("AutoExposureBias"),
            Some(PropertyValue::Float(v)) if (*v - 0.55).abs() < 1e-5
        ));
        assert_eq!(
            fields.get("bOverride_AutoExposureBias"),
            Some(&PropertyValue::Bool(true))
        );
        assert_eq!(
            fields.get("bOverride_AutoExposureBiasCurve"),
            Some(&PropertyValue::Bool(false))
        );
    }

    #[test]
    fn uds_sky_cache_and_post_process_round_trip_on_wales_donor() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder.set_target_package("/Game/Levels/WrcgUdsCacheOracle", "WrcgUdsCacheOracle");
        let sky_idx = builder
            .header
            .exports
            .iter()
            .position(|e| {
                resolve_import_name(&builder.header, e.class_index)
                    .is_some_and(|c| c.starts_with("BC_DMSky_"))
            })
            .expect("BC_DMSky_* export");
        let pp_idx = builder
            .header
            .exports
            .iter()
            .position(|e| {
                resolve_import_name(&builder.header, e.class_index) == Some("PostProcessComponent")
            })
            .expect("PostProcessComponent export");
        let (orig_sky, orig_sky_tail) = read_bc_dm_sky_props(&builder, sky_idx, &usmap);

        builder
            .patch_stage_atmosphere(
                &StageAtmospherePatchSpec {
                    mie_scattering_scale: Some(0.0058),
                    height_fog_contribution: Some(2.60),
                    auto_exposure_bias: 0.55,
                    ..Default::default()
                },
                &usmap,
            )
            .unwrap();
        let dm_spec = sample_uds_cache_dm_spec(1.47, [0.58, 0.58, 0.54, 1.0], 0.55);
        builder.apply_baked_dm_lighting(&usmap, &dm_spec).unwrap();

        let tmp = std::env::temp_dir().join("ue_asset_uds_sky_cache_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgUdsCacheOracle.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        verify_uds_cache_and_pp_reloaded(
            &reloaded,
            &usmap,
            sky_idx,
            pp_idx,
            &orig_sky,
            &orig_sky_tail,
        );

        // Guardrail: refuse to patch a mismatched/unknown baseline slot.
        let mut bogus_props = orig_sky;
        if let Some(PropertyValue::Array(items)) = bogus_props.get_mut("Cached Floats Old") {
            items[UDS_CACHE_IDX_HEIGHT_FOG_CONTRIBUTION] = PropertyValue::Double(999.0);
        }
        assert!(
            apply_uds_sky_cache_patch(
                &mut bogus_props,
                UdsSkyCachePatch {
                    height_fog_contribution: Some(2.60),
                    ..Default::default()
                },
                UdsSkyCachePatch::default(),
                "BC_DMSky_Candidate_C",
            )
            .is_err()
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn weather_actor_global_wetness_patch_round_trips_without_layout_corruption() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder.set_target_package("/Game/Levels/WrcgWeatherOracle", "WrcgWeatherOracle");
        let weather_idx = builder
            .header
            .exports
            .iter()
            .position(|e| {
                resolve_import_name(&builder.header, e.class_index) == Some("BC_WeatherActor_C")
            })
            .expect("donor BC_WeatherActor_C export");
        let original = builder.exports_data[weather_idx].clone();
        let mut op = 0usize;
        let original_props =
            read_unversioned_properties(&original, &mut op, &usmap, "BC_WeatherActor_C").unwrap();
        let original_tail = original[op..].to_vec();

        let patched = builder
            .patch_stage_atmosphere(
                &StageAtmospherePatchSpec {
                    latitude: 49.612,
                    longitude: 7.318,
                    month: 8,
                    day: 22,
                    time_zone_hours: 1.0,
                    cloud_coverage: 0.55,
                    fog_amount: 1.05,
                    auto_exposure_bias: CALIBRATED_AUTO_EXPOSURE_BIAS,
                    stage_min_z_cm: -1_200.0,
                    track_dust_type: 0.0,
                    crowd_manager_region: None,
                    global_wetness: 0.0,
                    mie_scattering_scale: None,
                    height_fog_contribution: None,
                    ..Default::default()
                },
                &usmap,
            )
            .unwrap();
        assert_eq!(patched, 5);

        let tmp = std::env::temp_dir().join("ue_asset_weather_patch_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgWeatherOracle.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();
        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        let payload = &reloaded.exports_data[weather_idx];
        let mut pos = 0usize;
        let props =
            read_unversioned_properties(payload, &mut pos, &usmap, "BC_WeatherActor_C").unwrap();
        assert_eq!(&payload[pos..], original_tail.as_slice());
        assert_eq!(props.len(), original_props.len());
        let PropertyValue::Struct { fields, .. } = props.get("weather_data").unwrap() else {
            panic!("weather_data must remain a WeatherData struct");
        };
        assert_eq!(
            fields.get("global_wetness"),
            Some(&PropertyValue::Float(0.0))
        );
        let PropertyValue::Struct {
            fields: orig_fields,
            ..
        } = original_props.get("weather_data").unwrap()
        else {
            panic!("donor weather_data must be a struct");
        };
        for (key, orig_val) in orig_fields {
            if key != "global_wetness" {
                assert_eq!(
                    fields.get(key),
                    Some(orig_val),
                    "weather_data.{key} must be preserved verbatim"
                );
            }
        }
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn oracle_usmap_and_builder(package: &str, world: &str) -> Option<(Usmap, UmapBuilder)> {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let wales_path = find_wales_donor(&root)?;
        if !usmap_path.is_file() {
            return None;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder.set_target_package(package, world);
        Some((usmap, builder))
    }

    #[test]
    fn stock_rvt_volume_round_trips_bounds_and_virtual_texture() {
        let Some((usmap, mut builder)) =
            oracle_usmap_and_builder("/Game/Levels/WrcgRvtVolOracle", "WrcgRvtVolOracle")
        else {
            return;
        };
        let rvt_spec = crate::world_partition::StockRvtVolumeSpec {
            actor_name: "WrcgRvtVolume_RVT_Munster".to_string(),
            rvt_package_path: "/Game/Environments/AlsaceS2Munster/VirtualTexture/RVT_Munster"
                .to_string(),
            rvt_object_name: "RVT_Munster".to_string(),
            bounds_min_cm: [-100_000.0, -200_000.0, -30_000.0],
            bounds_max_cm: [101_000.0, 204_000.0, 60_000.0],
        };
        let (rvt_actor, rvt_comp) =
            crate::world_partition::add_stock_rvt_volume(&mut builder, &rvt_spec, &usmap).unwrap();

        let tmp = std::env::temp_dir().join("ue_asset_rvt_volume_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgRvtVolOracle.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();
        let reloaded = UmapBuilder::open_donor(&dst).unwrap();

        let rvt_exp = &reloaded.header.exports[(rvt_actor - 1) as usize];
        assert_eq!(
            resolve_import_name(&reloaded.header, rvt_exp.class_index),
            Some("RuntimeVirtualTextureVolume")
        );
        let mut rp = 0usize;
        let rprops = read_unversioned_properties(
            &reloaded.exports_data[(rvt_comp - 1) as usize],
            &mut rp,
            &usmap,
            "RuntimeVirtualTextureComponent",
        )
        .unwrap();
        let Some(PropertyValue::Object(rvt_imp)) = rprops.get("VirtualTexture") else {
            panic!("RVT volume missing VirtualTexture");
        };
        assert_eq!(
            resolve_import_name(&reloaded.header, *rvt_imp),
            Some("RVT_Munster")
        );
        assert_eq!(
            rprops.get("RelativeLocation"),
            Some(&PropertyValue::Vector3(rvt_spec.bounds_min_cm))
        );
        assert_eq!(
            rprops.get("RelativeScale3D"),
            Some(&PropertyValue::Vector3([201_000.0, 404_000.0, 90_000.0]))
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn rvt_writer_and_hism_override_materials_round_trip() {
        let Some((usmap, mut builder)) =
            oracle_usmap_and_builder("/Game/Levels/WrcgRvtWriterOracle", "WrcgRvtWriterOracle")
        else {
            return;
        };
        // RVT-only terrain writer copy with MI_Terrain9MatBlend1005 + RuntimeVirtualTextures.
        let mut writer = StaticMeshActorSpec::new(
            "WrcgRvtWriter_0_0",
            "/Game/Environments/Test/Meshes/SM_Terrain_0_0",
            "SM_Terrain_0_0",
        );
        writer.location = [12_800.0, -6_400.0, 250.0];
        writer.no_collision = true;
        writer.cast_shadow = false;
        writer.override_materials.push((
            "/Game/Environments/AlsaceS2Munster/TerrainMaterialInstances/MI_Terrain9MatBlend1005"
                .to_string(),
            "MI_Terrain9MatBlend1005".to_string(),
        ));
        writer.runtime_virtual_textures.push((
            "/Game/Environments/AlsaceS2Munster/VirtualTexture/RVT_Munster".to_string(),
            "RVT_Munster".to_string(),
        ));
        writer.rvt_render_pass_type = Some("Never");
        let (_writer_actor, writer_comp) = builder.add_static_mesh_actor(&writer, &usmap).unwrap();

        // 3. RVT-tinted grass HISM with stock override materials.
        let hism_spec = HismActorSpec {
            actor_name: "PCGGrass_TestRibwort".to_string(),
            component_name: "HISM_TestRibwort".to_string(),
            mesh_package_path: "/Game/Foliage/GroundCover/Ribwort/SM_Ribwort_01".to_string(),
            mesh_asset_name: "SM_Ribwort_01".to_string(),
            override_materials: vec![(
                "/Game/Foliage/GroundCover/Ribwort/Generated/MI_Ribwort_RVT_Munster".to_string(),
                "MI_Ribwort_RVT_Munster".to_string(),
            )],
            sorted_instances: vec![0],
            instance_reorder_table: vec![0],
            num_built_instances: 1,
            instance_count_to_render: 1,
            occlusion_layer_num_nodes: 1,
            built_instance_bounds_min: [-100.0, -100.0, 0.0],
            built_instance_bounds_max: [100.0, 100.0, 300.0],
            mesh_bounds_origin: [0.0, 0.0, 131.0],
            mesh_bounds_extent: [55.0, 55.0, 131.0],
            mesh_bounds_radius: 150.0,
            start_cull_distance: 10_000,
            end_cull_distance: 15_000,
            render_flags: HismRenderFlags::grass_or_shrub(),
            hism_extras: vec![0x01, 0x00, 0x00, 0x00],
        };
        let (_hism_actor, hism_comp) = builder.add_hism_actor(&hism_spec, &usmap).unwrap();

        let tmp = std::env::temp_dir().join("ue_asset_rvt_writer_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgRvtWriterOracle.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();
        let reloaded = UmapBuilder::open_donor(&dst).unwrap();

        assert_rvt_writer_props(&reloaded, writer_comp, &usmap);
        assert_hism_override_material(&reloaded, hism_comp, &usmap);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_rvt_writer_props(umap: &UmapBuilder, writer_comp: i32, usmap: &Usmap) {
        let mut wp = 0usize;
        let wprops = read_unversioned_properties(
            &umap.exports_data[(writer_comp - 1) as usize],
            &mut wp,
            usmap,
            "StaticMeshComponent",
        )
        .unwrap();
        let Some(PropertyValue::Array(rvts)) = wprops.get("RuntimeVirtualTextures") else {
            panic!("writer missing RuntimeVirtualTextures");
        };
        assert_eq!(rvts.len(), 1);
        let PropertyValue::Object(rvt_obj) = rvts[0] else {
            panic!("RVT entry must be ObjectProperty");
        };
        assert_eq!(
            resolve_import_name(&umap.header, rvt_obj),
            Some("RVT_Munster")
        );
        assert!(
            usmap
                .get_enum("ERuntimeVirtualTextureMainPassType")
                .is_some()
        );
        let never = usmap
            .enum_value("ERuntimeVirtualTextureMainPassType", "Never")
            .unwrap_or(0) as u8;
        assert_eq!(
            wprops.get("VirtualTextureRenderPassType"),
            Some(&PropertyValue::Byte(never))
        );
        assert_eq!(wprops.get("CastShadow"), Some(&PropertyValue::Bool(false)));
        let Some(PropertyValue::Array(wmats)) = wprops.get("OverrideMaterials") else {
            panic!("writer missing OverrideMaterials");
        };
        let PropertyValue::Object(wmat) = wmats[0] else {
            panic!("writer override must be ObjectProperty");
        };
        assert_eq!(
            resolve_import_name(&umap.header, wmat),
            Some("MI_Terrain9MatBlend1005")
        );
    }

    fn assert_hism_override_material(umap: &UmapBuilder, hism_comp: i32, usmap: &Usmap) {
        let mut hp = 0usize;
        let hprops = read_unversioned_properties(
            &umap.exports_data[(hism_comp - 1) as usize],
            &mut hp,
            usmap,
            "HierarchicalInstancedStaticMeshComponent",
        )
        .unwrap();
        let Some(PropertyValue::Array(hmats)) = hprops.get("OverrideMaterials") else {
            panic!("HISM missing OverrideMaterials");
        };
        assert_eq!(hmats.len(), 1);
        let PropertyValue::Object(hmat) = hmats[0] else {
            panic!("HISM override must be ObjectProperty");
        };
        assert_eq!(
            resolve_import_name(&umap.header, hmat),
            Some("MI_Ribwort_RVT_Munster")
        );
    }

    #[test]
    fn hism_override_materials_preserves_null_slots_for_bark_only_override() {
        let Some((usmap, mut builder)) =
            oracle_usmap_and_builder("/Game/Levels/WrcgBirchBarkOracle", "WrcgBirchBarkOracle")
        else {
            return;
        };
        let white_bark = (
            "/Game/Environments/Test/Materials/MI_WrcgTestBirchWhiteBark".to_string(),
            "MI_WrcgTestBirchWhiteBark".to_string(),
        );
        let hism_spec = HismActorSpec {
            actor_name: "InstancedFoliage_BirchTest".to_string(),
            component_name: "HISM_BirchTest".to_string(),
            mesh_package_path: "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch03".to_string(),
            mesh_asset_name: "SM_Silverbirch03".to_string(),
            override_materials: vec![
                white_bark.clone(),
                (String::new(), String::new()),
                white_bark,
            ],
            sorted_instances: vec![0],
            instance_reorder_table: vec![0],
            num_built_instances: 1,
            instance_count_to_render: 1,
            occlusion_layer_num_nodes: 1,
            built_instance_bounds_min: [0.0, 0.0, 0.0],
            built_instance_bounds_max: [100.0, 100.0, 500.0],
            mesh_bounds_origin: [0.0, 0.0, 250.0],
            mesh_bounds_extent: [100.0, 100.0, 250.0],
            mesh_bounds_radius: 300.0,
            start_cull_distance: 40_000,
            end_cull_distance: 60_000,
            hism_extras: vec![0u8; 4],
            render_flags: HismRenderFlags::tree(),
        };
        let (_, hism_comp) = builder.add_hism_actor(&hism_spec, &usmap).unwrap();
        let mut hp = 0usize;
        let hprops = read_unversioned_properties(
            &builder.exports_data[(hism_comp - 1) as usize],
            &mut hp,
            &usmap,
            "HierarchicalInstancedStaticMeshComponent",
        )
        .unwrap();
        let Some(PropertyValue::Array(hmats)) = hprops.get("OverrideMaterials") else {
            panic!("HISM missing OverrideMaterials");
        };
        assert_eq!(hmats.len(), 3);
        let (PropertyValue::Object(s0), PropertyValue::Object(s1), PropertyValue::Object(s2)) =
            (&hmats[0], &hmats[1], &hmats[2])
        else {
            panic!("expected ObjectProperty slots in OverrideMaterials");
        };
        assert_eq!(
            resolve_import_name(&builder.header, *s0),
            Some("MI_WrcgTestBirchWhiteBark")
        );
        assert_eq!(*s1, 0, "empty leaf slot must serialize as FPackageIndex(0)");
        assert_eq!(*s2, *s0, "transition bark slot must reuse white bark MIC");
    }

    #[test]
    fn physics_actor_and_hidden_support_actor_roundtrip_against_usmap() {
        let Some((usmap, mut builder)) =
            oracle_usmap_and_builder("/Game/Levels/WrcgPhysicsOracle", "WrcgPhysicsOracle")
        else {
            return;
        };
        let mut phys_spec = PhysicsActorSpec::new(
            "WrcgBreakable_SIGN_0",
            "/Game/Environments/Test/Props/SM_SIGN_0",
            "SM_SIGN_0",
        );
        phys_spec.location = [1_200.0, -450.0, 120.0];
        phys_spec.rotation = [1.5, 48.0, -2.0];
        phys_spec.scale = [0.75, 0.75, 0.75];
        phys_spec.max_draw_distance = 40_000.0;
        phys_spec.override_materials = vec![(
            "/Game/Environments/Test/Materials/MI_Sign".to_string(),
            "MI_Sign".to_string(),
        )];
        phys_spec.mass_kg_override = Some(8.0);
        phys_spec.phys_material = Some((
            "/Game/Data/Gameplay/PhysicalMaterials/PM_WallPlasticBarrier".to_string(),
            "PM_WallPlasticBarrier".to_string(),
        ));

        let (phys_actor_ref, phys_smc_ref) = builder.add_physics_actor(&phys_spec, &usmap).unwrap();
        let (sup_actor_ref, sup_smc_ref) = builder
            .add_hidden_physics_support_actor(
                "WrcgPhysicsSupport_000",
                "/Game/Environments/Test/PhysicsSupport/SM_ChaosSupport_000",
                "SM_ChaosSupport_000",
                &usmap,
            )
            .unwrap();

        let tmp = std::env::temp_dir().join("ue_asset_physics_actor_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgPhysicsOracle.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();
        let reloaded = UmapBuilder::open_donor(&dst).unwrap();

        assert_physics_actor_exports(&reloaded, phys_actor_ref, phys_smc_ref, &usmap);
        assert_physics_support_exports(&reloaded, sup_actor_ref, sup_smc_ref, &usmap);

        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_physics_actor_exports(
        umap: &UmapBuilder,
        actor_ref: i32,
        smc_ref: i32,
        usmap: &Usmap,
    ) {
        let level_actors = umap.level_actors().unwrap();
        assert!(level_actors.contains(&actor_ref));
        let actor_exp = &umap.header.exports[(actor_ref - 1) as usize];
        assert_eq!(
            resolve_import_name(&umap.header, actor_exp.class_index),
            Some("BC_PhysicsActor_C")
        );
        let mut ap = 0usize;
        let aprops = read_unversioned_properties(
            &umap.exports_data[(actor_ref - 1) as usize],
            &mut ap,
            usmap,
            "BC_PhysicsActor_C",
        )
        .unwrap();
        assert_eq!(
            aprops.get("bCanBeInCluster"),
            Some(&PropertyValue::Bool(false))
        );
        assert_eq!(
            aprops.get("RootComponent"),
            Some(&PropertyValue::Object(smc_ref))
        );
        let Some(PropertyValue::Object(phys_comp_ref)) = aprops.get("PhysicsActor") else {
            panic!("BC_PhysicsActor_C missing PhysicsActor object ref");
        };
        assert_eq!(
            aprops.get("BlueprintCreatedComponents"),
            Some(&PropertyValue::Array(vec![PropertyValue::Object(
                *phys_comp_ref
            )]))
        );

        let phys_exp = &umap.header.exports[(*phys_comp_ref - 1) as usize];
        assert_eq!(phys_exp.outer_index, actor_ref);
        assert_eq!(phys_exp.object_flags, 0x0000_0000);
        assert_eq!(
            resolve_import_name(&umap.header, phys_exp.class_index),
            Some("PhysicsActorComponent")
        );
        assert_eq!(
            resolve_import_name(&umap.header, phys_exp.template_index),
            Some("PhysicsActor_GEN_VARIABLE")
        );
        let mut pp = 0usize;
        let pprops = read_unversioned_properties(
            &umap.exports_data[(*phys_comp_ref - 1) as usize],
            &mut pp,
            usmap,
            "PhysicsActorComponent",
        )
        .unwrap();
        assert_eq!(
            pprops.get("bNetAddressable"),
            Some(&PropertyValue::Bool(true))
        );
        let scs = usmap
            .enum_value("EComponentCreationMethod", "SimpleConstructionScript")
            .unwrap() as u8;
        assert_eq!(
            pprops.get("CreationMethod"),
            Some(&PropertyValue::Byte(scs))
        );

        let mut sp = 0usize;
        let sprops = read_unversioned_properties(
            &umap.exports_data[(smc_ref - 1) as usize],
            &mut sp,
            usmap,
            "StaticMeshComponent",
        )
        .unwrap();
        assert_eq!(
            sprops.get("LDMaxDrawDistance"),
            Some(&PropertyValue::Float(40_000.0))
        );
        assert_eq!(
            sprops.get("CachedMaxDrawDistance"),
            Some(&PropertyValue::Float(40_000.0))
        );
        let Some(PropertyValue::Struct { fields: body, .. }) = sprops.get("BodyInstance") else {
            panic!("PhysicsActor SMC missing BodyInstance");
        };
        assert_eq!(body.get("bOverrideMass"), Some(&PropertyValue::Bool(true)));
        assert_eq!(
            body.get("MassInKgOverride"),
            Some(&PropertyValue::Float(8.0))
        );
        let Some(PropertyValue::Object(pm_imp)) = body.get("PhysMaterialOverride") else {
            panic!("PhysicsActor SMC missing PhysMaterialOverride");
        };
        assert_eq!(
            resolve_import_name(&umap.header, *pm_imp),
            Some("PM_WallPlasticBarrier")
        );
        let smc_exp = &umap.header.exports[(smc_ref - 1) as usize];
        let d0 = smc_exp.first_export_dependency as usize;
        let d_end = d0 + smc_exp.create_before_ser_deps as usize;
        assert!(umap.header.preload_dependencies[d0..d_end].contains(pm_imp));
    }

    fn assert_physics_support_exports(
        umap: &UmapBuilder,
        actor_ref: i32,
        smc_ref: i32,
        usmap: &Usmap,
    ) {
        assert!(umap.level_actors().unwrap().contains(&actor_ref));
        let mut ap = 0usize;
        let aprops = read_unversioned_properties(
            &umap.exports_data[(actor_ref - 1) as usize],
            &mut ap,
            usmap,
            "StaticMeshActor",
        )
        .unwrap();
        assert_eq!(aprops.get("bHidden"), Some(&PropertyValue::Bool(true)));

        let mut sp = 0usize;
        let sprops = read_unversioned_properties(
            &umap.exports_data[(smc_ref - 1) as usize],
            &mut sp,
            usmap,
            "StaticMeshComponent",
        )
        .unwrap();
        assert_eq!(
            sprops.get("bHiddenInGame"),
            Some(&PropertyValue::Bool(true))
        );
        assert_eq!(sprops.get("CastShadow"), Some(&PropertyValue::Bool(false)));
        let Some(PropertyValue::Struct { fields: body, .. }) = sprops.get("BodyInstance") else {
            panic!("support SMC missing BodyInstance");
        };
        let col_qp = usmap
            .enum_value("ECollisionEnabled", "QueryAndPhysics")
            .unwrap() as u8;
        assert_eq!(
            body.get("CollisionEnabled"),
            Some(&PropertyValue::Byte(col_qp))
        );
        let Some(PropertyValue::Name {
            index: prof_idx, ..
        }) = body.get("CollisionProfileName")
        else {
            panic!("support SMC missing CollisionProfileName");
        };
        assert_eq!(umap.header.name_at(*prof_idx), Some("Custom"));
        let Some(PropertyValue::Struct { fields: resp, .. }) = body.get("CollisionResponses")
        else {
            panic!("support SMC missing CollisionResponses");
        };
        let Some(PropertyValue::Array(arr)) = resp.get("ResponseArray") else {
            panic!("support SMC missing ResponseArray");
        };
        let resp_block = usmap.enum_value("ECollisionResponse", "ECR_Block").unwrap() as u8;
        let resp_ignore = usmap
            .enum_value("ECollisionResponse", "ECR_Ignore")
            .unwrap() as u8;
        let mut seen = BTreeMap::new();
        for entry in arr {
            let PropertyValue::Struct { fields, .. } = entry else {
                panic!("ResponseChannel not struct");
            };
            let PropertyValue::Name { index, .. } = fields["Channel"] else {
                panic!("Channel not Name");
            };
            let PropertyValue::Byte(r) = fields["Response"] else {
                panic!("Response not Byte");
            };
            seen.insert(umap.header.name_at(index).unwrap(), r);
        }
        assert_eq!(seen.get("PhysicsBody"), Some(&resp_block));
        assert_eq!(seen.get("WorldStatic"), Some(&resp_block));
        assert_eq!(seen.get("Vehicle"), Some(&resp_ignore));
        assert_eq!(seen.get("Pawn"), Some(&resp_ignore));
        assert_eq!(seen.get("Camera"), Some(&resp_ignore));
    }

    #[test]
    fn oracle_apply_baked_dm_lighting_wires_sun_skylight_and_all_12_imports() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let donor_path = root.join(
            "work/acr/native-compat/3522ae7b55456b98c3e858fcce36f9bb85b3c1517c6842c848b28afd9ca56bbc/templates/acr/Content/Levels/WalesS4HafrenSouth.umap",
        );
        if !usmap_path.is_file() || !donor_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&donor_path).unwrap();
        let base = "/Game/Levels/WrcgTestStageBakedOcclusionTextures";
        let spec = BakedDmLightingSpec {
            indirection_map_pkg: format!("{base}/T_IndirectionTexture_M"),
            probe_z_offset_map_pkg: format!("{base}/T_ProbeColumnsHeightAtlas_M"),
            sh_texture_pkgs: std::array::from_fn(|i| format!("{base}/T_ProbesSHCoeff_{i}")),
            shadow_map_pkgs: std::array::from_fn(|i| format!("{base}/T_BakedShadow_{i}")),
            dm_num_brick_lods: 2,
            dm_global_bounds_min_cm: [-140_000.0, -70_000.0, -5_000.0],
            dm_global_bounds_max_cm: [140_000.0, 70_000.0, 25_000.0],
            dm_height_scale_offset: [30_000.0, -5_000.0],
            dm_sh_scale_offsets: std::array::from_fn(|i| [1.0 + i as f64 * 0.1, -0.5]),
            dm_irradiance_brick_sizes: vec![[8, 8, 4], [8, 8, 4]],
            dm_irradiance_brick_extents_cm: vec![
                [1_400.0, 1_400.0, 4_000.0],
                [5_600.0, 5_600.0, 4_000.0],
            ],
            dm_occlusion_pow: 1.4,
            dm_sky_bounce: 0.5,
            dm_sun_bounce: 0.5,
            skylight_intensity: 1.5,
            skylight_lower_hemisphere_color: [0.3, 0.28, 0.26, 1.0],
            sun_day_time: 1200.0,
            sun_time_range: [700.0, 1700.0],
            precomputed_shadows_global: 1.0,
            auto_exposure_bias: 1.0,
        };

        let report = builder.apply_baked_dm_lighting(&usmap, &spec).unwrap();
        assert!(report.cubemap_skylight_neutralized);
        assert!(report.post_process_patched);

        let tmp = std::env::temp_dir().join("ue_asset_baked_dm_lighting_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgTestStage.umap");
        builder.set_target_package("/Game/Levels/WrcgTestStage", "WrcgTestStage");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        verify_baked_dm_lighting_reloaded(&reloaded, &usmap, &spec, &report);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn resolve_imp_pkg_name(reloaded: &UmapBuilder, r: i32) -> Option<String> {
        let imp = reloaded.header.imports.get((-r - 1) as usize)?;
        let pkg_imp = reloaded
            .header
            .imports
            .get((-imp.outer_index - 1) as usize)?;
        let base = reloaded.header.name_at(pkg_imp.object_name.0)?;
        let num = pkg_imp.object_name.1;
        Some(if num > 0 {
            format!("{base}_{}", num - 1)
        } else {
            base.to_string()
        })
    }

    fn verify_captured_skylight_dm_props(
        props: &BTreeMap<String, PropertyValue>,
        cbs: &[i32],
        spec: &BakedDmLightingSpec,
        report: &BakedDmLightingReport,
    ) {
        assert_eq!(
            props.get("DMNumBrickLODs"),
            Some(&PropertyValue::Int32(spec.dm_num_brick_lods))
        );
        assert_eq!(
            props.get("DMGlobalBounds"),
            Some(&PropertyValue::Box {
                min: spec.dm_global_bounds_min_cm,
                max: spec.dm_global_bounds_max_cm,
                is_valid: 1,
            })
        );
        assert_eq!(
            props.get("DMHeightScaleOffset"),
            Some(&PropertyValue::Vector2(spec.dm_height_scale_offset))
        );
        assert_eq!(
            props.get("DMIndirectionMap"),
            Some(&PropertyValue::Object(report.indirection_map_ref))
        );
        assert_eq!(
            props.get("DMProbeZOffsetMap"),
            Some(&PropertyValue::Object(report.probe_z_offset_map_ref))
        );
        assert_eq!(
            props.get("DMSHScaleOffsets"),
            Some(&PropertyValue::Array(
                spec.dm_sh_scale_offsets
                    .iter()
                    .copied()
                    .map(PropertyValue::Vector2)
                    .collect()
            ))
        );
        assert!(cbs.contains(&report.indirection_map_ref));
        assert!(cbs.contains(&report.probe_z_offset_map_ref));
        for &sr in &report.sh_texture_refs {
            assert!(cbs.contains(&sr), "SkyLight missing preload dep {sr}");
        }
    }

    fn verify_dm_imports_registered(
        reloaded: &UmapBuilder,
        spec: &BakedDmLightingSpec,
        report: &BakedDmLightingReport,
    ) {
        let mut all_12 = vec![
            (
                report.indirection_map_ref,
                spec.indirection_map_pkg.as_str(),
                "Texture2D",
            ),
            (
                report.probe_z_offset_map_ref,
                spec.probe_z_offset_map_pkg.as_str(),
                "Texture2D",
            ),
        ];
        for (i, &r) in report.sh_texture_refs.iter().enumerate() {
            all_12.push((r, spec.sh_texture_pkgs[i].as_str(), "VolumeTexture"));
        }
        for (i, &r) in report.shadow_map_refs.iter().enumerate() {
            all_12.push((r, spec.shadow_map_pkgs[i].as_str(), "VolumeTexture"));
        }
        for (r, expected_pkg, expected_cls) in all_12 {
            let imp = &reloaded.header.imports[(-r - 1) as usize];
            assert_eq!(
                reloaded.header.name_at(imp.class_name.0),
                Some(expected_cls)
            );
            assert_eq!(
                resolve_imp_pkg_name(reloaded, r).as_deref(),
                Some(expected_pkg)
            );
        }
    }

    fn verify_baked_dm_lighting_reloaded(
        reloaded: &UmapBuilder,
        usmap: &Usmap,
        spec: &BakedDmLightingSpec,
        report: &BakedDmLightingReport,
    ) {
        verify_dm_imports_registered(reloaded, spec, report);
        let (mut sun_ok, mut cap_ok, mut cube_ok, mut pp_ok) = (false, false, false, false);
        for (i, exp) in reloaded.header.exports.iter().enumerate() {
            let cls = resolve_import_name(&reloaded.header, exp.class_index).unwrap_or("");
            let name = reloaded.header.name_at(exp.object_name.0).unwrap_or("");
            let dep_start = exp.first_export_dependency.max(0) as usize;
            let cbs_end =
                dep_start + (exp.ser_before_ser_deps + exp.create_before_ser_deps).max(0) as usize;
            let cbs = reloaded
                .header
                .preload_dependencies
                .get(dep_start..cbs_end)
                .unwrap_or(&[]);
            for &d in cbs {
                if d < 0
                    && let Some(pkg) = resolve_imp_pkg_name(reloaded, d)
                {
                    assert!(
                        !pkg.contains("WalesS4HafrenSouthBakedOcclusionTextures"),
                        "{cls}:{name} leaked donor baked dep {pkg}"
                    );
                }
            }
            let mut p = 0usize;
            if cls == "DirectionalLightComponent" && name == "Sun" {
                let props = read_unversioned_properties(
                    &reloaded.exports_data[i],
                    &mut p,
                    usmap,
                    "DirectionalLightComponent",
                )
                .unwrap();
                assert_eq!(
                    props.get("bUsePrecomputedShadows"),
                    Some(&PropertyValue::Bool(true))
                );
                assert_eq!(
                    props.get("PrecomputedShadowsTimeRange"),
                    Some(&PropertyValue::Vector2(spec.sun_time_range))
                );
                assert!(report.shadow_map_refs.iter().all(|sr| cbs.contains(sr)));
                sun_ok = true;
            } else if cls == "SkyLightComponent" && name == "Captured Scene Sky Light" {
                let props = read_unversioned_properties(
                    &reloaded.exports_data[i],
                    &mut p,
                    usmap,
                    "SkyLightComponent",
                )
                .unwrap();
                verify_captured_skylight_dm_props(&props, cbs, spec, report);
                cap_ok = true;
            } else if cls == "SkyLightComponent" && name == "Cubemap Sky Light" {
                let props = read_unversioned_properties(
                    &reloaded.exports_data[i],
                    &mut p,
                    usmap,
                    "SkyLightComponent",
                )
                .unwrap();
                assert_eq!(props.get("DMNumBrickLODs"), Some(&PropertyValue::Int32(0)));
                assert!(!props.contains_key("DMSHTextures"));
                cube_ok = true;
            } else if cls == "PostProcessComponent" && name == "PostProcess" {
                let props = read_unversioned_properties(
                    &reloaded.exports_data[i],
                    &mut p,
                    usmap,
                    "PostProcessComponent",
                )
                .unwrap();
                let bias = props.get("Settings").and_then(|v| match v {
                    PropertyValue::Struct { fields, .. } => fields.get("AutoExposureBias"),
                    _ => None,
                });
                assert_eq!(bias, Some(&PropertyValue::Float(1.0)));
                pp_ok = true;
            }
        }
        assert!(sun_ok && cap_ok && cube_ok && pp_ok);
    }

    fn sample_uds_driving_spec() -> StageAtmospherePatchSpec {
        StageAtmospherePatchSpec {
            latitude: 38.5,
            longitude: 22.4,
            month: 9,
            day: 7,
            time_zone_hours: 3.0,
            cloud_coverage: 0.18,
            fog_amount: 0.25,
            auto_exposure_bias: CALIBRATED_AUTO_EXPOSURE_BIAS,
            stage_min_z_cm: -400.0,
            track_dust_type: 1.0,
            crowd_manager_region: Some("Greece".to_string()),
            global_wetness: 0.10,
            mie_scattering_scale: Some(0.0028),
            mie_anisotropy: Some(0.50),
            height_fog_contribution: Some(1.0),
            weather_fog_range: Some([0.0, 1.0]),
            weather_cloudy_range: Some([0.15, 0.85]),
            rayleigh_scattering_scale: Some(DayPhaseFloatSpec {
                sunrise: 0.04,
                day: 0.06,
                sunset: 0.04,
                night: 0.0331,
            }),
            overall_intensity: Some(DayPhaseWeatherFloatSpec {
                foggy_cloudy_blend_mode: FoggyCloudyBlendMode::Add,
                foggy_additive: -0.3,
                cloudy_additive: -0.3,
                sunrise: 1.3,
                day: 1.5,
                sunset: 1.3,
                night: 1.3,
            }),
            overall_intensity_internal: Some(2.0),
            sky_light_color_multiplier: Some(DayPhaseWeatherLinearColorSpec {
                foggy_additive: [0.0; 4],
                cloudy_additive: [0.0; 4],
                sunrise: [1.0; 4],
                day: [1.06, 0.99, 0.88, 1.0],
                sunset: [1.0; 4],
                night: [1.0; 4],
            }),
            lower_hemisphere_tint: Some([0.62, 0.50, 0.36, 1.0]),
            exposure_brightness_range: Some([-8.0, 3.8]),
            global_gloominess: Some(0.45),
            global_fogginess: Some(0.22),
            time_of_day: Some(1200.0),
        }
    }

    fn assert_reloaded_weather_driving_fields(
        reloaded: &UmapBuilder,
        weather_idx: usize,
        usmap: &Usmap,
        orig_weather_props: &BTreeMap<String, PropertyValue>,
        orig_weather_tail: &[u8],
    ) {
        let weather_payload = &reloaded.exports_data[weather_idx];
        let mut wp = 0usize;
        let weather_props =
            read_unversioned_properties(weather_payload, &mut wp, usmap, "BC_WeatherActor_C")
                .unwrap();
        assert_eq!(&weather_payload[wp..], orig_weather_tail);
        assert_eq!(weather_props.len(), orig_weather_props.len());
        let PropertyValue::Struct { fields, .. } = weather_props.get("weather_data").unwrap()
        else {
            panic!("weather_data must remain a WeatherData struct");
        };
        assert_eq!(
            fields.get("global_wetness"),
            Some(&PropertyValue::Float(0.10))
        );
        assert_eq!(
            fields.get("global_gloominess"),
            Some(&PropertyValue::Float(0.45))
        );
        assert_eq!(
            fields.get("global_fogginess"),
            Some(&PropertyValue::Float(0.22))
        );
        assert_eq!(
            fields.get("global_day_time"),
            Some(&PropertyValue::Float(1200.0))
        );
        let PropertyValue::Struct {
            fields: orig_fields,
            ..
        } = orig_weather_props.get("weather_data").unwrap()
        else {
            panic!("donor weather_data must be a struct");
        };
        for (key, orig_val) in orig_fields {
            if !matches!(
                key.as_str(),
                "global_wetness" | "global_gloominess" | "global_fogginess" | "global_day_time"
            ) {
                assert_eq!(
                    fields.get(key),
                    Some(orig_val),
                    "weather_data.{key} must remain untouched"
                );
            }
        }
    }

    #[test]
    fn uds_driving_inputs_and_weather_data_round_trip_on_wales_donor() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(wales_path) = find_wales_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut builder = UmapBuilder::open_donor(&wales_path).unwrap();
        builder.set_target_package("/Game/Levels/WrcgUdsDrivingOracle", "WrcgUdsDrivingOracle");

        let sky_idx = builder
            .header
            .exports
            .iter()
            .position(|e| {
                resolve_import_name(&builder.header, e.class_index) == Some("BC_DMSky_Candidate_C")
            })
            .expect("BC_DMSky_Candidate_C export");
        let weather_idx = builder
            .header
            .exports
            .iter()
            .position(|e| {
                resolve_import_name(&builder.header, e.class_index) == Some("BC_WeatherActor_C")
            })
            .expect("BC_WeatherActor_C export");
        let (_, orig_sky_tail) = read_bc_dm_sky_props(&builder, sky_idx, &usmap);
        let orig_weather = builder.exports_data[weather_idx].clone();
        let mut owp = 0usize;
        let orig_weather_props =
            read_unversioned_properties(&orig_weather, &mut owp, &usmap, "BC_WeatherActor_C")
                .unwrap();
        let orig_weather_tail = orig_weather[owp..].to_vec();

        let spec = sample_uds_driving_spec();
        assert_eq!(builder.patch_stage_atmosphere(&spec, &usmap).unwrap(), 6);

        let tmp = std::env::temp_dir().join("ue_asset_uds_driving_inputs_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgUdsDrivingOracle.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        assert_reloaded_uds_sky_and_atmo(&reloaded, sky_idx, &usmap, &spec, &orig_sky_tail);
        assert_reloaded_weather_driving_fields(
            &reloaded,
            weather_idx,
            &usmap,
            &orig_weather_props,
            &orig_weather_tail,
        );

        // Validation guardrails reject inverted or out-of-range inputs before mutating exports.
        let mut bad_fog = spec.clone();
        bad_fog.weather_fog_range = Some([2.0, 1.0]);
        assert!(builder.patch_stage_atmosphere(&bad_fog, &usmap).is_err());
        let mut bad_gloom = spec.clone();
        bad_gloom.global_gloominess = Some(1.5);
        assert!(builder.patch_stage_atmosphere(&bad_gloom, &usmap).is_err());
        let mut bad_aniso = spec.clone();
        bad_aniso.mie_anisotropy = Some(1.0);
        assert!(builder.patch_stage_atmosphere(&bad_aniso, &usmap).is_err());
        let mut bad_internal = spec.clone();
        bad_internal.overall_intensity_internal = Some(-0.5);
        assert!(
            builder
                .patch_stage_atmosphere(&bad_internal, &usmap)
                .is_err()
        );
        let mut bad_tod = spec;
        bad_tod.time_of_day = Some(2500.0);
        assert!(builder.patch_stage_atmosphere(&bad_tod, &usmap).is_err());
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_reloaded_uds_sky_and_atmo(
        reloaded: &UmapBuilder,
        sky_idx: usize,
        usmap: &Usmap,
        spec: &StageAtmospherePatchSpec,
        orig_sky_tail: &[u8],
    ) {
        let (sky_props, sky_tail) = read_bc_dm_sky_props(reloaded, sky_idx, usmap);
        assert_eq!(sky_tail, orig_sky_tail);
        verify_uds_driving_inputs(&sky_props, spec, "BC_DMSky_Candidate_C").unwrap();
        assert_uds_float_slot(&sky_props, UDS_CACHE_IDX_MIE_ANISOTROPY, 0.50, 1e-5);
        assert_uds_float_slot(&sky_props, UDS_CACHE_IDX_MIE_SCATTERING_SCALE, 0.0028, 1e-6);
        assert_uds_float_slot(&sky_props, UDS_CACHE_IDX_HEIGHT_FOG_CONTRIBUTION, 1.0, 1e-5);
        assert_eq!(
            sky_props.get("Weather Fog  Range"),
            Some(&PropertyValue::Vector2([0.0, 1.0]))
        );
        assert_eq!(
            sky_props.get("Weather Cloudy Range"),
            Some(&PropertyValue::Vector2([0.15, 0.85]))
        );
        assert_eq!(
            sky_props.get("Overall Intensity Internal"),
            Some(&PropertyValue::Double(2.0))
        );
        assert_eq!(
            sky_props.get("Time Of Day"),
            Some(&PropertyValue::Double(1200.0))
        );
        assert_eq!(
            sky_props.get("Sky Light Lower Hemisphere Tint (Capture Based)"),
            Some(&PropertyValue::LinearColor([0.62, 0.50, 0.36, 1.0]))
        );
        let atmo_idx = reloaded
            .header
            .exports
            .iter()
            .position(|e| {
                resolve_import_name(&reloaded.header, e.class_index)
                    == Some("SkyAtmosphereComponent")
            })
            .expect("SkyAtmosphereComponent export");
        let (atmo_props, _) = read_sky_atmo_props(reloaded, atmo_idx, usmap);
        assert_sky_atmo_float(&atmo_props, "MieAnisotropy", 0.50, 1e-5);
    }
}
