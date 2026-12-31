//! Visual `.P3D` prop & decal cooking, official ACR 0.7 donor MIC discovery,
//! WRCG-to-UE5 TRS decomposition, route clearance filtering, and per-tile terrain
//! albedo resolution planning.

use anyhow::Result;
use glam::{DMat3, DVec3, Mat4, Vec3};
use rayon::prelude::*;
use stage_core::StageBuildConfig;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use ue_asset::material::{
    FoliageTwoSidedCloneRequest, GlassCloneRequest, MaterialInstanceCloner,
    ServiceParkTerrainCloneRequest, TextureCloneRequest, WaterSurfaceCloneRequest,
    WorldUpSnowRockCloneRequest,
};
use ue_asset::pbr::{IorChannelLayout, SurfaceClass, transcode_ior_to_orm_rgba_with_options};
use ue_asset::static_mesh::{
    BodySetupAggGeom, ChaosSupportSlab, KBoxElem, MaterialImportClass,
    REPEATED_HIGH_POLY_LOD_SCREEN_SIZES, StaticMeshAsset, StaticMeshLodBuilder,
    StaticMeshMaterialRef, build_chaos_support_slabs_mesh,
};
use ue_asset::texture2d::{
    MipStorage, PixelFormat, Texture2DAsset, Texture2DMip, build_bc1_mip_chain,
    encode_rgba_to_bc3_with_source_alpha,
};
use ue_asset::umap::{DecalActorSpec, PhysicsActorSpec, StaticMeshActorSpec};
use wrcg_formats::WrcgFs;
use wrcg_formats::material::WrcgMaterialClass;
use wrcg_formats::p3d::{P3dLocalBox, P3dRenderSection, read_p3d, read_pma};
use wrcg_formats::pkg::PkgCollection;
use wrcg_formats::ptx::{PtxFormat, decode_surface_rgba8, read_ptx};
use wrcg_formats::route::RoutePoint;
use wrcg_formats::stage_extract::{
    ClothFenceIr, ExtractedPbrMaterial, ExtractedPrmAsset, ExtractedPropAsset, PlacedDecalInstance,
    PrmSourceKind, StageSourceIr,
};

use crate::clearance::{ClearanceCandidate, evaluate_route_clearance};
use crate::crowd_07::PropObstacleObb;
use crate::foliage_07::{is_exotic_native_flora_token, native_flora_species_key};
use crate::hism::MeshBounds;
use crate::pipeline_pkg::is_horizon_backdrop_token;
use crate::terrain::{
    RoadShoulderConformer, TILE_SIZE_M, TerrainSurfaceSampler, WorldTri,
    build_bc5_normal_mip_chain, build_flat_normal_bc5, downsample_normal_rgba8_to_max_dim,
    linear_to_srgb, srgb_to_linear, tile_touches_road_geometry,
};
use crate::visibility::{StageVisibilityProp, compute_stage_prop_draw_distances_cm};

/// Verified stock ACR 0.7 `DMPhysicalMaterial` package root.
pub(crate) const ACR_PHYSMAT_BASE: &str = "/Game/Data/Gameplay/PhysicalMaterials";
/// Thin post collision box full width/depth in UE5 cm for severed stakes/flags/arrow posts.
const THIN_POST_BOX_WIDTH_CM: f32 = 16.0;
/// Minimum vertical height of a thin post collision box in UE5 cm.
const THIN_POST_BOX_MIN_HEIGHT_CM: f32 = 40.0;
/// Grid cell size (meters) for grouping Chaos ground-support slabs under dynamic props.
const CHAOS_SUPPORT_CELL_M: f64 = 8.0;
/// Full `[x, y, z]` extents in UE5 cm for each Chaos ground-support slab (`10 m x 10 m x 0.5 m`).
const CHAOS_SUPPORT_SLAB_SIZE_CM: [f32; 3] = [1_000.0, 1_000.0, 50.0];
/// Vertical sink (UE5 cm) placing slab top face cleanly beneath the visual road/terrain surface.
const CHAOS_SUPPORT_TOP_SINK_CM: f64 = 1.5;

/// Classification for a destructible/movable rally prop emitted as `BC_PhysicsActor_C`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BreakableSpec {
    pub mass_kg: f32,
    pub physmat_name: &'static str,
    pub is_thin_post: bool,
}

const NEVER_DYNAMIC_TOKENS: &[&str] = &[
    "BUILDING",
    "HOUSE",
    "BARN",
    "CHALET",
    "SHED",
    "CABIN",
    "BRIDGE",
    "GUARDRAIL",
    "HIGHWAY",
    "WALL",
    "MUR",
    "VEHICLE",
    "CAR",
    "TRUCK",
    "VAN",
    "COMBI",
    "AMBULANCE",
    "BOULDER",
    "ROCK",
    "ROCHER",
    "HINKELSTEIN",
    "STONE",
    "CONTAINER",
    "TRIBUNE",
    "GRANDSTAND",
    "TOWER",
    "GANTRY",
    "ARCH",
    "BALLOON",
    "TENT",
    "CABLE",
    "WIRE",
    "LAMP",
    "LIGHT",
    "HAYSTACK",
    "HAYBALL",
    "HAYBALE",
    "BALE",
];

const CLUTTER_NEVER_PHYSICS_TOKENS: &[&str] = &[
    "BOTTLE",
    "CAMERA",
    "TABLE",
    "CHAIR",
    "CHAISE",
    "BENCH",
    "BANC",
    "CUP",
    "GLASS",
    "PHONE",
    "LAPTOP",
    "PUBLIC",
    "MARSHAL",
    "SPECTATOR",
];

/// Map-universal breakable/dynamic prop classifier combining WRCG `.PLM` rigid-body flags with
/// `_internal/wr_breakables.py` name/profile rules. Never marks buildings, walls, bridges,
/// guardrails, vehicles, tents, arches, balloons, or boulders dynamic.
#[must_use]
pub(crate) fn classify_breakable_prop(
    node_name: &str,
    psi_path: &str,
    ir_dynamic: bool,
) -> Option<BreakableSpec> {
    let combined = format!("{node_name} {psi_path}");
    let upper = combined.to_ascii_uppercase();
    if has_any_token(&combined, NEVER_DYNAMIC_TOKENS)
        || [
            "GUARDRAIL",
            "HIGHWAY",
            "HINKELSTEIN",
            "GRANDSTAND",
            "TRIBUNE",
            "BALLOON",
            "HAYSTACK",
            "HAYBALL",
            "HAYBALE",
            "FLAG_01_METAL",
        ]
        .iter()
        .any(|sub| upper.contains(sub))
    {
        return None;
    }
    if has_any_token(&combined, &["STICK", "STAKE"]) || upper.contains("STICK0") {
        return Some(BreakableSpec {
            mass_kg: 2.5,
            physmat_name: "PM_WallWood",
            is_thin_post: true,
        });
    }
    if upper.contains("BARRIER_CROWD")
        || (has_any_token(&combined, &["BARRIER"]) && has_any_token(&combined, &["CROWD"]))
    {
        return Some(BreakableSpec {
            mass_kg: 15.0,
            physmat_name: "PM_WallMetalPole",
            is_thin_post: false,
        });
    }
    if has_any_token(&combined, &["BANNER", "SPONSOR"]) {
        return Some(BreakableSpec {
            mass_kg: 12.0,
            physmat_name: "PM_WallWood",
            is_thin_post: false,
        });
    }
    if has_any_token(&combined, &["BALISE", "CHEVRON"]) {
        return Some(BreakableSpec {
            mass_kg: 8.0,
            physmat_name: "PM_WallPlasticBarrier",
            is_thin_post: false,
        });
    }
    classify_breakable_post_or_dynamic(&combined, &upper, node_name, psi_path, ir_dynamic)
}

fn classify_breakable_post_or_dynamic(
    combined: &str,
    upper: &str,
    node_name: &str,
    psi_path: &str,
    ir_dynamic: bool,
) -> Option<BreakableSpec> {
    if has_any_token(combined, &["ARROW"])
        && (has_any_token(combined, &["SIGN", "POST", "BRK", "BREAK"]) || ir_dynamic)
    {
        return Some(BreakableSpec {
            mass_kg: 6.0,
            physmat_name: "PM_WallMetalPole",
            is_thin_post: true,
        });
    }
    if has_any_token(combined, &["FLAG", "DRAPEAU"]) {
        return Some(BreakableSpec {
            mass_kg: 5.0,
            physmat_name: "PM_WallMetalPole",
            is_thin_post: true,
        });
    }
    if upper.contains("SIGN_PANELY")
        || upper.contains("SMALL_SIGN")
        || upper.contains("PANEL_T")
        || (ir_dynamic && has_any_token(combined, &["SIGN"]))
    {
        return Some(BreakableSpec {
            mass_kg: 5.0,
            physmat_name: "PM_WallMetalPole",
            is_thin_post: true,
        });
    }
    if has_any_token(combined, &["SNOW"])
        && (has_any_token(combined, &["POLE", "POST", "STICK", "STAKE", "MARKER"]) || ir_dynamic)
    {
        return Some(BreakableSpec {
            mass_kg: 3.0,
            physmat_name: "PM_WallPlasticBarrier",
            is_thin_post: true,
        });
    }
    if has_any_token(combined, &["CLOTH"]) && (has_any_token(combined, &["PANEL"]) || ir_dynamic) {
        return Some(BreakableSpec {
            mass_kg: 2.0,
            physmat_name: "PM_WallCloth",
            is_thin_post: false,
        });
    }
    if ir_dynamic
        && !is_foliage_hism_prop(node_name, psi_path)
        && !has_any_token(combined, CLUTTER_NEVER_PHYSICS_TOKENS)
    {
        if has_any_token(combined, &["CONE"]) {
            return Some(BreakableSpec {
                mass_kg: 3.0,
                physmat_name: "PM_WallPlasticBarrier",
                is_thin_post: false,
            });
        }
        if upper.contains("PLASTICBLOCKER") {
            return Some(BreakableSpec {
                mass_kg: 15.0,
                physmat_name: "PM_WallPlasticBarrier",
                is_thin_post: false,
            });
        }
        if has_any_token(combined, &["TYRE", "TIRE"]) {
            return Some(BreakableSpec {
                mass_kg: 12.0,
                physmat_name: "PM_WallPlasticBarrier",
                is_thin_post: false,
            });
        }
    }
    None
}

/// Official ACR 0.7 donor MIC archetype categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DonorArchetype {
    /// Standard opaque PBR surface (`MI_ItaLivPoles`, zero tint/detail overrides).
    Opaque,
    /// Tinted opaque PBR surface (`MI_MonBolStoneWallB`, exposes `Simple_BaseColorTintMultiply`
    /// with `Global_ColorIntensity = 1.0`) for per-instance colored props such as tents & barriers.
    TintedOpaque,
    /// Alpha-masked two-sided surface (`MI_SmallFencesAMetalSquaresNet`) for fences, flags, nets, banners.
    MaskedTwoSided,
    /// World-space / mesh decal (`MI_SaverneMeshDecals0203Drainage1`) for road markings, puddles, dirt patches.
    Decal,
    /// Snow-capable opaque surface (`MI_ItaLivPoles`) for winter stages.
    Snow,
    /// Dynamic weather tarmac/asphalt road (`MI_MunsterAsphalt1`, `M_AsphaltMaster_Adv`).
    AsphaltRoad,
    /// Layered dynamic gravel/dirt road (`MI_WalesS4HafrenSouthGravelRoad1`, `M_RoadSurface_Layered`).
    GravelRoad,
    /// Procedural UE5 water shader (`Water_FarMesh`, `Water_Material`).
    Water,
    /// Self-illuminated emissive lamp/window (`MI_MonBolStreetLampB`/`A`, `M_Simple` emissive).
    Emissive,
    /// Two-sided foliage with subsurface scattering (`MI_AleppoPine07LeafMat` zero-CameraFade,
    /// zero-InteractiveGrass primary; `MI_Olivetree01OliveleafMat` fallback; `M_SpeedTree`,
    /// `MSM_TwoSidedFoliage`, wind disabled).
    FoliageTwoSided,
    /// Thin translucent glass (`MI_MonBolHotelAGlass` / `MI_LightPoleBGlass`, `M_MasterGlassSimple`).
    Glass,
}

/// Discovered paths to the official ACR 0.7 donor `MaterialInstanceConstant` `.uasset` files
/// under `work/acr/acr07-donors/acr/Content/` and `work/acr/native-material-resources/`.
#[derive(Debug, Clone, Default)]
pub struct OfficialDonorMics {
    pub opaque: Option<PathBuf>,
    pub tinted_opaque: Option<PathBuf>,
    pub masked_two_sided: Option<PathBuf>,
    pub decal: Option<PathBuf>,
    pub snow: Option<PathBuf>,
    pub asphalt_road: Option<PathBuf>,
    pub gravel_road: Option<PathBuf>,
    pub water: Option<PathBuf>,
    pub emissive: Option<PathBuf>,
    pub foliage_two_sided: Option<PathBuf>,
    pub glass: Option<PathBuf>,
    pub service_park_terrain: Option<PathBuf>,
    pub world_up_snow_rock: Option<PathBuf>,
    pub masked_road: Option<PathBuf>,
    pub birch_bark: Option<PathBuf>,
}

/// Cleanest official ACR 0.7 `M_Simple` opaque donor (zero tint/detail overrides).
const DONOR_OPAQUE_PRIMARY_REL: &str = "Props/LivignoProps/ItaLivPoles/MI_ItaLivPoles.uasset";
/// Fallback official ACR 0.7 `M_Simple` opaque donor.
const DONOR_OPAQUE_FALLBACK_REL: &str =
    "Props/MonteCarloProps/MOnBolStoneWallB/MI_MonBolStoneWallB.uasset";
/// Cleanest official ACR 0.7 `M_MasterMaskedSurfaces` masked two-sided non-metallic donor
/// (`TwoSided = true`, `PackedBMetallic` OFF, zero dark tint, zero distance alpha-erosion).
const DONOR_MASKED_REL: &str = "Props/Walls/ChainlinkFenceA/MI_ChainlinkFenceANet.uasset";
/// Legacy fallback masked donor if `MI_ChainlinkFenceANet` is absent.
const DONOR_MASKED_FALLBACK_REL: &str =
    "Props/Fences/SmallFencesA/MI_SmallFencesAMetalSquaresNet.uasset";
/// Official ACR 0.7 `M_MasterDecals` decal donor.
const DONOR_DECAL_REL: &str =
    "Environments/AlsaceS4Saverne/DecalMaterialInstances/MI_SaverneMeshDecals0203Drainage1.uasset";
/// Official ACR 0.7 snow-stage opaque donor (`MI_ItaLivPoles`).
const DONOR_SNOW_REL: &str = "Props/LivignoProps/ItaLivPoles/MI_ItaLivPoles.uasset";
/// Official ACR 0.7 `M_AsphaltMaster_Adv` dynamic weather tarmac road donors.
const DONOR_ASPHALT_PRIMARY_REL: &str =
    "Environments/AlsaceS2Munster/AsphaltMaterial/MI_MunsterAsphalt1.uasset";
const DONOR_ASPHALT_FALLBACK_REL: &str =
    "Environments/MonteCarloS1Bollene/AsphaltMaterial/MI_BolleneAsphalt1.uasset";
/// Official ACR 0.7 `M_RoadSurface_Layered` dynamic gravel/dirt road donors.
const DONOR_GRAVEL_PRIMARY_REL: &str =
    "Environments/WalesS4HafrenSouth/GravelMaterial/MI_WalesS4HafrenSouthGravelRoad1.uasset";
const DONOR_GRAVEL_FALLBACK_REL: &str =
    "Environments/WalesShared/WalesServicePark/MI_WalesServiceParkGravelRoad.uasset";
/// Official ACR 0.7 `M_Water` ocean/river donor (preferred when present: SSR + animated wave normals,
/// zero `WaterZone` dependency) with `Water_FarMesh` (`Water_Material`) fallback.
const DONOR_WATER_PRIMARY_REL: &str =
    "Environments/GreeceS4Loutraki/TerrainMaterial/MI_LoutrakiOcean.uasset";
/// Official ACR 0.7 `Water_Material` procedural water donor.
const DONOR_WATER_REL: &str = "Environments/AlsaceShared/WaterMaterial/Water_FarMesh.uasset";
/// Official ACR 0.7 emissive `M_Simple` streetlamp donors.
const DONOR_EMISSIVE_PRIMARY_REL: &str =
    "Props/MonteCarloProps/MonBolStreetLampB/MI_MonBolStreetLampB.uasset";
const DONOR_EMISSIVE_FALLBACK_REL: &str =
    "Props/MonteCarloProps/MonBolStreetLampA/MI_MonBolStreetLampA.uasset";
/// Official ACR 0.7 `M_SpeedTree` (`MSM_TwoSidedFoliage`, `BLEND_Masked`) leaf donors in
/// preference order. `MI_AleppoPine07LeafMat` inherits `CameraFadeEnable = false` without
/// `InteractiveGrass`/`UseBend` shader permutations (`MI_AleppoPine12LeafMat` is excluded because
/// it compiles those WPO bend flags into its shader map). `MI_Olivetree01OliveleafMat` remains
/// as a fallback when `MI_AleppoPine07LeafMat` is absent.
const DONOR_FOLIAGE_TWO_SIDED_CANDIDATES: &[&str] = &[
    "Foliage/Trees/AleppoPine/MI_AleppoPine07LeafMat.uasset",
    "Foliage/Trees/Olivetree/MI_Olivetree01OliveleafMat.uasset",
];

fn foliage_two_sided_donor_rank(path: &Path) -> usize {
    let norm = path.to_string_lossy().replace('\\', "/");
    DONOR_FOLIAGE_TWO_SIDED_CANDIDATES
        .iter()
        .position(|rel| norm.ends_with(rel))
        .unwrap_or(DONOR_FOLIAGE_TWO_SIDED_CANDIDATES.len())
}
/// Official ACR 0.7 `M_MasterGlassSimple` (`MSM_ThinTranslucent`) glass donors.
const DONOR_GLASS_PRIMARY_REL: &str =
    "Props/MonteCarloBuildings/MonBolHotelA/MI_MonBolHotelAGlass.uasset";
const DONOR_GLASS_FALLBACK_REL: &str = "Props/AlsaceProps/LightPoleB/MI_LightPoleBGlass.uasset";
/// Official ACR 0.7 zero-VT 4-layer `M_ServiceParkTerrain` donors (primary Alsace exposes
/// patchable `Material1BlendContrast` + `Material4Size/NormalIntensity`; Wales is fallback).
const DONOR_SERVICE_PARK_TERRAIN_PRIMARY_REL: &str =
    "Environments/AlsaceShared/AlsaceServicePark/MI_AlsaceServiceParkTerrain.uasset";
const DONOR_SERVICE_PARK_TERRAIN_FALLBACK_REL: &str =
    "Environments/WalesShared/WalesServicePark/MI_WalesTerrainServicePark.uasset";
/// Official ACR 0.7 zero-VT, zero-VC per-pixel world-up snow rock donor (`EnableMat3 = true`,
/// `Mat3_AdditionalBlendFromTop = true`, `EnableTerrainMaterialBlend = false`,
/// `VertexPaintBlend_Enable = false`).
const DONOR_WORLD_UP_SNOW_ROCK_REL: &str =
    "Props/MonteCarloProps/MonSisCliffs/MI_MonSisCliffParent.uasset";
/// Official ACR 0.7 zero-VT `M_MasterMaskedSurfaces` donor for masked road overlays
/// (zero `PM_WallMetalPole`, `TwoSided = true`, `PackedBMetallic = false`).
const DONOR_MASKED_ROAD_REL: &str =
    "Props/Misc/MetalConstructionFenceA/MI_MetalConstructionFenceAOpacity.uasset";
/// Official ACR 0.7 `M_SpeedTree` silver-birch bark donor (swapped to white
/// `BirchBareSweden` bark textures for authentic papery silver-birch trunks).
const DONOR_BIRCH_BARK_REL: &str = "Foliage/Trees/Silverbirch/MI_Silverbirch03BarkMat.uasset";
impl OfficialDonorMics {
    /// Scan `work/acr/acr07-donors/acr/Content/`, `work/acr/native-material-resources/<hash>/...`,
    /// and `work/acr/native-compat/<hash>/...` dynamically for all official ACR 0.7 donor MICs.
    #[must_use]
    pub fn discover(root: &Path) -> Self {
        let mut found = Self::default();
        let acr_root = root.join("work").join("acr");
        let curated = acr_root.join("acr07-donors").join("acr").join("Content");
        if curated.is_dir() {
            found.try_fill_from_content_root(&curated);
        }
        for container in ["native-material-resources", "native-compat"] {
            let res_dir = acr_root.join(container);
            if let Ok(entries) = fs::read_dir(&res_dir) {
                let mut dirs: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect();
                dirs.sort();
                for dir in dirs {
                    let content = dir.join("legacy").join("acr").join("Content");
                    if content.is_dir() {
                        found.try_fill_from_content_root(&content);
                    }
                }
            }
        }
        found
    }

    fn try_fill_from_content_root(&mut self, content_root: &Path) {
        if self.opaque.is_none() {
            self.opaque = existing_uasset_pair(&content_root.join(DONOR_OPAQUE_PRIMARY_REL))
                .or_else(|| existing_uasset_pair(&content_root.join(DONOR_OPAQUE_FALLBACK_REL)));
        }
        if self.tinted_opaque.is_none() {
            self.tinted_opaque =
                existing_uasset_pair(&content_root.join(DONOR_OPAQUE_FALLBACK_REL));
        }
        if self.masked_two_sided.is_none() {
            self.masked_two_sided = existing_uasset_pair(&content_root.join(DONOR_MASKED_REL))
                .or_else(|| existing_uasset_pair(&content_root.join(DONOR_MASKED_FALLBACK_REL)));
        }
        if self.decal.is_none() {
            self.decal = existing_uasset_pair(&content_root.join(DONOR_DECAL_REL));
        }
        if self.snow.is_none() {
            self.snow = existing_uasset_pair(&content_root.join(DONOR_SNOW_REL));
        }
        if self.asphalt_road.is_none() {
            self.asphalt_road = existing_uasset_pair(&content_root.join(DONOR_ASPHALT_PRIMARY_REL))
                .or_else(|| existing_uasset_pair(&content_root.join(DONOR_ASPHALT_FALLBACK_REL)));
        }
        if self.gravel_road.is_none() {
            self.gravel_road = existing_uasset_pair(&content_root.join(DONOR_GRAVEL_PRIMARY_REL))
                .or_else(|| existing_uasset_pair(&content_root.join(DONOR_GRAVEL_FALLBACK_REL)));
        }
        if self.water.is_none() {
            self.water = existing_uasset_pair(&content_root.join(DONOR_WATER_PRIMARY_REL))
                .or_else(|| existing_uasset_pair(&content_root.join(DONOR_WATER_REL)));
        }
        if self.emissive.is_none() {
            self.emissive = existing_uasset_pair(&content_root.join(DONOR_EMISSIVE_PRIMARY_REL))
                .or_else(|| existing_uasset_pair(&content_root.join(DONOR_EMISSIVE_FALLBACK_REL)));
        }
        let cur_foliage_rank = self.foliage_two_sided.as_deref().map_or(
            DONOR_FOLIAGE_TWO_SIDED_CANDIDATES.len(),
            foliage_two_sided_donor_rank,
        );
        for (rank, rel) in DONOR_FOLIAGE_TWO_SIDED_CANDIDATES.iter().enumerate() {
            if rank >= cur_foliage_rank {
                break;
            }
            if let Some(hit) = existing_uasset_pair(&content_root.join(rel)) {
                self.foliage_two_sided = Some(hit);
                break;
            }
        }
        if self.glass.is_none() {
            self.glass = existing_uasset_pair(&content_root.join(DONOR_GLASS_PRIMARY_REL))
                .or_else(|| existing_uasset_pair(&content_root.join(DONOR_GLASS_FALLBACK_REL)));
        }
        if self.service_park_terrain.is_none() {
            self.service_park_terrain =
                existing_uasset_pair(&content_root.join(DONOR_SERVICE_PARK_TERRAIN_PRIMARY_REL))
                    .or_else(|| {
                        existing_uasset_pair(
                            &content_root.join(DONOR_SERVICE_PARK_TERRAIN_FALLBACK_REL),
                        )
                    });
        }
        if self.world_up_snow_rock.is_none() {
            self.world_up_snow_rock =
                existing_uasset_pair(&content_root.join(DONOR_WORLD_UP_SNOW_ROCK_REL));
        }
        if self.masked_road.is_none() {
            self.masked_road = existing_uasset_pair(&content_root.join(DONOR_MASKED_ROAD_REL));
        }
        if self.birch_bark.is_none() {
            self.birch_bark = existing_uasset_pair(&content_root.join(DONOR_BIRCH_BARK_REL));
        }
    }

    /// Resolve the best available donor `.uasset` path for `archetype`, falling back to `opaque`
    /// (and then any available official donor) if a specialized donor is absent.
    #[must_use]
    pub fn path_for(&self, archetype: DonorArchetype) -> Option<&Path> {
        let primary = match archetype {
            DonorArchetype::Opaque => self.opaque.as_deref(),
            DonorArchetype::TintedOpaque => self.tinted_opaque.as_deref(),
            DonorArchetype::MaskedTwoSided => self.masked_two_sided.as_deref(),
            DonorArchetype::Decal => self.decal.as_deref(),
            DonorArchetype::Snow => self.snow.as_deref(),
            DonorArchetype::AsphaltRoad => self.asphalt_road.as_deref(),
            DonorArchetype::GravelRoad => self.gravel_road.as_deref(),
            DonorArchetype::Water => self.water.as_deref(),
            DonorArchetype::Emissive => self.emissive.as_deref(),
            DonorArchetype::FoliageTwoSided => self
                .foliage_two_sided
                .as_deref()
                .or(self.masked_two_sided.as_deref()),
            DonorArchetype::Glass => self.glass.as_deref(),
        };
        primary
            .or(self.opaque.as_deref())
            .or(self.tinted_opaque.as_deref())
            .or(self.snow.as_deref())
            .or(self.masked_two_sided.as_deref())
            .or(self.decal.as_deref())
    }

    /// Returns true if at least one official ACR 0.7 donor MIC was discovered.
    #[must_use]
    pub fn has_any(&self) -> bool {
        self.opaque.is_some()
            || self.tinted_opaque.is_some()
            || self.masked_two_sided.is_some()
            || self.decal.is_some()
            || self.snow.is_some()
            || self.asphalt_road.is_some()
            || self.gravel_road.is_some()
            || self.water.is_some()
            || self.emissive.is_some()
            || self.foliage_two_sided.is_some()
            || self.glass.is_some()
            || self.service_park_terrain.is_some()
            || self.world_up_snow_rock.is_some()
            || self.masked_road.is_some()
    }

    /// Clone a zero-VT 4-layer `M_ServiceParkTerrain` MIC (`MI_AlsaceServiceParkTerrain` primary,
    /// `MI_WalesTerrainServicePark` fallback) and write `.uasset`/`.uexp` to `out_uasset_path`.
    pub fn clone_service_park_terrain(
        &self,
        req: &ServiceParkTerrainCloneRequest,
        out_uasset_path: &Path,
    ) -> Result<bool> {
        let Some(path) = self.service_park_terrain.as_deref() else {
            return Ok(false);
        };
        let cloner = MaterialInstanceCloner::open_donor(path)?;
        let (uasset, uexp) = cloner.clone_service_park_terrain(req)?;
        write_mic_pair(out_uasset_path, &uasset, &uexp)?;
        Ok(true)
    }
}

/// In-memory cache of opened official ACR 0.7 donor [`MaterialInstanceCloner`]s so cloning
/// hundreds of per-tile terrain, per-section `.PRM`, and per-`.PMA` prop materials reads each
/// donor `.uasset`/`.uexp` from disk only once.
pub struct DonorClonerPool {
    opaque: Option<MaterialInstanceCloner>,
    tinted_opaque: Option<MaterialInstanceCloner>,
    masked_two_sided: Option<MaterialInstanceCloner>,
    decal: Option<MaterialInstanceCloner>,
    snow: Option<MaterialInstanceCloner>,
    asphalt_road: Option<MaterialInstanceCloner>,
    gravel_road: Option<MaterialInstanceCloner>,
    water: Option<MaterialInstanceCloner>,
    emissive: Option<MaterialInstanceCloner>,
    foliage_two_sided: Option<MaterialInstanceCloner>,
    glass: Option<MaterialInstanceCloner>,
    service_park_terrain: Option<MaterialInstanceCloner>,
    world_up_snow_rock: Option<MaterialInstanceCloner>,
    masked_road: Option<MaterialInstanceCloner>,
    birch_bark: Option<MaterialInstanceCloner>,
}

/// Texture and specular overrides for [`DonorClonerPool::clone_masked_road_surface_and_write`].
pub struct MaskedRoadSurfaceWrite<'a> {
    pub package_path: &'a str,
    pub asset_name: &'a str,
    pub base_color_tex: (&'a str, &'a str),
    pub normal_tex: (&'a str, &'a str),
    pub orm_tex: (&'a str, &'a str),
    pub global_specular_intensity: Option<f32>,
}

impl DonorClonerPool {
    /// Discover and open all available official ACR 0.7 donor MICs under `root`.
    #[must_use]
    pub fn open(root: &Path) -> Self {
        let donors = OfficialDonorMics::discover(root);
        let open_opt =
            |p: Option<&Path>| p.and_then(|path| MaterialInstanceCloner::open_donor(path).ok());
        let pool = Self {
            opaque: open_opt(donors.opaque.as_deref()),
            tinted_opaque: open_opt(donors.tinted_opaque.as_deref()),
            masked_two_sided: open_opt(donors.masked_two_sided.as_deref()),
            decal: open_opt(donors.decal.as_deref()),
            snow: open_opt(donors.snow.as_deref()),
            asphalt_road: open_opt(donors.asphalt_road.as_deref()),
            gravel_road: open_opt(donors.gravel_road.as_deref()),
            water: open_opt(donors.water.as_deref()),
            emissive: open_opt(donors.emissive.as_deref()),
            foliage_two_sided: open_opt(donors.foliage_two_sided.as_deref()),
            glass: open_opt(donors.glass.as_deref()),
            service_park_terrain: open_opt(donors.service_park_terrain.as_deref()),
            world_up_snow_rock: open_opt(donors.world_up_snow_rock.as_deref()),
            masked_road: open_opt(donors.masked_road.as_deref()),
            birch_bark: open_opt(donors.birch_bark.as_deref()),
        };
        if pool.has_any() {
            if pool.foliage_two_sided.is_none() {
                eprintln!(
                    "[rust-exporter] WARNING: missing M_SpeedTree foliage donor ({}); \
                     extract via `retoc to-legacy --version UE5_6 --no-shaders --no-script-objects \
                     -f MI_AleppoPine07LeafMat <ACR>/acr/Content/Paks work/acr/acr07-donors` \
                     (falling back to M_MasterMaskedSurfaces without SSS).",
                    DONOR_FOLIAGE_TWO_SIDED_CANDIDATES[0]
                );
            }
            if pool.glass.is_none() {
                eprintln!(
                    "[rust-exporter] WARNING: missing M_MasterGlassSimple glass donor ({DONOR_GLASS_PRIMARY_REL} \
                     or {DONOR_GLASS_FALLBACK_REL}); extract via `retoc to-legacy --version UE5_6 --no-shaders \
                     --no-script-objects -f MI_MonBolHotelAGlass <ACR>/acr/Content/Paks work/acr/acr07-donors` \
                     (falling back to opaque M_Simple)."
                );
            }
        }
        pool
    }

    /// Returns true if at least one official donor cloner is loaded.
    #[must_use]
    pub fn has_any(&self) -> bool {
        self.opaque.is_some()
            || self.tinted_opaque.is_some()
            || self.masked_two_sided.is_some()
            || self.decal.is_some()
            || self.snow.is_some()
            || self.asphalt_road.is_some()
            || self.gravel_road.is_some()
            || self.water.is_some()
            || self.emissive.is_some()
            || self.foliage_two_sided.is_some()
            || self.glass.is_some()
            || self.service_park_terrain.is_some()
            || self.world_up_snow_rock.is_some()
            || self.masked_road.is_some()
    }

    /// Returns true if the zero-VT per-pixel world-up snow rock donor (`MI_MonSisCliffParent`)
    /// is loaded.
    #[must_use]
    pub fn has_world_up_snow_rock(&self) -> bool {
        self.world_up_snow_rock
            .as_ref()
            .is_some_and(MaterialInstanceCloner::is_world_up_snow_rock_donor)
    }

    /// Returns true if the zero-VT `M_MasterMaskedSurfaces` masked road donor
    /// (`MI_MetalConstructionFenceAOpacity`) is loaded.
    #[must_use]
    pub fn has_masked_road(&self) -> bool {
        self.masked_road
            .as_ref()
            .is_some_and(MaterialInstanceCloner::is_masked_road_donor)
    }

    /// Returns true if a zero-VT 4-layer `M_ServiceParkTerrain` donor is loaded.
    #[must_use]
    pub fn has_service_park_terrain(&self) -> bool {
        self.service_park_terrain.is_some()
    }

    /// Returns true if an `M_SpeedTree` two-sided foliage donor (`MI_AleppoPine12LeafMat`,
    /// `MI_AleppoPine07LeafMat`, or `MI_Olivetree01OliveleafMat`) is loaded.
    #[must_use]
    pub fn has_foliage_two_sided(&self) -> bool {
        self.foliage_two_sided.is_some()
    }

    /// Returns true if an `M_MasterGlassSimple` translucent glass donor is loaded.
    #[must_use]
    pub fn has_glass(&self) -> bool {
        self.glass.is_some()
    }

    /// Returns true if the calibrated ACR 0.7 `M_AsphaltMaster_Adv` donor (`MI_MunsterAsphalt1`)
    /// is loaded.
    #[must_use]
    pub fn has_asphalt_road(&self) -> bool {
        self.asphalt_road.is_some()
    }

    /// Returns true if the detail-normal-capable `M_Simple` donor (`MI_MonBolStoneWallB`,
    /// `Simple_Use_Detail_Normal = true`) is loaded for close-up terrain micro-detail.
    #[must_use]
    pub fn has_detail_normal_terrain(&self) -> bool {
        self.tinted_opaque.is_some()
    }

    /// Resolve the best loaded cloner for `archetype`, falling back to `opaque` or any loaded donor.
    #[must_use]
    pub fn cloner_for(&self, archetype: DonorArchetype) -> Option<&MaterialInstanceCloner> {
        let primary = match archetype {
            DonorArchetype::Opaque => self.opaque.as_ref(),
            DonorArchetype::TintedOpaque => self.tinted_opaque.as_ref(),
            DonorArchetype::MaskedTwoSided => self.masked_two_sided.as_ref(),
            DonorArchetype::Decal => self.decal.as_ref(),
            DonorArchetype::Snow => self.snow.as_ref(),
            DonorArchetype::AsphaltRoad => self.asphalt_road.as_ref(),
            DonorArchetype::GravelRoad => self.gravel_road.as_ref(),
            DonorArchetype::Water => self.water.as_ref(),
            DonorArchetype::Emissive => self.emissive.as_ref(),
            DonorArchetype::FoliageTwoSided => self
                .foliage_two_sided
                .as_ref()
                .or(self.masked_two_sided.as_ref()),
            DonorArchetype::Glass => self.glass.as_ref(),
        };
        primary
            .or(self.opaque.as_ref())
            .or(self.tinted_opaque.as_ref())
            .or(self.snow.as_ref())
            .or(self.masked_two_sided.as_ref())
            .or(self.decal.as_ref())
    }

    /// Returns true if the `M_SpeedTree` silver-birch bark donor (`MI_Silverbirch03BarkMat`)
    /// is loaded for papery white birch trunk overrides.
    #[must_use]
    pub fn has_birch_bark(&self) -> bool {
        self.birch_bark.is_some()
    }

    /// Clone `MI_Silverbirch03BarkMat` binding stock ACR white `BirchBareSweden` bark textures
    /// (`T_BirchBareSwedenBark_B` / `T_BirchBareSwedenBark_N`) and write `.uasset`/`.uexp`.
    pub fn clone_birch_white_bark_and_write(
        &self,
        target_package_path: &str,
        target_object_name: &str,
        out_uasset_path: &Path,
    ) -> Result<bool> {
        let Some(cloner) = self.birch_bark.as_ref() else {
            return Ok(false);
        };
        let req = FoliageTwoSidedCloneRequest {
            target_package_path: target_package_path.to_string(),
            target_object_name: target_object_name.to_string(),
            color_opacity: Some((
                "/Game/Foliage/Trees/BirchBareSweden/T_BirchBareSwedenBark_B".to_string(),
                "T_BirchBareSwedenBark_B".to_string(),
            )),
            normal_roughness: Some((
                "/Game/Foliage/Trees/BirchBareSweden/T_BirchBareSwedenBark_N".to_string(),
                "T_BirchBareSwedenBark_N".to_string(),
            )),
            subsurface: None,
            disable_wind: false,
            ao_min: None,
            ao_max: None,
            ao_pow_pre: None,
        };
        let (uasset, uexp) = cloner.clone_foliage_two_sided(&req)?;
        write_mic_pair(out_uasset_path, &uasset, &uexp)?;
        Ok(true)
    }

    /// Clone a stock ACR `M_SpeedTree` (`MSM_TwoSidedFoliage`) MIC and write `.uasset`/`.uexp`.
    pub fn clone_foliage_two_sided_and_write(
        &self,
        req: &FoliageTwoSidedCloneRequest,
        out_uasset_path: &Path,
    ) -> Result<bool> {
        let Some(cloner) = self.foliage_two_sided.as_ref() else {
            return Ok(false);
        };
        let (uasset, uexp) = cloner.clone_foliage_two_sided(req)?;
        write_mic_pair(out_uasset_path, &uasset, &uexp)?;
        Ok(true)
    }

    /// Clone a stock ACR `M_MasterGlassSimple` (`MSM_ThinTranslucent`) MIC and write `.uasset`/`.uexp`.
    pub fn clone_glass_and_write(
        &self,
        req: &GlassCloneRequest,
        out_uasset_path: &Path,
    ) -> Result<bool> {
        let Some(cloner) = self.glass.as_ref() else {
            return Ok(false);
        };
        let (uasset, uexp) = cloner.clone_glass(req)?;
        write_mic_pair(out_uasset_path, &uasset, &uexp)?;
        Ok(true)
    }

    /// Clone a stock ACR `M_Water` / `Water_Material` MIC with natural river tint/absorption
    /// and write `.uasset`/`.uexp`.
    pub fn clone_water_surface_and_write(
        &self,
        req: &WaterSurfaceCloneRequest,
        out_uasset_path: &Path,
    ) -> Result<bool> {
        let Some(cloner) = self.water.as_ref().filter(|c| c.is_water_master()) else {
            return Ok(false);
        };
        let (uasset, uexp) = cloner.clone_water_surface(req)?;
        write_mic_pair(out_uasset_path, &uasset, &uexp)?;
        Ok(true)
    }

    /// Clone a zero-VT 4-layer `M_ServiceParkTerrain` MIC using the cached donor cloner and
    /// write `.uasset`/`.uexp`.
    pub fn clone_service_park_terrain_and_write(
        &self,
        req: &ServiceParkTerrainCloneRequest,
        out_uasset_path: &Path,
    ) -> Result<bool> {
        let Some(cloner) = self.service_park_terrain.as_ref() else {
            return Ok(false);
        };
        let (uasset, uexp) = cloner.clone_service_park_terrain(req)?;
        write_mic_pair(out_uasset_path, &uasset, &uexp)?;
        Ok(true)
    }

    /// Clone the zero-VT per-pixel world-up snow rock donor (`MI_MonSisCliffParent`) using the
    /// cached donor cloner and write `.uasset`/`.uexp`.
    pub fn clone_world_up_snow_rock_and_write(
        &self,
        req: &WorldUpSnowRockCloneRequest,
        out_uasset_path: &Path,
    ) -> Result<bool> {
        let Some(cloner) = self
            .world_up_snow_rock
            .as_ref()
            .filter(|c| c.is_world_up_snow_rock_donor())
        else {
            return Ok(false);
        };
        let (uasset, uexp) = cloner.clone_world_up_snow_rock(req)?;
        write_mic_pair(out_uasset_path, &uasset, &uexp)?;
        Ok(true)
    }

    /// Clone the zero-VT `M_MasterMaskedSurfaces` masked road donor
    /// (`MI_MetalConstructionFenceAOpacity`) using the cached donor cloner and write
    /// `.uasset`/`.uexp`.
    pub fn clone_masked_road_surface_and_write(
        &self,
        req: &MaskedRoadSurfaceWrite<'_>,
        out_uasset_path: &Path,
    ) -> Result<bool> {
        let Some(cloner) = self
            .masked_road
            .as_ref()
            .filter(|c| c.is_masked_road_donor())
        else {
            return Ok(false);
        };
        let (uasset, uexp) = cloner.clone_masked_road_surface_with_specular(
            req.package_path,
            req.asset_name,
            req.base_color_tex,
            req.normal_tex,
            req.orm_tex,
            req.global_specular_intensity,
        )?;
        write_mic_pair(out_uasset_path, &uasset, &uexp)?;
        Ok(true)
    }

    /// Clone a new `MaterialInstanceConstant` from the matching official ACR 0.7 donor and write
    /// both `.uasset` and `.uexp` to `out_uasset_path`.
    ///
    /// Automatically neutralizes non-unit donor tints (`[1.0, 1.0, 1.0, 1.0]`) when `req.tint_rgba`
    /// is `None`, and clones `M_Water` / `Water_Material` donors with natural river parameters.
    pub fn clone_and_write(
        &self,
        archetype: DonorArchetype,
        req: &TextureCloneRequest,
        out_uasset_path: &Path,
    ) -> Result<bool> {
        self.clone_and_write_with_foliage_normal_roughness(archetype, req, None, out_uasset_path)
    }

    /// Like [`Self::clone_and_write`], binding an optional matte `PF_DXT5` linear
    /// `NormalRoughness` texture onto `M_SpeedTree` (`FoliageTwoSided`) MICs instead of
    /// inheriting glossy `T_OlivetreeOliveleaf_N` (`A = 0.262`).
    pub fn clone_and_write_with_foliage_normal_roughness(
        &self,
        archetype: DonorArchetype,
        req: &TextureCloneRequest,
        foliage_matte_normal_roughness: Option<&(String, String)>,
        out_uasset_path: &Path,
    ) -> Result<bool> {
        let Some(cloner) = self.cloner_for(archetype) else {
            return Ok(false);
        };
        let (uasset, uexp) = match archetype {
            DonorArchetype::FoliageTwoSided if cloner.is_speed_tree_foliage() => {
                let fol_req = FoliageTwoSidedCloneRequest {
                    target_package_path: req.target_package_path.clone(),
                    target_object_name: req.target_object_name.clone(),
                    color_opacity: req.diffuse.clone(),
                    // `MI_Olivetree01OliveleafMat`'s `NormalRoughness` requires `PF_DXT5` linear
                    // (NOT `PF_BC5`); bind the stage's shared matte DX5 normal when supplied so
                    // foliage does not inherit the glossy olive-leaf donor normal (`A = 0.262`).
                    normal_roughness: foliage_matte_normal_roughness.cloned(),
                    subsurface: req.emissive.clone().or_else(|| req.diffuse.clone()),
                    disable_wind: true,
                    ao_min: Some(0.05),
                    ao_max: Some(1.0),
                    ao_pow_pre: Some(2.10),
                };
                cloner.clone_foliage_two_sided(&fol_req)?
            }
            DonorArchetype::Glass if cloner.is_glass_master() => {
                let glass_req = GlassCloneRequest {
                    target_package_path: req.target_package_path.clone(),
                    target_object_name: req.target_object_name.clone(),
                    color: req.tint_rgba.filter(|t| is_non_neutral_tint(*t)),
                    ..Default::default()
                };
                cloner.clone_glass(&glass_req)?
            }
            DonorArchetype::Water if cloner.is_water_master() => {
                let water_req = WaterSurfaceCloneRequest::natural_river(
                    req.target_package_path.clone(),
                    req.target_object_name.clone(),
                );
                cloner.clone_water_surface(&water_req)?
            }
            _ => {
                let mut normalized = req.clone();
                if normalized.tint_rgba.is_none() {
                    normalized.tint_rgba = Some([1.0, 1.0, 1.0, 1.0]);
                }
                cloner.clone_for_textures(&normalized)?
            }
        };
        write_mic_pair(out_uasset_path, &uasset, &uexp)?;
        Ok(true)
    }
}

fn write_mic_pair(out_uasset_path: &Path, uasset: &[u8], uexp: &[u8]) -> Result<()> {
    if let Some(parent) = out_uasset_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_uasset_path, uasset)?;
    fs::write(out_uasset_path.with_extension("uexp"), uexp)?;
    Ok(())
}

fn existing_uasset_pair(uasset_path: &Path) -> Option<PathBuf> {
    if uasset_path.is_file() && uasset_path.with_extension("uexp").is_file() {
        Some(uasset_path.to_path_buf())
    } else {
        None
    }
}

/// Hints for selecting which official ACR 0.7 donor archetype matches a material.
#[derive(Debug, Clone, Copy, Default)]
pub struct MaterialArchetypeHints<'a> {
    pub name_hint: &'a str,
    pub material_class: Option<WrcgMaterialClass>,
    pub is_decal: bool,
    pub is_alpha_tested: bool,
    pub is_snow_stage: bool,
}

const MASKED_MATERIAL_TOKENS: &[&str] = &[
    "NET",
    "GRID",
    "GRILLE",
    "CHAINLINK",
    "FENCE",
    "WIRE",
    "MESH",
    "ALPHA",
    "MASK",
    "LEAF",
    "LEAVES",
    "BRANCH",
    "FOLIAGE",
    "TAPE",
    "RIBBON",
    "FLAG",
    "FLAGS",
    "DRAPEAU",
    "DRAPEAUX",
    "PENNANT",
    "BANNER",
    "BANNERS",
    "BUNTING",
    "LATTICE",
    "GRATE",
    "HEDGE",
];

const DECAL_MATERIAL_TOKENS: &[&str] = &[
    "DECAL",
    "SKID",
    "TYREMARK",
    "TIREMARK",
    "PUDDLE",
    "PATCH",
    "PAINTLINE",
    "MARKING",
    "DRAIN",
];

const EMISSIVE_MATERIAL_TOKENS: &[&str] = &[
    "EMISSIVE",
    "STREETLAMP",
    "FLOODLIGHT",
    "LIGHTPOST",
    "LAMP",
    "NEON",
    "BEACON",
    "HEADLIGHT",
];

/// Route a WRCG material to the right official ACR 0.7 donor MIC archetype using semantic
/// `WrcgMaterialClass` + token-safe checks.
///
/// Water is classified strictly from `WrcgMaterialClass::Water` (shader effect), never from
/// asset/material filename substrings (prevents riverbed boulders, `WATER_TOWER`, and
/// `WATER_TROUGH` from turning into animated ocean water).
#[must_use]
pub fn classify_donor_archetype(hints: MaterialArchetypeHints<'_>) -> DonorArchetype {
    if hints.is_decal
        || matches!(hints.material_class, Some(WrcgMaterialClass::Decal))
        || has_any_token(hints.name_hint, DECAL_MATERIAL_TOKENS)
    {
        return DonorArchetype::Decal;
    }
    if matches!(hints.material_class, Some(WrcgMaterialClass::Water)) {
        return DonorArchetype::Water;
    }
    if matches!(hints.material_class, Some(WrcgMaterialClass::Glass)) {
        return DonorArchetype::Glass;
    }
    if matches!(hints.material_class, Some(WrcgMaterialClass::Foliage)) {
        return DonorArchetype::FoliageTwoSided;
    }
    if hints.is_alpha_tested
        || matches!(
            hints.material_class,
            Some(WrcgMaterialClass::PropMaskedTwoSided)
        )
    {
        return DonorArchetype::MaskedTwoSided;
    }
    // `DRAPEAU_03`/`DRAPEAU_04` feather flags use two coplanar single-sided shells with opaque
    // DXT1 art (`GENERIC.PFX`, zero alpha test / alpha map / two-sided). Routing them through
    // `MI_ChainlinkFenceANet` causes `TwoSided` Z-fighting (`MSC˙COW`) and diamond-mesh normal
    // grunge even though their path lives under `FLAGS/`.
    if has_any_token(hints.name_hint, &["DRAPEAU", "DRAPEAUX"]) {
        return DonorArchetype::Opaque;
    }
    if has_any_token(hints.name_hint, MASKED_MATERIAL_TOKENS) {
        return DonorArchetype::MaskedTwoSided;
    }
    if matches!(hints.material_class, Some(WrcgMaterialClass::Emissive))
        || has_any_token(hints.name_hint, EMISSIVE_MATERIAL_TOKENS)
    {
        return DonorArchetype::Emissive;
    }
    match hints.material_class {
        Some(WrcgMaterialClass::RoadAsphalt) => return DonorArchetype::AsphaltRoad,
        Some(WrcgMaterialClass::RoadGravel) => return DonorArchetype::GravelRoad,
        Some(WrcgMaterialClass::RoadSnow) => return DonorArchetype::Snow,
        _ => {}
    }
    if hints.is_snow_stage {
        return DonorArchetype::Snow;
    }
    DonorArchetype::Opaque
}

/// Decomposed UE5 Left-Handed Z-up transform (cm location, `FRotator [Pitch, Yaw, Roll]` deg, scale).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UeTransformTrs {
    /// World location in UE5 cm `[x, y, z]`.
    pub location_cm: [f64; 3],
    /// UE5 `FRotator` in degrees `[pitch, yaw, roll]`.
    pub rotation_deg: [f64; 3],
    /// Non-uniform (and possibly mirrored) scale `[sx, sy, sz]`.
    pub scale: [f64; 3],
}

/// Convert a WRCG Right-Handed Z-up meter `Mat4` (column-major) into an exact UE5 Left-Handed
/// Z-up cm `location` / `FRotator [Pitch, Yaw, Roll]` / `scale` triple.
///
/// Exactness guarantee: for any local WRCG meter point `p`, let `p_ue_local = [p.x, -p.y, p.z] * 100`.
/// Applying UE5's `FTransform(rotation_deg, location_cm, scale)` to `p_ue_local` produces the
/// exact same UE5 world point as `wrcg_to_ue(xf.transform_point3(p) - shift_m)`, including
/// arbitrary 3D rotations, non-uniform scale, negative/mirrored scale, and pitch gimbal lock.
#[must_use]
pub fn wrcg_transform_to_ue_trs(xf: Mat4, shift_m: [f32; 3]) -> UeTransformTrs {
    let cols = xf.to_cols_array_2d();
    let tx = f64::from(cols[3][0]);
    let ty = f64::from(cols[3][1]);
    let tz = f64::from(cols[3][2]);
    let location_cm = [
        (tx - f64::from(shift_m[0])) * 100.0,
        -(ty - f64::from(shift_m[1])) * 100.0,
        (tz - f64::from(shift_m[2])) * 100.0,
    ];

    // Conjugate the upper-left 3x3 by S = diag(1, -1, 1): A_ue = S * A_wrcg * S.
    // Negating row 1 and column 1 leaves (1, 1) unchanged and preserves det(A_ue) = det(A_wrcg).
    let a0 = DVec3::new(
        f64::from(cols[0][0]),
        -f64::from(cols[0][1]),
        f64::from(cols[0][2]),
    );
    let a1 = DVec3::new(
        -f64::from(cols[1][0]),
        f64::from(cols[1][1]),
        -f64::from(cols[1][2]),
    );
    let a2 = DVec3::new(
        f64::from(cols[2][0]),
        -f64::from(cols[2][1]),
        f64::from(cols[2][2]),
    );

    let mut sx = a0.length();
    let sy = a1.length();
    let sz = a2.length();

    let c0 = if sx > 1e-6 { a0 / sx } else { DVec3::X };
    let mut c1 = if sy > 1e-6 { a1 / sy } else { DVec3::Y };
    // Gram-Schmidt orthonormalization against minor floating-point shear.
    c1 = (c1 - c0 * c0.dot(c1)).normalize_or(DVec3::Y);
    let mut c2 = if sz > 1e-6 {
        let raw = a2 / sz;
        (raw - c0 * c0.dot(raw) - c1 * c1.dot(raw)).normalize_or(c0.cross(c1))
    } else {
        c0.cross(c1).normalize_or(DVec3::Z)
    };

    // Ensure proper rotation matrix det(R) = +1; absorb reflection into negative X scale.
    let mut r0 = c0;
    if r0.cross(c1).dot(c2) < 0.0 {
        sx = -sx;
        r0 = -r0;
        // Recompute c2 strictly orthogonal in case of noisy shear.
        c2 = r0.cross(c1).normalize_or(c2);
    }

    let rotation_deg = extract_ue_rotator_deg(r0, c1, c2);
    let safe_sx = if sx.abs() < 1e-4 { 1.0 } else { sx };
    let safe_sy = if sy.abs() < 1e-4 { 1.0 } else { sy };
    let safe_sz = if sz.abs() < 1e-4 { 1.0 } else { sz };

    UeTransformTrs {
        location_cm,
        rotation_deg,
        scale: [safe_sx, safe_sy, safe_sz],
    }
}

/// Extract UE5 `FRotator [Pitch, Yaw, Roll]` (in degrees) from a proper orthonormal basis
/// `(r0, r1, r2)` where `r_k` are the columns of `M_col = M_row^T` (`FRotationMatrix`).
fn extract_ue_rotator_deg(r0: DVec3, r1: DVec3, r2: DVec3) -> [f64; 3] {
    // From UE5 FRotationTranslationMatrix (transposed to column vectors):
    //   r0 = (CP*CY, CP*SY, SP)
    //   r1 = (SR*SP*CY - CR*SY, SR*SP*SY + CR*CY, -SR*CP)
    //   r2 = (-(CR*SP*CY + SR*SY), CY*SR - CR*SP*SY, CR*CP)
    let pitch_rad = r0.z.clamp(-1.0, 1.0).asin();
    let (yaw_rad, roll_rad) = if r0.z.abs() < 0.999_99 {
        let yaw = r0.y.atan2(r0.x);
        let roll = (-r1.z).atan2(r2.z);
        (yaw, roll)
    } else {
        // Gimbal lock (CP ~ 0): fold rotation cleanly into Yaw with Roll = 0.
        let yaw = (-r1.x).atan2(r1.y);
        (yaw, 0.0)
    };
    [
        pitch_rad.to_degrees(),
        yaw_rad.to_degrees(),
        roll_rad.to_degrees(),
    ]
}

/// Build the exact UE5 column-vector rotation matrix `M_col = FRotationMatrix(pitch, yaw, roll)^T`
/// for verifying TRS round-trips and transforming bounding boxes.
#[must_use]
pub fn ue_rotator_deg_to_mat3(rot_deg: [f64; 3]) -> DMat3 {
    let (sp, cp) = rot_deg[0].to_radians().sin_cos();
    let (sy, cy) = rot_deg[1].to_radians().sin_cos();
    let (sr, cr) = rot_deg[2].to_radians().sin_cos();

    let c0 = DVec3::new(cp * cy, cp * sy, sp);
    let c1 = DVec3::new(sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp);
    let c2 = DVec3::new(-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp);
    DMat3::from_cols(c0, c1, c2)
}

const CONIFER_TOKENS: &[&str] = &[
    "PINE", "SPRUCE", "FIR", "CONIFER", "CYPRESS", "CEDAR", "LARCH", "HEMLOCK",
];
const BROADLEAF_TOKENS: &[&str] = &[
    "OAK",
    "BIRCH",
    "TREE",
    "TREES",
    "POPLAR",
    "ASH",
    "BEECH",
    "MAPLE",
    "WILLOW",
    "ALDER",
    "EUCALYPTUS",
    "OLIVE",
    "OLIVETREE",
    "PALM",
    "CHESTNUT",
    "WALNUT",
    "SYCAMORE",
];
const SHRUB_TOKENS: &[&str] = &[
    "BUSH",
    "BUSHES",
    "SHRUB",
    "SHRUBS",
    "FERN",
    "FERNS",
    "BOXTHORN",
    "HEATHER",
    "BRAMBLE",
    "GORSE",
    "AZALEA",
    "BROOM",
    "THICKET",
    "UNDERGROWTH",
];
const NON_FOLIAGE_OVERRIDE_TOKENS: &[&str] = &[
    "SIGN",
    "POST",
    "POLE",
    "HOUSE",
    "BARN",
    "CHALET",
    "ROOF",
    "WALL",
    "FENCE",
    "BRIDGE",
    "GATE",
    "ARCH",
    "BANNER",
    "CAR",
    "TRUCK",
    "VAN",
    "TENT",
    "BARRIER",
    "GUARDRAIL",
    "TOWER",
    "PYLON",
    "LAMP",
    "LIGHT",
    "BENCH",
    "TABLE",
    "CRATE",
    "BARREL",
    "BUILDING",
    "SHED",
    "CABIN",
    "LOG",
    "LOGS",
    "TREELOG",
    "STUMP",
    "DEADWOOD",
    "LOGHEAP",
    "HEAP",
];

/// Token-safe foliage species classifier for WRCG prop nodes / `.PSI` paths.
///
/// Splits identifiers on non-alphanumeric boundaries (and camelCase/digit boundaries) so `"ALPINE"`
/// never falsely matches `"PINE"`, and explicitly rejects man-made structures (signs, houses, fences).
/// Returns `Some("pine" | "oak" | "shrub")` when the prop is a vegetation tree/bush owned by the
/// stock ACR 0.7 HISM foliage pipeline, or `None` when it is a regular visual prop to cook as a `.P3D`.
fn is_excluded_backdrop_or_hedge_flora(combined: &str) -> bool {
    let up = combined.to_ascii_uppercase();
    up.contains("BUSH_VEGETABLE")
        || up.contains("PINE_BILLBOARD")
        || up.contains("TREE_BILLBOARD")
        || up.contains("FOREST_BILLBOARD")
}

#[must_use]
pub fn classify_foliage_hism_species(node_name: &str, psi_path: &str) -> Option<&'static str> {
    let combined = format!("{node_name} {psi_path}");
    if is_excluded_backdrop_or_hedge_flora(&combined)
        || has_any_token(&combined, NON_FOLIAGE_OVERRIDE_TOKENS)
    {
        return None;
    }
    if has_any_token(&combined, CONIFER_TOKENS) {
        return Some("pine");
    }
    if has_any_token(&combined, BROADLEAF_TOKENS) {
        return Some("oak");
    }
    if has_any_token(&combined, SHRUB_TOKENS) {
        return Some("shrub");
    }
    None
}

const EXCLUDED_STATIC_PROP_TOKENS: &[&str] = &[
    "PUBLIC",
    "MARSHAL",
    "SPECTATOR",
    "CROWD",
    "CUTGRASS",
    "GRASSPACK",
    "MEADOWGRASS",
    "WILDGRASS",
    "GRASSFLUFFY",
    "FLOWER",
    "DANDELION",
];

/// Anchor a wide roadside billboard/sign (`width > 1.5 m`, ground-resting `local_min_z <= 0.35 m`)
/// onto a sloped post-conformed terrain surface by sampling both left & right horizontal endpoints
/// and lowering the origin to `min(z_left, z_right) - 0.04 m` whenever either end would hover.
#[must_use]
pub fn snap_wide_roadside_prop_z_cm(
    sampler: &TerrainSurfaceSampler,
    world_transform: Mat4,
    local_min_m: [f32; 3],
    local_max_m: [f32; 3],
    shift_z_m: f32,
    current_z_cm: f64,
) -> f64 {
    if local_min_m[2] > 0.35 {
        return current_z_cm;
    }
    let width_x = (local_max_m[0] - local_min_m[0]).abs();
    let width_y = (local_max_m[1] - local_min_m[1]).abs();
    if width_x.max(width_y) <= 1.5 {
        return current_z_cm;
    }
    let (p_left, p_right) = if width_x >= width_y {
        (
            world_transform.transform_point3(Vec3::new(local_min_m[0], 0.0, 0.0)),
            world_transform.transform_point3(Vec3::new(local_max_m[0], 0.0, 0.0)),
        )
    } else {
        (
            world_transform.transform_point3(Vec3::new(0.0, local_min_m[1], 0.0)),
            world_transform.transform_point3(Vec3::new(0.0, local_max_m[1], 0.0)),
        )
    };
    let (Some(zl), Some(zr)) = (
        sampler.sample_z(p_left.x, p_left.y),
        sampler.sample_z(p_right.x, p_right.y),
    ) else {
        return current_z_cm;
    };
    let min_surface_z_m = zl.min(zr) - 0.04;
    let target_z_cm = f64::from(min_surface_z_m - shift_z_m) * 100.0;
    // Only pull down gently when hovering (`<= 0.60 m` above terrain); never snap overhead arches.
    if current_z_cm > target_z_cm && (current_z_cm - target_z_cm) <= 60.0 {
        target_z_cm
    } else {
        current_z_cm
    }
}

/// Token-safe foliage species key classifier for WRCG prop nodes / `.PSI` paths.
///
/// Checks `NON_FOLIAGE_OVERRIDE_TOKENS` first (so `WALL_BAMBOO_01_MIDDLE01`, signs, and fences
/// remain solid static props). Routes exotic species absent from stock ACR 0.7 (cacti, mesquite,
/// acacia, baobab, euphorbe, tipuana, palms, etc.) to `"native_flora:<UPPER_STEM>"` while leaving
/// European/Med/Nordic/Welsh species on `"pine" | "oak" | "shrub"`.
#[must_use]
pub fn classify_foliage_hism_species_key(node_name: &str, psi_path: &str) -> Option<String> {
    let combined = format!("{node_name} {psi_path}");
    if is_excluded_backdrop_or_hedge_flora(&combined)
        || has_any_token(&combined, NON_FOLIAGE_OVERRIDE_TOKENS)
    {
        return None;
    }
    if is_exotic_native_flora_token(node_name) || is_exotic_native_flora_token(psi_path) {
        let src = if is_exotic_native_flora_token(psi_path) {
            psi_path
        } else {
            node_name
        };
        return Some(native_flora_species_key(src));
    }
    classify_foliage_hism_species(node_name, psi_path).map(str::to_string)
}

/// True if this WRCG prop is a foliage tree/bush, static 2D WRCG grass/flower card (which carries
/// incompatible `_BBNRM` billboard sphere-normals), or frozen WRCG human statue (`PUBLIC`/
/// `MARSHAL_WOMAN`/`SPECTATOR`) and should therefore NOT be cooked as a static `.P3D` prop actor.
#[must_use]
pub fn is_foliage_hism_prop(node_name: &str, psi_path: &str) -> bool {
    if classify_foliage_hism_species_key(node_name, psi_path).is_some() {
        return true;
    }
    let combined = format!("{node_name} {psi_path}");
    !has_any_token(&combined, NON_FOLIAGE_OVERRIDE_TOKENS)
        && has_any_token(&combined, EXCLUDED_STATIC_PROP_TOKENS)
}

/// Split `text` into uppercase alphanumeric word tokens (splitting on punctuation, slashes,
/// underscores, digits, and camelCase transitions) and test membership against `targets`.
#[must_use]
pub fn has_any_token(text: &str, targets: &[&str]) -> bool {
    let mut token = String::new();
    let mut prev_lower = false;
    for ch in text.chars() {
        if ch.is_ascii_alphabetic() {
            if prev_lower && ch.is_ascii_uppercase() && !token.is_empty() {
                if targets.contains(&token.as_str()) {
                    return true;
                }
                token.clear();
            }
            prev_lower = ch.is_ascii_lowercase();
            token.push(ch.to_ascii_uppercase());
        } else {
            if !token.is_empty() {
                if targets.contains(&token.as_str()) {
                    return true;
                }
                token.clear();
            }
            prev_lower = false;
        }
    }
    !token.is_empty() && targets.contains(&token.as_str())
}

/// Returns `true` for frozen animated airborne/wildlife props (`CMN_HELICOPTER*`, `DRONE`,
/// `OBJ_BIRD*`, `ELEPHANT`, `GIRAFFE`, `HORSE`) and pole-less bone-animated flags (`FLAG_*` /
/// `DRAPEAU_*` whose model-space `lod0_min_z_m > 2.0 m`).
///
/// Shared by static prop cooking, breakable prop promotion, and collision emission (callable
/// from `pipeline.rs` in Wave 2).
#[must_use]
pub fn is_excluded_unanimated_or_floating_prop(
    node_name: &str,
    psi_path: &str,
    lod0_min_z_m: Option<f32>,
) -> bool {
    const WILDLIFE_NON_EXCLUDE_TOKENS: &[&str] = &[
        "SIGN",
        "POSTER",
        "BILLBOARD",
        "BANNER",
        "SAWHORSE",
        "STATUE",
        "DECALS",
        "DECAL",
    ];
    let combined = format!("{node_name} {psi_path}");
    let upper = combined.to_ascii_uppercase();
    if upper.contains("CMN_HELICOPTER")
        || upper.contains("OBJ_BIRD")
        || upper.contains("CASQUE_ANTIBRUIT")
    {
        return true;
    }
    if !has_any_token(&combined, WILDLIFE_NON_EXCLUDE_TOKENS)
        && has_any_token(&combined, &["DRONE", "ELEPHANT", "GIRAFFE", "HORSE"])
    {
        return true;
    }
    has_any_token(&combined, &["FLAG", "DRAPEAU"]) && lod0_min_z_m.is_some_and(|z| z > 2.0)
}

/// Measured alpha coverage fractions (`0.0..=1.0`) for a decoded `.PTX` diffuse texture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AlphaCoverageStats {
    /// Fraction of pixels with alpha `< 85`.
    pub transparent: f32,
    /// Fraction of pixels with alpha `> 85`.
    pub opaque: f32,
    /// Fraction of pixels with alpha `>= 200`.
    pub solid: f32,
}

impl AlphaCoverageStats {
    #[must_use]
    pub(crate) fn from_rgba(rgba: &[u8]) -> Self {
        let total = rgba.len() / 4;
        if total == 0 {
            return Self {
                transparent: 0.0,
                opaque: 1.0,
                solid: 1.0,
            };
        }
        let mut transparent = 0usize;
        let mut opaque = 0usize;
        let mut solid = 0usize;
        for px in rgba.as_chunks::<4>().0 {
            let a = px[3];
            if a < 85 {
                transparent += 1;
            } else if a > 85 {
                opaque += 1;
                if a >= 200 {
                    solid += 1;
                }
            }
        }
        let inv = 1.0 / (total as f32);
        Self {
            transparent: (transparent as f32) * inv,
            opaque: (opaque as f32) * inv,
            solid: (solid as f32) * inv,
        }
    }

    /// True when the texture carries a crisp binary alpha cutout (e.g. `BANANAPLANT` leaves).
    #[must_use]
    pub(crate) fn has_meaningful_cutout(self) -> bool {
        self.transparent >= 0.05 && self.opaque >= 0.05 && self.solid >= 0.05
    }

    /// True when virtually zero pixels pass an opaque threshold (e.g. `PAL_ROTATION_DIFF`).
    #[must_use]
    pub(crate) fn is_zero_opaque_blur(self) -> bool {
        self.opaque < 0.01
    }
}

fn is_rotor_blur_material_name(source_path: &str, diffuse_map: Option<&str>) -> bool {
    let hay = format!("{source_path} {}", diffuse_map.unwrap_or("")).to_ascii_uppercase();
    [
        "PALE_ROTATE",
        "PAL_ROTATION",
        "ROTOR_BLUR",
        "ROTORBLUR",
        "HELICES",
    ]
    .iter()
    .any(|tok| hay.contains(tok))
}

fn should_skip_translucent_blur_section(
    mat: &ExtractedPbrMaterial,
    alpha_stats: Option<AlphaCoverageStats>,
) -> bool {
    if !mat.has_blend || mat.alpha_tested {
        return false;
    }
    let Some(stats) = alpha_stats else {
        return false;
    };
    stats.is_zero_opaque_blur()
        || (is_rotor_blur_material_name(&mat.source_path, mat.diffuse_map.as_deref())
            && stats.solid < 0.15)
}

pub(crate) fn is_foliage_or_plant_material_hint(mat: &ExtractedPbrMaterial) -> bool {
    const PLANT_TOKENS: &[&str] = &[
        "LEAF", "LEAVES", "FROND", "PLANT", "BANANA", "FLOWER", "FOLIAGE", "BRANCH", "FERN",
        "VINE", "IVY", "PALM", "GRASS", "BUSH", "SHRUB", "CACTUS", "TREE", "HEDGE",
    ];
    let hay = format!(
        "{} {} {}",
        mat.shader,
        mat.source_path,
        mat.diffuse_map.as_deref().unwrap_or("")
    );
    has_any_token(&hay, PLANT_TOKENS)
}

pub(crate) fn probe_ptx_alpha_coverage(
    wrcg_fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    vpath: &str,
    cache: &mut HashMap<String, Option<AlphaCoverageStats>>,
) -> Option<AlphaCoverageStats> {
    let key = normalize_vpath_key(vpath);
    if let Some(&cached) = cache.get(&key) {
        return cached;
    }
    let result = (|| {
        let raw = wrcg_fs.read_bytes_with_pkg(vpath, pkgs).ok()?;
        let ptx = read_ptx(&raw).ok()?;
        if !matches!(
            ptx.format,
            PtxFormat::Bc2
                | PtxFormat::Bc3
                | PtxFormat::Bc7
                | PtxFormat::Rgba8
                | PtxFormat::Bgra8
                | PtxFormat::Rgba16f
        ) {
            return None;
        }
        // Choose the smallest mip >= 32 px for fast deterministic coverage measurement.
        let mip = ptx
            .mips
            .iter()
            .rev()
            .find(|m| m.width.min(m.height) >= 32)
            .or_else(|| ptx.mips.first())?;
        let rgba = decode_surface_rgba8(ptx.format, mip.width, mip.height, &mip.data).ok()?;
        Some(AlphaCoverageStats::from_rgba(&rgba))
    })();
    cache.insert(key, result);
    result
}

/// Suffix tagging an optional warmed foliage `Subsurface` texture inside [`CookedTextureLookup`].
pub(crate) const SUBSURFACE_KEY_SUFFIX: &str = "::SUBSURFACE";

/// Canonical [`CookedTextureLookup`] key for an optional warmed foliage `Subsurface` texture.
#[must_use]
pub(crate) fn subsurface_texture_key(diff_uri: &str) -> String {
    format!("{diff_uri}{SUBSURFACE_KEY_SUFFIX}")
}

/// Separator joining a diffuse `.PTX` URI and its paired Houdini `AlphaMap` `.PTX` URI inside
/// [`CookedTextureLookup`] so masked leaf cutouts never overwrite non-alpha diffuse consumers.
pub(crate) const MERGED_ALPHA_KEY_SEP: &str = "::ALPHA::";

/// Build the canonical [`CookedTextureLookup`] key for a `DiffuseMap` + `AlphaMap` BC3 texture.
#[must_use]
pub(crate) fn merged_alpha_diffuse_key(diff_uri: &str, alpha_uri: &str) -> String {
    format!("{diff_uri}{MERGED_ALPHA_KEY_SEP}{alpha_uri}")
}

/// Fast lookup index from WRCG virtual `.PTX` path (or sanitized stem) to its cooked UE5
/// `(package_path, object_name)` pair.
#[derive(Debug, Default)]
pub struct CookedTextureLookup {
    by_vpath: HashMap<String, (String, String)>,
    by_stem: HashMap<String, (String, String)>,
    ambiguous_stems: HashSet<String>,
}

impl CookedTextureLookup {
    fn insert_stem(&mut self, stem: String, pair: (String, String)) {
        if self.ambiguous_stems.contains(&stem) {
            return;
        }
        match self.by_stem.get(&stem) {
            None => {
                self.by_stem.insert(stem, pair);
            }
            Some(existing) if existing == &pair => {}
            Some(_) => {
                self.by_stem.remove(&stem);
                self.ambiguous_stems.insert(stem);
            }
        }
    }

    /// Register one cooked texture into the lookup index.
    pub fn insert(&mut self, source_vpath: Option<&str>, package_path: &str, object_name: &str) {
        let pair = (package_path.to_string(), object_name.to_string());
        if let Some(vp) = source_vpath {
            self.by_vpath.insert(normalize_vpath_key(vp), pair.clone());
            // Never derive a `by_stem` entry from composite keys (`diff::ALPHA::alpha` or
            // `diff::SUBSURFACE`), or they would collide with raw diffuse/alpha stems.
            if !vp.contains(MERGED_ALPHA_KEY_SEP)
                && !vp.contains(SUBSURFACE_KEY_SUFFIX)
                && let Some(stem) = Path::new(vp).file_stem().and_then(|s| s.to_str())
            {
                self.insert_stem(
                    sanitize_ue_asset_token(stem).to_ascii_uppercase(),
                    pair.clone(),
                );
            }
        }
        if source_vpath.is_some_and(|vp| vp.contains(SUBSURFACE_KEY_SUFFIX)) {
            return;
        }
        let obj_up = object_name.to_ascii_uppercase();
        let stripped = obj_up
            .strip_prefix("T_")
            .unwrap_or(&obj_up)
            .strip_suffix("_L")
            .unwrap_or_else(|| obj_up.strip_prefix("T_").unwrap_or(&obj_up));
        self.insert_stem(stripped.to_string(), pair);
    }

    /// Resolve a WRCG virtual `.PTX` path (exact path first, falling back to normalized stem)
    /// into its cooked UE5 `(package_path, object_name)` reference.
    #[must_use]
    pub fn resolve(&self, vpath: &str) -> Option<(&str, &str)> {
        let key = normalize_vpath_key(vpath);
        if let Some((pkg, obj)) = self.by_vpath.get(&key) {
            return Some((pkg.as_str(), obj.as_str()));
        }
        if key.contains(MERGED_ALPHA_KEY_SEP) || key.contains(SUBSURFACE_KEY_SUFFIX) {
            return None;
        }
        let stem = Path::new(&key).file_stem().and_then(|s| s.to_str())?;
        let clean_stem = sanitize_ue_asset_token(stem).to_ascii_uppercase();
        self.by_stem
            .get(&clean_stem)
            .map(|(pkg, obj)| (pkg.as_str(), obj.as_str()))
    }
}

/// Normalize a WRCG virtual path (`DATA:/...`, `WIN32/...`, backslashes) into a canonical
/// uppercase slash-separated lookup key.
#[must_use]
pub fn normalize_vpath_key(vpath: &str) -> String {
    let slash = vpath.trim().replace('\\', "/").to_ascii_uppercase();
    let stripped = slash
        .strip_prefix("DATA:/")
        .or_else(|| slash.strip_prefix("WIN32/"))
        .unwrap_or(&slash);
    stripped.trim_start_matches('/').to_string()
}

/// Sanitize an arbitrary WRCG asset stem into a valid UE5 object/package name token.
#[must_use]
pub fn sanitize_ue_asset_token(raw: &str) -> String {
    let mut out: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        out.push_str("Asset");
    }
    out
}

/// Mid-distance proximity threshold (m) for `512x512` non-road terrain tiles.
pub const MID_TERRAIN_TILE_DIST_M: f32 = 450.0;
/// Baked terrain tile albedo resolution for mid-distance non-road tiles (`<= 450 m`).
pub const MID_TERRAIN_ALBEDO_RES: u32 = 512;
/// Baked terrain tile albedo resolution for distant non-road tiles (`> 450 m`).
pub const FAR_TERRAIN_ALBEDO_RES: u32 = 256;

/// Compute the minimum 2D horizontal distance (in WRCG meters) from a `128 m x 128 m` terrain tile
/// `[tile_x * 128, (tile_x + 1) * 128] x [tile_y * 128, (tile_y + 1) * 128]` to the stage route.
#[must_use]
pub fn terrain_tile_distance_to_route_m(tile_x: i32, tile_y: i32, route: &[RoutePoint]) -> f32 {
    if route.is_empty() {
        return 0.0;
    }
    let min_x = f64::from(tile_x) * f64::from(TILE_SIZE_M);
    let max_x = min_x + f64::from(TILE_SIZE_M);
    let min_y = f64::from(tile_y) * f64::from(TILE_SIZE_M);
    let max_y = min_y + f64::from(TILE_SIZE_M);

    let mut min_d2 = f64::INFINITY;
    // Sample every 4th 1 m route point (4 m step) — max error vs exact 1 m point is < 2 m.
    for rp in route.iter().step_by(4) {
        let cx = rp.pos.x.clamp(min_x, max_x);
        let cy = rp.pos.y.clamp(min_y, max_y);
        let dx = rp.pos.x - cx;
        let dy = rp.pos.y - cy;
        let d2 = dx * dx + dy * dy;
        if d2 < min_d2 {
            min_d2 = d2;
            if d2 == 0.0 {
                return 0.0;
            }
        }
    }
    min_d2.sqrt() as f32
}

/// Plan baked inline BC1 terrain tile albedo resolutions under the Hybrid Road-Tile Architecture:
/// - Every tile overlapping ground-level `.PRM` road geometry (`touches_road == true`, including
///   secondary aprons/junctions) gets `road_tile_resolution` (default `4096`, normalized to a
///   `512..=4096` power of two) so road + `0.8 m` feathered fringe stay razor sharp.
/// - Non-road tiles stay compact: `512` BC1 within `450 m` of the route, `256` BC1 farther out.
#[must_use]
pub fn plan_terrain_tile_albedo_resolutions(
    tiles: &[(i32, i32)],
    route: &[RoutePoint],
    road_tris: &[WorldTri],
    road_tile_resolution: u32,
) -> HashMap<(i32, i32), u32> {
    let road_res = stage_core::config::normalize_road_tile_resolution(road_tile_resolution);
    let mut out = HashMap::with_capacity(tiles.len());
    for &(tx, ty) in tiles {
        let bounds = [
            tx as f32 * TILE_SIZE_M,
            ty as f32 * TILE_SIZE_M,
            TILE_SIZE_M,
        ];
        let touches_road = !road_tris.is_empty()
            && tile_touches_road_geometry(
                bounds,
                road_tris,
                crate::road_bake::ROAD_MAX_OVERLAY_FRINGE_M,
            );
        let res = if touches_road {
            road_res
        } else {
            let dist_m = terrain_tile_distance_to_route_m(tx, ty, route);
            if dist_m <= MID_TERRAIN_TILE_DIST_M {
                MID_TERRAIN_ALBEDO_RES
            } else {
                FAR_TERRAIN_ALBEDO_RES
            }
        };
        out.insert((tx, ty), res);
    }
    out
}

/// Input entry for filtering placed props through [`evaluate_route_clearance`].
#[derive(Debug, Clone)]
pub struct PropClearanceEntry {
    pub instance_key: String,
    pub psi_path: String,
    /// Local mesh AABB min in WRCG meters.
    pub local_min_m: [f32; 3],
    /// Local mesh AABB max in WRCG meters.
    pub local_max_m: [f32; 3],
    /// Prop instance world transform in WRCG meters.
    pub world_transform: Mat4,
}

/// Transform a local AABB `[min, max]` by `world_transform` into a world-space WRCG AABB.
#[must_use]
pub fn transform_local_aabb_wrcg(
    local_min_m: [f32; 3],
    local_max_m: [f32; 3],
    world_transform: Mat4,
) -> (DVec3, DVec3) {
    let mut wmin = DVec3::splat(f64::INFINITY);
    let mut wmax = DVec3::splat(f64::NEG_INFINITY);
    for ix in 0..2 {
        let x = if ix == 0 {
            local_min_m[0]
        } else {
            local_max_m[0]
        };
        for iy in 0..2 {
            let y = if iy == 0 {
                local_min_m[1]
            } else {
                local_max_m[1]
            };
            for iz in 0..2 {
                let z = if iz == 0 {
                    local_min_m[2]
                } else {
                    local_max_m[2]
                };
                let wp = world_transform.transform_point3(Vec3::new(x, y, z));
                let wd = DVec3::new(f64::from(wp.x), f64::from(wp.y), f64::from(wp.z));
                wmin = wmin.min(wd);
                wmax = wmax.max(wd);
            }
        }
    }
    (wmin, wmax)
}

/// Evaluate route clearance for placed prop instances and return the set of `instance_key`s
/// excluded for protruding into the 2.1 m road corridor at car-body height (`0.25 m .. 1.85 m`),
/// while preserving overhead arches/bridges/banners above `1.85 m`.
#[must_use]
pub fn excluded_prop_keys_by_clearance(
    enabled: bool,
    route: &[RoutePoint],
    entries: &[PropClearanceEntry],
    keep_paths: &[String],
) -> HashSet<String> {
    if !enabled || route.is_empty() || entries.is_empty() {
        return HashSet::new();
    }
    let candidates: Vec<ClearanceCandidate> = entries
        .iter()
        .map(|entry| {
            let (bbox_min, bbox_max) = transform_local_aabb_wrcg(
                entry.local_min_m,
                entry.local_max_m,
                entry.world_transform,
            );
            ClearanceCandidate {
                source_path: entry.instance_key.clone(),
                psi: entry.psi_path.replace('\\', "/"),
                bbox_min,
                bbox_max,
            }
        })
        .collect();
    let report = evaluate_route_clearance(enabled, route, &candidates, keep_paths);
    report.excluded_paths.into_iter().collect()
}

/// Request parameters for cooking (or reusing) a deduplicated official ACR 0.7 MIC.
pub(crate) struct CachedMaterialSpec<'a> {
    pub archetype: DonorArchetype,
    pub name_hint: &'a str,
    pub prefix: &'a str,
    pub diffuse: Option<(&'a str, &'a str)>,
    pub normal: Option<(&'a str, &'a str)>,
    pub orm: Option<(&'a str, &'a str)>,
    pub emissive: Option<(&'a str, &'a str)>,
    pub emissive_color: Option<[f32; 4]>,
    pub tint_rgba: Option<[f32; 4]>,
    pub uv_tiling: Option<f32>,
}

type MaterialDedupKey = (
    DonorArchetype,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    [u32; 4],
    Option<u32>,
    String,
);

/// Surface-matched decal shading regime applied to cloned `M_MasterDecals` MICs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum DecalSurfaceShading {
    #[default]
    DryTarmac,
    DryGravelOrSnow,
    Wet,
}

impl DecalSurfaceShading {
    #[must_use]
    const fn from_stage_flags(is_wet: bool, is_gravel_or_dirt: bool, is_snow: bool) -> Self {
        if is_wet {
            Self::Wet
        } else if is_gravel_or_dirt || is_snow {
            Self::DryGravelOrSnow
        } else {
            Self::DryTarmac
        }
    }

    #[must_use]
    const fn scalar_overrides(self) -> (Option<f32>, Option<f32>, Option<f32>) {
        match self {
            Self::DryTarmac => (
                Some(DRY_TARMAC_DECAL_SPECULAR),
                Some(DRY_TARMAC_DECAL_ROUGHNESS_MIN),
                Some(DRY_TARMAC_DECAL_ROUGHNESS_MAX),
            ),
            Self::DryGravelOrSnow => (
                Some(DRY_GRAVEL_DECAL_SPECULAR),
                Some(DRY_GRAVEL_DECAL_ROUGHNESS_MIN),
                Some(DRY_GRAVEL_DECAL_ROUGHNESS_MAX),
            ),
            Self::Wet => (None, None, None),
        }
    }
}

/// Deduplicating cache for cloned official ACR 0.7 `MaterialInstanceConstant`s under a target
/// content directory (e.g. `Materials/Road` or `Props/Materials`).
pub(crate) struct PbrMaterialCache<'a> {
    donors: &'a DonorClonerPool,
    out_dir: PathBuf,
    ue_base: String,
    default_matte_orm: Option<(String, String)>,
    default_foliage_normal_roughness: Option<(String, String)>,
    default_flat_normal: Option<(String, String)>,
    decal_shading: DecalSurfaceShading,
    cache: HashMap<MaterialDedupKey, (String, String)>,
    used_names: HashSet<String>,
    cloned_count: usize,
}

impl<'a> PbrMaterialCache<'a> {
    #[must_use]
    pub(crate) fn new(donors: &'a DonorClonerPool, out_dir: PathBuf, ue_base: String) -> Self {
        Self {
            donors,
            out_dir,
            ue_base,
            default_matte_orm: None,
            default_foliage_normal_roughness: None,
            default_flat_normal: None,
            decal_shading: DecalSurfaceShading::DryTarmac,
            cache: HashMap::new(),
            used_names: HashSet::new(),
            cloned_count: 0,
        }
    }

    /// Configure the stage-wide neutral matte dielectric ORM (`T_<Stage>DefaultMatteL`) that is
    /// automatically bound whenever `spec.orm` is `None` (preventing flags/fences/props from
    /// inheriting dark or metallic stock donor `_L` textures).
    #[must_use]
    pub(crate) fn with_default_matte_orm(mut self, orm: Option<(String, String)>) -> Self {
        self.default_matte_orm = orm;
        self
    }

    /// Configure the stage-wide matte `PF_DXT5` linear `NormalRoughness` texture bound onto
    /// `M_SpeedTree` (`FoliageTwoSided`) MICs so foliage leaves never inherit glossy
    /// `T_OlivetreeOliveleaf_N` (`A = 0.262`).
    #[must_use]
    pub(crate) fn with_default_foliage_normal_roughness(
        mut self,
        normal_roughness: Option<(String, String)>,
    ) -> Self {
        self.default_foliage_normal_roughness = normal_roughness;
        self
    }

    /// Configure the stage-wide flat tangent normal (`T_<Stage>FlatNormal`, `[128, 128, 255]`,
    /// `PF_BC5`) bound onto `DonorArchetype::Decal` MICs when no WRCG decal normal map is
    /// authored, preventing leakage of `T_AlsaceTrimAsphaltTransitionDecal_N` (`23.3°` relief).
    #[must_use]
    pub(crate) fn with_default_flat_normal(
        mut self,
        flat_normal: Option<(String, String)>,
    ) -> Self {
        self.default_flat_normal = flat_normal;
        self
    }

    /// Configure surface-matched decal shading: dry tarmac (`0.18`, `[0.84, 0.98]`) and dry
    /// gravel/snow (`0.08`, `[0.88, 1.05]`) suppress grazing sun glare while matching the
    /// underlying `RoadSimple` surface; wet stages preserve donor/wet gloss.
    #[must_use]
    pub(crate) fn with_decal_surface_shading(mut self, shading: DecalSurfaceShading) -> Self {
        self.decal_shading = shading;
        self
    }

    #[must_use]
    pub(crate) fn cloned_count(&self) -> usize {
        self.cloned_count
    }

    #[must_use]
    pub(crate) fn default_matte_orm(&self) -> Option<&(String, String)> {
        self.default_matte_orm.as_ref()
    }

    /// Return an existing deduplicated `(package_path, object_name)` for `spec`, or clone & write
    /// a fresh official ACR 0.7 MIC to disk.
    pub(crate) fn get_or_cook(
        &mut self,
        spec: &CachedMaterialSpec<'_>,
    ) -> Result<Option<(String, String)>> {
        if !self.donors.has_any() {
            return Ok(None);
        }
        let is_speed_tree = spec.archetype == DonorArchetype::FoliageTwoSided
            && self.donors.has_foliage_two_sided();
        let skip_orm = matches!(
            spec.archetype,
            DonorArchetype::Water | DonorArchetype::Glass
        ) || is_speed_tree;
        let effective_orm: Option<(String, String)> = if skip_orm {
            None
        } else {
            spec.orm
                .map(|(p, o)| (p.to_string(), o.to_string()))
                .or_else(|| self.default_matte_orm.clone())
        };
        let is_decal = spec.archetype == DonorArchetype::Decal;
        let effective_nrm: Option<(String, String)> = if is_speed_tree {
            self.default_foliage_normal_roughness.clone()
        } else if skip_orm {
            None
        } else {
            spec.normal
                .map(|(p, o)| (p.to_string(), o.to_string()))
                .or_else(|| {
                    if is_decal {
                        self.default_flat_normal.clone()
                    } else {
                        None
                    }
                })
        };
        // Surface-matched dry decal shading clamps `M_MasterDecals`'s default `Specular = 0.50`
        // so forward sun never glares off flat rubber, patches, or dry puddles while keeping
        // dry tarmac decals matched to `RoadSimple` (`0.22`, `0.88..0.92`) instead of dead-flat.
        let (decal_specular, decal_r_min, decal_r_max) = if is_decal {
            self.decal_shading.scalar_overrides()
        } else {
            (None, None, None)
        };
        let tint = spec.tint_rgba.unwrap_or([1.0, 1.0, 1.0, 1.0]);
        let key: MaterialDedupKey = (
            spec.archetype,
            spec.diffuse.map(|(p, _)| p.to_string()),
            effective_nrm.as_ref().map(|(p, _)| p.clone()),
            effective_orm.as_ref().map(|(p, _)| p.clone()),
            spec.emissive.map(|(p, _)| p.to_string()),
            [
                tint[0].to_bits(),
                tint[1].to_bits(),
                tint[2].to_bits(),
                tint[3].to_bits(),
            ],
            spec.uv_tiling.map(f32::to_bits),
            spec.prefix.to_string(),
        );
        if let Some(existing) = self.cache.get(&key) {
            return Ok(Some(existing.clone()));
        }

        let clean_hint = sanitize_ue_asset_token(spec.name_hint);
        let short_hint: String = clean_hint.chars().take(48).collect();
        let base_obj = format!("{}_{short_hint}", spec.prefix);
        let obj_name = self.allocate_unique_name(&base_obj);
        let pkg_path = format!("{}/{obj_name}", self.ue_base);

        let (req_normal, foliage_nrm) = if is_speed_tree {
            (None, effective_nrm)
        } else {
            (effective_nrm, None)
        };
        let req = TextureCloneRequest {
            target_package_path: pkg_path.clone(),
            target_object_name: obj_name.clone(),
            diffuse: spec.diffuse.map(|(p, o)| (p.to_string(), o.to_string())),
            normal: req_normal,
            orm: effective_orm,
            emissive: spec.emissive.map(|(p, o)| (p.to_string(), o.to_string())),
            emissive_color: spec.emissive_color,
            tint_rgba: Some(tint),
            uv_tiling: spec.uv_tiling,
            specular: decal_specular,
            decal_roughness_min: decal_r_min,
            decal_roughness_max: decal_r_max,
            ..Default::default()
        };
        let out_uasset = self.out_dir.join(format!("{obj_name}.uasset"));
        if !self.donors.clone_and_write_with_foliage_normal_roughness(
            spec.archetype,
            &req,
            foliage_nrm.as_ref(),
            &out_uasset,
        )? {
            return Ok(None);
        }
        self.cloned_count += 1;
        let pair = (pkg_path, obj_name);
        self.cache.insert(key, pair.clone());
        Ok(Some(pair))
    }

    fn allocate_unique_name(&mut self, base: &str) -> String {
        if self.used_names.insert(base.to_ascii_uppercase()) {
            return base.to_string();
        }
        let mut suffix = 2u32;
        loop {
            let cand = format!("{base}_{suffix:02}");
            if self.used_names.insert(cand.to_ascii_uppercase()) {
                return cand;
            }
            suffix += 1;
        }
    }
}

/// Route a native WRCG `.P3D` flora material slot on `alpha_tested` or measured alpha cutout.
///
/// Houdini-authored `*_BARK.PMA` slots carry `class = WrcgMaterialClass::Foliage` (and often sit
/// under `.../FOLIAGE/...`) with `alpha_tested = false`, while `*_LEAVES.PMA`/`*_BB.PMA` carry
/// `alpha_tested = true`. Prop-library plant atlases such as `BANANAPLANT` `LEAVES.PMA` omit
/// `Use AlphaTest` while shipping a cutout diffuse `.PTX`, so `alpha_stats` promotes those to
/// `FoliageTwoSided` (`M_SpeedTree`, `MSM_TwoSidedFoliage`, wind disabled) without affecting solid
/// trunks/cacti.
#[must_use]
pub(crate) fn classify_native_flora_material_archetype_with_alpha(
    mat: &ExtractedPbrMaterial,
    alpha_stats: Option<AlphaCoverageStats>,
) -> DonorArchetype {
    if mat.alpha_tested
        || (is_foliage_or_plant_material_hint(mat)
            && alpha_stats.is_some_and(AlphaCoverageStats::has_meaningful_cutout))
    {
        DonorArchetype::FoliageTwoSided
    } else {
        DonorArchetype::Opaque
    }
}

#[cfg(test)]
pub(crate) fn classify_native_flora_material_archetype(
    mat: &ExtractedPbrMaterial,
) -> DonorArchetype {
    classify_native_flora_material_archetype_with_alpha(mat, None)
}

/// Minimum triangle count for a native flora LOD1/LOD2 to be retained (`> 8` skips `4v 2t`
/// billboard LOD cards that rotate incorrectly inside static HISMs).
pub(crate) const NATIVE_FLORA_MIN_LOD_TRIS: usize = 9;
/// Cooked native flora height threshold (UE5 cm) separating large trees from small cacti/aloe.
pub(crate) const NATIVE_FLORA_LARGE_TREE_HEIGHT_CM: f32 = 350.0;

/// Cooked native WRCG `.P3D` exotic flora mesh metadata bound directly onto `HismActorSpec`.
#[derive(Debug, Clone)]
pub(crate) struct CookedNativeFloraMesh {
    pub species_key: String,
    pub package_path: String,
    pub asset_name: String,
    pub bounds: MeshBounds,
    pub override_materials: Vec<(String, String)>,
    pub is_large_tree: bool,
}

/// Drop 2-triangle billboard LOD levels (`total_tris <= 8`) while keeping genuine 3D LODs.
#[must_use]
pub(crate) fn filter_native_flora_extra_lods(
    extra_lods: Vec<Vec<P3dRenderSection>>,
) -> Vec<Vec<P3dRenderSection>> {
    extra_lods
        .into_iter()
        .filter(|secs| {
            let tris: usize = secs.iter().map(|s| s.indices.len() / 3).sum();
            tris >= NATIVE_FLORA_MIN_LOD_TRIS
        })
        .collect()
}

/// Compute exact UE5 LH cm [`MeshBounds`] and `is_large_tree` (`height_cm >= 350`) from local
/// WRCG meter extents matching `build_prop_static_mesh_with_lods` (`[x*100, -y*100, z*100]`).
#[must_use]
pub(crate) fn compute_native_flora_bounds(
    local_min_m: [f32; 3],
    local_max_m: [f32; 3],
) -> (MeshBounds, bool) {
    let ue_min = [
        local_min_m[0] * 100.0,
        -local_max_m[1] * 100.0,
        local_min_m[2] * 100.0,
    ];
    let ue_max = [
        local_max_m[0] * 100.0,
        -local_min_m[1] * 100.0,
        local_max_m[2] * 100.0,
    ];
    let origin = [
        f32::midpoint(ue_min[0], ue_max[0]),
        f32::midpoint(ue_min[1], ue_max[1]),
        f32::midpoint(ue_min[2], ue_max[2]),
    ];
    let extent = [
        ((ue_max[0] - ue_min[0]) * 0.5).max(1.0),
        ((ue_max[1] - ue_min[1]) * 0.5).max(1.0),
        ((ue_max[2] - ue_min[2]) * 0.5).max(1.0),
    ];
    let sphere_radius = (extent[0] * extent[0] + extent[1] * extent[1] + extent[2] * extent[2])
        .sqrt()
        .max(10.0);
    let height_cm = ue_max[2] - ue_min[2];
    (
        MeshBounds::new(origin, extent, sphere_radius),
        height_cm >= NATIVE_FLORA_LARGE_TREE_HEIGHT_CM,
    )
}

/// Shared output context for cooking native WRCG `.P3D` flora `StaticMeshAsset`s.
pub(crate) struct NativeFloraMeshBuildCtx<'a> {
    pub wrcg_fs: &'a WrcgFs,
    pub pkgs: Option<&'a PkgCollection>,
    pub tex_lookup: &'a CookedTextureLookup,
    pub foliage_dir: &'a Path,
    pub env_ue_base: &'a str,
    pub stage_name: &'a str,
    pub is_snow: bool,
    pub fallback_mat: (&'a str, &'a str),
}

/// Mutable material & alpha-coverage caches shared while cooking native flora `.P3D` assets.
pub(crate) struct NativeFloraCookCaches<'a, 'b> {
    pub mat_cache: &'a mut PbrMaterialCache<'b>,
    pub alpha_cache: &'a mut HashMap<String, Option<AlphaCoverageStats>>,
}

/// Cook one exotic WRCG `.P3D` flora asset into a multi-LOD UE 5.6 `StaticMeshAsset` under
/// `/Game/Environments/<Stage>/Foliage/<mesh_name>` with `NoCollision` and exact bounds.
pub(crate) fn cook_native_flora_mesh_asset(
    ctx: &NativeFloraMeshBuildCtx<'_>,
    species_key: &str,
    mesh_name: &str,
    asset: &ExtractedPropAsset,
    lod0: &[P3dRenderSection],
    extra_lods: Vec<Vec<P3dRenderSection>>,
    caches: &mut NativeFloraCookCaches<'_, '_>,
) -> Result<Option<CookedNativeFloraMesh>> {
    let mat_prefix = format!("MI_{}Flora", ctx.stage_name);
    let mut by_mat: BTreeMap<String, (StaticMeshMaterialRef, Vec<P3dRenderSection>)> =
        BTreeMap::new();
    for sec in lod0 {
        if sec.positions.is_empty() || sec.indices.len() < 3 {
            continue;
        }
        let pbr_mat = resolve_prop_section_material(asset, sec);
        let (pkg, obj) = resolve_flora_section_mic_pair(
            pbr_mat,
            caches.mat_cache,
            ctx,
            caches.alpha_cache,
            &mat_prefix,
        )?;
        let entry = by_mat.entry(pkg.clone()).or_insert_with(|| {
            let slot_name = format!("Slot_{}", sanitize_ue_asset_token(&obj));
            (
                StaticMeshMaterialRef {
                    package_path: pkg,
                    asset_name: obj,
                    slot_name,
                    class_name: MaterialImportClass::MaterialInstanceConstant,
                },
                Vec::new(),
            )
        });
        entry.1.push(sec.clone());
    }
    if by_mat.is_empty() {
        return Ok(None);
    }

    let slot_index_by_pkg: HashMap<String, usize> = by_mat
        .keys()
        .enumerate()
        .map(|(i, k)| (k.clone(), i))
        .collect();
    let filtered_lods = filter_native_flora_extra_lods(extra_lods);
    let mut mapped_extra_lods = Vec::with_capacity(filtered_lods.len());
    for lod_secs in &filtered_lods {
        let mut by_slot: BTreeMap<usize, Vec<P3dRenderSection>> = BTreeMap::new();
        for sec in lod_secs {
            if sec.positions.is_empty() || sec.indices.len() < 3 {
                continue;
            }
            let pbr_mat = resolve_prop_section_material(asset, sec);
            let (pkg, _) = resolve_flora_section_mic_pair(
                pbr_mat,
                caches.mat_cache,
                ctx,
                caches.alpha_cache,
                &mat_prefix,
            )?;
            let slot_idx = slot_index_by_pkg.get(&pkg).copied().unwrap_or(0);
            by_slot.entry(slot_idx).or_default().push(sec.clone());
        }
        if !by_slot.is_empty() {
            mapped_extra_lods.push(by_slot.into_iter().collect());
        }
    }

    let grouped_sections: Vec<_> = by_mat.into_values().collect();
    let pkg_path = format!("{}/Foliage/{mesh_name}", ctx.env_ue_base);
    let Some((sm, local_min_m, local_max_m)) = build_prop_static_mesh_with_lods(
        &pkg_path,
        mesh_name,
        &grouped_sections,
        &mapped_extra_lods,
        None,
    ) else {
        return Ok(None);
    };
    fs::create_dir_all(ctx.foliage_dir)?;
    sm.write_to_files(&ctx.foliage_dir.join(format!("{mesh_name}.uasset")))?;
    let override_materials = grouped_sections
        .iter()
        .map(|(m, _)| (m.package_path.clone(), m.asset_name.clone()))
        .collect();
    let (bounds, is_large_tree) = compute_native_flora_bounds(local_min_m, local_max_m);
    Ok(Some(CookedNativeFloraMesh {
        species_key: species_key.to_string(),
        package_path: pkg_path,
        asset_name: mesh_name.to_string(),
        bounds,
        override_materials,
        is_large_tree,
    }))
}

struct MaterialCookOptions<'a> {
    prefix: &'a str,
    is_snow_stage: bool,
    force_decal: bool,
    tint_override: Option<[f32; 4]>,
    archetype_override: Option<DonorArchetype>,
    diffuse_override: Option<(&'a str, &'a str)>,
    normal_override: Option<(&'a str, &'a str)>,
    orm_override: Option<(&'a str, &'a str)>,
}

fn resolve_flora_section_mic_pair(
    pbr_mat: Option<&ExtractedPbrMaterial>,
    mat_cache: &mut PbrMaterialCache<'_>,
    ctx: &NativeFloraMeshBuildCtx<'_>,
    alpha_cache: &mut HashMap<String, Option<AlphaCoverageStats>>,
    mat_prefix: &str,
) -> Result<(String, String)> {
    let pair = if let Some(m) = pbr_mat {
        let alpha_stats = if !m.alpha_tested && is_foliage_or_plant_material_hint(m) {
            m.diffuse_map
                .as_deref()
                .and_then(|vp| probe_ptx_alpha_coverage(ctx.wrcg_fs, ctx.pkgs, vp, alpha_cache))
        } else {
            None
        };
        cook_extracted_pbr_material_with_options(
            mat_cache,
            ctx.tex_lookup,
            m,
            &MaterialCookOptions {
                prefix: mat_prefix,
                is_snow_stage: ctx.is_snow,
                force_decal: false,
                tint_override: None,
                archetype_override: Some(classify_native_flora_material_archetype_with_alpha(
                    m,
                    alpha_stats,
                )),
                diffuse_override: None,
                normal_override: None,
                orm_override: None,
            },
        )?
    } else {
        None
    };
    Ok(pair.unwrap_or_else(|| {
        (
            ctx.fallback_mat.0.to_string(),
            ctx.fallback_mat.1.to_string(),
        )
    }))
}

/// Resolve an [`ExtractedPbrMaterial`]'s diffuse/normal/ORM/emissive textures and donor archetype
/// into a deduplicated official ACR 0.7 MIC using `mat_cache` and `tex_lookup`.
pub(crate) fn cook_extracted_pbr_material(
    mat_cache: &mut PbrMaterialCache<'_>,
    tex_lookup: &CookedTextureLookup,
    mat: &ExtractedPbrMaterial,
    prefix: &str,
    is_snow_stage: bool,
    force_decal: bool,
    tint_override: Option<[f32; 4]>,
) -> Result<Option<(String, String)>> {
    cook_extracted_pbr_material_with_options(
        mat_cache,
        tex_lookup,
        mat,
        &MaterialCookOptions {
            prefix,
            is_snow_stage,
            force_decal,
            tint_override,
            archetype_override: None,
            diffuse_override: None,
            normal_override: None,
            orm_override: None,
        },
    )
}

fn resolve_material_normal_tex<'a>(
    mat: &ExtractedPbrMaterial,
    tex_lookup: &'a CookedTextureLookup,
    normal_override: Option<(&'a str, &'a str)>,
) -> Option<(&'a str, &'a str)> {
    // Suppress Houdini full-sphere Voronoi `BBNRM` normal maps (both via `Use BBNRM` switch and
    // filename suffix) so they never shade half of all foliage cards pitch black.
    normal_override.or_else(|| {
        let is_bbnrm = mat.use_bbnrm()
            || mat
                .normal_map
                .as_deref()
                .is_some_and(|vp| vp.to_ascii_uppercase().contains("_BBNRM"));
        if is_bbnrm {
            None
        } else {
            mat.normal_map
                .as_deref()
                .and_then(|vp| tex_lookup.resolve(vp))
        }
    })
}

fn cook_extracted_pbr_material_with_options(
    mat_cache: &mut PbrMaterialCache<'_>,
    tex_lookup: &CookedTextureLookup,
    mat: &ExtractedPbrMaterial,
    opts: &MaterialCookOptions<'_>,
) -> Result<Option<(String, String)>> {
    let prefix = opts.prefix;
    let is_snow_stage = opts.is_snow_stage;
    let force_decal = opts.force_decal;
    let tint_override = opts.tint_override;
    let archetype_override = opts.archetype_override;
    let diff = opts.diffuse_override.or_else(|| {
        mat.diffuse_map.as_deref().and_then(|vp| {
            if let Some(alpha_vp) = mat.alpha_map.as_deref().filter(|u| !u.trim().is_empty()) {
                let merged_key = merged_alpha_diffuse_key(vp, alpha_vp);
                if let Some(hit) = tex_lookup.resolve(&merged_key) {
                    return Some(hit);
                }
            }
            tex_lookup.resolve(vp)
        })
    });
    let nrm = resolve_material_normal_tex(mat, tex_lookup, opts.normal_override);
    let orm = opts
        .orm_override
        .or_else(|| mat.ior_map.as_deref().and_then(|vp| tex_lookup.resolve(vp)));
    let emissive = mat
        .emissive_map
        .as_deref()
        .and_then(|vp| tex_lookup.resolve(vp));
    let stem = Path::new(&mat.source_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Mat");
    let mut archetype = if let Some(forced) = archetype_override {
        forced
    } else {
        let mat_class = if emissive.is_some()
            && !force_decal
            && !matches!(
                mat.class,
                WrcgMaterialClass::Water | WrcgMaterialClass::Decal | WrcgMaterialClass::Glass
            ) {
            WrcgMaterialClass::Emissive
        } else {
            mat.class
        };
        classify_donor_archetype(MaterialArchetypeHints {
            name_hint: &format!("{} {}", mat.shader, mat.source_path),
            material_class: Some(mat_class),
            is_decal: force_decal,
            is_alpha_tested: mat.alpha_tested || mat.two_sided,
            is_snow_stage,
        })
    };
    // `MI_ItaLivPoles` (`Opaque`/`Snow`) has no `Simple_BaseColorTintMultiply` parameter; route
    // any non-neutral per-instance tinted opaque prop (e.g. orange/blue/yellow tents) through
    // `TintedOpaque` (`MI_MonBolStoneWallB`) with `Global_ColorIntensity` normalized to `1.0`.
    if tint_override.is_some_and(is_non_neutral_tint)
        && matches!(archetype, DonorArchetype::Opaque | DonorArchetype::Snow)
    {
        archetype = DonorArchetype::TintedOpaque;
    }
    let subsurface = if archetype == DonorArchetype::FoliageTwoSided
        && mat_cache.donors.has_foliage_two_sided()
    {
        mat.diffuse_map
            .as_deref()
            .and_then(|vp| tex_lookup.resolve(&subsurface_texture_key(vp)))
            .or(diff)
    } else {
        emissive
    };
    let emissive_color = if archetype == DonorArchetype::Emissive {
        let is_lamp = has_any_token(
            &format!("{} {}", mat.shader, mat.source_path),
            &["LAMP", "STREETLAMP", "FLOODLIGHT", "LIGHTPOST", "BEACON"],
        );
        if is_lamp {
            Some([8.0, 6.0, 2.5, 1.0])
        } else {
            // Keep screens, scoreboards, and radar displays neutral crisp white (never amber!).
            Some([3.0, 3.0, 3.0, 1.0])
        }
    } else {
        None
    };
    mat_cache.get_or_cook(&CachedMaterialSpec {
        archetype,
        name_hint: stem,
        prefix,
        diffuse: diff,
        normal: nrm,
        orm,
        emissive: subsurface,
        emissive_color,
        tint_rgba: Some(tint_override.unwrap_or([1.0, 1.0, 1.0, 1.0])),
        uv_tiling: None,
    })
}

/// Bundled inputs for cooking all visual `.P3D` props and `.PLM` road/shoulder decals.
pub(crate) struct PropCookInput<'a> {
    pub pool: &'a rayon::ThreadPool,
    pub wrcg_fs: &'a WrcgFs,
    pub ir: &'a StageSourceIr,
    pub stage_cfg: &'a StageBuildConfig,
    pub route: &'a [RoutePoint],
    pub shift_m: [f32; 3],
    pub env_dir: &'a Path,
    pub env_ue_base: &'a str,
    pub donors: &'a DonorClonerPool,
    pub tex_lookup: &'a CookedTextureLookup,
    pub default_matte_orm: Option<&'a (String, String)>,
    pub default_foliage_normal_roughness: Option<&'a (String, String)>,
    pub default_flat_normal: Option<&'a (String, String)>,
    pub fallback_mat: (&'a str, &'a str),
    pub shoulder_conformer: Option<&'a RoadShoulderConformer>,
    pub surface_sampler: Option<&'a TerrainSurfaceSampler>,
    pub terrain_mean_linear_rgb: Option<[f32; 3]>,
    /// Trimmed tarmac `Section 1` world-space driving-surface triangles (excluding `s1`
    /// `M_ServiceParkTerrain` shoulders) used to clamp asphalt blemish/patch decals strictly onto
    /// `M_Simple` asphalt on non-gravel stages.
    pub tarmac_section1_tris: &'a [WorldTri],
    pub progress: Option<crate::progress::PhaseCounter<'a>>,
}

/// Result summary and placed `StaticMeshActorSpec` / `PhysicsActorSpec` / `DecalActorSpec`s
/// produced by [`cook_ir_props_and_decals`].
#[derive(Debug, Default)]
pub(crate) struct PropCookOutput {
    pub actors: Vec<StaticMeshActorSpec>,
    pub physics_actors: Vec<PhysicsActorSpec>,
    /// Optional hidden Chaos ground-support actor `(actor_name, mesh_pkg_path, mesh_asset_name)`.
    pub physics_support_actor: Option<(String, String, String)>,
    pub chaos_support_slabs: usize,
    pub decal_actors: Vec<DecalActorSpec>,
    pub unique_prop_meshes: usize,
    pub unique_cloth_meshes: usize,
    pub prop_actors_placed: usize,
    pub physics_actors_placed: usize,
    pub decal_actors_placed: usize,
    pub cloth_actors_placed: usize,
    pub materials_cloned: usize,
    pub clearance_excluded: usize,
    /// Indices into `StageSourceIr.prop_instances` excluded by `route_clearance`, forwarded to
    /// `add_ir_prop_colliders` so excluded props never emit ghost collision boxes.
    pub excluded_prop_indices: HashSet<usize>,
    /// Indices into `StageSourceIr.prop_instances` emitted as `BC_PhysicsActor_C` breakables
    /// (always excluded from static Kunos `BakedData`).
    pub breakable_excluded_indices: HashSet<usize>,
    /// World-space solid prop OBBs (WRCG meters) for map-universal crowd and marshal clearance.
    pub prop_obstacles: Vec<PropObstacleObb>,
}

struct LoadedPropSections {
    psi_path: String,
    lod0: Vec<P3dRenderSection>,
    extra_lods: Vec<Vec<P3dRenderSection>>,
}

/// Post-`BTreeMap` ordered LOD0 material slot descriptor used to emit index-accurate
/// `OverrideMaterials` for multi-slot tinted props (`TINTEDINSTANCE`).
#[derive(Debug, Clone)]
pub(crate) struct CookedPropMaterialSlot {
    /// Base cooked MIC `(package_path, asset_name)` bound at this slot index in the `StaticMesh`.
    pub material_object_path: (String, String),
    /// True when the source `.PMA` shader for this slot contains `"TINTEDINSTANCE"`.
    pub is_tinted_instance: bool,
    /// Source PBR material metadata used to clone a per-instance tinted MIC on this slot.
    pub base_material: Option<ExtractedPbrMaterial>,
}

struct CookedPropMeshInfo {
    pkg_path: String,
    mesh_name: String,
    local_min_m: [f32; 3],
    local_max_m: [f32; 3],
    lod0_tris: usize,
    lod0_max_dim_m: f64,
    far_lod_triangles: Option<u32>,
    /// Ratio of vertical triangle area overlapping `[min_z+0.5, min_z+1.7]` to `perimeter * 1.2`.
    /// Low ratios (`< 0.15`) identify open-sided walk-under canopies/arches/gantries map-universally.
    waist_wall_ratio: f32,
    /// LOD0 material slots ordered identically to the cooked `StaticMeshAsset` (`BTreeMap` key order).
    material_slots: Vec<CookedPropMaterialSlot>,
}

type ExtraLodSlotGroups = Vec<(usize, Vec<P3dRenderSection>)>;

/// `+5 mm` lift applied to static `.PSI` ground curb blocks (`CURB_CEMENT*`, `CONCRETE_BORDER*`)
/// so terrain and `Section 1` road edges never clip into thin concrete curb tops.
pub(crate) const STATIC_CURB_Z_BIAS_M: f32 = 0.005;
const REPEATED_HIGH_POLY_MIN_LOD0_TRIS: usize = 4_000;
const REPEATED_HIGH_POLY_MIN_INSTANCES: usize = 50;
const MEGA_POLY_SNOWBANK_MAX_SHADOW_TRIS: usize = 4_000;

/// Returns `true` for static `.PSI` concrete curb block props (`CURB_CEMENT*`, `CONCRETE_BORDER*`).
#[must_use]
pub(crate) fn is_static_curb_block_prop(node_name: &str, psi_path: &str) -> bool {
    let hay = format!("{node_name} {psi_path}").to_ascii_uppercase();
    hay.contains("CURB_CEMENT") || hay.contains("CONCRETE_BORDER")
}

/// Returns `true` for dense roadside snowbank static props whose shadow casting and slow LOD
/// retention otherwise explode triangle counts on Nordic snow stages.
#[must_use]
pub(crate) fn is_snowbank_prop(node_name: &str, psi_path: &str) -> bool {
    const SNOWBANK_SUBSTRINGS: &[&str] = &[
        "SNOWBLOCK",
        "SNOW_EMBARKMENT",
        "SNOW_EMBANKMENT",
        "SNOW_BANK",
        "SNOWDRIFT",
    ];
    let hay = format!("{node_name} {psi_path}").to_ascii_uppercase();
    SNOWBANK_SUBSTRINGS.iter().any(|tok| hay.contains(tok))
}

/// Returns `true` when a static snowbank prop is mega-poly (`lod0_tris > 4_000`) and must
/// disable shadow casting to keep Sweden's multi-million-triangle shadow passes fast, while
/// keeping lower-poly banks (`SNOWBLOCK_04`, `SNOWBLOCK_02_BLUE`) shadow-grounded.
#[must_use]
pub(crate) fn should_disable_snowbank_shadow(
    node_name: &str,
    psi_path: &str,
    lod0_tris: usize,
) -> bool {
    is_snowbank_prop(node_name, psi_path) && lod0_tris > MEGA_POLY_SNOWBANK_MAX_SHADOW_TRIS
}

/// Returns `true` for non-alpha solid `BUSH_*`/`HEDGE_*` fallback sections so they enforce
/// matte dielectric roughness (`>= 0.80`, `B = 0`) instead of rendering shiny mossy mounds.
#[must_use]
pub(crate) fn is_opaque_bush_or_hedge_material(
    mat: &ExtractedPbrMaterial,
    archetype_override: Option<DonorArchetype>,
) -> bool {
    if archetype_override.is_some()
        || mat.alpha_tested
        || matches!(
            mat.class,
            WrcgMaterialClass::Decal | WrcgMaterialClass::Water | WrcgMaterialClass::Glass
        )
    {
        return false;
    }
    let hay = format!(
        "{} {}",
        mat.source_path,
        mat.diffuse_map.as_deref().unwrap_or("")
    );
    has_any_token(&hay, &["BUSH", "HEDGE"])
}

fn should_use_aggressive_lod_screen_sizes(lod0_tris: usize, instance_count: usize) -> bool {
    lod0_tris >= REPEATED_HIGH_POLY_MIN_LOD0_TRIS
        && instance_count >= REPEATED_HIGH_POLY_MIN_INSTANCES
}

fn classify_prop_section_archetype_override(
    mat: &ExtractedPbrMaterial,
    alpha_stats: Option<AlphaCoverageStats>,
) -> Option<DonorArchetype> {
    if is_foliage_or_plant_material_hint(mat)
        && (mat.alpha_tested || alpha_stats.is_some_and(AlphaCoverageStats::has_meaningful_cutout))
    {
        // Route both opaque-flagged leaf atlases (`BANANAPLANT` `LEAVES.PMA`) and `AlphaTest`
        // hedge/plant cards (`BUSH_VEGETABLE_01_TRANSPARENT.PMA`) to `M_SpeedTree` with warm SSS.
        Some(DonorArchetype::FoliageTwoSided)
    } else {
        None
    }
}

fn should_keep_foliage_extra_lod(
    has_non_foliage_core: bool,
    lod0_foliage_card_tris: usize,
    lod_foliage_card_tris: usize,
) -> bool {
    if !has_non_foliage_core || lod0_foliage_card_tris == 0 {
        return true;
    }
    lod_foliage_card_tris.saturating_mul(2) >= lod0_foliage_card_tris
}

fn section_slice_tri_count(sections: &[P3dRenderSection]) -> usize {
    sections.iter().map(|s| s.indices.len() / 3).sum()
}

#[derive(Clone)]
struct ResolvedSectionMic {
    pkg: String,
    obj: String,
    is_masked_foliage: bool,
    is_world_up_snow_rock: bool,
}

struct PropMeshBuildJob {
    mesh_key: String,
    mesh_name: String,
    pkg_path: String,
    out_uasset: PathBuf,
    grouped_sections: Vec<(StaticMeshMaterialRef, Vec<P3dRenderSection>)>,
    extra_lods: Vec<ExtraLodSlotGroups>,
    material_slots: Vec<CookedPropMaterialSlot>,
    world_up_snow_rock_slots: HashSet<usize>,
    /// When `Some`, emits `FKBoxElem`s (`BlockAll`) from intact `.P3D` `PhAc` boxes (thin post
    /// box when `is_thin_post == true`, falling back to mesh AABB if empty).
    breakable_spec: Option<(Vec<P3dLocalBox>, bool)>,
    instance_count: usize,
}

fn cook_stage_decals_and_fences(
    input: &PropCookInput<'_>,
    props_dir: &Path,
    pkgs: Option<&PkgCollection>,
    flags: (bool, bool, bool),
    mat_cache: &mut PbrMaterialCache<'_>,
) -> Result<(Vec<DecalActorSpec>, Vec<StaticMeshActorSpec>, usize)> {
    let (is_snow, is_wet, is_gravel_or_dirt) = flags;
    let decal_ctx = DecalCookContext {
        props_dir,
        env_dir: input.env_dir,
        env_ue_base: input.env_ue_base,
        stage_name: &input.stage_cfg.name,
        is_snow,
        is_wet,
        is_gravel_or_dirt,
        terrain_mean_linear_rgb: input.terrain_mean_linear_rgb,
        shift_m: input.shift_m,
        fallback_mat: input.fallback_mat,
        shoulder_conformer: input.shoulder_conformer,
        tarmac_section1_tris: input.tarmac_section1_tris,
        wrcg_fs: input.wrcg_fs,
        pkgs,
    };
    let decal_actors = if input.stage_cfg.decals.unwrap_or(true) {
        cook_and_place_decals(
            &input.ir.decals,
            &input.ir.prm_assets,
            mat_cache,
            input.tex_lookup,
            &decal_ctx,
        )?
    } else {
        Vec::new()
    };
    let (cloth_actors, unique_cloth_meshes) = cook_and_place_cloth_fences(
        &input.ir.cloth_fences,
        mat_cache,
        input.tex_lookup,
        &decal_ctx,
    )?;
    Ok((decal_actors, cloth_actors, unique_cloth_meshes))
}

fn build_prop_material_cache<'a>(
    input: &PropCookInput<'a>,
    mat_dir: PathBuf,
    decal_shading: DecalSurfaceShading,
) -> PbrMaterialCache<'a> {
    let mat_ue_base = format!("{}/Props/Materials", input.env_ue_base);
    PbrMaterialCache::new(input.donors, mat_dir, mat_ue_base)
        .with_default_matte_orm(input.default_matte_orm.cloned())
        .with_default_foliage_normal_roughness(input.default_foliage_normal_roughness.cloned())
        .with_default_flat_normal(input.default_flat_normal.cloned())
        .with_decal_surface_shading(decal_shading)
}

/// Cook all non-foliage `.P3D` visual props and `.PLM` road/shoulder decals directly from
/// [`StageSourceIr`] into multi-section UE 5.6 `StaticMeshAsset`s + official ACR 0.7 MICs,
/// filtered through route clearance and annotated with monotonic draw distances.
pub(crate) fn cook_ir_props_and_decals(input: &PropCookInput<'_>) -> Result<PropCookOutput> {
    let props_dir = input.env_dir.join("Props");
    let mat_dir = props_dir.join("Materials");
    fs::create_dir_all(&mat_dir)?;
    let is_wet = is_wet_stage(input.stage_cfg);
    let is_gravel_or_dirt = is_gravel_or_dirt_stage(input.stage_cfg);
    let is_snow = input.stage_cfg.is_snow();
    let decal_shading = DecalSurfaceShading::from_stage_flags(is_wet, is_gravel_or_dirt, is_snow);
    let mut mat_cache = build_prop_material_cache(input, mat_dir, decal_shading);

    let needed_psis = collect_non_foliage_prop_psis(input.ir);
    let loaded = load_and_extract_prop_sections(input.pool, input.wrcg_fs, input.ir, &needed_psis);
    let pkgs = input.wrcg_fs.open_pkg_collection().ok();
    let mut alpha_cache: HashMap<String, Option<AlphaCoverageStats>> = HashMap::new();
    let mut snow_cap_state = RockSnowCapState::default();
    let mut caches = PropSectionCaches {
        mat_cache: &mut mat_cache,
        alpha_cache: &mut alpha_cache,
        snow_cap_state: &mut snow_cap_state,
    };
    let jobs = prepare_prop_mesh_jobs(
        &loaded,
        &mut caches,
        &PropJobContext {
            ir: input.ir,
            wrcg_fs: input.wrcg_fs,
            pkgs: pkgs.as_ref(),
            tex_lookup: input.tex_lookup,
            stage_cfg: input.stage_cfg,
            props_dir: &props_dir,
            env_dir: input.env_dir,
            env_ue_base: input.env_ue_base,
            fallback_mat: input.fallback_mat,
        },
    )?;

    let cooked_meshes = execute_prop_mesh_jobs(input.pool, &jobs, input.progress);
    let placed = place_filtered_prop_actors(
        input,
        pkgs.as_ref(),
        &cooked_meshes,
        &collect_backdrop_local_tris(input.ir, &loaded),
        &mut mat_cache,
    )?;
    let unique_prop_meshes = cooked_meshes.len();
    let (actors, physics_actors, excluded_prop_indices, breakable_excluded_indices, prop_obstacles) = (
        placed.static_actors,
        placed.physics_actors,
        placed.clearance_excluded_indices,
        placed.breakable_excluded_indices,
        placed.prop_obstacles,
    );
    let mut actors = actors;
    let physics_actors_placed = physics_actors.len();
    let clearance_excluded = excluded_prop_indices.len();
    let prop_actors_placed = actors.len();

    let (physics_support_actor, chaos_support_slabs) =
        emit_chaos_support_actor(input, &placed.dynamic_ground_points_wrcg)?;

    let (decal_actors, cloth_actors, unique_cloth_meshes) = cook_stage_decals_and_fences(
        input,
        &props_dir,
        pkgs.as_ref(),
        (is_snow, is_wet, is_gravel_or_dirt),
        &mut mat_cache,
    )?;
    let decal_actors_placed = decal_actors.len();
    let cloth_actors_placed = cloth_actors.len();
    actors.extend(cloth_actors);

    Ok(PropCookOutput {
        actors,
        physics_actors,
        physics_support_actor,
        chaos_support_slabs,
        decal_actors,
        unique_prop_meshes,
        unique_cloth_meshes,
        prop_actors_placed,
        physics_actors_placed,
        decal_actors_placed,
        cloth_actors_placed,
        materials_cloned: mat_cache.cloned_count(),
        clearance_excluded,
        excluded_prop_indices,
        breakable_excluded_indices,
        prop_obstacles,
    })
}

fn collect_non_foliage_prop_psis(ir: &StageSourceIr) -> BTreeSet<String> {
    let mut psis = BTreeSet::new();
    for inst in &ir.prop_instances {
        if !is_foliage_hism_prop(&inst.node_name, &inst.psi_path)
            && !is_excluded_unanimated_or_floating_prop(&inst.node_name, &inst.psi_path, None)
            && ir.prop_catalog.contains_key(&inst.psi_path)
        {
            psis.insert(inst.psi_path.clone());
        }
    }
    psis
}

fn load_and_extract_prop_sections(
    pool: &rayon::ThreadPool,
    wrcg_fs: &WrcgFs,
    ir: &StageSourceIr,
    needed_psis: &BTreeSet<String>,
) -> Vec<LoadedPropSections> {
    let pkgs = wrcg_fs.open_pkg_collection().ok();
    // Read raw .P3D bytes sequentially (zero file-handle contention), then parse LOD0 in parallel.
    let raw_items: Vec<(&ExtractedPropAsset, Vec<u8>)> = needed_psis
        .iter()
        .filter_map(|psi| {
            let asset = ir.prop_catalog.get(psi)?;
            let bytes = wrcg_fs
                .read_bytes_with_pkg(&asset.p3d_path, pkgs.as_ref())
                .ok()?;
            Some((asset, bytes))
        })
        .collect();

    pool.install(|| {
        raw_items
            .par_iter()
            .filter_map(|(asset, raw)| {
                let model = read_p3d(raw).ok()?;
                let lod0 = model.extract_lod_render_sections(0, &asset.psi_bindings_by_slot);
                if lod0.is_empty() {
                    return None;
                }
                let mut extra_lods = Vec::new();
                for level in [1u8, 2u8] {
                    let secs =
                        model.extract_lod_render_sections(level, &asset.psi_bindings_by_slot);
                    if !secs.is_empty() {
                        extra_lods.push(secs);
                    }
                }
                Some(LoadedPropSections {
                    psi_path: asset.psi_path.clone(),
                    lod0,
                    extra_lods,
                })
            })
            .collect()
    })
}

struct PropJobContext<'a> {
    ir: &'a StageSourceIr,
    wrcg_fs: &'a WrcgFs,
    pkgs: Option<&'a PkgCollection>,
    tex_lookup: &'a CookedTextureLookup,
    stage_cfg: &'a StageBuildConfig,
    props_dir: &'a Path,
    env_dir: &'a Path,
    env_ue_base: &'a str,
    fallback_mat: (&'a str, &'a str),
}

/// Cool powdery Nordic snow range (`R: 204..=224, G: 218..=234, B: 228..=240`) for world-up
/// `Mat3` snow caps on genuine snow boulders (`MI_MonSisCliffParent`).
const SNOW_CAP_POWDER_MIN_RGB: [f32; 3] = [204.0, 218.0, 228.0];
const SNOW_CAP_POWDER_MAX_RGB: [f32; 3] = [224.0, 234.0, 240.0];
/// Matte snow ORM `(R=AO, G=Roughness, B=Metallic)` for `T_{stage}RockSnowCapL`.
const SNOW_CAP_MATTE_ORM_RGBA: [u8; 4] = [220, 228, 0, 255];
/// Asset/material tokens excluded from world-up snow-cap rock material assignment (snowbanks,
/// walls, cliffs, and pebble beds always render as clean uniform `M_Simple`).
const SNOW_CAP_EXCLUDED_TOKENS: &[&str] = &[
    "ROCKPACKSNOW",
    "SNOWBLOCK",
    "EMBANKMENT",
    "EMBARKMENT",
    "SMALLWALL",
    "WALL",
    "CLIFF",
    "GRANITEPEBBLES",
];

fn is_eligible_snow_cap_asset_path(psi_path: &str, mat_source_path: &str) -> bool {
    let psi_up = psi_path.to_ascii_uppercase();
    let src_up = mat_source_path.to_ascii_uppercase();
    !SNOW_CAP_EXCLUDED_TOKENS
        .iter()
        .any(|tok| psi_up.contains(tok) || src_up.contains(tok))
}

fn is_rock_boulder_material(pbr_mat: &ExtractedPbrMaterial) -> bool {
    let shader_up = pbr_mat.shader.to_ascii_uppercase();
    let src_up = pbr_mat.source_path.to_ascii_uppercase();
    shader_up.contains("ROCK")
        || src_up.contains("ROCK")
        || src_up.contains("BOULDER")
        || src_up.contains("ROCHER")
}

struct PropSectionCaches<'a, 'b> {
    mat_cache: &'a mut PbrMaterialCache<'b>,
    alpha_cache: &'a mut HashMap<String, Option<AlphaCoverageStats>>,
    snow_cap_state: &'a mut RockSnowCapState,
}

type WorldUpSnowRockKey = (String, Option<String>, Option<String>);
type UeTexPair = (String, String);
type SharedSnowTextureTriple = (UeTexPair, UeTexPair, UeTexPair);

#[derive(Default)]
struct RockSnowCapState {
    pma_cache: HashMap<String, bool>,
    cooked_mats: HashMap<WorldUpSnowRockKey, Option<UeTexPair>>,
    shared_snow_textures: Option<SharedSnowTextureTriple>,
    next_id: usize,
}

impl RockSnowCapState {
    fn ensure_shared_snow_textures(
        &mut self,
        env_dir: &Path,
        env_ue_base: &str,
        stage_name: &str,
    ) -> Result<SharedSnowTextureTriple> {
        if let Some(ref cached) = self.shared_snow_textures {
            return Ok(cached.clone());
        }
        let tex_dir = env_dir.join("Textures");
        fs::create_dir_all(&tex_dir)?;

        let b_obj = format!("T_{stage_name}RockSnowCapB");
        let b_pkg = format!("{env_ue_base}/Textures/{b_obj}");
        let b_rgba = build_rock_snow_cap_albedo_rgba8(128);
        Texture2DAsset::new(
            b_pkg.clone(),
            b_obj.clone(),
            PixelFormat::Dxt1,
            128,
            128,
            true,
            build_bc1_mip_chain(&b_rgba, 128, 128)?,
        )
        .with_never_stream(true)
        .write_to_files(&tex_dir.join(format!("{b_obj}.uasset")))?;

        let n_obj = format!("T_{stage_name}RockSnowCapN");
        let n_pkg = format!("{env_ue_base}/Textures/{n_obj}");
        let n_rgba = build_rock_snow_cap_normal_rgba8(64);
        Texture2DAsset::new(
            n_pkg.clone(),
            n_obj.clone(),
            PixelFormat::Bc5,
            64,
            64,
            false,
            build_bc5_normal_mip_chain(&n_rgba, 64, 64)?,
        )
        .with_never_stream(true)
        .write_to_files(&tex_dir.join(format!("{n_obj}.uasset")))?;

        let l_obj = format!("T_{stage_name}RockSnowCapL");
        let l_pkg = format!("{env_ue_base}/Textures/{l_obj}");
        let orm_rgba = SNOW_CAP_MATTE_ORM_RGBA.repeat(4 * 4);
        Texture2DAsset::new(
            l_pkg.clone(),
            l_obj.clone(),
            PixelFormat::Dxt1,
            4,
            4,
            false,
            build_bc1_mip_chain(&orm_rgba, 4, 4)?,
        )
        .with_never_stream(true)
        .write_to_files(&tex_dir.join(format!("{l_obj}.uasset")))?;

        let triple = ((b_pkg, b_obj), (n_pkg, n_obj), (l_pkg, l_obj));
        self.shared_snow_textures = Some(triple.clone());
        Ok(triple)
    }

    fn get_or_cook_material(
        &mut self,
        pbr_mat: &ExtractedPbrMaterial,
        rock_diff: (&str, &str),
        rock_nrm: Option<(&str, &str)>,
        rock_orm: Option<(&str, &str)>,
        mat_cache: &mut PbrMaterialCache<'_>,
        ctx: &PropJobContext<'_>,
    ) -> Result<Option<(String, String)>> {
        if !mat_cache.donors.has_world_up_snow_rock() {
            return Ok(None);
        }
        let key = (
            rock_diff.0.to_string(),
            rock_nrm.map(|(p, _)| p.to_string()),
            rock_orm.map(|(p, _)| p.to_string()),
        );
        if let Some(cached) = self.cooked_mats.get(&key) {
            return Ok(cached.clone());
        }
        let stage_name = &ctx.stage_cfg.name;
        let (snow_b, snow_n, snow_l) =
            self.ensure_shared_snow_textures(ctx.env_dir, ctx.env_ue_base, stage_name)?;
        let stem = Path::new(&pbr_mat.source_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Rock");
        let clean: String = sanitize_ue_asset_token(stem).chars().take(28).collect();
        let mat_obj = format!("MI_{stage_name}SnowRock_{:02}_{clean}", self.next_id);
        self.next_id += 1;
        let mat_pkg = format!("{}/Props/Materials/{mat_obj}", ctx.env_ue_base);
        let mat_uasset = ctx
            .env_dir
            .join("Props")
            .join("Materials")
            .join(format!("{mat_obj}.uasset"));
        let req = WorldUpSnowRockCloneRequest {
            target_package_path: mat_pkg.clone(),
            target_object_name: mat_obj.clone(),
            rock_base_color: (rock_diff.0.to_string(), rock_diff.1.to_string()),
            rock_normal: rock_nrm.map(|(p, o)| (p.to_string(), o.to_string())),
            rock_packed_orm: rock_orm.map(|(p, o)| (p.to_string(), o.to_string())),
            snow_base_color: snow_b,
            snow_normal: Some(snow_n),
            snow_packed_orm: Some(snow_l),
            snow_size_m: None,
            snow_blend_amount: None,
            snow_blend_sharpness: None,
        };
        let result = if mat_cache
            .donors
            .clone_world_up_snow_rock_and_write(&req, &mat_uasset)?
        {
            mat_cache.cloned_count += 1;
            Some((mat_pkg, mat_obj))
        } else {
            None
        };
        self.cooked_mats.insert(key, result.clone());
        Ok(result)
    }
}

fn is_snow_cap_rock_prop(
    is_snow_stage: bool,
    psi_path: &str,
    pbr_mat: &ExtractedPbrMaterial,
    wrcg_fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    pma_cache: &mut HashMap<String, bool>,
) -> bool {
    if !is_snow_stage || !is_eligible_snow_cap_asset_path(psi_path, &pbr_mat.source_path) {
        return false;
    }
    if let Some(&hit) = pma_cache.get(&pbr_mat.source_path) {
        return hit;
    }
    let detected = is_rock_boulder_material(pbr_mat)
        && wrcg_fs
            .read_bytes_with_pkg(&pbr_mat.source_path, pkgs)
            .ok()
            .and_then(|raw| read_pma(&raw).ok())
            .is_some_and(|pma| {
                wrcg_formats::material::extract_pma_snow_overlay(&pma).has_secondary_snow_overlay()
            });
    pma_cache.insert(pbr_mat.source_path.clone(), detected);
    detected
}

fn hash_lattice_2d(ix: u32, iy: u32, period: u32, seed: u32) -> f32 {
    let wx = ix % period;
    let wy = iy % period;
    let mut h = wx
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(wy.wrapping_mul(0x85EB_CA77))
        .wrapping_add(seed.wrapping_mul(0xC2B2_AE3D));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn tileable_value_noise_2d(u: f32, v: f32, period: u32, seed: u32) -> f32 {
    let fx = u * period as f32;
    let fy = v * period as f32;
    let ix = fx.floor() as u32;
    let iy = fy.floor() as u32;
    let tx = fx - ix as f32;
    let ty = fy - iy as f32;
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);
    let c00 = hash_lattice_2d(ix, iy, period, seed);
    let c10 = hash_lattice_2d(ix + 1, iy, period, seed);
    let c01 = hash_lattice_2d(ix, iy + 1, period, seed);
    let c11 = hash_lattice_2d(ix + 1, iy + 1, period, seed);
    let top = c00 + (c10 - c00) * sx;
    let bot = c01 + (c11 - c01) * sx;
    top + (bot - top) * sy
}

fn tileable_fbm_2d(u: f32, v: f32, seed: u32) -> f32 {
    let n0 = tileable_value_noise_2d(u, v, 4, seed);
    let n1 = tileable_value_noise_2d(u, v, 8, seed.wrapping_add(17));
    let n2 = tileable_value_noise_2d(u, v, 16, seed.wrapping_add(53));
    n0 * 0.55 + n1 * 0.30 + n2 * 0.15
}

fn smoothstep_unit(edge0: f32, edge1: f32, val: f32) -> f32 {
    let t = ((val - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Synthesize clean cool powdery Nordic snow albedo (`R: 204..=224, G: 218..=234, B: 228..=240`)
/// with soft fine grain for `MI_MonSisCliffParent::Mat3TextureColor`.
fn build_rock_snow_cap_albedo_rgba8(dim: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((dim * dim * 4) as usize);
    let inv = 1.0 / dim as f32;
    for y in 0..dim {
        let v = (y as f32 + 0.5) * inv;
        for x in 0..dim {
            let u = (x as f32 + 0.5) * inv;
            let macro_drift = tileable_fbm_2d(u, v, 0x5A17);
            let fine_grain = tileable_value_noise_2d(u, v, 32, 0x7C9B) * 0.65
                + tileable_value_noise_2d(u, v, 64, 0xB13D) * 0.35;
            let t = (macro_drift * 0.60 + fine_grain * 0.40).clamp(0.0, 1.0);
            let ch = |c: usize| -> u8 {
                let lo = SNOW_CAP_POWDER_MIN_RGB[c];
                let hi = SNOW_CAP_POWDER_MAX_RGB[c];
                (lo + (hi - lo) * t).round().clamp(lo, hi) as u8
            };
            out.extend_from_slice(&[ch(0), ch(1), ch(2), 255]);
        }
    }
    out
}

/// Synthesize a gentle tileable tangent-space snow normal map for
/// `MI_MonSisCliffParent::Mat3TextureNormal`.
fn build_rock_snow_cap_normal_rgba8(dim: u32) -> Vec<u8> {
    let height = |ix: i32, iy: i32| -> f32 {
        let d = dim as i32;
        let wx = ix.rem_euclid(d) as f32;
        let wy = iy.rem_euclid(d) as f32;
        let u = (wx + 0.5) / dim as f32;
        let v = (wy + 0.5) / dim as f32;
        tileable_fbm_2d(u, v, 0x91C3) * 0.70 + tileable_value_noise_2d(u, v, 32, 0x3D27) * 0.30
    };
    let mut out = Vec::with_capacity((dim * dim * 4) as usize);
    let slope_scale = 1.5;
    for y in 0..dim as i32 {
        for x in 0..dim as i32 {
            let dx = (height(x + 1, y) - height(x - 1, y)) * slope_scale;
            let dy = (height(x, y + 1) - height(x, y - 1)) * slope_scale;
            let n = Vec3::new(-dx, -dy, 1.0).normalize_or(Vec3::Z);
            let to_u8 = |c: f32| ((c * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            out.extend_from_slice(&[to_u8(n.x), to_u8(n.y), to_u8(n.z), 255]);
        }
    }
    out
}

fn is_tinted_instance_material(mat: &ExtractedPbrMaterial) -> bool {
    mat.shader.to_ascii_uppercase().contains("TINTEDINSTANCE")
}

fn record_prop_slot_material(
    slot: &mut CookedPropMaterialSlot,
    pbr_mat: Option<&ExtractedPbrMaterial>,
) {
    let Some(mat) = pbr_mat else {
        return;
    };
    let is_tinted = is_tinted_instance_material(mat);
    if slot.base_material.is_none() || (!slot.is_tinted_instance && is_tinted) {
        slot.is_tinted_instance = is_tinted;
        slot.base_material = Some(mat.clone());
    }
}

/// `.PLM` `"Custom Vector4"` tints on `GENERICTINTEDINSTANCE.PFX` props are already linear RGB;
/// clamp without re-applying `srgb_to_linear` so dark tents/houses never crush to black/white.
fn clamp_linear_custom_color_tint(tint: [f32; 4]) -> [f32; 4] {
    [
        tint[0].clamp(0.0, 4.0),
        tint[1].clamp(0.0, 4.0),
        tint[2].clamp(0.0, 4.0),
        1.0,
    ]
}

type Lod0GroupedSlot = (
    StaticMeshMaterialRef,
    CookedPropMaterialSlot,
    Vec<P3dRenderSection>,
);

struct GroupedLod0PropSections {
    by_mat: BTreeMap<String, Lod0GroupedSlot>,
    masked_foliage_pkgs: HashSet<String>,
    world_up_snow_rock_pkgs: HashSet<String>,
}

fn insert_grouped_prop_section(
    by_mat: &mut BTreeMap<String, Lod0GroupedSlot>,
    pkg: String,
    obj: String,
    pbr_mat: Option<&ExtractedPbrMaterial>,
    sec: P3dRenderSection,
) {
    let entry = by_mat.entry(pkg.clone()).or_insert_with(|| {
        let slot_name = format!("Slot_{}", sanitize_ue_asset_token(&obj));
        (
            StaticMeshMaterialRef {
                package_path: pkg.clone(),
                asset_name: obj.clone(),
                slot_name,
                class_name: MaterialImportClass::MaterialInstanceConstant,
            },
            CookedPropMaterialSlot {
                material_object_path: (pkg, obj),
                is_tinted_instance: false,
                base_material: None,
            },
            Vec::new(),
        )
    });
    record_prop_slot_material(&mut entry.1, pbr_mat);
    entry.2.push(sec);
}

struct ResolvedPropSection<'a> {
    sec: &'a P3dRenderSection,
    pbr_mat: Option<&'a ExtractedPbrMaterial>,
    resolved: ResolvedSectionMic,
}

struct PropVariantSpec {
    mesh_key: String,
    mesh_name: String,
    breakable_spec: Option<(Vec<P3dLocalBox>, bool)>,
    instance_count: usize,
}

fn resolve_prop_sections<'a>(
    sections: &'a [P3dRenderSection],
    psi_path: &str,
    asset: &'a ExtractedPropAsset,
    caches: &mut PropSectionCaches<'_, '_>,
    ctx: &PropJobContext<'_>,
    mat_prefix: &str,
) -> Result<Vec<ResolvedPropSection<'a>>> {
    let mut out = Vec::with_capacity(sections.len());
    for sec in sections {
        if sec.positions.is_empty() || sec.indices.len() < 3 {
            continue;
        }
        let pbr_mat = resolve_prop_section_material(asset, sec);
        let Some(resolved) = resolve_section_mic_pair(psi_path, pbr_mat, caches, ctx, mat_prefix)?
        else {
            // Skip zero-opaque / rotor-blur translucent discs (`PALE_ROTATE`, `HELICES`).
            continue;
        };
        out.push(ResolvedPropSection {
            sec,
            pbr_mat,
            resolved,
        });
    }
    Ok(out)
}

/// Returns `true` when `uv_tiling` represents a finite, non-zero, non-identity UV0 atlas sub-rect
/// or strip transform (never repeat-tiling `> 1.0` or large shader wrap offsets like `8.0`/`30.0`).
fn is_atlas_strip_prop_uv_tiling(uv_tiling: [f32; 4]) -> bool {
    let [su, sv, ou, ov] = uv_tiling;
    let finite_non_zero = su.is_finite()
        && sv.is_finite()
        && ou.is_finite()
        && ov.is_finite()
        && su.abs() > 1e-3
        && sv.abs() > 1e-3;
    if !finite_non_zero {
        return false;
    }
    let non_identity =
        (su - 1.0).abs() > 1e-3 || (sv - 1.0).abs() > 1e-3 || ou.abs() > 1e-3 || ov.abs() > 1e-3;
    if !non_identity {
        return false;
    }
    if su.abs() > 1.0 + 1e-3
        || sv.abs() > 1.0 + 1e-3
        || ou.abs() > 1.0 + 1e-3
        || ov.abs() > 1.0 + 1e-3
    {
        return false;
    }
    // Pure integer wrap shifts at unit scale (e.g. `[1.0, 1.0, 1.0, 1.0]`) are visual no-ops.
    let unit_scale = (su - 1.0).abs() <= 1e-3 && (sv - 1.0).abs() <= 1e-3;
    let int_offset = (ou - ou.round()).abs() <= 1e-3 && (ov - ov.round()).abs() <= 1e-3;
    !(unit_scale && int_offset)
}

fn is_uv0_atlas_prop_shader(shader: &str) -> bool {
    let upper = shader.to_ascii_uppercase();
    if upper.contains("ROCK") || upper.contains("TRIPLANAR") || upper.contains("TERRAIN") {
        return false;
    }
    let file = upper.rsplit(['/', '\\']).next().unwrap_or(&upper);
    matches!(
        file,
        "GENERIC.PFX"
            | "GENERICATLAS.PFX"
            | "GENERICATLASTINTED.PFX"
            | "GENERICTINTEDINSTANCE.PFX"
            | "DECAL.PFX"
            | "BLENDDECAL.PFX"
    )
}

/// Strictly allow only genuine UV0 atlas-strip / flag / banner / tape / sign / decal props so
/// rocks, cliffs, walls, buildings, terrain, and triplanar materials never get UV-smeared.
fn should_apply_prop_uv_tiling(mat: &ExtractedPbrMaterial) -> bool {
    const FORBIDDEN: &[&str] = &[
        "ROCK",
        "CLIFF",
        "STONE",
        "BOULDER",
        "PEBBLE",
        "GRANITE",
        "VOLCANIC",
        "MOUNTAIN",
        "TERRAIN",
        "WALL",
        "BUILDING",
        "HOUSE",
        "BARN",
        "ROOF",
        "SHELTER",
        "EMBANK",
        "EMBARK",
        "CONCRETE",
        "WOOD_PLANK",
        "PAVEMENT",
        "BRICK",
        "MIRROR",
        "GLASS",
        "BAMBOO",
    ];
    const ALLOWED: &[&str] = &[
        "DRAPEAU",
        "FLAG",
        "BANNER",
        "KAKEMONO",
        "TAPE",
        "RUBAN",
        "LARGENET",
        "PLOTS_PANEL",
        "URBAN_BARRIER_01_COVER",
        "TARMAC_LINES",
        "DECALS/",
    ];
    if !is_uv0_atlas_prop_shader(&mat.shader) || !is_atlas_strip_prop_uv_tiling(mat.uv_tiling) {
        return false;
    }
    let upper = mat.source_path.to_ascii_uppercase();
    if FORBIDDEN.iter().any(|tok| upper.contains(tok)) {
        return false;
    }
    ALLOWED.iter().any(|tok| upper.contains(tok))
}

/// Small U-inset keeping narrow `DRAPEAU_03`/`DRAPEAU_04` atlas strips away from adjacent
/// divider (`x=158`) and black border (`x=318`) pixels under bilinear filtering.
const DRAPEAU_STRIP_U_INSET: f32 = 0.003;

fn clone_section_with_prop_uv_tiling(
    sec: &P3dRenderSection,
    pbr_mat: Option<&ExtractedPbrMaterial>,
) -> P3dRenderSection {
    let mut cloned = sec.clone();
    if let Some(mat) = pbr_mat
        && should_apply_prop_uv_tiling(mat)
    {
        let [su, sv, ou, ov] = mat.uv_tiling;
        let is_drapeau_strip =
            has_any_token(&mat.source_path, &["DRAPEAU", "DRAPEAUX"]) && su.abs() < 0.5;
        let (eff_su, eff_ou) = if is_drapeau_strip && su > DRAPEAU_STRIP_U_INSET * 4.0 {
            (su - DRAPEAU_STRIP_U_INSET * 2.0, ou + DRAPEAU_STRIP_U_INSET)
        } else {
            (su, ou)
        };
        for uv in &mut cloned.uv0 {
            uv[0] = uv[0] * eff_su + eff_ou;
            uv[1] = uv[1] * sv + ov;
        }
    }
    cloned
}

fn group_resolved_lod0_sections(
    resolved_lod0: &[ResolvedPropSection<'_>],
) -> GroupedLod0PropSections {
    let mut by_mat: BTreeMap<String, Lod0GroupedSlot> = BTreeMap::new();
    let mut masked_foliage_pkgs: HashSet<String> = HashSet::new();
    let mut world_up_snow_rock_pkgs: HashSet<String> = HashSet::new();
    for item in resolved_lod0 {
        if item.resolved.is_masked_foliage {
            masked_foliage_pkgs.insert(item.resolved.pkg.clone());
        }
        if item.resolved.is_world_up_snow_rock {
            world_up_snow_rock_pkgs.insert(item.resolved.pkg.clone());
        }
        insert_grouped_prop_section(
            &mut by_mat,
            item.resolved.pkg.clone(),
            item.resolved.obj.clone(),
            item.pbr_mat,
            clone_section_with_prop_uv_tiling(item.sec, item.pbr_mat),
        );
    }
    GroupedLod0PropSections {
        by_mat,
        masked_foliage_pkgs,
        world_up_snow_rock_pkgs,
    }
}

fn build_prop_job_from_resolved(
    resolved_lod0: &[ResolvedPropSection<'_>],
    resolved_extra_lods: &[Vec<ResolvedPropSection<'_>>],
    variant: PropVariantSpec,
    ctx: &PropJobContext<'_>,
) -> Option<PropMeshBuildJob> {
    let GroupedLod0PropSections {
        by_mat,
        masked_foliage_pkgs,
        world_up_snow_rock_pkgs,
    } = group_resolved_lod0_sections(resolved_lod0);
    if by_mat.is_empty() {
        return None;
    }
    let slot_index_by_pkg: HashMap<String, usize> = by_mat
        .keys()
        .enumerate()
        .map(|(i, k)| (k.clone(), i))
        .collect();
    let masked_foliage_slots: HashSet<usize> = masked_foliage_pkgs
        .iter()
        .filter_map(|pkg| slot_index_by_pkg.get(pkg).copied())
        .collect();
    let world_up_snow_rock_slots: HashSet<usize> = world_up_snow_rock_pkgs
        .iter()
        .filter_map(|pkg| slot_index_by_pkg.get(pkg).copied())
        .collect();
    let mut lod0_foliage_card_tris = 0usize;
    let mut has_non_foliage_core = false;
    for (slot_idx, (_, _, secs)) in by_mat.values().enumerate() {
        let tris = section_slice_tri_count(secs);
        if masked_foliage_slots.contains(&slot_idx) {
            lod0_foliage_card_tris += tris;
        } else if tris > 0 {
            has_non_foliage_core = true;
        }
    }
    let extra_lods: Vec<ExtraLodSlotGroups> =
        map_resolved_extra_lods(resolved_extra_lods, &slot_index_by_pkg)
            .into_iter()
            .filter(|lod_groups| {
                let card_tris: usize = lod_groups
                    .iter()
                    .filter(|(slot_idx, _)| masked_foliage_slots.contains(slot_idx))
                    .map(|(_, secs)| section_slice_tri_count(secs))
                    .sum();
                should_keep_foliage_extra_lod(
                    has_non_foliage_core,
                    lod0_foliage_card_tris,
                    card_tris,
                )
            })
            .collect();
    let pkg_path = format!("{}/Props/{}", ctx.env_ue_base, variant.mesh_name);
    let out_uasset = ctx.props_dir.join(format!("{}.uasset", variant.mesh_name));
    let (grouped_sections, material_slots): (Vec<_>, Vec<_>) = by_mat
        .into_values()
        .map(|(mat_ref, slot, secs)| ((mat_ref, secs), slot))
        .unzip();
    Some(PropMeshBuildJob {
        mesh_key: variant.mesh_key,
        mesh_name: variant.mesh_name,
        pkg_path,
        out_uasset,
        grouped_sections,
        extra_lods,
        material_slots,
        world_up_snow_rock_slots,
        breakable_spec: variant.breakable_spec,
        instance_count: variant.instance_count,
    })
}

fn prepare_prop_mesh_jobs(
    loaded: &[LoadedPropSections],
    caches: &mut PropSectionCaches<'_, '_>,
    ctx: &PropJobContext<'_>,
) -> Result<Vec<PropMeshBuildJob>> {
    let mut breakable_psis: HashMap<&str, bool> = HashMap::new();
    let mut instance_counts: HashMap<&str, usize> = HashMap::new();
    for inst in &ctx.ir.prop_instances {
        if is_excluded_unanimated_or_floating_prop(&inst.node_name, &inst.psi_path, None) {
            continue;
        }
        *instance_counts.entry(inst.psi_path.as_str()).or_insert(0) += 1;
        if let Some(brk) = classify_breakable_prop(
            &inst.node_name,
            &inst.psi_path,
            ctx.ir.is_prop_dynamic(inst),
        ) {
            breakable_psis
                .entry(inst.psi_path.as_str())
                .or_insert(brk.is_thin_post);
        }
    }
    let mat_prefix = format!("MI_{}Prop", ctx.stage_cfg.name);
    let mut jobs = Vec::with_capacity(loaded.len());
    for (idx, item) in loaded.iter().enumerate() {
        let Some(asset) = ctx.ir.prop_catalog.get(&item.psi_path) else {
            continue;
        };
        let resolved_lod0 =
            resolve_prop_sections(&item.lod0, &item.psi_path, asset, caches, ctx, &mat_prefix)?;
        if resolved_lod0.is_empty() {
            continue;
        }
        let mut resolved_extra_lods = Vec::with_capacity(item.extra_lods.len());
        for lod_secs in &item.extra_lods {
            resolved_extra_lods.push(resolve_prop_sections(
                lod_secs,
                &item.psi_path,
                asset,
                caches,
                ctx,
                &mat_prefix,
            )?);
        }
        let stem = Path::new(&item.psi_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Prop");
        let clean: String = sanitize_ue_asset_token(stem).chars().take(40).collect();
        let mesh_name = format!("SM_{}Prop_{idx:03}_{clean}", ctx.stage_cfg.name);
        let breakable_spec = breakable_psis
            .get(item.psi_path.as_str())
            .map(|&is_thin_post| (asset.intact_local_boxes(), is_thin_post));
        let instance_count = instance_counts
            .get(item.psi_path.as_str())
            .copied()
            .unwrap_or(0);
        let variant = PropVariantSpec {
            mesh_key: item.psi_path.clone(),
            mesh_name,
            breakable_spec,
            instance_count,
        };
        if let Some(job) =
            build_prop_job_from_resolved(&resolved_lod0, &resolved_extra_lods, variant, ctx)
        {
            jobs.push(job);
        }
    }
    Ok(jobs)
}

/// Resolve a prop section's MIC pair, returning `Ok(None)` when the section is a translucent
/// zero-opaque / rotor-blur disc that must be dropped rather than rendered opaque.
fn resolve_section_mic_pair(
    psi_path: &str,
    pbr_mat: Option<&ExtractedPbrMaterial>,
    caches: &mut PropSectionCaches<'_, '_>,
    ctx: &PropJobContext<'_>,
    mat_prefix: &str,
) -> Result<Option<ResolvedSectionMic>> {
    let mut is_masked_foliage = false;
    let mut is_world_up_snow_rock = false;
    let pair = if let Some(m) = pbr_mat {
        let needs_probe = !m.alpha_tested && (m.has_blend || is_foliage_or_plant_material_hint(m));
        let alpha_stats = if needs_probe {
            m.diffuse_map.as_deref().and_then(|vp| {
                probe_ptx_alpha_coverage(ctx.wrcg_fs, ctx.pkgs, vp, caches.alpha_cache)
            })
        } else {
            None
        };
        if should_skip_translucent_blur_section(m, alpha_stats) {
            return Ok(None);
        }
        let world_up_snow_mat = if is_snow_cap_rock_prop(
            ctx.stage_cfg.is_snow(),
            psi_path,
            m,
            ctx.wrcg_fs,
            ctx.pkgs,
            &mut caches.snow_cap_state.pma_cache,
        ) && let Some(rock_diff) = m
            .diffuse_map
            .as_deref()
            .and_then(|vp| ctx.tex_lookup.resolve(vp))
        {
            let rock_nrm = resolve_material_normal_tex(m, ctx.tex_lookup, None);
            let rock_orm = m
                .ior_map
                .as_deref()
                .and_then(|vp| ctx.tex_lookup.resolve(vp));
            caches.snow_cap_state.get_or_cook_material(
                m,
                rock_diff,
                rock_nrm,
                rock_orm,
                caches.mat_cache,
                ctx,
            )?
        } else {
            None
        };
        if let Some(snow_mat) = world_up_snow_mat {
            is_world_up_snow_rock = true;
            Some(snow_mat)
        } else {
            let archetype_override = classify_prop_section_archetype_override(m, alpha_stats);
            is_masked_foliage = archetype_override == Some(DonorArchetype::FoliageTwoSided);
            let orm_owned = if is_opaque_bush_or_hedge_material(m, archetype_override) {
                caches.mat_cache.default_matte_orm().cloned()
            } else {
                None
            };
            cook_extracted_pbr_material_with_options(
                caches.mat_cache,
                ctx.tex_lookup,
                m,
                &MaterialCookOptions {
                    prefix: mat_prefix,
                    is_snow_stage: ctx.stage_cfg.is_snow(),
                    force_decal: false,
                    tint_override: None,
                    archetype_override,
                    diffuse_override: None,
                    normal_override: None,
                    orm_override: orm_owned.as_ref().map(|(p, o)| (p.as_str(), o.as_str())),
                },
            )?
        }
    } else {
        None
    };
    let (pkg, obj) = pair.unwrap_or_else(|| {
        (
            ctx.fallback_mat.0.to_string(),
            ctx.fallback_mat.1.to_string(),
        )
    });
    Ok(Some(ResolvedSectionMic {
        pkg,
        obj,
        is_masked_foliage,
        is_world_up_snow_rock,
    }))
}

fn map_resolved_extra_lods(
    resolved_extra_lods: &[Vec<ResolvedPropSection<'_>>],
    slot_index_by_pkg: &HashMap<String, usize>,
) -> Vec<ExtraLodSlotGroups> {
    let mut out = Vec::with_capacity(resolved_extra_lods.len());
    for lod_secs in resolved_extra_lods {
        let mut by_slot: BTreeMap<usize, Vec<P3dRenderSection>> = BTreeMap::new();
        for item in lod_secs {
            let slot_idx = slot_index_by_pkg
                .get(&item.resolved.pkg)
                .copied()
                .unwrap_or(0);
            by_slot
                .entry(slot_idx)
                .or_default()
                .push(clone_section_with_prop_uv_tiling(item.sec, item.pbr_mat));
        }
        if !by_slot.is_empty() {
            out.push(by_slot.into_iter().collect());
        }
    }
    out
}

pub(crate) fn resolve_prop_section_material<'a>(
    asset: &'a ExtractedPropAsset,
    sec: &P3dRenderSection,
) -> Option<&'a ExtractedPbrMaterial> {
    if let Some(ref pma) = sec.pma_path {
        if let Some(m) = asset.materials_by_pma.get(pma) {
            return Some(m);
        }
        let pma_key = normalize_vpath_key(pma);
        if let Some(m) = asset
            .materials_by_pma
            .values()
            .find(|m| normalize_vpath_key(&m.source_path) == pma_key)
        {
            return Some(m);
        }
    }
    if let Some(m) = asset.materials_by_node.get(&sec.node_name) {
        return Some(m);
    }
    asset
        .materials_by_pma
        .values()
        .next()
        .or_else(|| asset.materials_by_node.values().next())
}

fn execute_prop_mesh_jobs(
    pool: &rayon::ThreadPool,
    jobs: &[PropMeshBuildJob],
    progress: Option<crate::progress::PhaseCounter<'_>>,
) -> HashMap<String, CookedPropMeshInfo> {
    pool.install(|| {
        jobs.par_iter()
            .filter_map(|job| {
                let (mut sm, local_min_m, local_max_m) = build_prop_static_mesh_with_lods_with_vc(
                    &job.pkg_path,
                    &job.mesh_name,
                    &job.grouped_sections,
                    &job.extra_lods,
                    job.breakable_spec
                        .as_ref()
                        .map(|(boxes, is_thin)| (boxes.as_slice(), *is_thin)),
                    (!job.world_up_snow_rock_slots.is_empty())
                        .then_some(&job.world_up_snow_rock_slots),
                )?;
                let lod0_tris = sm.lods.first().map_or(0, |l| l.indices.len() / 3);
                if sm.lods.len() > 1
                    && should_use_aggressive_lod_screen_sizes(lod0_tris, job.instance_count)
                {
                    sm = sm.with_lod_screen_sizes(&REPEATED_HIGH_POLY_LOD_SCREEN_SIZES);
                }
                let far_lod_triangles = sm.lods.last().map(|l| (l.indices.len() / 3) as u32);
                sm.write_to_files(&job.out_uasset).ok()?;
                let dx = f64::from(local_max_m[0] - local_min_m[0]);
                let dy = f64::from(local_max_m[1] - local_min_m[1]);
                let dz = f64::from(local_max_m[2] - local_min_m[2]);
                let lod0_max_dim_m = dx.max(dy).max(dz).max(0.25);
                let waist_wall_ratio =
                    compute_waist_wall_ratio(&job.grouped_sections, local_min_m, local_max_m);
                if let Some(p) = progress {
                    p.tick();
                }
                Some((
                    job.mesh_key.clone(),
                    CookedPropMeshInfo {
                        pkg_path: job.pkg_path.clone(),
                        mesh_name: job.mesh_name.clone(),
                        local_min_m,
                        local_max_m,
                        lod0_tris,
                        lod0_max_dim_m,
                        far_lod_triangles,
                        waist_wall_ratio,
                        material_slots: job.material_slots.clone(),
                    },
                ))
            })
            .collect()
    })
}

/// Build a multi-section, multi-LOD UE5 `StaticMeshAsset` from grouped `.P3D` LOD0 sections
/// and optional lower-detail LOD1/LOD2 slot groups (model-local WRCG meters -> UE5 LH cm
/// `[x*100, -y*100, z*100]`, unswapped indices for UE5 CW front-facing winding).
/// Returns `(StaticMeshAsset, local_min_m, local_max_m)`.
pub(crate) fn build_prop_static_mesh_with_lods(
    package_path: &str,
    object_name: &str,
    grouped_sections: &[(StaticMeshMaterialRef, Vec<P3dRenderSection>)],
    extra_lods: &[ExtraLodSlotGroups],
    breakable_spec: Option<(&[P3dLocalBox], bool)>,
) -> Option<(StaticMeshAsset, [f32; 3], [f32; 3])> {
    build_prop_static_mesh_with_lods_with_vc(
        package_path,
        object_name,
        grouped_sections,
        extra_lods,
        breakable_spec,
        None,
    )
}

/// Same as [`build_prop_static_mesh_with_lods`], additionally emitting explicit BGRA
/// `[0, 0, 0, 255]` vertex colors for every vertex belonging to `zero_vc_slots`
/// (required by `MI_MonSisCliffParent`, where missing `FColorVertexBuffer` defaults to
/// `(1, 1, 1, 1)` and forces `Mat3Weight = 1.0` + `VPW` across vertical rock faces).
fn build_prop_static_mesh_with_lods_with_vc(
    package_path: &str,
    object_name: &str,
    grouped_sections: &[(StaticMeshMaterialRef, Vec<P3dRenderSection>)],
    extra_lods: &[ExtraLodSlotGroups],
    breakable_spec: Option<(&[P3dLocalBox], bool)>,
    zero_vc_slots: Option<&HashSet<usize>>,
) -> Option<(StaticMeshAsset, [f32; 3], [f32; 3])> {
    let mut lod_builder = StaticMeshLodBuilder::new(1);
    let mut mat_refs = Vec::with_capacity(grouped_sections.len());
    let mut local_min = [f32::INFINITY; 3];
    let mut local_max = [f32::NEG_INFINITY; 3];
    let mut running_index = 0u32;

    for (orig_slot_idx, (mat_ref, sections)) in grouped_sections.iter().enumerate() {
        let first_index = running_index;
        let mut section_tris = 0u32;
        let vc_bgra = zero_vc_slots
            .filter(|slots| slots.contains(&orig_slot_idx))
            .map(|_| [0, 0, 0, 255]);
        for sec in sections {
            section_tris += append_p3d_section_to_lod(
                &mut lod_builder,
                sec,
                &mut local_min,
                &mut local_max,
                vc_bgra,
            );
        }
        if section_tris > 0 {
            let slot_idx = mat_refs.len() as i32;
            mat_refs.push(mat_ref.clone());
            lod_builder.add_section(slot_idx, first_index, section_tris, false, true);
            running_index += section_tris * 3;
        }
    }

    if running_index == 0 || !local_min[0].is_finite() {
        return None;
    }

    let lod0 = lod_builder.build();
    let mut prev_tris = (running_index / 3) as usize;
    let mut lods = vec![lod0];

    // Append genuine lower-detail LOD1 / LOD2 levels when present in the `.P3D`.
    for lod_groups in extra_lods {
        let mut extra_builder = StaticMeshLodBuilder::new(1);
        let mut extra_idx = 0u32;
        let mut dummy_min = [f32::INFINITY; 3];
        let mut dummy_max = [f32::NEG_INFINITY; 3];
        for &(slot_idx, ref sections) in lod_groups {
            if slot_idx >= mat_refs.len() {
                continue;
            }
            let first = extra_idx;
            let mut tris = 0u32;
            let vc_bgra = zero_vc_slots
                .filter(|slots| slots.contains(&slot_idx))
                .map(|_| [0, 0, 0, 255]);
            for sec in sections {
                tris += append_p3d_section_to_lod(
                    &mut extra_builder,
                    sec,
                    &mut dummy_min,
                    &mut dummy_max,
                    vc_bgra,
                );
            }
            if tris > 0 {
                extra_builder.add_section(slot_idx as i32, first, tris, false, true);
                extra_idx += tris * 3;
            }
        }
        let lod_tris = (extra_idx / 3) as usize;
        if lod_tris > 0 && lod_tris < prev_tris {
            lods.push(extra_builder.build());
            prev_tris = lod_tris;
        }
    }

    let body_setup = match breakable_spec {
        Some((intact_boxes, is_thin_post)) => {
            build_breakable_body_setup(intact_boxes, local_min, local_max, is_thin_post)
        }
        None => BodySetupAggGeom {
            collision_profile: "NoCollision".to_string(),
            ..Default::default()
        },
    };
    Some((
        StaticMeshAsset::new(package_path, object_name, mat_refs, lods, body_setup),
        local_min,
        local_max,
    ))
}

/// Build `BlockAll` `FKBoxElem` collision geometry for a destructible prop from intact `.P3D`
/// `PhAc` boxes (WRCG m -> UE5 cm with Y negated). Stakes/flags/arrow posts get a single thin
/// `16 cm` post box so severed posts never tumble as oversized cubes.
pub(crate) fn build_breakable_body_setup(
    intact_boxes: &[P3dLocalBox],
    local_min_m: [f32; 3],
    local_max_m: [f32; 3],
    is_thin_post: bool,
) -> BodySetupAggGeom {
    let mut box_elems: Vec<KBoxElem> = Vec::new();
    for b in intact_boxes {
        let trs = wrcg_transform_to_ue_trs(b.local_transform, [0.0; 3]);
        let x =
            (f64::from(b.half_extents[0].abs()) * 2.0 * trs.scale[0].abs() * 100.0).max(8.0) as f32;
        let y =
            (f64::from(b.half_extents[1].abs()) * 2.0 * trs.scale[1].abs() * 100.0).max(8.0) as f32;
        let z =
            (f64::from(b.half_extents[2].abs()) * 2.0 * trs.scale[2].abs() * 100.0).max(8.0) as f32;
        if x.is_finite() && y.is_finite() && z.is_finite() {
            box_elems.push(KBoxElem {
                center: trs.location_cm,
                rotation: trs.rotation_deg,
                x,
                y,
                z,
            });
        }
    }
    if is_thin_post {
        let z_lo_cm = f64::from(local_min_m[2].max(0.0)) * 100.0;
        let z_hi_cm = f64::from(local_max_m[2]) * 100.0;
        let height_cm = ((z_hi_cm - z_lo_cm).max(f64::from(THIN_POST_BOX_MIN_HEIGHT_CM))) as f32;
        let center = box_elems
            .iter()
            .find(|e| e.x.max(e.y) <= 45.0)
            .map_or([0.0, 0.0, z_lo_cm + f64::from(height_cm) * 0.5], |e| {
                e.center
            });
        box_elems = vec![KBoxElem {
            center,
            rotation: [0.0, 0.0, 0.0],
            x: THIN_POST_BOX_WIDTH_CM,
            y: THIN_POST_BOX_WIDTH_CM,
            z: height_cm,
        }];
    } else if box_elems.is_empty() {
        let cx_cm = f64::midpoint(f64::from(local_min_m[0]), f64::from(local_max_m[0])) * 100.0;
        let cy_cm = -f64::midpoint(f64::from(local_min_m[1]), f64::from(local_max_m[1])) * 100.0;
        let cz_cm = f64::midpoint(f64::from(local_min_m[2]), f64::from(local_max_m[2])) * 100.0;
        let x = ((local_max_m[0] - local_min_m[0]).abs() * 100.0).max(8.0);
        let y = ((local_max_m[1] - local_min_m[1]).abs() * 100.0).max(8.0);
        let z = ((local_max_m[2] - local_min_m[2]).abs() * 100.0).max(8.0);
        box_elems.push(KBoxElem {
            center: [cx_cm, cy_cm, cz_cm],
            rotation: [0.0, 0.0, 0.0],
            x,
            y,
            z,
        });
    }
    BodySetupAggGeom {
        box_elems,
        collision_profile: "BlockAll".to_string(),
        ..Default::default()
    }
}

fn compute_uv_aligned_tangents_ue(
    positions_ue: &[[f32; 3]],
    normals_ue: &[Vec3],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 3]> {
    let nverts = positions_ue.len();
    let mut accum = vec![Vec3::ZERO; nverts];
    for tri in indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= nverts || i1 >= nverts || i2 >= nverts {
            continue;
        }
        let p0 = Vec3::from_array(positions_ue[i0]);
        let p1 = Vec3::from_array(positions_ue[i1]);
        let p2 = Vec3::from_array(positions_ue[i2]);
        let uv0 = uvs[i0];
        let uv1 = uvs[i1];
        let uv2 = uvs[i2];
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() <= 1e-8 || !det.is_finite() {
            continue;
        }
        let inv_det = 1.0 / det;
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let dp_du = (e1 * dv2 - e2 * dv1) * inv_det;
        if dp_du.is_finite() {
            accum[i0] += dp_du;
            accum[i1] += dp_du;
            accum[i2] += dp_du;
        }
    }
    normals_ue
        .iter()
        .zip(accum.iter())
        .map(|(&ue_n, &raw_t)| {
            // Gram-Schmidt orthogonalize accumulated `dp/du` against the vertex normal;
            // fall back to `up.cross(ue_n)` only when UV derivatives are degenerate.
            let ortho = raw_t - ue_n * ue_n.dot(raw_t);
            if ortho.length_squared() > 1e-10 {
                ortho.normalize().to_array()
            } else {
                let up = if ue_n.z.abs() < 0.99 {
                    Vec3::Z
                } else {
                    Vec3::X
                };
                up.cross(ue_n).normalize_or(Vec3::X).to_array()
            }
        })
        .collect()
}

fn append_p3d_section_to_lod(
    lod_builder: &mut StaticMeshLodBuilder,
    sec: &P3dRenderSection,
    local_min: &mut [f32; 3],
    local_max: &mut [f32; 3],
    vertex_color_bgra: Option<[u8; 4]>,
) -> u32 {
    if sec.positions.is_empty() {
        return 0;
    }
    let mut positions_ue = Vec::with_capacity(sec.positions.len());
    let mut normals_ue = Vec::with_capacity(sec.positions.len());
    let mut uvs = Vec::with_capacity(sec.positions.len());
    for (i, &p) in sec.positions.iter().enumerate() {
        for k in 0..3 {
            local_min[k] = local_min[k].min(p[k]);
            local_max[k] = local_max[k].max(p[k]);
        }
        positions_ue.push([p[0] * 100.0, -p[1] * 100.0, p[2] * 100.0]);
        let raw_n = sec.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
        normals_ue.push(Vec3::new(raw_n[0], -raw_n[1], raw_n[2]).normalize_or(Vec3::Z));
        uvs.push(sec.uv0.get(i).copied().unwrap_or([0.0, 0.0]));
    }
    let tangents = compute_uv_aligned_tangents_ue(&positions_ue, &normals_ue, &uvs, &sec.indices);
    let mut base_idx = None;
    for i in 0..positions_ue.len() {
        let idx = match vertex_color_bgra {
            Some(bgra) => lod_builder.add_vertex_colored(
                positions_ue[i],
                normals_ue[i].to_array(),
                tangents[i],
                uvs[i],
                bgra,
            ),
            None => lod_builder.add_vertex(
                positions_ue[i],
                normals_ue[i].to_array(),
                tangents[i],
                uvs[i],
            ),
        };
        if base_idx.is_none() {
            base_idx = Some(idx);
        }
    }
    let Some(base) = base_idx else {
        return 0;
    };
    let nverts = sec.positions.len() as u32;
    let mut tris = 0u32;
    for tri in sec.indices.as_chunks::<3>().0 {
        if tri[0] < nverts && tri[1] < nverts && tri[2] < nverts {
            // UE5 is left-handed CW: Y-negation flips RH CCW -> LH CW, so keep [0, 1, 2] unswapped.
            lod_builder.add_triangle(base + tri[0], base + tri[1], base + tri[2]);
            tris += 1;
        }
    }
    tris
}

/// Minimum horizontal footprint (meters) for a prop to block standing crowds/marshals.
const MIN_OBSTACLE_FOOTPRINT_M: f64 = 0.25;
/// Minimum footprint & height (meters) to consider a prop as an open-sided walk-under canopy/arch.
const CANOPY_MIN_SPAN_M: f64 = 1.5;
const CANOPY_MIN_HEIGHT_M: f64 = 2.0;
const CANOPY_MAX_WAIST_WALL_RATIO: f32 = 0.15;

fn compute_waist_wall_ratio(
    grouped_sections: &[(StaticMeshMaterialRef, Vec<P3dRenderSection>)],
    local_min_m: [f32; 3],
    local_max_m: [f32; 3],
) -> f32 {
    let dx = (local_max_m[0] - local_min_m[0]).max(0.0);
    let dy = (local_max_m[1] - local_min_m[1]).max(0.0);
    let z_lo = local_min_m[2] + 0.5;
    let z_hi = local_min_m[2] + 1.7;
    let band_h = z_hi - z_lo;
    let perimeter_band = (2.0 * (dx + dy) * band_h).max(1e-3);
    let mut wall_area = 0.0f32;
    for (_, sections) in grouped_sections {
        for sec in sections {
            let nverts = sec.positions.len();
            for tri in sec.indices.as_chunks::<3>().0 {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= nverts || i1 >= nverts || i2 >= nverts {
                    continue;
                }
                let a = Vec3::from_array(sec.positions[i0]);
                let b = Vec3::from_array(sec.positions[i1]);
                let c = Vec3::from_array(sec.positions[i2]);
                let t_min_z = a.z.min(b.z).min(c.z);
                let t_max_z = a.z.max(b.z).max(c.z);
                if t_max_z <= z_lo || t_min_z >= z_hi {
                    continue;
                }
                let cross = (b - a).cross(c - a);
                let twice_area = cross.length();
                if twice_area <= 1e-6 || (cross.z.abs() / twice_area) >= 0.5 {
                    continue;
                }
                let overlap = (t_max_z.min(z_hi) - t_min_z.max(z_lo)).max(0.0);
                let frac = (overlap / (t_max_z - t_min_z).max(1e-3)).clamp(0.0, 1.0);
                wall_area += 0.5 * twice_area * frac;
            }
        }
    }
    wall_area / perimeter_band
}

fn is_solid_rock_or_cliff_prop_token(psi_path: &str, node_name: &str) -> bool {
    const ROCK_TOKENS: &[&str] = &["ROCK", "CLIFF", "BOULDER", "ROCHER"];
    let hay = format!("{psi_path} {node_name}").to_ascii_uppercase();
    ROCK_TOKENS.iter().any(|tok| hay.contains(tok))
}

fn is_non_solid_crowd_prop_token(psi_path: &str, node_name: &str) -> bool {
    const NON_SOLID_TOKENS: &[&str] = &[
        "CHAISE", "CHAIR", "BENCH", "BANC", "STOOL", "TABOURET", "CLOTH", "FLOWER", "FLEUR",
        "GRASS", "HERBE", "BUSH", "DECAL", "PUDDLE", "WATER", "STICK", "STAKE", "TAPE", "RIBBON",
        "RUBALISE", "FLAG", "DRAPEAU", "BALLOON", "BALLON", "CABLE", "WIRE",
    ];
    let hay = format!("{psi_path} {node_name}").to_ascii_uppercase();
    NON_SOLID_TOKENS.iter().any(|tok| hay.contains(tok))
}

fn build_prop_obstacle_obb(
    mesh: &CookedPropMeshInfo,
    world_transform: Mat4,
    dz_m: f32,
    psi_path: &str,
    node_name: &str,
) -> Option<PropObstacleObb> {
    if is_non_solid_crowd_prop_token(psi_path, node_name)
        || is_static_curb_block_prop(node_name, psi_path)
    {
        return None;
    }
    let lmin = Vec3::from_array(mesh.local_min_m);
    let lmax = Vec3::from_array(mesh.local_max_m);
    let lc = (lmin + lmax) * 0.5;
    let lh = (lmax - lmin) * 0.5;
    let wc = world_transform.transform_point3(lc) + Vec3::new(0.0, 0.0, dz_m);
    let ax = world_transform.transform_vector3(Vec3::X);
    let ay = world_transform.transform_vector3(Vec3::Y);
    let az = world_transform.transform_vector3(Vec3::Z);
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
    if (2.0 * hx).max(2.0 * hy) < MIN_OBSTACLE_FOOTPRINT_M {
        return None;
    }
    let hz = f64::from(ax.z.abs() * lh.x + ay.z.abs() * lh.y + az.z.abs() * lh.z);
    let min_z_m = f64::from(wc.z) - hz;
    let max_z_m = f64::from(wc.z) + hz;
    let world_min_span = (2.0 * hx).min(2.0 * hy);
    if !is_solid_rock_or_cliff_prop_token(psi_path, node_name)
        && world_min_span >= CANOPY_MIN_SPAN_M
        && (max_z_m - min_z_m) >= CANOPY_MIN_HEIGHT_M
        && mesh.waist_wall_ratio < CANOPY_MAX_WAIST_WALL_RATIO
    {
        return None;
    }
    Some(PropObstacleObb {
        center_xy_m: [f64::from(wc.x), f64::from(wc.y)],
        axis_x_xy: [f64::from(ux.x), f64::from(ux.y)],
        axis_y_xy: [f64::from(uy.x), f64::from(uy.y)],
        half_extents_m: [hx, hy],
        min_z_m,
        max_z_m,
        is_building: crate::crowd_07::is_building_prop_token(node_name, psi_path),
        is_vehicle: crate::crowd_07::is_vehicle_prop_token(node_name, psi_path),
    })
}

struct PlacedPropActors {
    static_actors: Vec<StaticMeshActorSpec>,
    physics_actors: Vec<PhysicsActorSpec>,
    clearance_excluded_indices: HashSet<usize>,
    breakable_excluded_indices: HashSet<usize>,
    prop_obstacles: Vec<PropObstacleObb>,
    dynamic_ground_points_wrcg: Vec<[f32; 3]>,
}

struct PreparedPropPlacement<'a> {
    idx: usize,
    mesh: &'a CookedPropMeshInfo,
    trs: UeTransformTrs,
    stem: String,
    clean: String,
    w_origin_m: [f32; 3],
    breakable: Option<BreakableSpec>,
}

struct PreparedPlacementsBatch<'a> {
    prepared: Vec<PreparedPropPlacement<'a>>,
    vis_props: Vec<StageVisibilityProp>,
    clearance_excluded_indices: HashSet<usize>,
    breakable_excluded_indices: HashSet<usize>,
    prop_obstacles: Vec<PropObstacleObb>,
    dynamic_ground_points_wrcg: Vec<[f32; 3]>,
}

fn gather_clearance_candidates<'a>(
    input: &PropCookInput<'_>,
    cooked_meshes: &'a HashMap<String, CookedPropMeshInfo>,
) -> (
    Vec<(usize, String, &'a CookedPropMeshInfo)>,
    HashSet<String>,
) {
    let mut clearance_entries = Vec::new();
    let mut placed_indices = Vec::new();
    let mut excluded = HashSet::new();
    for (idx, inst) in input.ir.prop_instances.iter().enumerate() {
        if is_foliage_hism_prop(&inst.node_name, &inst.psi_path) {
            continue;
        }
        if is_excluded_unanimated_or_floating_prop(&inst.node_name, &inst.psi_path, None) {
            let key = format!("prop_{idx}_{}", inst.node_id);
            excluded.insert(key.clone());
            placed_indices.push((idx, key, cooked_meshes.get(&inst.psi_path)));
            continue;
        }
        let Some(mesh) = cooked_meshes.get(&inst.psi_path) else {
            continue;
        };
        let key = format!("prop_{idx}_{}", inst.node_id);
        if is_excluded_unanimated_or_floating_prop(
            &inst.node_name,
            &inst.psi_path,
            Some(mesh.local_min_m[2]),
        ) {
            excluded.insert(key.clone());
            placed_indices.push((idx, key, Some(mesh)));
            continue;
        }
        clearance_entries.push(PropClearanceEntry {
            instance_key: key.clone(),
            psi_path: inst.psi_path.clone(),
            local_min_m: mesh.local_min_m,
            local_max_m: mesh.local_max_m,
            world_transform: inst.world_transform,
        });
        placed_indices.push((idx, key, Some(mesh)));
    }
    excluded.extend(excluded_prop_keys_by_clearance(
        input.stage_cfg.route_clearance,
        input.route,
        &clearance_entries,
        &input.stage_cfg.route_clearance_keep_paths,
    ));
    let retained_or_excluded = placed_indices
        .into_iter()
        .filter_map(|(idx, key, mesh_opt)| mesh_opt.map(|m| (idx, key, m)))
        .collect();
    (retained_or_excluded, excluded)
}

/// Tokens identifying continuous linear rail/barrier/wall/fence chains that must preserve
/// their authored WRCG vertical continuity rather than receiving independent per-actor
/// `shoulder_prop_dz_m` shifts.
const CONTINUOUS_LINEAR_CHAIN_TOKENS: &[&str] = &[
    "HIGHWAY",
    "SMALLHIGHWAY",
    "GUARDRAIL",
    "WALL",
    "BARRIER",
    "STONEBARRIER",
    "FENCE",
    "RAIL",
    "PARAPET",
    "BRIDGE",
];

pub(crate) fn is_continuous_linear_prop(node_name: &str, psi_path: &str) -> bool {
    let combined = format!("{node_name} {psi_path}");
    if has_any_token(&combined, CONTINUOUS_LINEAR_CHAIN_TOKENS) {
        return true;
    }
    let upper = combined.to_ascii_uppercase();
    upper.contains("SMALLHIGHWAY") || upper.contains("STONEBARRIER") || upper.contains("GUARDRAIL")
}

fn compute_prop_shoulder_dz_m(
    conformer: Option<&RoadShoulderConformer>,
    node_name: &str,
    psi_path: &str,
    local_min_z_m: f32,
    scale_z: f64,
    w_origin: Vec3,
) -> f32 {
    let Some(sc) = conformer else {
        return 0.0;
    };
    if local_min_z_m > 0.35 || is_continuous_linear_prop(node_name, psi_path) {
        return 0.0;
    }
    let ground_z = w_origin.z + local_min_z_m.max(0.0) * (scale_z.abs() as f32);
    let dz = sc.shoulder_prop_dz_m(w_origin.x, w_origin.y, ground_z);
    if is_snowbank_prop(node_name, psi_path) {
        dz.min(0.0)
    } else {
        dz
    }
}

/// Minimum hovering gap above conformed terrain before ground-level fences/posts snap down.
const FENCE_POST_SNAP_MIN_GAP_M: f32 = 0.08;
/// Maximum hovering gap above conformed terrain eligible for fence/post ground snapping
/// (excludes elevated bridge rails, balcony fences, or retaining-wall-mounted fixtures).
const FENCE_POST_SNAP_MAX_GAP_M: f32 = 0.70;
/// Downward embed past the conformed terrain surface so snapped posts seat cleanly on banks.
const FENCE_POST_SNAP_EMBED_M: f32 = 0.05;

const FENCE_SNAP_EXCLUDE_TOKENS: &[&str] = &[
    "BRIDGE",
    "VIADUCT",
    "OVERPASS",
    "TUNNEL",
    "ROOF",
    "BALCONY",
    "BUILDING",
    "HOUSE",
    "BARN",
    "CABIN",
    "CHALET",
    "SHED",
    "GARAGE",
    "STADIUM",
    "TRIBUNE",
    "GRANDSTAND",
    "TOWER",
    "GANTRY",
    "ARCH",
    "LAMP",
    "LIGHT",
    "WIRE",
    "WIRES",
    "CABLE",
    "CABLES",
    "SIGN",
    "BANNER",
];

fn is_ground_snappable_fence_or_post(node_name: &str, psi_path: &str) -> bool {
    let combined = format!("{node_name} {psi_path}");
    let upper = combined.to_ascii_uppercase();
    if has_any_token(&combined, FENCE_SNAP_EXCLUDE_TOKENS)
        || upper.contains("OVERHEAD")
        || upper.contains("WALL_MOUNT")
        || upper.contains("WALLMOUNT")
    {
        return false;
    }
    upper.contains("WALL_BAMBOO")
        || upper.contains("BARRIER_WOOD")
        || upper.contains("RANCH")
        || has_any_token(&combined, &["FENCE", "POST"])
}

fn compute_fence_post_ground_snap_dz_m(
    surface_sampler: Option<&TerrainSurfaceSampler>,
    node_name: &str,
    psi_path: &str,
    local_min_m: [f32; 3],
    local_max_m: [f32; 3],
    world_transform: Mat4,
) -> f32 {
    let Some(sampler) = surface_sampler else {
        return 0.0;
    };
    if !is_ground_snappable_fence_or_post(node_name, psi_path) || local_min_m[2] > 0.10 {
        return 0.0;
    }
    let xs = [local_min_m[0], local_max_m[0]];
    let ys = [local_min_m[1], local_max_m[1]];
    let zs = [local_min_m[2], local_max_m[2]];
    let mut corners = Vec::with_capacity(8);
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let wc = world_transform.transform_point3(Vec3::new(x, y, z));
                if wc.is_finite() {
                    corners.push(wc);
                }
            }
        }
    }
    if corners.is_empty() {
        return 0.0;
    }
    corners.sort_by(|a, b| a.z.total_cmp(&b.z));
    let mut min_gap_m = f32::INFINITY;
    for wc in corners.into_iter().take(4) {
        if let Some(terrain_z) = sampler.sample_z(wc.x, wc.y) {
            let gap = wc.z - terrain_z;
            if gap.is_finite() {
                min_gap_m = min_gap_m.min(gap);
            }
        }
    }
    if min_gap_m.is_finite()
        && (FENCE_POST_SNAP_MIN_GAP_M..=FENCE_POST_SNAP_MAX_GAP_M).contains(&min_gap_m)
    {
        -(min_gap_m + FENCE_POST_SNAP_EMBED_M)
    } else {
        0.0
    }
}

const SNOWBLOCK_SKIRT_MIN_HOVER_M: f32 = 0.01;
const SNOWBLOCK_SKIRT_EMBED_M: f32 = 0.02;
const SNOWBLOCK_SKIRT_MAX_SINK_M: f32 = 0.22;

fn is_snowblock_prop(node_name: &str, psi_path: &str) -> bool {
    let hay = format!("{node_name} {psi_path}").to_ascii_uppercase();
    hay.contains("SNOWBLOCK")
}

/// Sink tilted `SNOWBLOCK_*` boulders whose uphill bottom perimeter skirt hovers above the
/// snow verge, sampling all 8 perimeter points (4 corners + 4 edge midpoints at `local_min_z`).
/// Downward sink only (`<= 0.0`, capped at `-0.22 m`), skipping linear `SNOW_EMBARKMENT` banks.
fn compute_snowblock_skirt_ground_snap_dz_m(
    surface_sampler: Option<&TerrainSurfaceSampler>,
    node_name: &str,
    psi_path: &str,
    local_min_m: [f32; 3],
    local_max_m: [f32; 3],
    world_transform: Mat4,
) -> f32 {
    let Some(sampler) = surface_sampler else {
        return 0.0;
    };
    if !is_snowblock_prop(node_name, psi_path) {
        return 0.0;
    }
    let x0 = local_min_m[0];
    let x1 = local_max_m[0];
    let xm = f32::midpoint(x0, x1);
    let y0 = local_min_m[1];
    let y1 = local_max_m[1];
    let ym = f32::midpoint(y0, y1);
    let z = local_min_m[2];
    let perimeter = [
        [x0, y0, z],
        [x1, y0, z],
        [x1, y1, z],
        [x0, y1, z],
        [xm, y0, z],
        [x1, ym, z],
        [xm, y1, z],
        [x0, ym, z],
    ];
    let mut max_hover_m = f32::NEG_INFINITY;
    for pt in perimeter {
        let wp = world_transform.transform_point3(Vec3::from_array(pt));
        if !wp.is_finite() {
            continue;
        }
        if let Some(terrain_z) = sampler.sample_z(wp.x, wp.y) {
            let hover = wp.z - terrain_z;
            if hover.is_finite() {
                max_hover_m = max_hover_m.max(hover);
            }
        }
    }
    if max_hover_m > SNOWBLOCK_SKIRT_MIN_HOVER_M {
        -(max_hover_m + SNOWBLOCK_SKIRT_EMBED_M).min(SNOWBLOCK_SKIRT_MAX_SINK_M)
    } else {
        0.0
    }
}

fn compute_prop_placement_dz_m(
    input: &PropCookInput<'_>,
    inst: &wrcg_formats::stage_extract::PlacedPropInstance,
    local_min_m: [f32; 3],
    local_max_m: [f32; 3],
    scale_z: f64,
    w_origin: Vec3,
) -> f32 {
    let curb_bias_m =
        if is_static_curb_block_prop(&inst.node_name, &inst.psi_path) && local_min_m[2] <= 0.35 {
            STATIC_CURB_Z_BIAS_M
        } else {
            0.0
        };
    let shoulder_dz_m = compute_prop_shoulder_dz_m(
        input.shoulder_conformer,
        &inst.node_name,
        &inst.psi_path,
        local_min_m[2],
        scale_z,
        w_origin,
    );
    let shifted_world_transform =
        Mat4::from_translation(Vec3::new(0.0, 0.0, shoulder_dz_m)) * inst.world_transform;
    let snap_dz_m = compute_fence_post_ground_snap_dz_m(
        input.surface_sampler,
        &inst.node_name,
        &inst.psi_path,
        local_min_m,
        local_max_m,
        shifted_world_transform,
    );
    let snowblock_dz_m = compute_snowblock_skirt_ground_snap_dz_m(
        input.surface_sampler,
        &inst.node_name,
        &inst.psi_path,
        local_min_m,
        local_max_m,
        shifted_world_transform,
    );
    shoulder_dz_m + snap_dz_m + snowblock_dz_m + curb_bias_m
}

const BACKDROP_ROUTE_INTRUSION_MAX_ABOVE_M: f64 = 0.30;
const BACKDROP_ROUTE_CELL_M: f64 = 64.0;
const BACKDROP_ROUTE_MAX_GRID_CELLS: i64 = 256;

struct BackdropRouteIndex<'a> {
    route: &'a [RoutePoint],
    cells: HashMap<(i32, i32), Vec<usize>>,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    min_z: f64,
}

impl<'a> BackdropRouteIndex<'a> {
    fn build(route: &'a [RoutePoint]) -> Option<Self> {
        if route.is_empty() {
            return None;
        }
        let mut cells: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        let (mut min_x, mut min_y, mut min_z) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (idx, rp) in route.iter().enumerate() {
            let p = rp.pos;
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
            min_z = min_z.min(p.z);
            let cx = (p.x / BACKDROP_ROUTE_CELL_M).floor() as i32;
            let cy = (p.y / BACKDROP_ROUTE_CELL_M).floor() as i32;
            cells.entry((cx, cy)).or_default().push(idx);
        }
        Some(Self {
            route,
            cells,
            min_x,
            max_x,
            min_y,
            max_y,
            min_z,
        })
    }

    fn tri_intrudes(&self, a: DVec3, b: DVec3, c: DVec3, max_above_m: f64) -> bool {
        let tri_max_z = a.z.max(b.z).max(c.z);
        if tri_max_z <= self.min_z + max_above_m {
            return false;
        }
        let t_min_x = a.x.min(b.x).min(c.x);
        let t_max_x = a.x.max(b.x).max(c.x);
        let t_min_y = a.y.min(b.y).min(c.y);
        let t_max_y = a.y.max(b.y).max(c.y);
        if t_max_x < self.min_x
            || t_min_x > self.max_x
            || t_max_y < self.min_y
            || t_min_y > self.max_y
        {
            return false;
        }
        let e0 = b - a;
        let e1 = c - a;
        let denom = e0.x * e1.y - e1.x * e0.y;
        if denom.abs() <= 1e-6 {
            return false;
        }
        let inv = 1.0 / denom;
        let point_buried = |p: DVec3| -> bool {
            if p.x < t_min_x || p.x > t_max_x || p.y < t_min_y || p.y > t_max_y {
                return false;
            }
            let dx = p.x - a.x;
            let dy = p.y - a.y;
            let u = (dx * e1.y - e1.x * dy) * inv;
            let v = (e0.x * dy - dx * e0.y) * inv;
            if u >= -1e-4 && v >= -1e-4 && u + v <= 1.0 + 1e-4 {
                let tri_z = a.z + u * e0.z + v * e1.z;
                tri_z > p.z + max_above_m
            } else {
                false
            }
        };
        let cx0 = (t_min_x.max(self.min_x) / BACKDROP_ROUTE_CELL_M).floor() as i32;
        let cx1 = (t_max_x.min(self.max_x) / BACKDROP_ROUTE_CELL_M).floor() as i32;
        let cy0 = (t_min_y.max(self.min_y) / BACKDROP_ROUTE_CELL_M).floor() as i32;
        let cy1 = (t_max_y.min(self.max_y) / BACKDROP_ROUTE_CELL_M).floor() as i32;
        let span = (i64::from(cx1) - i64::from(cx0) + 1) * (i64::from(cy1) - i64::from(cy0) + 1);
        if span <= 0 || span > BACKDROP_ROUTE_MAX_GRID_CELLS {
            return self.route.iter().any(|rp| point_buried(rp.pos));
        }
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                if let Some(bucket) = self.cells.get(&(cx, cy))
                    && bucket.iter().any(|&i| point_buried(self.route[i].pos))
                {
                    return true;
                }
            }
        }
        false
    }
}

/// Returns `true` when any transformed LOD0 triangle of a horizon backdrop prop (`FAR_MOUNTAIN`,
/// `FAR_MESH`, etc.) rises more than `max_above_m` vertically above an active route point inside
/// its XY projection. Hollow-ring meshes whose outer AABB encloses the route with zero triangles
/// over it are preserved.
#[cfg(test)]
fn backdrop_prop_intrudes_route(
    local_tris: &[[[f32; 3]; 3]],
    world_transform: Mat4,
    route: &[RoutePoint],
    max_above_m: f64,
) -> bool {
    let Some(index) = BackdropRouteIndex::build(route) else {
        return false;
    };
    backdrop_prop_intrudes_route_indexed(local_tris, world_transform, &index, max_above_m)
}

fn backdrop_prop_intrudes_route_indexed(
    local_tris: &[[[f32; 3]; 3]],
    world_transform: Mat4,
    route_idx: &BackdropRouteIndex<'_>,
    max_above_m: f64,
) -> bool {
    let xf = world_transform.as_dmat4();
    local_tris.iter().any(|tri| {
        let a = xf.transform_point3(DVec3::new(
            f64::from(tri[0][0]),
            f64::from(tri[0][1]),
            f64::from(tri[0][2]),
        ));
        let b = xf.transform_point3(DVec3::new(
            f64::from(tri[1][0]),
            f64::from(tri[1][1]),
            f64::from(tri[1][2]),
        ));
        let c = xf.transform_point3(DVec3::new(
            f64::from(tri[2][0]),
            f64::from(tri[2][1]),
            f64::from(tri[2][2]),
        ));
        route_idx.tri_intrudes(a, b, c, max_above_m)
    })
}

fn collect_backdrop_local_tris(
    ir: &StageSourceIr,
    loaded: &[LoadedPropSections],
) -> HashMap<String, Vec<[[f32; 3]; 3]>> {
    let backdrop_psis: HashSet<&str> = ir
        .prop_instances
        .iter()
        .filter(|inst| {
            is_horizon_backdrop_token(&inst.node_name) || is_horizon_backdrop_token(&inst.psi_path)
        })
        .map(|inst| inst.psi_path.as_str())
        .collect();
    if backdrop_psis.is_empty() {
        return HashMap::new();
    }
    let mut out = HashMap::with_capacity(backdrop_psis.len());
    for item in loaded {
        if !backdrop_psis.contains(item.psi_path.as_str()) {
            continue;
        }
        let mut tris = Vec::new();
        for sec in &item.lod0 {
            let npos = sec.positions.len();
            for chunk in sec.indices.as_chunks::<3>().0 {
                let (i0, i1, i2) = (chunk[0] as usize, chunk[1] as usize, chunk[2] as usize);
                if i0 < npos && i1 < npos && i2 < npos {
                    tris.push([sec.positions[i0], sec.positions[i1], sec.positions[i2]]);
                }
            }
        }
        if !tris.is_empty() {
            out.insert(item.psi_path.clone(), tris);
        }
    }
    out
}

const MAX_FINISH_ARCH_ROUTE_OFFSET_M: f64 = 3.0;
const FINISH_ARCH_END_TANGENT_EXTEND_M: f64 = 60.0;

fn is_finish_or_wolf_arch_token(node_name: &str, psi_path: &str) -> bool {
    let hay = format!("{node_name} {psi_path}").to_ascii_uppercase();
    hay.contains("ARCH_MARKETING_WOLF") || hay.contains("ARCH_FINISH")
}

fn segment_dist_2d_with_optional_extension(
    pt: [f64; 2],
    a: [f64; 2],
    b: [f64; 2],
    extend_start_m: f64,
    extend_end_m: f64,
) -> f64 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let len_sq = vx * vx + vy * vy;
    if len_sq <= 1e-9 {
        return (pt[0] - a[0]).hypot(pt[1] - a[1]);
    }
    let len = len_sq.sqrt();
    let t_raw = ((pt[0] - a[0]) * vx + (pt[1] - a[1]) * vy) / len_sq;
    let t_min = -(extend_start_m / len);
    let t_max = 1.0 + extend_end_m / len;
    let t = t_raw.clamp(t_min, t_max);
    let px = a[0] + vx * t;
    let py = a[1] + vy * t;
    (pt[0] - px).hypot(pt[1] - py)
}

fn is_offroad_finish_or_wolf_arch(
    idx: usize,
    inst: &wrcg_formats::stage_extract::PlacedPropInstance,
    route: &[RoutePoint],
) -> bool {
    if route.len() < 2 || !is_finish_or_wolf_arch_token(&inst.node_name, &inst.psi_path) {
        return false;
    }
    let wp = inst.world_transform.transform_point3(Vec3::ZERO);
    let pt = [f64::from(wp.x), f64::from(wp.y)];
    let last_seg = route.len() - 2;
    let mut min_d = f64::INFINITY;
    for (i, w) in route.windows(2).enumerate() {
        let ext_start = if i == 0 {
            FINISH_ARCH_END_TANGENT_EXTEND_M
        } else {
            0.0
        };
        let ext_end = if i == last_seg {
            FINISH_ARCH_END_TANGENT_EXTEND_M
        } else {
            0.0
        };
        let d = segment_dist_2d_with_optional_extension(
            pt,
            [w[0].pos.x, w[0].pos.y],
            [w[1].pos.x, w[1].pos.y],
            ext_start,
            ext_end,
        );
        if d < min_d {
            min_d = d;
        }
    }
    if min_d > MAX_FINISH_ARCH_ROUTE_OFFSET_M {
        eprintln!(
            "[rust-exporter] dropped off-road finish/wolf arch {} ({}, idx={idx}, offset={min_d:.2} m)",
            inst.node_name, inst.psi_path
        );
        true
    } else {
        false
    }
}

fn is_prop_excluded_after_placement(
    idx: usize,
    inst: &wrcg_formats::stage_extract::PlacedPropInstance,
    dz_m: f32,
    route: &[RoutePoint],
    backdrop_route_idx: Option<&BackdropRouteIndex<'_>>,
    backdrop_tris: &HashMap<String, Vec<[[f32; 3]; 3]>>,
) -> bool {
    is_road_intruding_backdrop_prop(idx, inst, dz_m, backdrop_route_idx, backdrop_tris)
        || is_offroad_finish_or_wolf_arch(idx, inst, route)
}

fn is_road_intruding_backdrop_prop(
    idx: usize,
    inst: &wrcg_formats::stage_extract::PlacedPropInstance,
    dz_m: f32,
    backdrop_route_idx: Option<&BackdropRouteIndex<'_>>,
    backdrop_tris: &HashMap<String, Vec<[[f32; 3]; 3]>>,
) -> bool {
    if !is_horizon_backdrop_token(&inst.node_name) && !is_horizon_backdrop_token(&inst.psi_path) {
        return false;
    }
    let Some(route_idx) = backdrop_route_idx else {
        return false;
    };
    let Some(local_tris) = backdrop_tris.get(&inst.psi_path) else {
        return false;
    };
    let world_xf = if dz_m == 0.0 {
        inst.world_transform
    } else {
        Mat4::from_translation(Vec3::new(0.0, 0.0, dz_m)) * inst.world_transform
    };
    let intrudes = backdrop_prop_intrudes_route_indexed(
        local_tris,
        world_xf,
        route_idx,
        BACKDROP_ROUTE_INTRUSION_MAX_ABOVE_M,
    );
    if intrudes {
        eprintln!(
            "[rust-exporter] dropped road-intruding backdrop prop {} ({}, idx={idx})",
            inst.node_name, inst.psi_path
        );
    }
    intrudes
}

fn collect_prepared_prop_placements<'a>(
    input: &PropCookInput<'_>,
    cooked_meshes: &'a HashMap<String, CookedPropMeshInfo>,
    backdrop_tris: &HashMap<String, Vec<[[f32; 3]; 3]>>,
) -> PreparedPlacementsBatch<'a> {
    let (placed_indices, excluded) = gather_clearance_candidates(input, cooked_meshes);
    let mut clearance_excluded_indices = HashSet::with_capacity(excluded.len());
    for (idx, inst) in input.ir.prop_instances.iter().enumerate() {
        if is_excluded_unanimated_or_floating_prop(&inst.node_name, &inst.psi_path, None) {
            clearance_excluded_indices.insert(idx);
        }
    }
    let backdrop_route_idx = BackdropRouteIndex::build(input.route);
    let mut breakable_excluded_indices = HashSet::new();
    let mut prepared = Vec::with_capacity(placed_indices.len().saturating_sub(excluded.len()));
    let mut vis_props = Vec::with_capacity(placed_indices.len().saturating_sub(excluded.len()));
    let mut prop_obstacles = Vec::new();
    let mut dynamic_ground_points_wrcg = Vec::new();

    for (idx, key, mesh) in placed_indices {
        if excluded.contains(&key) {
            clearance_excluded_indices.insert(idx);
            continue;
        }
        let inst = &input.ir.prop_instances[idx];
        let mut trs = wrcg_transform_to_ue_trs(inst.world_transform, input.shift_m);
        let w_origin = inst.world_transform.transform_point3(Vec3::ZERO);
        let dz_m = compute_prop_placement_dz_m(
            input,
            inst,
            mesh.local_min_m,
            mesh.local_max_m,
            trs.scale[2],
            w_origin,
        );
        if dz_m != 0.0 {
            trs.location_cm[2] += f64::from(dz_m) * 100.0;
        }
        if is_prop_excluded_after_placement(
            idx,
            inst,
            dz_m,
            input.route,
            backdrop_route_idx.as_ref(),
            backdrop_tris,
        ) {
            clearance_excluded_indices.insert(idx);
            continue;
        }
        if let Some(obb) = build_prop_obstacle_obb(
            mesh,
            inst.world_transform,
            dz_m,
            &inst.psi_path,
            &inst.node_name,
        ) {
            prop_obstacles.push(obb);
        }
        let stem = Path::new(&inst.psi_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Prop")
            .to_string();
        let clean = sanitize_ue_asset_token(&stem);
        let w_origin_m = [w_origin.x, w_origin.y, w_origin.z + dz_m];
        let max_scale = trs.scale[0]
            .abs()
            .max(trs.scale[1].abs())
            .max(trs.scale[2].abs())
            .max(0.1);
        let breakable = classify_breakable_prop(
            &inst.node_name,
            &inst.psi_path,
            input.ir.is_prop_dynamic(inst),
        );
        if breakable.is_some() {
            breakable_excluded_indices.insert(idx);
            let ground_z =
                w_origin_m[2] + mesh.local_min_m[2].max(0.0) * (trs.scale[2].abs() as f32);
            dynamic_ground_points_wrcg.push([w_origin_m[0], w_origin_m[1], ground_z]);
        }
        vis_props.push(make_stage_visibility_prop(
            &clean, inst, mesh, w_origin_m, max_scale,
        ));
        prepared.push(PreparedPropPlacement {
            idx,
            mesh,
            trs,
            stem,
            clean,
            w_origin_m,
            breakable,
        });
    }
    PreparedPlacementsBatch {
        prepared,
        vis_props,
        clearance_excluded_indices,
        breakable_excluded_indices,
        prop_obstacles,
        dynamic_ground_points_wrcg,
    }
}

fn make_stage_visibility_prop(
    clean: &str,
    inst: &wrcg_formats::stage_extract::PlacedPropInstance,
    mesh: &CookedPropMeshInfo,
    w_origin_m: [f32; 3],
    max_scale: f64,
) -> StageVisibilityProp {
    StageVisibilityProp {
        stem: clean.to_string(),
        psi: inst.psi_path.clone(),
        size_m: mesh.lod0_max_dim_m * max_scale,
        world_pos_m: w_origin_m,
        existing_draw_m: inst.max_visible_distance.unwrap_or(0.0),
        far_lod_triangles: mesh.far_lod_triangles,
    }
}

fn place_filtered_prop_actors(
    input: &PropCookInput<'_>,
    pkgs: Option<&PkgCollection>,
    cooked_meshes: &HashMap<String, CookedPropMeshInfo>,
    backdrop_tris: &HashMap<String, Vec<[[f32; 3]; 3]>>,
    mat_cache: &mut PbrMaterialCache<'_>,
) -> Result<PlacedPropActors> {
    let batch = collect_prepared_prop_placements(input, cooked_meshes, backdrop_tris);
    let route_pts_m: Vec<[f32; 3]> = input
        .route
        .iter()
        .map(|rp| [rp.pos.x as f32, rp.pos.y as f32, rp.pos.z as f32])
        .collect();
    let draw_distances_cm = compute_stage_prop_draw_distances_cm(&batch.vis_props, &route_pts_m);

    let frozen_water_material = resolve_frozen_water_material(input, &batch, mat_cache)?;
    let tint_prefix = format!("MI_{}PropTint", input.stage_cfg.name);
    let water_prefix = format!("MI_{}Water", input.stage_cfg.name);
    let mut tinted_masked_cache: HashMap<String, Option<(String, String)>> = HashMap::new();
    let mut tinted_masked_baker = TintedMaskedBakeCtx {
        wrcg_fs: input.wrcg_fs,
        pkgs,
        env_dir: input.env_dir,
        env_ue_base: input.env_ue_base,
        cache: &mut tinted_masked_cache,
    };
    let mut override_ctx = PropMaterialOverrideCtx {
        water_prefix: &water_prefix,
        tint_prefix: &tint_prefix,
        tex_lookup: input.tex_lookup,
        is_snow_stage: input.stage_cfg.is_snow(),
        frozen_water_material: frozen_water_material.as_ref(),
        tinted_masked_baker: Some(&mut tinted_masked_baker),
    };
    let mut static_actors = Vec::with_capacity(batch.prepared.len());
    let mut physics_actors = Vec::with_capacity(batch.breakable_excluded_indices.len());

    for (item, &draw_cm) in batch.prepared.into_iter().zip(draw_distances_cm.iter()) {
        let inst = &input.ir.prop_instances[item.idx];
        let mut override_materials = Vec::new();
        apply_prop_actor_material_override(
            &mut override_materials,
            inst,
            item.mesh,
            &item.stem,
            &mut override_ctx,
            mat_cache,
        )?;
        let _ = item.w_origin_m;
        if let Some(brk) = item.breakable {
            physics_actors.push(build_breakable_physics_actor(
                &item,
                draw_cm,
                brk,
                override_materials,
            ));
        } else {
            static_actors.push(build_static_prop_actor(
                &item,
                inst,
                draw_cm,
                override_materials,
            ));
        }
    }

    Ok(PlacedPropActors {
        static_actors,
        physics_actors,
        clearance_excluded_indices: batch.clearance_excluded_indices,
        breakable_excluded_indices: batch.breakable_excluded_indices,
        prop_obstacles: batch.prop_obstacles,
        dynamic_ground_points_wrcg: batch.dynamic_ground_points_wrcg,
    })
}

fn resolve_frozen_water_material(
    input: &PropCookInput<'_>,
    batch: &PreparedPlacementsBatch<'_>,
    mat_cache: &mut PbrMaterialCache<'_>,
) -> Result<Option<(String, String)>> {
    let has_water_prop = batch
        .prepared
        .iter()
        .any(|item| input.ir.prop_instances[item.idx].is_water);
    if !input.stage_cfg.is_snow() || !has_water_prop {
        return Ok(None);
    }
    let cooked = cook_frozen_lake_prop_material(
        input.donors,
        input.env_dir,
        input.env_ue_base,
        &input.stage_cfg.name,
    )?;
    if cooked.is_some() {
        mat_cache.cloned_count += 1;
    }
    Ok(cooked)
}

fn build_breakable_physics_actor(
    item: &PreparedPropPlacement<'_>,
    draw_cm: f32,
    brk: BreakableSpec,
    override_materials: Vec<(String, String)>,
) -> PhysicsActorSpec {
    let actor_name = format!(
        "WrcgBreakable_{:05}_{}",
        item.idx,
        &item.clean[..item.clean.len().min(32)]
    );
    let mut spec = PhysicsActorSpec::new(actor_name, &item.mesh.pkg_path, &item.mesh.mesh_name);
    spec.location = item.trs.location_cm;
    spec.rotation = item.trs.rotation_deg;
    spec.scale = item.trs.scale;
    spec.max_draw_distance = draw_cm;
    spec.override_materials = override_materials;
    spec.mass_kg_override = Some(brk.mass_kg);
    spec.phys_material = Some((
        format!("{ACR_PHYSMAT_BASE}/{}", brk.physmat_name),
        brk.physmat_name.to_string(),
    ));
    spec.receives_decals = false;
    spec
}

fn build_static_prop_actor(
    item: &PreparedPropPlacement<'_>,
    inst: &wrcg_formats::stage_extract::PlacedPropInstance,
    draw_cm: f32,
    override_materials: Vec<(String, String)>,
) -> StaticMeshActorSpec {
    let actor_name = format!(
        "WrcgProp_{:05}_{}",
        item.idx,
        &item.clean[..item.clean.len().min(32)]
    );
    let mut spec = StaticMeshActorSpec::new(actor_name, &item.mesh.pkg_path, &item.mesh.mesh_name);
    spec.location = item.trs.location_cm;
    spec.rotation = item.trs.rotation_deg;
    spec.scale = item.trs.scale;
    spec.max_draw_distance = draw_cm;
    spec.no_collision = true;
    if should_disable_snowbank_shadow(&inst.node_name, &inst.psi_path, item.mesh.lod0_tris) {
        spec.cast_shadow = false;
    }
    spec.override_materials = override_materials;
    spec
}

/// Clear glossy blue-grey frozen lake ice roughness (`14 / 255 ≈ 0.055`), gently blending up to
/// `26` (`~0.102`) on frosted ice patches before feathering into soft matte snow (`165..=205`).
pub const FROZEN_LAKE_ROUGHNESS_U8: u8 = 14;
/// Maximum subtle frost-drift roughness (`26 / 255 ≈ 0.102`) on frozen lake ice patches.
pub const FROZEN_LAKE_FROST_ROUGHNESS_U8: u8 = 26;
/// High ice Fresnel specular (`0.72`) so sky and surrounding trees reflect crisply.
pub const FROZEN_LAKE_SPECULAR: f32 = 0.72;
/// Tileable procedural frozen-lake texture resolution (512×512 with broad quintic noise avoids
/// visible periodic stripes).
pub const FROZEN_LAKE_TEX_DIM: u32 = 512;

fn tileable_value_noise_quintic_2d(u: f32, v: f32, period: u32, seed: u32) -> f32 {
    let fx = u * period as f32;
    let fy = v * period as f32;
    let ix = fx.floor() as u32;
    let iy = fy.floor() as u32;
    let tx = fx - ix as f32;
    let ty = fy - iy as f32;
    let sx = tx * tx * tx * (tx * (tx * 6.0 - 15.0) + 10.0);
    let sy = ty * ty * ty * (ty * (ty * 6.0 - 15.0) + 10.0);
    let c00 = hash_lattice_2d(ix, iy, period, seed);
    let c10 = hash_lattice_2d(ix + 1, iy, period, seed);
    let c01 = hash_lattice_2d(ix, iy + 1, period, seed);
    let c11 = hash_lattice_2d(ix + 1, iy + 1, period, seed);
    let top = c00 + (c10 - c00) * sx;
    let bot = c01 + (c11 - c01) * sx;
    top + (bot - top) * sy
}

fn tileable_smooth_ice_noise_2d(u: f32, v: f32, seed: u32) -> f32 {
    // Non-harmonic broad periods (2, 3, 5) eliminate periodic bands and grid creases across wide lakes.
    let n0 = tileable_value_noise_quintic_2d(u, v, 2, seed);
    let n1 = tileable_value_noise_quintic_2d(u, v, 3, seed.wrapping_add(31));
    let n2 = tileable_value_noise_quintic_2d(u, v, 5, seed.wrapping_add(73));
    n0 * 0.55 + n1 * 0.30 + n2 * 0.15
}

fn tileable_isotropic_snow_drift_noise_2d(u: f32, v: f32) -> (f32, f32) {
    let warp_u = (tileable_smooth_ice_noise_2d(u, v, 0x5A01) - 0.5) * 0.14;
    let warp_v = (tileable_smooth_ice_noise_2d(u, v, 0x5A02) - 0.5) * 0.14;
    let wu = (u + warp_u).rem_euclid(1.0);
    let wv = (v + warp_v).rem_euclid(1.0);
    let d0 = tileable_value_noise_quintic_2d(wu, wv, 3, 0xD101);
    let d1 = tileable_value_noise_quintic_2d(wu, wv, 5, 0xD102);
    let breakup = tileable_value_noise_quintic_2d(wu, wv, 11, 0xD103);
    (d0 * 0.50 + d1 * 0.32 + breakup * 0.18, breakup)
}

/// Synthesize tileable frozen river/lake `(albedo_rgba8, orm_rgba8)` combining exposed dark
/// glassy blue-grey ice (`[72..=88, 102..=118, 124..=140]`, `ORM G in [14..=26]`) with isotropic
/// organic snow patches (`[196..=218, 212..=230, 224..=238]`, `ORM G in [165..=205]`) feathered
/// gently via wide smoothstep `(0.22, 0.86)` so no hard contour rim or stretched stripe forms.
#[must_use]
pub fn build_frozen_lake_albedo_and_orm_rgba8(dim: u32) -> (Vec<u8>, Vec<u8>) {
    let total = (dim * dim) as usize;
    let mut ice_field = Vec::with_capacity(total);
    let mut drift_field = Vec::with_capacity(total);
    let mut breakup_field = Vec::with_capacity(total);
    let mut min_ice = f32::INFINITY;
    let mut max_ice = f32::NEG_INFINITY;
    let mut min_drift = f32::INFINITY;
    let mut max_drift = f32::NEG_INFINITY;
    let inv = 1.0 / dim as f32;
    for y in 0..dim {
        let v = (y as f32 + 0.5) * inv;
        for x in 0..dim {
            let u = (x as f32 + 0.5) * inv;
            let raw_ice = tileable_smooth_ice_noise_2d(u, v, 0x1CE0);
            let (raw_drift, breakup) = tileable_isotropic_snow_drift_noise_2d(u, v);
            min_ice = min_ice.min(raw_ice);
            max_ice = max_ice.max(raw_ice);
            min_drift = min_drift.min(raw_drift);
            max_drift = max_drift.max(raw_drift);
            ice_field.push(raw_ice);
            drift_field.push(raw_drift);
            breakup_field.push(breakup);
        }
    }
    let ice_span = max_ice - min_ice;
    let drift_span = max_drift - min_drift;
    let mut albedo_rgba = Vec::with_capacity(total * 4);
    let mut orm_rgba = Vec::with_capacity(total * 4);
    let ice_rough_span = f32::from(FROZEN_LAKE_FROST_ROUGHNESS_U8 - FROZEN_LAKE_ROUGHNESS_U8);
    for ((raw_ice, raw_drift), breakup) in ice_field.into_iter().zip(drift_field).zip(breakup_field)
    {
        let t = if ice_span > 1e-6 {
            ((raw_ice - min_ice) / ice_span).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let norm_drift = if drift_span > 1e-6 {
            ((raw_drift - min_drift) / drift_span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let snow_mask = smoothstep_unit(0.22, 0.86, norm_drift);
        let delta = (t - 0.5) * 12.0;
        let ice_r = (78.0 + delta).clamp(72.0, 88.0);
        let ice_g = (108.0 + delta).clamp(102.0, 118.0);
        let ice_b = (130.0 + delta).clamp(124.0, 140.0);
        let ice_rough = (f32::from(FROZEN_LAKE_ROUGHNESS_U8) + t * ice_rough_span).clamp(
            f32::from(FROZEN_LAKE_ROUGHNESS_U8),
            f32::from(FROZEN_LAKE_FROST_ROUGHNESS_U8),
        );

        let f = breakup.clamp(0.0, 1.0);
        let snow_r = 196.0 + f * 22.0;
        let snow_g = 212.0 + f * 18.0;
        let snow_b = 224.0 + f * 14.0;
        let snow_rough = 165.0 + f * 40.0;

        let r = (ice_r + (snow_r - ice_r) * snow_mask)
            .round()
            .clamp(0.0, 255.0) as u8;
        let g = (ice_g + (snow_g - ice_g) * snow_mask)
            .round()
            .clamp(0.0, 255.0) as u8;
        let b = (ice_b + (snow_b - ice_b) * snow_mask)
            .round()
            .clamp(0.0, 255.0) as u8;
        let rough = (ice_rough + (snow_rough - ice_rough) * snow_mask)
            .round()
            .clamp(0.0, 255.0) as u8;
        albedo_rgba.extend_from_slice(&[r, g, b, 255]);
        orm_rgba.extend_from_slice(&[255, rough, 0, 255]);
    }
    (albedo_rgba, orm_rgba)
}

struct TintedMaskedBakeCtx<'a> {
    wrcg_fs: &'a WrcgFs,
    pkgs: Option<&'a PkgCollection>,
    env_dir: &'a Path,
    env_ue_base: &'a str,
    cache: &'a mut HashMap<String, Option<(String, String)>>,
}

struct PropMaterialOverrideCtx<'a> {
    water_prefix: &'a str,
    tint_prefix: &'a str,
    tex_lookup: &'a CookedTextureLookup,
    is_snow_stage: bool,
    frozen_water_material: Option<&'a (String, String)>,
    tinted_masked_baker: Option<&'a mut TintedMaskedBakeCtx<'a>>,
}

/// Bake a `GENERICTINTEDINSTANCE` masked-banner diffuse texture in linear space:
/// `lin_out = lin * (1 - alpha) + (lin * tint_lin) * alpha`, forcing output alpha to `255`
/// so both the tinted cloth banner (`alpha = 1`) and untinted metal posts (`alpha = 0`) render
/// opaque without losing posts to `MI_ChainlinkFenceANet` alpha-test cutout.
fn bake_tinted_masked_rgba8(rgba: &mut [u8], tint_lin: [f32; 3]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = f32::from(px[3]) / 255.0;
        for c in 0..3 {
            let lin = srgb_to_linear(f32::from(px[c]) / 255.0);
            let out_lin = lin * (1.0 - a) + (lin * tint_lin[c]) * a;
            px[c] = (linear_to_srgb(out_lin.clamp(0.0, 1.0)) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
        px[3] = 255;
    }
}

fn ensure_tinted_masked_diffuse_texture(
    diff_vp: &str,
    tint_lin: [f32; 4],
    baker: &mut TintedMaskedBakeCtx<'_>,
) -> Option<(String, String)> {
    let q = |c: f32| (c.clamp(0.0, 4.0) * 1000.0).round() as u32;
    let tint_tag = format!("{}_{}_{}", q(tint_lin[0]), q(tint_lin[1]), q(tint_lin[2]));
    let key = format!("{}|{tint_tag}", normalize_vpath_key(diff_vp));
    if let Some(hit) = baker.cache.get(&key) {
        return hit.clone();
    }
    let result = (|| {
        let raw = baker
            .wrcg_fs
            .read_bytes_with_pkg(diff_vp, baker.pkgs)
            .ok()?;
        let ptx = read_ptx(&raw).ok()?;
        let m0 = ptx.mips.first()?;
        let mut rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data).ok()?;
        bake_tinted_masked_rgba8(&mut rgba, [tint_lin[0], tint_lin[1], tint_lin[2]]);
        let mips = build_bc1_mip_chain(&rgba, m0.width, m0.height).ok()?;
        let stem = Path::new(diff_vp)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Banner");
        let clean: String = sanitize_ue_asset_token(stem).chars().take(32).collect();
        let obj_name = format!("T_{clean}_Tint_{tint_tag}");
        let pkg_path = format!("{}/Textures/TintedMasked/{obj_name}", baker.env_ue_base);
        let out_dir = baker.env_dir.join("Textures").join("TintedMasked");
        fs::create_dir_all(&out_dir).ok()?;
        Texture2DAsset::new(
            pkg_path.clone(),
            obj_name.clone(),
            PixelFormat::Dxt1,
            m0.width as i32,
            m0.height as i32,
            true,
            mips,
        )
        .write_to_files(&out_dir.join(format!("{obj_name}.uasset")))
        .ok()?;
        Some((pkg_path, obj_name))
    })();
    baker.cache.insert(key, result.clone());
    result
}

/// Emit a glossy reflective frozen blue-grey ice `M_Simple` MIC (zero liquid waves, zero
/// periodic stripes) for `inst.is_water` props on `is_snow` stages.
fn cook_frozen_lake_prop_material(
    donors: &DonorClonerPool,
    env_dir: &Path,
    env_ue_base: &str,
    stage_name: &str,
) -> Result<Option<(String, String)>> {
    if !donors.has_any() {
        return Ok(None);
    }
    let tex_dir = env_dir.join("Textures");
    fs::create_dir_all(&tex_dir)?;
    let dim = FROZEN_LAKE_TEX_DIM;
    let (albedo_rgba, orm_rgba) = build_frozen_lake_albedo_and_orm_rgba8(dim);
    let b_obj = format!("T_{stage_name}PropFrozenLakeB");
    let b_pkg = format!("{env_ue_base}/Textures/{b_obj}");
    Texture2DAsset::new(
        b_pkg.clone(),
        b_obj.clone(),
        PixelFormat::Dxt1,
        dim as i32,
        dim as i32,
        true,
        build_bc1_mip_chain(&albedo_rgba, dim, dim)?,
    )
    .with_never_stream(true)
    .write_to_files(&tex_dir.join(format!("{b_obj}.uasset")))?;

    let n_obj = format!("T_{stage_name}PropFrozenLakeN");
    let n_pkg = format!("{env_ue_base}/Textures/{n_obj}");
    Texture2DAsset::new(
        n_pkg.clone(),
        n_obj.clone(),
        PixelFormat::Bc5,
        16,
        16,
        false,
        build_flat_normal_bc5()?,
    )
    .with_never_stream(true)
    .write_to_files(&tex_dir.join(format!("{n_obj}.uasset")))?;

    let l_obj = format!("T_{stage_name}PropFrozenLakeL");
    let l_pkg = format!("{env_ue_base}/Textures/{l_obj}");
    Texture2DAsset::new(
        l_pkg.clone(),
        l_obj.clone(),
        PixelFormat::Dxt1,
        dim as i32,
        dim as i32,
        false,
        build_bc1_mip_chain(&orm_rgba, dim, dim)?,
    )
    .with_never_stream(true)
    .write_to_files(&tex_dir.join(format!("{l_obj}.uasset")))?;

    let mat_obj = format!("MI_{stage_name}PropFrozenLake");
    let mat_pkg = format!("{env_ue_base}/Props/Materials/{mat_obj}");
    let mat_uasset = env_dir
        .join("Props")
        .join("Materials")
        .join(format!("{mat_obj}.uasset"));
    let req = TextureCloneRequest {
        target_package_path: mat_pkg.clone(),
        target_object_name: mat_obj.clone(),
        diffuse: Some((b_pkg, b_obj)),
        normal: Some((n_pkg.clone(), n_obj.clone())),
        detail_normal: Some((n_pkg.clone(), n_obj.clone())),
        global_normal_texture: Some((n_pkg, n_obj)),
        orm: Some((l_pkg, l_obj)),
        tint_rgba: Some([1.0, 1.0, 1.0, 1.0]),
        global_color_intensity: Some(1.0),
        detail_normal_strength: Some(0.0),
        specular: Some(FROZEN_LAKE_SPECULAR),
        ..Default::default()
    };
    if !donors.clone_and_write(DonorArchetype::TintedOpaque, &req, &mat_uasset)? {
        return Ok(None);
    }
    Ok(Some((mat_pkg, mat_obj)))
}

fn apply_prop_actor_material_override(
    override_materials: &mut Vec<(String, String)>,
    inst: &wrcg_formats::stage_extract::PlacedPropInstance,
    mesh: &CookedPropMeshInfo,
    stem: &str,
    ctx: &mut PropMaterialOverrideCtx<'_>,
    mat_cache: &mut PbrMaterialCache<'_>,
) -> Result<()> {
    if inst.is_water {
        let pair = if ctx.is_snow_stage {
            ctx.frozen_water_material.cloned()
        } else {
            mat_cache.get_or_cook(&CachedMaterialSpec {
                archetype: DonorArchetype::Water,
                name_hint: stem,
                prefix: ctx.water_prefix,
                diffuse: None,
                normal: None,
                orm: None,
                emissive: None,
                emissive_color: None,
                tint_rgba: None,
                uv_tiling: None,
            })?
        };
        if let Some(pair) = pair {
            for _ in 0..mesh.material_slots.len().max(1) {
                override_materials.push(pair.clone());
            }
        }
    } else if let Some(tint) = inst.custom_color
        && is_non_neutral_tint(tint)
        && mesh.material_slots.iter().any(|s| s.is_tinted_instance)
    {
        let linear_tint = clamp_linear_custom_color_tint(tint);
        let mut replaced_any = false;
        for slot in &mesh.material_slots {
            if slot.is_tinted_instance
                && let Some(ref base_mat) = slot.base_material
            {
                let base_archetype = classify_donor_archetype(MaterialArchetypeHints {
                    name_hint: &format!("{} {}", base_mat.shader, base_mat.source_path),
                    material_class: Some(base_mat.class),
                    is_decal: false,
                    is_alpha_tested: base_mat.alpha_tested || base_mat.two_sided,
                    is_snow_stage: ctx.is_snow_stage,
                });
                let baked_masked_diff = if base_archetype == DonorArchetype::MaskedTwoSided
                    && let Some(diff_vp) = base_mat.diffuse_map.as_deref()
                    && let Some(ref mut baker) = ctx.tinted_masked_baker
                {
                    ensure_tinted_masked_diffuse_texture(diff_vp, linear_tint, baker)
                } else {
                    None
                };
                let cooked_pair = if let Some((ref b_pkg, ref b_obj)) = baked_masked_diff {
                    cook_extracted_pbr_material_with_options(
                        mat_cache,
                        ctx.tex_lookup,
                        base_mat,
                        &MaterialCookOptions {
                            prefix: ctx.tint_prefix,
                            is_snow_stage: ctx.is_snow_stage,
                            force_decal: false,
                            tint_override: None,
                            archetype_override: Some(DonorArchetype::Opaque),
                            diffuse_override: Some((b_pkg.as_str(), b_obj.as_str())),
                            normal_override: None,
                            orm_override: None,
                        },
                    )?
                } else {
                    cook_extracted_pbr_material(
                        mat_cache,
                        ctx.tex_lookup,
                        base_mat,
                        ctx.tint_prefix,
                        ctx.is_snow_stage,
                        false,
                        Some(linear_tint),
                    )?
                };
                if let Some(pair) = cooked_pair {
                    override_materials.push(pair);
                    replaced_any = true;
                } else {
                    override_materials.push(slot.material_object_path.clone());
                }
            } else {
                override_materials.push(slot.material_object_path.clone());
            }
        }
        if !replaced_any {
            override_materials.clear();
        }
    }
    Ok(())
}

/// Build `8 m`-grid Chaos ground-support slabs oriented to the local terrain/road surface normal,
/// with top faces sunk `-1.5 cm` below `z_surface_cm` so fallen `BC_PhysicsActor_C` props settle
/// smoothly without ever falling through Kunos DM-only ground.
#[must_use]
pub(crate) fn build_chaos_support_slabs(
    dynamic_points_wrcg: &[[f32; 3]],
    surface_sampler: Option<&TerrainSurfaceSampler>,
    shift_m: [f32; 3],
) -> Vec<ChaosSupportSlab> {
    if dynamic_points_wrcg.is_empty() {
        return Vec::new();
    }
    let mut cells: BTreeMap<(i32, i32), (f64, usize)> = BTreeMap::new();
    for p in dynamic_points_wrcg {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        let cx = (f64::from(p[0]) / CHAOS_SUPPORT_CELL_M).floor() as i32;
        let cy = (f64::from(p[1]) / CHAOS_SUPPORT_CELL_M).floor() as i32;
        let entry = cells.entry((cx, cy)).or_insert((0.0, 0));
        entry.0 += f64::from(p[2]);
        entry.1 += 1;
    }

    let half_thickness_cm = f64::from(CHAOS_SUPPORT_SLAB_SIZE_CM[2]) * 0.5;
    let mut slabs = Vec::with_capacity(cells.len());
    for ((cx, cy), (sum_z, cnt)) in cells {
        let wx_m = (f64::from(cx) + 0.5) * CHAOS_SUPPORT_CELL_M;
        let wy_m = (f64::from(cy) + 0.5) * CHAOS_SUPPORT_CELL_M;
        let fallback_z_m = sum_z / (cnt.max(1) as f64);
        let (wz_m, n_ue) = sample_support_surface_and_normal_ue(
            surface_sampler,
            wx_m as f32,
            wy_m as f32,
            fallback_z_m as f32,
        );
        let ref_axis = if n_ue.x.abs() < 0.9 {
            DVec3::X
        } else {
            DVec3::Y
        };
        let u = (ref_axis - n_ue * ref_axis.dot(n_ue)).normalize_or(DVec3::X);
        let v = n_ue.cross(u).normalize_or(DVec3::Y);
        let rotation_deg = extract_ue_rotator_deg(u, v, n_ue);
        let surf_ue = DVec3::new(
            (wx_m - f64::from(shift_m[0])) * 100.0,
            -(wy_m - f64::from(shift_m[1])) * 100.0,
            (f64::from(wz_m) - f64::from(shift_m[2])) * 100.0,
        );
        let center = surf_ue - n_ue * (half_thickness_cm + CHAOS_SUPPORT_TOP_SINK_CM);
        slabs.push(ChaosSupportSlab {
            center_cm: center.to_array(),
            rotation_deg,
            size_cm: CHAOS_SUPPORT_SLAB_SIZE_CM,
        });
    }
    slabs
}

fn sample_support_surface_and_normal_ue(
    sampler: Option<&TerrainSurfaceSampler>,
    wx_m: f32,
    wy_m: f32,
    fallback_z_m: f32,
) -> (f32, DVec3) {
    let Some(s) = sampler else {
        return (fallback_z_m, DVec3::Z);
    };
    let zc = s.sample_z(wx_m, wy_m).unwrap_or(fallback_z_m);
    let step = 1.0f32;
    let zx_p = s.sample_z(wx_m + step, wy_m).unwrap_or(zc);
    let zx_m = s.sample_z(wx_m - step, wy_m).unwrap_or(zc);
    let zy_p = s.sample_z(wx_m, wy_m + step).unwrap_or(zc);
    let zy_m = s.sample_z(wx_m, wy_m - step).unwrap_or(zc);
    let dzdx = f64::from(zx_p - zx_m) / f64::from(2.0 * step);
    let dzdy = f64::from(zy_p - zy_m) / f64::from(2.0 * step);
    // WRCG normal `(-dzdx, -dzdy, 1)` -> UE5 Y-negated `(-dzdx, +dzdy, 1)`.
    let n_ue = DVec3::new(-dzdx, dzdy, 1.0).normalize_or(DVec3::Z);
    (zc, n_ue)
}

type SupportActorRef = (String, String, String);

fn emit_chaos_support_actor(
    input: &PropCookInput<'_>,
    dynamic_points_wrcg: &[[f32; 3]],
) -> Result<(Option<SupportActorRef>, usize)> {
    let slabs =
        build_chaos_support_slabs(dynamic_points_wrcg, input.surface_sampler, input.shift_m);
    if slabs.is_empty() {
        return Ok((None, 0));
    }
    let support_dir = input.env_dir.join("PhysicsSupport");
    fs::create_dir_all(&support_dir)?;
    let mesh_name = format!("SM_{}PhysicsSupport", input.stage_cfg.name);
    let pkg_path = format!("{}/PhysicsSupport/{mesh_name}", input.env_ue_base);
    let sm = build_chaos_support_slabs_mesh(&pkg_path, &mesh_name, &slabs)?;
    sm.write_to_files(&support_dir.join(format!("{mesh_name}.uasset")))?;
    let actor_name = format!("WrcgPhysicsSupport_{}", input.stage_cfg.name);
    Ok((Some((actor_name, pkg_path, mesh_name)), slabs.len()))
}

fn is_non_neutral_tint(rgba: [f32; 4]) -> bool {
    let finite = rgba[0].is_finite() && rgba[1].is_finite() && rgba[2].is_finite();
    let non_black = rgba[0] + rgba[1] + rgba[2] > 0.005;
    let non_white = (rgba[0] - 1.0).abs() > 0.02
        || (rgba[1] - 1.0).abs() > 0.02
        || (rgba[2] - 1.0).abs() > 0.02;
    finite && non_black && non_white
}

struct DecalCookContext<'a> {
    props_dir: &'a Path,
    env_dir: &'a Path,
    env_ue_base: &'a str,
    stage_name: &'a str,
    is_snow: bool,
    is_wet: bool,
    is_gravel_or_dirt: bool,
    terrain_mean_linear_rgb: Option<[f32; 3]>,
    shift_m: [f32; 3],
    fallback_mat: (&'a str, &'a str),
    shoulder_conformer: Option<&'a RoadShoulderConformer>,
    tarmac_section1_tris: &'a [WorldTri],
    wrcg_fs: &'a WrcgFs,
    pkgs: Option<&'a PkgCollection>,
}

/// Default decal projection depth cap in meters (`half_depth_cm <= 20.0 cm`) for vertical or
/// shallow decals.
const DECAL_MIN_DEPTH_M: f64 = 0.4;
/// Minimum half-depth (cm) for near-horizontal road decals with authored `scale.z > 0.4 m`.
const DECAL_RAMP_MIN_HALF_DEPTH_CM: f64 = 18.0;
/// Maximum half-depth (cm) for near-horizontal road decals so sloped ramps (e.g. `nz_09`) keep
/// receiving skid projections while props/walls remain protected by `receives_decals = false`.
const DECAL_RAMP_MAX_HALF_DEPTH_CM: f64 = 110.0;
/// Minimum `|d_x.z|` cosine for a decal to qualify as a near-horizontal road projection.
const DECAL_NEAR_HORIZONTAL_MIN_ABS_Z: f64 = 0.65;
/// Maximum cropped decal atlas output dimension (keeps per-cell crops compact & fast to cook).
const MAX_DECAL_CROP_DIM: u32 = 512;
/// Maximum edge dimension for decal-specific lifted ORM textures.
const MAX_DECAL_ORM_DIM: u32 = 1024;
/// Maximum edge dimension for decal-specific softened normal textures.
const MAX_DECAL_NORMAL_DIM: u32 = 2048;
/// Smooth AO floor lifted into decal `_IOR` textures so micro-AO cavities never crush to black.
const DECAL_AO_FLOOR_U8: u8 = 165;
/// Remaining AO headroom above [`DECAL_AO_FLOOR_U8`] (`255 - 165 = 90`).
const DECAL_AO_SPAN_U32: u32 = 255 - DECAL_AO_FLOOR_U8 as u32;
/// Tangent-space `|dxy|` threshold (8-bit pixels around `128`) identifying extreme decal normals.
const DECAL_EXTREME_NORMAL_DXY: f32 = 26.0;
/// Softening multiplier applied to extreme decal normal maps (`|dxy| > 26`).
const DECAL_EXTREME_NORMAL_SCALE: f32 = 0.35;
/// Minimum fraction of extreme-gradient pixels (`5%`) before softening a decal normal map.
const DECAL_EXTREME_NORMAL_MIN_FRAC_DENOM: usize = 20;
/// Tolerated overhang (m) for asphalt/gravel decals beyond raw `.PRM` road ribbons.
const ASPHALT_DECAL_OVERHANG_TOL_M: f32 = 0.35;
/// Tight tolerated overhang (m) when clamping tarmac asphalt blemish/patch decals onto trimmed
/// `Section 1` (`M_Simple`) asphalt, allowing `<= 18 cm` curb-hugging decals to keep their shape
/// while still trimming larger overhangs off `65 cm` `s1` shoulders.
const TARMAC_SECTION1_DECAL_OVERHANG_TOL_M: f32 = 0.18;
/// Minimum clamped half-extent (m) when trimming an overhanging asphalt blemish decal onto tarmac.
const ASPHALT_DECAL_MIN_HALF_EXTENT_M: f32 = 0.25;
/// Opacity multiplier softening harsh dark `DirtTracks` / gravel decals on dusty gravel stages.
const GRAVEL_DIRT_TRACK_ALPHA_SCALE: f32 = 0.75;
/// Chroma blend weight pulling neutral dark gravel decals toward the stage `.PWS` mean terrain RGB.
const GRAVEL_DECAL_CHROMA_BLEND: f32 = 0.45;
/// Mean alpha-weighted sRGB threshold below which dark gravel decals receive a modest lift.
const GRAVEL_DECAL_DARK_SRGB_THRESHOLD: f32 = 114.0;
/// Target sRGB luminance for lifted ultra-dark gravel decals (e.g. dry puddles, gravel potholes).
const GRAVEL_DECAL_DARK_TARGET_SRGB: f32 = 130.0;
/// Linear gain cap keeping lifted ultra-dark gravel decals grounded and natural.
const GRAVEL_DECAL_MAX_GAIN: f32 = 2.50;
/// Maximum RGB saturation `(max - min) / max` for a `.PLM` decal tint to count as a
/// neutral/dusty darkening multiplier rather than an intentionally colored painted marking.
const NEUTRAL_DARKENING_DECAL_MAX_SAT: f32 = 0.25;
/// Maximum linear RGB channel allowed for a scaled `.PLM` neutral/dusty darkening decal tint
/// (`0.75 * 2.0 = 1.50` plus smooth `0.75..0.95` headroom).
const NEUTRAL_DARKENING_DECAL_MAX_VALUE: f32 = 1.60;
/// Effective diffuse linear luminance (`mean_lin * base_luma`) below which tarmac
/// pothole/crack/patch decals lift gently (pale-grey crack textures with raw `mean_lin >= 0.09`
/// stay unlifted so intentionally darkened `.PLM` cracks never invert chalky).
const TARMAC_DAMAGE_DARK_LINEAR_THRESHOLD: f32 = 0.09;
/// Target linear luminance for lifted dark tarmac pothole/crack/patch decals (matching WRCG).
const TARMAC_DAMAGE_TARGET_LINEAR: f32 = 0.170;
/// Maximum lift multiplier applied to dark tarmac pothole/crack/patch decals.
const TARMAC_DAMAGE_MAX_GAIN: f32 = 2.50;
/// Raw diffuse mean linear luminance above which `SNOW_TIRE_TRACE`/`TIREPRINT` decals on
/// non-snow stages are toned down to subtle dusty rubber marks.
const WHITE_TIREPRINT_LINEAR_THRESHOLD: f32 = 0.50;
/// Tone-down multiplier applied to chalk-white tireprint decals on non-snow stages.
const WHITE_TIREPRINT_SCALE: f32 = 0.35;
/// Minimum mean sRGB luminance for a tarmac sand tireprint decal to be linearized/toned down
/// instead of passing raw `.PLM` values through as bleached cream.
const SAND_TIREPRINT_MIN_SRGB: f32 = 90.0;
/// Fallback linear multiplier when a bright sand tireprint decal carries no `.PLM` color tint.
const SAND_TIREPRINT_NEUTRAL_SCALE: f32 = 0.40;
/// Maximum effective linear luminance (`mean_lin * luma(tint)`) for bright sand tireprints on
/// tarmac so they match earthy mud instead of glaring cream.
const SAND_TIREPRINT_MAX_EFFECTIVE_LINEAR: f32 = 0.055;
/// Alpha threshold (8-bit) below which faint pale-tan fog bleed is stripped from sand tireprint
/// decals so `ApplyDBuffer_Custom` leaves bare terrain untouched outside tread grooves.
const SAND_TIREPRINT_DEHAZE_ALPHA_CUTOFF_U8: u8 = 38;
/// Alpha attenuation applied to surviving tread pixels (`[38..=255] -> [0..=255]`) on dehazed
/// sand tireprint decals, baked into pixels because `M_MasterDecals` has no `DecalColor` input.
const SAND_TIREPRINT_DEHAZE_ALPHA_SCALE: f32 = 0.65;
/// RGB darkening multiplier applied to dehazed sand tireprint decals to render grounded damp mud.
const SAND_TIREPRINT_DEHAZE_RGB_SCALE: f32 = 0.68;
/// Minimum UE5 `SortOrder` for painted road-line decals so they draw above pothole and patch decals.
const ROAD_LINE_MIN_SORT_ORDER: i32 = 10;
/// Maximum UE5 `SortOrder` for asphalt road-patch decals so tire tracks (`15`) and road lines
/// (`>= 10`) always draw cleanly on top without `SortOrder = 15` ties.
const ROAD_PATCH_MAX_SORT_ORDER: i32 = 9;
/// Maximum UE5 `SortOrder` for pothole decals so they stay beneath painted lane markings.
const POTHOLE_MAX_SORT_ORDER: i32 = 0;
/// Surface-matched `Specular` override on dry-tarmac `M_MasterDecals` clones (`M_MasterDecals`
/// defaults to `0.50`; `0.34` restores `SkyLight` IBL parity without grazing glare).
const DRY_TARMAC_DECAL_SPECULAR: f32 = 0.34;
/// Minimum roughness floor on dry-tarmac `M_MasterDecals` clones (keeps dry decals matte enough
/// to avoid glossy glare while restoring `SkyLight` specular parity).
const DRY_TARMAC_DECAL_ROUGHNESS_MIN: f32 = 0.72;
/// Maximum roughness on dry-tarmac `M_MasterDecals` clones (avoids clamping to dead-flat `1.0`).
const DRY_TARMAC_DECAL_ROUGHNESS_MAX: f32 = 0.96;
/// Matte `Specular` override on dry gravel/dirt/snow `M_MasterDecals` clones.
const DRY_GRAVEL_DECAL_SPECULAR: f32 = 0.24;
/// Minimum roughness floor on dry gravel/dirt/snow `M_MasterDecals` clones.
const DRY_GRAVEL_DECAL_ROUGHNESS_MIN: f32 = 0.76;
/// Maximum roughness on dry gravel/dirt/snow `M_MasterDecals` clones.
const DRY_GRAVEL_DECAL_ROUGHNESS_MAX: f32 = 0.98;
/// Linear ORM green-channel roughness for dry-stage puddle decals (`214/255 = 0.839`, dielectric).
const DRY_PUDDLE_ROUGHNESS_U8: u8 = 214;
/// Linear ORM green-channel roughness for wet-stage puddle decals (`26/255 = 0.10`, dielectric).
const WET_PUDDLE_ROUGHNESS_U8: u8 = 26;

/// Returns `true` when stage weather metadata explicitly selects rain/wet conditions.
#[must_use]
pub(crate) fn is_wet_stage(cfg: &StageBuildConfig) -> bool {
    const WET_TOKENS: &[&str] = &["RAIN", "WET", "STORM", "SHOWER", "DOWNPOUR"];
    [
        cfg.weather_row.as_deref(),
        cfg.weather_distribution.as_deref(),
    ]
    .into_iter()
    .flatten()
    .any(|s| {
        let up = s.to_ascii_uppercase();
        WET_TOKENS.iter().any(|tok| up.contains(tok))
    })
}

/// Linear ORM RGBA pixel (`R=AO`, `G=Roughness`, `B=Metallic`) for puddle decals.
/// Dry stages stay matte (`G=214`, `B=0`) to avoid grazing sun glare on dry puddles.
#[must_use]
pub(crate) fn puddle_orm_rgba_pixel(is_wet: bool) -> [u8; 4] {
    let roughness = if is_wet {
        WET_PUDDLE_ROUGHNESS_U8
    } else {
        DRY_PUDDLE_ROUGHNESS_U8
    };
    [255, roughness, 0, 255]
}

/// Resolve the `M_MasterDecals` `BaseColorMultiply` tint override from a `.PLM` decal tint,
/// returning `None` for neutral white tints so materials stay shared.
#[must_use]
pub(crate) fn decal_material_tint_override(tint_rgba: [f32; 4]) -> Option<[f32; 4]> {
    let tint = effective_decal_color_rgba(tint_rgba);
    is_non_neutral_tint(tint).then_some([tint[0], tint[1], tint[2], 1.0])
}

/// Returns `true` when an effective decal tint is a low-saturation neutral/dusty darkening
/// multiplier (such as WRCG `.PLM` gravel tireprint/pothole tints scaled by `2x` up to `~1.5`)
/// rather than an intentionally colored painted decal (red/blue/yellow/orange sponsor markings).
#[must_use]
pub(crate) fn is_neutral_darkening_decal_tint(tint_rgba: [f32; 4]) -> bool {
    if !tint_rgba[..3].iter().all(|c| c.is_finite()) {
        return false;
    }
    let max_c = tint_rgba[0].max(tint_rgba[1]).max(tint_rgba[2]);
    let min_c = tint_rgba[0].min(tint_rgba[1]).min(tint_rgba[2]);
    if max_c <= 0.05 || max_c > NEUTRAL_DARKENING_DECAL_MAX_VALUE {
        return false;
    }
    (max_c - min_c) / max_c <= NEUTRAL_DARKENING_DECAL_MAX_SAT
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecalTintCategory {
    Standard,
    DarkGravel,
    TarmacBrightSandTireprint,
    TarmacAsphaltDamage,
    TarmacAsphaltCrack,
    NonSnowWhiteTireprint,
}

/// Resolve the effective `M_MasterDecals` `BaseColorMultiply` override for a placed decal.
///
/// - [`DecalTintCategory::DarkGravel`]: dark gravel decals on gravel/dirt stages are harmonized
///   toward the stage's `.PWS` mean terrain warmth & luma whenever the effective tint is neutral
///   white or a low-saturation neutral/dusty darkening multiplier (`sat <= 0.25`).
/// - [`DecalTintCategory::TarmacBrightSandTireprint`]: bright sand tireprint decals
///   (`mean_srgb >= 90.0`, e.g. `T_SAND_TIRE_PRINT_TURN_DIFF`) on tarmac convert raw `.PLM` tint
///   channels from sRGB to linear (or scale neutral white by `0.40x`) and cap effective linear
///   luminance at `0.055` so they render as warm earthy mud instead of bleached cream.
/// - [`DecalTintCategory::TarmacAsphaltDamage`]: very dark pothole/patch/soil-tire decals
///   (effective linear luma `mean_lin * base_luma < 0.09`, measured via `m0` opaque median so
///   box-averaged mips do not hide dark rubble) on tarmac stages lift gently toward `~0.170` (gain
///   capped at `2.50x`) so broken asphalt renders soft mid-grey like WRCG instead of black.
/// - [`DecalTintCategory::TarmacAsphaltCrack`]: same lift curve as
///   [`DecalTintCategory::TarmacAsphaltDamage`], except pale-grey crack line textures with raw
///   `mean_lin >= 0.09` stay unlifted so intentionally darkened `.PLM` cracks (e.g. `pt_ss4`,
///   `nz_ss2`) remain dark crevices instead of inverting chalky.
/// - [`DecalTintCategory::NonSnowWhiteTireprint`]: chalk-white `SNOW_TIRE_TRACE`/`TIREPRINT`
///   decals (raw diffuse mean linear luma `> 0.50`) on non-snow stages tone down by `0.35x` so
///   they read as subtle dusty rubber marks instead of white snow scrapes.
#[must_use]
pub(crate) fn resolve_decal_material_tint(
    raw_tint_rgba: [f32; 4],
    category: DecalTintCategory,
    terrain_mean_linear_rgb: Option<[f32; 3]>,
    decal_mean_srgb: impl FnOnce() -> Option<f32>,
) -> Option<[f32; 4]> {
    let base_tint = decal_material_tint_override(raw_tint_rgba);
    if category == DecalTintCategory::TarmacBrightSandTireprint {
        let Some(mean_srgb) = decal_mean_srgb().filter(|s| s.is_finite() && *s > 5.0) else {
            return base_tint;
        };
        if mean_srgb < SAND_TIREPRINT_MIN_SRGB {
            return base_tint;
        }
        let mut toned = match base_tint {
            Some(t) => [
                srgb_to_linear(t[0].clamp(0.0, 1.0)),
                srgb_to_linear(t[1].clamp(0.0, 1.0)),
                srgb_to_linear(t[2].clamp(0.0, 1.0)),
                1.0,
            ],
            None => [
                SAND_TIREPRINT_NEUTRAL_SCALE,
                SAND_TIREPRINT_NEUTRAL_SCALE,
                SAND_TIREPRINT_NEUTRAL_SCALE,
                1.0,
            ],
        };
        let mean_lin = srgb_to_linear((mean_srgb / 255.0).clamp(0.0, 1.0));
        let toned_luma = 0.2126 * toned[0] + 0.7152 * toned[1] + 0.0722 * toned[2];
        let eff_lin = mean_lin * toned_luma;
        if eff_lin > SAND_TIREPRINT_MAX_EFFECTIVE_LINEAR {
            let scale = SAND_TIREPRINT_MAX_EFFECTIVE_LINEAR / eff_lin;
            toned[0] *= scale;
            toned[1] *= scale;
            toned[2] *= scale;
        }
        return is_non_neutral_tint(toned).then_some(toned);
    }
    if !base_tint.is_none_or(is_neutral_darkening_decal_tint) {
        return base_tint;
    }
    match category {
        DecalTintCategory::Standard | DecalTintCategory::TarmacBrightSandTireprint => base_tint,
        DecalTintCategory::DarkGravel => {
            if let Some(mean_rgb) = terrain_mean_linear_rgb
                && let Some(harmonized) = gravel_decal_harmonized_tint(mean_rgb, decal_mean_srgb())
            {
                return Some(harmonized);
            }
            base_tint
        }
        DecalTintCategory::TarmacAsphaltDamage | DecalTintCategory::TarmacAsphaltCrack => {
            let Some(mean_srgb) = decal_mean_srgb().filter(|s| s.is_finite() && *s > 5.0) else {
                return base_tint;
            };
            let mean_lin = srgb_to_linear((mean_srgb / 255.0).clamp(0.0, 1.0));
            let base = base_tint.unwrap_or([1.0, 1.0, 1.0, 1.0]);
            let base_luma = (0.2126 * base[0] + 0.7152 * base[1] + 0.0722 * base[2]).max(1e-4);
            let eff_lin = mean_lin * base_luma;
            let is_crack = matches!(category, DecalTintCategory::TarmacAsphaltCrack);
            if eff_lin >= TARMAC_DAMAGE_DARK_LINEAR_THRESHOLD
                || (is_crack && mean_lin >= TARMAC_DAMAGE_DARK_LINEAR_THRESHOLD)
                || eff_lin <= 1e-5
            {
                return base_tint;
            }
            let target_lin = terrain_mean_linear_rgb
                .filter(|rgb| rgb.iter().all(|c| c.is_finite()))
                .map_or(TARMAC_DAMAGE_TARGET_LINEAR, |road_rgb| {
                    let road_luma = 0.2126 * road_rgb[0].max(0.0)
                        + 0.7152 * road_rgb[1].max(0.0)
                        + 0.0722 * road_rgb[2].max(0.0);
                    (road_luma * 1.18).clamp(0.045, TARMAC_DAMAGE_TARGET_LINEAR)
                });
            let lift = (target_lin / eff_lin).clamp(1.0, TARMAC_DAMAGE_MAX_GAIN);
            if lift <= 1.001 {
                return base_tint;
            }
            let lifted = [base[0] * lift, base[1] * lift, base[2] * lift, 1.0];
            is_non_neutral_tint(lifted).then_some(lifted)
        }
        DecalTintCategory::NonSnowWhiteTireprint => {
            if raw_tint_rgba[..3].iter().all(|c| c.is_finite())
                && raw_tint_rgba[0] + raw_tint_rgba[1] + raw_tint_rgba[2] <= 0.005
            {
                return Some([0.04, 0.04, 0.04, 1.0]);
            }
            let Some(mean_srgb) = decal_mean_srgb().filter(|s| s.is_finite() && *s > 5.0) else {
                return base_tint;
            };
            let mean_lin = srgb_to_linear((mean_srgb / 255.0).clamp(0.0, 1.0));
            if mean_lin <= WHITE_TIREPRINT_LINEAR_THRESHOLD {
                return base_tint;
            }
            let base = base_tint.unwrap_or([1.0, 1.0, 1.0, 1.0]);
            let toned = [
                base[0] * WHITE_TIREPRINT_SCALE,
                base[1] * WHITE_TIREPRINT_SCALE,
                base[2] * WHITE_TIREPRINT_SCALE,
                1.0,
            ];
            is_non_neutral_tint(toned).then_some(toned)
        }
    }
}

fn is_gravel_or_dirt_stage(cfg: &StageBuildConfig) -> bool {
    cfg.acr_surface.as_deref().is_some_and(|s| {
        let up = s.to_ascii_uppercase();
        up.contains("GRAVEL")
            || up.contains("DIRT")
            || up.contains("SAND")
            || up.contains("MUD")
            || up.contains("EARTH")
    })
}

/// Returns `true` when `[uv_min, uv_max]` selects a strict sub-rect of a decal texture atlas.
#[must_use]
pub(crate) fn has_decal_uv_subrect(uv_min: [f32; 2], uv_max: [f32; 2]) -> bool {
    let finite = uv_min.iter().chain(uv_max.iter()).all(|v| v.is_finite());
    if !finite {
        return false;
    }
    let du = uv_max[0] - uv_min[0];
    let dv = uv_max[1] - uv_min[1];
    if du <= 1e-3 || dv <= 1e-3 {
        return false;
    }
    let is_full = uv_min[0].abs() < 1e-3
        && uv_min[1].abs() < 1e-3
        && (du - 1.0).abs() < 1e-3
        && (dv - 1.0).abs() < 1e-3;
    !is_full && (du < 0.999 || dv < 0.999)
}

fn quantize_uv_milli(v: f32) -> i32 {
    (v.clamp(-16.0, 16.0) * 1000.0).round() as i32
}

#[must_use]
fn decal_atlas_crop_key(diff_vp: &str, uv_min: [f32; 2], uv_max: [f32; 2]) -> String {
    format!(
        "{}|u{}..{}_v{}..{}",
        normalize_vpath_key(diff_vp),
        quantize_uv_milli(uv_min[0]),
        quantize_uv_milli(uv_max[0]),
        quantize_uv_milli(uv_min[1]),
        quantize_uv_milli(uv_max[1]),
    )
}

fn is_dark_dirt_track_decal(source_path: &str) -> bool {
    let up = source_path.to_ascii_uppercase();
    up.contains("DIRTTRACKS")
        || up.contains("DIRT_TRACKS")
        || up.contains("DIRT_TRACK")
        || up.contains("TIREPRINTS")
        || up.contains("TIRE_PRINTS")
        || up.contains("GRAVEL_PUDDLE_DECALS_DRY")
        || up.contains("GRAVELPOTHOLE")
        || up.contains("GRAVEL_POTHOLE")
        || up.contains("DE_GRAVEL_TURN_CLEAR")
}

fn decal_matches_dark_gravel(decal: &PlacedDecalInstance) -> bool {
    is_dark_dirt_track_decal(&decal.material.source_path)
        || decal
            .material
            .diffuse_map
            .as_deref()
            .is_some_and(is_dark_dirt_track_decal)
}

fn is_crack_decal(source_path: &str) -> bool {
    source_path.to_ascii_uppercase().contains("CRACK")
}

fn decal_matches_crack(decal: &PlacedDecalInstance) -> bool {
    is_crack_decal(&decal.material.source_path)
        || decal
            .material
            .diffuse_map
            .as_deref()
            .is_some_and(is_crack_decal)
}

fn is_tarmac_asphalt_damage_decal(source_path: &str) -> bool {
    const TOKENS: &[&str] = &[
        "POTHOLE",
        "CRACK",
        "ASPHALT_HOLE",
        "TARMAC_DECAL",
        "PATCH_TARMAC",
        "SOIL_TIRE",
        "TIRE_PRINT",
    ];
    let up = source_path.to_ascii_uppercase();
    if up.contains("SNOW") && up.contains("TIRE") {
        return false;
    }
    TOKENS.iter().any(|tok| up.contains(tok))
}

fn decal_matches_tarmac_damage(decal: &PlacedDecalInstance) -> bool {
    is_tarmac_asphalt_damage_decal(&decal.material.source_path)
        || decal
            .material
            .diffuse_map
            .as_deref()
            .is_some_and(is_tarmac_asphalt_damage_decal)
}

fn is_puddle_decal(decal: &PlacedDecalInstance) -> bool {
    let matches = |p: &str| {
        let up = p.to_ascii_uppercase();
        up.contains("MUD_WATER_HOLES") || up.contains("MUD_POTHOLE")
    };
    decal.is_puddle
        || matches(&decal.material.source_path)
        || decal.material.diffuse_map.as_deref().is_some_and(matches)
}

fn is_snow_tire_trace_or_tireprint_decal(source_path: &str) -> bool {
    let up = source_path.to_ascii_uppercase();
    up.contains("SNOW_TIRE_TRACE") || up.contains("TIRE_TRACE") || up.contains("TIREPRINT")
}

fn decal_matches_white_tireprint(decal: &PlacedDecalInstance) -> bool {
    is_snow_tire_trace_or_tireprint_decal(&decal.material.source_path)
        || decal
            .material
            .diffuse_map
            .as_deref()
            .is_some_and(is_snow_tire_trace_or_tireprint_decal)
}

fn is_sand_tire_print_decal(source_path: &str) -> bool {
    let up = source_path.to_ascii_uppercase();
    up.contains("SAND") && (up.contains("TIRE_PRINT") || up.contains("TIREPRINT"))
}

fn decal_matches_sand_tireprint(decal: &PlacedDecalInstance) -> bool {
    is_sand_tire_print_decal(&decal.material.source_path)
        || decal
            .material
            .diffuse_map
            .as_deref()
            .is_some_and(is_sand_tire_print_decal)
}

fn classify_decal_tint_category(
    decal: &PlacedDecalInstance,
    is_gravel_or_dirt: bool,
    is_snow: bool,
    is_wet: bool,
) -> DecalTintCategory {
    let is_puddle = is_puddle_decal(decal);
    let is_wet_puddle = is_puddle && is_wet;
    let skip_tarmac_damage = is_wet_puddle || (is_gravel_or_dirt && is_puddle);
    if is_gravel_or_dirt && !is_puddle && decal_matches_dark_gravel(decal) {
        DecalTintCategory::DarkGravel
    } else if !is_gravel_or_dirt
        && !is_snow
        && !is_wet_puddle
        && decal_matches_sand_tireprint(decal)
    {
        DecalTintCategory::TarmacBrightSandTireprint
    } else if !is_snow && decal_matches_white_tireprint(decal) {
        DecalTintCategory::NonSnowWhiteTireprint
    } else if !skip_tarmac_damage
        && !decal_matches_white_tireprint(decal)
        && !decal_matches_sand_tireprint(decal)
        && decal_matches_tarmac_damage(decal)
    {
        if decal_matches_crack(decal) {
            DecalTintCategory::TarmacAsphaltCrack
        } else {
            DecalTintCategory::TarmacAsphaltDamage
        }
    } else {
        DecalTintCategory::Standard
    }
}

fn is_road_line_decal(source_path: &str) -> bool {
    let up = source_path.to_ascii_uppercase();
    up.contains("TARMAC_LINES")
        || up.contains("LINES_GENERIC")
        || up.contains("ROAD_LINE")
        || up.contains("SOLID_LINE")
        || up.contains("DASHED_LINE")
        || up.contains("MARKING")
        || up.contains("ROAD_CAUTION")
        || up.contains("WHITE_LINE")
}

fn is_pothole_decal(source_path: &str) -> bool {
    source_path.to_ascii_uppercase().contains("POTHOLE")
}

fn is_road_patch_decal(source_path: &str) -> bool {
    let up = source_path.to_ascii_uppercase();
    up.contains("ROAD_PATCH") || up.contains("ROADPATCH")
}

/// Ensure painted road-line decals (`>= 10`) always sort strictly above asphalt road-patch
/// decals (`<= 9`) and pothole decals (`<= 0`), breaking `SortOrder = 15` ties between road
/// patches and tire tracks (`15`).
#[must_use]
pub(crate) fn effective_decal_sort_order(decal: &PlacedDecalInstance) -> i32 {
    let mat_src = decal.material.source_path.as_str();
    let diff_src = decal.material.diffuse_map.as_deref().unwrap_or("");
    if is_road_line_decal(mat_src) || is_road_line_decal(diff_src) {
        decal.sort_priority.max(ROAD_LINE_MIN_SORT_ORDER)
    } else if is_pothole_decal(mat_src) || is_pothole_decal(diff_src) {
        decal.sort_priority.min(POTHOLE_MAX_SORT_ORDER)
    } else if is_road_patch_decal(mat_src) || is_road_patch_decal(diff_src) {
        decal.sort_priority.min(ROAD_PATCH_MAX_SORT_ORDER)
    } else {
        decal.sort_priority
    }
}

fn mean_alpha_weighted_srgb(rgba: &[u8]) -> Option<f32> {
    let mut sum = 0.0f64;
    let mut weight = 0.0f64;
    for px in rgba.as_chunks::<4>().0 {
        let a = f64::from(px[3]);
        if a < 16.0 {
            continue;
        }
        let l = 0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
        sum += l * a;
        weight += a;
    }
    (weight > 0.0).then_some((sum / weight) as f32)
}

#[derive(Clone, Copy)]
enum DecalLumaSampleMode {
    MipMean,
    M0OpaqueMedian,
}

/// Median (`p50`) sRGB luminance of opaque (`alpha >= 128`) pixels sampled on a 2D grid up to
/// `64x64` points (falling back to a full opaque scan or alpha-weighted mean for sparse/feathered
/// decals) so box-averaged `32x32` mips cannot mask dark pothole rubble or cracks.
fn median_opaque_srgb(rgba: &[u8], width: u32, height: u32) -> Option<f32> {
    const MIN_OPAQUE_ALPHA: u8 = 128;
    const TARGET_SAMPLES: u32 = 64;
    if width == 0 || height == 0 || rgba.len() != (width as usize) * (height as usize) * 4 {
        return None;
    }
    let step_x = (width / TARGET_SAMPLES).max(1) as usize;
    let step_y = (height / TARGET_SAMPLES).max(1) as usize;
    let w = width as usize;
    let h = height as usize;
    let mut samples = Vec::new();
    for y in (0..h).step_by(step_y) {
        let row_off = y * w;
        for x in (0..w).step_by(step_x) {
            let off = (row_off + x) * 4;
            if rgba[off + 3] >= MIN_OPAQUE_ALPHA {
                let l = 0.2126 * f32::from(rgba[off])
                    + 0.7152 * f32::from(rgba[off + 1])
                    + 0.0722 * f32::from(rgba[off + 2]);
                samples.push(l);
            }
        }
    }
    if samples.is_empty() {
        for px in rgba.as_chunks::<4>().0 {
            if px[3] >= MIN_OPAQUE_ALPHA {
                let l = 0.2126 * f32::from(px[0])
                    + 0.7152 * f32::from(px[1])
                    + 0.0722 * f32::from(px[2]);
                samples.push(l);
            }
        }
    }
    if samples.is_empty() {
        return mean_alpha_weighted_srgb(rgba);
    }
    let mid = samples.len() / 2;
    let (_, &mut median, _) = samples.select_nth_unstable_by(mid, f32::total_cmp);
    Some(median)
}

fn cached_decal_mean_srgb(
    diff_vp: &str,
    uv_rect: Option<([f32; 2], [f32; 2])>,
    mode: DecalLumaSampleMode,
    ctx: &DecalCookContext<'_>,
    luma_cache: &mut HashMap<String, Option<f32>>,
) -> Option<f32> {
    let base_key = uv_rect.map_or_else(
        || normalize_vpath_key(diff_vp),
        |(uv_min, uv_max)| decal_atlas_crop_key(diff_vp, uv_min, uv_max),
    );
    let key = match mode {
        DecalLumaSampleMode::MipMean => base_key,
        DecalLumaSampleMode::M0OpaqueMedian => format!("{base_key}|m0p50"),
    };
    if let Some(&hit) = luma_cache.get(&key) {
        return hit;
    }
    let luma = (|| {
        let raw = ctx.wrcg_fs.read_bytes_with_pkg(diff_vp, ctx.pkgs).ok()?;
        let ptx = read_ptx(&raw).ok()?;
        let (w, h, rgba) = if let Some((uv_min, uv_max)) = uv_rect {
            let m0 = ptx.mips.first()?;
            let src_rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data).ok()?;
            crop_and_resize_rgba(&src_rgba, m0.width, m0.height, uv_min, uv_max)?
        } else {
            let mip = match mode {
                DecalLumaSampleMode::M0OpaqueMedian => ptx.mips.first()?,
                DecalLumaSampleMode::MipMean => ptx
                    .mips
                    .iter()
                    .rev()
                    .find(|m| m.width.max(m.height) >= 32)
                    .or_else(|| ptx.mips.first())?,
            };
            let decoded =
                decode_surface_rgba8(ptx.format, mip.width, mip.height, &mip.data).ok()?;
            (mip.width, mip.height, decoded)
        };
        match mode {
            DecalLumaSampleMode::MipMean => mean_alpha_weighted_srgb(&rgba),
            DecalLumaSampleMode::M0OpaqueMedian => median_opaque_srgb(&rgba, w, h),
        }
    })();
    luma_cache.insert(key, luma);
    luma
}

/// Compute a subtle warm terrain-harmonized `BaseColorMultiply` linear RGB tint for neutral-tinted
/// dark gravel decals, blending ~45% toward the stage's own terrain chromaticity and modestly
/// lifting ultra-dark (`sRGB < 105`) decal diffuses toward dusty gravel brightness.
///
/// Guards against green-grass hue bias: foliage-dominated RGB (`g > r * 0.85 && b < g * 0.50`)
/// suppresses the chroma pull completely, and warm earth blends clamp `mult_b >= 0.88` and
/// `mult_g <= mult_r * 0.96` (when `r > b`) so pebbles and skids never turn olive-green.
#[must_use]
pub(crate) fn gravel_decal_harmonized_tint(
    terrain_mean_linear_rgb: [f32; 3],
    mean_srgb: Option<f32>,
) -> Option<[f32; 4]> {
    if !terrain_mean_linear_rgb.iter().all(|c| c.is_finite()) {
        return None;
    }
    let tr = terrain_mean_linear_rgb[0].max(0.0);
    let tg = terrain_mean_linear_rgb[1].max(0.0);
    let tb = terrain_mean_linear_rgb[2].max(0.0);
    let terr_luma = 0.2126 * tr + 0.7152 * tg + 0.0722 * tb;
    if terr_luma <= 1e-5 {
        return None;
    }
    let lift = match mean_srgb {
        Some(s) if s.is_finite() && s > 5.0 && s < GRAVEL_DECAL_DARK_SRGB_THRESHOLD => {
            let cur_lin = srgb_to_linear(s / 255.0);
            let target_lin =
                srgb_to_linear(GRAVEL_DECAL_DARK_TARGET_SRGB / 255.0).min(terr_luma * 1.15);
            (target_lin / cur_lin).clamp(1.0, GRAVEL_DECAL_MAX_GAIN)
        }
        _ => 1.0,
    };
    let is_green_foliage = tg > tr * 0.85 && tb < tg * 0.50;
    let tint = if is_green_foliage {
        [lift, lift, lift, 1.0]
    } else {
        let keep = 1.0 - GRAVEL_DECAL_CHROMA_BLEND;
        let mult_r = keep + (tr / terr_luma) * GRAVEL_DECAL_CHROMA_BLEND;
        let mut mult_g = keep + (tg / terr_luma) * GRAVEL_DECAL_CHROMA_BLEND;
        if tr > tb {
            mult_g = mult_g.min(mult_r * 0.96);
        }
        let mult_b = (keep + (tb / terr_luma) * GRAVEL_DECAL_CHROMA_BLEND).max(0.88);
        [mult_r * lift, mult_g * lift, mult_b * lift, 1.0]
    };
    is_non_neutral_tint(tint).then_some(tint)
}

/// Crop `src_rgba` (`src_w x src_h`) to normalized `[uv_min, uv_max]` (wrapping UVs cleanly) and
/// resample bilinearly to power-of-two `(dst_w, dst_h)` in `4..=MAX_DECAL_CROP_DIM`.
fn crop_and_resize_rgba(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    uv_min: [f32; 2],
    uv_max: [f32; 2],
) -> Option<(u32, u32, Vec<u8>)> {
    if src_w == 0 || src_h == 0 || src_rgba.len() != (src_w as usize) * (src_h as usize) * 4 {
        return None;
    }
    let du = (uv_max[0] - uv_min[0]).abs();
    let dv = (uv_max[1] - uv_min[1]).abs();
    if du <= 1e-3 || dv <= 1e-3 {
        return None;
    }
    let raw_w = (du * (src_w as f32)).round().max(4.0) as u32;
    let raw_h = (dv * (src_h as f32)).round().max(4.0) as u32;
    let dst_w = raw_w.next_power_of_two().clamp(4, MAX_DECAL_CROP_DIM);
    let dst_h = raw_h.next_power_of_two().clamp(4, MAX_DECAL_CROP_DIM);
    let mut out = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
    let sw = src_w as f32;
    let sh = src_h as f32;
    for y in 0..dst_h {
        let fy = (y as f32 + 0.5) / (dst_h as f32);
        let v = (uv_min[1] + fy * dv).rem_euclid(1.0);
        let sy = (v * sh).floor().clamp(0.0, sh - 1.0) as usize;
        for x in 0..dst_w {
            let fx = (x as f32 + 0.5) / (dst_w as f32);
            let u = (uv_min[0] + fx * du).rem_euclid(1.0);
            let sx = (u * sw).floor().clamp(0.0, sw - 1.0) as usize;
            let s_off = (sy * (src_w as usize) + sx) * 4;
            let d_off = ((y as usize) * (dst_w as usize) + (x as usize)) * 4;
            out[d_off..d_off + 4].copy_from_slice(&src_rgba[s_off..s_off + 4]);
        }
    }
    Some((dst_w, dst_h, out))
}

fn encode_bc4_alpha_block(alphas: &[u8; 16]) -> [u8; 8] {
    let min_a = *alphas.iter().min().unwrap_or(&0);
    let max_a = *alphas.iter().max().unwrap_or(&0);
    let mut out = [0u8; 8];
    out[0] = max_a;
    out[1] = min_a;
    if max_a == min_a {
        return out;
    }
    let range = u32::from(max_a - min_a);
    let mut bits = 0u64;
    for (i, &a) in alphas.iter().enumerate() {
        // 8-value linear BC4 palette: 0=max, 1=min, 2..=7=(7-k)*max+(k-1)*min / 7.
        let t = (u32::from(max_a - a) * 7 + range / 2) / range;
        let code = match t {
            0 => 0u64,
            7 => 1u64,
            k => u64::from(k + 1),
        };
        bits |= code << (i * 3);
    }
    out[2..8].copy_from_slice(&bits.to_le_bytes()[..6]);
    out
}

fn pack_bc3_source_alpha_blocks(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    let bx_cnt = (width as usize).div_ceil(4);
    let by_cnt = (height as usize).div_ceil(4);
    let w = width as usize;
    let h = height as usize;
    let mut src_bc3 = vec![0u8; bx_cnt * by_cnt * 16];
    for by in 0..by_cnt {
        for bx in 0..bx_cnt {
            let mut alphas = [0u8; 16];
            for py in 0..4 {
                let sy = (by * 4 + py).min(h - 1);
                for px in 0..4 {
                    let sx = (bx * 4 + px).min(w - 1);
                    alphas[py * 4 + px] = rgba[(sy * w + sx) * 4 + 3];
                }
            }
            let off = (by * bx_cnt + bx) * 16;
            src_bc3[off..off + 8].copy_from_slice(&encode_bc4_alpha_block(&alphas));
        }
    }
    src_bc3
}

fn downsample_2x_rgba(rgba: &[u8], w: u32, h: u32) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut out = vec![0u8; (nw as usize) * (nh as usize) * 4];
    for y in 0..nh {
        let y0 = (y * 2).min(h - 1) as usize;
        let y1 = (y * 2 + 1).min(h - 1) as usize;
        for x in 0..nw {
            let x0 = (x * 2).min(w - 1) as usize;
            let x1 = (x * 2 + 1).min(w - 1) as usize;
            let sw = w as usize;
            let p00 = (y0 * sw + x0) * 4;
            let p10 = (y0 * sw + x1) * 4;
            let p01 = (y1 * sw + x0) * 4;
            let p11 = (y1 * sw + x1) * 4;
            let dst = ((y as usize) * (nw as usize) + (x as usize)) * 4;
            for c in 0..4 {
                let sum = u32::from(rgba[p00 + c])
                    + u32::from(rgba[p10 + c])
                    + u32::from(rgba[p01 + c])
                    + u32::from(rgba[p11 + c]);
                out[dst + c] = ((sum + 2) / 4) as u8;
            }
        }
    }
    (nw, nh, out)
}

fn build_bc3_mip_chain_from_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<Texture2DMip>> {
    let mut mips = Vec::new();
    let mut cw = width;
    let mut ch = height;
    let mut cur = rgba.to_vec();
    loop {
        let src_bc3 = pack_bc3_source_alpha_blocks(&cur, cw, ch);
        let data = encode_rgba_to_bc3_with_source_alpha(&cur, cw, ch, &src_bc3)?;
        mips.push(Texture2DMip {
            size_x: cw as i32,
            size_y: ch as i32,
            size_z: 1,
            data,
            storage: MipStorage::Inline,
        });
        if cw == 1 && ch == 1 {
            break;
        }
        let (nw, nh, next) = downsample_2x_rgba(&cur, cw, ch);
        cw = nw;
        ch = nh;
        cur = next;
    }
    Ok(mips)
}

/// Strip faint pale-tan fog bleed (`A < 38 -> RGB=0, A=0`), remap surviving alpha
/// `[38..=255] -> [0..=255]` scaled by `0.65`, and darken RGB by `0.68x` so sand tireprints
/// render as subtle grounded mud tracks (`M_MasterDecals` ignores `DecalColor.a`).
pub(crate) fn dehaze_sand_tireprint_rgba8(rgba: &mut [u8]) -> bool {
    if rgba.is_empty() {
        return false;
    }
    let span = f32::from(u8::MAX - SAND_TIREPRINT_DEHAZE_ALPHA_CUTOFF_U8);
    for px in rgba.as_chunks_mut::<4>().0 {
        if px[3] < SAND_TIREPRINT_DEHAZE_ALPHA_CUTOFF_U8 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
            px[3] = 0;
            continue;
        }
        for ch in &mut px[..3] {
            *ch = (f32::from(*ch) * SAND_TIREPRINT_DEHAZE_RGB_SCALE)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
        let remapped = f32::from(px[3] - SAND_TIREPRINT_DEHAZE_ALPHA_CUTOFF_U8) / span;
        px[3] = (remapped * 255.0 * SAND_TIREPRINT_DEHAZE_ALPHA_SCALE)
            .round()
            .clamp(0.0, 255.0) as u8;
    }
    true
}

fn ensure_cropped_decal_texture(
    diff_vp: &str,
    uv_min: [f32; 2],
    uv_max: [f32; 2],
    dehaze_sand: bool,
    ctx: &DecalCookContext<'_>,
    crop_cache: &mut HashMap<String, Option<(String, String)>>,
) -> Option<(String, String)> {
    let mut key = decal_atlas_crop_key(diff_vp, uv_min, uv_max);
    if dehaze_sand {
        key.push_str("|dehaze");
    }
    if let Some(hit) = crop_cache.get(&key) {
        return hit.clone();
    }
    let result = (|| {
        let raw = ctx.wrcg_fs.read_bytes_with_pkg(diff_vp, ctx.pkgs).ok()?;
        let ptx = read_ptx(&raw).ok()?;
        let m0 = ptx.mips.first()?;
        let src_rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data).ok()?;
        let (cw, ch, mut cropped) =
            crop_and_resize_rgba(&src_rgba, m0.width, m0.height, uv_min, uv_max)?;
        if dehaze_sand {
            dehaze_sand_tireprint_rgba8(&mut cropped);
        }
        let mips = build_bc3_mip_chain_from_rgba(&cropped, cw, ch).ok()?;
        let stem = Path::new(diff_vp)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Decal");
        let clean: String = sanitize_ue_asset_token(stem).chars().take(32).collect();
        let rect_tag = format!(
            "u{}_{}_v{}_{}",
            quantize_uv_milli(uv_min[0]).abs(),
            quantize_uv_milli(uv_max[0]).abs(),
            quantize_uv_milli(uv_min[1]).abs(),
            quantize_uv_milli(uv_max[1]).abs()
        );
        let dehaze_tag = if dehaze_sand { "_DeHazeD" } else { "" };
        let obj_name = format!("T_{clean}_{rect_tag}{dehaze_tag}");
        let pkg_path = format!("{}/Textures/DecalCrops/{obj_name}", ctx.env_ue_base);
        let out_dir = ctx.env_dir.join("Textures").join("DecalCrops");
        fs::create_dir_all(&out_dir).ok()?;
        let tex = Texture2DAsset::new(
            pkg_path.clone(),
            obj_name.clone(),
            PixelFormat::Dxt5,
            cw as i32,
            ch as i32,
            true,
            mips,
        );
        tex.write_to_files(&out_dir.join(format!("{obj_name}.uasset")))
            .ok()?;
        Some((pkg_path, obj_name))
    })();
    crop_cache.insert(key, result.clone());
    result
}

fn ensure_dehazed_decal_texture(
    diff_vp: &str,
    ctx: &DecalCookContext<'_>,
    cache: &mut HashMap<String, Option<(String, String)>>,
) -> Option<(String, String)> {
    let key = format!("{}|dehaze", normalize_vpath_key(diff_vp));
    if let Some(hit) = cache.get(&key) {
        return hit.clone();
    }
    let result = (|| {
        let raw = ctx.wrcg_fs.read_bytes_with_pkg(diff_vp, ctx.pkgs).ok()?;
        let ptx = read_ptx(&raw).ok()?;
        let m0 = ptx.mips.first()?;
        let mut rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data).ok()?;
        if !dehaze_sand_tireprint_rgba8(&mut rgba) {
            return None;
        }
        let mut cur_w = m0.width;
        let mut cur_h = m0.height;
        while cur_w > MAX_DECAL_ORM_DIM || cur_h > MAX_DECAL_ORM_DIM {
            let (nw, nh, next) = downsample_2x_rgba(&rgba, cur_w, cur_h);
            cur_w = nw;
            cur_h = nh;
            rgba = next;
        }
        let mips = build_bc3_mip_chain_from_rgba(&rgba, cur_w, cur_h).ok()?;
        let stem = Path::new(diff_vp)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Decal");
        let clean: String = sanitize_ue_asset_token(stem).chars().take(40).collect();
        let obj_name = format!("T_{clean}_DeHazeD");
        let pkg_path = format!("{}/Textures/DecalCrops/{obj_name}", ctx.env_ue_base);
        let out_dir = ctx.env_dir.join("Textures").join("DecalCrops");
        fs::create_dir_all(&out_dir).ok()?;
        Texture2DAsset::new(
            pkg_path.clone(),
            obj_name.clone(),
            PixelFormat::Dxt5,
            cur_w as i32,
            cur_h as i32,
            true,
            mips,
        )
        .write_to_files(&out_dir.join(format!("{obj_name}.uasset")))
        .ok()?;
        Some((pkg_path, obj_name))
    })();
    cache.insert(key, result.clone());
    result
}

fn ensure_puddle_orm(ctx: &DecalCookContext<'_>) -> Result<(String, String)> {
    let suffix = if ctx.is_wet { "GlossL" } else { "MatteL" };
    let obj_name = format!("T_{}Puddle{suffix}", ctx.stage_name);
    let pkg_path = format!("{}/Textures/{obj_name}", ctx.env_ue_base);
    let out_dir = ctx.env_dir.join("Textures");
    let out_uasset = out_dir.join(format!("{obj_name}.uasset"));
    if !out_uasset.is_file() {
        fs::create_dir_all(&out_dir)?;
        let rgba = puddle_orm_rgba_pixel(ctx.is_wet).repeat(16);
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
        tex.write_to_files(&out_uasset)?;
    }
    Ok((pkg_path, obj_name))
}

/// Smoothly lift decal AO (`R`) via `165 + (r * 90) / 255` when any pixel has `R < 165`,
/// and always force dielectric `B = 0` when any pixel has `R < 165` or `B > 0`.
/// Returns `true` when any pixel was modified.
pub(crate) fn lift_decal_ior_ao_rgba8(rgba: &mut [u8]) -> bool {
    let mut has_dark_ao = false;
    let mut has_metallic = false;
    for px in rgba.as_chunks::<4>().0 {
        if px[0] < DECAL_AO_FLOOR_U8 {
            has_dark_ao = true;
        }
        if px[2] > 0 {
            has_metallic = true;
        }
        if has_dark_ao && has_metallic {
            break;
        }
    }
    if !has_dark_ao && !has_metallic {
        return false;
    }
    for px in rgba.as_chunks_mut::<4>().0 {
        if has_dark_ao {
            px[0] =
                (u32::from(DECAL_AO_FLOOR_U8) + (u32::from(px[0]) * DECAL_AO_SPAN_U32) / 255) as u8;
        }
        px[2] = 0;
    }
    true
}

/// Returns `true` when a decal `_IOR` texture must be cooked into its own dielectric
/// `Textures/DecalOrm/*_AoLiftL` override rather than reusing the shared ORM cache.
/// Shared `Asphalt` ORMs carry `B = 165` (`64.7%` wet-mask/metallic) and `Metal` ORMs carry
/// metallic `B > 0`, which must never leak onto decals even when raw `.PTX` pixels have `R >= 165`
/// and `B == 0`.
fn should_cook_decal_orm_override(ao_or_metal_modified: bool, surface: SurfaceClass) -> bool {
    ao_or_metal_modified || matches!(surface, SurfaceClass::Asphalt | SurfaceClass::Metal)
}

/// Uniformly soften extreme tangent-space decal normal maps (`>= 5%` pixels with `|dxy| > 26`)
/// by scaling `(dx, dy)` by `0.35` and re-normalizing `nz`, avoiding gradient inversions.
/// Returns `true` when softening was applied.
pub(crate) fn soften_decal_normal_rgba8(rgba: &mut [u8]) -> bool {
    let pixels = rgba.as_chunks::<4>().0;
    if pixels.is_empty() {
        return false;
    }
    let extreme_count = pixels
        .iter()
        .filter(|px| {
            let dx = f32::from(px[0]) - 128.0;
            let dy = f32::from(px[1]) - 128.0;
            dx.hypot(dy) > DECAL_EXTREME_NORMAL_DXY
        })
        .count();
    if extreme_count.saturating_mul(DECAL_EXTREME_NORMAL_MIN_FRAC_DENOM) < pixels.len() {
        return false;
    }
    for px in rgba.as_chunks_mut::<4>().0 {
        let dx = (f32::from(px[0]) - 128.0) * DECAL_EXTREME_NORMAL_SCALE;
        let dy = (f32::from(px[1]) - 128.0) * DECAL_EXTREME_NORMAL_SCALE;
        let nx = (dx / 127.5).clamp(-1.0, 1.0);
        let ny = (dy / 127.5).clamp(-1.0, 1.0);
        let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
        px[0] = (128.0 + dx).round().clamp(0.0, 255.0) as u8;
        px[1] = (128.0 + dy).round().clamp(0.0, 255.0) as u8;
        px[2] = ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        px[3] = 255;
    }
    true
}

fn ensure_decal_orm_lifted(
    ior_vp: &str,
    ctx: &DecalCookContext<'_>,
    cache: &mut HashMap<String, Option<(String, String)>>,
) -> Option<(String, String)> {
    let key = normalize_vpath_key(ior_vp);
    if let Some(hit) = cache.get(&key) {
        return hit.clone();
    }
    let result = (|| {
        let raw = ctx.wrcg_fs.read_bytes_with_pkg(ior_vp, ctx.pkgs).ok()?;
        let ptx = read_ptx(&raw).ok()?;
        let m0 = ptx.mips.first()?;
        let mut rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data).ok()?;
        let stem = Path::new(ior_vp)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("DecalIor");
        let surface = SurfaceClass::classify(stem, "");
        let modified = lift_decal_ior_ao_rgba8(&mut rgba);
        if !should_cook_decal_orm_override(modified, surface) {
            return None;
        }
        let mut orm_rgba = transcode_ior_to_orm_rgba_with_options(
            &rgba,
            surface,
            IorChannelLayout::KtAoRoughMetal,
            stem,
            true,
        )
        .ok()?;
        let mut cur_w = m0.width;
        let mut cur_h = m0.height;
        while cur_w > MAX_DECAL_ORM_DIM || cur_h > MAX_DECAL_ORM_DIM {
            let (nw, nh, next) = downsample_2x_rgba(&orm_rgba, cur_w, cur_h);
            cur_w = nw;
            cur_h = nh;
            orm_rgba = next;
        }
        let mips = build_bc1_mip_chain(&orm_rgba, cur_w, cur_h).ok()?;
        let clean: String = sanitize_ue_asset_token(stem).chars().take(40).collect();
        let obj_name = format!("T_{clean}_AoLiftL");
        let pkg_path = format!("{}/Textures/DecalOrm/{obj_name}", ctx.env_ue_base);
        let out_dir = ctx.env_dir.join("Textures").join("DecalOrm");
        fs::create_dir_all(&out_dir).ok()?;
        Texture2DAsset::new(
            pkg_path.clone(),
            obj_name.clone(),
            PixelFormat::Dxt1,
            cur_w as i32,
            cur_h as i32,
            false,
            mips,
        )
        .write_to_files(&out_dir.join(format!("{obj_name}.uasset")))
        .ok()?;
        Some((pkg_path, obj_name))
    })();
    cache.insert(key, result.clone());
    result
}

fn ensure_decal_normal_softened(
    nrm_vp: &str,
    ctx: &DecalCookContext<'_>,
    cache: &mut HashMap<String, Option<(String, String)>>,
) -> Option<(String, String)> {
    let key = normalize_vpath_key(nrm_vp);
    if let Some(hit) = cache.get(&key) {
        return hit.clone();
    }
    let result = (|| {
        let raw = ctx.wrcg_fs.read_bytes_with_pkg(nrm_vp, ctx.pkgs).ok()?;
        let ptx = read_ptx(&raw).ok()?;
        let m0 = ptx.mips.first()?;
        let mut rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data).ok()?;
        if !soften_decal_normal_rgba8(&mut rgba) {
            return None;
        }
        let (out_w, out_h, capped) =
            downsample_normal_rgba8_to_max_dim(rgba, m0.width, m0.height, MAX_DECAL_NORMAL_DIM);
        let mips = build_bc5_normal_mip_chain(&capped, out_w, out_h).ok()?;
        let stem = Path::new(nrm_vp)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("DecalNrm");
        let clean: String = sanitize_ue_asset_token(stem).chars().take(40).collect();
        let obj_name = format!("T_{clean}_SoftN");
        let pkg_path = format!("{}/Textures/DecalNormals/{obj_name}", ctx.env_ue_base);
        let out_dir = ctx.env_dir.join("Textures").join("DecalNormals");
        fs::create_dir_all(&out_dir).ok()?;
        Texture2DAsset::new(
            pkg_path.clone(),
            obj_name.clone(),
            PixelFormat::Bc5,
            out_w as i32,
            out_h as i32,
            false,
            mips,
        )
        .write_to_files(&out_dir.join(format!("{obj_name}.uasset")))
        .ok()?;
        Some((pkg_path, obj_name))
    })();
    cache.insert(key, result.clone());
    result
}

/// Resolve the effective sub-rect `[uv_min, uv_max]` for a placed decal.
///
/// Checks `.PLM` `UV min`/`UV max` first, then falls back to `.PMA` `TileUV`
/// (`[scale_u, scale_v, off_u, off_v]`), where WRCG actually encodes atlas crops such as
/// `JAPAN_ROAD_CAUTION` (`[0.17, 0.282, 0.502, 0.054]`) and `TARMAC_POTHOLE_01..03`.
#[must_use]
pub(crate) fn effective_decal_uv_rect(decal: &PlacedDecalInstance) -> Option<([f32; 2], [f32; 2])> {
    if has_decal_uv_subrect(decal.uv_min, decal.uv_max) {
        return Some((decal.uv_min, decal.uv_max));
    }
    let [su, sv, ou, ov] = decal.material.uv_tiling;
    if su.is_finite()
        && sv.is_finite()
        && ou.is_finite()
        && ov.is_finite()
        && su > 1e-3
        && sv > 1e-3
    {
        let pma_min = [ou, ov];
        let pma_max = [ou + su, ov + sv];
        if has_decal_uv_subrect(pma_min, pma_max) {
            return Some((pma_min, pma_max));
        }
    }
    None
}

/// Spatial grid cell size (meters) for indexing cobblestone/paved road `.PRM` triangles.
const COBBLE_GRID_CELL_M: f32 = 8.0;
/// Maximum vertical separation (meters) between a decal and road triangle for surface matching.
const COBBLE_DECAL_MAX_Z_DIFF_M: f32 = 2.5;
/// Maximum grid cell span along either axis before placing a triangle in the oversized fallback list.
const COBBLE_MAX_CELL_SPAN: i64 = 64;

fn is_cobble_or_paved_surface_token(token: &str) -> bool {
    let up = token.to_ascii_uppercase();
    !up.contains("UNPAVE") && (up.contains("COBBLE") || up.contains("PAVE"))
}

fn is_gravel_turn_decal(decal: &PlacedDecalInstance) -> bool {
    let matches = |path: &str| {
        let up = path.to_ascii_uppercase();
        up.contains("DE_GRAVEL_TURN") || up.contains("GRAVEL_TURN")
    };
    matches(&decal.material.source_path)
        || decal.material.diffuse_map.as_deref().is_some_and(matches)
}

fn tri_height_at_xy(tri: [Vec3; 3], px: f32, py: f32) -> Option<f32> {
    let [a, b, c] = tri;
    let v0x = c.x - a.x;
    let v0y = c.y - a.y;
    let v1x = b.x - a.x;
    let v1y = b.y - a.y;
    let denom = v0x * v1y - v1x * v0y;
    if denom.abs() <= 1e-6 {
        return None;
    }
    let inv = 1.0 / denom;
    let v2x = px - a.x;
    let v2y = py - a.y;
    let u = (v2x * v1y - v1x * v2y) * inv;
    let v = (v0x * v2y - v2x * v0y) * inv;
    let eps = -1e-3;
    if u >= eps && v >= eps && u + v <= 1.0 - eps {
        let w = 1.0 - u - v;
        Some(w * a.z + v * b.z + u * c.z)
    } else {
        None
    }
}

/// Minimum luminance multiplier preserved by neutral gravel pebble decals (`DE_GRAVEL_PEBBLES_*`)
/// so `GRAVEL_PEBBLES_SURFACE_01` matches dry stage gravel brightness instead of darkening ovals.
const GRAVEL_PEBBLE_MIN_LUMA: f32 = 0.95;
/// Maximum luminance multiplier allowed for neutral pebble decals so bright stone decals never
/// blow out into glowing cream on gravel or grass.
const GRAVEL_PEBBLE_MAX_LUMA: f32 = 0.96;
/// Effective RGB channel cap implied by [`GRAVEL_PEBBLE_MAX_LUMA`] after chroma trim normalization.
const GRAVEL_PEBBLE_MAX_RGB: f32 = 1.08;
/// Green multiplier applied to the neutralized pebble tint to counter the intrinsic yellow-green
/// hump of `T_DE_GRAVEL_PEBBLES_GREY_01_01_DIFF` (mean sRGB `(123.9, 122.6, 94.1)`).
const GRAVEL_PEBBLE_GREEN_TRIM: f32 = 0.86;
/// Blue multiplier applied to the neutralized pebble tint (lifted relative to green so the pebble
/// reads as warm dusty limestone matching gravel roads rather than olive-green).
const GRAVEL_PEBBLE_BLUE_TRIM: f32 = 0.92;

fn is_gravel_pebble_source(source_path: &str) -> bool {
    let up = source_path.to_ascii_uppercase();
    up.contains("GRAVEL_PEBBLES") || up.contains("PEBBLES_GREY")
}

fn is_gravel_pebble_decal(decal: &PlacedDecalInstance) -> bool {
    is_gravel_pebble_source(&decal.material.source_path)
        || decal
            .material
            .diffuse_map
            .as_deref()
            .is_some_and(is_gravel_pebble_source)
}

/// Counter the intrinsic yellow-green hump of `DE_GRAVEL_PEBBLES_*` diffuse maps while normalizing
/// output luminance into `[0.95, 0.96]`, trimming green relative to red and slightly lifting blue
/// relative to green so pebble decals match stage gravel brightness as warm dusty limestone
/// instead of darkening into smudges (`0.76x`) or blowing out bright `.PLM` tints.
#[must_use]
pub(crate) fn resolve_gravel_pebble_tint(raw_tint_rgba: [f32; 4]) -> Option<[f32; 4]> {
    let eff = effective_decal_color_rgba(raw_tint_rgba);
    if !eff[..3].iter().all(|c| c.is_finite()) {
        return None;
    }
    let eff_luma = 0.2126 * eff[0] + 0.7152 * eff[1] + 0.0722 * eff[2];
    if eff_luma <= 1e-4 {
        return None;
    }
    let chroma_luma = 0.2126 + 0.7152 * GRAVEL_PEBBLE_GREEN_TRIM + 0.0722 * GRAVEL_PEBBLE_BLUE_TRIM;
    let target_luma = eff_luma.clamp(GRAVEL_PEBBLE_MIN_LUMA, GRAVEL_PEBBLE_MAX_LUMA);
    let r = (target_luma / chroma_luma).clamp(0.0, GRAVEL_PEBBLE_MAX_RGB);
    let g = (r * GRAVEL_PEBBLE_GREEN_TRIM).clamp(0.0, GRAVEL_PEBBLE_MAX_RGB);
    let b = (r * GRAVEL_PEBBLE_BLUE_TRIM).clamp(0.0, GRAVEL_PEBBLE_MAX_RGB);
    let out = [r, g, b, 1.0];
    is_non_neutral_tint(out).then_some(out)
}

fn is_gravel_road_ribbon_token(token: &str) -> bool {
    let up = token.to_ascii_uppercase();
    if [
        "GRASS", "VERGE", "TERRAIN", "WALL", "RAIL", "GUARD", "FENCE", "TREE", "BUSH", "ROCK",
        "CLIFF", "BANK", "WATER",
    ]
    .iter()
    .any(|bad| up.contains(bad))
    {
        return false;
    }
    [
        "GRAVEL", "DIRT", "EARTH", "SAND", "MUD", "UNPAVE", "ROAD", "TRACK", "ASPHALT", "TARMAC",
        "PAVE", "COBBLE",
    ]
    .iter()
    .any(|tok| up.contains(tok))
}

fn is_tarmac_road_ribbon_token(token: &str) -> bool {
    let up = token.to_ascii_uppercase();
    if [
        "GRASS", "DIRT", "GRAVEL", "SAND", "MUD", "SOIL", "VERGE", "TERRAIN", "WALL", "RAIL",
        "GUARD", "FENCE", "UNPAVE",
    ]
    .iter()
    .any(|bad| up.contains(bad))
    {
        return false;
    }
    [
        "ASPHALT", "TARMAC", "PAVE", "COBBLE", "BITUMEN", "CONCRETE", "ROAD",
    ]
    .iter()
    .any(|tok| up.contains(tok))
}

fn is_asphalt_surface_blemish_decal(decal: &PlacedDecalInstance) -> bool {
    const TOKENS: &[&str] = &[
        "TARMAC_DECAL_POTHOLE",
        "POTHOLE",
        "ASPHALT_HOLE",
        "ASPHALT_DECAL",
        "ROAD_PATCH",
        "ROADPATCH",
        "CRACK",
        "PATCH",
    ];
    let matches = |p: &str| {
        let up = p.to_ascii_uppercase();
        if up.contains("SOIL")
            || up.contains("GRAVEL")
            || up.contains("DIRT")
            || up.contains("SAND")
        {
            return false;
        }
        TOKENS.iter().any(|tok| up.contains(tok))
    };
    !is_puddle_decal(decal)
        && (matches(&decal.material.source_path)
            || decal.material.diffuse_map.as_deref().is_some_and(matches))
}

fn point_to_segment_xy_dist_sq(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let abx = bx - ax;
    let aby = by - ay;
    let len_sq = abx * abx + aby * aby;
    let t = if len_sq > 1e-8 {
        (((px - ax) * abx + (py - ay) * aby) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = px - (ax + abx * t);
    let dy = py - (ay + aby * t);
    dx * dx + dy * dy
}

fn point_to_tri_xy_dist_sq(tri: [Vec3; 3], px: f32, py: f32) -> f32 {
    if tri_height_at_xy(tri, px, py).is_some() {
        return 0.0;
    }
    let d0 = point_to_segment_xy_dist_sq(px, py, tri[0].x, tri[0].y, tri[1].x, tri[1].y);
    let d1 = point_to_segment_xy_dist_sq(px, py, tri[1].x, tri[1].y, tri[2].x, tri[2].y);
    let d2 = point_to_segment_xy_dist_sq(px, py, tri[2].x, tri[2].y, tri[0].x, tri[0].y);
    d0.min(d1).min(d2)
}

/// Spatial index of WRCG world-space road `.PRM` triangles reused both to suppress
/// `DE_GRAVEL_TURN*` dirt-rut decals on paved village plazas and to clamp asphalt pothole/crack
/// decals cleanly onto the road ribbon.
struct RoadTriSpatialIndex {
    tris: Vec<[Vec3; 3]>,
    cells: HashMap<(i32, i32), Vec<usize>>,
    oversized: Vec<usize>,
}

impl RoadTriSpatialIndex {
    fn build_matching(prm_assets: &[ExtractedPrmAsset], token_pred: fn(&str) -> bool) -> Self {
        let mut index = Self {
            tris: Vec::new(),
            cells: HashMap::new(),
            oversized: Vec::new(),
        };
        for asset in prm_assets {
            if asset.kind == PrmSourceKind::SplineSkinned {
                continue;
            }
            for phys in &asset.prm.phys_meshes {
                let tokens = phys.surface_tokens();
                let npos = phys.positions.len();
                for (tri_idx, &tri) in phys.triangles.iter().enumerate() {
                    let mat_id = phys.tri_materials.get(tri_idx).copied().unwrap_or(0) as usize;
                    if !tokens.get(mat_id).is_some_and(|tok| token_pred(tok)) {
                        continue;
                    }
                    let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    if i0 < npos && i1 < npos && i2 < npos {
                        index.insert_tri([
                            Vec3::from_array(phys.positions[i0]),
                            Vec3::from_array(phys.positions[i1]),
                            Vec3::from_array(phys.positions[i2]),
                        ]);
                    }
                }
            }
            for sec in &asset.prm.sections {
                let Some(lod0) = sec.lods.first() else {
                    continue;
                };
                for sub in &lod0.submeshes {
                    let matches_mat = asset
                        .materials
                        .get(sub.material_index as usize)
                        .is_some_and(|mat| {
                            token_pred(&mat.source_path)
                                || mat.diffuse_map.as_deref().is_some_and(token_pred)
                        });
                    if !matches_mat {
                        continue;
                    }
                    let npos = sub.positions.len();
                    for tri in sub.indices.as_chunks::<3>().0 {
                        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                        if i0 < npos && i1 < npos && i2 < npos {
                            index.insert_tri([
                                sec.transform
                                    .transform_point3(Vec3::from_array(sub.positions[i0])),
                                sec.transform
                                    .transform_point3(Vec3::from_array(sub.positions[i1])),
                                sec.transform
                                    .transform_point3(Vec3::from_array(sub.positions[i2])),
                            ]);
                        }
                    }
                }
            }
        }
        index
    }

    fn build_cobble_paved(prm_assets: &[ExtractedPrmAsset]) -> Self {
        Self::build_matching(prm_assets, is_cobble_or_paved_surface_token)
    }

    fn build_tarmac_road_ribbon(prm_assets: &[ExtractedPrmAsset]) -> Self {
        Self::build_matching(prm_assets, is_tarmac_road_ribbon_token)
    }

    fn build_gravel_road_ribbon(prm_assets: &[ExtractedPrmAsset]) -> Self {
        Self::build_matching(prm_assets, is_gravel_road_ribbon_token)
    }

    fn from_world_tris(world_tris: &[WorldTri]) -> Self {
        let mut index = Self {
            tris: Vec::new(),
            cells: HashMap::new(),
            oversized: Vec::new(),
        };
        for &(a, b, c) in world_tris {
            index.insert_tri([
                Vec3::from_array(a),
                Vec3::from_array(b),
                Vec3::from_array(c),
            ]);
        }
        index
    }

    fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    fn insert_tri(&mut self, tri: [Vec3; 3]) {
        if !tri.iter().all(|p| p.is_finite()) {
            return;
        }
        let tri_id = self.tris.len();
        self.tris.push(tri);
        let min_x = tri[0].x.min(tri[1].x).min(tri[2].x);
        let max_x = tri[0].x.max(tri[1].x).max(tri[2].x);
        let min_y = tri[0].y.min(tri[1].y).min(tri[2].y);
        let max_y = tri[0].y.max(tri[1].y).max(tri[2].y);
        let cx0 = (min_x / COBBLE_GRID_CELL_M).floor() as i32;
        let cx1 = (max_x / COBBLE_GRID_CELL_M).floor() as i32;
        let cy0 = (min_y / COBBLE_GRID_CELL_M).floor() as i32;
        let cy1 = (max_y / COBBLE_GRID_CELL_M).floor() as i32;
        if (i64::from(cx1) - i64::from(cx0)) > COBBLE_MAX_CELL_SPAN
            || (i64::from(cy1) - i64::from(cy0)) > COBBLE_MAX_CELL_SPAN
        {
            self.oversized.push(tri_id);
            return;
        }
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                self.cells.entry((cx, cy)).or_default().push(tri_id);
            }
        }
    }

    fn contains_world_point(&self, pos: Vec3) -> bool {
        if !pos.is_finite() {
            return false;
        }
        let cx = (pos.x / COBBLE_GRID_CELL_M).floor() as i32;
        let cy = (pos.y / COBBLE_GRID_CELL_M).floor() as i32;
        let matches = |tri_id: usize| {
            tri_height_at_xy(self.tris[tri_id], pos.x, pos.y)
                .is_some_and(|tri_z| (pos.z - tri_z).abs() <= COBBLE_DECAL_MAX_Z_DIFF_M)
        };
        if self
            .cells
            .get(&(cx, cy))
            .is_some_and(|ids| ids.iter().copied().any(matches))
        {
            return true;
        }
        self.oversized.iter().copied().any(matches)
    }

    fn contains_world_point_within_xy(&self, pos: Vec3, tol_m: f32) -> bool {
        if !pos.is_finite() {
            return false;
        }
        let tol_sq = tol_m * tol_m;
        let cx0 = ((pos.x - tol_m) / COBBLE_GRID_CELL_M).floor() as i32;
        let cx1 = ((pos.x + tol_m) / COBBLE_GRID_CELL_M).floor() as i32;
        let cy0 = ((pos.y - tol_m) / COBBLE_GRID_CELL_M).floor() as i32;
        let cy1 = ((pos.y + tol_m) / COBBLE_GRID_CELL_M).floor() as i32;
        let matches = |tri_id: usize| {
            let tri = self.tris[tri_id];
            let avg_z = (tri[0].z + tri[1].z + tri[2].z) / 3.0;
            (pos.z - avg_z).abs() <= COBBLE_DECAL_MAX_Z_DIFF_M + tol_m
                && point_to_tri_xy_dist_sq(tri, pos.x, pos.y) <= tol_sq
        };
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                if self
                    .cells
                    .get(&(cx, cy))
                    .is_some_and(|ids| ids.iter().copied().any(matches))
                {
                    return true;
                }
            }
        }
        self.oversized.iter().copied().any(matches)
    }
}

fn max_in_road_ray_dist(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    road_idx: &RoadTriSpatialIndex,
) -> f32 {
    const STEPS: usize = 16;
    if road_idx.contains_world_point(origin + dir * max_dist) {
        return max_dist;
    }
    let mut lo = 0.0f32;
    let mut hi = max_dist;
    for step in 1..=STEPS {
        let s = max_dist * (step as f32 / STEPS as f32);
        if road_idx.contains_world_point(origin + dir * s) {
            lo = s;
        } else {
            hi = s;
            break;
        }
    }
    for _ in 0..6 {
        let mid = f32::midpoint(lo, hi);
        if road_idx.contains_world_point(origin + dir * mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Trim an asphalt pothole/crack/patch decal's lateral half-extents (shifting its center inward
/// along local axes) when any oriented XY corner or edge midpoint overhangs more than
/// `overhang_tol_m` outside the road ribbon so asphalt blemishes never bleed onto roadside grass
/// or `s1` `M_ServiceParkTerrain` shoulders.
fn clamp_asphalt_blemish_transform_to_road(
    world_transform: Mat4,
    road_idx: &RoadTriSpatialIndex,
    overhang_tol_m: f32,
) -> Mat4 {
    if road_idx.is_empty() {
        return world_transform;
    }
    let mut center = world_transform.w_axis.truncate();
    let ax_x = world_transform.x_axis.truncate();
    let ax_y = world_transform.y_axis.truncate();
    let len_x = ax_x.length();
    let len_y = ax_y.length();
    if !center.is_finite()
        || !len_x.is_finite()
        || !len_y.is_finite()
        || len_x <= 0.1
        || len_y <= 0.1
        || !road_idx.contains_world_point(center)
    {
        return world_transform;
    }
    let u_x = ax_x / len_x;
    let u_y = ax_y / len_y;
    let mut half_x = len_x * 0.5;
    let mut half_y = len_y * 0.5;
    let all_boundary_pts_ok = |c: Vec3, hx: f32, hy: f32, tol: f32| {
        [
            (-1.0f32, -1.0f32),
            (1.0, -1.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (0.0, -1.0),
            (0.0, 1.0),
            (-1.0, 0.0),
            (1.0, 0.0),
        ]
        .into_iter()
        .all(|(sx, sy)| {
            road_idx.contains_world_point_within_xy(c + u_x * (sx * hx) + u_y * (sy * hy), tol)
        })
    };
    if all_boundary_pts_ok(center, half_x, half_y, overhang_tol_m) {
        return world_transform;
    }
    let s_pos_x = max_in_road_ray_dist(center, u_x, half_x, road_idx);
    let s_neg_x = max_in_road_ray_dist(center, -u_x, half_x, road_idx);
    let s_pos_y = max_in_road_ray_dist(center, u_y, half_y, road_idx);
    let s_neg_y = max_in_road_ray_dist(center, -u_y, half_y, road_idx);
    if s_pos_x < half_x - overhang_tol_m || s_neg_x < half_x - overhang_tol_m {
        half_x = f32::midpoint(s_pos_x, s_neg_x).max(ASPHALT_DECAL_MIN_HALF_EXTENT_M);
        center += u_x * ((s_pos_x - s_neg_x) * 0.5);
    }
    if s_pos_y < half_y - overhang_tol_m || s_neg_y < half_y - overhang_tol_m {
        half_y = f32::midpoint(s_pos_y, s_neg_y).max(ASPHALT_DECAL_MIN_HALF_EXTENT_M);
        center += u_y * ((s_pos_y - s_neg_y) * 0.5);
    }
    // Second pass for rotated decals or curved road edges whose diagonal corner or edge midpoint
    // still overhangs past the road edge. Honor a bounded share of `overhang_tol_m` instead of
    // shrinking to `0.0` so rotated curb decals stay anchored without reopening `s1` bleed.
    if !all_boundary_pts_ok(center, half_x, half_y, overhang_tol_m) {
        let second_pass_tol_m = (overhang_tol_m * 0.75).min(0.14);
        let mut lo = 0.0f32;
        let mut hi = 1.0f32;
        for _ in 0..8 {
            let mid = f32::midpoint(lo, hi);
            let hx = (half_x * mid).max(ASPHALT_DECAL_MIN_HALF_EXTENT_M);
            let hy = (half_y * mid).max(ASPHALT_DECAL_MIN_HALF_EXTENT_M);
            if all_boundary_pts_ok(center, hx, hy, second_pass_tol_m) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        half_x = (half_x * lo).max(ASPHALT_DECAL_MIN_HALF_EXTENT_M);
        half_y = (half_y * lo).max(ASPHALT_DECAL_MIN_HALF_EXTENT_M);
    }
    let mut out = world_transform;
    out.x_axis = (u_x * (half_x * 2.0)).extend(out.x_axis.w);
    out.y_axis = (u_y * (half_y * 2.0)).extend(out.y_axis.w);
    out.w_axis = center.extend(out.w_axis.w);
    out
}

fn should_suppress_gravel_turn_decal(
    decal: &PlacedDecalInstance,
    cobble_roads: Option<&RoadTriSpatialIndex>,
) -> bool {
    is_gravel_turn_decal(decal)
        && cobble_roads
            .is_some_and(|idx| idx.contains_world_point(decal.world_transform.w_axis.truncate()))
}

#[derive(Default)]
struct DecalCookCaches {
    crop: HashMap<String, Option<(String, String)>>,
    luma: HashMap<String, Option<f32>>,
    orm: HashMap<String, Option<(String, String)>>,
    nrm: HashMap<String, Option<(String, String)>>,
    puddle_orm: Option<(String, String)>,
}

struct DecalTextureOverrides {
    diffuse: Option<(String, String)>,
    normal: Option<(String, String)>,
    orm: Option<(String, String)>,
}

fn prepare_decal_texture_overrides(
    decal: &PlacedDecalInstance,
    uv_rect: Option<([f32; 2], [f32; 2])>,
    dehaze_sand: bool,
    ctx: &DecalCookContext<'_>,
    caches: &mut DecalCookCaches,
) -> Result<DecalTextureOverrides> {
    let diffuse = if let Some(diff_vp) = decal.material.diffuse_map.as_deref() {
        if let Some((uv_min, uv_max)) = uv_rect {
            ensure_cropped_decal_texture(
                diff_vp,
                uv_min,
                uv_max,
                dehaze_sand,
                ctx,
                &mut caches.crop,
            )
        } else if dehaze_sand {
            ensure_dehazed_decal_texture(diff_vp, ctx, &mut caches.crop)
        } else {
            None
        }
    } else {
        None
    };
    let orm = if is_puddle_decal(decal) {
        if caches.puddle_orm.is_none() {
            caches.puddle_orm = Some(ensure_puddle_orm(ctx)?);
        }
        caches.puddle_orm.clone()
    } else {
        decal
            .material
            .ior_map
            .as_deref()
            .and_then(|vp| ensure_decal_orm_lifted(vp, ctx, &mut caches.orm))
    };
    let normal = decal
        .material
        .normal_map
        .as_deref()
        .and_then(|vp| ensure_decal_normal_softened(vp, ctx, &mut caches.nrm));
    Ok(DecalTextureOverrides {
        diffuse,
        normal,
        orm,
    })
}

fn build_clamped_decal_actor_spec(
    idx: usize,
    decal: &PlacedDecalInstance,
    mat_pkg: String,
    mat_obj: String,
    clamp_roads: Option<(&RoadTriSpatialIndex, f32)>,
    shift_m: [f32; 3],
    alpha_scale: f32,
) -> DecalActorSpec {
    let clamped_decal;
    let decal_ref = if let Some((roads, overhang_tol_m)) = clamp_roads {
        let clamped_xf =
            clamp_asphalt_blemish_transform_to_road(decal.world_transform, roads, overhang_tol_m);
        if clamped_xf == decal.world_transform {
            decal
        } else {
            let mut cloned = decal.clone();
            cloned.world_transform = clamped_xf;
            clamped_decal = cloned;
            &clamped_decal
        }
    } else {
        decal
    };
    let mut spec = build_decal_actor_spec(idx, decal_ref, mat_pkg, mat_obj, shift_m);
    if (alpha_scale - 1.0).abs() > f32::EPSILON {
        let mut color = spec.decal_color.unwrap_or([1.0, 1.0, 1.0, 1.0]);
        color[3] = (color[3] * alpha_scale).clamp(0.05, 1.0);
        spec.decal_color = Some(color);
    }
    spec
}

struct DecalRoadClampIndices {
    cobble_roads: Option<RoadTriSpatialIndex>,
    tarmac_roads: Option<RoadTriSpatialIndex>,
    gravel_roads: Option<RoadTriSpatialIndex>,
    use_trimmed_tarmac: bool,
}

impl DecalRoadClampIndices {
    fn build(
        decals: &[PlacedDecalInstance],
        prm_assets: &[ExtractedPrmAsset],
        ctx: &DecalCookContext<'_>,
    ) -> Self {
        let use_trimmed_tarmac = !ctx.is_gravel_or_dirt && !ctx.tarmac_section1_tris.is_empty();
        let cobble_roads = decals
            .iter()
            .any(is_gravel_turn_decal)
            .then(|| RoadTriSpatialIndex::build_cobble_paved(prm_assets));
        let tarmac_roads = decals
            .iter()
            .any(is_asphalt_surface_blemish_decal)
            .then(|| {
                if use_trimmed_tarmac {
                    RoadTriSpatialIndex::from_world_tris(ctx.tarmac_section1_tris)
                } else {
                    RoadTriSpatialIndex::build_tarmac_road_ribbon(prm_assets)
                }
            });
        let gravel_roads = decals
            .iter()
            .any(is_gravel_pebble_decal)
            .then(|| RoadTriSpatialIndex::build_gravel_road_ribbon(prm_assets));
        Self {
            cobble_roads,
            tarmac_roads,
            gravel_roads,
            use_trimmed_tarmac,
        }
    }

    fn clamp_for(
        &self,
        decal: &PlacedDecalInstance,
        is_gravel_pebble: bool,
    ) -> Option<(&RoadTriSpatialIndex, f32)> {
        if is_gravel_pebble {
            self.gravel_roads
                .as_ref()
                .map(|idx| (idx, ASPHALT_DECAL_OVERHANG_TOL_M))
        } else if is_asphalt_surface_blemish_decal(decal) {
            let tol = if self.use_trimmed_tarmac {
                TARMAC_SECTION1_DECAL_OVERHANG_TOL_M
            } else {
                ASPHALT_DECAL_OVERHANG_TOL_M
            };
            self.tarmac_roads.as_ref().map(|idx| (idx, tol))
        } else {
            None
        }
    }
}

fn cook_and_place_decals(
    decals: &[PlacedDecalInstance],
    prm_assets: &[ExtractedPrmAsset],
    mat_cache: &mut PbrMaterialCache<'_>,
    tex_lookup: &CookedTextureLookup,
    ctx: &DecalCookContext<'_>,
) -> Result<Vec<DecalActorSpec>> {
    if decals.is_empty() {
        return Ok(Vec::new());
    }
    let road_indices = DecalRoadClampIndices::build(decals, prm_assets, ctx);
    let decal_prefix = format!("MI_{}Decal", ctx.stage_name);
    let mut actors = Vec::with_capacity(decals.len());
    let mut caches = DecalCookCaches::default();

    for (idx, decal) in decals.iter().enumerate() {
        if decal.opacity < 0.02
            || decal.material.diffuse_map.is_none()
            || should_suppress_gravel_turn_decal(decal, road_indices.cobble_roads.as_ref())
        {
            continue;
        }
        let uv_rect = effective_decal_uv_rect(decal);
        let is_gravel_pebble = is_gravel_pebble_decal(decal);
        let tint_category =
            classify_decal_tint_category(decal, ctx.is_gravel_or_dirt, ctx.is_snow, ctx.is_wet);
        let dehaze_sand = tint_category == DecalTintCategory::TarmacBrightSandTireprint;
        let alpha_scale = match tint_category {
            DecalTintCategory::DarkGravel => GRAVEL_DIRT_TRACK_ALPHA_SCALE,
            _ => 1.0,
        };
        let overrides =
            prepare_decal_texture_overrides(decal, uv_rect, dehaze_sand, ctx, &mut caches)?;
        let luma_mode = if matches!(
            tint_category,
            DecalTintCategory::TarmacAsphaltDamage | DecalTintCategory::TarmacAsphaltCrack
        ) {
            DecalLumaSampleMode::M0OpaqueMedian
        } else {
            DecalLumaSampleMode::MipMean
        };
        let tint_override = if is_gravel_pebble {
            resolve_gravel_pebble_tint(decal.tint_rgba)
        } else {
            resolve_decal_material_tint(
                decal.tint_rgba,
                tint_category,
                ctx.terrain_mean_linear_rgb,
                || {
                    decal.material.diffuse_map.as_deref().and_then(|diff_vp| {
                        cached_decal_mean_srgb(diff_vp, uv_rect, luma_mode, ctx, &mut caches.luma)
                    })
                },
            )
        };
        let Some((mat_pkg, mat_obj)) = cook_extracted_pbr_material_with_options(
            mat_cache,
            tex_lookup,
            &decal.material,
            &MaterialCookOptions {
                prefix: &decal_prefix,
                is_snow_stage: ctx.is_snow,
                force_decal: true,
                tint_override,
                archetype_override: None,
                diffuse_override: overrides
                    .diffuse
                    .as_ref()
                    .map(|(p, o)| (p.as_str(), o.as_str())),
                normal_override: overrides
                    .normal
                    .as_ref()
                    .map(|(p, o)| (p.as_str(), o.as_str())),
                orm_override: overrides
                    .orm
                    .as_ref()
                    .map(|(p, o)| (p.as_str(), o.as_str())),
            },
        )?
        else {
            continue;
        };
        actors.push(build_clamped_decal_actor_spec(
            idx,
            decal,
            mat_pkg,
            mat_obj,
            road_indices.clamp_for(decal, is_gravel_pebble),
            ctx.shift_m,
            alpha_scale,
        ));
    }

    Ok(actors)
}

/// Convert a `.PLM` [`PlacedDecalInstance`] (1 m x 1 m WRCG Z-up decal plane) into a real UE 5.6
/// `DecalActor` + `DecalComponent` specification projecting cleanly onto the road/terrain below.
///
/// UE5 `UDecalComponent` projects along local `+X` (standard downward road decal has `Pitch = -90°`,
/// mapping local `+X -> -Z_world`, `+Y -> +Y_world`, `+Z -> +X_world`). We transform the WRCG decal
/// basis `(e_x, e_y, e_z)` into `(d_x = -e_z, d_y = e_y, d_z = e_x)` (`det = +1`). Vertical and
/// shallow decals clamp full projection depth to `<= 0.4 m` (`half_depth_cm` in `16..=20 cm`);
/// near-horizontal road decals with authored `scale.z > 0.4 m` keep up to `110 cm` half-depth so
/// sloped ramps (e.g. `nz_09`) receive skid projections while props/walls keep `receives_decals = false`.
pub(crate) fn build_decal_actor_spec(
    idx: usize,
    decal: &PlacedDecalInstance,
    mat_pkg: String,
    mat_obj: String,
    shift_m: [f32; 3],
) -> DecalActorSpec {
    let trs = wrcg_transform_to_ue_trs(decal.world_transform, shift_m);
    let r_ue = ue_rotator_deg_to_mat3(trs.rotation_deg);
    let d_x = -r_ue.z_axis;
    let d_y = r_ue.y_axis;
    let d_z = r_ue.x_axis;
    let rotation = extract_ue_rotator_deg(d_x, d_y, d_z);

    let authored_depth_m = trs.scale[2].abs();
    let authored_half_depth_cm = authored_depth_m * 50.0;
    let max_half_depth_cm = DECAL_MIN_DEPTH_M * 50.0;
    let half_depth_cm =
        if d_x.z.abs() >= DECAL_NEAR_HORIZONTAL_MIN_ABS_Z && authored_depth_m > DECAL_MIN_DEPTH_M {
            authored_half_depth_cm.clamp(DECAL_RAMP_MIN_HALF_DEPTH_CM, DECAL_RAMP_MAX_HALF_DEPTH_CM)
        } else {
            authored_half_depth_cm.clamp(16.0, max_half_depth_cm)
        };
    let half_y_cm = (trs.scale[1].abs() * 50.0).max(5.0);
    let half_z_cm = (trs.scale[0].abs() * 50.0).max(5.0);

    let mut spec = DecalActorSpec::new(format!("WrcgDecal_{idx:05}"), mat_pkg, mat_obj);
    spec.location = trs.location_cm;
    spec.rotation = rotation;
    spec.scale = [1.0, 1.0, 1.0];
    spec.decal_size_cm = Some([half_depth_cm, half_y_cm, half_z_cm]);
    spec.sort_order = effective_decal_sort_order(decal);
    spec.fade_screen_size = Some(0.0005);

    let tint = effective_decal_color_rgba(decal.tint_rgba);
    let eff_alpha = (tint[3] * decal.opacity).clamp(0.05, 1.0);
    // When RGB tint is baked into `MI_*`'s `BaseColorMultiply`, keep `DecalColor` RGB at
    // `[1.0, 1.0, 1.0]` (preserving alpha) so no shader double-multiplies RGB.
    let baked_rgb = decal_material_tint_override(decal.tint_rgba).is_some();
    if eff_alpha < 0.99 || (!baked_rgb && is_non_neutral_tint(tint)) {
        let rgb = if baked_rgb {
            [1.0, 1.0, 1.0]
        } else {
            [tint[0], tint[1], tint[2]]
        };
        spec.decal_color = Some([rgb[0], rgb[1], rgb[2], eff_alpha]);
    }
    spec
}

/// Resolve the effective UE `DecalColor` RGBA multiplier from `.PLM` `Tint Color`.
///
/// WRCG/KT `DECAL.PFX` `.PLM` stores a `2x` signed tint where `127..128 / 255` (`~0.498..0.502`)
/// represents `1.0x` neutral luminance, `0.578` represents `~1.156x`, and `0.625` represents
/// `~1.25x`. Tints with `max_rgb <= 0.75` receive the full `2.0x` gain (smoothly blending to
/// `1.0x` across `0.75..0.95` for low-saturation near-neutral defaults, while pure white
/// `max_rgb >= 0.95` and saturated bright colors `max_rgb > 0.75 && sat > 0.25` pass through at
/// `1.0x` without blowout).
#[must_use]
pub(crate) fn effective_decal_color_rgba(tint_rgba: [f32; 4]) -> [f32; 4] {
    let max_rgb = tint_rgba[0].max(tint_rgba[1]).max(tint_rgba[2]);
    let min_rgb = tint_rgba[0].min(tint_rgba[1]).min(tint_rgba[2]);
    let sat = if max_rgb > 1e-4 {
        (max_rgb - min_rgb) / max_rgb
    } else {
        0.0
    };
    let gain = if !max_rgb.is_finite() {
        1.0
    } else if max_rgb <= 0.75 {
        2.0
    } else if max_rgb >= 0.95 || sat > NEUTRAL_DARKENING_DECAL_MAX_SAT {
        1.0
    } else {
        let t = (max_rgb - 0.75) / 0.20;
        2.0 - t
    };
    [
        (tint_rgba[0] * gain).clamp(0.0, 1.6),
        (tint_rgba[1] * gain).clamp(0.0, 1.6),
        (tint_rgba[2] * gain).clamp(0.0, 1.6),
        tint_rgba[3].clamp(0.0, 1.0),
    ]
}

/// Cook extracted `.PLM` `Cloth` fences (`DE_FENCE` yellow spectator safety mesh &
/// `TAPE_STRIPED` rally tape) into two-sided `MaskedTwoSided` (`MI_ChainlinkFenceANet`,
/// `NoCollision`, `T_<Stage>DefaultMatteL` matte fallback, world-space UV ribbon) `StaticMeshAsset`s
/// and `.umap` actors.
fn cook_and_place_cloth_fences(
    cloth_fences: &[ClothFenceIr],
    mat_cache: &mut PbrMaterialCache<'_>,
    tex_lookup: &CookedTextureLookup,
    ctx: &DecalCookContext<'_>,
) -> Result<(Vec<StaticMeshActorSpec>, usize)> {
    if cloth_fences.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let prefix = format!("MI_{}Cloth", ctx.stage_name);
    let mut actors = Vec::with_capacity(cloth_fences.len());
    let mut meshes_written = 0usize;

    for (idx, fence) in cloth_fences.iter().enumerate() {
        if fence.points_wrcg_m.len() < 2 || fence.height_m <= 0.01 {
            continue;
        }
        let mat_pair = if let Some(ref pbr) = fence.material {
            let diff = pbr
                .diffuse_map
                .as_deref()
                .and_then(|vp| tex_lookup.resolve(vp));
            let nrm = pbr
                .normal_map
                .as_deref()
                .and_then(|vp| tex_lookup.resolve(vp));
            let orm = pbr.ior_map.as_deref().and_then(|vp| tex_lookup.resolve(vp));
            let stem = Path::new(&pbr.source_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&fence.kind);
            mat_cache.get_or_cook(&CachedMaterialSpec {
                archetype: DonorArchetype::MaskedTwoSided,
                name_hint: stem,
                prefix: &prefix,
                diffuse: diff,
                normal: nrm,
                orm,
                emissive: None,
                emissive_color: None,
                tint_rgba: Some([1.0, 1.0, 1.0, 1.0]),
                uv_tiling: None,
            })?
        } else {
            None
        };
        let (mat_pkg, mat_obj) = mat_pair.unwrap_or_else(|| {
            (
                ctx.fallback_mat.0.to_string(),
                ctx.fallback_mat.1.to_string(),
            )
        });
        let mat_ref = StaticMeshMaterialRef {
            package_path: mat_pkg,
            asset_name: mat_obj,
            slot_name: "ClothMat".to_string(),
            class_name: MaterialImportClass::MaterialInstanceConstant,
        };
        let kind_tok = sanitize_ue_asset_token(&fence.kind);
        let mesh_name = format!("SM_{}Cloth_{idx:03}_{kind_tok}", ctx.stage_name);
        let pkg_path = format!("{}/Props/{mesh_name}", ctx.env_ue_base);
        let adjusted_fence;
        let fence_ref = if let Some(sc) = ctx.shoulder_conformer {
            let mut cloned = fence.clone();
            for p in &mut cloned.points_wrcg_m {
                p[2] += sc.shoulder_prop_dz_m(p[0], p[1], p[2]);
            }
            adjusted_fence = cloned;
            &adjusted_fence
        } else {
            fence
        };
        let Some((sm, origin_cm)) = build_cloth_fence_ribbon_static_mesh(
            &pkg_path,
            &mesh_name,
            &mat_ref,
            fence_ref,
            ctx.shift_m,
        ) else {
            continue;
        };
        sm.write_to_files(&ctx.props_dir.join(format!("{mesh_name}.uasset")))?;
        meshes_written += 1;

        let mut spec = StaticMeshActorSpec::new(
            format!("WrcgCloth_{idx:03}_{kind_tok}"),
            &pkg_path,
            &mesh_name,
        );
        spec.location = origin_cm;
        spec.max_draw_distance = 35_000.0;
        spec.cast_shadow = false;
        spec.no_collision = true;
        actors.push(spec);
    }

    Ok((actors, meshes_written))
}

fn cloth_fence_origin_cm(pts_ue: &[[f64; 3]]) -> [f64; 3] {
    let mut min_p = [f64::INFINITY; 3];
    let mut max_p = [f64::NEG_INFINITY; 3];
    for p in pts_ue {
        for k in 0..3 {
            min_p[k] = min_p[k].min(p[k]);
            max_p[k] = max_p[k].max(p[k]);
        }
    }
    [
        f64::midpoint(min_p[0], max_p[0]),
        f64::midpoint(min_p[1], max_p[1]),
        min_p[2],
    ]
}

fn cloth_fence_uv_params(fence: &ClothFenceIr) -> (f32, f32, f32, f32) {
    let panel_w_m = if fence.panel_width_m.is_finite() && fence.panel_width_m > 0.25 {
        fence.panel_width_m
    } else {
        3.0
    };
    let (u_tile, v_tile, v_off) = fence.material.as_ref().map_or((1.0, 1.0, 0.0), |m| {
        let su = if m.uv_tiling[0].is_finite() && m.uv_tiling[0].abs() > 1e-3 {
            m.uv_tiling[0]
        } else {
            1.0
        };
        let sv = if m.uv_tiling[1].is_finite() && m.uv_tiling[1].abs() > 1e-3 {
            m.uv_tiling[1]
        } else {
            1.0
        };
        let ov = if m.uv_tiling[3].is_finite() {
            m.uv_tiling[3]
        } else {
            0.0
        };
        (su, sv, ov)
    });
    (panel_w_m, u_tile, v_off, v_off + v_tile)
}

/// Build a local-centered, `NoCollision` vertical ribbon `StaticMeshAsset` from a `.PLM`
/// [`ClothFenceIr`] anchor polyline (`points_wrcg_m`, rising `z .. z + height_m`) with world-space
/// UV repeat along the ribbon length and atlas V-strip tiling from `fence.material.uv_tiling`.
///
/// Returns `(StaticMeshAsset, origin_cm)` or `None` if all segments are degenerate.
pub(crate) fn build_cloth_fence_ribbon_static_mesh(
    package_path: &str,
    object_name: &str,
    mat_ref: &StaticMeshMaterialRef,
    fence: &ClothFenceIr,
    shift_m: [f32; 3],
) -> Option<(StaticMeshAsset, [f64; 3])> {
    if fence.points_wrcg_m.len() < 2 || !fence.height_m.is_finite() || fence.height_m <= 0.01 {
        return None;
    }

    let pts_ue: Vec<[f64; 3]> = fence
        .points_wrcg_m
        .iter()
        .map(|p| {
            [
                (f64::from(p[0]) - f64::from(shift_m[0])) * 100.0,
                -(f64::from(p[1]) - f64::from(shift_m[1])) * 100.0,
                (f64::from(p[2]) - f64::from(shift_m[2])) * 100.0,
            ]
        })
        .collect();
    let origin_cm = cloth_fence_origin_cm(&pts_ue);
    let (panel_w_m, u_tile, v_top, v_bot) = cloth_fence_uv_params(fence);
    let height_cm = fence.height_m * 100.0;

    let mut lod_builder = StaticMeshLodBuilder::new(1);
    let mut u_accum = 0.0f32;
    let mut tri_count = 0u32;

    for seg in pts_ue.windows(2) {
        let p0 = seg[0];
        let p1 = seg[1];
        let dx_cm = (p1[0] - p0[0]) as f32;
        let dy_cm = (p1[1] - p0[1]) as f32;
        let dz_cm = (p1[2] - p0[2]) as f32;
        let seg_len_cm = (dx_cm * dx_cm + dy_cm * dy_cm + dz_cm * dz_cm).sqrt();
        if seg_len_cm < 1.0 {
            continue;
        }
        let u0 = u_accum;
        let u1 = u_accum + (seg_len_cm / 100.0) / panel_w_m * u_tile;
        u_accum = u1;

        let tangent = Vec3::new(dx_cm, dy_cm, dz_cm).normalize_or(Vec3::X);
        let normal = Vec3::new(-tangent.y, tangent.x, 0.0).normalize_or(Vec3::Y);
        let b0 = [
            (p0[0] - origin_cm[0]) as f32,
            (p0[1] - origin_cm[1]) as f32,
            (p0[2] - origin_cm[2]) as f32,
        ];
        let b1 = [
            (p1[0] - origin_cm[0]) as f32,
            (p1[1] - origin_cm[1]) as f32,
            (p1[2] - origin_cm[2]) as f32,
        ];
        let t0 = [b0[0], b0[1], b0[2] + height_cm];
        let t1 = [b1[0], b1[1], b1[2] + height_cm];

        let n_arr = normal.to_array();
        let t_arr = tangent.to_array();
        let v0 = lod_builder.add_vertex(b0, n_arr, t_arr, [u0, v_bot]);
        let v1 = lod_builder.add_vertex(b1, n_arr, t_arr, [u1, v_bot]);
        let v2 = lod_builder.add_vertex(t1, n_arr, t_arr, [u1, v_top]);
        let v3 = lod_builder.add_vertex(t0, n_arr, t_arr, [u0, v_top]);
        lod_builder.add_triangle(v0, v1, v2);
        lod_builder.add_triangle(v0, v2, v3);
        tri_count += 2;
    }

    if tri_count == 0 {
        return None;
    }
    lod_builder.add_section(0, 0, tri_count, false, false);
    let lod = lod_builder.build();
    // Strictly `NoCollision` (`BodySetupAggGeom::default()` has 0 collision shapes).
    Some((
        StaticMeshAsset::new(
            package_path,
            object_name,
            vec![mat_ref.clone()],
            vec![lod],
            BodySetupAggGeom::default(),
        ),
        origin_cm,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};
    use wrcg_formats::stage_extract::PmaNormalSpace;

    fn assert_trs_roundtrip(xf: Mat4, shift_m: [f32; 3], label: &str) {
        let trs = wrcg_transform_to_ue_trs(xf, shift_m);
        let rot_mat = ue_rotator_deg_to_mat3(trs.rotation_deg);
        let loc = DVec3::from_array(trs.location_cm);
        let scale = DVec3::from_array(trs.scale);

        let test_points = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.5, 0.0, 0.0),
            Vec3::new(0.0, 2.25, 0.0),
            Vec3::new(0.0, 0.0, 3.75),
            Vec3::new(-1.2, 4.3, -2.1),
            Vec3::new(5.5, -3.4, 2.8),
        ];

        for p_wrcg in test_points {
            let wp_wrcg = xf.transform_point3(p_wrcg);
            let expected_ue = DVec3::new(
                (f64::from(wp_wrcg.x) - f64::from(shift_m[0])) * 100.0,
                -(f64::from(wp_wrcg.y) - f64::from(shift_m[1])) * 100.0,
                (f64::from(wp_wrcg.z) - f64::from(shift_m[2])) * 100.0,
            );

            // UE5 FTransform application: scale -> rotate -> translate on local UE vertex.
            let local_ue = DVec3::new(
                f64::from(p_wrcg.x) * 100.0,
                -f64::from(p_wrcg.y) * 100.0,
                f64::from(p_wrcg.z) * 100.0,
            );
            let actual_ue = rot_mat * (local_ue * scale) + loc;
            let err = (actual_ue - expected_ue).length();
            assert!(
                err < 1e-2,
                "[{label}] point {p_wrcg:?} roundtrip mismatch: expected {expected_ue:?}, got {actual_ue:?} (err={err:.6} cm, trs={trs:?})"
            );
        }
    }

    #[test]
    fn wrcg_transform_to_ue_trs_exact_roundtrip_rotations_scales_and_mirrors() {
        let shift = [120.5, -88.25, 42.0];

        // 1. Arbitrary 3D rotation + non-uniform scale + translation.
        let rot = Quat::from_euler(glam::EulerRot::ZYX, 0.73, -0.41, 1.18);
        let xf_general = Mat4::from_scale_rotation_translation(
            Vec3::new(1.5, 0.75, 2.2),
            rot,
            Vec3::new(310.0, -45.0, 12.5),
        );
        assert_trs_roundtrip(xf_general, shift, "general_3d_non_uniform");

        // 2. Negative/mirrored scale on X (det < 0).
        let xf_mirror_x = Mat4::from_scale_rotation_translation(
            Vec3::new(-1.3, 0.9, 1.1),
            Quat::from_euler(glam::EulerRot::ZYX, -1.2, 0.35, -0.6),
            Vec3::new(50.0, 60.0, 5.0),
        );
        assert_trs_roundtrip(xf_mirror_x, shift, "mirror_x");

        // 3. Negative/mirrored scale on Y (det < 0).
        let xf_mirror_y = Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, -2.0, 0.8),
            Quat::from_euler(glam::EulerRot::ZYX, 2.4, -0.55, 0.9),
            Vec3::new(-10.0, 22.0, 80.0),
        );
        assert_trs_roundtrip(xf_mirror_y, shift, "mirror_y");

        // 4. Pitch gimbal lock (+90 deg and -90 deg).
        let xf_gimbal_up = Mat4::from_scale_rotation_translation(
            Vec3::new(1.2, 1.2, 1.2),
            Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2) * Quat::from_rotation_z(0.85),
            Vec3::new(10.0, -20.0, 30.0),
        );
        assert_trs_roundtrip(xf_gimbal_up, shift, "gimbal_up");

        let xf_gimbal_down = Mat4::from_scale_rotation_translation(
            Vec3::new(0.8, 1.4, 1.0),
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2) * Quat::from_rotation_z(-1.4),
            Vec3::new(-40.0, 15.0, 2.0),
        );
        assert_trs_roundtrip(xf_gimbal_down, shift, "gimbal_down");
    }

    #[test]
    fn foliage_filter_matches_real_trees_and_never_false_matches_alpine_or_structures() {
        assert_eq!(
            classify_foliage_hism_species("PINE_LARGE_01", "DATA:/PROPS/VEGETATION/PINE_01.PSI"),
            Some("pine")
        );
        assert_eq!(
            classify_foliage_hism_species("OakTree_03", "DATA:/PROPS/OAK_03.PSI"),
            Some("oak")
        );
        assert_eq!(
            classify_foliage_hism_species("BushCluster02", "DATA:/PROPS/SHRUB_02.PSI"),
            Some("shrub")
        );
        // Linear roadside hedges and giant forest billboard curtains must cook as static props.
        assert_eq!(
            classify_foliage_hism_species("BUSH_VEGETABLE_01", "DATA:/PROPS/BUSH_VEGETABLE_01.PSI"),
            None
        );
        assert_eq!(
            classify_foliage_hism_species_key(
                "BUSH_VEGETABLE_01",
                "DATA:/PROPS/BUSH_VEGETABLE_01.PSI"
            ),
            None
        );
        for (node, psi) in [
            ("PINE_BILLBOARD_01", "FI_FINLAND/PINE_BILLBOARD_01.PSI"),
            ("TREE_BILLBOARD_02", "DATA:/VEG/TREE_BILLBOARD_02.PSI"),
            ("FOREST_BILLBOARD_03", "DATA:/VEG/FOREST_BILLBOARD_03.PSI"),
        ] {
            assert_eq!(classify_foliage_hism_species(node, psi), None, "{node}");
            assert_eq!(classify_foliage_hism_species_key(node, psi), None, "{node}");
            assert!(!is_foliage_hism_prop(node, psi), "{node}");
        }

        // Must NEVER false-match "ALPINE", "PINEAPPLE", or man-made structures with tree names!
        assert!(!is_foliage_hism_prop(
            "ALPINE_CHALET_01",
            "DATA:/PROPS/BUILDINGS/ALPINE_HOUSE.PSI"
        ));
        assert!(!is_foliage_hism_prop(
            "AlpineRoof_02",
            "DATA:/PROPS/ALPINE_BARN.PSI"
        ));
        assert!(!is_foliage_hism_prop(
            "WOODEN_FENCE_PINE_01",
            "DATA:/PROPS/FENCES/PINE_FENCE.PSI"
        ));
        assert!(!is_foliage_hism_prop(
            "SIGN_OAK_VALLEY",
            "DATA:/PROPS/SIGNS/OAK_SIGN.PSI"
        ));
    }

    #[test]
    fn route_clearance_filters_road_blocking_barrier_and_keeps_overhead_arch() {
        let route: Vec<RoutePoint> = (0..=50)
            .map(|i| RoutePoint {
                s_m: f64::from(i),
                pos: DVec3::new(f64::from(i), 0.0, 10.0),
            })
            .collect();

        let entries = vec![
            // Crowd barrier sitting directly across the driving lane at road height -> EXCLUDED
            PropClearanceEntry {
                instance_key: "barrier_blocking".into(),
                psi_path: "DATA:\\GRAPH\\PROPS\\BARRIER_CROWD_01.PSI".into(),
                local_min_m: [-0.5, -1.0, 0.0],
                local_max_m: [0.5, 1.0, 1.2],
                world_transform: Mat4::from_translation(Vec3::new(20.0, 0.2, 10.0)),
            },
            // Overhead start/sponsor arch spanning the road above CAR_BODY_MAX_Z_M (1.85 m) -> KEPT
            PropClearanceEntry {
                instance_key: "overhead_arch".into(),
                psi_path: "DATA:\\GRAPH\\PROPS\\BARRIER_CROWD_ARCH.PSI".into(),
                local_min_m: [-0.5, -4.0, 3.2],
                local_max_m: [0.5, 4.0, 5.5],
                world_transform: Mat4::from_translation(Vec3::new(25.0, 0.0, 10.0)),
            },
            // Parked service vehicle safely 5 m off the road centerline -> KEPT
            PropClearanceEntry {
                instance_key: "van_offroad".into(),
                psi_path: "DATA:/GRAPH/PROPS/VEHICLES/SERVICE_VAN.PSI".into(),
                local_min_m: [-2.0, -1.0, 0.0],
                local_max_m: [2.0, 1.0, 2.2],
                world_transform: Mat4::from_translation(Vec3::new(30.0, 6.0, 10.0)),
            },
        ];

        let excluded = excluded_prop_keys_by_clearance(true, &route, &entries, &[]);
        assert!(excluded.contains("barrier_blocking"));
        assert!(!excluded.contains("overhead_arch"));
        assert!(!excluded.contains("van_offroad"));
    }

    #[test]
    fn terrain_tile_plan_uses_road_geometry_for_road_tiles_and_compact_non_road_tiles() {
        let route: Vec<RoutePoint> = (0..=100)
            .map(|i| RoutePoint {
                s_m: f64::from(i),
                pos: DVec3::new(f64::from(i), 50.0, 0.0),
            })
            .collect();

        // Road slab in tile (0, 0) only, plus a secondary apron in tile (2, 1) (not on route).
        let road_tris: Vec<WorldTri> = vec![
            ([10.0, 50.0, 0.0], [40.0, 50.0, 0.0], [40.0, 57.0, 0.0]),
            (
                [260.0, 160.0, 0.0],
                [300.0, 160.0, 0.0],
                [300.0, 170.0, 0.0],
            ),
        ];
        let tiles = vec![(0, 0), (2, 1), (0, 1), (0, 3), (0, 5)];

        // Default 4096 road resolution: only road-touching tiles get 4096.
        let plan = plan_terrain_tile_albedo_resolutions(&tiles, &route, &road_tris, 4096);
        assert_eq!(plan[&(0, 0)], 4096, "primary road tile must be 4096");
        assert_eq!(
            plan[&(2, 1)],
            4096,
            "secondary apron tile off the route centerline must still be 4096"
        );
        assert_eq!(plan[&(0, 1)], 512, "near non-road tile must be 512");
        assert_eq!(
            plan[&(0, 3)],
            512,
            "mid non-road tile (<=450 m) must be 512"
        );
        assert_eq!(plan[&(0, 5)], 256, "far non-road tile (>450 m) must be 256");

        // Configurable/CLI road resolution override applies to every road-touching tile.
        let plan_2048 = plan_terrain_tile_albedo_resolutions(&tiles, &route, &road_tris, 2048);
        assert_eq!(plan_2048[&(0, 0)], 2048);
        assert_eq!(plan_2048[&(2, 1)], 2048);
        assert_eq!(plan_2048[&(0, 1)], 512);
        assert_eq!(plan_2048[&(0, 5)], 256);
    }

    #[test]
    fn donor_archetype_routing_handles_decal_masked_snow_and_opaque() {
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "ROAD_SKID_DECAL_01",
                ..Default::default()
            }),
            DonorArchetype::Decal
        );
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "SMALL_CHAINLINK_FENCE_NET",
                ..Default::default()
            }),
            DonorArchetype::MaskedTwoSided
        );
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "STONE_WALL_01",
                is_snow_stage: true,
                ..Default::default()
            }),
            DonorArchetype::Snow
        );
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "DRAPEAU_03_BELGIUM",
                ..Default::default()
            }),
            DonorArchetype::Opaque
        );
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "GENERIC.PFX WIN32/GRAPH/MARKETING/FLAGS/PMA/DRAPEAU_03.PMA",
                material_class: Some(WrcgMaterialClass::PropOpaque),
                ..Default::default()
            }),
            DonorArchetype::Opaque
        );
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "WIN32/GRAPH/MARKETING/FLAGS/PMA/DRAPEAU_03.PMA",
                is_alpha_tested: true,
                ..Default::default()
            }),
            DonorArchetype::MaskedTwoSided
        );
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "ROAD_ASPHALT",
                material_class: Some(WrcgMaterialClass::RoadAsphalt),
                ..Default::default()
            }),
            DonorArchetype::AsphaltRoad
        );
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "ROAD_GRAVEL",
                material_class: Some(WrcgMaterialClass::RoadGravel),
                ..Default::default()
            }),
            DonorArchetype::GravelRoad
        );
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "RIVER_STREAM_01",
                material_class: Some(WrcgMaterialClass::Water),
                ..Default::default()
            }),
            DonorArchetype::Water
        );
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "STREETLAMP_HEAD_01",
                material_class: Some(WrcgMaterialClass::Emissive),
                ..Default::default()
            }),
            DonorArchetype::Emissive
        );
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "STONE_WALL_01",
                is_snow_stage: false,
                ..Default::default()
            }),
            DonorArchetype::Opaque
        );
    }

    #[test]
    fn cooked_texture_lookup_resolves_data_win32_and_orm_stem_variants() {
        let mut lookup = CookedTextureLookup::default();
        lookup.insert(
            Some("WIN32/GRAPH/PROPS/STONE_WALL_DIFF.PTX"),
            "/Game/Env/Textures/T_STONE_WALL_DIFF",
            "T_STONE_WALL_DIFF",
        );
        lookup.insert(
            Some("WIN32/GRAPH/PROPS/STONE_WALL_IOR.PTX"),
            "/Game/Env/Textures/T_STONE_WALL_IOR_L",
            "T_STONE_WALL_IOR_L",
        );

        assert_eq!(
            lookup.resolve("DATA:/Graph/Props/Stone_Wall_Diff.ptx"),
            Some(("/Game/Env/Textures/T_STONE_WALL_DIFF", "T_STONE_WALL_DIFF"))
        );
        assert_eq!(
            lookup.resolve("GRAPH\\PROPS\\STONE_WALL_IOR.PTX"),
            Some((
                "/Game/Env/Textures/T_STONE_WALL_IOR_L",
                "T_STONE_WALL_IOR_L"
            ))
        );
        assert_eq!(
            lookup.resolve("OTHER/DIR/STONE_WALL_DIFF.PTX"),
            Some(("/Game/Env/Textures/T_STONE_WALL_DIFF", "T_STONE_WALL_DIFF"))
        );
    }

    #[test]
    fn cooked_texture_lookup_marks_colliding_bark_stems_ambiguous() {
        let mut lookup = CookedTextureLookup::default();
        lookup.insert(
            Some("TREE/CRYPTOMERIAJAPONICA/TEXTURES/BARK_DIFF.PTX"),
            "/Game/Env/Textures/T_CRYPTOMERIA_BARK_DIFF",
            "T_CRYPTOMERIA_BARK_DIFF",
        );
        lookup.insert(
            Some("TREE/GINKO/TEXTURES/BARK_DIFF.PTX"),
            "/Game/Env/Textures/T_GINKO_BARK_DIFF",
            "T_GINKO_BARK_DIFF",
        );
        lookup.insert(
            Some("TREE/PINE/TEXTURES/BARK_DIFF.PTX"),
            "/Game/Env/Textures/T_PINE_BARK_DIFF",
            "T_PINE_BARK_DIFF",
        );

        assert_eq!(
            lookup.resolve("DATA:/TREE/CRYPTOMERIAJAPONICA/TEXTURES/BARK_DIFF.PTX"),
            Some((
                "/Game/Env/Textures/T_CRYPTOMERIA_BARK_DIFF",
                "T_CRYPTOMERIA_BARK_DIFF"
            ))
        );
        assert_eq!(
            lookup.resolve("DATA:/TREE/GINKO/TEXTURES/BARK_DIFF.PTX"),
            Some(("/Game/Env/Textures/T_GINKO_BARK_DIFF", "T_GINKO_BARK_DIFF"))
        );
        assert_eq!(
            lookup.resolve("DATA:/TREE/PINE/TEXTURES/BARK_DIFF.PTX"),
            Some(("/Game/Env/Textures/T_PINE_BARK_DIFF", "T_PINE_BARK_DIFF"))
        );
        assert_eq!(
            lookup.resolve("DATA:/TREE/UNKNOWN/TEXTURES/BARK_DIFF.PTX"),
            None
        );
    }

    #[test]
    fn snowbank_props_clamp_upward_shoulder_lift_while_allowing_seating() {
        // Road slab at z = 1.5 m spanning x = 0..20, y = -2..2.
        let road_tris = vec![
            ([0.0, -2.0, 1.5], [20.0, -2.0, 1.5], [20.0, 2.0, 1.5]),
            ([0.0, -2.0, 1.5], [20.0, 2.0, 1.5], [0.0, 2.0, 1.5]),
        ];
        let conformer = RoadShoulderConformer::build(&road_tris);
        // Low origin below road edge (d = 0.5 m inside the 1.0 m prop upward lift band) produces
        // positive (upward) shoulder dz.
        let low_origin = Vec3::new(10.0, 2.5, 1.25);
        assert!(
            conformer.shoulder_prop_dz_m(low_origin.x, low_origin.y, low_origin.z) > 0.05,
            "test setup requires positive shoulder dz for low snowbank origin"
        );
        for (node, psi) in [
            ("SNOW_EMBARKMENT_05", "DATA:/PROPS/SNOW_EMBARKMENT_05.PSI"),
            ("SNOWBLOCK_05", "DATA:/PROPS/SNOWBLOCK_05.PSI"),
        ] {
            let dz_up =
                compute_prop_shoulder_dz_m(Some(&conformer), node, psi, 0.0, 1.0, low_origin);
            assert_eq!(dz_up, 0.0, "{node} must never lift upward off snow roadbed");
        }
        // High origin above road edge produces negative (downward) shoulder dz, still allowed.
        let high_origin = Vec3::new(10.0, 3.0, 1.75);
        assert!(
            conformer.shoulder_prop_dz_m(high_origin.x, high_origin.y, high_origin.z) < -0.05,
            "test setup requires negative shoulder dz for high snowbank origin"
        );
        for (node, psi) in [
            ("SNOW_EMBARKMENT_05", "DATA:/PROPS/SNOW_EMBARKMENT_05.PSI"),
            ("SNOWBLOCK_05", "DATA:/PROPS/SNOWBLOCK_05.PSI"),
        ] {
            let dz_down =
                compute_prop_shoulder_dz_m(Some(&conformer), node, psi, 0.0, 1.0, high_origin);
            assert!(
                dz_down < -0.05,
                "{node} must preserve downward seating, got {dz_down}"
            );
        }
    }

    #[test]
    fn prop_and_decal_static_meshes_emit_multi_section_ue5_cw_winding() {
        let sec_a = P3dRenderSection {
            node_name: "WallBody".into(),
            pma_path: Some("WALL.PMA".into()),
            positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uv0: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: vec![0, 1, 2],
        };
        let sec_b = P3dRenderSection {
            node_name: "FenceNet".into(),
            pma_path: Some("NET.PMA".into()),
            positions: vec![[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 2.0, 1.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uv0: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: vec![0, 1, 2],
        };
        let mat_a = StaticMeshMaterialRef {
            package_path: "/Game/Test/MI_Wall".into(),
            asset_name: "MI_Wall".into(),
            slot_name: "Slot_Wall".into(),
            class_name: MaterialImportClass::MaterialInstanceConstant,
        };
        let mat_b = StaticMeshMaterialRef {
            package_path: "/Game/Test/MI_Net".into(),
            asset_name: "MI_Net".into(),
            slot_name: "Slot_Net".into(),
            class_name: MaterialImportClass::MaterialInstanceConstant,
        };
        let lod1_sec = P3dRenderSection {
            node_name: "WallBody_LOD1".into(),
            pma_path: Some("WALL.PMA".into()),
            positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uv0: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: vec![0, 1, 2],
        };
        let (sm, lmin, lmax) = build_prop_static_mesh_with_lods(
            "/Game/Test/SM_Prop",
            "SM_Prop",
            &[(mat_a.clone(), vec![sec_a]), (mat_b, vec![sec_b])],
            &[vec![(0, vec![lod1_sec])]],
            None,
        )
        .expect("prop static mesh");
        assert_eq!(sm.material_imports.len(), 2);
        assert_eq!(sm.lods.len(), 2, "expected LOD0 (2 tris) + LOD1 (1 tri)");
        assert_eq!(sm.lods[0].sections.len(), 2);
        assert_eq!(sm.lods[0].sections[0].material_index, 0);
        assert_eq!(sm.lods[0].sections[1].material_index, 1);
        assert_eq!(lmin, [0.0, 0.0, 0.0]);
        assert_eq!(lmax, [2.0, 2.0, 1.0]);
        for tri in sm.lods[0].indices.as_chunks::<3>().0 {
            let p0 = Vec3::from_array(sm.lods[0].positions[tri[0] as usize]);
            let p1 = Vec3::from_array(sm.lods[0].positions[tri[1] as usize]);
            let p2 = Vec3::from_array(sm.lods[0].positions[tri[2] as usize]);
            assert!(
                (p1 - p0).cross(p2 - p0).z < 0.0,
                "Prop upward triangle must have cross.z < 0 for UE5 LH CW winding"
            );
        }
    }

    #[test]
    fn decal_actor_spec_projects_downward_and_preserves_yaw_and_extents() {
        // Real UE5 DecalActorSpec: projects along local +X = -Z_world (`Pitch = -90°`),
        // preserves yaw & footprint half-extents (`DecalSize`) with generous depth.
        let dummy_mat = ExtractedPbrMaterial {
            source_path: "DECAL.PMA".into(),
            shader: "DECAL".into(),
            class: WrcgMaterialClass::Decal,
            diffuse_map: Some("DECAL_DIFF.PTX".into()),
            normal_map: None,
            ior_map: None,
            emissive_map: None,
            alpha_map: None,
            tint_rgba: [1.0, 1.0, 1.0, 1.0],
            uv_tiling: [1.0, 1.0, 0.0, 0.0],
            alpha_tested: false,
            two_sided: false,
            has_blend: false,
            blend_bytes: Vec::new(),
            normal_space: PmaNormalSpace::Tangent,
        };
        let flat_decal = PlacedDecalInstance {
            name: "RoadPatch".into(),
            world_transform: Mat4::from_scale_rotation_translation(
                Vec3::new(6.0, 10.0, 0.5),
                Quat::from_rotation_z(0.5),
                Vec3::new(10.0, -20.0, 5.0),
            ),
            material: dummy_mat,
            opacity: 0.75,
            sort_priority: 4,
            uv_min: [0.0, 0.0],
            uv_max: [1.0, 1.0],
            tint_rgba: [1.0, 1.0, 1.0, 1.0],
            max_visible_distance: Some(200.0),
            is_puddle: false,
        };
        let spec = build_decal_actor_spec(
            7,
            &flat_decal,
            "/Game/Test/MI_Decal".into(),
            "MI_Decal".into(),
            [0.0, 0.0, 0.0],
        );
        let d_mat = ue_rotator_deg_to_mat3(spec.rotation);
        // Projection axis (local +X) MUST point straight down `-Z_world`.
        assert!(
            (d_mat.x_axis - DVec3::new(0.0, 0.0, -1.0)).length() < 1e-6,
            "DecalActor must project along -Z_world, got {:?}",
            d_mat.x_axis
        );
        // Local +Z aligns with rotated WRCG +X in UE LH coords (`yaw = -0.5 rad`).
        let (s, c) = (-0.5f64).sin_cos();
        assert!(
            (d_mat.z_axis - DVec3::new(c, s, 0.0)).length() < 1e-5,
            "DecalActor yaw axis mismatch: got {:?}",
            d_mat.z_axis
        );
        let sz = spec.decal_size_cm.expect("decal_size_cm");
        assert!((sz[0] - 25.0).abs() < 1e-3);
        assert!((sz[1] - 500.0).abs() < 1e-3);
        assert!((sz[2] - 300.0).abs() < 1e-3);
        assert_eq!(spec.sort_order, 4);
        assert_eq!(spec.fade_screen_size, Some(0.0005));
        assert!(spec.decal_color.is_some_and(|c| (c[3] - 0.75).abs() < 1e-5));
    }

    #[test]
    fn decal_plm_signed_half_tint_remaps_to_unit_neutral_without_blowout() {
        // KT `127/255 ~= 0.498` neutral signed tint recovers ~1.0x luminance (no muddy brown crush).
        let neutral = effective_decal_color_rgba([0.498, 0.498, 0.498, 1.0]);
        assert!(
            (neutral[0] - 0.996).abs() < 1e-4
                && (neutral[1] - 0.996).abs() < 1e-4
                && (neutral[2] - 0.996).abs() < 1e-4
                && (neutral[3] - 1.0).abs() < 1e-6,
            "0.498 neutral signed tint must remap to ~1.0, got {neutral:?}"
        );
        assert!(!is_non_neutral_tint(neutral));

        // Neutral 0.5 and explicit 1.0 white tints both map to 1.0 (no white-box blowout).
        assert_eq!(
            effective_decal_color_rgba([0.5, 0.5, 0.5, 1.0]),
            [1.0, 1.0, 1.0, 1.0]
        );
        let white = effective_decal_color_rgba([1.0, 1.0, 1.0, 1.0]);
        assert_eq!(white, [1.0, 1.0, 1.0, 1.0]);

        // Slightly warm signed tints (<= 0.75) scale 2x cleanly without a 0.55 cliff or 1.0 clamp.
        let warm = effective_decal_color_rgba([0.52, 0.50, 0.45, 0.8]);
        assert!(
            (warm[0] - 1.04).abs() < 1e-6
                && (warm[1] - 1.0).abs() < 1e-6
                && (warm[2] - 0.90).abs() < 1e-6
                && (warm[3] - 0.8).abs() < 1e-6,
            "warm signed tint mismatch: {warm:?}"
        );

        // KT `DECAL.PFX` > 0.55 neutral tints (`POTHOLE_07 = 0.578125`, `POTHOLE_08 = 0.625`)
        // stay on the 2x curve instead of dropping by -42% across the old 0.55 cliff.
        let pothole07 = effective_decal_color_rgba([0.578_125, 0.578_125, 0.578_125, 1.0]);
        assert!(
            (pothole07[0] - 1.156_25).abs() < 1e-5,
            "0.578125 must map to ~1.15625, got {pothole07:?}"
        );
        let pothole08 = effective_decal_color_rgba([0.625, 0.625, 0.625, 1.0]);
        assert!(
            (pothole08[0] - 1.25).abs() < 1e-5,
            "0.625 must map to ~1.25, got {pothole08:?}"
        );
        let mid_blend = effective_decal_color_rgba([0.85, 0.85, 0.85, 1.0]);
        assert!(
            (mid_blend[0] - 1.275).abs() < 1e-5,
            "0.85 neutral tint must smoothly blend between 0.75 and 0.95, got {mid_blend:?}"
        );

        // Dark tire/skid signed tints scale 2x without a synthetic floor.
        let dark = effective_decal_color_rgba([0.218_75; 4]);
        assert!(
            (dark[0] - 0.437_5).abs() < 1e-6 && (dark[3] - 0.218_75).abs() < 1e-6,
            "dark signed tint mismatch: {dark:?}"
        );

        // Explicit bright saturated colored tints (max > 0.75, sat > 0.25) pass through unscaled.
        let colored = effective_decal_color_rgba([0.8, 0.4, 0.2, 1.0]);
        assert_eq!(colored, [0.8, 0.4, 0.2, 1.0]);
    }

    #[test]
    fn tarmac_puddle_decal_cooks_with_matte_roughness_not_gloss_clamp() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("workspace root");
        let pool = DonorClonerPool::open(root);
        if pool.cloner_for(DonorArchetype::Decal).is_none() {
            return;
        }
        let tmp = std::env::temp_dir().join("acr_builder_puddle_matte_roughness_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        fs::create_dir_all(&tmp).expect("create temp dir");
        let mut cache = PbrMaterialCache::new(
            &pool,
            tmp.clone(),
            "/Game/Environments/Test/Materials".to_string(),
        );
        let (_, obj) = cache
            .get_or_cook(&CachedMaterialSpec {
                archetype: DonorArchetype::Decal,
                name_hint: "TARMAC_DECAL_PUDDLE_01",
                prefix: "MI_TestDecal",
                diffuse: Some((
                    "/Game/Environments/Test/Textures/T_TARMAC_DECAL_PUDDLE_01_DIFF",
                    "T_TARMAC_DECAL_PUDDLE_01_DIFF",
                )),
                normal: None,
                orm: None,
                emissive: None,
                emissive_color: None,
                tint_rgba: None,
                uv_tiling: None,
            })
            .expect("cook puddle decal MIC")
            .expect("puddle decal MIC pair");
        let rt = MaterialInstanceCloner::open_donor(&tmp.join(format!("{obj}.uasset")))
            .expect("reparse puddle decal MIC");
        let params = rt.inspect_parameters();
        let r_max = match params.get("RoughnessMax") {
            Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) => *value,
            other => panic!("puddle decal MIC missing RoughnessMax: {other:?}"),
        };
        assert!(
            r_max >= 0.85,
            "TARMAC_DECAL_PUDDLE_01 must cook with matte RoughnessMax >= 0.85 (not 0.18), got {r_max}"
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn cook_decal_test_params(
        cache: &mut PbrMaterialCache<'_>,
        dir: &Path,
        name_hint: &str,
        prefix: &str,
        diffuse: (&str, &str),
        normal: Option<(&str, &str)>,
    ) -> BTreeMap<String, ue_asset::material::MaterialParamValue> {
        let (_, obj) = cache
            .get_or_cook(&CachedMaterialSpec {
                archetype: DonorArchetype::Decal,
                name_hint,
                prefix,
                diffuse: Some(diffuse),
                normal,
                orm: None,
                emissive: None,
                emissive_color: None,
                tint_rgba: None,
                uv_tiling: None,
            })
            .expect("cook decal MIC")
            .expect("decal MIC pair");
        MaterialInstanceCloner::open_donor(&dir.join(format!("{obj}.uasset")))
            .expect("reparse decal MIC")
            .inspect_parameters()
    }

    fn assert_decal_tex_name(
        params: &BTreeMap<String, ue_asset::material::MaterialParamValue>,
        slot: &str,
        expected: &str,
    ) {
        assert!(
            matches!(
                params.get(slot),
                Some(ue_asset::material::MaterialParamValue::Texture { object_name, .. })
                    if object_name == expected
            ),
            "expected {slot}={expected}, got {:?}",
            params.get(slot)
        );
    }

    fn assert_decal_scalar(
        params: &BTreeMap<String, ue_asset::material::MaterialParamValue>,
        name: &str,
        expected: f32,
    ) {
        assert!(
            matches!(
                params.get(name),
                Some(ue_asset::material::MaterialParamValue::Scalar { value, .. })
                    if (*value - expected).abs() < 1e-4
            ),
            "expected {name}={expected}, got {:?}",
            params.get(name)
        );
    }

    #[test]
    fn decal_dry_vs_wet_bindings_and_flat_normal_fallback() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("workspace root");
        let pool = DonorClonerPool::open(root);
        if pool.cloner_for(DonorArchetype::Decal).is_none() {
            return;
        }
        let tmp = std::env::temp_dir().join("acr_builder_decal_dry_wet_bindings_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        fs::create_dir_all(&tmp).expect("create temp dir");
        let flat_n = (
            "/Game/Environments/Test/Textures/T_TestFlatNormal".to_string(),
            "T_TestFlatNormal".to_string(),
        );
        let matte_l = (
            "/Game/Environments/Test/Textures/T_TestDefaultMatteL".to_string(),
            "T_TestDefaultMatteL".to_string(),
        );
        let ue_base = "/Game/Environments/Test/Materials".to_string();

        let mut dry_tarmac_cache = PbrMaterialCache::new(&pool, tmp.clone(), ue_base.clone())
            .with_default_flat_normal(Some(flat_n.clone()))
            .with_default_matte_orm(Some(matte_l.clone()))
            .with_decal_surface_shading(DecalSurfaceShading::DryTarmac);
        let dry_p = cook_decal_test_params(
            &mut dry_tarmac_cache,
            &tmp,
            "TYREMARK_NO_NRM",
            "MI_TestDryTarmac",
            ("/Game/Environments/Test/Textures/T_Tyre_B", "T_Tyre_B"),
            None,
        );
        assert_decal_tex_name(&dry_p, "Normal", "T_TestFlatNormal");
        assert_decal_tex_name(&dry_p, "ORM", "T_TestDefaultMatteL");
        assert_decal_scalar(&dry_p, "Specular", DRY_TARMAC_DECAL_SPECULAR);
        assert_decal_scalar(&dry_p, "RoughnessMin", DRY_TARMAC_DECAL_ROUGHNESS_MIN);
        assert_decal_scalar(&dry_p, "RoughnessMax", DRY_TARMAC_DECAL_ROUGHNESS_MAX);

        let dry_custom_p = cook_decal_test_params(
            &mut dry_tarmac_cache,
            &tmp,
            "PATCH_WITH_NRM",
            "MI_TestDryTarmac",
            ("/Game/Environments/Test/Textures/T_Patch_B", "T_Patch_B"),
            Some(("/Game/Environments/Test/Textures/T_Patch_N", "T_Patch_N")),
        );
        assert_decal_tex_name(&dry_custom_p, "Normal", "T_Patch_N");

        let mut dry_gravel_cache = PbrMaterialCache::new(&pool, tmp.clone(), ue_base.clone())
            .with_default_flat_normal(Some(flat_n.clone()))
            .with_default_matte_orm(Some(matte_l.clone()))
            .with_decal_surface_shading(DecalSurfaceShading::DryGravelOrSnow);
        let dry_gravel_p = cook_decal_test_params(
            &mut dry_gravel_cache,
            &tmp,
            "GRAVEL_TYREMARK_NO_NRM",
            "MI_TestDryGravel",
            (
                "/Game/Environments/Test/Textures/T_GravelTyre_B",
                "T_GravelTyre_B",
            ),
            None,
        );
        assert_decal_tex_name(&dry_gravel_p, "Normal", "T_TestFlatNormal");
        assert_decal_tex_name(&dry_gravel_p, "ORM", "T_TestDefaultMatteL");
        assert_decal_scalar(&dry_gravel_p, "Specular", DRY_GRAVEL_DECAL_SPECULAR);
        assert_decal_scalar(
            &dry_gravel_p,
            "RoughnessMin",
            DRY_GRAVEL_DECAL_ROUGHNESS_MIN,
        );
        assert_decal_scalar(
            &dry_gravel_p,
            "RoughnessMax",
            DRY_GRAVEL_DECAL_ROUGHNESS_MAX,
        );

        let mut wet_cache = PbrMaterialCache::new(&pool, tmp.clone(), ue_base)
            .with_default_flat_normal(Some(flat_n))
            .with_default_matte_orm(Some(matte_l))
            .with_decal_surface_shading(DecalSurfaceShading::Wet);
        let wet_p = cook_decal_test_params(
            &mut wet_cache,
            &tmp,
            "WET_PUDDLE_NO_NRM",
            "MI_TestWet",
            ("/Game/Environments/Test/Textures/T_Puddle_B", "T_Puddle_B"),
            None,
        );
        assert_decal_tex_name(&wet_p, "Normal", "T_TestFlatNormal");
        assert_decal_tex_name(&wet_p, "ORM", "T_TestDefaultMatteL");
        assert!(!wet_p.contains_key("Specular"));
        // Wet stage preserves donor's zero-masked `RoughnessMin = 0.0` (omitted from bytes).
        assert!(!wet_p.contains_key("RoughnessMin"));
        assert_decal_scalar(&wet_p, "RoughnessMax", 1.0);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn decal_surface_shading_scalar_overrides_contract() {
        assert_eq!(
            DecalSurfaceShading::DryTarmac.scalar_overrides(),
            (Some(0.34), Some(0.72), Some(0.96))
        );
        assert_eq!(
            DecalSurfaceShading::DryGravelOrSnow.scalar_overrides(),
            (Some(0.24), Some(0.76), Some(0.98))
        );
        assert_eq!(
            DecalSurfaceShading::Wet.scalar_overrides(),
            (None, None, None)
        );
    }

    #[test]
    fn cloth_fence_ribbon_static_mesh_builds_no_collision_world_uv_ribbon() {
        let fence = ClothFenceIr {
            name: "DE_FENCE_01".into(),
            kind: "NetCloth".into(),
            material_pma: "WIN32/GRAPH/RAILCLONE/NET_TAPE/PMA/DE_FENCE.PMA".into(),
            material: Some(ExtractedPbrMaterial {
                source_path: "WIN32/GRAPH/RAILCLONE/NET_TAPE/PMA/DE_FENCE.PMA".into(),
                shader: "CLOTH".into(),
                class: WrcgMaterialClass::PropMaskedTwoSided,
                diffuse_map: Some("WIN32/GRAPH/RAILCLONE/NET_TAPE/PTX/DE_NET_DIFF.PTX".into()),
                normal_map: None,
                ior_map: None,
                emissive_map: None,
                alpha_map: None,
                tint_rgba: [1.0, 1.0, 1.0, 1.0],
                uv_tiling: [1.0, 0.12, 1.0, 0.15],
                alpha_tested: true,
                two_sided: true,
                has_blend: false,
                blend_bytes: Vec::new(),
                normal_space: PmaNormalSpace::Tangent,
            }),
            points_wrcg_m: vec![[0.0, 0.0, 10.0], [3.0, 0.0, 10.0], [6.0, 0.0, 10.2]],
            height_m: 1.2,
            panel_width_m: 3.0,
            panel_count: 2,
        };
        let mat_ref = StaticMeshMaterialRef {
            package_path: "/Game/Test/MI_Cloth".into(),
            asset_name: "MI_Cloth".into(),
            slot_name: "ClothMat".into(),
            class_name: MaterialImportClass::MaterialInstanceConstant,
        };
        let (sm, origin_cm) = build_cloth_fence_ribbon_static_mesh(
            "/Game/Test/SM_Cloth",
            "SM_Cloth",
            &mat_ref,
            &fence,
            [0.0, 0.0, 0.0],
        )
        .expect("cloth ribbon mesh");
        assert!((origin_cm[0] - 300.0).abs() < 1e-3);
        assert_eq!(sm.lods[0].indices.len(), 12); // 2 panels * 2 tris * 3 indices
        assert!(
            !sm.lods[0].sections[0]
                .flags
                .contains(ue_asset::static_mesh::StaticMeshSectionFlags::ENABLE_COLLISION)
        );
        assert_eq!(sm.body_setup.box_elems.len(), 0);
        assert_eq!(sm.body_setup.sphyl_elems.len(), 0);
        // Check vertical rise (120 cm) and atlas V-strip [0.15 .. 0.27] + U repeat [0 .. 2.0].
        assert!((sm.lods[0].positions[3][2] - sm.lods[0].positions[0][2] - 120.0).abs() < 1e-3);
        assert!((sm.lods[0].uvs[0][0][1] - 0.27).abs() < 1e-4);
        assert!((sm.lods[0].uvs[3][0][1] - 0.15).abs() < 1e-4);
        assert!((sm.lods[0].uvs[5][0][0] - 2.0).abs() < 0.02);
    }

    #[test]
    fn pbr_material_cache_binds_default_matte_orm_when_orm_is_none() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("workspace root");
        let pool = DonorClonerPool::open(root);
        if !pool.has_any() {
            return;
        }
        let tmp = std::env::temp_dir().join("acr_builder_matte_orm_fallback_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        fs::create_dir_all(&tmp).expect("create temp dir");

        let default_orm = (
            "/Game/Environments/Test/Textures/T_TestDefaultMatteL".to_string(),
            "T_TestDefaultMatteL".to_string(),
        );
        let mut cache = PbrMaterialCache::new(
            &pool,
            tmp.clone(),
            "/Game/Environments/Test/Materials".to_string(),
        )
        .with_default_matte_orm(Some(default_orm.clone()));

        let (_, obj) = cache
            .get_or_cook(&CachedMaterialSpec {
                archetype: DonorArchetype::MaskedTwoSided,
                name_hint: "FLAG_NO_ORM",
                prefix: "MI_Test",
                diffuse: Some(("/Game/Environments/Test/Textures/T_FlagDiff", "T_FlagDiff")),
                normal: None,
                orm: None,
                emissive: None,
                emissive_color: None,
                tint_rgba: None,
                uv_tiling: None,
            })
            .expect("clone flag MIC")
            .expect("flag MIC pair");

        let rt = MaterialInstanceCloner::open_donor(&tmp.join(format!("{obj}.uasset")))
            .expect("reparse flag MIC");
        let params = rt.inspect_parameters();
        let has_default_orm = params.values().any(|v| {
            matches!(
                v,
                ue_asset::material::MaterialParamValue::Texture { object_name, .. }
                    if object_name == "T_TestDefaultMatteL"
            )
        });
        assert!(
            has_default_orm,
            "flag/fence MIC with orm=None MUST bind T_TestDefaultMatteL instead of dark donor _L; params={params:?}"
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn official_donor_cloner_pool_clones_all_four_archetypes_when_repo_donors_present() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("workspace root");
        let pool = DonorClonerPool::open(root);
        if !pool.has_any() {
            return;
        }
        let tmp = std::env::temp_dir().join("acr_builder_donor_pool_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        fs::create_dir_all(&tmp).expect("create temp dir");

        for (tag, arch) in [
            ("Opaque", DonorArchetype::Opaque),
            ("TintedOpaque", DonorArchetype::TintedOpaque),
            ("Masked", DonorArchetype::MaskedTwoSided),
            ("Decal", DonorArchetype::Decal),
            ("Snow", DonorArchetype::Snow),
            ("AsphaltRoad", DonorArchetype::AsphaltRoad),
            ("GravelRoad", DonorArchetype::GravelRoad),
            ("Water", DonorArchetype::Water),
            ("Emissive", DonorArchetype::Emissive),
        ] {
            let obj = format!("MI_Test_{tag}");
            let pkg = format!("/Game/Environments/Test/Materials/{obj}");
            let tint = if arch == DonorArchetype::TintedOpaque {
                Some([1.0, 0.839, 0.090, 1.0])
            } else {
                None
            };
            let req = TextureCloneRequest {
                target_package_path: pkg,
                target_object_name: obj.clone(),
                diffuse: Some((
                    "/Game/Environments/Test/Textures/T_Diff".into(),
                    "T_Diff".into(),
                )),
                normal: Some((
                    "/Game/Environments/Test/Textures/T_Nrm".into(),
                    "T_Nrm".into(),
                )),
                orm: Some((
                    "/Game/Environments/Test/Textures/T_Orm_L".into(),
                    "T_Orm_L".into(),
                )),
                tint_rgba: tint,
                ..Default::default()
            };
            let out = tmp.join(format!("{obj}.uasset"));
            let written = pool
                .clone_and_write(arch, &req, &out)
                .expect("clone official donor");
            assert!(written, "expected donor write for {tag}");
            assert!(out.is_file(), "missing .uasset for {tag}");
            assert!(
                out.with_extension("uexp").is_file(),
                "missing .uexp for {tag}"
            );
            if arch == DonorArchetype::TintedOpaque {
                let rt = MaterialInstanceCloner::open_donor(&out).expect("reparse tinted MIC");
                let params = rt.inspect_parameters();
                assert!(
                    matches!(
                        params.get("Simple_BaseColorTintMultiply"),
                        Some(ue_asset::material::MaterialParamValue::Vector { value, .. })
                            if (value[0] - 1.0).abs() < 1e-3
                                && (value[1] - 0.839).abs() < 1e-3
                                && (value[2] - 0.090).abs() < 1e-3
                    ),
                    "TintedOpaque must preserve vivid tent Simple_BaseColorTintMultiply, got {:?}",
                    params.get("Simple_BaseColorTintMultiply")
                );
                assert!(
                    matches!(
                        params.get("Global_ColorIntensity"),
                        Some(ue_asset::material::MaterialParamValue::Scalar { value, .. })
                            if (*value - 1.0).abs() < 1e-4
                    ),
                    "TintedOpaque must normalize Global_ColorIntensity to 1.0, got {:?}",
                    params.get("Global_ColorIntensity")
                );
            }
        }
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn excluded_static_props_strip_frozen_humans_and_wrcg_grass_cards_and_wide_sign_snaps_on_slope()
    {
        assert!(is_foliage_hism_prop(
            "MARSHAL_WOMAN_01",
            "WIN32/GRAPH/MARSHAL_WOMAN_01.PSI"
        ));
        assert!(is_foliage_hism_prop(
            "PLOT_PUBLIC",
            "WIN32/GRAPH/PLOT_PUBLIC.PSI"
        ));
        assert!(is_foliage_hism_prop(
            "CUTGRASS01",
            "WIN32/GRAPH/CUTGRASS_MIDDLEPATCH02.PSI"
        ));
        assert!(is_foliage_hism_prop(
            "MEADOWGRASS",
            "WIN32/GRAPH/WILDGRASS_MIDDLEPATCH_01.PSI"
        ));
        // Real sponsor signs/barriers/tents must NEVER be excluded!
        assert!(!is_foliage_hism_prop(
            "DE_BANNER_EIBACH",
            "WIN32/GRAPH/DE_BANNER_EIBACH.PSI"
        ));
        assert!(!is_foliage_hism_prop(
            "GENERIC_TENT_BELL",
            "WIN32/GRAPH/GENERIC_TENT_BELL.PSI"
        ));

        // Wide 3 m billboard on a sloped terrain (`z = 10 + 0.1*x`): left end at x=1 (z=10.1),
        // right end at x=4 (z=10.4), placed at center z=10.25 -> snaps down to 10.1 - 0.04 = 10.06 m!
        let pos = [[0.0f32, 0.0, 10.0], [10.0, 0.0, 11.0], [0.0, 10.0, 10.0]];
        let sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2]], &[0]);
        let xf = Mat4::from_translation(Vec3::new(2.5, 1.0, 10.25));
        let snapped = snap_wide_roadside_prop_z_cm(
            &sampler,
            xf,
            [-1.5, -0.1, -0.24],
            [1.5, 0.1, 1.35],
            0.0,
            1025.0,
        );
        assert!(
            (snapped - 1006.0).abs() < 1e-2,
            "expected wide sign to anchor to lower slope end -4 cm (1006 cm), got {snapped}"
        );
    }

    fn make_quad_section(a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3]) -> P3dRenderSection {
        P3dRenderSection {
            node_name: "wall".to_string(),
            pma_path: None,
            positions: vec![a, b, c, d],
            normals: vec![[0.0, 1.0, 0.0]; 4],
            uv0: vec![[0.0, 0.0]; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
        }
    }

    fn synthetic_prop_mesh_info(
        local_min_m: [f32; 3],
        local_max_m: [f32; 3],
        waist_wall_ratio: f32,
    ) -> CookedPropMeshInfo {
        CookedPropMeshInfo {
            pkg_path: String::new(),
            mesh_name: String::new(),
            local_min_m,
            local_max_m,
            lod0_tris: 0,
            lod0_max_dim_m: (local_max_m[0] - local_min_m[0])
                .max(local_max_m[1] - local_min_m[1])
                .max(local_max_m[2] - local_min_m[2])
                .into(),
            far_lod_triangles: None,
            waist_wall_ratio,
            material_slots: Vec::new(),
        }
    }

    fn make_canopy_and_bldg_waist_ratios() -> (f32, f32) {
        let dummy_mat = StaticMeshMaterialRef {
            package_path: "/Game/Test/M".to_string(),
            asset_name: "M".to_string(),
            slot_name: "M".to_string(),
            class_name: MaterialImportClass::MaterialInstanceConstant,
        };
        let q = make_quad_section;
        // Open 3x3x2.6 m canopy: roof slab at z=2.2..2.6 and 2 thin 0.04 m front legs -> ratio < 0.15.
        let canopy_secs = vec![
            q(
                [-1.5, -1.5, 2.4],
                [1.5, -1.5, 2.4],
                [1.5, 1.5, 2.4],
                [-1.5, 1.5, 2.4],
            ),
            q(
                [-1.5, -1.5, 0.0],
                [-1.46, -1.5, 0.0],
                [-1.46, -1.5, 2.4],
                [-1.5, -1.5, 2.4],
            ),
            q(
                [1.46, -1.5, 0.0],
                [1.5, -1.5, 0.0],
                [1.5, -1.5, 2.4],
                [1.46, -1.5, 2.4],
            ),
        ];
        let canopy_ratio = compute_waist_wall_ratio(
            &[(dummy_mat.clone(), canopy_secs)],
            [-1.5, -1.5, 0.0],
            [1.5, 1.5, 2.6],
        );
        // Closed 4x4x6 m building with full-height 2-tri walls spanning z=0..6 (centroid z=3 > 1.7!).
        let bldg_secs = vec![
            q(
                [-2.0, -2.0, 0.0],
                [2.0, -2.0, 0.0],
                [2.0, -2.0, 6.0],
                [-2.0, -2.0, 6.0],
            ),
            q(
                [2.0, -2.0, 0.0],
                [2.0, 2.0, 0.0],
                [2.0, 2.0, 6.0],
                [2.0, -2.0, 6.0],
            ),
        ];
        let bldg_ratio = compute_waist_wall_ratio(
            &[(dummy_mat, bldg_secs)],
            [-2.0, -2.0, 0.0],
            [2.0, 2.0, 6.0],
        );
        (canopy_ratio, bldg_ratio)
    }

    #[test]
    fn build_prop_obstacle_obb_filters_canopies_chairs_sticks_and_keeps_solid_buildings() {
        let (canopy_ratio, bldg_ratio) = make_canopy_and_bldg_waist_ratios();
        assert!(
            canopy_ratio < CANOPY_MAX_WAIST_WALL_RATIO,
            "ratio={canopy_ratio}"
        );
        let canopy_mesh =
            synthetic_prop_mesh_info([-1.5, -1.5, 0.0], [1.5, 1.5, 2.6], canopy_ratio);
        assert!(
            build_prop_obstacle_obb(&canopy_mesh, Mat4::IDENTITY, 0.0, "CANOPY.PSI", "Canopy")
                .is_none()
        );
        assert!(
            bldg_ratio >= 0.45,
            "full-height building walls overlapping waist band must score >= 0.45, got {bldg_ratio}"
        );
        let bldg_mesh = synthetic_prop_mesh_info([-2.0, -2.0, 0.0], [2.0, 2.0, 6.0], bldg_ratio);
        let rot = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_4);
        let obb = build_prop_obstacle_obb(&bldg_mesh, rot, 0.2, "BUILDING.PSI", "Bldg").unwrap();
        assert!((obb.min_z_m - 0.2).abs() < 1e-4 && (obb.max_z_m - 6.2).abs() < 1e-4);
        assert!(
            (obb.half_extents_m[0] - 2.0).abs() < 1e-4
                && (obb.half_extents_m[1] - 2.0).abs() < 1e-4
        );
        assert!(
            build_prop_obstacle_obb(&bldg_mesh, Mat4::IDENTITY, 0.0, "CHAISE_1.PSI", "Chair")
                .is_none()
        );
        assert!(
            build_prop_obstacle_obb(&bldg_mesh, Mat4::IDENTITY, 0.0, "STICK02.PSI", "Stick")
                .is_none()
        );
        let tiny_mesh = synthetic_prop_mesh_info([-0.08, -0.08, 0.0], [0.08, 0.08, 1.0], 1.0);
        assert!(
            build_prop_obstacle_obb(&tiny_mesh, Mat4::IDENTITY, 0.0, "MARKER.PSI", "Marker")
                .is_none()
        );
        // Tall sloped solid rocks/cliffs/boulders stay in prop_obstacles even with low waist wall ratio,
        // but MUST carry is_building == false so far-forest/PWS tall trees are never stripped across them.
        let cliff_mesh = synthetic_prop_mesh_info([-2.5, -2.5, 0.0], [2.5, 2.5, 4.0], 0.04);
        for (psi, node) in [
            ("MEDITERRANEAN_NORDIC_CLIFF_03_01.PSI", "CLIFF_03"),
            ("RIVER_ROCK01.PSI", "RIVER_ROCK"),
            ("BOULDER_BIG.PSI", "BOULDER"),
        ] {
            let obb = build_prop_obstacle_obb(&cliff_mesh, Mat4::IDENTITY, 0.0, psi, node)
                .unwrap_or_else(|| {
                    panic!("solid rock/cliff '{psi}' must remain in prop_obstacles")
                });
            assert!(
                !obb.is_building,
                "solid rock/cliff '{psi}' must have is_building == false"
            );
        }
        let house_obb =
            build_prop_obstacle_obb(&bldg_mesh, Mat4::IDENTITY, 0.0, "HOUSE_01.PSI", "House_145")
                .expect("house must remain in prop_obstacles");
        assert!(house_obb.is_building);
    }

    #[test]
    fn breakable_classification_thin_post_box_and_chaos_support_slab_alignment() {
        let stick = classify_breakable_prop("STICK02_01", "DATA:/PROPS/STICK02.PSI", false)
            .expect("STICK02 must be breakable");
        assert_eq!(
            (stick.mass_kg, stick.physmat_name, stick.is_thin_post),
            (2.5, "PM_WallWood", true)
        );
        // Giant hay bales stay solid StaticMeshActors in BakedData (PM_DynamicHay), never dynamic.
        for (node, psi) in [
            ("HAYSTACK_04", "DATA:/PROPS/HAYSTACK.PSI"),
            ("CMN_HAYSTACK_ADAC", "DATA:/PROPS/CMN_HAYSTACK_ADAC.PSI"),
            (
                "CMN_WHITE_PLASTIC_HAYBALL",
                "DATA:/PROPS/CMN_WHITE_PLASTIC_HAYBALL.PSI",
            ),
            ("HAYBALL_01", "DATA:/PROPS/HAYBALL_01.PSI"),
            ("HAYBALE_02", "DATA:/PROPS/HAYBALE_02.PSI"),
        ] {
            assert_eq!(
                classify_breakable_prop(node, psi, true),
                None,
                "{node} must remain solid in BakedData"
            );
        }
        // 7 m metal flagpoles (`FLAG_01_METAL_*`) must never convert into 5 kg breakables.
        assert_eq!(
            classify_breakable_prop("FLAG_01_METAL_BE", "DATA:/PROPS/FLAG_01_METAL_BE.PSI", true),
            None,
            "FLAG_01_METAL_* must remain static, never breakable"
        );
        let flag = classify_breakable_prop(
            "FLAG_BEACH_SMALL_BE",
            "DATA:/PROPS/FLAG_BEACH_SMALL_BE.PSI",
            true,
        )
        .expect("lightweight beach FLAG must be breakable");
        assert_eq!(
            (flag.mass_kg, flag.physmat_name, flag.is_thin_post),
            (5.0, "PM_WallMetalPole", true)
        );
        let arrow = classify_breakable_prop(
            "SIGN_REDWHITE_ARROW_BRK",
            "DATA:/PROPS/SIGN_REDWHITE_ARROW_BRK.PSI",
            true,
        )
        .expect("arrow post must be breakable");
        assert_eq!(
            (arrow.mass_kg, arrow.physmat_name, arrow.is_thin_post),
            (6.0, "PM_WallMetalPole", true)
        );
        // Static landmarks/structures must NEVER become dynamic even if flagged dynamic.
        for (node, psi) in [
            ("HOUSE_01", "DATA:/BUILDINGS/HOUSE_01.PSI"),
            ("SMALL_WALL_STONE_02", "DATA:/PROPS/SMALL_WALL_STONE_02.PSI"),
            ("SMALLHIGHWAY", "DATA:/PROPS/SMALLHIGHWAY.PSI"),
            ("BRIDGE_01", "DATA:/PROPS/BRIDGE_01.PSI"),
            ("CMN_COMBI_01", "DATA:/VEHICLES/CMN_COMBI.PSI"),
            ("MOUNTAIN_ROCK_05", "DATA:/PROPS/MOUNTAIN_ROCK_05.PSI"),
            (
                "SM_ADVERTISINGBALLOON",
                "DATA:/PROPS/ADVERTISINGBALLOON.PSI",
            ),
            ("SM_ARCH_START_DE", "DATA:/PROPS/ARCH_START_DE.PSI"),
            ("SM_TENT_01_05", "DATA:/PROPS/TENT_01_05.PSI"),
        ] {
            assert!(
                classify_breakable_prop(node, psi, true).is_none(),
                "{node} ({psi}) must stay static"
            );
        }

        // Thin post converts wide intact box into 16x16 cm pole box.
        let wide_box = P3dLocalBox {
            local_transform: Mat4::from_translation(Vec3::new(0.0, 0.0, 0.8)),
            half_extents: [0.6, 0.4, 0.8],
        };
        let post_body =
            build_breakable_body_setup(&[wide_box], [-0.6, -0.4, 0.0], [0.6, 0.4, 1.6], true);
        assert_eq!(post_body.collision_profile, "BlockAll");
        assert_eq!(post_body.box_elems.len(), 1);
        assert_eq!(
            (post_body.box_elems[0].x, post_body.box_elems[0].y),
            (16.0, 16.0)
        );
        assert!((post_body.box_elems[0].z - 160.0).abs() < 1e-3);

        // Non-post intact box converts WRCG m -> UE5 cm (full lengths, Y negated).
        let banner_body =
            build_breakable_body_setup(&[wide_box], [-0.6, -0.4, 0.0], [0.6, 0.4, 1.6], false);
        assert_eq!(banner_body.collision_profile, "BlockAll");
        assert!((banner_body.box_elems[0].x - 120.0).abs() < 1e-3);
        assert!((banner_body.box_elems[0].y - 80.0).abs() < 1e-3);
        assert!((banner_body.box_elems[0].z - 160.0).abs() < 1e-3);

        // Empty intact boxes fall back to mesh AABB.
        let fallback_body =
            build_breakable_body_setup(&[], [-1.0, 0.0, 0.0], [1.0, 0.5, 1.0], false);
        assert_eq!(fallback_body.box_elems.len(), 1);
        assert!((fallback_body.box_elems[0].center[1] + 25.0).abs() < 1e-3);

        // Chaos support slab groups same 8 m cell and sinks top face 1.5 cm beneath surface.
        let slabs =
            build_chaos_support_slabs(&[[1.0, 2.0, 10.0], [3.0, 4.0, 10.0]], None, [0.0; 3]);
        assert_eq!(slabs.len(), 1);
        assert_eq!(slabs[0].size_cm, [1_000.0, 1_000.0, 50.0]);
        assert!((slabs[0].center_cm[2] - (1000.0 - 25.0 - 1.5)).abs() < 1e-3);
    }

    #[test]
    fn exotic_plm_flora_routes_to_native_keys_while_walls_and_eu_trees_stay_unchanged() {
        for (node, psi, expected) in [
            (
                "CACTUS_MX_01_01",
                "WIN32/GRAPH/VEGETATIONS/CACTUS_MX_01_01.PSI",
                "native_flora:CACTUS_MX_01_01",
            ),
            (
                "MESQUITE_01",
                "WIN32/GRAPH/VEGETATIONS/MESQUITE_01.PSI",
                "native_flora:MESQUITE_01",
            ),
            ("Acacia_03", "WIN32/TREE/ACACIA.PSI", "native_flora:ACACIA"),
            ("Baobab_01", "WIN32/TREE/BAOBAB.PSI", "native_flora:BAOBAB"),
            (
                "EUPHORBE_CANDELABRE_02",
                "WIN32/TREE/EUPHORBIAINGENS.PSI",
                "native_flora:EUPHORBIAINGENS",
            ),
            (
                "Tipuana_01",
                "WIN32/TREE/TIPUANA_01.PSI",
                "native_flora:TIPUANA_01",
            ),
            ("OAK_01", "DATA:/PROPS/OAK_01.PSI", "oak"),
            ("PINE_02", "DATA:/PROPS/PINE_02.PSI", "pine"),
            ("SPRUCE_03", "DATA:/PROPS/SPRUCE_03.PSI", "pine"),
        ] {
            assert_eq!(
                classify_foliage_hism_species_key(node, psi).as_deref(),
                Some(expected),
                "{node} ({psi})"
            );
            assert!(is_foliage_hism_prop(node, psi), "{node} must route to HISM");
        }

        // Kenya bamboo walls are man-made structures, never native flora.
        assert_eq!(
            classify_foliage_hism_species_key(
                "WALL_BAMBOO_01_MIDDLE01",
                "WIN32/PROPS/WALL_BAMBOO_01_MIDDLE01.PSI"
            ),
            None
        );
        assert!(!is_foliage_hism_prop(
            "WALL_BAMBOO_01_MIDDLE01",
            "WIN32/PROPS/WALL_BAMBOO_01_MIDDLE01.PSI"
        ));
    }

    #[test]
    fn native_flora_material_routing_billboard_lod_skip_and_ue_bounds() {
        let bark = ExtractedPbrMaterial {
            source_path: "WIN32/VEG/FOLIAGE/ACACIA_BARK.PMA".into(),
            shader: "VegetationBark".into(),
            class: WrcgMaterialClass::Foliage,
            alpha_tested: false,
            two_sided: true,
            diffuse_map: None,
            normal_map: None,
            ior_map: None,
            emissive_map: None,
            alpha_map: None,
            tint_rgba: [1.0; 4],
            uv_tiling: [1.0; 4],
            has_blend: false,
            blend_bytes: Vec::new(),
            normal_space: PmaNormalSpace::Tangent,
        };
        let leaves = ExtractedPbrMaterial {
            source_path: "WIN32/VEG/FOLIAGE/ACACIA_LEAVES.PMA".into(),
            shader: "VegetationLeaves".into(),
            class: WrcgMaterialClass::Foliage,
            alpha_tested: true,
            two_sided: true,
            diffuse_map: None,
            normal_map: None,
            ior_map: None,
            emissive_map: None,
            alpha_map: None,
            tint_rgba: [1.0; 4],
            uv_tiling: [1.0; 4],
            has_blend: false,
            blend_bytes: Vec::new(),
            normal_space: PmaNormalSpace::BillboardSphere,
        };
        assert_eq!(
            classify_native_flora_material_archetype(&bark),
            DonorArchetype::Opaque
        );
        assert_eq!(
            classify_native_flora_material_archetype(&leaves),
            DonorArchetype::FoliageTwoSided
        );

        let make_sec = |tri_count: usize| P3dRenderSection {
            node_name: "flora".into(),
            pma_path: None,
            positions: vec![[0.0, 0.0, 0.0]; 3],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uv0: vec![[0.0, 0.0]; 3],
            indices: vec![0, 1, 2]
                .into_iter()
                .cycle()
                .take(tri_count * 3)
                .collect(),
        };
        let kept = filter_native_flora_extra_lods(vec![vec![make_sec(48)], vec![make_sec(2)]]);
        assert_eq!(kept.len(), 1, "2-tri billboard LOD must be skipped");
        assert_eq!(kept[0][0].indices.len() / 3, 48);

        let (small_bounds, small_is_large) =
            compute_native_flora_bounds([-0.5, -0.4, 0.0], [0.5, 0.8, 1.2]);
        assert!(!small_is_large);
        assert!((small_bounds.origin.y - (-20.0)).abs() < 1e-3);
        assert!((small_bounds.box_extent.z - 60.0).abs() < 1e-3);

        let (tree_bounds, tree_is_large) =
            compute_native_flora_bounds([-3.0, -2.5, 0.0], [3.0, 2.5, 8.0]);
        assert!(tree_is_large);
        assert!((tree_bounds.origin.z - 400.0).abs() < 1e-3);
        assert!((tree_bounds.box_extent.z - 400.0).abs() < 1e-3);
    }

    #[test]
    fn ground_snap_seats_hovering_fence_posts_and_skips_elevated_bridges() {
        let positions = vec![
            [0.0, 0.0, 10.0],
            [20.0, 0.0, 10.0],
            [20.0, 20.0, 10.0],
            [0.0, 20.0, 10.0],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];
        let layers = vec![0u8, 0u8];
        let sampler = TerrainSurfaceSampler::build(&positions, &triangles, &layers);

        // Fence post hovering 35 cm above conformed terrain snaps 5 cm into the ground (-0.40 m).
        let post_min = [-0.1, -0.1, 0.0];
        let post_max = [0.1, 0.1, 1.5];
        let dz_fence = compute_fence_post_ground_snap_dz_m(
            Some(&sampler),
            "KE_RANCH_FENCE_POST_01",
            "DATA:/PROPS/WOOD_FENCE.PSI",
            post_min,
            post_max,
            Mat4::from_translation(Vec3::new(10.0, 10.0, 10.35)),
        );
        assert!((dz_fence - (-0.40)).abs() < 1e-4, "got dz={dz_fence}");

        // Reed bamboo wall and wood barrier also snap when hovering within 0.08..=0.70 m.
        let dz_bamboo = compute_fence_post_ground_snap_dz_m(
            Some(&sampler),
            "WALL_BAMBOO_01_MIDDLE01",
            "DATA:/PROPS/WALL_BAMBOO_01.PSI",
            [-1.0, -0.05, -0.10],
            [1.0, 0.05, 1.2],
            Mat4::from_translation(Vec3::new(10.0, 10.0, 10.30)),
        );
        assert!((dz_bamboo - (-0.25)).abs() < 1e-4, "got dz={dz_bamboo}");

        // Already-seated post (2 cm gap) and embedded post (-10 cm) stay untouched.
        assert_eq!(
            compute_fence_post_ground_snap_dz_m(
                Some(&sampler),
                "WOOD_POST_01",
                "DATA:/PROPS/POST.PSI",
                post_min,
                post_max,
                Mat4::from_translation(Vec3::new(10.0, 10.0, 10.02)),
            ),
            0.0
        );
        assert_eq!(
            compute_fence_post_ground_snap_dz_m(
                Some(&sampler),
                "WOOD_POST_01",
                "DATA:/PROPS/POST.PSI",
                post_min,
                post_max,
                Mat4::from_translation(Vec3::new(10.0, 10.0, 9.90)),
            ),
            0.0
        );

        // Elevated bridge rail 3.0 m above terrain (and even a bridge rail 0.35 m up) stay untouched.
        assert_eq!(
            compute_fence_post_ground_snap_dz_m(
                Some(&sampler),
                "BRIDGE_FENCE_01",
                "DATA:/PROPS/BRIDGE_RAIL.PSI",
                post_min,
                post_max,
                Mat4::from_translation(Vec3::new(10.0, 10.0, 13.0)),
            ),
            0.0
        );
        assert_eq!(
            compute_fence_post_ground_snap_dz_m(
                Some(&sampler),
                "BRIDGE_RAIL_01",
                "DATA:/PROPS/BRIDGE_FENCE.PSI",
                post_min,
                post_max,
                Mat4::from_translation(Vec3::new(10.0, 10.0, 10.35)),
            ),
            0.0
        );
        assert_eq!(
            compute_fence_post_ground_snap_dz_m(
                Some(&sampler),
                "OVERHEAD_SIGN_POST",
                "DATA:/PROPS/SIGN_POST.PSI",
                post_min,
                post_max,
                Mat4::from_translation(Vec3::new(10.0, 10.0, 10.35)),
            ),
            0.0
        );
        assert_eq!(
            compute_fence_post_ground_snap_dz_m(
                Some(&sampler),
                "BARRIER_WOOD_01",
                "DATA:/PROPS/BARRIER_WOOD_01.PSI",
                post_min,
                post_max,
                Mat4::from_translation(Vec3::new(10.0, 10.0, 13.0)),
            ),
            0.0
        );
    }

    #[test]
    fn ground_snap_skips_kenya_cable_spans_and_elevated_local_origin_panels() {
        let positions = vec![
            [0.0, 0.0, 10.0],
            [20.0, 0.0, 10.0],
            [20.0, 20.0, 10.0],
            [0.0, 20.0, 10.0],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];
        let layers = vec![0u8, 0u8];
        let sampler = TerrainSurfaceSampler::build(&positions, &triangles, &layers);

        // Kenya HIGH_FENCE/CABLES_01.PSI starts +0.178 m above local origin and uses plural CABLES.
        assert_eq!(
            compute_fence_post_ground_snap_dz_m(
                Some(&sampler),
                "HIGH_FENCE_CABLES_01",
                "DATA:/GRAPH/COUNTRY_PROPS/KE_KENYA/HIGH_FENCE/CABLES_01.PSI",
                [-2.0, -0.05, 0.178],
                [2.0, 0.05, 1.8],
                Mat4::from_translation(Vec3::new(10.0, 10.0, 10.15)),
            ),
            0.0
        );
        // Plural WIRES/CABLES tokens stay excluded even when local_min_z == 0.0.
        for (name, path) in [
            (
                "FENCE_CABLES_02",
                "DATA:/GRAPH/COUNTRY_PROPS/KE_KENYA/HIGH_FENCE/CABLES_02.PSI",
            ),
            ("FENCE_WIRES_01", "DATA:/PROPS/WIRES_01.PSI"),
        ] {
            assert_eq!(
                compute_fence_post_ground_snap_dz_m(
                    Some(&sampler),
                    name,
                    path,
                    [-2.0, -0.05, 0.0],
                    [2.0, 0.05, 1.8],
                    Mat4::from_translation(Vec3::new(10.0, 10.0, 10.35)),
                ),
                0.0
            );
        }
        // Any unknown fence span whose geometry starts > 0.10 m above ground origin stays put.
        assert_eq!(
            compute_fence_post_ground_snap_dz_m(
                Some(&sampler),
                "UNKNOWN_FENCE_SPAN_01",
                "DATA:/PROPS/GENERIC_FENCE_PANEL.PSI",
                [-2.0, -0.05, 0.18],
                [2.0, 0.05, 1.5],
                Mat4::from_translation(Vec3::new(10.0, 10.0, 10.15)),
            ),
            0.0
        );
        // Ground-rooted hovering fence post (local_min_z = 0.0) still snaps cleanly.
        let dz_post = compute_fence_post_ground_snap_dz_m(
            Some(&sampler),
            "KE_RANCH_FENCE_POST_01",
            "DATA:/PROPS/WOOD_FENCE.PSI",
            [-0.1, -0.1, 0.0],
            [0.1, 0.1, 1.5],
            Mat4::from_translation(Vec3::new(10.0, 10.0, 10.35)),
        );
        assert!((dz_post - (-0.40)).abs() < 1e-4, "got dz={dz_post}");
    }

    #[test]
    fn ground_snap_uses_rotated_aabb_corners_for_pitched_and_flipped_fences() {
        let positions = vec![
            [0.0, 0.0, 10.0],
            [20.0, 0.0, 10.0],
            [20.0, 20.0, 10.0],
            [0.0, 20.0, 10.0],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];
        let layers = vec![0u8, 0u8];
        let sampler = TerrainSurfaceSampler::build(&positions, &triangles, &layers);

        // 6 m fence centered at its pivot, pitched 5 deg with its low corner resting flush on
        // ground (z = 10.0), must stay at dz = 0.0 instead of snapping underground.
        let pitch_rad = 5.0_f32.to_radians();
        let fence_min = [-3.0, -0.1, 0.0];
        let fence_max = [3.0, 0.1, 1.5];
        let pitched_rot = Quat::from_rotation_y(pitch_rad);
        let low_corner_offset_z = pitched_rot
            .mul_vec3(Vec3::new(fence_max[0], 0.0, fence_min[2]))
            .z
            .min(
                pitched_rot
                    .mul_vec3(Vec3::new(fence_min[0], 0.0, fence_min[2]))
                    .z,
            );
        let pitched_transform = Mat4::from_rotation_translation(
            pitched_rot,
            Vec3::new(10.0, 10.0, 10.0 - low_corner_offset_z),
        );
        assert_eq!(
            compute_fence_post_ground_snap_dz_m(
                Some(&sampler),
                "KE_RANCH_FENCE_01",
                "DATA:/PROPS/WOOD_FENCE.PSI",
                fence_min,
                fence_max,
                pitched_transform,
            ),
            0.0
        );

        // A 180-deg flipped post whose lowest corner rests flush on ground also stays at 0.0.
        let post_min = [-0.1, -0.1, 0.0];
        let post_max = [0.1, 0.1, 1.5];
        let flipped_transform = Mat4::from_rotation_translation(
            Quat::from_rotation_x(std::f32::consts::PI),
            Vec3::new(10.0, 10.0, 10.0 + post_max[2]),
        );
        assert_eq!(
            compute_fence_post_ground_snap_dz_m(
                Some(&sampler),
                "WOOD_POST_FLIPPED_01",
                "DATA:/PROPS/POST.PSI",
                post_min,
                post_max,
                flipped_transform,
            ),
            0.0
        );

        // Truly hovering pitched fence (low corner 0.35 m above ground) snaps cleanly -0.40 m.
        let hovering_pitched = Mat4::from_rotation_translation(
            pitched_rot,
            Vec3::new(10.0, 10.0, 10.35 - low_corner_offset_z),
        );
        let dz_hover = compute_fence_post_ground_snap_dz_m(
            Some(&sampler),
            "KE_RANCH_FENCE_01",
            "DATA:/PROPS/WOOD_FENCE.PSI",
            fence_min,
            fence_max,
            hovering_pitched,
        );
        assert!((dz_hover - (-0.40)).abs() < 1e-4, "got dz={dz_hover}");
    }

    #[test]
    fn snowblock_skirt_snap_seats_tilted_hovering_edge_and_skips_embankments() {
        // Flat snow verge at z = 284.88 m.
        let terrain_z = 284.88_f32;
        let positions = vec![
            [0.0, 0.0, terrain_z],
            [20.0, 0.0, terrain_z],
            [20.0, 20.0, terrain_z],
            [0.0, 20.0, terrain_z],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];
        let layers = vec![0u8, 0u8];
        let sampler = TerrainSurfaceSampler::build(&positions, &triangles, &layers);

        // se_03 SNOWBLOCK_05 analog: tilted -8.84 deg / -4.48 deg with local_min_z = -0.0744 m,
        // origin buried ~-0.18 m below terrain while the uphill perimeter corner hovers +0.14 m.
        let lmin = [-1.4, -0.8, -0.0744];
        let lmax = [1.4, 0.8, 0.95];
        let rot = Quat::from_rotation_x((-8.84_f32).to_radians())
            * Quat::from_rotation_y((-4.48_f32).to_radians());
        let local_high_corner = [lmax[0], lmin[1], lmin[2]];
        let corner_rel_z = rot.mul_vec3(Vec3::from_array(local_high_corner)).z;
        let origin_z = terrain_z + 0.14 - corner_rel_z;
        assert!(
            origin_z < terrain_z,
            "test setup origin must lie below terrain"
        );
        let tilted_tf = Mat4::from_rotation_translation(rot, Vec3::new(10.0, 10.0, origin_z));
        let dz_tilted = compute_snowblock_skirt_ground_snap_dz_m(
            Some(&sampler),
            "WrcgProp_00905_SNOWBLOCK_05",
            "DATA:/PROPS/SNOWBLOCK_05.PSI",
            lmin,
            lmax,
            tilted_tf,
        );
        assert!(
            (dz_tilted - (-0.16)).abs() < 1e-3,
            "tilted SNOWBLOCK_05 must sink ~-0.16 m, got {dz_tilted}"
        );

        // Flat grounded SNOWBLOCK stays untouched (0.0).
        let flat_tf = Mat4::from_translation(Vec3::new(10.0, 10.0, terrain_z - lmin[2]));
        assert_eq!(
            compute_snowblock_skirt_ground_snap_dz_m(
                Some(&sampler),
                "WrcgProp_00906_SNOWBLOCK_04",
                "DATA:/PROPS/SNOWBLOCK_04.PSI",
                lmin,
                lmax,
                flat_tf,
            ),
            0.0
        );

        // Linear SNOW_EMBARKMENT banks must stay untouched (0.0) even if hovering.
        assert_eq!(
            compute_snowblock_skirt_ground_snap_dz_m(
                Some(&sampler),
                "WrcgProp_00907_SNOW_EMBARKMENT_05",
                "DATA:/PROPS/SNOW_EMBARKMENT_05.PSI",
                lmin,
                lmax,
                tilted_tf,
            ),
            0.0
        );

        // Extreme +0.35 m hover clamps safely to -0.22 m.
        let extreme_tf = Mat4::from_rotation_translation(
            rot,
            Vec3::new(10.0, 10.0, terrain_z + 0.35 - corner_rel_z),
        );
        assert!(
            (compute_snowblock_skirt_ground_snap_dz_m(
                Some(&sampler),
                "SNOWBLOCK_05",
                "DATA:/PROPS/SNOWBLOCK_05.PSI",
                lmin,
                lmax,
                extreme_tf,
            ) - (-0.22))
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn continuous_linear_props_skip_shoulder_conformer_while_standalone_conform() {
        for (node, psi) in [
            ("SMALLHIGHWAY_MID_05599", "DATA:/PROPS/SMALLHIGHWAY_MID.PSI"),
            ("SmallHighwayMid", "DATA:/PROPS/RAIL.PSI"),
            ("MS_JP_WALL_01_04091", "DATA:/PROPS/MS_JP_WALL_01.PSI"),
            (
                "JP_WALL_12_MIDDLE_07838",
                "DATA:/PROPS/JP_WALL_12_MIDDLE.PSI",
            ),
            ("STONEBARRIER_01", "DATA:/PROPS/STONEBARRIER_01.PSI"),
            ("DAM_BARRIER_01", "DATA:/PROPS/DAM_BARRIER_01.PSI"),
            (
                "JAPAN_METAL_BARRIER_02_MIDDLE",
                "DATA:/PROPS/JAPAN_METAL_BARRIER_02_MIDDLE.PSI",
            ),
            ("GUARDRAIL_01", "DATA:/PROPS/GUARDRAIL_01.PSI"),
            (
                "CONCRETE_METAL_FENCE_2_MIDDLE",
                "DATA:/PROPS/CONCRETE_METAL_FENCE_2_MIDDLE.PSI",
            ),
            ("PARAPET_03", "DATA:/PROPS/PARAPET_03.PSI"),
            ("BRIDGE_SEG_01", "DATA:/PROPS/BRIDGE_01.PSI"),
        ] {
            assert!(
                is_continuous_linear_prop(node, psi),
                "{node} ({psi}) must skip per-actor shoulder conformance"
            );
        }
        for (node, psi) in [
            ("ROCK_BOULDER_01", "DATA:/PROPS/BOULDER_01.PSI"),
            ("HAYBALE_02", "DATA:/PROPS/HAYBALE_02.PSI"),
            ("SIGN_STOP_01", "DATA:/PROPS/SIGN_STOP_01.PSI"),
            ("TIRESSTACK_01", "DATA:/PROPS/TIRESSTACK_01.PSI"),
            ("POST_01", "DATA:/PROPS/POST_01.PSI"),
        ] {
            assert!(
                !is_continuous_linear_prop(node, psi),
                "{node} ({psi}) must remain eligible for shoulder conformance"
            );
        }

        // Verify placement helper: road slab at z = 1.0 m spanning x = 0..20, y = -2..2.
        // A prop sitting 1.0 m outside the edge (y = 3.0 m) at z = 1.25 m gets conformed
        // downward ONLY when it is not a continuous linear rail/wall.
        let road_tris = vec![
            ([0.0, -2.0, 1.0], [20.0, -2.0, 1.0], [20.0, 2.0, 1.0]),
            ([0.0, -2.0, 1.0], [20.0, 2.0, 1.0], [0.0, 2.0, 1.0]),
        ];
        let conformer = RoadShoulderConformer::build(&road_tris);
        assert!(
            conformer.shoulder_prop_dz_m(10.0, 3.0, 1.25) < -0.05,
            "test setup requires non-zero shoulder dz at y=3.0 m"
        );
        let origin = Vec3::new(10.0, 3.0, 1.25);
        let dz_rail = compute_prop_shoulder_dz_m(
            Some(&conformer),
            "SMALLHIGHWAY_MID_01",
            "DATA:/PROPS/SMALLHIGHWAY_MID.PSI",
            0.0,
            1.0,
            origin,
        );
        let dz_wall = compute_prop_shoulder_dz_m(
            Some(&conformer),
            "MS_JP_WALL_01",
            "DATA:/PROPS/MS_JP_WALL_01.PSI",
            0.0,
            1.0,
            origin,
        );
        let dz_boulder = compute_prop_shoulder_dz_m(
            Some(&conformer),
            "ROCK_BOULDER_01",
            "DATA:/PROPS/BOULDER_01.PSI",
            0.0,
            1.0,
            origin,
        );
        assert_eq!(dz_rail, 0.0, "SMALLHIGHWAY_MID must preserve authored Z");
        assert_eq!(dz_wall, 0.0, "MS_JP_WALL_01 must preserve authored Z");
        assert!(
            dz_boulder < -0.05,
            "standalone ROCK_BOULDER_01 must conform toward road edge, got {dz_boulder}"
        );
    }

    #[test]
    fn highway_guardrail_variants_are_continuous_linear_props() {
        for (node, psi) in [
            (
                "Middle",
                "WIN32/GRAPH/RAILCLONE/HIGHWAY/HIGHWAY_ALSACE_MIDDLE.PSI",
            ),
            (
                "End",
                "WIN32/GRAPH/RAILCLONE/HIGHWAY/HIGHWAY_ALSACE_END.PSI",
            ),
            ("HIGHWAY_RUST_01", "DATA:/PROPS/HIGHWAY_RUST.PSI"),
            (
                "HIGHWAY_WOOD_ALSACE_MIDDLE_01",
                "WIN32/GRAPH/RAILCLONE/HIGHWAY/HIGHWAY_WOOD_ALSACE_MIDDLE.PSI",
            ),
            ("HIGHWAY_REDARROW_01", "DATA:/PROPS/HIGHWAY_REDARROW.PSI"),
            ("HIGHWAY_01", "WIN32/GRAPH/RAILCLONE/HIGHWAY/HIGHWAY.PSI"),
        ] {
            assert!(
                is_continuous_linear_prop(node, psi),
                "{node} ({psi}) must skip per-actor shoulder conformance"
            );
        }

        let road_tris = vec![
            ([0.0, -2.0, 1.0], [20.0, -2.0, 1.0], [20.0, 2.0, 1.0]),
            ([0.0, -2.0, 1.0], [20.0, 2.0, 1.0], [0.0, 2.0, 1.0]),
        ];
        let conformer = RoadShoulderConformer::build(&road_tris);
        let origin = Vec3::new(10.0, 3.0, 1.25);
        assert!(
            conformer.shoulder_prop_dz_m(origin.x, origin.y, origin.z) < -0.05,
            "test setup requires non-zero shoulder dz at y=3.0 m"
        );
        let dz_highway = compute_prop_shoulder_dz_m(
            Some(&conformer),
            "Middle",
            "WIN32/GRAPH/RAILCLONE/HIGHWAY/HIGHWAY_ALSACE_MIDDLE.PSI",
            0.0,
            1.0,
            origin,
        );
        assert_eq!(
            dz_highway, 0.0,
            "HIGHWAY_ALSACE_MIDDLE must preserve authored Z"
        );
    }

    #[test]
    fn water_archetype_ignores_filename_substrings_and_routes_glass_and_foliage() {
        for name in [
            "ROCK_RIVER_ROUGH_MEDIUM001",
            "WATER_TOWER",
            "WATER_TROUGH",
            "RIVER_FORD",
        ] {
            assert_eq!(
                classify_donor_archetype(MaterialArchetypeHints {
                    name_hint: name,
                    material_class: Some(WrcgMaterialClass::PropOpaque),
                    ..Default::default()
                }),
                DonorArchetype::Opaque,
                "{name} must not falsely route to Water"
            );
        }
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "RIVERMATERIAL_02",
                material_class: Some(WrcgMaterialClass::Water),
                ..Default::default()
            }),
            DonorArchetype::Water
        );
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "GLASSGENERIC",
                material_class: Some(WrcgMaterialClass::Glass),
                ..Default::default()
            }),
            DonorArchetype::Glass
        );
        assert_eq!(
            classify_donor_archetype(MaterialArchetypeHints {
                name_hint: "MESQUITE_01_LEAVES",
                material_class: Some(WrcgMaterialClass::Foliage),
                is_alpha_tested: true,
                ..Default::default()
            }),
            DonorArchetype::FoliageTwoSided
        );
    }

    #[test]
    fn excluded_unanimated_and_floating_props_filter_airborne_wildlife_and_poleless_flags() {
        assert!(is_excluded_unanimated_or_floating_prop(
            "CMN_HELICOPTER_MEDIA_FLYING",
            "DATA:/PROPS/CMN_HELICOPTER_MEDIA_FLYING.PSI",
            Some(0.0)
        ));
        assert!(is_excluded_unanimated_or_floating_prop(
            "DRONE_01",
            "DATA:/PROPS/DRONE.PSI",
            Some(0.0)
        ));
        assert!(is_excluded_unanimated_or_floating_prop(
            "OBJ_BIRD_FLYING_02",
            "DATA:/PROPS/OBJ_BIRD_FLYING.PSI",
            Some(5.0)
        ));
        for animal in ["ELEPHANT_01", "GIRAFFE_02", "HORSE_03"] {
            assert!(is_excluded_unanimated_or_floating_prop(
                animal,
                &format!("DATA:/PROPS/{animal}.PSI"),
                Some(0.0)
            ));
        }
        // Pole-less bone-animated flag (`min_z > 2.0`) is excluded; grounded flag stays.
        assert!(is_excluded_unanimated_or_floating_prop(
            "FLAG_01_METAL_BE",
            "DATA:/PROPS/FLAG_01_METAL_BE.PSI",
            Some(5.35)
        ));
        assert!(!is_excluded_unanimated_or_floating_prop(
            "FLAG_01_METAL_BE",
            "DATA:/PROPS/FLAG_01_METAL_BE.PSI",
            Some(-0.20)
        ));
        // Signs/sawhorses mentioning excluded words remain static props.
        assert!(!is_excluded_unanimated_or_floating_prop(
            "SIGN_HORSE_CROSSING",
            "DATA:/PROPS/SIGN_HORSE_CROSSING.PSI",
            Some(0.0)
        ));
        assert!(!is_excluded_unanimated_or_floating_prop(
            "SAWHORSE_01",
            "DATA:/PROPS/SAWHORSE_01.PSI",
            Some(0.0)
        ));
    }

    #[test]
    fn append_p3d_section_computes_uv_aligned_tangents_on_tilted_quad() {
        // Quad rotated 45 deg in XY and pitched 30 deg around local Y so `+U` (`dp/du`) has
        // nonzero Z and is genuinely distinct from horizontal `up.cross(n)`.
        let rot =
            Quat::from_rotation_z(45f32.to_radians()) * Quat::from_rotation_y(30f32.to_radians());
        let corners_local = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 2.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ];
        let positions: Vec<[f32; 3]> = corners_local
            .iter()
            .map(|&p| (rot * p).to_array())
            .collect();
        let n_wrcg = (rot * Vec3::Z).normalize();
        let sec = P3dRenderSection {
            node_name: "TiltedQuad".into(),
            pma_path: None,
            positions,
            normals: vec![n_wrcg.to_array(); 4],
            uv0: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        let mut lod = StaticMeshLodBuilder::new(1);
        let mut lmin = [f32::INFINITY; 3];
        let mut lmax = [f32::NEG_INFINITY; 3];
        assert_eq!(
            append_p3d_section_to_lod(&mut lod, &sec, &mut lmin, &mut lmax, None),
            2
        );
        let built = lod.build();
        let e_u_wrcg = (rot * Vec3::X).normalize();
        let expected_ue_t = Vec3::new(e_u_wrcg.x, -e_u_wrcg.y, e_u_wrcg.z).normalize();
        let expected_ue_n = Vec3::new(n_wrcg.x, -n_wrcg.y, n_wrcg.z).normalize();
        let bogus_up_cross = Vec3::Z.cross(expected_ue_n).normalize();
        for v in 0..4 {
            let t = Vec3::new(
                f32::from(built.tangents_x[v][0]) / 127.0,
                f32::from(built.tangents_x[v][1]) / 127.0,
                f32::from(built.tangents_x[v][2]) / 127.0,
            )
            .normalize();
            assert!(
                t.dot(expected_ue_t) > 0.99,
                "vertex {v} tangent {t:?} must align with dp/du {expected_ue_t:?}"
            );
            assert!(
                t.dot(bogus_up_cross).abs() < 0.95,
                "vertex {v} tangent {t:?} collapsed to bogus up.cross(n) {bogus_up_cross:?}"
            );
        }
    }

    #[test]
    fn alpha_coverage_detects_cutouts_and_skips_rotor_blur_while_keeping_lines() {
        let mut cutout_rgba = [0u8, 120, 40, 255].repeat(8);
        cutout_rgba.extend_from_slice(&[0u8, 0, 0, 0].repeat(8));
        let cutout = AlphaCoverageStats::from_rgba(&cutout_rgba);
        assert!(cutout.has_meaningful_cutout());
        assert!(!cutout.is_zero_opaque_blur());

        let zero_op = AlphaCoverageStats::from_rgba(&[0u8, 0, 0, 24].repeat(16));
        assert!(zero_op.is_zero_opaque_blur());
        let rotor_mat = ExtractedPbrMaterial {
            source_path: "WIN32/HELI/PALE_ROTATE.PMA".into(),
            shader: "GENERIC.PFX".into(),
            class: WrcgMaterialClass::PropOpaque,
            diffuse_map: Some("PAL_ROTATION_DIFF.PTX".into()),
            normal_map: None,
            ior_map: None,
            emissive_map: None,
            alpha_map: None,
            tint_rgba: [1.0; 4],
            uv_tiling: [1.0; 4],
            alpha_tested: false,
            two_sided: false,
            has_blend: true,
            blend_bytes: vec![4, 1, 5, 0, 0],
            normal_space: PmaNormalSpace::Tangent,
        };
        assert!(should_skip_translucent_blur_section(
            &rotor_mat,
            Some(zero_op)
        ));

        // Semi-translucent painted road line (`o85 = 0.45, s200 = 0.004`) must NOT be skipped.
        let line_stats = AlphaCoverageStats {
            transparent: 0.55,
            opaque: 0.45,
            solid: 0.004,
        };
        let line_mat = ExtractedPbrMaterial {
            source_path: "WIN32/ROADS/SOLID.PMA".into(),
            diffuse_map: Some("LINES_GENERIC_CLEAN_DIFF.PTX".into()),
            ..rotor_mat
        };
        assert!(!should_skip_translucent_blur_section(
            &line_mat,
            Some(line_stats)
        ));
    }

    #[test]
    fn decal_subrect_crop_and_depth_clamp_and_dirt_track_detection() {
        assert!(!has_decal_uv_subrect([0.0, 0.0], [1.0, 1.0]));
        assert!(has_decal_uv_subrect([0.25, 0.0], [0.5, 0.5]));
        // 4x4 atlas: red top-left, green top-right, blue bottom-left, white bottom-right.
        let mut atlas = vec![0u8; 8 * 8 * 4];
        for y in 0..8usize {
            for x in 0..8usize {
                let off = (y * 8 + x) * 4;
                let px = match (x >= 4, y >= 4) {
                    (false, false) => [255, 0, 0, 255],
                    (true, false) => [0, 255, 0, 255],
                    (false, true) => [0, 0, 255, 128],
                    (true, true) => [255, 255, 255, 255],
                };
                atlas[off..off + 4].copy_from_slice(&px);
            }
        }
        let (cw, ch, cropped) =
            crop_and_resize_rgba(&atlas, 8, 8, [0.5, 0.0], [1.0, 0.5]).expect("crop top-right");
        assert_eq!((cw, ch), (4, 4));
        assert!(
            cropped
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| px == &[0, 255, 0, 255])
        );
        let mips = build_bc3_mip_chain_from_rgba(&cropped, cw, ch).expect("bc3 mips");
        assert_eq!(mips.len(), 3); // 4x4, 2x2, 1x1
        assert!(is_dark_dirt_track_decal("MI_DirtDecal_DirtTracks"));
        assert!(is_dark_dirt_track_decal("T_DE_GRAVEL_TIREPRINTS_01_01"));
        assert!(is_dark_dirt_track_decal("MI_Gravel_Tire_Prints_02"));
        assert!(is_dark_dirt_track_decal(
            "DATA:/DECALS/GRAVEL_PUDDLE_DECALS_DRY_DIFF.PTX"
        ));
        assert!(is_dark_dirt_track_decal(
            "DATA:/DECALS/T_DG_GRAVELPOTHOLE_ROUND_S_FINE_01_DIFF.PTX"
        ));
        assert!(is_dark_dirt_track_decal("MI_Gravel_Pothole_01"));
        assert!(!is_dark_dirt_track_decal("GRAVEL_PEBBLES_SURFACE_01"));
        assert!(is_dark_dirt_track_decal(
            "DATA:/DECALS/T_DE_GRAVEL_TURN_CLEAR_01_DIFF.PTX"
        ));
        assert!(!is_dark_dirt_track_decal("ASPHALT_PUDDLE_WET"));

        // WRCG encodes atlas decal sub-rects in `.PMA` `TileUV` (`[su, sv, ou, ov]`) when `.PLM`
        // keeps `Override UV = 0` (`[0,0]..[1,1]`).
        let mk_decal =
            |plm_min: [f32; 2], plm_max: [f32; 2], tile_uv: [f32; 4]| PlacedDecalInstance {
                name: "test".into(),
                world_transform: Mat4::IDENTITY,
                material: ExtractedPbrMaterial {
                    source_path: "WIN32/GRAPH/DECALS/ASPHALT/JAPAN_ROAD_CAUTION.PMA".into(),
                    shader: "GENERIC.PFX".into(),
                    class: WrcgMaterialClass::Decal,
                    diffuse_map: Some("DATA:/DECALS/ATLAS.PTX".into()),
                    normal_map: None,
                    ior_map: None,
                    emissive_map: None,
                    alpha_map: None,
                    tint_rgba: [1.0; 4],
                    uv_tiling: tile_uv,
                    alpha_tested: false,
                    two_sided: false,
                    has_blend: true,
                    blend_bytes: Vec::new(),
                    normal_space: PmaNormalSpace::Tangent,
                },
                opacity: 1.0,
                sort_priority: 0,
                uv_min: plm_min,
                uv_max: plm_max,
                tint_rgba: [1.0; 4],
                max_visible_distance: None,
                is_puddle: false,
            };
        assert_eq!(
            effective_decal_uv_rect(&mk_decal(
                [0.0, 0.0],
                [1.0, 1.0],
                [0.17, 0.282, 0.502, 0.054]
            )),
            Some(([0.502, 0.054], [0.502 + 0.17, 0.054 + 0.282]))
        );
        assert_eq!(
            effective_decal_uv_rect(&mk_decal([0.0, 0.0], [1.0, 1.0], [0.5, 0.5, 0.5, 0.0])),
            Some(([0.5, 0.0], [1.0, 0.5]))
        );
        assert_eq!(
            effective_decal_uv_rect(&mk_decal(
                [0.25, 0.0],
                [0.5, 0.5],
                [0.17, 0.282, 0.502, 0.054]
            )),
            Some(([0.25, 0.0], [0.5, 0.5]))
        );
        assert_eq!(
            effective_decal_uv_rect(&mk_decal([0.0, 0.0], [1.0, 1.0], [1.0, 1.0, 0.0, 0.0])),
            None
        );
        assert_eq!(
            effective_decal_uv_rect(&mk_decal([0.0, 0.0], [1.0, 1.0], [1.0, 1.0, 1.0, 1.0])),
            None
        );
    }

    #[test]
    fn bananaplant_leaves_without_alpha_test_route_to_foliage_two_sided_when_cutout() {
        let banana_leaves = ExtractedPbrMaterial {
            source_path: "WIN32/GRAPH/PROPS/CITY_ITEMS/FLOWER_POTS/PMA/LEAVES.PMA".into(),
            shader: "DATA:/ENGINE/EFFECTS/SURFACES/PBR/GENERIC.PFX".into(),
            class: WrcgMaterialClass::PropOpaque,
            diffuse_map: Some(
                "DATA:/GRAPH/PROPS/CITY_ITEMS/FLOWER_POTS/TEXTURES/ATLAS_BANANAPLANT_01_DIFF.PTX"
                    .into(),
            ),
            normal_map: None,
            ior_map: None,
            emissive_map: None,
            alpha_map: None,
            tint_rgba: [1.0; 4],
            uv_tiling: [1.0; 4],
            alpha_tested: false,
            two_sided: false,
            has_blend: false,
            blend_bytes: Vec::new(),
            normal_space: PmaNormalSpace::Tangent,
        };
        let cutout = AlphaCoverageStats {
            transparent: 0.316,
            opaque: 0.683,
            solid: 0.650,
        };
        let solid = AlphaCoverageStats {
            transparent: 0.0,
            opaque: 1.0,
            solid: 1.0,
        };
        assert_eq!(
            classify_native_flora_material_archetype_with_alpha(&banana_leaves, Some(cutout)),
            DonorArchetype::FoliageTwoSided
        );
        assert_eq!(
            classify_native_flora_material_archetype_with_alpha(&banana_leaves, Some(solid)),
            DonorArchetype::Opaque
        );
        let bark = ExtractedPbrMaterial {
            source_path: "WIN32/GRAPH/PROPS/CITY_ITEMS/FLOWER_POTS/PMA/TRUNK.PMA".into(),
            diffuse_map: Some("BANANASTALK_DIFF.PTX".into()),
            ..banana_leaves
        };
        assert_eq!(
            classify_native_flora_material_archetype_with_alpha(&bark, Some(solid)),
            DonorArchetype::Opaque
        );
    }

    #[test]
    fn donor_pool_discovers_foliage_two_sided_and_glass_donors_from_repo() {
        let Some(repo_root) = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3) else {
            panic!("expected repo root three levels above acr-builder");
        };
        let pool = DonorClonerPool::open(repo_root);
        assert!(
            pool.has_foliage_two_sided(),
            "expected MI_Olivetree01OliveleafMat in work/acr/acr07-donors"
        );
        assert!(
            pool.has_glass(),
            "expected MI_MonBolHotelAGlass or MI_LightPoleBGlass in work/acr/acr07-donors"
        );
    }

    #[test]
    fn alpha_tested_plant_hedge_routes_to_foliage_two_sided_and_drops_bare_core_lod() {
        let bush_cards = ExtractedPbrMaterial {
            source_path: "WIN32/GRAPH/PROPS/VEG/PMA/BUSH_VEGETABLE_01_TRANSPARENT.PMA".into(),
            shader: "VEGETATION".into(),
            class: WrcgMaterialClass::Foliage,
            diffuse_map: Some("BUSH_VEGETABLE_01_TRANSPARENT_DIFF.PTX".into()),
            alpha_map: None,
            normal_map: Some("BUSH_VEGETABLE_01_NRM.PTX".into()),
            ior_map: None,
            emissive_map: None,
            tint_rgba: [1.0; 4],
            uv_tiling: [1.0; 4],
            alpha_tested: true,
            two_sided: true,
            has_blend: false,
            blend_bytes: Vec::new(),
            normal_space: PmaNormalSpace::Tangent,
        };
        assert_eq!(
            classify_prop_section_archetype_override(&bush_cards, None),
            Some(DonorArchetype::FoliageTwoSided)
        );
        let fence = ExtractedPbrMaterial {
            source_path: "WIN32/GRAPH/PROPS/FENCES/CHAINLINK_NET.PMA".into(),
            shader: "STANDARD".into(),
            class: WrcgMaterialClass::PropMaskedTwoSided,
            diffuse_map: Some("CHAINLINK_NET_DIFF.PTX".into()),
            normal_map: None,
            ..bush_cards
        };
        assert_eq!(classify_prop_section_archetype_override(&fence, None), None);

        // Hedge with solid core (mat=0) + 752 leaf-card tris (mat=1):
        assert!(!should_keep_foliage_extra_lod(true, 752, 0));
        assert!(!should_keep_foliage_extra_lod(true, 752, 375));
        assert!(should_keep_foliage_extra_lod(true, 752, 376));
        assert!(should_keep_foliage_extra_lod(false, 752, 200));
        assert!(should_keep_foliage_extra_lod(true, 0, 0));
    }

    #[test]
    fn static_curb_exclusion_snowbank_shadow_flag_and_high_poly_lod_threshold() {
        let curb_mesh = synthetic_prop_mesh_info([-0.5, -0.15, -0.01], [0.5, 0.15, 0.10], 0.5);
        assert!(is_static_curb_block_prop(
            "CURB_01",
            "DATA:/PROPS/CURB_CEMENT_01_MIDDLE_01.PSI"
        ));
        assert!(is_static_curb_block_prop(
            "BORDER",
            "DATA:/PROPS/CONCRETE_BORDER.PSI"
        ));
        assert!(
            build_prop_obstacle_obb(
                &curb_mesh,
                Mat4::IDENTITY,
                0.0,
                "DATA:/PROPS/CURB_CEMENT_01_MIDDLE_01.PSI",
                "CURB_01"
            )
            .is_none()
        );
        assert!(
            build_prop_obstacle_obb(
                &curb_mesh,
                Mat4::IDENTITY,
                0.0,
                "DATA:/PROPS/CONCRETE_BORDER.PSI",
                "BORDER"
            )
            .is_none()
        );

        for (node, psi) in [
            ("SNOW_01", "DATA:/PROPS/SNOWBLOCK_05.PSI"),
            ("EMB_01", "DATA:/PROPS/SNOW_EMBARKMENT_05.PSI"),
            ("EMB_02", "DATA:/PROPS/SNOW_EMBANKMENT_04.PSI"),
            ("BANK", "DATA:/PROPS/SNOW_BANK_01.PSI"),
            ("DRIFT", "DATA:/PROPS/SNOWDRIFT_02.PSI"),
        ] {
            assert!(is_snowbank_prop(node, psi), "{psi} must match snowbank");
        }
        assert!(!is_snowbank_prop("ROCK_01", "DATA:/PROPS/SNOW_ROCK_01.PSI"));
        // Selective snowbank shadows: mega-poly (> 4k tris) disable shadows, smaller banks keep them.
        assert!(should_disable_snowbank_shadow(
            "SNOW_01",
            "DATA:/PROPS/SNOWBLOCK_05.PSI",
            14_091
        ));
        assert!(should_disable_snowbank_shadow(
            "EMB_01",
            "DATA:/PROPS/SNOW_EMBARKMENT_05.PSI",
            8_207
        ));
        assert!(should_disable_snowbank_shadow(
            "EMB_02",
            "DATA:/PROPS/SNOW_EMBANKMENT_04.PSI",
            10_123
        ));
        assert!(!should_disable_snowbank_shadow(
            "SNOW_04",
            "DATA:/PROPS/SNOWBLOCK_04.PSI",
            1_411
        ));
        assert!(!should_disable_snowbank_shadow(
            "SNOW_02",
            "DATA:/PROPS/SNOWBLOCK_02_BLUE.PSI",
            3_510
        ));
        assert!(!should_disable_snowbank_shadow(
            "SNOW_02",
            "DATA:/PROPS/SNOWBLOCK_02_BLUE.PSI",
            4_000
        ));
        assert!(!should_disable_snowbank_shadow(
            "ROCK_01",
            "DATA:/PROPS/SNOW_ROCK_01.PSI",
            15_000
        ));

        assert!(should_use_aggressive_lod_screen_sizes(14_091, 2_439));
        assert!(should_use_aggressive_lod_screen_sizes(4_000, 50));
        assert!(!should_use_aggressive_lod_screen_sizes(3_999, 500));
        assert!(!should_use_aggressive_lod_screen_sizes(14_091, 49));
    }

    #[test]
    fn decal_tint_override_and_dry_puddle_orm_contract() {
        assert_eq!(
            decal_material_tint_override([0.89, 0.58, 0.30, 1.0]),
            Some([0.89, 0.58, 0.30, 1.0])
        );
        // 2x signed WRCG tint scales back up cleanly.
        let signed =
            decal_material_tint_override([0.445, 0.29, 0.15, 0.7]).expect("non-white signed tint");
        assert!((signed[0] - 0.89).abs() < 1e-4);
        assert!((signed[1] - 0.58).abs() < 1e-4);
        assert!((signed[2] - 0.30).abs() < 1e-4);
        assert_eq!(signed[3], 1.0);
        // Neutral white and neutral 2x signed tints stay un-overridden.
        assert_eq!(decal_material_tint_override([1.0, 1.0, 1.0, 1.0]), None);
        assert_eq!(decal_material_tint_override([0.5, 0.5, 0.5, 1.0]), None);

        let dry_px = puddle_orm_rgba_pixel(false);
        assert_eq!(dry_px, [255, DRY_PUDDLE_ROUGHNESS_U8, 0, 255]);
        assert!(dry_px[1] >= 210, "dry puddle must be matte: {dry_px:?}");
        assert_eq!(dry_px[2], 0, "dry puddle must be dielectric");
        let wet_px = puddle_orm_rgba_pixel(true);
        assert_eq!(wet_px, [255, WET_PUDDLE_ROUGHNESS_U8, 0, 255]);
        assert!(wet_px[1] < 64, "wet puddle must stay glossy: {wet_px:?}");
        assert_eq!(wet_px[2], 0, "wet puddle must be dielectric");

        let dry_cfg: StageBuildConfig = serde_json::from_str(
            r#"{"slug":"de_sss","name":"WrcgDe","wrcg_level":"SSS_DE_PANZERPLATTE","weather_row":"Alsace"}"#,
        )
        .expect("parse dry cfg");
        let wet_cfg: StageBuildConfig = serde_json::from_str(
            r#"{"slug":"gb_wet","name":"WrcgGbWet","wrcg_level":"GB_WALESGB","weather_distribution":"HeavyRain"}"#,
        )
        .expect("parse wet cfg");
        assert!(!is_wet_stage(&dry_cfg));
        assert!(is_wet_stage(&wet_cfg));

        // Road-line decals must sort strictly above pothole decals even if WRCG authors higher
        // priority on the pothole.
        let mk_sort_decal = |path: &str, sort_priority: i32| PlacedDecalInstance {
            name: "sort_test".into(),
            world_transform: Mat4::IDENTITY,
            material: ExtractedPbrMaterial {
                source_path: path.into(),
                shader: "DECAL".into(),
                class: WrcgMaterialClass::Decal,
                diffuse_map: None,
                normal_map: None,
                ior_map: None,
                emissive_map: None,
                alpha_map: None,
                tint_rgba: [1.0; 4],
                uv_tiling: [1.0; 4],
                alpha_tested: false,
                two_sided: false,
                has_blend: false,
                blend_bytes: Vec::new(),
                normal_space: PmaNormalSpace::Tangent,
            },
            opacity: 1.0,
            sort_priority,
            uv_min: [0.0, 0.0],
            uv_max: [1.0, 1.0],
            tint_rgba: [1.0; 4],
            max_visible_distance: None,
            is_puddle: false,
        };
        assert!(
            effective_decal_sort_order(&mk_sort_decal("TARMAC_LINES_SOLID.PMA", 0))
                > effective_decal_sort_order(&mk_sort_decal("TARMAC_DECAL_POTHOLE_08.PMA", 12))
        );
        let patch_sort =
            effective_decal_sort_order(&mk_sort_decal("ASPHALT_DECAL_ROAD_PATCH3.PMA", 15));
        let tire_sort =
            effective_decal_sort_order(&mk_sort_decal("DECALS_TIRE_TRACKS_DARKER.PMA", 15));
        let line_sort = effective_decal_sort_order(&mk_sort_decal("TARMAC_LINES_SOLID.PMA", 0));
        let hole_sort =
            effective_decal_sort_order(&mk_sort_decal("TARMAC_DECAL_POTHOLE_08.PMA", 12));
        assert!(
            hole_sort < patch_sort && patch_sort < line_sort && patch_sort < tire_sort,
            "expected pothole ({hole_sort}) < road_patch ({patch_sort}) < line ({line_sort}) & tire ({tire_sort})"
        );
    }

    #[test]
    fn gravel_decal_lift_matches_threshold_and_gain_cap() {
        // Neutral dark gravel decal tint harmonizes toward warm ochre terrain chroma and lifts
        // dark (<114 sRGB) diffuses toward 122 sRGB (capped at 2.50x).
        let mx_terrain = [0.305f32, 0.178, 0.082];
        let tire_tint = gravel_decal_harmonized_tint(mx_terrain, Some(108.78)).expect("tire tint");
        let base_tint = gravel_decal_harmonized_tint(mx_terrain, Some(120.0)).expect("base tint");
        assert!(
            tire_tint[0] > base_tint[0] * 1.15,
            "expected DE_GRAVEL_TIREPRINTS_01_01 (108.78 sRGB) lift > 1.0x: {tire_tint:?} vs {base_tint:?}"
        );
        assert!(
            tire_tint[0] > tire_tint[1] && tire_tint[1] > tire_tint[2],
            "expected warm tint order: {tire_tint:?}"
        );
        let pothole_tint =
            gravel_decal_harmonized_tint([0.2, 0.2, 0.2], Some(79.09)).expect("pothole tint");
        let expected_gain = (srgb_to_linear(GRAVEL_DECAL_DARK_TARGET_SRGB / 255.0)
            / srgb_to_linear(79.09 / 255.0))
        .min(GRAVEL_DECAL_MAX_GAIN);
        assert!(
            (pothole_tint[0] - expected_gain).abs() < 1e-3 && expected_gain > 2.4,
            "expected GRAVEL_POTHOLE_02 (79.09 sRGB) lift near 2.50x, got {pothole_tint:?}"
        );
        let puddle_tint =
            gravel_decal_harmonized_tint(mx_terrain, Some(88.0)).expect("puddle tint");
        assert!(
            puddle_tint[0] > tire_tint[0] * 1.2,
            "expected ultra-dark decal lift: puddle={puddle_tint:?} vs tire={tire_tint:?}"
        );
        assert_eq!(
            gravel_decal_harmonized_tint([0.0, 0.0, 0.0], Some(90.0)),
            None
        );
    }

    #[test]
    fn dark_gravel_plm_neutral_darkening_tints_harmonize_while_colored_stay_put() {
        let mx_terrain = [0.305f32, 0.178, 0.082];
        // Dark gravel decals authored with WRCG `.PLM` neutral/dusty darkening tints
        // (`[0.596..0.758]`) must harmonize instead of bypassing `gravel_decal_harmonized_tint`.
        let tireprint_harm = resolve_decal_material_tint(
            [0.596, 0.569, 0.537, 1.0],
            DecalTintCategory::DarkGravel,
            Some(mx_terrain),
            || Some(108.4),
        )
        .expect("neutral dark tireprint tint harmonized");
        assert!(
            tireprint_harm[0] > tireprint_harm[1]
                && tireprint_harm[1] > tireprint_harm[2]
                && tireprint_harm[0] > 1.0,
            "expected warm lifted gravel tireprint tint, got {tireprint_harm:?}"
        );
        let pothole_harm = resolve_decal_material_tint(
            [0.631, 0.584, 0.557, 1.0],
            DecalTintCategory::DarkGravel,
            Some(mx_terrain),
            || Some(88.0),
        )
        .expect("neutral dark pothole tint harmonized");
        assert!(
            pothole_harm[0] > tireprint_harm[0] * 1.2,
            "expected dark pothole lift above tireprint: {pothole_harm:?} vs {tireprint_harm:?}"
        );
        let turn_harm = resolve_decal_material_tint(
            [0.758, 0.684, 0.610, 1.0],
            DecalTintCategory::DarkGravel,
            Some(mx_terrain),
            || Some(108.4),
        )
        .expect("dusty neutral gravel turn tint harmonized");
        assert!((turn_harm[0] - tireprint_harm[0]).abs() < 1e-4);
        assert!(!is_neutral_darkening_decal_tint([0.89, 0.25, 0.18, 1.0]));
        assert!(!is_neutral_darkening_decal_tint([0.18, 0.42, 0.90, 1.0]));
        assert!(!is_neutral_darkening_decal_tint([0.95, 0.84, 0.15, 1.0]));
        // Genuinely colored painted decals keep their authored tint even if flagged dark gravel.
        for colored in [
            [0.89, 0.25, 0.18, 1.0],
            [0.18, 0.42, 0.90, 1.0],
            [0.95, 0.84, 0.15, 1.0],
        ] {
            assert_eq!(
                resolve_decal_material_tint(
                    colored,
                    DecalTintCategory::DarkGravel,
                    Some(mx_terrain),
                    || Some(90.0),
                ),
                Some(colored),
                "colored painted decal must preserve its tint"
            );
        }
    }

    fn test_tarmac_decal(path: &str, is_puddle: bool) -> PlacedDecalInstance {
        PlacedDecalInstance {
            name: "tarmac_tint_test".into(),
            world_transform: Mat4::IDENTITY,
            material: ExtractedPbrMaterial {
                source_path: path.into(),
                shader: "DECAL".into(),
                class: WrcgMaterialClass::Decal,
                diffuse_map: None,
                normal_map: None,
                ior_map: None,
                emissive_map: None,
                alpha_map: None,
                tint_rgba: [1.0; 4],
                uv_tiling: [1.0; 4],
                alpha_tested: false,
                two_sided: false,
                has_blend: false,
                blend_bytes: Vec::new(),
                normal_space: PmaNormalSpace::Tangent,
            },
            opacity: 1.0,
            sort_priority: 0,
            uv_min: [0.0, 0.0],
            uv_max: [1.0, 1.0],
            tint_rgba: [1.0; 4],
            max_visible_distance: None,
            is_puddle,
        }
    }

    #[test]
    fn tarmac_damage_lift_uses_m0_median_and_handles_soil_tire_prints() {
        let pothole = test_tarmac_decal("WIN32/DECAL/TARMAC_DECAL_POTHOLE_07_01.PMA", false);
        assert_eq!(
            classify_decal_tint_category(&pothole, false, false, false),
            DecalTintCategory::TarmacAsphaltDamage
        );
        // Wet-stage puddles stay excluded from asphalt-damage lifting.
        let puddle = test_tarmac_decal("WIN32/DECAL/TARMAC_DECAL_PUDDLE_01.PMA", true);
        assert_eq!(
            classify_decal_tint_category(&puddle, false, false, true),
            DecalTintCategory::Standard
        );
        // `POTHOLE_07` dark `m0` median rubble `(63, 56, 60)` (~57.8 sRGB / ~0.042 lin) with
        // `.PLM` tint `0.578125` (2x = `1.15625`) hits the `2.50x` gain cap, bringing rendered `p50`
        // right up to ~0.121 lin (matching surrounding tarmac `0.123 lin`).
        let mut pothole_rgba = Vec::with_capacity(64 * 64 * 4);
        for y in 0..64 {
            for x in 0..64 {
                let px = if x < 16 {
                    [0, 0, 0, 0]
                } else if y < 16 {
                    [160, 155, 160, 255]
                } else {
                    [63, 56, 60, 255]
                };
                pothole_rgba.extend_from_slice(&px);
            }
        }
        let pothole_mean = mean_alpha_weighted_srgb(&pothole_rgba).expect("non-empty alpha mean");
        let pothole_p50 = median_opaque_srgb(&pothole_rgba, 64, 64).expect("opaque median sRGB");
        assert!(
            pothole_p50 < 60.0 && pothole_mean > pothole_p50 + 20.0,
            "expected m0 median ({pothole_p50:.2}) to capture dark rubble masked by mean ({pothole_mean:.2})"
        );
        let pothole_lin = srgb_to_linear(pothole_p50 / 255.0);
        let pothole_tint = resolve_decal_material_tint(
            [0.578_125; 4],
            DecalTintCategory::TarmacAsphaltDamage,
            None,
            || Some(pothole_p50),
        )
        .expect("dark tarmac pothole must lift");
        assert!(
            (pothole_tint[0] - 1.156_25 * TARMAC_DAMAGE_MAX_GAIN).abs() < 1e-4,
            "expected capped 2.50x lift on dark pothole median, got {pothole_tint:?}"
        );
        let eff_lin = pothole_lin * pothole_tint[0];
        assert!(
            (0.115..=0.130).contains(&eff_lin),
            "expected lifted dark rubble p50 near tarmac ~0.123 lin, got {eff_lin}"
        );
        // Slightly brighter damage (~72 sRGB) lifts toward `TARMAC_DAMAGE_TARGET_LINEAR` (0.170)
        // without hitting the cap.
        let mid_pothole_srgb = 72.0_f32;
        let mid_pothole_lin = srgb_to_linear(mid_pothole_srgb / 255.0);
        let mid_tint = resolve_decal_material_tint(
            [0.578_125; 4],
            DecalTintCategory::TarmacAsphaltDamage,
            None,
            || Some(mid_pothole_srgb),
        )
        .expect("mid-dark tarmac pothole must lift");
        assert!(
            (mid_pothole_lin * mid_tint[0] - TARMAC_DAMAGE_TARGET_LINEAR).abs() < 0.005,
            "expected lift toward {TARMAC_DAMAGE_TARGET_LINEAR}, got {}",
            mid_pothole_lin * mid_tint[0]
        );

        // `DECALS_SOIL_TIRE_PRINTS` lifts as tarmac damage on asphalt (raw ~0.0766 lin) and
        // stays harmonized as dark gravel on dirt stages.
        let mut soil_tire = test_tarmac_decal("WIN32/DECAL/DECALS_SOIL_TIRE_PRINTS.PMA", false);
        soil_tire.material.diffuse_map = Some("DATA:/DECALS/SOIL_TIRE_PRINTS_DIFF.PTX".into());
        assert_eq!(
            classify_decal_tint_category(&soil_tire, false, false, false),
            DecalTintCategory::TarmacAsphaltDamage
        );
        assert_eq!(
            classify_decal_tint_category(&soil_tire, true, false, false),
            DecalTintCategory::DarkGravel
        );
        // Asphalt pothole on an asphalt segment of a gravel stage (e.g. nz_10) lifts as tarmac
        // damage rather than falling through to Standard with zero lift.
        let mut gravel_stage_tarmac_hole =
            test_tarmac_decal("WIN32/DECAL/TARMAC_POTHOLE_03_02.PMA", false);
        gravel_stage_tarmac_hole.material.diffuse_map =
            Some("DATA:/DECALS/T_TARMAC_PUDDLE_DRY_DIFF.PTX".into());
        assert_eq!(
            classify_decal_tint_category(&gravel_stage_tarmac_hole, true, false, false),
            DecalTintCategory::TarmacAsphaltDamage
        );
        let soil_tint = resolve_decal_material_tint(
            [1.0, 1.0, 1.0, 1.0],
            DecalTintCategory::TarmacAsphaltDamage,
            None,
            || Some(78.1),
        )
        .expect("dark soil tire print on tarmac must lift");
        assert!(
            (srgb_to_linear(78.1 / 255.0) * soil_tint[0] - TARMAC_DAMAGE_TARGET_LINEAR).abs()
                < 0.005,
            "expected soil tire print lifted near {TARMAC_DAMAGE_TARGET_LINEAR}, got {soil_tint:?}"
        );
    }

    #[test]
    fn dry_puddle_pothole_classifies_and_darkened_tarmac_damage_lifts_by_effective_luma() {
        let dry_pothole_puddle = test_tarmac_decal("WIN32/DECAL/TARMAC_POTHOLE_03_02.PMA", true);
        assert_eq!(
            classify_decal_tint_category(&dry_pothole_puddle, false, false, false),
            DecalTintCategory::TarmacAsphaltDamage
        );
        assert_eq!(
            classify_decal_tint_category(&dry_pothole_puddle, false, false, true),
            DecalTintCategory::Standard
        );

        // `jp_05`-style decal: raw `op_med_srgb = 84.72` (`mean_lin = 0.0902 >= 0.09`), darkened
        // by `.PLM` tint `0.166 * 2 = 0.332` (`eff_lin = 0.0299 < 0.09`) must lift by `2.50x`.
        let jp_mean_srgb = 84.72_f32;
        let jp_mean_lin = srgb_to_linear(jp_mean_srgb / 255.0);
        assert!(jp_mean_lin >= TARMAC_DAMAGE_DARK_LINEAR_THRESHOLD);
        let jp_tint = resolve_decal_material_tint(
            [0.166, 0.166, 0.166, 1.0],
            DecalTintCategory::TarmacAsphaltDamage,
            None,
            || Some(jp_mean_srgb),
        )
        .expect("darkened tarmac pothole with raw luma >= 0.09 must still lift");
        assert!(
            (jp_tint[0] - 0.332 * TARMAC_DAMAGE_MAX_GAIN).abs() < 1e-4,
            "expected 2.50x effective-luma lift on jp_05-style pothole, got {jp_tint:?}"
        );
    }

    #[test]
    fn pale_grey_crack_decals_stay_unlifted_while_dark_cracks_and_potholes_lift() {
        // `pt_ss4` `DECAL_ASPHALT_CRACK_01`: pale-grey line texture (`mean_lin ≈ 0.1629`)
        // intentionally darkened via `.PLM` tint `0.140625 * 2 = 0.28125` (`eff_lin ≈ 0.0458`).
        let pt_crack = test_tarmac_decal("WIN32/DECAL/DECAL_ASPHALT_CRACK_01.PMA", false);
        assert_eq!(
            classify_decal_tint_category(&pt_crack, true, false, false),
            DecalTintCategory::TarmacAsphaltCrack
        );
        let pt_mean_srgb = 112.28_f32;
        assert!(srgb_to_linear(pt_mean_srgb / 255.0) >= TARMAC_DAMAGE_DARK_LINEAR_THRESHOLD);
        assert_eq!(
            resolve_decal_material_tint(
                [0.140_625; 4],
                DecalTintCategory::TarmacAsphaltCrack,
                None,
                || Some(pt_mean_srgb),
            ),
            Some([0.281_25, 0.281_25, 0.281_25, 1.0])
        );

        // `nz_ss2` `DE_ASPHALT_CRACKS_01_01`: pale-grey crack (`mean_lin ≈ 0.1152`) darkened via
        // `.PLM` tint `0.34375 * 2 = 0.6875` (`eff_lin ≈ 0.0792`) stays unlifted too.
        let nz_crack = test_tarmac_decal("WIN32/DECAL/DE_ASPHALT_CRACKS_01_01.PMA", false);
        assert_eq!(
            classify_decal_tint_category(&nz_crack, true, false, false),
            DecalTintCategory::TarmacAsphaltCrack
        );
        let nz_mean_srgb = 95.30_f32;
        assert!(srgb_to_linear(nz_mean_srgb / 255.0) >= TARMAC_DAMAGE_DARK_LINEAR_THRESHOLD);
        assert_eq!(
            resolve_decal_material_tint(
                [0.343_75; 4],
                DecalTintCategory::TarmacAsphaltCrack,
                None,
                || Some(nz_mean_srgb),
            ),
            Some([0.687_5, 0.687_5, 0.687_5, 1.0])
        );

        // Diffuse-only `"CRACK"` marker also routes to `TarmacAsphaltCrack`.
        let mut diff_crack = test_tarmac_decal("WIN32/DECAL/TARMAC_DECAL_01.PMA", false);
        diff_crack.material.diffuse_map = Some("DATA:/DECALS/ASPHALT_CRACK_DIFF.PTX".into());
        assert_eq!(
            classify_decal_tint_category(&diff_crack, false, false, false),
            DecalTintCategory::TarmacAsphaltCrack
        );

        // Genuine dark crack (`mean_lin ≈ 0.029 < 0.09`, neutral tint) lifts identically to
        // `TarmacAsphaltDamage`.
        let dark_crack = test_tarmac_decal("WIN32/DECAL/TARMAC_DECAL_CRACK_01.PMA", false);
        assert_eq!(
            classify_decal_tint_category(&dark_crack, false, false, false),
            DecalTintCategory::TarmacAsphaltCrack
        );
        let dark_crack_srgb = 47.51_f32;
        assert!(srgb_to_linear(dark_crack_srgb / 255.0) < TARMAC_DAMAGE_DARK_LINEAR_THRESHOLD);
        let expected_dark_lift = resolve_decal_material_tint(
            [0.5; 4],
            DecalTintCategory::TarmacAsphaltDamage,
            None,
            || Some(dark_crack_srgb),
        )
        .expect("dark tarmac damage must lift");
        assert_eq!(
            resolve_decal_material_tint(
                [0.5; 4],
                DecalTintCategory::TarmacAsphaltCrack,
                None,
                || Some(dark_crack_srgb),
            ),
            Some(expected_dark_lift)
        );

        // `jp_05` guard: non-crack pothole (`mean_lin ≈ 0.0918`, `base_tint = [0.332; 3]`,
        // `is_puddle = true`, `is_wet = false`) classifies as `TarmacAsphaltDamage` and lifts.
        let jp_pothole =
            test_tarmac_decal("WIN32/DECAL/DG_ASPHALTPOTHOLE_RANDOM_L_01_02.PMA", true);
        assert_eq!(
            classify_decal_tint_category(&jp_pothole, false, false, false),
            DecalTintCategory::TarmacAsphaltDamage
        );
        let jp_hole_tint = resolve_decal_material_tint(
            [0.166; 4],
            DecalTintCategory::TarmacAsphaltDamage,
            None,
            || Some(85.43),
        )
        .expect("darkened non-crack pothole must lift");
        assert!(
            (jp_hole_tint[0] - 0.332 * TARMAC_DAMAGE_MAX_GAIN).abs() < 1e-4,
            "expected 2.50x lift on jp_05 pothole guard, got {jp_hole_tint:?}"
        );

        // `nz_10` guard: non-crack `TARMAC_POTHOLE_03_02` on gravel stage (`mean_lin ≈ 0.0441`)
        // classifies as `TarmacAsphaltDamage` and lifts.
        let nz_pothole = test_tarmac_decal("WIN32/DECAL/TARMAC_POTHOLE_03_02.PMA", false);
        assert_eq!(
            classify_decal_tint_category(&nz_pothole, true, false, false),
            DecalTintCategory::TarmacAsphaltDamage
        );
        let nz_hole_tint = resolve_decal_material_tint(
            [0.5; 4],
            DecalTintCategory::TarmacAsphaltDamage,
            None,
            || Some(59.25),
        )
        .expect("dark tarmac pothole on gravel stage must lift");
        assert!(
            (nz_hole_tint[0] - TARMAC_DAMAGE_MAX_GAIN).abs() < 1e-4,
            "expected 2.50x lift on nz_10 pothole guard, got {nz_hole_tint:?}"
        );
    }

    #[test]
    fn non_snow_white_tireprint_tones_down_and_never_lifts_on_snow() {
        // `SNOW_TIRE_TRACE` / `TURN_TIREPRINT_10` (~0.78 linear, sRGB ~228.5/255) tones down on
        // non-snow stages and never misclassifies as tarmac asphalt damage on snow stages.
        let tireprint =
            test_tarmac_decal("WIN32/DECAL/SNOW_TIRE_TRACE_TURN_TIREPRINT_10.PMA", false);
        assert_eq!(
            classify_decal_tint_category(&tireprint, false, false, false),
            DecalTintCategory::NonSnowWhiteTireprint
        );
        assert_eq!(
            classify_decal_tint_category(&tireprint, false, true, false),
            DecalTintCategory::Standard
        );
        let snow_tire_underscore = test_tarmac_decal("WIN32/DECAL/SNOW_TIRE_PRINT_01.PMA", false);
        assert_eq!(
            classify_decal_tint_category(&snow_tire_underscore, false, true, false),
            DecalTintCategory::Standard
        );
        let mut snow_shared_diff = test_tarmac_decal("WIN32/DECAL/SNOW_TIRE_TRACE_01.PMA", false);
        snow_shared_diff.material.diffuse_map =
            Some("DATA:/DECALS/SHARED_TIRE_PRINT_DIFF.PTX".into());
        assert_eq!(
            classify_decal_tint_category(&snow_shared_diff, false, false, false),
            DecalTintCategory::NonSnowWhiteTireprint
        );
        assert_eq!(
            classify_decal_tint_category(&snow_shared_diff, false, true, false),
            DecalTintCategory::Standard
        );
        let toned = resolve_decal_material_tint(
            [1.0, 1.0, 1.0, 1.0],
            DecalTintCategory::NonSnowWhiteTireprint,
            None,
            || Some(228.5),
        )
        .expect("chalk-white tireprint must tone down on dry tarmac");
        assert!(
            (toned[0] - WHITE_TIREPRINT_SCALE).abs() < 1e-5
                && (toned[1] - WHITE_TIREPRINT_SCALE).abs() < 1e-5
                && (toned[2] - WHITE_TIREPRINT_SCALE).abs() < 1e-5,
            "expected 0.35x tireprint tone-down, got {toned:?}"
        );
    }

    #[test]
    fn tarmac_bright_sand_tireprint_linearizes_plm_tint_and_leaves_gravel_alone() {
        let mut sand = test_tarmac_decal("WIN32/DECAL/DECALS_TIRE_PRINTS_TURN_02.PMA", false);
        sand.material.diffuse_map = Some("DATA:/DECALS/T_SAND_TIRE_PRINT_TURN_DIFF.PTX".into());
        assert_eq!(
            classify_decal_tint_category(&sand, false, false, false),
            DecalTintCategory::TarmacBrightSandTireprint
        );
        // Gravel/dirt keeps DarkGravel harmonization and snow stays untouched.
        assert_eq!(
            classify_decal_tint_category(&sand, true, false, false),
            DecalTintCategory::DarkGravel
        );
        assert_eq!(
            classify_decal_tint_category(&sand, false, true, false),
            DecalTintCategory::Standard
        );

        // Saturated raw .PLM tint (0.3175, 0.247, 0.1845) * 2 = (0.635, 0.494, 0.369) (sat = 0.419)
        // bypasses the neutral early return and converts to linear (0.361, 0.209, 0.112).
        // With `SAND_TIREPRINT_MAX_EFFECTIVE_LINEAR` lifted to `0.055`, eff_lin (~0.0417) stays
        // uncapped so the warm brown mud tint passes through naturally.
        let mean_srgb = 117.1_f32;
        let mean_lin = srgb_to_linear(mean_srgb / 255.0);
        let toned = resolve_decal_material_tint(
            [0.3175, 0.247, 0.1845, 1.0],
            DecalTintCategory::TarmacBrightSandTireprint,
            None,
            || Some(mean_srgb),
        )
        .expect("bright sand tireprint must return linearized tint");
        let toned_luma = 0.2126 * toned[0] + 0.7152 * toned[1] + 0.0722 * toned[2];
        assert!(
            (toned[0] - 0.3613).abs() < 1e-3
                && (toned[1] - 0.2086).abs() < 1e-3
                && (toned[2] - 0.1119).abs() < 1e-3
                && mean_lin * toned_luma < SAND_TIREPRINT_MAX_EFFECTIVE_LINEAR,
            "expected uncapped linear tint (~0.361, 0.209, 0.112) below {SAND_TIREPRINT_MAX_EFFECTIVE_LINEAR}, got {toned:?} (eff_lin={})",
            mean_lin * toned_luma
        );
        assert!(
            toned[0] > toned[1] && toned[1] > toned[2],
            "expected warm earthy hue preserved, got {toned:?}"
        );

        // Neutral white tint falls back to 0.40x and caps effective linear luma at 0.055.
        let neutral_toned = resolve_decal_material_tint(
            [1.0, 1.0, 1.0, 1.0],
            DecalTintCategory::TarmacBrightSandTireprint,
            None,
            || Some(mean_srgb),
        )
        .expect("neutral bright sand tireprint must tone down");
        assert!(
            (neutral_toned[0] - neutral_toned[1]).abs() < 1e-5
                && (neutral_toned[1] - neutral_toned[2]).abs() < 1e-5
                && (mean_lin * neutral_toned[0] - SAND_TIREPRINT_MAX_EFFECTIVE_LINEAR).abs() < 1e-4,
            "expected neutral capped at {SAND_TIREPRINT_MAX_EFFECTIVE_LINEAR}, got {neutral_toned:?}"
        );

        // Sand tireprint attenuation is baked into pixels instead of `DecalColor.a`
        // (because `M_MasterDecals` has no `DecalColor` input).
        sand.tint_rgba = [0.3175, 0.247, 0.1845, 1.0];
        let sand_spec = build_clamped_decal_actor_spec(
            0,
            &sand,
            "/Game/Test/MI_Sand".into(),
            "MI_Sand".into(),
            None,
            [0.0; 3],
            1.0,
        );
        assert_eq!(sand_spec.decal_color, None);

        // Dehaze strips pale-tan fog (A < 38 -> RGB=0, A=0 so DXT5 never bleeds tan),
        // remaps [38..=255] -> [0..=255] * 0.65, and darkens RGB by 0.68x.
        let mut haze = vec![
            200, 190, 170, 25, // faint fog sheet -> zeroed RGBA
            200, 190, 170, 37, // just below cutoff -> zeroed RGBA
            200, 190, 170, 255, // solid tread -> alpha ~166, darkened RGB
        ];
        assert!(dehaze_sand_tireprint_rgba8(&mut haze));
        assert_eq!(&haze[0..4], &[0, 0, 0, 0]);
        assert_eq!(&haze[4..8], &[0, 0, 0, 0]);
        assert_eq!(&haze[8..12], &[136, 129, 116, 166]);

        // Non-sand neutral decal stays completely untouched.
        let plain = test_tarmac_decal("WIN32/DECAL/GENERIC_MARKING.PMA", false);
        assert_eq!(
            classify_decal_tint_category(&plain, false, false, false),
            DecalTintCategory::Standard
        );
        assert_eq!(
            resolve_decal_material_tint(
                [1.0, 1.0, 1.0, 1.0],
                DecalTintCategory::Standard,
                None,
                || Some(117.1),
            ),
            None
        );
    }

    #[test]
    fn thin_decal_clamp_and_opaque_hedge_matte_contract() {
        // Thin sloped road decal lifts half-depth from 11.5 cm up to 16.0 cm (still <= 20 cm cap).
        let thin_decal = PlacedDecalInstance {
            name: "ThinRoadDecal".into(),
            world_transform: Mat4::from_scale_rotation_translation(
                Vec3::new(4.0, 6.0, 0.23),
                Quat::IDENTITY,
                Vec3::ZERO,
            ),
            material: ExtractedPbrMaterial {
                source_path: "DECAL.PMA".into(),
                shader: "DECAL".into(),
                class: WrcgMaterialClass::Decal,
                diffuse_map: Some("DECAL_DIFF.PTX".into()),
                normal_map: None,
                ior_map: None,
                emissive_map: None,
                alpha_map: None,
                tint_rgba: [0.89, 0.58, 0.30, 1.0],
                uv_tiling: [1.0; 4],
                alpha_tested: false,
                two_sided: false,
                has_blend: false,
                blend_bytes: Vec::new(),
                normal_space: PmaNormalSpace::Tangent,
            },
            opacity: 1.0,
            sort_priority: 128,
            uv_min: [0.0, 0.0],
            uv_max: [1.0, 1.0],
            tint_rgba: [0.89, 0.58, 0.30, 1.0],
            max_visible_distance: Some(150.0),
            is_puddle: false,
        };
        let thin_spec = build_decal_actor_spec(
            0,
            &thin_decal,
            "/Game/Test/MI_Decal".into(),
            "MI_Decal".into(),
            [0.0; 3],
        );
        let thin_sz = thin_spec.decal_size_cm.expect("decal_size_cm");
        assert!((thin_sz[0] - 16.0).abs() < 1e-3, "got {thin_sz:?}");
        assert_eq!(
            thin_spec.decal_color, None,
            "baked RGB tint with opaque alpha must not duplicate RGB on DecalColor"
        );
        let mut tinted_alpha_decal = thin_decal.clone();
        tinted_alpha_decal.tint_rgba = [0.89, 0.58, 0.30, 0.8];
        tinted_alpha_decal.opacity = 0.5;
        let tinted_alpha_spec = build_decal_actor_spec(
            1,
            &tinted_alpha_decal,
            "/Game/Test/MI_Decal".into(),
            "MI_Decal".into(),
            [0.0; 3],
        );
        let c = tinted_alpha_spec.decal_color.expect("alpha preserved");
        assert_eq!([c[0], c[1], c[2]], [1.0, 1.0, 1.0]);
        assert!((c[3] - 0.4).abs() < 1e-5, "got {c:?}");

        let hedge_solid = ExtractedPbrMaterial {
            source_path: "WIN32/GRAPH/PROPS/VEG/PMA/BUSH_MOUND_01.PMA".into(),
            shader: "STANDARD".into(),
            class: WrcgMaterialClass::PropOpaque,
            diffuse_map: Some("BUSH_MOUND_01_DIFF.PTX".into()),
            alpha_map: None,
            normal_map: None,
            ior_map: Some("BUSH_MOUND_01_IOR.PTX".into()),
            emissive_map: None,
            tint_rgba: [1.0; 4],
            uv_tiling: [1.0; 4],
            alpha_tested: false,
            two_sided: false,
            has_blend: false,
            blend_bytes: Vec::new(),
            normal_space: PmaNormalSpace::Tangent,
        };
        assert!(is_opaque_bush_or_hedge_material(&hedge_solid, None));
        assert!(!is_opaque_bush_or_hedge_material(
            &hedge_solid,
            Some(DonorArchetype::FoliageTwoSided)
        ));
        let hedge_cards = ExtractedPbrMaterial {
            alpha_tested: true,
            ..hedge_solid
        };
        assert!(!is_opaque_bush_or_hedge_material(&hedge_cards, None));
    }

    #[test]
    fn speedtree_ao_and_water_donor_roundtrip() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("workspace root");
        let pool = DonorClonerPool::open(root);
        let tmp = std::env::temp_dir().join("acr_builder_speedtree_ao_water_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        fs::create_dir_all(&tmp).expect("create temp dir");
        let mut cache = PbrMaterialCache::new(
            &pool,
            tmp.clone(),
            "/Game/Environments/Test/Materials".to_string(),
        );
        if pool.has_foliage_two_sided() {
            let (_, obj) = cache
                .get_or_cook(&CachedMaterialSpec {
                    archetype: DonorArchetype::FoliageTwoSided,
                    name_hint: "ACACIA_LEAVES",
                    prefix: "MI_TestFol",
                    diffuse: Some(("/Game/Test/T_Acacia", "T_Acacia")),
                    normal: None,
                    orm: None,
                    emissive: None,
                    emissive_color: None,
                    tint_rgba: None,
                    uv_tiling: None,
                })
                .expect("cook foliage MIC")
                .expect("foliage MIC pair");
            let rt = MaterialInstanceCloner::open_donor(&tmp.join(format!("{obj}.uasset")))
                .expect("reparse foliage MIC");
            let params = rt.inspect_parameters();
            let ao_min = match params.get("AO Min") {
                Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) => *value,
                other => panic!("missing AO Min: {other:?}"),
            };
            let ao_max = match params.get("AO Max") {
                Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) => *value,
                other => panic!("missing AO Max: {other:?}"),
            };
            assert!((ao_min - 0.05).abs() < 1e-4, "got AO Min {ao_min}");
            assert!((ao_max - 1.0).abs() < 1e-4, "got AO Max {ao_max}");
            let ao_pow_pre = match params.get("AO Pow Pre") {
                Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) => *value,
                other => panic!("missing AO Pow Pre: {other:?}"),
            };
            assert!(
                (ao_pow_pre - 2.10).abs() < 1e-4,
                "got AO Pow Pre {ao_pow_pre}"
            );
        }
        let water_out = tmp.join("MI_TestWater.uasset");
        let water_req =
            WaterSurfaceCloneRequest::natural_river("/Game/Test/MI_TestWater", "MI_TestWater");
        if pool
            .clone_water_surface_and_write(&water_req, &water_out)
            .expect("clone water surface")
        {
            let rt = MaterialInstanceCloner::open_donor(&water_out).expect("reparse water MIC");
            assert!(rt.is_water_master());
            let params = rt.inspect_parameters();
            if let Some(ue_asset::material::MaterialParamValue::Vector { value, .. }) =
                params.get("WaterColor")
            {
                assert!(
                    value[1] >= value[2],
                    "river tint must not be cyan: {value:?}"
                );
            }
        }
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn sample_house_mesh_and_mats() -> (
        CookedPropMeshInfo,
        (String, String),
        (String, String),
        wrcg_formats::stage_extract::PlacedPropInstance,
    ) {
        let trim_mat = ExtractedPbrMaterial {
            source_path: "MX_HOUSE_ASSET_01.PMA".to_string(),
            shader: "GENERIC.PFX".to_string(),
            class: WrcgMaterialClass::PropOpaque,
            diffuse_map: Some("T_MX_HOUSE_ASSET_01_DIFF.PTX".to_string()),
            alpha_map: None,
            normal_map: None,
            ior_map: None,
            emissive_map: None,
            tint_rgba: [1.0; 4],
            uv_tiling: [1.0; 4],
            alpha_tested: false,
            two_sided: false,
            has_blend: false,
            blend_bytes: Vec::new(),
            normal_space: PmaNormalSpace::Tangent,
        };
        let wall_mat = ExtractedPbrMaterial {
            source_path: "MX_HOUSE_WALL_01.PMA".to_string(),
            shader: "GENERICTINTEDINSTANCE.PFX".to_string(),
            diffuse_map: Some("T_MX_HOUSE_WALL_01_DIFF.PTX".to_string()),
            ..trim_mat.clone()
        };
        let trim_pair = (
            "/Game/Environments/Test/Props/Materials/MI_MxProp_MX_HOUSE_ASSET_01".to_string(),
            "MI_MxProp_MX_HOUSE_ASSET_01".to_string(),
        );
        let wall_pair = (
            "/Game/Environments/Test/Props/Materials/MI_MxProp_MX_HOUSE_WALL_01".to_string(),
            "MI_MxProp_MX_HOUSE_WALL_01".to_string(),
        );
        let mut merged_slot = CookedPropMaterialSlot {
            material_object_path: wall_pair.clone(),
            is_tinted_instance: false,
            base_material: Some(trim_mat.clone()),
        };
        record_prop_slot_material(&mut merged_slot, Some(&wall_mat));
        assert!(merged_slot.is_tinted_instance);

        let mut house_mesh = synthetic_prop_mesh_info([0.0; 3], [5.0; 3], 1.0);
        house_mesh.material_slots = vec![
            CookedPropMaterialSlot {
                material_object_path: trim_pair.clone(),
                is_tinted_instance: false,
                base_material: Some(trim_mat),
            },
            merged_slot,
        ];
        let inst = wrcg_formats::stage_extract::PlacedPropInstance {
            node_id: 1,
            node_name: "House_02".to_string(),
            psi_path: "MX_HOUSE_01_03_CONCRETE.PSI".to_string(),
            p3d_path: None,
            world_transform: Mat4::IDENTITY,
            materials: Vec::new(),
            simple_colliders: Vec::new(),
            has_triangle_mesh_collider: false,
            max_visible_distance: None,
            is_static_baked: true,
            custom_color: Some([0.5725, 0.9686, 0.6706, 1.0]),
            is_water: false,
        };
        (house_mesh, trim_pair, wall_pair, inst)
    }

    #[test]
    fn multislot_tinted_house_preserves_trim_and_linearizes_wall() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("workspace root");
        let pool = DonorClonerPool::open(root);
        let tmp = std::env::temp_dir().join("acr_builder_multislot_tint_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let mat_dir = tmp.join("Props").join("Materials");
        fs::create_dir_all(&mat_dir).expect("create mat dir");
        let mut cache = PbrMaterialCache::new(
            &pool,
            mat_dir.clone(),
            "/Game/Environments/Test/Props/Materials".to_string(),
        );
        let (house_mesh, trim_pair, wall_pair, inst) = sample_house_mesh_and_mats();
        let tex_lookup = CookedTextureLookup::default();
        let mut ctx = PropMaterialOverrideCtx {
            water_prefix: "MI_TestWater",
            tint_prefix: "MI_TestPropTint",
            tex_lookup: &tex_lookup,
            is_snow_stage: true,
            frozen_water_material: None,
            tinted_masked_baker: None,
        };
        if pool.has_any() {
            let mut ov = Vec::new();
            apply_prop_actor_material_override(
                &mut ov,
                &inst,
                &house_mesh,
                "House",
                &mut ctx,
                &mut cache,
            )
            .expect("apply multislot tint");
            assert_eq!(ov.len(), 2);
            assert_eq!(ov[0], trim_pair);
            assert_ne!(ov[1], wall_pair);
            let rt =
                MaterialInstanceCloner::open_donor(&mat_dir.join(format!("{}.uasset", ov[1].1)))
                    .expect("reparse tinted wall MIC");
            match rt.inspect_parameters().get("Simple_BaseColorTintMultiply") {
                Some(ue_asset::material::MaterialParamValue::Vector { value, .. }) => {
                    assert!((value[0] - 0.5725).abs() < 1e-4);
                    assert!((value[1] - 0.9686).abs() < 1e-4);
                    assert!((value[2] - 0.6706).abs() < 1e-4);
                }
                other => panic!("missing Simple_BaseColorTintMultiply: {other:?}"),
            }
            let mut single = synthetic_prop_mesh_info([0.0; 3], [2.0; 3], 1.0);
            single.material_slots = vec![house_mesh.material_slots[1].clone()];
            let mut single_ov = Vec::new();
            apply_prop_actor_material_override(
                &mut single_ov,
                &inst,
                &single,
                "Tent",
                &mut ctx,
                &mut cache,
            )
            .expect("apply single slot tint");
            assert_eq!(single_ov.len(), 1);
            assert_ne!(single_ov[0], wall_pair);

            let mut untinted = synthetic_prop_mesh_info([0.0; 3], [2.0; 3], 1.0);
            untinted.material_slots = vec![house_mesh.material_slots[0].clone()];
            let mut untinted_ov = Vec::new();
            apply_prop_actor_material_override(
                &mut untinted_ov,
                &inst,
                &untinted,
                "Untinted",
                &mut ctx,
                &mut cache,
            )
            .expect("untinted prop");
            assert_eq!(untinted_ov, [] as [(String, String); 0]);
        }
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    fn assert_frozen_lake_texture_invariants() {
        assert_eq!(FROZEN_LAKE_TEX_DIM, 512);
        let (albedo, orm) = build_frozen_lake_albedo_and_orm_rgba8(FROZEN_LAKE_TEX_DIM);
        let px_count = (FROZEN_LAKE_TEX_DIM * FROZEN_LAKE_TEX_DIM) as usize;
        assert_eq!(albedo.len(), px_count * 4);
        assert_eq!(orm.len(), px_count * 4);
        let mut glassy_ice = 0usize;
        let mut snow_drifts = 0usize;
        let mut transition = 0usize;
        for i in 0..px_count {
            let [r, g, b, _] = [
                albedo[i * 4],
                albedo[i * 4 + 1],
                albedo[i * 4 + 2],
                albedo[i * 4 + 3],
            ];
            assert!(
                b >= g && g >= r,
                "frozen river albedo must stay cool blue-grey to powdery white: [{r},{g},{b}]"
            );
            assert_eq!(orm[i * 4], 255);
            assert_eq!(orm[i * 4 + 2], 0);
            let rough = orm[i * 4 + 1];
            assert!(
                (14..=205).contains(&rough),
                "roughness {rough} outside 14..=205"
            );
            if rough <= 65 {
                assert!(
                    (72..=125).contains(&r) && (102..=155).contains(&g) && (124..=172).contains(&b),
                    "glassy ice pixel outside cool blue-grey range: [{r},{g},{b}] rough={rough}"
                );
                glassy_ice += 1;
            } else if rough >= 150 {
                assert!(
                    r >= 150 && g >= 170 && b >= 185,
                    "soft snow patch pixel not cool powdery white: [{r},{g},{b}] rough={rough}"
                );
                snow_drifts += 1;
            } else {
                transition += 1;
            }
        }
        let ice_frac = glassy_ice as f32 / px_count as f32;
        let snow_frac = snow_drifts as f32 / px_count as f32;
        let trans_frac = transition as f32 / px_count as f32;
        assert!(
            ice_frac >= 0.05,
            "expected exposed glassy ice channels, got {:.1}% (snow={:.1}%, trans={:.1}%)",
            ice_frac * 100.0,
            snow_frac * 100.0,
            trans_frac * 100.0
        );
        assert!(
            snow_frac >= 0.05,
            "expected soft powdery snow patches, got {:.1}% (ice={:.1}%, trans={:.1}%)",
            snow_frac * 100.0,
            ice_frac * 100.0,
            trans_frac * 100.0
        );
        assert!(
            trans_frac >= 0.25,
            "expected wide smooth powdery transition (no hard contour rim), got {:.1}%",
            trans_frac * 100.0
        );
        let dim = FROZEN_LAKE_TEX_DIM as usize;
        for y in 0..dim {
            let left = albedo[(y * dim) * 4];
            let right = albedo[(y * dim + (dim - 1)) * 4];
            assert!(
                left.abs_diff(right) <= 6,
                "frozen lake seam discontinuity at row {y}: {left} vs {right}"
            );
        }
        for x in 0..dim {
            let top = albedo[x * 4];
            let bot = albedo[((dim - 1) * dim + x) * 4];
            assert!(
                top.abs_diff(bot) <= 6,
                "frozen lake seam discontinuity at col {x}: {top} vs {bot}"
            );
        }
    }

    #[test]
    fn snow_water_prop_cooks_frozen_lake_mic() {
        assert_frozen_lake_texture_invariants();

        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("workspace root");
        let pool = DonorClonerPool::open(root);
        let tmp = std::env::temp_dir().join("acr_builder_frozen_lake_water_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let mat_dir = tmp.join("Props").join("Materials");
        fs::create_dir_all(&mat_dir).expect("create mat dir");
        let mut cache = PbrMaterialCache::new(
            &pool,
            mat_dir.clone(),
            "/Game/Environments/Test/Props/Materials".to_string(),
        );
        let (house_mesh, _, _, mut inst) = sample_house_mesh_and_mats();
        let tex_lookup = CookedTextureLookup::default();
        let frozen_pair =
            cook_frozen_lake_prop_material(&pool, &tmp, "/Game/Environments/Test", "TestSnow")
                .expect("cook frozen lake");
        let mut ctx = PropMaterialOverrideCtx {
            water_prefix: "MI_TestWater",
            tint_prefix: "MI_TestPropTint",
            tex_lookup: &tex_lookup,
            is_snow_stage: true,
            frozen_water_material: frozen_pair.as_ref(),
            tinted_masked_baker: None,
        };
        if pool.has_any() {
            let frozen = frozen_pair.as_ref().expect("frozen lake MIC");
            let f_rt =
                MaterialInstanceCloner::open_donor(&mat_dir.join(format!("{}.uasset", frozen.1)))
                    .expect("reparse frozen lake MIC");
            assert!(!f_rt.is_water_master());
            let f_params = f_rt.inspect_parameters();
            match f_params.get("Specular") {
                Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) => {
                    assert!((*value - FROZEN_LAKE_SPECULAR).abs() < 1e-4);
                }
                other => panic!("missing Specular on frozen lake MIC: {other:?}"),
            }
            assert!(matches!(
                f_params.get("Simple_Normal_Texture_Global"),
                Some(ue_asset::material::MaterialParamValue::Texture { object_name, .. })
                    if object_name == "T_TestSnowPropFrozenLakeN"
            ));
            for (name, param) in &f_params {
                if let ue_asset::material::MaterialParamValue::Texture { object_name, .. } = param {
                    assert_ne!(
                        object_name, "T_xgixbbt_2K_N",
                        "donor detail normal leaked into {name}"
                    );
                }
            }
            inst.is_water = true;
            let mut water_ov = Vec::new();
            apply_prop_actor_material_override(
                &mut water_ov,
                &inst,
                &house_mesh,
                "Lake",
                &mut ctx,
                &mut cache,
            )
            .expect("apply frozen water override");
            assert_eq!(water_ov, vec![frozen.clone(), frozen.clone()]);
        }
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn dark_linear_custom_tints_select_tinted_opaque_without_double_linearization() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("workspace root");
        let pool = DonorClonerPool::open(root);
        let tmp = std::env::temp_dir().join("acr_builder_linear_custom_tints_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let mat_dir = tmp.join("Props").join("Materials");
        fs::create_dir_all(&mat_dir).expect("create mat dir");
        let mut cache = PbrMaterialCache::new(
            &pool,
            mat_dir.clone(),
            "/Game/Environments/Test/Props/Materials".to_string(),
        );
        let (house_mesh, _, wall_pair, base_inst) = sample_house_mesh_and_mats();
        let tex_lookup = CookedTextureLookup::default();
        let mut ctx = PropMaterialOverrideCtx {
            water_prefix: "MI_TestWater",
            tint_prefix: "MI_TestPropTint",
            tex_lookup: &tex_lookup,
            is_snow_stage: false,
            frozen_water_material: None,
            tinted_masked_baker: None,
        };
        let cases = [
            ("ar_10_tent_8", [0.0723_f32, 0.0859, 0.0235, 1.0]),
            ("ar_01_tent_1", [0.2656_f32, 0.0332, 0.0332, 1.0]),
            ("ee_10_House_14", [0.1216_f32, 0.0549, 0.0, 1.0]),
        ];
        for (label, tint) in cases {
            assert!(is_non_neutral_tint(tint), "{label} must stay non-neutral");
            assert_eq!(clamp_linear_custom_color_tint(tint), tint, "{label}");
            if pool.has_any() {
                let mut single = synthetic_prop_mesh_info([0.0; 3], [2.0; 3], 1.0);
                single.material_slots = vec![house_mesh.material_slots[1].clone()];
                let mut inst = base_inst.clone();
                inst.custom_color = Some(tint);
                let mut ov = Vec::new();
                apply_prop_actor_material_override(
                    &mut ov, &inst, &single, label, &mut ctx, &mut cache,
                )
                .expect("apply custom linear tint");
                assert_eq!(ov.len(), 1, "{label}");
                assert_ne!(ov[0], wall_pair, "{label} must use TintedOpaque override");
                let rt = MaterialInstanceCloner::open_donor(
                    &mat_dir.join(format!("{}.uasset", ov[0].1)),
                )
                .expect("reparse tinted MIC");
                match rt.inspect_parameters().get("Simple_BaseColorTintMultiply") {
                    Some(ue_asset::material::MaterialParamValue::Vector { value, .. }) => {
                        for ch in 0..3 {
                            assert!(
                                (value[ch] - tint[ch]).abs() < 1e-4,
                                "{label} ch{ch}: expected {}, got {}",
                                tint[ch],
                                value[ch]
                            );
                        }
                    }
                    other => panic!("{label}: missing Simple_BaseColorTintMultiply: {other:?}"),
                }
            }
        }
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn fallen_snow_logs_stumps_and_heaps_cook_as_static_props() {
        for (node, psi) in [
            (
                "Dead_Tree_Snow_7",
                "DATA:/GRAPH/PROPS/VEGETATION_WOOD/LOGS_SNOW/TREELOG_SNOW_02.PSI",
            ),
            (
                "Stump_Snow_1",
                "DATA:/GRAPH/PROPS/VEGETATION_WOOD/SNOWY_STUMP.PSI",
            ),
            (
                "Log_Heap_1",
                "DATA:/GRAPH/PROPS/VEGETATION_WOOD/GB_LOG_HEAP_01_SNOW.PSI",
            ),
        ] {
            assert!(
                !is_foliage_hism_prop(node, psi),
                "{node} ({psi}) must cook as a static prop, not HISM foliage"
            );
        }
    }

    #[test]
    fn foliage_two_sided_binds_default_matte_normal_roughness_when_supplied() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("workspace root");
        let pool = DonorClonerPool::open(root);
        if !pool.has_foliage_two_sided() {
            return;
        }
        let tmp = std::env::temp_dir().join("acr_builder_foliage_matte_nr_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        fs::create_dir_all(&tmp).expect("create temp dir");
        let matte_nr = (
            "/Game/Environments/Test/T_TestFoliageMatteNR".to_string(),
            "T_TestFoliageMatteNR".to_string(),
        );
        let mut cache = PbrMaterialCache::new(
            &pool,
            tmp.clone(),
            "/Game/Environments/Test/Materials".to_string(),
        )
        .with_default_foliage_normal_roughness(Some(matte_nr.clone()));
        let (_, obj) = cache
            .get_or_cook(&CachedMaterialSpec {
                archetype: DonorArchetype::FoliageTwoSided,
                name_hint: "MATTE_LEAF",
                prefix: "MI_TestFolMatte",
                diffuse: Some(("/Game/Test/T_Leaf", "T_Leaf")),
                normal: Some(("/Game/Test/T_LeafBC5N", "T_LeafBC5N")),
                orm: None,
                emissive: None,
                emissive_color: None,
                tint_rgba: None,
                uv_tiling: None,
            })
            .expect("cook matte foliage MIC")
            .expect("foliage MIC pair");
        let rt = MaterialInstanceCloner::open_donor(&tmp.join(format!("{obj}.uasset")))
            .expect("reparse matte foliage MIC");
        assert!(matches!(
            rt.inspect_parameters().get("NormalRoughness"),
            Some(ue_asset::material::MaterialParamValue::Texture { object_name, .. })
                if object_name == "T_TestFoliageMatteNR"
        ));
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn donor_pool_discovers_and_clones_service_park_terrain() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("workspace root");
        let donors = OfficialDonorMics::discover(root);
        let Some(path) = donors.service_park_terrain.as_deref() else {
            return;
        };
        assert!(
            path.ends_with("MI_AlsaceServiceParkTerrain.uasset")
                || path.ends_with("MI_WalesTerrainServicePark.uasset"),
            "unexpected service park donor path: {path:?}"
        );
        let tmp = std::env::temp_dir().join("acr_builder_service_park_donor_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        fs::create_dir_all(&tmp).expect("create temp dir");
        let req = ServiceParkTerrainCloneRequest {
            target_package_path: "/Game/Environments/Test/MI_TestServiceParkTerrain".to_string(),
            target_object_name: "MI_TestServiceParkTerrain".to_string(),
            ..Default::default()
        };
        let out_a = tmp.join("MI_TestServiceParkTerrain.uasset");
        assert!(
            donors
                .clone_service_park_terrain(&req, &out_a)
                .expect("clone via OfficialDonorMics")
        );
        let rt = MaterialInstanceCloner::open_donor(&out_a).expect("reparse cloned MIC");
        let parent_name = rt.parent_material().map(|(_, name)| name);
        assert_eq!(parent_name.as_deref(), Some("M_ServiceParkTerrain"));
        let pool = DonorClonerPool::open(root);
        assert!(pool.has_service_park_terrain());
        let out_b = tmp.join("MI_TestServiceParkTerrainPool.uasset");
        assert!(
            pool.clone_service_park_terrain_and_write(&req, &out_b)
                .expect("clone via DonorClonerPool")
        );
        assert!(out_b.is_file());
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn world_up_snow_boulders_emit_single_unified_section_and_exclude_snowbanks() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("workspace root");
        let pool = DonorClonerPool::open(root);
        let donors = OfficialDonorMics::discover(root);
        if donors.world_up_snow_rock.is_none() {
            return;
        }
        assert!(pool.has_world_up_snow_rock());

        // Genuine snow boulders stay eligible; snowbanks/walls/cliffs/pebbles are always excluded.
        assert!(is_eligible_snow_cap_asset_path(
            "DATA:/PROPS/ROCK_02_SNOW.PSI",
            "WIN32/GRAPH/PROPS/ROCKS/PMA/ROCK_02_SNOW.PMA"
        ));
        assert!(is_eligible_snow_cap_asset_path(
            "DATA:/PROPS/SEA_ROCK_03_AR_SNOW.PSI",
            "WIN32/GRAPH/PROPS/ROCKS/PMA/SEA_ROCK_SNOW.PMA"
        ));
        for excluded_psi in [
            "DATA:/PROPS/ROCKPACKSNOW_01.PSI",
            "DATA:/PROPS/SNOWBLOCK_04.PSI",
            "DATA:/PROPS/SNOW_EMBARKMENT_05.PSI",
            "DATA:/PROPS/SNOW_EMBANKMENT_04.PSI",
            "DATA:/PROPS/SMALLWALL_02.PSI",
            "DATA:/PROPS/WALL_SNOW_01.PSI",
            "DATA:/PROPS/TUNNEL_CLIFF_03.PSI",
            "DATA:/PROPS/GRANITEPEBBLES_01.PSI",
        ] {
            assert!(
                !is_eligible_snow_cap_asset_path(
                    excluded_psi,
                    "WIN32/GRAPH/PROPS/ROCKS/PMA/ROCK_02_SNOW.PMA"
                ),
                "{excluded_psi} must never use world-up snow boulder shader"
            );
        }

        // Verify per-pixel world-up snow boulder emits a single unified mesh section
        // containing both downward (-Z) and upward (+Z) triangles (no triangle splitting!).
        let boulder_sec = P3dRenderSection {
            node_name: "ROCK_02_SNOW".to_string(),
            pma_path: Some("DATA:/PROPS/ROCK_02_SNOW.PMA".to_string()),
            positions: vec![
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            normals: vec![
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
            ],
            uv0: vec![[0.0, 0.0]; 6],
            indices: vec![0, 1, 2, 3, 4, 5],
        };
        let resolved = vec![ResolvedPropSection {
            sec: &boulder_sec,
            pbr_mat: None,
            resolved: ResolvedSectionMic {
                pkg: "/Game/Test/Props/Materials/MI_TestSnowRock_00_ROCK_02_SNOW".to_string(),
                obj: "MI_TestSnowRock_00_ROCK_02_SNOW".to_string(),
                is_masked_foliage: false,
                is_world_up_snow_rock: true,
            },
        }];
        let grouped = group_resolved_lod0_sections(&resolved);
        assert_eq!(
            grouped.by_mat.len(),
            1,
            "expected single unified material slot"
        );
        assert!(
            grouped
                .world_up_snow_rock_pkgs
                .contains("/Game/Test/Props/Materials/MI_TestSnowRock_00_ROCK_02_SNOW")
        );
        let (mat_ref, _, secs) = grouped.by_mat.values().next().expect("single boulder slot");
        assert_eq!(secs.len(), 1);
        assert_eq!(secs[0].indices, boulder_sec.indices);
        assert_eq!(secs[0].positions.len(), 6);

        assert_world_up_snow_boulder_vertex_colors(mat_ref, secs);
        assert_world_up_snow_rock_mic_roundtrip(&pool);
    }

    fn assert_world_up_snow_boulder_vertex_colors(
        mat_ref: &StaticMeshMaterialRef,
        secs: &[P3dRenderSection],
    ) {
        let zero_slots = HashSet::from([0usize]);
        let (snow_sm, _, _) = build_prop_static_mesh_with_lods_with_vc(
            "/Game/Test/SM_SnowBoulder",
            "SM_SnowBoulder",
            &[(mat_ref.clone(), secs.to_vec())],
            &[],
            None,
            Some(&zero_slots),
        )
        .expect("build snow boulder mesh");
        assert_eq!(
            snow_sm.lods[0].colors,
            vec![[0, 0, 0, 255]; 6],
            "MI_MonSisCliffParent boulder must emit explicit BGRA [0,0,0,255] vertex colors"
        );
        let (plain_sm, _, _) = build_prop_static_mesh_with_lods(
            "/Game/Test/SM_PlainRock",
            "SM_PlainRock",
            &[(mat_ref.clone(), secs.to_vec())],
            &[],
            None,
        )
        .expect("build plain rock mesh");
        assert!(
            plain_sm.lods[0].colors.is_empty(),
            "non-snow-rock meshes must keep empty vertex color buffer"
        );
    }

    fn assert_world_up_snow_rock_mic_roundtrip(pool: &DonorClonerPool) {
        // Verify cloned MI_MonSisCliffParent has zero VT refs and binds Mat1/Mat3 cleanly.
        let tmp = std::env::temp_dir().join("acr_builder_world_up_snow_rock_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let out_uasset = tmp.join("MI_TestWorldUpRock.uasset");
        let req = WorldUpSnowRockCloneRequest {
            target_package_path: "/Game/Test/Props/Materials/MI_TestWorldUpRock".to_string(),
            target_object_name: "MI_TestWorldUpRock".to_string(),
            rock_base_color: ("/Game/Test/T_Rock_B".to_string(), "T_Rock_B".to_string()),
            rock_normal: Some(("/Game/Test/T_Rock_N".to_string(), "T_Rock_N".to_string())),
            rock_packed_orm: Some(("/Game/Test/T_Rock_L".to_string(), "T_Rock_L".to_string())),
            snow_base_color: (
                "/Game/Test/T_RockSnowCapB".to_string(),
                "T_RockSnowCapB".to_string(),
            ),
            snow_normal: Some((
                "/Game/Test/T_RockSnowCapN".to_string(),
                "T_RockSnowCapN".to_string(),
            )),
            snow_packed_orm: Some((
                "/Game/Test/T_RockSnowCapL".to_string(),
                "T_RockSnowCapL".to_string(),
            )),
            snow_size_m: None,
            snow_blend_amount: None,
            snow_blend_sharpness: None,
        };
        assert!(
            pool.clone_world_up_snow_rock_and_write(&req, &out_uasset)
                .expect("clone MI_MonSisCliffParent via DonorClonerPool")
        );
        let rt = MaterialInstanceCloner::open_donor(&out_uasset).expect("reopen clone");
        assert!(
            !rt.header
                .names
                .iter()
                .any(|n| n.contains("VT_") || n.contains("VirtualTexture")),
            "world-up snow rock MIC must have zero VT references"
        );
        let params = rt.inspect_parameters();
        assert!(matches!(
            params.get("Mat1_BaseColor(B)"),
            Some(ue_asset::material::MaterialParamValue::Texture { object_name, .. }) if object_name == "T_Rock_B"
        ));
        assert!(matches!(
            params.get("Mat3TextureColor"),
            Some(ue_asset::material::MaterialParamValue::Texture { object_name, .. }) if object_name == "T_RockSnowCapB"
        ));
        assert!(matches!(
            params.get("Mat3_AdditionalBlendFromTop_Amount"),
            Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) if (*value - 1.10).abs() < 1e-4
        ));
        assert!(matches!(
            params.get("Mat3_AdditionalBlendFromTop_Sharpness"),
            Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) if (*value - 5.5).abs() < 1e-4
        ));
        assert!(matches!(
            params.get("Mat3NormalIntensity"),
            Some(ue_asset::material::MaterialParamValue::Scalar { value, .. }) if (*value - 1.25).abs() < 1e-4
        ));
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn foliage_two_sided_donor_rank_prefers_aleppo_pine_over_olive_tree() {
        let pine12 = Path::new(
            "work/acr/acr07-donors/acr/Content/Foliage/Trees/AleppoPine/MI_AleppoPine12LeafMat.uasset",
        );
        let pine07 = Path::new(
            "work/acr/acr07-donors/acr/Content/Foliage/Trees/AleppoPine/MI_AleppoPine07LeafMat.uasset",
        );
        let olive = Path::new(
            "work/acr/acr07-donors/acr/Content/Foliage/Trees/Olivetree/MI_Olivetree01OliveleafMat.uasset",
        );
        assert_eq!(
            foliage_two_sided_donor_rank(pine12),
            DONOR_FOLIAGE_TWO_SIDED_CANDIDATES.len(),
            "MI_AleppoPine12LeafMat must be excluded (InteractiveGrass/UseBend WPO)"
        );
        assert!(foliage_two_sided_donor_rank(pine07) < foliage_two_sided_donor_rank(olive));
    }

    fn test_decal_instance(pos: Vec3, pma: &str, diff: &str) -> PlacedDecalInstance {
        PlacedDecalInstance {
            name: "Turn_629".to_string(),
            world_transform: Mat4::from_translation(pos),
            material: ExtractedPbrMaterial {
                source_path: pma.to_string(),
                shader: "DECAL".to_string(),
                class: WrcgMaterialClass::Decal,
                diffuse_map: Some(diff.to_string()),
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
                normal_space: PmaNormalSpace::Tangent,
            },
            opacity: 1.0,
            sort_priority: 10,
            uv_min: [0.0, 0.0],
            uv_max: [1.0, 1.0],
            tint_rgba: [0.513_726, 0.513_726, 0.513_726, 1.0],
            max_visible_distance: Some(200.0),
            is_puddle: false,
        }
    }

    fn test_phys_prm(kind: PrmSourceKind, x0: f32, pmc: &str) -> ExtractedPrmAsset {
        use wrcg_formats::prm::{PrmFile, PrmPhysMesh};

        ExtractedPrmAsset {
            virtual_path: "COMMON/LEVELS/PT2_PORTUGAL/ROAD.PRM".to_string(),
            kind,
            node_id: None,
            materials: Vec::new(),
            prm: PrmFile {
                materials: Vec::new(),
                sections: Vec::new(),
                phys_meshes: vec![PrmPhysMesh {
                    positions: vec![
                        [x0, 0.0, 0.0],
                        [x0 + 10.0, 0.0, 0.0],
                        [x0 + 10.0, 10.0, 0.0],
                        [x0, 10.0, 0.0],
                    ],
                    triangles: vec![[0, 1, 2], [0, 2, 3]],
                    tri_materials: vec![0, 0],
                    pmc_paths: vec![pmc.to_string()],
                    slot_flags: 0,
                }],
            },
            phys_triangle_count: 2,
            surface_tokens: Vec::new(),
        }
    }

    fn test_render_cobble_prm(x0: f32) -> ExtractedPrmAsset {
        use wrcg_formats::prm::{PrmFile, PrmLod, PrmSection, PrmSubmesh};

        ExtractedPrmAsset {
            virtual_path: "COMMON/LEVELS/PT2_PORTUGAL/INTERSECTION.PRM".to_string(),
            kind: PrmSourceKind::Intersection,
            node_id: None,
            materials: vec![ExtractedPbrMaterial {
                source_path: "WIN32/ROADS/COBBLESTONE.PMA".to_string(),
                shader: "PROCEDURALROAD".to_string(),
                class: WrcgMaterialClass::RoadAsphalt,
                diffuse_map: Some("DATA:/ROADS/RS_COBBLESTONE_SANDY_BROWN_01_01_DIFF.PTX".into()),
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
                normal_space: PmaNormalSpace::Tangent,
            }],
            prm: PrmFile {
                materials: Vec::new(),
                sections: vec![PrmSection {
                    transform: Mat4::from_translation(Vec3::new(x0, 0.0, 0.0)),
                    lods: vec![PrmLod {
                        lod_index: 0,
                        submeshes: vec![PrmSubmesh {
                            geom_index: 0,
                            material_index: 0,
                            positions: vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0]],
                            normals: Vec::new(),
                            uv_raw: Vec::new(),
                            tangents_raw: Vec::new(),
                            colors_raw: Vec::new(),
                            wet_raw: Vec::new(),
                            indices: vec![0, 1, 2],
                        }],
                    }],
                }],
                phys_meshes: Vec::new(),
            },
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
        }
    }

    #[test]
    fn gravel_turn_decal_suppressed_over_cobblestone_but_kept_over_gravel() {
        let prms = vec![
            test_phys_prm(
                PrmSourceKind::Road,
                0.0,
                "/PHYSICALMATERIAL/CCAMCBLOCKPAVE.PMC",
            ),
            test_phys_prm(PrmSourceKind::Road, 20.0, "/PHYSICALMATERIAL/GRAVEL.PMC"),
            test_phys_prm(
                PrmSourceKind::Road,
                40.0,
                "/PHYSICALMATERIAL/UNPAVED_GRAVEL.PMC",
            ),
            test_phys_prm(
                PrmSourceKind::SplineSkinned,
                60.0,
                "/PHYSICALMATERIAL/CCAMCBLOCKPAVE.PMC",
            ),
            test_render_cobble_prm(80.0),
        ];
        let cobble_idx = RoadTriSpatialIndex::build_cobble_paved(&prms);
        let turn_pma = "DATA:/GRAPH/DECALS/GRAVEL/DE_GRAVEL_TURN_CLEAR_01_01.PMA";
        let turn_diff = "DATA:/GRAPH/DECALS/GRAVEL/TEXTURES/DE_GRAVEL_TURN_CLEAR_01_DIFF.PTX";

        assert!(should_suppress_gravel_turn_decal(
            &test_decal_instance(Vec3::new(5.0, 5.0, 0.1), turn_pma, turn_diff),
            Some(&cobble_idx)
        ));
        assert!(should_suppress_gravel_turn_decal(
            &test_decal_instance(Vec3::new(85.0, 2.0, 0.0), turn_pma, turn_diff),
            Some(&cobble_idx)
        ));
        assert!(!should_suppress_gravel_turn_decal(
            &test_decal_instance(Vec3::new(25.0, 5.0, 0.1), turn_pma, turn_diff),
            Some(&cobble_idx)
        ));
        assert!(!should_suppress_gravel_turn_decal(
            &test_decal_instance(Vec3::new(45.0, 5.0, 0.1), turn_pma, turn_diff),
            Some(&cobble_idx)
        ));
        assert!(!should_suppress_gravel_turn_decal(
            &test_decal_instance(Vec3::new(65.0, 5.0, 0.1), turn_pma, turn_diff),
            Some(&cobble_idx)
        ));
        // Overpass height separation keeps gravel turn decal active.
        assert!(!should_suppress_gravel_turn_decal(
            &test_decal_instance(Vec3::new(5.0, 5.0, 10.0), turn_pma, turn_diff),
            Some(&cobble_idx)
        ));
        // Non-gravel-turn decals stay visible over cobblestone roads.
        assert!(!should_suppress_gravel_turn_decal(
            &test_decal_instance(
                Vec3::new(5.0, 5.0, 0.1),
                "DATA:/GRAPH/DECALS/PAINT/WHITE_STRIPE.PMA",
                "DATA:/GRAPH/DECALS/PAINT/WHITE_STRIPE_DIFF.PTX",
            ),
            Some(&cobble_idx)
        ));
    }

    #[test]
    fn rock_snow_cap_albedo_and_normal_are_clean_powdery_nordic_snow() {
        let albedo = build_rock_snow_cap_albedo_rgba8(128);
        assert_eq!(albedo.len(), 128 * 128 * 4);
        let mut min_r = u8::MAX;
        let mut max_r = 0u8;
        for px in albedo.as_chunks::<4>().0 {
            assert_eq!(px[3], 255);
            assert!(
                (204..=224).contains(&px[0])
                    && (218..=234).contains(&px[1])
                    && (228..=240).contains(&px[2]),
                "pixel {px:?} outside cool powdery Nordic snow bounds"
            );
            assert!(
                px[2] >= px[1] && px[1] >= px[0],
                "snow pixel {px:?} must stay cool blue-white"
            );
            min_r = min_r.min(px[0]);
            max_r = max_r.max(px[0]);
        }
        assert!(
            max_r - min_r >= 8,
            "powdery snow albedo must retain soft fine grain variation (span={})",
            max_r - min_r
        );
        let normal = build_rock_snow_cap_normal_rgba8(64);
        assert_eq!(normal.len(), 64 * 64 * 4);
        assert!(
            normal
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| px[2] >= 240 && px[3] == 255),
            "gentle snow normal must stay mostly world-up with soft micro-bump"
        );
    }

    #[test]
    fn gravel_pebbles_excluded_green_grass_blocked_and_decal_ao_nrm_softened() {
        assert!(!is_dark_dirt_track_decal(
            "DE_GRAVEL_PEBBLES_GREY_01_01.PMA"
        ));
        assert!(is_dark_dirt_track_decal("DE_GRAVEL_TURN_CLEAR_01_01.PMA"));
        assert_eq!(GRAVEL_DIRT_TRACK_ALPHA_SCALE, 0.75);

        let pebble = test_decal_instance(
            Vec3::ZERO,
            "DATA:/GRAPH/DECALS/GRAVEL/DE_GRAVEL_PEBBLES_GREY_01_01.PMA",
            "DATA:/GRAPH/DECALS/GRAVEL/TEXTURES/DE_GRAVEL_PEBBLES_GREY_01_DIFF.PTX",
        );
        assert_eq!(
            classify_decal_tint_category(&pebble, true, false, false),
            DecalTintCategory::Standard
        );

        // Grass-dominated terrain mean RGB must never dye gravel skids olive-green.
        let green_grass = [0.11f32, 0.21, 0.06];
        assert_eq!(gravel_decal_harmonized_tint(green_grass, Some(120.0)), None);
        let lifted_on_grass =
            gravel_decal_harmonized_tint(green_grass, Some(85.0)).expect("luma lift only");
        assert!(
            (lifted_on_grass[0] - lifted_on_grass[1]).abs() < 1e-4
                && (lifted_on_grass[1] - lifted_on_grass[2]).abs() < 1e-4,
            "grass terrain must only lift luma neutrally: {lifted_on_grass:?}"
        );
        // Borderline yellow-green earth must keep mult_g <= mult_r * 0.96 and mult_b >= 0.88.
        let ochre_green = [0.18f32, 0.16, 0.085];
        let clamped = gravel_decal_harmonized_tint(ochre_green, Some(120.0)).expect("warm clamp");
        assert!(
            clamped[1] <= clamped[0] * 0.96 + 1e-4 && clamped[2] >= 0.88 - 1e-4,
            "expected olive-free warm earth tint, got {clamped:?}"
        );
        // Neutral grey terrain stays strictly neutral.
        assert_eq!(
            gravel_decal_harmonized_tint([0.20, 0.20, 0.20], Some(120.0)),
            None
        );

        // Decal IOR AO floor remaps [0..=255] -> [165..=255] and forces dielectric B=0.
        let mut ior_rgba = vec![0u8, 120, 165, 255, 128, 120, 165, 255, 255, 120, 165, 255];
        assert!(lift_decal_ior_ao_rgba8(&mut ior_rgba));
        assert_eq!(ior_rgba[0], 165);
        assert_eq!(ior_rgba[2], 0);
        assert_eq!(ior_rgba[4], 210);
        assert_eq!(ior_rgba[6], 0);
        assert_eq!(ior_rgba[8], 255);
        assert_eq!(ior_rgba[10], 0);
        let mut clean_ior = vec![200u8, 120, 0, 255];
        assert!(!lift_decal_ior_ao_rgba8(&mut clean_ior));
        // Bright AO (R >= 165) with metallic B > 0 must still zero metallic while keeping R intact.
        let mut bright_metal_ior = vec![200u8, 120, 165, 255];
        assert!(lift_decal_ior_ao_rgba8(&mut bright_metal_ior));
        assert_eq!(bright_metal_ior, vec![200u8, 120, 0, 255]);
        // Asphalt/Metal decal IORs always cook dielectric overrides so shared B=165 never leaks.
        assert!(should_cook_decal_orm_override(false, SurfaceClass::Asphalt));
        assert!(should_cook_decal_orm_override(false, SurfaceClass::Metal));
        assert!(!should_cook_decal_orm_override(false, SurfaceClass::Gravel));

        // Extreme decal normal maps (|dxy| > 26) scale uniformly by 0.35x; smooth ones stay put.
        let mut extreme_nrm = [168u8, 128, 250, 255].repeat(16);
        assert!(soften_decal_normal_rgba8(&mut extreme_nrm));
        assert_eq!(extreme_nrm[0], 142);
        assert_eq!(extreme_nrm[1], 128);
        let mut calm_nrm = [138u8, 128, 254, 255].repeat(16);
        assert!(!soften_decal_normal_rgba8(&mut calm_nrm));
        assert_eq!(calm_nrm[0], 138);
    }

    #[test]
    fn road_ramp_decal_keeps_deeper_projection_while_vertical_wall_clamps() {
        let ramp_decal = PlacedDecalInstance {
            world_transform: Mat4::from_scale_rotation_translation(
                Vec3::new(3.0, 5.0, 3.46),
                Quat::from_rotation_x(0.25),
                Vec3::new(0.0, 0.0, 2.0),
            ),
            ..test_decal_instance(
                Vec3::ZERO,
                "DATA:/GRAPH/DECALS/GRAVEL/DE_GRAVEL_TURN_CLEAR_01_01.PMA",
                "DATA:/GRAPH/DECALS/GRAVEL/TEXTURES/DE_GRAVEL_TURN_CLEAR_01_DIFF.PTX",
            )
        };
        let ramp_spec = build_decal_actor_spec(
            0,
            &ramp_decal,
            "/Game/Test/MI_Turn".into(),
            "MI_Turn".into(),
            [0.0; 3],
        );
        let ramp_sz = ramp_spec.decal_size_cm.expect("ramp decal_size_cm");
        assert!(
            (ramp_sz[0] - 110.0).abs() < 1e-3,
            "sloped ramp skid (scale.z=3.46 m) must cap at 110 cm half-depth, got {ramp_sz:?}"
        );

        let wall_decal = PlacedDecalInstance {
            world_transform: Mat4::from_scale_rotation_translation(
                Vec3::new(2.0, 2.0, 3.0),
                Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
                Vec3::new(0.0, 0.0, 2.0),
            ),
            ..ramp_decal
        };
        let wall_spec = build_decal_actor_spec(
            1,
            &wall_decal,
            "/Game/Test/MI_Wall".into(),
            "MI_Wall".into(),
            [0.0; 3],
        );
        let wall_sz = wall_spec.decal_size_cm.expect("wall decal_size_cm");
        assert!(
            (wall_sz[0] - 20.0).abs() < 1e-3,
            "vertical wall decal must stay clamped at 20 cm half-depth, got {wall_sz:?}"
        );
    }

    #[test]
    fn asphalt_pothole_decal_clamps_inward_onto_road_ribbon_without_touching_soil() {
        use wrcg_formats::prm::{PrmFile, PrmPhysMesh};

        // Straight tarmac road along X in [-10, 10], Y in [-3, 3].
        let road = ExtractedPrmAsset {
            virtual_path: "COMMON/LEVELS/DE_06/ROAD_13.PRM".to_string(),
            kind: PrmSourceKind::Road,
            node_id: None,
            materials: Vec::new(),
            prm: PrmFile {
                materials: Vec::new(),
                sections: Vec::new(),
                phys_meshes: vec![PrmPhysMesh {
                    positions: vec![
                        [-10.0, -3.0, 0.0],
                        [10.0, -3.0, 0.0],
                        [10.0, 3.0, 0.0],
                        [-10.0, 3.0, 0.0],
                    ],
                    triangles: vec![[0, 1, 2], [0, 2, 3]],
                    tri_materials: vec![0, 0],
                    pmc_paths: vec!["/PHYSICALMATERIAL/CTARMAC.PMC".to_string()],
                    slot_flags: 0,
                }],
            },
            phys_triangle_count: 2,
            surface_tokens: Vec::new(),
        };
        let idx = RoadTriSpatialIndex::build_tarmac_road_ribbon(&[road]);

        // `#473`-style pothole overhanging +1.16 m past y = +3.0.
        let overhanging = Mat4::from_scale_rotation_translation(
            Vec3::new(5.50, 6.09, 0.4),
            Quat::IDENTITY,
            Vec3::new(0.0, 1.115, 0.0),
        );
        let clamped = clamp_asphalt_blemish_transform_to_road(
            overhanging,
            &idx,
            ASPHALT_DECAL_OVERHANG_TOL_M,
        );
        let half_y = clamped.y_axis.truncate().length() * 0.5;
        let cy = clamped.w_axis.y;
        assert!(
            cy + half_y <= 3.02,
            "clamped pothole +Y edge must sit on asphalt (<= 3.0 m), got {}",
            cy + half_y
        );
        assert!(
            (cy - half_y - (-1.93)).abs() < 0.05,
            "in-road -Y edge must stay anchored near -1.93 m, got {}",
            cy - half_y
        );
        assert!((clamped.x_axis.truncate().length() - 5.50).abs() < 1e-3);

        // Soil shoulder decals are excluded from asphalt blemish clamping.
        let soil = test_decal_instance(
            Vec3::new(0.0, 1.5, 0.0),
            "WIN32/DECAL/DECALS_SOIL_TIRE_PRINTS.PMA",
            "DATA:/DECALS/SOIL_TIRE_PRINTS_DIFF.PTX",
        );
        let pothole = test_decal_instance(
            Vec3::new(0.0, 1.5, 0.0),
            "WIN32/DECAL/TARMAC_DECAL_POTHOLE_07_01.PMA",
            "DATA:/DECALS/TARMAC_DECAL_POTHOLE_07_DIFF.PTX",
        );
        assert!(!is_asphalt_surface_blemish_decal(&soil));
        assert!(is_asphalt_surface_blemish_decal(&pothole));

        // 45-degree rotated pothole with a corner overhanging > 0.35 m shrinks onto road while
        // honoring the bounded second-pass overhang tolerance (`min(tol * 0.75, 0.14)`).
        let rotated = Mat4::from_scale_rotation_translation(
            Vec3::new(4.0, 4.0, 0.4),
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_4),
            Vec3::new(0.0, 1.0, 0.0),
        );
        let rot_clamped =
            clamp_asphalt_blemish_transform_to_road(rotated, &idx, ASPHALT_DECAL_OVERHANG_TOL_M);
        let rc = rot_clamped.w_axis.truncate();
        let rx = rot_clamped.x_axis.truncate() * 0.5;
        let ry = rot_clamped.y_axis.truncate() * 0.5;
        let rot_tol = (ASPHALT_DECAL_OVERHANG_TOL_M * 0.75).min(0.14);
        let mut max_abs_y = 0.0f32;
        for (sx, sy) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let corner = rc + rx * sx + ry * sy;
            max_abs_y = max_abs_y.max(corner.y.abs());
            assert!(
                corner.y <= 3.0 + rot_tol + 0.02 && corner.y >= -3.0 - rot_tol - 0.02,
                "rotated clamped corner must sit within bounded overhang tol, got {corner:?}"
            );
        }
        assert!(
            max_abs_y > 3.02,
            "rotated decal must honor overhang_tol_m instead of shrinking to 0.0 (max |y|={max_abs_y})"
        );

        // Small overhang <= 0.35 m stays completely untouched.
        let minor_overhang = Mat4::from_scale_rotation_translation(
            Vec3::new(4.0, 4.0, 0.4),
            Quat::IDENTITY,
            Vec3::new(0.0, 1.25, 0.0),
        );
        assert_eq!(
            clamp_asphalt_blemish_transform_to_road(
                minor_overhang,
                &idx,
                ASPHALT_DECAL_OVERHANG_TOL_M
            ),
            minor_overhang
        );
    }

    #[test]
    fn tarmac_patch_excluded_and_damage_lift_caps_to_dominant_road_luma() {
        assert!(!is_tarmac_asphalt_damage_decal(
            "WIN32/DECAL/ASPHALTDECAL_PATCH_601.PMA"
        ));
        assert!(is_tarmac_asphalt_damage_decal(
            "WIN32/DECAL/PATCH_TARMAC_01_574.PMA"
        ));
        assert!(is_tarmac_asphalt_damage_decal(
            "WIN32/DECAL/TARMAC_DECAL_POTHOLE_07_01.PMA"
        ));

        // Dark Spain tarmac (road_luma = 0.0294): target caps at 0.045, never blowing out ~5x.
        let spain_road = Some([0.0294_f32; 3]);
        assert_eq!(
            resolve_decal_material_tint(
                [0.5, 0.5, 0.5, 1.0],
                DecalTintCategory::TarmacAsphaltDamage,
                spain_road,
                || Some(65.0),
            ),
            None,
            "sRGB 65 (~0.053 lin) must stay unlifted on dark Spain tarmac (cap 0.045)"
        );
        let dark_on_spain = resolve_decal_material_tint(
            [0.5, 0.5, 0.5, 1.0],
            DecalTintCategory::TarmacAsphaltDamage,
            spain_road,
            || Some(40.0),
        )
        .expect("very dark rubble (0.021 lin) lifts modestly to 0.045 cap");
        let eff_spain = srgb_to_linear(40.0 / 255.0) * dark_on_spain[0];
        assert!(
            (eff_spain - 0.045).abs() < 0.002,
            "expected dark Spain lift capped at 0.045, got {eff_spain}"
        );

        // Bright Panzerplatte concrete (road_luma = 0.123): lifts toward 0.123 * 1.18 = 0.145.
        let de_road = Some([0.123_f32; 3]);
        let lifted_de = resolve_decal_material_tint(
            [0.578_125; 4],
            DecalTintCategory::TarmacAsphaltDamage,
            de_road,
            || Some(72.0),
        )
        .expect("pothole on bright concrete lifts toward 1.18x road luma");
        let eff_de = srgb_to_linear(72.0 / 255.0) * lifted_de[0];
        assert!(
            (eff_de - 0.123 * 1.18).abs() < 0.005,
            "expected Panzerplatte lift near 0.145, got {eff_de}"
        );
    }

    #[test]
    fn gravel_pebble_tint_neutralizes_olive_cast_and_clamps_onto_gravel_road() {
        use wrcg_formats::prm::{PrmFile, PrmPhysMesh};

        let pebble = test_decal_instance(
            Vec3::ZERO,
            "DATA:/GRAPH/DECALS/GRAVEL/DE_GRAVEL_PEBBLES_GREY_01_01.PMA",
            "DATA:/GRAPH/DECALS/GRAVEL/TEXTURES/DE_GRAVEL_PEBBLES_GREY_01_DIFF.PTX",
        );
        assert!(is_gravel_pebble_decal(&pebble));

        // Exact pt_07 Big_Gravel_501 `.PLM` tint [0.631, 0.608, 0.545] (* 2 -> [1.262, 1.216, 1.090]).
        let neutral = resolve_gravel_pebble_tint([0.631, 0.608, 0.545, 1.0])
            .expect("pebble tint must neutralize & cap");
        let max_c = neutral[0].max(neutral[1]).max(neutral[2]);
        let neutral_luma = 0.2126 * neutral[0] + 0.7152 * neutral[1] + 0.0722 * neutral[2];
        assert!(
            max_c <= GRAVEL_PEBBLE_MAX_RGB + 1e-5,
            "pebble effective gain must stay <= {GRAVEL_PEBBLE_MAX_RGB}, got {neutral:?}"
        );
        assert!(
            neutral_luma >= GRAVEL_PEBBLE_MIN_LUMA - 1e-4,
            "pebble luminance must stay >= {GRAVEL_PEBBLE_MIN_LUMA}, got {neutral_luma}"
        );
        assert!(
            neutral[1] < neutral[0] * 0.90,
            "pebble green must be trimmed below 0.90 * red to counter intrinsic olive diffuse: {neutral:?}"
        );
        assert!(
            neutral[2] > neutral[1],
            "pebble blue must lift slightly above green for warm dusty limestone: {neutral:?}"
        );

        // Darkened mx_03/mx_05-style pebble tint must floor luminance at >= 0.95 instead of 0.76x.
        let mx_pebble = resolve_gravel_pebble_tint([0.425, 0.425, 0.425, 1.0])
            .expect("mx pebble tint floored to >= 0.95 luma");
        let mx_luma = 0.2126 * mx_pebble[0] + 0.7152 * mx_pebble[1] + 0.0722 * mx_pebble[2];
        assert!(
            mx_luma >= GRAVEL_PEBBLE_MIN_LUMA - 1e-4
                && mx_pebble[1] < mx_pebble[0] * 0.90
                && mx_pebble[2] > mx_pebble[1],
            "mx pebble tint must keep chroma match with luma >= 0.95, got {mx_pebble:?} (luma={mx_luma})"
        );

        let olive = resolve_gravel_pebble_tint([0.50, 0.55, 0.35, 1.0]).expect("olive neutralized");
        assert!(
            olive[1] < olive[0] * 0.90
                && olive[2] > olive[1]
                && olive[0] <= GRAVEL_PEBBLE_MAX_RGB + 1e-5,
            "olive pebble tint must trim green and lift blue relative to green: {olive:?}"
        );

        // Overhanging Big_Gravel_501 corners clamp cleanly onto a gravel road ribbon.
        let gravel_road = ExtractedPrmAsset {
            virtual_path: "COMMON/LEVELS/PT_07/PT2_SS4_ROAD_08.PRM".to_string(),
            kind: PrmSourceKind::Road,
            node_id: None,
            materials: Vec::new(),
            prm: PrmFile {
                materials: Vec::new(),
                sections: Vec::new(),
                phys_meshes: vec![PrmPhysMesh {
                    positions: vec![
                        [-10.0, -3.0, 0.0],
                        [10.0, -3.0, 0.0],
                        [10.0, 3.0, 0.0],
                        [-10.0, 3.0, 0.0],
                    ],
                    triangles: vec![[0, 1, 2], [0, 2, 3]],
                    tri_materials: vec![0, 0],
                    pmc_paths: vec!["/PHYSICALMATERIAL/CGRAVEL.PMC".to_string()],
                    slot_flags: 0,
                }],
            },
            phys_triangle_count: 2,
            surface_tokens: Vec::new(),
        };
        let gravel_idx = RoadTriSpatialIndex::build_gravel_road_ribbon(&[gravel_road]);
        let overhanging_pebble = Mat4::from_scale_rotation_translation(
            Vec3::new(6.0, 6.0, 0.4),
            Quat::IDENTITY,
            Vec3::new(0.0, 1.5, 0.0),
        );
        let clamped = clamp_asphalt_blemish_transform_to_road(
            overhanging_pebble,
            &gravel_idx,
            ASPHALT_DECAL_OVERHANG_TOL_M,
        );
        let half_y = clamped.y_axis.truncate().length() * 0.5;
        assert!(
            clamped.w_axis.y + half_y <= 3.02,
            "pebble decal must clamp onto gravel road without spilling onto grass, got {}",
            clamped.w_axis.y + half_y
        );
    }

    #[test]
    fn tarmac_patch_and_pothole_clamp_strictly_inside_trimmed_section1_tris() {
        // Trimmed tarmac `Section 1` ribbon (`y in [-2.35, +2.35]`), excluding `65 cm` `s1`
        // `M_ServiceParkTerrain` shoulders (`[-3.0, -2.35]` and `[+2.35, +3.0]`).
        let sec1_tris: Vec<WorldTri> = vec![
            ([-10.0, -2.35, 0.0], [10.0, -2.35, 0.0], [10.0, 2.35, 0.0]),
            ([-10.0, -2.35, 0.0], [10.0, 2.35, 0.0], [-10.0, 2.35, 0.0]),
        ];
        let trimmed_idx = RoadTriSpatialIndex::from_world_tris(&sec1_tris);

        let patch_055 = test_decal_instance(
            Vec3::new(0.0, 0.5, 0.0),
            "WIN32/DECAL/ASPHALT_DECAL_ROAD_PATCH3.PMA",
            "DATA:/DECALS/TARMAC_ROAD_PATCH3_DIFF.PTX",
        );
        let patch_045 = test_decal_instance(
            Vec3::new(0.0, 0.5, 0.0),
            "WIN32/DECAL/ASPHALT_DECAL_ROAD_PATCH3_05.PMA",
            "DATA:/DECALS/TARMAC_ROAD_PATCH3_05_DIFF.PTX",
        );
        let pothole_668 = test_decal_instance(
            Vec3::new(0.0, 0.5, 0.0),
            "WIN32/DECAL/TARMAC_POTHOLE_02_04.PMA",
            "DATA:/DECALS/TARMAC_POTHOLE_02_DIFF.PTX",
        );
        for d in [&patch_055, &patch_045, &pothole_668] {
            assert!(is_asphalt_surface_blemish_decal(d));
        }
        assert!(!is_tarmac_asphalt_damage_decal(
            "WIN32/DECAL/ASPHALT_DECAL_ROAD_PATCH3.PMA"
        ));

        // Minor 0.12 m curb overhang stays untouched (tol = 0.18 m), avoiding inward squish on
        // de_06 / es_09 while larger overhangs still clamp cleanly inside section1_tris.
        let minor_overhang = Mat4::from_scale_rotation_translation(
            Vec3::new(3.0, 4.0, 0.4),
            Quat::IDENTITY,
            Vec3::new(0.0, 0.47, 0.0),
        );
        assert_eq!(
            clamp_asphalt_blemish_transform_to_road(
                minor_overhang,
                &trimmed_idx,
                TARMAC_SECTION1_DECAL_OVERHANG_TOL_M,
            ),
            minor_overhang
        );

        // Simulate `6.5 m x 6.5 m` rotated pothole centered on `s2` overhanging onto `s1` shoulder,
        // and a smaller patch overhanging `0.25 m` onto `s1` (> 0.18 m tol).
        let trimmed_second_pass_tol = (TARMAC_SECTION1_DECAL_OVERHANG_TOL_M * 0.75).min(0.14);
        for xf in [
            Mat4::from_scale_rotation_translation(
                Vec3::new(6.5, 6.5, 0.4),
                Quat::from_rotation_z(0.65),
                Vec3::new(0.0, 0.4, 0.0),
            ),
            Mat4::from_scale_rotation_translation(
                Vec3::new(3.0, 4.0, 0.4),
                Quat::IDENTITY,
                Vec3::new(0.0, 0.60, 0.0),
            ),
        ] {
            let clamped = clamp_asphalt_blemish_transform_to_road(
                xf,
                &trimmed_idx,
                TARMAC_SECTION1_DECAL_OVERHANG_TOL_M,
            );
            let c = clamped.w_axis.truncate();
            let rx = clamped.x_axis.truncate() * 0.5;
            let ry = clamped.y_axis.truncate() * 0.5;
            for (sx, sy) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let corner = c + rx * sx + ry * sy;
                assert!(
                    corner.y.abs() <= 2.35 + trimmed_second_pass_tol + 0.02,
                    "trimmed tarmac decal must stay near section1 edge (|y| <= {:.3} m), got {corner:?}",
                    2.35 + trimmed_second_pass_tol + 0.02
                );
            }
        }
    }

    #[test]
    fn tire_trace_near_black_tint_keeps_dark_rubber_floor() {
        let skid = test_tarmac_decal("WIN32/DECAL/TIRE_TRACE_LOW_DOUBLE.PMA", false);
        assert_eq!(
            classify_decal_tint_category(&skid, false, false, false),
            DecalTintCategory::NonSnowWhiteTireprint
        );
        assert_eq!(
            resolve_decal_material_tint(
                [0.0, 0.0, 0.0, 1.0],
                DecalTintCategory::NonSnowWhiteTireprint,
                None,
                || Some(228.5),
            ),
            Some([0.04, 0.04, 0.04, 1.0])
        );
    }

    fn test_uv_prop_section_and_mat(
        source_path: &str,
        shader: &str,
        uv_tiling: [f32; 4],
    ) -> (P3dRenderSection, ExtractedPbrMaterial) {
        let base = P3dRenderSection {
            node_name: "Flag".to_string(),
            pma_path: Some("DRAPEAU_03.PMA".to_string()),
            positions: vec![[0.0, 0.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]],
            uv0: vec![[0.0, 0.25], [1.0, 0.75]],
            indices: vec![0, 0, 0],
        };
        let mat = ExtractedPbrMaterial {
            source_path: source_path.to_string(),
            shader: shader.to_string(),
            class: WrcgMaterialClass::PropOpaque,
            diffuse_map: None,
            alpha_map: None,
            normal_map: None,
            ior_map: None,
            emissive_map: None,
            tint_rgba: [1.0; 4],
            uv_tiling,
            alpha_tested: false,
            two_sided: false,
            has_blend: false,
            blend_bytes: Vec::new(),
            normal_space: PmaNormalSpace::Tangent,
        };
        (base, mat)
    }

    #[test]
    fn prop_uv_tiling_transforms_flag_and_banner_strips() {
        let (base, d3_mat) = test_uv_prop_section_and_mat(
            "WIN32/GRAPH/MARKETING/FLAGS/PMA/DRAPEAU_03.PMA",
            "DATA:/ENGINE/EFFECTS/SURFACES/PBR/GENERIC.PFX",
            [0.155, 1.0, 0.0, 0.0],
        );
        let d3 = clone_section_with_prop_uv_tiling(&base, Some(&d3_mat));
        assert!((d3.uv0[0][0] - DRAPEAU_STRIP_U_INSET).abs() < 1e-6);
        assert!((d3.uv0[1][0] - (0.155 - DRAPEAU_STRIP_U_INSET)).abs() < 1e-6);
        assert!((d3.uv0[1][1] - 0.75).abs() < 1e-6);
        let (_, d4_mat) = test_uv_prop_section_and_mat(
            "WIN32/GRAPH/MARKETING/FLAGS/PMA/DRAPEAU_04.PMA",
            "GENERIC.PFX",
            [0.155, 1.0, 0.155, 0.0],
        );
        let d4 = clone_section_with_prop_uv_tiling(&base, Some(&d4_mat));
        assert!((d4.uv0[0][0] - (0.155 + DRAPEAU_STRIP_U_INSET)).abs() < 1e-6);
        assert!((d4.uv0[1][0] - (0.310 - DRAPEAU_STRIP_U_INSET)).abs() < 1e-6);
        let (_, ar_mat) = test_uv_prop_section_and_mat(
            "WIN32/GRAPH/MARKETING/ROADSIDE_BANNER/PMA/AR_BANNER_SPEEDAGRO.PMA",
            "GENERIC.PFX",
            [1.0, 1.0, 0.0, 0.498],
        );
        let ar_banner = clone_section_with_prop_uv_tiling(&base, Some(&ar_mat));
        assert!((ar_banner.uv0[0][1] - 0.748).abs() < 1e-6);
        let (_, fr_mat) = test_uv_prop_section_and_mat(
            "WIN32/GRAPH/PROPS/FLAGS/FLAGS_CLOTH/PMA/FLAG_BARRIER_FR.PMA",
            "GENERICATLAS.PFX",
            [0.315, 0.202, 0.0, 0.0],
        );
        let fr_flag = clone_section_with_prop_uv_tiling(&base, Some(&fr_mat));
        assert!((fr_flag.uv0[1][0] - 0.315).abs() < 1e-6);
        assert!((fr_flag.uv0[1][1] - 0.1515).abs() < 1e-6);
    }

    #[test]
    fn prop_uv_tiling_preserves_rocks_cliffs_walls_and_buildings() {
        for (path, shader, uv) in [
            ("DRAPEAU_03.PMA", "GENERIC.PFX", [1.0, 1.0, 0.0, 0.0]),
            ("DRAPEAU_03.PMA", "GENERIC.PFX", [0.0, 0.0, 0.0, 0.0]),
            (
                "WIN32/GRAPH/PROPS/ROCKS/ROCK/PMA/ARGENTINE_ROCK_1_5.PMA",
                "GENERIC.PFX",
                [5.0, 5.0, 1.0, 1.0],
            ),
            (
                "WIN32/GRAPH/PROPS/ROCKS/ROCK/PMA/ARGENTINE_ROCK_3.PMA",
                "GENERIC.PFX",
                [1.0, 1.0, 1.0, 1.0],
            ),
            (
                "WIN32/GRAPH/PROPS/ROCKS/VOLCANIC/PMA/CLIFF_MODULE_02_AR.PMA",
                "ROCK.PFX",
                [1.0, 1.0, 30.0, 0.0],
            ),
            (
                "WIN32/GRAPH/PROPS/ROCKS/STONES/PMA/GRANITE_ROCK_07_DARK.PMA",
                "ROCK.PFX",
                [1.0, 2.0, 0.0, 0.0],
            ),
            (
                "WIN32/GRAPH/RAILCLONE/SNOW/PMA/SNOW_EMBANKMENT_04.PMA",
                "ROCK.PFX",
                [0.64, 1.0, 0.0, 0.0],
            ),
            (
                "WIN32/GRAPH/PROPS/ROCKS/STONES/PMA/FI_STONE_01.PMA",
                "ROCK.PFX",
                [2.27, 0.0, 0.0, 0.0],
            ),
            (
                "WIN32/GRAPH/COUNTRY_PROPS/GR_ACROPOLIS/MONASTERY/PMA/MONASTERY_WALL.PMA",
                "GENERIC.PFX",
                [2.0, 2.0, 0.0, 0.0],
            ),
            (
                "WIN32/GRAPH/PROPS/BUILDING/HOUSES/PMA/BARNS_WOOD_02.PMA",
                "GENERICATLASTINTED.PFX",
                [0.5, 0.5, 0.0, 0.5],
            ),
            (
                "WIN32/GRAPH/COUNTRY_PROPS/FI_FINLAND/KAUKOLANHARJU/PMA/CONCRETE.PMA",
                "GENERICATLAS.PFX",
                [0.5, 0.5, 0.0, 0.0],
            ),
            (
                "WIN32/ENGINE/MATERIALS/PROCEDURALROAD.PMA",
                "PROCEDURALROAD.PFX",
                [0.07, 0.07, 0.0, 0.0],
            ),
            (
                "WIN32/GRAPH/PROPS/BUILDING/GLASS.PMA",
                "GLASS.PFX",
                [1.0, 1.0, 8.0, 8.0],
            ),
            (
                "WIN32/GRAPH/MARKETING/FLAGS/PMA/DRAPEAU_03.PMA",
                "TRIPLANAR_ROCK.PFX",
                [0.155, 1.0, 0.0, 0.0],
            ),
        ] {
            let (base, mat) = test_uv_prop_section_and_mat(path, shader, uv);
            let untouched = clone_section_with_prop_uv_tiling(&base, Some(&mat));
            assert_eq!(
                untouched.uv0, base.uv0,
                "must not alter UV0 for {path} ({shader})"
            );
        }
    }

    #[test]
    fn tinted_masked_bake_tints_cloth_preserves_posts_and_forces_opaque() {
        let mut rgba = [
            200, 200, 200, 0, // untinted metal post (alpha = 0)
            255, 255, 255, 255, // tinted cloth banner (alpha = 1)
        ];
        bake_tinted_masked_rgba8(&mut rgba, [0.7804, 0.0745, 0.0]);
        assert_eq!(&rgba[0..4], &[200, 200, 200, 255]);
        assert!(rgba[4] > 220 && rgba[5] > 60 && rgba[5] < 95 && rgba[6] == 0 && rgba[7] == 255);
    }

    #[test]
    fn mud_water_holes_and_mud_pothole_route_as_puddle_decals() {
        assert!(is_puddle_decal(&test_tarmac_decal(
            "WIN32/DECAL/GB_MUD_WATER_HOLES_01.PMA",
            false
        )));
        let mut diff_only = test_tarmac_decal("WIN32/DECAL/GENERIC_01.PMA", false);
        diff_only.material.diffuse_map = Some("DATA:/DECALS/WALES_MUD_POTHOLE_DIFF.PTX".into());
        assert!(is_puddle_decal(&diff_only));
        assert!(!is_puddle_decal(&test_tarmac_decal(
            "WIN32/DECAL/TARMAC_LINES_01.PMA",
            false
        )));
    }

    #[test]
    fn backdrop_prop_intrusion_drops_road_burying_mountain_and_keeps_hollow_ring() {
        let route = vec![
            RoutePoint {
                s_m: 0.0,
                pos: DVec3::new(0.0, 0.0, 100.0),
            },
            RoutePoint {
                s_m: 50.0,
                pos: DVec3::new(50.0, 0.0, 100.0),
            },
        ];
        // Giant FR_FAR_MOUNTAIN_02-like triangle scaled up to cover the route at +40 m elevation.
        let mountain_tris = [[[-1.0_f32, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]];
        let mountain_xf = Mat4::from_translation(Vec3::new(25.0, 0.0, 140.0))
            * Mat4::from_scale(Vec3::splat(500.0));
        assert!(
            backdrop_prop_intrudes_route(
                &mountain_tris,
                mountain_xf,
                &route,
                BACKDROP_ROUTE_INTRUSION_MAX_ABOVE_M,
            ),
            "giant FR_FAR_MOUNTAIN_02 triangle sitting +40 m over the route must be dropped"
        );

        // Giant hollow-ring IT_REMO_FAR_MESH whose outer AABB encloses [-18km..+18km] around the
        // route while all actual triangles lie outside a 10 km inner radius.
        let r_in = 10_000.0_f32;
        let r_out = 18_400.0_f32;
        let mut ring_tris = Vec::new();
        let segs = 16usize;
        for i in 0..segs {
            let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
            let i0 = [a0.cos() * r_in, a0.sin() * r_in, 250.0];
            let i1 = [a1.cos() * r_in, a1.sin() * r_in, 250.0];
            let o0 = [a0.cos() * r_out, a0.sin() * r_out, 500.0];
            let o1 = [a1.cos() * r_out, a1.sin() * r_out, 500.0];
            ring_tris.push([i0, o0, o1]);
            ring_tris.push([i0, o1, i1]);
        }
        assert!(
            !backdrop_prop_intrudes_route(
                &ring_tris,
                Mat4::IDENTITY,
                &route,
                BACKDROP_ROUTE_INTRUSION_MAX_ABOVE_M,
            ),
            "hollow-ring IT_REMO_FAR_MESH with 0 triangles over the route must be preserved"
        );
    }

    #[test]
    fn dark_wales_mud_puddle_never_blows_up_above_one() {
        let puddle = test_tarmac_decal("DG_GRAVELPOTHOLE_ROUND_L_FINE_01_02.PMA", true);
        assert_eq!(
            classify_decal_tint_category(&puddle, true, false, false),
            DecalTintCategory::Standard,
            "puddle gravel pothole decals must never enter DarkGravel lift"
        );
        // Dark Welsh mud (terr_luma = 0.04) with mean_srgb = 104 must never brighten (> 1.0).
        let neutral_dark = gravel_decal_harmonized_tint([0.04, 0.04, 0.04], Some(104.0));
        assert_eq!(
            neutral_dark, None,
            "neutral dark mud with sRGB=104 puddle must stay unlifted"
        );
        let dark_mud = [0.046f32, 0.039, 0.031]; // luma ~ 0.040
        if let Some(tint) = gravel_decal_harmonized_tint(dark_mud, Some(104.0)) {
            let luma = 0.2126 * tint[0] + 0.7152 * tint[1] + 0.0722 * tint[2];
            assert!(
                luma <= 1.01,
                "dark Welsh mud puddle tint must stay dark/harmonized, got {tint:?} (luma={luma})"
            );
        }
        assert!(is_excluded_unanimated_or_floating_prop(
            "StartMarshalHeadset",
            "WIN32/GRAPH/PROPS/START_TABLE_PROPS/CASQUE_ANTIBRUIT.PSI",
            None,
        ));
    }

    #[test]
    fn drapeau_single_sided_shells_keep_opposite_face_culling_and_birch_donor_clones() {
        // Two coplanar shells at y = 0 (mirroring DRAPEAU_01.P3D):
        // Shell A has RH +Y cross product -> UE5 front-facing from -Y;
        // Shell B has RH -Y cross product -> UE5 front-facing from +Y.
        let p_bl = [0.02f32, 0.0, 1.81];
        let p_br = [0.99f32, 0.0, 1.81];
        let p_tr = [0.99f32, 0.0, 2.42];
        let e1_a = Vec3::from_array(p_br) - Vec3::from_array(p_tr);
        let e2_a = Vec3::from_array(p_bl) - Vec3::from_array(p_tr);
        assert!(e1_a.cross(e2_a).y > 0.0, "Shell A must face +Y in UE5 LH");
        let e1_b = Vec3::from_array(p_br) - Vec3::from_array(p_bl);
        let e2_b = Vec3::from_array(p_tr) - Vec3::from_array(p_bl);
        assert!(e1_b.cross(e2_b).y < 0.0, "Shell B must face -Y in UE5 LH");

        // Verify MI_Silverbirch03BarkMat donor round-trips white BirchBareSweden bark textures.
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .canonicalize()
            .expect("repo root");
        let donors = DonorClonerPool::open(&root);
        if donors.has_birch_bark() {
            let tmp = std::env::temp_dir().join("stage_studio_birch_white_bark_test");
            let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
            fs::create_dir_all(&tmp).expect("tmp dir");
            let out_uasset = tmp.join("MI_WrcgTestBirchWhiteBark.uasset");
            let wrote = donors
                .clone_birch_white_bark_and_write(
                    "/Game/Environments/Test/Materials/MI_WrcgTestBirchWhiteBark",
                    "MI_WrcgTestBirchWhiteBark",
                    &out_uasset,
                )
                .expect("clone birch white bark");
            assert!(wrote);
            let reopened = MaterialInstanceCloner::open_donor(&out_uasset).expect("reopen MIC");
            let params = reopened.inspect_parameters();
            assert!(matches!(
                params.get("ColorOpacity"),
                Some(ue_asset::material::MaterialParamValue::Texture { object_name, .. })
                    if object_name == "T_BirchBareSwedenBark_B"
            ));
            assert!(matches!(
                params.get("NormalRoughness"),
                Some(ue_asset::material::MaterialParamValue::Texture { object_name, .. })
                    if object_name == "T_BirchBareSwedenBark_N"
            ));
            let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        }
    }

    #[test]
    fn offroad_wolf_or_finish_arch_is_dropped_while_centered_end_tangent_arch_survives() {
        let route = vec![
            RoutePoint {
                s_m: 0.0,
                pos: DVec3::new(992.95, -1838.18, 1207.0),
            },
            RoutePoint {
                s_m: 30.1,
                pos: DVec3::new(971.89, -1859.63, 1208.0),
            },
        ];
        let mk_prop =
            |name: &str, psi: &str, pos: Vec3| wrcg_formats::stage_extract::PlacedPropInstance {
                node_id: 1,
                node_name: name.to_string(),
                psi_path: psi.to_string(),
                p3d_path: None,
                world_transform: Mat4::from_translation(pos),
                materials: Vec::new(),
                simple_colliders: Vec::new(),
                has_triangle_mesh_collider: false,
                is_static_baked: false,
                max_visible_distance: None,
                is_water: false,
                custom_color: None,
            };
        // ar_10 stray blue WOLF arch (~20 m beyond EndLane, ~7.6 m left of end tangent).
        let ar_stray = mk_prop(
            "Arch_Marketing_Wolf",
            "GRAPH/MARKETING/ARCH_MARKETING_WOLF.PSI",
            Vec3::new(962.88, -1878.93, 1209.24),
        );
        assert!(is_offroad_finish_or_wolf_arch(0, &ar_stray, &route));

        // tk_10 / gb_04 centered WOLF arch 15 m past EndLane along end tangent stays intact.
        let dir = Vec3::new(971.89 - 992.95, -1859.63 - (-1838.18), 0.0).normalize();
        let perp = Vec3::new(-dir.y, dir.x, 0.0);
        let centered_wolf = mk_prop(
            "Arch_Marketing_Wolf",
            "GRAPH/MARKETING/ARCH_MARKETING_WOLF.PSI",
            Vec3::new(971.89, -1859.63, 1208.0) + dir * 15.0 + perp * 0.6,
        );
        assert!(!is_offroad_finish_or_wolf_arch(1, &centered_wolf, &route));

        // Off-road ARCH_FINISH is dropped, while off-road ARCH_MARKETING_ASAHI stays untouched.
        let offroad_finish = mk_prop(
            "Arch_Finish_01",
            "GRAPH/MARKETING/ARCH_FINISH.PSI",
            Vec3::new(962.88, -1878.93, 1209.24),
        );
        assert!(is_offroad_finish_or_wolf_arch(2, &offroad_finish, &route));
        let offroad_asahi = mk_prop(
            "Arch_Marketing_Asahi",
            "GRAPH/MARKETING/ARCH_MARKETING_ASAHI.PSI",
            Vec3::new(962.88, -1878.93, 1209.24),
        );
        assert!(!is_offroad_finish_or_wolf_arch(3, &offroad_asahi, &route));
    }
}
