//! ACR 0.7 Vegetation, 256 m `PCGGrassContainer` (`CustomGrassRegistererComponent`),
//! Roadside `ReplaceableFoliageISMC` Breakable Saplings, and `InstancedFoliageActor` Partitioner.
//!
//! Matches official Supernova ACR 0.7 foliage architecture verified in `WalesS4HafrenSouth`
//! and `GreeceS3Elatia`:
//! - Groundcover / grass partitioned into 256 m (`25_600 cm`) `PCGGrassContainer_25600_<x>_<y>_<z>`
//!   actors owning `CustomGrassRegistererComponent` (`InstanceStartCullDistance = 10_000 cm`,
//!   `InstanceEndCullDistance = 15_000 cm`, `CastShadow = false`,
//!   `bAffectDistanceFieldLighting = false`, `bEnableDensityScaling = true`, `UseRVTBaseColor = true`).
//! - Small roadside bushes & saplings within 12 m of the driving centerline routed to
//!   `ReplaceableFoliageISMC` so `BC_InteractiveGrassManager_C` hot-swaps them into Chaos
//!   destructibles on impact.
//! - Mature trees partitioned into 256 m `InstancedFoliageActor_25600_<x>_<y>_<z>` cells AND
//!   synthesized into clean `SimpleCapsuleCollider` (`PM_WallWoodTreeTrunks`) primitives for
//!   `BakedDataContainer.BakedSimpleCollisionData`!

use glam::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

use wrcg_formats::groundcover::edt_2d_exact;
use wrcg_formats::plm::PlmTerrainLayer;
use wrcg_formats::route::RoutePoint;
use wrcg_formats::stage_extract::{ExtractedPrmAsset, PrmSourceKind};
use wrcg_formats::terrain_extract::ExtractedTerrain;

use crate::bakeddata::{SimpleBoxCollider, SimpleCapsuleCollider};
use crate::crowd_07::PropObstacleObb;
use crate::terrain::{
    HORIZON_SKIRT_MARGIN_M, HorizonSplatLookup, TerrainSurfaceSampler, WorldTri,
    horizon_skirt_bounds_xy_m, sample_horizon_skirt_height_and_slope, terrain_active_xy_bounds,
};

/// Geographic biome region driving verified stock ACR 0.7 tree and multi-species groundcover
/// rosters (so Wales/Germany never spawn Mediterranean `AleppoPine` or dry pinkish grass, and
/// arid/savanna rallies never spawn lush emerald Welsh grass).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FoliageRegion {
    Wales,
    CentralEurope,
    Mediterranean,
    Portugal,
    NordicSnow,
    AridDesert,
    Savanna,
    EastAsia,
    TemperateRainforest,
    Alpine,
}

fn has_region_code(upper: &str, code: &str) -> bool {
    upper
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == code)
}

impl FoliageRegion {
    /// Infer the foliage biome region directly from a stage id / folder slug, treating
    /// known winter/snow rally identifiers (`SE`, `SE2`, `SWEDEN`, `SNOW`, `WINTER`) as
    /// [`Self::NordicSnow`].
    #[must_use]
    pub fn from_stage_id(stage_id: &str) -> Self {
        let up = stage_id.to_ascii_uppercase();
        let is_snow = up.contains("SWEDEN")
            || up.contains("SNOW")
            || up.contains("WINTER")
            || has_region_code(&up, "SE")
            || has_region_code(&up, "SE2");
        Self::from_stage_hint(stage_id, is_snow)
    }

    /// Infer the foliage biome region from a stage slug / level name and snow flag.
    #[must_use]
    pub fn from_stage_hint(stage_hint: &str, is_snow: bool) -> Self {
        if is_snow {
            return Self::NordicSnow;
        }
        let up = stage_hint.to_ascii_uppercase();
        if up.contains("MEXICO")
            || up.contains("GUANAJUATO")
            || up.contains("ARGENTINA")
            || up.contains("CORDOBA")
            || has_region_code(&up, "MX")
            || has_region_code(&up, "AR")
        {
            Self::AridDesert
        } else if up.contains("KENYA")
            || up.contains("NAIVASHA")
            || up.contains("SAFARI")
            || has_region_code(&up, "KE")
        {
            Self::Savanna
        } else if up.contains("JAPAN") || up.contains("AICHI") || has_region_code(&up, "JP") {
            Self::EastAsia
        } else if up.contains("MONTE") || up.contains("BOLLENE") || has_region_code(&up, "MC") {
            Self::Alpine
        } else if up.contains("NEW_ZEALAND")
            || up.contains("NEWZEALAND")
            || up.contains("AUCKLAND")
            || up.contains("CHILE")
            || up.contains("BIOBIO")
            || has_region_code(&up, "NZ")
            || has_region_code(&up, "CL")
        {
            Self::TemperateRainforest
        } else if up.contains("WALES")
            || up.contains("HAFREN")
            || up.contains("WALESGB")
            || has_region_code(&up, "GB")
        {
            Self::Wales
        } else if up.contains("PORTUGAL")
            || has_region_code(&up, "PT")
            || has_region_code(&up, "PT2")
        {
            Self::Portugal
        } else if up.contains("GREECE")
            || up.contains("ELATIA")
            || up.contains("LOUTRAKI")
            || up.contains("ACROPOLIS")
            || up.contains("SPAIN")
            || up.contains("ITALY")
            || up.contains("SARDINIA")
            || up.contains("CORSICA")
            || up.contains("TURKEY")
            || has_region_code(&up, "GR")
            || has_region_code(&up, "ES")
            || has_region_code(&up, "IT")
            || has_region_code(&up, "TK")
        {
            Self::Mediterranean
        } else {
            Self::CentralEurope
        }
    }
}

const WALES_CONIFERS: &[(&str, &str)] = &[
    (
        "/Game/Foliage/Trees/SpruceWales/SM_SpruceWales01",
        "SM_SpruceWales01",
    ),
    (
        "/Game/Foliage/Trees/SpruceWales/SM_SpruceWales02",
        "SM_SpruceWales02",
    ),
    (
        "/Game/Foliage/Trees/SpruceWales/SM_SpruceWales04",
        "SM_SpruceWales04",
    ),
    (
        "/Game/Foliage/Trees/SpruceWales/SM_SpruceWales05",
        "SM_SpruceWales05",
    ),
    (
        "/Game/Foliage/Trees/SpruceWales/SM_SpruceWales06",
        "SM_SpruceWales06",
    ),
    (
        "/Game/Foliage/Trees/SpruceWales/SM_SpruceWales07",
        "SM_SpruceWales07",
    ),
    (
        "/Game/Foliage/Trees/SpruceWales/SM_SpruceWales08",
        "SM_SpruceWales08",
    ),
    (
        "/Game/Foliage/Trees/SpruceWales/SM_SpruceWales09",
        "SM_SpruceWales09",
    ),
    (
        "/Game/Foliage/Trees/LarchWales/SM_LarchWales01",
        "SM_LarchWales01",
    ),
];
const WALES_BROADLEAF: &[(&str, &str)] = &[
    (
        "/Game/Foliage/Trees/SilverbirchWales/SM_SilverbirchWales07",
        "SM_SilverbirchWales07",
    ),
    (
        "/Game/Foliage/Trees/SilverbirchWales/SM_SilverbirchWales08",
        "SM_SilverbirchWales08",
    ),
    (
        "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch03",
        "SM_Silverbirch03",
    ),
    (
        "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch06",
        "SM_Silverbirch06",
    ),
];
const CENTRAL_CONIFERS: &[(&str, &str)] = &[
    ("/Game/Foliage/Trees/Spruce/SM_Spruce01", "SM_Spruce01"),
    ("/Game/Foliage/Trees/Spruce/SM_Spruce02", "SM_Spruce02"),
    ("/Game/Foliage/Trees/Spruce/SM_Spruce05", "SM_Spruce05"),
    ("/Game/Foliage/Trees/Spruce/SM_Spruce06", "SM_Spruce06"),
    ("/Game/Foliage/Trees/Spruce/SM_Spruce07", "SM_Spruce07"),
    ("/Game/Foliage/Trees/Spruce/SM_Spruce08", "SM_Spruce08"),
    ("/Game/Foliage/Trees/Larch/SM_Larch01", "SM_Larch01"),
    ("/Game/Foliage/Trees/Larch/SM_Larch03", "SM_Larch03"),
    ("/Game/Foliage/Trees/Larch/SM_Larch04", "SM_Larch04"),
    (
        "/Game/Foliage/Trees/Blackpine/SM_Blackpine06",
        "SM_Blackpine06",
    ),
    (
        "/Game/Foliage/Trees/Blackpine/SM_Blackpine09",
        "SM_Blackpine09",
    ),
];
const SILVER_BIRCH_TREES: &[(&str, &str)] = &[
    (
        "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch03",
        "SM_Silverbirch03",
    ),
    (
        "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch06",
        "SM_Silverbirch06",
    ),
    (
        "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch12",
        "SM_Silverbirch12",
    ),
    (
        "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch14",
        "SM_Silverbirch14",
    ),
    (
        "/Game/Foliage/Trees/SilverbirchWales/SM_SilverbirchWales07",
        "SM_SilverbirchWales07",
    ),
    (
        "/Game/Foliage/Trees/SilverbirchWales/SM_SilverbirchWales08",
        "SM_SilverbirchWales08",
    ),
];
const CENTRAL_BROADLEAF: &[(&str, &str)] = &[
    (
        "/Game/Foliage/Trees/Blackmaple/SM_Blackmaple01",
        "SM_Blackmaple01",
    ),
    (
        "/Game/Foliage/Trees/Blackmaple/SM_Blackmaple03",
        "SM_Blackmaple03",
    ),
    (
        "/Game/Foliage/Trees/Blackmaple/SM_Blackmaple04",
        "SM_Blackmaple04",
    ),
    (
        "/Game/Foliage/Trees/Blackmaple/SM_Blackmaple06",
        "SM_Blackmaple06",
    ),
];
const EAST_ASIA_BROADLEAF: &[(&str, &str)] = &[
    (
        "/Game/Foliage/Trees/Blackmaple/SM_Blackmaple01",
        "SM_Blackmaple01",
    ),
    (
        "/Game/Foliage/Trees/Blackmaple/SM_Blackmaple03",
        "SM_Blackmaple03",
    ),
    (
        "/Game/Foliage/Trees/Blackmaple/SM_Blackmaple04",
        "SM_Blackmaple04",
    ),
    (
        "/Game/Foliage/Trees/Blackmaple/SM_Blackmaple06",
        "SM_Blackmaple06",
    ),
];
const MED_CONIFERS: &[(&str, &str)] = &[
    (
        "/Game/Foliage/Trees/AleppoPine/SM_AleppoPine02",
        "SM_AleppoPine02",
    ),
    (
        "/Game/Foliage/Trees/Blackpine/SM_Blackpine06",
        "SM_Blackpine06",
    ),
    (
        "/Game/Foliage/Trees/Blackpine/SM_Blackpine09",
        "SM_Blackpine09",
    ),
];
const MED_BROADLEAF: &[(&str, &str)] = &[
    (
        "/Game/Foliage/Trees/Blackmaple/SM_Blackmaple06",
        "SM_Blackmaple06",
    ),
    (
        "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch03",
        "SM_Silverbirch03",
    ),
    (
        "/Game/Foliage/Trees/Silverbirch/SM_Silverbirch06",
        "SM_Silverbirch06",
    ),
];
const ARID_BROADLEAF: &[(&str, &str)] = &[
    (
        "/Game/Foliage/Trees/Olivetree/SM_Olivetree01",
        "SM_Olivetree01",
    ),
    (
        "/Game/Foliage/Trees/Olivetree/SM_Olivetree02",
        "SM_Olivetree02",
    ),
    (
        "/Game/Foliage/Trees/Olivetree/SM_Olivetree03",
        "SM_Olivetree03",
    ),
    (
        "/Game/Foliage/Trees/Smoketree/SM_Smoketree01",
        "SM_Smoketree01",
    ),
];
const ALPINE_CONIFERS: &[(&str, &str)] = &[
    (
        "/Game/Foliage/Trees/SpruceMonteCarlo/SM_SpruceMonteCarlo01",
        "SM_SpruceMonteCarlo01",
    ),
    (
        "/Game/Foliage/Trees/SpruceMonteCarlo/SM_SpruceMonteCarlo02",
        "SM_SpruceMonteCarlo02",
    ),
    (
        "/Game/Foliage/Trees/SpruceMonteCarlo/SM_SpruceMonteCarlo03",
        "SM_SpruceMonteCarlo03",
    ),
    (
        "/Game/Foliage/Trees/SpruceMonteCarlo/SM_SpruceMonteCarlo04",
        "SM_SpruceMonteCarlo04",
    ),
    (
        "/Game/Foliage/Trees/SpruceMonteCarlo/SM_SpruceMonteCarlo05",
        "SM_SpruceMonteCarlo05",
    ),
    (
        "/Game/Foliage/Trees/SpruceMonteCarlo/SM_SpruceMonteCarlo06",
        "SM_SpruceMonteCarlo06",
    ),
    (
        "/Game/Foliage/Trees/SpruceMonteCarlo/SM_SpruceMonteCarlo07",
        "SM_SpruceMonteCarlo07",
    ),
    (
        "/Game/Foliage/Trees/SpruceMonteCarlo/SM_SpruceMonteCarlo08",
        "SM_SpruceMonteCarlo08",
    ),
];
const NORDIC_CONIFERS: &[(&str, &str)] = &[
    (
        "/Game/Foliage/Trees/SpruceSweden/SM_SpruceSweden01",
        "SM_SpruceSweden01",
    ),
    (
        "/Game/Foliage/Trees/SpruceSweden/SM_SpruceSweden02",
        "SM_SpruceSweden02",
    ),
    (
        "/Game/Foliage/Trees/SpruceSweden/SM_SpruceSweden06",
        "SM_SpruceSweden06",
    ),
    (
        "/Game/Foliage/Trees/SpruceSweden/SM_SpruceSweden08",
        "SM_SpruceSweden08",
    ),
    (
        "/Game/Foliage/Trees/SpruceSweden/SM_SpruceSweden09",
        "SM_SpruceSweden09",
    ),
    (
        "/Game/Foliage/Trees/BlackpineSweden/SM_BlackpineSweden01",
        "SM_BlackpineSweden01",
    ),
    (
        "/Game/Foliage/Trees/BlackpineSweden/SM_BlackpineSweden02",
        "SM_BlackpineSweden02",
    ),
    (
        "/Game/Foliage/Trees/BlackpineSweden/SM_BlackpineSweden03",
        "SM_BlackpineSweden03",
    ),
    (
        "/Game/Foliage/Trees/BlackpineSweden/SM_BlackpineSweden04",
        "SM_BlackpineSweden04",
    ),
    (
        "/Game/Foliage/Trees/BlackpineSweden/SM_BlackpineSweden05",
        "SM_BlackpineSweden05",
    ),
    (
        "/Game/Foliage/Trees/BlackpineSweden/SM_BlackpineSweden06",
        "SM_BlackpineSweden06",
    ),
    (
        "/Game/Foliage/Trees/BlackpineSweden/SM_BlackpineSweden07",
        "SM_BlackpineSweden07",
    ),
    (
        "/Game/Foliage/Trees/BlackpineSweden/SM_BlackpineSweden08",
        "SM_BlackpineSweden08",
    ),
];
const NORDIC_BROADLEAF: &[(&str, &str)] = &[
    (
        "/Game/Foliage/Trees/BirchBareSweden/SM_BirchBareSweden01",
        "SM_BirchBareSweden01",
    ),
    (
        "/Game/Foliage/Trees/BirchBareSweden/SM_BirchBareSweden02",
        "SM_BirchBareSweden02",
    ),
    (
        "/Game/Foliage/Trees/BirchBareSweden/SM_BirchBareSweden03",
        "SM_BirchBareSweden03",
    ),
    (
        "/Game/Foliage/Trees/BirchBareSweden/SM_BirchBareSweden04",
        "SM_BirchBareSweden04",
    ),
    (
        "/Game/Foliage/Trees/BeechBareSweden/SM_BeechBareSweden01",
        "SM_BeechBareSweden01",
    ),
    (
        "/Game/Foliage/Trees/BaretreeWhiteSweden/SM_BaretreeWhiteSweden01",
        "SM_BaretreeWhiteSweden01",
    ),
    (
        "/Game/Foliage/Trees/BaretreeWhiteSweden/SM_BaretreeWhiteSweden02",
        "SM_BaretreeWhiteSweden02",
    ),
    (
        "/Game/Foliage/Trees/BaretreeWhiteSweden/SM_BaretreeWhiteSweden06",
        "SM_BaretreeWhiteSweden06",
    ),
    (
        "/Game/Foliage/Trees/BaretreeWhiteSweden/SM_BaretreeWhiteSweden14",
        "SM_BaretreeWhiteSweden14",
    ),
];
const NORDIC_WINTER_SCRUB: &[(&str, &str)] = &[
    (
        "/Game/Foliage/Trees/SpruceSweden/SM_SpruceSweden04",
        "SM_SpruceSweden04",
    ),
    (
        "/Game/Foliage/Trees/SpruceSweden/SM_SpruceSweden07",
        "SM_SpruceSweden07",
    ),
    (
        "/Game/Foliage/Trees/BlackpineSweden/SM_BlackpineSweden09",
        "SM_BlackpineSweden09",
    ),
];
const ARID_TUFTS: &[(&str, &str)] = &[
    (
        "/Game/Foliage/GroundCover/Greece/DryStrawGrass/SM_DryStrawGrass_01",
        "SM_DryStrawGrass_01",
    ),
    (
        "/Game/Foliage/GroundCover/DryGrass05/SM_Drygrass05",
        "SM_Drygrass05",
    ),
    (
        "/Game/Foliage/GroundCover/DryGrass06/SM_Drygrass06",
        "SM_Drygrass06",
    ),
];
const NORDIC_TUFTS: &[(&str, &str)] = &[
    (
        "/Game/Foliage/GroundCover/DryGrass05/SM_Drygrass05",
        "SM_Drygrass05",
    ),
    (
        "/Game/Foliage/GroundCover/DryGrass06/SM_Drygrass06",
        "SM_Drygrass06",
    ),
];
const VEG_LOW_SCRUB: &[(&str, &str)] = &[
    (
        "/Game/Foliage/GroundCover/Willow/SM_Willow_01",
        "SM_Willow_01",
    ),
    (
        "/Game/Foliage/GroundCover/DryGrass06/SM_Drygrass06",
        "SM_Drygrass06",
    ),
    (
        "/Game/Foliage/GroundCover/DryGrass05/SM_Drygrass05",
        "SM_Drygrass05",
    ),
];
const SHRUBS: &[(&str, &str)] = &[
    (
        "/Game/Foliage/Trees/Boxthorn/SM_Boxthorn01",
        "SM_Boxthorn01",
    ),
    (
        "/Game/Foliage/Trees/Boxthorn/SM_Boxthorn02",
        "SM_Boxthorn02",
    ),
    (
        "/Game/Foliage/Trees/Boxthorn/SM_Boxthorn03",
        "SM_Boxthorn03",
    ),
];

/// Recommended minimum scale clamp for `.PWS` / `.PLM` shrubs and low scrub so compact desert
/// and mountain bushes stay proportional instead of ballooning into giant hedgerows.
pub const MIN_PWS_SHRUB_SCALE: f64 = 0.20;
/// Canonical species key for compact low ground scrub (positive-Z meshes safe without lift).
pub const LOW_SCRUB_SPECIES: &str = "low_scrub";
/// Canonical species key for dry desert/savanna low grass tufts.
pub const ARID_TUFT_SPECIES: &str = "arid_tuft";
/// Canonical species key for compact snow-laden winter scrub/saplings on `NordicSnow`.
pub const WINTER_SCRUB_SPECIES: &str = "winter_scrub";

fn is_arid_tuft_token(species: &str) -> bool {
    let lower = species.to_ascii_lowercase();
    lower.contains("arid_tuft") || lower == "tuft"
}

fn is_winter_scrub_token(species: &str) -> bool {
    species.to_ascii_lowercase().contains("winter_scrub")
}

fn is_low_scrub_token(species: &str) -> bool {
    let lower = species.to_ascii_lowercase();
    lower.contains("low_scrub") || lower == "scrub"
}

/// Verified straight-trunked stock ACR 0.7 regional tree/shrub mesh `(package_path, object_name)`
/// (ZERO leaning `SM_Blackmaple02`, ZERO Mediterranean `SM_AleppoPine` on Wales/Central Europe!).
fn is_shrub_token(species: &str) -> bool {
    let lower = species.to_ascii_lowercase();
    lower.contains("shrub")
        || lower.contains("bush")
        || lower.contains("boxthorn")
        || lower.contains("sage")
        || lower.contains("myrtle")
        || lower.contains("azalea_p")
}

fn is_birch_or_aspen_token(species: &str) -> bool {
    let lower = species.to_ascii_lowercase();
    lower.contains("birch") || lower.contains("aspen")
}

fn is_conifer_token(species: &str) -> bool {
    let lower = species.to_ascii_lowercase();
    lower.contains("pine")
        || lower.contains("spruce")
        || lower.contains("larch")
        || lower.contains("fir")
        || lower.contains("conifer")
        || lower.contains("douglas")
}

/// Full biome-curated tree mesh pool for `species` (conifer vs broadleaf vs shrub/scrub/tuft).
/// Every entry is a verified stock ACR 0.7 package path present in the shipping paks.
#[must_use]
pub fn regional_tree_pool(
    region: FoliageRegion,
    species: &str,
) -> &'static [(&'static str, &'static str)] {
    if is_arid_tuft_token(species) {
        return if region == FoliageRegion::NordicSnow {
            NORDIC_TUFTS
        } else {
            ARID_TUFTS
        };
    }
    if is_winter_scrub_token(species) {
        return if region == FoliageRegion::NordicSnow {
            NORDIC_WINTER_SCRUB
        } else {
            VEG_LOW_SCRUB
        };
    }
    if is_low_scrub_token(species) {
        return match region {
            FoliageRegion::NordicSnow => NORDIC_WINTER_SCRUB,
            FoliageRegion::AridDesert | FoliageRegion::Savanna => ARID_TUFTS,
            _ => VEG_LOW_SCRUB,
        };
    }
    if is_shrub_token(species) {
        return if region == FoliageRegion::NordicSnow {
            NORDIC_WINTER_SCRUB
        } else {
            SHRUBS
        };
    }
    if is_birch_or_aspen_token(species)
        && !matches!(region, FoliageRegion::NordicSnow | FoliageRegion::Alpine)
    {
        return SILVER_BIRCH_TREES;
    }
    let conifer = is_conifer_token(species);
    match (region, conifer) {
        (FoliageRegion::Wales | FoliageRegion::TemperateRainforest, true) => WALES_CONIFERS,
        (FoliageRegion::Wales | FoliageRegion::TemperateRainforest, false) => WALES_BROADLEAF,
        (FoliageRegion::CentralEurope | FoliageRegion::EastAsia, true) => CENTRAL_CONIFERS,
        (FoliageRegion::CentralEurope, false) => CENTRAL_BROADLEAF,
        (FoliageRegion::EastAsia, false) => EAST_ASIA_BROADLEAF,
        (FoliageRegion::NordicSnow, true) => NORDIC_CONIFERS,
        (FoliageRegion::Alpine, true) => ALPINE_CONIFERS,
        (FoliageRegion::NordicSnow | FoliageRegion::Alpine, false) => NORDIC_BROADLEAF,
        (
            FoliageRegion::Mediterranean
            | FoliageRegion::Portugal
            | FoliageRegion::AridDesert
            | FoliageRegion::Savanna,
            true,
        ) => MED_CONIFERS,
        (FoliageRegion::Mediterranean | FoliageRegion::Portugal, false) => MED_BROADLEAF,
        (FoliageRegion::AridDesert | FoliageRegion::Savanna, false) => ARID_BROADLEAF,
    }
}

/// Verified strict straight-trunked stock ACR 0.7 regional tree/shrub mesh
/// `(package_path, object_name)` (ZERO leaning `SM_Blackmaple02`, ZERO Mediterranean
/// `SM_AleppoPine` on Wales/Central Europe, ZERO Silver Birch flooding Central Europe!).
#[must_use]
pub fn regional_tree_mesh(
    region: FoliageRegion,
    species: &str,
    variant_hash: usize,
) -> (&'static str, &'static str) {
    let pool = regional_tree_pool(region, species);
    pool[variant_hash % pool.len()]
}

/// Horizontal crown half-radius (meters) for stock ACR 0.7 tree and shrub meshes at `scale = 1.0`
/// (measured from `work/acr/rt/foliage/mesh_bounds.json` `max(extent.x, extent.y) / 100.0`).
#[must_use]
pub fn stock_tree_crown_radius_m(mesh_obj: &str) -> f32 {
    match mesh_obj {
        "SM_AleppoPine01" => 3.65,
        "SM_AleppoPine02" => 5.52,
        "SM_AleppoPine03" => 2.91,
        "SM_BaretreeWhiteSweden01" => 6.38,
        "SM_BaretreeWhiteSweden02" => 5.16,
        "SM_BaretreeWhiteSweden06" => 5.02,
        "SM_BaretreeWhiteSweden14" => 5.31,
        "SM_BeechBare01" | "SM_BeechBareSweden01" => 6.51,
        "SM_BeechBare02" => 1.74,
        "SM_BeechBare03" => 2.39,
        "SM_BirchBareSweden01" => 3.07,
        "SM_BirchBareSweden02" => 3.55,
        "SM_BirchBareSweden03" => 2.89,
        "SM_BirchBareSweden04" | "SM_BlackpineSweden04" => 4.75,
        "SM_Blackmaple01" => 6.12,
        "SM_Blackmaple02" => 5.97,
        "SM_Blackmaple06" => 9.27,
        "SM_Blackpine06" => 3.77,
        "SM_Blackpine09" => 2.70,
        "SM_Blackpine10" => 2.52,
        "SM_BlackpineSweden01" => 2.75,
        "SM_BlackpineSweden02" => 4.01,
        "SM_BlackpineSweden03" => 2.01,
        "SM_BlackpineSweden05" => 7.34,
        "SM_BlackpineSweden06" => 2.54,
        "SM_BlackpineSweden07" => 4.15,
        "SM_BlackpineSweden08" | "SM_SpruceSweden04" => 1.72,
        "SM_BlackpineSweden09" => 1.87,
        "SM_Boxthorn01" => 1.93,
        "SM_Boxthorn02" => 2.65,
        "SM_Boxthorn03" => 4.11,
        "SM_Cypress01" => 0.78,
        "SM_Cypress02" => 0.80,
        "SM_DryStrawGrass_01" => 0.35,
        "SM_Drygrass05" => 0.73,
        "SM_Drygrass06" => 0.76,
        "SM_LarchBare01" => 4.17,
        "SM_LarchBare02" => 3.31,
        "SM_Olivetree01" => 7.83,
        "SM_Olivetree02" => 8.91,
        "SM_Olivetree03" => 4.98,
        "SM_Silverbirch03" => 5.55,
        "SM_Silverbirch06" => 8.17,
        "SM_Silverbirch12" => 4.04,
        "SM_Silverbirch14" => 5.91,
        "SM_Smoketree01" => 3.38,
        "SM_SpruceMonteCarlo01" => 4.51,
        "SM_SpruceMonteCarlo02" => 3.08,
        "SM_SpruceMonteCarlo03" => 2.63,
        "SM_SpruceMonteCarlo04" => 1.80,
        "SM_SpruceMonteCarlo05" => 4.96,
        "SM_SpruceMonteCarlo06" => 3.48,
        "SM_SpruceMonteCarlo07" => 1.23,
        "SM_SpruceMonteCarlo08" => 2.21,
        "SM_SpruceSweden01" => 4.40,
        "SM_SpruceSweden02" => 2.83,
        "SM_SpruceSweden06" => 3.69,
        "SM_SpruceSweden07" => 1.27,
        "SM_SpruceSweden08" => 2.11,
        "SM_SpruceSweden09" => 2.95,
        "SM_SpruceSweden10" => 0.12,
        "SM_SpruceSweden11" => 0.23,
        "SM_Willow_01" => 0.45,
        other if is_shrub_token(other) => 2.50,
        other if is_conifer_token(other) => 3.50,
        _ => 5.50,
    }
}

/// Regional height/scale normalization factor for oversized stock ACR replacement trees.
///
/// Stock `SM_Blackmaple*` meshes are `19.7–22.1 m` tall (`12.2–18.5 m` wide), which dwarfs
/// compact hedgerow and meadow trees in `CentralEurope` (`0.52×`), `Mediterranean` (`0.62×`), and
/// `Wales` (`0.72×`). All other regions and meshes return `1.0`.
#[must_use]
pub(crate) fn stock_tree_height_scale_factor(region: FoliageRegion, mesh_name: &str) -> f32 {
    let base = mesh_name
        .rsplit(['/', '\\', '.'])
        .next()
        .unwrap_or(mesh_name);
    if !base.starts_with("SM_Blackmaple") {
        return 1.0;
    }
    match region {
        FoliageRegion::CentralEurope => 0.52,
        FoliageRegion::Mediterranean | FoliageRegion::Portugal => 0.62,
        FoliageRegion::Wales => 0.72,
        FoliageRegion::EastAsia
        | FoliageRegion::NordicSnow
        | FoliageRegion::AridDesert
        | FoliageRegion::Savanna
        | FoliageRegion::TemperateRainforest
        | FoliageRegion::Alpine => 1.0,
    }
}

/// Region-normalized horizontal crown half-radius (meters) at unscaled `scale = 1.0`.
///
/// Equals [`stock_tree_crown_radius_m`] multiplied by [`stock_tree_height_scale_factor`]. Use
/// this only against *un-normalized* raw scales; callers whose instance matrix already includes
/// [`stock_tree_height_scale_factor`] must use [`stock_tree_crown_radius_m`] directly.
#[must_use]
pub fn stock_tree_crown_radius_m_for_region(region: FoliageRegion, mesh_name: &str) -> f32 {
    let base = mesh_name
        .rsplit(['/', '\\', '.'])
        .next()
        .unwrap_or(mesh_name);
    stock_tree_crown_radius_m(base) * stock_tree_height_scale_factor(region, base)
}

/// Length of the biome tree mesh pool selected for `species`, used by far-forest scatter
/// to spread instances deterministically across every mesh in the pool.
#[must_use]
pub fn regional_tree_pool_len(region: FoliageRegion, species: &str) -> usize {
    regional_tree_pool(region, species).len()
}

/// Stock RVT assets sampled by the verified ACR 0.7 tall grass materials.
pub const RVT_MUNSTER_ASSET: (&str, &str) = (
    "/Game/Environments/AlsaceS2Munster/VirtualTexture/RVT_Munster",
    "RVT_Munster",
);
pub const RVT_GREECE_ELATIA_ASSET: (&str, &str) = (
    "/Game/Environments/GreeceS3Elatia/VirtualTexture/RVT_GreeceS3Elatia",
    "RVT_GreeceS3Elatia",
);
pub const RVT_GREECE_LOUTRAKI_ASSET: (&str, &str) = (
    "/Game/Environments/GreeceS4Loutraki/VirtualTexture/RVT_GreeceS4Loutraki",
    "RVT_GreeceS4Loutraki",
);
/// Stock ACR `M_TerrainMaster_light` instance used by RVT-only terrain writer copies.
pub const RVT_WRITER_MATERIAL: (&str, &str) = (
    "/Game/Environments/AlsaceS2Munster/TerrainMaterialInstances/MI_Terrain9MatBlend1005",
    "MI_Terrain9MatBlend1005",
);
pub const RVT_WRITER_ACTOR_PREFIX: &str = "WrcgRvtWriter_";
pub const RVT_VOLUME_ACTOR_PREFIX: &str = "WrcgRvtVolume_";

const EXT_GREEN_MATS: &[(&str, &str)] = &[
    (
        "/Game/Foliage/GroundCover/GreenGrassLongExtended01/Generated/MI_GreengrassLongExtended_RVT_Munster",
        "MI_GreengrassLongExtended_RVT_Munster",
    ),
    (
        "/Game/Foliage/GroundCover/GreenGrassLongExtended01/Generated/MI_GreenGrassLongExtended_LOD_RVT_Munster",
        "MI_GreenGrassLongExtended_LOD_RVT_Munster",
    ),
];
const EXT_HALFDRY_MATS: &[(&str, &str)] = &[
    (
        "/Game/Foliage/GroundCover/GreenGrassLongExtended01/Generated/MI_GreenGrassLongExtended_HalfDry_RVT_Munster",
        "MI_GreenGrassLongExtended_HalfDry_RVT_Munster",
    ),
    (
        "/Game/Foliage/GroundCover/GreenGrassLongExtended01/Generated/MI_GreenGrassLongExtended_HalfDry_LOD_RVT_Munster",
        "MI_GreenGrassLongExtended_HalfDry_LOD_RVT_Munster",
    ),
];
const EXT_DRY_MATS: &[(&str, &str)] = &[
    (
        "/Game/Foliage/GroundCover/GreenGrassLongExtended01/Generated/MI_GreenGrassLongExtended_Dry_RVT_Munster",
        "MI_GreenGrassLongExtended_Dry_RVT_Munster",
    ),
    (
        "/Game/Foliage/GroundCover/GreenGrassLongExtended01/Generated/MI_GreenGrassLongExtended_Dry_LOD_RVT_Munster",
        "MI_GreenGrassLongExtended_Dry_LOD_RVT_Munster",
    ),
];
const LONG_GREEN_MATS: &[(&str, &str)] = &[
    (
        "/Game/Foliage/GroundCover/GreenGrassLong02/Generated/MI_GreenGrassLong02_RVT_Munster",
        "MI_GreenGrassLong02_RVT_Munster",
    ),
    (
        "/Game/Foliage/GroundCover/GreenGrassLong02/Generated/MI_GreenGrassLong02_LOD_RVT_Munster",
        "MI_GreenGrassLong02_LOD_RVT_Munster",
    ),
];
const LONG_HALFDRY_MATS: &[(&str, &str)] = &[
    (
        "/Game/Foliage/GroundCover/GreenGrassLong02/Generated/MI_GreenGrassLong02_HalfDry_RVT_Munster",
        "MI_GreenGrassLong02_HalfDry_RVT_Munster",
    ),
    (
        "/Game/Foliage/GroundCover/GreenGrassLong02/Generated/MI_GreenGrassLong02_HalfDry_LOD_RVT_Munster",
        "MI_GreenGrassLong02_HalfDry_LOD_RVT_Munster",
    ),
];
const LONG_DRY_MATS: &[(&str, &str)] = &[
    (
        "/Game/Foliage/GroundCover/GreenGrassLong02/Generated/MI_GreenGrassLong02_Dry_RVT_Munster",
        "MI_GreenGrassLong02_Dry_RVT_Munster",
    ),
    (
        "/Game/Foliage/GroundCover/GreenGrassLong02/Generated/MI_GreenGrassLong02_Dry_LOD_RVT_Munster",
        "MI_GreenGrassLong02_Dry_LOD_RVT_Munster",
    ),
];
const RIBWORT_MATS: &[(&str, &str)] = &[(
    "/Game/Foliage/GroundCover/Ribwort/Generated/MI_Ribwort_RVT_Munster",
    "MI_Ribwort_RVT_Munster",
)];
const GREEK_CLUMP_MATS: &[(&str, &str)] = &[(
    "/Game/Foliage/GroundCover/Greece/GrassClump/Generated/MI_GrassClump01_RVT_GreeceS3Elatia",
    "MI_GrassClump01_RVT_GreeceS3Elatia",
)];
const GREEK_FIELD_MATS: &[(&str, &str)] = &[(
    "/Game/Foliage/GroundCover/Greece/FieldGrass/Generated/MI_FieldGrass01_RVT_GreeceS4Loutraki",
    "MI_FieldGrass01_RVT_GreeceS4Loutraki",
)];
const GREEK_WILD_MATS: &[(&str, &str)] = &[(
    "/Game/Foliage/GroundCover/WildGrass/Generated/MI_WildGrassElatia01_RVT_GreeceS3Elatia",
    "MI_WildGrassElatia01_RVT_GreeceS3Elatia",
)];

/// Broad groundcover category driving HISM actor routing, cull distances, and collision policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GroundcoverKind {
    Grass,
    Shrub,
    Rock,
}

/// Measured static-mesh variant entry for multi-mesh groundcover pools (bounds from
/// `work/acr/rt/foliage/mesh_bounds.json` in UE cm plus horizontal footprint radius and height).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundcoverMeshVariant {
    pub mesh_package: &'static str,
    pub mesh_object: &'static str,
    pub origin_cm: [f64; 3],
    pub extent_cm: [f64; 3],
    pub radius_cm: f64,
    pub radius_m: f32,
    pub height_m: f32,
}

impl GroundcoverMeshVariant {
    /// Worst-case horizontal distance (m) from the mesh pivot to its axis-aligned XY bounding
    /// box corners, accounting for off-center pivots (e.g. `SM_BroomCreeper05` reaching
    /// `0.92 m` despite a symmetric `0.486 m` `radius_m`).
    #[must_use]
    pub fn max_horizontal_reach_m(&self) -> f32 {
        let max_x = self.origin_cm[0].abs() + self.extent_cm[0].abs();
        let max_y = self.origin_cm[1].abs() + self.extent_cm[1].abs();
        (max_x.hypot(max_y) * 0.01) as f32
    }
}

/// Verified stock ACR 0.7 groundcover species definition shared by dense splat scatter and
/// HISM emission. `weights` are per-m² densities indexed by `GroundcoverClass` (grass, dry,
/// gravel-grass, forest, bare); `verge_weight` adds short-tuft density along vegetated
/// roadside verges; `verge_mix_weight` adds bare-verge shrub density on empty `VERGE_LAYER`
/// layers (e.g. `Gravel`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundcoverSpeciesDef {
    pub id: &'static str,
    pub kind: GroundcoverKind,
    pub mesh_package: &'static str,
    pub mesh_object: &'static str,
    pub override_materials: &'static [(&'static str, &'static str)],
    pub scale: [f32; 2],
    pub radius_m: f32,
    pub height_m: f32,
    pub max_slope_deg: f32,
    pub cull_start_cm: i32,
    pub cull_end_cm: i32,
    pub sink_cm: f32,
    pub weights: [f32; 5],
    pub verge_weight: f32,
    pub verge_mix_weight: f32,
    pub variants: &'static [GroundcoverMeshVariant],
}

impl GroundcoverSpeciesDef {
    /// `(origin, extent, sphere_radius)` in UE cm used for HISM cluster bounds.
    #[must_use]
    pub fn mesh_bounds_cm(&self) -> ([f64; 3], [f64; 3], f64) {
        if let Some(first) = self.variants.first() {
            return (first.origin_cm, first.extent_cm, first.radius_cm);
        }
        let h = f64::from(self.height_m) * 100.0;
        let r = f64::from(self.radius_m) * 100.0;
        let half = (h * 0.5).max(20.0);
        let radius = (r * r * 2.0 + half * half).sqrt().max(65.0);
        ([0.0, 0.0, half], [r, r, half], radius)
    }

    /// Number of meshes in this species' pool (`1` for single-mesh grass species).
    #[must_use]
    pub fn variant_count(&self) -> usize {
        self.variants.len().max(1)
    }

    /// Resolve a specific mesh variant (wrapping modulo `variant_count()`).
    #[must_use]
    pub fn resolve_variant(&self, variant_index: usize) -> GroundcoverMeshVariant {
        if !self.variants.is_empty() {
            return self.variants[variant_index % self.variants.len()];
        }
        let (origin_cm, extent_cm, radius_cm) = self.mesh_bounds_cm();
        GroundcoverMeshVariant {
            mesh_package: self.mesh_package,
            mesh_object: self.mesh_object,
            origin_cm,
            extent_cm,
            radius_cm,
            radius_m: self.radius_m,
            height_m: self.height_m,
        }
    }
}

const EXT_MESH: &str =
    "/Game/Foliage/GroundCover/GreenGrassLongExtended01/SM_Greengrass_Extended_long_01";
const LONG_MESH: &str = "/Game/Foliage/GroundCover/GreenGrassLong02/SM_GreengrassLong02";
const RIBWORT_MESH: &str = "/Game/Foliage/GroundCover/Ribwort/SM_Ribwort_01";
const GREEN03_MESH: &str = "/Game/Foliage/GroundCover/GreenGrass03/SM_Greengrass03";
const WILD02_MESH: &str = "/Game/Foliage/GroundCover/WildGrass/SM_WildGrass02";
const WILD03_MESH: &str = "/Game/Foliage/GroundCover/WildGrass/SM_WildGrass03";
const SERVICE_PARK_MESH: &str = "/Game/Foliage/GroundCover/WildGrass/SM_WildGrassServicePark";
const SORREL_MESH: &str = "/Game/Foliage/GroundCover/Sorrel/SM_Sorrel_01";
const CLUMP_MESH: &str = "/Game/Foliage/GroundCover/Greece/GrassClump/SM_GrassClump_01";
const FIELD_MESH: &str = "/Game/Foliage/GroundCover/Greece/FieldGrass/SM_FieldGrass_01";
const WILD_ELATIA_MESH: &str = "/Game/Foliage/GroundCover/WildGrass/SM_WildGrassElatia01Wide";
const STRAW_MESH: &str = "/Game/Foliage/GroundCover/Greece/DryStrawGrass/SM_DryStrawGrass_01";
const TALL_MESH: &str = "/Game/Foliage/GroundCover/Greece/GrassTall/SM_GrassTall_01";
const HIGH_MESH: &str = "/Game/Foliage/GroundCover/Greece/HighGrass/SM_HighGrass_01";
const STARWORT_MESH: &str = "/Game/Foliage/GroundCover/Greece/Starwort/SM_Starwort_01";
const FLOWER_MESH: &str = "/Game/Foliage/GroundCover/FlowerPlant01/SM_Flowerplant01";
const DRY05_MESH: &str = "/Game/Foliage/GroundCover/DryGrass05/SM_Drygrass05";
const DRY06_MESH: &str = "/Game/Foliage/GroundCover/DryGrass06/SM_Drygrass06";

const fn contains_ascii_ignore_case(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if haystack.len() < needle.len() {
        return false;
    }
    let mut i = 0;
    while i <= haystack.len() - needle.len() {
        let mut j = 0;
        while j < needle.len() && haystack[i + j].eq_ignore_ascii_case(&needle[j]) {
            j += 1;
        }
        if j == needle.len() {
            return true;
        }
        i += 1;
    }
    false
}

/// True for wide/tall far-overlook grass species (`ELEPHANTGRASS`, `drygrass`, `SM_Drygrass*`,
/// `gc_straw`, `SM_DryStrawGrass_01`, `gc_ext_*`, `gc_long_*`, `gc_field`, `gc_high`, `gc_tall`,
/// `gc_wild`, `SM_WildGrassElatia01Wide`) given extended `340 / 480 m` HISM cull distances so
/// distant overlooks up to `380 m` from the route stay vegetated even from elevated cameras.
#[must_use]
pub const fn is_far_overlook_grass_species(species: &str) -> bool {
    let bytes = species.as_bytes();
    contains_ascii_ignore_case(bytes, b"ELEPHANTGRASS")
        || contains_ascii_ignore_case(bytes, b"gc_long_")
        || contains_ascii_ignore_case(bytes, b"gc_field")
        || contains_ascii_ignore_case(bytes, b"drygrass")
        || contains_ascii_ignore_case(bytes, b"drystrawgrass")
        || contains_ascii_ignore_case(bytes, b"gc_straw")
        || contains_ascii_ignore_case(bytes, b"gc_ext_")
        || contains_ascii_ignore_case(bytes, b"gc_high")
        || contains_ascii_ignore_case(bytes, b"gc_tall")
        || contains_ascii_ignore_case(bytes, b"gc_wild")
        || contains_ascii_ignore_case(bytes, b"wildgrasselatia")
}

/// True for Tier-3 far-overlook grass species whose stock materials have **no** `Camera Fading`
/// parameter (`SM_Drygrass05`, `SM_Drygrass06`, `SM_DryStrawGrass_01`, `ELEPHANTGRASS`).
/// Preferred over `MI_GrassTall01` / `MI_HighGrass01` at `80..380 m` so distant fields stay visible.
#[must_use]
pub const fn is_tier3_non_fading_grass_species(species: &str) -> bool {
    let bytes = species.as_bytes();
    contains_ascii_ignore_case(bytes, b"ELEPHANTGRASS")
        || contains_ascii_ignore_case(bytes, b"drygrass")
        || contains_ascii_ignore_case(bytes, b"drystrawgrass")
        || contains_ascii_ignore_case(bytes, b"gc_straw")
}

/// True for medium or wide/far-overlook grass species (`340 / 480 m`).
#[must_use]
pub const fn is_tall_or_far_grass_species(species: &str) -> bool {
    contains_ascii_ignore_case(species.as_bytes(), b"gc_straw")
        || is_far_overlook_grass_species(species)
}

/// `(start_cull_cm, end_cull_cm)` for a grass species: `340 / 480 m` for wide/far-overlook and
/// dry-straw grass, and `130 / 190 m` for short grass.
#[must_use]
pub const fn grass_cull_distances_cm(species: &str) -> (i32, i32) {
    if is_far_overlook_grass_species(species) {
        (TALL_GRASS_START_CULL_CM, TALL_GRASS_END_CULL_CM)
    } else {
        (GRASS_START_CULL_CM, GRASS_END_CULL_CM)
    }
}

macro_rules! gs {
    ($id:expr, $mesh:expr, $object:expr, $materials:expr, $scale:expr, $radius_m:expr, $height_m:expr, $weights:expr, $verge:expr $(,)?) => {
        GroundcoverSpeciesDef {
            id: $id,
            kind: GroundcoverKind::Grass,
            mesh_package: $mesh,
            mesh_object: $object,
            override_materials: $materials,
            scale: $scale,
            radius_m: $radius_m,
            height_m: $height_m,
            max_slope_deg: 32.0,
            cull_start_cm: grass_cull_distances_cm($id).0,
            cull_end_cm: grass_cull_distances_cm($id).1,
            sink_cm: GRASS_ROOT_SINK_CM,
            weights: $weights,
            verge_weight: $verge,
            verge_mix_weight: 0.0,
            variants: &[],
        }
    };
}

macro_rules! gcv {
    ($pkg:expr, $obj:expr, $origin:expr, $extent:expr, $radius_cm:expr, $radius_m:expr, $height_m:expr $(,)?) => {
        GroundcoverMeshVariant {
            mesh_package: $pkg,
            mesh_object: $obj,
            origin_cm: $origin,
            extent_cm: $extent,
            radius_cm: $radius_cm,
            radius_m: $radius_m,
            height_m: $height_m,
        }
    };
}

const WILLOW_VARIANTS: &[GroundcoverMeshVariant] = &[gcv!(
    "/Game/Foliage/GroundCover/Willow/SM_Willow_01",
    "SM_Willow_01",
    [1.080, 2.746, 23.213],
    [44.559, 41.816, 26.905],
    49.792,
    0.611,
    0.538,
)];

const BROOM_VARIANTS: &[GroundcoverMeshVariant] = &[
    gcv!(
        "/Game/Foliage/GroundCover/BroomCreeper/SM_BroomCreeper01",
        "SM_BroomCreeper01",
        [37.407, -0.543, -2.645],
        [49.744, 34.689, 2.585],
        56.551,
        0.606,
        0.052,
    ),
    gcv!(
        "/Game/Foliage/GroundCover/BroomCreeper/SM_BroomCreeper02",
        "SM_BroomCreeper02",
        [41.315, -5.105, -1.861],
        [49.315, 24.709, 1.861],
        49.827,
        0.552,
        0.050,
    ),
    gcv!(
        "/Game/Foliage/GroundCover/BroomCreeper/SM_BroomCreeper03",
        "SM_BroomCreeper03",
        [39.292, -3.771, -12.427],
        [49.568, 69.783, 12.424],
        71.496,
        0.856,
        0.248,
    ),
    gcv!(
        "/Game/Foliage/GroundCover/BroomCreeper/SM_BroomCreeper04",
        "SM_BroomCreeper04",
        [41.114, -4.549, -1.194],
        [50.304, 19.398, 1.194],
        50.743,
        0.539,
        0.050,
    ),
    gcv!(
        "/Game/Foliage/GroundCover/BroomCreeper/SM_BroomCreeper05",
        "SM_BroomCreeper05",
        [43.885, -0.322, -0.230],
        [47.542, 10.206, 0.228],
        47.578,
        0.486,
        0.050,
    ),
];

const STONE_VARIANTS: &[GroundcoverMeshVariant] = &[
    gcv!(
        "/Game/Props/GreeceProps/GreElaSmallStones/SM_GreElaSmallLimestoneA",
        "SM_GreElaSmallLimestoneA",
        [-1.647, -0.104, 1.107],
        [12.031, 6.387, 8.830],
        15.628,
        0.136,
        0.177,
    ),
    gcv!(
        "/Game/Props/GreeceProps/GreElaSmallStones/SM_GreElaSmallLimestoneB",
        "SM_GreElaSmallLimestoneB",
        [-0.189, -0.319, 0.606],
        [16.676, 14.042, 10.039],
        22.766,
        0.218,
        0.201,
    ),
    gcv!(
        "/Game/Props/GreeceProps/GreElaSmallStones/SM_GreElaSmallLimestoneC",
        "SM_GreElaSmallLimestoneC",
        [0.942, -0.641, 0.815],
        [14.964, 13.769, 10.181],
        21.823,
        0.203,
        0.204,
    ),
    gcv!(
        "/Game/Props/GreeceProps/GreElaSmallStones/SM_GreElaSmallLimestoneE",
        "SM_GreElaSmallLimestoneE",
        [0.594, -0.510, 0.513],
        [17.479, 11.204, 7.522],
        21.743,
        0.208,
        0.150,
    ),
    gcv!(
        "/Game/Props/GreeceProps/GreElaSmallStones/SM_GreElaSmallLimestoneF",
        "SM_GreElaSmallLimestoneF",
        [-1.319, -0.388, -0.332],
        [9.076, 9.122, 8.457],
        14.518,
        0.129,
        0.169,
    ),
];

const ROCK_VARIANTS: &[GroundcoverMeshVariant] = &[
    gcv!(
        "/Game/Props/GreeceProps/GreElaSmallStones/SM_GreElaSmallLimestoneB",
        "SM_GreElaSmallLimestoneB",
        [-0.189, -0.319, 0.606],
        [16.676, 14.042, 10.039],
        22.766,
        0.218,
        0.201,
    ),
    gcv!(
        "/Game/Props/GreeceProps/GreElaSmallStones/SM_GreElaSmallLimestoneC",
        "SM_GreElaSmallLimestoneC",
        [0.942, -0.641, 0.815],
        [14.964, 13.769, 10.181],
        21.823,
        0.203,
        0.204,
    ),
    gcv!(
        "/Game/Props/GreeceProps/GreElaSmallStones/SM_GreElaSmallLimestoneD",
        "SM_GreElaSmallLimestoneD",
        [-1.156, -1.876, 2.100],
        [33.921, 18.482, 17.801],
        40.118,
        0.386,
        0.356,
    ),
];

const GC_WILLOW_DEF: GroundcoverSpeciesDef = GroundcoverSpeciesDef {
    id: "gc_willow",
    kind: GroundcoverKind::Shrub,
    mesh_package: WILLOW_VARIANTS[0].mesh_package,
    mesh_object: WILLOW_VARIANTS[0].mesh_object,
    override_materials: &[],
    scale: [1.0, 1.9],
    radius_m: 0.611,
    height_m: 0.538,
    max_slope_deg: 40.0,
    cull_start_cm: 32_000,
    cull_end_cm: 48_000,
    sink_cm: 5.0,
    weights: [0.22, 0.12, 0.06, 0.20, 0.04],
    verge_weight: 0.0,
    verge_mix_weight: 0.06,
    variants: WILLOW_VARIANTS,
};

const GC_BROOM_DEF: GroundcoverSpeciesDef = GroundcoverSpeciesDef {
    id: "gc_broom",
    kind: GroundcoverKind::Shrub,
    mesh_package: BROOM_VARIANTS[0].mesh_package,
    mesh_object: BROOM_VARIANTS[0].mesh_object,
    override_materials: &[],
    scale: [0.8, 1.3],
    radius_m: 0.856,
    height_m: 0.248,
    max_slope_deg: 55.0,
    cull_start_cm: 26_000,
    cull_end_cm: 40_000,
    sink_cm: 5.0,
    weights: [0.06, 0.18, 0.18, 0.12, 0.08],
    verge_weight: 0.0,
    verge_mix_weight: 0.10,
    variants: BROOM_VARIANTS,
};

const GC_STONE_DEF: GroundcoverSpeciesDef = GroundcoverSpeciesDef {
    id: "gc_stone",
    kind: GroundcoverKind::Rock,
    mesh_package: STONE_VARIANTS[0].mesh_package,
    mesh_object: STONE_VARIANTS[0].mesh_object,
    override_materials: &[],
    scale: [0.6, 2.0],
    radius_m: 0.218,
    height_m: 0.204,
    max_slope_deg: 60.0,
    cull_start_cm: 10_000,
    cull_end_cm: 15_000,
    sink_cm: 3.0,
    weights: [0.0; 5],
    verge_weight: 0.0,
    verge_mix_weight: 0.0,
    variants: STONE_VARIANTS,
};

const GC_ROCK_DEF: GroundcoverSpeciesDef = GroundcoverSpeciesDef {
    id: "gc_rock",
    kind: GroundcoverKind::Rock,
    mesh_package: ROCK_VARIANTS[0].mesh_package,
    mesh_object: ROCK_VARIANTS[0].mesh_object,
    override_materials: &[],
    scale: [2.2, 4.5],
    radius_m: 0.386,
    height_m: 0.356,
    max_slope_deg: 50.0,
    cull_start_cm: 25_000,
    cull_end_cm: 38_000,
    sink_cm: 8.0,
    weights: [0.0; 5],
    verge_weight: 0.0,
    verge_mix_weight: 0.0,
    variants: ROCK_VARIANTS,
};

const GC_BROOM_SPARSE_DEF: GroundcoverSpeciesDef = GroundcoverSpeciesDef {
    id: "gc_broom",
    kind: GroundcoverKind::Shrub,
    mesh_package: BROOM_VARIANTS[0].mesh_package,
    mesh_object: BROOM_VARIANTS[0].mesh_object,
    override_materials: &[],
    scale: [0.8, 1.3],
    radius_m: 0.856,
    height_m: 0.248,
    max_slope_deg: 55.0,
    cull_start_cm: 26_000,
    cull_end_cm: 40_000,
    sink_cm: 5.0,
    weights: [0.04, 0.10, 0.10, 0.06, 0.06],
    verge_weight: 0.0,
    verge_mix_weight: 0.06,
    variants: BROOM_VARIANTS,
};

const GC_WILLOW_PORTUGAL_DEF: GroundcoverSpeciesDef = GroundcoverSpeciesDef {
    id: "gc_willow",
    kind: GroundcoverKind::Shrub,
    mesh_package: WILLOW_VARIANTS[0].mesh_package,
    mesh_object: WILLOW_VARIANTS[0].mesh_object,
    override_materials: &[],
    scale: [0.95, 1.65],
    radius_m: 0.611,
    height_m: 0.538,
    max_slope_deg: 40.0,
    cull_start_cm: 32_000,
    cull_end_cm: 48_000,
    sink_cm: 5.0,
    weights: [0.28, 0.18, 0.12, 0.24, 0.08],
    verge_weight: 0.0,
    verge_mix_weight: 0.14,
    variants: WILLOW_VARIANTS,
};

const GROUNDCOVER_EXTRAS_VEGETATED: &[GroundcoverSpeciesDef] =
    &[GC_WILLOW_DEF, GC_BROOM_DEF, GC_STONE_DEF, GC_ROCK_DEF];
const GROUNDCOVER_EXTRAS_PORTUGAL: &[GroundcoverSpeciesDef] = &[
    GC_WILLOW_PORTUGAL_DEF,
    GC_BROOM_DEF,
    GC_STONE_DEF,
    GC_ROCK_DEF,
];
const GROUNDCOVER_EXTRAS_ARID: &[GroundcoverSpeciesDef] =
    &[GC_BROOM_SPARSE_DEF, GC_STONE_DEF, GC_ROCK_DEF];
const GROUNDCOVER_EXTRAS_NORDIC: &[GroundcoverSpeciesDef] = &[GC_STONE_DEF, GC_ROCK_DEF];

const CENTRAL_GROUNDCOVER: &[GroundcoverSpeciesDef] = &[
    gs!(
        "gc_ext_green",
        EXT_MESH,
        "SM_Greengrass_Extended_long_01",
        EXT_GREEN_MATS,
        [0.55, 0.95],
        4.175,
        0.946,
        [0.10, 0.0, 0.0, 0.08, 0.0],
        0.30,
    ),
    gs!(
        "gc_ext_halfdry",
        EXT_MESH,
        "SM_Greengrass_Extended_long_01",
        EXT_HALFDRY_MATS,
        [0.55, 0.95],
        4.175,
        0.946,
        [0.08, 0.12, 0.06, 0.0, 0.0],
        0.20,
    ),
    gs!(
        "gc_ext_dry",
        EXT_MESH,
        "SM_Greengrass_Extended_long_01",
        EXT_DRY_MATS,
        [0.55, 0.95],
        4.175,
        0.946,
        [0.0, 0.14, 0.12, 0.0, 0.0],
        0.40,
    ),
    gs!(
        "gc_long_green",
        LONG_MESH,
        "SM_GreengrassLong02",
        LONG_GREEN_MATS,
        [1.4, 2.9],
        0.623,
        0.305,
        [0.20, 0.0, 0.0, 0.08, 0.0],
        0.20,
    ),
    gs!(
        "gc_long_halfdry",
        LONG_MESH,
        "SM_GreengrassLong02",
        LONG_HALFDRY_MATS,
        [1.4, 2.9],
        0.623,
        0.305,
        [0.12, 0.16, 0.08, 0.0, 0.0],
        0.10,
    ),
    gs!(
        "gc_long_dry",
        LONG_MESH,
        "SM_GreengrassLong02",
        LONG_DRY_MATS,
        [1.4, 2.9],
        0.623,
        0.305,
        [0.0, 0.20, 0.16, 0.0, 0.0],
        0.30,
    ),
    gs!(
        "gc_ribwort",
        RIBWORT_MESH,
        "SM_Ribwort_01",
        RIBWORT_MATS,
        [0.8, 1.8],
        0.664,
        0.263,
        [0.36, 0.16, 0.16, 0.20, 0.04],
        0.50,
    ),
    gs!(
        "short_greengrass03",
        GREEN03_MESH,
        "SM_Greengrass03",
        &[],
        [0.7, 1.3],
        0.600,
        0.350,
        [0.28, 0.0, 0.0, 0.12, 0.03],
        0.40,
    ),
    gs!(
        "short_wildgrass02",
        WILD02_MESH,
        "SM_WildGrass02",
        &[],
        [0.7, 1.3],
        0.600,
        0.350,
        [0.20, 0.0, 0.0, 0.10, 0.03],
        0.30,
    ),
    gs!(
        "short_wildgrass03",
        WILD03_MESH,
        "SM_WildGrass03",
        &[],
        [0.7, 1.3],
        0.600,
        0.350,
        [0.20, 0.10, 0.08, 0.10, 0.04],
        0.50,
    ),
    gs!(
        "short_sorrel",
        SORREL_MESH,
        "SM_Sorrel_01",
        &[],
        [0.8, 1.3],
        0.752,
        0.020,
        [0.10, 0.06, 0.0, 0.08, 0.04],
        0.10,
    ),
];

const MED_GROUNDCOVER: &[GroundcoverSpeciesDef] = &[
    gs!(
        "gc_clump",
        CLUMP_MESH,
        "SM_GrassClump_01",
        GREEK_CLUMP_MATS,
        [0.7, 1.4],
        0.449,
        0.193,
        [0.30, 0.05, 0.0, 0.10, 0.0],
        0.0,
    ),
    gs!(
        "gc_field",
        FIELD_MESH,
        "SM_FieldGrass_01",
        GREEK_FIELD_MATS,
        [0.8, 1.6],
        0.471,
        0.311,
        [0.24, 0.10, 0.08, 0.08, 0.0],
        0.0,
    ),
    gs!(
        "gc_wild",
        WILD_ELATIA_MESH,
        "SM_WildGrassElatia01Wide",
        GREEK_WILD_MATS,
        [0.7, 1.3],
        2.720,
        0.345,
        [0.20, 0.0, 0.0, 0.10, 0.0],
        0.10,
    ),
    gs!(
        "gc_straw",
        STRAW_MESH,
        "SM_DryStrawGrass_01",
        &[],
        [1.05, 2.05],
        0.501,
        0.368,
        [0.0, 0.30, 0.28, 0.0, 0.12],
        0.60,
    ),
    gs!(
        "gc_tall",
        TALL_MESH,
        "SM_GrassTall_01",
        &[],
        [0.8, 1.4],
        0.424,
        0.347,
        [0.08, 0.06, 0.0, 0.0, 0.0],
        0.25,
    ),
    gs!(
        "gc_high",
        HIGH_MESH,
        "SM_HighGrass_01",
        &[],
        [0.8, 1.3],
        1.119,
        1.600,
        [0.0, 0.12, 0.0, 0.0, 0.0],
        0.10,
    ),
    gs!(
        "gc_starwort",
        STARWORT_MESH,
        "SM_Starwort_01",
        &[],
        [0.8, 1.3],
        0.754,
        0.821,
        [0.06, 0.0, 0.0, 0.06, 0.0],
        0.20,
    ),
    gs!(
        "gc_sorrel",
        SORREL_MESH,
        "SM_Sorrel_01",
        &[],
        [0.8, 1.3],
        0.752,
        0.020,
        [0.10, 0.04, 0.0, 0.06, 0.03],
        0.10,
    ),
    gs!(
        "gc_flower",
        FLOWER_MESH,
        "SM_Flowerplant01",
        &[],
        [1.3, 2.6],
        0.638,
        0.481,
        [0.03, 0.02, 0.0, 0.0, 0.0],
        0.10,
    ),
    gs!(
        "short_drygrass05",
        DRY05_MESH,
        "SM_Drygrass05",
        &[],
        [1.05, 1.75],
        1.027,
        0.371,
        [0.10, 0.20, 0.14, 0.0, 0.03],
        0.50,
    ),
    gs!(
        "short_drygrass06",
        DRY06_MESH,
        "SM_Drygrass06",
        &[],
        [0.8, 1.4],
        0.989,
        0.835,
        [0.04, 0.16, 0.0, 0.0, 0.0],
        0.20,
    ),
];

/// Lush olive-green non-RVT groundcover palette for Portugal (`PT` / `PT2_PORTUGAL`): routes 100%
/// of grass groundcover to pure olive-green `short_greengrass03` (`T_Wild_Grass_oilpa0_4K_D`),
/// omitting `gc_straw`, drygrass, `short_sorrel` (maroon freckles), `short_wildgrass03`,
/// `short_wildgrass02` (`MI_WildGrass02`), `short_servicepark` (`MI_WildGrassServicePark01`), and
/// all RVT-override grass (`gc_clump`, `gc_long_green`, `gc_field`) so blades never bind
/// `DryGrass01/Mossy_Ground_tkimcejew_2K_BaseColor2` (maroon/rust freckles) or RVT volumes while
/// preserving full gravel-grass/verge densities and Mediterranean trees/shrubs.
const PORTUGAL_GROUNDCOVER: &[GroundcoverSpeciesDef] = &[gs!(
    "short_greengrass03",
    GREEN03_MESH,
    "SM_Greengrass03",
    &[],
    [0.70, 1.45],
    0.600,
    0.350,
    [1.14, 0.56, 0.55, 0.62, 0.19],
    2.15,
)];

const WALES_GROUNDCOVER: &[GroundcoverSpeciesDef] = &[
    gs!(
        "short_greengrass03",
        GREEN03_MESH,
        "SM_Greengrass03",
        &[],
        [0.7, 1.3],
        0.600,
        0.350,
        [0.41, 0.0, 0.18, 0.12, 0.05],
        0.54,
    ),
    gs!(
        "short_wildgrass02",
        WILD02_MESH,
        "SM_WildGrass02",
        &[],
        [0.7, 1.3],
        0.600,
        0.350,
        [0.30, 0.0, 0.14, 0.10, 0.05],
        0.41,
    ),
    gs!(
        "short_wildgrass03",
        WILD03_MESH,
        "SM_WildGrass03",
        &[],
        [0.7, 1.3],
        0.600,
        0.350,
        [0.27, 0.08, 0.16, 0.10, 0.05],
        0.61,
    ),
    gs!(
        "short_servicepark",
        SERVICE_PARK_MESH,
        "SM_WildGrassServicePark",
        &[],
        [0.7, 1.3],
        0.600,
        0.350,
        [0.34, 0.0, 0.12, 0.10, 0.04],
        0.47,
    ),
    gs!(
        "short_sorrel",
        SORREL_MESH,
        "SM_Sorrel_01",
        &[],
        [0.8, 1.3],
        0.752,
        0.020,
        [0.10, 0.05, 0.0, 0.08, 0.05],
        0.10,
    ),
];

const NORDIC_GROUNDCOVER: &[GroundcoverSpeciesDef] = &[
    gs!(
        "short_drygrass05",
        DRY05_MESH,
        "SM_Drygrass05",
        &[],
        [1.05, 1.75],
        1.027,
        0.371,
        [0.0, 0.24, 0.10, 0.0, 0.10],
        0.20,
    ),
    gs!(
        "short_drygrass06",
        DRY06_MESH,
        "SM_Drygrass06",
        &[],
        [0.8, 1.4],
        0.989,
        0.835,
        [0.0, 0.20, 0.0, 0.0, 0.08],
        0.15,
    ),
];

const ARID_GROUNDCOVER: &[GroundcoverSpeciesDef] = &[
    gs!(
        "short_drygrass05",
        DRY05_MESH,
        "SM_Drygrass05",
        &[],
        [1.05, 1.75],
        1.027,
        0.371,
        [0.06, 0.28, 0.16, 0.04, 0.06],
        0.22,
    ),
    gs!(
        "short_drygrass06",
        DRY06_MESH,
        "SM_Drygrass06",
        &[],
        [0.8, 1.4],
        0.989,
        0.835,
        [0.04, 0.22, 0.12, 0.02, 0.04],
        0.16,
    ),
    gs!(
        "gc_straw",
        STRAW_MESH,
        "SM_DryStrawGrass_01",
        &[],
        [1.05, 1.95],
        0.501,
        0.368,
        [0.04, 0.34, 0.22, 0.04, 0.08],
        0.24,
    ),
    gs!(
        "gc_high",
        HIGH_MESH,
        "SM_HighGrass_01",
        &[],
        [0.7, 1.2],
        1.119,
        1.600,
        [0.0, 0.06, 0.02, 0.0, 0.0],
        0.0,
    ),
];

const SAVANNA_GROUNDCOVER: &[GroundcoverSpeciesDef] = &[
    gs!(
        "short_drygrass05",
        DRY05_MESH,
        "SM_Drygrass05",
        &[],
        [0.65, 1.15],
        1.027,
        0.371,
        [0.08, 0.26, 0.14, 0.06, 0.04],
        0.24,
    ),
    gs!(
        "short_drygrass06",
        DRY06_MESH,
        "SM_Drygrass06",
        &[],
        [0.8, 1.4],
        0.989,
        0.835,
        [0.08, 0.24, 0.12, 0.06, 0.04],
        0.20,
    ),
    gs!(
        "gc_straw",
        STRAW_MESH,
        "SM_DryStrawGrass_01",
        &[],
        [0.70, 1.25],
        0.501,
        0.368,
        [0.06, 0.30, 0.12, 0.04, 0.04],
        0.16,
    ),
    gs!(
        "gc_tall",
        TALL_MESH,
        "SM_GrassTall_01",
        &[],
        [0.8, 1.4],
        0.424,
        0.347,
        [0.06, 0.12, 0.06, 0.04, 0.0],
        0.16,
    ),
    gs!(
        "gc_high",
        HIGH_MESH,
        "SM_HighGrass_01",
        &[],
        [0.8, 1.3],
        1.119,
        1.600,
        [0.04, 0.14, 0.03, 0.03, 0.0],
        0.0,
    ),
];

const EAST_ASIA_GROUNDCOVER: &[GroundcoverSpeciesDef] = &[
    gs!(
        "gc_ext_green",
        EXT_MESH,
        "SM_Greengrass_Extended_long_01",
        EXT_GREEN_MATS,
        [0.55, 0.95],
        4.175,
        0.946,
        [0.08, 0.0, 0.0, 0.06, 0.0],
        0.22,
    ),
    gs!(
        "gc_ext_halfdry",
        EXT_MESH,
        "SM_Greengrass_Extended_long_01",
        EXT_HALFDRY_MATS,
        [0.55, 0.95],
        4.175,
        0.946,
        [0.05, 0.06, 0.04, 0.0, 0.0],
        0.14,
    ),
    gs!(
        "gc_long_green",
        LONG_MESH,
        "SM_GreengrassLong02",
        LONG_GREEN_MATS,
        [1.4, 2.9],
        0.623,
        0.305,
        [0.14, 0.0, 0.0, 0.06, 0.0],
        0.16,
    ),
    gs!(
        "gc_long_halfdry",
        LONG_MESH,
        "SM_GreengrassLong02",
        LONG_HALFDRY_MATS,
        [1.4, 2.9],
        0.623,
        0.305,
        [0.08, 0.08, 0.04, 0.0, 0.0],
        0.10,
    ),
    gs!(
        "gc_ribwort",
        RIBWORT_MESH,
        "SM_Ribwort_01",
        RIBWORT_MATS,
        [0.8, 1.8],
        0.664,
        0.263,
        [0.20, 0.06, 0.08, 0.14, 0.03],
        0.30,
    ),
    gs!(
        "short_greengrass03",
        GREEN03_MESH,
        "SM_Greengrass03",
        &[],
        [0.7, 1.3],
        0.600,
        0.350,
        [0.16, 0.0, 0.0, 0.08, 0.02],
        0.24,
    ),
    gs!(
        "short_wildgrass02",
        WILD02_MESH,
        "SM_WildGrass02",
        &[],
        [0.7, 1.3],
        0.600,
        0.350,
        [0.12, 0.0, 0.0, 0.06, 0.02],
        0.20,
    ),
    gs!(
        "short_wildgrass03",
        WILD03_MESH,
        "SM_WildGrass03",
        &[],
        [0.7, 1.3],
        0.600,
        0.350,
        [0.12, 0.06, 0.06, 0.06, 0.02],
        0.28,
    ),
    gs!(
        "short_sorrel",
        SORREL_MESH,
        "SM_Sorrel_01",
        &[],
        [0.8, 1.3],
        0.752,
        0.020,
        [0.06, 0.04, 0.0, 0.06, 0.02],
        0.08,
    ),
    gs!(
        "gc_clump",
        CLUMP_MESH,
        "SM_GrassClump_01",
        GREEK_CLUMP_MATS,
        [0.7, 1.4],
        0.449,
        0.193,
        [0.20, 0.06, 0.06, 0.08, 0.03],
        0.34,
    ),
    gs!(
        "gc_field",
        FIELD_MESH,
        "SM_FieldGrass_01",
        GREEK_FIELD_MATS,
        [0.8, 1.6],
        0.471,
        0.311,
        [0.18, 0.12, 0.10, 0.08, 0.03],
        0.30,
    ),
    gs!(
        "gc_wild",
        WILD_ELATIA_MESH,
        "SM_WildGrassElatia01Wide",
        GREEK_WILD_MATS,
        [0.7, 1.3],
        2.720,
        0.345,
        [0.12, 0.04, 0.04, 0.06, 0.0],
        0.18,
    ),
    gs!(
        "gc_straw",
        STRAW_MESH,
        "SM_DryStrawGrass_01",
        &[],
        [1.05, 2.05],
        0.501,
        0.368,
        [0.08, 0.28, 0.18, 0.0, 0.04],
        0.36,
    ),
    gs!(
        "gc_tall",
        TALL_MESH,
        "SM_GrassTall_01",
        &[],
        [0.8, 1.4],
        0.424,
        0.347,
        [0.06, 0.08, 0.04, 0.0, 0.0],
        0.24,
    ),
    gs!(
        "gc_high",
        HIGH_MESH,
        "SM_HighGrass_01",
        &[],
        [0.8, 1.3],
        1.119,
        1.600,
        [0.0, 0.08, 0.04, 0.0, 0.0],
        0.08,
    ),
    gs!(
        "gc_starwort",
        STARWORT_MESH,
        "SM_Starwort_01",
        &[],
        [0.8, 1.3],
        0.754,
        0.821,
        [0.04, 0.0, 0.0, 0.04, 0.0],
        0.12,
    ),
    gs!(
        "gc_flower",
        FLOWER_MESH,
        "SM_Flowerplant01",
        &[],
        [1.3, 2.4],
        0.638,
        0.481,
        [0.02, 0.02, 0.0, 0.0, 0.0],
        0.08,
    ),
];

/// Regional groundcover species roster (tall Munster RVT grass on Central Europe, emerald +
/// feathery/straw blend on East Asia, lush green grass on Portugal, Greek RVT/meadow species on
/// dry Mediterranean, dry/straw grass without lush green spam on `AridDesert` / `Savanna`, compact
/// non-RVT species elsewhere).
#[must_use]
pub fn regional_groundcover_roster(region: FoliageRegion) -> &'static [GroundcoverSpeciesDef] {
    match region {
        FoliageRegion::CentralEurope => CENTRAL_GROUNDCOVER,
        FoliageRegion::EastAsia => EAST_ASIA_GROUNDCOVER,
        FoliageRegion::Portugal => PORTUGAL_GROUNDCOVER,
        FoliageRegion::Mediterranean => MED_GROUNDCOVER,
        FoliageRegion::Wales | FoliageRegion::TemperateRainforest => WALES_GROUNDCOVER,
        FoliageRegion::NordicSnow | FoliageRegion::Alpine => NORDIC_GROUNDCOVER,
        FoliageRegion::AridDesert => ARID_GROUNDCOVER,
        FoliageRegion::Savanna => SAVANNA_GROUNDCOVER,
    }
}

/// Regional non-grass procedural groundcover species (`gc_willow`, `gc_broom`, `gc_stone`,
/// `gc_rock`). `AridDesert`/`Savanna` omit lush `gc_willow` and keep sparse low broom scrub plus
/// limestone stones/rocks. `NordicSnow`/`Alpine` skip summer `gc_willow`/`gc_broom` while keeping
/// stones/rocks off snow and ice layers via `GroundcoverLayerFlags::STONY`. Portugal boosts
/// `gc_willow` roadside verge presence and tightens its scale to `[0.95..1.65]`.
#[must_use]
pub fn regional_groundcover_extras_roster(
    region: FoliageRegion,
) -> &'static [GroundcoverSpeciesDef] {
    match region {
        FoliageRegion::Portugal => GROUNDCOVER_EXTRAS_PORTUGAL,
        FoliageRegion::CentralEurope
        | FoliageRegion::Mediterranean
        | FoliageRegion::Wales
        | FoliageRegion::EastAsia
        | FoliageRegion::TemperateRainforest => GROUNDCOVER_EXTRAS_VEGETATED,
        FoliageRegion::AridDesert | FoliageRegion::Savanna => GROUNDCOVER_EXTRAS_ARID,
        FoliageRegion::NordicSnow | FoliageRegion::Alpine => GROUNDCOVER_EXTRAS_NORDIC,
    }
}

/// True when `species` identifies one of the non-grass procedural groundcover species
/// (`gc_willow`, `gc_broom`, `gc_stone`, `gc_rock`).
#[must_use]
pub fn is_groundcover_extra_species(species: &str) -> bool {
    GROUNDCOVER_EXTRAS_VEGETATED
        .iter()
        .any(|d| d.id.eq_ignore_ascii_case(species))
}

/// Canonical species prefix for exotic WRCG native `.P3D` flora routed to cooked HISM meshes.
pub const NATIVE_FLORA_SPECIES_PREFIX: &str = "native_flora:";

/// Exotic flora tokens absent from stock ACR 0.7 shipping paks (routed to native WRCG `.P3D`s).
const EXOTIC_NATIVE_FLORA_TOKENS: &[&str] = &[
    "CACTUS",
    "PRICKY",
    "PRICKLY",
    "SAGUAR",
    "ALOE",
    "AGAVE",
    "MESQUITE",
    "YUCCA",
    "ACACIA",
    "BAOBAB",
    "EUPHORB",
    "TIPUANA",
    "PALM",
    "PALMETTO",
    "BAMBOO",
    "EUCALYPTUS",
    "CHERRY",
    "SAKURA",
    "KAURI",
    "WHEKI",
    "PAMPA",
    "BANANA",
    "CRYPTOMERIA",
    "GINKO",
    "GINKGO",
    "SYZYGIUM",
    "ELEPHANTGRASS",
    "TREE_03_YELLOW",
    "ERABLE",
    "EGG_BUSH",
    "PINEJAPAN",
    "SIBERIANPINE",
    "EUROPEANLINDEN",
    "NICOTIANAGLAUCA",
    "BUSHDEAD_SNOW",
    "TREEFERN",
    "PONGA",
    "CYATHEA",
    "NIKAU",
];

/// Non-woody / low exotic flora tokens that must never emit fake tree-trunk collision capsules.
const NATIVE_FLORA_LOW_TOKENS: &[&str] = &[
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
];

/// Tall woody exotic flora tokens (plus columnar cacti and banana trees) eligible for trunk
/// collision capsules when tall enough.
const NATIVE_FLORA_TALL_WOODY_TOKENS: &[&str] = &[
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
];

const NATIVE_FLORA_MIN_TRUNK_HEIGHT_CM: f32 = 200.0;

/// True when a WRCG vegetation name or asset URI references an exotic flora species absent from
/// stock ACR 0.7 (cacti, palms, acacia, baobab, bamboo, eucalyptus, sakura, kauri, etc.).
///
/// Checked before European/Med/Nordic/Welsh grass fallbacks so `ELEPHANTGRASS` routes to native
/// flora while stock-covered tokens (`OAK`, `PINE`, `SPRUCE`, `BIRCH`, `MAPLE`, `BEECH`, `OLIVE`,
/// `CYPRESS`, `LARCH`, `FIG`, `WILLOW`, `BROOM`, `BOXTHORN`, `GRASS`, `FERN`, `HEDGE`) return
/// `false`.
#[must_use]
pub fn is_exotic_native_flora_token(name_or_uri: &str) -> bool {
    let up = name_or_uri.to_ascii_uppercase();
    if up.contains("PINE_BILLBOARD")
        || up.contains("TREE_BILLBOARD")
        || up.contains("FOREST_BILLBOARD")
    {
        return false;
    }
    EXOTIC_NATIVE_FLORA_TOKENS
        .iter()
        .any(|tok| up.contains(tok))
}

/// Canonical sanitized species key (`"native_flora:<UPPER_STEM>"`) for an exotic WRCG flora
/// asset stem or URI. When the stem is generic (`TREE`, `BUSH`, `PLANT`), qualifies it with the
/// immediate parent folder (`BIRCH/TREE.PSI` -> `"native_flora:BIRCH_TREE"`) so distinct species
/// never collide. Idempotent if `stem_or_uri` already carries [`NATIVE_FLORA_SPECIES_PREFIX`].
#[must_use]
pub fn native_flora_species_key(stem_or_uri: &str) -> String {
    fn sanitize_token(raw: &str) -> String {
        let mut clean = String::with_capacity(raw.len());
        let mut prev_underscore = false;
        for ch in raw.chars() {
            if ch.is_ascii_alphanumeric() {
                clean.push(ch.to_ascii_uppercase());
                prev_underscore = false;
            } else if !prev_underscore && !clean.is_empty() {
                clean.push('_');
                prev_underscore = true;
            }
        }
        while clean.ends_with('_') {
            clean.pop();
        }
        clean
    }

    const GENERIC_STEMS: &[&str] = &["TREE", "BUSH", "PLANT"];
    let trimmed = stem_or_uri.trim();
    let without_prefix = trimmed
        .get(..NATIVE_FLORA_SPECIES_PREFIX.len())
        .filter(|p| p.eq_ignore_ascii_case(NATIVE_FLORA_SPECIES_PREFIX))
        .map_or(trimmed, |_| &trimmed[NATIVE_FLORA_SPECIES_PREFIX.len()..]);
    let mut parts = without_prefix.rsplit(['/', '\\']);
    let base = parts.next().unwrap_or(without_prefix);
    let stem = base.rsplit_once('.').map_or(base, |(s, _)| s);
    let clean_stem = sanitize_token(stem);
    if clean_stem.is_empty() {
        return format!("{NATIVE_FLORA_SPECIES_PREFIX}UNKNOWN");
    }
    if GENERIC_STEMS.contains(&clean_stem.as_str())
        && let Some(parent) = parts.find(|p| !p.trim().is_empty())
    {
        let clean_parent = sanitize_token(parent);
        if !clean_parent.is_empty()
            && !matches!(
                clean_parent.as_str(),
                "DATA"
                    | "WIN32"
                    | "VEG"
                    | "TREE"
                    | "TREES"
                    | "BUSH"
                    | "BUSHES"
                    | "PLANT"
                    | "PLANTS"
            )
        {
            return format!("{NATIVE_FLORA_SPECIES_PREFIX}{clean_parent}_{clean_stem}");
        }
    }
    format!("{NATIVE_FLORA_SPECIES_PREFIX}{clean_stem}")
}

/// True when `species` carries the [`NATIVE_FLORA_SPECIES_PREFIX`] prefix.
#[must_use]
pub fn is_native_flora_species(species: &str) -> bool {
    species
        .get(..NATIVE_FLORA_SPECIES_PREFIX.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(NATIVE_FLORA_SPECIES_PREFIX))
}

/// True when a WRCG vegetation asset URI resides under a `FLOWERS/` directory (matching e.g.
/// `FLOWERS/FL_FLOWERS/FLOWER.PSI` and `FLOWERS/DANDELION/DANDELION.PSI`), while skipping
/// Japan's `ORTIE` nettles and `BILLBOARD` impostors.
#[must_use]
pub fn is_native_flower_uri(uri: &str) -> bool {
    let up = uri.to_ascii_uppercase();
    if up.contains("ORTIE") || up.contains("BILLBOARD") {
        return false;
    }
    up.contains("/FLOWERS/")
        || up.contains("\\FLOWERS\\")
        || up.starts_with("FLOWERS/")
        || up.starts_with("FLOWERS\\")
}

/// Recommended `(start_cull_cm, end_cull_cm)` distances for cooked native WRCG flora HISMs:
/// large trees/baobabs/palms/columnar cacti stay visible with unlimited draw distance (`0, 0`,
/// matching stock/legacy trees), while smaller cacti/aloe/pampa cull at `320..480 m`.
#[must_use]
pub const fn native_flora_cull_and_flags(is_large_tree: bool) -> (f32, f32) {
    if is_large_tree {
        (0.0, 0.0)
    } else {
        (32_000.0, 48_000.0)
    }
}

fn is_tall_native_flora_tree_species(species: &str) -> bool {
    let stem = species
        .get(..NATIVE_FLORA_SPECIES_PREFIX.len())
        .filter(|p| p.eq_ignore_ascii_case(NATIVE_FLORA_SPECIES_PREFIX))
        .map_or(species, |_| &species[NATIVE_FLORA_SPECIES_PREFIX.len()..]);
    let up = stem.to_ascii_uppercase();
    if NATIVE_FLORA_LOW_TOKENS.iter().any(|tok| up.contains(tok)) {
        return false;
    }
    NATIVE_FLORA_TALL_WOODY_TOKENS
        .iter()
        .any(|tok| up.contains(tok))
}

/// True when `species` belongs to the culled `PCGGrass` groundcover HISM category
/// (explicitly excluding procedural shrubs, stones, rocks, and cooked `native_flora:*` assets).
#[must_use]
pub fn is_grass_groundcover_species(species: &str) -> bool {
    if is_groundcover_extra_species(species) || is_native_flora_species(species) {
        return false;
    }
    let lower = species.to_ascii_lowercase();
    lower.starts_with("gc_")
        || lower.starts_with("short_")
        || lower.contains("grass")
        || lower.contains("groundcover")
}

/// Look up a regional groundcover species definition (grass or shrub/rock extra) by id.
#[must_use]
pub fn regional_groundcover_def(
    region: FoliageRegion,
    species_id: &str,
) -> Option<&'static GroundcoverSpeciesDef> {
    regional_groundcover_roster(region)
        .iter()
        .chain(regional_groundcover_extras_roster(region).iter())
        .find(|d| d.id == species_id)
}

/// Deterministically pick a regional groundcover species from an instance/type hash.
#[must_use]
pub fn regional_groundcover_by_hash(
    region: FoliageRegion,
    instance_hash: usize,
) -> &'static GroundcoverSpeciesDef {
    let roster = regional_groundcover_roster(region);
    &roster[instance_hash % roster.len()]
}

/// Compact/short species candidates for PWS ground-cover types (cut/short/weed/border grass).
const PWS_SHORT_CANDIDATES: &[&str] = &[
    "short_greengrass03",
    "short_wildgrass02",
    "short_wildgrass03",
    "gc_ribwort",
    "short_servicepark",
    "gc_straw",
    "gc_field",
    "short_drygrass05",
    "short_greengrass03",
    "short_wildgrass02",
    "gc_ribwort",
];
/// Golden/dry compact grass candidates for dry/yellow/straw PWS types and Mediterranean/arid
/// biomes (prefers `gc_straw` and `short_drygrass05`, excluding dark/tiny `gc_clump`).
const PWS_DRY_SHORT_CANDIDATES: &[&str] = &[
    "gc_straw",
    "gc_straw",
    "short_drygrass05",
    "gc_long_dry",
    "gc_long_halfdry",
];
/// Golden/dry medium grass candidates for thick/tall/reeds dry PWS types or dry biomes.
const PWS_DRY_MEDIUM_CANDIDATES: &[&str] = &[
    "gc_straw",
    "gc_straw",
    "short_drygrass05",
    "short_drygrass06",
    "gc_long_dry",
    "gc_long_halfdry",
];
/// Medium grass candidates for thick/tall/reeds PWS types (never the 4.2 m-radius `gc_ext_*`).
const PWS_MEDIUM_CANDIDATES: &[&str] = &[
    "gc_long_green",
    "gc_long_halfdry",
    "gc_long_dry",
    "short_wildgrass03",
    "short_servicepark",
    "gc_straw",
    "gc_tall",
    "gc_field",
    "gc_high",
    "short_drygrass06",
    "short_drygrass05",
];

/// Compact dry grass candidates for savanna (`KE` / `KE_KENYA`) short/cut PWS types so roadside
/// cut grass stays low and reveals red-brown soil and pebbles instead of tall grass walls.
const PWS_SAVANNA_SHORT_CANDIDATES: &[&str] = &["short_drygrass05", "gc_straw"];
/// Pure olive-green non-RVT grass candidates for Portugal (`PT` / `PT2_PORTUGAL`), avoiding
/// `gc_straw`, `short_wildgrass03`, `short_wildgrass02`, `short_servicepark`
/// (`DryGrass01` maroon/rust textures), and all RVT-override species (`gc_clump`, `gc_long_green`,
/// `gc_field`).
const PWS_PORTUGAL_SHORT_CANDIDATES: &[&str] = &["short_greengrass03"];
const PWS_PORTUGAL_MEDIUM_CANDIDATES: &[&str] = &["short_greengrass03"];

/// Deterministically map a raw PWS ground-cover vegetation type name onto a compact or medium
/// regional grass species. Generic `GRASS_CUT` / short / weed types resolve to compact wildgrass,
/// straw, or ribwort species (never 2 cm-flat sorrel); dry/yellow/straw names and dry biomes
/// (`Mediterranean`, `AridDesert`, `Savanna`) prefer golden `gc_straw` / `short_drygrass05` over
/// tiny RVT-black `gc_clump` (with `Savanna` short/cut grass restricted to compact
/// `short_drygrass05` / `gc_straw`), while `Portugal` resolves exclusively to pure olive-green
/// `short_greengrass03` with zero `gc_straw`, `short_wildgrass03`, `short_wildgrass02`, or
/// `short_servicepark`; only explicit thick/reed/tall types may resolve to medium species. Giant
/// `gc_ext_*` meadow patches are never selected.
#[must_use]
pub fn pws_grass_species_def(
    region: FoliageRegion,
    raw_type_name: &str,
    seed: u32,
) -> Option<&'static GroundcoverSpeciesDef> {
    let use_portugal_green = region == FoliageRegion::Portugal;
    let roster = regional_groundcover_roster(region);
    let lower = raw_type_name.trim().to_ascii_lowercase();
    let wants_medium = has_any(&lower, &["thick", "reed", "tall", "high", "long"])
        && !has_any(&lower, &["cut", "short", "low", "weed", "border"]);
    let wants_dry = !use_portugal_green
        && has_any(
            &lower,
            &["yellow", "dry", "straw", "gold", "dead", "autumn"],
        );
    let is_dry_region = matches!(
        region,
        FoliageRegion::Mediterranean | FoliageRegion::AridDesert | FoliageRegion::Savanna
    );
    let primary: &[&str] = if use_portugal_green {
        if wants_medium {
            PWS_PORTUGAL_MEDIUM_CANDIDATES
        } else {
            PWS_PORTUGAL_SHORT_CANDIDATES
        }
    } else if region == FoliageRegion::Savanna && !wants_medium {
        PWS_SAVANNA_SHORT_CANDIDATES
    } else if wants_dry || is_dry_region {
        if wants_medium {
            PWS_DRY_MEDIUM_CANDIDATES
        } else {
            PWS_DRY_SHORT_CANDIDATES
        }
    } else if wants_medium {
        PWS_MEDIUM_CANDIDATES
    } else {
        PWS_SHORT_CANDIDATES
    };
    let mut available: Vec<&'static GroundcoverSpeciesDef> = primary
        .iter()
        .filter_map(|id| roster.iter().find(|d| d.id == *id))
        .collect();
    if available.is_empty() && (wants_dry || is_dry_region) {
        let fallback = if wants_medium {
            PWS_MEDIUM_CANDIDATES
        } else {
            PWS_SHORT_CANDIDATES
        };
        available = fallback
            .iter()
            .filter_map(|id| roster.iter().find(|d| d.id == *id))
            .collect();
    }
    if available.is_empty() {
        return roster
            .iter()
            .find(|d| !d.id.starts_with("gc_ext_"))
            .or_else(|| roster.first());
    }
    Some(available[(seed as usize) % available.len()])
}

/// Maximum vertical separation (m) between a foliage/groundcover instance and the nearest road
/// surface for road-corridor clearance to reject the instance. Widened to `4.0 m` so sloped or
/// superelevated hairpin inner apexes stay cleared while underground tunnels (`> 4 m` below a
/// hillside) and elevated bridges (`> 4 m` above a valley) never carve bald stripes.
pub const ROAD_CLEARANCE_MAX_DZ_M: f32 = 4.0;
/// Conservative safety margin (m) rasterized around every ground/Section-1 road triangle so
/// grass tufts and roadside stones never sprout through asphalt edges or inner apexes.
pub const ROAD_SAFETY_MARGIN_M: f32 = 0.30;
/// Tighter road-triangle rasterization safety margin (m) for unpaved gravel stages with zero
/// curbs so roadside grass populates narrow dirt/gravel shoulders without letting wide tufts overhang.
pub const ROAD_GRAVEL_SAFETY_MARGIN_M: f32 = 0.18;
/// Maximum horizontal route margin (m) for allocating the `0.5 m` road-clearance EDT grid
/// (keeps memory bounded even when `SPLAT_GRASS_MAX_DIST_M` extends out to `380 m`).
const ROAD_CLEARANCE_ROUTE_MARGIN_M: f32 = 185.0;
/// Exclusion margin (m) around retaining-wall triangles (`wall_tris`) for grass and shrubs.
pub const WALL_EXCLUSION_MARGIN_M: f32 = 0.65;
/// Vertical merge window (m) when reconciling retaining-wall triangles onto an excluded cell.
pub const WALL_EXCLUSION_MAX_DZ_M: f32 = 4.0;
/// Allowance below a steep retaining wall's crest (m) so authored `.PWS` shrubs/foliage perched
/// at or above `wall_tri_max_z - 0.30 m` survive while vertical masonry faces stay cleared.
pub const WALL_CREST_ALLOWANCE_M: f32 = 0.30;
/// Minimum vertical clearance preserved above and below a pre-existing road elevation (m) when
/// a steep retaining wall shares a cell with road terrain, so neither recessed roadbed terrain
/// nor crowned/sloped road surface ever falls out of the `±ROAD_CLEARANCE_MAX_DZ_M` exclusion
/// window (`|crest_rz - pre_road_z| <= 2.5 m`).
const WALL_CREST_ROAD_Z_GUARD_M: f32 = 1.5;
/// Steep wall normal cutoff (`|n.z| < 0.55`, steeper than ~57°) distinguishing vertical or
/// steeply battered masonry walls from gentler 45° embankments (`|n.z| = 0.707`).
const WALL_STEEP_MAX_ABS_NZ: f32 = 0.55;
/// Minimum triangle vertical span (m) for wall-crest encoding so low curbs/parapets stay blocked.
const WALL_CREST_MIN_TRI_HEIGHT_M: f32 = 0.5;
/// Exclusion margin (m) around concrete gutter/curb triangles (`curb_tris`) forced to `0.0 m` in
/// `dist_m` (clears raw `.PWS` grass/shrubs out to `0.38 + half_cell_diag ≈ 0.73 m` while
/// per-instance slope-aware clearance against [`RoadClearanceField::curb_dist_m`] handles wide or
/// sloped tufts without stripping compact foreground bank grass at `0.75..1.58 m`).
pub const CURB_EXCLUSION_MARGIN_M: f32 = 0.38;
/// Vertical merge window (m) when reconciling curb triangles onto an excluded cell.
pub const CURB_EXCLUSION_MAX_DZ_M: f32 = 1.5;
/// Outer unsigned horizontal distance (m) recorded in [`RoadClearanceField::curb_dist_m`] for
/// per-instance slope-aware curb overhang clearance.
const CURB_REACH_BAND_M: f32 = 3.5;
/// Multiplier applied to slope-projected horizontal reach when testing `curb_dist_m`.
const CURB_SLOPE_REACH_SCALE: f32 = 0.90;
/// Fixed extra clearance pad (m) added beyond scaled slope-projected reach near curbs.
const CURB_SLOPE_REACH_PAD_M: f32 = 0.15;
/// Maximum horizontal BFS distance (m) for propagating road elevation `road_z_m` outward from
/// masked road/lane cells (covers gap closing plus all grass/shrub/rock/tree clearance margins).
const ROAD_Z_PROPAGATE_MAX_M: f32 = 8.0;

struct ExclusionTriRule {
    excl_margin: f32,
    merge_max_dz: f32,
    record_curb_dist: bool,
}

/// Sampled 0.5 m road-footprint clearance distance field (meters to the nearest closed road
/// mask, road-gap/junction closing + off-road route-lane bare closure included).
#[derive(Debug, Clone)]
pub struct RoadClearanceField {
    pub origin_m: [f32; 2],
    pub cell_m: f32,
    pub width: usize,
    pub height: usize,
    pub dist_m: Vec<f32>,
    /// Road elevation (WRCG meters) propagated from the nearest road/lane cell (`f32::NAN` when
    /// unavailable, in which case [`Self::sample_dist_3d_m`] falls back to 2D `dist_m`).
    pub road_z_m: Vec<f32>,
    /// Unsigned horizontal distance (m) to the nearest concrete gutter/curb triangle within
    /// [`CURB_REACH_BAND_M`] (`f32::INFINITY` outside the band or when empty/unpopulated).
    pub curb_dist_m: Vec<f32>,
    pub has_road: bool,
}

impl RoadClearanceField {
    fn cell_index(&self, x_m: f32, y_m: f32) -> Option<usize> {
        if !x_m.is_finite()
            || !y_m.is_finite()
            || self.width == 0
            || self.height == 0
            || !self.cell_m.is_finite()
            || self.cell_m <= 0.0
        {
            return None;
        }
        let max_x = self.origin_m[0] + self.width as f32 * self.cell_m;
        let max_y = self.origin_m[1] + self.height as f32 * self.cell_m;
        if x_m < self.origin_m[0] || y_m < self.origin_m[1] || x_m > max_x || y_m > max_y {
            return None;
        }
        let gx = (((x_m - self.origin_m[0]) / self.cell_m).floor() as usize).min(self.width - 1);
        let gy = (((y_m - self.origin_m[1]) / self.cell_m).floor() as usize).min(self.height - 1);
        Some(gy * self.width + gx)
    }

    /// Distance (m) from the actual world root position `(x_m, y_m)` to the nearest road/gap
    /// mask cell (2D XY). Points outside the field return `INFINITY` (no known road nearby).
    #[must_use]
    pub fn sample_dist_m(&self, x_m: f32, y_m: f32) -> f32 {
        let Some(idx) = self.cell_index(x_m, y_m) else {
            return f32::INFINITY;
        };
        self.dist_m[idx]
    }

    /// Distance (m) from `(x_m, y_m, z_m)` to the nearest road/gap mask cell within
    /// [`ROAD_CLEARANCE_MAX_DZ_M`] vertically (`|z_m - road_z_m| <= 4.0 m`). Points outside the
    /// field or separated from the road by more than `4.0 m` vertically (e.g. hillside terrain
    /// above a tunnel or valley floor below a bridge) return `f32::INFINITY`. When `road_z_m` is
    /// empty or non-finite at that cell, falls back to 2D [`Self::sample_dist_m`].
    #[must_use]
    pub fn sample_dist_3d_m(&self, x_m: f32, y_m: f32, z_m: f32) -> f32 {
        let Some(idx) = self.cell_index(x_m, y_m) else {
            return f32::INFINITY;
        };
        if z_m.is_finite()
            && let Some(&rz) = self.road_z_m.get(idx)
            && rz.is_finite()
            && (z_m - rz).abs() > ROAD_CLEARANCE_MAX_DZ_M
        {
            return f32::INFINITY;
        }
        self.dist_m[idx]
    }

    /// Propagated road surface elevation (m) at `(x_m, y_m)`, or `None` if outside the grid or unknown.
    #[must_use]
    pub fn sample_road_z_m(&self, x_m: f32, y_m: f32) -> Option<f32> {
        let idx = self.cell_index(x_m, y_m)?;
        let rz = *self.road_z_m.get(idx)?;
        rz.is_finite().then_some(rz)
    }

    /// Unsigned horizontal distance (m) from `(x_m, y_m, z_m)` to the nearest concrete gutter/curb
    /// triangle within [`CURB_REACH_BAND_M`] (`3.5 m`) and [`ROAD_CLEARANCE_MAX_DZ_M`] (`4.0 m`)
    /// vertically. Returns `f32::INFINITY` when outside the grid, vertically separated, or when
    /// `curb_dist_m` is empty or no curb lies within the `3.5 m` probe band.
    #[must_use]
    pub fn sample_curb_dist_3d_m(&self, x_m: f32, y_m: f32, z_m: f32) -> f32 {
        let Some(idx) = self.cell_index(x_m, y_m) else {
            return f32::INFINITY;
        };
        let Some(&d_curb) = self.curb_dist_m.get(idx) else {
            return f32::INFINITY;
        };
        if !d_curb.is_finite() || d_curb >= CURB_REACH_BAND_M {
            return f32::INFINITY;
        }
        if z_m.is_finite()
            && let Some(&rz) = self.road_z_m.get(idx)
            && rz.is_finite()
            && (z_m - rz).abs() > ROAD_CLEARANCE_MAX_DZ_M
        {
            return f32::INFINITY;
        }
        d_curb
    }

    /// Rasterize retaining-wall (`wall_tris`) and concrete gutter/curb (`curb_tris`) exclusions
    /// into this field in place, keeping existing struct fields backwards-compatible.
    ///
    /// - Cells within [`WALL_EXCLUSION_MARGIN_M`] (`0.65 m`, expanded by half a cell diagonal so
    ///   jittered roots cannot leak onto battered masonry faces) of `wall_tris` are forced to
    ///   `0.0 m`. For steep/vertical retaining walls (`|n.z| < 0.55`, height `>= 0.5 m`), `road_z_m`
    ///   encodes the wall-crest cutoff so foliage perched at or above `wall_crest_z - 0.30 m`
    ///   survives while vertical masonry faces (and any pre-existing road elevation in that cell)
    ///   stay blocked.
    /// - Cells within [`CURB_EXCLUSION_MARGIN_M`] (`0.38 m`, expanded by the half-cell diagonal) of
    ///   `curb_tris` are forced to `0.0 m` in `dist_m` (clearing raw `.PWS` grass/shrubs near curbs).
    ///   Unsigned horizontal distances `(d_center - half_cell_diag).max(0.0)` are recorded into
    ///   `curb_dist_m` across [`CURB_REACH_BAND_M`] (`3.5 m`) without subtracting margin from
    ///   `dist_m`, enabling per-instance slope-aware clearance for wide or sloped grass/shrubs.
    /// - Because [`RoadClearanceField`] stores a single `road_z_m` per cell,
    ///   [`Self::sample_dist_3d_m`] and [`Self::sample_curb_dist_3d_m`] gate vertical separation by
    ///   [`ROAD_CLEARANCE_MAX_DZ_M`] (`4.0 m`), while merging onto an already-zero cell uses
    ///   [`WALL_EXCLUSION_MAX_DZ_M`] (`4.0 m`) / [`CURB_EXCLUSION_MAX_DZ_M`] (`1.5 m`).
    pub fn apply_wall_and_curb_exclusions(
        &mut self,
        wall_tris: &[([f32; 3], [f32; 3], [f32; 3])],
        curb_tris: &[([f32; 3], [f32; 3], [f32; 3])],
    ) {
        self.apply_wall_exclusion(wall_tris);
        self.apply_tri_exclusion(
            curb_tris,
            &ExclusionTriRule {
                excl_margin: CURB_EXCLUSION_MARGIN_M,
                merge_max_dz: CURB_EXCLUSION_MAX_DZ_M,
                record_curb_dist: true,
            },
            None,
        );
    }

    fn apply_wall_exclusion(&mut self, wall_tris: &[([f32; 3], [f32; 3], [f32; 3])]) {
        let rule = ExclusionTriRule {
            excl_margin: WALL_EXCLUSION_MARGIN_M,
            merge_max_dz: WALL_EXCLUSION_MAX_DZ_M,
            record_curb_dist: false,
        };
        let steep_cells = self.collect_steep_wall_crest_cells(wall_tris, &rule);
        let skip = (!steep_cells.is_empty()).then_some(&steep_cells);
        self.apply_tri_exclusion(wall_tris, &rule, skip);
        if steep_cells.is_empty() {
            return;
        }
        let cells = self.width.saturating_mul(self.height);
        if self.road_z_m.len() < cells {
            self.road_z_m.resize(cells, f32::NAN);
        }
        let max_road_z_shift = ROAD_CLEARANCE_MAX_DZ_M - WALL_CREST_ROAD_Z_GUARD_M;
        for (idx, (pre_road_z, crest_max_z)) in steep_cells {
            self.dist_m[idx] = 0.0;
            let crest_rz = crest_max_z - WALL_CREST_ALLOWANCE_M - ROAD_CLEARANCE_MAX_DZ_M - 1e-3;
            if !pre_road_z.is_finite() || (pre_road_z - crest_rz).abs() <= max_road_z_shift {
                self.road_z_m[idx] = crest_rz;
            }
        }
        self.has_road = true;
    }

    fn collect_steep_wall_crest_cells(
        &self,
        tris: &[([f32; 3], [f32; 3], [f32; 3])],
        rule: &ExclusionTriRule,
    ) -> HashMap<usize, (f32, f32)> {
        let mut out: HashMap<usize, (f32, f32)> = HashMap::new();
        let cells = self.width.saturating_mul(self.height);
        if tris.is_empty()
            || cells == 0
            || self.dist_m.len() < cells
            || !self.cell_m.is_finite()
            || self.cell_m <= 0.0
        {
            return out;
        }
        let cell = self.cell_m;
        let excl_cutoff = rule.excl_margin + 0.5 * cell * std::f32::consts::SQRT_2;
        let max_x_bound = self.origin_m[0] + self.width as f32 * cell;
        let max_y_bound = self.origin_m[1] + self.height as f32 * cell;
        for &(ta, tb, tc) in tris {
            let a = Vec3::from_array(ta);
            let b = Vec3::from_array(tb);
            let c = Vec3::from_array(tc);
            if !a.is_finite() || !b.is_finite() || !c.is_finite() || !is_steep_wall_tri(a, b, c) {
                continue;
            }
            let min_x = a.x.min(b.x).min(c.x) - excl_cutoff;
            let max_x = a.x.max(b.x).max(c.x) + excl_cutoff;
            let min_y = a.y.min(b.y).min(c.y) - excl_cutoff;
            let max_y = a.y.max(b.y).max(c.y) + excl_cutoff;
            if max_x < self.origin_m[0]
                || max_y < self.origin_m[1]
                || min_x > max_x_bound
                || min_y > max_y_bound
            {
                continue;
            }
            let gx0 = ((min_x - self.origin_m[0]) / cell).floor().max(0.0) as isize;
            let gx1 =
                (((max_x - self.origin_m[0]) / cell).ceil() as isize).min(self.width as isize - 1);
            let gy0 = ((min_y - self.origin_m[1]) / cell).floor().max(0.0) as isize;
            let gy1 =
                (((max_y - self.origin_m[1]) / cell).ceil() as isize).min(self.height as isize - 1);
            for gy in gy0..=gy1 {
                let py = self.origin_m[1] + (gy as f32 + 0.5) * cell;
                for gx in gx0..=gx1 {
                    let px = self.origin_m[0] + (gx as f32 + 0.5) * cell;
                    let (d_center, _) = closest_point_dist_and_z_to_tri_xy(px, py, a, b, c);
                    if d_center > excl_cutoff {
                        continue;
                    }
                    let local_crest_z = steep_wall_local_crest_z(px, py, a, b, c, excl_cutoff);
                    let idx = gy as usize * self.width + gx as usize;
                    out.entry(idx)
                        .and_modify(|(_, crest_z)| {
                            if (local_crest_z - *crest_z).abs() <= rule.merge_max_dz
                                && local_crest_z > *crest_z
                            {
                                *crest_z = local_crest_z;
                            }
                        })
                        .or_insert_with(|| {
                            let pre_z = if self.dist_m[idx] <= 0.0 {
                                self.road_z_m.get(idx).copied().unwrap_or(f32::NAN)
                            } else {
                                f32::NAN
                            };
                            (pre_z, local_crest_z)
                        });
                }
            }
        }
        out
    }

    fn apply_tri_exclusion(
        &mut self,
        tris: &[([f32; 3], [f32; 3], [f32; 3])],
        rule: &ExclusionTriRule,
        skip_cells: Option<&HashMap<usize, (f32, f32)>>,
    ) {
        let cells = self.width.saturating_mul(self.height);
        if tris.is_empty()
            || cells == 0
            || self.dist_m.len() < cells
            || !self.cell_m.is_finite()
            || self.cell_m <= 0.0
        {
            return;
        }
        if self.road_z_m.len() < cells {
            self.road_z_m.resize(cells, f32::NAN);
        }
        if rule.record_curb_dist && self.curb_dist_m.len() < cells {
            self.curb_dist_m.resize(cells, f32::INFINITY);
        }
        let cell = self.cell_m;
        let half_cell_diag = 0.5 * cell * std::f32::consts::SQRT_2;
        let excl_cutoff = rule.excl_margin + half_cell_diag;
        let pad_m = if rule.record_curb_dist {
            CURB_REACH_BAND_M.max(rule.excl_margin)
        } else {
            rule.excl_margin
        } + half_cell_diag;
        let max_x_bound = self.origin_m[0] + self.width as f32 * cell;
        let max_y_bound = self.origin_m[1] + self.height as f32 * cell;
        let mut modified = false;

        for &(ta, tb, tc) in tris {
            let a = Vec3::from_array(ta);
            let b = Vec3::from_array(tb);
            let c = Vec3::from_array(tc);
            if !a.is_finite() || !b.is_finite() || !c.is_finite() {
                continue;
            }
            if skip_cells.is_some() && is_steep_wall_tri(a, b, c) {
                continue;
            }
            let min_x = a.x.min(b.x).min(c.x) - pad_m;
            let max_x = a.x.max(b.x).max(c.x) + pad_m;
            let min_y = a.y.min(b.y).min(c.y) - pad_m;
            let max_y = a.y.max(b.y).max(c.y) + pad_m;
            if max_x < self.origin_m[0]
                || max_y < self.origin_m[1]
                || min_x > max_x_bound
                || min_y > max_y_bound
            {
                continue;
            }
            let gx0 = ((min_x - self.origin_m[0]) / cell).floor().max(0.0) as isize;
            let gx1 =
                (((max_x - self.origin_m[0]) / cell).ceil() as isize).min(self.width as isize - 1);
            let gy0 = ((min_y - self.origin_m[1]) / cell).floor().max(0.0) as isize;
            let gy1 =
                (((max_y - self.origin_m[1]) / cell).ceil() as isize).min(self.height as isize - 1);

            for gy in gy0..=gy1 {
                let py = self.origin_m[1] + (gy as f32 + 0.5) * cell;
                for gx in gx0..=gx1 {
                    let idx = gy as usize * self.width + gx as usize;
                    if skip_cells.is_some_and(|m| m.contains_key(&idx)) {
                        continue;
                    }
                    let px = self.origin_m[0] + (gx as f32 + 0.5) * cell;
                    let (d_center, tri_z) = closest_point_dist_and_z_to_tri_xy(px, py, a, b, c);
                    if self.apply_tri_exclusion_cell(
                        idx,
                        d_center,
                        tri_z,
                        excl_cutoff,
                        half_cell_diag,
                        rule,
                    ) {
                        modified = true;
                    }
                }
            }
        }
        if modified {
            self.has_road = true;
        }
    }

    fn apply_tri_exclusion_cell(
        &mut self,
        idx: usize,
        d_center: f32,
        tri_z: f32,
        excl_cutoff: f32,
        half_cell_diag: f32,
        rule: &ExclusionTriRule,
    ) -> bool {
        let existing = self.road_z_m[idx];
        let z_near = !existing.is_finite()
            || !tri_z.is_finite()
            || (existing - tri_z).abs() <= rule.merge_max_dz;
        if d_center <= excl_cutoff {
            let was_zero = self.dist_m[idx] <= 0.0;
            self.dist_m[idx] = 0.0;
            if tri_z.is_finite() {
                if existing.is_nan() || !was_zero {
                    self.road_z_m[idx] = tri_z;
                } else if z_near {
                    self.road_z_m[idx] = f32::midpoint(existing, tri_z);
                }
            }
            if rule.record_curb_dist {
                let d_curb = (d_center - half_cell_diag).max(0.0);
                if z_near && d_curb < self.curb_dist_m[idx] {
                    self.curb_dist_m[idx] = d_curb;
                }
            }
            return true;
        }
        if rule.record_curb_dist {
            let d_curb = (d_center - half_cell_diag).max(0.0);
            if d_curb < CURB_REACH_BAND_M && z_near && d_curb < self.curb_dist_m[idx] {
                self.curb_dist_m[idx] = d_curb;
                if existing.is_nan() && tri_z.is_finite() {
                    self.road_z_m[idx] = tri_z;
                }
                return true;
            }
        }
        false
    }
}

fn is_steep_wall_tri(a: Vec3, b: Vec3, c: Vec3) -> bool {
    let min_z = a.z.min(b.z).min(c.z);
    let max_z = a.z.max(b.z).max(c.z);
    if max_z - min_z < WALL_CREST_MIN_TRI_HEIGHT_M {
        return false;
    }
    let normal = (b - a).cross(c - a);
    let len = normal.length();
    len > 1e-6 && (normal.z / len).abs() < WALL_STEEP_MAX_ABS_NZ
}

fn steep_wall_local_crest_z(px: f32, py: f32, a: Vec3, b: Vec3, c: Vec3, cutoff: f32) -> f32 {
    let mut best_z = f32::NEG_INFINITY;
    for (p0, p1) in [(a, b), (b, c), (c, a)] {
        let dx = p1.x - p0.x;
        let dy = p1.y - p0.y;
        let len_sq = dx.mul_add(dx, dy * dy);
        if len_sq <= 1e-4 {
            let d = (px - p0.x).hypot(py - p0.y);
            if d <= cutoff {
                best_z = best_z.max(p0.z.max(p1.z));
            }
        } else {
            let t = (((px - p0.x).mul_add(dx, (py - p0.y) * dy)) / len_sq).clamp(0.0, 1.0);
            let cx = dx.mul_add(t, p0.x);
            let cy = dy.mul_add(t, p0.y);
            if (px - cx).hypot(py - cy) <= cutoff {
                best_z = best_z.max((p1.z - p0.z).mul_add(t, p0.z));
            }
        }
    }
    let ab = [b.x - a.x, b.y - a.y];
    let ac = [c.x - a.x, c.y - a.y];
    if (ab[0] * ac[1] - ab[1] * ac[0]).abs() > 1e-6
        && point_near_tri_2d(px, py, [a.x, a.y], [b.x, b.y], [c.x, c.y])
    {
        best_z = best_z.max(tri_elevation_at_xy(px, py, a, b, c));
    }
    if best_z.is_finite() {
        best_z
    } else {
        a.z.max(b.z).max(c.z)
    }
}

fn closest_point_dist_and_z_to_segment_xy(px: f32, py: f32, p0: Vec3, p1: Vec3) -> (f32, f32) {
    let dx = p1.x - p0.x;
    let dy = p1.y - p0.y;
    let len_sq = dx.mul_add(dx, dy * dy);
    let t = if len_sq <= 1e-12 {
        0.0
    } else {
        ((px - p0.x).mul_add(dx, (py - p0.y) * dy) / len_sq).clamp(0.0, 1.0)
    };
    let cx = dx.mul_add(t, p0.x);
    let cy = dy.mul_add(t, p0.y);
    let dist = (px - cx).hypot(py - cy);
    let z = (p1.z - p0.z).mul_add(t, p0.z);
    (dist, z)
}

fn closest_point_dist_and_z_to_tri_xy(px: f32, py: f32, a: Vec3, b: Vec3, c: Vec3) -> (f32, f32) {
    let ab = [b.x - a.x, b.y - a.y];
    let ac = [c.x - a.x, c.y - a.y];
    let det = ab[0] * ac[1] - ab[1] * ac[0];
    if det.abs() > 1e-6 && point_near_tri_2d(px, py, [a.x, a.y], [b.x, b.y], [c.x, c.y]) {
        return (0.0, tri_elevation_at_xy(px, py, a, b, c));
    }
    let edges = [
        closest_point_dist_and_z_to_segment_xy(px, py, a, b),
        closest_point_dist_and_z_to_segment_xy(px, py, b, c),
        closest_point_dist_and_z_to_segment_xy(px, py, c, a),
    ];
    let min_d = edges.iter().map(|&(d, _)| d).fold(f32::INFINITY, f32::min);
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    for &(d, z) in &edges {
        if d <= min_d + 1e-4 && z.is_finite() {
            z_min = z_min.min(z);
            z_max = z_max.max(z);
        }
    }
    let z = if z_min.is_finite() && z_max.is_finite() {
        f32::midpoint(z_min, z_max)
    } else {
        f32::NAN
    };
    (min_d, z)
}

fn tri_elevation_at_xy(px: f32, py: f32, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let ab = [b.x - a.x, b.y - a.y];
    let ac = [c.x - a.x, c.y - a.y];
    let det = ab[0] * ac[1] - ab[1] * ac[0];
    let min_z = a.z.min(b.z).min(c.z);
    let max_z = a.z.max(b.z).max(c.z);
    if det.abs() <= 1e-6 {
        return (a.z + b.z + c.z) / 3.0;
    }
    let ap = [px - a.x, py - a.y];
    let u = (ap[0] * ac[1] - ap[1] * ac[0]) / det;
    let v = (ab[0] * ap[1] - ab[1] * ap[0]) / det;
    let w = 1.0 - u - v;
    (w * a.z + u * b.z + v * c.z).clamp(min_z, max_z)
}

struct RoadMaskRaster<'a> {
    mask: &'a mut [bool],
    z_sum: &'a mut [f32],
    z_cnt: &'a mut [u32],
    w: usize,
    h: usize,
    origin_m: [f32; 2],
    cell_m: f32,
    safety_margin_m: f32,
}

fn is_road_prm_asset(asset: &ExtractedPrmAsset) -> bool {
    if asset.kind != PrmSourceKind::SplineSkinned {
        return true;
    }
    let up = asset.virtual_path.to_ascii_uppercase();
    let excluded = [
        "WALL",
        "FENCE",
        "SIGN",
        "BARRIER",
        "POLE",
        "ROPE",
        "WIRE",
        "GUARDRAIL",
        "TREE",
        "LAMP",
        "ARCH",
        "TUNNEL",
    ];
    if excluded.iter().any(|tok| up.contains(tok)) {
        return false;
    }
    ["ROAD", "ASPHALT", "TARMAC", "COBBLE", "PAVE", "STREET"]
        .iter()
        .any(|tok| up.contains(tok))
}

fn rasterize_tri_into_mask(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    sample_ground_z: &impl Fn(f32, f32) -> f32,
    raster: &mut RoadMaskRaster<'_>,
) -> bool {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return false;
    }
    let w = raster.w;
    let h = raster.h;
    let origin_m = raster.origin_m;
    let cell_m = raster.cell_m;
    let pad_m = raster.safety_margin_m + 0.5 * cell_m;
    let min_x = a.x.min(b.x).min(c.x) - pad_m;
    let max_x = a.x.max(b.x).max(c.x) + pad_m;
    let min_y = a.y.min(b.y).min(c.y) - pad_m;
    let max_y = a.y.max(b.y).max(c.y) + pad_m;
    if max_x < origin_m[0]
        || max_y < origin_m[1]
        || min_x > origin_m[0] + w as f32 * cell_m
        || min_y > origin_m[1] + h as f32 * cell_m
    {
        return false;
    }
    let gx0 = ((min_x - origin_m[0]) / cell_m).floor().max(0.0) as isize;
    let gx1 = (((max_x - origin_m[0]) / cell_m).ceil() as isize).min(w as isize - 1);
    let gy0 = ((min_y - origin_m[1]) / cell_m).floor().max(0.0) as isize;
    let gy1 = (((max_y - origin_m[1]) / cell_m).ceil() as isize).min(h as isize - 1);
    let mut hit = false;
    for gy in gy0..=gy1 {
        let py = origin_m[1] + (gy as f32 + 0.5) * cell_m;
        for gx in gx0..=gx1 {
            let px = origin_m[0] + (gx as f32 + 0.5) * cell_m;
            // Exact closest-point distance & edge-clamped Z prevent both zero-margin
            // inner-apex leaks and wild barycentric Z extrapolation on steep ramps.
            let (d_center, z) = closest_point_dist_and_z_to_tri_xy(px, py, a, b, c);
            if d_center <= pad_m {
                let idx = gy as usize * w + gx as usize;
                raster.mask[idx] = true;
                hit = true;
                if z.is_finite() {
                    let cnt = raster.z_cnt[idx];
                    if cnt == 0 {
                        raster.z_sum[idx] = z;
                        raster.z_cnt[idx] = 1;
                    } else {
                        let avg = raster.z_sum[idx] / cnt as f32;
                        if (z - avg).abs() <= ROAD_CLEARANCE_MAX_DZ_M * 0.75 {
                            raster.z_sum[idx] += z;
                            raster.z_cnt[idx] = cnt.saturating_add(1);
                        } else {
                            let ground_z = sample_ground_z(px, py);
                            if ground_z.is_finite() && (z - ground_z).abs() < (avg - ground_z).abs()
                            {
                                raster.z_sum[idx] = z;
                                raster.z_cnt[idx] = 1;
                            }
                        }
                    }
                }
            }
        }
    }
    hit
}

fn rasterize_prm_roads_into_mask(
    prm_assets: &[ExtractedPrmAsset],
    sample_ground_z: &impl Fn(f32, f32) -> f32,
    raster: &mut RoadMaskRaster<'_>,
) -> bool {
    let mut any_road = false;
    for asset in prm_assets {
        if !is_road_prm_asset(asset) {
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
                    if rasterize_tri_into_mask(a, b, c, sample_ground_z, raster) {
                        any_road = true;
                    }
                }
            }
        }
    }
    any_road
}

fn rasterize_world_tris_into_mask(
    tris: &[WorldTri],
    sample_ground_z: &impl Fn(f32, f32) -> f32,
    raster: &mut RoadMaskRaster<'_>,
) -> bool {
    let mut any_road = false;
    for &(pa, pb, pc) in tris {
        let a = Vec3::from_array(pa);
        let b = Vec3::from_array(pb);
        let c = Vec3::from_array(pc);
        if !(a.is_finite() && b.is_finite() && c.is_finite())
            || (b - a).cross(c - a).length_squared() <= 1e-10
        {
            continue;
        }
        if rasterize_tri_into_mask(a, b, c, sample_ground_z, raster) {
            any_road = true;
        }
    }
    any_road
}

fn point_near_tri_2d(px: f32, py: f32, a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let sign = |p1: [f32; 2], p2: [f32; 2], p3: [f32; 2]| {
        (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    };
    let d1 = sign([px, py], a, b);
    let d2 = sign([px, py], b, c);
    let d3 = sign([px, py], c, a);
    let has_neg = (d1 < -1e-3) || (d2 < -1e-3) || (d3 < -1e-3);
    let has_pos = (d1 > 1e-3) || (d2 > 1e-3) || (d3 > 1e-3);
    !(has_neg && has_pos)
}

fn road_clearance_region(
    prm_assets: &[ExtractedPrmAsset],
    extra_road_tris: &[WorldTri],
    route: &[RoutePoint],
    terrain_window: Option<([f32; 2], f32)>,
) -> Option<([f32; 2], usize, usize)> {
    let mut min = [f32::INFINITY; 2];
    let mut max = [f32::NEG_INFINITY; 2];
    let mut any = false;
    let route_margin = ROAD_CLEARANCE_ROUTE_MARGIN_M;
    for p in route {
        let (x, y) = (p.pos.x as f32, p.pos.y as f32);
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        min[0] = min[0].min(x - route_margin);
        min[1] = min[1].min(y - route_margin);
        max[0] = max[0].max(x + route_margin);
        max[1] = max[1].max(y + route_margin);
        any = true;
    }
    let mut road_min = [f32::INFINITY; 2];
    let mut road_max = [f32::NEG_INFINITY; 2];
    let mut any_road = false;
    for asset in prm_assets {
        if !is_road_prm_asset(asset) {
            continue;
        }
        for sec in &asset.prm.sections {
            let Some(lod0) = sec.lods.first() else {
                continue;
            };
            let xf = sec.transform;
            for sub in &lod0.submeshes {
                for p in &sub.positions {
                    let q = xf.transform_point3(Vec3::from_array(*p));
                    if !q.x.is_finite() || !q.y.is_finite() {
                        continue;
                    }
                    road_min[0] = road_min[0].min(q.x);
                    road_min[1] = road_min[1].min(q.y);
                    road_max[0] = road_max[0].max(q.x);
                    road_max[1] = road_max[1].max(q.y);
                    any_road = true;
                }
            }
        }
    }
    for &(pa, pb, pc) in extra_road_tris {
        let a = Vec3::from_array(pa);
        let b = Vec3::from_array(pb);
        let c = Vec3::from_array(pc);
        if !(a.is_finite() && b.is_finite() && c.is_finite())
            || (b - a).cross(c - a).length_squared() <= 1e-10
        {
            continue;
        }
        for q in [a, b, c] {
            road_min[0] = road_min[0].min(q.x);
            road_min[1] = road_min[1].min(q.y);
            road_max[0] = road_max[0].max(q.x);
            road_max[1] = road_max[1].max(q.y);
            any_road = true;
        }
    }
    if any_road {
        for k in 0..2 {
            min[k] = min[k].min(road_min[k] - 5.0);
            max[k] = max[k].max(road_max[k] + 5.0);
        }
        any = true;
    }
    if !any {
        return None;
    }
    if let Some(([x0, y0], size)) = terrain_window {
        min[0] = min[0].max(x0);
        min[1] = min[1].max(y0);
        max[0] = max[0].min(x0 + size);
        max[1] = max[1].min(y0 + size);
        if max[0] <= min[0] || max[1] <= min[1] {
            return None;
        }
    }
    let cell = ROAD_MASK_CELL_M;
    let width = (((max[0] - min[0]) / cell).ceil() as usize).max(1);
    let height = (((max[1] - min[1]) / cell).ceil() as usize).max(1);
    Some((min, width, height))
}

/// Morphologically close road-piece gaps/junction mouths (`ROAD_GAP_CLOSE_M`) and add the
/// off-road driving lane (`ROAD_ROUTE_LANE_M`) around route points not under a tunnel.
struct RoadMaskCloseGrid<'a> {
    on_road: &'a [bool],
    road_z_m: &'a mut [f32],
    width: usize,
    height: usize,
    origin_m: [f32; 2],
    cell: f32,
}

fn close_road_mask_with_lane(
    grid: &mut RoadMaskCloseGrid<'_>,
    route: &[RoutePoint],
    sample_ground_z: &impl Fn(f32, f32) -> f32,
) -> Vec<bool> {
    const OFFROAD_ROUTE_MIN_DIST_M: f32 = 1.0;
    let width = grid.width;
    let height = grid.height;
    let origin_m = grid.origin_m;
    let cell = grid.cell;
    let cells = width * height;
    let gap_px = (ROAD_GAP_CLOSE_M / cell).ceil();
    let d1_cap = gap_px.max((OFFROAD_ROUTE_MIN_DIST_M / cell).ceil()) + 1.0;
    let d1 = edt_2d_exact(grid.on_road, width, height, d1_cap);
    let not_dil: Vec<bool> = d1.iter().map(|&d| d > gap_px).collect();
    let d2 = edt_2d_exact(&not_dil, width, height, gap_px + 1.0);
    let mut bare = vec![false; cells];
    for i in 0..cells {
        bare[i] = grid.on_road[i] || d2[i] > gap_px;
    }

    let mut lane_mask = vec![false; cells];
    let mut any_lane = false;
    for p in route {
        let (rx, ry) = (p.pos.x as f32, p.pos.y as f32);
        if !rx.is_finite() || !ry.is_finite() {
            continue;
        }
        let ground = sample_ground_z(rx, ry);
        let up = !ground.is_finite() || ground - p.pos.z as f32 <= ROAD_TUNNEL_COVER_M;
        if !up {
            continue;
        }
        let gx = ((rx - origin_m[0]) / cell).floor() as isize;
        let gy = ((ry - origin_m[1]) / cell).floor() as isize;
        if gx < 0 || gy < 0 || gx as usize >= width || gy as usize >= height {
            continue;
        }
        let idx = gy as usize * width + gx as usize;
        if d1[idx] * cell <= OFFROAD_ROUTE_MIN_DIST_M {
            continue;
        }
        lane_mask[idx] = true;
        if grid.road_z_m.get(idx).is_some_and(|z| z.is_nan()) && p.pos.z.is_finite() {
            grid.road_z_m[idx] = p.pos.z as f32;
        }
        any_lane = true;
    }
    if any_lane {
        let lane_px = (ROAD_ROUTE_LANE_M / cell).ceil();
        let lane = edt_2d_exact(&lane_mask, width, height, lane_px + 1.0);
        for i in 0..cells {
            if lane[i] <= lane_px {
                bare[i] = true;
            }
        }
    }
    bare
}

fn propagate_road_z_m(
    road_z_m: &mut [f32],
    dist_m: &[f32],
    width: usize,
    height: usize,
    cell_m: f32,
) {
    let max_steps = (ROAD_Z_PROPAGATE_MAX_M / cell_m).ceil() as usize;
    let mut frontier: Vec<usize> = road_z_m
        .iter()
        .enumerate()
        .filter_map(|(i, z)| z.is_finite().then_some(i))
        .collect();
    let mut next: Vec<usize> = Vec::new();
    for _ in 0..max_steps {
        if frontier.is_empty() {
            break;
        }
        next.clear();
        for &idx in &frontier {
            let z = road_z_m[idx];
            let gx = idx % width;
            let gy = idx / width;
            let neighbors = [
                (gx > 0).then(|| idx - 1),
                (gx + 1 < width).then(|| idx + 1),
                (gy > 0).then(|| idx - width),
                (gy + 1 < height).then(|| idx + width),
            ];
            for n_idx in neighbors.into_iter().flatten() {
                if road_z_m[n_idx].is_nan() && dist_m[n_idx] <= ROAD_Z_PROPAGATE_MAX_M {
                    road_z_m[n_idx] = z;
                    next.push(n_idx);
                }
            }
        }
        std::mem::swap(&mut frontier, &mut next);
    }
}

/// Build the shared 0.5 m road-footprint clearance field using the default
/// [`ROAD_SAFETY_MARGIN_M`]: PRM road collision mask, morphological closing over junction
/// mouths/road-piece gaps (`ROAD_GAP_CLOSE_M`), off-road route-lane bare band (`ROAD_ROUTE_LANE_M`),
/// propagated road elevation `road_z_m`, and exact EDT distance in meters.
#[must_use]
pub fn build_road_clearance_field(
    prm_assets: &[ExtractedPrmAsset],
    route: &[RoutePoint],
    terrain_window: Option<([f32; 2], f32)>,
    sample_ground_z: impl Fn(f32, f32) -> f32,
) -> Option<RoadClearanceField> {
    build_road_clearance_field_with_margin(
        prm_assets,
        route,
        terrain_window,
        ROAD_SAFETY_MARGIN_M,
        sample_ground_z,
    )
}

/// Variant of [`build_road_clearance_field`] allowing an explicit road-triangle rasterization
/// margin (pass [`ROAD_GRAVEL_SAFETY_MARGIN_M`] for unpaved gravel stages with zero curbs).
#[must_use]
pub fn build_road_clearance_field_with_margin(
    prm_assets: &[ExtractedPrmAsset],
    route: &[RoutePoint],
    terrain_window: Option<([f32; 2], f32)>,
    road_safety_margin_m: f32,
    sample_ground_z: impl Fn(f32, f32) -> f32,
) -> Option<RoadClearanceField> {
    build_road_clearance_field_with_extra_roads(
        prm_assets,
        &[],
        route,
        terrain_window,
        road_safety_margin_m,
        sample_ground_z,
    )
}

/// Variant of [`build_road_clearance_field_with_margin`] that also rasterizes additional WRCG
/// world-meter road triangles (such as baked `Section 1` visual road ribbons wider than raw
/// `.PRM` meshes) into the shared road-clearance mask.
#[must_use]
pub fn build_road_clearance_field_with_extra_roads(
    prm_assets: &[ExtractedPrmAsset],
    extra_road_tris: &[WorldTri],
    route: &[RoutePoint],
    terrain_window: Option<([f32; 2], f32)>,
    road_safety_margin_m: f32,
    sample_ground_z: impl Fn(f32, f32) -> f32,
) -> Option<RoadClearanceField> {
    let safety_margin_m = if road_safety_margin_m.is_finite() {
        road_safety_margin_m.max(0.0)
    } else {
        ROAD_SAFETY_MARGIN_M
    };
    let (origin_m, width, height) =
        road_clearance_region(prm_assets, extra_road_tris, route, terrain_window)?;
    let cell = ROAD_MASK_CELL_M;
    let cells = width * height;
    let mut on_road = vec![false; cells];
    let mut z_sum = vec![0.0_f32; cells];
    let mut z_cnt = vec![0_u32; cells];
    let mut raster = RoadMaskRaster {
        mask: &mut on_road,
        z_sum: &mut z_sum,
        z_cnt: &mut z_cnt,
        w: width,
        h: height,
        origin_m,
        cell_m: cell,
        safety_margin_m,
    };
    let prm_has_road = rasterize_prm_roads_into_mask(prm_assets, &sample_ground_z, &mut raster);
    let extra_has_road =
        rasterize_world_tris_into_mask(extra_road_tris, &sample_ground_z, &mut raster);
    let has_road = prm_has_road || extra_has_road;
    if !has_road {
        return Some(RoadClearanceField {
            origin_m,
            cell_m: cell,
            width,
            height,
            dist_m: vec![f32::INFINITY; cells],
            road_z_m: Vec::new(),
            curb_dist_m: vec![f32::INFINITY; cells],
            has_road: false,
        });
    }

    let mut road_z_m: Vec<f32> = z_sum
        .into_iter()
        .zip(z_cnt)
        .map(|(s, c)| if c > 0 { s / c as f32 } else { f32::NAN })
        .collect();
    let mut close_grid = RoadMaskCloseGrid {
        on_road: &on_road,
        road_z_m: &mut road_z_m,
        width,
        height,
        origin_m,
        cell,
    };
    let bare = close_road_mask_with_lane(&mut close_grid, route, &sample_ground_z);

    let max_dist_px = (20.0f32 / cell).ceil();
    let mut dist_m = edt_2d_exact(&bare, width, height, max_dist_px);
    for v in &mut dist_m {
        *v *= cell;
    }
    propagate_road_z_m(&mut road_z_m, &dist_m, width, height, cell);
    Some(RoadClearanceField {
        origin_m,
        cell_m: cell,
        width,
        height,
        dist_m,
        road_z_m,
        curb_dist_m: vec![f32::INFINITY; cells],
        has_road: true,
    })
}

/// Stock RVT assets sampled by the active tall grass materials for `region`. Only RVTs
/// actually referenced by emitted RVT grass materials are returned (Wales/Nordic compact
/// species use their own non-RVT materials, so no extra RVT volumes are emitted there).
#[must_use]
pub fn regional_rvt_assets(region: FoliageRegion) -> &'static [(&'static str, &'static str)] {
    const MUNSTER: &[(&str, &str)] = &[RVT_MUNSTER_ASSET];
    const GREECE: &[(&str, &str)] = &[RVT_GREECE_ELATIA_ASSET, RVT_GREECE_LOUTRAKI_ASSET];
    const EAST_ASIA: &[(&str, &str)] = &[
        RVT_MUNSTER_ASSET,
        RVT_GREECE_ELATIA_ASSET,
        RVT_GREECE_LOUTRAKI_ASSET,
    ];
    match region {
        FoliageRegion::CentralEurope => MUNSTER,
        FoliageRegion::EastAsia => EAST_ASIA,
        FoliageRegion::Mediterranean => GREECE,
        FoliageRegion::Wales
        | FoliageRegion::Portugal
        | FoliageRegion::TemperateRainforest
        | FoliageRegion::NordicSnow
        | FoliageRegion::Alpine
        | FoliageRegion::AridDesert
        | FoliageRegion::Savanna => &[],
    }
}

/// Snap a groundcover instance's UE5 Z (cm) directly to the post-conformed terrain triangle
/// surface (`TerrainSurfaceSampler`), sinking its root by `sink_cm` so nothing floats on slopes.
#[must_use]
pub fn snap_groundcover_z_to_terrain_cm(
    sampler: Option<&TerrainSurfaceSampler>,
    wrcg_x_m: f32,
    wrcg_y_m: f32,
    fallback_z_m: f32,
    shift_z_m: f32,
    sink_cm: f32,
) -> f64 {
    let surface_z_m = sampler
        .and_then(|s| s.sample_z(wrcg_x_m, wrcg_y_m))
        .unwrap_or(fallback_z_m);
    (f64::from(surface_z_m) - f64::from(shift_z_m)) * 100.0 - f64::from(sink_cm)
}

/// Standard grass root embed sink (cm) below the rendered `0.5 m` terrain surface.
pub const GRASS_ROOT_SINK_CM: f32 = 1.5;
/// Deeper root embed sink (cm) for shallow-pivot / tall verge grasses (`SM_Drygrass06`,
/// `SM_GreengrassLong02`, `SM_GreengrassLong03`, `SM_HighGrass_01`) so stems never show daylight
/// gaps on sloped sandy verges while keeping blades visibly proud.
pub const TALL_GRASS_ROOT_SINK_CM: f32 = 3.0;
/// Fallback vertical trunk base radius (m) for 8-point root-ring seating (covers flared stock
/// birch/spruce/pine/maple trunks).
pub(crate) const DEFAULT_TREE_TRUNK_RADIUS_M: f32 = 0.55;
const TREE_ROOT_MIN_RADIUS_M: f32 = 0.35;
const TREE_ROOT_MAX_RADIUS_M: f32 = 1.20;
const TREE_ROOT_MIN_SINK_M: f32 = 0.22;
const TREE_ROOT_MAX_SINK_M: f32 = 1.60;
const TREE_ROOT_RING_SAMPLES: usize = 8;

/// Per-species grass root embed sink (cm) below the exact rendered terrain surface.
#[must_use]
pub(crate) fn grass_root_sink_cm(mesh_name: &str, height_m: f32) -> f32 {
    let base = mesh_name
        .rsplit(['/', '\\', '.'])
        .next()
        .unwrap_or(mesh_name);
    match base {
        // Flat ground rosette (`min_z = -1.13 cm`, `max_z = +0.89 cm`): embed roots without
        // burying the visible leaves underground.
        "SM_Sorrel_01" => 0.5,
        "SM_Drygrass06" | "SM_GreengrassLong02" | "SM_GreengrassLong03" | "SM_HighGrass_01" => {
            TALL_GRASS_ROOT_SINK_CM
        }
        _ if height_m >= 0.70 => TALL_GRASS_ROOT_SINK_CM,
        _ => GRASS_ROOT_SINK_CM,
    }
}

/// Seat a vertical tree or columnar cactus trunk base below the post-conformed terrain surface
/// across 360° of its perimeter ring.
///
/// Samples `center_z` plus 8 evenly spaced points at radius
/// `clamp(trunk_radius_m * scale_xy, 0.35, 1.20)` on `sampler` and returns
/// `min(center_z, min_perimeter_z) - 0.22`, clamped so total sink below `center_z` lies in
/// `[0.22 m, 1.60 m]`.
#[must_use]
pub(crate) fn compute_tree_root_seated_z(
    sampler: Option<&TerrainSurfaceSampler>,
    wrcg_x_m: f32,
    wrcg_y_m: f32,
    fallback_z_m: f32,
    trunk_radius_m: f32,
    scale_xy: f32,
) -> f32 {
    let center_z = sampler
        .and_then(|s| s.sample_z(wrcg_x_m, wrcg_y_m))
        .unwrap_or(fallback_z_m);
    let Some(s) = sampler else {
        return center_z - TREE_ROOT_MIN_SINK_M;
    };
    let radius_m = (trunk_radius_m.max(0.0) * scale_xy.max(0.0))
        .clamp(TREE_ROOT_MIN_RADIUS_M, TREE_ROOT_MAX_RADIUS_M);
    let mut min_ring_z = center_z;
    for i in 0..TREE_ROOT_RING_SAMPLES {
        let ang = (i as f32) * (std::f32::consts::TAU / TREE_ROOT_RING_SAMPLES as f32);
        let (sa, ca) = ang.sin_cos();
        if let Some(pz) = s.sample_z(wrcg_x_m + ca * radius_m, wrcg_y_m + sa * radius_m) {
            min_ring_z = min_ring_z.min(pz);
        }
    }
    let seated = center_z.min(min_ring_z) - TREE_ROOT_MIN_SINK_M;
    seated.clamp(
        center_z - TREE_ROOT_MAX_SINK_M,
        center_z - TREE_ROOT_MIN_SINK_M,
    )
}

/// Snap a vegetation instance's UE5 Z (cm) directly to the post-conformed terrain triangle surface
/// (`TerrainSurfaceSampler`), sinking standard grass `-1.5 cm` and seating vertical trees via the
/// 8-point perimeter ring ([`compute_tree_root_seated_z`]).
#[must_use]
pub fn snap_foliage_z_to_terrain_cm(
    sampler: Option<&TerrainSurfaceSampler>,
    wrcg_x_m: f32,
    wrcg_y_m: f32,
    fallback_z_m: f32,
    shift_z_m: f32,
    is_grass: bool,
) -> f64 {
    if is_grass {
        snap_groundcover_z_to_terrain_cm(
            sampler,
            wrcg_x_m,
            wrcg_y_m,
            fallback_z_m,
            shift_z_m,
            GRASS_ROOT_SINK_CM,
        )
    } else {
        let seated_z_m = compute_tree_root_seated_z(
            sampler,
            wrcg_x_m,
            wrcg_y_m,
            fallback_z_m,
            DEFAULT_TREE_TRUNK_RADIUS_M,
            1.0,
        );
        (f64::from(seated_z_m) - f64::from(shift_z_m)) * 100.0
    }
}

/// Official ACR 0.7 foliage grid cell size in UE5 cm (256 m).
pub const FOLIAGE_CELL_SIZE_CM: f64 = 25_600.0;
/// Short grass `PCGGrassContainer` start cull distance in cm (130 m).
pub const GRASS_START_CULL_CM: i32 = 13_000;
/// Short grass `PCGGrassContainer` end cull distance in cm (190 m).
pub const GRASS_END_CULL_CM: i32 = 19_000;
/// Medium grass (e.g. `gc_straw`) `PCGGrassContainer` start cull distance in cm (180 m).
pub const MEDIUM_GRASS_START_CULL_CM: i32 = 18_000;
/// Medium grass (e.g. `gc_straw`) `PCGGrassContainer` end cull distance in cm (260 m).
pub const MEDIUM_GRASS_END_CULL_CM: i32 = 26_000;
/// Wide/far-overlook grass `PCGGrassContainer` start cull distance in cm (340 m).
pub const TALL_GRASS_START_CULL_CM: i32 = 34_000;
/// Wide/far-overlook grass `PCGGrassContainer` end cull distance in cm (480 m, matching non-tree
/// native flora so `80..380 m` overlooks viewed across valleys at `380–480 m` never cull early).
pub const TALL_GRASS_END_CULL_CM: i32 = 48_000;
/// Roadside band (cm) within which small saplings/bushes become Chaos `ReplaceableFoliageISMC`.
pub const REPLACEABLE_ROADSIDE_DIST_CM: f64 = 1_200.0;
/// Maximum uniform scale for a tree/bush instance to qualify as a breakable sapling.
pub const REPLACEABLE_MAX_SCALE: f64 = 0.85;

/// Single vegetation instance in UE5 Z-up cm coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoliageInstance {
    pub species: String,
    pub mesh_index: i32,
    /// World position in UE5 Z-up cm.
    pub position_cm: [f64; 3],
    /// Yaw rotation around UE +Z axis in degrees.
    pub yaw_deg: f64,
    pub scale: f64,
}

impl FoliageInstance {
    /// True if this species token represents groundcover/grass (routed to `PCGGrassContainer`).
    #[must_use]
    pub fn is_grass_species(&self) -> bool {
        if is_groundcover_extra_species(&self.species) || is_native_flora_species(&self.species) {
            return false;
        }
        let lower = self.species.to_ascii_lowercase();
        lower.starts_with("gc_")
            || lower.starts_with("short_")
            || lower.contains("grass")
            || lower.contains("groundcover")
            || lower.contains("fern")
            || lower.contains("clover")
            || lower.contains("weed")
            || lower.contains("flower")
            || lower.contains("moss")
    }

    /// True if this species token represents a small bush/sapling eligible for `ReplaceableFoliageISMC`.
    #[must_use]
    pub fn is_breakable_sapling_candidate(&self) -> bool {
        let lower = self.species.to_ascii_lowercase();
        if lower.starts_with("far_")
            || lower.contains("scrub")
            || lower.contains("tuft")
            || is_groundcover_extra_species(&self.species)
            || is_native_flora_species(&self.species)
        {
            return false;
        }
        let is_shrub = lower.contains("bush")
            || lower.contains("shrub")
            || lower.contains("boxthorn")
            || lower.contains("sapling")
            || lower.contains("heather");
        is_shrub || (!self.is_grass_species() && self.scale <= REPLACEABLE_MAX_SCALE)
    }
}

/// Bitflag representation of ACR 0.7 `CustomGrassRegistererComponent` rendering switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrassRenderFlags(u8);

impl GrassRenderFlags {
    pub const CAST_SHADOW: u8 = 1 << 0;
    pub const AFFECT_DFL: u8 = 1 << 1;
    pub const ENABLE_DENSITY_SCALING: u8 = 1 << 2;
    pub const USE_RVT_BASE_COLOR: u8 = 1 << 3;
    pub const INTERACTIVE_GRASS: u8 = 1 << 4;

    /// Official ACR 0.7 `PCGGrassContainer` defaults:
    /// no shadow casting, no DFL, density scaling + RVT ground color + interactive squish enabled.
    #[must_use]
    pub const fn acr07_default() -> Self {
        Self(Self::ENABLE_DENSITY_SCALING | Self::USE_RVT_BASE_COLOR | Self::INTERACTIVE_GRASS)
    }

    #[must_use]
    pub const fn cast_shadow(self) -> bool {
        (self.0 & Self::CAST_SHADOW) != 0
    }

    #[must_use]
    pub const fn affect_distance_field_lighting(self) -> bool {
        (self.0 & Self::AFFECT_DFL) != 0
    }

    #[must_use]
    pub const fn enable_density_scaling(self) -> bool {
        (self.0 & Self::ENABLE_DENSITY_SCALING) != 0
    }

    #[must_use]
    pub const fn use_rvt_base_color(self) -> bool {
        (self.0 & Self::USE_RVT_BASE_COLOR) != 0
    }

    #[must_use]
    pub const fn interactive_grass_enabled(self) -> bool {
        (self.0 & Self::INTERACTIVE_GRASS) != 0
    }
}

/// 256 m `PCGGrassContainer_25600_<x>_<y>_<z>` owning a `CustomGrassRegistererComponent`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcgGrassContainer {
    pub actor_name: String,
    pub cell: [i32; 3],
    pub component_class: String,
    pub start_cull_cm: i32,
    pub end_cull_cm: i32,
    pub flags: GrassRenderFlags,
    pub instances: Vec<FoliageInstance>,
}

/// Roadside Chaos-replaceable sapling / bush group (`ReplaceableFoliageISMC`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplaceableFoliageGroup {
    pub actor_name: String,
    pub cell: [i32; 3],
    pub species: String,
    pub search_radius_cm: f32,
    pub pool_elements: u32,
    pub instances: Vec<FoliageInstance>,
}

/// 256 m `InstancedFoliageActor_25600_<x>_<y>_<z>` holding mature `M_SpeedTree` trees.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstancedFoliageCell {
    pub actor_name: String,
    pub cell: [i32; 3],
    pub instances: Vec<FoliageInstance>,
}

/// Complete ACR 0.7 partitioned vegetation plan for a stage.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StageFoliagePlan {
    pub grass_containers: Vec<PcgGrassContainer>,
    pub replaceable_saplings: Vec<ReplaceableFoliageGroup>,
    pub tree_cells: Vec<InstancedFoliageCell>,
}

impl StageFoliagePlan {
    /// Total groundcover instances across all `PCGGrassContainer` cells.
    #[must_use]
    pub fn total_grass_instances(&self) -> usize {
        self.grass_containers
            .iter()
            .map(|c| c.instances.len())
            .sum()
    }

    /// Total breakable sapling/bush instances across all `ReplaceableFoliageISMC` groups.
    #[must_use]
    pub fn total_replaceable_instances(&self) -> usize {
        self.replaceable_saplings
            .iter()
            .map(|g| g.instances.len())
            .sum()
    }

    /// Total mature tree instances across all `InstancedFoliageActor` cells.
    #[must_use]
    pub fn total_tree_instances(&self) -> usize {
        self.tree_cells.iter().map(|c| c.instances.len()).sum()
    }
}

/// Compute the 256 m ACR 0.7 foliage cell index `[cx, cy, cz]` for a UE5 cm world position.
#[must_use]
pub fn foliage_cell_coords(pos_cm: [f64; 3]) -> [i32; 3] {
    [
        (pos_cm[0] / FOLIAGE_CELL_SIZE_CM).floor() as i32,
        (pos_cm[1] / FOLIAGE_CELL_SIZE_CM).floor() as i32,
        (pos_cm[2] / FOLIAGE_CELL_SIZE_CM).floor() as i32,
    ]
}

/// Partition stage vegetation instances into:
/// 1. 256 m `PCGGrassContainer` (`CustomGrassRegistererComponent`, 100–150 m cull, no shadows/DFL)
/// 2. Roadside `ReplaceableFoliageISMC` breakable saplings/bushes (within 12 m of route)
/// 3. 256 m `InstancedFoliageActor` mature trees.
#[must_use]
pub fn partition_stage_foliage(
    instances: &[FoliageInstance],
    route_ue_cm: &[[f64; 3]],
) -> StageFoliagePlan {
    let mut grass_map: BTreeMap<[i32; 3], Vec<FoliageInstance>> = BTreeMap::new();
    let mut replaceable_map: BTreeMap<([i32; 3], String), Vec<FoliageInstance>> = BTreeMap::new();
    let mut tree_map: BTreeMap<[i32; 3], Vec<FoliageInstance>> = BTreeMap::new();
    let replaceable_index = RouteBandIndex::new(route_ue_cm, REPLACEABLE_ROADSIDE_DIST_CM);

    for inst in instances {
        let cell = foliage_cell_coords(inst.position_cm);
        if inst.is_grass_species() {
            grass_map.entry(cell).or_default().push(inst.clone());
        } else if inst.is_breakable_sapling_candidate()
            && replaceable_index.within(inst.position_cm, REPLACEABLE_ROADSIDE_DIST_CM)
        {
            replaceable_map
                .entry((cell, inst.species.clone()))
                .or_default()
                .push(inst.clone());
        } else {
            tree_map.entry(cell).or_default().push(inst.clone());
        }
    }

    let grass_containers = grass_map
        .into_iter()
        .map(|(cell, list)| PcgGrassContainer {
            actor_name: format!(
                "PCGGrassContainer_25600_{}_{}_{}",
                cell[0], cell[1], cell[2]
            ),
            cell,
            component_class: "CustomGrassRegistererComponent".to_string(),
            start_cull_cm: GRASS_START_CULL_CM,
            end_cull_cm: GRASS_END_CULL_CM,
            flags: GrassRenderFlags::acr07_default(),
            instances: list,
        })
        .collect();

    let replaceable_saplings = replaceable_map
        .into_iter()
        .map(|((cell, species), list)| {
            let clean: String = species
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            ReplaceableFoliageGroup {
                actor_name: format!(
                    "ReplaceableFoliage_{clean}_25600_{}_{}_{}",
                    cell[0], cell[1], cell[2]
                ),
                cell,
                species,
                search_radius_cm: 300.0,
                pool_elements: 10,
                instances: list,
            }
        })
        .collect();

    let tree_cells = tree_map
        .into_iter()
        .map(|(cell, list)| InstancedFoliageCell {
            actor_name: format!(
                "InstancedFoliageActor_25600_{}_{}_{}",
                cell[0], cell[1], cell[2]
            ),
            cell,
            instances: list,
        })
        .collect();

    StageFoliagePlan {
        grass_containers,
        replaceable_saplings,
        tree_cells,
    }
}

/// Broadphase cell size (cm) for `BakedData` `TreeTrunks` simple-capsule batches (`64 m`),
/// preventing dense forests from packing 1,000+ capsules into a single broadphase entry.
pub const TREE_TRUNK_CELL_SIZE_CM: f64 = 6_400.0;
/// Maximum `PM_WallWoodTreeTrunks` capsules packed into one `BakedData` simple-collider entry.
pub const TREE_TRUNK_MAX_CAPSULES_PER_BATCH: usize = 32;
/// Default route-centerline distance (cm) for emitting solid `PM_WallWoodTreeTrunks` capsules
/// (`15 m` covers drivable near-roadside trees and tall exotic flora without saturating physics).
pub const TREE_TRUNK_MAX_ROUTE_DIST_CM: f64 = 1_500.0;
/// Maximum distance (m) from any `Road_*` mesh (`RoadClearanceField`) for tree/rock colliders.
pub const TREE_TRUNK_MAX_ROAD_DIST_M: f32 = 12.0;
/// Minimum centerline clearance (cm) added to trunk radius so capsules never intrude onto tarmac.
pub const TREE_TRUNK_MIN_ROUTE_CLEAR_CM: f64 = 300.0;
/// Minimum scaled radius (m) for `gc_stone` to emit a `PM_WallRock` collider (`gc_rock` always does).
pub const GROUNDCOVER_ROCK_COLLIDER_MIN_RADIUS_M: f32 = 0.30;
/// Minimum road clearance (m) added to rock radius so boulders never intrude onto driving surfaces.
pub const GROUNDCOVER_ROCK_COLLIDER_MIN_ROAD_CLEAR_M: f32 = 2.0;

/// Per-64m cell batch (capped at `TREE_TRUNK_MAX_CAPSULES_PER_BATCH`) of stock-matching
/// `PM_WallWoodTreeTrunks` vertical capsule colliders.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TreeTrunkCapsuleBatch {
    pub owner: String,
    pub capsules: Vec<SimpleCapsuleCollider>,
}

/// Per-256m cell batch of `PM_WallRock` flattened box colliders for `gc_rock` / large `gc_stone`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GroundcoverRockColliderBatch {
    pub owner: String,
    pub boxes: Vec<SimpleBoxCollider>,
}

/// Shared spatial context for extracting tree capsules and groundcover rock colliders from the
/// exact crown-cleared `grouped` HISM instance map.
pub(crate) struct GroupedColliderContext<'a> {
    pub region: FoliageRegion,
    pub route_ue_cm: &'a [[f64; 3]],
    pub shift_m: [f32; 3],
    pub road_clearance: Option<&'a RoadClearanceField>,
    pub native_flora_heights_cm: &'a HashMap<String, f32>,
}

pub(crate) fn is_shrub_or_herbaceous_species(species: &str) -> bool {
    let lower = species.to_ascii_lowercase();
    lower.contains("shrub")
        || lower.contains("bush")
        || lower.contains("boxthorn")
        || lower.contains("scrub")
        || lower.contains("tuft")
        || lower.contains("heather")
        || lower.contains("bramble")
        || lower.contains("gorse")
        || lower.contains("fern")
        || lower.contains("flower")
        || lower.contains("dandelion")
        || lower.contains("poppy")
}

fn is_grass_species_name(species: &str) -> bool {
    if is_groundcover_extra_species(species) || is_native_flora_species(species) {
        return false;
    }
    let lower = species.to_ascii_lowercase();
    lower.starts_with("gc_")
        || lower.starts_with("short_")
        || lower.contains("grass")
        || lower.contains("groundcover")
        || lower.contains("fern")
        || lower.contains("clover")
}

fn is_tree_trunk_collider_candidate_with_heights(
    species: &str,
    scale: f64,
    native_flora_heights_cm: Option<&HashMap<String, f32>>,
) -> bool {
    if species.starts_with("far_")
        || is_grass_species_name(species)
        || is_grass_groundcover_species(species)
        || is_groundcover_extra_species(species)
        || is_shrub_or_herbaceous_species(species)
    {
        return false;
    }
    if is_native_flora_species(species) {
        if !is_tall_native_flora_tree_species(species) {
            return false;
        }
        if let Some(heights) = native_flora_heights_cm
            && let Some(&unscaled_h_cm) = heights.get(species)
        {
            let sc = scale.clamp(0.4, 2.5) as f32;
            return unscaled_h_cm.is_finite()
                && unscaled_h_cm * sc >= NATIVE_FLORA_MIN_TRUNK_HEIGHT_CM;
        }
        return true;
    }
    true
}

fn compute_tree_capsule_dimensions_m(
    species: &str,
    scale: f64,
    native_flora_heights_cm: Option<&HashMap<String, f32>>,
) -> (f32, f32) {
    let sc = scale.clamp(0.4, 2.5) as f32;
    let radius_m = (0.24 * sc).clamp(0.18, 0.45);
    let mut half_height_m = (3.0 * sc).clamp(2.0, 6.0);
    if is_native_flora_species(species)
        && let Some(heights) = native_flora_heights_cm
        && let Some(&unscaled_h_cm) = heights.get(species)
        && unscaled_h_cm.is_finite()
    {
        half_height_m = half_height_m.min(((unscaled_h_cm * sc) * 0.01 * 0.5).max(1.0));
    }
    (radius_m, half_height_m)
}

fn sample_road_clearance_for_ue_cm(
    pos_cm: [f64; 3],
    shift_m: [f32; 3],
    road_clearance: Option<&RoadClearanceField>,
) -> Option<f32> {
    let field = road_clearance.filter(|f| f.has_road)?;
    let wrcg_x_m = (pos_cm[0] * 0.01 + f64::from(shift_m[0])) as f32;
    let wrcg_y_m = (-pos_cm[1] * 0.01 + f64::from(shift_m[1])) as f32;
    let wrcg_z_m = (pos_cm[2] * 0.01 + f64::from(shift_m[2])) as f32;
    Some(field.sample_dist_3d_m(wrcg_x_m, wrcg_y_m, wrcg_z_m))
}

fn tree_trunk_cell_coords(pos_cm: [f64; 3]) -> [i32; 3] {
    [
        (pos_cm[0] / TREE_TRUNK_CELL_SIZE_CM).floor() as i32,
        (pos_cm[1] / TREE_TRUNK_CELL_SIZE_CM).floor() as i32,
        (pos_cm[2] / TREE_TRUNK_CELL_SIZE_CM).floor() as i32,
    ]
}

/// Extract stock-matching `PM_WallWoodTreeTrunks` vertical capsule colliders grouped per 64 m
/// cell (and sub-chunked at `TREE_TRUNK_MAX_CAPSULES_PER_BATCH`) from the crown-cleared HISM
/// `grouped` map (`veg:oak`, `veg:pine`, and woody `native_flora:*`, excluding `far_*` impostors).
/// Includes trees `<= 15 m` of route OR `<= 12 m` of any `Road_*` mesh, while strictly enforcing
/// `road_dist >= 3.0 m + r` so zero trunks intrude onto roads.
#[must_use]
pub(crate) fn extract_grouped_tree_trunk_capsules(
    grouped: &BTreeMap<(String, i32), Vec<[f64; 16]>>,
    ctx: &GroupedColliderContext<'_>,
) -> Vec<TreeTrunkCapsuleBatch> {
    let route_outer = RouteBandIndex::new(ctx.route_ue_cm, TREE_TRUNK_MAX_ROUTE_DIST_CM);
    let route_clear = RouteBandIndex::new(ctx.route_ue_cm, TREE_TRUNK_MIN_ROUTE_CLEAR_CM + 50.0);
    let mut cells: BTreeMap<[i32; 3], Vec<SimpleCapsuleCollider>> = BTreeMap::new();

    for ((species, _mesh_index), mats) in grouped {
        for m in mats {
            let scale = m[0].hypot(m[1]).max(m[10].abs());
            if !is_tree_trunk_collider_candidate_with_heights(
                species,
                scale,
                Some(ctx.native_flora_heights_cm),
            ) {
                continue;
            }
            let pos_cm = [m[12], m[13], m[14]];
            let (radius_m, half_height_m) = compute_tree_capsule_dimensions_m(
                species,
                scale,
                Some(ctx.native_flora_heights_cm),
            );
            let road_dist_m =
                sample_road_clearance_for_ue_cm(pos_cm, ctx.shift_m, ctx.road_clearance);
            if !ctx.route_ue_cm.is_empty() {
                let in_route = route_outer.within(pos_cm, TREE_TRUNK_MAX_ROUTE_DIST_CM);
                let in_road = road_dist_m.is_some_and(|d| d <= TREE_TRUNK_MAX_ROAD_DIST_M);
                if !in_route && !in_road {
                    continue;
                }
                let road_clear_cm = TREE_TRUNK_MIN_ROUTE_CLEAR_CM + f64::from(radius_m) * 100.0;
                if route_clear.within(pos_cm, road_clear_cm) {
                    continue;
                }
            } else if let Some(d) = road_dist_m
                && d > TREE_TRUNK_MAX_ROAD_DIST_M
            {
                continue;
            }
            if road_dist_m.is_some_and(|d| d < 3.0 + radius_m) {
                continue;
            }
            let yaw_deg = m[1].atan2(m[0]).to_degrees();
            let radius_cm = radius_m * 100.0;
            let half_height_cm = half_height_m * 100.0;
            let center_cm = [pos_cm[0], pos_cm[1], pos_cm[2] + f64::from(half_height_cm)];
            let cell = tree_trunk_cell_coords(pos_cm);
            cells
                .entry(cell)
                .or_default()
                .push(SimpleCapsuleCollider::from_half_height(
                    center_cm,
                    [0.0, yaw_deg, 0.0],
                    radius_cm,
                    half_height_cm,
                ));
        }
    }

    let mut batches = Vec::new();
    for (cell, capsules) in cells {
        let base_owner = format!(
            "PersistentLevel.TreeTrunks_6400_{}_{}_{}",
            cell[0], cell[1], cell[2]
        );
        if capsules.len() <= TREE_TRUNK_MAX_CAPSULES_PER_BATCH {
            batches.push(TreeTrunkCapsuleBatch {
                owner: base_owner,
                capsules,
            });
        } else {
            for (part, chunk) in capsules
                .chunks(TREE_TRUNK_MAX_CAPSULES_PER_BATCH)
                .enumerate()
            {
                batches.push(TreeTrunkCapsuleBatch {
                    owner: format!("{base_owner}_p{part}"),
                    capsules: chunk.to_vec(),
                });
            }
        }
    }
    batches
}

/// Extract flattened `PM_WallRock` box colliders grouped per 256 m cell for `gc_rock` boulders
/// and large `gc_stone` (`effective_radius >= 0.30 m`) within `<= 15 m` of route OR `<= 12 m`
/// of any `Road_*` mesh, strictly enforcing `road_dist >= 2.0 m + r`.
///
/// Note: visual `position_cm[2]` already includes `sink_cm` (`8 cm` for `gc_rock`, `3 cm` for
/// `gc_stone`), so box centers track the rendered sunken mesh center without double-sinking.
#[must_use]
pub(crate) fn extract_grouped_groundcover_rock_colliders(
    grouped: &BTreeMap<(String, i32), Vec<[f64; 16]>>,
    ctx: &GroupedColliderContext<'_>,
) -> Vec<GroundcoverRockColliderBatch> {
    let route_outer = RouteBandIndex::new(ctx.route_ue_cm, TREE_TRUNK_MAX_ROUTE_DIST_CM);
    let route_clear = RouteBandIndex::new(ctx.route_ue_cm, 600.0);
    let per_group: Vec<Vec<([i32; 3], SimpleBoxCollider)>> = grouped
        .par_iter()
        .filter_map(|((species, mesh_index), mats)| {
            if species != "gc_rock" && species != "gc_stone" {
                return None;
            }
            let def = regional_groundcover_def(ctx.region, species)?;
            let variant = def.resolve_variant(mesh_index.unsigned_abs() as usize);
            let mut local = Vec::new();
            for m in mats {
                let sc = m[0].hypot(m[1]).max(m[10].abs()).max(0.05) as f32;
                let eff_r_m = variant.radius_m * sc;
                if species == "gc_stone" && eff_r_m < GROUNDCOVER_ROCK_COLLIDER_MIN_RADIUS_M {
                    continue;
                }
                let pos_cm = [m[12], m[13], m[14]];
                let road_dist_m =
                    sample_road_clearance_for_ue_cm(pos_cm, ctx.shift_m, ctx.road_clearance);
                if !ctx.route_ue_cm.is_empty() {
                    let in_route = route_outer.within(pos_cm, TREE_TRUNK_MAX_ROUTE_DIST_CM);
                    let in_road = road_dist_m.is_some_and(|d| d <= TREE_TRUNK_MAX_ROAD_DIST_M);
                    if !in_route && !in_road {
                        continue;
                    }
                    let road_clear_cm =
                        f64::from(GROUNDCOVER_ROCK_COLLIDER_MIN_ROAD_CLEAR_M + eff_r_m) * 100.0;
                    if route_clear.within(pos_cm, road_clear_cm) {
                        continue;
                    }
                } else if let Some(d) = road_dist_m
                    && d > TREE_TRUNK_MAX_ROAD_DIST_M
                {
                    continue;
                }
                if road_dist_m
                    .is_some_and(|d| d < GROUNDCOVER_ROCK_COLLIDER_MIN_ROAD_CLEAR_M + eff_r_m)
                {
                    continue;
                }
                let yaw_deg = m[1].atan2(m[0]).to_degrees();
                let (s, c) = yaw_deg.to_radians().sin_cos();
                let ox = variant.origin_cm[0] * f64::from(sc);
                let oy = variant.origin_cm[1] * f64::from(sc);
                let oz = variant.origin_cm[2] * f64::from(sc);
                let center_cm = [
                    pos_cm[0] + c * ox - s * oy,
                    pos_cm[1] + s * ox + c * oy,
                    pos_cm[2] + oz,
                ];
                let half_extents_cm = [
                    ((variant.extent_cm[0] as f32) * sc * 0.85).max(5.0),
                    ((variant.extent_cm[1] as f32) * sc * 0.85).max(5.0),
                    ((variant.extent_cm[2] as f32) * sc * 0.85).max(5.0),
                ];
                let cell = foliage_cell_coords(pos_cm);
                local.push((
                    cell,
                    SimpleBoxCollider::from_half_extents(
                        center_cm,
                        [0.0, yaw_deg, 0.0],
                        half_extents_cm,
                    ),
                ));
            }
            Some(local)
        })
        .collect();
    let mut batches: BTreeMap<[i32; 3], GroundcoverRockColliderBatch> = BTreeMap::new();
    for local in per_group {
        for (cell, collider) in local {
            let batch = batches
                .entry(cell)
                .or_insert_with(|| GroundcoverRockColliderBatch {
                    owner: format!(
                        "PersistentLevel.GroundcoverRocks_25600_{}_{}_{}",
                        cell[0], cell[1], cell[2]
                    ),
                    boxes: Vec::new(),
                });
            batch.boxes.push(collider);
        }
    }
    batches.into_values().collect()
}

/// Extract clean primitive trunk capsules (`PM_WallWoodTreeTrunks`) for mature roadside trees
/// (within `max_route_dist_cm` of the centerline, capped at `max_colliders` closest trees)
/// so Kunos DM uses non-snagging `BakedSimpleCollisionData` capsules instead of triangle soup.
#[must_use]
pub fn extract_tree_trunk_capsules(
    plan: &StageFoliagePlan,
    route_ue_cm: &[[f64; 3]],
    max_route_dist_cm: f64,
    max_colliders: usize,
) -> Vec<(String, SimpleCapsuleCollider)> {
    let route_index = RouteBandIndex::new(route_ue_cm, max_route_dist_cm);
    let mut out = Vec::new();
    for cell in &plan.tree_cells {
        for (i, inst) in cell.instances.iter().enumerate() {
            if out.len() >= max_colliders {
                return out;
            }
            if !is_tree_trunk_collider_candidate_with_heights(&inst.species, inst.scale, None) {
                continue;
            }
            if !route_ue_cm.is_empty() && !route_index.within(inst.position_cm, max_route_dist_cm) {
                continue;
            }
            let (radius_m, half_height_m) =
                compute_tree_capsule_dimensions_m(&inst.species, inst.scale, None);
            let radius_cm = radius_m * 100.0;
            let half_height_cm = half_height_m * 100.0;
            let center_cm = [
                inst.position_cm[0],
                inst.position_cm[1],
                inst.position_cm[2] + f64::from(half_height_cm),
            ];
            let cap = SimpleCapsuleCollider::from_half_height(
                center_cm,
                [0.0, inst.yaw_deg, 0.0],
                radius_cm,
                half_height_cm,
            );
            let owner = format!("PersistentLevel.{}_{i:04}", cell.actor_name);
            out.push((owner, cap));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Dense splat-driven 3D grass + far-forest impostor generators
// ---------------------------------------------------------------------------

/// Fine 1 m splat-driven grass grid spacing (m).
pub const SPLAT_GRASS_CELL_M: f32 = 1.0;
/// Full grass density out to this distance from the route (m).
pub const SPLAT_GRASS_FULL_DIST_M: f32 = 25.0;
/// Grass density fades to `SPLAT_GRASS_FAR_SHARE` by this distance (m).
pub const SPLAT_GRASS_FADE_DIST_M: f32 = 50.0;
/// Outer boundary of Tier 2 (`50–80 m`) before the coarse Tier 3 far-field overlook band.
pub const SPLAT_GRASS_TIER2_MAX_DIST_M: f32 = 80.0;
/// Density share at `SPLAT_GRASS_TIER2_MAX_DIST_M` (80 m), tapering to zero at `SPLAT_GRASS_MAX_DIST_M`.
pub const SPLAT_GRASS_OVERLOOK_SHARE: f32 = 0.16;
/// No grass beyond this distance from the route (m); `80..380 m` forms the coarse Tier 3 overlook band.
pub const SPLAT_GRASS_MAX_DIST_M: f32 = 380.0;
/// Procedural non-grass extras (`gc_willow`, `gc_broom`, `gc_stone`, `gc_rock`) stay within `180 m`.
const SPLAT_EXTRAS_MAX_DIST_M: f32 = 180.0;
pub const SPLAT_GRASS_FAR_SHARE: f32 = 0.35;
pub const SPLAT_GRASS_VERGE_GAIN: f32 = 2.5;
pub const SPLAT_GRASS_VERGE_DECAY_M: f32 = 2.5;
/// Bare margin between a plant's stem footprint and the road pavement (m).
pub const SPLAT_GRASS_ROAD_CLEAR_M: f32 = 0.10;
/// Stem-footprint fraction of a grass mesh's full XY radius kept clear of the road mask so
/// outer blades feather naturally to curbs while keeping 100% of roots off the pavement.
pub const SPLAT_GRASS_FOOTPRINT_SHARE: f32 = 0.45;
/// Bare margin between a plant's stem footprint and an unpaved gravel road edge (m).
pub const SPLAT_GRASS_GRAVEL_ROAD_CLEAR_M: f32 = 0.10;
/// Bare margin between a plant's stem footprint and an unpaved gravel road edge (m) on
/// non-Mediterranean, non-Portugal gravel stages (`ee_ss2`, etc.) so overhanging blades never
/// reach onto bare gravel shoulders or ditches (`d_s1 = 1.15..1.61 m`).
pub const SPLAT_GRASS_NON_MED_GRAVEL_ROAD_CLEAR_M: f32 = 1.05;
/// Bare margin preserved for Portugal (`pt_ss4`) gravel stages whose roadside bushes already
/// passed visual QA at `0.70 m` without thinning verge lushness.
pub const SPLAT_GRASS_PORTUGAL_GRAVEL_ROAD_CLEAR_M: f32 = 0.70;
/// Stem-footprint fraction kept clear of unpaved gravel road edges on non-Mediterranean stages.
pub const SPLAT_GRASS_NON_MED_GRAVEL_FOOTPRINT_SHARE: f32 = 0.75;
/// Extra buffer (m) beyond [`non_med_gravel_road_clear_m`] below which non-Mediterranean gravel
/// stages suppress verge density boost and `verge_weight` / `verge_mix_weight` (`1.20 m` for
/// Portugal, `1.55 m` for Estonia/`CentralEurope`/other temperate-northern-alpine gravel stages).
const SPLAT_NON_MED_GRAVEL_VERGE_SUPPRESS_PAD_M: f32 = 0.50;
/// Maximum height above the propagated road surface (m) treated as a low road-level
/// shoulder/ditch apron for non-Mediterranean gravel clearance (`ee_06`: `+0.04..+0.38 m`,
/// `ee_07`: `+0.29..+0.55 m`). Elevated grassy cut-banks (`ee_03`: `+0.62..+2.09 m`) stay
/// on normal clearance with full verge boost.
pub const NON_MED_GRAVEL_SHOULDER_MAX_DZ_M: f32 = 0.58;

/// True when `(x_m, y_m, z_m)` lies on a low road-level shoulder/ditch apron
/// (`z_m - road_z < NON_MED_GRAVEL_SHOULDER_MAX_DZ_M`, or road elevation unknown) rather than
/// up on an elevated grassy cut-bank (`ee_03`: `dz = +0.62..+2.09 m`).
#[must_use]
pub fn is_at_gravel_shoulder_elevation(
    road_clearance: Option<&RoadClearanceField>,
    x_m: f32,
    y_m: f32,
    z_m: f32,
) -> bool {
    let Some(rz) = road_clearance.and_then(|rc| rc.sample_road_z_m(x_m, y_m)) else {
        return true;
    };
    !z_m.is_finite() || (z_m - rz) < NON_MED_GRAVEL_SHOULDER_MAX_DZ_M
}

/// Region-specific bare-shoulder road clearance (m) for non-Mediterranean gravel stages:
/// keeps Portugal (`pt_ss4`) at `0.70 m` while widening Estonia/`CentralEurope` and other
/// temperate/northern/alpine gravel stages to `1.05 m`.
#[must_use]
pub const fn non_med_gravel_road_clear_m(region: FoliageRegion) -> f32 {
    match region {
        FoliageRegion::Portugal => SPLAT_GRASS_PORTUGAL_GRAVEL_ROAD_CLEAR_M,
        _ => SPLAT_GRASS_NON_MED_GRAVEL_ROAD_CLEAR_M,
    }
}

const fn non_med_gravel_verge_suppress_m(region: FoliageRegion) -> f32 {
    non_med_gravel_road_clear_m(region) + SPLAT_NON_MED_GRAVEL_VERGE_SUPPRESS_PAD_M
}

/// True for temperate/northern/alpine foliage regions whose gravel stages use wider bare-shoulder
/// clearance ([`non_med_gravel_road_clear_m`] + `0.75 * reach`) without altering
/// Mediterranean (`gr_ss3`), `AridDesert` (`ar_ss2`), `Savanna`, or `EastAsia`.
#[must_use]
pub const fn uses_non_med_gravel_shoulder_clearance(region: FoliageRegion) -> bool {
    matches!(
        region,
        FoliageRegion::CentralEurope
            | FoliageRegion::Wales
            | FoliageRegion::TemperateRainforest
            | FoliageRegion::Portugal
            | FoliageRegion::Alpine
            | FoliageRegion::NordicSnow
    )
}
/// Stem-footprint fraction kept clear of unpaved gravel road edges for compact grass tufts
/// (`radius_m < 0.75 m`) when `gravel_verge_clearance` is enabled.
pub const SPLAT_GRASS_GRAVEL_FOOTPRINT_SHARE: f32 = 0.65;
/// Stem-footprint fraction kept clear of unpaved gravel road edges for medium-wide grass tufts
/// (`0.75 m <= radius_m < 1.50 m`) so tufts never cantilever onto tyre tracks or shoulders.
const SPLAT_GRASS_GRAVEL_MED_FOOTPRINT_SHARE: f32 = 0.90;
/// Stem-footprint fraction kept clear of unpaved gravel road edges for wide grass carpets
/// (`radius_m >= 1.50 m`, e.g. `SM_WildGrassElatia01Wide`) so mats never shelf over road edges.
const SPLAT_GRASS_GRAVEL_WIDE_FOOTPRINT_SHARE: f32 = 1.05;

fn gravel_footprint_share(radius_m: f32) -> f32 {
    if radius_m >= 1.5 {
        SPLAT_GRASS_GRAVEL_WIDE_FOOTPRINT_SHARE
    } else if radius_m >= 0.75 {
        SPLAT_GRASS_GRAVEL_MED_FOOTPRINT_SHARE
    } else {
        SPLAT_GRASS_GRAVEL_FOOTPRINT_SHARE
    }
}
/// Resolution of the road-footprint mask / EDT field (m), matching legacy 0.5 m texels.
pub const ROAD_MASK_CELL_M: f32 = 0.5;
/// Morphological closing radius (m) that seals tiny road-mesh cracks up to `1.0 m` wide without
/// swallowing `2–4 m` road-fork islands, medians, or roadside ditches.
pub const ROAD_GAP_CLOSE_M: f32 = 0.5;
/// Half-width (m) of the bare driving lane around off-road route centreline points.
pub const ROAD_ROUTE_LANE_M: f32 = 3.0;
/// Terrain height above the route (m) still treated as covering a tunnel.
pub const ROAD_TUNNEL_COVER_M: f32 = 3.0;
/// Fallback clearance from the route centreline when no road collision mesh exists (m).
pub const SPLAT_GRASS_FALLBACK_ROUTE_CLEAR_M: f32 = 5.5;
/// Global density trim scaling the per-layer weights into the practical instance budget.
pub const SPLAT_GRASS_DENSITY_SCALE: f32 = 1.35;
/// Unified cap on total grass instances (`PCGGrassContainer`, combining `.PWS` grass and dense
/// splat grass) so huge open stages like Kenya (`1.94M`) and Japan (`1.15M+`) never bloat `.uexp`
/// past ~100 MiB or stall ACR loading while Panzerplatte (`~600k`) stays untouched.
pub const MAX_TOTAL_GRASS_INSTANCES: usize = 650_000;

/// Roadside priority band (m) within which 100% of grass is retained before thinning far slopes.
pub const GRASS_PRIORITY_ROUTE_DIST_M: f32 = 25.0;
/// Road-edge priority band (m) within which 100% of grass is retained before thinning far slopes.
pub const GRASS_PRIORITY_ROAD_DIST_M: f32 = 15.0;
/// Immediate roadside verge band (m) protected ahead of all other tiers when grass hits the cap.
pub const GRASS_VERGE_PROTECT_ROAD_DIST_M: f32 = 6.0;
/// Outer road distance (m) where Tier 0 verge priority smoothly tapers down to `non_verge_scale`.
pub const GRASS_VERGE_RAMP_END_ROAD_DIST_M: f32 = 16.0;
/// Maximum retention-scale advantage granted to the immediate roadside verge over Tier 0
/// non-verge cells so `d_road > 6 m` meadows are never starved into visible clearing cliffs.
const GRASS_VERGE_MAX_PRIORITY_RATIO: f64 = 1.5;

fn verge_priority_blend_weight(road_dist_m: f32) -> f64 {
    if road_dist_m <= GRASS_VERGE_PROTECT_ROAD_DIST_M {
        1.0
    } else if road_dist_m >= GRASS_VERGE_RAMP_END_ROAD_DIST_M || !road_dist_m.is_finite() {
        0.0
    } else {
        let t = f64::from(
            (road_dist_m - GRASS_VERGE_PROTECT_ROAD_DIST_M)
                / (GRASS_VERGE_RAMP_END_ROAD_DIST_M - GRASS_VERGE_PROTECT_ROAD_DIST_M),
        );
        1.0 - t * t * (3.0 - 2.0 * t)
    }
}

fn solve_tier0_capped_scales(
    tier0_alloc: f64,
    verge_expected: f64,
    non_verge_expected: f64,
) -> (f64, f64) {
    let verge_scale = (tier0_alloc / verge_expected).clamp(0.0, 1.0);
    let non_verge_scale =
        ((tier0_alloc - verge_expected * verge_scale) / non_verge_expected).clamp(0.0, 1.0);
    if verge_scale <= GRASS_VERGE_MAX_PRIORITY_RATIO * non_verge_scale {
        return (verge_scale, non_verge_scale);
    }
    let denom = GRASS_VERGE_MAX_PRIORITY_RATIO * verge_expected + non_verge_expected;
    let capped_non_verge = (tier0_alloc / denom).clamp(0.0, 1.0);
    let capped_verge = (GRASS_VERGE_MAX_PRIORITY_RATIO * capped_non_verge).clamp(0.0, 1.0);
    (capped_verge, capped_non_verge)
}

/// Distance-priority tier for grass budget allocation:
/// - `0`: `route_dist_m <= 25 m` or `road_dist_m <= 15 m` (highest priority, retain 100% first)
/// - `1`: `25 < route_dist_m <= 50 m`
/// - `2`: `50 < route_dist_m <= 80 m`
/// - `3`: `route_dist_m > 80 m` (distant overlook flats/hillsides up to `380 m`, thinned first)
#[must_use]
pub fn grass_priority_tier(route_dist_m: f32, road_dist_m: f32) -> usize {
    if route_dist_m <= GRASS_PRIORITY_ROUTE_DIST_M || road_dist_m <= GRASS_PRIORITY_ROAD_DIST_M {
        0
    } else if route_dist_m <= SPLAT_GRASS_FADE_DIST_M {
        1
    } else if route_dist_m <= SPLAT_GRASS_TIER2_MAX_DIST_M {
        2
    } else {
        3
    }
}

/// Target percentage budget shares across distance tiers `[0, 1, 2, 3]` when saturated
/// (sums to `100%`). Reserves `16%` for Tier 3 overlooks so distant meadows stay vegetated.
const GRASS_TIER_WEIGHTS_PCT: [usize; 4] = [38, 26, 20, 16];
/// Minimum scale identifying boosted Tier-3 splat grass over un-boosted `.PWS` grass (`<= 1.6`).
const TIER3_BOOSTED_MIN_SCALE: f64 = 1.65;
/// Subsampling step (cm) for the coarse `> SPLAT_GRASS_MAX_DIST_M` route-band check.
const COARSE_ROUTE_STEP_CM: f64 = 2_500.0;
const COARSE_ROUTE_CELL_CM: f64 = 20_000.0;

fn allocate_tier_budgets(expected: [f64; 4], max_total: f64) -> [f32; 4] {
    let cap = max_total.max(0.0);
    let total_expected: f64 = expected.iter().map(|v| v.max(0.0)).sum();
    if total_expected <= cap {
        return [1.0; 4];
    }
    let mut alloc = [0.0_f64; 4];
    let mut remaining = cap;
    for tier in 0..4 {
        let exp = expected[tier].max(0.0);
        let share = cap * (GRASS_TIER_WEIGHTS_PCT[tier] as f64 / 100.0);
        let reserved = exp.min(share).min(remaining);
        alloc[tier] = reserved;
        remaining -= reserved;
    }
    for tier in 0..4 {
        if remaining <= 0.0 {
            break;
        }
        let exp = expected[tier].max(0.0);
        let slack = (exp - alloc[tier]).max(0.0);
        let add = slack.min(remaining);
        alloc[tier] += add;
        remaining -= add;
    }
    let mut scales = [1.0_f32; 4];
    for tier in 0..4 {
        let exp = expected[tier].max(0.0);
        if exp > 0.0 {
            scales[tier] = (alloc[tier] / exp).clamp(0.0, 1.0) as f32;
        }
    }
    scales
}

pub(crate) fn allocate_tier_caps(counts: [usize; 4], max_total: usize) -> [usize; 4] {
    let total: usize = counts.iter().copied().fold(0usize, usize::saturating_add);
    if total <= max_total {
        return counts;
    }
    let mut caps = [0usize; 4];
    let mut remaining = max_total;
    for tier in 0..4 {
        let target = ((max_total as u128) * (GRASS_TIER_WEIGHTS_PCT[tier] as u128) / 100) as usize;
        let reserved = counts[tier].min(target).min(remaining);
        caps[tier] = reserved;
        remaining -= reserved;
    }
    for tier in 0..4 {
        if remaining == 0 {
            break;
        }
        let slack = counts[tier] - caps[tier];
        let add = slack.min(remaining);
        caps[tier] += add;
        remaining -= add;
    }
    caps
}

/// Deterministically thin grass-only instances (leaving trees, shrubs, groundcover extras, and
/// native flora untouched) down to at most `max_total` using exact Bresenham uniform spacing.
/// Returns the number of dropped grass instances (`0` when already within budget).
///
/// Prefer [`cap_total_grass_instances_prioritized`] when route and road clearance fields are
/// available so roadside grass (`0–25 m` route / `0–15 m` road) keeps 100% density.
pub fn cap_total_grass_instances(instances: &mut Vec<FoliageInstance>, max_total: usize) -> usize {
    let grass_total = instances.iter().filter(|i| i.is_grass_species()).count();
    if grass_total <= max_total {
        return 0;
    }
    let total_u64 = grass_total as u64;
    let cap_u64 = max_total as u64;
    let mut grass_seen = 0u64;
    let mut dropped = 0usize;
    instances.retain(|inst| {
        if !inst.is_grass_species() {
            return true;
        }
        let prev = (grass_seen * cap_u64) / total_u64;
        grass_seen += 1;
        let next = (grass_seen * cap_u64) / total_u64;
        if next > prev {
            true
        } else {
            dropped += 1;
            false
        }
    });
    dropped
}

fn build_coarse_route_index(route_ue_cm: &[[f64; 3]]) -> RouteBandIndex {
    let mut subsampled: Vec<[f64; 3]> = Vec::new();
    let step_sq = COARSE_ROUTE_STEP_CM * COARSE_ROUTE_STEP_CM;
    for p in route_ue_cm {
        let keep = subsampled.last().is_none_or(|prev| {
            let dx = p[0] - prev[0];
            let dy = p[1] - prev[1];
            dx * dx + dy * dy >= step_sq
        });
        if keep {
            subsampled.push(*p);
        }
    }
    if let Some(last) = route_ue_cm.last()
        && subsampled.last() != Some(last)
    {
        subsampled.push(*last);
    }
    RouteBandIndex::new(&subsampled, COARSE_ROUTE_CELL_CM)
}

/// Bucket indices for [`cap_total_grass_instances_prioritized`]:
/// `0` = immediate roadside verge (`road_d <= 6.0 m`, protected ahead of all other tiers),
/// `1` = remaining Tier 0 (`route_d <= 25 m` or `6.0 < road_d <= 15 m`),
/// `2..=3` = Tiers `1..=2`, `4` = boosted non-fading Tier 3 (`80..380 m`),
/// `5` = un-boosted `.PWS` / fading Tier 3 (`80..380 m`), `6` = beyond `380 m` (dropped first).
const GRASS_CAP_BUCKETS: usize = 7;

fn allocate_grass_cap_buckets(
    counts: [usize; GRASS_CAP_BUCKETS],
    max_total: usize,
    prioritize_verge: bool,
) -> [usize; GRASS_CAP_BUCKETS] {
    if !prioritize_verge {
        let t0_total = counts[0].saturating_add(counts[1]);
        let tier_counts = [
            t0_total,
            counts[2],
            counts[3],
            counts[4].saturating_add(counts[5]),
        ];
        let tier_caps = allocate_tier_caps(tier_counts, max_total);
        let t0_cap = tier_caps[0];
        let (keep_verge, keep_t0_rest) = if t0_total == 0 {
            (0, 0)
        } else if t0_cap >= t0_total {
            (counts[0], counts[1])
        } else {
            let mut kv = ((counts[0] as u128 * t0_cap as u128) / t0_total as u128) as usize;
            kv = kv.min(counts[0]).min(t0_cap);
            let kr = t0_cap.saturating_sub(kv).min(counts[1]);
            kv = t0_cap.saturating_sub(kr).min(counts[0]);
            (kv, kr)
        };
        let keep_3a = counts[4].min(tier_caps[3]);
        let keep_3b = counts[5].min(tier_caps[3] - keep_3a);
        let used = keep_verge + keep_t0_rest + tier_caps[1] + tier_caps[2] + keep_3a + keep_3b;
        let keep_beyond = counts[6].min(max_total.saturating_sub(used));
        return [
            keep_verge,
            keep_t0_rest,
            tier_caps[1],
            tier_caps[2],
            keep_3a,
            keep_3b,
            keep_beyond,
        ];
    }
    let mut keep_verge = counts[0].min(max_total);
    let remaining_cap = max_total.saturating_sub(keep_verge);
    let tier_counts = [
        counts[1],
        counts[2],
        counts[3],
        counts[4].saturating_add(counts[5]),
    ];
    let tier_caps = allocate_tier_caps(tier_counts, remaining_cap);
    let mut keep_t0_rest = tier_caps[0];
    if counts[0] > 0 && counts[1] > 0 {
        let v = counts[0] as f64;
        let n = counts[1] as f64;
        let r_verge = keep_verge as f64 / v;
        let r_rest = keep_t0_rest as f64 / n;
        if r_verge > GRASS_VERGE_MAX_PRIORITY_RATIO * r_rest {
            let t0_budget = keep_verge + keep_t0_rest;
            let (new_v, _) = solve_tier0_capped_scales(t0_budget as f64, v, n);
            let mut next_verge = ((v * new_v).floor() as usize).min(counts[0]);
            let next_rest = t0_budget.saturating_sub(next_verge).min(counts[1]);
            next_verge = t0_budget.saturating_sub(next_rest).min(counts[0]);
            keep_verge = next_verge;
            keep_t0_rest = next_rest;
        }
    }
    let keep_3a = counts[4].min(tier_caps[3]);
    let keep_3b = counts[5].min(tier_caps[3] - keep_3a);
    let used = keep_verge + keep_t0_rest + tier_caps[1] + tier_caps[2] + keep_3a + keep_3b;
    let keep_beyond = counts[6].min(max_total.saturating_sub(used));
    [
        keep_verge,
        keep_t0_rest,
        tier_caps[1],
        tier_caps[2],
        keep_3a,
        keep_3b,
        keep_beyond,
    ]
}

fn classify_grass_cap_bucket(
    inst: &FoliageInstance,
    route_idx: &RouteBandIndex,
    coarse_route_idx: &RouteBandIndex,
    road_clearance: Option<&RoadClearanceField>,
    shift_m: [f32; 3],
) -> usize {
    let road_d = sample_road_clearance_for_ue_cm(inst.position_cm, shift_m, road_clearance)
        .unwrap_or(f32::INFINITY);
    if road_d <= GRASS_VERGE_PROTECT_ROAD_DIST_M {
        return 0;
    }
    if road_d <= GRASS_PRIORITY_ROAD_DIST_M {
        return 1;
    }
    let route_d = route_idx
        .nearest_dist_cm(
            inst.position_cm,
            f64::from(SPLAT_GRASS_TIER2_MAX_DIST_M) * 100.0,
        )
        .map_or(f32::INFINITY, |d| (d * 0.01) as f32);
    let tier = grass_priority_tier(route_d, road_d);
    if tier < 3 {
        return tier + 1;
    }
    let within_overlook = route_idx.buckets.is_empty()
        || coarse_route_idx.within(inst.position_cm, f64::from(SPLAT_GRASS_MAX_DIST_M) * 100.0);
    if !within_overlook {
        6
    } else if is_tier3_non_fading_grass_species(&inst.species)
        && inst.scale >= TIER3_BOOSTED_MIN_SCALE
    {
        4
    } else {
        5
    }
}

/// Roadside-first distance-prioritized grass budget cap: protects immediate roadside verge grass
/// (`road_d <= 6.0 m`) first, then retains weighted shares across remaining `0–25 m` (or
/// `<= 15 m` from any road), `25–50 m`, `50–80 m`, and `80–380 m` overlooks. Inside `80–380 m`,
/// boosted non-fading overlook clumps take priority over tiny un-boosted `.PWS` grass; instances
/// beyond `380 m` are dropped first when over budget. Non-grass instances are always preserved.
/// Returns the number of dropped grass instances.
pub fn cap_total_grass_instances_prioritized(
    instances: &mut Vec<FoliageInstance>,
    max_total: usize,
    route_ue_cm: &[[f64; 3]],
    road_clearance: Option<&RoadClearanceField>,
    shift_m: [f32; 3],
) -> usize {
    cap_total_grass_instances_prioritized_with_verge(
        instances,
        max_total,
        route_ue_cm,
        road_clearance,
        shift_m,
        true,
    )
}

/// Variant of [`cap_total_grass_instances_prioritized`] controlling whether the `1.5×` Tier-0
/// roadside verge split (`road_d <= 6.0 m`) is active. When `prioritize_verge` is `false`, all
/// Tier-0 cells share one uniform retention ratio so open meadows stay unbroken under budget caps.
pub fn cap_total_grass_instances_prioritized_with_verge(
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
    if route_ue_cm.is_empty() && road_clearance.is_none_or(|f| !f.has_road) {
        return cap_total_grass_instances(instances, max_total);
    }
    let route_idx = RouteBandIndex::new(route_ue_cm, 4_000.0);
    let coarse_route_idx = build_coarse_route_index(route_ue_cm);
    let mut buckets = vec![5u8; instances.len()];
    let mut counts = [0usize; GRASS_CAP_BUCKETS];
    for (idx, inst) in instances.iter().enumerate() {
        if !inst.is_grass_species() {
            continue;
        }
        let b =
            classify_grass_cap_bucket(inst, &route_idx, &coarse_route_idx, road_clearance, shift_m);
        buckets[idx] = b as u8;
        counts[b] += 1;
    }
    let caps = allocate_grass_cap_buckets(counts, max_total, prioritize_verge);
    let mut seen = [0u64; GRASS_CAP_BUCKETS];
    let mut dropped = 0usize;
    let mut cursor = 0usize;
    instances.retain(|inst| {
        let idx = cursor;
        cursor += 1;
        if !inst.is_grass_species() {
            return true;
        }
        let b = buckets[idx] as usize;
        let total_u64 = counts[b] as u64;
        let cap_u64 = caps[b] as u64;
        if cap_u64 >= total_u64 {
            return true;
        }
        if cap_u64 == 0 {
            dropped += 1;
            return false;
        }
        let prev = (seen[b] * cap_u64) / total_u64;
        seen[b] += 1;
        let next = (seen[b] * cap_u64) / total_u64;
        if next > prev {
            true
        } else {
            dropped += 1;
            false
        }
    });
    dropped
}

/// Practical dense grass instance budget per stage (post-clearance target stays within 400k–750k).
pub const SPLAT_GRASS_BUDGET: usize = 950_000;
/// Separate budget for procedural non-grass groundcover (`gc_willow`, `gc_broom`, `gc_stone`,
/// `gc_rock`) so ~70k shrubs/stones/rocks never starve or clip the grass budget.
pub const SPLAT_GROUNDCOVER_EXTRAS_BUDGET: usize = 250_000;
/// Legacy `wr_groundcover.py` road-edge stone & rock scatter parameters (per m² / meters).
pub const STONE_EDGE_DENSITY: f32 = 1.6;
pub const STONE_DECAY_M: f32 = 1.2;
pub const STONE_BASE_DENSITY: f32 = 0.012;
pub const STONE_MAX_ROUTE_M: f32 = 20.0;
pub const ROCK_BAND_MIN_M: f32 = 1.5;
pub const ROCK_BAND_MAX_M: f32 = 8.0;
pub const ROCK_BAND_DENSITY: f32 = 0.02;
pub const ROCK_BASE_DENSITY: f32 = 0.003;
/// Far-forest impostor cell size (m), ramp distances (m), and instance budget.
pub const FAR_FOREST_CELL_M: f32 = 4.0;
pub const FAR_FOREST_START_M: f32 = 150.0;
pub const FAR_FOREST_FULL_M: f32 = 350.0;
pub const FAR_FOREST_MAX_INSTANCES: usize = 28_000;

/// Weighted WRCG terrain layer class mirrored from `_internal/wr_groundcover.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroundcoverClass {
    Grass,
    Dry,
    GravelGrass,
    Forest,
    Bare,
    Blocked,
}

impl GroundcoverClass {
    #[must_use]
    pub const fn weight_index(self) -> Option<usize> {
        match self {
            Self::Grass => Some(0),
            Self::Dry => Some(1),
            Self::GravelGrass => Some(2),
            Self::Forest => Some(3),
            Self::Bare => Some(4),
            Self::Blocked => None,
        }
    }
}

fn has_any(lower: &str, tokens: &[&str]) -> bool {
    tokens.iter().any(|t| lower.contains(t))
}

/// Classify a WRCG terrain layer name using the Python groundcover table + keyword fallbacks.
#[must_use]
pub fn classify_terrain_layer(name: &str) -> GroundcoverClass {
    let lower = name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "grass" => GroundcoverClass::Grass,
        "grass_dry" | "grass_yellow" => GroundcoverClass::Dry,
        "gravel_grass" | "gravel_dry_grass" => GroundcoverClass::GravelGrass,
        "gravel_forest" => GroundcoverClass::Forest,
        "scarp" | "scarp_2" | "rock_1" | "dry_mud" | "dry_mud_2" | "limestone" => {
            GroundcoverClass::Bare
        }
        "gravel" | "tarmac" => GroundcoverClass::Blocked,
        _ => classify_layer_keywords(&lower),
    }
}

const CROP_FIELD_SUBSTRINGS: &[&str] = &[
    "wheat",
    "crop",
    "crops",
    "stubble",
    "barley",
    "plow",
    "furrow",
    "oatfield",
    "cornfield",
];
const CROP_FIELD_WORD_TOKENS: &[&str] = &["oat", "oats", "corn"];

pub(crate) fn is_crop_field_layer(lower: &str) -> bool {
    has_any(lower, CROP_FIELD_SUBSTRINGS)
        || lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| CROP_FIELD_WORD_TOKENS.contains(&tok))
}

fn classify_layer_keywords(lower: &str) -> GroundcoverClass {
    if is_crop_field_layer(lower)
        || has_any(
            lower,
            &[
                "tarmac", "asphalt", "road", "pave", "concrete", "kerb", "snow", "ice", "water",
                "river", "lake",
            ],
        )
    {
        GroundcoverClass::Blocked
    } else if has_any(lower, &["forest", "wood", "leaves", "needle"]) {
        GroundcoverClass::Forest
    } else if lower.contains("gravel") && lower.contains("grass") {
        GroundcoverClass::GravelGrass
    } else if has_any(lower, &["dry", "yellow", "straw", "burnt"]) {
        GroundcoverClass::Dry
    } else if has_any(lower, &["grass", "meadow", "moss", "green", "field"]) {
        GroundcoverClass::Grass
    } else {
        GroundcoverClass::Bare
    }
}

fn is_arid_hillside_soil(lower: &str) -> bool {
    !has_any(
        lower,
        &[
            "tarmac", "asphalt", "road", "pave", "concrete", "kerb", "snow", "ice", "water",
            "river", "lake",
        ],
    ) && has_any(lower, &["scarp", "soil", "rock"])
}

/// Classify a WRCG terrain layer name for `region`, treating arid hillside soil/scarp layers
/// (`Gravel_Scarp`, `orange_soil`, `Rocky_soil`, `Layer_Rock_1`) as `Dry` scrub slopes instead of
/// `Bare` so desert hillsides retain realistic shrub and tree cover.
#[must_use]
pub fn classify_terrain_layer_for_region(name: &str, region: FoliageRegion) -> GroundcoverClass {
    let base = classify_terrain_layer(name);
    if matches!(region, FoliageRegion::AridDesert | FoliageRegion::Savanna)
        && base == GroundcoverClass::Bare
        && is_arid_hillside_soil(&name.trim().to_ascii_lowercase())
    {
        return GroundcoverClass::Dry;
    }
    base
}

/// Far-forest trees per hectare for a layer name (matching `FAR_DENSITY_HA` in
/// `wr_groundcover.py`, falling back by layer class).
#[must_use]
pub fn far_forest_density_per_ha(name: &str) -> f32 {
    let lower = name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "gravel_forest" => 260.0,
        "grass" => 90.0,
        "grass_dry" | "gravel_grass" | "gravel_dry_grass" => 75.0,
        "grass_yellow" => 60.0,
        "scarp" | "scarp_2" => 25.0,
        "rock_1" | "limestone" => 15.0,
        "dry_mud" | "dry_mud_2" => 10.0,
        "gravel" | "tarmac" => 0.0,
        _ => match classify_terrain_layer(name) {
            GroundcoverClass::Forest => 260.0,
            GroundcoverClass::Grass => 90.0,
            GroundcoverClass::Dry => 75.0,
            GroundcoverClass::GravelGrass => 60.0,
            GroundcoverClass::Bare => 12.0,
            GroundcoverClass::Blocked => 0.0,
        },
    }
}

/// Region-aware far-forest density (trees/ha), giving arid hillside scarp/soil/rock layers
/// realistic scrub-woodland density instead of the `12.0` `Bare` fallback.
#[must_use]
pub fn far_forest_density_per_ha_for_region(name: &str, region: FoliageRegion) -> f32 {
    let lower = name.trim().to_ascii_lowercase();
    if matches!(region, FoliageRegion::AridDesert | FoliageRegion::Savanna)
        && classify_terrain_layer(name) == GroundcoverClass::Bare
        && is_arid_hillside_soil(&lower)
    {
        return if has_any(&lower, &["scarp", "soil"]) {
            28.0
        } else {
            15.0
        };
    }
    far_forest_density_per_ha(name)
}

/// Bitflags derived from WRCG terrain layer names controlling stone/rock exclusion and
/// bare-verge shrub scatter (mirrors `_internal/wr_groundcover.py` `NO_STONES` and `VERGE_LAYER`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GroundcoverLayerFlags(u8);

impl GroundcoverLayerFlags {
    pub const STONY: u8 = 1 << 0;
    pub const BARE_VERGE: u8 = 1 << 1;
    pub const ROCKY: u8 = 1 << 2;
    pub const SCARP: u8 = 1 << 3;

    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    #[must_use]
    pub const fn allows_stones(self) -> bool {
        (self.0 & Self::STONY) != 0
    }

    #[must_use]
    pub const fn is_bare_verge(self) -> bool {
        (self.0 & Self::BARE_VERGE) != 0
    }

    #[must_use]
    pub const fn is_rocky(self) -> bool {
        (self.0 & Self::ROCKY) != 0
    }

    #[must_use]
    pub const fn is_scarp(self) -> bool {
        (self.0 & Self::SCARP) != 0
    }
}

const NO_STONES_TOKENS: &[&str] = &[
    "tarmac", "asphalt", "pave", "concrete", "kerb", "snow", "ice", "water", "river", "lake",
    "wheat", "crop", "crops", "stubble", "barley", "plow", "furrow",
];
const VERGE_LAYER_TOKENS: &[&str] = &[
    "gravel", "dirt", "mud", "sand", "soil", "ground", "scarp", "rock", "lime",
];
const ROCKY_LAYER_TOKENS: &[&str] = &["rock", "cliff", "boulder"];

/// Compute stone/rock, bare-verge, rocky-layer, and scarp scatter flags for a WRCG terrain layer name.
#[must_use]
pub fn classify_layer_flags(name: &str) -> GroundcoverLayerFlags {
    let lower = name.trim().to_ascii_lowercase();
    if is_crop_field_layer(&lower) || has_any(&lower, NO_STONES_TOKENS) {
        return GroundcoverLayerFlags::empty();
    }
    let mut bits = GroundcoverLayerFlags::STONY;
    if classify_terrain_layer(name) == GroundcoverClass::Blocked
        && has_any(&lower, VERGE_LAYER_TOKENS)
    {
        bits |= GroundcoverLayerFlags::BARE_VERGE;
    }
    if has_any(&lower, ROCKY_LAYER_TOKENS) {
        bits |= GroundcoverLayerFlags::ROCKY;
    }
    if lower.contains("scarp") {
        bits |= GroundcoverLayerFlags::SCARP;
    }
    GroundcoverLayerFlags::from_bits(bits)
}

/// Per-cell terrain layer class + far-forest density grid built from `ExtractedTerrain`.
#[derive(Debug, Clone)]
pub struct TerrainLayerGrid {
    pub origin_m: [f32; 2],
    pub cell_m: f32,
    pub width: usize,
    pub height: usize,
    pub classes: Vec<GroundcoverClass>,
    pub flags: Vec<GroundcoverLayerFlags>,
    pub far_density_ha: Vec<f32>,
    pub holes: Vec<bool>,
}

impl TerrainLayerGrid {
    /// Build from the 2 m composite terrain mesh using default (non-arid) layer classification.
    #[must_use]
    pub fn from_extracted_terrain(terrain: &ExtractedTerrain, layers: &[PlmTerrainLayer]) -> Self {
        Self::from_extracted_terrain_for_region(terrain, layers, FoliageRegion::CentralEurope)
    }

    /// Build from the 2 m composite terrain mesh with biome-aware layer class and far-forest
    /// densities (`AridDesert`/`Savanna` populate `Gravel_Scarp`, `orange_soil`, `Rocky_soil`).
    #[must_use]
    pub fn from_extracted_terrain_for_region(
        terrain: &ExtractedTerrain,
        layers: &[PlmTerrainLayer],
        region: FoliageRegion,
    ) -> Self {
        let [wx0, wy0, wsize] = terrain.mesh_window_m;
        let cell_m = terrain.mesh_cell_m.max(0.5);
        let width = (wsize / cell_m).round().max(0.0) as usize;
        let height = width;
        let mut layer_classes = vec![GroundcoverClass::Bare; 256];
        let mut layer_flags =
            vec![GroundcoverLayerFlags::from_bits(GroundcoverLayerFlags::STONY); 256];
        let mut layer_far = vec![12.0f32; 256];
        for layer in layers {
            let idx = layer.index as usize;
            if idx < 256 {
                layer_classes[idx] = classify_terrain_layer_for_region(&layer.name, region);
                layer_flags[idx] = classify_layer_flags(&layer.name);
                layer_far[idx] = far_forest_density_per_ha_for_region(&layer.name, region);
            }
        }
        let cells = width.saturating_mul(height);
        let mut classes = Vec::with_capacity(cells);
        let mut flags = Vec::with_capacity(cells);
        let mut far_density_ha = Vec::with_capacity(cells);
        let mut holes = Vec::with_capacity(cells);
        for idx in 0..cells {
            let raw = terrain.tri_layers.get(idx * 2).copied().unwrap_or(0);
            let li = (raw & 0x7F) as usize;
            classes.push(
                layer_classes
                    .get(li)
                    .copied()
                    .unwrap_or(GroundcoverClass::Bare),
            );
            flags.push(
                layer_flags
                    .get(li)
                    .copied()
                    .unwrap_or(GroundcoverLayerFlags::empty()),
            );
            far_density_ha.push(layer_far.get(li).copied().unwrap_or(12.0));
            holes.push((raw & 0x80) != 0);
        }
        Self {
            origin_m: [wx0, wy0],
            cell_m,
            width,
            height,
            classes,
            flags,
            far_density_ha,
            holes,
        }
    }

    fn index_at(&self, x_m: f32, y_m: f32) -> Option<usize> {
        let gx = ((x_m - self.origin_m[0]) / self.cell_m).floor() as isize;
        let gy = ((y_m - self.origin_m[1]) / self.cell_m).floor() as isize;
        if gx < 0 || gy < 0 || gx as usize >= self.width || gy as usize >= self.height {
            return None;
        }
        Some(gy as usize * self.width + gx as usize)
    }

    /// Layer class at WRCG `(x_m, y_m)` (`Blocked` outside terrain or on holes).
    #[must_use]
    pub fn class_at(&self, x_m: f32, y_m: f32) -> GroundcoverClass {
        match self.index_at(x_m, y_m) {
            Some(idx) if !self.holes[idx] => self.classes[idx],
            _ => GroundcoverClass::Blocked,
        }
    }

    /// Layer scatter flags at WRCG `(x_m, y_m)` (empty outside terrain or on holes).
    #[must_use]
    pub fn flags_at(&self, x_m: f32, y_m: f32) -> GroundcoverLayerFlags {
        match self.index_at(x_m, y_m) {
            Some(idx) if !self.holes[idx] => self.flags[idx],
            _ => GroundcoverLayerFlags::empty(),
        }
    }
}

/// Compute grass route-distance density falloff: full to 25 m, 35% at 50 m, 16% at 80 m, zero at 380 m.
#[must_use]
pub fn splat_grass_fade(route_dist_m: f32) -> f32 {
    if !route_dist_m.is_finite() || route_dist_m > SPLAT_GRASS_MAX_DIST_M {
        0.0
    } else if route_dist_m <= SPLAT_GRASS_FULL_DIST_M {
        1.0
    } else if route_dist_m <= SPLAT_GRASS_FADE_DIST_M {
        let t = (route_dist_m - SPLAT_GRASS_FULL_DIST_M)
            / (SPLAT_GRASS_FADE_DIST_M - SPLAT_GRASS_FULL_DIST_M);
        1.0 - (1.0 - SPLAT_GRASS_FAR_SHARE) * t
    } else if route_dist_m <= SPLAT_GRASS_TIER2_MAX_DIST_M {
        let t = (route_dist_m - SPLAT_GRASS_FADE_DIST_M)
            / (SPLAT_GRASS_TIER2_MAX_DIST_M - SPLAT_GRASS_FADE_DIST_M);
        SPLAT_GRASS_FAR_SHARE - (SPLAT_GRASS_FAR_SHARE - SPLAT_GRASS_OVERLOOK_SHARE) * t
    } else {
        let t = ((SPLAT_GRASS_MAX_DIST_M - route_dist_m)
            / (SPLAT_GRASS_MAX_DIST_M - SPLAT_GRASS_TIER2_MAX_DIST_M))
            .clamp(0.0, 1.0);
        // Concave taper preserves visible density across 200..350 m overlooks while hitting 0 at 380 m.
        SPLAT_GRASS_OVERLOOK_SHARE * t.powf(0.65)
    }
}

/// Roadside verge density multiplier: `1 + 2.5 * exp(-d / 2.5)` (x3.5 at the asphalt edge).
#[must_use]
pub fn splat_grass_verge_boost(road_dist_m: f32) -> f32 {
    1.0 + SPLAT_GRASS_VERGE_GAIN * (-road_dist_m.max(0.0) / SPLAT_GRASS_VERGE_DECAY_M).exp()
}

/// Spatial inputs for dense splat-driven 3D grass placement on a fine grid.
pub struct SplatGrassGrid<'a> {
    pub origin_m: [f32; 2],
    pub cell_m: f32,
    pub width: usize,
    pub height: usize,
    pub route_dist_m: &'a [f32],
    pub road_dist_m: &'a [f32],
    pub layer_classes: &'a [GroundcoverClass],
    /// Optional per-cell layer flags (`NO_STONES` / `BARE_VERGE`); when `None`, falls back to
    /// allowing stones on non-`Blocked` classes without bare-verge shrub boost.
    pub layer_flags: Option<&'a [GroundcoverLayerFlags]>,
    pub heights_m: &'a [f32],
    pub has_road_collision: bool,
    /// 0.5 m road-footprint clearance sampled at the actual final jittered root position.
    pub road_clearance: Option<&'a RoadClearanceField>,
    /// Solid prop OBBs (WRCG meters) used to keep procedural shrubs/stones/rocks out of walls.
    pub prop_obstacles: &'a [PropObstacleObb],
    /// Extra stone/rock-only exclusion OBBs (e.g. `ClothFenceIr` safety netting segments) so
    /// boulders never clip through fences while grass still grows flush to the fence base.
    pub rock_obstacles: &'a [PropObstacleObb],
    pub surface_sampler: Option<&'a TerrainSurfaceSampler>,
    pub shift_m: [f32; 3],
    pub budget: usize,
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[inline]
fn hash_unit(seed: u32) -> f32 {
    hash_u32(seed) as f32 / u32::MAX as f32
}

#[inline]
fn class_gets_verge_boost(class: GroundcoverClass) -> bool {
    matches!(
        class,
        GroundcoverClass::Grass
            | GroundcoverClass::Dry
            | GroundcoverClass::GravelGrass
            | GroundcoverClass::Forest
    )
}

/// Maximum road distance (m) where `GroundcoverClass::Bare` dirt/gravel verges receive
/// region-specific roadside grass boost (golden straw on Mediterranean, lush green on
/// `TemperateRainforest`).
const BARE_VERGE_BOOST_DIST_M: f32 = 4.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BareVergeBoost {
    None,
    DryMed,
    Rainforest,
}

#[inline]
fn splat_base_weight(
    def: &GroundcoverSpeciesDef,
    ci: usize,
    class: GroundcoverClass,
    edge: f32,
    bare_verge: BareVergeBoost,
) -> f32 {
    let mut base = def.weights[ci];
    // Gently dial back dark clump/field tufts right on dry Mediterranean gravel verges while
    // leaving Grass/Dry/Forest hillsides untouched.
    if bare_verge == BareVergeBoost::DryMed
        && class == GroundcoverClass::GravelGrass
        && edge > 0.0
        && matches!(def.id, "gc_clump" | "gc_field")
    {
        base *= (1.0 - 0.6 * edge).clamp(0.0, 1.0);
    }
    // Only short grass species receive a vegetated-verge boost (never tall reed species). On dry
    // Mediterranean stages, immediate Bare gravel/dirt edges (<= 4 m) receive golden straw and
    // drygrass05 tufts; on TemperateRainforest (NZ), immediate Bare verges next to tarmac receive
    // a modest 0.15/m² split across olive-green species so grey gravel blotches soften cleanly.
    let is_veg_verge = class_gets_verge_boost(class) && def.height_m <= 0.40;
    if is_veg_verge {
        base += def.verge_weight * edge;
    } else if class == GroundcoverClass::Bare && edge > 0.0 {
        match bare_verge {
            BareVergeBoost::DryMed if matches!(def.id, "gc_straw" | "short_drygrass05") => {
                base += def.verge_weight * edge;
            }
            BareVergeBoost::Rainforest => {
                let extra = match def.id {
                    "short_greengrass03" => 0.06,
                    "short_wildgrass02" => 0.05,
                    "short_wildgrass03" => 0.04,
                    _ => 0.0,
                };
                base += extra * edge;
            }
            BareVergeBoost::None | BareVergeBoost::DryMed => {}
        }
    }
    base
}

#[inline]
fn bare_verge_factor(
    road_dist_m: f32,
    cls: GroundcoverClass,
    bare_verge: BareVergeBoost,
) -> (f32, f32) {
    if bare_verge == BareVergeBoost::None
        || cls != GroundcoverClass::Bare
        || !road_dist_m.is_finite()
        || road_dist_m > BARE_VERGE_BOOST_DIST_M
    {
        return (1.0, 0.0);
    }
    let falloff = (1.0 - road_dist_m.max(0.0) / BARE_VERGE_BOOST_DIST_M).clamp(0.0, 1.0);
    let boost = if bare_verge == BareVergeBoost::DryMed {
        1.0 + (splat_grass_verge_boost(road_dist_m) - 1.0) * falloff
    } else {
        1.0
    };
    (boost, falloff)
}

fn cell_non_med_verge_suppress_m(
    grid: &SplatGrassGrid<'_>,
    gx: usize,
    gy: usize,
    road_dist_m: f32,
    base_suppress_m: Option<f32>,
) -> Option<f32> {
    let cutoff = base_suppress_m?;
    if !road_dist_m.is_finite() || road_dist_m >= cutoff {
        return None;
    }
    let cx = grid.origin_m[0] + (gx as f32 + 0.5) * grid.cell_m;
    let cy = grid.origin_m[1] + (gy as f32 + 0.5) * grid.cell_m;
    let fallback_z = grid.heights_m[gy * grid.width + gx];
    let ground_z = grid
        .surface_sampler
        .and_then(|s| s.sample_z_and_normal(cx, cy))
        .map_or(fallback_z, |(z, _)| z);
    is_at_gravel_shoulder_elevation(grid.road_clearance, cx, cy, ground_z).then_some(cutoff)
}

fn build_splat_factors(
    grid: &SplatGrassGrid<'_>,
    classes: &[GroundcoverClass],
    bare_verge: BareVergeBoost,
    non_med_verge_suppress_m: Option<f32>,
) -> (Vec<f32>, Vec<f32>) {
    let cells = grid.width * grid.height;
    let mut factor = vec![0.0f32; cells];
    let mut edge = vec![0.0f32; cells];
    for idx in 0..cells {
        let fade = splat_grass_fade(grid.route_dist_m[idx]);
        if fade <= 0.0 {
            continue;
        }
        let road_d = grid.road_dist_m[idx];
        let cls = classes[idx];
        let suppress_edge = cell_non_med_verge_suppress_m(
            grid,
            idx % grid.width,
            idx / grid.width,
            road_d,
            non_med_verge_suppress_m,
        )
        .is_some();
        let veg = class_gets_verge_boost(cls);
        let (boost, bare_edge) = if suppress_edge {
            (1.0, 0.0)
        } else if veg {
            (splat_grass_verge_boost(road_d), 0.0)
        } else {
            bare_verge_factor(road_d, cls, bare_verge)
        };
        factor[idx] = fade * boost * SPLAT_GRASS_DENSITY_SCALE;
        edge[idx] = if suppress_edge {
            0.0
        } else if veg {
            (1.0 - road_d / 6.0).clamp(0.0, 1.0)
        } else {
            bare_edge
        };
    }
    (factor, edge)
}

const FAR_OVERLOOK_SCALE_MIN: f32 = 2.4;
const FAR_OVERLOOK_SCALE_MAX: f32 = 3.4;
/// Maximum boosted Tier-3 clump height (m) so tall species (`SM_Drygrass06`) broaden without
/// ballooning into bush-sized tufts near `90–140 m`.
const FAR_OVERLOOK_MAX_HEIGHT_M: f32 = 2.2;
const FAR_OVERLOOK_WIDE_WEIGHT_BOOST: f32 = 1.5;
const FAR_OVERLOOK_MEDIUM_WEIGHT_SCALE: f32 = 0.75;
/// Cardinal probe offset (m) for the retaining-wall / cliff-rim drop guard.
const CLIFF_RIM_PROBE_DIST_M: f32 = 1.0;
/// Maximum terrain drop (m) allowed `CLIFF_RIM_PROBE_DIST_M` away from a candidate tuft root;
/// rejects flat-topped retaining-wall crests and sheer cliff lips while preserving slopes `<= 45°`.
const CLIFF_RIM_MAX_DROP_M: f32 = 1.0;
/// Cardinal probe offset (m) for compact grass tufts (`radius_m <= 0.60 m`) on flat gravel lips
/// (`normal_z >= 0.80`) when `gravel_verge_clearance` is enabled.
const CLIFF_RIM_COMPACT_GRAVEL_PROBE_DIST_M: f32 = 0.55;
/// Maximum terrain drop (m) allowed `CLIFF_RIM_COMPACT_GRAVEL_PROBE_DIST_M` away from a compact
/// tuft root on a flat gravel lip.
const CLIFF_RIM_COMPACT_GRAVEL_MAX_DROP_M: f32 = 0.65;
const CLIFF_RIM_COMPACT_MAX_RADIUS_M: f32 = 0.60;
const CLIFF_RIM_FLAT_MIN_NORMAL_Z: f32 = 0.80;
/// Slope angle (deg) where groundcover normal alignment begins ramping smoothly up.
const GROUNDCOVER_SLOPE_ALIGN_START_DEG: f32 = 18.0;
/// Slope angle (deg) where groundcover normal alignment reaches full [`GROUNDCOVER_SLOPE_ALIGN_WEIGHT`].
const GROUNDCOVER_SLOPE_ALIGN_FULL_DEG: f32 = 35.0;
/// Blend weight tilting grass/scrub up-vectors toward terrain surface normals on steep slopes
/// (keeps geotropic blades largely upright with subtle natural lean).
const GROUNDCOVER_SLOPE_ALIGN_WEIGHT: f32 = 0.18;
/// Maximum tilt angle (deg) away from UE +Z so steep banks never lay groundcover horizontally.
const GROUNDCOVER_MAX_TILT_DEG: f32 = 20.0;
/// Maximum extra slope Z sink (m) for short/medium groundcover (`height_m <= 0.80 m`) so downhill
/// rims stay planted in embankments while the `tuft_height_m * sc * 0.40` clamp protects crowns.
const SHORT_GRASS_MAX_SLOPE_SINK_M: f32 = 0.12;
/// Maximum extra slope Z sink (m) for taller groundcover (`height_m > 0.80 m`, e.g. wide patches).
const TALL_GROUNDCOVER_MAX_SLOPE_SINK_M: f32 = 0.20;

/// Build a row-major UE5 instance matrix for foliage, optionally tilting wide grass/scrub gently
/// toward the WRCG terrain normal and applying a capped downhill Z sink (at most `0.12 m` for
/// tufts with `tuft_height_m <= 0.80 m`, `0.20 m` for taller groundcover, further clamped to
/// `tuft_height_m * sc * 0.40`) so steep banks stay planted without burying grass crowns. Tall
/// trees pass `align_to_normal = false` and remain strictly vertical Z-up with zero extra Z sink.
#[must_use]
pub fn foliage_instance_matrix_on_slope(
    inst: &FoliageInstance,
    terrain_normal_wrcg: Option<[f32; 3]>,
    tuft_radius_m: f32,
    tuft_height_m: f32,
    align_to_normal: bool,
) -> [f64; 16] {
    let (s, c) = inst.yaw_deg.to_radians().sin_cos();
    let sc = inst.scale.clamp(0.2, 5.0);
    let mut z_cm = inst.position_cm[2];
    let (x_axis, y_axis, up) = if align_to_normal
        && let Some(nw) = terrain_normal_wrcg
        && nw[0].is_finite()
        && nw[1].is_finite()
        && nw[2].is_finite()
    {
        // WRCG -> UE5 flips Y.
        let mut n_ue = Vec3::new(nw[0], -nw[1], nw[2]).normalize_or(Vec3::Z);
        if n_ue.z < 0.0 {
            n_ue = -n_ue;
        }
        let slope_rad = n_ue.z.clamp(-1.0, 1.0).acos();
        let slope_deg = slope_rad.to_degrees();
        if slope_deg > GROUNDCOVER_SLOPE_ALIGN_START_DEG {
            let ramp = ((slope_deg - GROUNDCOVER_SLOPE_ALIGN_START_DEG)
                / (GROUNDCOVER_SLOPE_ALIGN_FULL_DEG - GROUNDCOVER_SLOPE_ALIGN_START_DEG))
                .clamp(0.0, 1.0);
            let align_w = GROUNDCOVER_SLOPE_ALIGN_WEIGHT * ramp;
            let max_tilt = GROUNDCOVER_MAX_TILT_DEG.to_radians();
            let clamped_n = if slope_rad > max_tilt {
                let horiz = Vec3::new(n_ue.x, n_ue.y, 0.0).normalize_or(Vec3::X);
                (horiz * max_tilt.sin() + Vec3::Z * max_tilt.cos()).normalize_or(Vec3::Z)
            } else {
                n_ue
            };
            let up = Vec3::Z.lerp(clamped_n, align_w).normalize_or(Vec3::Z);
            let fwd0 = Vec3::new(c as f32, s as f32, 0.0);
            let x_axis = (fwd0 - up * fwd0.dot(up)).normalize_or(Vec3::X);
            let y_axis = up.cross(x_axis).normalize_or(Vec3::Y);
            let radius_est_m = (tuft_radius_m.max(0.0) * sc as f32).min(0.85);
            let sink_cap_m = if tuft_height_m <= 0.80 {
                SHORT_GRASS_MAX_SLOPE_SINK_M
            } else {
                TALL_GROUNDCOVER_MAX_SLOPE_SINK_M
            };
            let max_sink_m = ((tuft_height_m.max(0.05) * sc as f32) * 0.40).min(sink_cap_m);
            let sink_extra_m = (slope_rad.sin() * radius_est_m).min(max_sink_m);
            z_cm -= f64::from(sink_extra_m) * 100.0;
            (x_axis, y_axis, up)
        } else {
            (
                Vec3::new(c as f32, s as f32, 0.0),
                Vec3::new(-s as f32, c as f32, 0.0),
                Vec3::Z,
            )
        }
    } else {
        (
            Vec3::new(c as f32, s as f32, 0.0),
            Vec3::new(-s as f32, c as f32, 0.0),
            Vec3::Z,
        )
    };
    [
        f64::from(x_axis.x) * sc,
        f64::from(x_axis.y) * sc,
        f64::from(x_axis.z) * sc,
        0.0,
        f64::from(y_axis.x) * sc,
        f64::from(y_axis.y) * sc,
        f64::from(y_axis.z) * sc,
        0.0,
        f64::from(up.x) * sc,
        f64::from(up.y) * sc,
        f64::from(up.z) * sc,
        0.0,
        inst.position_cm[0],
        inst.position_cm[1],
        z_cm,
        1.0,
    ]
}

#[derive(Clone, Copy)]
struct SplatWeightOpts {
    roster_has_non_fading_tier3: bool,
    roster_has_far_overlook: bool,
    bare_verge: BareVergeBoost,
}

#[inline]
fn tier_species_weight(
    def: &GroundcoverSpeciesDef,
    ci: usize,
    class: GroundcoverClass,
    edge: f32,
    tier: usize,
    opts: SplatWeightOpts,
) -> f32 {
    if tier == 3 && opts.roster_has_non_fading_tier3 {
        if !is_tier3_non_fading_grass_species(def.id) {
            return 0.0;
        }
        let mult = if def.radius_m >= 0.85 || def.radius_m * def.scale[0] >= 0.85 {
            FAR_OVERLOOK_WIDE_WEIGHT_BOOST
        } else {
            FAR_OVERLOOK_MEDIUM_WEIGHT_SCALE
        };
        return splat_base_weight(def, ci, class, edge, opts.bare_verge) * mult;
    }
    if tier == 3 && opts.roster_has_far_overlook {
        if !is_far_overlook_grass_species(def.id) {
            return 0.0;
        }
        let mult = if def.radius_m >= 0.85 || def.radius_m * def.scale[0] >= 0.85 {
            FAR_OVERLOOK_WIDE_WEIGHT_BOOST
        } else {
            FAR_OVERLOOK_MEDIUM_WEIGHT_SCALE
        };
        return splat_base_weight(def, ci, class, edge, opts.bare_verge) * mult;
    }
    splat_base_weight(def, ci, class, edge, opts.bare_verge)
}

fn sample_grid_height_bilinear(grid: &SplatGrassGrid<'_>, x_m: f32, y_m: f32) -> Option<f32> {
    let (w, h) = (grid.width, grid.height);
    if w == 0 || h == 0 || grid.heights_m.len() < w.saturating_mul(h) {
        return None;
    }
    let max_x = grid.origin_m[0] + w as f32 * grid.cell_m;
    let max_y = grid.origin_m[1] + h as f32 * grid.cell_m;
    if x_m < grid.origin_m[0] || x_m > max_x || y_m < grid.origin_m[1] || y_m > max_y {
        return None;
    }
    let fx = ((x_m - grid.origin_m[0]) / grid.cell_m - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = ((y_m - grid.origin_m[1]) / grid.cell_m - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let h00 = grid.heights_m[y0 * w + x0];
    let h10 = grid.heights_m[y0 * w + x1];
    let h01 = grid.heights_m[y1 * w + x0];
    let h11 = grid.heights_m[y1 * w + x1];
    let top = h00 + (h10 - h00) * tx;
    let bot = h01 + (h11 - h01) * tx;
    Some(top + (bot - top) * ty)
}

fn sample_terrain_z_at(grid: &SplatGrassGrid<'_>, x_m: f32, y_m: f32) -> Option<f32> {
    grid.surface_sampler
        .and_then(|s| s.sample_z(x_m, y_m))
        .or_else(|| sample_grid_height_bilinear(grid, x_m, y_m))
}

fn has_cliff_rim_drop_with_bounds(
    grid: &SplatGrassGrid<'_>,
    x_m: f32,
    y_m: f32,
    cand_z: f32,
    probe_dist_m: f32,
    max_drop_m: f32,
) -> bool {
    let offsets = [
        [probe_dist_m, 0.0],
        [-probe_dist_m, 0.0],
        [0.0, probe_dist_m],
        [0.0, -probe_dist_m],
    ];
    for [ox, oy] in offsets {
        if let Some(nz) = sample_terrain_z_at(grid, x_m + ox, y_m + oy)
            && cand_z - nz > max_drop_m
        {
            return true;
        }
    }
    false
}

/// 8-direction perimeter terrain-drop check for wide groundcover sheets (`effective_radius_m`
/// capped at `4.5 m`, plus an intermediate half-radius ring when `probe_r > 1.8 m`) so rigid
/// outer blades never cantilever over sloping road shoulders or convex crests.
fn has_wide_groundcover_perimeter_drop(
    grid: &SplatGrassGrid<'_>,
    x_m: f32,
    y_m: f32,
    cand_z: f32,
    effective_radius_m: f32,
    max_drop_m: f32,
) -> bool {
    let probe_r = effective_radius_m.min(WIDE_GRASS_RIM_MAX_PROBE_M);
    if probe_r <= 0.05 {
        return false;
    }
    let ring_drops = |r: f32| -> bool {
        const DIAG: f32 = std::f32::consts::FRAC_1_SQRT_2;
        let dirs = [
            [1.0_f32, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
            [DIAG, DIAG],
            [DIAG, -DIAG],
            [-DIAG, DIAG],
            [-DIAG, -DIAG],
        ];
        for [dx, dy] in dirs {
            if let Some(nz) = sample_terrain_z_at(grid, x_m + dx * r, y_m + dy * r)
                && cand_z - nz > max_drop_m
            {
                return true;
            }
        }
        false
    };
    if probe_r > WIDE_GRASS_RIM_MID_RING_THRESHOLD_M && ring_drops(0.5 * probe_r) {
        return true;
    }
    ring_drops(probe_r)
}

fn compact_grass_fallback_pool<'a>(
    roster: &'a [GroundcoverSpeciesDef],
) -> Vec<&'a GroundcoverSpeciesDef> {
    let tight: Vec<&'a GroundcoverSpeciesDef> = roster
        .iter()
        .filter(|d| d.kind == GroundcoverKind::Grass && d.radius_m <= 0.55)
        .collect();
    if !tight.is_empty() {
        return tight;
    }
    roster
        .iter()
        .filter(|d| {
            d.kind == GroundcoverKind::Grass
                && d.radius_m <= COMPACT_TUFT_FALLBACK_MAX_RADIUS_M
                && !d.id.starts_with("gc_long_")
                && d.id != "gc_flower"
        })
        .collect()
}

fn has_cliff_rim_drop(grid: &SplatGrassGrid<'_>, x_m: f32, y_m: f32, cand_z: f32) -> bool {
    has_cliff_rim_drop_with_bounds(
        grid,
        x_m,
        y_m,
        cand_z,
        CLIFF_RIM_PROBE_DIST_M,
        CLIFF_RIM_MAX_DROP_M,
    )
}

fn splat_expected_by_tier(
    roster: &[GroundcoverSpeciesDef],
    grid: &SplatGrassGrid<'_>,
    factor: &[f32],
    edge: &[f32],
    cell_area: f32,
    opts: SplatWeightOpts,
) -> [f64; 4] {
    let mut expected = [0.0f64; 4];
    for idx in 0..grid.layer_classes.len() {
        let Some(ci) = grid.layer_classes[idx].weight_index() else {
            continue;
        };
        if factor[idx] <= 0.0 {
            continue;
        }
        let class = grid.layer_classes[idx];
        let tier = grass_priority_tier(grid.route_dist_m[idx], grid.road_dist_m[idx]);
        for def in roster {
            let base = tier_species_weight(def, ci, class, edge[idx], tier, opts);
            expected[tier] += f64::from(base.max(0.0) * factor[idx] * cell_area);
        }
    }
    expected
}

fn splat_cell_slope_deg(
    heights: &[f32],
    width: usize,
    height: usize,
    gx: usize,
    gy: usize,
    cell_m: f32,
) -> f32 {
    let xp = (gx + 1).min(width - 1);
    let xm = gx.saturating_sub(1);
    let yp = (gy + 1).min(height - 1);
    let ym = gy.saturating_sub(1);
    let span_x = (xp - xm).max(1) as f32 * cell_m;
    let span_y = (yp - ym).max(1) as f32 * cell_m;
    let dx = (heights[gy * width + xp] - heights[gy * width + xm]) / span_x;
    let dy = (heights[yp * width + gx] - heights[ym * width + gx]) / span_y;
    dx.hypot(dy).atan().to_degrees()
}

/// Optional overrides for [`generate_splat_grass_with_options`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SplatGrassOptions {
    /// Tighten grass-to-road clearance for Mediterranean unpaved gravel stages with zero curbs
    /// and enable the `1.5×` smooth Tier-0 roadside verge split (`gr_ss3`).
    /// Must remain `false` on tarmac stages (France, Italy, Spain) and non-Mediterranean stages.
    pub gravel_verge_clearance: bool,
    /// Widen bare-shoulder road clearance ([`non_med_gravel_road_clear_m`] + `0.75 * reach`:
    /// `0.70 m` for Portugal, `1.05 m` for other non-Mediterranean gravel stages) and suppress
    /// `verge_weight` / verge boost inside `clear_m + 0.50 m`. Ignored when
    /// `gravel_verge_clearance` is `true`.
    pub non_med_gravel_shoulder_clear: bool,
}

impl SplatGrassOptions {
    /// Enable or disable tighter Mediterranean unpaved gravel verge clearance.
    #[must_use]
    pub const fn with_gravel_verge_clearance(mut self, enabled: bool) -> Self {
        self.gravel_verge_clearance = enabled;
        self
    }

    /// Enable or disable wider non-Mediterranean bare-gravel shoulder clearance.
    #[must_use]
    pub const fn with_non_med_gravel_shoulder_clear(mut self, enabled: bool) -> Self {
        self.non_med_gravel_shoulder_clear = enabled;
        self
    }
}

struct Tier0VergeSplitInput<'a> {
    roster: &'a [GroundcoverSpeciesDef],
    grid: &'a SplatGrassGrid<'a>,
    factor: &'a [f32],
    edge: &'a [f32],
    opts: SplatWeightOpts,
    tier0_expected: f64,
    tier0_scale: f32,
    prioritize_verge: bool,
}

fn tier0_verge_split_scales(input: &Tier0VergeSplitInput<'_>) -> (f32, f32) {
    let Tier0VergeSplitInput {
        roster,
        grid,
        factor,
        edge,
        opts,
        tier0_expected,
        tier0_scale,
        prioritize_verge,
    } = *input;
    if !prioritize_verge || tier0_scale >= 1.0 || tier0_expected <= 0.0 {
        return (tier0_scale, tier0_scale);
    }
    let cell_area = grid.cell_m * grid.cell_m;
    let mut verge_expected = 0.0f64;
    let mut non_verge_expected = 0.0f64;
    for idx in 0..grid.layer_classes.len() {
        let Some(ci) = grid.layer_classes[idx].weight_index() else {
            continue;
        };
        if factor[idx] <= 0.0 {
            continue;
        }
        let tier = grass_priority_tier(grid.route_dist_m[idx], grid.road_dist_m[idx]);
        if tier != 0 {
            continue;
        }
        let class = grid.layer_classes[idx];
        let w = verge_priority_blend_weight(grid.road_dist_m[idx]);
        for def in roster {
            let base = tier_species_weight(def, ci, class, edge[idx], 0, opts);
            let cell_exp = f64::from(base.max(0.0) * factor[idx] * cell_area);
            verge_expected += cell_exp * w;
            non_verge_expected += cell_exp * (1.0 - w);
        }
    }
    if verge_expected <= 0.0 || non_verge_expected <= 0.0 {
        return (tier0_scale, tier0_scale);
    }
    let tier0_alloc = tier0_expected * f64::from(tier0_scale);
    let (verge_scale, non_verge_scale) =
        solve_tier0_capped_scales(tier0_alloc, verge_expected, non_verge_expected);
    (verge_scale as f32, non_verge_scale as f32)
}

/// Public entry for dense splat-driven grass scatter (used by the pipeline + tests).
pub fn generate_splat_grass(
    grid: &SplatGrassGrid<'_>,
    region: FoliageRegion,
    out: &mut Vec<FoliageInstance>,
) -> usize {
    generate_splat_grass_with_options(grid, region, SplatGrassOptions::default(), out)
}

fn splat_weight_opts_for_region(
    region: FoliageRegion,
    roster: &[GroundcoverSpeciesDef],
) -> SplatWeightOpts {
    SplatWeightOpts {
        roster_has_non_fading_tier3: roster
            .iter()
            .any(|d| is_tier3_non_fading_grass_species(d.id)),
        roster_has_far_overlook: roster.iter().any(|d| is_far_overlook_grass_species(d.id)),
        bare_verge: match region {
            FoliageRegion::Mediterranean => BareVergeBoost::DryMed,
            FoliageRegion::TemperateRainforest => BareVergeBoost::Rainforest,
            _ => BareVergeBoost::None,
        },
    }
}

fn splat_cell_tier_scale(
    tier: usize,
    road_dist_m: f32,
    tier_scales: [f32; 4],
    tier0_verge_scale: f32,
    tier0_non_verge_scale: f32,
) -> f32 {
    if tier == 0 {
        let w = verge_priority_blend_weight(road_dist_m) as f32;
        tier0_non_verge_scale + (tier0_verge_scale - tier0_non_verge_scale) * w
    } else {
        tier_scales[tier]
    }
}

fn resolve_splat_tier_scales(
    roster: &[GroundcoverSpeciesDef],
    grid: &SplatGrassGrid<'_>,
    factor: &[f32],
    edge: &[f32],
    opts: SplatWeightOpts,
    options: SplatGrassOptions,
) -> ([f32; 4], f32, f32) {
    let cell_area = grid.cell_m * grid.cell_m;
    let expected_tiers = splat_expected_by_tier(roster, grid, factor, edge, cell_area, opts);
    let expected: f64 = expected_tiers.iter().sum();
    let budget = grid.budget.max(1);
    let tier_scales = allocate_tier_budgets(expected_tiers, budget as f64 * 0.97);
    let (tier0_verge_scale, tier0_non_verge_scale) =
        tier0_verge_split_scales(&Tier0VergeSplitInput {
            roster,
            grid,
            factor,
            edge,
            opts,
            tier0_expected: expected_tiers[0],
            tier0_scale: tier_scales[0],
            prioritize_verge: options.gravel_verge_clearance,
        });
    if tier_scales.iter().any(|&s| s < 1.0) {
        eprintln!(
            "[rust-exporter] dense splat grass priority cap: expected {expected:.0} -> tier scales [{:.3}, {:.3}, {:.3}, {:.3}]",
            tier_scales[0], tier_scales[1], tier_scales[2], tier_scales[3]
        );
    }
    (tier_scales, tier0_verge_scale, tier0_non_verge_scale)
}

/// Public entry for dense splat-driven grass scatter with opt-in [`SplatGrassOptions`].
pub fn generate_splat_grass_with_options(
    grid: &SplatGrassGrid<'_>,
    region: FoliageRegion,
    options: SplatGrassOptions,
    out: &mut Vec<FoliageInstance>,
) -> usize {
    let roster = regional_groundcover_roster(region);
    let width = grid.width;
    let height = grid.height;
    if width == 0 || height == 0 || roster.is_empty() {
        return 0;
    }
    let non_med_gravel_clear =
        options.non_med_gravel_shoulder_clear && !options.gravel_verge_clearance;
    let non_med_clear_m = non_med_gravel_clear.then_some(non_med_gravel_road_clear_m(region));
    let non_med_verge_suppress_m =
        non_med_gravel_clear.then_some(non_med_gravel_verge_suppress_m(region));
    let opts = splat_weight_opts_for_region(region, roster);
    let (factor, edge) = build_splat_factors(
        grid,
        grid.layer_classes,
        opts.bare_verge,
        non_med_verge_suppress_m,
    );
    let cell_area = grid.cell_m * grid.cell_m;
    let (tier_scales, tier0_verge_scale, tier0_non_verge_scale) =
        resolve_splat_tier_scales(roster, grid, &factor, &edge, opts, options);
    let compact_fallbacks = compact_grass_fallback_pool(roster);
    let prop_index = PropObstacleIndex::build(grid.prop_obstacles);
    let start_len = out.len();
    let rows: Vec<Vec<FoliageInstance>> = (0..height)
        .into_par_iter()
        .map(|gy| {
            let mut row_out = Vec::new();
            for gx in 0..width {
                let idx = gy * width + gx;
                let cls = grid.layer_classes[idx];
                let Some(ci) = cls.weight_index() else {
                    continue;
                };
                if factor[idx] <= 0.0 {
                    continue;
                }
                let tier = grass_priority_tier(grid.route_dist_m[idx], grid.road_dist_m[idx]);
                let tier_scale = splat_cell_tier_scale(
                    tier,
                    grid.road_dist_m[idx],
                    tier_scales,
                    tier0_verge_scale,
                    tier0_non_verge_scale,
                );
                if tier_scale <= 0.0 {
                    continue;
                }
                let slope =
                    splat_cell_slope_deg(grid.heights_m, width, height, gx, gy, grid.cell_m);
                if slope.to_radians().cos() < GRASS_MIN_NORMAL_Z {
                    continue;
                }
                if cell_layer_flags(grid, idx).is_rocky() && slope > ROCK_SPLAT_GRASS_MAX_SLOPE_DEG
                {
                    continue;
                }
                for (si, def) in roster.iter().enumerate() {
                    let base = tier_species_weight(def, ci, cls, edge[idx], tier, opts);
                    if base <= 0.0 {
                        continue;
                    }
                    let p = base * factor[idx] * cell_area * tier_scale;
                    if p <= 0.0 {
                        continue;
                    }
                    let seed = hash_u32(
                        (gx as u32).wrapping_mul(73_856_093)
                            ^ (gy as u32).wrapping_mul(19_349_663)
                            ^ (si as u32).wrapping_mul(83_492_791),
                    );
                    let count = p.floor() as usize + usize::from(hash_unit(seed) < p.fract());
                    for k in 0..count {
                        emit_splat_instance(
                            &SplatEmitCtx {
                                grid,
                                prop_index: &prop_index,
                                def,
                                compact_fallbacks: &compact_fallbacks,
                                allow_compact_fallback: tier < 3,
                                seed: seed.wrapping_add((k as u32 + 1).wrapping_mul(0x9E37_79B9)),
                                gx,
                                gy,
                                slope,
                                tier,
                                gravel_verge_clearance: options.gravel_verge_clearance,
                                non_med_gravel_road_clear_m: non_med_clear_m,
                            },
                            &mut row_out,
                        );
                    }
                }
            }
            row_out
        })
        .collect();
    for row in rows {
        out.extend(row);
    }
    out.len() - start_len
}

struct SplatEmitCtx<'a> {
    grid: &'a SplatGrassGrid<'a>,
    prop_index: &'a PropObstacleIndex<'a>,
    def: &'a GroundcoverSpeciesDef,
    compact_fallbacks: &'a [&'a GroundcoverSpeciesDef],
    allow_compact_fallback: bool,
    seed: u32,
    gx: usize,
    gy: usize,
    slope: f32,
    tier: usize,
    gravel_verge_clearance: bool,
    non_med_gravel_road_clear_m: Option<f32>,
}

fn clears_curb_slope_reach(
    road_clearance: Option<&RoadClearanceField>,
    pos_m: [f32; 3],
    normal_z: f32,
    full_radius_m: f32,
    height_m: f32,
    scale: f32,
) -> bool {
    let Some(field) = road_clearance else {
        return true;
    };
    let d_curb = field.sample_curb_dist_3d_m(pos_m[0], pos_m[1], pos_m[2]);
    if d_curb >= CURB_REACH_BAND_M {
        return true;
    }
    let slope_sin = (1.0 - normal_z * normal_z).max(0.0).sqrt();
    let reach_m = full_radius_m * scale + height_m * scale * slope_sin;
    d_curb >= reach_m * CURB_SLOPE_REACH_SCALE + CURB_SLOPE_REACH_PAD_M
}

fn jittered_grid_xy(
    grid: &SplatGrassGrid<'_>,
    gx: usize,
    gy: usize,
    seed: u32,
    cross_cell: bool,
) -> (f32, f32) {
    let cell = grid.cell_m;
    if cross_cell {
        let max_x = grid.origin_m[0] + grid.width as f32 * cell;
        let max_y = grid.origin_m[1] + grid.height as f32 * cell;
        let jx = hash_unit(seed ^ 0xA1) * 1.90 - 0.45;
        let jy = hash_unit(seed ^ 0xB2) * 1.90 - 0.45;
        (
            (grid.origin_m[0] + (gx as f32 + jx) * cell).clamp(grid.origin_m[0], max_x),
            (grid.origin_m[1] + (gy as f32 + jy) * cell).clamp(grid.origin_m[1], max_y),
        )
    } else {
        (
            grid.origin_m[0] + (gx as f32 + hash_unit(seed ^ 0xA1)) * cell,
            grid.origin_m[1] + (gy as f32 + hash_unit(seed ^ 0xB2)) * cell,
        )
    }
}

fn splat_instance_scale(ctx: &SplatEmitCtx<'_>) -> f32 {
    let def = ctx.def;
    let scale_u = f64::from(hash_unit(ctx.seed ^ 0x51));
    let base_scale = (f64::from(def.scale[0])
        + f64::from(def.scale[1] - def.scale[0]) * scale_u.powf(1.3))
    .max(0.05) as f32;
    if ctx.tier == 3 && is_far_overlook_grass_species(def.id) {
        let route_d = ctx.grid.route_dist_m[ctx.gy * ctx.grid.width + ctx.gx];
        let dist_t = ((route_d - SPLAT_GRASS_TIER2_MAX_DIST_M)
            / (SPLAT_GRASS_MAX_DIST_M - SPLAT_GRASS_TIER2_MAX_DIST_M))
            .clamp(0.0, 1.0);
        let boost = (FAR_OVERLOOK_SCALE_MIN
            + (FAR_OVERLOOK_SCALE_MAX - FAR_OVERLOOK_SCALE_MIN)
                * (0.65 * dist_t + 0.35 * hash_unit(ctx.seed ^ 0xD7)))
        .clamp(FAR_OVERLOOK_SCALE_MIN, FAR_OVERLOOK_SCALE_MAX);
        let max_by_height = if def.height_m > 0.0 {
            (FAR_OVERLOOK_MAX_HEIGHT_M / def.height_m).max(def.scale[0] * FAR_OVERLOOK_SCALE_MIN)
        } else {
            f32::INFINITY
        };
        (base_scale * boost).min(max_by_height)
    } else {
        base_scale
    }
}

fn try_emit_compact_fallback(ctx: &SplatEmitCtx<'_>, out: &mut Vec<FoliageInstance>) {
    if !ctx.allow_compact_fallback || ctx.compact_fallbacks.is_empty() {
        return;
    }
    let idx = (hash_u32(ctx.seed ^ 0xF01B) as usize) % ctx.compact_fallbacks.len();
    let fallback_def = ctx.compact_fallbacks[idx];
    emit_splat_instance(
        &SplatEmitCtx {
            def: fallback_def,
            allow_compact_fallback: false,
            seed: ctx.seed ^ 0x6A09_E667,
            ..*ctx
        },
        out,
    );
}

fn splat_road_clearance_and_share(
    ctx: &SplatEmitCtx<'_>,
    x: f32,
    y: f32,
    ground_z: f32,
    is_wide_footprint: bool,
) -> (f32, f32) {
    let (road_clear_m, raw_share) = if ctx.gravel_verge_clearance {
        (
            SPLAT_GRASS_GRAVEL_ROAD_CLEAR_M,
            gravel_footprint_share(ctx.def.radius_m),
        )
    } else if let Some(non_med_clear_m) = ctx
        .non_med_gravel_road_clear_m
        .filter(|_| is_at_gravel_shoulder_elevation(ctx.grid.road_clearance, x, y, ground_z))
    {
        (non_med_clear_m, SPLAT_GRASS_NON_MED_GRAVEL_FOOTPRINT_SHARE)
    } else {
        (SPLAT_GRASS_ROAD_CLEAR_M, SPLAT_GRASS_FOOTPRINT_SHARE)
    };
    let footprint_share = if is_wide_footprint {
        // Wide grass/herb/flower sheets must keep their full outer radius clear of road edges.
        raw_share.max(1.0)
    } else {
        raw_share
    };
    (road_clear_m, footprint_share)
}

fn splat_effective_scale(ctx: &SplatEmitCtx<'_>) -> f32 {
    let raw_scale = splat_instance_scale(ctx);
    if !ctx.allow_compact_fallback && ctx.tier < 3 && ctx.def.radius_m > 0.55 {
        // Keep downgraded fallback tufts compact (<= 0.60 m effective radius) on sloping verges.
        raw_scale.min(COMPACT_TUFT_FALLBACK_MAX_RADIUS_M / ctx.def.radius_m.max(0.05))
    } else {
        raw_scale
    }
}

fn splat_rim_probe_params(ctx: &SplatEmitCtx<'_>, surface_normal_z: f32) -> (f32, f32) {
    if ctx.gravel_verge_clearance
        && ctx.def.radius_m <= CLIFF_RIM_COMPACT_MAX_RADIUS_M
        && surface_normal_z >= CLIFF_RIM_FLAT_MIN_NORMAL_Z
    {
        (
            CLIFF_RIM_COMPACT_GRAVEL_PROBE_DIST_M,
            CLIFF_RIM_COMPACT_GRAVEL_MAX_DROP_M,
        )
    } else {
        (CLIFF_RIM_PROBE_DIST_M, CLIFF_RIM_MAX_DROP_M)
    }
}

fn emit_splat_instance(ctx: &SplatEmitCtx<'_>, out: &mut Vec<FoliageInstance>) {
    let def = ctx.def;
    let is_wide_grass =
        def.kind == GroundcoverKind::Grass && def.radius_m > WIDE_GRASS_MAX_UNGUARDED_RADIUS_M;
    if ctx.slope > def.max_slope_deg || (is_wide_grass && ctx.slope > WIDE_GRASS_MAX_SLOPE_DEG) {
        return;
    }
    let scale = splat_effective_scale(ctx);
    let effective_radius_m = def.radius_m * scale;
    let is_wide_footprint = def.radius_m > WIDE_GROUNDCOVER_FULL_CLEAR_RADIUS_M
        || (def.radius_m > COMPACT_TUFT_FALLBACK_MAX_RADIUS_M
            && effective_radius_m > WIDE_GROUNDCOVER_FULL_CLEAR_RADIUS_M);
    let (x, y) = jittered_grid_xy(
        ctx.grid,
        ctx.gx,
        ctx.gy,
        ctx.seed,
        ctx.grid.road_clearance.is_some_and(|f| f.has_road),
    );
    let idx = ctx.gy * ctx.grid.width + ctx.gx;
    let (ground_z, surface_normal_z) = ctx
        .grid
        .surface_sampler
        .and_then(|s| s.sample_z_and_normal(x, y))
        .map_or(
            (ctx.grid.heights_m[idx], ctx.slope.to_radians().cos()),
            |(z, n)| (z, n[2]),
        );
    if surface_normal_z < GRASS_MIN_NORMAL_Z
        || (is_wide_grass && surface_normal_z < WIDE_GRASS_MIN_NORMAL_Z)
    {
        return;
    }
    let (rim_probe_dist_m, rim_max_drop_m) = splat_rim_probe_params(ctx, surface_normal_z);
    if has_cliff_rim_drop_with_bounds(ctx.grid, x, y, ground_z, rim_probe_dist_m, rim_max_drop_m) {
        return;
    }
    let sink_cm = grass_root_sink_cm(def.mesh_object, def.height_m);
    let max_drop_m =
        (WIDE_GRASS_MAX_POST_SINK_DROP_M + sink_cm * 0.01).min(WIDE_GRASS_MAX_RAW_DROP_M);
    if is_wide_footprint
        && has_wide_groundcover_perimeter_drop(
            ctx.grid,
            x,
            y,
            ground_z,
            effective_radius_m,
            max_drop_m,
        )
    {
        try_emit_compact_fallback(ctx, out);
        return;
    }
    let (road_clear_m, footprint_share) =
        splat_road_clearance_and_share(ctx, x, y, ground_z, is_wide_footprint);
    let (clearance, min_road_clear) = match ctx.grid.road_clearance {
        Some(field) if field.has_road => (field.sample_dist_3d_m(x, y, ground_z), road_clear_m),
        _ if ctx.grid.has_road_collision => (ctx.grid.road_dist_m[idx], road_clear_m),
        _ => (
            ctx.grid.road_dist_m[idx],
            SPLAT_GRASS_FALLBACK_ROUTE_CLEAR_M,
        ),
    };
    if clearance < min_road_clear + footprint_share * effective_radius_m {
        if is_wide_footprint {
            try_emit_compact_fallback(ctx, out);
        }
        return;
    }
    if !clears_curb_slope_reach(
        ctx.grid.road_clearance,
        [x, y, ground_z],
        surface_normal_z,
        def.radius_m,
        def.height_m,
        scale,
    ) || ctx
        .prop_index
        .blocks_grass(x, y, ground_z, GRASS_OBSTACLE_PAD_M)
    {
        return;
    }
    out.push(FoliageInstance {
        species: def.id.to_string(),
        mesh_index: 0,
        position_cm: [
            (f64::from(x) - f64::from(ctx.grid.shift_m[0])) * 100.0,
            -(f64::from(y) - f64::from(ctx.grid.shift_m[1])) * 100.0,
            (f64::from(ground_z) - f64::from(ctx.grid.shift_m[2])) * 100.0 - f64::from(sink_cm),
        ],
        yaw_deg: f64::from(hash_unit(ctx.seed ^ 0xC3)) * 360.0,
        scale: f64::from(scale),
    });
}

fn far_forest_conifer_share(region: FoliageRegion) -> f32 {
    match region {
        FoliageRegion::CentralEurope | FoliageRegion::EastAsia => 0.60,
        FoliageRegion::Wales | FoliageRegion::Mediterranean | FoliageRegion::Portugal => 0.55,
        FoliageRegion::TemperateRainforest => 0.50,
        FoliageRegion::AridDesert => 0.30,
        FoliageRegion::Savanna => 0.15,
        FoliageRegion::NordicSnow => 0.75,
        FoliageRegion::Alpine => 0.70,
    }
}

fn far_forest_slope_deg(terrain: &ExtractedTerrain, x_m: f32, y_m: f32) -> f32 {
    let min_x = terrain.origin_xy_m[0];
    let min_y = terrain.origin_xy_m[1];
    let max_x = min_x + terrain.height_2m_width.saturating_sub(1) as f32 * terrain.height_2m_cell_m;
    let max_y =
        min_y + terrain.height_2m_height.saturating_sub(1) as f32 * terrain.height_2m_cell_m;
    let x0 = (x_m - 2.0).max(min_x);
    let x1 = (x_m + 2.0).min(max_x);
    let y0 = (y_m - 2.0).max(min_y);
    let y1 = (y_m + 2.0).min(max_y);
    let dx = (x1 - x0).max(1e-4);
    let dy = (y1 - y0).max(1e-4);
    let dz_dx = (terrain.sample_height_2m(x1, y_m) - terrain.sample_height_2m(x0, y_m)) / dx;
    let dz_dy = (terrain.sample_height_2m(x_m, y1) - terrain.sample_height_2m(x_m, y0)) / dy;
    dz_dx.hypot(dz_dy).atan().to_degrees()
}

/// Generate far-forest impostor trees on 4 m cells over the terrain window: 150→350 m distance
/// ramp from the route over forested/grass/dry layers, biome-curated conifer/broadleaf mix.
pub fn generate_far_forest_instances(
    terrain: &ExtractedTerrain,
    terrain_layers: &[PlmTerrainLayer],
    route: &[RoutePoint],
    shift_m: [f32; 3],
    region: FoliageRegion,
    surface_sampler: Option<&TerrainSurfaceSampler>,
    out: &mut Vec<FoliageInstance>,
) -> usize {
    generate_far_forest_instances_with_obstacles(
        &FarForestRequest {
            terrain,
            terrain_layers,
            route,
            shift_m,
            region,
            surface_sampler,
            prop_obstacles: &[],
        },
        out,
    )
}

/// Inputs for [`generate_far_forest_instances_with_obstacles`].
pub struct FarForestRequest<'a> {
    pub terrain: &'a ExtractedTerrain,
    pub terrain_layers: &'a [PlmTerrainLayer],
    pub route: &'a [RoutePoint],
    pub shift_m: [f32; 3],
    pub region: FoliageRegion,
    pub surface_sampler: Option<&'a TerrainSurfaceSampler>,
    pub prop_obstacles: &'a [PropObstacleObb],
}

/// Like [`generate_far_forest_instances`], skipping far-forest trees overlapping
/// `req.prop_obstacles` (buildings, walls, solid structures) expanded by
/// [`FAR_FOREST_OBSTACLE_PAD_M`].
pub fn generate_far_forest_instances_with_obstacles(
    req: &FarForestRequest<'_>,
    out: &mut Vec<FoliageInstance>,
) -> usize {
    let terrain = req.terrain;
    let terrain_layers = req.terrain_layers;
    let route = req.route;
    let shift_m = req.shift_m;
    let region = req.region;
    let surface_sampler = req.surface_sampler;
    let prop_obstacles = req.prop_obstacles;
    let lg = TerrainLayerGrid::from_extracted_terrain_for_region(terrain, terrain_layers, region);
    if lg.width == 0 || lg.height == 0 {
        return 0;
    }
    let cell = FAR_FOREST_CELL_M;
    let n = ((lg.width as f32 * lg.cell_m) / cell).floor() as usize;
    if n < 2 {
        return 0;
    }
    let origin = lg.origin_m;
    let mut mask = vec![false; n * n];
    for p in route {
        let gx = ((p.pos.x as f32 - origin[0]) / cell).floor() as isize;
        let gy = ((p.pos.y as f32 - origin[1]) / cell).floor() as isize;
        if gx >= 0 && gy >= 0 && (gx as usize) < n && (gy as usize) < n {
            mask[gy as usize * n + gx as usize] = true;
        }
    }
    let mut dist = edt_2d_exact(&mask, n, n, 100.0);
    for d in &mut dist {
        *d *= cell;
    }
    let expected = far_forest_expected(&lg, &dist, cell);
    let scale = if expected > FAR_FOREST_MAX_INSTANCES as f64 * 0.97 {
        FAR_FOREST_MAX_INSTANCES as f64 * 0.97 / expected
    } else {
        1.0
    };
    let prop_index = (!prop_obstacles.is_empty()).then(|| PropObstacleIndex::build(prop_obstacles));
    let conifer_share = far_forest_conifer_share(region);
    let start_len = out.len();
    let rows: Vec<Vec<FoliageInstance>> = (0..n)
        .into_par_iter()
        .map(|gy| {
            let mut row_out = Vec::new();
            for gx in 0..n {
                let x_cell = origin[0] + (gx as f32 + 0.5) * cell;
                let y_cell = origin[1] + (gy as f32 + 0.5) * cell;
                let idx = gy * n + gx;
                let seed = hash_u32(
                    (gx as u32).wrapping_mul(73_856_093)
                        ^ (gy as u32).wrapping_mul(19_349_663)
                        ^ 0xFA4F_4553,
                );
                emit_far_tree(
                    &FarTreeCtx {
                        terrain,
                        lg: &lg,
                        shift_m,
                        region,
                        surface_sampler,
                        prop_index: prop_index.as_ref(),
                        cell,
                        conifer_share,
                        x_cell,
                        y_cell,
                        route_dist_m: dist[idx],
                        seed,
                        scale,
                    },
                    &mut row_out,
                );
            }
            row_out
        })
        .collect();
    for row in rows {
        out.extend(row);
    }
    generate_horizon_skirt_forest_instances(req, out);
    out.len() - start_len
}

const FAR_HORIZON_FOREST_CELL_M: f32 = 16.0;
const FAR_HORIZON_FOREST_MAX_DIST_M: f32 = 3_400.0;
const FAR_HORIZON_FOREST_MAX_INSTANCES: usize = 24_000;
const FAR_HORIZON_FOREST_MAX_SLOPE_DEG: f32 = 42.0;
const FAR_HORIZON_FOREST_ROOT_SINK_M: f32 = 1.5;
const FAR_BACKDROP_FOREST_MAX_DIST_M: f32 = 3_800.0;
const FAR_BACKDROP_FOREST_MAX_SLOPE_DEG: f32 = 40.0;
const FAR_BACKDROP_FOREST_DENSITY_HA: f32 = 12.0;
const FAR_BACKDROP_FOREST_MAX_INSTANCES: usize = 16_000;

/// True for forested regions whose distant `*_FAR_MESH` backdrop mountain cones should receive
/// grounded `far_horizon_*` tree cover (excludes arid desert, savanna, and winter snow regions).
#[must_use]
pub fn region_allows_far_backdrop_forest(region: FoliageRegion) -> bool {
    matches!(
        region,
        FoliageRegion::Mediterranean
            | FoliageRegion::CentralEurope
            | FoliageRegion::Wales
            | FoliageRegion::Portugal
            | FoliageRegion::EastAsia
            | FoliageRegion::TemperateRainforest
            | FoliageRegion::Alpine
    )
}

struct EligibleBackdropTris<'a> {
    tris: Vec<(&'a [[f32; 3]; 3], f32)>,
    total_area: f64,
}

fn collect_eligible_far_backdrop_tris<'a>(
    tris_wrcg: &'a [[[f32; 3]; 3]],
    route: &[RoutePoint],
    active_bounds: [f32; 4],
    water_z_m: Option<f32>,
) -> EligibleBackdropTris<'a> {
    let max_d_sq = FAR_BACKDROP_FOREST_MAX_DIST_M * FAR_BACKDROP_FOREST_MAX_DIST_M;
    let route_xy: Vec<[f32; 2]> = route
        .iter()
        .step_by((route.len() / 256).max(1))
        .map(|p| [p.pos.x as f32, p.pos.y as f32])
        .collect();
    let near_route = |x: f32, y: f32| {
        route_xy.iter().any(|&[rx, ry]| {
            let dx = x - rx;
            let dy = y - ry;
            dx * dx + dy * dy <= max_d_sq
        })
    };
    let mut eligible: Vec<(&'a [[f32; 3]; 3], f32)> = Vec::new();
    let mut total_area = 0.0f64;
    for tri in tris_wrcg {
        let a = Vec3::from_array(tri[0]);
        let b = Vec3::from_array(tri[1]);
        let c = Vec3::from_array(tri[2]);
        let mut n = (b - a).cross(c - a);
        let area = 0.5 * n.length();
        if !area.is_finite() || area < 1.0 {
            continue;
        }
        if n.z < 0.0 {
            n = -n;
        }
        let slope_deg = n.x.hypot(n.y).atan2(n.z.max(1e-6)).to_degrees();
        if slope_deg > FAR_BACKDROP_FOREST_MAX_SLOPE_DEG {
            continue;
        }
        let mid = (a + b + c) * (1.0 / 3.0);
        if inside_xy_bounds(mid.x, mid.y, active_bounds)
            || water_z_m.is_some_and(|wz| mid.z <= wz + 2.0)
            || !near_route(mid.x, mid.y)
        {
            continue;
        }
        eligible.push((tri, area));
        total_area += f64::from(area);
    }
    EligibleBackdropTris {
        tris: eligible,
        total_area,
    }
}

/// Scatter grounded `far_horizon_*` trees directly onto eligible triangles of distant
/// `*_FAR_MESH` / `*_FAR_MOUNTAIN` backdrop props outside active terrain bounds.
pub fn generate_far_backdrop_mesh_forest_instances(
    tris_wrcg: &[[[f32; 3]; 3]],
    terrain: &ExtractedTerrain,
    route: &[RoutePoint],
    shift_m: [f32; 3],
    region: FoliageRegion,
    water_z_m: Option<f32>,
    out: &mut Vec<FoliageInstance>,
) -> usize {
    if tris_wrcg.is_empty() || route.is_empty() || !region_allows_far_backdrop_forest(region) {
        return 0;
    }
    let active_bounds = terrain_active_xy_bounds(terrain);
    let EligibleBackdropTris {
        tris: eligible,
        total_area,
    } = collect_eligible_far_backdrop_tris(tris_wrcg, route, active_bounds, water_z_m);
    let expected = total_area * f64::from(FAR_BACKDROP_FOREST_DENSITY_HA / 10_000.0);
    if expected <= 0.0 {
        return 0;
    }
    let prob_scale = if expected > FAR_BACKDROP_FOREST_MAX_INSTANCES as f64 * 0.97 {
        FAR_BACKDROP_FOREST_MAX_INSTANCES as f64 * 0.97 / expected
    } else {
        1.0
    };
    let density_m2 = f64::from(FAR_BACKDROP_FOREST_DENSITY_HA / 10_000.0) * prob_scale;
    let conifer_share = far_forest_conifer_share(region);
    let start_len = out.len();
    for (ti, (tri, area)) in eligible.into_iter().enumerate() {
        let lam = f64::from(area) * density_m2;
        let whole = lam.floor() as usize;
        let frac = (lam - whole as f64) as f32;
        let base_seed = hash_u32((ti as u32).wrapping_mul(0x9E37_79B1) ^ 0xFA4B_AC99);
        let count = whole + usize::from(hash_unit(base_seed) < frac);
        if count == 0 {
            continue;
        }
        let a = Vec3::from_array(tri[0]);
        let b = Vec3::from_array(tri[1]);
        let c = Vec3::from_array(tri[2]);
        for k in 0..count {
            if out.len() - start_len >= FAR_BACKDROP_FOREST_MAX_INSTANCES {
                return out.len() - start_len;
            }
            let seed = hash_u32(base_seed ^ (k as u32).wrapping_mul(0x85EB_CA6B));
            let mut u = hash_unit(seed ^ 0x11);
            let mut v = hash_unit(seed ^ 0x22);
            if u + v > 1.0 {
                u = 1.0 - u;
                v = 1.0 - v;
            }
            let p = a + (b - a) * u + (c - a) * v;
            if inside_xy_bounds(p.x, p.y, active_bounds)
                || water_z_m.is_some_and(|wz| p.z <= wz + 2.0)
            {
                continue;
            }
            let is_conifer = hash_unit(seed ^ 0x51) < conifer_share;
            let species = if is_conifer {
                "far_horizon_spruce"
            } else {
                "far_horizon_maple"
            };
            let pool_len = regional_tree_pool_len(region, species);
            let variant = ((hash_u32(seed ^ 0x72) as usize) % pool_len) as i32;
            let scale = f64::from(1.25_f32 + 0.45_f32 * hash_unit(seed ^ 0x93));
            let seated_z = p.z - FAR_HORIZON_FOREST_ROOT_SINK_M;
            out.push(FoliageInstance {
                species: species.to_string(),
                mesh_index: variant,
                position_cm: [
                    (f64::from(p.x) - f64::from(shift_m[0])) * 100.0,
                    -(f64::from(p.y) - f64::from(shift_m[1])) * 100.0,
                    (f64::from(seated_z) - f64::from(shift_m[2])) * 100.0,
                ],
                yaw_deg: f64::from(hash_unit(seed ^ 0xC6)) * 360.0,
                scale,
            });
        }
    }
    out.len() - start_len
}

struct HorizonForestTables {
    far_density_ha: [f32; 256],
    vegetated: [bool; 256],
}

impl HorizonForestTables {
    fn from_layers(layers: &[PlmTerrainLayer], region: FoliageRegion) -> Self {
        let mut far_density_ha = [12.0f32; 256];
        let mut vegetated = [false; 256];
        for layer in layers {
            let idx = layer.index as usize;
            if idx < 256 {
                let d = far_forest_density_per_ha_for_region(&layer.name, region);
                far_density_ha[idx] = d;
                vegetated[idx] = d >= 12.0
                    || matches!(
                        classify_terrain_layer_for_region(&layer.name, region),
                        GroundcoverClass::Grass
                            | GroundcoverClass::Dry
                            | GroundcoverClass::GravelGrass
                            | GroundcoverClass::Forest
                    );
            }
        }
        Self {
            far_density_ha,
            vegetated,
        }
    }

    fn sample_density_ha(&self, splat: &HorizonSplatLookup<'_>, x: f32, y: f32) -> Option<f32> {
        let (l0, w0, l1, w1) = splat.sample_layer_blend_clamped(x, y)?;
        let i0 = l0 as usize;
        let i1 = l1 as usize;
        let veg_w = (if self.vegetated[i0] { w0 } else { 0.0 })
            + (if self.vegetated[i1] { w1 } else { 0.0 });
        if veg_w < 0.50 {
            return None;
        }
        let d = self.far_density_ha[i0] * w0 + self.far_density_ha[i1] * w1;
        (d > 0.0).then_some(d)
    }
}

fn inside_xy_bounds(x: f32, y: f32, bounds: [f32; 4]) -> bool {
    x >= bounds[0] && x <= bounds[1] && y >= bounds[2] && y <= bounds[3]
}

fn compute_horizon_route_dist_m(
    route: &[RoutePoint],
    origin_xy: [f32; 2],
    nx: usize,
    ny: usize,
    cell: f32,
) -> Vec<f32> {
    let mut mask = vec![false; nx * ny];
    for p in route {
        let gx = ((p.pos.x as f32 - origin_xy[0]) / cell).floor() as isize;
        let gy = ((p.pos.y as f32 - origin_xy[1]) / cell).floor() as isize;
        if gx >= 0 && gy >= 0 && (gx as usize) < nx && (gy as usize) < ny {
            mask[gy as usize * nx + gx as usize] = true;
        }
    }
    let max_cells = FAR_HORIZON_FOREST_MAX_DIST_M / cell + 2.0;
    let mut dist = edt_2d_exact(&mask, nx, ny, max_cells);
    for d in &mut dist {
        *d *= cell;
    }
    dist
}

struct HorizonForestEmitCtx<'a> {
    terrain: &'a ExtractedTerrain,
    splat: &'a HorizonSplatLookup<'a>,
    tables: &'a HorizonForestTables,
    dist: &'a [f32],
    grid_min_xy: [f32; 2],
    heights_bounds: [f32; 4],
    active_bounds: [f32; 4],
    nx: usize,
    cell: f32,
    prob_scale: f64,
    conifer_share: f32,
    region: FoliageRegion,
    shift_m: [f32; 3],
}

fn emit_horizon_skirt_row(ctx: &HorizonForestEmitCtx<'_>, gy: usize) -> Vec<FoliageInstance> {
    let mut row_out = Vec::new();
    let y_cell = ctx.grid_min_xy[1] + (gy as f32 + 0.5) * ctx.cell;
    for gx in 0..ctx.nx {
        let x_cell = ctx.grid_min_xy[0] + (gx as f32 + 0.5) * ctx.cell;
        if inside_xy_bounds(x_cell, y_cell, ctx.active_bounds)
            || ctx.dist[gy * ctx.nx + gx] > FAR_HORIZON_FOREST_MAX_DIST_M
        {
            continue;
        }
        let Some(d_ha) = ctx.tables.sample_density_ha(ctx.splat, x_cell, y_cell) else {
            continue;
        };
        let seed = hash_u32(
            (gx as u32).wrapping_mul(73_856_093)
                ^ (gy as u32).wrapping_mul(19_349_663)
                ^ 0xB071_5087,
        );
        let p = d_ha / 10_000.0 * ctx.cell * ctx.cell * ctx.prob_scale as f32;
        if p <= 0.0 || hash_unit(seed) >= p {
            continue;
        }
        let x = x_cell + (hash_unit(seed ^ 0xA4) - 0.5) * ctx.cell;
        let y = y_cell + (hash_unit(seed ^ 0xB5) - 0.5) * ctx.cell;
        if inside_xy_bounds(x, y, ctx.active_bounds) {
            continue;
        }
        let Some((skirt_z, skirt_slope_deg)) =
            sample_horizon_skirt_height_and_slope(ctx.terrain, HORIZON_SKIRT_MARGIN_M, x, y)
        else {
            continue;
        };
        if skirt_slope_deg > FAR_HORIZON_FOREST_MAX_SLOPE_DEG
            || (inside_xy_bounds(x, y, ctx.heights_bounds)
                && far_forest_slope_deg(ctx.terrain, x, y) > FAR_HORIZON_FOREST_MAX_SLOPE_DEG)
        {
            continue;
        }
        let is_conifer = hash_unit(seed ^ 0x51) < ctx.conifer_share;
        let species = if is_conifer {
            "far_horizon_spruce"
        } else {
            "far_horizon_maple"
        };
        let pool_len = regional_tree_pool_len(ctx.region, species);
        let variant = ((hash_u32(seed ^ 0x72) as usize) % pool_len) as i32;
        let scale = f64::from(1.2_f32 + 0.4_f32 * hash_unit(seed ^ 0x93));
        let seated_z = skirt_z - FAR_HORIZON_FOREST_ROOT_SINK_M;
        row_out.push(FoliageInstance {
            species: species.to_string(),
            mesh_index: variant,
            position_cm: [
                (f64::from(x) - f64::from(ctx.shift_m[0])) * 100.0,
                -(f64::from(y) - f64::from(ctx.shift_m[1])) * 100.0,
                (f64::from(seated_z) - f64::from(ctx.shift_m[2])) * 100.0,
            ],
            yaw_deg: f64::from(hash_unit(seed ^ 0xC6)) * 360.0,
            scale,
        });
    }
    row_out
}

fn generate_horizon_skirt_forest_instances(
    req: &FarForestRequest<'_>,
    out: &mut Vec<FoliageInstance>,
) -> usize {
    let terrain = req.terrain;
    if terrain.heights_2m.is_empty()
        || terrain.height_2m_width < 2
        || terrain.height_2m_height < 2
        || terrain.splat_tiles.is_empty()
    {
        return 0;
    }
    let cell = FAR_HORIZON_FOREST_CELL_M;
    let h_min_x = terrain.origin_xy_m[0];
    let h_min_y = terrain.origin_xy_m[1];
    let h_max_x = h_min_x + (terrain.height_2m_width - 1) as f32 * terrain.height_2m_cell_m;
    let h_max_y = h_min_y + (terrain.height_2m_height - 1) as f32 * terrain.height_2m_cell_m;
    let heights_bounds = [h_min_x, h_max_x, h_min_y, h_max_y];
    let active_bounds = terrain_active_xy_bounds(terrain);
    let [s_min_x, s_max_x, s_min_y, s_max_y] =
        horizon_skirt_bounds_xy_m(terrain, HORIZON_SKIRT_MARGIN_M);
    let extends_beyond = active_bounds[0] - s_min_x > cell
        || s_max_x - active_bounds[1] > cell
        || active_bounds[2] - s_min_y > cell
        || s_max_y - active_bounds[3] > cell;
    if !extends_beyond {
        return 0;
    }
    let Some(splat) = HorizonSplatLookup::build(&terrain.splat_tiles) else {
        return 0;
    };
    let nx = ((s_max_x - s_min_x) / cell).floor() as usize;
    let ny = ((s_max_y - s_min_y) / cell).floor() as usize;
    if nx < 2 || ny < 2 {
        return 0;
    }
    let dist = compute_horizon_route_dist_m(req.route, [s_min_x, s_min_y], nx, ny, cell);
    let tables = HorizonForestTables::from_layers(req.terrain_layers, req.region);
    let mut expected = 0.0f64;
    for gy in 0..ny {
        let y_cell = s_min_y + (gy as f32 + 0.5) * cell;
        for gx in 0..nx {
            let x_cell = s_min_x + (gx as f32 + 0.5) * cell;
            if inside_xy_bounds(x_cell, y_cell, active_bounds)
                || dist[gy * nx + gx] > FAR_HORIZON_FOREST_MAX_DIST_M
            {
                continue;
            }
            if let Some(d_ha) = tables.sample_density_ha(&splat, x_cell, y_cell) {
                expected += f64::from(d_ha / 10_000.0 * cell * cell);
            }
        }
    }
    if expected <= 0.0 {
        return 0;
    }
    let cap = FAR_HORIZON_FOREST_MAX_INSTANCES as f64 * 0.97;
    let prob_scale = if expected > cap { cap / expected } else { 1.0 };
    let ctx = HorizonForestEmitCtx {
        terrain,
        splat: &splat,
        tables: &tables,
        dist: &dist,
        grid_min_xy: [s_min_x, s_min_y],
        heights_bounds,
        active_bounds,
        nx,
        cell,
        prob_scale,
        conifer_share: far_forest_conifer_share(req.region),
        region: req.region,
        shift_m: req.shift_m,
    };
    let start_len = out.len();
    let rows: Vec<Vec<FoliageInstance>> = (0..ny)
        .into_par_iter()
        .map(|gy| emit_horizon_skirt_row(&ctx, gy))
        .collect();
    for row in rows {
        out.extend(row);
    }
    out.len() - start_len
}

fn far_forest_expected(lg: &TerrainLayerGrid, dist: &[f32], cell: f32) -> f64 {
    let n = (dist.len() as f64).sqrt() as usize;
    let mut expected = 0.0f64;
    for gy in 0..n {
        for gx in 0..n {
            let x = lg.origin_m[0] + (gx as f32 + 0.5) * cell;
            let y = lg.origin_m[1] + (gy as f32 + 0.5) * cell;
            let Some(idx) = lg.index_at(x, y) else {
                continue;
            };
            if lg.holes[idx] {
                continue;
            }
            let d = dist[gy * n + gx];
            if d < 8.0 {
                continue;
            }
            let ramp = ((d - FAR_FOREST_START_M) / (FAR_FOREST_FULL_M - FAR_FOREST_START_M))
                .clamp(0.0, 1.0);
            expected += f64::from(lg.far_density_ha[idx] / 10_000.0 * ramp * cell * cell);
        }
    }
    expected
}

struct FarTreeCtx<'a> {
    terrain: &'a ExtractedTerrain,
    lg: &'a TerrainLayerGrid,
    shift_m: [f32; 3],
    region: FoliageRegion,
    surface_sampler: Option<&'a TerrainSurfaceSampler>,
    prop_index: Option<&'a PropObstacleIndex<'a>>,
    cell: f32,
    conifer_share: f32,
    x_cell: f32,
    y_cell: f32,
    route_dist_m: f32,
    seed: u32,
    scale: f64,
}

fn emit_far_tree(ctx: &FarTreeCtx<'_>, out: &mut Vec<FoliageInstance>) {
    if ctx.route_dist_m < 8.0 {
        return;
    }
    let Some(idx) = ctx.lg.index_at(ctx.x_cell, ctx.y_cell) else {
        return;
    };
    if ctx.lg.holes[idx] {
        return;
    }
    let ramp = ((ctx.route_dist_m - FAR_FOREST_START_M) / (FAR_FOREST_FULL_M - FAR_FOREST_START_M))
        .clamp(0.0, 1.0);
    let p = ctx.lg.far_density_ha[idx] / 10_000.0 * ramp * ctx.cell * ctx.cell * ctx.scale as f32;
    if p <= 0.0 || hash_unit(ctx.seed) >= p {
        return;
    }
    let is_conifer = hash_unit(ctx.seed ^ 0x51) < ctx.conifer_share;
    let species = if is_conifer {
        "far_spruce"
    } else {
        "far_maple"
    };
    let pool_len = regional_tree_pool_len(ctx.region, species);
    let variant = ((hash_u32(ctx.seed ^ 0x72) as usize) % pool_len) as i32;
    let (lo, hi) = if is_conifer {
        (0.75_f32, 1.10_f32)
    } else {
        (0.80_f32, 1.15_f32)
    };
    let scale = f64::from(lo + (hi - lo) * hash_unit(ctx.seed ^ 0x93));
    let x = ctx.x_cell + (hash_unit(ctx.seed ^ 0xA4) - 0.5) * ctx.cell;
    let y = ctx.y_cell + (hash_unit(ctx.seed ^ 0xB5) - 0.5) * ctx.cell;
    let max_slope_deg = match ctx.region {
        FoliageRegion::AridDesert | FoliageRegion::Savanna => 50.0,
        _ => 45.0,
    };
    if far_forest_slope_deg(ctx.terrain, x, y) > max_slope_deg {
        return;
    }
    let fallback_z = ctx.terrain.sample_height_2m(x, y);
    let center_z = ctx
        .surface_sampler
        .and_then(|s| s.sample_z(x, y))
        .unwrap_or(fallback_z);
    if ctx.prop_index.is_some_and(|idx| {
        idx.blocks_buildings_with_z_window(
            x,
            y,
            center_z,
            FAR_FOREST_OBSTACLE_PAD_M,
            FAR_FOREST_OBSTACLE_MAX_BASE_ABOVE_M,
            FAR_FOREST_OBSTACLE_MAX_DEPTH_BELOW_M,
        )
    }) {
        return;
    }
    let seated_z = compute_tree_root_seated_z(
        ctx.surface_sampler,
        x,
        y,
        fallback_z,
        DEFAULT_TREE_TRUNK_RADIUS_M,
        scale as f32,
    )
    .min(center_z - 0.30);
    let z_cm = (f64::from(seated_z) - f64::from(ctx.shift_m[2])) * 100.0;
    let x_cm = (f64::from(x) - f64::from(ctx.shift_m[0])) * 100.0;
    let y_cm = -(f64::from(y) - f64::from(ctx.shift_m[1])) * 100.0;
    out.push(FoliageInstance {
        species: species.to_string(),
        mesh_index: variant,
        position_cm: [x_cm, y_cm, z_cm],
        yaw_deg: f64::from(hash_unit(ctx.seed ^ 0xC6)) * 360.0,
        scale,
    });
}

/// Route distance in meters for each grid cell coordinate (test/diagnostic helper).
#[must_use]
pub fn route_distance_grid(
    width: usize,
    height: usize,
    origin_m: [f32; 2],
    cell_m: f32,
    route: &[RoutePoint],
    max_dist_m: f32,
) -> Vec<f32> {
    let mut mask = vec![false; width * height];
    for p in route {
        let gx = ((p.pos.x as f32 - origin_m[0]) / cell_m).floor() as isize;
        let gy = ((p.pos.y as f32 - origin_m[1]) / cell_m).floor() as isize;
        if gx >= 0 && gy >= 0 && (gx as usize) < width && (gy as usize) < height {
            mask[gy as usize * width + gx as usize] = true;
        }
    }
    let mut d = edt_2d_exact(&mask, width, height, max_dist_m / cell_m);
    for v in &mut d {
        *v *= cell_m;
    }
    d
}

/// True for distant `FarTree` impostors and columnar desert cacti/euphorbias whose raw WRCG
/// instances often share identical orientation or uniform scale, creating clone/fence-post rows.
#[must_use]
pub(crate) fn is_silhouette_jitter_species(species: &str) -> bool {
    let up = species.to_ascii_uppercase();
    up.starts_with("FAR_")
        || up.contains("FARTREE")
        || up.contains("CACTUS")
        || up.contains("SAGUAR")
        || up.contains("EUPHORB")
}

fn silhouette_jitter_seed(species_hash: u32, m: &[f64; 16], idx_fallback: u32) -> u32 {
    let fold = |v: u64| (v as u32) ^ ((v >> 32) as u32);
    let qx = (m[12] * 100.0).round() as i64 as u64;
    let qy = (m[13] * 100.0).round() as i64 as u64;
    let qz = (m[14] * 100.0).round() as i64 as u64;
    let h = hash_u32(
        species_hash
            ^ fold(qx).wrapping_mul(73_856_093)
            ^ fold(qy).wrapping_mul(19_349_663)
            ^ fold(qz).wrapping_mul(83_492_791),
    );
    if h == 0 {
        hash_u32(idx_fallback.wrapping_mul(0x9E37_79B9))
    } else {
        h
    }
}

fn species_fnv1a_32(species: &str) -> u32 {
    let mut h = 0x811c_9dc5_u32;
    for b in species.bytes() {
        h ^= u32::from(b.to_ascii_uppercase());
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Maximum normalized tilt sine (`<= 0.20` rad) still eligible for silhouette jitter so
/// terrain-aligned WRCG cacti/euphorbias (`0.01..0.11`) are never skipped.
const SILHOUETTE_JITTER_MAX_TILT_SIN: f64 = 0.20;

fn write_base_tilted_jitter_matrix(
    m: &mut [f64; 16],
    base: [[f64; 3]; 3],
    yaw_deg: f64,
    pitch_deg: f64,
    roll_deg: f64,
    scale_xyz: [f64; 3],
) {
    let (sr, cr) = roll_deg.to_radians().sin_cos();
    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    // Row-vector UE5 FMatrix44d: R_jitter = R_x(roll) * R_y(pitch) * R_z(yaw), composed onto
    // the instance's existing terrain-aligned base basis so base slope tilt is preserved.
    let rj = [
        [cp * cy, cp * sy, -sp],
        [sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp],
        [cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp],
    ];
    for row in 0..3 {
        let sc = scale_xyz[row];
        for col in 0..3 {
            let v =
                rj[row][0] * base[0][col] + rj[row][1] * base[1][col] + rj[row][2] * base[2][col];
            m[row * 4 + col] = v * sc;
        }
        m[row * 4 + 3] = 0.0;
    }
    m[15] = 1.0;
}

/// Apply deterministic position+species-seeded `0..360°` yaw, `±4°` organic tilt, and independent
/// XY radius (`±12%`) / height (`±22%`) scale jitter to upright or terrain-tilted (`<= 0.20` rad)
/// `FarTree` and desert `CACTUS`/`SAGUAR`/`EUPHORB` HISM matrices while preserving base terrain tilt.
pub(crate) fn apply_silhouette_jitter_to_matrices(
    species: &str,
    matrices: &mut [[f64; 16]],
) -> bool {
    if !is_silhouette_jitter_species(species) || matrices.is_empty() {
        return false;
    }
    let species_hash = species_fnv1a_32(species);
    let mut modified = false;
    for (i, m) in matrices.iter_mut().enumerate() {
        let sx = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt().max(0.05);
        let sy = (m[4] * m[4] + m[5] * m[5] + m[6] * m[6]).sqrt().max(0.05);
        let sz = (m[8] * m[8] + m[9] * m[9] + m[10] * m[10]).sqrt().max(0.05);
        let is_near_upright = (m[2] / sx).abs() <= SILHOUETTE_JITTER_MAX_TILT_SIN
            && (m[6] / sy).abs() <= SILHOUETTE_JITTER_MAX_TILT_SIN
            && (m[8] / sz).abs() <= SILHOUETTE_JITTER_MAX_TILT_SIN
            && (m[9] / sz).abs() <= SILHOUETTE_JITTER_MAX_TILT_SIN;
        if !is_near_upright {
            continue;
        }
        let base = [
            [m[0] / sx, m[1] / sx, m[2] / sx],
            [m[4] / sy, m[5] / sy, m[6] / sy],
            [m[8] / sz, m[9] / sz, m[10] / sz],
        ];
        let seed = silhouette_jitter_seed(species_hash, m, i as u32);
        let yaw_deg = f64::from(hash_unit(seed ^ 0xA1)) * 360.0;
        let xy_mul = 0.88 + 0.24 * f64::from(hash_unit(seed ^ 0xB2));
        let h_mul = 0.78 + 0.44 * f64::from(hash_unit(seed ^ 0xC3));
        let pitch_deg = (f64::from(hash_unit(seed ^ 0xD4)) * 2.0 - 1.0) * 4.0;
        let roll_deg = (f64::from(hash_unit(seed ^ 0xE5)) * 2.0 - 1.0) * 4.0;
        write_base_tilted_jitter_matrix(
            m,
            base,
            yaw_deg,
            pitch_deg,
            roll_deg,
            [sx * xy_mul, sy * xy_mul, sz * h_mul],
        );
        modified = true;
    }
    modified
}

const PROP_OBSTACLE_CELL_M: f64 = 16.0;
const GRASS_OBSTACLE_PAD_M: f32 = 0.20;
const VEHICLE_SHRUB_OBSTACLE_PAD_M: f64 = 3.0;
const GRASS_OBSTACLE_MAX_BASE_ABOVE_M: f64 = 1.0;
const GRASS_OBSTACLE_MAX_DEPTH_BELOW_M: f64 = 0.5;
const FAR_FOREST_OBSTACLE_PAD_M: f32 = 2.0;
const FAR_FOREST_OBSTACLE_MAX_BASE_ABOVE_M: f64 = 3.0;
const FAR_FOREST_OBSTACLE_MAX_DEPTH_BELOW_M: f64 = 2.0;
const ROCK_SPLAT_GRASS_MAX_SLOPE_DEG: f32 = 28.0;
const WIDE_GRASS_MAX_UNGUARDED_RADIUS_M: f32 = 0.80;
const WIDE_GRASS_MAX_SLOPE_DEG: f32 = 22.0;
const WIDE_GRASS_MIN_NORMAL_Z: f32 = 0.927;
const WIDE_GROUNDCOVER_FULL_CLEAR_RADIUS_M: f32 = 0.65;
const COMPACT_TUFT_FALLBACK_MAX_RADIUS_M: f32 = 0.60;
const WIDE_GRASS_RIM_MAX_PROBE_M: f32 = 4.5;
const WIDE_GRASS_RIM_MID_RING_THRESHOLD_M: f32 = 1.8;
const WIDE_GRASS_MAX_POST_SINK_DROP_M: f32 = 0.18;
const WIDE_GRASS_MAX_RAW_DROP_M: f32 = 0.25;
/// Minimum upward surface normal Z (`cos(36.87°) = 0.80`) allowing grass placement; rejects
/// steep banks, retaining walls, and cliffs so tufts never jut or hover off embankments.
pub const GRASS_MIN_NORMAL_Z: f32 = 0.80;

#[derive(Clone, Copy)]
struct ObstacleZWindow {
    max_base_above_m: f64,
    max_depth_below_m: f64,
    buildings_only: bool,
}

struct PropObstacleIndex<'a> {
    obstacles: &'a [PropObstacleObb],
    cells: HashMap<(i32, i32), Vec<usize>>,
}

impl<'a> PropObstacleIndex<'a> {
    fn build(obstacles: &'a [PropObstacleObb]) -> Self {
        let mut cells: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        for (idx, obb) in obstacles.iter().enumerate() {
            let extra_pad = if obb.is_vehicle {
                VEHICLE_SHRUB_OBSTACLE_PAD_M
            } else {
                2.0
            };
            let rx = (obb.half_extents_m[0] * obb.axis_x_xy[0].abs()
                + obb.half_extents_m[1] * obb.axis_y_xy[0].abs())
                + extra_pad;
            let ry = (obb.half_extents_m[0] * obb.axis_x_xy[1].abs()
                + obb.half_extents_m[1] * obb.axis_y_xy[1].abs())
                + extra_pad;
            let cx0 = ((obb.center_xy_m[0] - rx) / PROP_OBSTACLE_CELL_M).floor() as i32;
            let cx1 = ((obb.center_xy_m[0] + rx) / PROP_OBSTACLE_CELL_M).floor() as i32;
            let cy0 = ((obb.center_xy_m[1] - ry) / PROP_OBSTACLE_CELL_M).floor() as i32;
            let cy1 = ((obb.center_xy_m[1] + ry) / PROP_OBSTACLE_CELL_M).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    cells.entry((cx, cy)).or_default().push(idx);
                }
            }
        }
        Self { obstacles, cells }
    }

    fn blocks(&self, x_m: f32, y_m: f32, z_m: f32, pad_m: f32) -> bool {
        if self.obstacles.is_empty() {
            return false;
        }
        let cx = (f64::from(x_m) / PROP_OBSTACLE_CELL_M).floor() as i32;
        let cy = (f64::from(y_m) / PROP_OBSTACLE_CELL_M).floor() as i32;
        let Some(indices) = self.cells.get(&(cx, cy)) else {
            return false;
        };
        indices.iter().any(|&i| {
            self.obstacles[i].contains_standing_person(
                f64::from(x_m),
                f64::from(y_m),
                f64::from(z_m),
                f64::from(pad_m),
            )
        })
    }

    fn blocks_shrub(&self, x_m: f32, y_m: f32, z_m: f32, pad_m: f32) -> bool {
        if self.obstacles.is_empty() {
            return false;
        }
        let cx = (f64::from(x_m) / PROP_OBSTACLE_CELL_M).floor() as i32;
        let cy = (f64::from(y_m) / PROP_OBSTACLE_CELL_M).floor() as i32;
        let Some(indices) = self.cells.get(&(cx, cy)) else {
            return false;
        };
        indices.iter().any(|&i| {
            let obb = &self.obstacles[i];
            let eff_pad = if obb.is_vehicle {
                f64::from(pad_m).max(VEHICLE_SHRUB_OBSTACLE_PAD_M)
            } else {
                f64::from(pad_m)
            };
            obb.contains_standing_person(f64::from(x_m), f64::from(y_m), f64::from(z_m), eff_pad)
        })
    }

    fn blocks_grass(&self, x_m: f32, y_m: f32, ground_z_m: f32, pad_m: f32) -> bool {
        self.blocks_with_z_window(
            x_m,
            y_m,
            ground_z_m,
            pad_m,
            ObstacleZWindow {
                max_base_above_m: GRASS_OBSTACLE_MAX_BASE_ABOVE_M,
                max_depth_below_m: GRASS_OBSTACLE_MAX_DEPTH_BELOW_M,
                buildings_only: false,
            },
        )
    }

    fn blocks_buildings_with_z_window(
        &self,
        x_m: f32,
        y_m: f32,
        ground_z_m: f32,
        pad_m: f32,
        max_base_above_m: f64,
        max_depth_below_m: f64,
    ) -> bool {
        self.blocks_with_z_window(
            x_m,
            y_m,
            ground_z_m,
            pad_m,
            ObstacleZWindow {
                max_base_above_m,
                max_depth_below_m,
                buildings_only: true,
            },
        )
    }

    fn blocks_with_z_window(
        &self,
        x_m: f32,
        y_m: f32,
        ground_z_m: f32,
        pad_m: f32,
        window: ObstacleZWindow,
    ) -> bool {
        if self.obstacles.is_empty() {
            return false;
        }
        let cx = (f64::from(x_m) / PROP_OBSTACLE_CELL_M).floor() as i32;
        let cy = (f64::from(y_m) / PROP_OBSTACLE_CELL_M).floor() as i32;
        let Some(indices) = self.cells.get(&(cx, cy)) else {
            return false;
        };
        let x = f64::from(x_m);
        let y = f64::from(y_m);
        let gz = f64::from(ground_z_m);
        let pad = f64::from(pad_m);
        indices.iter().any(|&i| {
            let obb = &self.obstacles[i];
            if window.buildings_only && !obb.is_building {
                return false;
            }
            if obb.min_z_m > gz + window.max_base_above_m
                || obb.max_z_m < gz - window.max_depth_below_m
            {
                return false;
            }
            let dx = x - obb.center_xy_m[0];
            let dy = y - obb.center_xy_m[1];
            let lx = (dx * obb.axis_x_xy[0] + dy * obb.axis_x_xy[1]).abs();
            let ly = (dx * obb.axis_y_xy[0] + dy * obb.axis_y_xy[1]).abs();
            lx <= obb.half_extents_m[0] + pad && ly <= obb.half_extents_m[1] + pad
        })
    }
}

fn cell_layer_flags(grid: &SplatGrassGrid<'_>, idx: usize) -> GroundcoverLayerFlags {
    if let Some(flags) = grid.layer_flags {
        return flags.get(idx).copied().unwrap_or_default();
    }
    if grid.layer_classes[idx] == GroundcoverClass::Blocked {
        GroundcoverLayerFlags::empty()
    } else {
        GroundcoverLayerFlags::from_bits(GroundcoverLayerFlags::STONY)
    }
}

fn extra_stone_density_mult(region: FoliageRegion) -> f32 {
    match region {
        FoliageRegion::AridDesert => 1.8,
        FoliageRegion::Savanna => 1.4,
        FoliageRegion::CentralEurope
        | FoliageRegion::Mediterranean
        | FoliageRegion::Portugal
        | FoliageRegion::Wales
        | FoliageRegion::NordicSnow
        | FoliageRegion::EastAsia
        | FoliageRegion::TemperateRainforest
        | FoliageRegion::Alpine => 1.0,
    }
}

/// Neutral pebble and rock scatter multipliers on `RED_SCARPS` / `ROCKY_SOIL` / cliff layers
/// so Mediterranean/gravel scarp walls are not flooded with chalk-white limestone boulders.
const ROCKY_VERGE_STONE_MULT: f32 = 1.0;
const ROCKY_VERGE_ROCK_MULT: f32 = 1.0;

/// Build horizontal stone/rock exclusion OBBs along every [`wrcg_formats::stage_extract::ClothFenceIr`]
/// segment (`half_width = 0.85 m`) so `gc_rock` / `gc_stone` never clip through netting fences.
#[must_use]
pub fn build_cloth_fence_rock_obstacles(
    cloth_fences: &[wrcg_formats::stage_extract::ClothFenceIr],
) -> Vec<PropObstacleObb> {
    const FENCE_ROCK_HALF_WIDTH_M: f64 = 0.85;
    let mut out = Vec::new();
    for fence in cloth_fences {
        let fence_h = f64::from(fence.height_m.max(1.2));
        for seg in fence.points_wrcg_m.windows(2) {
            let p0 = [
                f64::from(seg[0][0]),
                f64::from(seg[0][1]),
                f64::from(seg[0][2]),
            ];
            let p1 = [
                f64::from(seg[1][0]),
                f64::from(seg[1][1]),
                f64::from(seg[1][2]),
            ];
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let seg_len = dx.hypot(dy);
            if !seg_len.is_finite() || seg_len < 0.05 {
                continue;
            }
            let ux = dx / seg_len;
            let uy = dy / seg_len;
            out.push(PropObstacleObb {
                center_xy_m: [f64::midpoint(p0[0], p1[0]), f64::midpoint(p0[1], p1[1])],
                axis_x_xy: [ux, uy],
                axis_y_xy: [-uy, ux],
                half_extents_m: [seg_len * 0.5 + 0.35, FENCE_ROCK_HALF_WIDTH_M],
                min_z_m: p0[2].min(p1[2]) - 0.5,
                max_z_m: p0[2].max(p1[2]) + fence_h + 0.5,
                is_building: false,
                is_vehicle: false,
            });
        }
    }
    out
}

fn allows_extra_on_layer(
    region: FoliageRegion,
    def_id: &str,
    flags: GroundcoverLayerFlags,
) -> bool {
    !(region == FoliageRegion::CentralEurope
        && def_id == "gc_rock"
        && !(flags.is_rocky() || flags.is_scarp() || flags.is_bare_verge()))
}

fn splat_extra_density_with_verge(
    def: &GroundcoverSpeciesDef,
    cls: GroundcoverClass,
    flags: GroundcoverLayerFlags,
    route_dist_m: f32,
    road_dist_m: f32,
    stone_mult: f32,
    non_med_verge_suppress_m: Option<f32>,
) -> f32 {
    if !route_dist_m.is_finite() || route_dist_m > SPLAT_EXTRAS_MAX_DIST_M {
        return 0.0;
    }
    let rocky_or_scarp = flags.is_rocky() || flags.is_scarp();
    match def.id {
        "gc_stone" => {
            if !flags.allows_stones() {
                return 0.0;
            }
            let edge = if road_dist_m.is_finite() {
                STONE_EDGE_DENSITY * (-road_dist_m.max(0.0) / STONE_DECAY_M).exp()
            } else {
                0.0
            };
            let base = if route_dist_m <= STONE_MAX_ROUTE_M {
                STONE_BASE_DENSITY
            } else {
                0.0
            };
            let rocky_mult = if rocky_or_scarp {
                ROCKY_VERGE_STONE_MULT
            } else {
                1.0
            };
            (edge + base) * stone_mult * rocky_mult
        }
        "gc_rock" => {
            if !flags.allows_stones() {
                return 0.0;
            }
            let band = if road_dist_m.is_finite()
                && (ROCK_BAND_MIN_M..=ROCK_BAND_MAX_M).contains(&road_dist_m)
            {
                ROCK_BAND_DENSITY
            } else {
                0.0
            };
            let base = if route_dist_m <= STONE_MAX_ROUTE_M {
                ROCK_BASE_DENSITY
            } else {
                0.0
            };
            let rocky_mult = if rocky_or_scarp {
                ROCKY_VERGE_ROCK_MULT
            } else {
                1.0
            };
            (band + base) * stone_mult * rocky_mult
        }
        _ => {
            let suppress_edge = non_med_verge_suppress_m
                .is_some_and(|cutoff| road_dist_m.is_finite() && road_dist_m < cutoff);
            let fade = splat_grass_fade(route_dist_m);
            let mut density = if let Some(ci) = cls.weight_index()
                && fade > 0.0
                && def.weights[ci] > 0.0
            {
                let verge = if !suppress_edge && road_dist_m.is_finite() {
                    splat_grass_verge_boost(road_dist_m)
                } else {
                    1.0
                };
                def.weights[ci] * fade * verge
            } else {
                0.0
            };
            if !suppress_edge
                && flags.is_bare_verge()
                && def.verge_mix_weight > 0.0
                && road_dist_m.is_finite()
            {
                let edge = (1.0 - road_dist_m.max(0.0) / 6.0).clamp(0.0, 1.0);
                density += def.verge_mix_weight * edge;
            }
            density
        }
    }
}

/// Road-edge margin and footprint share for procedural shrubs/stones/rocks: shrubs keep
/// `0.15 m`, while stones/pebbles (`gc_stone*`, `SM_Rock*`, `SM_Pebble*`) clear `1.20 m` and
/// larger `gc_rock` boulders clear `1.25 m` so concrete gutter curbs and paved lips stay clean.
pub const GROUNDCOVER_ROAD_CLEAR_M: f32 = 0.15;
pub const GROUNDCOVER_STONE_ROAD_CLEAR_M: f32 = 1.20;
pub const GROUNDCOVER_ROCK_ROAD_CLEAR_M: f32 = 1.25;
/// Strict minimum upward surface normal Z (`normal_z >= 0.80`, `<= ~36.9 deg`) for scatter stones
/// and rocks so `gc_stone`/`gc_rock` never paste onto vertical dirt/scarp walls.
pub const GROUNDCOVER_STONE_MIN_NORMAL_Z: f32 = 0.80;
pub const GROUNDCOVER_SHRUB_FOOTPRINT_SHARE: f32 = 0.55;
pub const GROUNDCOVER_ROCK_FOOTPRINT_SHARE: f32 = 0.65;

/// True for stone/pebble groundcover IDs or stock/WRCG mesh names (`gc_stone*`, `gc_rock*`,
/// `SM_Rock*`, `PEBBLES_M_*`, `*pebble*`) that require widened clearance from paved road edges
/// and curbs.
#[must_use]
pub fn is_stone_or_pebble_groundcover(name: &str) -> bool {
    let base = name
        .rsplit(['/', '\\', '.'])
        .next()
        .unwrap_or(name)
        .to_ascii_lowercase();
    base.starts_with("gc_stone")
        || base.starts_with("gc_rock")
        || base.starts_with("sm_rock")
        || base.starts_with("sm_pebble")
        || base.contains("pebble")
}

/// Effective vertical sink (cm; negative lifts) for a groundcover mesh variant at `scale`.
///
/// Top-pivoted ground creepers whose entire local bbox lies at or below `z = 0` (such as
/// `SM_BroomCreeper01..05`, `z ∈ [-24.85..0.00] cm`) are lifted so their foliage sits visibly
/// above ground while staying embedded with zero floating. Small stones/rocks cap sink at 20 %
/// of exposed local top height so low-scale stones (`0.6..0.9`) stay clearly visible.
#[must_use]
pub fn groundcover_variant_sink_cm(
    def: &GroundcoverSpeciesDef,
    variant: &GroundcoverMeshVariant,
    scale: f32,
) -> f32 {
    let sc = scale.max(0.05);
    let z_bot = (variant.origin_cm[2] - variant.extent_cm[2]) as f32;
    let z_top = (variant.origin_cm[2] + variant.extent_cm[2]) as f32;
    if z_top <= 0.5 {
        let height_cm = (z_top - z_bot).max(0.1) * sc;
        let embed_cm = 1.5_f32.min(0.4 * height_cm);
        let max_lift = ((-variant.origin_cm[2] as f32) + 2.0) * sc;
        let lift_cm = ((-z_bot * sc) - embed_cm).min(max_lift).max(0.0);
        return -lift_cm;
    }
    if def.kind == GroundcoverKind::Rock {
        return def.sink_cm.min((0.20 * z_top * sc).max(0.5));
    }
    def.sink_cm
}

fn sample_poisson(lambda: f32, seed: u32) -> usize {
    if !lambda.is_finite() || lambda <= 0.0 {
        return 0;
    }
    if lambda > 12.0 {
        let u = hash_unit(seed);
        return lambda.floor() as usize + usize::from(u < lambda.fract());
    }
    let limit = (-lambda).exp();
    let mut prod = 1.0_f32;
    let mut k = 0usize;
    let mut state = seed;
    loop {
        state = state.wrapping_add(0x9E37_79B9);
        let u = hash_unit(state).max(1e-7);
        prod *= u;
        if prod <= limit || k >= 64 {
            return k;
        }
        k += 1;
    }
}

struct ExtraEmitCtx<'a> {
    grid: &'a SplatGrassGrid<'a>,
    prop_index: &'a PropObstacleIndex<'a>,
    rock_index: &'a PropObstacleIndex<'a>,
    def: &'a GroundcoverSpeciesDef,
    seed: u32,
    gx: usize,
    gy: usize,
    slope: f32,
    non_med_gravel_road_clear_m: Option<f32>,
}

fn extra_road_clear_m(def: &GroundcoverSpeciesDef) -> f32 {
    if def.kind == GroundcoverKind::Rock {
        if def.id.starts_with("gc_stone") {
            GROUNDCOVER_STONE_ROAD_CLEAR_M
        } else {
            GROUNDCOVER_ROCK_ROAD_CLEAR_M
        }
    } else if is_stone_or_pebble_groundcover(def.id) {
        GROUNDCOVER_STONE_ROAD_CLEAR_M
    } else {
        GROUNDCOVER_ROAD_CLEAR_M
    }
}

fn extra_clearance_params(
    def: &GroundcoverSpeciesDef,
    non_med_gravel_road_clear_m: Option<f32>,
) -> (f32, f32) {
    let road_clear_m = if let Some(non_med_clear_m) = non_med_gravel_road_clear_m
        && def.kind == GroundcoverKind::Shrub
    {
        extra_road_clear_m(def).max(non_med_clear_m)
    } else {
        extra_road_clear_m(def)
    };
    let foot_share = if def.kind == GroundcoverKind::Rock {
        GROUNDCOVER_ROCK_FOOTPRINT_SHARE
    } else if non_med_gravel_road_clear_m.is_some() {
        GROUNDCOVER_SHRUB_FOOTPRINT_SHARE.max(SPLAT_GRASS_NON_MED_GRAVEL_FOOTPRINT_SHARE)
    } else {
        GROUNDCOVER_SHRUB_FOOTPRINT_SHARE
    };
    (road_clear_m, foot_share)
}

fn emit_splat_extra_instance(ctx: &ExtraEmitCtx<'_>, out: &mut Vec<FoliageInstance>) {
    let def = ctx.def;
    if ctx.slope > def.max_slope_deg {
        return;
    }
    let is_stone = def.kind == GroundcoverKind::Rock || is_stone_or_pebble_groundcover(def.id);
    if is_stone && ctx.slope.to_radians().cos() < GROUNDCOVER_STONE_MIN_NORMAL_Z {
        return;
    }
    let variant_idx = (hash_u32(ctx.seed ^ 0x3D) as usize) % def.variant_count();
    let variant = def.resolve_variant(variant_idx);
    let scale_u = f64::from(hash_unit(ctx.seed ^ 0x51));
    let scale = (f64::from(def.scale[0])
        + f64::from(def.scale[1] - def.scale[0]) * scale_u.powf(1.3))
    .max(0.05) as f32;
    let (x, y) = jittered_grid_xy(
        ctx.grid,
        ctx.gx,
        ctx.gy,
        ctx.seed,
        def.kind == GroundcoverKind::Shrub,
    );
    let idx = ctx.gy * ctx.grid.width + ctx.gx;
    let fallback_z = ctx.grid.heights_m[idx];
    let (ground_z, ground_nrm_z) = ctx
        .grid
        .surface_sampler
        .and_then(|s| s.sample_z_and_normal(x, y))
        .map_or((fallback_z, None), |(z, n)| (z, Some(n[2])));
    if is_stone && ground_nrm_z.is_some_and(|nz| nz < GROUNDCOVER_STONE_MIN_NORMAL_Z) {
        return;
    }
    if has_cliff_rim_drop(ctx.grid, x, y, ground_z) {
        return;
    }
    let non_med_clear_m = ctx
        .non_med_gravel_road_clear_m
        .filter(|_| is_at_gravel_shoulder_elevation(ctx.grid.road_clearance, x, y, ground_z));
    let (road_clear_m, foot_share) = extra_clearance_params(def, non_med_clear_m);
    let (clearance, min_road_clear) = match ctx.grid.road_clearance {
        Some(field) if field.has_road => {
            let d = field.sample_dist_3d_m(x, y, ground_z);
            let d = if is_stone {
                d.min(field.sample_curb_dist_3d_m(x, y, ground_z))
            } else {
                d
            };
            (d, road_clear_m)
        }
        _ if ctx.grid.has_road_collision => (ctx.grid.road_dist_m[idx], road_clear_m),
        _ => (
            ctx.grid.road_dist_m[idx],
            SPLAT_GRASS_FALLBACK_ROUTE_CLEAR_M,
        ),
    };
    let reach_m = variant.radius_m.max(variant.max_horizontal_reach_m());
    let foot = foot_share * reach_m * scale;
    if clearance < min_road_clear + foot {
        return;
    }
    let normal_z = ground_nrm_z.unwrap_or_else(|| ctx.slope.to_radians().cos());
    let variant_height_m = (variant.extent_cm[2] * 2.0 * 0.01) as f32;
    if !clears_curb_slope_reach(
        ctx.grid.road_clearance,
        [x, y, ground_z],
        normal_z,
        reach_m,
        variant_height_m,
        scale,
    ) {
        return;
    }
    let blocked_by_prop = if def.kind == GroundcoverKind::Shrub {
        ctx.prop_index.blocks_shrub(x, y, ground_z, foot)
    } else {
        ctx.prop_index.blocks(x, y, ground_z, foot)
    };
    if blocked_by_prop || (is_stone && ctx.rock_index.blocks(x, y, ground_z, foot)) {
        return;
    }
    let yaw_deg = f64::from(hash_unit(ctx.seed ^ 0xC3)) * 360.0;
    let eff_sink_cm = groundcover_variant_sink_cm(def, &variant, scale);
    let z_cm = snap_groundcover_z_to_terrain_cm(
        ctx.grid.surface_sampler,
        x,
        y,
        fallback_z,
        ctx.grid.shift_m[2],
        eff_sink_cm,
    );
    let x_cm = (f64::from(x) - f64::from(ctx.grid.shift_m[0])) * 100.0;
    let y_cm = -(f64::from(y) - f64::from(ctx.grid.shift_m[1])) * 100.0;
    out.push(FoliageInstance {
        species: def.id.to_string(),
        mesh_index: variant_idx as i32,
        position_cm: [x_cm, y_cm, z_cm],
        yaw_deg,
        scale: f64::from(scale),
    });
}

/// Scatter procedural non-grass groundcover (`gc_willow`, `gc_broom`, `gc_stone`, `gc_rock`)
/// using `_internal/wr_groundcover.py`'s density, verge-mix, stone-edge, and rock-band rules on
/// its own budget (`SPLAT_GROUNDCOVER_EXTRAS_BUDGET`), checking every jittered instance against
/// the 0.5 m `RoadClearanceField` and solid prop OBBs.
pub fn generate_splat_groundcover_extras(
    grid: &SplatGrassGrid<'_>,
    region: FoliageRegion,
    out: &mut Vec<FoliageInstance>,
) -> usize {
    generate_splat_groundcover_extras_with_options(grid, region, SplatGrassOptions::default(), out)
}

fn extra_expected_count(
    grid: &SplatGrassGrid<'_>,
    region: FoliageRegion,
    roster: &[GroundcoverSpeciesDef],
    stone_mult: f32,
    non_med_verge_suppress_m: Option<f32>,
) -> f64 {
    let cell_area = grid.cell_m * grid.cell_m;
    let mut expected = 0.0f64;
    for idx in 0..(grid.width * grid.height) {
        let cls = grid.layer_classes[idx];
        let flags = cell_layer_flags(grid, idx);
        let rd = grid.route_dist_m[idx];
        let dr = grid.road_dist_m[idx];
        let cell_suppress_m = cell_non_med_verge_suppress_m(
            grid,
            idx % grid.width,
            idx / grid.width,
            dr,
            non_med_verge_suppress_m,
        );
        for def in roster {
            if !allows_extra_on_layer(region, def.id, flags) {
                continue;
            }
            expected += f64::from(
                splat_extra_density_with_verge(
                    def,
                    cls,
                    flags,
                    rd,
                    dr,
                    stone_mult,
                    cell_suppress_m,
                ) * cell_area,
            );
        }
    }
    expected
}

/// Variant of [`generate_splat_groundcover_extras`] accepting [`SplatGrassOptions`] so
/// non-Mediterranean gravel stages widen shrub clearance ([`non_med_gravel_road_clear_m`] +
/// `0.75 * reach`) and suppress near-edge bare-gravel verge spikes while keeping Mediterranean
/// (`gr_ss3`) behavior unchanged.
pub fn generate_splat_groundcover_extras_with_options(
    grid: &SplatGrassGrid<'_>,
    region: FoliageRegion,
    options: SplatGrassOptions,
    out: &mut Vec<FoliageInstance>,
) -> usize {
    let roster = regional_groundcover_extras_roster(region);
    let width = grid.width;
    let height = grid.height;
    if width == 0 || height == 0 || roster.is_empty() {
        return 0;
    }
    let non_med_gravel_clear =
        options.non_med_gravel_shoulder_clear && !options.gravel_verge_clearance;
    let non_med_clear_m = non_med_gravel_clear.then_some(non_med_gravel_road_clear_m(region));
    let non_med_verge_suppress_m =
        non_med_gravel_clear.then_some(non_med_gravel_verge_suppress_m(region));
    let cell_area = grid.cell_m * grid.cell_m;
    let stone_mult = extra_stone_density_mult(region);
    let expected = extra_expected_count(grid, region, roster, stone_mult, non_med_verge_suppress_m);
    let budget = SPLAT_GROUNDCOVER_EXTRAS_BUDGET.max(1);
    let budget_scale = if expected > budget as f64 * 0.97 {
        (budget as f64 * 0.97 / expected) as f32
    } else {
        1.0
    };
    let prop_index = PropObstacleIndex::build(grid.prop_obstacles);
    let rock_index = PropObstacleIndex::build(grid.rock_obstacles);
    let start_len = out.len();
    let rows: Vec<Vec<FoliageInstance>> = (0..height)
        .into_par_iter()
        .map(|gy| {
            let mut row_out = Vec::new();
            for gx in 0..width {
                let idx = gy * width + gx;
                let cls = grid.layer_classes[idx];
                let flags = cell_layer_flags(grid, idx);
                let rd = grid.route_dist_m[idx];
                let dr = grid.road_dist_m[idx];
                let cell_suppress_m =
                    cell_non_med_verge_suppress_m(grid, gx, gy, dr, non_med_verge_suppress_m);
                let slope =
                    splat_cell_slope_deg(grid.heights_m, width, height, gx, gy, grid.cell_m);
                for (si, def) in roster.iter().enumerate() {
                    if !allows_extra_on_layer(region, def.id, flags) {
                        continue;
                    }
                    let p = splat_extra_density_with_verge(
                        def,
                        cls,
                        flags,
                        rd,
                        dr,
                        stone_mult,
                        cell_suppress_m,
                    ) * cell_area
                        * budget_scale;
                    if p <= 0.0 {
                        continue;
                    }
                    let seed = hash_u32(
                        (gx as u32).wrapping_mul(73_856_093)
                            ^ (gy as u32).wrapping_mul(19_349_663)
                            ^ ((si + 64) as u32).wrapping_mul(83_492_791),
                    );
                    let count = sample_poisson(p, seed);
                    for k in 0..count {
                        emit_splat_extra_instance(
                            &ExtraEmitCtx {
                                grid,
                                prop_index: &prop_index,
                                rock_index: &rock_index,
                                def,
                                seed: seed.wrapping_add((k as u32 + 1).wrapping_mul(0x9E37_79B9)),
                                gx,
                                gy,
                                slope,
                                non_med_gravel_road_clear_m: non_med_clear_m,
                            },
                            &mut row_out,
                        );
                    }
                }
            }
            row_out
        })
        .collect();
    for row in rows {
        out.extend(row);
    }
    out.len() - start_len
}

struct RouteBandIndex {
    cell_cm: f64,
    buckets: HashMap<(i32, i32), Vec<[f64; 2]>>,
}

impl RouteBandIndex {
    fn new(route_ue_cm: &[[f64; 3]], cell_cm: f64) -> Self {
        let cell_cm = cell_cm.max(100.0);
        let inv = 1.0 / cell_cm;
        let mut buckets: HashMap<(i32, i32), Vec<[f64; 2]>> = HashMap::new();
        for p in route_ue_cm {
            let key = ((p[0] * inv).floor() as i32, (p[1] * inv).floor() as i32);
            buckets.entry(key).or_default().push([p[0], p[1]]);
        }
        Self { cell_cm, buckets }
    }

    fn within(&self, pos_cm: [f64; 3], max_dist_cm: f64) -> bool {
        if self.buckets.is_empty() || !max_dist_cm.is_finite() || max_dist_cm < 0.0 {
            return false;
        }
        let max_d2 = max_dist_cm * max_dist_cm;
        let inv = 1.0 / self.cell_cm;
        let gx = (pos_cm[0] * inv).floor() as i32;
        let gy = (pos_cm[1] * inv).floor() as i32;
        let span = (max_dist_cm * inv).ceil() as i32;
        for dy in -span..=span {
            for dx in -span..=span {
                if let Some(pts) = self.buckets.get(&(gx + dx, gy + dy)) {
                    for rp in pts {
                        let rx = pos_cm[0] - rp[0];
                        let ry = pos_cm[1] - rp[1];
                        if rx * rx + ry * ry <= max_d2 {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    fn nearest_dist_cm(&self, pos_cm: [f64; 3], max_dist_cm: f64) -> Option<f64> {
        if self.buckets.is_empty() || !max_dist_cm.is_finite() || max_dist_cm < 0.0 {
            return None;
        }
        let max_d2 = max_dist_cm * max_dist_cm;
        let mut best_d2 = f64::INFINITY;
        let inv = 1.0 / self.cell_cm;
        let gx = (pos_cm[0] * inv).floor() as i32;
        let gy = (pos_cm[1] * inv).floor() as i32;
        let span = (max_dist_cm * inv).ceil() as i32;
        for dy in -span..=span {
            for dx in -span..=span {
                if let Some(pts) = self.buckets.get(&(gx + dx, gy + dy)) {
                    for rp in pts {
                        let rx = pos_cm[0] - rp[0];
                        let ry = pos_cm[1] - rp[1];
                        let d2 = rx * rx + ry * ry;
                        if d2 <= max_d2 && d2 < best_d2 {
                            best_d2 = d2;
                        }
                    }
                }
            }
        }
        best_d2.is_finite().then(|| best_d2.sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foliage_partition_routes_grass_replaceable_saplings_and_trees() {
        let route_ue_cm: Vec<[f64; 3]> = (0..=100)
            .map(|i| [f64::from(i) * 100.0, 0.0, 0.0])
            .collect();

        let instances = vec![
            // Grass in cell (0, 0, 0)
            FoliageInstance {
                species: "wild_grass_01".into(),
                mesh_index: 0,
                position_cm: [1_000.0, 500.0, 0.0],
                yaw_deg: 12.0,
                scale: 1.0,
            },
            // Grass in cell (1, 0, 0) (past 25,600 cm)
            FoliageInstance {
                species: "groundcover".into(),
                mesh_index: 0,
                position_cm: [27_000.0, 400.0, 0.0],
                yaw_deg: 45.0,
                scale: 0.9,
            },
            // Roadside bush within 12 m -> ReplaceableFoliageISMC!
            FoliageInstance {
                species: "Boxthorn".into(),
                mesh_index: 0,
                position_cm: [3_000.0, 600.0, 0.0],
                yaw_deg: 0.0,
                scale: 0.7,
            },
            // Roadside small pine sapling (scale <= 0.85) -> ReplaceableFoliageISMC!
            FoliageInstance {
                species: "AleppoPine".into(),
                mesh_index: 1,
                position_cm: [4_000.0, -800.0, 0.0],
                yaw_deg: 30.0,
                scale: 0.65,
            },
            // Mature roadside oak (scale > 0.85) -> InstancedFoliageActor + trunk capsule!
            FoliageInstance {
                species: "Oak".into(),
                mesh_index: 2,
                position_cm: [5_000.0, 900.0, 0.0],
                yaw_deg: 90.0,
                scale: 1.25,
            },
            // Far off-road bush (30 m away) -> InstancedFoliageActor (not replaceable roadside)
            FoliageInstance {
                species: "Boxthorn".into(),
                mesh_index: 0,
                position_cm: [5_000.0, 3_000.0, 0.0],
                yaw_deg: 0.0,
                scale: 0.7,
            },
        ];

        let plan = partition_stage_foliage(&instances, &route_ue_cm);
        assert_eq!(plan.grass_containers.len(), 2);
        assert_eq!(plan.total_grass_instances(), 2);
        for gc in &plan.grass_containers {
            assert_eq!(gc.component_class, "CustomGrassRegistererComponent");
            assert_eq!(gc.start_cull_cm, GRASS_START_CULL_CM);
            assert_eq!(gc.end_cull_cm, GRASS_END_CULL_CM);
            assert!(!gc.flags.cast_shadow());
            assert!(!gc.flags.affect_distance_field_lighting());
            assert!(gc.flags.enable_density_scaling());
            assert!(gc.flags.use_rvt_base_color());
            assert!(gc.flags.interactive_grass_enabled());
        }
        assert_eq!(
            plan.grass_containers[0].actor_name,
            "PCGGrassContainer_25600_0_0_0"
        );
        assert_eq!(
            plan.grass_containers[1].actor_name,
            "PCGGrassContainer_25600_1_0_0"
        );

        assert_eq!(plan.total_replaceable_instances(), 2);
        assert_eq!(plan.total_tree_instances(), 2);

        // Trunk capsules should extract the roadside mature Oak (within 15 m), skipping far off-road 30 m bush!
        let capsules = extract_tree_trunk_capsules(&plan, &route_ue_cm, 1_500.0, 100);
        assert_eq!(capsules.len(), 1);
        assert!(capsules[0].1.radius > 20.0);
        assert!(capsules[0].1.half_height() > 200.0);
    }

    fn test_layer(index: u8, name: &str) -> PlmTerrainLayer {
        PlmTerrainLayer {
            index,
            name: name.to_string(),
            diffuse_map: None,
            normal_map: None,
            physics_material: None,
            tint_rgba: [1.0; 4],
            roughness: 0.8,
            specular: 0.5,
        }
    }

    fn flat_terrain(size_m: f32, mesh_cell_m: f32) -> ExtractedTerrain {
        let n2 = (size_m / 2.0).round() as usize + 1;
        let cells = (size_m / mesh_cell_m).round() as usize;
        ExtractedTerrain {
            level: "TEST".to_string(),
            pws_path: String::new(),
            origin_xy_m: [0.0, 0.0],
            height_2m_cell_m: 2.0,
            height_2m_width: n2,
            height_2m_height: n2,
            heights_2m: vec![10.0; n2 * n2],
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
            positions: Vec::new(),
            triangles: Vec::new(),
            tri_layers: vec![0u8; cells * cells * 2],
            mesh_window_m: [0.0, 0.0, size_m],
            mesh_cell_m,
            decoded_tile_count: 0,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
        }
    }

    fn grass_grid<'a>(
        route_dist: &'a [f32],
        road_dist: &'a [f32],
        classes: &'a [GroundcoverClass],
        heights: &'a [f32],
        width: usize,
        height: usize,
        has_road_collision: bool,
    ) -> SplatGrassGrid<'a> {
        SplatGrassGrid {
            origin_m: [0.0, 0.0],
            cell_m: 1.0,
            width,
            height,
            route_dist_m: route_dist,
            road_dist_m: road_dist,
            layer_classes: classes,
            layer_flags: None,
            heights_m: heights,
            has_road_collision,
            road_clearance: None,
            prop_obstacles: &[],
            rock_obstacles: &[],
            surface_sampler: None,
            shift_m: [0.0; 3],
            budget: 200_000,
        }
    }

    fn assert_regional_stage_hint_mappings() {
        for (hint, expected) in [
            ("GB_WALESGB", FoliageRegion::Wales),
            ("SSS_DE_PANZERPLATTE", FoliageRegion::CentralEurope),
            ("MX_MEXICO", FoliageRegion::AridDesert),
            ("AR_ARGENTINA", FoliageRegion::AridDesert),
            ("CL_CHILE", FoliageRegion::TemperateRainforest),
            ("MC_MONTECARLO/SS3", FoliageRegion::Alpine),
            ("KE_KENYA", FoliageRegion::Savanna),
            ("TK_TURKEY", FoliageRegion::Mediterranean),
            ("JP_JAPAN", FoliageRegion::EastAsia),
            ("NZ_NEW_ZEALAND", FoliageRegion::TemperateRainforest),
        ] {
            assert_eq!(
                FoliageRegion::from_stage_hint(hint, false),
                expected,
                "expected {expected:?} for {hint}"
            );
        }
        let alpine_pool = regional_tree_pool(FoliageRegion::Alpine, "spruce");
        assert_eq!(alpine_pool.len(), 8);
        assert!(
            alpine_pool
                .iter()
                .all(|(pkg, obj)| pkg.contains("/SpruceMonteCarlo/")
                    && obj.starts_with("SM_SpruceMonteCarlo"))
        );
    }

    #[test]
    fn regional_foliage_rosters_curate_trees_and_rvt_grass_materials() {
        assert_regional_stage_hint_mappings();

        // Every mesh in each curated regional pool must be reachable via contiguous variant hashes.
        for species in ["pine", "spruce", "oak", "maple"] {
            for region in [FoliageRegion::Wales, FoliageRegion::CentralEurope] {
                let pool = regional_tree_pool(region, species);
                assert!(pool.len() >= 4, "pool too small for {region:?} {species}");
                for (i, &(pkg, obj)) in pool.iter().enumerate() {
                    assert!(pkg.ends_with(&format!("/{obj}")));
                    assert!(!pkg.contains("AleppoPine") || region == FoliageRegion::Mediterranean);
                    assert!(!pkg.contains("SM_Blackmaple02"));
                    assert!(
                        !(region == FoliageRegion::CentralEurope
                            && species != "pine"
                            && species != "spruce"
                            && pkg.contains("Silverbirch")),
                        "Central Europe broadleaf must not be flooded by Silver Birch"
                    );
                    assert_eq!(regional_tree_mesh(region, species, i), (pkg, obj));
                }
            }
        }
        let central_broad = regional_tree_pool(FoliageRegion::CentralEurope, "oak");
        assert!(central_broad.iter().any(|(p, _)| p.contains("Blackmaple")));
        for summer_region in [
            FoliageRegion::Wales,
            FoliageRegion::CentralEurope,
            FoliageRegion::EastAsia,
            FoliageRegion::Mediterranean,
            FoliageRegion::AridDesert,
            FoliageRegion::Savanna,
            FoliageRegion::TemperateRainforest,
        ] {
            for species in ["oak", "maple", "far_maple", "broadleaf"] {
                let pool = regional_tree_pool(summer_region, species);
                assert!(
                    pool.iter()
                        .all(|(p, o)| !p.contains("BeechBare") && !o.contains("BeechBare")),
                    "summer pool {summer_region:?} {species} must contain zero BeechBare meshes: {pool:?}"
                );
            }
        }
        let nordic_broad = regional_tree_pool(FoliageRegion::NordicSnow, "oak");
        assert!(
            nordic_broad
                .iter()
                .any(|(p, _)| p.contains("BeechBareSweden")),
            "NordicSnow must retain its winter beech/birch pool"
        );
        let central_conifer = regional_tree_pool(FoliageRegion::CentralEurope, "spruce");
        assert!(central_conifer.iter().any(|(p, _)| p.contains("Spruce")));
        assert!(central_conifer.iter().any(|(p, _)| p.contains("Larch")));
        assert!(central_conifer.iter().any(|(p, _)| p.contains("Blackpine")));

        let snow_gc = regional_groundcover_roster(FoliageRegion::NordicSnow);
        assert!(
            snow_gc
                .iter()
                .all(|d| !d.mesh_package.contains("Flowerplant")
                    && !d.mesh_package.contains("Ribwort")
                    && !d.mesh_package.contains("Greengrass")),
            "NordicSnow must never spawn summer wildflowers or lush green grass"
        );
    }

    #[test]
    fn nordic_snow_uses_sweden_winter_trees_and_low_scrub_avoids_boxthorn() {
        for i in 0..16 {
            let (c_pkg, c_obj) = regional_tree_mesh(FoliageRegion::NordicSnow, "spruce", i);
            assert!(
                c_pkg.contains("SpruceSweden") || c_pkg.contains("BlackpineSweden"),
                "NordicSnow conifer must use stock Sweden snow trees, got {c_pkg}"
            );
            assert!(!c_obj.contains("SM_Spruce0") && !c_obj.contains("Larch"));
            let (b_pkg, _) = regional_tree_mesh(FoliageRegion::NordicSnow, "oak", i);
            assert!(
                b_pkg.contains("BirchBareSweden")
                    || b_pkg.contains("BeechBareSweden")
                    || b_pkg.contains("BaretreeWhiteSweden"),
                "NordicSnow broadleaf must use Sweden bare snow trees, got {b_pkg}"
            );
            let (s_pkg, s_obj) = regional_tree_mesh(FoliageRegion::NordicSnow, "shrub", i);
            assert!(
                !s_pkg.contains("Boxthorn"),
                "NordicSnow must never emit green summer Boxthorn, got {s_pkg}"
            );
            assert!(
                s_obj.starts_with("SM_SpruceSweden") || s_obj.starts_with("SM_BlackpineSweden"),
                "NordicSnow shrub must map to snow-laden winter scrub, got {s_obj}"
            );
        }
        for i in 0..6 {
            let (arid_pkg, arid_obj) =
                regional_tree_mesh(FoliageRegion::AridDesert, LOW_SCRUB_SPECIES, i);
            assert!(
                !arid_pkg.contains("Boxthorn"),
                "low_scrub on AridDesert must never emit Boxthorn, got {arid_pkg}"
            );
            assert!(
                arid_obj == "SM_DryStrawGrass_01"
                    || arid_obj == "SM_Drygrass05"
                    || arid_obj == "SM_Drygrass06",
                "unexpected arid low_scrub mesh: {arid_obj}"
            );
            let (_, tuft_obj) = regional_tree_mesh(FoliageRegion::Savanna, ARID_TUFT_SPECIES, i);
            assert!(
                tuft_obj == "SM_DryStrawGrass_01"
                    || tuft_obj == "SM_Drygrass05"
                    || tuft_obj == "SM_Drygrass06"
            );
            let (_, w_obj) = regional_tree_mesh(FoliageRegion::NordicSnow, WINTER_SCRUB_SPECIES, i);
            assert!(
                w_obj == "SM_SpruceSweden04"
                    || w_obj == "SM_SpruceSweden07"
                    || w_obj == "SM_BlackpineSweden09"
            );
        }
        assert!(is_shrub_or_herbaceous_species(LOW_SCRUB_SPECIES));
        assert!(is_shrub_or_herbaceous_species(ARID_TUFT_SPECIES));
        assert!(is_shrub_or_herbaceous_species(WINTER_SCRUB_SPECIES));
        assert!((MIN_PWS_SHRUB_SCALE - 0.20).abs() < 1e-9);
        assert_eq!(
            regional_tree_pool_len(FoliageRegion::NordicSnow, "spruce"),
            13
        );
        assert_eq!(regional_tree_pool_len(FoliageRegion::NordicSnow, "oak"), 9);
    }

    #[test]
    fn rvt_groundcover_species_resolve_stock_override_materials() {
        // Tall Central European RVT grass species carry matching stock RVT override materials,
        // and only RVT_Munster is active there.
        for id in [
            "gc_ext_green",
            "gc_ext_halfdry",
            "gc_ext_dry",
            "gc_long_green",
            "gc_long_halfdry",
            "gc_long_dry",
            "gc_ribwort",
        ] {
            let def = regional_groundcover_def(FoliageRegion::CentralEurope, id)
                .expect("verified tall grass species");
            assert!(!def.override_materials.is_empty(), "{id} missing materials");
            for (pkg, obj) in def.override_materials {
                assert_eq!(pkg.rsplit('/').next(), Some(*obj));
                assert!(
                    obj.contains("_RVT_Munster"),
                    "{id} material {obj} must sample RVT_Munster"
                );
            }
            assert!(def.scale[0] >= 0.55 && def.scale[1] >= 0.95);
        }
        assert_eq!(
            regional_rvt_assets(FoliageRegion::CentralEurope),
            &[RVT_MUNSTER_ASSET]
        );
        assert_eq!(
            regional_rvt_assets(FoliageRegion::Mediterranean),
            &[RVT_GREECE_ELATIA_ASSET, RVT_GREECE_LOUTRAKI_ASSET]
        );
        assert_eq!(
            regional_rvt_assets(FoliageRegion::Wales),
            &[] as &[(&str, &str)]
        );
        assert_eq!(
            regional_rvt_assets(FoliageRegion::NordicSnow),
            &[] as &[(&str, &str)]
        );
        assert_eq!(
            regional_rvt_assets(FoliageRegion::EastAsia),
            &[
                RVT_MUNSTER_ASSET,
                RVT_GREECE_ELATIA_ASSET,
                RVT_GREECE_LOUTRAKI_ASSET
            ]
        );
        for id in ["gc_straw", "gc_field", "gc_clump", "gc_wild", "gc_tall"] {
            assert!(
                regional_groundcover_def(FoliageRegion::EastAsia, id).is_some(),
                "EastAsia must include feathery/straw species {id}"
            );
        }

        let pos = [[0.0f32, 0.0, 10.0], [10.0, 0.0, 10.0], [0.0, 10.0, 10.0]];
        let sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2]], &[0]);
        let z_cm = snap_foliage_z_to_terrain_cm(Some(&sampler), 2.0, 2.0, 5.0, 0.0, true);
        assert!((z_cm - 998.5).abs() < 1e-4, "expected 998.5 cm, got {z_cm}");
    }

    #[test]
    fn dense_splat_grass_respects_fade_verge_clearance_and_species_scales() {
        assert!((splat_grass_fade(10.0) - 1.0).abs() < 1e-6);
        assert!((splat_grass_fade(25.0) - 1.0).abs() < 1e-6);
        assert!((splat_grass_fade(50.0) - SPLAT_GRASS_FAR_SHARE).abs() < 1e-5);
        assert!(
            splat_grass_fade(65.0) > SPLAT_GRASS_OVERLOOK_SHARE
                && splat_grass_fade(65.0) < SPLAT_GRASS_FAR_SHARE
        );
        assert!((splat_grass_fade(80.0) - SPLAT_GRASS_OVERLOOK_SHARE).abs() < 1e-5);
        assert!(
            splat_grass_fade(230.0) > 0.0 && splat_grass_fade(230.0) < SPLAT_GRASS_OVERLOOK_SHARE
        );
        assert_eq!(splat_grass_fade(380.0), 0.0);
        assert_eq!(splat_grass_fade(390.0), 0.0);
        assert!((splat_grass_verge_boost(0.0) - 3.5).abs() < 1e-5);
        let at_2_5 = splat_grass_verge_boost(2.5);
        assert!((at_2_5 - (1.0 + 2.5 / std::f32::consts::E)).abs() < 1e-4);
        assert!(splat_grass_verge_boost(0.5) > at_2_5);

        let (w, h) = (60usize, 24usize);
        let classes = vec![GroundcoverClass::Grass; w * h];
        let heights = vec![10.0f32; w * h];
        let far_route = vec![0.0f32; w * h];

        // Route-distance falloff: full to 25 m, 35% at 50 m, sparse overlook at 230 m, zero at 380 m.
        let mut counts = Vec::new();
        for d in [10.0f32, 25.0, 50.0, 230.0, 380.0] {
            let rd = vec![d; w * h];
            let road = vec![20.0f32; w * h];
            let grid = grass_grid(&rd, &road, &classes, &heights, w, h, true);
            let mut out = Vec::new();
            let n = generate_splat_grass(&grid, FoliageRegion::CentralEurope, &mut out);
            assert_eq!(n, out.len());
            counts.push(n);
        }
        assert_eq!(counts[0], counts[1]);
        assert!(counts[2] > 0 && counts[2] < counts[0]);
        assert!(counts[3] > 0 && counts[3] < counts[2]);
        assert_eq!(counts[4], 0);

        // Verge boost: same cells/seeds with identical route falloff, denser near the road.
        let near_road: Vec<f32> = (0..w * h).map(|_| 1.0).collect();
        let far_road = vec![20.0f32; w * h];
        let near_grid = grass_grid(&far_route, &near_road, &classes, &heights, w, h, true);
        let far_grid = grass_grid(&far_route, &far_road, &classes, &heights, w, h, true);
        let mut near_out = Vec::new();
        let mut far_out = Vec::new();
        generate_splat_grass(&near_grid, FoliageRegion::Wales, &mut near_out);
        generate_splat_grass(&far_grid, FoliageRegion::Wales, &mut far_out);
        assert!(
            near_out.len() > far_out.len(),
            "verge boost must increase density near road: near={} far={}",
            near_out.len(),
            far_out.len()
        );

        // Road footprint clearance: no plants when road distance is 0 everywhere.
        let road_zero = vec![0.0f32; w * h];
        let zero_grid = grass_grid(&far_route, &road_zero, &classes, &heights, w, h, true);
        let mut zero_out = Vec::new();
        assert_eq!(
            generate_splat_grass(&zero_grid, FoliageRegion::CentralEurope, &mut zero_out),
            0
        );

        // Species-specific scales are preserved (no 0.65..0.95 clamp) and stay in range.
        let (bw, bh) = (90usize, 60usize);
        let big_classes = vec![GroundcoverClass::Grass; bw * bh];
        let big_heights = vec![10.0f32; bw * bh];
        let route0 = vec![0.0f32; bw * bh];
        let road20 = vec![20.0f32; bw * bh];
        let big_grid = grass_grid(&route0, &road20, &big_classes, &big_heights, bw, bh, true);
        let mut out = Vec::new();
        let n = generate_splat_grass(&big_grid, FoliageRegion::CentralEurope, &mut out);
        assert!(n > 100);
        let roster = regional_groundcover_roster(FoliageRegion::CentralEurope);
        let mut max_scale = 0.0f32;
        for inst in &out {
            let def = regional_groundcover_def(FoliageRegion::CentralEurope, &inst.species)
                .unwrap_or_else(|| panic!("unknown emitted species {}", inst.species));
            assert!(def.scale[0] - 1e-4 <= inst.scale as f32);
            assert!(inst.scale as f32 <= def.scale[1] + 1e-4);
            assert!(inst.position_cm[0] >= 0.0 && inst.position_cm[1] <= 0.0);
            max_scale = max_scale.max(inst.scale as f32);
        }
        assert!(max_scale > 1.4, "tall grass scale range must be preserved");
        assert!(roster.len() >= 10);
    }

    #[test]
    fn far_forest_generates_distance_ramped_mixed_impostors() {
        let terrain = flat_terrain(512.0, 4.0);
        let layers = vec![test_layer(0, "Grass")];
        let route: Vec<RoutePoint> = (0..=64)
            .map(|i| RoutePoint {
                s_m: f64::from(i) * 8.0,
                pos: glam::DVec3::new(0.0, f64::from(i) * 8.0, 10.0),
            })
            .collect();
        let mut out = Vec::new();
        let n = generate_far_forest_instances(
            &terrain,
            &layers,
            &route,
            [0.0; 3],
            FoliageRegion::CentralEurope,
            None,
            &mut out,
        );
        assert_eq!(n, out.len());
        assert!(n > 200, "expected far forest over 512 m window, got {n}");
        assert!(n < FAR_FOREST_MAX_INSTANCES);
        let conifers = out.iter().filter(|i| i.species == "far_spruce").count();
        let broadleaf = out.iter().filter(|i| i.species == "far_maple").count();
        assert!(conifers > 0 && broadleaf > 0, "expected mixed far forest");
        for inst in &out {
            assert!(inst.species.starts_with("far_"));
            assert!(inst.mesh_index >= 0);
            let pool_len = regional_tree_pool_len(FoliageRegion::CentralEurope, &inst.species);
            assert!((inst.mesh_index as usize) < pool_len);
            // Route sits along x = 0: nothing generated inside the 150 m ramp.
            assert!(
                inst.position_cm[0] >= 14_800.0,
                "far tree inside 150 m ramp: {}",
                inst.position_cm[0]
            );
            assert!((inst.position_cm[2] - 970.0).abs() < 2.0);
            assert!(inst.scale >= 0.74 && inst.scale <= 1.16);
        }
    }

    #[test]
    fn central_grass_mesh_radii_match_measured_mesh_bounds() {
        let expected = [
            ("gc_ext_green", 4.175f32),
            ("gc_ext_halfdry", 4.175),
            ("gc_ext_dry", 4.175),
            ("gc_long_green", 0.623),
            ("gc_long_halfdry", 0.623),
            ("gc_long_dry", 0.623),
            ("gc_ribwort", 0.664),
            ("short_sorrel", 0.752),
        ];
        for (id, radius) in expected {
            let def = regional_groundcover_def(FoliageRegion::CentralEurope, id).unwrap();
            assert!(
                (def.radius_m - radius).abs() < 1e-3,
                "{id} radius {} != measured {radius}",
                def.radius_m
            );
        }
        for id in ["gc_ext_green", "gc_ext_halfdry", "gc_ext_dry"] {
            let def = regional_groundcover_def(FoliageRegion::CentralEurope, id).unwrap();
            assert!(def.scale[0] >= 0.55 - 1e-4 && def.scale[1] <= 0.95 + 1e-4);
        }
    }

    #[test]
    fn pws_grass_species_selects_golden_straw_for_dry_greek_grass_packs() {
        for raw in [
            "GRASS_PACK_YELLOW",
            "GRASS_PACK_SMALL",
            "GRASS_PACK",
            "DRYPLANT_MIDDLEPATCH.PSI",
            "DRYPLANT_MIDDLEPATCH_02.PSI",
        ] {
            let mut straw_hits = 0usize;
            for seed in 0..24u32 {
                let def = pws_grass_species_def(FoliageRegion::Mediterranean, raw, seed)
                    .unwrap_or_else(|| panic!("no Mediterranean species for {raw}"));
                assert_ne!(
                    def.id, "gc_clump",
                    "{raw} must never select tiny RVT-black gc_clump"
                );
                assert!(
                    matches!(def.id, "gc_straw" | "short_drygrass05"),
                    "{raw} on Mediterranean should select golden/dry tuft, got {}",
                    def.id
                );
                if def.id == "gc_straw" {
                    assert_eq!(def.mesh_object, "SM_DryStrawGrass_01");
                    straw_hits += 1;
                }
            }
            assert!(
                straw_hits >= 12,
                "{raw} on Mediterranean should strongly favor gc_straw, got {straw_hits}/24"
            );
        }

        let mut arid_straw = 0usize;
        let mut east_asia_straw = 0usize;
        for seed in 0..24u32 {
            let arid = pws_grass_species_def(
                FoliageRegion::AridDesert,
                "DRYPLANT_MIDDLEPATCH_02.PSI",
                seed,
            )
            .unwrap();
            assert!(matches!(arid.id, "gc_straw" | "short_drygrass05"));
            if arid.id == "gc_straw" {
                arid_straw += 1;
            }
            let ea =
                pws_grass_species_def(FoliageRegion::EastAsia, "DRYPLANT_MIDDLEPATCH_02.PSI", seed)
                    .unwrap();
            assert_ne!(ea.id, "gc_clump");
            assert!(matches!(ea.id, "gc_straw" | "gc_long_halfdry"));
            if ea.id == "gc_straw" {
                east_asia_straw += 1;
            }
            let ce = pws_grass_species_def(FoliageRegion::CentralEurope, "GRASS_PACK_YELLOW", seed)
                .unwrap();
            assert!(matches!(ce.id, "gc_long_dry" | "gc_long_halfdry"));
        }
        assert!(arid_straw > 0);
        assert!(east_asia_straw > 0);
        assert!(PWS_MEDIUM_CANDIDATES.contains(&"gc_straw"));
    }

    #[test]
    fn dry_grass_regional_scales_match_expected_bounds() {
        let straw_h = [0.38f32, 0.76];
        let dry05_h = [0.38f32, 0.66];
        for (region, species, expected_scale, [min_h, max_h]) in [
            (
                FoliageRegion::Mediterranean,
                "gc_straw",
                [1.05, 2.05],
                straw_h,
            ),
            (
                FoliageRegion::Mediterranean,
                "short_drygrass05",
                [1.05, 1.75],
                dry05_h,
            ),
            (FoliageRegion::AridDesert, "gc_straw", [1.05, 1.95], straw_h),
            (
                FoliageRegion::AridDesert,
                "short_drygrass05",
                [1.05, 1.75],
                dry05_h,
            ),
            (
                FoliageRegion::Savanna,
                "gc_straw",
                [0.70, 1.25],
                [0.25, 0.47],
            ),
            (
                FoliageRegion::Savanna,
                "short_drygrass05",
                [0.65, 1.15],
                [0.23, 0.43],
            ),
            (FoliageRegion::EastAsia, "gc_straw", [1.05, 2.05], straw_h),
            (
                FoliageRegion::NordicSnow,
                "short_drygrass05",
                [1.05, 1.75],
                dry05_h,
            ),
        ] {
            let def = regional_groundcover_def(region, species).unwrap();
            assert_eq!(def.scale, expected_scale, "{region:?} {species} scale");
            assert!(def.height_m * def.scale[0] >= min_h);
            assert!(def.height_m * def.scale[1] <= max_h);
        }
    }

    #[test]
    fn pws_grass_mapping_never_selects_gc_ext_and_stays_compact() {
        for region in [
            FoliageRegion::CentralEurope,
            FoliageRegion::Mediterranean,
            FoliageRegion::Wales,
            FoliageRegion::NordicSnow,
        ] {
            let roster = regional_groundcover_roster(region);
            for raw in [
                "GRASS_CUT",
                "GRASS_CUT_Low",
                "Grass_Weed_Road_Border",
                "Grass_Pack_1",
                "Flower_01",
                "ThickGrass",
                "Reed_Tall",
            ] {
                let lower = raw.to_ascii_lowercase();
                let is_short = lower.contains("cut")
                    || lower.contains("low")
                    || lower.contains("weed")
                    || lower.contains("border")
                    || lower.contains("flower");
                for seed in 0..24u32 {
                    let def = pws_grass_species_def(region, raw, seed)
                        .unwrap_or_else(|| panic!("no PWS species for {region:?} {raw}"));
                    assert!(roster.iter().any(|d| d.id == def.id));
                    assert!(
                        !def.id.starts_with("gc_ext_"),
                        "{raw} mapped to giant gc_ext species {}",
                        def.id
                    );
                    assert!(def.scale[1] <= 2.9);
                    if is_short {
                        assert!(
                            def.height_m <= 0.40,
                            "{raw} must map to short species, got {} ({})",
                            def.id,
                            def.height_m
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn dense_splat_grass_bare_layers_get_only_sparse_short_tufts_without_verge_boost() {
        let (w, h) = (60usize, 60usize);
        let classes = vec![GroundcoverClass::Bare; w * h];
        let heights = vec![10.0f32; w * h];
        let route0 = vec![0.0f32; w * h];
        let road_far = vec![20.0f32; w * h];
        let road_near = vec![0.5f32; w * h];
        let field = RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 1.0,
            width: w,
            height: h,
            dist_m: vec![20.0f32; w * h],
            road_z_m: Vec::new(),
            curb_dist_m: Vec::new(),
            has_road: true,
        };
        let mut far_grid = grass_grid(&route0, &road_far, &classes, &heights, w, h, true);
        far_grid.road_clearance = Some(&field);
        let mut near_grid = grass_grid(&route0, &road_near, &classes, &heights, w, h, true);
        near_grid.road_clearance = Some(&field);

        let mut far_out = Vec::new();
        let n = generate_splat_grass(&far_grid, FoliageRegion::CentralEurope, &mut far_out);
        assert_eq!(n, far_out.len());
        let per_m2 = n as f32 / (w * h) as f32;
        assert!(
            (0.20..=0.27).contains(&per_m2),
            "bare/dirt plaza density must be sparse ~0.20-0.25/m², got {per_m2}"
        );
        for inst in &far_out {
            let def =
                regional_groundcover_def(FoliageRegion::CentralEurope, &inst.species).unwrap();
            assert!(
                def.height_m <= 0.40,
                "bare layers must only get short tufts, got {} height {}",
                inst.species,
                def.height_m
            );
            assert!(!def.id.starts_with("gc_ext_") && !def.id.starts_with("gc_long_"));
        }

        let mut near_out = Vec::new();
        let n_near = generate_splat_grass(&near_grid, FoliageRegion::CentralEurope, &mut near_out);
        assert_eq!(
            n_near, n,
            "Bare layers must get NO road-verge density boost (near road {n_near} vs far {n})"
        );
    }

    #[test]
    fn dense_splat_grass_clears_road_at_actual_jittered_root_on_half_meter_field() {
        let (w, h) = (4usize, 4usize);
        let classes = vec![GroundcoverClass::Grass; w * h];
        let heights = vec![10.0f32; w * h];
        let route0 = vec![0.0f32; w * h];
        let road20 = vec![20.0f32; w * h];
        // 0.5 m field over the full [0,4]^2 grid: [0,2)^2 is road (dist 0), elsewhere clear.
        let (fw, fh) = (8usize, 8usize);
        let mut dist = vec![10.0f32; fw * fh];
        for fy in 0..fh {
            for fx in 0..fw {
                let cx = fx as f32 * 0.5 + 0.25;
                let cy = fy as f32 * 0.5 + 0.25;
                if cx < 2.0 && cy < 2.0 {
                    dist[fy * fw + fx] = 0.0;
                }
            }
        }
        let field = RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 0.5,
            width: fw,
            height: fh,
            dist_m: dist,
            road_z_m: Vec::new(),
            curb_dist_m: Vec::new(),
            has_road: true,
        };
        let mut grid = grass_grid(&route0, &road20, &classes, &heights, w, h, true);
        grid.road_clearance = Some(&field);
        let mut out = Vec::new();
        let n = generate_splat_grass(&grid, FoliageRegion::Wales, &mut out);
        assert!(n > 0, "expected grass outside the road mask");
        let mut outside = 0usize;
        for inst in &out {
            let x_m = inst.position_cm[0] / 100.0;
            let y_m = -inst.position_cm[1] / 100.0;
            assert!(
                !(x_m < 2.0 && y_m < 2.0),
                "grass root at ({x_m:.2}, {y_m:.2}) fell on the 0.5 m road field"
            );
            outside += 1;
        }
        assert!(outside > 0);
    }

    #[test]
    fn road_mask_closing_fills_piece_gaps_and_closes_offroad_route_lane() {
        let (w, h) = (80usize, 80usize);
        let mut on_road = vec![false; w * h];
        for gy in 0..h {
            for gx in 0..w {
                if (8..12).contains(&gx) || (14..18).contains(&gx) {
                    on_road[gy * w + gx] = true;
                }
            }
        }
        let route = vec![RoutePoint {
            s_m: 0.0,
            pos: glam::DVec3::new(20.0, 20.0, 0.0),
        }];
        let mut road_z = vec![f32::NAN; w * h];
        let mut close_grid = RoadMaskCloseGrid {
            on_road: &on_road,
            road_z_m: &mut road_z,
            width: w,
            height: h,
            origin_m: [0.0, 0.0],
            cell: 0.5,
        };
        let bare = close_road_mask_with_lane(&mut close_grid, &route, &|_, _| 0.0);
        // 1 m gap between the two strips (x = 6.5 m, cell 13, <= 2 * ROAD_GAP_CLOSE_M) must close.
        assert!(bare[20 * w + 13], "road-piece gap must be closed");
        // Original strip remains bare.
        assert!(bare[20 * w + 10]);
        // Off-road route point at x = 20 m gets a 3 m bare lane around it.
        assert!(bare[40 * w + 40], "off-road route lane must stay bare");
        // Far corner and 10 m outside the lane remain open for grass.
        assert!(!bare[70 * w + 70], "far corner must stay grassable");
        assert!(
            !bare[40 * w + 60],
            "10 m from route lane must stay grassable"
        );
    }

    #[test]
    fn road_mask_closing_preserves_y_junction_grass_triangle_while_closing_slab_seam() {
        let cell = 0.5_f32;
        let (w, h) = (120usize, 120usize); // 60 m x 60 m
        let mut on_road = vec![false; w * h];
        for gy in 0..h {
            let y_m = (gy as f32 + 0.5) * cell;
            for gx in 0..w {
                let x_m = (gx as f32 + 0.5) * cell;
                // Left area (x in 4..24 m): two 5 m-wide road slabs separated by a 1.0 m seam (<= 2 * 0.5 m).
                let slab_a = (4.0..9.0).contains(&x_m) && (10.0..50.0).contains(&y_m);
                let slab_b = (10.0..15.0).contains(&x_m) && (10.0..50.0).contains(&y_m);
                // Narrow median strip (2.5 m gap at x in 20..22.5 m) must remain grassable.
                let median_l = (15.0..20.0).contains(&x_m) && (10.0..50.0).contains(&y_m);
                let median_r = (22.5..27.5).contains(&x_m) && (10.0..50.0).contains(&y_m);
                // Right area: Y-junction whose inner grass triangle widens from 0 m (y=10) to 6 m (y=40).
                let center_x = 38.0_f32;
                let inner_half = ((y_m - 10.0) / 30.0).max(0.0) * 3.0;
                let road_w = 5.0_f32;
                let in_y = (10.0..48.0).contains(&y_m);
                let y_left =
                    in_y && (center_x - inner_half - road_w..center_x - inner_half).contains(&x_m);
                let y_right =
                    in_y && (center_x + inner_half..center_x + inner_half + road_w).contains(&x_m);
                on_road[gy * w + gx] =
                    slab_a || slab_b || median_l || median_r || y_left || y_right;
            }
        }
        let mut road_z = vec![f32::NAN; w * h];
        let mut close_grid = RoadMaskCloseGrid {
            on_road: &on_road,
            road_z_m: &mut road_z,
            width: w,
            height: h,
            origin_m: [0.0, 0.0],
            cell,
        };
        let bare = close_road_mask_with_lane(&mut close_grid, &[], &|_, _| 0.0);
        // 1.0 m seam center (x = 9.25 m -> gx=18, y = 30.25 m -> gy=60) MUST be closed.
        assert!(
            bare[60 * w + 18],
            "1.0 m seam between adjacent road slabs must be closed"
        );
        // 2.5 m median center (x = 21.25 m -> gx=42, y = 30.25 m -> gy=60) MUST stay grassable.
        assert!(
            !bare[60 * w + 42],
            "2.5 m median between lanes must NOT be swallowed"
        );
        // Center of the 6 m-wide Y-junction grass triangle (x = 38.25 m -> gx=76, y = 40.25 m -> gy=80)
        // MUST remain grassable (`bare == false`).
        assert!(
            !bare[80 * w + 76],
            "6 m-wide Y-junction grass triangle must NOT be marked bare"
        );
    }

    #[test]
    fn groundcover_extras_multi_mesh_pools_and_biome_gating() {
        for region in [
            FoliageRegion::CentralEurope,
            FoliageRegion::Mediterranean,
            FoliageRegion::Wales,
        ] {
            let extras = regional_groundcover_extras_roster(region);
            assert_eq!(extras.len(), 4);
            let willow = regional_groundcover_def(region, "gc_willow").unwrap();
            assert_eq!(willow.kind, GroundcoverKind::Shrub);
            assert_eq!(willow.variant_count(), 1);
            assert_eq!(willow.cull_end_cm, 48_000);
            assert!((willow.sink_cm - 5.0).abs() < 1e-4);
            assert!((willow.max_slope_deg - 40.0).abs() < 1e-4);
            assert_eq!(willow.scale, [1.0, 1.9]);
            assert!(willow.mesh_package.ends_with("SM_Willow_01"));

            let broom = regional_groundcover_def(region, "gc_broom").unwrap();
            assert_eq!(broom.kind, GroundcoverKind::Shrub);
            assert_eq!(broom.variant_count(), 5);
            assert_eq!(broom.cull_end_cm, 40_000);
            assert!((broom.sink_cm - 5.0).abs() < 1e-4);
            assert!((broom.max_slope_deg - 55.0).abs() < 1e-4);
            assert_eq!(broom.scale, [0.8, 1.3]);
            for i in 0..5 {
                let v = broom.resolve_variant(i);
                assert!(v.mesh_object.ends_with(&format!("0{}", i + 1)));
            }

            let stone = regional_groundcover_def(region, "gc_stone").unwrap();
            assert_eq!(stone.kind, GroundcoverKind::Rock);
            assert_eq!(stone.variant_count(), 5);
            assert_eq!(stone.cull_end_cm, 15_000);
            assert!((stone.sink_cm - 3.0).abs() < 1e-4);
            assert!((stone.max_slope_deg - 60.0).abs() < 1e-4);
            assert_eq!(stone.scale, [0.6, 2.0]);
            for (i, suffix) in ["A", "B", "C", "E", "F"].iter().enumerate() {
                assert!(
                    stone
                        .resolve_variant(i)
                        .mesh_object
                        .ends_with(&format!("Limestone{suffix}"))
                );
            }

            let rock = regional_groundcover_def(region, "gc_rock").unwrap();
            assert_eq!(rock.kind, GroundcoverKind::Rock);
            assert_eq!(rock.variant_count(), 3);
            assert_eq!(rock.cull_end_cm, 38_000);
            assert!((rock.sink_cm - 8.0).abs() < 1e-4);
            assert!((rock.max_slope_deg - 50.0).abs() < 1e-4);
            assert_eq!(rock.scale, [2.2, 4.5]);
            for (i, suffix) in ["B", "C", "D"].iter().enumerate() {
                assert!(
                    rock.resolve_variant(i)
                        .mesh_object
                        .ends_with(&format!("Limestone{suffix}"))
                );
            }
        }

        // NordicSnow skips summer willow/broom while keeping stones/rocks off snow/ice layers.
        let nordic = regional_groundcover_extras_roster(FoliageRegion::NordicSnow);
        assert_eq!(nordic.len(), 2);
        assert!(regional_groundcover_def(FoliageRegion::NordicSnow, "gc_willow").is_none());
        assert!(regional_groundcover_def(FoliageRegion::NordicSnow, "gc_broom").is_none());
        assert!(regional_groundcover_def(FoliageRegion::NordicSnow, "gc_stone").is_some());
        assert!(regional_groundcover_def(FoliageRegion::NordicSnow, "gc_rock").is_some());

        // NO_STONES excludes paved/snow/ice layers; Gravel gets STONY | BARE_VERGE.
        for blocked in [
            "Tarmac",
            "Asphalt_01",
            "Pave",
            "Concrete_Wall",
            "Kerb",
            "Snow_01",
            "Ice",
        ] {
            let f = classify_layer_flags(blocked);
            assert!(!f.allows_stones(), "{blocked} must forbid stones/rocks");
            assert!(!f.is_bare_verge(), "{blocked} must forbid bare-verge broom");
        }
        let gravel = classify_layer_flags("Gravel");
        assert!(gravel.allows_stones());
        assert!(gravel.is_bare_verge());

        // Non-grass procedural species must never be misclassified as grass or breakable saplings.
        for sp in ["gc_willow", "gc_broom", "gc_stone", "gc_rock"] {
            assert!(!is_grass_groundcover_species(sp));
            assert!(is_groundcover_extra_species(sp));
            let inst = FoliageInstance {
                species: sp.into(),
                mesh_index: 0,
                position_cm: [100.0, 0.0, 0.0],
                yaw_deg: 0.0,
                scale: 0.7,
            };
            assert!(!inst.is_grass_species());
            assert!(!inst.is_breakable_sapling_candidate());
        }
        assert!(is_grass_groundcover_species("gc_ext_green"));
        assert!(is_grass_groundcover_species("short_sorrel"));
    }

    fn verge_test_fixture(
        w: usize,
        h: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, RoadClearanceField) {
        let mut route_dist = Vec::with_capacity(w * h);
        let mut road_dist = Vec::with_capacity(w * h);
        for _gy in 0..h {
            for gx in 0..w {
                let x_m = gx as f32 + 0.5;
                route_dist.push(x_m.min(18.0));
                road_dist.push((x_m - 4.0).max(0.0));
            }
        }
        let heights = vec![10.0f32; w * h];
        let (fw, fh) = (w * 2, h * 2);
        let mut dist_m = Vec::with_capacity(fw * fh);
        for _fy in 0..fh {
            for fx in 0..fw {
                let x_m = fx as f32 * 0.5 + 0.25;
                dist_m.push((x_m - 4.0).max(0.0));
            }
        }
        let field = RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 0.5,
            width: fw,
            height: fh,
            dist_m,
            road_z_m: Vec::new(),
            curb_dist_m: Vec::new(),
            has_road: true,
        };
        (route_dist, road_dist, heights, field)
    }

    #[test]
    fn groundcover_extras_populate_bare_verge_and_respect_road_clearance() {
        let (w, h) = (120usize, 16usize);
        let (route_dist, road_dist, heights, field) = verge_test_fixture(w, h);
        let classes = vec![GroundcoverClass::Bare; w * h];
        let flags = vec![
            GroundcoverLayerFlags::from_bits(
                GroundcoverLayerFlags::STONY | GroundcoverLayerFlags::BARE_VERGE,
            );
            w * h
        ];
        let mut grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
        grid.layer_flags = Some(&flags);
        grid.road_clearance = Some(&field);

        let mut out = Vec::new();
        let n = generate_splat_groundcover_extras(&grid, FoliageRegion::CentralEurope, &mut out);
        assert_eq!(n, out.len());
        let stones = out.iter().filter(|i| i.species == "gc_stone").count();
        let rocks = out.iter().filter(|i| i.species == "gc_rock").count();
        let broom = out.iter().filter(|i| i.species == "gc_broom").count();
        let willow = out.iter().filter(|i| i.species == "gc_willow").count();
        assert!(
            stones > 0 && rocks > 0 && broom > 0 && willow > 0,
            "bare verge must emit stones, rocks, broom, and willow: s={stones} r={rocks} b={broom} w={willow}"
        );

        // Every jittered instance must clear the 0.5 m road mask by its category margin
        // (`GROUNDCOVER_STONE_ROAD_CLEAR_M` for pebbles, `GROUNDCOVER_ROCK_ROAD_CLEAR_M` for
        // boulders, `GROUNDCOVER_ROAD_CLEAR_M` for shrubs) + footprint share * radius_m * scale.
        for inst in &out {
            let x_m = (inst.position_cm[0] / 100.0) as f32;
            let y_m = (-inst.position_cm[1] / 100.0) as f32;
            let def =
                regional_groundcover_def(FoliageRegion::CentralEurope, &inst.species).unwrap();
            let variant = def.resolve_variant(inst.mesh_index.unsigned_abs() as usize);
            let (base_clear, share) = if inst.species == "gc_stone" {
                (
                    GROUNDCOVER_STONE_ROAD_CLEAR_M,
                    GROUNDCOVER_ROCK_FOOTPRINT_SHARE,
                )
            } else if def.kind == GroundcoverKind::Rock {
                (
                    GROUNDCOVER_ROCK_ROAD_CLEAR_M,
                    GROUNDCOVER_ROCK_FOOTPRINT_SHARE,
                )
            } else {
                (GROUNDCOVER_ROAD_CLEAR_M, GROUNDCOVER_SHRUB_FOOTPRINT_SHARE)
            };
            let reach_m = variant.radius_m.max(variant.max_horizontal_reach_m());
            let min_clear = base_clear + share * reach_m * inst.scale as f32;
            let sample = field.sample_dist_m(x_m, y_m);
            assert!(
                sample >= min_clear - 1e-4,
                "{} at ({x_m:.2},{y_m:.2}) violated clearance: {sample:.3} < {min_clear:.3}",
                inst.species
            );
        }

        // Grass layer emits gc_willow too.
        let grass_classes = vec![GroundcoverClass::Grass; w * h];
        let mut g_grid = grass_grid(
            &route_dist,
            &road_dist,
            &grass_classes,
            &heights,
            w,
            h,
            true,
        );
        g_grid.layer_flags = Some(&flags);
        g_grid.road_clearance = Some(&field);
        let mut grass_out = Vec::new();
        generate_splat_groundcover_extras(&g_grid, FoliageRegion::CentralEurope, &mut grass_out);
        assert!(grass_out.iter().any(|i| i.species == "gc_willow"));
    }

    #[test]
    fn groundcover_extras_honor_layer_flags_and_nordic_biome() {
        let (w, h) = (120usize, 16usize);
        let (route_dist, road_dist, heights, field) = verge_test_fixture(w, h);
        let blocked_classes = vec![GroundcoverClass::Blocked; w * h];

        // Paved/snow layer flags suppress all stones, rocks, and bare-verge broom.
        let blocked_flags = vec![GroundcoverLayerFlags::empty(); w * h];
        let mut blocked_grid = grass_grid(
            &route_dist,
            &road_dist,
            &blocked_classes,
            &heights,
            w,
            h,
            true,
        );
        blocked_grid.layer_flags = Some(&blocked_flags);
        blocked_grid.road_clearance = Some(&field);
        let mut blocked_out = Vec::new();
        assert_eq!(
            generate_splat_groundcover_extras(
                &blocked_grid,
                FoliageRegion::CentralEurope,
                &mut blocked_out
            ),
            0
        );

        // Gravel (`Blocked` class with `STONY | BARE_VERGE`) still receives stones/rocks/broom.
        let gravel_flags = vec![classify_layer_flags("Gravel"); w * h];
        let mut gravel_grid = grass_grid(
            &route_dist,
            &road_dist,
            &blocked_classes,
            &heights,
            w,
            h,
            true,
        );
        gravel_grid.layer_flags = Some(&gravel_flags);
        gravel_grid.road_clearance = Some(&field);
        let mut gravel_out = Vec::new();
        generate_splat_groundcover_extras(
            &gravel_grid,
            FoliageRegion::CentralEurope,
            &mut gravel_out,
        );
        assert!(gravel_out.iter().any(|i| i.species == "gc_stone"));
        assert!(gravel_out.iter().any(|i| i.species == "gc_rock"));
        assert!(gravel_out.iter().any(|i| i.species == "gc_broom"));

        // NordicSnow emits stones/rocks off snow layers, zero summer willow/broom.
        let bare_classes = vec![GroundcoverClass::Bare; w * h];
        let stony_flags =
            vec![GroundcoverLayerFlags::from_bits(GroundcoverLayerFlags::STONY); w * h];
        let mut nordic_grid =
            grass_grid(&route_dist, &road_dist, &bare_classes, &heights, w, h, true);
        nordic_grid.layer_flags = Some(&stony_flags);
        nordic_grid.road_clearance = Some(&field);
        let mut nordic_out = Vec::new();
        generate_splat_groundcover_extras(&nordic_grid, FoliageRegion::NordicSnow, &mut nordic_out);
        assert!(
            nordic_out
                .iter()
                .all(|i| i.species == "gc_stone" || i.species == "gc_rock")
        );
        assert_ne!(nordic_out.len(), 0);
    }

    #[test]
    fn groundcover_extras_lift_top_pivoted_creepers_and_cap_small_stone_sink() {
        let broom = regional_groundcover_def(FoliageRegion::CentralEurope, "gc_broom").unwrap();
        for vi in 0..broom.variant_count() {
            let v = broom.resolve_variant(vi);
            for sc in [0.8_f32, 1.0, 1.3] {
                let sink = groundcover_variant_sink_cm(broom, &v, sc);
                let z_top_world = (v.origin_cm[2] + v.extent_cm[2]) as f32 * sc - sink;
                let z_bot_world = (v.origin_cm[2] - v.extent_cm[2]) as f32 * sc - sink;
                assert!(
                    z_top_world > 0.0,
                    "{} @ scale {sc} remained buried (top={z_top_world:.2} cm, sink={sink:.2})",
                    v.mesh_object
                );
                assert!(
                    z_bot_world <= 0.0,
                    "{} @ scale {sc} floated (bot={z_bot_world:.2} cm, sink={sink:.2})",
                    v.mesh_object
                );
            }
        }

        let willow = regional_groundcover_def(FoliageRegion::CentralEurope, "gc_willow").unwrap();
        let wv = willow.resolve_variant(0);
        assert!((groundcover_variant_sink_cm(willow, &wv, 1.5) - willow.sink_cm).abs() < 1e-4);

        let stone = regional_groundcover_def(FoliageRegion::CentralEurope, "gc_stone").unwrap();
        let sv = stone.resolve_variant(4); // LimestoneF
        let sc_small = 0.6_f32;
        let small_sink = groundcover_variant_sink_cm(stone, &sv, sc_small);
        let z_top_small = (sv.origin_cm[2] + sv.extent_cm[2]) as f32 * sc_small;
        assert!(
            z_top_small - small_sink >= 0.79 * z_top_small,
            "small stone sunk too deeply: sink={small_sink:.2} vs top={z_top_small:.2}"
        );
        assert!(small_sink > 0.0);

        // Poisson sampler yields >= 2 instances on some trials and matches lambda = 0.8 mean.
        let n = 4_000usize;
        let lambda = 0.8_f32;
        let mut sum = 0usize;
        let mut multi = 0usize;
        for i in 0..n {
            let k = sample_poisson(lambda, hash_u32(i as u32 ^ 0x55AA_1234));
            sum += k;
            if k >= 2 {
                multi += 1;
            }
        }
        let mean = sum as f32 / n as f32;
        assert!(
            (mean - lambda).abs() < 0.06,
            "poisson mean {mean} != {lambda}"
        );
        assert!(
            multi > 500,
            "poisson must emit count >= 2 cells, got {multi}"
        );
    }

    #[test]
    fn from_stage_id_and_arid_savanna_biomes_avoid_lush_green_grass() {
        let cases = [
            ("MX_MEXICO", FoliageRegion::AridDesert),
            ("AR_ARGENTINA", FoliageRegion::AridDesert),
            ("CL_CHILE", FoliageRegion::TemperateRainforest),
            ("MC_MONTECARLO/SS3", FoliageRegion::Alpine),
            ("KE_KENYA", FoliageRegion::Savanna),
            ("JP_JAPAN", FoliageRegion::EastAsia),
            ("NZ_NEW_ZEALAND", FoliageRegion::TemperateRainforest),
            ("SE2_SWEDEN", FoliageRegion::NordicSnow),
            ("SSS_DE_PANZERPLATTE", FoliageRegion::CentralEurope),
            ("STAR_GERMANY", FoliageRegion::CentralEurope),
            ("GR_ACROPOLIS", FoliageRegion::Mediterranean),
            ("GREECE_SPECIAL", FoliageRegion::Mediterranean),
            ("GB_WALESGB", FoliageRegion::Wales),
        ];
        for (stage_id, expected) in cases {
            assert_eq!(
                FoliageRegion::from_stage_id(stage_id),
                expected,
                "stage_id {stage_id}"
            );
        }

        for region in [FoliageRegion::AridDesert, FoliageRegion::Savanna] {
            let roster = regional_groundcover_roster(region);
            assert!(
                roster.iter().any(|d| d.mesh_package.contains("DryGrass")
                    || d.mesh_package.contains("DryStrawGrass")),
                "{region:?} must include dry/straw grass meshes"
            );
            assert!(
                roster.iter().all(|d| {
                    !d.mesh_package.contains("GreenGrass")
                        && !d.mesh_package.contains("WildGrassServicePark")
                        && !d.mesh_package.contains("Flowerplant")
                        && !d.mesh_package.contains("Ribwort")
                        && !d.mesh_package.contains("Sorrel")
                }),
                "{region:?} must not spam lush emerald grass or meadow flowers"
            );
            assert_eq!(regional_rvt_assets(region), &[] as &[(&str, &str)]);

            let extras = regional_groundcover_extras_roster(region);
            assert!(extras.iter().any(|d| d.id == "gc_stone"));
            assert!(extras.iter().any(|d| d.id == "gc_rock"));
            assert!(extras.iter().any(|d| d.id == "gc_broom"));
            assert!(
                extras.iter().all(|d| d.id != "gc_willow"),
                "{region:?} must omit lush willow scrub"
            );

            for seed in 0..8u32 {
                let compact = pws_grass_species_def(region, "GRASS_CUT", seed).unwrap();
                assert!(matches!(compact.id, "short_drygrass05" | "gc_straw"));
            }
        }

        let (w, h) = (60usize, 16usize);
        let (route_dist, road_dist, heights, field) = verge_test_fixture(w, h);
        let classes = vec![GroundcoverClass::Bare; w * h];
        let flags = vec![GroundcoverLayerFlags::from_bits(GroundcoverLayerFlags::STONY); w * h];
        let mut grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
        grid.layer_flags = Some(&flags);
        grid.road_clearance = Some(&field);
        let mut central = Vec::new();
        let mut arid = Vec::new();
        generate_splat_groundcover_extras(&grid, FoliageRegion::CentralEurope, &mut central);
        generate_splat_groundcover_extras(&grid, FoliageRegion::AridDesert, &mut arid);
        let central_stones = central
            .iter()
            .filter(|i| matches!(i.species.as_str(), "gc_stone" | "gc_rock"))
            .count();
        let arid_stones = arid
            .iter()
            .filter(|i| matches!(i.species.as_str(), "gc_stone" | "gc_rock"))
            .count();
        assert!(
            arid_stones > central_stones,
            "AridDesert should emphasize stones/rocks over CentralEurope: arid={arid_stones} central={central_stones}"
        );
        assert!(arid.iter().all(|i| i.species != "gc_willow"));
    }

    #[test]
    fn exotic_native_flora_classifier_and_species_keys() {
        for exotic in [
            r"WIN32\GRAPH\VEGETATIONS\PLANTS\CACTUS\MESH\CACTUS_MX_01_01.P3D",
            r"WIN32\GRAPH\VEGETATIONS_HOUDINI\TREE\CACTUSPRICKY\MESH\CACTUSPRICKY.P3D",
            r"WIN32\GRAPH\VEGETATIONS\PLANTS\ALOEVERRA\MESH\ALOEVERRA_01.P3D",
            r"WIN32\GRAPH\VEGETATIONS_HOUDINI\TREE\ACACIA\MESH\ACACIA_SMALL.P3D",
            r"WIN32\GRAPH\VEGETATIONS_HOUDINI\TREE\BAOBAB\MESH\BAOBAB_LARGE.P3D",
            r"WIN32\GRAPH\VEGETATIONS_HOUDINI\TREE\PALMTREE\MESH\PALMTREE_BIGLONG.P3D",
            r"WIN32\GRAPH\VEGETATIONS_HOUDINI\TREE\PALMETTO\MESH\PALMETTO.P3D",
            r"WIN32\FX\GRAPH\GIS\BAMBOO.P3D",
            r"WIN32\GRAPH\VEGETATIONS_HOUDINI\TREE\EUCALYPTUS\MESH\EUCALYPTUS_02.P3D",
            r"WIN32\GRAPH\VEGETATIONS_HOUDINI\TREE\CHERRY\MESH\CHERRY.P3D",
            r"WIN32\GRAPH\VEGETATIONS\GRASS\ELEPHANTGRASS\ELEPHANTGRASS.P3D",
            "SAGUARO",
            "AGAVE",
            "MESQUITE_01.P3D",
            "YUCCA",
            "EUPHORBIAINGENS.P3D",
            "SAKURA",
            "KAURI",
            "WHEKITREE",
            "PAMPA",
            "BANANA",
            "CRYPTOMERIAJAPONICA",
            "GINKO",
            "GINKGO",
            "SYZYGIUM",
        ] {
            assert!(
                is_exotic_native_flora_token(exotic),
                "expected exotic native flora for {exotic}"
            );
        }

        for stock in [
            "OAK",
            "PINE",
            "SPRUCE",
            "BIRCH",
            "MAPLE",
            "BEECH",
            "OLIVE",
            "CYPRESS",
            "LARCH",
            "FIG",
            "WILLOW",
            "BROOM",
            "BOXTHORN",
            "GRASS",
            "FERN",
            "HEDGE",
            r"WIN32\GRAPH\VEGETATIONS\GRASS\GRASS_CUT.P3D",
        ] {
            assert!(
                !is_exotic_native_flora_token(stock),
                "expected stock-covered species for {stock}"
            );
        }

        let cactus_key = native_flora_species_key(
            r"WIN32\GRAPH\VEGETATIONS\PLANTS\CACTUS\MESH\CACTUS_MX_01_01.P3D",
        );
        assert_eq!(cactus_key, "native_flora:CACTUS_MX_01_01");
        assert_eq!(native_flora_species_key(&cactus_key), cactus_key);
        assert_eq!(
            native_flora_species_key("win32/tree/baobab-large.psi"),
            "native_flora:BAOBAB_LARGE"
        );
        assert_eq!(native_flora_species_key("   "), "native_flora:UNKNOWN");
        assert!(is_exotic_native_flora_token("EUPHORBE_CANDELABRE"));
        assert!(is_exotic_native_flora_token("Tipuana_01"));
        assert!(is_exotic_native_flora_token("SaguarCactus"));
        assert!(is_native_flora_species(&cactus_key));
        assert!(is_native_flora_species("NATIVE_FLORA:CHERRY"));
        assert!(!is_native_flora_species("gc_ext_green"));

        assert_eq!(native_flora_cull_and_flags(true), (0.0, 0.0));
        assert_eq!(native_flora_cull_and_flags(false), (32_000.0, 48_000.0));
    }

    #[test]
    fn native_flower_uri_and_herbaceous_classification_match_expected_assets() {
        assert!(is_native_flower_uri("FLOWERS/FL_FLOWERS/FLOWER.PSI"));
        assert!(is_native_flower_uri(
            "WIN32/VEG/FLOWERS/DANDELION/DANDELION.PSI"
        ));
        assert!(is_native_flower_uri(
            "win32\\veg\\flowers\\dandelion\\dandelion.psi"
        ));
        assert!(is_native_flower_uri("flowers\\fl_flowers\\flower.psi"));
        assert!(!is_native_flower_uri("FLOWERS/ORTIE/ORTIE.PSI"));
        assert!(!is_native_flower_uri("WIN32/FLOWERS/FLOWER_BILLBOARD.PSI"));
        assert!(!is_native_flower_uri("WIN32/GRASS/MYFLOWERS/FOO.PSI"));
        assert!(!is_native_flower_uri("VEG/BUSH/GREENSHRUB_BIG.PSI"));

        for key in [
            native_flora_species_key("FLOWERS/FL_FLOWERS/FLOWER.PSI"),
            native_flora_species_key("FLOWERS/DANDELION/DANDELION.PSI"),
        ] {
            assert!(
                is_shrub_or_herbaceous_species(&key),
                "{key} must be herbaceous"
            );
            assert!(!is_tree_trunk_collider_candidate_with_heights(
                &key, 1.2, None
            ));
            assert!(!is_grass_groundcover_species(&key));
        }
    }

    #[test]
    fn native_flora_partition_and_trunk_capsules() {
        let route_ue_cm: Vec<[f64; 3]> =
            (0..=40).map(|i| [f64::from(i) * 100.0, 0.0, 0.0]).collect();
        let make = |stem: &str, x: f64, y: f64, scale: f64| FoliageInstance {
            species: native_flora_species_key(stem),
            mesh_index: 0,
            position_cm: [x, y, 0.0],
            yaw_deg: 0.0,
            scale,
        };
        let instances = vec![
            make("ELEPHANTGRASS.P3D", 500.0, 500.0, 1.0),
            make("ALOEVERRA.P3D", 800.0, 500.0, 1.5),
            make("CACTUSPRICKY.P3D", 1_000.0, 500.0, 0.8),
            make("BANANAPLANT.P3D", 1_100.0, 500.0, 1.0),
            make("PALMETTO.P3D", 1_200.0, 500.0, 1.2),
            make("MESQUITE_03.P3D", 1_400.0, 500.0, 0.7),
            make("CACTUS_MX_01_01.P3D", 1_500.0, -500.0, 0.9),
            make("BANANATREE.P3D", 1_550.0, 600.0, 1.0),
            make("BAOBAB_LARGE.P3D", 1_600.0, 600.0, 1.2),
            make("PALMTREE_BIGLONG.P3D", 1_800.0, -600.0, 1.0),
            make("EUCALYPTUS_02.P3D", 2_000.0, 700.0, 1.0),
        ];

        for inst in &instances {
            assert!(
                !inst.is_grass_species(),
                "{} must never be misclassified as grass",
                inst.species
            );
            assert!(
                !is_grass_groundcover_species(&inst.species),
                "{} must never route to PCGGrass",
                inst.species
            );
            assert!(
                !inst.is_breakable_sapling_candidate(),
                "{} must not route to stock ReplaceableFoliageISMC",
                inst.species
            );
        }

        let plan = partition_stage_foliage(&instances, &route_ue_cm);
        assert_eq!(plan.total_grass_instances(), 0);
        assert_eq!(plan.total_replaceable_instances(), 0);
        assert_eq!(plan.total_tree_instances(), instances.len());

        let capsules = extract_tree_trunk_capsules(&plan, &route_ue_cm, 1_500.0, 100);
        assert_eq!(
            capsules.len(),
            6,
            "MESQUITE_03, CACTUS_MX_01_01, BANANATREE, baobab, palm, and eucalyptus emit capsules; ALOEVERRA, CACTUSPRICKY, BANANAPLANT, PALMETTO, and ELEPHANTGRASS do not"
        );
        for (_, cap) in &capsules {
            assert!(cap.half_height() * 2.0 >= NATIVE_FLORA_MIN_TRUNK_HEIGHT_CM);
        }
    }

    fn sample_grouped_colliders() -> (
        Vec<TreeTrunkCapsuleBatch>,
        Vec<GroundcoverRockColliderBatch>,
    ) {
        let route_ue_cm: Vec<[f64; 3]> =
            (0..=80).map(|i| [f64::from(i) * 100.0, 0.0, 0.0]).collect();
        let mat = |x_cm: f64, y_cm: f64, z_cm: f64, sc: f64| -> [f64; 16] {
            [
                sc, 0.0, 0.0, 0.0, 0.0, sc, 0.0, 0.0, 0.0, 0.0, sc, 0.0, x_cm, y_cm, z_cm, 1.0,
            ]
        };
        // Side-road clearance field: 100 m north of the spline route (WRCG y = -100 m => UE y = +10_000 cm).
        let w = 20usize;
        let h = 20usize;
        let mut dist_m = vec![f32::INFINITY; w * h];
        for gy in 0..h {
            for gx in 0..w {
                let wx = gx as f32 * 10.0;
                let wy = -150.0 + gy as f32 * 10.0;
                dist_m[gy * w + gx] = (wy - (-100.0)).abs().min((wx - 50.0).hypot(wy - (-100.0)));
            }
        }
        let road_field = RoadClearanceField {
            origin_m: [0.0, -150.0],
            cell_m: 10.0,
            width: w,
            height: h,
            dist_m,
            road_z_m: Vec::new(),
            curb_dist_m: Vec::new(),
            has_road: true,
        };
        let mut heights = HashMap::new();
        heights.insert("native_flora:MESQUITE_03".to_string(), 420.0);
        heights.insert("native_flora:CACTUS_MX_01_01".to_string(), 500.0);
        heights.insert("native_flora:BANANATREE".to_string(), 380.0);
        heights.insert("native_flora:ACACIA_SMALL".to_string(), 200.0); // 200 * 0.7 = 140 < 200 cm

        let mut grouped: BTreeMap<(String, i32), Vec<[f64; 16]>> = BTreeMap::new();
        grouped.insert(
            ("oak".into(), 0),
            vec![
                mat(1_000.0, -800.0, 200.0, 1.2), // 8 m from route -> INCLUDED (<= 15 m)
                mat(2_000.0, 150.0, 100.0, 1.0),  // on route (< 3 m + r) -> EXCLUDED
                mat(2_500.0, 1_000.0, 100.0, 1.0), // 10 m from route -> INCLUDED (<= 15 m)
                mat(2_500.0, 2_500.0, 100.0, 1.0), // 25 m from route -> EXCLUDED (> 15 m)
                mat(5_000.0, 11_000.0, 0.0, 1.0), // 110 m from route, 10 m from Road_* -> INCLUDED (<= 12 m)
                mat(5_000.0, 11_500.0, 0.0, 1.0), // 115 m from route, 15 m from Road_* -> EXCLUDED (> 12 m)
                mat(5_000.0, 10_100.0, 0.0, 1.0), // 1 m from Road_* -> EXCLUDED
                mat(4_500.0, 9_500.0, 0.0, 1.0), // 95 m from route, 5 m from Road_* -> INCLUDED (<= 12 m)
            ],
        );
        grouped.insert(
            ("far_maple".into(), 0),
            vec![
                mat(2_500.0, 1_000.0, 100.0, 1.0), // 10 m from route, far_* impostor -> EXCLUDED
                mat(2_500.0, 3_500.0, 100.0, 1.0), // 35 m from route, far_* impostor -> EXCLUDED
            ],
        );
        for (sp, x_cm, y_cm, z_cm, sc) in [
            ("native_flora:MESQUITE_03", 3_200.0, -1_200.0, 300.0, 0.7), // 420*0.7=294>=200 -> IN
            ("native_flora:CACTUS_MX_01_01", 3_400.0, 900.0, 100.0, 0.8), // IN
            ("native_flora:BANANATREE", 3_600.0, 900.0, 100.0, 1.0),     // IN
            ("native_flora:ACACIA_SMALL", 3_700.0, 900.0, 100.0, 0.7),   // 140<200 -> OUT
            ("native_flora:CACTUSPRICKY", 3_800.0, 900.0, 100.0, 1.2),   // OUT
            ("native_flora:ALOEVERRA", 3_900.0, 900.0, 100.0, 1.5),      // OUT
            ("native_flora:BANANAPLANT", 4_000.0, 900.0, 100.0, 1.2),    // OUT
            ("gc_willow", 2_000.0, 600.0, 100.0, 1.0),                   // OUT
        ] {
            grouped.insert((sp.into(), 0), vec![mat(x_cm, y_cm, z_cm, sc)]);
        }
        grouped.insert(
            ("gc_rock".into(), 2), // LimestoneD (r=0.386)
            vec![
                mat(2_400.0, 800.0, 100.0, 3.0), // eff_r=1.158, 8 m off route -> INCLUDED
                mat(2_400.0, 200.0, 100.0, 3.0), // 2 m < 2.0 + 1.158 -> EXCLUDED
                mat(5_000.0, 11_000.0, 0.0, 3.0), // 10 m off Road_* -> INCLUDED
            ],
        );
        grouped.insert(
            ("gc_stone".into(), 1), // LimestoneB (r=0.218)
            vec![
                mat(2_600.0, 800.0, 100.0, 1.8), // eff_r=0.392 >= 0.30 -> INCLUDED
                mat(2_700.0, 800.0, 100.0, 0.9), // eff_r=0.196 < 0.30 -> EXCLUDED
            ],
        );

        let ctx = GroupedColliderContext {
            region: FoliageRegion::CentralEurope,
            route_ue_cm: &route_ue_cm,
            shift_m: [0.0, 0.0, 0.0],
            road_clearance: Some(&road_field),
            native_flora_heights_cm: &heights,
        };
        let capsule_batches = extract_grouped_tree_trunk_capsules(&grouped, &ctx);
        let rock_batches = extract_grouped_groundcover_rock_colliders(&grouped, &ctx);
        (capsule_batches, rock_batches)
    }

    #[test]
    fn grouped_tree_capsules_and_rocks_cover_native_and_road_field() {
        let (capsule_batches, rock_batches) = sample_grouped_colliders();
        let total_capsules: usize = capsule_batches.iter().map(|b| b.capsules.len()).sum();
        assert_eq!(
            total_capsules, 7,
            "expected 4 oaks (<= 15 m route / <= 12 m road; 25 m route & 15 m road rejected) + 0 far_maple + MESQUITE_03 + CACTUS_MX_01_01 + BANANATREE"
        );
        let total_rocks: usize = rock_batches.iter().map(|b| b.boxes.len()).sum();
        assert_eq!(total_rocks, 3, "expected 2 gc_rock + 1 large gc_stone");

        // Verify round-trip into BakedData SimpleColliderAggregatedData.
        let mut builder = crate::bakeddata::BakedCollisionBuilder::new();
        for batch in &capsule_batches {
            builder
                .add_simple_collider(
                    "None",
                    batch.owner.clone(),
                    "PM_WallWoodTreeTrunks",
                    Vec::new(),
                    Vec::new(),
                    batch.capsules.clone(),
                )
                .unwrap();
        }
        for batch in &rock_batches {
            builder
                .add_simple_collider(
                    "None",
                    batch.owner.clone(),
                    "PM_WallRock",
                    batch.boxes.clone(),
                    Vec::new(),
                    Vec::new(),
                )
                .unwrap();
        }
        let baked = builder.build();
        let parsed = crate::bakeddata::BakedDataUexp::parse(&baked.to_bytes()).unwrap();
        let parsed_caps: usize = parsed
            .simple_colliders
            .iter()
            .map(|c| c.capsules.len())
            .sum();
        let parsed_boxes: usize = parsed.simple_colliders.iter().map(|c| c.boxes.len()).sum();
        assert_eq!(parsed_caps, 7);
        assert_eq!(parsed_boxes, 3);
    }

    #[test]
    fn dense_256m_tree_patch_splits_into_64m_tree_trunk_cells_capped_at_32() {
        let mut grouped: BTreeMap<(String, i32), Vec<[f64; 16]>> = BTreeMap::new();
        let mut mats = Vec::with_capacity(1_000);
        // 25 x 40 uniform grid spanning [0, 256 m) x [0, 256 m) = 16 distinct 64 m cells
        // (12 cells with 60 trees -> 2 batches each; 4 cells with 70 trees -> 3 batches each).
        for gy in 0..40 {
            for gx in 0..25 {
                let x_cm = (f64::from(gx) + 0.5) * (25_600.0 / 25.0);
                let y_cm = (f64::from(gy) + 0.5) * (25_600.0 / 40.0);
                mats.push([
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x_cm, y_cm, 0.0,
                    1.0,
                ]);
            }
        }
        grouped.insert(("oak".to_string(), 0), mats);
        let heights = HashMap::new();
        let ctx = GroupedColliderContext {
            region: FoliageRegion::NordicSnow,
            route_ue_cm: &[],
            shift_m: [0.0, 0.0, 0.0],
            road_clearance: None,
            native_flora_heights_cm: &heights,
        };
        let batches = extract_grouped_tree_trunk_capsules(&grouped, &ctx);
        assert_eq!(
            batches.len(),
            36,
            "256 m patch must split across 16 64 m cells into 36 batches capped at 32"
        );
        let total: usize = batches.iter().map(|b| b.capsules.len()).sum();
        assert_eq!(total, 1_000);
        for batch in &batches {
            assert!(batch.owner.starts_with("PersistentLevel.TreeTrunks_6400_"));
            assert!(
                batch.capsules.len() <= TREE_TRUNK_MAX_CAPSULES_PER_BATCH,
                "{} exceeded cap: {}",
                batch.owner,
                batch.capsules.len()
            );
        }

        // Skewed single 64 m cell with 300 trees must sub-chunk into 9 x 32 + 12.
        let skewed: Vec<[f64; 16]> = (0..300)
            .map(|i| {
                [
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    100.0 + f64::from(i),
                    100.0,
                    0.0,
                    1.0,
                ]
            })
            .collect();
        let mut skewed_map = BTreeMap::new();
        skewed_map.insert(("pine".to_string(), 0), skewed);
        let skewed_batches = extract_grouped_tree_trunk_capsules(&skewed_map, &ctx);
        let sizes: Vec<usize> = skewed_batches.iter().map(|b| b.capsules.len()).collect();
        assert_eq!(sizes, vec![32, 32, 32, 32, 32, 32, 32, 32, 32, 12]);
    }

    #[test]
    fn route_band_check_is_exact_on_tight_hairpins() {
        // Construct a long route (> 64 samples) where only sample #35 (not divisible by 8)
        // dips close to the query point, which a stride-8 coarse scan would miss.
        let mut route: Vec<[f64; 3]> = (0..120)
            .map(|i| [f64::from(i) * 500.0, 20_000.0, 0.0])
            .collect();
        route[35] = [1_000.0, 1_000.0, 0.0];
        let query = [1_000.0, 1_200.0, 0.0];
        let idx = RouteBandIndex::new(&route, 500.0);
        assert!(idx.within(query, 500.0));
        assert!(!idx.within([1_000.0, 5_000.0, 0.0], 500.0));
    }

    #[test]
    fn cap_total_grass_instances_thins_uniformly_and_preserves_under_cap_and_non_grass() {
        let mk = |species: &str, x_cm: f64| FoliageInstance {
            species: species.to_string(),
            mesh_index: 0,
            position_cm: [x_cm, 0.0, 0.0],
            yaw_deg: 0.0,
            scale: 1.0,
        };

        // 600k grass + trees/native flora stays 100% untouched under the 650k cap.
        let mut under: Vec<FoliageInstance> = (0..600_000)
            .map(|i| mk("short_drygrass05", f64::from(i)))
            .collect();
        under.push(mk("oak", 42.0));
        under.push(mk("native_flora:ELEPHANTGRASS", 99.0));
        assert_eq!(
            cap_total_grass_instances(&mut under, MAX_TOTAL_GRASS_INSTANCES),
            0
        );
        assert_eq!(under.len(), 600_002);

        // 1.9M grass + non-grass thins deterministically to exactly 650,000 grass while keeping
        // 100% of trees and native flora (including ELEPHANTGRASS) intact and spread uniformly.
        let mut over: Vec<FoliageInstance> = (0..1_900_000)
            .map(|i| mk("short_drygrass05", f64::from(i)))
            .collect();
        over.push(mk("oak", 1.0));
        over.push(mk("native_flora:ELEPHANTGRASS", 2.0));
        let dropped = cap_total_grass_instances(&mut over, MAX_TOTAL_GRASS_INSTANCES);
        assert_eq!(dropped, 1_900_000 - MAX_TOTAL_GRASS_INSTANCES);

        let grass_after: Vec<f64> = over
            .iter()
            .filter(|i| i.is_grass_species())
            .map(|i| i.position_cm[0])
            .collect();
        assert_eq!(grass_after.len(), MAX_TOTAL_GRASS_INSTANCES);
        assert!(over.iter().any(|i| i.species == "oak"));
        assert!(
            over.iter()
                .any(|i| i.species == "native_flora:ELEPHANTGRASS")
        );
        // Verify uniform distribution across first, middle, and last thirds.
        let first_third = grass_after.iter().filter(|&&x| x < 633_333.0).count();
        let last_third = grass_after.iter().filter(|&&x| x >= 1_266_667.0).count();
        assert!(
            (215_000..=218_000).contains(&first_third) && (215_000..=218_000).contains(&last_third),
            "expected uniform grass thinning across stage thirds, got first={first_third} last={last_third}"
        );
    }

    #[test]
    fn prioritized_grass_cap_keeps_100_percent_roadside_before_thinning_hillsides() {
        let route_ue_cm: Vec<[f64; 3]> =
            (0..=40).map(|i| [f64::from(i) * 500.0, 0.0, 0.0]).collect();
        let mk = |species: &str, x_cm: f64, y_cm: f64| FoliageInstance {
            species: species.to_string(),
            mesh_index: 0,
            position_cm: [x_cm, y_cm, 0.0],
            yaw_deg: 0.0,
            scale: 1.0,
        };
        let mut instances = Vec::new();
        // 30 roadside (y = 10 m, inside 0-25 m route band)
        for i in 0..30 {
            instances.push(mk("short_drygrass05", f64::from(i) * 200.0, 1_000.0));
        }
        // 30 mid-slope (y = 40 m, inside 25-50 m)
        for i in 0..30 {
            instances.push(mk("short_drygrass05", f64::from(i) * 200.0, 4_000.0));
        }
        // 40 far hillside (y = 120 m, > 80 m)
        for i in 0..40 {
            instances.push(mk("short_drygrass05", f64::from(i) * 200.0, 12_000.0));
        }
        // 2 non-grass instances far away must always survive
        instances.push(mk("oak", 0.0, 20_000.0));
        instances.push(mk("gc_stone", 0.0, 20_000.0));

        // Place road strip only at x in [0, 10 m] (first 5 far items) so road priority adds
        // those 5 roadside-adjacent tufts ahead of the mid-slope bank.
        let mut dist_narrow = vec![f32::INFINITY; 400];
        dist_narrow[0] = 8.0; // row 0 covers WRCG y in [-125, -115], col 0 covers x in [0, 10]
        let road_narrow = RoadClearanceField {
            origin_m: [0.0, -125.0],
            cell_m: 10.0,
            width: 20,
            height: 20,
            dist_m: dist_narrow,
            road_z_m: Vec::new(),
            curb_dist_m: Vec::new(),
            has_road: true,
        };

        let dropped = cap_total_grass_instances_prioritized(
            &mut instances,
            50,
            &route_ue_cm,
            Some(&road_narrow),
            [0.0; 3],
        );
        assert_eq!(dropped, 50);
        let kept_tier0 = instances
            .iter()
            .filter(|i| {
                i.is_grass_species()
                    && ((i.position_cm[1] - 1_000.0).abs() < 1.0
                        || ((i.position_cm[1] - 12_000.0).abs() < 1.0
                            && i.position_cm[0] < 1_000.0))
            })
            .count();
        let kept_mid = instances
            .iter()
            .filter(|i| i.is_grass_species() && (i.position_cm[1] - 4_000.0).abs() < 1.0)
            .count();
        let kept_far = instances
            .iter()
            .filter(|i| {
                i.is_grass_species()
                    && (i.position_cm[1] - 12_000.0).abs() < 1.0
                    && i.position_cm[0] >= 1_000.0
            })
            .count();
        assert_eq!(
            kept_tier0, 29,
            "tier 0 (route + side-road) gets 38% reserved share + unused tier-2 slack"
        );
        assert_eq!(
            kept_mid, 13,
            "25-50 m bank receives its reserved 26% weighted share"
        );
        assert_eq!(
            kept_far, 8,
            "80-380 m overlook retains its reserved 16% weighted share"
        );
        assert!(instances.iter().any(|i| i.species == "oak"));
        assert!(instances.iter().any(|i| i.species == "gc_stone"));
    }

    #[test]
    fn allocate_tier_caps_reserves_mid_and_far_grass_instead_of_starving_to_zero() {
        let caps = allocate_tier_caps([800_000, 300_000, 200_000, 0], MAX_TOTAL_GRASS_INSTANCES);
        let total: usize = caps.iter().sum();
        assert_eq!(total, MAX_TOTAL_GRASS_INSTANCES);
        assert_eq!(caps, [351_000, 169_000, 130_000, 0]);
        let caps_all = allocate_tier_caps(
            [800_000, 300_000, 200_000, 200_000],
            MAX_TOTAL_GRASS_INSTANCES,
        );
        assert_eq!(caps_all, [247_000, 169_000, 130_000, 104_000]);
        assert_eq!(GRASS_TIER_WEIGHTS_PCT, [38, 26, 20, 16]);
        // Under-budget stages keep 100% of every tier untouched.
        assert_eq!(allocate_tier_caps([10, 20, 30, 40], 100), [10, 20, 30, 40]);
    }

    #[test]
    fn tier3_cap_prioritizes_boosted_overlook_and_drops_beyond_380m_first() {
        let route_ue_cm: Vec<[f64; 3]> =
            (0..=40).map(|i| [f64::from(i) * 500.0, 0.0, 0.0]).collect();
        let mk = |species: &str, x_cm: f64, y_cm: f64, scale: f64| FoliageInstance {
            species: species.to_string(),
            mesh_index: 0,
            position_cm: [x_cm, y_cm, 0.0],
            yaw_deg: 0.0,
            scale,
        };
        let mut instances = Vec::new();
        for i in 0..40 {
            instances.push(mk("short_drygrass05", f64::from(i) * 500.0, 1_000.0, 1.1));
            instances.push(mk("short_drygrass05", f64::from(i) * 500.0, 3_500.0, 1.1));
            instances.push(mk("short_drygrass05", f64::from(i) * 500.0, 6_500.0, 1.1));
        }
        // 16 boosted overlook tufts inside 80..380 m compete against 100 tiny PWS tufts and
        // 100 invisible tufts at 500 m (ke_08 A regression: PWS starved Tier 3 to 1.0%).
        for i in 0..16 {
            instances.push(mk(
                "short_drygrass05",
                f64::from(i) * 1_000.0,
                20_000.0,
                2.4,
            ));
        }
        for i in 0..100 {
            instances.push(mk("gc_straw", f64::from(i) * 200.0, 22_000.0, 1.15));
            instances.push(mk("gc_straw", f64::from(i) * 200.0, 50_000.0, 1.15));
        }
        let dropped = cap_total_grass_instances_prioritized(
            &mut instances,
            100,
            &route_ue_cm,
            None,
            [0.0; 3],
        );
        assert_eq!(dropped, 236);
        assert_eq!(instances.len(), 100);
        let kept_boosted = instances
            .iter()
            .filter(|i| (i.position_cm[1] - 20_000.0).abs() < 1.0)
            .count();
        let kept_pws_in_band = instances
            .iter()
            .filter(|i| (i.position_cm[1] - 22_000.0).abs() < 1.0)
            .count();
        let kept_beyond = instances
            .iter()
            .filter(|i| (i.position_cm[1] - 50_000.0).abs() < 1.0)
            .count();
        assert_eq!(
            kept_boosted, 16,
            "all 16 boosted Tier-3 overlook tufts must survive"
        );
        assert_eq!(
            kept_pws_in_band, 0,
            "tiny un-boosted PWS tufts must not starve boosted Tier 3"
        );
        assert_eq!(
            kept_beyond, 0,
            "grass beyond 380 m must be dropped first when over cap"
        );
    }

    #[test]
    fn grass_cull_distances_extend_tall_far_and_short_species() {
        assert_eq!((GRASS_START_CULL_CM, GRASS_END_CULL_CM), (13_000, 19_000));
        assert_eq!(
            (MEDIUM_GRASS_START_CULL_CM, MEDIUM_GRASS_END_CULL_CM),
            (18_000, 26_000)
        );
        assert_eq!(
            (TALL_GRASS_START_CULL_CM, TALL_GRASS_END_CULL_CM),
            (34_000, 48_000)
        );
        assert_eq!(grass_cull_distances_cm("gc_straw"), (34_000, 48_000));
        assert!(is_tall_or_far_grass_species("gc_straw"));
        assert!(is_far_overlook_grass_species("gc_straw"));
        assert!(is_tier3_non_fading_grass_species("gc_straw"));
        assert!(is_tier3_non_fading_grass_species("short_drygrass05"));
        assert!(is_tier3_non_fading_grass_species("short_drygrass06"));
        assert!(!is_tier3_non_fading_grass_species("gc_tall"));
        assert!(!is_tier3_non_fading_grass_species("gc_high"));
        for far in [
            "ELEPHANTGRASS",
            "native_flora:ELEPHANTGRASS",
            "gc_long_green",
            "gc_long_halfdry",
            "gc_field",
            "gc_tall",
            "gc_straw",
            "short_drygrass05",
            "short_drygrass06",
            "SM_Drygrass06",
            "gc_ext_green",
            "gc_high",
            "gc_wild",
            "SM_WildGrassElatia01Wide",
        ] {
            assert_eq!(
                grass_cull_distances_cm(far),
                (34_000, 48_000),
                "{far} must use extended far-overlook grass cull"
            );
            assert!(is_far_overlook_grass_species(far));
            assert!(is_tall_or_far_grass_species(far));
        }
        for short in [
            "short_greengrass03",
            "short_wildgrass02",
            "gc_ribwort",
            "gc_clump",
        ] {
            assert_eq!(
                grass_cull_distances_cm(short),
                (13_000, 19_000),
                "{short} must use short grass cull"
            );
            assert!(!is_far_overlook_grass_species(short));
            assert!(!is_tall_or_far_grass_species(short));
        }
    }

    #[test]
    fn far_overlook_tier3_generates_wide_boosted_grass_within_650k_cap() {
        assert_eq!(SPLAT_GRASS_MAX_DIST_M, 380.0);
        const {
            assert!(TALL_GRASS_END_CULL_CM >= 48_000);
        }
        assert_eq!(grass_priority_tier(80.0, f32::INFINITY), 2);
        assert_eq!(grass_priority_tier(80.1, f32::INFINITY), 3);
        assert_eq!(grass_priority_tier(379.9, f32::INFINITY), 3);

        let (w, h) = (395usize, 12usize);
        let route_dist: Vec<f32> = (0..h).flat_map(|_| (0..w).map(|gx| gx as f32)).collect();
        let road_dist = vec![50.0f32; w * h];
        let classes = vec![GroundcoverClass::Dry; w * h];
        let heights = vec![100.0f32; w * h];

        for region in [
            FoliageRegion::Savanna,
            FoliageRegion::CentralEurope,
            FoliageRegion::EastAsia,
        ] {
            let mut grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
            grid.budget = MAX_TOTAL_GRASS_INSTANCES;
            let mut out = Vec::new();
            generate_splat_grass(&grid, region, &mut out);
            let tier3: Vec<&FoliageInstance> = out
                .iter()
                .filter(|i| {
                    let x = i.position_cm[0] / 100.0;
                    // Cell gx=80 has route_dist=80.0 (Tier 2) and spans x in [80, 81); gx>=81 is Tier 3.
                    (81.0..380.0).contains(&x)
                })
                .collect();
            assert!(
                !tier3.is_empty(),
                "{region:?} must emit grass across 80..380 m overlook band"
            );
            assert!(
                tier3.iter().any(|i| i.position_cm[0] / 100.0 >= 280.0),
                "{region:?} must populate distant overlook past 280 m (ke_08 A regression)"
            );
            assert!(
                out.iter().all(|i| i.position_cm[0] / 100.0 < 380.0),
                "{region:?} must not emit grass at or past 380 m"
            );
            assert!(
                out.len() <= MAX_TOTAL_GRASS_INSTANCES,
                "{region:?} exceeded MAX_TOTAL_GRASS_INSTANCES: {}",
                out.len()
            );
            for inst in tier3 {
                assert_eq!(
                    grass_cull_distances_cm(&inst.species),
                    (34_000, 48_000),
                    "{region:?} Tier 3 must select extended far-overlook species, got {}",
                    inst.species
                );
                if region == FoliageRegion::Savanna {
                    assert!(
                        is_tier3_non_fading_grass_species(&inst.species),
                        "Savanna Tier 3 must exclude Camera-Fading species, got {}",
                        inst.species
                    );
                }
                let def = regional_groundcover_def(region, &inst.species)
                    .expect("emitted Tier 3 species must exist in regional roster");
                assert!(
                    inst.scale as f32 >= def.scale[0] * FAR_OVERLOOK_SCALE_MIN - 1e-4
                        && inst.scale as f32 <= def.scale[1] * FAR_OVERLOOK_SCALE_MAX + 1e-4,
                    "{region:?} Tier 3 scale {} outside boosted range for {}",
                    inst.scale,
                    inst.species
                );
                if inst.species == "short_drygrass06" {
                    assert!(
                        inst.scale as f32 * def.height_m <= FAR_OVERLOOK_MAX_HEIGHT_M + 1e-3,
                        "short_drygrass06 height {} exceeds cap {}",
                        inst.scale as f32 * def.height_m,
                        FAR_OVERLOOK_MAX_HEIGHT_M
                    );
                }
            }
        }
    }

    fn make_test_road_quad_prm(path: &str, positions: Vec<[f32; 3]>) -> ExtractedPrmAsset {
        use wrcg_formats::prm::{PrmFile, PrmLod, PrmSection, PrmSubmesh};

        ExtractedPrmAsset {
            virtual_path: path.to_string(),
            kind: PrmSourceKind::Road,
            node_id: None,
            materials: Vec::new(),
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
            prm: PrmFile {
                materials: Vec::new(),
                phys_meshes: Vec::new(),
                sections: vec![PrmSection {
                    transform: glam::Mat4::IDENTITY,
                    lods: vec![PrmLod {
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
                            indices: vec![0, 1, 2, 0, 2, 3],
                        }],
                    }],
                }],
            },
        }
    }

    #[test]
    fn sloped_hairpin_road_triangle_clears_grass_and_stones_with_margin() {
        // Steep sloped hairpin road triangle spanning z=40..48 m inside x=[6,14], y=[4,12],
        // with a separate elevated bridge deck 8 m higher (z=52 m) overlapping part of the cell.
        let hairpin_prm = make_test_road_quad_prm(
            "WIN32/ROAD/HAIRPIN_APEX.PRM",
            vec![
                [6.0, 4.0, 40.0],
                [14.0, 4.0, 44.0],
                [14.0, 12.0, 48.0],
                [6.0, 12.0, 44.0],
            ],
        );
        let bridge_prm = make_test_road_quad_prm(
            "WIN32/ROAD/OVERPASS_BRIDGE.PRM",
            vec![
                [6.0, 4.0, 52.0],
                [14.0, 4.0, 52.0],
                [14.0, 12.0, 52.0],
                [6.0, 12.0, 52.0],
            ],
        );
        // Ground terrain follows the hairpin slope (z = 40 + 0.5*(x-6) + 0.5*(y-4)).
        let ground_fn = |x: f32, y: f32| 40.0 + 0.5 * (x - 6.0) + 0.5 * (y - 4.0);
        let field = build_road_clearance_field(
            &[bridge_prm, hairpin_prm],
            &[],
            Some(([0.0, 0.0], 24.0)),
            ground_fn,
        )
        .expect("clearance field should build");
        // Lower hairpin apex wins over the elevated bridge deck because ground_fn sits on the hairpin.
        assert_eq!(field.sample_dist_3d_m(6.0, 4.0, 40.0), 0.0);
        assert_eq!(field.sample_dist_3d_m(5.8, 4.0, 40.0), 0.0); // within 0.30 m safety margin!
        assert_eq!(field.sample_dist_3d_m(10.0, 8.0, 44.0), 0.0);
        // Farther from road (x = 20 m), clearance stays large.
        assert!(field.sample_dist_3d_m(20.0, 8.0, 44.0) > 2.0);
        // Elevated deck 8 m higher is still decoupled vertically.
        assert!(field.sample_dist_3d_m(10.0, 8.0, 52.0).is_infinite());

        let (w, h) = (24usize, 16usize);
        let route_dist = vec![5.0f32; w * h];
        let road_dist: Vec<f32> = (0..h)
            .flat_map(|gy| {
                let field = &field;
                (0..w).map(move |gx| field.sample_dist_m(gx as f32 + 0.5, gy as f32 + 0.5))
            })
            .collect();
        let classes = vec![GroundcoverClass::Grass; w * h];
        let heights: Vec<f32> = (0..h)
            .flat_map(|gy| (0..w).map(move |gx| ground_fn(gx as f32 + 0.5, gy as f32 + 0.5)))
            .collect();
        let mut grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
        grid.road_clearance = Some(&field);
        let mut grass_out = Vec::new();
        generate_splat_grass(&grid, FoliageRegion::EastAsia, &mut grass_out);
        let mut extras_out = Vec::new();
        generate_splat_groundcover_extras(&grid, FoliageRegion::EastAsia, &mut extras_out);
        assert!(
            grass_out.iter().all(|i| {
                let (x, y) = (i.position_cm[0] / 100.0, -i.position_cm[1] / 100.0);
                !(6.0..=14.0).contains(&x) || !(4.0..=12.0).contains(&y)
            }),
            "zero grass tufts may leak through the sloped hairpin road deck"
        );
        assert!(
            extras_out
                .iter()
                .filter(|i| i.species == "gc_stone" || i.species == "gc_rock")
                .all(|i| {
                    let (x, y) = (i.position_cm[0] / 100.0, -i.position_cm[1] / 100.0);
                    !(6.0..=14.0).contains(&x) || !(4.0..=12.0).contains(&y)
                }),
            "zero stones/rocks may leak through the sloped hairpin road deck"
        );
    }

    #[test]
    fn foliage_matrix_tilts_and_sinks_on_steep_slope_while_trees_stay_z_up() {
        let inst = FoliageInstance {
            species: "short_drygrass05".to_string(),
            mesh_index: 0,
            position_cm: [1_000.0, -500.0, 200.0],
            yaw_deg: 37.0,
            scale: 1.5,
        };
        let flat_grass =
            foliage_instance_matrix_on_slope(&inst, Some([0.0, 0.0, 1.0]), 0.7, 0.37, true);
        let tree_flat = foliage_instance_matrix_on_slope(
            &inst,
            Some([0.5, 0.0, 0.866_025_4]),
            3.5,
            10.0,
            false,
        );
        assert!((flat_grass[10] - 1.5).abs() < 1e-6);
        assert!((flat_grass[14] - 200.0).abs() < 1e-6);
        assert!((tree_flat[8]).abs() < 1e-6 && (tree_flat[9]).abs() < 1e-6);
        assert!((tree_flat[10] - 1.5).abs() < 1e-6);
        assert!((tree_flat[14] - 200.0).abs() < 1e-6);

        let sloped_grass =
            foliage_instance_matrix_on_slope(&inst, Some([0.5, 0.0, 0.866_025_4]), 0.7, 0.37, true);
        let up_len = Vec3::new(
            sloped_grass[8] as f32,
            sloped_grass[9] as f32,
            sloped_grass[10] as f32,
        )
        .length();
        assert!(
            (up_len - 1.5).abs() < 1e-4,
            "matrix scale must remain orthonormal"
        );
        assert!(
            sloped_grass[8] > 0.03 && sloped_grass[8] <= 1.5 * 20.0_f64.to_radians().sin() + 1e-4,
            "30 deg +X slope grass up-vector must tilt subtly (<= 20 deg) toward +X, got {}",
            sloped_grass[8]
        );
        assert!(
            sloped_grass[14] < 200.0,
            "30 deg slope grass must sink Z downhill, got {}",
            sloped_grass[14]
        );
        assert!(
            sloped_grass[14] >= 200.0 - f64::from(SHORT_GRASS_MAX_SLOPE_SINK_M * 100.0) - 1e-4,
            "short grass slope sink must stay capped at 12 cm, got {}",
            sloped_grass[14]
        );
        let tall_grass =
            foliage_instance_matrix_on_slope(&inst, Some([0.5, 0.0, 0.866_025_4]), 1.0, 1.0, true);
        assert!(
            (tall_grass[14] - (200.0 - f64::from(TALL_GROUNDCOVER_MAX_SLOPE_SINK_M * 100.0))).abs()
                < 1e-4,
            "tall groundcover slope sink must cap at 20 cm, got {}",
            tall_grass[14]
        );

        let cliff_grass =
            foliage_instance_matrix_on_slope(&inst, Some([0.985, 0.0, 0.174]), 0.7, 0.37, true);
        let cliff_tilt_deg = (cliff_grass[10] / 1.5).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            cliff_tilt_deg <= 20.0 + 1e-3,
            "80 deg cliff tilt must stay capped <= 20 deg upright, got {cliff_tilt_deg:.2} deg"
        );
    }

    #[test]
    fn short_grass_on_steep_slope_is_not_buried_underground() {
        let slope_rad = 40.0_f32.to_radians();
        let (sin40, cos40) = slope_rad.sin_cos();
        let z_at = |x: f32| 10.0 - x * slope_rad.tan();
        let pos = [
            [0.0_f32, 0.0, z_at(0.0)],
            [8.0, 0.0, z_at(8.0)],
            [8.0, 8.0, z_at(8.0)],
            [0.0, 8.0, z_at(0.0)],
        ];
        let sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2], [0, 2, 3]], &[0, 0]);
        let tuft_height_m = 0.35_f32;
        let surf_z_cm = f64::from(sampler.sample_z(4.0, 4.0).unwrap()) * 100.0;
        let base_z_cm =
            snap_foliage_z_to_terrain_cm(Some(&sampler), 4.0, 4.0, z_at(4.0), 0.0, true);
        let inst = FoliageInstance {
            species: "gc_straw".to_string(),
            mesh_index: 0,
            position_cm: [400.0, -400.0, base_z_cm],
            yaw_deg: 25.0,
            scale: 1.0,
        };
        let mat = foliage_instance_matrix_on_slope(
            &inst,
            Some([sin40, 0.0, cos40]),
            0.50,
            tuft_height_m,
            true,
        );
        let total_sink_cm = surf_z_cm - mat[14];
        let max_total_sink_cm =
            f64::from(GRASS_ROOT_SINK_CM + SHORT_GRASS_MAX_SLOPE_SINK_M * 100.0);
        assert!(
            total_sink_cm > 0.0 && total_sink_cm <= max_total_sink_cm + 1e-4,
            "0.35 m grass tuft on 40 deg slope must sink in (0, {max_total_sink_cm:.1}] cm, got {total_sink_cm:.2} cm"
        );
        let visible_fraction =
            (f64::from(tuft_height_m) * 100.0 - total_sink_cm) / (f64::from(tuft_height_m) * 100.0);
        assert!(
            visible_fraction >= 0.55,
            "0.35 m grass tuft on 40 deg slope must keep >= 55% above ground (crown clamp), got {:.1}%",
            visible_fraction * 100.0
        );

        let tree_seated_m = compute_tree_root_seated_z(
            Some(&sampler),
            4.0,
            4.0,
            z_at(4.0),
            DEFAULT_TREE_TRUNK_RADIUS_M,
            1.0,
        );
        let tree_sink_m = z_at(4.0) - tree_seated_m;
        assert!(
            (TREE_ROOT_MIN_SINK_M - 1e-4..=TREE_ROOT_MAX_SINK_M + 1e-4).contains(&tree_sink_m),
            "tree root sink on 40 deg slope must remain intact, got {tree_sink_m:.3} m"
        );
        let tree_mat =
            foliage_instance_matrix_on_slope(&inst, Some([sin40, 0.0, cos40]), 3.5, 10.0, false);
        assert!((tree_mat[14] - base_z_cm).abs() < 1e-6);
    }

    #[test]
    fn splat_grass_rejects_retaining_wall_cliff_rim_and_keeps_plateau_and_45deg_slope() {
        // Flat plateau (x in [0, 8], z = 520, nz = 1.0) next to sheer 3 m drop (x in [8, 16], z = 517, nz = 1.0).
        let pos = [
            [0.0f32, 0.0, 520.0],
            [8.0, 0.0, 520.0],
            [8.0, 16.0, 520.0],
            [0.0, 16.0, 520.0],
            [8.0, 0.0, 517.0],
            [16.0, 0.0, 517.0],
            [16.0, 16.0, 517.0],
            [8.0, 16.0, 517.0],
        ];
        let tris = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let sampler = TerrainSurfaceSampler::build(&pos, &tris, &[0, 0, 0, 0]);
        let (w, h) = (16usize, 16usize);
        let route_dist = vec![10.0f32; w * h];
        let road_dist = vec![20.0f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        // Flat heights_m isolates the retaining-wall rim guard from cell finite-difference slope.
        let flat_heights = vec![520.0f32; w * h];
        let mut grid = grass_grid(&route_dist, &road_dist, &classes, &flat_heights, w, h, true);
        grid.surface_sampler = Some(&sampler);

        assert!(
            has_cliff_rim_drop(&grid, 7.2, 8.0, 520.0),
            "tuft 0.8 m back from 3.0 m retaining-wall drop must be rejected"
        );
        assert!(
            !has_cliff_rim_drop(&grid, 6.0, 8.0, 520.0),
            "tuft 2.0 m back from rim must survive"
        );

        let mut grass_out = Vec::new();
        generate_splat_grass(&grid, FoliageRegion::EastAsia, &mut grass_out);
        let on_rim = grass_out
            .iter()
            .filter(|i| {
                let x = i.position_cm[0] / 100.0;
                x > 7.0 && x <= 8.0
            })
            .count();
        let back_from_rim = grass_out
            .iter()
            .filter(|i| i.position_cm[0] / 100.0 <= 6.5)
            .count();
        assert_eq!(
            on_rim, 0,
            "zero grass tufts may overhang retaining-wall rim"
        );
        assert!(
            back_from_rim > 0,
            "plateau grass >= 1.5 m back from the rim must survive"
        );

        let mut extras_out = Vec::new();
        generate_splat_groundcover_extras(&grid, FoliageRegion::EastAsia, &mut extras_out);
        let extras_on_rim = extras_out
            .iter()
            .filter(|i| {
                let x = i.position_cm[0] / 100.0;
                x > 7.0 && x <= 8.0
            })
            .count();
        assert_eq!(
            extras_on_rim, 0,
            "zero groundcover extras may overhang retaining-wall rim"
        );

        // Moderate hillside (drop = 0.55 m over 1.0 m ≈ 28.8 deg <= 32 deg) must still emit grass.
        let mut hill_heights = vec![0.0f32; w * h];
        for gy in 0..h {
            for gx in 0..w {
                hill_heights[gy * w + gx] = gx as f32 * 0.55;
            }
        }
        let hill_grid = grass_grid(&route_dist, &road_dist, &classes, &hill_heights, w, h, true);
        let mut hill_out = Vec::new();
        assert!(
            generate_splat_grass(&hill_grid, FoliageRegion::EastAsia, &mut hill_out) > 0,
            "moderate 28.8 deg hillside must survive cliff-rim guard"
        );
    }

    #[test]
    fn tunnel_roof_grass_survives_3d_road_clearance_while_road_level_clears() {
        use wrcg_formats::prm::{PrmFile, PrmLod, PrmSection, PrmSubmesh};

        let road_prm = ExtractedPrmAsset {
            virtual_path: "WIN32/ROAD/TUNNEL_ROAD.PRM".to_string(),
            kind: PrmSourceKind::Road,
            node_id: None,
            materials: Vec::new(),
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
            prm: PrmFile {
                materials: Vec::new(),
                phys_meshes: Vec::new(),
                sections: vec![PrmSection {
                    transform: glam::Mat4::IDENTITY,
                    lods: vec![PrmLod {
                        lod_index: 0,
                        submeshes: vec![PrmSubmesh {
                            geom_index: 0,
                            material_index: 0,
                            positions: vec![
                                [10.0, 0.0, 100.0],
                                [16.0, 0.0, 100.0],
                                [16.0, 20.0, 100.0],
                                [10.0, 20.0, 100.0],
                            ],
                            normals: Vec::new(),
                            uv_raw: Vec::new(),
                            tangents_raw: Vec::new(),
                            colors_raw: Vec::new(),
                            wet_raw: Vec::new(),
                            indices: vec![0, 1, 2, 0, 2, 3],
                        }],
                    }],
                }],
            },
        };
        let field =
            build_road_clearance_field(&[road_prm], &[], Some(([0.0, 0.0], 26.0)), |_, _| 100.0)
                .expect("clearance field should build");
        assert!(field.has_road);
        // Same XY over the road center: z=100 m is cleared, z=107 m tunnel roof survives,
        // and valley floor at z=94 m below an elevated bridge also survives.
        assert_eq!(field.sample_dist_3d_m(13.0, 10.0, 100.0), 0.0);
        assert!(field.sample_dist_3d_m(13.0, 10.0, 107.0).is_infinite());
        assert!(field.sample_dist_3d_m(13.0, 10.0, 94.0).is_infinite());

        let (w, h) = (26usize, 20usize);
        let route_dist = vec![5.0f32; w * h];
        let road_dist: Vec<f32> = (0..h)
            .flat_map(|gy| {
                let field = &field;
                (0..w).map(move |gx| field.sample_dist_m(gx as f32 + 0.5, gy as f32 + 0.5))
            })
            .collect();
        let classes = vec![GroundcoverClass::Grass; w * h];
        let roof_heights = vec![107.0f32; w * h];
        let mut roof_grid =
            grass_grid(&route_dist, &road_dist, &classes, &roof_heights, w, h, true);
        roof_grid.road_clearance = Some(&field);
        let mut roof_out = Vec::new();
        generate_splat_grass(&roof_grid, FoliageRegion::CentralEurope, &mut roof_out);
        let roof_over_road = roof_out
            .iter()
            .filter(|i| (1_100.0..=1_500.0).contains(&i.position_cm[0]))
            .count();
        assert!(
            roof_over_road > 0,
            "grass on tunnel roof (z=107 m) above road (z=100 m) must survive"
        );

        let road_heights = vec![100.0f32; w * h];
        let mut road_grid =
            grass_grid(&route_dist, &road_dist, &classes, &road_heights, w, h, true);
        road_grid.road_clearance = Some(&field);
        let mut road_out = Vec::new();
        generate_splat_grass(&road_grid, FoliageRegion::CentralEurope, &mut road_out);
        let road_over_deck = road_out
            .iter()
            .filter(|i| (1_100.0..=1_500.0).contains(&i.position_cm[0]))
            .count();
        assert_eq!(
            road_over_deck, 0,
            "grass at road level (z=100 m) must remain 100% cleared"
        );
    }

    #[test]
    fn splat_grass_rejects_steep_cliff_wall_cells_and_normals() {
        let (w, h) = (12usize, 6usize);
        let route_dist = vec![5.0f32; w * h];
        let road_dist = vec![10.0f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let mut heights = vec![0.0f32; w * h];
        for gy in 0..h {
            for gx in 0..w {
                // Steep 2 m rise per 1 m cell (~63 deg, normal.z ~0.45 < 0.65).
                heights[gy * w + gx] = gx as f32 * 2.0;
            }
        }
        let cliff_grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, false);
        let mut out = Vec::new();
        assert_eq!(
            generate_splat_grass(&cliff_grid, FoliageRegion::CentralEurope, &mut out),
            0,
            "steep cliff cells (normal.z < 0.65) must reject all grass placement"
        );
    }

    #[test]
    fn silhouette_jitter_breaks_clone_cacti_and_far_trees_without_touching_normal_oaks() {
        let mk_upright = |x_cm: f64, y_cm: f64, yaw_deg: f64, sc: f64| {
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
                x_cm,
                y_cm,
                0.0,
                1.0,
            ]
        };
        let mut cacti: Vec<[f64; 16]> = (0..6)
            .map(|i| mk_upright(f64::from(i) * 400.0, 0.0, 0.0, 1.0))
            .collect();
        let orig_cacti = cacti.clone();
        assert!(apply_silhouette_jitter_to_matrices(
            "native_flora:CACTUS_MX_01_01",
            &mut cacti
        ));
        let mut unique_yaws = std::collections::HashSet::new();
        let mut unique_heights = std::collections::HashSet::new();
        for (m, orig) in cacti.iter().zip(&orig_cacti) {
            assert_eq!(&m[12..15], &orig[12..15], "translation must be preserved");
            let sxy = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
            let sz = (m[8] * m[8] + m[9] * m[9] + m[10] * m[10]).sqrt();
            assert!((0.88..=1.12).contains(&sxy), "XY scale {sxy} out of ±12%");
            assert!((0.78..=1.22).contains(&sz), "height scale {sz} out of ±22%");
            // Up vector tilt from ±4° pitch/roll stays <= sqrt(2) * sin(4°) ≈ 0.099.
            let tilt_sin = m[8].hypot(m[9]) / sz;
            assert!(
                tilt_sin > 0.0 && tilt_sin <= 0.11,
                "unexpected organic tilt sine {tilt_sin}"
            );
            unique_yaws.insert((m[1].atan2(m[0]).to_degrees() * 10.0).round() as i64);
            unique_heights.insert((sz * 1_000.0).round() as i64);
        }
        assert_eq!(
            unique_yaws.len(),
            6,
            "identical cacti must receive distinct yaw"
        );
        assert!(
            unique_heights.len() >= 5,
            "identical cacti must vary height"
        );

        let mut far_trees = vec![
            mk_upright(1_000.0, 2_000.0, 12.0, 1.0),
            mk_upright(2_000.0, 2_500.0, 145.0, 0.9),
        ];
        assert!(apply_silhouette_jitter_to_matrices(
            "far_spruce",
            &mut far_trees
        ));
        assert!(is_silhouette_jitter_species("FarTree_Pine"));
        assert!(is_silhouette_jitter_species("native_flora:SAGUARCACTUS"));
        assert!(is_silhouette_jitter_species("native_flora:EUPHORBIAINGENS"));

        let mut oaks = vec![
            mk_upright(0.0, 0.0, 0.0, 1.0),
            mk_upright(500.0, 0.0, 0.0, 1.0),
        ];
        let oaks_orig = oaks.clone();
        assert!(!apply_silhouette_jitter_to_matrices("oak", &mut oaks));
        assert_eq!(oaks, oaks_orig);
    }

    #[test]
    fn silhouette_jitter_handles_tilted_mx_cacti_and_breaks_uniformity() {
        // WRCG terrain-aligned 0.09 rad tilted CACTUS_MX_01_01 matrices must NOT be skipped.
        let tilt = 0.09_f64;
        let (st, ct) = tilt.sin_cos();
        let mut tilted_cacti: Vec<[f64; 16]> = (0..6)
            .map(|i| {
                let sc = 1.5;
                [
                    ct * sc,
                    0.0,
                    -st * sc,
                    0.0,
                    0.0,
                    sc,
                    0.0,
                    0.0,
                    st * sc,
                    0.0,
                    ct * sc,
                    0.0,
                    f64::from(i) * 350.0,
                    500.0,
                    100.0,
                    1.0,
                ]
            })
            .collect();
        let tilted_orig = tilted_cacti.clone();
        assert!(apply_silhouette_jitter_to_matrices(
            "native_flora:CACTUS_MX_01_01",
            &mut tilted_cacti
        ));
        let mut tilted_yaws = std::collections::HashSet::new();
        let mut tilted_ups = std::collections::HashSet::new();
        let mut tilted_heights = std::collections::HashSet::new();
        for (m, orig) in tilted_cacti.iter().zip(&tilted_orig) {
            assert_eq!(&m[12..15], &orig[12..15]);
            let sxy = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt() / 1.5;
            let sz = (m[8] * m[8] + m[9] * m[9] + m[10] * m[10]).sqrt() / 1.5;
            assert!((0.88..=1.12).contains(&sxy), "tilted XY scale {sxy}");
            assert!((0.78..=1.22).contains(&sz), "tilted height scale {sz}");
            tilted_yaws.insert((m[1].atan2(m[0]).to_degrees() * 10.0).round() as i64);
            tilted_ups.insert((
                ((m[8] / (sz * 1.5)) * 1_000.0).round() as i64,
                ((m[9] / (sz * 1.5)) * 1_000.0).round() as i64,
            ));
            tilted_heights.insert((sz * 1_000.0).round() as i64);
        }
        assert_eq!(
            tilted_yaws.len(),
            6,
            "0.09-tilted cacti need 6 distinct yaws"
        );
        assert_eq!(
            tilted_ups.len(),
            6,
            "0.09-tilted cacti need 6 distinct tilts"
        );
        assert_eq!(
            tilted_heights.len(),
            6,
            "0.09-tilted cacti need 6 distinct heights"
        );
    }

    #[test]
    fn splat_grass_generator_prioritizes_roadside_over_far_hillsides_when_over_budget() {
        let (w, h) = (100usize, 10usize);
        let mut route_dist = vec![0.0f32; w * h];
        let road_dist = vec![20.0f32; w * h];
        for gy in 0..h {
            for gx in 0..w {
                // First 40 cols: 10 m (Tier 0). Last 60 cols: 45 m (Tier 1).
                route_dist[gy * w + gx] = if gx < 40 { 10.0 } else { 45.0 };
            }
        }
        let classes = vec![GroundcoverClass::Grass; w * h];
        let heights = vec![10.0f32; w * h];
        let mut grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
        // Above Tier 0 (~883) and below combined Tier 0 + Tier 1 (~1,525) so weighted reservation applies.
        grid.budget = 1_100;
        let mut out = Vec::new();
        generate_splat_grass(&grid, FoliageRegion::CentralEurope, &mut out);
        let near_capped = out.iter().filter(|i| i.position_cm[0] < 4_000.0).count();
        let far_capped = out.iter().filter(|i| i.position_cm[0] >= 4_000.0).count();

        let mut uncapped_grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
        uncapped_grid.budget = 500_000;
        let mut uncapped = Vec::new();
        generate_splat_grass(&uncapped_grid, FoliageRegion::CentralEurope, &mut uncapped);
        let near_uncapped = uncapped
            .iter()
            .filter(|i| i.position_cm[0] < 4_000.0)
            .count();
        let far_uncapped = uncapped
            .iter()
            .filter(|i| i.position_cm[0] >= 4_000.0)
            .count();
        let near_retention = near_capped as f64 / near_uncapped as f64;
        let far_retention = far_capped as f64 / far_uncapped as f64;
        assert!(
            near_retention > far_retention,
            "Tier 0 retention ({near_retention:.2}) must exceed Tier 1 ({far_retention:.2})"
        );
        assert!(
            far_capped >= 200,
            "Tier 1 must retain its weighted share instead of starving: {far_capped}"
        );
        assert!(near_capped < near_uncapped || far_capped < far_uncapped);
    }

    #[test]
    fn east_asia_broadleaf_has_zero_beech_bare_and_native_autumn_flora_classified() {
        let pool = regional_tree_pool(FoliageRegion::EastAsia, "oak");
        assert_ne!(pool, []);
        assert!(
            pool.iter()
                .all(|(pkg, obj)| !pkg.contains("BeechBare") && !obj.contains("BeechBare")),
            "EastAsia broadleaf pool must contain zero leafless BeechBare meshes: {pool:?}"
        );
        let far_pool = regional_tree_pool(FoliageRegion::EastAsia, "far_maple");
        assert!(far_pool.iter().all(|(_, obj)| !obj.contains("BeechBare")));

        for token in [
            "WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/TREE_03_YELLOW/TREE_03_YELLOW.PSI",
            "WIN32/GRAPH/VEGETATIONS_HOUDINI/BUSH/ERABLE/ERABLE.PSI",
            "WIN32/GRAPH/VEGETATIONS/BUSH/EGG_BUSH.PSI",
            "WIN32/GRAPH/VEGETATIONS/TREE/PINEJAPAN_01.PSI",
        ] {
            assert!(
                is_exotic_native_flora_token(token),
                "expected native flora token for {token}"
            );
        }
        assert!(is_tall_native_flora_tree_species(
            &native_flora_species_key("TREE_03_YELLOW.PSI")
        ));
        assert!(is_tall_native_flora_tree_species(
            &native_flora_species_key("ERABLE.PSI")
        ));
        assert!(is_tall_native_flora_tree_species(
            &native_flora_species_key("PINEJAPAN_01.PSI")
        ));
        assert!(!is_tall_native_flora_tree_species(
            &native_flora_species_key("EGG_BUSH.PSI")
        ));
        for token in [
            "SIBERIANPINE/TREE_SNOW-02-BAKED.PSI",
            "EUROPEANLINDEN/EUROPEANLINDEN_WINTER-01-SNOW.PSI",
            "NICOTIANAGLAUCA_SNOWBIG.PSI",
            "BUSHDEAD_SNOWLONG.PSI",
            "TREEFERN_01.PSI",
            "PONGA_01.PSI",
            "CYATHEA_DEALBATA.PSI",
            "NIKAU_PALM_01.PSI",
        ] {
            assert!(
                is_exotic_native_flora_token(token),
                "expected native flora token for {token}"
            );
        }
        for tall in [
            "SIBERIANPINE/TREE_SNOW-02-BAKED.PSI",
            "EUROPEANLINDEN/EUROPEANLINDEN_WINTER-01-SNOW.PSI",
            "NIKAU_PALM_01.PSI",
        ] {
            let key = native_flora_species_key(tall);
            assert!(
                is_tall_native_flora_tree_species(&key),
                "expected tall woody native flora for {key}"
            );
            assert!(
                is_tree_trunk_collider_candidate_with_heights(&key, 1.0, None),
                "expected trunk collider candidate for {key}"
            );
        }
        for low_or_fern in [
            "NICOTIANAGLAUCA_SNOWBIG.PSI",
            "BUSHDEAD_SNOWLONG.PSI",
            "TREEFERN_01.PSI",
            "PONGA_01.PSI",
            "CYATHEA_DEALBATA.PSI",
        ] {
            let key = native_flora_species_key(low_or_fern);
            assert!(
                !is_tall_native_flora_tree_species(&key),
                "expected non-trunk-woody native flora for {key}"
            );
            assert!(
                !is_tree_trunk_collider_candidate_with_heights(&key, 1.0, None),
                "must not emit fake trunk collider for {key}"
            );
        }
        for billboard in [
            "FI_FINLAND/PINE_BILLBOARD_01.PSI",
            "TREE_BILLBOARD_02.PSI",
            "FOREST_BILLBOARD_03.PSI",
        ] {
            assert!(
                !is_exotic_native_flora_token(billboard),
                "distant forest curtain {billboard} must not classify as native flora HISM"
            );
        }
        for seed in 0..32u32 {
            let def = pws_grass_species_def(FoliageRegion::EastAsia, "GRASS_CUT", seed).unwrap();
            assert!(
                !def.mesh_package.contains("SM_Sorrel_01"),
                "roadside PWS short grass must exclude 2 cm flat SM_Sorrel_01, got {}",
                def.id
            );
        }
    }

    #[test]
    fn splat_grass_blocks_rock_prop_obbs_with_tight_vertical_overlap() {
        let (w, h) = (16usize, 16usize);
        let route_dist = vec![5.0f32; w * h];
        let road_dist = vec![10.0f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let heights = vec![10.0f32; w * h];
        let rock_obb = PropObstacleObb {
            center_xy_m: [8.0, 8.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [2.0, 2.0],
            min_z_m: 9.6,
            max_z_m: 11.5,
            is_building: false,
            is_vehicle: false,
        };
        let high_arch_obb = PropObstacleObb {
            center_xy_m: [2.0, 2.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [1.5, 1.5],
            min_z_m: 11.2, // > ground (10.0) + 1.0
            max_z_m: 14.0,
            is_building: false,
            is_vehicle: false,
        };
        let buried_obb = PropObstacleObb {
            center_xy_m: [14.0, 2.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [1.5, 1.5],
            min_z_m: 7.0,
            max_z_m: 9.3, // < ground (10.0) - 0.5
            is_building: false,
            is_vehicle: false,
        };
        let obs = [rock_obb, high_arch_obb, buried_obb];
        let mut grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
        grid.prop_obstacles = &obs;
        let mut out = Vec::new();
        generate_splat_grass(&grid, FoliageRegion::EastAsia, &mut out);
        let mut outside_near_rock = 0usize;
        let mut under_arch = 0usize;
        let mut over_buried = 0usize;
        for inst in &out {
            let x_m = inst.position_cm[0] / 100.0;
            let y_m = -inst.position_cm[1] / 100.0;
            assert!(
                !((5.8..=10.2).contains(&x_m) && (5.8..=10.2).contains(&y_m)),
                "grass spawned inside padded rock OBB at ({x_m:.2}, {y_m:.2})"
            );
            if (x_m - 8.0).abs() > 2.5 && (x_m - 8.0).abs() < 4.5 && (y_m - 8.0).abs() < 2.0 {
                outside_near_rock += 1;
            }
            if (0.5..=3.5).contains(&x_m) && (0.5..=3.5).contains(&y_m) {
                under_arch += 1;
            }
            if (12.5..=15.5).contains(&x_m) && (0.5..=3.5).contains(&y_m) {
                over_buried += 1;
            }
        }
        assert!(
            outside_near_rock > 0,
            "expected grass to keep spawning > 0.5 m outside rock footprint"
        );
        assert!(under_arch > 0, "expected grass under high overhead arch");
        assert!(over_buried > 0, "expected grass above deeply buried rock");
    }

    #[test]
    fn splat_grass_suppresses_steep_rocky_layers_only() {
        let (w, h) = (16usize, 16usize);
        let route_dist = vec![5.0f32; w * h];
        let road_dist = vec![10.0f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let heights = vec![10.0f32; w * h];
        let mut steep_heights = vec![10.0f32; w * h];
        for gy in 0..h {
            for gx in 0..w {
                steep_heights[gy * w + gx] = gx as f32 * 0.58; // interior atan(0.58) = 30.1 deg (in (28, 32])
            }
        }
        let mossy_flags = classify_layer_flags("Rock_Mossy");
        let rock_flags = classify_layer_flags("Rock");
        let grass_flags = classify_layer_flags("Grass");
        assert!(mossy_flags.is_rocky() && rock_flags.is_rocky());
        assert!(!grass_flags.is_rocky());
        let steep_flags = vec![mossy_flags; w * h];
        let mut steep_grid = grass_grid(
            &route_dist,
            &road_dist,
            &classes,
            &steep_heights,
            w,
            h,
            true,
        );
        steep_grid.layer_flags = Some(&steep_flags);
        let mut steep_out = Vec::new();
        generate_splat_grass(&steep_grid, FoliageRegion::EastAsia, &mut steep_out);
        assert!(
            steep_out
                .iter()
                .all(|i| !(1.0..=15.0).contains(&(i.position_cm[0] / 100.0))),
            "steep (30.1 deg > 28 deg) interior Rock_Mossy cells must suppress splat grass"
        );
        let steep_grass_flags = vec![grass_flags; w * h];
        steep_grid.layer_flags = Some(&steep_grass_flags);
        let mut steep_grass_out = Vec::new();
        generate_splat_grass(&steep_grid, FoliageRegion::EastAsia, &mut steep_grass_out);
        assert!(
            steep_grass_out
                .iter()
                .any(|i| (1.0..=15.0).contains(&(i.position_cm[0] / 100.0))),
            "non-rocky Grass cells at 30.1 deg must still emit grass"
        );
        let mut flat_rock_grid =
            grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
        flat_rock_grid.layer_flags = Some(&steep_flags);
        let mut flat_rock_out = Vec::new();
        let flat_rock_n =
            generate_splat_grass(&flat_rock_grid, FoliageRegion::EastAsia, &mut flat_rock_out);
        assert!(flat_rock_n > 0);
    }

    #[test]
    fn stock_tree_height_scale_factor_normalizes_central_europe_and_wales_blackmaples() {
        let base_crown = stock_tree_crown_radius_m("SM_Blackmaple06");
        assert!(
            (stock_tree_height_scale_factor(FoliageRegion::CentralEurope, "SM_Blackmaple06")
                - 0.52)
                .abs()
                < 1e-6
        );
        assert!(
            (stock_tree_height_scale_factor(
                FoliageRegion::CentralEurope,
                "/Game/Foliage/Trees/Blackmaple/SM_Blackmaple01"
            ) - 0.52)
                .abs()
                < 1e-6
        );
        assert!(
            (stock_tree_crown_radius_m_for_region(FoliageRegion::CentralEurope, "SM_Blackmaple06")
                - base_crown * 0.52)
                .abs()
                < 1e-5
        );
        assert!(
            (stock_tree_height_scale_factor(FoliageRegion::Mediterranean, "SM_Blackmaple06")
                - 0.62)
                .abs()
                < 1e-6
        );
        assert!(
            (stock_tree_height_scale_factor(FoliageRegion::Wales, "SM_Blackmaple03") - 0.72).abs()
                < 1e-6
        );
        for region in [
            FoliageRegion::NordicSnow,
            FoliageRegion::EastAsia,
            FoliageRegion::Savanna,
            FoliageRegion::AridDesert,
            FoliageRegion::TemperateRainforest,
        ] {
            assert!(
                (stock_tree_height_scale_factor(region, "SM_Blackmaple06") - 1.0).abs() < 1e-6,
                "{region:?} must leave SM_Blackmaple06 unscaled"
            );
            assert!(
                (stock_tree_crown_radius_m_for_region(region, "SM_Blackmaple06") - base_crown)
                    .abs()
                    < 1e-5
            );
        }
        assert!(
            (stock_tree_height_scale_factor(FoliageRegion::CentralEurope, "SM_SpruceWales01")
                - 1.0)
                .abs()
                < 1e-6
        );
    }

    fn battered_wall_test_heights(w: usize, h: usize) -> Vec<f32> {
        let mut heights = vec![10.0f32; w * h];
        for gy in 0..h {
            for gx in 0..w {
                let x = gx as f32 + 0.5;
                heights[gy * w + gx] = if x <= 8.0 {
                    10.0
                } else if x >= 12.0 {
                    14.0
                } else {
                    10.0 + (x - 8.0)
                };
            }
        }
        heights
    }

    #[test]
    fn wall_exclusion_clears_battered_45deg_wall_grass_and_keeps_meadow_behind() {
        // Battered 45 deg retaining wall (nz = 0.707) over x in [8, 12], rising z = 10 -> 14,
        // flanked by flat meadow (z = 14) over x in [12, 20] and flat road shoulder (z = 10) below.
        let pos = [
            [0.0f32, 0.0, 10.0],
            [8.0, 0.0, 10.0],
            [8.0, 16.0, 10.0],
            [0.0, 16.0, 10.0],
            [8.0, 0.0, 10.0],
            [12.0, 0.0, 14.0],
            [12.0, 16.0, 14.0],
            [8.0, 16.0, 10.0],
            [12.0, 0.0, 14.0],
            [20.0, 0.0, 14.0],
            [20.0, 16.0, 14.0],
            [12.0, 16.0, 14.0],
        ];
        let tris = [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
            [8, 9, 10],
            [8, 10, 11],
        ];
        let sampler = TerrainSurfaceSampler::build(&pos, &tris, &[0; 6]);
        let (w, h) = (20usize, 16usize);
        let route_dist = vec![10.0f32; w * h];
        let road_dist = vec![15.0f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let heights = battered_wall_test_heights(w, h);
        let wall_tris = [
            ([8.0f32, 0.0, 10.0], [12.0, 0.0, 14.0], [12.0, 16.0, 14.0]),
            ([8.0, 0.0, 10.0], [12.0, 16.0, 14.0], [8.0, 16.0, 10.0]),
        ];

        // Baseline: with GRASS_MIN_NORMAL_Z = 0.80 (36.87 deg), the 45 deg wall face (nz = 0.707)
        // is already rejected by the slope guard even without wall_tris exclusion.
        let mut baseline_grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
        baseline_grid.surface_sampler = Some(&sampler);
        let mut baseline_out = Vec::new();
        generate_splat_grass(&baseline_grid, FoliageRegion::EastAsia, &mut baseline_out);
        assert!(
            baseline_out
                .iter()
                .all(|i| !(8.0..=12.0).contains(&(i.position_cm[0] / 100.0))),
            "45 deg wall face (nz=0.707) must be rejected by GRASS_MIN_NORMAL_Z=0.80"
        );

        // With apply_wall_and_curb_exclusions: 0 grass tufts on face or within 0.65 m, meadow 2 m
        // behind the wall (x >= 14 m) stays lush.
        let (fw, fh) = (w * 2, h * 2);
        let mut field = RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 0.5,
            width: fw,
            height: fh,
            dist_m: vec![15.0; fw * fh],
            road_z_m: Vec::new(),
            curb_dist_m: Vec::new(),
            has_road: false,
        };
        field.apply_wall_and_curb_exclusions(&wall_tris, &[]);
        assert!(field.has_road);
        assert_eq!(field.sample_dist_3d_m(10.0, 8.0, 12.0), 0.0);
        assert!(field.sample_dist_3d_m(14.0, 8.0, 14.0) > 1.0);

        let mut grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
        grid.surface_sampler = Some(&sampler);
        grid.road_clearance = Some(&field);
        let mut out = Vec::new();
        generate_splat_grass(&grid, FoliageRegion::EastAsia, &mut out);
        let in_wall_band: Vec<_> = out
            .iter()
            .filter(|i| (7.35..=12.65).contains(&(i.position_cm[0] / 100.0)))
            .collect();
        assert!(
            in_wall_band.is_empty(),
            "zero grass tufts may spawn on battered wall or within 0.65 m: {in_wall_band:?}"
        );
        assert!(
            out.iter().any(|i| i.position_cm[0] / 100.0 >= 14.0),
            "meadow 2 m behind the retaining wall must retain lush grass"
        );
    }

    #[test]
    fn curb_exclusion_rejects_stones_within_1_20m_and_keeps_off_road_stones() {
        assert!(is_stone_or_pebble_groundcover("gc_stone"));
        assert!(is_stone_or_pebble_groundcover("gc_rock"));
        assert!(is_stone_or_pebble_groundcover("SM_Rock01"));
        assert!(is_stone_or_pebble_groundcover("/Game/Props/SM_Pebble02"));
        assert!(!is_stone_or_pebble_groundcover("gc_willow"));
        assert!(!is_stone_or_pebble_groundcover("SM_Blackmaple06"));

        let (w, h) = (40usize, 16usize);
        let route_dist = vec![10.0f32; w * h];
        let road_dist = vec![10.0f32; w * h];
        let classes = vec![GroundcoverClass::Bare; w * h];
        let flags = vec![GroundcoverLayerFlags::from_bits(GroundcoverLayerFlags::STONY); w * h];
        let heights = vec![10.0f32; w * h];

        // Curb ribbon over x in [4.0, 4.5] at z = 10.0; no road PRM needed to test curb propagation.
        let curb_tris = [
            ([4.0f32, 0.0, 10.0], [4.5, 0.0, 10.0], [4.5, 16.0, 10.0]),
            ([4.0, 0.0, 10.0], [4.5, 16.0, 10.0], [4.0, 16.0, 10.0]),
        ];
        let (fw, fh) = (w * 2, h * 2);
        let mut field = RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 0.5,
            width: fw,
            height: fh,
            dist_m: vec![10.0; fw * fh],
            road_z_m: Vec::new(),
            curb_dist_m: Vec::new(),
            has_road: false,
        };
        field.apply_wall_and_curb_exclusions(&[], &curb_tris);
        assert_eq!(field.sample_dist_3d_m(4.25, 8.0, 10.0), 0.0);
        assert_eq!(field.sample_dist_3d_m(4.75, 8.0, 10.0), 0.0);

        let mut grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
        grid.layer_flags = Some(&flags);
        grid.road_clearance = Some(&field);
        let mut out = Vec::new();
        generate_splat_groundcover_extras(&grid, FoliageRegion::CentralEurope, &mut out);
        let stones_near_curb = out
            .iter()
            .filter(|i| i.species == "gc_stone")
            .filter(|i| {
                let x = i.position_cm[0] / 100.0;
                let clear = f64::from(GROUNDCOVER_STONE_ROAD_CLEAR_M);
                x >= 4.0 - clear && x <= 4.5 + clear
            })
            .count();
        let stones_off_road = out
            .iter()
            .filter(|i| i.species == "gc_stone" && i.position_cm[0] / 100.0 > 7.0)
            .count();
        assert_eq!(
            stones_near_curb, 0,
            "zero gc_stone pebbles may spawn within 1.20 m of a curb"
        );
        assert!(
            stones_off_road > 0,
            "off-road gc_stone pebbles beyond the curb margin must survive"
        );
    }

    #[test]
    fn drygrass06_on_half_meter_sloped_verge_embeds_at_tall_root_sink() {
        // 0.5 m sloped road verge rising linearly with x at 0.25 m/m (`z = 10.0 + 0.25 * x`),
        // matching a recessed sandy verge strip sampled on a 0.5 m grid.
        let mut pos = Vec::new();
        let mut tris = Vec::new();
        let (nw, nh) = (32usize, 32usize);
        for gy in 0..=nh {
            for gx in 0..=nw {
                let x = gx as f32 * 0.5;
                let y = gy as f32 * 0.5;
                pos.push([x, y, 10.0 + 0.25 * x]);
            }
        }
        let stride = nw + 1;
        for gy in 0..nh {
            for gx in 0..nw {
                let i0 = (gy * stride + gx) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + stride as u32;
                let i3 = i2 + 1;
                tris.push([i0, i1, i3]);
                tris.push([i0, i3, i2]);
            }
        }
        let layers = vec![0u8; tris.len()];
        let sampler = TerrainSurfaceSampler::build(&pos, &tris, &layers);
        let (w, h) = (16usize, 16usize);
        let route_dist = vec![2.0f32; w * h];
        let road_dist = vec![1.0f32; w * h];
        let classes = vec![GroundcoverClass::Dry; w * h];
        let heights = vec![10.0f32; w * h];
        let mut grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
        grid.surface_sampler = Some(&sampler);
        let mut out = Vec::new();
        generate_splat_grass(&grid, FoliageRegion::AridDesert, &mut out);
        let dry06: Vec<_> = out
            .iter()
            .filter(|i| i.species == "short_drygrass06")
            .collect();
        assert!(!dry06.is_empty(), "expected SM_Drygrass06 on arid verge");
        for inst in &dry06 {
            let x = (inst.position_cm[0] / 100.0) as f32;
            let y = (-inst.position_cm[1] / 100.0) as f32;
            let surf_cm = f64::from(sampler.sample_z(x, y).unwrap()) * 100.0;
            let embed_cm = surf_cm - inst.position_cm[2];
            assert!(
                (2.9..=3.1).contains(&embed_cm),
                "SM_Drygrass06 at ({x:.2}, {y:.2}) embedded {embed_cm:.2} cm (expected ~3.0 cm)"
            );
        }
        assert!((GRASS_ROOT_SINK_CM - 1.5).abs() < 1e-4);
        assert!((TALL_GRASS_ROOT_SINK_CM - 3.0).abs() < 1e-4);
        assert!((grass_root_sink_cm("SM_Drygrass05", 0.371) - GRASS_ROOT_SINK_CM).abs() < 1e-4);
        assert!((grass_root_sink_cm("SM_GreengrassLong02", 0.305) - 3.0).abs() < 1e-4);
        assert!((grass_root_sink_cm("SM_Sorrel_01", 0.020) - 0.5).abs() < 1e-4);
    }

    #[test]
    fn tree_root_seated_z_seats_40deg_convex_ridge_with_zero_downhill_hover() {
        // Convex ridge crest centered at (4, 4, z=10.0) with downhill perimeter dropping to 9.45 m
        // (~40° drop across trunk radius 0.65 m).
        let center = [4.0f32, 4.0, 10.0];
        let mut pos = vec![center];
        let mut tris = Vec::new();
        for i in 0..8usize {
            let ang = (i as f32) * (std::f32::consts::TAU / 8.0);
            let (sa, ca) = ang.sin_cos();
            let z = if i == 0 || i == 7 { 9.45 } else { 9.95 };
            pos.push([4.0 + ca * 0.65, 4.0 + sa * 0.65, z]);
            pos.push([4.0 + ca * 2.0, 4.0 + sa * 2.0, 8.2]);
        }
        for i in 0..8u32 {
            let ni = (i + 1) % 8;
            tris.push([0, 1 + i * 2, 1 + ni * 2]);
            tris.push([1 + i * 2, 2 + i * 2, 2 + ni * 2]);
            tris.push([1 + i * 2, 2 + ni * 2, 1 + ni * 2]);
        }
        let layers = vec![0u8; tris.len()];
        let sampler = TerrainSurfaceSampler::build(&pos, &tris, &layers);
        let seated = compute_tree_root_seated_z(Some(&sampler), 4.0, 4.0, 10.0, 0.50, 1.3);
        assert!(
            seated <= 9.23 + 1e-4,
            "convex ridge tree must seat at <= 9.23 m, got {seated:.4}"
        );
        // Flat ground embeds -0.22 m, and extreme drop clamps total sink to 1.60 m.
        let flat = TerrainSurfaceSampler::build(
            &[[0.0, 0.0, 10.0], [10.0, 0.0, 10.0], [0.0, 10.0, 10.0]],
            &[[0, 1, 2]],
            &[0],
        );
        let flat_z = compute_tree_root_seated_z(Some(&flat), 3.0, 3.0, 10.0, 0.55, 1.0);
        assert!(
            (flat_z - 9.78).abs() < 1e-4,
            "expected 9.78 m, got {flat_z}"
        );
        let cliff_pos = [
            [4.0f32, 4.0, 10.0],
            [6.0, 4.0, 2.0],
            [4.0, 6.0, 10.0],
            [2.0, 4.0, 10.0],
            [4.0, 2.0, 10.0],
        ];
        let cliff = TerrainSurfaceSampler::build(
            &cliff_pos,
            &[[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]],
            &[0; 4],
        );
        let cliff_z = compute_tree_root_seated_z(Some(&cliff), 4.0, 4.0, 10.0, 0.50, 1.0);
        assert!(
            (cliff_z - 8.40).abs() < 1e-4,
            "max sink must clamp to 1.60 m (8.40 m), got {cliff_z}"
        );
    }

    #[test]
    fn tree_root_seated_z_embeds_mild_12deg_berm_22cm_below_downhill_perimeter() {
        const { assert!(DEFAULT_TREE_TRUNK_RADIUS_M >= 0.50) };
        let slope = 12.0_f32.to_radians().tan();
        let berm_z = |x: f32| 10.0 - (x - 4.0) * slope;
        let pos = [
            [0.0f32, 0.0, berm_z(0.0)],
            [8.0, 0.0, berm_z(8.0)],
            [8.0, 8.0, berm_z(8.0)],
            [0.0, 8.0, berm_z(0.0)],
        ];
        let sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2], [0, 2, 3]], &[0, 0]);
        let r = DEFAULT_TREE_TRUNK_RADIUS_M;
        let seated = compute_tree_root_seated_z(Some(&sampler), 4.0, 4.0, 10.0, r, 1.0);
        let downhill_z = berm_z(4.0 + r);
        assert!(
            downhill_z - seated >= 0.22 - 1e-4,
            "12° berm tree base {seated:.4} m must embed >= 0.22 m below downhill edge {downhill_z:.4} m"
        );
    }

    #[test]
    fn arid_hillside_scarp_and_soil_keep_far_forest_density_up_to_48deg() {
        for layer in ["Gravel_Scarp", "orange_soil", "Rocky_soil"] {
            assert_eq!(
                classify_terrain_layer_for_region(layer, FoliageRegion::AridDesert),
                GroundcoverClass::Dry
            );
            assert_eq!(
                far_forest_density_per_ha_for_region(layer, FoliageRegion::AridDesert),
                28.0,
                "{layer} on AridDesert must use airy scrub-woodland density (28.0/ha)"
            );
            assert_eq!(
                classify_terrain_layer_for_region(layer, FoliageRegion::CentralEurope),
                GroundcoverClass::Bare
            );
        }
        assert_eq!(
            far_forest_density_per_ha_for_region("arid_rock_face", FoliageRegion::AridDesert),
            15.0
        );
        assert_eq!(
            far_forest_density_per_ha_for_region("Gravel_Scarp", FoliageRegion::Savanna),
            28.0
        );
        assert_eq!(
            classify_terrain_layer_for_region("Tarmac", FoliageRegion::AridDesert),
            GroundcoverClass::Blocked
        );
        assert_eq!(
            far_forest_density_per_ha_for_region("Tarmac", FoliageRegion::AridDesert),
            0.0
        );
        assert_eq!(FAR_FOREST_MAX_INSTANCES, 28_000);

        // 48° sloped Gravel_Scarp hillside (`tan(48°) = 1.1106`): AridDesert populates, CentralEurope drops.
        let mut terrain = flat_terrain(512.0, 4.0);
        let slope = 48.0_f32.to_radians().tan();
        for gy in 0..terrain.height_2m_height {
            for gx in 0..terrain.height_2m_width {
                terrain.heights_2m[gy * terrain.height_2m_width + gx] =
                    10.0 + gx as f32 * terrain.height_2m_cell_m * slope;
            }
        }
        let layers = vec![test_layer(0, "Gravel_Scarp")];
        let route: Vec<RoutePoint> = (0..=64)
            .map(|i| RoutePoint {
                s_m: f64::from(i) * 8.0,
                pos: glam::DVec3::new(0.0, f64::from(i) * 8.0, 10.0),
            })
            .collect();
        let mut arid_out = Vec::new();
        let mut ce_out = Vec::new();
        generate_far_forest_instances(
            &terrain,
            &layers,
            &route,
            [0.0; 3],
            FoliageRegion::AridDesert,
            None,
            &mut arid_out,
        );
        generate_far_forest_instances(
            &terrain,
            &layers,
            &route,
            [0.0; 3],
            FoliageRegion::CentralEurope,
            None,
            &mut ce_out,
        );
        assert!(
            arid_out.len() > 100,
            "48° AridDesert Gravel_Scarp hillside must retain trees, got {}",
            arid_out.len()
        );
        let ce_interior = ce_out
            .iter()
            .filter(|i| i.position_cm[0] < 50_800.0)
            .count();
        assert_eq!(
            ce_interior, 0,
            "48° CentralEurope interior slope must stay clipped at 45°, got {ce_interior}"
        );
    }

    #[test]
    fn wheat_and_crop_layers_block_grass_stones_and_far_forest() {
        for layer in [
            "Wheat",
            "wheat_cut",
            "barley_stubble",
            "plowed_field",
            "crop_dry",
            "crops",
            "furrow_soil",
            "oat_field",
            "corn_cut",
            "cornfield",
        ] {
            assert_eq!(
                classify_terrain_layer(layer),
                GroundcoverClass::Blocked,
                "{layer} must classify as Blocked"
            );
            let flags = classify_layer_flags(layer);
            assert!(!flags.allows_stones(), "{layer} must not allow stones");
            assert!(!flags.is_bare_verge(), "{layer} must not be a bare verge");
            assert_eq!(
                far_forest_density_per_ha(layer),
                0.0,
                "{layer} must have zero far-forest density"
            );
        }
        // Word-boundary safety: "corner_grass" must not match "corn".
        assert_eq!(
            classify_terrain_layer("corner_grass"),
            GroundcoverClass::Grass
        );
    }

    #[test]
    fn far_forest_with_obstacles_excludes_trees_inside_building_obb() {
        let terrain = flat_terrain(512.0, 4.0);
        let layers = vec![test_layer(0, "gravel_forest")];
        let route = vec![RoutePoint {
            s_m: 0.0,
            pos: glam::DVec3::new(0.0, 0.0, 10.0),
        }];
        let bldg = PropObstacleObb {
            center_xy_m: [250.0, 250.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [40.0, 40.0],
            min_z_m: 9.5,
            max_z_m: 22.0,
            is_building: true,
            is_vehicle: false,
        };
        let cliff_rock = PropObstacleObb {
            center_xy_m: [120.0, 250.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [50.0, 50.0],
            min_z_m: 9.5,
            max_z_m: 35.0,
            is_building: false,
            is_vehicle: false,
        };
        let mut unfiltered = Vec::new();
        generate_far_forest_instances(
            &terrain,
            &layers,
            &route,
            [0.0; 3],
            FoliageRegion::CentralEurope,
            None,
            &mut unfiltered,
        );
        let mut filtered = Vec::new();
        generate_far_forest_instances_with_obstacles(
            &FarForestRequest {
                terrain: &terrain,
                terrain_layers: &layers,
                route: &route,
                shift_m: [0.0; 3],
                region: FoliageRegion::CentralEurope,
                surface_sampler: None,
                prop_obstacles: &[bldg, cliff_rock],
            },
            &mut filtered,
        );
        let in_bldg = |inst: &FoliageInstance| {
            let x = inst.position_cm[0] / 100.0;
            let y = -inst.position_cm[1] / 100.0;
            (x - 250.0).abs() <= 42.0 && (y - 250.0).abs() <= 42.0
        };
        let in_cliff = |inst: &FoliageInstance| {
            let x = inst.position_cm[0] / 100.0;
            let y = -inst.position_cm[1] / 100.0;
            (x - 120.0).abs() <= 48.0 && (y - 250.0).abs() <= 48.0
        };
        assert!(
            unfiltered.iter().any(in_bldg),
            "baseline must place trees inside building region"
        );
        assert!(
            !filtered.iter().any(in_bldg),
            "obstacle-filtered far forest must exclude trees inside building OBB"
        );
        assert_eq!(
            filtered.iter().filter(|i| in_cliff(i)).count(),
            unfiltered.iter().filter(|i| in_cliff(i)).count(),
            "non-building cliff/rock OBB must NOT strip far-forest trees"
        );
        assert!(filtered.len() < unfiltered.len());
    }

    #[test]
    fn portugal_region_shares_med_trees_and_uses_non_rvt_green_rosters() {
        for pt in [
            "pt_ss4",
            "PT_Portugal",
            "PT2_PORTUGAL/SS4",
            "SSS_PT_LOUSADA",
        ] {
            assert_eq!(
                FoliageRegion::from_stage_id(pt),
                FoliageRegion::Portugal,
                "{pt} must resolve to FoliageRegion::Portugal"
            );
        }
        assert_eq!(
            FoliageRegion::from_stage_hint("PT_Portugal", true),
            FoliageRegion::NordicSnow
        );
        for dry in [
            "gr_ss3",
            "GR_ACROPOLIS",
            "ES_SPAIN",
            "IT_ITALY",
            "FR_CORSICA",
            "TK_TURKEY",
        ] {
            assert_eq!(
                FoliageRegion::from_stage_id(dry),
                FoliageRegion::Mediterranean,
                "{dry} must stay FoliageRegion::Mediterranean"
            );
        }
        assert_eq!(
            FoliageRegion::from_stage_id("MX_MEXICO"),
            FoliageRegion::AridDesert
        );

        assert_eq!(
            regional_tree_pool(FoliageRegion::Portugal, "pine"),
            regional_tree_pool(FoliageRegion::Mediterranean, "pine")
        );
        assert_eq!(
            regional_tree_pool(FoliageRegion::Portugal, "oak"),
            regional_tree_pool(FoliageRegion::Mediterranean, "oak")
        );
        assert_eq!(
            regional_rvt_assets(FoliageRegion::Portugal),
            &[] as &[(&str, &str)]
        );
        assert_eq!(
            stock_tree_height_scale_factor(FoliageRegion::Portugal, "SM_Blackmaple06"),
            stock_tree_height_scale_factor(FoliageRegion::Mediterranean, "SM_Blackmaple06")
        );

        let pt_roster = regional_groundcover_roster(FoliageRegion::Portugal);
        for forbidden in [
            "gc_straw",
            "gc_clump",
            "gc_long_green",
            "gc_field",
            "short_sorrel",
            "short_wildgrass03",
            "short_wildgrass02",
            "short_servicepark",
        ] {
            assert!(
                pt_roster.iter().all(|d| d.id != forbidden),
                "Portugal groundcover roster must exclude {forbidden}"
            );
        }
        for def in pt_roster {
            assert!(
                def.override_materials.is_empty(),
                "Portugal groundcover {} must not use RVT override materials",
                def.id
            );
        }
        assert_eq!(pt_roster.len(), 1);
        assert_eq!(pt_roster[0].id, "short_greengrass03");
        assert_eq!(pt_roster[0].scale, [0.70, 1.45]);

        let pt_extras = regional_groundcover_extras_roster(FoliageRegion::Portugal);
        let willow = pt_extras.iter().find(|d| d.id == "gc_willow").unwrap();
        assert_eq!(willow.scale, [0.95, 1.65]);
        assert!(willow.verge_mix_weight > GC_WILLOW_DEF.verge_mix_weight);
        assert!(pt_extras.iter().any(|d| d.id == "gc_broom"));

        let gr_roster = regional_groundcover_roster(FoliageRegion::Mediterranean);
        assert!(gr_roster.iter().any(|d| d.id == "gc_straw"));
    }

    #[test]
    fn portugal_stage_uses_green_grass_without_straw_while_greece_stays_golden() {
        for raw in ["GRASS_PACK_YELLOW", "GRASS_CUT", "ThickGrass", "Reed_Tall"] {
            for seed in 0..24u32 {
                let pt_def = pws_grass_species_def(FoliageRegion::Portugal, raw, seed).unwrap();
                assert_eq!(
                    pt_def.id, "short_greengrass03",
                    "Portugal PWS {raw} must pick pure olive-green short_greengrass03, got {}",
                    pt_def.id
                );
                assert!(
                    pt_def.override_materials.is_empty(),
                    "Portugal PWS {} must not carry RVT override materials",
                    pt_def.id
                );
            }
        }
        let gr_straw_hits = (0..24u32)
            .filter(|&seed| {
                pws_grass_species_def(FoliageRegion::Mediterranean, "GRASS_PACK_YELLOW", seed)
                    .unwrap()
                    .id
                    == "gc_straw"
            })
            .count();
        assert!(
            gr_straw_hits >= 12,
            "Greece PWS must stay strongly gc_straw, got {gr_straw_hits}/24"
        );

        let (w, h) = (40usize, 40usize);
        let route0 = vec![0.0f32; w * h];
        let road_near = vec![0.5f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let heights = vec![10.0f32; w * h];
        let grid = grass_grid(&route0, &road_near, &classes, &heights, w, h, true);
        let mut pt_out = Vec::new();
        generate_splat_grass(&grid, FoliageRegion::Portugal, &mut pt_out);
        for inst in &pt_out {
            assert!(
                !matches!(
                    inst.species.as_str(),
                    "gc_straw"
                        | "gc_clump"
                        | "gc_long_green"
                        | "gc_field"
                        | "short_sorrel"
                        | "short_wildgrass03"
                        | "short_wildgrass02"
                        | "short_servicepark"
                ),
                "Portugal splat grass emitted forbidden species {}",
                inst.species
            );
            let def = regional_groundcover_def(FoliageRegion::Portugal, &inst.species).unwrap();
            assert!(
                def.override_materials.is_empty(),
                "Portugal splat grass {} must not use RVT override materials",
                inst.species
            );
        }
        assert!(pt_out.iter().any(|i| i.species == "short_greengrass03"));

        // Tier-3 overlooks on Portugal must stay on pure olive-green short_greengrass03 with zero
        // gc_straw, DryGrass01-backed species, or RVT-black species.
        let route_far = vec![200.0f32; w * h];
        let road_far = vec![50.0f32; w * h];
        let far_grid = grass_grid(&route_far, &road_far, &classes, &heights, w, h, true);
        let mut pt_tier3 = Vec::new();
        generate_splat_grass(&far_grid, FoliageRegion::Portugal, &mut pt_tier3);
        assert_ne!(
            pt_tier3.len(),
            0,
            "Portugal Tier-3 overlook must emit grass"
        );
        for inst in &pt_tier3 {
            assert!(
                !matches!(
                    inst.species.as_str(),
                    "gc_straw"
                        | "gc_clump"
                        | "gc_long_green"
                        | "gc_field"
                        | "short_sorrel"
                        | "short_wildgrass03"
                        | "short_wildgrass02"
                        | "short_servicepark"
                ),
                "Portugal Tier-3 overlook emitted forbidden species {}",
                inst.species
            );
            let def = regional_groundcover_def(FoliageRegion::Portugal, &inst.species).unwrap();
            assert_eq!(def.override_materials, []);
        }
    }

    #[test]
    fn med_groundcover_eliminates_dark_clump_and_field_on_bare_verges() {
        let clump = MED_GROUNDCOVER.iter().find(|d| d.id == "gc_clump").unwrap();
        let field = MED_GROUNDCOVER.iter().find(|d| d.id == "gc_field").unwrap();
        let straw = MED_GROUNDCOVER.iter().find(|d| d.id == "gc_straw").unwrap();
        let dry05 = MED_GROUNDCOVER
            .iter()
            .find(|d| d.id == "short_drygrass05")
            .unwrap();
        assert_eq!(clump.weights[4], 0.0);
        assert_eq!(clump.verge_weight, 0.0);
        assert_eq!(field.weights[4], 0.0);
        assert_eq!(field.verge_weight, 0.0);
        assert!(straw.weights[4] >= 0.12 - 1e-5);
        assert!(straw.verge_weight >= 0.60 - 1e-5);
        assert!(dry05.weights[4] >= 0.03 - 1e-5);
        assert!(dry05.verge_weight >= 0.50 - 1e-5);
        let bare_sum: f32 = MED_GROUNDCOVER.iter().map(|d| d.weights[4]).sum();
        assert!(
            (bare_sum - 0.18).abs() < 1e-5,
            "MED_GROUNDCOVER bare sum must stay 0.18/m² base, got {bare_sum}"
        );
    }

    #[test]
    fn dry_med_bare_verge_boosts_golden_grass_near_road_only() {
        let (w, h) = (60usize, 60usize);
        let heights = vec![10.0f32; w * h];
        let route0 = vec![0.0f32; w * h];
        let road_near = vec![0.5f32; w * h];
        let road_far = vec![12.0f32; w * h];
        let bare = vec![GroundcoverClass::Bare; w * h];
        let blocked = vec![GroundcoverClass::Blocked; w * h];
        let field = RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 1.0,
            width: w,
            height: h,
            dist_m: vec![20.0f32; w * h],
            road_z_m: Vec::new(),
            curb_dist_m: Vec::new(),
            has_road: true,
        };
        let mut near_grid = grass_grid(&route0, &road_near, &bare, &heights, w, h, true);
        near_grid.road_clearance = Some(&field);
        let mut far_grid = grass_grid(&route0, &road_far, &bare, &heights, w, h, true);
        far_grid.road_clearance = Some(&field);
        let mut blocked_grid = grass_grid(&route0, &road_near, &blocked, &heights, w, h, true);
        blocked_grid.road_clearance = Some(&field);

        let mut near_out = Vec::new();
        let mut far_out = Vec::new();
        let mut blocked_out = Vec::new();
        generate_splat_grass(&near_grid, FoliageRegion::Mediterranean, &mut near_out);
        generate_splat_grass(&far_grid, FoliageRegion::Mediterranean, &mut far_out);
        generate_splat_grass(
            &blocked_grid,
            FoliageRegion::Mediterranean,
            &mut blocked_out,
        );

        let area = (w * h) as f32;
        let near_density = near_out.len() as f32 / area;
        let far_density = far_out.len() as f32 / area;
        assert!(
            (4.0..=4.6).contains(&near_density),
            "dry Med Bare verge at 0.5 m must smoothly boost golden grass to ~4.3/m², got {near_density:.3}"
        );
        assert!(
            (0.18..=0.30).contains(&far_density),
            "distant dry Med Bare (>10 m) must stay sparse (0.18 * 1.35 = 0.243/m²), got {far_density:.3}"
        );
        assert!(
            near_out
                .iter()
                .all(|i| i.species != "gc_clump" && i.species != "gc_field"),
            "dry Med Bare verge must emit zero dark gc_clump/gc_field"
        );
        assert!(near_out.iter().any(|i| i.species == "gc_straw"));
        assert!(near_out.iter().any(|i| i.species == "short_drygrass05"));
        assert_eq!(blocked_out.len(), 0, "Blocked layer must stay 0.0/m²");
    }

    #[test]
    fn birch_and_aspen_route_to_silver_birch_on_summer_regions_only() {
        for region in [
            FoliageRegion::CentralEurope,
            FoliageRegion::Wales,
            FoliageRegion::Mediterranean,
            FoliageRegion::TemperateRainforest,
        ] {
            for species in ["birch", "aspen", "BIRCH_S_01", "EUROPEAN_ASPEN_01"] {
                let pool = regional_tree_pool(region, species);
                assert_eq!(pool.len(), 6);
                assert!(
                    pool.iter().all(|(pkg, obj)| pkg.contains("Silverbirch")
                        && obj.starts_with("SM_Silverbirch")),
                    "{region:?} {species} must map to stock Silver Birch pool: {pool:?}"
                );
            }
        }
        assert!((stock_tree_crown_radius_m("SM_Silverbirch12") - 4.04).abs() < 1e-5);
        assert!((stock_tree_crown_radius_m("SM_Silverbirch14") - 5.91).abs() < 1e-5);
        // Winter regions keep bare Sweden birches instead of leafy green silver birches.
        let nordic_birch = regional_tree_pool(FoliageRegion::NordicSnow, "birch");
        assert!(
            nordic_birch
                .iter()
                .all(|(pkg, _)| !pkg.contains("Silverbirch/"))
        );
        assert!(
            nordic_birch
                .iter()
                .any(|(pkg, _)| pkg.contains("BirchBareSweden"))
        );
        // Summer Finland (`FI2_FINLAND`) maps to CentralEurope and receives leafy silver birches.
        assert_eq!(
            FoliageRegion::from_stage_id("FI2_FINLAND"),
            FoliageRegion::CentralEurope
        );
        assert!(
            regional_tree_pool(FoliageRegion::from_stage_id("FI2_FINLAND"), "birch")
                .iter()
                .all(|(pkg, obj)| pkg.contains("Silverbirch") && obj.starts_with("SM_Silverbirch"))
        );
        // Generic stems (`TREE`, `BUSH`, `PLANT`) qualify with their parent directory name.
        assert_eq!(
            native_flora_species_key("DATA:/VEG/TREE/BIRCH/TREE.PSI"),
            "native_flora:BIRCH_TREE"
        );
        assert_eq!(
            native_flora_species_key("DATA:/VEG/TREE/EUROPEANASPEN/TREE.PSI"),
            "native_flora:EUROPEANASPEN_TREE"
        );
        assert_eq!(
            native_flora_species_key("DATA:/VEG/TREE/SIBERIANPINE/TREE.PSI"),
            "native_flora:SIBERIANPINE_TREE"
        );
    }

    #[test]
    fn portugal_omits_sorrel_and_boosts_gravel_grass_and_verge_weights() {
        let pt = regional_groundcover_roster(FoliageRegion::Portugal);
        assert!(
            pt.iter().all(|d| !matches!(
                d.id,
                "short_sorrel"
                    | "short_wildgrass03"
                    | "short_wildgrass02"
                    | "short_servicepark"
                    | "gc_straw"
            )),
            "Portugal groundcover must omit short_sorrel, DryGrass01-backed wildgrass/servicepark, and gc_straw"
        );
        assert_eq!(pt[0].weights, [1.14, 0.56, 0.55, 0.62, 0.19]);
        let gravel_sum: f32 = pt.iter().map(|d| d.weights[2]).sum();
        let verge_sum: f32 = pt.iter().map(|d| d.verge_weight).sum();
        assert!((gravel_sum - 0.55).abs() < 1e-5, "got {gravel_sum}");
        assert!((verge_sum - 2.15).abs() < 1e-5, "got {verge_sum}");
        assert!(pt.iter().all(|d| d.override_materials.is_empty()));
    }

    #[test]
    fn savanna_grass_cut_stays_compact_while_mediterranean_stays_golden_straw() {
        assert_eq!(
            PWS_SAVANNA_SHORT_CANDIDATES,
            &["short_drygrass05", "gc_straw"]
        );
        let mut saw_dry05 = false;
        let mut saw_straw = false;
        for seed in 0..24u32 {
            let ke = pws_grass_species_def(FoliageRegion::Savanna, "GRASS_CUT", seed).unwrap();
            assert!(
                matches!(ke.id, "short_drygrass05" | "gc_straw"),
                "Savanna GRASS_CUT must stay compact drygrass/straw, got {}",
                ke.id
            );
            assert!(
                ke.scale[1] <= 1.25 + 1e-5,
                "Savanna GRASS_CUT {} scale max {} exceeds 1.25",
                ke.id,
                ke.scale[1]
            );
            assert!(
                ke.id != "gc_long_dry" && ke.id != "gc_long_halfdry",
                "Savanna GRASS_CUT must never emit tall {}",
                ke.id
            );
            saw_dry05 |= ke.id == "short_drygrass05";
            saw_straw |= ke.id == "gc_straw";
        }
        assert!(saw_dry05 && saw_straw);

        let straw = regional_groundcover_def(FoliageRegion::Savanna, "gc_straw").unwrap();
        let high = regional_groundcover_def(FoliageRegion::Savanna, "gc_high").unwrap();
        assert!(straw.weights[2] <= 0.12 + 1e-5 && straw.verge_weight <= 0.16 + 1e-5);
        assert!(high.weights[2] <= 0.03 + 1e-5);

        let gr_straw_hits = (0..24u32)
            .filter(|&seed| {
                pws_grass_species_def(FoliageRegion::Mediterranean, "GRASS_PACK_YELLOW", seed)
                    .unwrap()
                    .id
                    == "gc_straw"
            })
            .count();
        assert!(
            gr_straw_hits >= 12,
            "Mediterranean Greece must stay golden straw, got {gr_straw_hits}/24"
        );
    }

    #[test]
    fn curb_margin_clears_overhanging_grass_and_vertical_wall_crest_survives() {
        assert!((CURB_EXCLUSION_MARGIN_M - 0.38).abs() < 1e-5);

        // Vertical retaining wall along x = 8.0, y in [0, 16], rising z = 10 -> 14, plus a flat
        // top-cap triangle at z = 14.0 over x in [8.0, 8.6] and a road cell at z = 10.0.
        let wall_tris = [
            ([8.0f32, 0.0, 10.0], [8.0, 16.0, 10.0], [8.0, 16.0, 14.0]),
            ([8.0, 0.0, 10.0], [8.0, 16.0, 14.0], [8.0, 0.0, 14.0]),
            ([8.0, 0.0, 14.0], [8.6, 0.0, 14.0], [8.6, 16.0, 14.0]),
        ];
        let (fw, fh) = (40usize, 32usize);
        let mut field = RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 0.5,
            width: fw,
            height: fh,
            dist_m: vec![10.0; fw * fh],
            road_z_m: vec![f32::NAN; fw * fh],
            curb_dist_m: vec![f32::INFINITY; fw * fh],
            has_road: false,
        };
        // Pre-seed a road elevation right at the base of the wall (z = 10.0).
        let base_idx = field.cell_index(8.1, 8.0).unwrap();
        field.dist_m[base_idx] = 0.0;
        field.road_z_m[base_idx] = 10.0;
        field.apply_wall_and_curb_exclusions(&wall_tris, &[]);

        // Road base and vertical masonry face stay blocked.
        assert_eq!(field.sample_dist_3d_m(8.1, 8.0, 10.0), 0.0);
        assert_eq!(field.sample_dist_3d_m(8.1, 8.0, 12.0), 0.0);
        assert_eq!(field.sample_dist_3d_m(8.1, 8.0, 13.6), 0.0);
        // Shrub perched at or above wall_crest_z - 0.30 m (13.70 m) survives.
        assert!(field.sample_dist_3d_m(8.1, 8.0, 13.75).is_infinite());
        assert!(field.sample_dist_3d_m(8.1, 8.0, 14.0).is_infinite());
    }

    #[test]
    fn tall_retaining_wall_keeps_recessed_roadbed_excluded_while_normal_crest_survives() {
        let road_z = -15.255_f32;
        let recessed_z = -15.336_f32; // 8.1 cm below road (jp_07 gc_wild[1188] case)
        let (fw, fh) = (40usize, 32usize);
        let mk_field = || {
            let mut f = RoadClearanceField {
                origin_m: [-10.0, 0.0],
                cell_m: 0.5,
                width: fw,
                height: fh,
                dist_m: vec![10.0; fw * fh],
                road_z_m: vec![f32::NAN; fw * fh],
                curb_dist_m: vec![f32::INFINITY; fw * fh],
                has_road: false,
            };
            let idx = f.cell_index(0.1, 8.0).unwrap();
            f.dist_m[idx] = 0.0;
            f.road_z_m[idx] = road_z;
            (f, idx)
        };

        // 8.25 m tall wall beside the road: crest_rz would rise +3.95 m above road_z and push
        // recessed_z outside ±4.0 m, so road_z_m must stay locked at road_z.
        let tall_wall = [
            (
                [0.0f32, 0.0, road_z],
                [0.0, 16.0, road_z],
                [0.0, 16.0, -7.0],
            ),
            ([0.0, 0.0, road_z], [0.0, 16.0, -7.0], [0.0, 0.0, -7.0]),
        ];
        let (mut tall_field, tall_idx) = mk_field();
        tall_field.apply_wall_and_curb_exclusions(&tall_wall, &[]);
        assert!((tall_field.road_z_m[tall_idx] - road_z).abs() < 1e-4);
        assert_eq!(tall_field.sample_dist_3d_m(0.1, 8.0, road_z), 0.0);
        assert_eq!(tall_field.sample_dist_3d_m(0.1, 8.0, recessed_z), 0.0);
        assert_eq!(tall_field.sample_dist_3d_m(0.1, 8.0, road_z - 1.45), 0.0);

        // Normal 5.0 m wall beside the road: crest_rz is +0.70 m above road_z (<= +2.5 m), so both
        // recessed roadbed exclusion and crest foliage survival hold.
        let normal_wall = [
            (
                [0.0f32, 0.0, road_z],
                [0.0, 16.0, road_z],
                [0.0, 16.0, -10.255],
            ),
            (
                [0.0, 0.0, road_z],
                [0.0, 16.0, -10.255],
                [0.0, 0.0, -10.255],
            ),
        ];
        let (mut normal_field, _) = mk_field();
        normal_field.apply_wall_and_curb_exclusions(&normal_wall, &[]);
        assert_eq!(normal_field.sample_dist_3d_m(0.1, 8.0, recessed_z), 0.0);
        assert_eq!(normal_field.sample_dist_3d_m(0.1, 8.0, -10.65), 0.0);
        assert!(
            normal_field
                .sample_dist_3d_m(0.1, 8.0, -10.50)
                .is_infinite()
        );

        // Low/battered-toe wall segment beside road (jp_07 JP_WALL_07 case): crest_rz would drop
        // -3.97 m below pre_road_z and push +0.15 m road crown above ±4.0 m, so road_z_m must stay
        // locked at pre_road_z.
        let low_wall = [
            (
                [0.0f32, 0.0, road_z - 0.6],
                [0.0, 16.0, road_z - 0.6],
                [0.0, 16.0, road_z + 0.33],
            ),
            (
                [0.0, 0.0, road_z - 0.6],
                [0.0, 16.0, road_z + 0.33],
                [0.0, 0.0, road_z + 0.33],
            ),
        ];
        let (mut low_field, low_idx) = mk_field();
        low_field.apply_wall_and_curb_exclusions(&low_wall, &[]);
        assert!((low_field.road_z_m[low_idx] - road_z).abs() < 1e-4);
        assert_eq!(low_field.sample_dist_3d_m(0.1, 8.0, road_z + 0.15), 0.0);
        assert_eq!(low_field.sample_dist_3d_m(0.1, 8.0, recessed_z), 0.0);
    }

    #[test]
    fn nz_density_pebble_matching_and_rocky_scarp_stone_scatter() {
        let wales = regional_groundcover_roster(FoliageRegion::Wales);
        let grass_sum: f32 = wales.iter().map(|d| d.weights[0]).sum();
        let gravel_grass_sum: f32 = wales.iter().map(|d| d.weights[2]).sum();
        let verge_sum: f32 = wales.iter().map(|d| d.verge_weight).sum();
        assert!(grass_sum >= 1.40, "got {grass_sum}");
        assert!(gravel_grass_sum >= 0.55, "got {gravel_grass_sum}");
        assert!(verge_sum >= 2.10, "got {verge_sum}");

        // TemperateRainforest (NZ) gets modest 0.15/m² extra verge grass on Bare edges <= 4 m.
        let (w, h) = (40usize, 40usize);
        let route0 = vec![0.0f32; w * h];
        let road_near = vec![0.5f32; w * h];
        let road_far = vec![12.0f32; w * h];
        let bare = vec![GroundcoverClass::Bare; w * h];
        let heights = vec![10.0f32; w * h];
        let field = RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 1.0,
            width: w,
            height: h,
            dist_m: vec![20.0f32; w * h],
            road_z_m: Vec::new(),
            curb_dist_m: Vec::new(),
            has_road: true,
        };
        let mut near_grid = grass_grid(&route0, &road_near, &bare, &heights, w, h, true);
        near_grid.road_clearance = Some(&field);
        let mut far_grid = grass_grid(&route0, &road_far, &bare, &heights, w, h, true);
        far_grid.road_clearance = Some(&field);
        let mut near_out = Vec::new();
        let mut far_out = Vec::new();
        generate_splat_grass(
            &near_grid,
            FoliageRegion::TemperateRainforest,
            &mut near_out,
        );
        generate_splat_grass(&far_grid, FoliageRegion::TemperateRainforest, &mut far_out);
        let area = (w * h) as f32;
        assert!(
            near_out.len() as f32 / area > far_out.len() as f32 / area + 0.12,
            "NZ Bare verge near road must exceed distant Bare by ~0.15/m² (near={:.3}, far={:.3})",
            near_out.len() as f32 / area,
            far_out.len() as f32 / area
        );

        // Native WRCG pebble names must match pebble clearance.
        assert!(is_stone_or_pebble_groundcover("PEBBLES_M_01"));
        assert!(is_stone_or_pebble_groundcover(
            "native_flora:pebbles_m_group"
        ));
        assert!(is_stone_or_pebble_groundcover("pebble"));

        // RED_SCARPS and ROCKY_SOIL keep neutral stone/rock multipliers over plain Gravel.
        let scarp_flags = classify_layer_flags("RED_SCARPS");
        let rocky_flags = classify_layer_flags("ROCKY_SOIL");
        let plain_flags = classify_layer_flags("Gravel");
        assert!(scarp_flags.is_scarp() && scarp_flags.allows_stones());
        assert!(rocky_flags.is_rocky() && rocky_flags.allows_stones());
        assert!(!plain_flags.is_scarp() && !plain_flags.is_rocky());
        let plain_stone = splat_extra_density_with_verge(
            &GC_STONE_DEF,
            GroundcoverClass::Bare,
            plain_flags,
            5.0,
            2.0,
            1.0,
            None,
        );
        let scarp_stone = splat_extra_density_with_verge(
            &GC_STONE_DEF,
            GroundcoverClass::Bare,
            scarp_flags,
            5.0,
            2.0,
            1.0,
            None,
        );
        let rocky_rock = splat_extra_density_with_verge(
            &GC_ROCK_DEF,
            GroundcoverClass::Bare,
            rocky_flags,
            5.0,
            2.0,
            1.0,
            None,
        );
        let plain_rock = splat_extra_density_with_verge(
            &GC_ROCK_DEF,
            GroundcoverClass::Bare,
            plain_flags,
            5.0,
            2.0,
            1.0,
            None,
        );
        assert!((scarp_stone / plain_stone - ROCKY_VERGE_STONE_MULT).abs() < 1e-5);
        assert!((rocky_rock / plain_rock - ROCKY_VERGE_ROCK_MULT).abs() < 1e-5);
    }

    #[test]
    fn stone_and_rock_groundcover_reject_steep_slopes_and_keep_flat_ground() {
        let (w, h) = (32usize, 32usize);
        let route_dist = vec![8.0f32; w * h];
        let road_dist = vec![2.5f32; w * h];
        let classes = vec![GroundcoverClass::Bare; w * h];
        let flags = vec![GroundcoverLayerFlags::from_bits(GroundcoverLayerFlags::STONY); w * h];

        let run_heightfield = |normal_z: f32| {
            // dz/dx = tan(acos(normal_z)) so central-difference normal_z matches target exactly.
            let dz_dx = (1.0 - normal_z * normal_z).sqrt() / normal_z;
            let mut heights = Vec::with_capacity(w * h);
            for _y in 0..h {
                for x in 0..w {
                    heights.push(10.0 + x as f32 * dz_dx);
                }
            }
            let mut grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
            grid.layer_flags = Some(&flags);
            let mut out = Vec::new();
            generate_splat_groundcover_extras(&grid, FoliageRegion::Mediterranean, &mut out);
            out.into_iter()
                .filter(|i| matches!(i.species.as_str(), "gc_stone" | "gc_rock"))
                .count()
        };

        assert_eq!(
            run_heightfield(0.55),
            0,
            "gc_stone and gc_rock must be rejected on steep heightfield slopes (normal_z = 0.55)"
        );
        assert!(
            run_heightfield(0.95) > 0,
            "gc_stone and gc_rock must survive on gentle/flat ground (normal_z = 0.95)"
        );

        // Flat heightfield with steep surface-sampler wall (normal_z = 0.55) must also reject.
        let flat_heights = vec![10.0f32; w * h];
        let steep_dz_dx = (1.0 - 0.55_f32 * 0.55_f32).sqrt() / 0.55_f32;
        let max_x = w as f32;
        let max_y = h as f32;
        let pos = [
            [0.0, 0.0, 10.0],
            [max_x, 0.0, 10.0 + max_x * steep_dz_dx],
            [max_x, max_y, 10.0 + max_x * steep_dz_dx],
            [0.0, max_y, 10.0],
        ];
        let sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2], [0, 2, 3]], &[0, 0]);
        let mut sampler_grid =
            grass_grid(&route_dist, &road_dist, &classes, &flat_heights, w, h, true);
        sampler_grid.layer_flags = Some(&flags);
        sampler_grid.surface_sampler = Some(&sampler);
        let mut sampler_out = Vec::new();
        generate_splat_groundcover_extras(
            &sampler_grid,
            FoliageRegion::Mediterranean,
            &mut sampler_out,
        );
        assert_eq!(
            sampler_out
                .iter()
                .filter(|i| matches!(i.species.as_str(), "gc_stone" | "gc_rock"))
                .count(),
            0,
            "gc_stone and gc_rock must be rejected on steep surface_sampler walls (normal_z = 0.55)"
        );
    }

    #[test]
    fn central_europe_gc_rock_requires_rocky_scarp_or_bare_verge_and_respects_fence_obbs() {
        let (w, h) = (64usize, 24usize);
        let route_dist = vec![6.0f32; w * h];
        let road_dist = vec![3.0f32; w * h];
        let heights = vec![10.0f32; w * h];
        let grass_classes = vec![GroundcoverClass::Grass; w * h];
        let plain_stony =
            vec![GroundcoverLayerFlags::from_bits(GroundcoverLayerFlags::STONY); w * h];
        let mut lawn_grid = grass_grid(
            &route_dist,
            &road_dist,
            &grass_classes,
            &heights,
            w,
            h,
            true,
        );
        lawn_grid.layer_flags = Some(&plain_stony);
        let mut lawn_out = Vec::new();
        generate_splat_groundcover_extras(&lawn_grid, FoliageRegion::CentralEurope, &mut lawn_out);
        assert_eq!(
            lawn_out.iter().filter(|i| i.species == "gc_rock").count(),
            0,
            "CentralEurope must not spawn gc_rock boulders on manicured flat grass lawns"
        );
        assert!(lawn_out.iter().any(|i| i.species == "gc_stone"));

        let rocky_flags = vec![
            GroundcoverLayerFlags::from_bits(
                GroundcoverLayerFlags::STONY | GroundcoverLayerFlags::ROCKY,
            );
            w * h
        ];
        let mut rocky_grid = grass_grid(
            &route_dist,
            &road_dist,
            &grass_classes,
            &heights,
            w,
            h,
            true,
        );
        rocky_grid.layer_flags = Some(&rocky_flags);
        let mut rocky_out = Vec::new();
        generate_splat_groundcover_extras(
            &rocky_grid,
            FoliageRegion::CentralEurope,
            &mut rocky_out,
        );
        assert!(rocky_out.iter().any(|i| i.species == "gc_rock"));

        // Cloth fence segment covering the entire strip suppresses 100% of gc_rock and gc_stone.
        let fences: Vec<wrcg_formats::stage_extract::ClothFenceIr> = (0..=h)
            .map(|y| wrcg_formats::stage_extract::ClothFenceIr {
                name: format!("Fence_{y}"),
                kind: "NetCloth".to_string(),
                material_pma: "DE_FENCE.PMA".to_string(),
                points_wrcg_m: vec![[0.0, y as f32, 10.0], [w as f32, y as f32, 10.0]],
                height_m: 1.5,
                panel_width_m: 2.0,
                panel_count: 1,
                material: None,
            })
            .collect();
        let fence_obbs = build_cloth_fence_rock_obstacles(&fences);
        let mut fenced_grid = grass_grid(
            &route_dist,
            &road_dist,
            &grass_classes,
            &heights,
            w,
            h,
            true,
        );
        fenced_grid.layer_flags = Some(&rocky_flags);
        fenced_grid.rock_obstacles = &fence_obbs;
        let mut fenced_out = Vec::new();
        generate_splat_groundcover_extras(
            &fenced_grid,
            FoliageRegion::CentralEurope,
            &mut fenced_out,
        );
        assert_eq!(
            fenced_out
                .iter()
                .filter(|i| matches!(i.species.as_str(), "gc_stone" | "gc_rock"))
                .count(),
            0,
            "ClothFenceIr exclusion OBBs must block gc_rock and gc_stone from clipping fences"
        );
    }

    #[test]
    fn curb_exclusion_uses_diagonal_half_cell_and_curb_dist_band() {
        let (fw, fh) = (32usize, 32usize);
        let mut field = RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 0.5,
            width: fw,
            height: fh,
            dist_m: vec![10.0; fw * fh],
            road_z_m: vec![f32::NAN; fw * fh],
            curb_dist_m: vec![f32::INFINITY; fw * fh],
            has_road: false,
        };
        // Straight curb ribbon along x in [3.5, 4.0], plus a corner triangle reaching (4.27, 4.27)
        // so cell center (4.75, 4.75) sits at d = hypot(0.48, 0.48) = 0.6788 m: strictly between
        // CURB_EXCLUSION_MARGIN_M + 0.5*cell (0.63 m) and + 0.5*cell*SQRT_2 (0.7336 m).
        let curb_tris = [
            ([3.5f32, 8.0, 10.0], [4.0, 8.0, 10.0], [4.0, 14.0, 10.0]),
            ([3.5, 8.0, 10.0], [4.0, 14.0, 10.0], [3.5, 14.0, 10.0]),
            ([3.27, 4.27, 10.0], [4.27, 3.27, 10.0], [4.27, 4.27, 10.0]),
        ];
        field.apply_wall_and_curb_exclusions(&[], &curb_tris);

        let half_diag = 0.5 * 0.5 * std::f32::consts::SQRT_2;
        // Raw .PWS curb exclusion (d_curb = 0.25 <= 0.7336 m) zeros dist_m.
        assert_eq!(field.sample_dist_3d_m(4.25, 10.0, 10.0), 0.0);
        // Diagonal corner cell center (4.75, 4.75) must also be cleared by half_cell * SQRT_2.
        assert_eq!(field.sample_dist_3d_m(4.75, 4.75, 10.0), 0.0);
        // Outside excl_cutoff (d_center = 0.75 m > 0.7336 m), dist_m is untouched
        // while curb_dist_m records (d_center - half_cell_diag).
        assert_eq!(field.sample_dist_3d_m(4.75, 10.0, 10.0), 10.0);
        let cd_075 = field.sample_curb_dist_3d_m(4.75, 10.0, 10.0);
        let expected_075 = 0.75 - half_diag;
        assert!(
            (cd_075 - expected_075).abs() < 1e-4,
            "expected curb_dist_m={expected_075:.4}, got {cd_075:.4}"
        );
        // Outside excl_cutoff (d_center = 1.75 m), dist_m is untouched (no 1.20 m subtraction)
        // while curb_dist_m records (d_center - half_cell_diag).
        assert_eq!(field.sample_dist_3d_m(5.75, 10.0, 10.0), 10.0);
        let cd_175 = field.sample_curb_dist_3d_m(5.75, 10.0, 10.0);
        let expected_175 = 1.75 - half_diag;
        assert!(
            (cd_175 - expected_175).abs() < 1e-4,
            "expected curb_dist_m={expected_175:.4}, got {cd_175:.4}"
        );
        // Points beyond the 3.5 m curb probe band return INFINITY from sample_curb_dist_3d_m.
        assert!(field.sample_curb_dist_3d_m(8.25, 10.0, 10.0).is_infinite());
        assert!(field.sample_dist_3d_m(8.25, 10.0, 10.0) >= 9.9);
    }

    #[test]
    fn broom_creeper_max_horizontal_reach_clears_off_center_pivot() {
        let broom5 = BROOM_VARIANTS[4];
        assert_eq!(broom5.mesh_object, "SM_BroomCreeper05");
        let reach = broom5.max_horizontal_reach_m();
        assert!(
            reach > 0.90 && reach > broom5.radius_m + 0.40,
            "SM_BroomCreeper05 max_horizontal_reach_m must reflect off-center pivot (> 0.90 m), got {reach:.4}"
        );
        // Every BROOM_VARIANTS entry needs >= 0.555 m clearance at scale >= 0.8 once reach_m is used,
        // so uniform 0.50 m road clearance must suppress all gc_broom spawns (old radius_m allowed them).
        let (w, h) = (32usize, 32usize);
        let route_dist = vec![5.0f32; w * h];
        let road_dist = vec![1.0f32; w * h];
        let classes = vec![GroundcoverClass::Bare; w * h];
        let flags =
            vec![GroundcoverLayerFlags::from_bits(GroundcoverLayerFlags::BARE_VERGE); w * h];
        let heights = vec![10.0f32; w * h];
        let field = RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 1.0,
            width: w,
            height: h,
            dist_m: vec![0.50f32; w * h],
            road_z_m: Vec::new(),
            curb_dist_m: Vec::new(),
            has_road: true,
        };
        let mut grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
        grid.layer_flags = Some(&flags);
        grid.road_clearance = Some(&field);
        let mut out = Vec::new();
        generate_splat_groundcover_extras(&grid, FoliageRegion::Mediterranean, &mut out);
        assert!(
            out.iter().all(|i| i.species != "gc_broom"),
            "gc_broom must be rejected at 0.50 m clearance via max_horizontal_reach_m"
        );
    }

    #[test]
    fn dry_med_bare_verge_boost_is_monotone_and_continuous_at_boundary() {
        let distances = [0.0f32, 0.5, 1.0, 2.0, 3.0, 3.99, BARE_VERGE_BOOST_DIST_M];
        let boosts: Vec<f32> = distances
            .iter()
            .map(|&d| bare_verge_factor(d, GroundcoverClass::Bare, BareVergeBoost::DryMed).0)
            .collect();
        assert!((boosts[0] - 3.5).abs() < 1e-5);
        for pair in boosts.windows(2) {
            assert!(
                pair[0] > pair[1],
                "DryMed Bare boost must decrease strictly on [0, 4]: {boosts:?}"
            );
        }
        let (at_bound, edge_at_bound) = bare_verge_factor(
            BARE_VERGE_BOOST_DIST_M,
            GroundcoverClass::Bare,
            BareVergeBoost::DryMed,
        );
        let (past_bound, edge_past_bound) = bare_verge_factor(
            BARE_VERGE_BOOST_DIST_M + 0.001,
            GroundcoverClass::Bare,
            BareVergeBoost::DryMed,
        );
        assert!((at_bound - 1.0).abs() < 1e-6);
        assert_eq!(edge_at_bound, 0.0);
        assert_eq!(past_bound, 1.0);
        assert_eq!(edge_past_bound, 0.0);
        assert_eq!(
            bare_verge_factor(0.5, GroundcoverClass::Bare, BareVergeBoost::Rainforest).0,
            1.0
        );
        assert_eq!(
            bare_verge_factor(0.5, GroundcoverClass::Bare, BareVergeBoost::None),
            (1.0, 0.0)
        );
        // Dark gc_field dials back on DryMed GravelGrass verges while Grass hillsides stay untouched.
        let field = MED_GROUNDCOVER.iter().find(|d| d.id == "gc_field").unwrap();
        let gg_verge = splat_base_weight(
            field,
            2,
            GroundcoverClass::GravelGrass,
            1.0,
            BareVergeBoost::DryMed,
        );
        let gg_far = splat_base_weight(
            field,
            2,
            GroundcoverClass::GravelGrass,
            0.0,
            BareVergeBoost::DryMed,
        );
        let grass_verge = splat_base_weight(
            field,
            0,
            GroundcoverClass::Grass,
            1.0,
            BareVergeBoost::DryMed,
        );
        assert!(gg_verge < gg_far && (gg_verge - gg_far * 0.4).abs() < 1e-5);
        assert!((grass_verge - field.weights[0]).abs() < 1e-5);
    }

    fn make_exact_curb_field(d_curb: f32) -> RoadClearanceField {
        RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 1.0,
            width: 1,
            height: 1,
            dist_m: vec![10.0],
            road_z_m: vec![10.0],
            curb_dist_m: vec![d_curb],
            has_road: true,
        }
    }

    #[test]
    fn it03_curb_slope_reach_rejects_culprits_and_keeps_compact_bank_tufts() {
        let clump = MED_GROUNDCOVER.iter().find(|d| d.id == "gc_clump").unwrap();
        let straw = MED_GROUNDCOVER.iter().find(|d| d.id == "gc_straw").unwrap();
        let dry05 = MED_GROUNDCOVER
            .iter()
            .find(|d| d.id == "short_drygrass05")
            .unwrap();
        let tall = MED_GROUNDCOVER.iter().find(|d| d.id == "gc_tall").unwrap();
        let field_gc = MED_GROUNDCOVER.iter().find(|d| d.id == "gc_field").unwrap();
        let willow_var = GC_WILLOW_DEF.resolve_variant(0);
        let willow_reach = willow_var.radius_m.max(willow_var.max_horizontal_reach_m());
        let willow_h = (willow_var.extent_cm[2] * 2.0 * 0.01) as f32;
        let broom5 = BROOM_VARIANTS[4];
        let broom5_reach = broom5.radius_m.max(broom5.max_horizontal_reach_m());
        let broom5_h = (broom5.extent_cm[2] * 2.0 * 0.01) as f32;
        let nz = 0.88_f32;

        // Exact-distance Probe 20B/22 outer-curb culprit checks at nz = 0.88.
        let culprits = [
            (
                "short_drygrass05",
                0.90,
                dry05.radius_m,
                dry05.height_m,
                1.66,
            ),
            ("gc_willow", 0.99, willow_reach, willow_h, 1.64),
            ("gc_straw", 0.88, straw.radius_m, straw.height_m, 1.77),
            ("SM_BroomCreeper05", 0.82, broom5_reach, broom5_h, 1.02),
        ];
        for (name, d_curb, r, h, sc) in culprits {
            let f = make_exact_curb_field(d_curb);
            assert!(
                !clears_curb_slope_reach(Some(&f), [0.5, 0.5, 10.0], nz, r, h, sc),
                "{name} (sc={sc}) at d_curb={d_curb:.2} m must reject"
            );
        }
        // Compact mid-bank grass survives across true outer-curb d_curb = 0.90..1.40 m.
        for d_curb in [0.90_f32, 1.40] {
            let bank_f = make_exact_curb_field(d_curb);
            for (name, r, h, sc) in [
                ("gc_clump", clump.radius_m, clump.height_m, 1.0),
                ("gc_tall", tall.radius_m, tall.height_m, 1.0),
                ("gc_field", field_gc.radius_m, field_gc.height_m, 1.0),
            ] {
                assert!(
                    clears_curb_slope_reach(Some(&bank_f), [0.5, 0.5, 10.0], nz, r, h, sc),
                    "compact {name} (sc={sc}) at d_curb={d_curb:.2} m must survive"
                );
            }
        }
    }

    #[test]
    fn it03_curb_end_to_end_keeps_compact_foreground_bank_grass() {
        // Curb edge at x = 0.0 (ribbon x in [-0.5, 0.0], y in [0.0, 24.0], z = 10.0).
        // Cell 0.5 m grid puts x = 0.48 inside cell 0.25 (zeroed by CURB_EXCLUSION_MARGIN_M = 0.38
        // + half_cell_diag = 0.7336 m), x = 0.75 inside cell 0.75 (curb_dist_m = 0.3964 m), and
        // x = 1.25 inside cell 1.25 (dist_m untouched, curb_dist_m = 0.8964 m).
        let curb_tris = [
            ([-0.5f32, 0.0, 10.0], [0.0, 0.0, 10.0], [0.0, 24.0, 10.0]),
            ([-0.5, 0.0, 10.0], [0.0, 24.0, 10.0], [-0.5, 24.0, 10.0]),
        ];
        let (fw, fh) = (20usize, 48usize);
        let mut field = RoadClearanceField {
            origin_m: [-1.0, 0.0],
            cell_m: 0.5,
            width: fw,
            height: fh,
            dist_m: vec![10.0; fw * fh],
            road_z_m: vec![f32::NAN; fw * fh],
            curb_dist_m: vec![f32::INFINITY; fw * fh],
            has_road: false,
        };
        field.apply_wall_and_curb_exclusions(&[], &curb_tris);
        // Raw .PWS grass on the concrete gutter (d_curb = 0.48 m) stays rejected via dist_m == 0.0.
        assert_eq!(field.sample_dist_3d_m(0.48, 12.0, 10.0), 0.0);

        let nz = 0.88_f32;
        let dz_dx = (1.0 - nz * nz).sqrt() / nz;
        let (w, h) = (8usize, 24usize);
        let route = vec![3.0f32; w * h];
        let road = vec![2.5f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let heights: Vec<f32> = (0..(w * h))
            .map(|i| 10.0 - (i % w) as f32 * dz_dx)
            .collect();
        let (max_x, max_y) = (w as f32, h as f32);
        let pos = [
            [0.0, 0.0, 10.0],
            [max_x, 0.0, 10.0 - max_x * dz_dx],
            [max_x, max_y, 10.0 - max_x * dz_dx],
            [0.0, max_y, 10.0],
        ];
        let sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2], [0, 2, 3]], &[0, 0]);
        let mut grid = grass_grid(&route, &road, &classes, &heights, w, h, true);
        grid.road_clearance = Some(&field);
        grid.surface_sampler = Some(&sampler);
        let mut grass = Vec::new();
        generate_splat_grass(&grid, FoliageRegion::Mediterranean, &mut grass);
        let mut extras = Vec::new();
        generate_splat_groundcover_extras(&grid, FoliageRegion::Mediterranean, &mut extras);
        assert!(
            grass
                .iter()
                .filter(|i| i.species == "short_drygrass05")
                .all(|i| i.position_cm[0] / 100.0 >= 1.50),
            "no short_drygrass05 may survive inside cell 1.25 (d_curb = 0.8964 m) on nz=0.88 bank"
        );
        assert!(
            extras
                .iter()
                .filter(|i| i.species == "gc_willow")
                .all(|i| i.position_cm[0] / 100.0 >= 1.50),
            "no gc_willow may survive inside cell 1.25 (d_curb = 0.8964 m) on nz=0.88 bank"
        );
        for sp in ["gc_clump", "gc_tall", "gc_field"] {
            assert!(
                grass.iter().any(|i| {
                    let x = i.position_cm[0] / 100.0;
                    i.species == sp && (1.00..=1.58).contains(&x)
                }),
                "compact {sp} must survive on the 1.00..1.58 m foreground mid-bank"
            );
        }
    }

    #[test]
    fn gravel_verge_clearance_tiers_reject_wide_mats_and_keep_compact_straw() {
        let (w, h) = (10usize, 32usize);
        let route = vec![2.0f32; w * h];
        let road = vec![1.0f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let heights = vec![10.0f32; w * h];
        let mk_field = |dist_val: f32| RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 1.0,
            width: w,
            height: h,
            dist_m: vec![dist_val; w * h],
            road_z_m: vec![10.0; w * h],
            curb_dist_m: vec![f32::INFINITY; w * h],
            has_road: true,
        };
        let gravel_opts = SplatGrassOptions::default().with_gravel_verge_clearance(true);

        // Wide gc_wild (r=2.72 m) and medium short_drygrass05 (r=1.027 m) must be rejected
        // strictly across d_rd = 0.15..1.04 m, while compact gc_straw survives at d_rd = 0.55 m.
        for d_rd in [0.15_f32, 0.55, 1.04] {
            let field = mk_field(d_rd);
            let mut grid = grass_grid(&route, &road, &classes, &heights, w, h, true);
            grid.road_clearance = Some(&field);
            let mut out = Vec::new();
            generate_splat_grass_with_options(
                &grid,
                FoliageRegion::Mediterranean,
                gravel_opts,
                &mut out,
            );
            assert!(
                out.iter().all(|i| i.species != "gc_wild"),
                "gc_wild must be rejected on gravel at d_rd={d_rd:.2}"
            );
            assert!(
                out.iter().all(|i| i.species != "short_drygrass05"),
                "short_drygrass05 must be rejected on gravel at d_rd={d_rd:.2}"
            );
            if (d_rd - 0.55).abs() < 1e-4 {
                assert!(
                    out.iter()
                        .any(|i| i.species == "gc_straw" && i.scale <= 1.25),
                    "compact gc_straw must survive on gravel at d_rd=0.55 m"
                );
            }
        }

        // Verify build_road_clearance_field_with_margin uses 0.18 m vs default 0.30 m:
        // road edge at x = 0.80 m leaves cell center x = 1.25 m at d = 0.45 m, which is masked
        // under default tarmac safety margin (pad = 0.55 m) and open under gravel (pad = 0.43 m).
        let road_prm = make_test_road_quad_prm(
            "Road_Test.prm",
            vec![
                [-0.20, 0.0, 10.0],
                [0.80, 0.0, 10.0],
                [0.80, 10.0, 10.0],
                [-0.20, 10.0, 10.0],
            ],
        );
        let tarmac_field = build_road_clearance_field(
            std::slice::from_ref(&road_prm),
            &[],
            Some(([0.0, 0.0], 6.0)),
            |_, _| 10.0,
        )
        .unwrap();
        let gravel_field = build_road_clearance_field_with_margin(
            &[road_prm],
            &[],
            Some(([0.0, 0.0], 6.0)),
            ROAD_GRAVEL_SAFETY_MARGIN_M,
            |_, _| 10.0,
        )
        .unwrap();
        assert_eq!(tarmac_field.sample_dist_m(1.25, 5.0), 0.0);
        assert!(gravel_field.sample_dist_m(1.25, 5.0) > 0.0);
    }

    #[test]
    fn gravel_verge_compact_flat_lip_uses_shorter_cliff_rim_probe() {
        // Verify gr_04 flat lip bonus: compact gc_straw at 0.75 m from a sheer 3 m drop survives
        // under gravel_verge_clearance (0.55 m probe), while default tarmac (1.0 m probe) rejects.
        let pos = [
            [0.0f32, 0.0, 520.0],
            [8.0, 0.0, 520.0],
            [8.0, 16.0, 520.0],
            [0.0, 16.0, 520.0],
            [8.0, 0.0, 517.0],
            [16.0, 0.0, 517.0],
            [16.0, 16.0, 517.0],
            [8.0, 16.0, 517.0],
        ];
        let tris = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let sampler = TerrainSurfaceSampler::build(&pos, &tris, &[0, 0, 0, 0]);
        let (rw, rh) = (16usize, 16usize);
        let rim_route = vec![2.0f32; rw * rh];
        let rim_road = vec![1.0f32; rw * rh];
        let rim_classes = vec![GroundcoverClass::Grass; rw * rh];
        let rim_heights = vec![520.0f32; rw * rh];
        let mut rim_grid = grass_grid(
            &rim_route,
            &rim_road,
            &rim_classes,
            &rim_heights,
            rw,
            rh,
            true,
        );
        rim_grid.surface_sampler = Some(&sampler);
        let mut rim_default = Vec::new();
        let mut rim_gravel = Vec::new();
        generate_splat_grass(&rim_grid, FoliageRegion::Mediterranean, &mut rim_default);
        generate_splat_grass_with_options(
            &rim_grid,
            FoliageRegion::Mediterranean,
            SplatGrassOptions::default().with_gravel_verge_clearance(true),
            &mut rim_gravel,
        );
        let on_lip = |v: &[FoliageInstance]| {
            v.iter()
                .filter(|i| {
                    let x = i.position_cm[0] / 100.0;
                    i.species == "gc_straw" && (7.05..=7.40).contains(&x)
                })
                .count()
        };
        assert_eq!(on_lip(&rim_default), 0);
        assert!(
            on_lip(&rim_gravel) > 0,
            "compact gc_straw must survive on flat gravel lip 0.60..0.95 m back from drop"
        );
    }

    #[test]
    fn grass_cap_protects_6m_verge_ahead_of_distant_hillsides() {
        let route_ue_cm: Vec<[f64; 3]> =
            (0..=40).map(|i| [f64::from(i) * 500.0, 0.0, 0.0]).collect();
        let mk = |x_cm: f64, y_cm: f64| FoliageInstance {
            species: "gc_straw".to_string(),
            mesh_index: 0,
            position_cm: [x_cm, y_cm, 0.0],
            yaw_deg: 0.0,
            scale: 1.5,
        };
        let mut instances = Vec::new();
        // 30 immediate verge tufts (road_d = 3.0 m <= 6.0 m) exceed 38% of cap=50 (19).
        for i in 0..30 {
            instances.push(mk(f64::from(i) * 200.0, 300.0));
        }
        // 30 hillside tufts (y = 40 m, road_d = INFINITY).
        for i in 0..30 {
            instances.push(mk(f64::from(i) * 200.0, 4_000.0));
        }
        let mut dist = vec![f32::INFINITY; 20 * 20];
        // UE y = 300 cm -> WRCG y = -3.0 m; fill rows covering WRCG y in [-6, 0].
        for d in dist.iter_mut().take(20) {
            *d = 3.0;
        }
        let field = RoadClearanceField {
            origin_m: [0.0, -6.0],
            cell_m: 6.0,
            width: 20,
            height: 20,
            dist_m: dist,
            road_z_m: Vec::new(),
            curb_dist_m: Vec::new(),
            has_road: true,
        };
        let dropped = cap_total_grass_instances_prioritized(
            &mut instances,
            50,
            &route_ue_cm,
            Some(&field),
            [0.0; 3],
        );
        assert_eq!(dropped, 10);
        let kept_verge = instances
            .iter()
            .filter(|i| i.position_cm[1] < 1_000.0)
            .count();
        let kept_hill = instances
            .iter()
            .filter(|i| i.position_cm[1] >= 1_000.0)
            .count();
        assert_eq!(kept_verge, 30, "100% of road_d <= 6.0 m verge must survive");
        assert_eq!(kept_hill, 20, "thinning must come from distant hillsides");
    }

    #[test]
    fn tier0_verge_split_caps_ratio_and_ramps_smoothly_across_6_to_16m() {
        // Simulate ee_ss2 hitting MAX_TOTAL_GRASS_INSTANCES = 650k where roadside verge cells
        // (road_d <= 6 m) would otherwise starve Tier 0 meadows (road_d > 6 m) by 3.4x-9.3x.
        let (w, h) = (32usize, 1usize);
        let route_dist = vec![8.0f32; w];
        let road_dist: Vec<f32> = (0..w).map(|i| 2.0 + i as f32 * 0.5).collect(); // 2.0..17.5 m
        let classes = vec![GroundcoverClass::Grass; w * h];
        let heights = vec![10.0f32; w * h];
        let grid = grass_grid(&route_dist, &road_dist, &classes, &heights, w, h, true);
        let roster = regional_groundcover_roster(FoliageRegion::CentralEurope);
        let opts = splat_weight_opts_for_region(FoliageRegion::CentralEurope, roster);
        let (factor, edge) = build_splat_factors(&grid, grid.layer_classes, opts.bare_verge, None);
        let cell_area = grid.cell_m * grid.cell_m;
        let expected_tiers = splat_expected_by_tier(roster, &grid, &factor, &edge, cell_area, opts);
        let tier_scales = [0.40_f32, 0.25, 0.20, 0.15];
        let (verge_scale, non_verge_scale) = tier0_verge_split_scales(&Tier0VergeSplitInput {
            roster,
            grid: &grid,
            factor: &factor,
            edge: &edge,
            opts,
            tier0_expected: expected_tiers[0],
            tier0_scale: tier_scales[0],
            prioritize_verge: true,
        });
        assert!(
            non_verge_scale >= verge_scale / 1.51,
            "non_verge_scale ({non_verge_scale:.4}) must stay >= verge_scale / 1.51 ({:.4})",
            verge_scale / 1.51
        );
        assert!(verge_scale >= non_verge_scale);

        // Verify exact budget conservation across the smoothstep ramp.
        let mut weighted_sum = 0.0f64;
        for idx in 0..w {
            let ci = grid.layer_classes[idx].weight_index().unwrap();
            let s =
                splat_cell_tier_scale(0, road_dist[idx], tier_scales, verge_scale, non_verge_scale);
            for def in roster {
                let base =
                    tier_species_weight(def, ci, grid.layer_classes[idx], edge[idx], 0, opts);
                weighted_sum += f64::from(base.max(0.0) * factor[idx] * cell_area * s);
            }
        }
        let target = expected_tiers[0] * f64::from(tier_scales[0]);
        assert!(
            (weighted_sum - target).abs() / target < 1e-4,
            "smooth ramp must preserve Tier 0 budget: got {weighted_sum:.2} vs target {target:.2}"
        );

        // Verify smooth monotonic taper from 6.0 m to 16.0 m with no cliff at 6.0 m.
        let s_at = |d: f32| splat_cell_tier_scale(0, d, tier_scales, verge_scale, non_verge_scale);
        let mut prev = s_at(6.0);
        assert!((prev - verge_scale).abs() < 1e-6);
        assert!((s_at(16.0) - non_verge_scale).abs() < 1e-6);
        assert!((s_at(11.0) - f32::midpoint(verge_scale, non_verge_scale)).abs() < 1e-5);
        for step in 1..=10 {
            let cur = s_at(6.0 + step as f32);
            assert!(
                cur <= prev + 1e-6,
                "scale must be monotonically non-increasing across 6..16 m"
            );
            prev = cur;
        }
        assert!(
            (s_at(5.9) - s_at(6.1)).abs() < 0.01,
            "no cliff permitted across d=6.0 m: {:.4} vs {:.4}",
            s_at(5.9),
            s_at(6.1)
        );

        // Verify post-scatter bucket cap also bounds verge survival ratio <= 1.5x vs bucket 1.
        let counts = [400_000, 300_000, 200_000, 150_000, 100_000, 0, 0];
        let caps = allocate_grass_cap_buckets(counts, MAX_TOTAL_GRASS_INSTANCES, true);
        let r0 = caps[0] as f64 / counts[0] as f64;
        let r1 = caps[1] as f64 / counts[1] as f64;
        assert!(
            r1 >= r0 / 1.51,
            "bucket cap must not starve Tier 0 non-verge: r0={r0:.4}, r1={r1:.4}"
        );
        assert_eq!(caps.iter().sum::<usize>(), MAX_TOTAL_GRASS_INSTANCES);

        // Non-Mediterranean (prioritize_verge = false): Tier 0 stays 100% uniform.
        let (u_verge, u_non_verge) = tier0_verge_split_scales(&Tier0VergeSplitInput {
            roster,
            grid: &grid,
            factor: &factor,
            edge: &edge,
            opts,
            tier0_expected: expected_tiers[0],
            tier0_scale: tier_scales[0],
            prioritize_verge: false,
        });
        assert!((u_verge - tier_scales[0]).abs() < 1e-6);
        assert!((u_non_verge - tier_scales[0]).abs() < 1e-6);

        let u_caps = allocate_grass_cap_buckets(counts, MAX_TOTAL_GRASS_INSTANCES, false);
        let ur0 = u_caps[0] as f64 / counts[0] as f64;
        let ur1 = u_caps[1] as f64 / counts[1] as f64;
        assert!(
            (ur0 - ur1).abs() < 1e-5,
            "uniform Tier 0 cap must give identical retention to verge and meadow: ur0={ur0:.6}, ur1={ur1:.6}"
        );
        assert_eq!(u_caps.iter().sum::<usize>(), MAX_TOTAL_GRASS_INSTANCES);
    }

    #[test]
    fn cap_grass_prioritized_without_verge_keeps_tier0_uniform() {
        let route_ue_cm: Vec<[f64; 3]> =
            (0..=40).map(|i| [f64::from(i) * 500.0, 0.0, 0.0]).collect();
        let mk = |x_cm: f64, y_cm: f64| FoliageInstance {
            species: "short_wildgrass02".to_string(),
            mesh_index: 0,
            position_cm: [x_cm, y_cm, 0.0],
            yaw_deg: 0.0,
            scale: 1.0,
        };
        let mut instances = Vec::new();
        // 40 verge tufts (road_d = 3 m <= 6 m) and 40 meadow tufts (road_d = 10 m, route_d = 10 m).
        for i in 0..40 {
            instances.push(mk(f64::from(i) * 200.0, 300.0));
            instances.push(mk(f64::from(i) * 200.0, 1_000.0));
        }
        let mut dist = vec![f32::INFINITY; 20 * 20];
        for d in dist.iter_mut().take(20) {
            *d = 3.0;
        }
        for d in dist.iter_mut().skip(20).take(20) {
            *d = 10.0;
        }
        let field = RoadClearanceField {
            origin_m: [0.0, -6.0],
            cell_m: 6.0,
            width: 20,
            height: 20,
            dist_m: dist,
            road_z_m: Vec::new(),
            curb_dist_m: Vec::new(),
            has_road: true,
        };
        let dropped = cap_total_grass_instances_prioritized_with_verge(
            &mut instances,
            40,
            &route_ue_cm,
            Some(&field),
            [0.0; 3],
            false,
        );
        assert_eq!(dropped, 40);
        let kept_verge = instances
            .iter()
            .filter(|i| i.position_cm[1] < 500.0)
            .count();
        let kept_meadow = instances
            .iter()
            .filter(|i| i.position_cm[1] >= 500.0)
            .count();
        assert_eq!(kept_verge, 20);
        assert_eq!(kept_meadow, 20);
    }

    fn uniform_road_field(w: usize, h: usize, dist_val: f32) -> RoadClearanceField {
        RoadClearanceField {
            origin_m: [0.0, 0.0],
            cell_m: 1.0,
            width: w,
            height: h,
            dist_m: vec![dist_val; w * h],
            road_z_m: vec![10.0; w * h],
            curb_dist_m: vec![f32::INFINITY; w * h],
            has_road: true,
        }
    }

    #[test]
    fn section1_extra_road_tris_shrink_road_clearance_and_reject_overhang_clumps() {
        let narrow_prm = make_test_road_quad_prm(
            "Road_Narrow.prm",
            vec![
                [0.0, 0.0, 10.0],
                [2.0, 0.0, 10.0],
                [2.0, 12.0, 10.0],
                [0.0, 12.0, 10.0],
            ],
        );
        // Baked Section 1 visual road ribbon overhangs 2.0 m past the PRM edge (x in [0, 4]).
        let section1_tris: Vec<WorldTri> = vec![
            ([0.0, 0.0, 10.0], [4.0, 0.0, 10.0], [4.0, 12.0, 10.0]),
            ([0.0, 0.0, 10.0], [4.0, 12.0, 10.0], [0.0, 12.0, 10.0]),
            // Degenerate zero-area and non-finite tris must be ignored cleanly.
            ([1.0, 1.0, 10.0], [2.0, 1.0, 10.0], [3.0, 1.0, 10.0]),
            ([f32::NAN, 0.0, 10.0], [4.0, 0.0, 10.0], [4.0, 4.0, 10.0]),
        ];
        let prm_only = build_road_clearance_field_with_extra_roads(
            std::slice::from_ref(&narrow_prm),
            &[],
            &[],
            Some(([0.0, 0.0], 12.0)),
            ROAD_SAFETY_MARGIN_M,
            |_, _| 10.0,
        )
        .unwrap();
        let with_s1 = build_road_clearance_field_with_extra_roads(
            &[narrow_prm],
            &section1_tris,
            &[],
            Some(([0.0, 0.0], 12.0)),
            ROAD_SAFETY_MARGIN_M,
            |_, _| 10.0,
        )
        .unwrap();
        // Extra tris alone with terrain_window = None must derive bounds and mark has_road = true.
        let s1_only = build_road_clearance_field_with_extra_roads(
            &[],
            &section1_tris,
            &[],
            None,
            ROAD_SAFETY_MARGIN_M,
            |_, _| 10.0,
        )
        .unwrap();
        assert!(s1_only.has_road);
        assert_eq!(s1_only.sample_dist_3d_m(3.5, 6.0, 10.0), 0.0);

        // Overhang point at d_s1 = 0.45 m (2.45 m from PRM edge): PRM-only keeps it open,
        // baked Section 1 masks it to 0.0 m and rejects ee_06-style clumps.
        assert!(prm_only.sample_dist_3d_m(4.45, 6.0, 10.0) >= 1.9);
        assert_eq!(with_s1.sample_dist_3d_m(4.45, 6.0, 10.0), 0.0);
        assert!(with_s1.sample_dist_3d_m(4.95, 6.0, 10.0) <= 0.55);

        let (w, h) = (12usize, 12usize);
        let route = vec![2.0f32; w * h];
        let road = vec![2.0f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let heights = vec![10.0f32; w * h];
        let opts = SplatGrassOptions::default().with_non_med_gravel_shoulder_clear(true);
        let mut prm_grid = grass_grid(&route, &road, &classes, &heights, w, h, true);
        prm_grid.road_clearance = Some(&prm_only);
        let mut s1_grid = grass_grid(&route, &road, &classes, &heights, w, h, true);
        s1_grid.road_clearance = Some(&with_s1);
        let (mut prm_grass, mut s1_grass) = (Vec::new(), Vec::new());
        generate_splat_grass_with_options(
            &prm_grid,
            FoliageRegion::CentralEurope,
            opts,
            &mut prm_grass,
        );
        generate_splat_grass_with_options(
            &s1_grid,
            FoliageRegion::CentralEurope,
            opts,
            &mut s1_grass,
        );
        let in_overhang_band = |inst: &FoliageInstance| {
            let wx = inst.position_cm[0] / 100.0;
            let wy = -inst.position_cm[1] / 100.0;
            (4.0..=5.0).contains(&wx) && (2.0..=10.0).contains(&wy)
        };
        assert!(
            prm_grass.iter().any(in_overhang_band),
            "PRM-only field should still allow grass in the Section 1 overhang zone"
        );
        assert!(
            s1_grass.iter().all(|inst| !in_overhang_band(inst)),
            "Section 1 rasterization must clear ee_06-style grass across d_s1=0..1.0 m"
        );
    }

    #[test]
    fn non_med_gravel_shoulder_clearance_clears_grass_and_shrubs_and_keeps_portugal_lush() {
        let (w, h) = (16usize, 32usize);
        let route = vec![2.0f32; w * h];
        let road = vec![1.0f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let flags =
            vec![GroundcoverLayerFlags::from_bits(GroundcoverLayerFlags::BARE_VERGE); w * h];
        let heights = vec![10.0f32; w * h];
        let non_med_opts = SplatGrassOptions::default().with_non_med_gravel_shoulder_clear(true);

        // Estonia/CentralEurope bare-gravel shoulder & ditch zone:
        // - Splat grass (smallest short_greengrass03 min clear = 1.05 + 0.75*0.600*0.7 = 1.365 m)
        //   must be 100% cleared through d_rd = 1.30 m.
        // - Shrubs (gc_willow min clear = 1.05 + 0.75*0.611*1.0 = 1.508 m) must be 100% cleared
        //   through d_rd = 1.45 m.
        for d_rd in [0.00_f32, 0.19, 0.35, 0.70, 0.97, 1.30, 1.45] {
            let field = uniform_road_field(w, h, d_rd);
            let mut grid = grass_grid(&route, &road, &classes, &heights, w, h, true);
            grid.layer_flags = Some(&flags);
            grid.road_clearance = Some(&field);
            let (mut grass, mut extras) = (Vec::new(), Vec::new());
            generate_splat_grass_with_options(
                &grid,
                FoliageRegion::CentralEurope,
                non_med_opts,
                &mut grass,
            );
            generate_splat_groundcover_extras_with_options(
                &grid,
                FoliageRegion::CentralEurope,
                non_med_opts,
                &mut extras,
            );
            if d_rd <= 1.30 {
                assert!(
                    grass.is_empty(),
                    "non-Med gravel must clear all splat grass at d_rd={d_rd:.2}, got {}",
                    grass.len()
                );
            }
            assert!(
                extras
                    .iter()
                    .all(|i| !matches!(i.species.as_str(), "gc_willow" | "gc_broom")),
                "non-Med gravel must clear gc_willow/gc_broom at d_rd={d_rd:.2}"
            );
        }

        // Portugal retains its 0.70 m clearance so lush roadside grass & bushes survive at 1.30 m.
        let pt_field = uniform_road_field(w, h, 1.30);
        let mut pt_grid = grass_grid(&route, &road, &classes, &heights, w, h, true);
        pt_grid.layer_flags = Some(&flags);
        pt_grid.road_clearance = Some(&pt_field);
        let (mut pt_grass, mut pt_extras) = (Vec::new(), Vec::new());
        generate_splat_grass_with_options(
            &pt_grid,
            FoliageRegion::Portugal,
            non_med_opts,
            &mut pt_grass,
        );
        generate_splat_groundcover_extras_with_options(
            &pt_grid,
            FoliageRegion::Portugal,
            non_med_opts,
            &mut pt_extras,
        );
        assert!(
            !pt_grass.is_empty(),
            "Portugal must preserve roadside grass at d_rd=1.30 m (0.70 m clear)"
        );
        assert!(
            pt_extras.iter().any(|i| i.species == "gc_willow"),
            "Portugal must preserve roadside gc_willow at d_rd=1.30 m (0.70 m clear)"
        );

        // Open meadow (d_road = 2.5 m) stays lush for Estonia/CentralEurope.
        let meadow_field = uniform_road_field(w, h, 2.5);
        let mut meadow_grid = grass_grid(&route, &road, &classes, &heights, w, h, true);
        meadow_grid.layer_flags = Some(&flags);
        meadow_grid.road_clearance = Some(&meadow_field);
        let (mut meadow_grass, mut meadow_extras) = (Vec::new(), Vec::new());
        generate_splat_grass_with_options(
            &meadow_grid,
            FoliageRegion::CentralEurope,
            non_med_opts,
            &mut meadow_grass,
        );
        generate_splat_groundcover_extras_with_options(
            &meadow_grid,
            FoliageRegion::CentralEurope,
            non_med_opts,
            &mut meadow_extras,
        );
        assert!(meadow_grass.len() > 100);
        assert!(
            meadow_extras
                .iter()
                .any(|i| matches!(i.species.as_str(), "gc_willow" | "gc_broom"))
        );
    }

    #[test]
    fn non_med_gravel_verge_boost_suppressed_below_cutoff() {
        let (w, h) = (16usize, 32usize);
        let route = vec![2.0f32; w * h];
        let road = vec![1.0f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let flags =
            vec![GroundcoverLayerFlags::from_bits(GroundcoverLayerFlags::BARE_VERGE); w * h];
        let heights = vec![10.0f32; w * h];
        let ce_suppress = Some(non_med_gravel_verge_suppress_m(
            FoliageRegion::CentralEurope,
        ));
        let pt_suppress = Some(non_med_gravel_verge_suppress_m(FoliageRegion::Portugal));
        let ditch_road = vec![1.40f32; w * h];
        let ditch_grid = grass_grid(&route, &ditch_road, &classes, &heights, w, h, true);
        let (sup_factor, sup_edge) = build_splat_factors(
            &ditch_grid,
            ditch_grid.layer_classes,
            BareVergeBoost::None,
            ce_suppress,
        );
        assert!(sup_edge.iter().all(|&e| e == 0.0));
        assert!((sup_factor[0] - SPLAT_GRASS_DENSITY_SCALE).abs() < 1e-5);
        let (pt_factor, pt_edge) = build_splat_factors(
            &ditch_grid,
            ditch_grid.layer_classes,
            BareVergeBoost::None,
            pt_suppress,
        );
        assert!(pt_edge[0] > 0.0);
        assert!(pt_factor[0] > SPLAT_GRASS_DENSITY_SCALE);

        let unsuppressed_willow = splat_extra_density_with_verge(
            &GC_WILLOW_DEF,
            GroundcoverClass::Bare,
            flags[0],
            2.0,
            1.40,
            1.0,
            pt_suppress,
        );
        let suppressed_willow = splat_extra_density_with_verge(
            &GC_WILLOW_DEF,
            GroundcoverClass::Bare,
            flags[0],
            2.0,
            1.40,
            1.0,
            ce_suppress,
        );
        assert!(
            (suppressed_willow - GC_WILLOW_DEF.weights[4]).abs() < 1e-6,
            "verge boost and verge_mix_weight must be suppressed below 1.55 m for CentralEurope: got {suppressed_willow}"
        );
        assert!(unsuppressed_willow > suppressed_willow);
        let _ = road;
    }

    #[test]
    fn gravel_verge_clearance_overrides_non_med_shoulder_flag_for_gr_ss3() {
        let (w, h) = (16usize, 32usize);
        let route = vec![2.0f32; w * h];
        let road = vec![1.0f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let heights = vec![10.0f32; w * h];
        let gr_field = uniform_road_field(w, h, 0.55);
        let mut gr_grid = grass_grid(&route, &road, &classes, &heights, w, h, true);
        gr_grid.road_clearance = Some(&gr_field);
        let mut gr_out = Vec::new();
        generate_splat_grass_with_options(
            &gr_grid,
            FoliageRegion::Mediterranean,
            SplatGrassOptions::default()
                .with_gravel_verge_clearance(true)
                .with_non_med_gravel_shoulder_clear(true),
            &mut gr_out,
        );
        assert!(
            gr_out
                .iter()
                .any(|i| i.species == "gc_straw" && i.scale <= 1.25),
            "gravel_verge_clearance must preserve gr_ss3 compact gc_straw at d_rd=0.55 m"
        );
    }

    #[test]
    fn banner_obstacle_blocks_splat_grass_and_groundcover_extras() {
        let (w, h) = (16usize, 16usize);
        let route = vec![5.0f32; w * h];
        let road = vec![5.0f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let flags =
            vec![GroundcoverLayerFlags::from_bits(GroundcoverLayerFlags::BARE_VERGE); w * h];
        let heights = vec![10.0f32; w * h];
        // Thin visit-estonia / FANATEC banner centered at (8, 8) with width 4 m, thickness 0.1 m,
        // expanded by 0.55 m XY pad (as pipeline.rs does for banner/sign props).
        let banner_obb = PropObstacleObb {
            center_xy_m: [8.0, 8.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [2.0 + 0.55, 0.05 + 0.55],
            min_z_m: 10.0,
            max_z_m: 11.2,
            is_building: false,
            is_vehicle: false,
        };
        let obs = [banner_obb];
        let mut grid = grass_grid(&route, &road, &classes, &heights, w, h, true);
        grid.layer_flags = Some(&flags);
        grid.prop_obstacles = &obs;
        let mut grass = Vec::new();
        let mut extras = Vec::new();
        generate_splat_grass(&grid, FoliageRegion::CentralEurope, &mut grass);
        generate_splat_groundcover_extras(&grid, FoliageRegion::CentralEurope, &mut extras);
        assert_ne!(grass, []);
        assert!(
            extras
                .iter()
                .any(|i| matches!(i.species.as_str(), "gc_broom" | "gc_willow"))
        );
        for inst in grass.iter().chain(
            extras
                .iter()
                .filter(|i| matches!(i.species.as_str(), "gc_broom" | "gc_willow")),
        ) {
            let wx = inst.position_cm[0] / 100.0;
            let wy = -inst.position_cm[1] / 100.0;
            let inside_pad = (wx - 8.0).abs() <= 2.55 && (wy - 8.0).abs() <= 0.60;
            assert!(
                !inside_pad,
                "{} spawned inside banner 0.55 m pad at ({wx:.2}, {wy:.2})",
                inst.species
            );
        }
    }

    #[test]
    fn vehicle_obstacle_clears_procedural_shrubs_within_3m_while_keeping_grass() {
        let ambulance = PropObstacleObb {
            center_xy_m: [10.0, 10.0],
            axis_x_xy: [1.0, 0.0],
            axis_y_xy: [0.0, 1.0],
            half_extents_m: [2.88, 1.26],
            min_z_m: 10.0,
            max_z_m: 12.52,
            is_building: false,
            is_vehicle: true,
        };
        let obs = [ambulance];
        let idx = PropObstacleIndex::build(&obs);
        // 2.70 m in front of bumper (x = 12.88 + 2.70 = 15.58): shrub cleared, grass kept.
        assert!(idx.blocks_shrub(15.58, 10.0, 10.0, 0.25));
        assert!(!idx.blocks_shrub(16.10, 10.0, 10.0, 0.25));
        assert!(!idx.blocks_grass(15.58, 10.0, 10.0, GRASS_OBSTACLE_PAD_M));
    }

    #[test]
    fn gravel_shoulder_elevation_gate_edge_cases() {
        let (w, h) = (16usize, 32usize);
        let field = uniform_road_field(w, h, 1.20);
        let mut nan_field = field.clone();
        nan_field.road_z_m.fill(f32::NAN);

        assert_eq!(field.sample_road_z_m(1.5, 1.5), Some(10.0));
        assert_eq!(field.sample_road_z_m(-1.0, 1.5), None);
        assert_eq!(nan_field.sample_road_z_m(1.5, 1.5), None);
        assert!(is_at_gravel_shoulder_elevation(None, 1.5, 1.5, 12.0));
        assert!(is_at_gravel_shoulder_elevation(
            Some(&nan_field),
            1.5,
            1.5,
            12.0
        ));
        assert!(is_at_gravel_shoulder_elevation(
            Some(&field),
            1.5,
            1.5,
            f32::NAN
        ));
        assert!(is_at_gravel_shoulder_elevation(
            Some(&field),
            1.5,
            1.5,
            10.25
        ));
        let mut zero_field = field.clone();
        zero_field.road_z_m.fill(0.0);
        // Check exact `<` threshold at road_z = 0.0 to avoid `10.0_f32 + 0.58_f32` rounding down 1 ULP.
        assert!(is_at_gravel_shoulder_elevation(
            Some(&zero_field),
            1.5,
            1.5,
            NON_MED_GRAVEL_SHOULDER_MAX_DZ_M.next_down()
        ));
        assert!(!is_at_gravel_shoulder_elevation(
            Some(&zero_field),
            1.5,
            1.5,
            NON_MED_GRAVEL_SHOULDER_MAX_DZ_M
        ));
        assert!(!is_at_gravel_shoulder_elevation(
            Some(&field),
            1.5,
            1.5,
            10.80
        ));
    }

    #[test]
    fn non_med_gravel_shoulder_clearance_is_elevation_gated_for_banks() {
        let (w, h) = (16usize, 32usize);
        let route = vec![2.0f32; w * h];
        let road = vec![1.20f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let flags =
            vec![GroundcoverLayerFlags::from_bits(GroundcoverLayerFlags::BARE_VERGE); w * h];
        let field = uniform_road_field(w, h, 1.20);
        let non_med_opts = SplatGrassOptions::default().with_non_med_gravel_shoulder_clear(true);
        let ce_suppress = Some(non_med_gravel_verge_suppress_m(
            FoliageRegion::CentralEurope,
        ));

        // Low bare-gravel shoulder/ditch (dz = +0.25 m < 0.58 m): culled + verge suppressed.
        let low_heights = vec![10.25f32; w * h];
        let mut low_grid = grass_grid(&route, &road, &classes, &low_heights, w, h, true);
        low_grid.layer_flags = Some(&flags);
        low_grid.road_clearance = Some(&field);
        let (low_factor, low_edge) = build_splat_factors(
            &low_grid,
            low_grid.layer_classes,
            BareVergeBoost::None,
            ce_suppress,
        );
        assert!(low_edge.iter().all(|&e| e == 0.0));
        assert!((low_factor[0] - SPLAT_GRASS_DENSITY_SCALE).abs() < 1e-5);
        let (mut low_grass, mut low_extras) = (Vec::new(), Vec::new());
        generate_splat_grass_with_options(
            &low_grid,
            FoliageRegion::CentralEurope,
            non_med_opts,
            &mut low_grass,
        );
        generate_splat_groundcover_extras_with_options(
            &low_grid,
            FoliageRegion::CentralEurope,
            non_med_opts,
            &mut low_extras,
        );
        assert!(
            low_grass.is_empty(),
            "shoulder grass at dz=+0.25 m must remain culled, got {}",
            low_grass.len()
        );
        assert!(
            low_extras
                .iter()
                .all(|i| !matches!(i.species.as_str(), "gc_willow" | "gc_broom")),
            "shoulder shrubs at dz=+0.25 m must remain culled"
        );

        // Elevated cut-bank (dz = +0.80 m >= 0.58 m, like ee_03): preserved with full verge boost.
        let bank_heights = vec![10.80f32; w * h];
        let mut bank_grid = grass_grid(&route, &road, &classes, &bank_heights, w, h, true);
        bank_grid.layer_flags = Some(&flags);
        bank_grid.road_clearance = Some(&field);
        let (bank_factor, bank_edge) = build_splat_factors(
            &bank_grid,
            bank_grid.layer_classes,
            BareVergeBoost::None,
            ce_suppress,
        );
        assert!(bank_edge[0] > 0.0);
        assert!(bank_factor[0] > SPLAT_GRASS_DENSITY_SCALE);
        let (mut bank_grass, mut base_grass) = (Vec::new(), Vec::new());
        let (mut bank_extras, mut base_extras) = (Vec::new(), Vec::new());
        generate_splat_grass_with_options(
            &bank_grid,
            FoliageRegion::CentralEurope,
            non_med_opts,
            &mut bank_grass,
        );
        generate_splat_grass_with_options(
            &bank_grid,
            FoliageRegion::CentralEurope,
            SplatGrassOptions::default(),
            &mut base_grass,
        );
        generate_splat_groundcover_extras_with_options(
            &bank_grid,
            FoliageRegion::CentralEurope,
            non_med_opts,
            &mut bank_extras,
        );
        generate_splat_groundcover_extras_with_options(
            &bank_grid,
            FoliageRegion::CentralEurope,
            SplatGrassOptions::default(),
            &mut base_extras,
        );
        assert!(!bank_grass.is_empty(), "ee_03 bank grass must survive");
        assert!(
            bank_extras.iter().any(|i| i.species == "gc_willow"),
            "ee_03 bank shrubs must survive"
        );
        assert_eq!(bank_grass.len(), base_grass.len());
        assert_eq!(bank_extras.len(), base_extras.len());
    }

    #[test]
    fn wide_grass_rejected_at_30deg_while_short_tufts_stay_upright_and_sink_on_25deg() {
        let (w, h) = (32usize, 32usize);
        let slope_30_tan = 30.0_f32.to_radians().tan();
        let heights_30: Vec<f32> = (0..h)
            .flat_map(|gy| {
                (0..w).map(move |gx| 10.0 + (gx as f32 + 0.5) * slope_30_tan + (gy as f32) * 0.0)
            })
            .collect();
        let route_dist = vec![20.0_f32; w * h];
        let road_dist = vec![20.0_f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let grid_30 = grass_grid(&route_dist, &road_dist, &classes, &heights_30, w, h, true);
        let mut out_30 = Vec::new();
        generate_splat_grass(&grid_30, FoliageRegion::Mediterranean, &mut out_30);
        assert!(
            out_30.iter().all(|inst| {
                let is_wide = inst.species.starts_with("gc_ext_") || inst.species == "gc_wild";
                !is_wide
            }),
            "wide grass patches (radius_m > 0.80) must be rejected on 30 deg slopes"
        );
        assert!(
            out_30.iter().any(|inst| regional_groundcover_def(
                FoliageRegion::Mediterranean,
                &inst.species
            )
            .is_some_and(|d| d.radius_m <= 0.80)),
            "compact short tufts (radius_m <= 0.80) must still populate 30 deg grassy banks"
        );

        let slope_25_rad = 25.0_f32.to_radians();
        let (sin25, cos25) = slope_25_rad.sin_cos();
        let inst = FoliageInstance {
            species: "gc_straw".to_string(),
            mesh_index: 0,
            position_cm: [0.0, 0.0, 500.0],
            yaw_deg: 0.0,
            scale: 1.0,
        };
        let mat_25 =
            foliage_instance_matrix_on_slope(&inst, Some([sin25, 0.0, cos25]), 0.5, 0.5, true);
        let tilt_deg = mat_25[10].clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            tilt_deg <= 20.0 + 1e-3,
            "upright tuft on 25 deg bank must stay within <= 20 deg tilt, got {tilt_deg:.2}"
        );
        assert!(
            mat_25[14] < 500.0
                && mat_25[14] >= 500.0 - f64::from(SHORT_GRASS_MAX_SLOPE_SINK_M * 100.0) - 1e-3,
            "upright tuft on 25 deg bank must sink smoothly within (0, 12] cm, got {}",
            500.0 - mat_25[14]
        );
    }

    fn make_horizon_skirt_test_terrain() -> ExtractedTerrain {
        use wrcg_formats::terrain_extract::{PwsNode, PwsSplatTile};

        let dim = 129usize;
        let cell_m = 16.0_f32;
        let origin = [-1024.0_f32, -1024.0_f32];
        let mut heights = vec![100.0_f32; dim * dim];
        for gy in 0..dim {
            let y = origin[1] + gy as f32 * cell_m;
            for gx in 0..dim {
                let x = origin[0] + gx as f32 * cell_m;
                heights[gy * dim + gx] = if y < -256.0 {
                    100.0 + (x + 1024.0) * 55.0_f32.to_radians().tan()
                } else {
                    100.0 + (y + 1024.0) * 0.08
                };
            }
        }
        ExtractedTerrain {
            level: "IT_SKIRT_TEST".to_string(),
            pws_path: String::new(),
            origin_xy_m: origin,
            height_2m_cell_m: cell_m,
            height_2m_width: dim,
            height_2m_height: dim,
            heights_2m: heights,
            positions: vec![[-256.0, -256.0, 100.0], [256.0, 256.0, 100.0]],
            triangles: Vec::new(),
            tri_layers: Vec::new(),
            mesh_window_m: [-256.0, -256.0, 512.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 1,
            macro_color_tiles: Vec::new(),
            splat_tiles: vec![PwsSplatTile {
                node: PwsNode {
                    index: 0,
                    level: 0,
                    x0_m: -1024.0,
                    y0_m: -1024.0,
                    size_m: 2048.0,
                    offset: 0,
                    compressed_size: 1,
                },
                splat: vec![[1u8, 1u8, 255u8]; 68 * 68],
            }],
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
        }
    }

    #[test]
    fn horizon_skirt_forest_plants_outside_active_window_and_skips_cliffs() {
        let terrain = make_horizon_skirt_test_terrain();
        let layers = vec![PlmTerrainLayer {
            index: 1,
            name: "gravel_forest".to_string(),
            diffuse_map: None,
            normal_map: None,
            physics_material: None,
            roughness: 0.9,
            tint_rgba: [1.0; 4],
            specular: 0.1,
        }];
        let route = vec![RoutePoint {
            s_m: 0.0,
            pos: glam::DVec3::new(0.0, 0.0, 100.0),
        }];
        let mut out = Vec::new();
        generate_far_forest_instances_with_obstacles(
            &FarForestRequest {
                terrain: &terrain,
                terrain_layers: &layers,
                route: &route,
                shift_m: [0.0; 3],
                region: FoliageRegion::Mediterranean,
                surface_sampler: None,
                prop_obstacles: &[],
            },
            &mut out,
        );
        let horizon_trees: Vec<&FoliageInstance> = out
            .iter()
            .filter(|i| i.species.starts_with("far_horizon_"))
            .collect();
        assert!(
            !horizon_trees.is_empty(),
            "expected sparse distant-skirt trees outside small mesh_window_m"
        );
        assert!(horizon_trees.len() <= FAR_HORIZON_FOREST_MAX_INSTANCES);
        for inst in &horizon_trees {
            let wx = (inst.position_cm[0] * 0.01) as f32;
            let wy = (-inst.position_cm[1] * 0.01) as f32;
            let wz = (inst.position_cm[2] * 0.01) as f32;
            assert!(
                !inside_xy_bounds(wx, wy, [-256.0, 256.0, -256.0, 256.0]),
                "horizon-skirt tree must never spawn inside active mesh_window_m: ({wx}, {wy})"
            );
            assert!(
                !((-1024.0..=1024.0).contains(&wx) && wy > -1024.0 && wy < -272.0),
                "horizon-skirt tree must never spawn on 55 deg south cliff: ({wx}, {wy})"
            );
            let (skirt_z, slope_deg) =
                sample_horizon_skirt_height_and_slope(&terrain, HORIZON_SKIRT_MARGIN_M, wx, wy)
                    .expect("tree must lie on HorizonSkirt grid");
            assert!(slope_deg <= FAR_HORIZON_FOREST_MAX_SLOPE_DEG + 1e-3);
            assert!(
                (wz - (skirt_z - FAR_HORIZON_FOREST_ROOT_SINK_M)).abs() < 1e-2,
                "horizon-skirt tree root must sit -1.5 m into HorizonSkirt ({skirt_z}), got {wz}"
            );
            assert!((1.2..=1.6).contains(&inst.scale));
        }
    }

    #[test]
    fn horizon_skirt_forest_reaches_summits_past_2200m_up_to_3400m() {
        use wrcg_formats::terrain_extract::{PwsNode, PwsSplatTile};

        let dim = 257usize;
        let cell_m = 32.0_f32;
        let origin = [-4096.0_f32, -4096.0_f32];
        let heights = vec![500.0_f32; dim * dim];
        let terrain = ExtractedTerrain {
            level: "IT_SUMMIT_TEST".to_string(),
            pws_path: String::new(),
            origin_xy_m: origin,
            height_2m_cell_m: cell_m,
            height_2m_width: dim,
            height_2m_height: dim,
            heights_2m: heights,
            positions: vec![[-256.0, -256.0, 500.0], [256.0, 256.0, 500.0]],
            triangles: Vec::new(),
            tri_layers: Vec::new(),
            mesh_window_m: [-256.0, -256.0, 512.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 1,
            macro_color_tiles: Vec::new(),
            splat_tiles: vec![PwsSplatTile {
                node: PwsNode {
                    index: 0,
                    level: 0,
                    x0_m: -4096.0,
                    y0_m: -4096.0,
                    size_m: 8192.0,
                    offset: 0,
                    compressed_size: 1,
                },
                splat: vec![[1u8, 1u8, 255u8]; 68 * 68],
            }],
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
        };
        let layers = vec![PlmTerrainLayer {
            index: 1,
            name: "gravel_forest".to_string(),
            diffuse_map: None,
            normal_map: None,
            physics_material: None,
            roughness: 0.9,
            tint_rgba: [1.0; 4],
            specular: 0.1,
        }];
        let route = vec![RoutePoint {
            s_m: 0.0,
            pos: glam::DVec3::new(0.0, 0.0, 500.0),
        }];
        let mut out = Vec::new();
        generate_far_forest_instances_with_obstacles(
            &FarForestRequest {
                terrain: &terrain,
                terrain_layers: &layers,
                route: &route,
                shift_m: [0.0; 3],
                region: FoliageRegion::Mediterranean,
                surface_sampler: None,
                prop_obstacles: &[],
            },
            &mut out,
        );
        let horizon_dists: Vec<f32> = out
            .iter()
            .filter(|i| i.species.starts_with("far_horizon_"))
            .map(|i| {
                let wx = (i.position_cm[0] * 0.01) as f32;
                let wy = (-i.position_cm[1] * 0.01) as f32;
                wx.hypot(wy)
            })
            .collect();
        assert!(
            horizon_dists
                .iter()
                .any(|&d| (2_500.0..=3_400.0).contains(&d)),
            "expected grounded summit trees in the 2,500..3,400 m band"
        );
        assert!(
            horizon_dists
                .iter()
                .all(|&d| d <= FAR_HORIZON_FOREST_MAX_DIST_M + 32.0),
            "no horizon tree should exceed FAR_HORIZON_FOREST_MAX_DIST_M"
        );
        assert!(horizon_dists.len() <= FAR_HORIZON_FOREST_MAX_INSTANCES);
    }

    fn it_cone_test_terrain() -> ExtractedTerrain {
        use wrcg_formats::terrain_extract::{PwsNode, PwsSplatTile};

        // Mimic it_ss1: heights_2m stops at X = +1024 m while HorizonSkirt extends to +4024 m.
        let dim = 65usize;
        let cell_m = 32.0_f32;
        let origin = [-1024.0_f32, -1024.0_f32];
        ExtractedTerrain {
            level: "IT_CONE_TEST".to_string(),
            pws_path: String::new(),
            origin_xy_m: origin,
            height_2m_cell_m: cell_m,
            height_2m_width: dim,
            height_2m_height: dim,
            heights_2m: vec![300.0_f32; dim * dim],
            positions: vec![[-256.0, -256.0, 300.0], [256.0, 256.0, 300.0]],
            triangles: Vec::new(),
            tri_layers: Vec::new(),
            mesh_window_m: [-256.0, -256.0, 512.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 1,
            macro_color_tiles: Vec::new(),
            splat_tiles: vec![PwsSplatTile {
                node: PwsNode {
                    index: 0,
                    level: 0,
                    x0_m: -1024.0,
                    y0_m: -1024.0,
                    size_m: 2048.0,
                    offset: 0,
                    compressed_size: 1,
                },
                splat: vec![[1u8, 1u8, 255u8]; 68 * 68],
            }],
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
        }
    }

    #[test]
    fn horizon_skirt_outer_band_extends_beyond_heightmap_edge() {
        let terrain = it_cone_test_terrain();
        let layers = vec![PlmTerrainLayer {
            index: 1,
            name: "forest_soil".to_string(),
            diffuse_map: None,
            normal_map: None,
            physics_material: None,
            roughness: 0.9,
            tint_rgba: [1.0; 4],
            specular: 0.1,
        }];
        let route = vec![RoutePoint {
            s_m: 0.0,
            pos: glam::DVec3::new(0.0, 0.0, 300.0),
        }];
        let mut skirt_out = Vec::new();
        generate_far_forest_instances_with_obstacles(
            &FarForestRequest {
                terrain: &terrain,
                terrain_layers: &layers,
                route: &route,
                shift_m: [0.0; 3],
                region: FoliageRegion::Mediterranean,
                surface_sampler: None,
                prop_obstacles: &[],
            },
            &mut skirt_out,
        );
        assert!(
            skirt_out.iter().any(|i| {
                i.species.starts_with("far_horizon_") && (i.position_cm[0] * 0.01) > 1_100.0
            }),
            "HorizonSkirt trees must extend beyond heights_2m X=+1024 m edge via clamped border splat"
        );
    }

    #[test]
    fn far_mesh_cone_receives_grounded_trees_on_forested_biomes_only() {
        let terrain = it_cone_test_terrain();
        let route = vec![RoutePoint {
            s_m: 0.0,
            pos: glam::DVec3::new(0.0, 0.0, 300.0),
        }];
        // Distant gentle cone on IT_REMO_FAR_MESH (slope ~22 deg, z = 400..500 m, X = 1800..2050 m).
        let cone_tris = vec![
            [
                [1800.0, 0.0, 400.0],
                [2050.0, -120.0, 500.0],
                [2050.0, 120.0, 500.0],
            ],
            [
                [1800.0, 0.0, 400.0],
                [2050.0, 120.0, 500.0],
                [1800.0, 240.0, 400.0],
            ],
            // Steep 65 deg cliff (must be skipped).
            [
                [1800.0, 400.0, 400.0],
                [1850.0, 400.0, 520.0],
                [1800.0, 600.0, 400.0],
            ],
        ];
        let mut med_out = Vec::new();
        let med_n = generate_far_backdrop_mesh_forest_instances(
            &cone_tris,
            &terrain,
            &route,
            [0.0; 3],
            FoliageRegion::Mediterranean,
            Some(350.0),
            &mut med_out,
        );
        assert!(
            med_n > 0,
            "forested Mediterranean FAR_MESH cone must receive trees"
        );
        for inst in &med_out {
            let wy = -inst.position_cm[1] * 0.01;
            let wz = inst.position_cm[2] * 0.01;
            assert!(
                wy < 300.0,
                "65 deg cliff triangle must be skipped, got y={wy}"
            );
            assert!(
                (398.0..=499.0).contains(&wz),
                "tree root must be seated on cone -1.5 m, got z={wz}"
            );
        }
        // Arid, savanna, and snow biomes must never receive FAR_MESH backdrop trees.
        for skip_region in [
            FoliageRegion::AridDesert,
            FoliageRegion::Savanna,
            FoliageRegion::NordicSnow,
        ] {
            let mut skipped = Vec::new();
            assert_eq!(
                generate_far_backdrop_mesh_forest_instances(
                    &cone_tris,
                    &terrain,
                    &route,
                    [0.0; 3],
                    skip_region,
                    None,
                    &mut skipped,
                ),
                0
            );
        }
    }

    #[test]
    fn wide_grass_clears_road_edge_with_compact_fallback() {
        let (w, h) = (32usize, 32usize);
        let route_dist = vec![10.0_f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let flat_heights = vec![100.0_f32; w * h];
        let near_road = vec![2.0_f32; w * h];
        let near_grid = grass_grid(&route_dist, &near_road, &classes, &flat_heights, w, h, true);
        let mut near_out = Vec::new();
        generate_splat_grass(&near_grid, FoliageRegion::CentralEurope, &mut near_out);
        assert!(
            near_out.iter().all(|i| {
                let def = regional_groundcover_def(FoliageRegion::CentralEurope, &i.species)
                    .expect("valid species");
                def.radius_m * (i.scale as f32) <= 2.0 - SPLAT_GRASS_ROAD_CLEAR_M + 1e-3
                    && !i.species.starts_with("gc_ext_")
            }),
            "wide gc_ext_* sheets must not overhang the 2.0 m road edge"
        );
        assert!(
            near_out.iter().any(|i| {
                let def = regional_groundcover_def(FoliageRegion::CentralEurope, &i.species)
                    .expect("valid species");
                def.radius_m <= COMPACT_TUFT_FALLBACK_MAX_RADIUS_M
            }),
            "compact grass tufts must still populate the road verge"
        );
    }

    #[test]
    fn wide_grass_rejects_convex_drops_and_keeps_flat_meadows() {
        let (w, h) = (32usize, 32usize);
        let route_dist = vec![10.0_f32; w * h];
        let classes = vec![GroundcoverClass::Grass; w * h];
        let flat_heights = vec![100.0_f32; w * h];
        let mut crest_heights = vec![100.0_f32; w * h];
        for gy in 0..h {
            for gx in 14..w {
                crest_heights[gy * w + gx] = 99.65;
            }
        }
        let far_road = vec![25.0_f32; w * h];
        let crest_grid = grass_grid(&route_dist, &far_road, &classes, &crest_heights, w, h, true);
        let mut crest_out = Vec::new();
        generate_splat_grass(&crest_grid, FoliageRegion::CentralEurope, &mut crest_out);
        assert!(
            crest_out.iter().all(|i| !i.species.starts_with("gc_ext_")
                || !(12.5..14.0).contains(&((i.position_cm[0] * 0.01) as f32))),
            "wide gc_ext_* must not perch on a convex crest whose outer radius drops 0.35 m"
        );
        for inst in crest_out
            .iter()
            .filter(|i| i.species.starts_with("gc_ext_"))
        {
            let x = (inst.position_cm[0] * 0.01) as f32;
            let y = (-inst.position_cm[1] * 0.01) as f32;
            let def = regional_groundcover_def(FoliageRegion::CentralEurope, &inst.species)
                .expect("valid species");
            let cz = sample_grid_height_bilinear(&crest_grid, x, y).unwrap_or(100.0);
            let max_drop_m = (WIDE_GRASS_MAX_POST_SINK_DROP_M
                + grass_root_sink_cm(def.mesh_object, def.height_m) * 0.01)
                .min(WIDE_GRASS_MAX_RAW_DROP_M);
            assert!(!has_wide_groundcover_perimeter_drop(
                &crest_grid,
                x,
                y,
                cz,
                def.radius_m * inst.scale as f32,
                max_drop_m,
            ));
        }
        assert!(
            crest_out.iter().any(|i| {
                let x = (i.position_cm[0] * 0.01) as f32;
                let def = regional_groundcover_def(FoliageRegion::CentralEurope, &i.species)
                    .expect("valid species");
                (11.5..13.0).contains(&x) && def.radius_m <= COMPACT_TUFT_FALLBACK_MAX_RADIUS_M
            }),
            "compact tufts should still cover the crest shoulder without wide overhang shelves"
        );
        let flat_grid = grass_grid(&route_dist, &far_road, &classes, &flat_heights, w, h, true);
        let mut flat_out = Vec::new();
        generate_splat_grass(&flat_grid, FoliageRegion::CentralEurope, &mut flat_out);
        assert!(flat_out.iter().any(|i| i.species.starts_with("gc_ext_")));
        let mut diag_heights = vec![100.0_f32; w * h];
        for gy in 17..h {
            for gx in 17..w {
                diag_heights[gy * w + gx] = 99.70;
            }
        }
        let diag_grid = grass_grid(&route_dist, &far_road, &classes, &diag_heights, w, h, true);
        assert!(has_wide_groundcover_perimeter_drop(
            &diag_grid, 16.0, 16.0, 100.0, 3.0, 0.21
        ));
        assert!(!has_wide_groundcover_perimeter_drop(
            &flat_grid, 16.0, 16.0, 100.0, 3.0, 0.21
        ));
    }
}
