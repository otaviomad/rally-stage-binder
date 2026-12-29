//! ACR 0.7 regional & winter `DMPhysicalMaterial` catalog and surface classifiers.
//!
//! Preserves the exact legacy 39-entry `PHYSICS_ORDER` indices (`0..39`) for
//! `DA_WrcgPhysMaterialsMapping` backward compatibility while appending ACR 0.7's
//! regional & winter `DMPhysicalMaterial` assets (`39..48`).

/// Canonical 39-entry `DA_WrcgPhysMaterialsMapping` `physics_order` from
/// `_internal/wr_assets/native_compat/compatibility.json`.
pub const PHYSICS_ORDER: [&str; 39] = [
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceGrass",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceKerb",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceSand",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallBasic",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceGravelFine",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceSnow",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceTarmacSmooth",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceConcrete",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallWoodTreeTrunks",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceSpecial",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallConcrete",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallMetalPole",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallHayBale",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallMetalBigObject",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallMetalGate",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallMetalGuardrail",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallMetalNet",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallMetalPlate",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallPlasticBarrier",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallPlasticCone",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallPlasticPole",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallRock",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallTire",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallWood",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallWoodFence",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallWoodPole",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallWoodSolid",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallCardboard",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceCobblestones",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_DynamicHay",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallCloth",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallBush",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceDeepSnow",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceMetal",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_GuardrailMetalHF",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_GuardrailWoodHF",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceRock",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceGravelHard",
    "/Game/Environments/WrcgShared/PhysicalMaterials/PM_WrcgWood",
];

/// Extended ACR 0.7 regional & winter `DMPhysicalMaterial` entries appended after the
/// 39 legacy `PHYSICS_ORDER` indices (`39..48`).
pub const ACR07_REGIONAL_MATERIALS: [&str; 9] = [
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceGrassFinland",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceGrassGreece",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceGrassWales",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceDeepSnowLivigno",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceDeepSnowSweden",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceIceLivigno",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceSnowBankSweden",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceSnowSweden",
    "/Game/Data/Gameplay/PhysicalMaterials/PM_WallSnow",
];

/// Total number of `DMPhysicalMaterial` entries across legacy `PHYSICS_ORDER` + ACR 0.7 extensions.
pub const ACR07_CATALOG_LEN: usize = PHYSICS_ORDER.len() + ACR07_REGIONAL_MATERIALS.len();

/// Verified 48 stock ACR 0.7 `DMPhysicalMaterial` short asset names present under
/// `/Game/Data/Gameplay/PhysicalMaterials/` across official ACR 0.7 `.utoc` archives.
///
/// Notably, legacy names `PM_SurfaceSnow`, `PM_SurfaceDeepSnow`, and `PM_WrcgWood` do NOT exist
/// in stock ACR 0.7 and must NEVER be emitted by ACR 0.7 surface resolvers. `PM_WallSnow` exists
/// on disk (46-byte `.uexp`, missing `FrictionParams`) but is used in 0/12 stock ACR `BakedData`
/// assets because referencing it crashes `Track.cpp`, so surface resolvers must NEVER emit it.
pub const ACR07_STOCK_PHYS_MATERIALS: [&str; 48] = [
    "PM_Car",
    "PM_Detachables",
    "PM_DynamicHay",
    "PM_Fallback",
    "PM_GuardrailMetalHF",
    "PM_GuardrailWoodHF",
    "PM_SurfaceCobblestones",
    "PM_SurfaceConcrete",
    "PM_SurfaceDeepSnowLivigno",
    "PM_SurfaceDeepSnowSweden",
    "PM_SurfaceGrass",
    "PM_SurfaceGrassFinland",
    "PM_SurfaceGrassGreece",
    "PM_SurfaceGrassWales",
    "PM_SurfaceGravelFine",
    "PM_SurfaceGravelHard",
    "PM_SurfaceIceLivigno",
    "PM_SurfaceKerb",
    "PM_SurfaceMetal",
    "PM_SurfaceRock",
    "PM_SurfaceSand",
    "PM_SurfaceSnowBankSweden",
    "PM_SurfaceSnowSweden",
    "PM_SurfaceSpecial",
    "PM_SurfaceTarmacSmooth",
    "PM_WallBasic",
    "PM_WallBush",
    "PM_WallCardboard",
    "PM_WallCloth",
    "PM_WallConcrete",
    "PM_WallHayBale",
    "PM_WallMetalBigObject",
    "PM_WallMetalGate",
    "PM_WallMetalGuardrail",
    "PM_WallMetalNet",
    "PM_WallMetalPlate",
    "PM_WallMetalPole",
    "PM_WallPlasticBarrier",
    "PM_WallPlasticCone",
    "PM_WallPlasticPole",
    "PM_WallRock",
    "PM_WallSnow",
    "PM_WallTire",
    "PM_WallWood",
    "PM_WallWoodFence",
    "PM_WallWoodPole",
    "PM_WallWoodSolid",
    "PM_WallWoodTreeTrunks",
];

/// Returns `true` if `name_or_path` resolves to one of the 48 verified stock ACR 0.7
/// `DMPhysicalMaterial` assets under `/Game/Data/Gameplay/PhysicalMaterials/`.
#[must_use]
pub fn is_verified_acr07_stock_physmat(name_or_path: &str) -> bool {
    let short = short_asset_name(name_or_path);
    ACR07_STOCK_PHYS_MATERIALS.contains(&short)
}

/// Verticality threshold from `_internal/wr_fixes.py` (`WALL_NZ = 0.6`).
pub const WALL_VERTICAL_THRESHOLD: f32 = 0.6;

/// Typed ACR 0.7 regional/biome selector for regional `DMPhysicalMaterial` resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AcrRegion {
    /// Legacy/generic fallback mapping strictly within the 39-entry `PHYSICS_ORDER`.
    #[default]
    Generic,
    Alsace,
    Finland,
    Greece,
    Livigno,
    MonteCarlo,
    Sweden,
    Wales,
}

impl AcrRegion {
    /// Infer the closest official ACR 0.7 biome/region from a WRCG location folder,
    /// stage slug, or weather row (`"Wales"`, `"Greece"`, `"Livigno"`, `"Sweden"`, `"Finland"`, etc.).
    pub fn from_stage_hint(hint: &str) -> Self {
        let upper = hint.trim().to_ascii_uppercase();
        if upper.contains("SWEDEN") || upper.starts_with("SE_") || upper.starts_with("SE2_") {
            Self::Sweden
        } else if upper.contains("LIVIGNO") || upper.contains("NORWAY") || upper.starts_with("NO_")
        {
            Self::Livigno
        } else if upper.contains("FINLAND")
            || upper.starts_with("FI_")
            || upper.starts_with("FI2_")
            || upper.contains("HARJU")
        {
            Self::Finland
        } else if upper.contains("WALES")
            || upper.starts_with("GB_")
            || upper.contains("YPRES")
            || upper.contains("CHILE")
            || upper.contains("NEWZEALAND")
            || upper.contains("NEW_ZEALAND")
        {
            Self::Wales
        } else if upper.contains("GREECE")
            || upper.contains("ACROPOLIS")
            || upper.contains("TURKEY")
            || upper.contains("MARMARIS")
            || upper.contains("SPAIN")
            || upper.contains("PORTUGAL")
            || upper.contains("SARDEGNA")
            || upper.contains("MEXICO")
            || upper.contains("KENYA")
            || upper.contains("ARGENTINA")
            || upper.contains("CORSE")
            || upper.contains("SANREMO")
        {
            Self::Greece
        } else if upper.contains("MONTE") || upper.starts_with("MC_") {
            Self::MonteCarlo
        } else if upper.contains("ALSACE")
            || upper.contains("DEUTSCHLAND")
            || upper.contains("PANZERPLATTE")
            || upper.contains("CROATIA")
            || upper.contains("JAPAN")
            || upper.contains("ESTONIA")
        {
            Self::Alsace
        } else {
            Self::Generic
        }
    }
}

/// Split `text` on non-alphabetic & camelCase boundaries and check whether any lowercase word
/// token matches one of `targets` (so `"POLICE_CAR"`, `"SERVICE_TENT"`, `"OFFICE_BLDG"`, and
/// `"NOTICE_BOARD"` never falsely match `"ice"`).
fn surface_has_word_token(text: &str, targets: &[&str]) -> bool {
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
            token.push(ch.to_ascii_lowercase());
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

/// Map a WRCG terrain layer or PRM surface token to a verified stock ACR 0.7 `PM_*` name.
pub fn wrcg_surface_to_physmat(surface: &str) -> &'static str {
    wrcg_surface_to_regional_physmat(surface, AcrRegion::Generic)
}

/// Map a WRCG terrain layer or PRM surface token to a verified stock ACR 0.7 regional
/// `DMPhysicalMaterial` name.
///
/// Every returned name is guaranteed to exist in stock ACR 0.7 (`ACR07_STOCK_PHYS_MATERIALS`)
/// and be safe for `BakedData` — legacy nonexistent names (`PM_SurfaceSnow`, `PM_SurfaceDeepSnow`,
/// `PM_WrcgWood`) and crash-inducing `PM_WallSnow` (no `FrictionParams`) are never returned, and
/// winter tokens (`ice`, `glace`, `snow`, `neige`) use strict word-boundary matching so summer
/// props like `"POLICE_CAR"`, `"SERVICE_TENT"`, and `"OFFICE_BLDG"` never misclassify as ice/snow.
pub fn wrcg_surface_to_regional_physmat(surface: &str, region: AcrRegion) -> &'static str {
    let lower = surface.trim().to_ascii_lowercase();
    if lower.contains("snowbank")
        || lower.contains("snow_bank")
        || lower.contains("wall_snow")
        || lower.contains("snow_wall")
    {
        "PM_SurfaceSnowBankSweden"
    } else if lower.contains("deep_snow") || lower.contains("deepsnow") {
        match region {
            AcrRegion::Livigno | AcrRegion::MonteCarlo => "PM_SurfaceDeepSnowLivigno",
            _ => "PM_SurfaceDeepSnowSweden",
        }
    } else if surface_has_word_token(surface, &["ice", "icy", "glace"]) {
        "PM_SurfaceIceLivigno"
    } else if surface_has_word_token(surface, &["snow", "snowy", "neige"])
        || lower.contains("blocksnow")
        || lower.contains("wetsnow")
    {
        match region {
            // Packed road snow (e.g. Monte Carlo CCAMCBLOCKSNOW) maps to PM_SurfaceSnowSweden (μ=0.45),
            // reserving PM_SurfaceDeepSnowLivigno (μ=0.30) strictly for explicit deep_snow and Livigno.
            AcrRegion::Livigno => "PM_SurfaceDeepSnowLivigno",
            _ => "PM_SurfaceSnowSweden",
        }
    } else if lower.contains("tarmac") || lower.contains("asphalt") || lower.contains("road") {
        "PM_SurfaceTarmacSmooth"
    } else if lower.contains("concrete") || lower.contains("cement") || lower.contains("pave") {
        "PM_SurfaceConcrete"
    } else if lower.contains("cobble") || lower.contains("stone") || lower.contains("brick") {
        "PM_SurfaceCobblestones"
    } else if lower.contains("kerb") || lower.contains("curb") {
        "PM_SurfaceKerb"
    } else if lower.contains("gravel") && lower.contains("hard") {
        "PM_SurfaceGravelHard"
    } else if lower.contains("gravel")
        || lower.contains("dirt")
        || lower.contains("mud")
        || lower.contains("earth")
    {
        "PM_SurfaceGravelFine"
    } else if lower.contains("sand") {
        "PM_SurfaceSand"
    } else if lower.contains("rock") || lower.contains("cliff") {
        "PM_SurfaceRock"
    } else if lower.contains("guardrail") {
        "PM_WallMetalGuardrail"
    } else if lower.contains("tree") || lower.contains("trunk") {
        "PM_WallWoodTreeTrunks"
    } else if lower.contains("metal") || lower.contains("iron") || lower.contains("steel") {
        "PM_SurfaceMetal"
    } else if lower.contains("wood") || lower.contains("plank") {
        "PM_WallWood"
    } else if lower.contains("plastic") || lower.contains("cone") || lower.contains("barrier") {
        "PM_WallPlasticBarrier"
    } else if lower.contains("hay") || lower.contains("straw") {
        "PM_WallHayBale"
    } else if lower.contains("tire") || lower.contains("tyre") {
        "PM_WallTire"
    } else if lower.contains("cloth") || lower.contains("banner") || lower.contains("tent") {
        "PM_WallCloth"
    } else if lower.contains("bush") || lower.contains("hedge") {
        "PM_WallBush"
    } else if lower.contains("grass")
        || lower.contains("meadow")
        || lower.contains("moss")
        || lower.contains("foliage")
    {
        match region {
            AcrRegion::Finland => "PM_SurfaceGrassFinland",
            AcrRegion::Greece => "PM_SurfaceGrassGreece",
            AcrRegion::Wales => "PM_SurfaceGrassWales",
            _ => "PM_SurfaceGrass",
        }
    } else {
        "PM_SurfaceGravelFine"
    }
}

/// Resolve a full package path (`/Game/.../PM_...`) or short asset name (`PM_...`)
/// to its canonical legacy index (`0..39`) in `PHYSICS_ORDER`.
pub fn phys_material_index(name_or_path: &str) -> Option<usize> {
    let short = short_asset_name(name_or_path);
    PHYSICS_ORDER
        .iter()
        .position(|entry| *entry == name_or_path || entry.rsplit('/').next() == Some(short))
}

/// Resolve any `DMPhysicalMaterial` (legacy 39-entry `PHYSICS_ORDER` **or** ACR 0.7 regional
/// catalog) to its unified catalog index (`0..ACR07_CATALOG_LEN`).
///
/// Indices `0..39` are guaranteed identical to `phys_material_index`.
pub fn acr07_phys_material_index(name_or_path: &str) -> Option<usize> {
    if let Some(idx) = phys_material_index(name_or_path) {
        return Some(idx);
    }
    let short = short_asset_name(name_or_path);
    ACR07_REGIONAL_MATERIALS
        .iter()
        .position(|entry| *entry == name_or_path || entry.rsplit('/').next() == Some(short))
        .map(|i| PHYSICS_ORDER.len() + i)
}

/// Look up the full UE5 package path (`/Game/.../PM_...`) for any unified catalog index (`0..48`).
pub fn catalog_package_path(catalog_idx: usize) -> Option<&'static str> {
    if let Some(&path) = PHYSICS_ORDER.get(catalog_idx) {
        Some(path)
    } else {
        ACR07_REGIONAL_MATERIALS
            .get(catalog_idx.saturating_sub(PHYSICS_ORDER.len()))
            .copied()
    }
}

/// Resolve a short `PM_*` name or full package path to its canonical UE5 package path.
pub fn phys_material_package_path(name_or_path: &str) -> Option<&'static str> {
    acr07_phys_material_index(name_or_path).and_then(catalog_package_path)
}

/// Extract the short asset name (`PM_...`) from a package path or object reference.
pub fn short_asset_name(name_or_path: &str) -> &str {
    name_or_path
        .rsplit('/')
        .next()
        .unwrap_or(name_or_path)
        .split('.')
        .next()
        .unwrap_or(name_or_path)
}

/// Port of `_internal/wr_fixes.py:_patch_wall_materials` (extended for ACR 0.7 snow banks):
/// Reclassifies vertical driveable-surface meshes (area-weighted `|ny| < 0.6` in Y-up baked frame)
/// to their corresponding wall material for accurate impact audio and ODE collision handling.
///
/// Never emits `PM_WallSnow` (0/12 stock ACR `BakedData` assets use it; missing `FrictionParams`
/// crashes `Track.cpp`). Steep Sweden snow walls map to verified `PM_SurfaceSnowBankSweden`.
pub fn classify_wall_material<'a>(
    physmat: &'a str,
    positions_y_up: &[f32],
    indices: &[u32],
) -> &'a str {
    let short = short_asset_name(physmat);
    if short == "PM_WallSnow" {
        return "PM_SurfaceSnowBankSweden";
    }
    let wall = match short {
        "PM_SurfaceMetal" => "PM_WallMetalGuardrail",
        "PM_SurfaceRock" => "PM_WallRock",
        "PM_SurfaceConcrete" | "PM_SurfaceCobblestones" => "PM_WallConcrete",
        "PM_WrcgWood" => "PM_WallWood",
        "PM_SurfaceSnowSweden" | "PM_SurfaceDeepSnowSweden" | "PM_SurfaceSnowBankSweden" => {
            "PM_SurfaceSnowBankSweden"
        }
        _ => return physmat,
    };

    if indices.len() < 3 || positions_y_up.len() < 9 {
        return physmat;
    }

    let mut weighted_ny = 0.0f64;
    let mut total_area = 0.0f64;
    for tri in indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (
            tri[0] as usize * 3,
            tri[1] as usize * 3,
            tri[2] as usize * 3,
        );
        if i0 + 2 >= positions_y_up.len()
            || i1 + 2 >= positions_y_up.len()
            || i2 + 2 >= positions_y_up.len()
        {
            continue;
        }
        let p0 = [
            f64::from(positions_y_up[i0]),
            f64::from(positions_y_up[i0 + 1]),
            f64::from(positions_y_up[i0 + 2]),
        ];
        let e1 = [
            f64::from(positions_y_up[i1]) - p0[0],
            f64::from(positions_y_up[i1 + 1]) - p0[1],
            f64::from(positions_y_up[i1 + 2]) - p0[2],
        ];
        let e2 = [
            f64::from(positions_y_up[i2]) - p0[0],
            f64::from(positions_y_up[i2 + 1]) - p0[1],
            f64::from(positions_y_up[i2 + 2]) - p0[2],
        ];
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];
        let area = (nx * nx + ny * ny + nz * nz).sqrt();
        if area > 1e-9 {
            weighted_ny += ny.abs();
            total_area += area;
        }
    }

    if total_area > 0.0 && (weighted_ny / total_area) < f64::from(WALL_VERTICAL_THRESHOLD) {
        wall
    } else {
        physmat
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monte_carlo_maps_generic_snow_to_packed_snow_sweden() {
        assert_eq!(
            wrcg_surface_to_regional_physmat("snow", AcrRegion::MonteCarlo),
            "PM_SurfaceSnowSweden"
        );
        assert_eq!(
            wrcg_surface_to_regional_physmat("CCAMCBLOCKSNOW", AcrRegion::MonteCarlo),
            "PM_SurfaceSnowSweden"
        );
        assert_eq!(
            wrcg_surface_to_regional_physmat("deep_snow", AcrRegion::MonteCarlo),
            "PM_SurfaceDeepSnowLivigno"
        );
        assert_eq!(
            wrcg_surface_to_regional_physmat("ice", AcrRegion::MonteCarlo),
            "PM_SurfaceIceLivigno"
        );
    }
}
