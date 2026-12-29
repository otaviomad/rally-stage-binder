//! Pure-Rust ACR Menu `DataTable` merger.
//!
//! Handles all 8 `Data/Database/Main` ACR menu tables plus `Data/UI/Datatable/DT_LoadingScreen`:
//! - `DT_Levels`
//! - `DT_Tracks`
//! - `DT_TracksVariants`
//! - `DT_TracksLocations`
//! - `DT_TracksLocationsLogos`
//! - `DT_TracksLocationsBackgrounds`
//! - `DT_TracksTextures`
//! - `AI/DT_AITrackVariantsCarsData`
//! - `UI/Datatable/DT_LoadingScreen` (stored outside `Data/Database/Main`)
//!
//! Preserves every unmanaged baseline row, tracks exact per-track ownership without prefix
//! collisions (`SS1` never claims `SS1R`), remaps per-table import indices, deduplicates &
//! reindexes `DT_TracksLocations.Tracks`, repairs stale `DefaultVariant` pointers, and prunes
//! empty owned locations across `DT_TracksLocations`, `DT_TracksLocationsBackgrounds`, and
//! `DT_TracksLocationsLogos`.

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use ue_asset::{DataTableAsset, DataTableRow, PropertyValue, TextHistory, Usmap};

/// Map of relative menu paths (e.g. `"Common/DT_Levels.uasset"`) to `UAssetAPI` `DataTable` JSON.
pub type MenuTables = BTreeMap<String, Value>;

/// Per-track owned row names keyed by table stem (or `"locations"`).
pub type TrackOwnership = BTreeMap<String, Vec<String>>;

/// Ownership ledger keyed by track row name (`DT_Tracks` row name).
pub type OwnershipLedger = BTreeMap<String, TrackOwnership>;

/// Map of relative menu paths (e.g. `"Common/DT_Levels.uasset"`) to binary UE 5.6 `DataTableAsset`.
pub type BinaryMenuTables = BTreeMap<String, DataTableAsset>;

/// Relative path of the `Data/Database/Main` menu root under `acr/Content/Data`.
pub const MENU_MAIN_REL_DATA_PATH: &str = "Database/Main";

/// Relative path of `DT_AITrackVariantsCarsData.uasset` under `Data/Database/Main`.
pub const AI_TRACK_VARIANTS_CARS_DATA_REL_PATH: &str = "AI/DT_AITrackVariantsCarsData.uasset";

/// Relative path of `DT_LoadingScreen.uasset` under `acr/Content/Data` (outside `Database/Main`).
pub const LOADING_SCREEN_REL_DATA_PATH: &str = "UI/Datatable/DT_LoadingScreen.uasset";

/// Table stem of `Data/UI/Datatable/DT_LoadingScreen.uasset`.
pub const LOADING_SCREEN_TABLE_STEM: &str = "DT_LoadingScreen";

/// Table stem of `Data/Database/Main/AI/DT_AITrackVariantsCarsData.uasset`.
pub const AI_TRACK_VARIANTS_CARS_DATA_STEM: &str = "DT_AITrackVariantsCarsData";

/// Derive `acr/Content/Data` from a `.../Database/Main` menu directory without `..` traversal.
#[must_use]
pub fn data_dir_from_menu_dir(menu_dir: &Path) -> Option<PathBuf> {
    let is_main = menu_dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("Main"));
    let db_dir = menu_dir.parent()?;
    let is_database = db_dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("Database"));
    if is_main && is_database {
        return db_dir.parent().map(Path::to_path_buf);
    }
    None
}

/// Load `Data/UI/Datatable/DT_LoadingScreen.uasset` from `content_data_dir` if present.
pub fn read_binary_loading_screen_table(
    content_data_dir: &Path,
    usmap: &Usmap,
) -> Result<Option<DataTableAsset>> {
    let path = content_data_dir.join(LOADING_SCREEN_REL_DATA_PATH);
    if !path.is_file() {
        return Ok(None);
    }
    DataTableAsset::read_from_files(&path, usmap).map(Some)
}

/// Write `DT_LoadingScreen.uasset`/`.uexp` to `content_data_dir/UI/Datatable/`.
pub fn write_binary_loading_screen_table(
    table: &DataTableAsset,
    content_data_dir: &Path,
    usmap: &Usmap,
) -> Result<()> {
    let dst = content_data_dir.join(LOADING_SCREEN_REL_DATA_PATH);
    table.write_to_files(&dst, usmap)
}

/// Specification for a stage's row in `Data/UI/Datatable/DT_LoadingScreen.uasset`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageLoadingScreenSpec {
    /// Map / track row name (matches `DT_Tracks` row name, e.g. `"WrcgDePanzerplatte"`).
    pub map_name: String,
    /// UE package path (e.g. `"/Game/Environments/WrcgDePanzerplatte/UI/T_WrcgDePanzerplatteTrackBkgWide"`)
    /// or full soft object path (`"<package>.<asset>"`).
    pub texture_package_path: String,
}

/// Build the canonical loading screen texture package path matching stock `T_<Stage>TrackBkgWide`.
#[must_use]
pub fn stage_loading_screen_texture_path(stage_dir: &str, stage_token: &str) -> String {
    format!("/Game/Environments/{stage_dir}/UI/T_{stage_token}TrackBkgWide")
}

/// Custom UI texture object paths registered in `DT_TracksTextures` and wired into
/// `DT_Tracks.{TrackImage, LobbyTrackImage}` and `DT_TracksVariants.{VariantImage, LobbyVariantImage}`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StageUiTexturesSpec {
    /// Texture path for `T_<Stage>_Background` -> `DT_Tracks.{TrackImage, LobbyTrackImage}`.
    pub background_texture_path: Option<String>,
    /// Texture path for `T_<Stage>_Card` -> `DT_TracksVariants.VariantImage`.
    pub card_texture_path: Option<String>,
    /// Texture path for `T_<Stage>_Lobby` -> `DT_TracksVariants.LobbyVariantImage`.
    pub lobby_texture_path: Option<String>,
}

/// Canonical road surface archetype for selecting a stock ACR AI pace reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AiSurfaceClass {
    Tarmac,
    Gravel,
    Snow,
}

impl AiSurfaceClass {
    /// Classify a WRCG or ACR surface name (e.g. `"Asphalt"`, `"Tarmac"`, `"Gravel"`, `"Snow"`).
    #[must_use]
    pub fn from_surface_name(surface: &str) -> Self {
        let lower = surface.trim().to_ascii_lowercase();
        if lower.contains("snow") || lower.contains("ice") || lower.contains("slush") {
            Self::Snow
        } else if lower.contains("tarmac")
            || lower.contains("asphalt")
            || lower.contains("concrete")
            || lower.contains("paved")
            || lower.contains("bitumen")
        {
            Self::Tarmac
        } else {
            Self::Gravel
        }
    }

    /// Stock ACR reference `(ai_row_name, variant_row_name, fallback_total_km)`.
    ///
    /// Verified against stock `pakchunk1-Windows.utoc` `DT_AITrackVariantsCarsData` & `DT_TracksVariants`:
    /// - `Tarmac`: `MonteCarloS2SisteronFullForward` (13.1 km, 100% Tarmac, 20 cars, 33.34..39.17 s/km)
    /// - `Gravel`: `WalesS4HafrenSouthFullForward` / `WelesS4HafrenSouthFullForward` (4.8 km, 100% Gravel, 20 cars, 35.88..43.75 s/km)
    /// - `Snow`: `SwedenS1VargasenFullForward` (18.8 km, 100% Snow, 20 cars, 34.06..39.31 s/km)
    #[must_use]
    pub const fn stock_reference(self) -> (&'static str, &'static str, f64) {
        match self {
            Self::Tarmac => (
                "MonteCarloS2SisteronFullForward",
                "MonteCarloS2SisteronFullForward",
                13.1,
            ),
            Self::Gravel => (
                "WalesS4HafrenSouthFullForward",
                "WelesS4HafrenSouthFullForward",
                4.8,
            ),
            Self::Snow => (
                "SwedenS1VargasenFullForward",
                "SwedenS1VargasenFullForward",
                18.8,
            ),
        }
    }
}

/// Specification for generating surface-matched 20-car opponent AI target times.
#[derive(Debug, Clone, PartialEq)]
pub struct AiTargetTimesSpec {
    /// Primary stage surface (`"Asphalt"`, `"Tarmac"`, `"Gravel"`, `"Snow"`, etc.).
    pub surface: String,
    /// Per-sector lengths in kilometers. When empty, derived proportionally from the
    /// template variant's `Sectors` count and `BinaryStageMenuEntry::length_km`.
    pub sector_lengths_km: Vec<f32>,
    /// Optional mild pace multiplier from stage curvature/speed profile (`1.0` = stock reference
    /// pace, `> 1.0` = slower/twistier; clamped to `0.75..=1.50`).
    pub pace_multiplier: f32,
    /// Optional explicit stock `DT_AITrackVariantsCarsData` reference row override
    /// (e.g. `"AlsaceS2MunsterFullForward"` for fast open tarmac or `"GreeceS4LoutrakiFullForward"`).
    pub reference_row_override: Option<String>,
}

impl AiTargetTimesSpec {
    /// Create a default spec for `surface` with unmodified stock reference pace (`1.0`).
    #[must_use]
    pub fn new(surface: impl Into<String>, sector_lengths_km: Vec<f32>) -> Self {
        Self {
            surface: surface.into(),
            sector_lengths_km,
            pace_multiplier: 1.0,
            reference_row_override: None,
        }
    }
}

/// Custom rally location metadata created across `DT_TracksLocations`,
/// `DT_TracksLocationsBackgrounds`, and `DT_TracksLocationsLogos` when registering a stage
/// under a dedicated WRCG location row (e.g. `"WrcgGermany"` -> `"[MOD] Germany"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageLocationSpec {
    /// Human-readable rally location title shown in ACR's picker (e.g. `"[MOD] Germany"`).
    pub display_name: String,
    /// Exact row name in stock `DT_Countries` (e.g. `"Germany"`, `"Mexico"`, `"UnitedKingdom"`).
    pub country_row: String,
    /// Primary road surface label (`"Tarmac"`, `"Gravel"`, or `"Snow"`).
    pub surface: String,
    /// Soft object path for `DT_TracksLocationsLogos` (e.g. `"/Game/Data/UITextures/Tracks/T_RallyPlateGeneric"`).
    pub logo_texture_path: String,
    /// Soft object path for `DT_TracksLocationsBackgrounds`.
    pub background_texture_path: String,
}

/// Stage metadata overrides applied to `DT_Tracks` and `DT_TracksVariants` so cloned donor-spine
/// rows reflect the exported stage's real surface, weather, width, temperature, and coordinates.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StageTrackMetadataSpec {
    pub surface: Option<String>,
    pub weather_row: Option<String>,
    pub air_temperature_c: Option<f32>,
    pub road_width_m: Option<f32>,
    pub start_lat_lon: Option<[f64; 2]>,
}

/// Optional extensions accepted by [`register_stage_in_binary_menu_with_extras`].
#[derive(Debug, Clone, Default)]
pub struct BinaryStageMenuExtras {
    /// Optional `DT_LoadingScreen` row (`Data/UI/Datatable/DT_LoadingScreen.uasset`).
    pub loading_screen: Option<StageLoadingScreenSpec>,
    /// Optional custom UI picker textures (`DT_TracksTextures` + track/variant wiring).
    pub ui_textures: Option<StageUiTexturesSpec>,
    /// Optional matched 20-car AI target times (`AI/DT_AITrackVariantsCarsData.uasset`).
    pub ai_times: Option<AiTargetTimesSpec>,
    /// Optional custom `Wrcg<Country>` location row definition (`DT_TracksLocations*`).
    pub location_spec: Option<StageLocationSpec>,
    /// Optional real stage metadata overrides applied to `DT_Tracks` / `DT_TracksVariants`.
    pub track_metadata: Option<StageTrackMetadataSpec>,
}

/// Canonical stock ACR generic rally plate texture used as fallback location logo.
pub const STOCK_GENERIC_LOCATION_LOGO_PATH: &str =
    "/Game/Data/UITextures/Tracks/T_RallyPlateGeneric";

/// Derive a clean `PascalCase` `Wrcg<Country>` `DT_TracksLocations` row name (e.g.
/// `"Germany"` -> `"WrcgGermany"`, `"United Kingdom"` -> `"WrcgUnitedKingdom"`).
#[must_use]
pub fn wrcg_location_row_name(country_display: &str) -> String {
    let pascal = to_pascal_alnum(country_display);
    if pascal.is_empty() {
        "WrcgCustom".to_string()
    } else {
        format!("Wrcg{pascal}")
    }
}

/// Resolve a country name case-insensitively against stock `DT_Countries` row names
/// (handling ACR casing quirks such as `"FinlAnd"`, `"PolAnd"`, `"IcelAnd"`), falling back
/// to `"Other"` if unavailable.
#[must_use]
pub fn resolve_stock_country_row(country_rows: &[String], requested: &str) -> String {
    let needle = to_pascal_alnum(requested).to_ascii_lowercase();
    if !needle.is_empty()
        && let Some(hit) = country_rows
            .iter()
            .find(|r| r.to_ascii_lowercase() == needle)
    {
        return hit.clone();
    }
    if let Some(other) = country_rows
        .iter()
        .find(|r| r.eq_ignore_ascii_case("Other"))
    {
        return other.clone();
    }
    "Other".to_string()
}

fn to_pascal_alnum(raw: &str) -> String {
    raw.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut chars = w.chars();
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

/// Read all cooked `DT_*.uasset`/`.uexp` menu tables under `menu_dir` directly in pure binary
/// using `.usmap` (zero JSON, zero `.NET`).
pub fn read_binary_menu_tables(menu_dir: &Path, usmap: &Usmap) -> Result<BinaryMenuTables> {
    let mut out = BinaryMenuTables::new();
    walk_binary_menu_tables(menu_dir, menu_dir, usmap, &mut out)?;
    Ok(out)
}

fn walk_binary_menu_tables(
    root: &Path,
    dir: &Path,
    usmap: &Usmap,
    out: &mut BinaryMenuTables,
) -> Result<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            walk_binary_menu_tables(root, &path, usmap, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("uasset")
            && path
                .file_stem()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.starts_with("DT_"))
        {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            let dt = DataTableAsset::read_from_files(&path, usmap)?;
            out.insert(rel, dt);
        }
    }
    Ok(())
}

/// Write binary `DataTableAsset` menu tables back to `menu_dir` as cooked `.uasset`/`.uexp` pairs.
pub fn write_binary_menu_tables(
    tables: &BinaryMenuTables,
    menu_dir: &Path,
    usmap: &Usmap,
) -> Result<()> {
    for (rel, table) in tables {
        let dst = menu_dir.join(rel);
        table.write_to_files(&dst, usmap)?;
    }
    Ok(())
}

/// Specification for registering a stage directly into binary UE 5.6 menu `DataTable`s
/// (`DT_Levels`, `DT_Tracks`, `DT_TracksVariants`, `DT_TracksLocations`).
#[derive(Debug, Clone)]
pub struct BinaryStageMenuEntry {
    /// UE stage/level row name (e.g. `"WrcgDePanzerplatteRust"`, `"WrcgGbHafren"`).
    pub stage_name: String,
    /// Variant row name (e.g. `"WrcgDePanzerplatteRustFull"`, `"WrcgGbHafrenFull"`).
    pub variant_name: String,
    /// Human-readable display name shown in ACR's stage picker.
    pub display_name: String,
    /// Existing location row in `DT_TracksLocations` (e.g. `"WrcgGermany"`, `"Wales"`).
    pub location_row: String,
    /// Template track row in `DT_Tracks` to clone visuals/weather/defaults from.
    pub template_track_row: String,
    /// Template variant row in `DT_TracksVariants` to clone physics/surface defaults from.
    pub template_variant_row: String,
    /// Stage length in kilometers.
    pub length_km: f32,
}

fn db_ref_struct(dt: &mut DataTableAsset, table_name: &str, row_name: &str) -> PropertyValue {
    let table_idx = dt.ensure_name(table_name);
    let row_idx = dt.ensure_name(row_name);
    let mut fields = BTreeMap::new();
    fields.insert(
        "Table".to_string(),
        PropertyValue::Name {
            index: table_idx,
            number: 0,
        },
    );
    fields.insert(
        "Row".to_string(),
        PropertyValue::Name {
            index: row_idx,
            number: 0,
        },
    );
    PropertyValue::Struct {
        struct_type: "DBReference".to_string(),
        fields,
    }
}

fn invariant_text(text: impl Into<String>) -> PropertyValue {
    PropertyValue::Text {
        flags: 0,
        history: TextHistory::None {
            culture_invariant: Some(text.into()),
        },
    }
}

pub(crate) fn binary_db_ref<'a>(
    dt: &'a DataTableAsset,
    val: &PropertyValue,
) -> Option<(&'a str, &'a str)> {
    let PropertyValue::Struct {
        struct_type,
        fields,
    } = val
    else {
        return None;
    };
    if struct_type != "DBReference" {
        return None;
    }
    let table = match fields.get("Table")? {
        PropertyValue::Name { index, .. } => dt.name_at(*index)?,
        _ => return None,
    };
    let row = match fields.get("Row")? {
        PropertyValue::Name { index, .. } => dt.name_at(*index)?,
        _ => return None,
    };
    if table.is_empty() || row.is_empty() || row == "None" {
        return None;
    }
    Some((table, row))
}

pub(crate) fn matches_track_or_prefix(name: &str, track: &str) -> bool {
    name == track
        || name
            .strip_prefix(track)
            .is_some_and(|rest| rest.starts_with('_'))
}

pub(crate) fn matches_track_texture_name(name: &str, track: &str) -> bool {
    if matches_track_or_prefix(name, track) {
        return true;
    }
    name.strip_prefix("T_")
        .is_some_and(|rest| matches_track_or_prefix(rest, track))
}

fn parse_soft_object_path(raw: &str) -> Result<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.starts_with('/') {
        bail!("Invalid UE soft object path '{raw}': expected path starting with '/'");
    }
    let last_slash = trimmed
        .rfind('/')
        .with_context(|| format!("Invalid UE soft object path '{raw}'"))?;
    let tail = &trimmed[last_slash + 1..];
    if tail.is_empty() {
        bail!("Invalid UE soft object path '{raw}': missing asset name");
    }
    if let Some((pkg_stem, asset)) = tail.split_once('.') {
        if pkg_stem.is_empty() || asset.is_empty() || asset.contains('.') {
            bail!("Invalid UE soft object path '{raw}': malformed package.asset suffix");
        }
        let pkg = format!("{}{}", &trimmed[..=last_slash], pkg_stem);
        Ok((pkg, asset.to_string()))
    } else {
        Ok((trimmed.to_string(), tail.to_string()))
    }
}

fn soft_object_value(dt: &mut DataTableAsset, raw_path: &str) -> Result<(String, PropertyValue)> {
    let (pkg, asset) = parse_soft_object_path(raw_path)?;
    let pkg_idx = dt.ensure_name(&pkg);
    let asset_idx = dt.ensure_name(&asset);
    Ok((
        asset,
        PropertyValue::SoftObject {
            package_name: (pkg_idx, 0),
            asset_name: (asset_idx, 0),
            sub_path: String::new(),
        },
    ))
}

/// Upsert a `LoadingScreenRow` entry in `Data/UI/Datatable/DT_LoadingScreen.uasset`.
pub fn upsert_loading_screen_row(
    dt: &mut DataTableAsset,
    spec: &StageLoadingScreenSpec,
) -> Result<()> {
    if dt.row_struct_name != "LoadingScreenRow" {
        bail!(
            "Expected LoadingScreenRow DataTable, got '{}'",
            dt.row_struct_name
        );
    }
    let map_name = spec.map_name.trim();
    if map_name.is_empty() {
        bail!("StageLoadingScreenSpec.map_name must not be empty");
    }
    let map_idx = dt.ensure_name(map_name);
    let (_, tex_val) = soft_object_value(dt, &spec.texture_package_path)?;
    let mut fields = BTreeMap::new();
    fields.insert(
        "MapName".to_string(),
        PropertyValue::Name {
            index: map_idx,
            number: 0,
        },
    );
    fields.insert("LoadingScreenTexture".to_string(), tex_val);
    dt.upsert_row(DataTableRow::new(map_name, fields));
    Ok(())
}

/// Upsert a `DBTexture` entry in `DT_TracksTextures.uasset`.
pub fn upsert_track_texture_row(
    dt: &mut DataTableAsset,
    row_name: &str,
    texture_object_path: &str,
) -> Result<()> {
    if dt.row_struct_name != "DBTexture" {
        bail!("Expected DBTexture DataTable, got '{}'", dt.row_struct_name);
    }
    let row_name = row_name.trim();
    if row_name.is_empty() {
        bail!("DT_TracksTextures row name must not be empty");
    }
    let (_, tex_val) = soft_object_value(dt, texture_object_path)?;
    let mut fields = BTreeMap::new();
    fields.insert("Value".to_string(), tex_val);
    dt.upsert_row(DataTableRow::new(row_name, fields));
    Ok(())
}

fn find_binary_table<'a>(tables: &'a BinaryMenuTables, stem: &str) -> Option<&'a DataTableAsset> {
    tables
        .iter()
        .find(|(k, _)| table_stem(k) == stem)
        .map(|(_, v)| v)
}

fn find_binary_table_mut<'a>(
    tables: &'a mut BinaryMenuTables,
    stem: &str,
) -> Result<&'a mut DataTableAsset> {
    let key = tables
        .keys()
        .find(|k| table_stem(k) == stem)
        .cloned()
        .with_context(|| format!("Missing binary menu DataTable '{stem}'"))?;
    tables
        .get_mut(&key)
        .with_context(|| format!("Missing binary menu DataTable '{stem}'"))
}

/// Register a stage into cooked binary UE 5.6 menu `DataTable`s (`DT_Levels`, `DT_Tracks`,
/// `DT_TracksVariants`, `DT_TracksLocations`) while preserving every existing official and
/// custom stage row untouched.
pub fn register_stage_in_binary_menu(
    tables: &mut BinaryMenuTables,
    entry: &BinaryStageMenuEntry,
) -> Result<()> {
    register_stage_in_binary_menu_with_extras(
        tables,
        None,
        entry,
        &BinaryStageMenuExtras::default(),
    )
}

/// Register a stage into cooked binary UE 5.6 menu `DataTable`s (and optional `DT_LoadingScreen`),
/// optionally upserting its loading screen row, custom stage picker textures in `DT_TracksTextures`,
/// and surface-matched 20-car opponent AI target times in `AI/DT_AITrackVariantsCarsData`.
pub fn register_stage_in_binary_menu_with_extras(
    tables: &mut BinaryMenuTables,
    loading_screen: Option<&mut DataTableAsset>,
    entry: &BinaryStageMenuEntry,
    extras: &BinaryStageMenuExtras,
) -> Result<()> {
    if extras.loading_screen.is_some() && loading_screen.is_none() {
        bail!("Missing DT_LoadingScreen DataTableAsset for loading_screen registration");
    }
    if extras.ai_times.is_some()
        && find_binary_table(tables, AI_TRACK_VARIANTS_CARS_DATA_STEM).is_none()
    {
        bail!("Missing binary menu DataTable '{AI_TRACK_VARIANTS_CARS_DATA_STEM}'");
    }

    let ui_rows = if let Some(ref tex_spec) = extras.ui_textures {
        let has_any = tex_spec.background_texture_path.is_some()
            || tex_spec.card_texture_path.is_some()
            || tex_spec.lobby_texture_path.is_some();
        if has_any {
            upsert_stage_ui_textures(
                find_binary_table_mut(tables, "DT_TracksTextures")?,
                tex_spec,
            )?
        } else {
            UpsertedUiTextureRows::default()
        }
    } else {
        UpsertedUiTextureRows::default()
    };

    // Snapshot reference variant length before mutating DT_TracksVariants.
    let ai_ref_info = if let Some(ref ai_spec) = extras.ai_times {
        let (ref_ai_row, ref_var_row, fallback_km) = resolve_ai_reference(ai_spec);
        let variants_dt = find_binary_table_mut(tables, "DT_TracksVariants")?;
        let ref_km =
            lookup_variant_length_km(variants_dt, ref_var_row, ref_ai_row).unwrap_or(fallback_km);
        Some((ref_ai_row.to_string(), ref_km))
    } else {
        None
    };

    if let Some(ref loc_spec) = extras.location_spec {
        ensure_custom_location_rows(tables, entry, loc_spec)?;
    }
    upsert_level_row(find_binary_table_mut(tables, "DT_Levels")?, entry)?;
    upsert_track_row(
        find_binary_table_mut(tables, "DT_Tracks")?,
        entry,
        ui_rows.background.as_deref(),
        extras.track_metadata.as_ref(),
    )?;
    upsert_variant_row(
        find_binary_table_mut(tables, "DT_TracksVariants")?,
        entry,
        ui_rows.card.as_deref(),
        ui_rows.lobby.as_deref(),
        extras.track_metadata.as_ref(),
    )?;
    attach_location_track(find_binary_table_mut(tables, "DT_TracksLocations")?, entry)?;

    if let (Some(ai_spec), Some((ref_ai_row, ref_km))) = (&extras.ai_times, ai_ref_info) {
        let sectors_km = resolve_and_apply_variant_sectors(
            find_binary_table_mut(tables, "DT_TracksVariants")?,
            &entry.variant_name,
            entry.length_km,
            &ai_spec.sector_lengths_km,
        )?;
        upsert_ai_track_variant_row(
            find_binary_table_mut(tables, AI_TRACK_VARIANTS_CARS_DATA_STEM)?,
            &entry.variant_name,
            &ref_ai_row,
            ref_km,
            &sectors_km,
            ai_spec.pace_multiplier,
        )?;
        let variants_dt = find_binary_table_mut(tables, "DT_TracksVariants")?;
        let cars_data_ref =
            db_ref_struct(variants_dt, "AITrackVariantsCarsData", &entry.variant_name);
        let var_row = variants_dt
            .row_mut(&entry.variant_name)
            .with_context(|| format!("DT_TracksVariants row '{}' missing", entry.variant_name))?;
        var_row.fields.insert("CarsData".to_string(), cars_data_ref);
    }

    if let (Some(ls_spec), Some(ls_dt)) = (&extras.loading_screen, loading_screen) {
        upsert_loading_screen_row(ls_dt, ls_spec)?;
    }

    Ok(())
}

#[derive(Default)]
struct UpsertedUiTextureRows {
    background: Option<String>,
    card: Option<String>,
    lobby: Option<String>,
}

fn upsert_stage_ui_textures(
    tex_dt: &mut DataTableAsset,
    spec: &StageUiTexturesSpec,
) -> Result<UpsertedUiTextureRows> {
    let mut out = UpsertedUiTextureRows::default();
    if let Some(ref raw) = spec.background_texture_path {
        let (_, row_name) = parse_soft_object_path(raw)?;
        upsert_track_texture_row(tex_dt, &row_name, raw)?;
        out.background = Some(row_name);
    }
    if let Some(ref raw) = spec.card_texture_path {
        let (_, row_name) = parse_soft_object_path(raw)?;
        upsert_track_texture_row(tex_dt, &row_name, raw)?;
        out.card = Some(row_name);
    }
    if let Some(ref raw) = spec.lobby_texture_path {
        let (_, row_name) = parse_soft_object_path(raw)?;
        upsert_track_texture_row(tex_dt, &row_name, raw)?;
        out.lobby = Some(row_name);
    }
    Ok(out)
}

fn resolve_ai_reference(ai_spec: &AiTargetTimesSpec) -> (&str, &str, f64) {
    if let Some(ref ov) = ai_spec.reference_row_override {
        let trimmed = ov.trim();
        if !trimmed.is_empty() {
            return (trimmed, trimmed, 10.0);
        }
    }
    AiSurfaceClass::from_surface_name(&ai_spec.surface).stock_reference()
}

fn lookup_variant_length_km(
    variants_dt: &DataTableAsset,
    ref_variant_row: &str,
    ref_ai_row: &str,
) -> Option<f64> {
    let row = variants_dt.row(ref_variant_row).or_else(|| {
        variants_dt.rows.iter().find(|r| {
            r.fields
                .get("CarsData")
                .and_then(|v| binary_db_ref(variants_dt, v))
                .is_some_and(|(tbl, row)| tbl == "AITrackVariantsCarsData" && row == ref_ai_row)
        })
    })?;
    match row.fields.get("Length") {
        Some(PropertyValue::Float(len)) if len.is_finite() && *len > 0.0 => Some(f64::from(*len)),
        _ => {
            let sum: f64 = match row.fields.get("Sectors") {
                Some(PropertyValue::Array(items)) => items
                    .iter()
                    .filter_map(|item| match item {
                        PropertyValue::Struct { fields, .. } => match fields.get("Length") {
                            Some(PropertyValue::Float(len)) if len.is_finite() && *len > 0.0 => {
                                Some(f64::from(*len))
                            }
                            _ => None,
                        },
                        _ => None,
                    })
                    .sum(),
                _ => 0.0,
            };
            (sum > 0.0).then_some(sum)
        }
    }
}

fn resolve_and_apply_variant_sectors(
    variants_dt: &mut DataTableAsset,
    variant_name: &str,
    total_len_km: f32,
    requested_sectors_km: &[f32],
) -> Result<Vec<f32>> {
    if !total_len_km.is_finite() || total_len_km <= 0.0 {
        bail!("Invalid stage length_km {total_len_km} for variant '{variant_name}'");
    }
    let var_row = variants_dt
        .row_mut(variant_name)
        .with_context(|| format!("DT_TracksVariants row '{variant_name}' missing"))?;
    let existing = match var_row.fields.get("Sectors") {
        Some(PropertyValue::Array(items)) => items.clone(),
        _ => Vec::new(),
    };
    let template_sector = existing.first().cloned();

    let resolved: Vec<f32> = if !requested_sectors_km.is_empty() {
        for &len in requested_sectors_km {
            if !len.is_finite() || len <= 0.0 {
                bail!("Invalid sector length {len} km for variant '{variant_name}'");
            }
        }
        requested_sectors_km.to_vec()
    } else if !existing.is_empty() {
        let orig_lens: Vec<f32> = existing
            .iter()
            .map(|item| match item {
                PropertyValue::Struct { fields, .. } => match fields.get("Length") {
                    Some(PropertyValue::Float(len)) if len.is_finite() && *len > 0.0 => *len,
                    _ => 0.0,
                },
                _ => 0.0,
            })
            .collect();
        let orig_sum: f32 = orig_lens.iter().sum();
        if orig_sum > 0.0 {
            orig_lens
                .into_iter()
                .map(|l| (l / orig_sum) * total_len_km)
                .collect()
        } else {
            let each = total_len_km / existing.len() as f32;
            vec![each; existing.len()]
        }
    } else {
        vec![total_len_km / 3.0; 3]
    };

    let mut new_sectors = Vec::with_capacity(resolved.len());
    for (idx, &sec_km) in resolved.iter().enumerate() {
        let mut elem = existing
            .get(idx)
            .cloned()
            .or_else(|| template_sector.clone())
            .unwrap_or_else(|| PropertyValue::Struct {
                struct_type: "TrackVariantSectorData".to_string(),
                fields: BTreeMap::new(),
            });
        if let PropertyValue::Struct { fields, .. } = &mut elem {
            fields.insert("Length".to_string(), PropertyValue::Float(sec_km));
        }
        new_sectors.push(elem);
    }
    var_row
        .fields
        .insert("Sectors".to_string(), PropertyValue::Array(new_sectors));
    Ok(resolved)
}

/// Compute and upsert a `DBTrackVariantCarsData` row in `DT_AITrackVariantsCarsData`,
/// scaling every car's stock reference total time (`ticks / ref_total_km`) by each actual
/// sector's km length and preserving exact 100ns `Timespan` tick encoding.
pub fn upsert_ai_track_variant_row(
    ai_dt: &mut DataTableAsset,
    variant_name: &str,
    reference_row_name: &str,
    ref_total_km: f64,
    sector_lengths_km: &[f32],
    pace_multiplier: f32,
) -> Result<()> {
    if ai_dt.row_struct_name != "DBTrackVariantCarsData" {
        bail!(
            "Expected DBTrackVariantCarsData DataTable, got '{}'",
            ai_dt.row_struct_name
        );
    }
    if !ref_total_km.is_finite() || ref_total_km <= 0.0 {
        bail!("Invalid AI reference length {ref_total_km} km for '{reference_row_name}'");
    }
    if sector_lengths_km.is_empty() {
        bail!("sector_lengths_km must not be empty for variant '{variant_name}'");
    }
    if !pace_multiplier.is_finite() || pace_multiplier <= 0.0 {
        bail!("Invalid AI pace_multiplier {pace_multiplier}");
    }
    let clamped_mult = f64::from(pace_multiplier.clamp(0.75, 1.50));

    let ref_entries = {
        let ref_row = ai_dt.row(reference_row_name).with_context(|| {
            format!("DT_AITrackVariantsCarsData reference row '{reference_row_name}' not found")
        })?;
        let Some(PropertyValue::Map(entries)) = ref_row.fields.get("Cars") else {
            bail!("DT_AITrackVariantsCarsData row '{reference_row_name}' missing Cars map");
        };
        let mut parsed = Vec::with_capacity(entries.len());
        for (car_key, car_val) in entries {
            let (_, car_name_ref) = binary_db_ref(ai_dt, car_key)
                .with_context(|| format!("Malformed car DBReference in '{reference_row_name}'"))?;
            let car_name = car_name_ref.to_string();
            let PropertyValue::Struct { fields, .. } = car_val else {
                bail!("Malformed TrackVariantCarData for '{car_name}' in '{reference_row_name}'");
            };
            let Some(PropertyValue::Array(times)) = fields.get("SectorsTimes") else {
                bail!("Missing SectorsTimes for '{car_name}' in '{reference_row_name}'");
            };
            let mut total_ticks = 0i128;
            for t in times {
                match t {
                    PropertyValue::Int64(v) => total_ticks += i128::from(*v),
                    PropertyValue::Zero => {}
                    other => {
                        bail!("Unexpected Timespan value {other:?} for '{car_name}'");
                    }
                }
            }
            if total_ticks <= 0 {
                bail!("Non-positive total AI reference ticks for '{car_name}'");
            }
            parsed.push((car_name, total_ticks));
        }
        parsed
    };

    let mut out_entries = Vec::with_capacity(ref_entries.len());
    for (car_name, total_ticks) in ref_entries {
        let ticks_per_km = (total_ticks as f64 / ref_total_km) * clamped_mult;
        let mut sector_times = Vec::with_capacity(sector_lengths_km.len());
        for &sec_km in sector_lengths_km {
            if !sec_km.is_finite() || sec_km <= 0.0 {
                bail!("Invalid sector length {sec_km} km for '{variant_name}'");
            }
            let ticks_f = (ticks_per_km * f64::from(sec_km)).round();
            if !ticks_f.is_finite() || ticks_f < 1.0 || ticks_f > i64::MAX as f64 {
                bail!("Implausible AI sector ticks {ticks_f} for car '{car_name}'");
            }
            sector_times.push(PropertyValue::Int64(ticks_f as i64));
        }
        let car_key = db_ref_struct(ai_dt, "Cars", &car_name);
        let mut car_fields = BTreeMap::new();
        car_fields.insert(
            "SectorsTimes".to_string(),
            PropertyValue::Array(sector_times),
        );
        let car_val = PropertyValue::Struct {
            struct_type: "TrackVariantCarData".to_string(),
            fields: car_fields,
        };
        out_entries.push((car_key, car_val));
    }

    let mut row_fields = BTreeMap::new();
    row_fields.insert("Cars".to_string(), PropertyValue::Map(out_entries));
    ai_dt.upsert_row(DataTableRow::new(variant_name, row_fields));
    Ok(())
}

fn upsert_level_row(dt: &mut DataTableAsset, entry: &BinaryStageMenuEntry) -> Result<()> {
    let mut row = dt
        .rows
        .first()
        .cloned()
        .context("DT_Levels has no template rows")?;
    let pkg_idx = dt.ensure_name(&format!("/Game/Levels/{}", entry.stage_name));
    let asset_idx = dt.ensure_name(&entry.stage_name);
    row.row_name.clone_from(&entry.stage_name);
    row.row_name_number = 0;
    row.fields.insert(
        "Value".to_string(),
        PropertyValue::SoftObject {
            package_name: (pkg_idx, 0),
            asset_name: (asset_idx, 0),
            sub_path: String::new(),
        },
    );
    dt.upsert_row(row);
    Ok(())
}

fn canonical_surface_row(surface: &str) -> &'static str {
    match AiSurfaceClass::from_surface_name(surface) {
        AiSurfaceClass::Tarmac => "Tarmac",
        AiSurfaceClass::Gravel => "Gravel",
        AiSurfaceClass::Snow => "Snow",
    }
}

fn canonical_weather_distribution_row(weather: &str) -> &'static str {
    match weather.trim().to_ascii_lowercase().as_str() {
        "montecarlo" | "monte_carlo" | "monte carlo" => "Montecarlo",
        "alsace" => "Alsace",
        "greece" => "Greece",
        "livigno" => "Livigno",
        "sweden" => "Sweden",
        _ => "Wales",
    }
}

fn canonical_weather_config_row(weather: &str) -> &'static str {
    match weather.trim().to_ascii_lowercase().as_str() {
        "montecarlo" | "monte_carlo" | "monte carlo" => "MonteCarlo",
        "alsace" => "Alsace",
        "greece" => "Greece",
        "livigno" => "Livigno",
        "sweden" => "Sweden",
        _ => "Wales",
    }
}

fn upsert_db_texture_row(
    dt: &mut DataTableAsset,
    row_name: &str,
    texture_path: &str,
) -> Result<()> {
    let (_, tex_val) = soft_object_value(dt, texture_path)?;
    let mut fields = BTreeMap::new();
    fields.insert("Value".to_string(), tex_val);
    dt.upsert_row(DataTableRow::new(row_name, fields));
    Ok(())
}

fn is_generic_location_logo_path(raw: &str) -> bool {
    parse_soft_object_path(raw)
        .is_ok_and(|(pkg, _)| pkg.eq_ignore_ascii_case(STOCK_GENERIC_LOCATION_LOGO_PATH))
}

fn existing_location_logo_is_generic(dt: &DataTableAsset, row: &DataTableRow) -> bool {
    matches!(
        row.fields.get("Value"),
        Some(PropertyValue::SoftObject {
            package_name: (pkg_idx, _),
            ..
        }) if dt
            .name_at(*pkg_idx)
            .is_some_and(|pkg| pkg.eq_ignore_ascii_case(STOCK_GENERIC_LOCATION_LOGO_PATH))
    )
}

fn should_upsert_location_logo(dt: &DataTableAsset, row_name: &str, incoming_path: &str) -> bool {
    match dt.row(row_name) {
        None => true,
        Some(existing) => {
            existing_location_logo_is_generic(dt, existing)
                && !is_generic_location_logo_path(incoming_path)
        }
    }
}

fn ensure_custom_location_rows(
    tables: &mut BinaryMenuTables,
    entry: &BinaryStageMenuEntry,
    loc_spec: &StageLocationSpec,
) -> Result<()> {
    let logo_dt = find_binary_table_mut(tables, "DT_TracksLocationsLogos")?;
    if should_upsert_location_logo(logo_dt, &entry.location_row, &loc_spec.logo_texture_path) {
        upsert_db_texture_row(logo_dt, &entry.location_row, &loc_spec.logo_texture_path)?;
    }
    let bkg_dt = find_binary_table_mut(tables, "DT_TracksLocationsBackgrounds")?;
    if bkg_dt.row(&entry.location_row).is_none() {
        upsert_db_texture_row(
            bkg_dt,
            &entry.location_row,
            &loc_spec.background_texture_path,
        )?;
    }
    let loc_dt = find_binary_table_mut(tables, "DT_TracksLocations")?;
    if loc_dt.row(&entry.location_row).is_some() {
        return Ok(());
    }
    let mut row = loc_dt
        .row("Wales")
        .or_else(|| loc_dt.rows.first())
        .cloned()
        .context("DT_TracksLocations has no template rows")?;
    row.row_name.clone_from(&entry.location_row);
    row.row_name_number = 0;
    row.fields
        .insert("Name".to_string(), invariant_text(&loc_spec.display_name));
    row.fields.insert(
        "HistoryAndTrivia".to_string(),
        invariant_text("Stages imported from WRC Generations."),
    );
    let country_ref = db_ref_struct(loc_dt, "Countries", &loc_spec.country_row);
    let disc_ref = db_ref_struct(loc_dt, "Disciplines", "Rally");
    let def_var_ref = db_ref_struct(loc_dt, "TracksVariants", &entry.variant_name);
    let logo_ref = db_ref_struct(loc_dt, "TracksLocationsLogos", &entry.location_row);
    let bkg_ref = db_ref_struct(loc_dt, "TracksLocationsBackgrounds", &entry.location_row);
    let diff_range_ref = db_ref_struct(loc_dt, "TracksDifficultiesRanges", "Medium");
    let surf_ref = db_ref_struct(
        loc_dt,
        "SurfaceTypes",
        canonical_surface_row(&loc_spec.surface),
    );
    let mut diff_fields = BTreeMap::new();
    diff_fields.insert("Range".to_string(), diff_range_ref);
    diff_fields.insert("Value".to_string(), PropertyValue::Int32(6));
    let mut surf_fields = BTreeMap::new();
    surf_fields.insert("Percentage".to_string(), PropertyValue::Float(1.0));
    surf_fields.insert("SurfaceType".to_string(), surf_ref);
    row.fields.insert("Country".to_string(), country_ref);
    row.fields.insert("Discipline".to_string(), disc_ref);
    row.fields.insert("DefaultVariant".to_string(), def_var_ref);
    row.fields.insert("Logo".to_string(), logo_ref);
    row.fields.insert("BackgroundImage".to_string(), bkg_ref);
    row.fields.insert(
        "DifficultyLevelData".to_string(),
        PropertyValue::Struct {
            struct_type: "DifficultyLevelData".to_string(),
            fields: diff_fields,
        },
    );
    row.fields.insert(
        "SurfaceTypesData".to_string(),
        PropertyValue::Array(vec![PropertyValue::Struct {
            struct_type: "SurfaceTypeData".to_string(),
            fields: surf_fields,
        }]),
    );
    row.fields
        .insert("Tracks".to_string(), PropertyValue::Array(Vec::new()));
    loc_dt.upsert_row(row);
    Ok(())
}

fn upsert_track_row(
    dt: &mut DataTableAsset,
    entry: &BinaryStageMenuEntry,
    background_tex_row: Option<&str>,
    track_metadata: Option<&StageTrackMetadataSpec>,
) -> Result<()> {
    let mut row = dt
        .row(&entry.template_track_row)
        .cloned()
        .with_context(|| {
            format!(
                "DT_Tracks template row '{}' not found",
                entry.template_track_row
            )
        })?;
    row.row_name.clone_from(&entry.stage_name);
    row.row_name_number = 0;
    row.fields
        .insert("Name".to_string(), invariant_text(&entry.display_name));
    let asset_ref = db_ref_struct(dt, "Levels", &entry.stage_name);
    let loc_ref = db_ref_struct(dt, "TracksLocations", &entry.location_row);
    let var_ref = db_ref_struct(dt, "TracksVariants", &entry.variant_name);
    row.fields.insert("Asset".to_string(), asset_ref);
    row.fields.insert("Location".to_string(), loc_ref);
    row.fields
        .insert("Variants".to_string(), PropertyValue::Array(vec![var_ref]));
    if let Some(bg_row) = background_tex_row {
        let track_img_ref = db_ref_struct(dt, "TracksTextures", bg_row);
        let lobby_img_ref = db_ref_struct(dt, "TracksTextures", bg_row);
        row.fields.insert("TrackImage".to_string(), track_img_ref);
        row.fields
            .insert("LobbyTrackImage".to_string(), lobby_img_ref);
    }
    if let Some(meta) = track_metadata {
        if let Some(ref weather) = meta.weather_row {
            let weather_ref = db_ref_struct(
                dt,
                "WeatherTypesDistributions",
                canonical_weather_distribution_row(weather),
            );
            row.fields
                .insert("WeatherTypesDistribution".to_string(), weather_ref);
        }
        if let Some(temp_c) = meta.air_temperature_c
            && temp_c.is_finite()
        {
            row.fields.insert(
                "OptimalAirTemperature".to_string(),
                PropertyValue::Float(temp_c),
            );
        }
    }
    dt.upsert_row(row);
    Ok(())
}

fn upsert_variant_row(
    dt: &mut DataTableAsset,
    entry: &BinaryStageMenuEntry,
    card_tex_row: Option<&str>,
    lobby_tex_row: Option<&str>,
    track_metadata: Option<&StageTrackMetadataSpec>,
) -> Result<()> {
    let clean_data_layers = dt
        .row("WrcgDePanzerplatteFull")
        .and_then(|r| r.fields.get("DataLayers"))
        .cloned();
    let mut row = dt
        .row(&entry.template_variant_row)
        .cloned()
        .with_context(|| {
            format!(
                "DT_TracksVariants template row '{}' not found",
                entry.template_variant_row
            )
        })?;
    row.row_name.clone_from(&entry.variant_name);
    row.row_name_number = 0;
    row.fields
        .insert("Name".to_string(), invariant_text("Full"));
    row.fields
        .insert("StageName".to_string(), invariant_text(&entry.display_name));
    let track_ref = db_ref_struct(dt, "Tracks", &entry.stage_name);
    row.fields.insert("Track".to_string(), track_ref);
    row.fields
        .insert("Length".to_string(), PropertyValue::Float(entry.length_km));
    if let Some(card_row) = card_tex_row {
        let card_ref = db_ref_struct(dt, "TracksTextures", card_row);
        row.fields.insert("VariantImage".to_string(), card_ref);
    }
    if let Some(lobby_row) = lobby_tex_row {
        let lobby_ref = db_ref_struct(dt, "TracksTextures", lobby_row);
        row.fields
            .insert("LobbyVariantImage".to_string(), lobby_ref);
    }
    if let Some(meta) = track_metadata {
        apply_variant_metadata(dt, &mut row, meta);
    }
    if let Some(dl) = clean_data_layers {
        row.fields.insert("DataLayers".to_string(), dl);
    }
    dt.upsert_row(row);
    Ok(())
}

fn apply_variant_metadata(
    dt: &mut DataTableAsset,
    row: &mut DataTableRow,
    meta: &StageTrackMetadataSpec,
) {
    if let Some(ref surface) = meta.surface {
        let surf_name = canonical_surface_row(surface);
        let surface_class = AiSurfaceClass::from_surface_name(surface);
        let tire_name = match surface_class {
            AiSurfaceClass::Tarmac => "TarmacSnow",
            AiSurfaceClass::Gravel => "GravelOnly",
            AiSurfaceClass::Snow => "FullSnow",
        };
        // Stock ACR snow stages map CarSetupDefaultSurfaceType to "Gravel" because "Snow" is
        // absent from CarSetupVariantsSurface (leaving UCarSetup* null and crashing on Start Stage).
        let setup_surf_name = match surface_class {
            AiSurfaceClass::Snow => "Gravel",
            AiSurfaceClass::Tarmac | AiSurfaceClass::Gravel => surf_name,
        };
        let setup_ref = db_ref_struct(dt, "SurfaceTypes", setup_surf_name);
        let map_key_ref = db_ref_struct(dt, "SurfaceTypes", surf_name);
        let tire_ref = db_ref_struct(dt, "TireCompoundsSets", tire_name);
        row.fields
            .insert("CarSetupDefaultSurfaceType".to_string(), setup_ref);
        row.fields.insert(
            "SurfaceTypes".to_string(),
            PropertyValue::Map(vec![(map_key_ref, PropertyValue::Float(100.0))]),
        );
        row.fields.insert("TireCompounds".to_string(), tire_ref);
        let sector_surf_ref = db_ref_struct(dt, "SurfaceTypes", surf_name);
        if let Some(PropertyValue::Array(sectors)) = row.fields.get_mut("Sectors") {
            for sec in sectors {
                if let PropertyValue::Struct { fields, .. } = sec {
                    fields.insert("SurfaceType".to_string(), sector_surf_ref.clone());
                }
            }
        }
    }
    if let Some(ref weather) = meta.weather_row {
        let weather_ref = db_ref_struct(
            dt,
            "WeatherTrackConfigs",
            canonical_weather_config_row(weather),
        );
        row.fields.insert("WeatherConfig".to_string(), weather_ref);
    }
    if let Some(width_m) = meta.road_width_m
        && width_m.is_finite()
        && width_m > 0.0
    {
        row.fields.insert(
            "AverageRoadWidness".to_string(),
            PropertyValue::Float(width_m),
        );
    }
    if let Some([lat, lon]) = meta.start_lat_lon
        && lat.is_finite()
        && lon.is_finite()
    {
        let mut geo = BTreeMap::new();
        geo.insert(
            "Latitude".to_string(),
            PropertyValue::Int64((lat * 360_000.0).round() as i64),
        );
        geo.insert(
            "Longitude".to_string(),
            PropertyValue::Int64((lon * 360_000.0).round() as i64),
        );
        row.fields.insert(
            "StartLocation".to_string(),
            PropertyValue::Struct {
                struct_type: "GeoCoordinates".to_string(),
                fields: geo,
            },
        );
    }
}

fn attach_location_track(dt: &mut DataTableAsset, entry: &BinaryStageMenuEntry) -> Result<()> {
    // Ensure the target location exists before stripping any stale reference from other locations.
    if dt.row(&entry.location_row).is_none() {
        bail!("DT_TracksLocations row '{}' not found", entry.location_row);
    }
    let target_row_idx = dt.ensure_name(&entry.stage_name);
    let tracks_tbl_idx = dt.ensure_name("Tracks");
    for loc_row in &mut dt.rows {
        if loc_row.row_name == entry.location_row {
            continue;
        }
        let Some(PropertyValue::Array(items)) = loc_row.fields.get_mut("Tracks") else {
            continue;
        };
        items.retain(|item| {
            !matches!(
                item,
                PropertyValue::Struct { struct_type, fields }
                    if struct_type == "DBReference"
                        && matches!(fields.get("Table"), Some(PropertyValue::Name { index, .. }) if *index == tracks_tbl_idx)
                        && matches!(fields.get("Row"), Some(PropertyValue::Name { index, .. }) if *index == target_row_idx)
            )
        });
    }
    let track_ref = db_ref_struct(dt, "Tracks", &entry.stage_name);
    let loc_row = dt
        .row_mut(&entry.location_row)
        .with_context(|| format!("DT_TracksLocations row '{}' not found", entry.location_row))?;
    let tracks = loc_row
        .fields
        .entry("Tracks".to_string())
        .or_insert_with(|| PropertyValue::Array(Vec::new()));
    if let PropertyValue::Array(items) = tracks {
        let already_present = items.iter().any(|item| {
            matches!(
                item,
                PropertyValue::Struct { fields, .. }
                    if matches!(
                        fields.get("Row"),
                        Some(PropertyValue::Name { index, .. }) if *index == target_row_idx
                    )
            )
        });
        if !already_present {
            items.push(track_ref);
        }
    }
    Ok(())
}

/// Validate strict relational integrity and in-bounds `FName` indices across all binary menu
/// `DataTable`s (and optional `DT_LoadingScreen`) for a registered stage.
pub fn verify_binary_menu_integrity(
    tables: &BinaryMenuTables,
    loading_screen: Option<&DataTableAsset>,
    stage_name: &str,
    variant_name: &str,
    expected_location: &str,
    expected_donor_data_layers: Option<&PropertyValue>,
) -> Result<()> {
    for (rel, dt) in tables {
        verify_table_fnames_in_bounds(dt, rel)?;
    }
    if let Some(ls) = loading_screen {
        verify_table_fnames_in_bounds(ls, LOADING_SCREEN_TABLE_STEM)?;
    }

    let loc_dt = find_binary_table(tables, "DT_TracksLocations")
        .context("Missing DT_TracksLocations table")?;
    let tracks_dt = find_binary_table(tables, "DT_Tracks").context("Missing DT_Tracks table")?;
    let vars_dt = find_binary_table(tables, "DT_TracksVariants")
        .context("Missing DT_TracksVariants table")?;
    let levels_dt = find_binary_table(tables, "DT_Levels").context("Missing DT_Levels table")?;
    let tex_dt = find_binary_table(tables, "DT_TracksTextures")
        .context("Missing DT_TracksTextures table")?;
    let logos_dt = find_binary_table(tables, "DT_TracksLocationsLogos")
        .context("Missing DT_TracksLocationsLogos table")?;
    let bkgs_dt = find_binary_table(tables, "DT_TracksLocationsBackgrounds")
        .context("Missing DT_TracksLocationsBackgrounds table")?;
    let ai_dt = find_binary_table(tables, AI_TRACK_VARIANTS_CARS_DATA_STEM)
        .context("Missing DT_AITrackVariantsCarsData table")?;

    verify_location_links(
        loc_dt,
        logos_dt,
        bkgs_dt,
        vars_dt,
        stage_name,
        expected_location,
    )?;
    verify_track_links(
        tracks_dt,
        levels_dt,
        tex_dt,
        stage_name,
        variant_name,
        expected_location,
    )?;
    verify_variant_links(
        vars_dt,
        ai_dt,
        tex_dt,
        stage_name,
        variant_name,
        expected_donor_data_layers,
    )?;
    if let Some(ls) = loading_screen {
        verify_loading_screen_row(ls, stage_name)?;
    }
    Ok(())
}

fn verify_location_links(
    loc_dt: &DataTableAsset,
    logos_dt: &DataTableAsset,
    bkgs_dt: &DataTableAsset,
    vars_dt: &DataTableAsset,
    stage_name: &str,
    expected_location: &str,
) -> Result<()> {
    let loc_row = loc_dt
        .row(expected_location)
        .with_context(|| format!("DT_TracksLocations missing row '{expected_location}'"))?;
    let has_track = matches!(
        loc_row.fields.get("Tracks"),
        Some(PropertyValue::Array(items))
            if items.iter().any(|item| binary_db_ref(loc_dt, item) == Some(("Tracks", stage_name)))
    );
    if !has_track {
        bail!("DT_TracksLocations['{expected_location}'].Tracks does not contain '{stage_name}'");
    }
    for other in &loc_dt.rows {
        if other.row_name == expected_location {
            continue;
        }
        let stale = matches!(
            other.fields.get("Tracks"),
            Some(PropertyValue::Array(items))
                if items.iter().any(|item| binary_db_ref(loc_dt, item) == Some(("Tracks", stage_name)))
        );
        if stale {
            bail!(
                "DT_TracksLocations['{}'].Tracks contains stale duplicate ref to '{stage_name}'",
                other.row_name
            );
        }
    }
    let Some(("TracksLocationsLogos", logo_row)) = loc_row
        .fields
        .get("Logo")
        .and_then(|v| binary_db_ref(loc_dt, v))
    else {
        bail!("DT_TracksLocations['{expected_location}'].Logo missing/invalid DBReference");
    };
    if logos_dt.row(logo_row).is_none() {
        bail!("DT_TracksLocationsLogos missing row '{logo_row}' for '{expected_location}'");
    }
    let Some(("TracksLocationsBackgrounds", bkg_row)) = loc_row
        .fields
        .get("BackgroundImage")
        .and_then(|v| binary_db_ref(loc_dt, v))
    else {
        bail!("DT_TracksLocations['{expected_location}'].BackgroundImage missing/invalid");
    };
    if bkgs_dt.row(bkg_row).is_none() {
        bail!("DT_TracksLocationsBackgrounds missing row '{bkg_row}' for '{expected_location}'");
    }
    let Some(("TracksVariants", def_var)) = loc_row
        .fields
        .get("DefaultVariant")
        .and_then(|v| binary_db_ref(loc_dt, v))
    else {
        bail!("DT_TracksLocations['{expected_location}'].DefaultVariant missing/invalid");
    };
    if vars_dt.row(def_var).is_none() {
        bail!(
            "DT_TracksLocations['{expected_location}'].DefaultVariant '{def_var}' missing in DT_TracksVariants"
        );
    }
    Ok(())
}

fn verify_track_links(
    tracks_dt: &DataTableAsset,
    levels_dt: &DataTableAsset,
    tex_dt: &DataTableAsset,
    stage_name: &str,
    variant_name: &str,
    expected_location: &str,
) -> Result<()> {
    let track_row = tracks_dt
        .row(stage_name)
        .with_context(|| format!("DT_Tracks missing row '{stage_name}'"))?;
    if track_row
        .fields
        .get("Location")
        .and_then(|v| binary_db_ref(tracks_dt, v))
        != Some(("TracksLocations", expected_location))
    {
        bail!("DT_Tracks['{stage_name}'].Location != '{expected_location}'");
    }
    let Some(("Levels", lvl_row)) = track_row
        .fields
        .get("Asset")
        .and_then(|v| binary_db_ref(tracks_dt, v))
    else {
        bail!("DT_Tracks['{stage_name}'].Asset missing/invalid DBReference");
    };
    if levels_dt.row(lvl_row).is_none() {
        bail!("DT_Levels missing row '{lvl_row}' referenced by DT_Tracks['{stage_name}']");
    }
    let has_var = matches!(
        track_row.fields.get("Variants"),
        Some(PropertyValue::Array(items))
            if items.iter().any(|item| binary_db_ref(tracks_dt, item) == Some(("TracksVariants", variant_name)))
    );
    if !has_var {
        bail!("DT_Tracks['{stage_name}'].Variants does not contain '{variant_name}'");
    }
    for img_field in ["TrackImage", "LobbyTrackImage"] {
        let Some(("TracksTextures", tex_row)) = track_row
            .fields
            .get(img_field)
            .and_then(|v| binary_db_ref(tracks_dt, v))
        else {
            bail!("DT_Tracks['{stage_name}'].{img_field} missing/invalid DBReference");
        };
        if tex_dt.row(tex_row).is_none() {
            bail!(
                "DT_TracksTextures missing row '{tex_row}' for DT_Tracks['{stage_name}'].{img_field}"
            );
        }
    }
    Ok(())
}

fn verify_variant_links(
    vars_dt: &DataTableAsset,
    ai_dt: &DataTableAsset,
    tex_dt: &DataTableAsset,
    stage_name: &str,
    variant_name: &str,
    expected_donor_data_layers: Option<&PropertyValue>,
) -> Result<()> {
    let var_row = vars_dt
        .row(variant_name)
        .with_context(|| format!("DT_TracksVariants missing row '{variant_name}'"))?;
    if var_row
        .fields
        .get("Track")
        .and_then(|v| binary_db_ref(vars_dt, v))
        != Some(("Tracks", stage_name))
    {
        bail!("DT_TracksVariants['{variant_name}'].Track != '{stage_name}'");
    }
    let Some(("AITrackVariantsCarsData", ai_row)) = var_row
        .fields
        .get("CarsData")
        .and_then(|v| binary_db_ref(vars_dt, v))
    else {
        bail!("DT_TracksVariants['{variant_name}'].CarsData missing/invalid DBReference");
    };
    if ai_dt.row(ai_row).is_none() {
        bail!("DT_AITrackVariantsCarsData missing row '{ai_row}' for '{variant_name}'");
    }
    for img_field in ["VariantImage", "LobbyVariantImage"] {
        let Some(("TracksTextures", tex_row)) = var_row
            .fields
            .get(img_field)
            .and_then(|v| binary_db_ref(vars_dt, v))
        else {
            bail!("DT_TracksVariants['{variant_name}'].{img_field} missing/invalid DBReference");
        };
        if tex_dt.row(tex_row).is_none() {
            bail!(
                "DT_TracksTextures missing row '{tex_row}' for DT_TracksVariants['{variant_name}'].{img_field}"
            );
        }
    }
    if let Some(expected_dl) = expected_donor_data_layers {
        let got_dl = var_row.fields.get("DataLayers");
        if got_dl != Some(expected_dl) {
            bail!("DT_TracksVariants['{variant_name}'].DataLayers does not match donor spine");
        }
    }
    Ok(())
}

fn verify_loading_screen_row(ls_dt: &DataTableAsset, stage_name: &str) -> Result<()> {
    let row = ls_dt
        .row(stage_name)
        .with_context(|| format!("DT_LoadingScreen missing row '{stage_name}'"))?;
    let Some(PropertyValue::SoftObject {
        package_name: (pkg_idx, _),
        asset_name: (asset_idx, _),
        ..
    }) = row.fields.get("LoadingScreenTexture")
    else {
        bail!("DT_LoadingScreen['{stage_name}'].LoadingScreenTexture missing SoftObject");
    };
    let pkg = ls_dt
        .name_at(*pkg_idx)
        .context("DT_LoadingScreen package FName OOB")?;
    let asset = ls_dt
        .name_at(*asset_idx)
        .context("DT_LoadingScreen asset FName OOB")?;
    if !pkg.starts_with('/') || asset.is_empty() || asset == "None" {
        bail!("DT_LoadingScreen['{stage_name}'] invalid SoftObjectPath '{pkg}.{asset}'");
    }
    Ok(())
}

fn verify_table_fnames_in_bounds(dt: &DataTableAsset, label: &str) -> Result<()> {
    for row in &dt.rows {
        for (field, val) in &row.fields {
            check_value_fnames_in_bounds(dt, val, &format!("{label}::{}::{field}", row.row_name))?;
        }
    }
    Ok(())
}

fn check_value_fnames_in_bounds(dt: &DataTableAsset, val: &PropertyValue, ctx: &str) -> Result<()> {
    match val {
        PropertyValue::Name { index, .. } => {
            if dt.name_at(*index).is_none() {
                bail!("{ctx}: dangling FName index {index}");
            }
        }
        PropertyValue::SoftObject {
            package_name: (p, _),
            asset_name: (a, _),
            ..
        } => {
            if dt.name_at(*p).is_none() || dt.name_at(*a).is_none() {
                bail!("{ctx}: dangling SoftObject FName ({p}, {a})");
            }
        }
        PropertyValue::Text {
            history:
                TextHistory::StringTableEntry {
                    table_id: (t, _), ..
                },
            ..
        } => {
            if dt.name_at(*t).is_none() {
                bail!("{ctx}: dangling StringTable FName {t}");
            }
        }
        PropertyValue::GameplayTagContainer(tags) => {
            for &(idx, _) in tags {
                if dt.name_at(idx).is_none() {
                    bail!("{ctx}: dangling GameplayTag FName {idx}");
                }
            }
        }
        PropertyValue::Optional(Some(inner)) => check_value_fnames_in_bounds(dt, inner, ctx)?,
        PropertyValue::Struct { fields, .. } => {
            for (k, v) in fields {
                check_value_fnames_in_bounds(dt, v, &format!("{ctx}.{k}"))?;
            }
        }
        PropertyValue::Array(items) => {
            for (i, v) in items.iter().enumerate() {
                check_value_fnames_in_bounds(dt, v, &format!("{ctx}[{i}]"))?;
            }
        }
        PropertyValue::Map(entries) => {
            for (i, (k, v)) in entries.iter().enumerate() {
                check_value_fnames_in_bounds(dt, k, &format!("{ctx}<key {i}>"))?;
                check_value_fnames_in_bounds(dt, v, &format!("{ctx}<val {i}>"))?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// All 8 `Data/Database/Main` ACR menu `DataTable` stems (7 TrackSelection/Common + AI car times).
/// (`DT_LoadingScreen` lives separately under `Data/UI/Datatable/` — see [`LOADING_SCREEN_REL_DATA_PATH`].)
pub const MENU_TABLE_STEMS: [&str; 8] = [
    "DT_Levels",
    "DT_Tracks",
    "DT_TracksVariants",
    "DT_TracksLocations",
    "DT_TracksLocationsLogos",
    "DT_TracksLocationsBackgrounds",
    "DT_TracksTextures",
    "DT_AITrackVariantsCarsData",
];

fn empty_ownership_sets(track: &str) -> BTreeMap<String, BTreeSet<String>> {
    let mut record: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for key in [
        "DT_Tracks",
        "DT_TracksVariants",
        "DT_Levels",
        "DT_TracksTextures",
        AI_TRACK_VARIANTS_CARS_DATA_STEM,
        LOADING_SCREEN_TABLE_STEM,
        "locations",
    ] {
        record.insert(key.to_string(), BTreeSet::new());
    }
    record
        .entry("DT_Tracks".to_string())
        .or_default()
        .insert(track.to_string());
    record
}

/// Compute exact collision-free ownership across binary menu `DataTable`s and optional
/// `DT_LoadingScreen` without claiming unrelated stock reference rows or prefix collisions.
#[must_use]
pub fn binary_ownership(
    tables: &BinaryMenuTables,
    loading_screen: Option<&DataTableAsset>,
    track: &str,
) -> TrackOwnership {
    let mut record = empty_ownership_sets(track);
    let owned_variants = collect_binary_track_and_variant_links(tables, track, &mut record);
    collect_binary_auxiliary_ownership(tables, loading_screen, track, &owned_variants, &mut record);
    record
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect()
}

fn collect_binary_track_and_variant_links(
    tables: &BinaryMenuTables,
    track: &str,
    record: &mut BTreeMap<String, BTreeSet<String>>,
) -> BTreeSet<String> {
    let mut owned_variants = BTreeSet::new();
    if let Some(tracks_dt) = find_binary_table(tables, "DT_Tracks")
        && let Some(row) = tracks_dt.row(track)
    {
        if let Some(PropertyValue::Array(vars)) = row.fields.get("Variants") {
            for v in vars {
                if let Some(("TracksVariants", name)) = binary_db_ref(tracks_dt, v) {
                    owned_variants.insert(name.to_string());
                }
            }
        }
        if let Some(val) = row.fields.get("Location")
            && let Some(("TracksLocations", loc)) = binary_db_ref(tracks_dt, val)
        {
            record
                .entry("locations".to_string())
                .or_default()
                .insert(loc.to_string());
        }
        if let Some(val) = row.fields.get("Asset")
            && let Some(("Levels", lvl)) = binary_db_ref(tracks_dt, val)
            && matches_track_or_prefix(lvl, track)
        {
            record
                .entry("DT_Levels".to_string())
                .or_default()
                .insert(lvl.to_string());
        }
    }

    if let Some(vars_dt) = find_binary_table(tables, "DT_TracksVariants") {
        for row in &vars_dt.rows {
            let owned_by_link = row
                .fields
                .get("Track")
                .and_then(|v| binary_db_ref(vars_dt, v))
                .is_some_and(|(tbl, trk)| tbl == "Tracks" && trk == track);
            if owned_by_link || matches_track_or_prefix(&row.row_name, track) {
                owned_variants.insert(row.row_name.clone());
            }
        }
        for row in &vars_dt.rows {
            if !owned_variants.contains(&row.row_name) {
                continue;
            }
            if let Some(val) = row.fields.get("CarsData")
                && let Some(("AITrackVariantsCarsData", ai_row)) = binary_db_ref(vars_dt, val)
                && (matches_track_or_prefix(ai_row, track) || owned_variants.contains(ai_row))
            {
                record
                    .entry(AI_TRACK_VARIANTS_CARS_DATA_STEM.to_string())
                    .or_default()
                    .insert(ai_row.to_string());
            }
        }
    }
    record
        .entry("DT_TracksVariants".to_string())
        .or_default()
        .extend(owned_variants.iter().cloned());
    owned_variants
}

fn collect_binary_auxiliary_ownership(
    tables: &BinaryMenuTables,
    loading_screen: Option<&DataTableAsset>,
    track: &str,
    owned_variants: &BTreeSet<String>,
    record: &mut BTreeMap<String, BTreeSet<String>>,
) {
    if let Some(levels_dt) = find_binary_table(tables, "DT_Levels") {
        for row in &levels_dt.rows {
            if matches_track_or_prefix(&row.row_name, track) {
                record
                    .entry("DT_Levels".to_string())
                    .or_default()
                    .insert(row.row_name.clone());
            }
        }
    }
    if let Some(tex_dt) = find_binary_table(tables, "DT_TracksTextures") {
        for row in &tex_dt.rows {
            let matches_stage = matches_track_texture_name(&row.row_name, track)
                || owned_variants
                    .iter()
                    .any(|v| matches_track_texture_name(&row.row_name, v));
            if matches_stage {
                record
                    .entry("DT_TracksTextures".to_string())
                    .or_default()
                    .insert(row.row_name.clone());
            }
        }
    }
    if let Some(ai_dt) = find_binary_table(tables, AI_TRACK_VARIANTS_CARS_DATA_STEM) {
        for row in &ai_dt.rows {
            if matches_track_or_prefix(&row.row_name, track)
                || owned_variants.contains(&row.row_name)
            {
                record
                    .entry(AI_TRACK_VARIANTS_CARS_DATA_STEM.to_string())
                    .or_default()
                    .insert(row.row_name.clone());
            }
        }
    }
    if let Some(ls_dt) = loading_screen {
        for row in &ls_dt.rows {
            let map_name_matches = row
                .fields
                .get("MapName")
                .is_some_and(|v| matches!(v, PropertyValue::Name { index, .. } if ls_dt.name_at(*index) == Some(track)));
            if matches_track_or_prefix(&row.row_name, track) || map_name_matches {
                record
                    .entry(LOADING_SCREEN_TABLE_STEM.to_string())
                    .or_default()
                    .insert(row.row_name.clone());
            }
        }
    }
}

/// Remove a track's owned rows from binary menu tables and optional `DT_LoadingScreen` using
/// `ledger` while preserving any rows still owned by other tracks in `ledger`.
pub fn remove_owned_binary_stage_rows(
    tables: &mut BinaryMenuTables,
    loading_screen: Option<&mut DataTableAsset>,
    ledger: &mut OwnershipLedger,
    track: &str,
) -> Result<()> {
    let owned = ledger
        .remove(track)
        .unwrap_or_else(|| binary_ownership(tables, loading_screen.as_deref(), track));
    let still_owned_refs: Vec<&TrackOwnership> = ledger.values().collect();
    let still_owned = join_ownership(&still_owned_refs);

    for stem in [
        "DT_Tracks",
        "DT_TracksVariants",
        "DT_Levels",
        "DT_TracksTextures",
        AI_TRACK_VARIANTS_CARS_DATA_STEM,
    ] {
        let Some(rows) = owned.get(stem) else {
            continue;
        };
        let keep: BTreeSet<&str> = still_owned
            .get(stem)
            .into_iter()
            .flatten()
            .map(String::as_str)
            .collect();
        if let Some(key) = tables.keys().find(|k| table_stem(k) == stem).cloned()
            && let Some(dt) = tables.get_mut(&key)
        {
            for r in rows {
                if !keep.contains(r.as_str()) {
                    dt.remove_row(r);
                }
            }
        }
    }

    if let (Some(ls_dt), Some(rows)) = (loading_screen, owned.get(LOADING_SCREEN_TABLE_STEM)) {
        let keep: BTreeSet<&str> = still_owned
            .get(LOADING_SCREEN_TABLE_STEM)
            .into_iter()
            .flatten()
            .map(String::as_str)
            .collect();
        for r in rows {
            if !keep.contains(r.as_str()) {
                ls_dt.remove_row(r);
            }
        }
    }

    if let Some(loc_key) = tables
        .keys()
        .find(|k| table_stem(k) == "DT_TracksLocations")
        .cloned()
        && let Some(loc_dt) = tables.get_mut(&loc_key)
    {
        let names = &loc_dt.header.names;
        for row in &mut loc_dt.rows {
            let Some(PropertyValue::Array(items)) = row.fields.get("Tracks") else {
                continue;
            };
            let filtered: Vec<PropertyValue> = items
                .iter()
                .filter(|item| {
                    !matches!(
                        item,
                        PropertyValue::Struct { struct_type, fields }
                            if struct_type == "DBReference"
                                && matches!(fields.get("Table"), Some(PropertyValue::Name { index, .. }) if *index >= 0 && names.get(*index as usize).map(String::as_str) == Some("Tracks"))
                                && matches!(fields.get("Row"), Some(PropertyValue::Name { index, .. }) if *index >= 0 && names.get(*index as usize).map(String::as_str) == Some(track))
                    )
                })
                .cloned()
                .collect();
            if filtered.len() != items.len() {
                row.fields
                    .insert("Tracks".to_string(), PropertyValue::Array(filtered));
            }
        }
    }
    Ok(())
}

/// Merge managed track registrations from `incoming` into `baseline` while preserving every
/// unmanaged baseline row and returning the updated tables plus merged ownership ledger.
pub fn merge_menu_tables(
    baseline: &MenuTables,
    incoming: &MenuTables,
    active_tracks: &[&str],
    owned: Option<&OwnershipLedger>,
    claimed: &[&str],
) -> Result<(MenuTables, OwnershipLedger)> {
    let active: BTreeSet<String> = active_tracks.iter().map(|s| (*s).to_string()).collect();
    let incoming_tracks = row_map(incoming, "DT_Tracks");
    let missing: Vec<String> = active
        .iter()
        .filter(|t| !incoming_tracks.contains_key(t.as_str()))
        .cloned()
        .collect();
    if !missing.is_empty() {
        bail!(
            "The new menu is missing managed track registrations: {}",
            missing.join(", ")
        );
    }

    let previous = build_previous_ownership(baseline, &active, owned, claimed);
    let current: OwnershipLedger = active
        .iter()
        .map(|track| (track.clone(), ownership(incoming, track)))
        .collect();

    let all_records: Vec<&TrackOwnership> = previous.values().chain(current.values()).collect();
    let all_owned = join_ownership(&all_records);
    let current_records: Vec<&TrackOwnership> = current.values().collect();
    let current_rows = join_ownership(&current_records);
    let active_locations: BTreeSet<String> = current_rows
        .get("locations")
        .into_iter()
        .flatten()
        .cloned()
        .collect();

    let mut ordered_relatives = Vec::new();
    let mut seen_relatives = BTreeSet::new();
    for rel in baseline.keys().chain(incoming.keys()) {
        if seen_relatives.insert(rel.clone()) {
            ordered_relatives.push(rel.clone());
        }
    }

    let mut merged = MenuTables::new();
    for relative in ordered_relatives {
        let table = table_stem(&relative);
        match (baseline.get(&relative), incoming.get(&relative)) {
            (None, Some(upd_asset)) => {
                merged.insert(relative, upd_asset.clone());
            }
            (None, None) => {}
            (Some(old_asset), update) => {
                let asset = merge_single_table(
                    table,
                    old_asset,
                    update,
                    &active_locations,
                    &current_rows,
                    &all_owned,
                )?;
                merged.insert(relative, asset);
            }
        }
    }

    cleanup_merged_locations(&mut merged, &all_owned);

    let out_ownership = combine_ledgers(&previous, &current, &active);
    Ok((merged, out_ownership))
}

fn build_previous_ownership(
    baseline: &MenuTables,
    active: &BTreeSet<String>,
    owned: Option<&OwnershipLedger>,
    claimed: &[&str],
) -> OwnershipLedger {
    let mut previous: OwnershipLedger = owned.cloned().unwrap_or_default();
    let mut track_union: BTreeSet<String> = active.clone();
    track_union.extend(claimed.iter().map(|s| (*s).to_string()));
    track_union.extend(previous.keys().cloned());
    for track in &track_union {
        let base_own = ownership(baseline, track);
        let merged_own = match previous.get(track) {
            Some(prev) => join_ownership(&[prev, &base_own]),
            None => base_own,
        };
        previous.insert(track.clone(), merged_own);
    }
    previous
}

fn combine_ledgers(
    previous: &OwnershipLedger,
    current: &OwnershipLedger,
    active: &BTreeSet<String>,
) -> OwnershipLedger {
    let mut out_ownership = OwnershipLedger::new();
    let mut final_tracks: BTreeSet<String> = previous.keys().cloned().collect();
    final_tracks.extend(active.iter().cloned());
    for track in final_tracks {
        let mut recs = Vec::new();
        if let Some(p) = previous.get(&track) {
            recs.push(p);
        }
        if let Some(c) = current.get(&track) {
            recs.push(c);
        }
        out_ownership.insert(track, join_ownership(&recs));
    }
    out_ownership
}

fn merge_single_table(
    table: &str,
    old_asset: &Value,
    update: Option<&Value>,
    active_locations: &BTreeSet<String>,
    current_rows: &TrackOwnership,
    all_owned: &TrackOwnership,
) -> Result<Value> {
    let mut asset = old_asset.clone();
    let selected: BTreeSet<String> = if table.starts_with("DT_TracksLocations") {
        active_locations.clone()
    } else {
        current_rows
            .get(table)
            .into_iter()
            .flatten()
            .cloned()
            .collect()
    };

    let mut candidates: Vec<(String, Value)> = Vec::new();
    if let Some(upd_asset) = update {
        for row in table_rows(upd_asset) {
            if let Some(name) = row.get("Name").and_then(Value::as_str)
                && selected.contains(name)
            {
                candidates.push((name.to_string(), row.clone()));
            }
        }
    }
    let dropped: BTreeSet<String> = all_owned
        .get(table)
        .into_iter()
        .flatten()
        .cloned()
        .collect();

    let mut rows_out: Vec<Value> = Vec::new();
    for row in table_rows(old_asset) {
        let key = row.get("Name").and_then(Value::as_str).unwrap_or("");
        if let Some(pos) = candidates.iter().position(|(k, _)| k == key)
            && let Some(upd_asset) = update
        {
            let (_, cand_row) = candidates.remove(pos);
            let mut replacement = remap_row(&cand_row, upd_asset, &mut asset)?;
            if table == "DT_TracksLocations" {
                merge_location_row_fields(row, &mut replacement);
            }
            rows_out.push(replacement);
        } else if !dropped.contains(key) {
            rows_out.push(row.clone());
        }
    }

    if let Some(upd_asset) = update {
        for (_, cand_row) in candidates {
            rows_out.push(remap_row(&cand_row, upd_asset, &mut asset)?);
        }
    }

    set_table_rows(&mut asset, rows_out);
    Ok(asset)
}

fn merge_location_row_fields(old_row: &Value, replacement: &mut Value) {
    // Concatenate baseline Tracks + incoming Tracks; dedup happens in cleanup_merged_locations.
    let old_tracks = field(old_row, "Tracks")
        .and_then(|p| p.get("Value"))
        .and_then(Value::as_array)
        .cloned();
    if let (Some(mut combined), Some(new_tracks_prop)) =
        (old_tracks, field_mut(replacement, "Tracks"))
        && let Some(new_arr) = new_tracks_prop.get("Value").and_then(Value::as_array)
    {
        combined.extend(new_arr.iter().cloned());
        new_tracks_prop["Value"] = Value::Array(combined);
    }
    // Preserve baseline DefaultVariant when both baseline & replacement have it.
    if let Some(old_def) = field(old_row, "DefaultVariant").cloned()
        && let Some(new_def) = field_mut(replacement, "DefaultVariant")
        && let (Some(dst_obj), Some(src_obj)) = (new_def.as_object_mut(), old_def.as_object())
    {
        for (k, v) in src_obj {
            dst_obj.insert(k.clone(), v.clone());
        }
    }
}

fn cleanup_merged_locations(merged: &mut MenuTables, all_owned: &TrackOwnership) {
    let tracks_snapshot = row_map(merged, "DT_Tracks");
    let variants_snapshot = row_map(merged, "DT_TracksVariants");
    let owned_locations: BTreeSet<String> = all_owned
        .get("locations")
        .into_iter()
        .flatten()
        .cloned()
        .collect();

    let mut empty_locations = BTreeSet::new();
    if let Some(loc_key) = find_table_key(merged, "DT_TracksLocations")
        && let Some(loc_asset) = merged.get_mut(&loc_key)
    {
        let mut updated_loc_rows = Vec::new();
        for mut row in table_rows(loc_asset).to_vec() {
            let loc_name = row
                .get("Name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let has_tracks_prop = field(&row, "Tracks").is_some();
            let (kept, seen_tracks) = dedup_location_tracks(&mut row, &loc_name, &tracks_snapshot);

            if has_tracks_prop {
                repair_location_default_variant(
                    &mut row,
                    &kept,
                    &seen_tracks,
                    &tracks_snapshot,
                    &variants_snapshot,
                );
                if kept.is_empty() && owned_locations.contains(&loc_name) {
                    empty_locations.insert(loc_name);
                    continue;
                }
            }
            updated_loc_rows.push(row);
        }
        set_table_rows(loc_asset, updated_loc_rows);
    }

    if !empty_locations.is_empty() {
        for name in ["DT_TracksLocationsBackgrounds", "DT_TracksLocationsLogos"] {
            if let Some(key) = find_table_key(merged, name)
                && let Some(asset) = merged.get_mut(&key)
            {
                let filtered: Vec<Value> = table_rows(asset)
                    .iter()
                    .filter(|r| {
                        r.get("Name")
                            .and_then(Value::as_str)
                            .is_none_or(|n| !empty_locations.contains(n))
                    })
                    .cloned()
                    .collect();
                set_table_rows(asset, filtered);
            }
        }
    }
}

fn dedup_location_tracks(
    row: &mut Value,
    loc_name: &str,
    tracks_snapshot: &BTreeMap<String, Value>,
) -> (Vec<Value>, BTreeSet<String>) {
    let mut kept = Vec::new();
    let mut seen_tracks = BTreeSet::new();

    if let Some(tracks_prop) = field_mut(row, "Tracks")
        && let Some(items) = tracks_prop.get("Value").and_then(Value::as_array)
    {
        for item in items {
            let Some((ref_table, ref_row)) = db_reference(item) else {
                kept.push(item.clone());
                continue;
            };
            if ref_table != "Tracks" {
                kept.push(item.clone());
                continue;
            }
            if seen_tracks.contains(&ref_row) {
                continue;
            }
            let Some(track_row) = tracks_snapshot.get(&ref_row) else {
                continue;
            };
            if field(track_row, "Location").and_then(db_reference)
                != Some(("TracksLocations".to_string(), loc_name.to_string()))
            {
                continue;
            }
            seen_tracks.insert(ref_row);
            let mut cloned = item.clone();
            if let Some(obj) = cloned.as_object_mut() {
                obj.insert("Name".to_string(), Value::String(kept.len().to_string()));
            }
            kept.push(cloned);
        }
        tracks_prop["Value"] = Value::Array(kept.clone());
    }

    (kept, seen_tracks)
}

fn repair_location_default_variant(
    row: &mut Value,
    kept: &[Value],
    seen_tracks: &BTreeSet<String>,
    tracks_snapshot: &BTreeMap<String, Value>,
    variants_snapshot: &BTreeMap<String, Value>,
) {
    let needs_repair = if let Some(def_prop) = field(row, "DefaultVariant")
        && let Some((_, var_name)) = db_reference(def_prop)
    {
        let variant = variants_snapshot.get(&var_name);
        let def_track = variant
            .and_then(|v| field(v, "Track"))
            .and_then(db_reference);
        !matches!(def_track, Some((tbl, trk)) if tbl == "Tracks" && seen_tracks.contains(&trk))
    } else {
        false
    };

    if !needs_repair {
        return;
    }

    let ordered_tracks: Vec<String> = kept
        .iter()
        .filter_map(|item| db_reference(item).and_then(|(t, r)| (t == "Tracks").then_some(r)))
        .collect();
    let candidate = ordered_tracks.iter().find_map(|trk| {
        let track_row = tracks_snapshot.get(trk)?;
        let mut refs = Vec::new();
        collect_references(track_row, &mut refs);
        refs.into_iter().find_map(|(t, r)| {
            (t == "TracksVariants" && variants_snapshot.contains_key(&r)).then_some(r)
        })
    });
    if let (Some(cand), Some(def_prop)) = (candidate, field_mut(row, "DefaultVariant"))
        && let Some(row_field) = field_mut(def_prop, "Row")
    {
        row_field["Value"] = Value::String(cand);
    }
}

pub(crate) fn table_stem(relative: &str) -> &str {
    Path::new(relative)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(relative)
}

fn find_table_key(tables: &MenuTables, stem: &str) -> Option<String> {
    tables.keys().find(|rel| table_stem(rel) == stem).cloned()
}

fn table_rows(asset: &Value) -> &[Value] {
    asset
        .get("Exports")
        .and_then(Value::as_array)
        .and_then(|e| e.first())
        .and_then(|e| e.get("Table"))
        .and_then(|t| t.get("Data"))
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn set_table_rows(asset: &mut Value, rows: Vec<Value>) {
    if let Some(table) = asset
        .get_mut("Exports")
        .and_then(Value::as_array_mut)
        .and_then(|e| e.first_mut())
        .and_then(|e| e.get_mut("Table"))
        .and_then(Value::as_object_mut)
    {
        table.insert("Data".to_string(), Value::Array(rows));
    }
}

fn row_map(tables: &MenuTables, stem: &str) -> BTreeMap<String, Value> {
    let mut map = BTreeMap::new();
    if let Some(key) = find_table_key(tables, stem)
        && let Some(asset) = tables.get(&key)
    {
        for row in table_rows(asset) {
            if let Some(name) = row.get("Name").and_then(Value::as_str) {
                map.insert(name.to_string(), row.clone());
            }
        }
    }
    map
}

fn field<'a>(row: &'a Value, name: &str) -> Option<&'a Value> {
    row.get("Value")
        .and_then(Value::as_array)?
        .iter()
        .find(|item| item.get("Name").and_then(Value::as_str) == Some(name))
}

fn field_mut<'a>(row: &'a mut Value, name: &str) -> Option<&'a mut Value> {
    row.get_mut("Value")
        .and_then(Value::as_array_mut)?
        .iter_mut()
        .find(|item| item.get("Name").and_then(Value::as_str) == Some(name))
}

fn db_reference(value: &Value) -> Option<(String, String)> {
    if value.get("StructType").and_then(Value::as_str) != Some("DBReference") {
        return None;
    }
    let items = value.get("Value").and_then(Value::as_array)?;
    let mut table = None;
    let mut row = None;
    for item in items {
        match item.get("Name").and_then(Value::as_str) {
            Some("Table") => table = item.get("Value").and_then(Value::as_str),
            Some("Row") => row = item.get("Value").and_then(Value::as_str),
            _ => {}
        }
    }
    match (table, row) {
        (Some(t), Some(r)) if !t.is_empty() && !r.is_empty() => {
            Some((t.to_string(), r.to_string()))
        }
        _ => None,
    }
}

fn collect_references(value: &Value, out: &mut Vec<(String, String)>) {
    match value {
        Value::Object(map) => {
            if let Some(r) = db_reference(value) {
                out.push(r);
            }
            for child in map.values() {
                collect_references(child, out);
            }
        }
        Value::Array(arr) => {
            for child in arr {
                collect_references(child, out);
            }
        }
        _ => {}
    }
}

/// Port of `_internal/wr_mounts.py:_ownership`:
/// Follows real `DBReference` links; `SS1` never claims unrelated `SS1R` rows.
fn ownership(tables: &MenuTables, track: &str) -> TrackOwnership {
    let mut record = empty_ownership_sets(track);
    let tracks = row_map(tables, "DT_Tracks");
    if let Some(row) = tracks.get(track) {
        let mut refs = Vec::new();
        collect_references(row, &mut refs);
        for (tbl, name) in refs {
            if name.is_empty() || name == "None" {
                continue;
            }
            if tbl == "TracksVariants" {
                record
                    .entry("DT_TracksVariants".to_string())
                    .or_default()
                    .insert(name);
            } else if tbl == "Levels" && matches_track_or_prefix(&name, track) {
                record
                    .entry("DT_Levels".to_string())
                    .or_default()
                    .insert(name);
            } else if tbl == "TracksLocations" {
                record
                    .entry("locations".to_string())
                    .or_default()
                    .insert(name);
            }
        }
    }

    let variants = row_map(tables, "DT_TracksVariants");
    for (name, variant) in &variants {
        if field(variant, "Track").and_then(db_reference)
            == Some(("Tracks".to_string(), track.to_string()))
        {
            record
                .entry("DT_TracksVariants".to_string())
                .or_default()
                .insert(name.clone());
        }
    }

    let owned_variants: BTreeSet<String> = record
        .get("DT_TracksVariants")
        .into_iter()
        .flatten()
        .cloned()
        .collect();
    collect_json_auxiliary_ownership(tables, track, &variants, &owned_variants, &mut record);
    record
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect()
}

fn collect_json_auxiliary_ownership(
    tables: &MenuTables,
    track: &str,
    variants: &BTreeMap<String, Value>,
    owned_variants: &BTreeSet<String>,
    record: &mut BTreeMap<String, BTreeSet<String>>,
) {
    for var_name in owned_variants {
        if let Some(variant) = variants.get(var_name)
            && let Some((tbl, ai_row)) = field(variant, "CarsData").and_then(db_reference)
            && tbl == "AITrackVariantsCarsData"
            && (matches_track_or_prefix(&ai_row, track) || owned_variants.contains(&ai_row))
        {
            record
                .entry(AI_TRACK_VARIANTS_CARS_DATA_STEM.to_string())
                .or_default()
                .insert(ai_row);
        }
    }
    for tbl in ["DT_Levels", LOADING_SCREEN_TABLE_STEM] {
        for name in row_map(tables, tbl).into_keys() {
            if matches_track_or_prefix(&name, track) {
                record.entry(tbl.to_string()).or_default().insert(name);
            }
        }
    }
    for name in row_map(tables, "DT_TracksTextures").into_keys() {
        if matches_track_texture_name(&name, track)
            || owned_variants
                .iter()
                .any(|v| matches_track_texture_name(&name, v))
        {
            record
                .entry("DT_TracksTextures".to_string())
                .or_default()
                .insert(name);
        }
    }
    for name in row_map(tables, AI_TRACK_VARIANTS_CARS_DATA_STEM).into_keys() {
        if matches_track_or_prefix(&name, track) || owned_variants.contains(&name) {
            record
                .entry(AI_TRACK_VARIANTS_CARS_DATA_STEM.to_string())
                .or_default()
                .insert(name);
        }
    }
}

fn join_ownership(records: &[&TrackOwnership]) -> TrackOwnership {
    let mut merged: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for rec in records {
        for (tbl, rows) in *rec {
            merged
                .entry(tbl.clone())
                .or_default()
                .extend(rows.iter().cloned());
        }
    }
    merged
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect()
}

/// Canonical import chain key: `[(ObjectName, ClassPackage, ClassName), ...]` from root outer to leaf.
type ImportKey = Vec<(String, String, String)>;

fn import_key(asset: &Value, index: i32) -> Result<ImportKey> {
    let imports = asset
        .get("Imports")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("Asset missing Imports array"))?;
    let mut chain = Vec::new();
    let mut cur = index;
    while cur < 0 {
        let pos = (-cur - 1) as usize;
        let entry = imports
            .get(pos)
            .ok_or_else(|| anyhow::anyhow!("Import index {cur} out of range"))?;
        let obj = entry
            .get("ObjectName")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let pkg = entry
            .get("ClassPackage")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let cls = entry
            .get("ClassName")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        chain.push((obj, pkg, cls));
        cur = entry.get("OuterIndex").and_then(Value::as_i64).unwrap_or(0) as i32;
    }
    chain.reverse();
    Ok(chain)
}

fn ensure_import(asset: &mut Value, key: &ImportKey) -> i32 {
    if key.is_empty() {
        return 0;
    }
    if asset.get("Imports").is_none() {
        asset["Imports"] = Value::Array(Vec::new());
    }

    let mut outer = 0i32;
    for (obj, pkg, cls) in key {
        let existing = asset
            .get("Imports")
            .and_then(Value::as_array)
            .and_then(|arr| {
                arr.iter().position(|e| {
                    e.get("ObjectName").and_then(Value::as_str) == Some(obj.as_str())
                        && e.get("ClassPackage").and_then(Value::as_str) == Some(pkg.as_str())
                        && e.get("ClassName").and_then(Value::as_str) == Some(cls.as_str())
                        && e.get("OuterIndex").and_then(Value::as_i64) == Some(i64::from(outer))
                })
            });

        if let Some(pos) = existing {
            outer = -((pos as i32) + 1);
        } else if let Some(arr) = asset.get_mut("Imports").and_then(Value::as_array_mut) {
            arr.push(json!({
                "$type": "UAssetAPI.Import, UAssetAPI",
                "ObjectName": obj,
                "OuterIndex": outer,
                "ClassPackage": pkg,
                "ClassName": cls,
                "bImportOptional": false
            }));
            outer = -(arr.len() as i32);
        }
    }
    outer
}

/// Port of `_internal/wr_mounts.py:_remap_row`:
/// Remaps negative import references in `ObjectPropertyData`/`ClassPropertyData`/`InterfacePropertyData`
/// from `source`'s `Imports` table into `destination`'s `Imports` table.
fn remap_row(row: &Value, source: &Value, destination: &mut Value) -> Result<Value> {
    let mut cloned = row.clone();
    remap_walk(&mut cloned, source, destination)?;
    Ok(cloned)
}

fn remap_walk(value: &mut Value, source: &Value, destination: &mut Value) -> Result<()> {
    match value {
        Value::Object(map) => {
            let is_obj_prop = map.get("$type").and_then(Value::as_str).is_some_and(|t| {
                t.contains("ObjectPropertyData")
                    || t.contains("ClassPropertyData")
                    || t.contains("InterfacePropertyData")
            });
            if is_obj_prop && let Some(idx) = map.get("Value").and_then(Value::as_i64) {
                let idx = idx as i32;
                if idx < 0 {
                    let key = import_key(source, idx)?;
                    let mapped = ensure_import(destination, &key);
                    map.insert("Value".to_string(), Value::from(mapped));
                } else if idx > 0 {
                    bail!("A menu row unexpectedly references a local export ({idx})");
                }
            }
            for child in map.values_mut() {
                remap_walk(child, source, destination)?;
            }
        }
        Value::Array(arr) => {
            for child in arr {
                remap_walk(child, source, destination)?;
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db_ref(name: &str, table: &str, row: &str) -> Value {
        json!({
            "Name": name,
            "StructType": "DBReference",
            "Value": [
                { "Name": "Table", "Value": table },
                { "Name": "Row", "Value": row }
            ]
        })
    }

    fn obj_prop(name: &str, idx: i32) -> Value {
        json!({
            "$type": "UAssetAPI.PropertyTypes.Objects.ObjectPropertyData, UAssetAPI",
            "Name": name,
            "Value": idx
        })
    }

    fn make_table(rows: &[Value], imports: &[Value]) -> Value {
        json!({
            "Imports": imports,
            "Exports": [{
                "Table": {
                    "Data": rows
                }
            }]
        })
    }

    fn track_row(name: &str, location: &str, variants: &[&str], img_import: i32) -> Value {
        let mut fields = vec![
            db_ref("Location", "TracksLocations", location),
            db_ref("Level", "Levels", name),
            obj_prop("TrackImage", img_import),
        ];
        for (i, v) in variants.iter().enumerate() {
            fields.push(db_ref(&format!("Variant_{i}"), "TracksVariants", v));
        }
        json!({ "Name": name, "Value": fields })
    }

    fn variant_row(name: &str, track: &str) -> Value {
        json!({
            "Name": name,
            "Value": [db_ref("Track", "Tracks", track)]
        })
    }

    fn location_row(name: &str, tracks: &[&str], default_variant: &str) -> Value {
        let items: Vec<Value> = tracks
            .iter()
            .enumerate()
            .map(|(i, t)| db_ref(&i.to_string(), "Tracks", t))
            .collect();
        json!({
            "Name": name,
            "Value": [
                { "Name": "Tracks", "Value": items },
                db_ref("DefaultVariant", "TracksVariants", default_variant)
            ]
        })
    }

    fn simple_row(name: &str) -> Value {
        json!({ "Name": name, "Value": [] })
    }

    fn sample_imports(pkg: &str, asset: &str) -> Vec<Value> {
        vec![
            json!({
                "ObjectName": pkg,
                "OuterIndex": 0,
                "ClassPackage": "/Script/CoreUObject",
                "ClassName": "Package"
            }),
            json!({
                "ObjectName": asset,
                "OuterIndex": -1,
                "ClassPackage": "/Script/Engine",
                "ClassName": "Texture2D"
            }),
        ]
    }

    fn row_names(tables: &MenuTables, rel: &str) -> Vec<String> {
        table_rows(&tables[rel])
            .iter()
            .map(|r| r["Name"].as_str().unwrap().to_string())
            .collect()
    }

    fn sample_baseline_and_incoming() -> (MenuTables, MenuTables) {
        let mut baseline = MenuTables::new();
        baseline.insert(
            "Common/DT_Levels.uasset".into(),
            make_table(&[simple_row("StockStage"), simple_row("SS1R")], &[]),
        );
        baseline.insert(
            "TrackSelection/DT_Tracks.uasset".into(),
            make_table(
                &[
                    track_row("StockStage", "LocStock", &["StockStage_Dry"], -2),
                    track_row("SS1R", "LocStock", &["SS1R_Dry"], -2),
                ],
                &sample_imports("/Game/UI/T_Stock", "T_Stock"),
            ),
        );
        baseline.insert(
            "TrackSelection/DT_TracksVariants.uasset".into(),
            make_table(
                &[
                    variant_row("StockStage_Dry", "StockStage"),
                    variant_row("SS1R_Dry", "SS1R"),
                ],
                &[],
            ),
        );
        baseline.insert(
            "TrackSelection/DT_TracksLocations.uasset".into(),
            make_table(
                &[location_row(
                    "LocStock",
                    &["StockStage", "SS1R"],
                    "StockStage_Dry",
                )],
                &[],
            ),
        );
        baseline.insert(
            "TrackSelection/DT_TracksLocationsBackgrounds.uasset".into(),
            make_table(&[simple_row("LocStock")], &[]),
        );
        baseline.insert(
            "TrackSelection/DT_TracksLocationsLogos.uasset".into(),
            make_table(&[simple_row("LocStock")], &[]),
        );

        let mut incoming = MenuTables::new();
        incoming.insert(
            "Common/DT_Levels.uasset".into(),
            make_table(&[simple_row("SS1"), simple_row("SS2")], &[]),
        );
        incoming.insert(
            "TrackSelection/DT_Tracks.uasset".into(),
            make_table(
                &[
                    track_row("SS1", "LocCustom", &["SS1_Dry"], -2),
                    track_row("SS2", "LocStock", &["SS2_Dry"], -2),
                ],
                &sample_imports("/Game/UI/T_Custom", "T_Custom"),
            ),
        );
        incoming.insert(
            "TrackSelection/DT_TracksVariants.uasset".into(),
            make_table(
                &[variant_row("SS1_Dry", "SS1"), variant_row("SS2_Dry", "SS2")],
                &[],
            ),
        );
        incoming.insert(
            "TrackSelection/DT_TracksLocations.uasset".into(),
            make_table(
                &[
                    location_row("LocCustom", &["SS1"], "SS1_Dry"),
                    location_row("LocStock", &["SS2"], "SS2_Dry"),
                ],
                &[],
            ),
        );
        incoming.insert(
            "TrackSelection/DT_TracksLocationsBackgrounds.uasset".into(),
            make_table(&[simple_row("LocCustom"), simple_row("LocStock")], &[]),
        );
        incoming.insert(
            "TrackSelection/DT_TracksLocationsLogos.uasset".into(),
            make_table(&[simple_row("LocCustom"), simple_row("LocStock")], &[]),
        );
        incoming.insert(
            "TrackSelection/DT_TracksTextures.uasset".into(),
            make_table(&[simple_row("StockTex"), simple_row("SS1_Thumb")], &[]),
        );
        (baseline, incoming)
    }

    #[test]
    fn add_update_remove_prune_and_repair_invariants() {
        let (baseline, incoming) = sample_baseline_and_incoming();

        // 1. Add SS1 (in LocCustom) and SS2 (in LocStock) + new DT_TracksTextures table
        let (merged1, own1) =
            merge_menu_tables(&baseline, &incoming, &["SS1", "SS2"], None, &[]).unwrap();

        // Stock rows + SS1R preserved; SS1 never claims SS1R!
        assert_eq!(
            row_names(&merged1, "TrackSelection/DT_Tracks.uasset"),
            vec!["StockStage", "SS1R", "SS1", "SS2"]
        );
        assert!(!own1["SS1"]["DT_Levels"].contains(&"SS1R".to_string()));
        assert!(merged1.contains_key("TrackSelection/DT_TracksTextures.uasset"));

        // Verify import remapping: SS1's TrackImage now points to new import -4 (appended after -1/-2)
        let ss1_row = table_rows(&merged1["TrackSelection/DT_Tracks.uasset"])
            .iter()
            .find(|r| r["Name"] == "SS1")
            .unwrap();
        assert_eq!(field(ss1_row, "TrackImage").unwrap()["Value"], -4);

        // 2. Remove SS1 while keeping SS2 -> LocCustom becomes empty and must be pruned from all 3 location tables!
        let (merged2, own2) =
            merge_menu_tables(&merged1, &incoming, &["SS2"], Some(&own1), &[]).unwrap();

        assert_eq!(
            row_names(&merged2, "TrackSelection/DT_Tracks.uasset"),
            vec!["StockStage", "SS1R", "SS2"]
        );
        assert_eq!(
            row_names(&merged2, "TrackSelection/DT_TracksLocations.uasset"),
            vec!["LocStock"]
        );
        assert_eq!(
            row_names(
                &merged2,
                "TrackSelection/DT_TracksLocationsBackgrounds.uasset"
            ),
            vec!["LocStock"]
        );
        assert_eq!(
            row_names(&merged2, "TrackSelection/DT_TracksLocationsLogos.uasset"),
            vec!["LocStock"]
        );
        assert_eq!(
            row_names(&merged2, "TrackSelection/DT_TracksTextures.uasset"),
            vec!["StockTex"]
        );

        // 3. DefaultVariant repair: set LocStock's DefaultVariant to SS2_Dry, then remove SS2 -> repairs to StockStage_Dry!
        let mut merged2_mod = merged2.clone();
        let loc_rows = merged2_mod
            .get_mut("TrackSelection/DT_TracksLocations.uasset")
            .unwrap()["Exports"][0]["Table"]["Data"]
            .as_array_mut()
            .unwrap();
        let def_var = field_mut(&mut loc_rows[0], "DefaultVariant").unwrap();
        field_mut(def_var, "Row").unwrap()["Value"] = Value::String("SS2_Dry".into());

        let (merged3, _) =
            merge_menu_tables(&merged2_mod, &incoming, &[], Some(&own2), &[]).unwrap();
        let loc_stock = &table_rows(&merged3["TrackSelection/DT_TracksLocations.uasset"])[0];
        let repaired_ref = db_reference(field(loc_stock, "DefaultVariant").unwrap());
        assert_eq!(
            repaired_ref,
            Some(("TracksVariants".into(), "StockStage_Dry".into()))
        );
    }

    #[test]
    fn missing_active_track_returns_error() {
        let baseline = MenuTables::new();
        let incoming = MenuTables::new();
        let err = merge_menu_tables(&baseline, &incoming, &["MissingStage"], None, &[])
            .unwrap_err()
            .to_string();
        assert!(err.contains("MissingStage"));
    }

    #[test]
    fn oracle_read_all_seven_binary_menu_datatables() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let menu_dir =
            root.join("work/acr/mods/selected_stages/legacy/acr/Content/Data/Database/Main");
        let usmap_path = root.join("bin/acr_stage.usmap");
        if !menu_dir.is_dir() || !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let tables = read_binary_menu_tables(&menu_dir, &usmap).unwrap();
        assert_eq!(tables.len(), 7);
        for stem in MENU_TABLE_STEMS {
            if stem == AI_TRACK_VARIANTS_CARS_DATA_STEM {
                continue;
            }
            assert!(
                tables.keys().any(|k| table_stem(k) == stem),
                "Missing binary menu DataTable {stem}"
            );
        }
    }

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            if self.0.is_dir() {
                let _ = stage_core::fs_ops::remove_dir_retry(&self.0);
            }
        }
    }

    fn extract_stock_data_tables_for_test() -> Option<(TempDirGuard, Usmap)> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let retoc = root.join("bin/retoc/retoc.exe");
        let usmap_path = root.join("bin/acr_stage.usmap");
        if !retoc.is_file() || !usmap_path.is_file() {
            return None;
        }
        let installs = stage_core::config::InstallsConfig::load(&root).ok()?;
        let stock_paks = installs.acr_stock_paks();
        if !stock_paks.join("pakchunk1-Windows.utoc").is_file() {
            return None;
        }
        let dir = std::env::temp_dir().join(format!(
            "acr_dt_stock_{}",
            stage_core::fs_ops::random_hex(6)
        ));
        fs::create_dir_all(&dir).ok()?;
        let guard = TempDirGuard(dir.clone());
        for filter in [
            "DT_LoadingScreen",
            "DT_AITrackVariantsCarsData",
            "DT_Tracks",
            "DT_Levels",
        ] {
            let status = std::process::Command::new(&retoc)
                .args([
                    "to-legacy",
                    "--version",
                    "UE5_6",
                    "--no-shaders",
                    "--no-script-objects",
                    "-f",
                    filter,
                ])
                .arg(&stock_paks)
                .arg(&dir)
                .output()
                .ok()?;
            if !status.status.success() {
                return None;
            }
        }
        let usmap = Usmap::open(&usmap_path).ok()?;
        Some((guard, usmap))
    }

    fn verify_roundtripped_loading_screen_and_images(
        rt_tables: &BinaryMenuTables,
        rt_ls: &DataTableAsset,
        stage: &str,
        variant: &str,
        stock_ls_count: usize,
        stock_tex_count: usize,
    ) -> usize {
        assert_eq!(rt_ls.rows.len(), stock_ls_count + 1);
        let ls_row = rt_ls.row(stage).unwrap();
        match ls_row.fields.get("MapName").unwrap() {
            PropertyValue::Name { index, .. } => assert_eq!(rt_ls.name_at(*index), Some(stage)),
            other => panic!("Expected Name for MapName, got {other:?}"),
        }
        match ls_row.fields.get("LoadingScreenTexture").unwrap() {
            PropertyValue::SoftObject {
                package_name,
                asset_name,
                sub_path,
            } => {
                assert_eq!(
                    rt_ls.name_at(package_name.0),
                    Some(
                        "/Game/Environments/WrcgDePanzerplatte/UI/T_WrcgDePanzerplatteTrackBkgWide"
                    )
                );
                assert_eq!(
                    rt_ls.name_at(asset_name.0),
                    Some("T_WrcgDePanzerplatteTrackBkgWide")
                );
                assert_eq!(sub_path, "");
            }
            other => panic!("Expected SoftObject for LoadingScreenTexture, got {other:?}"),
        }

        let rt_tex = find_binary_table(rt_tables, "DT_TracksTextures").unwrap();
        assert_eq!(rt_tex.rows.len(), stock_tex_count + 3);
        for suffix in ["Background", "Card", "Lobby"] {
            let row_name = format!("T_{stage}_{suffix}");
            assert!(rt_tex.row(&row_name).is_some(), "missing {row_name}");
        }
        let rt_tracks = find_binary_table(rt_tables, "DT_Tracks").unwrap();
        let trk = rt_tracks.row(stage).unwrap();
        assert_eq!(
            binary_db_ref(rt_tracks, trk.fields.get("TrackImage").unwrap()),
            Some(("TracksTextures", format!("T_{stage}_Background").as_str()))
        );
        assert_eq!(
            binary_db_ref(rt_tracks, trk.fields.get("LobbyTrackImage").unwrap()),
            Some(("TracksTextures", format!("T_{stage}_Background").as_str()))
        );
        let rt_vars = find_binary_table(rt_tables, "DT_TracksVariants").unwrap();
        let var = rt_vars.row(variant).unwrap();
        assert_eq!(
            binary_db_ref(rt_vars, var.fields.get("VariantImage").unwrap()),
            Some(("TracksTextures", format!("T_{stage}_Card").as_str()))
        );
        assert_eq!(
            binary_db_ref(rt_vars, var.fields.get("LobbyVariantImage").unwrap()),
            Some(("TracksTextures", format!("T_{stage}_Lobby").as_str()))
        );
        assert_eq!(
            binary_db_ref(rt_vars, var.fields.get("CarsData").unwrap()),
            Some(("AITrackVariantsCarsData", variant))
        );
        match var.fields.get("Sectors").unwrap() {
            PropertyValue::Array(items) => items.len(),
            other => panic!("Expected Sectors array, got {other:?}"),
        }
    }

    fn verify_roundtripped_ai_times_and_cleanup(
        mut rt_tables: BinaryMenuTables,
        mut rt_ls: DataTableAsset,
        stage: &str,
        variant: &str,
        var_sectors: usize,
        stock_counts: (usize, usize, usize),
    ) {
        let (stock_ls_count, stock_tex_count, stock_ai_count) = stock_counts;
        let rt_ai = find_binary_table(&rt_tables, AI_TRACK_VARIANTS_CARS_DATA_STEM).unwrap();
        assert_eq!(rt_ai.rows.len(), stock_ai_count + 1);
        let ai_row = rt_ai.row(variant).unwrap();
        let cars = match ai_row.fields.get("Cars").unwrap() {
            PropertyValue::Map(m) => m,
            other => panic!("Expected Cars map, got {other:?}"),
        };
        assert_eq!(cars.len(), 20);
        for (car_k, car_v) in cars {
            let (tbl, car_name) = binary_db_ref(rt_ai, car_k).unwrap();
            assert_eq!(tbl, "Cars");
            let times = match car_v {
                PropertyValue::Struct { fields, .. } => match fields.get("SectorsTimes").unwrap() {
                    PropertyValue::Array(arr) => arr,
                    other => panic!("Expected SectorsTimes array, got {other:?}"),
                },
                other => panic!("Expected TrackVariantCarData struct, got {other:?}"),
            };
            assert_eq!(times.len(), var_sectors);
            let total_ticks: i64 = times
                .iter()
                .map(|t| match t {
                    PropertyValue::Int64(v) => *v,
                    other => panic!("Expected Int64 Timespan ticks, got {other:?}"),
                })
                .sum();
            let total_secs = total_ticks as f64 / 10_000_000.0;
            assert!(
                (90.0..=135.0).contains(&total_secs),
                "Car {car_name} Panzerplatte 2.87 km tarmac time out of 1:30..2:15 range: {total_secs:.2}s"
            );
        }

        let owned = binary_ownership(&rt_tables, Some(&rt_ls), stage);
        assert_eq!(owned["DT_LoadingScreen"], vec![stage.to_string()]);
        assert_eq!(
            owned[AI_TRACK_VARIANTS_CARS_DATA_STEM],
            vec![variant.to_string()]
        );
        assert_eq!(owned["DT_TracksTextures"].len(), 3);
        let mut ledger = OwnershipLedger::new();
        ledger.insert(stage.to_string(), owned);
        remove_owned_binary_stage_rows(&mut rt_tables, Some(&mut rt_ls), &mut ledger, stage)
            .unwrap();
        assert_eq!(rt_ls.rows.len(), stock_ls_count);
        assert_eq!(
            find_binary_table(&rt_tables, "DT_TracksTextures")
                .unwrap()
                .rows
                .len(),
            stock_tex_count
        );
        assert_eq!(
            find_binary_table(&rt_tables, AI_TRACK_VARIANTS_CARS_DATA_STEM)
                .unwrap()
                .rows
                .len(),
            stock_ai_count
        );
    }

    fn sample_panzerplatte_registration() -> (BinaryStageMenuEntry, BinaryStageMenuExtras) {
        let stage = "WrcgDePanzerplatte";
        let variant = "WrcgDePanzerplatteFull";
        let entry = BinaryStageMenuEntry {
            stage_name: stage.to_string(),
            variant_name: variant.to_string(),
            display_name: "Panzerplatte".to_string(),
            location_row: "Wales".to_string(),
            template_track_row: "WalesS4HafrenSouth".to_string(),
            template_variant_row: "WelesS4HafrenSouthFullForward".to_string(),
            length_km: 2.87,
        };
        let extras = BinaryStageMenuExtras {
            loading_screen: Some(StageLoadingScreenSpec {
                map_name: stage.to_string(),
                texture_package_path: stage_loading_screen_texture_path(stage, stage),
            }),
            ui_textures: Some(StageUiTexturesSpec {
                background_texture_path: Some(format!(
                    "/Game/Environments/{stage}/UI/T_{stage}_Background"
                )),
                card_texture_path: Some(format!("/Game/Environments/{stage}/UI/T_{stage}_Card")),
                lobby_texture_path: Some(format!("/Game/Environments/{stage}/UI/T_{stage}_Lobby")),
            }),
            ai_times: Some(AiTargetTimesSpec::new("Asphalt", vec![0.96, 0.96, 0.95])),
            location_spec: None,
            track_metadata: None,
        };
        (entry, extras)
    }

    #[test]
    fn oracle_stock_loading_screen_textures_and_ai_times_roundtrip() {
        let Some((guard, usmap)) = extract_stock_data_tables_for_test() else {
            return;
        };
        let content_data = guard.0.join("acr/Content/Data");
        let menu_dir = content_data.join(MENU_MAIN_REL_DATA_PATH);
        let mut tables = read_binary_menu_tables(&menu_dir, &usmap).unwrap();
        for stem in MENU_TABLE_STEMS {
            assert!(
                tables.keys().any(|k| table_stem(k) == stem),
                "Stock ACR baseline missing menu DataTable '{stem}'"
            );
        }
        let mut loading_dt = read_binary_loading_screen_table(&content_data, &usmap)
            .unwrap()
            .expect("Stock DT_LoadingScreen.uasset must exist");

        let orig_ls_uexp = fs::read(
            content_data
                .join(LOADING_SCREEN_REL_DATA_PATH)
                .with_extension("uexp"),
        )
        .unwrap();
        assert_eq!(loading_dt.to_bytes(&usmap).unwrap().1, orig_ls_uexp);

        let orig_ai_uexp = fs::read(
            menu_dir
                .join(AI_TRACK_VARIANTS_CARS_DATA_REL_PATH)
                .with_extension("uexp"),
        )
        .unwrap();
        assert_eq!(
            find_binary_table(&tables, AI_TRACK_VARIANTS_CARS_DATA_STEM)
                .unwrap()
                .to_bytes(&usmap)
                .unwrap()
                .1,
            orig_ai_uexp
        );

        let stock_counts = (
            loading_dt.rows.len(),
            find_binary_table(&tables, "DT_TracksTextures")
                .unwrap()
                .rows
                .len(),
            find_binary_table(&tables, AI_TRACK_VARIANTS_CARS_DATA_STEM)
                .unwrap()
                .rows
                .len(),
        );
        let (entry, extras) = sample_panzerplatte_registration();
        register_stage_in_binary_menu_with_extras(
            &mut tables,
            Some(&mut loading_dt),
            &entry,
            &extras,
        )
        .unwrap();

        let out_data = guard.0.join("rt/acr/Content/Data");
        let out_menu = out_data.join(MENU_MAIN_REL_DATA_PATH);
        write_binary_menu_tables(&tables, &out_menu, &usmap).unwrap();
        write_binary_loading_screen_table(&loading_dt, &out_data, &usmap).unwrap();

        let rt_tables = read_binary_menu_tables(&out_menu, &usmap).unwrap();
        let rt_ls = read_binary_loading_screen_table(&out_data, &usmap)
            .unwrap()
            .unwrap();
        let var_sectors = verify_roundtripped_loading_screen_and_images(
            &rt_tables,
            &rt_ls,
            &entry.stage_name,
            &entry.variant_name,
            stock_counts.0,
            stock_counts.1,
        );
        assert_eq!(var_sectors, 3);
        verify_roundtripped_ai_times_and_cleanup(
            rt_tables,
            rt_ls,
            &entry.stage_name,
            &entry.variant_name,
            var_sectors,
            stock_counts,
        );
    }

    #[test]
    fn ownership_never_collides_on_ss1_vs_ss1r_or_stock_ai_ref() {
        assert!(matches_track_or_prefix("SS1", "SS1"));
        assert!(matches_track_or_prefix("SS1_Full", "SS1"));
        assert!(!matches_track_or_prefix("SS1R", "SS1"));
        assert!(!matches_track_or_prefix("SS1R_Full", "SS1"));
        assert!(matches_track_texture_name("T_SS1_Card", "SS1"));
        assert!(!matches_track_texture_name("T_SS1R_Card", "SS1"));
        assert_eq!(
            AiSurfaceClass::from_surface_name("Asphalt"),
            AiSurfaceClass::Tarmac
        );
        assert_eq!(
            AiSurfaceClass::from_surface_name("Dirt"),
            AiSurfaceClass::Gravel
        );
        assert_eq!(
            AiSurfaceClass::from_surface_name("Ice/Snow"),
            AiSurfaceClass::Snow
        );
    }

    struct CustomStageFixture<'a> {
        stage: &'a str,
        variant: &'a str,
        display: &'a str,
        country: &'a str,
        surface: &'a str,
        weather: &'a str,
        width: f32,
        temp: f32,
        coords: [f64; 2],
    }

    fn build_custom_stage_fixture(
        f: &CustomStageFixture<'_>,
    ) -> (BinaryStageMenuEntry, BinaryStageMenuExtras) {
        let bg_path = format!("/Game/Environments/{}/UI/T_{}_Background", f.stage, f.stage);
        let entry = BinaryStageMenuEntry {
            stage_name: f.stage.to_string(),
            variant_name: f.variant.to_string(),
            display_name: f.display.to_string(),
            location_row: wrcg_location_row_name(f.country),
            template_track_row: "WalesS4HafrenSouth".to_string(),
            template_variant_row: "WelesS4HafrenSouthFullForward".to_string(),
            length_km: 2.881,
        };
        let extras = BinaryStageMenuExtras {
            loading_screen: Some(StageLoadingScreenSpec {
                map_name: f.stage.to_string(),
                texture_package_path: stage_loading_screen_texture_path(f.stage, f.stage),
            }),
            ui_textures: Some(StageUiTexturesSpec {
                background_texture_path: Some(bg_path.clone()),
                card_texture_path: Some(format!(
                    "/Game/Environments/{}/UI/T_{}_Card",
                    f.stage, f.stage
                )),
                lobby_texture_path: Some(format!(
                    "/Game/Environments/{}/UI/T_{}_Lobby",
                    f.stage, f.stage
                )),
            }),
            ai_times: Some(AiTargetTimesSpec::new(f.surface, vec![0.96, 0.96, 0.961])),
            location_spec: Some(StageLocationSpec {
                display_name: format!("[MOD] {}", f.country),
                country_row: f.country.to_string(),
                surface: f.surface.to_string(),
                logo_texture_path: STOCK_GENERIC_LOCATION_LOGO_PATH.to_string(),
                background_texture_path: bg_path,
            }),
            track_metadata: Some(StageTrackMetadataSpec {
                surface: Some(f.surface.to_string()),
                weather_row: Some(f.weather.to_string()),
                air_temperature_c: Some(f.temp),
                road_width_m: Some(f.width),
                start_lat_lon: Some(f.coords),
            }),
        };
        (entry, extras)
    }

    #[test]
    fn binary_menu_strict_relational_integrity_for_custom_wrcg_locations() {
        let Some((guard, usmap)) = extract_stock_data_tables_for_test() else {
            return;
        };
        let content_data = guard.0.join("acr/Content/Data");
        let menu_dir = content_data.join(MENU_MAIN_REL_DATA_PATH);
        let mut tables = read_binary_menu_tables(&menu_dir, &usmap).unwrap();
        let mut loading_dt = read_binary_loading_screen_table(&content_data, &usmap)
            .unwrap()
            .expect("Stock DT_LoadingScreen.uasset must exist");
        let donor_dl = find_binary_table(&tables, "DT_TracksVariants")
            .unwrap()
            .row("WelesS4HafrenSouthFullForward")
            .unwrap()
            .fields["DataLayers"]
            .clone();

        let fixtures = [
            CustomStageFixture {
                stage: "WrcgDePanzerplatteRust",
                variant: "WrcgDePanzerplatteRustFull",
                display: "Arena Panzerplatte (Rust 0.7)",
                country: "Germany",
                surface: "Tarmac",
                weather: "Alsace",
                width: 7.0,
                temp: 20.0,
                coords: [49.53, 7.08],
            },
            CustomStageFixture {
                stage: "WrcgMxMediaLuna",
                variant: "WrcgMxMediaLunaFull",
                display: "Media Luna",
                country: "Mexico",
                surface: "Gravel",
                weather: "Greece",
                width: 5.5,
                temp: 26.0,
                coords: [21.02, -101.26],
            },
        ];
        for fixture in &fixtures {
            let (entry, extras) = build_custom_stage_fixture(fixture);
            register_stage_in_binary_menu_with_extras(
                &mut tables,
                Some(&mut loading_dt),
                &entry,
                &extras,
            )
            .unwrap();
        }

        let out_data = guard.0.join("rt_integrity/acr/Content/Data");
        let out_menu = out_data.join(MENU_MAIN_REL_DATA_PATH);
        let filtered: BinaryMenuTables = tables
            .into_iter()
            .filter(|(k, _)| MENU_TABLE_STEMS.contains(&table_stem(k)))
            .collect();
        write_binary_menu_tables(&filtered, &out_menu, &usmap).unwrap();
        write_binary_loading_screen_table(&loading_dt, &out_data, &usmap).unwrap();

        let rt_tables = read_binary_menu_tables(&out_menu, &usmap).unwrap();
        let rt_ls = read_binary_loading_screen_table(&out_data, &usmap)
            .unwrap()
            .unwrap();
        assert_eq!(rt_tables.len(), MENU_TABLE_STEMS.len());
        for (fixture, expected_loc) in fixtures.iter().zip(["WrcgGermany", "WrcgMexico"]) {
            verify_binary_menu_integrity(
                &rt_tables,
                Some(&rt_ls),
                fixture.stage,
                fixture.variant,
                expected_loc,
                Some(&donor_dl),
            )
            .unwrap();
        }

        let vars = find_binary_table(&rt_tables, "DT_TracksVariants").unwrap();
        let p_var = vars.row("WrcgDePanzerplatteRustFull").unwrap();
        assert_eq!(
            binary_db_ref(vars, &p_var.fields["CarSetupDefaultSurfaceType"]),
            Some(("SurfaceTypes", "Tarmac"))
        );
        assert_eq!(
            binary_db_ref(vars, &p_var.fields["WeatherConfig"]),
            Some(("WeatherTrackConfigs", "Alsace"))
        );
        assert_eq!(
            p_var.fields["AverageRoadWidness"],
            PropertyValue::Float(7.0)
        );
        assert_eq!(
            resolve_stock_country_row(
                &["FinlAnd".into(), "Germany".into(), "Other".into()],
                "Finland"
            ),
            "FinlAnd"
        );
    }

    #[test]
    fn snow_variant_metadata_maps_car_setup_surface_to_gravel() {
        let header = ue_asset::UAssetHeader {
            folder_name: "/Game/Data/Database/Main/TrackSelection/DT_TracksVariants".to_string(),
            package_flags: 0,
            names: Vec::new(),
            names_referenced_from_export_data_count: 0,
            imports: Vec::new(),
            exports: Vec::new(),
            preload_dependencies: Vec::new(),
            data_resources: Vec::new(),
            trailing_null_bytes: 0,
        };
        let mut dt = DataTableAsset {
            header,
            row_struct_import: -1,
            row_struct_name: "TrackVariantData".to_string(),
            table_properties: BTreeMap::new(),
            rows: Vec::new(),
        };
        let mut fields = BTreeMap::new();
        fields.insert(
            "Sectors".to_string(),
            PropertyValue::Array(vec![PropertyValue::Struct {
                struct_type: "TrackSectorData".to_string(),
                fields: BTreeMap::new(),
            }]),
        );
        let mut row = DataTableRow::new("WrcgSeSS3Full", fields);
        let meta = StageTrackMetadataSpec {
            surface: Some("Snow".to_string()),
            weather_row: None,
            air_temperature_c: None,
            road_width_m: None,
            start_lat_lon: None,
        };
        apply_variant_metadata(&mut dt, &mut row, &meta);

        assert_eq!(
            binary_db_ref(&dt, &row.fields["CarSetupDefaultSurfaceType"]),
            Some(("SurfaceTypes", "Gravel"))
        );
        let PropertyValue::Map(ref surf_map) = row.fields["SurfaceTypes"] else {
            panic!("expected SurfaceTypes map");
        };
        assert_eq!(surf_map.len(), 1);
        assert_eq!(
            binary_db_ref(&dt, &surf_map[0].0),
            Some(("SurfaceTypes", "Snow"))
        );
        assert_eq!(surf_map[0].1, PropertyValue::Float(100.0));
        assert_eq!(
            binary_db_ref(&dt, &row.fields["TireCompounds"]),
            Some(("TireCompoundsSets", "FullSnow"))
        );
        let PropertyValue::Array(ref sectors) = row.fields["Sectors"] else {
            panic!("expected Sectors array");
        };
        let PropertyValue::Struct {
            fields: ref sec_fields,
            ..
        } = sectors[0]
        else {
            panic!("expected TrackSectorData struct");
        };
        assert_eq!(
            binary_db_ref(&dt, &sec_fields["SurfaceType"]),
            Some(("SurfaceTypes", "Snow"))
        );

        // Non-snow surfaces retain matching CarSetupDefaultSurfaceType.
        let tarmac_meta = StageTrackMetadataSpec {
            surface: Some("Asphalt".to_string()),
            weather_row: None,
            air_temperature_c: None,
            road_width_m: None,
            start_lat_lon: None,
        };
        apply_variant_metadata(&mut dt, &mut row, &tarmac_meta);
        assert_eq!(
            binary_db_ref(&dt, &row.fields["CarSetupDefaultSurfaceType"]),
            Some(("SurfaceTypes", "Tarmac"))
        );
        assert_eq!(
            binary_db_ref(&dt, &row.fields["TireCompounds"]),
            Some(("TireCompoundsSets", "TarmacSnow"))
        );
    }

    fn empty_test_datatable(folder_name: &str, row_struct_name: &str) -> DataTableAsset {
        DataTableAsset {
            header: ue_asset::UAssetHeader {
                folder_name: folder_name.to_string(),
                package_flags: 0,
                names: Vec::new(),
                names_referenced_from_export_data_count: 0,
                imports: Vec::new(),
                exports: Vec::new(),
                preload_dependencies: Vec::new(),
                data_resources: Vec::new(),
                trailing_null_bytes: 0,
            },
            row_struct_import: -1,
            row_struct_name: row_struct_name.to_string(),
            table_properties: BTreeMap::new(),
            rows: Vec::new(),
        }
    }

    fn soft_object_package_name<'a>(dt: &'a DataTableAsset, row_name: &str) -> Option<&'a str> {
        match dt.row(row_name)?.fields.get("Value")? {
            PropertyValue::SoftObject {
                package_name: (pkg_idx, _),
                ..
            } => dt.name_at(*pkg_idx),
            _ => None,
        }
    }

    #[test]
    fn location_logo_upgrades_generic_without_downgrading_or_clobbering_custom() {
        let mut tables = BinaryMenuTables::new();
        tables.insert(
            "TrackSelection/DT_TracksLocationsLogos".to_string(),
            empty_test_datatable(
                "/Game/Data/Database/Main/TrackSelection/DT_TracksLocationsLogos",
                "DBTexture",
            ),
        );
        tables.insert(
            "TrackSelection/DT_TracksLocationsBackgrounds".to_string(),
            empty_test_datatable(
                "/Game/Data/Database/Main/TrackSelection/DT_TracksLocationsBackgrounds",
                "DBTexture",
            ),
        );
        let mut loc_dt = empty_test_datatable(
            "/Game/Data/Database/Main/TrackSelection/DT_TracksLocations",
            "TrackLocationData",
        );
        loc_dt.upsert_row(DataTableRow::new("WrcgGermany", BTreeMap::new()));
        tables.insert("TrackSelection/DT_TracksLocations".to_string(), loc_dt);

        let entry = BinaryStageMenuEntry {
            stage_name: "WrcgDePanzerplatte".to_string(),
            variant_name: "WrcgDePanzerplatteFull".to_string(),
            display_name: "Arena Panzerplatte".to_string(),
            location_row: "WrcgGermany".to_string(),
            template_track_row: "WalesS4HafrenSouth".to_string(),
            template_variant_row: "WelesS4HafrenSouthFullForward".to_string(),
            length_km: 2.881,
        };
        let make_spec = |logo: &str| StageLocationSpec {
            display_name: "[MOD] Germany".to_string(),
            country_row: "Germany".to_string(),
            surface: "Tarmac".to_string(),
            logo_texture_path: logo.to_string(),
            background_texture_path: "/Game/Environments/Test/UI/T_Bg".to_string(),
        };

        // Absent row inserts the generic placeholder.
        ensure_custom_location_rows(
            &mut tables,
            &entry,
            &make_spec(STOCK_GENERIC_LOCATION_LOGO_PATH),
        )
        .unwrap();
        assert_eq!(
            soft_object_package_name(
                find_binary_table(&tables, "DT_TracksLocationsLogos").unwrap(),
                "WrcgGermany"
            ),
            Some(STOCK_GENERIC_LOCATION_LOGO_PATH)
        );

        // (a) Generic -> custom updates the row to the real WRCG logo.
        let custom_a = "/Game/Environments/WrcgDePanzerplatte/UI/T_WrcgDeLogo";
        ensure_custom_location_rows(&mut tables, &entry, &make_spec(custom_a)).unwrap();
        assert_eq!(
            soft_object_package_name(
                find_binary_table(&tables, "DT_TracksLocationsLogos").unwrap(),
                "WrcgGermany"
            ),
            Some(custom_a)
        );

        // (b) Custom -> generic (plain or package.asset form) does NOT downgrade.
        ensure_custom_location_rows(
            &mut tables,
            &entry,
            &make_spec(STOCK_GENERIC_LOCATION_LOGO_PATH),
        )
        .unwrap();
        ensure_custom_location_rows(
            &mut tables,
            &entry,
            &make_spec(&format!(
                "{STOCK_GENERIC_LOCATION_LOGO_PATH}.T_RallyPlateGeneric"
            )),
        )
        .unwrap();
        assert_eq!(
            soft_object_package_name(
                find_binary_table(&tables, "DT_TracksLocationsLogos").unwrap(),
                "WrcgGermany"
            ),
            Some(custom_a)
        );

        // (c) Custom A -> custom B keeps existing non-generic logo (preserving legacy menu-pak logos).
        let custom_b = "/Game/Environments/WrcgDeOther/UI/T_WrcgDeLogo";
        ensure_custom_location_rows(&mut tables, &entry, &make_spec(custom_b)).unwrap();
        assert_eq!(
            soft_object_package_name(
                find_binary_table(&tables, "DT_TracksLocationsLogos").unwrap(),
                "WrcgGermany"
            ),
            Some(custom_a)
        );
    }
}
