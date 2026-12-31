//! Transactional ACR stage + menu `DataTable` merger and installer.
//!
//! Guarantees safe, atomic deployment into ACR's `Saved/Paks` profile directory:
//! - Merges managed stage rows into binary UE 5.6 menu `DataTable`s (`DT_Levels`..`DT_TracksTextures`)
//!   preserving all unmanaged stock/third-party rows.
//! - Computes monotonic patch priority (`ue_iostore::patch_priority`) across stock & profile paks.
//! - Waits for Assetto Corsa Rally to exit (`is_acr_running`) under a `PidLock`.
//! - Backs up overwritten/superseded managed triplets with SHA-256 hashes before modifying anything.
//! - Automatically rolls back every staged/copied file and restores backups on any failure.
//! - Never touches official stock paks, unrelated mods, or other installed stages.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use stage_core::config::STAGE_PREFIX;
use stage_core::fs_ops::{
    PidLock, atomic_write_json, is_acr_running, random_hex, remove_dir_retry, sha256_file,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::Duration;
use ue_asset::{DataTableAsset, DataTableRow, PropertyValue, TextHistory, Usmap};
use ue_iostore::{
    IoStoreToc, TripletInfo, compress_container, needs_repack, patch_priority, scan_triplets,
};

use crate::datatable::{
    AI_TRACK_VARIANTS_CARS_DATA_STEM, BinaryMenuTables, MENU_MAIN_REL_DATA_PATH, MENU_TABLE_STEMS,
    binary_db_ref, data_dir_from_menu_dir, matches_track_or_prefix, matches_track_texture_name,
    read_binary_loading_screen_table, read_binary_menu_tables, table_stem,
    write_binary_loading_screen_table, write_binary_menu_tables,
};
use crate::maintenance::backup_root;

/// Canonical prefix for managed menu patch packages (`pakchunk99-WrcgZZStageMenu_<N>_P`).
pub const MENU_PACKAGE_PREFIX: &str = "pakchunk99-WrcgZZStageMenu";

const TRIPLET_EXTS: [&str; 3] = ["pak", "ucas", "utoc"];

/// Stage + optional menu inputs for [`deploy_stage_and_menu`].
#[derive(Debug, Clone)]
pub struct DeployStageSpec {
    /// Stage slug (e.g. `"panzerplatte"`, `"gb_ss1"`).
    pub slug: String,
    /// Path to the newly packed stage `.utoc` (must have sibling `.ucas` and `.pak`).
    pub stage_utoc_src: PathBuf,
    /// Optional pre-packed menu `.utoc` triplet (sibling `.ucas` and `.pak`).
    pub menu_utoc_src: Option<PathBuf>,
    /// Optional baseline binary menu `DataTable` directory (`DT_Levels`..`DT_TracksTextures`).
    pub baseline_menu_dir: Option<PathBuf>,
    /// Optional incoming binary menu `DataTable` directory containing this stage's rows.
    pub incoming_menu_dir: Option<PathBuf>,
    /// Managed track row names to upsert from `incoming_menu_dir` when merging binary menu tables.
    pub active_track_rows: Vec<String>,
}

/// Runtime options controlling transactional deployment into `acr_profile`.
#[derive(Debug, Clone)]
pub struct DeployOptions {
    pub tool_root: PathBuf,
    pub acr_profile: PathBuf,
    /// Optional stock ACR `Content/Paks` dir (read-only priority scan; never modified).
    pub acr_stock_paks: Option<PathBuf>,
    /// Optional `.usmap` path for binary menu `DataTable` merge.
    pub usmap_path: Option<PathBuf>,
    /// Wait for `acr.exe` to exit before touching `acr_profile` (`true` in production).
    pub wait_for_game_exit: bool,
}

/// Journal entry for a single file touched during a transactional deploy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeployBackupEntry {
    pub file_name: String,
    pub before_sha256: Option<String>,
}

/// Persistent transaction journal saved alongside backups for auditability & rollback.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeployJournal {
    pub deploy_id: String,
    pub slug: String,
    pub status: String,
    pub patch_priority: u64,
    pub profile: PathBuf,
    pub backups: Vec<DeployBackupEntry>,
    pub installed_files: Vec<String>,
}

/// Summary returned by [`deploy_stage_and_menu`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeployReport {
    pub deploy_id: String,
    pub slug: String,
    pub patch_priority: u64,
    pub stage_utoc_dst: PathBuf,
    pub menu_utoc_dst: Option<PathBuf>,
    pub merged_menu_tables: usize,
    pub superseded_files_removed: Vec<String>,
    pub backup_dir: PathBuf,
}

/// Merge incoming binary UE 5.6 menu `DataTable`s (`DT_Levels`..`DT_TracksTextures` and
/// `AI/DT_AITrackVariantsCarsData`) into `baseline` while preserving every unmanaged baseline row.
///
/// Tracks exact ownership across `DT_Tracks.Variants`, `DT_TracksVariants.Track`,
/// `DT_TracksVariants.CarsData`, `T_<Stage>_*` texture rows, and shared `DT_TracksLocations`
/// `Tracks` lists without prefix collisions (`SS1` never matches `SS1R`). When `managed_rows`
/// is empty, all incoming rows are upserted.
pub fn merge_binary_menu_tables(
    baseline: &BinaryMenuTables,
    incoming: &BinaryMenuTables,
    managed_rows: &[String],
) -> BinaryMenuTables {
    let owned_sets = collect_incoming_managed_sets(incoming, managed_rows);
    let mut merged = baseline.clone();
    for (rel, inc_table) in incoming {
        let stem = table_stem(rel);
        if let Some(dst_table) = merged.get_mut(rel) {
            if managed_rows.is_empty() {
                for row in &inc_table.rows {
                    upsert_row_remapping_names(dst_table, inc_table, row);
                }
                continue;
            }
            if stem == "DT_TracksLocations" {
                let target_locs = collect_target_location_by_track(incoming, managed_rows);
                strip_moved_tracks_from_other_locations(dst_table, &target_locs);
                merge_binary_location_rows(dst_table, inc_table, &owned_sets.locations);
                continue;
            }
            for row in &inc_table.rows {
                let should_upsert = match stem {
                    "DT_Tracks" => managed_rows.contains(&row.row_name),
                    "DT_TracksVariants" => owned_sets.variants.contains(&row.row_name),
                    AI_TRACK_VARIANTS_CARS_DATA_STEM => owned_sets.ai_rows.contains(&row.row_name),
                    "DT_TracksTextures" => owned_sets.textures.contains(&row.row_name),
                    "DT_TracksLocationsLogos" | "DT_TracksLocationsBackgrounds" => {
                        owned_sets.locations.contains(&row.row_name)
                    }
                    _ => managed_rows
                        .iter()
                        .any(|t| matches_track_or_prefix(&row.row_name, t)),
                };
                if should_upsert {
                    upsert_row_remapping_names(dst_table, inc_table, row);
                }
            }
        } else {
            merged.insert(rel.clone(), inc_table.clone());
        }
    }
    merged
}

/// Merge managed rows from `incoming` `DT_LoadingScreen` into `baseline` while preserving
/// every unmanaged stock or other-stage loading screen row.
#[must_use]
pub fn merge_binary_loading_screen(
    baseline: &DataTableAsset,
    incoming: &DataTableAsset,
    managed_rows: &[String],
) -> DataTableAsset {
    let mut merged = baseline.clone();
    for row in &incoming.rows {
        let should_upsert = managed_rows.is_empty()
            || managed_rows.iter().any(|t| {
                let map_matches = row.fields.get("MapName").is_some_and(|v| {
                    matches!(v, PropertyValue::Name { index, .. } if incoming.name_at(*index) == Some(t.as_str()))
                });
                matches_track_or_prefix(&row.row_name, t) || map_matches
            });
        if should_upsert {
            upsert_row_remapping_names(&mut merged, incoming, row);
        }
    }
    merged
}

fn remap_name_index(dst: &mut DataTableAsset, src: &DataTableAsset, index: i32) -> i32 {
    match src.name_at(index) {
        Some(name) => dst.ensure_name(name),
        None => index,
    }
}

fn remap_property_value_names(
    dst: &mut DataTableAsset,
    src: &DataTableAsset,
    val: &PropertyValue,
) -> PropertyValue {
    match val {
        PropertyValue::Name { index, number } => PropertyValue::Name {
            index: remap_name_index(dst, src, *index),
            number: *number,
        },
        PropertyValue::SoftObject {
            package_name: (p_idx, p_num),
            asset_name: (a_idx, a_num),
            sub_path,
        } => PropertyValue::SoftObject {
            package_name: (remap_name_index(dst, src, *p_idx), *p_num),
            asset_name: (remap_name_index(dst, src, *a_idx), *a_num),
            sub_path: sub_path.clone(),
        },
        PropertyValue::Text { flags, history } => {
            let new_history = match history {
                TextHistory::StringTableEntry {
                    table_id: (t_idx, t_num),
                    key,
                } => TextHistory::StringTableEntry {
                    table_id: (remap_name_index(dst, src, *t_idx), *t_num),
                    key: key.clone(),
                },
                TextHistory::None { .. } | TextHistory::Base { .. } => history.clone(),
            };
            PropertyValue::Text {
                flags: *flags,
                history: new_history,
            }
        }
        PropertyValue::GameplayTagContainer(tags) => PropertyValue::GameplayTagContainer(
            tags.iter()
                .map(|&(idx, num)| (remap_name_index(dst, src, idx), num))
                .collect(),
        ),
        PropertyValue::Optional(inner) => PropertyValue::Optional(
            inner
                .as_ref()
                .map(|v| Box::new(remap_property_value_names(dst, src, v))),
        ),
        PropertyValue::Struct {
            struct_type,
            fields,
        } => PropertyValue::Struct {
            struct_type: struct_type.clone(),
            fields: fields
                .iter()
                .map(|(k, v)| (k.clone(), remap_property_value_names(dst, src, v)))
                .collect(),
        },
        PropertyValue::Array(items) => PropertyValue::Array(
            items
                .iter()
                .map(|v| remap_property_value_names(dst, src, v))
                .collect(),
        ),
        PropertyValue::Map(entries) => PropertyValue::Map(
            entries
                .iter()
                .map(|(k, v)| {
                    (
                        remap_property_value_names(dst, src, k),
                        remap_property_value_names(dst, src, v),
                    )
                })
                .collect(),
        ),
        PropertyValue::Bool(_)
        | PropertyValue::Byte(_)
        | PropertyValue::Int8(_)
        | PropertyValue::Int16(_)
        | PropertyValue::Int32(_)
        | PropertyValue::Int64(_)
        | PropertyValue::UInt16(_)
        | PropertyValue::UInt32(_)
        | PropertyValue::UInt64(_)
        | PropertyValue::Float(_)
        | PropertyValue::Double(_)
        | PropertyValue::Str(_)
        | PropertyValue::Object(_)
        | PropertyValue::Vector2(_)
        | PropertyValue::Vector2f(_)
        | PropertyValue::Vector3(_)
        | PropertyValue::Vector3f(_)
        | PropertyValue::Rotator(_)
        | PropertyValue::Quat(_)
        | PropertyValue::IntPoint(_)
        | PropertyValue::IntVector(_)
        | PropertyValue::Color(_)
        | PropertyValue::LinearColor(_)
        | PropertyValue::Box { .. }
        | PropertyValue::Box2D { .. }
        | PropertyValue::Guid(_)
        | PropertyValue::PerPlatformFloat { .. }
        | PropertyValue::PerPlatformInt { .. }
        | PropertyValue::PerPlatformBool { .. }
        | PropertyValue::Zero => val.clone(),
    }
}

/// Upsert `row` from `src` into `dst`, recursively remapping every `FName` index from `src`'s
/// `NameMap` into `dst`'s `NameMap` so merged rows never carry dangling or shifted indices.
fn upsert_row_remapping_names(dst: &mut DataTableAsset, src: &DataTableAsset, row: &DataTableRow) {
    let remapped_fields = row
        .fields
        .iter()
        .map(|(k, v)| (k.clone(), remap_property_value_names(dst, src, v)))
        .collect();
    dst.upsert_row(DataTableRow {
        row_name: row.row_name.clone(),
        row_name_number: row.row_name_number,
        fields: remapped_fields,
    });
}

#[derive(Default)]
struct ManagedBinarySets {
    variants: BTreeSet<String>,
    ai_rows: BTreeSet<String>,
    textures: BTreeSet<String>,
    locations: BTreeSet<String>,
}

fn collect_incoming_managed_sets(
    incoming: &BinaryMenuTables,
    managed_rows: &[String],
) -> ManagedBinarySets {
    let mut sets = ManagedBinarySets::default();
    if managed_rows.is_empty() {
        return sets;
    }

    if let Some(tracks_dt) = incoming
        .iter()
        .find(|(k, _)| table_stem(k) == "DT_Tracks")
        .map(|(_, v)| v)
    {
        for track in managed_rows {
            let Some(row) = tracks_dt.row(track) else {
                continue;
            };
            if let Some(PropertyValue::Array(vars)) = row.fields.get("Variants") {
                for v in vars {
                    if let Some(("TracksVariants", name)) = binary_db_ref(tracks_dt, v) {
                        sets.variants.insert(name.to_string());
                    }
                }
            }
            if let Some(val) = row.fields.get("Location")
                && let Some(("TracksLocations", loc)) = binary_db_ref(tracks_dt, val)
            {
                sets.locations.insert(loc.to_string());
            }
        }
    }

    if let Some(vars_dt) = incoming
        .iter()
        .find(|(k, _)| table_stem(k) == "DT_TracksVariants")
        .map(|(_, v)| v)
    {
        for row in &vars_dt.rows {
            let linked = row
                .fields
                .get("Track")
                .and_then(|v| binary_db_ref(vars_dt, v))
                .is_some_and(|(tbl, trk)| {
                    tbl == "Tracks" && managed_rows.iter().any(|t| *t == trk)
                });
            if linked
                || managed_rows
                    .iter()
                    .any(|t| matches_track_or_prefix(&row.row_name, t))
            {
                sets.variants.insert(row.row_name.clone());
            }
        }
        for row in &vars_dt.rows {
            if !sets.variants.contains(&row.row_name) {
                continue;
            }
            if let Some(val) = row.fields.get("CarsData")
                && let Some(("AITrackVariantsCarsData", ai_row)) = binary_db_ref(vars_dt, val)
                && (sets.variants.contains(ai_row)
                    || managed_rows
                        .iter()
                        .any(|t| matches_track_or_prefix(ai_row, t)))
            {
                sets.ai_rows.insert(ai_row.to_string());
            }
        }
    }

    if let Some(ai_dt) = incoming
        .iter()
        .find(|(k, _)| table_stem(k) == AI_TRACK_VARIANTS_CARS_DATA_STEM)
        .map(|(_, v)| v)
    {
        for row in &ai_dt.rows {
            if sets.variants.contains(&row.row_name)
                || managed_rows
                    .iter()
                    .any(|t| matches_track_or_prefix(&row.row_name, t))
            {
                sets.ai_rows.insert(row.row_name.clone());
            }
        }
    }

    if let Some(tex_dt) = incoming
        .iter()
        .find(|(k, _)| table_stem(k) == "DT_TracksTextures")
        .map(|(_, v)| v)
    {
        for row in &tex_dt.rows {
            let matches_track = managed_rows
                .iter()
                .any(|t| matches_track_texture_name(&row.row_name, t));
            let matches_variant = sets
                .variants
                .iter()
                .any(|v| matches_track_texture_name(&row.row_name, v));
            if matches_track || matches_variant {
                sets.textures.insert(row.row_name.clone());
            }
        }
    }

    sets
}

fn collect_target_location_by_track(
    incoming: &BinaryMenuTables,
    managed_rows: &[String],
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Some(tracks_dt) = incoming
        .iter()
        .find(|(k, _)| table_stem(k) == "DT_Tracks")
        .map(|(_, v)| v)
    else {
        return out;
    };
    for track in managed_rows {
        if let Some(row) = tracks_dt.row(track)
            && let Some(val) = row.fields.get("Location")
            && let Some(("TracksLocations", loc)) = binary_db_ref(tracks_dt, val)
        {
            out.insert(track.clone(), loc.to_string());
        }
    }
    out
}

fn strip_moved_tracks_from_other_locations(
    dst: &mut DataTableAsset,
    target_locs: &BTreeMap<String, String>,
) {
    if target_locs.is_empty() {
        return;
    }
    let names = &dst.header.names;
    for loc_row in &mut dst.rows {
        let Some(PropertyValue::Array(items)) = loc_row.fields.get_mut("Tracks") else {
            continue;
        };
        items.retain(|item| {
            let PropertyValue::Struct {
                struct_type,
                fields,
            } = item
            else {
                return true;
            };
            if struct_type != "DBReference" {
                return true;
            }
            let tbl = match fields.get("Table") {
                Some(PropertyValue::Name { index, .. }) if *index >= 0 => {
                    names.get(*index as usize).map(String::as_str)
                }
                _ => None,
            };
            let trk = match fields.get("Row") {
                Some(PropertyValue::Name { index, .. }) if *index >= 0 => {
                    names.get(*index as usize).map(String::as_str)
                }
                _ => None,
            };
            if tbl == Some("Tracks")
                && let Some(track_name) = trk
                && let Some(new_loc) = target_locs.get(track_name)
            {
                return loc_row.row_name == *new_loc;
            }
            true
        });
    }
}

/// Filter a `BinaryMenuTables` map to the 8 managed `Data/Database/Main` menu tables so
/// untouched stock filter/grouper/difficulty tables are never re-serialized or shadowed.
#[must_use]
pub fn filter_managed_menu_tables(tables: &BinaryMenuTables) -> BinaryMenuTables {
    tables
        .iter()
        .filter(|(k, _)| MENU_TABLE_STEMS.contains(&table_stem(k)))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn merge_binary_location_rows(
    dst: &mut DataTableAsset,
    inc: &DataTableAsset,
    active_locations: &BTreeSet<String>,
) {
    for inc_row in &inc.rows {
        if !active_locations.contains(&inc_row.row_name) {
            continue;
        }
        let inc_track_refs: Vec<(String, String)> = match inc_row.fields.get("Tracks") {
            Some(PropertyValue::Array(items)) => items
                .iter()
                .filter_map(|item| {
                    binary_db_ref(inc, item).map(|(t, r)| (t.to_string(), r.to_string()))
                })
                .collect(),
            _ => Vec::new(),
        };
        if dst.row(&inc_row.row_name).is_none() {
            upsert_row_remapping_names(dst, inc, inc_row);
            continue;
        }
        let mut to_add = Vec::new();
        if let Some(dst_row) = dst.row(&inc_row.row_name) {
            let existing: BTreeSet<(String, String)> = match dst_row.fields.get("Tracks") {
                Some(PropertyValue::Array(items)) => items
                    .iter()
                    .filter_map(|item| {
                        binary_db_ref(dst, item).map(|(t, r)| (t.to_string(), r.to_string()))
                    })
                    .collect(),
                _ => BTreeSet::new(),
            };
            for pair in inc_track_refs {
                if !existing.contains(&pair) {
                    to_add.push(pair);
                }
            }
        }
        for (tbl, row_name) in to_add {
            let tbl_idx = dst.ensure_name(&tbl);
            let row_idx = dst.ensure_name(&row_name);
            let mut fields = BTreeMap::new();
            fields.insert(
                "Table".to_string(),
                PropertyValue::Name {
                    index: tbl_idx,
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
            let item = PropertyValue::Struct {
                struct_type: "DBReference".to_string(),
                fields,
            };
            if let Some(dst_row) = dst.row_mut(&inc_row.row_name)
                && let PropertyValue::Array(items) = dst_row
                    .fields
                    .entry("Tracks".to_string())
                    .or_insert_with(|| PropertyValue::Array(Vec::new()))
            {
                items.push(item);
            }
        }
    }
}

/// Compute the next monotonic patch priority across `acr_profile` and optional `acr_stock_paks`
/// for this stage slug and managed menu packages.
pub fn compute_next_deploy_priority(
    acr_profile: &Path,
    acr_stock_paks: Option<&Path>,
    slug: &str,
) -> Result<u64> {
    let mut managed_stems = HashSet::new();
    for t in scan_triplets(acr_profile)? {
        if is_managed_stage_stem(&t.stem, slug) || is_managed_menu_stem(&t.stem) {
            managed_stems.insert(t.stem);
        }
    }
    let mut scan_dirs: Vec<&Path> = vec![acr_profile];
    if let Some(stock) = acr_stock_paks
        && stock.is_dir()
    {
        scan_dirs.push(stock);
    }
    patch_priority(&scan_dirs, &managed_stems)
}

/// Transactionally merge (if binary menu inputs are provided), pack, and install a stage triplet
/// and optional menu triplet into `opts.acr_profile` with monotonic patch priority and automatic
/// rollback on any error.
pub fn deploy_stage_and_menu(spec: &DeployStageSpec, opts: &DeployOptions) -> Result<DeployReport> {
    deploy_stage_and_menu_inner(spec, opts, false, &|_| {})
}

/// Variant of [`deploy_stage_and_menu`] reporting `waiting_for_game` state transitions while
/// waiting for Assetto Corsa Rally to close.
pub fn deploy_stage_and_menu_with_game_wait_cb(
    spec: &DeployStageSpec,
    opts: &DeployOptions,
    on_waiting_for_game: &(dyn Fn(bool) + Sync),
) -> Result<DeployReport> {
    deploy_stage_and_menu_inner(spec, opts, false, on_waiting_for_game)
}

fn deploy_stage_and_menu_inner(
    spec: &DeployStageSpec,
    opts: &DeployOptions,
    fail_after_stage_install: bool,
    on_waiting_for_game: &(dyn Fn(bool) + Sync),
) -> Result<DeployReport> {
    if spec.slug.trim().is_empty() {
        bail!("DeployStageSpec.slug must not be empty");
    }
    verify_complete_triplet(&spec.stage_utoc_src)?;
    if let Some(ref menu_utoc) = spec.menu_utoc_src {
        verify_complete_triplet(menu_utoc)?;
    }

    fs::create_dir_all(&opts.acr_profile).with_context(|| {
        format!(
            "Failed to create ACR profile directory {}",
            opts.acr_profile.display()
        )
    })?;

    let _lock = acquire_deploy_lock(&opts.acr_profile)?;
    if opts.wait_for_game_exit {
        wait_for_acr_exit(on_waiting_for_game);
    }

    let deploy_id = format!("deploy-{}", random_hex(8));
    let priority = compute_next_deploy_priority(
        &opts.acr_profile,
        opts.acr_stock_paks.as_deref(),
        &spec.slug,
    )?;

    // Optional pure-Rust binary menu DataTable merge + retoc/IoStore pack into staging dir.
    let stage_work_dir = opts.acr_profile.join(format!(".{deploy_id}-staging"));
    let (resolved_menu_utoc, merged_menu_tables) =
        prepare_merged_menu_triplet(spec, opts, &stage_work_dir, priority)?;

    let stage_target_stem = format!("{STAGE_PREFIX}_{}_{priority}_P", spec.slug);
    let menu_target_stem = format!("{MENU_PACKAGE_PREFIX}_{priority}_P");

    let mut planned_copies: Vec<(PathBuf, PathBuf)> = Vec::new();
    collect_triplet_copy_plan(
        &spec.stage_utoc_src,
        &opts.acr_profile,
        &stage_target_stem,
        &mut planned_copies,
    )?;
    if let Some(ref menu_src) = resolved_menu_utoc {
        collect_triplet_copy_plan(
            menu_src,
            &opts.acr_profile,
            &menu_target_stem,
            &mut planned_copies,
        )?;
    }

    let superseded = find_superseded_managed_files(
        &opts.acr_profile,
        &spec.slug,
        &stage_target_stem,
        resolved_menu_utoc
            .is_some()
            .then_some(menu_target_stem.as_str()),
    )?;

    let b_dir = backup_root(&opts.acr_profile)?.join(&deploy_id);
    let result = execute_transactional_install(
        &TransactionPlan {
            deploy_id: &deploy_id,
            slug: &spec.slug,
            priority,
            profile: &opts.acr_profile,
            backup_dir: &b_dir,
            planned_copies: &planned_copies,
            superseded_files: &superseded,
            fail_after_stage_install,
        },
        &stage_target_stem,
        resolved_menu_utoc
            .is_some()
            .then_some(menu_target_stem.as_str()),
        merged_menu_tables,
    );

    if stage_work_dir.is_dir() {
        let _ = remove_dir_retry(&stage_work_dir);
    }
    result
}

struct TransactionPlan<'a> {
    deploy_id: &'a str,
    slug: &'a str,
    priority: u64,
    profile: &'a Path,
    backup_dir: &'a Path,
    planned_copies: &'a [(PathBuf, PathBuf)],
    superseded_files: &'a [String],
    fail_after_stage_install: bool,
}

fn execute_transactional_install(
    plan: &TransactionPlan<'_>,
    stage_target_stem: &str,
    menu_target_stem: Option<&str>,
    merged_menu_tables: usize,
) -> Result<DeployReport> {
    let before_dir = plan.backup_dir.join("before");
    fs::create_dir_all(&before_dir)?;

    // 1. Back up every target or superseded file that currently exists in `profile`.
    let mut files_to_backup: BTreeMap<String, PathBuf> = BTreeMap::new();
    for (_, dst) in plan.planned_copies {
        if dst.is_file()
            && let Some(fname) = dst.file_name().and_then(|n| n.to_str())
        {
            files_to_backup.insert(fname.to_string(), dst.clone());
        }
    }
    for fname in plan.superseded_files {
        let live = plan.profile.join(fname);
        if live.is_file() {
            files_to_backup.insert(fname.clone(), live);
        }
    }

    let mut backups = Vec::with_capacity(files_to_backup.len());
    for (fname, live_path) in &files_to_backup {
        fs::copy(live_path, before_dir.join(fname))?;
        backups.push(DeployBackupEntry {
            file_name: fname.clone(),
            before_sha256: Some(sha256_file(live_path)?),
        });
    }

    let mut journal = DeployJournal {
        deploy_id: plan.deploy_id.to_string(),
        slug: plan.slug.to_string(),
        status: "applying".to_string(),
        patch_priority: plan.priority,
        profile: plan.profile.to_path_buf(),
        backups,
        installed_files: Vec::new(),
    };
    let journal_path = plan.backup_dir.join("journal.json");
    atomic_write_json(&journal_path, &journal)?;

    // 2. Stage and atomically rename new triplets, then prune superseded older generations.
    let mut placed_files: Vec<PathBuf> = Vec::new();
    let apply_res: Result<()> = (|| {
        for (idx, (src, dst)) in plan.planned_copies.iter().enumerate() {
            if plan.fail_after_stage_install && idx == 3 {
                bail!("Simulated mid-transaction failure after stage triplet install");
            }
            let tmp = dst.with_extension("wr_deploy_tmp");
            fs::copy(src, &tmp).with_context(|| {
                format!("Failed staging {} -> {}", src.display(), tmp.display())
            })?;
            fs::rename(&tmp, dst).with_context(|| {
                format!("Failed committing {} -> {}", tmp.display(), dst.display())
            })?;
            placed_files.push(dst.clone());
        }
        for fname in plan.superseded_files {
            let old = plan.profile.join(fname);
            if old.is_file() {
                fs::remove_file(&old)?;
            }
        }
        Ok(())
    })();

    if let Err(err) = apply_res {
        rollback_failed_transaction(plan.profile, &before_dir, &journal.backups, &placed_files)?;
        journal.status = "rolled_back".to_string();
        let _ = atomic_write_json(&journal_path, &journal);
        return Err(err);
    }

    journal.installed_files = placed_files
        .iter()
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_string))
        .collect();
    journal.status = "applied".to_string();
    atomic_write_json(&journal_path, &journal)?;

    if let Err(err) = crate::maintenance::prune_backup_snapshots(
        plan.profile,
        crate::maintenance::DEFAULT_BACKUP_RETENTION_PER_STAGE,
    ) {
        eprintln!(
            "[rust-exporter] warning: failed to prune old backup snapshots in {}: {err:#}",
            plan.profile.display()
        );
    }

    Ok(DeployReport {
        deploy_id: plan.deploy_id.to_string(),
        slug: plan.slug.to_string(),
        patch_priority: plan.priority,
        stage_utoc_dst: plan.profile.join(format!("{stage_target_stem}.utoc")),
        menu_utoc_dst: menu_target_stem.map(|s| plan.profile.join(format!("{s}.utoc"))),
        merged_menu_tables,
        superseded_files_removed: plan.superseded_files.to_vec(),
        backup_dir: plan.backup_dir.to_path_buf(),
    })
}

fn rollback_failed_transaction(
    profile: &Path,
    before_dir: &Path,
    backups: &[DeployBackupEntry],
    placed_files: &[PathBuf],
) -> Result<()> {
    // Clean any temporary staging leftovers and newly placed files that did not exist before.
    let backed_up_names: HashSet<&str> = backups.iter().map(|b| b.file_name.as_str()).collect();
    for placed in placed_files {
        let tmp = placed.with_extension("wr_deploy_tmp");
        if tmp.is_file() {
            let _ = fs::remove_file(&tmp);
        }
        let is_preexisting = placed
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| backed_up_names.contains(n));
        if !is_preexisting && placed.is_file() {
            let _ = fs::remove_file(placed);
        }
    }

    // Restore every backed-up pre-existing file atomically and verify its SHA-256.
    for entry in backups {
        let backup_src = before_dir.join(&entry.file_name);
        if !backup_src.is_file() {
            continue;
        }
        if let Some(ref expected) = entry.before_sha256 {
            let actual = sha256_file(&backup_src)?;
            if &actual != expected {
                bail!(
                    "Backup SHA-256 mismatch during rollback of {}",
                    entry.file_name
                );
            }
        }
        let live = profile.join(&entry.file_name);
        let tmp = live.with_extension("wr_rb_tmp");
        fs::copy(&backup_src, &tmp)?;
        fs::rename(&tmp, &live)?;
    }
    Ok(())
}

fn prepare_merged_menu_triplet(
    spec: &DeployStageSpec,
    opts: &DeployOptions,
    staging_dir: &Path,
    priority: u64,
) -> Result<(Option<PathBuf>, usize)> {
    if let Some(ref menu_utoc) = spec.menu_utoc_src {
        return Ok((Some(menu_utoc.clone()), 0));
    }
    let (Some(base_dir), Some(inc_dir)) = (&spec.baseline_menu_dir, &spec.incoming_menu_dir) else {
        return Ok((None, 0));
    };

    let usmap_path = opts
        .usmap_path
        .clone()
        .unwrap_or_else(|| opts.tool_root.join("bin").join("acr_stage.usmap"));
    let usmap = Usmap::open(&usmap_path)?;
    let baseline = read_binary_menu_tables(base_dir, &usmap)?;
    let incoming = read_binary_menu_tables(inc_dir, &usmap)?;
    let merged = filter_managed_menu_tables(&merge_binary_menu_tables(
        &baseline,
        &incoming,
        &spec.active_track_rows,
    ));
    let mut table_count = merged.len();

    let legacy_root = staging_dir.join("legacy");
    let content_data_out = legacy_root.join("acr").join("Content").join("Data");
    let menu_out_dir = content_data_out.join(MENU_MAIN_REL_DATA_PATH);
    write_binary_menu_tables(&merged, &menu_out_dir, &usmap)?;

    // Also merge sibling Data/UI/Datatable/DT_LoadingScreen.uasset when present.
    let base_ls = data_dir_from_menu_dir(base_dir)
        .map(|d| read_binary_loading_screen_table(&d, &usmap))
        .transpose()?
        .flatten();
    let inc_ls = data_dir_from_menu_dir(inc_dir)
        .map(|d| read_binary_loading_screen_table(&d, &usmap))
        .transpose()?
        .flatten();
    match (base_ls, inc_ls) {
        (Some(base_dt), Some(inc_dt)) => {
            let merged_ls = merge_binary_loading_screen(&base_dt, &inc_dt, &spec.active_track_rows);
            write_binary_loading_screen_table(&merged_ls, &content_data_out, &usmap)?;
            table_count += 1;
        }
        (None, Some(inc_dt)) => {
            write_binary_loading_screen_table(&inc_dt, &content_data_out, &usmap)?;
            table_count += 1;
        }
        _ => {}
    }

    let retoc = opts.tool_root.join("bin").join("retoc").join("retoc.exe");
    if !retoc.is_file() {
        return Ok((None, table_count));
    }
    if let Err(err) = preserve_extra_menu_packages(&retoc, opts, staging_dir, &legacy_root) {
        eprintln!(
            "[rust-exporter] warning: failed preserving extra packages from existing StageMenu container: {err:#}"
        );
    }

    let raw_utoc = staging_dir.join(format!("{MENU_PACKAGE_PREFIX}_{priority}_raw.utoc"));
    let final_utoc = staging_dir.join(format!("{MENU_PACKAGE_PREFIX}_{priority}_P.utoc"));
    let output = Command::new(&retoc)
        .args(["to-zen", "--version", "UE5_6"])
        .arg(&legacy_root)
        .arg(&raw_utoc)
        .output()
        .with_context(|| format!("Failed to invoke {}", retoc.display()))?;
    if !output.status.success() {
        bail!(
            "retoc to-zen menu pack failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    compress_container(&raw_utoc, &final_utoc, 6)?;
    let raw_pak = raw_utoc.with_extension("pak");
    if raw_pak.is_file() {
        fs::rename(&raw_pak, final_utoc.with_extension("pak"))?;
    }
    let toc = IoStoreToc::open(&final_utoc)?;
    if needs_repack(&toc) {
        bail!(
            "Packed menu container {} failed bootstrap validation",
            final_utoc.display()
        );
    }
    Ok((Some(final_utoc), table_count))
}

fn find_highest_installed_menu_triplet(profile: &Path) -> Result<Option<TripletInfo>> {
    Ok(scan_triplets(profile)?
        .into_iter()
        .filter(|t| t.complete && is_managed_menu_stem(&t.stem))
        .max_by(|a, b| {
            a.priority
                .cmp(&b.priority)
                .then_with(|| a.stem.cmp(&b.stem))
        }))
}

fn preserve_extra_menu_packages(
    retoc: &Path,
    opts: &DeployOptions,
    staging_dir: &Path,
    legacy_root: &Path,
) -> Result<usize> {
    let Some(prev) = find_highest_installed_menu_triplet(&opts.acr_profile)? else {
        return Ok(0);
    };
    if let Err(err) = IoStoreToc::open(&prev.utoc) {
        eprintln!(
            "[rust-exporter] warning: skipping extra-package preservation from unreadable {}: {err:#}",
            prev.stem
        );
        return Ok(0);
    }
    let Some(stock_paks) = opts.acr_stock_paks.as_deref() else {
        eprintln!(
            "[rust-exporter] warning: cannot preserve extra packages from {}: acr_stock_paks not configured",
            prev.stem
        );
        return Ok(0);
    };
    let global_utoc = stock_paks.join("global.utoc");
    let global_ucas = stock_paks.join("global.ucas");
    if !global_utoc.is_file() || !global_ucas.is_file() {
        eprintln!(
            "[rust-exporter] warning: cannot preserve extra packages from {}: missing global.utoc/global.ucas in {}",
            prev.stem,
            stock_paks.display()
        );
        return Ok(0);
    }

    let extract_src = staging_dir.join("prev-menu-src");
    let extract_out = staging_dir.join("prev-menu-extracted");
    let res = (|| -> Result<usize> {
        fs::create_dir_all(&extract_src)?;
        fs::create_dir_all(&extract_out)?;
        fs::copy(&global_utoc, extract_src.join("global.utoc"))?;
        fs::copy(&global_ucas, extract_src.join("global.ucas"))?;
        for ext in TRIPLET_EXTS {
            fs::copy(
                prev.utoc.with_extension(ext),
                extract_src.join(format!("{}.{ext}", prev.stem)),
            )?;
        }
        let output = Command::new(retoc)
            .args([
                "to-legacy",
                "--version",
                "UE5_6",
                "--no-shaders",
                "--no-script-objects",
            ])
            .arg(&extract_src)
            .arg(&extract_out)
            .output()
            .with_context(|| format!("Failed to invoke {}", retoc.display()))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let detail = if stderr.trim().is_empty() {
                stdout.trim()
            } else {
                stderr.trim()
            };
            bail!("retoc to-legacy failed for {}: {detail}", prev.stem);
        }
        let preserved = copy_non_colliding_packages(&extract_out, legacy_root)?;
        if preserved > 0 {
            eprintln!(
                "[rust-exporter] preserved {preserved} non-colliding extra package(s) from {}",
                prev.stem
            );
        }
        Ok(preserved)
    })();

    for dir in [&extract_src, &extract_out] {
        if dir.is_dir() {
            let _ = remove_dir_retry(dir);
        }
    }
    res
}

fn collect_relative_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_relative_files(root, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(root)
                .with_context(|| format!("Path {} outside {}", path.display(), root.display()))?;
            out.push(rel.to_path_buf());
        }
    }
    Ok(())
}

fn normalized_package_key(rel: &Path) -> String {
    rel.with_extension("")
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase()
}

fn is_ue_primary_ext(rel: &Path) -> bool {
    rel.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("uasset") || e.eq_ignore_ascii_case("umap"))
}

fn is_ue_sidecar_ext(rel: &Path) -> bool {
    rel.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        e.eq_ignore_ascii_case("uexp")
            || e.eq_ignore_ascii_case("ubulk")
            || e.eq_ignore_ascii_case("uptnl")
    })
}

fn copy_non_colliding_packages(extra_root: &Path, dst_root: &Path) -> Result<usize> {
    let mut generated_files = Vec::new();
    collect_relative_files(dst_root, dst_root, &mut generated_files)?;
    let generated_packages: HashSet<String> = generated_files
        .iter()
        .map(|rel| normalized_package_key(rel))
        .collect();

    let mut extra_files = Vec::new();
    collect_relative_files(extra_root, extra_root, &mut extra_files)?;
    let mut by_package: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for rel in extra_files {
        by_package
            .entry(normalized_package_key(&rel))
            .or_default()
            .push(rel);
    }

    let mut preserved = 0usize;
    for (pkg_key, rel_files) in by_package {
        if generated_packages.contains(&pkg_key) {
            continue;
        }
        let has_sidecar = rel_files.iter().any(|r| is_ue_sidecar_ext(r));
        let has_primary = rel_files.iter().any(|r| is_ue_primary_ext(r));
        if has_sidecar && !has_primary {
            continue;
        }
        for rel in rel_files {
            let src = extra_root.join(&rel);
            let dst = dst_root.join(&rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::copy(&src, &dst).with_context(|| {
                format!(
                    "Failed preserving extra menu file {} -> {}",
                    src.display(),
                    dst.display()
                )
            })?;
        }
        preserved += 1;
    }
    Ok(preserved)
}

fn verify_complete_triplet(utoc_path: &Path) -> Result<()> {
    for ext in TRIPLET_EXTS {
        let p = utoc_path.with_extension(ext);
        if !p.is_file() {
            bail!(
                "Incomplete IoStore container triplet: missing {}",
                p.display()
            );
        }
    }
    Ok(())
}

fn collect_triplet_copy_plan(
    src_utoc: &Path,
    profile: &Path,
    target_stem: &str,
    out: &mut Vec<(PathBuf, PathBuf)>,
) -> Result<()> {
    verify_complete_triplet(src_utoc)?;
    for ext in TRIPLET_EXTS {
        out.push((
            src_utoc.with_extension(ext),
            profile.join(format!("{target_stem}.{ext}")),
        ));
    }
    Ok(())
}

fn find_superseded_managed_files(
    profile: &Path,
    slug: &str,
    keep_stage_stem: &str,
    keep_menu_stem: Option<&str>,
) -> Result<Vec<String>> {
    let mut superseded = Vec::new();
    for entry in fs::read_dir(profile)? {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if !TRIPLET_EXTS.iter().any(|e| e.eq_ignore_ascii_case(ext)) {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let is_old_stage = is_managed_stage_stem(stem, slug) && stem != keep_stage_stem;
        let is_old_menu =
            keep_menu_stem.is_some_and(|keep| is_managed_menu_stem(stem) && stem != keep);
        if is_old_stage || is_old_menu {
            superseded.push(fname.to_string());
        }
    }
    superseded.sort();
    Ok(superseded)
}

fn is_managed_stage_stem(stem: &str, slug: &str) -> bool {
    let exact = format!("{STAGE_PREFIX}_{slug}_P");
    if stem == exact {
        return true;
    }
    let prefix = format!("{STAGE_PREFIX}_{slug}_");
    stem.strip_prefix(&prefix)
        .and_then(|rest| rest.strip_suffix("_P"))
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

pub(crate) fn is_managed_menu_stem(stem: &str) -> bool {
    let exact = format!("{MENU_PACKAGE_PREFIX}_P");
    if stem == exact {
        return true;
    }
    let prefix = format!("{MENU_PACKAGE_PREFIX}_");
    stem.strip_prefix(&prefix)
        .and_then(|rest| rest.strip_suffix("_P"))
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

fn acquire_deploy_lock(profile: &Path) -> Result<PidLock> {
    let parent = profile
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Profile path has no parent: {}", profile.display()))?;
    PidLock::acquire(parent.join(".wrcg-deploy.lock"))
}

fn wait_for_acr_exit(on_waiting_for_game: &(dyn Fn(bool) + Sync)) {
    let mut waited = false;
    while is_acr_running() {
        if !waited {
            on_waiting_for_game(true);
            waited = true;
        }
        eprintln!("Waiting for Assetto Corsa Rally to close before deploying...");
        thread::sleep(Duration::from_secs(2));
    }
    if waited {
        on_waiting_for_game(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_dummy_triplet(dir: &Path, stem: &str, payload: &[u8]) -> PathBuf {
        fs::create_dir_all(dir).unwrap();
        for ext in TRIPLET_EXTS {
            fs::write(dir.join(format!("{stem}.{ext}")), payload).unwrap();
        }
        dir.join(format!("{stem}.utoc"))
    }

    #[test]
    fn transactional_deploy_bumps_priority_preserves_foreign_mods_and_prunes_old_generation() {
        let root = std::env::temp_dir().join(format!("acr_deploy_test_{}", random_hex(6)));
        let profile = root.join("Saved").join("Paks");
        let stock = root.join("StockPaks");
        let build_out = root.join("build_out");
        fs::create_dir_all(&profile).unwrap();
        fs::create_dir_all(&stock).unwrap();

        // Pre-populate: 1 foreign mod at priority 7, 1 other WRCG stage at priority 3,
        // 1 older generation of our stage + menu at priority 3, and 1 stock pak.
        write_dummy_triplet(&stock, "pakchunk0-Windows", b"stock");
        write_dummy_triplet(&profile, "pakchunk99-OtherMod_7_P", b"foreign-mod");
        write_dummy_triplet(
            &profile,
            "pakchunk99-WrcgZZStage_es_ss1_3_P",
            b"other-stage",
        );
        write_dummy_triplet(&profile, "pakchunk99-WrcgZZStage_gb_ss1_3_P", b"old-gb-ss1");
        write_dummy_triplet(&profile, "pakchunk99-WrcgZZStageMenu_3_P", b"old-menu");

        let new_stage_utoc = write_dummy_triplet(&build_out, "stage_src", b"new-gb-ss1-v2");
        let new_menu_utoc = write_dummy_triplet(&build_out, "menu_src", b"new-menu-v2");

        let spec = DeployStageSpec {
            slug: "gb_ss1".into(),
            stage_utoc_src: new_stage_utoc,
            menu_utoc_src: Some(new_menu_utoc),
            baseline_menu_dir: None,
            incoming_menu_dir: None,
            active_track_rows: vec!["WrcgGbHafren".into()],
        };
        let opts = DeployOptions {
            tool_root: root.clone(),
            acr_profile: profile.clone(),
            acr_stock_paks: Some(stock.clone()),
            usmap_path: None,
            wait_for_game_exit: false,
        };

        let report = deploy_stage_and_menu(&spec, &opts).unwrap();
        // Foreign mod is at priority 7 -> our new monotonic priority MUST be 8!
        assert_eq!(report.patch_priority, 8);
        assert_eq!(
            report.stage_utoc_dst,
            profile.join("pakchunk99-WrcgZZStage_gb_ss1_8_P.utoc")
        );
        assert_eq!(
            report.menu_utoc_dst,
            Some(profile.join("pakchunk99-WrcgZZStageMenu_8_P.utoc"))
        );
        assert_eq!(fs::read(&report.stage_utoc_dst).unwrap(), b"new-gb-ss1-v2");
        assert_eq!(
            fs::read(report.menu_utoc_dst.as_ref().unwrap()).unwrap(),
            b"new-menu-v2"
        );

        // Old generation of gb_ss1 + old menu were pruned; foreign mod, other stage, and stock untouched!
        assert!(
            !profile
                .join("pakchunk99-WrcgZZStage_gb_ss1_3_P.utoc")
                .exists()
        );
        assert!(!profile.join("pakchunk99-WrcgZZStageMenu_3_P.utoc").exists());
        assert_eq!(
            fs::read(profile.join("pakchunk99-OtherMod_7_P.utoc")).unwrap(),
            b"foreign-mod"
        );
        assert_eq!(
            fs::read(profile.join("pakchunk99-WrcgZZStage_es_ss1_3_P.utoc")).unwrap(),
            b"other-stage"
        );
        assert_eq!(
            fs::read(stock.join("pakchunk0-Windows.utoc")).unwrap(),
            b"stock"
        );

        let _ = remove_dir_retry(&root);
    }

    #[test]
    fn transactional_deploy_rolls_back_cleanly_on_mid_transaction_failure() {
        let root = std::env::temp_dir().join(format!("acr_deploy_rb_{}", random_hex(6)));
        let profile = root.join("Saved").join("Paks");
        let build_out = root.join("build_out");
        fs::create_dir_all(&profile).unwrap();

        write_dummy_triplet(&profile, "pakchunk99-WrcgZZStage_gb_ss1_2_P", b"good-v1");
        write_dummy_triplet(&profile, "pakchunk99-WrcgZZStageMenu_2_P", b"good-menu-v1");
        let new_stage_utoc = write_dummy_triplet(&build_out, "stage_src", b"new-stage-v2");
        let new_menu_utoc = write_dummy_triplet(&build_out, "menu_src", b"new-menu-v2");

        let spec = DeployStageSpec {
            slug: "gb_ss1".into(),
            stage_utoc_src: new_stage_utoc,
            menu_utoc_src: Some(new_menu_utoc),
            baseline_menu_dir: None,
            incoming_menu_dir: None,
            active_track_rows: Vec::new(),
        };
        let opts = DeployOptions {
            tool_root: root.clone(),
            acr_profile: profile.clone(),
            acr_stock_paks: None,
            usmap_path: None,
            wait_for_game_exit: false,
        };

        let err = deploy_stage_and_menu_inner(&spec, &opts, true, &|_| {}).unwrap_err();
        assert!(
            err.to_string()
                .contains("Simulated mid-transaction failure")
        );

        // Rollback MUST have removed newly placed v2 stage files AND preserved original v1 stage & menu!
        assert!(
            !profile
                .join("pakchunk99-WrcgZZStage_gb_ss1_2_P.wr_deploy_tmp")
                .exists()
        );
        assert_eq!(
            fs::read(profile.join("pakchunk99-WrcgZZStage_gb_ss1_2_P.utoc")).unwrap(),
            b"good-v1"
        );
        assert_eq!(
            fs::read(profile.join("pakchunk99-WrcgZZStageMenu_2_P.utoc")).unwrap(),
            b"good-menu-v1"
        );

        let _ = remove_dir_retry(&root);
    }

    #[test]
    fn binary_menu_table_merge_preserves_stock_rows_and_upserts_managed_track() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let menu_dir =
            root.join("work/acr/mods/selected_stages/legacy/acr/Content/Data/Database/Main");
        let usmap_path = root.join("bin/acr_stage.usmap");
        if !menu_dir.is_dir() || !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let incoming = read_binary_menu_tables(&menu_dir, &usmap).unwrap();
        let mut baseline = incoming.clone();
        // Remove one track from baseline DT_Levels & DT_Tracks, then verify merge restores it while preserving all others.
        let sample_track = incoming
            .values()
            .find(|t| t.header.folder_name.ends_with("DT_Tracks"))
            .and_then(|t| t.rows.last())
            .map(|r| r.row_name.clone())
            .unwrap();
        let before_count = incoming
            .values()
            .find(|t| t.header.folder_name.ends_with("DT_Tracks"))
            .unwrap()
            .rows
            .len();

        for table in baseline.values_mut() {
            if table.header.folder_name.ends_with("DT_Tracks") {
                table.remove_row(&sample_track);
            }
        }
        let merged =
            merge_binary_menu_tables(&baseline, &incoming, std::slice::from_ref(&sample_track));
        let merged_tracks = merged
            .values()
            .find(|t| t.header.folder_name.ends_with("DT_Tracks"))
            .unwrap();
        assert_eq!(merged_tracks.rows.len(), before_count);
        assert!(merged_tracks.row(&sample_track).is_some());
    }

    fn extract_stock_tables_to_temp() -> Option<(PathBuf, Usmap)> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let retoc = root.join("bin/retoc/retoc.exe");
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Ok(installs) = stage_core::config::InstallsConfig::load(&root) else {
            return None;
        };
        let stock_paks = installs.acr_stock_paks();
        if !retoc.is_file()
            || !usmap_path.is_file()
            || !stock_paks.join("pakchunk1-Windows.utoc").is_file()
        {
            return None;
        }
        let dir = std::env::temp_dir().join(format!("acr_deploy_merge_{}", random_hex(6)));
        fs::create_dir_all(&dir).unwrap();
        for filter in [
            "DT_LoadingScreen",
            "DT_AITrackVariantsCarsData",
            "DT_Tracks",
            "DT_Levels",
        ] {
            let out = Command::new(&retoc)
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
                .unwrap();
            assert!(out.status.success());
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        Some((dir, usmap))
    }

    #[test]
    fn binary_merge_keeps_variants_textures_ai_and_loading_screen_without_prefix_collision() {
        let Some((dir, usmap)) = extract_stock_tables_to_temp() else {
            return;
        };
        let data_dir = dir.join("acr/Content/Data");
        let menu_dir = data_dir.join(MENU_MAIN_REL_DATA_PATH);
        let baseline = read_binary_menu_tables(&menu_dir, &usmap).unwrap();
        let base_ls = read_binary_loading_screen_table(&data_dir, &usmap)
            .unwrap()
            .unwrap();

        let mut incoming = baseline.clone();
        let mut inc_ls = base_ls.clone();
        let stage = "WrcgDePanzerplatte";
        let variant = "WrcgDePanzerplatteFull";
        crate::datatable::register_stage_in_binary_menu_with_extras(
            &mut incoming,
            Some(&mut inc_ls),
            &crate::datatable::BinaryStageMenuEntry {
                stage_name: stage.into(),
                variant_name: variant.into(),
                display_name: "Panzerplatte".into(),
                location_row: "Wales".into(),
                template_track_row: "WalesS4HafrenSouth".into(),
                template_variant_row: "WelesS4HafrenSouthFullForward".into(),
                length_km: 2.87,
            },
            &crate::datatable::BinaryStageMenuExtras {
                loading_screen: Some(crate::datatable::StageLoadingScreenSpec {
                    map_name: stage.into(),
                    texture_package_path: crate::datatable::stage_loading_screen_texture_path(
                        stage, stage,
                    ),
                }),
                ui_textures: Some(crate::datatable::StageUiTexturesSpec {
                    background_texture_path: Some(format!(
                        "/Game/Environments/{stage}/UI/T_{stage}_Background"
                    )),
                    card_texture_path: Some(format!(
                        "/Game/Environments/{stage}/UI/T_{stage}_Card"
                    )),
                    lobby_texture_path: Some(format!(
                        "/Game/Environments/{stage}/UI/T_{stage}_Lobby"
                    )),
                }),
                ai_times: Some(crate::datatable::AiTargetTimesSpec::new(
                    "Tarmac",
                    vec![0.96, 0.96, 0.95],
                )),
                location_spec: None,
                track_metadata: None,
            },
        )
        .unwrap();

        let managed = vec![stage.to_string()];
        let merged = merge_binary_menu_tables(&baseline, &incoming, &managed);
        let merged_ls = merge_binary_loading_screen(&base_ls, &inc_ls, &managed);

        assert!(
            merged["TrackSelection/DT_Tracks.uasset"]
                .row(stage)
                .is_some()
        );
        assert!(
            merged["TrackSelection/DT_TracksVariants.uasset"]
                .row(variant)
                .is_some()
        );
        assert!(
            merged["AI/DT_AITrackVariantsCarsData.uasset"]
                .row(variant)
                .is_some()
        );
        assert!(
            merged["TrackSelection/DT_TracksTextures.uasset"]
                .row("T_WrcgDePanzerplatte_Card")
                .is_some()
        );
        assert!(merged_ls.row(stage).is_some());

        let loc_dt = &merged["TrackSelection/DT_TracksLocations.uasset"];
        let base_wales = baseline["TrackSelection/DT_TracksLocations.uasset"]
            .row("Wales")
            .unwrap();
        let base_len = match base_wales.fields.get("Tracks").unwrap() {
            PropertyValue::Array(a) => a.len(),
            _ => 0,
        };
        let merged_len = match loc_dt.row("Wales").unwrap().fields.get("Tracks").unwrap() {
            PropertyValue::Array(a) => a.len(),
            _ => 0,
        };
        assert_eq!(merged_len, base_len + 1);
        assert_merged_tables_roundtrip_fnames(
            &merged, &incoming, &merged_ls, &inc_ls, stage, &usmap,
        );
        let _ = remove_dir_retry(&dir);
    }

    fn assert_merged_tables_roundtrip_fnames(
        merged: &BinaryMenuTables,
        incoming: &BinaryMenuTables,
        merged_ls: &DataTableAsset,
        inc_ls: &DataTableAsset,
        stage: &str,
        usmap: &Usmap,
    ) {
        for (rel, merged_dt) in merged {
            let inc_dt = &incoming[rel];
            let (uasset, uexp) = merged_dt.to_bytes(usmap).unwrap();
            let rt_dt = DataTableAsset::from_bytes(&uasset, &uexp, usmap).unwrap();
            assert_eq!(rt_dt.rows.len(), merged_dt.rows.len(), "{rel} row count");
            if rel.ends_with("DT_TracksLocations.uasset") {
                for row in &rt_dt.rows {
                    for (field, val) in &row.fields {
                        assert_fnames_in_bounds(
                            &rt_dt,
                            val,
                            &format!("{rel}::{}::{field}", row.row_name),
                        );
                    }
                }
                continue;
            }
            for inc_row in &inc_dt.rows {
                let Some(rt_row) = rt_dt.row(&inc_row.row_name) else {
                    continue;
                };
                for (field, inc_val) in &inc_row.fields {
                    let rt_val = rt_row.fields.get(field).expect("merged field missing");
                    assert_fnames_match(
                        &rt_dt,
                        rt_val,
                        inc_dt,
                        inc_val,
                        &format!("{rel}::{}::{field}", inc_row.row_name),
                    );
                }
            }
        }
        let (ls_uasset, ls_uexp) = merged_ls.to_bytes(usmap).unwrap();
        let rt_ls = DataTableAsset::from_bytes(&ls_uasset, &ls_uexp, usmap).unwrap();
        let rt_ls_row = rt_ls.row(stage).unwrap();
        for (field, inc_val) in &inc_ls.row(stage).unwrap().fields {
            assert_fnames_match(
                &rt_ls,
                rt_ls_row.fields.get(field).unwrap(),
                inc_ls,
                inc_val,
                &format!("DT_LoadingScreen::{stage}::{field}"),
            );
        }
    }

    fn assert_fnames_in_bounds(dt: &DataTableAsset, val: &PropertyValue, ctx: &str) {
        match val {
            PropertyValue::Name { index, .. } => {
                assert!(dt.name_at(*index).is_some(), "{ctx} dangling FName {index}");
            }
            PropertyValue::SoftObject {
                package_name: (p, _),
                asset_name: (a, _),
                ..
            } => {
                assert!(dt.name_at(*p).is_some(), "{ctx} dangling pkg FName {p}");
                assert!(dt.name_at(*a).is_some(), "{ctx} dangling asset FName {a}");
            }
            PropertyValue::Text {
                history:
                    TextHistory::StringTableEntry {
                        table_id: (t, _), ..
                    },
                ..
            } => {
                assert!(dt.name_at(*t).is_some(), "{ctx} dangling table FName {t}");
            }
            PropertyValue::GameplayTagContainer(tags) => {
                for &(idx, _) in tags {
                    assert!(dt.name_at(idx).is_some(), "{ctx} dangling tag FName {idx}");
                }
            }
            PropertyValue::Optional(Some(inner)) => assert_fnames_in_bounds(dt, inner, ctx),
            PropertyValue::Struct { fields, .. } => {
                for (k, v) in fields {
                    assert_fnames_in_bounds(dt, v, &format!("{ctx}.{k}"));
                }
            }
            PropertyValue::Array(items) => {
                for (i, v) in items.iter().enumerate() {
                    assert_fnames_in_bounds(dt, v, &format!("{ctx}[{i}]"));
                }
            }
            PropertyValue::Map(entries) => {
                for (i, (k, v)) in entries.iter().enumerate() {
                    assert_fnames_in_bounds(dt, k, &format!("{ctx}<key {i}>"));
                    assert_fnames_in_bounds(dt, v, &format!("{ctx}<val {i}>"));
                }
            }
            _ => {}
        }
    }

    fn assert_fnames_match(
        dst: &DataTableAsset,
        dst_val: &PropertyValue,
        src: &DataTableAsset,
        src_val: &PropertyValue,
        ctx: &str,
    ) {
        match (dst_val, src_val) {
            (
                PropertyValue::Name {
                    index: di,
                    number: dn,
                },
                PropertyValue::Name {
                    index: si,
                    number: sn,
                },
            ) => {
                assert_eq!(dn, sn, "{ctx} name number");
                assert!(dst.name_at(*di).is_some(), "{ctx} dangling dst FName {di}");
                assert_eq!(dst.name_at(*di), src.name_at(*si), "{ctx} FName text");
            }
            (
                PropertyValue::SoftObject {
                    package_name: (dp, dpn),
                    asset_name: (da, dan),
                    sub_path: ds,
                },
                PropertyValue::SoftObject {
                    package_name: (sp, spn),
                    asset_name: (sa, san),
                    sub_path: ss,
                },
            ) => {
                assert_eq!((dpn, dan, ds), (spn, san, ss), "{ctx} SoftObject tail");
                assert_eq!(dst.name_at(*dp), src.name_at(*sp), "{ctx} SoftObject pkg");
                assert_eq!(dst.name_at(*da), src.name_at(*sa), "{ctx} SoftObject asset");
            }
            (
                PropertyValue::Text {
                    history:
                        TextHistory::StringTableEntry {
                            table_id: (di, dn), ..
                        },
                    ..
                },
                PropertyValue::Text {
                    history:
                        TextHistory::StringTableEntry {
                            table_id: (si, sn), ..
                        },
                    ..
                },
            ) => {
                assert_eq!(dn, sn, "{ctx} StringTable num");
                assert_eq!(dst.name_at(*di), src.name_at(*si), "{ctx} StringTable id");
            }
            (PropertyValue::GameplayTagContainer(dt), PropertyValue::GameplayTagContainer(st)) => {
                assert_eq!(dt.len(), st.len(), "{ctx} tags len");
                for ((di, dn), (si, sn)) in dt.iter().zip(st.iter()) {
                    assert_eq!(dn, sn, "{ctx} tag num");
                    assert_eq!(dst.name_at(*di), src.name_at(*si), "{ctx} tag text");
                }
            }
            (PropertyValue::Optional(Some(di)), PropertyValue::Optional(Some(si))) => {
                assert_fnames_match(dst, di, src, si, ctx);
            }
            (
                PropertyValue::Struct { fields: df, .. },
                PropertyValue::Struct { fields: sf, .. },
            ) => {
                for (k, sv) in sf {
                    assert_fnames_match(dst, df.get(k).unwrap(), src, sv, &format!("{ctx}.{k}"));
                }
            }
            (PropertyValue::Array(da), PropertyValue::Array(sa)) => {
                assert_eq!(da.len(), sa.len(), "{ctx} array len");
                for (i, (dv, sv)) in da.iter().zip(sa.iter()).enumerate() {
                    assert_fnames_match(dst, dv, src, sv, &format!("{ctx}[{i}]"));
                }
            }
            (PropertyValue::Map(dm), PropertyValue::Map(sm)) => {
                assert_eq!(dm.len(), sm.len(), "{ctx} map len");
                for (i, ((dk, dv), (sk, sv))) in dm.iter().zip(sm.iter()).enumerate() {
                    assert_fnames_match(dst, dk, src, sk, &format!("{ctx}<key {i}>"));
                    assert_fnames_match(dst, dv, src, sv, &format!("{ctx}<val {i}>"));
                }
            }
            _ => {}
        }
    }

    #[test]
    fn upsert_row_remapping_names_handles_divergent_and_oob_indices() {
        let Some((dir, usmap)) = extract_stock_tables_to_temp() else {
            return;
        };
        let template = read_binary_loading_screen_table(&dir.join("acr/Content/Data"), &usmap)
            .unwrap()
            .unwrap();
        let make_table = |names: &[&str]| {
            let mut hdr = template.header.clone();
            hdr.names = names.iter().map(|s| (*s).to_string()).collect();
            hdr.names_referenced_from_export_data_count = hdr.names.len() as i32;
            DataTableAsset {
                header: hdr,
                row_struct_import: -1,
                row_struct_name: "Dummy".into(),
                table_properties: BTreeMap::new(),
                rows: Vec::new(),
            }
        };
        let mut dst = make_table(&["ExistingA", "ExistingB"]);
        let src = make_table(&[
            "Pad0",
            "Pad1",
            "NewTrack",
            "NewPkg",
            "NewAsset",
            "NewTbl",
            "NewTag",
            "MapKeyName",
            "MapValName",
        ]);
        let mut nested = BTreeMap::new();
        nested.insert(
            "Inner".into(),
            PropertyValue::SoftObject {
                package_name: (3, 0),
                asset_name: (4, 0),
                sub_path: String::new(),
            },
        );
        let mut fields = BTreeMap::new();
        fields.insert(
            "NameField".into(),
            PropertyValue::Name {
                index: 2,
                number: 0,
            },
        );
        fields.insert(
            "TextField".into(),
            PropertyValue::Text {
                flags: 0,
                history: TextHistory::StringTableEntry {
                    table_id: (5, 0),
                    key: "k".into(),
                },
            },
        );
        fields.insert(
            "Tags".into(),
            PropertyValue::GameplayTagContainer(vec![(6, 0)]),
        );
        fields.insert(
            "Arr".into(),
            PropertyValue::Array(vec![PropertyValue::Struct {
                struct_type: "S".into(),
                fields: nested,
            }]),
        );
        fields.insert(
            "Map".into(),
            PropertyValue::Map(vec![(
                PropertyValue::Name {
                    index: 7,
                    number: 0,
                },
                PropertyValue::Name {
                    index: 8,
                    number: 0,
                },
            )]),
        );
        let row = DataTableRow::new("NewRow", fields);
        upsert_row_remapping_names(&mut dst, &src, &row);

        let got = dst.row("NewRow").unwrap();
        for (field, src_val) in &row.fields {
            assert_fnames_match(&dst, got.fields.get(field).unwrap(), &src, src_val, field);
        }
        assert!(
            dst.header.names_referenced_from_export_data_count as usize >= dst.header.names.len()
        );
        let _ = remove_dir_retry(&dir);
    }

    fn register_fixture_stage(
        tbls: &mut BinaryMenuTables,
        ls: &mut DataTableAsset,
        stage: &str,
        variant: &str,
        loc_row: &str,
        loc_spec: Option<crate::datatable::StageLocationSpec>,
        surface: &str,
    ) {
        crate::datatable::register_stage_in_binary_menu_with_extras(
            tbls,
            Some(ls),
            &crate::datatable::BinaryStageMenuEntry {
                stage_name: stage.into(),
                variant_name: variant.into(),
                display_name: stage.into(),
                location_row: loc_row.into(),
                template_track_row: "WalesS4HafrenSouth".into(),
                template_variant_row: "WelesS4HafrenSouthFullForward".into(),
                length_km: 3.0,
            },
            &crate::datatable::BinaryStageMenuExtras {
                loading_screen: Some(crate::datatable::StageLoadingScreenSpec {
                    map_name: stage.into(),
                    texture_package_path: crate::datatable::stage_loading_screen_texture_path(
                        stage, stage,
                    ),
                }),
                ui_textures: Some(crate::datatable::StageUiTexturesSpec {
                    background_texture_path: Some(format!(
                        "/Game/Environments/{stage}/UI/T_{stage}_Background"
                    )),
                    card_texture_path: Some(format!(
                        "/Game/Environments/{stage}/UI/T_{stage}_Card"
                    )),
                    lobby_texture_path: Some(format!(
                        "/Game/Environments/{stage}/UI/T_{stage}_Lobby"
                    )),
                }),
                ai_times: Some(crate::datatable::AiTargetTimesSpec::new(
                    surface,
                    vec![1.0, 1.0, 1.0],
                )),
                location_spec: loc_spec,
                track_metadata: Some(crate::datatable::StageTrackMetadataSpec {
                    surface: Some(surface.into()),
                    weather_row: Some("Alsace".into()),
                    air_temperature_c: Some(20.0),
                    road_width_m: Some(7.0),
                    start_lat_lon: Some([49.53, 7.08]),
                }),
            },
        )
        .unwrap();
    }

    fn custom_loc_spec(
        country: &str,
        surface: &str,
        stage: &str,
    ) -> crate::datatable::StageLocationSpec {
        crate::datatable::StageLocationSpec {
            display_name: format!("[MOD] {country}"),
            country_row: country.into(),
            surface: surface.into(),
            logo_texture_path: crate::datatable::STOCK_GENERIC_LOCATION_LOGO_PATH.into(),
            background_texture_path: format!("/Game/Environments/{stage}/UI/T_{stage}_Background"),
        }
    }

    #[test]
    fn binary_merge_preserves_other_stages_moves_location_and_filters_untouched_tables() {
        let Some((dir, usmap)) = extract_stock_tables_to_temp() else {
            return;
        };
        let data_dir = dir.join("acr/Content/Data");
        let menu_dir = data_dir.join(MENU_MAIN_REL_DATA_PATH);
        let stock = read_binary_menu_tables(&menu_dir, &usmap).unwrap();
        let mut stock_ls = read_binary_loading_screen_table(&data_dir, &usmap)
            .unwrap()
            .unwrap();
        let donor_dl = stock["TrackSelection/DT_TracksVariants.uasset"]
            .row("WelesS4HafrenSouthFullForward")
            .unwrap()
            .fields["DataLayers"]
            .clone();

        let mut installed = stock.clone();
        let mut installed_ls = stock_ls.clone();
        register_fixture_stage(
            &mut installed,
            &mut installed_ls,
            "WrcgMxMediaLuna",
            "WrcgMxMediaLunaFull",
            "WrcgMexico",
            Some(custom_loc_spec("Mexico", "Gravel", "WrcgMxMediaLuna")),
            "Gravel",
        );
        register_fixture_stage(
            &mut installed,
            &mut installed_ls,
            "WrcgDePanzerplatteRust",
            "WrcgDePanzerplatteRustFull",
            "MonteCarlo",
            None,
            "Tarmac",
        );

        let mut incoming = installed.clone();
        register_fixture_stage(
            &mut incoming,
            &mut stock_ls,
            "WrcgDePanzerplatteRust",
            "WrcgDePanzerplatteRustFull",
            "WrcgGermany",
            Some(custom_loc_spec(
                "Germany",
                "Tarmac",
                "WrcgDePanzerplatteRust",
            )),
            "Tarmac",
        );

        let managed = vec!["WrcgDePanzerplatteRust".to_string()];
        let merged =
            filter_managed_menu_tables(&merge_binary_menu_tables(&installed, &incoming, &managed));
        let merged_ls = merge_binary_loading_screen(&installed_ls, &stock_ls, &managed);

        assert_eq!(merged.len(), MENU_TABLE_STEMS.len());
        assert!(
            !merged
                .keys()
                .any(|k| table_stem(k) == "DT_TracksLocationsGroupersAndSorters")
        );
        for (stage, variant, loc) in [
            ("WrcgMxMediaLuna", "WrcgMxMediaLunaFull", "WrcgMexico"),
            (
                "WrcgDePanzerplatteRust",
                "WrcgDePanzerplatteRustFull",
                "WrcgGermany",
            ),
        ] {
            crate::datatable::verify_binary_menu_integrity(
                &merged,
                Some(&merged_ls),
                stage,
                variant,
                loc,
                Some(&donor_dl),
            )
            .unwrap();
        }
        let loc_dt = &merged["TrackSelection/DT_TracksLocations.uasset"];
        let mc_tracks = match loc_dt
            .row("MonteCarlo")
            .unwrap()
            .fields
            .get("Tracks")
            .unwrap()
        {
            PropertyValue::Array(items) => items.len(),
            _ => 0,
        };
        assert_eq!(mc_tracks, 2);

        let profile = dir.join("Saved/Paks");
        write_dummy_triplet(&profile, "pakchunk99-WrcgZZStageMenu_39_P", b"stale1");
        write_dummy_triplet(&profile, "pakchunk99-WrcgZZStageMenu_42_P", b"stale2");
        let kept = find_superseded_managed_files(
            &profile,
            "panzerplatte_rust",
            "pakchunk99-WrcgZZStage_panzerplatte_rust_43_P",
            Some("pakchunk99-WrcgZZStageMenu_43_P"),
        )
        .unwrap();
        assert_eq!(kept.len(), 6);
        let _ = remove_dir_retry(&dir);
    }

    #[test]
    fn copy_non_colliding_packages_preserves_extra_packages_and_skips_collisions_and_orphans() {
        let root = std::env::temp_dir().join(format!("acr_menu_copy_{}", random_hex(6)));
        let dst = root.join("dst");
        let extra = root.join("extra");

        let write_rel = |base: &Path, rel: &str, bytes: &[u8]| {
            let p = base.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, bytes).unwrap();
        };

        // Freshly generated canonical DT in dst.
        write_rel(
            &dst,
            "acr/Content/Data/Database/Main/Common/DT_Levels.uasset",
            b"fresh-levels-uasset",
        );
        write_rel(
            &dst,
            "acr/Content/Data/Database/Main/Common/DT_Levels.uexp",
            b"fresh-levels-uexp",
        );

        // Colliding package (different casing) in extra must NEVER overwrite fresh canonical DT.
        write_rel(
            &extra,
            "acr/Content/Data/Database/Main/Common/dt_levels.uasset",
            b"stale-levels-uasset",
        );
        write_rel(
            &extra,
            "acr/Content/Data/Database/Main/Common/dt_levels.uexp",
            b"stale-levels-uexp",
        );
        // Extra non-colliding filter DT, UI texture with .ubulk, and PhysMat must all survive.
        write_rel(
            &extra,
            "acr/Content/Data/Database/Main/TrackSelection/DT_TracksLocationsFilters.uasset",
            b"filter-uasset",
        );
        write_rel(
            &extra,
            "acr/Content/Data/Database/Main/TrackSelection/DT_TracksLocationsFilters.uexp",
            b"filter-uexp",
        );
        write_rel(
            &extra,
            "acr/Content/Data/UITextures/Tracks/Wrcg/T_WrcgJpSS1_Card.uasset",
            b"tex-uasset",
        );
        write_rel(
            &extra,
            "acr/Content/Data/UITextures/Tracks/Wrcg/T_WrcgJpSS1_Card.uexp",
            b"tex-uexp",
        );
        write_rel(
            &extra,
            "acr/Content/Data/UITextures/Tracks/Wrcg/T_WrcgJpSS1_Card.ubulk",
            b"tex-ubulk",
        );
        write_rel(
            &extra,
            "acr/Content/Environments/WrcgShared/PhysicalMaterials/PM_WrcgWood.uasset",
            b"pm-uasset",
        );
        write_rel(
            &extra,
            "acr/Content/Environments/WrcgShared/PhysicalMaterials/PM_WrcgWood.uexp",
            b"pm-uexp",
        );
        // Orphaned sidecar without .uasset/.umap must be skipped.
        write_rel(
            &extra,
            "acr/Content/Data/UITextures/Orphan.uexp",
            b"orphan-uexp",
        );

        let preserved = copy_non_colliding_packages(&extra, &dst).unwrap();
        assert_eq!(preserved, 3);
        assert_eq!(
            fs::read(dst.join("acr/Content/Data/Database/Main/Common/DT_Levels.uasset")).unwrap(),
            b"fresh-levels-uasset"
        );
        assert_eq!(
            fs::read(dst.join("acr/Content/Data/Database/Main/Common/DT_Levels.uexp")).unwrap(),
            b"fresh-levels-uexp"
        );
        assert_eq!(
            fs::read(dst.join(
                "acr/Content/Data/Database/Main/TrackSelection/DT_TracksLocationsFilters.uexp"
            ))
            .unwrap(),
            b"filter-uexp"
        );
        assert_eq!(
            fs::read(dst.join("acr/Content/Data/UITextures/Tracks/Wrcg/T_WrcgJpSS1_Card.ubulk"))
                .unwrap(),
            b"tex-ubulk"
        );
        assert_eq!(
            fs::read(
                dst.join("acr/Content/Environments/WrcgShared/PhysicalMaterials/PM_WrcgWood.uexp")
            )
            .unwrap(),
            b"pm-uexp"
        );
        assert!(!dst.join("acr/Content/Data/UITextures/Orphan.uexp").exists());
        let _ = remove_dir_retry(&root);
    }

    fn pack_legacy_dir_to_menu_triplet(
        retoc: &Path,
        legacy_dir: &Path,
        raw_utoc: &Path,
        final_utoc: &Path,
    ) {
        let pack_out = Command::new(retoc)
            .args(["to-zen", "--version", "UE5_6"])
            .arg(legacy_dir)
            .arg(raw_utoc)
            .output()
            .unwrap();
        assert!(pack_out.status.success());
        compress_container(raw_utoc, final_utoc, 6).unwrap();
        fs::rename(
            raw_utoc.with_extension("pak"),
            final_utoc.with_extension("pak"),
        )
        .unwrap();
    }

    fn extract_menu_utoc_tables(
        retoc: &Path,
        stock_paks: &Path,
        menu_utoc: &Path,
        work_dir: &Path,
        usmap: &Usmap,
    ) -> BinaryMenuTables {
        let verify_src = work_dir.join("src");
        let verify_out = work_dir.join("out");
        fs::create_dir_all(&verify_src).unwrap();
        fs::copy(
            stock_paks.join("global.utoc"),
            verify_src.join("global.utoc"),
        )
        .unwrap();
        fs::copy(
            stock_paks.join("global.ucas"),
            verify_src.join("global.ucas"),
        )
        .unwrap();
        for ext in TRIPLET_EXTS {
            fs::copy(
                menu_utoc.with_extension(ext),
                verify_src.join(format!("merged_11_P.{ext}")),
            )
            .unwrap();
        }
        let ext_out = Command::new(retoc)
            .args([
                "to-legacy",
                "--version",
                "UE5_6",
                "--no-shaders",
                "--no-script-objects",
            ])
            .arg(&verify_src)
            .arg(&verify_out)
            .output()
            .unwrap();
        assert!(ext_out.status.success());
        let rt_menu_dir = verify_out
            .join("acr/Content/Data")
            .join(MENU_MAIN_REL_DATA_PATH);
        read_binary_menu_tables(&rt_menu_dir, usmap).unwrap()
    }

    fn setup_menu_preserve_fixture(
        stock_dir: &Path,
        retoc: &Path,
        usmap: &Usmap,
        new_stage: &str,
    ) -> (PathBuf, PathBuf, PathBuf, Vec<String>) {
        let profile = stock_dir.join("Saved/Paks");
        let base_menu_dir = stock_dir
            .join("base/acr/Content/Data")
            .join(MENU_MAIN_REL_DATA_PATH);
        let inc_menu_dir = stock_dir
            .join("inc/acr/Content/Data")
            .join(MENU_MAIN_REL_DATA_PATH);
        fs::create_dir_all(&profile).unwrap();

        let stock_data = stock_dir.join("acr/Content/Data");
        let all_stock_tables =
            read_binary_menu_tables(&stock_data.join(MENU_MAIN_REL_DATA_PATH), usmap).unwrap();
        let canonical = filter_managed_menu_tables(&all_stock_tables);
        let extra_rels: Vec<String> = all_stock_tables
            .keys()
            .filter(|k| !MENU_TABLE_STEMS.contains(&table_stem(k)))
            .cloned()
            .collect();
        assert!(
            !extra_rels.is_empty(),
            "expected stock DT_Tracks filter to yield extra non-canonical tables"
        );

        let prev_legacy = stock_dir.join("prev_legacy");
        write_binary_menu_tables(
            &all_stock_tables,
            &prev_legacy
                .join("acr/Content/Data")
                .join(MENU_MAIN_REL_DATA_PATH),
            usmap,
        )
        .unwrap();
        pack_legacy_dir_to_menu_triplet(
            retoc,
            &prev_legacy,
            &stock_dir.join("prev_raw.utoc"),
            &profile.join(format!("{MENU_PACKAGE_PREFIX}_10_P.utoc")),
        );

        let mut incoming = canonical.clone();
        let mut stock_ls = read_binary_loading_screen_table(&stock_data, usmap)
            .unwrap()
            .unwrap();
        register_fixture_stage(
            &mut incoming,
            &mut stock_ls,
            new_stage,
            "WrcgTestPreserveMenuFull",
            "Wales",
            None,
            "Gravel",
        );
        write_binary_menu_tables(&canonical, &base_menu_dir, usmap).unwrap();
        write_binary_menu_tables(&incoming, &inc_menu_dir, usmap).unwrap();
        (profile, base_menu_dir, inc_menu_dir, extra_rels)
    }

    #[test]
    fn prepare_merged_menu_triplet_preserves_extra_packages_and_survives_corrupt_prev() {
        let Some((stock_dir, usmap)) = extract_stock_tables_to_temp() else {
            return;
        };
        let tool_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let retoc = tool_root.join("bin/retoc/retoc.exe");
        let Ok(installs) = stage_core::config::InstallsConfig::load(&tool_root) else {
            let _ = remove_dir_retry(&stock_dir);
            return;
        };
        let stock_paks = installs.acr_stock_paks();
        if !stock_paks.join("global.utoc").is_file() || !stock_paks.join("global.ucas").is_file() {
            let _ = remove_dir_retry(&stock_dir);
            return;
        }

        let new_stage = "WrcgTestPreserveMenu";
        let (profile, base_menu_dir, inc_menu_dir, extra_rels) =
            setup_menu_preserve_fixture(&stock_dir, &retoc, &usmap, new_stage);
        let spec = DeployStageSpec {
            slug: "test_preserve".into(),
            stage_utoc_src: stock_dir.join("unused.utoc"),
            menu_utoc_src: None,
            baseline_menu_dir: Some(base_menu_dir),
            incoming_menu_dir: Some(inc_menu_dir),
            active_track_rows: vec![new_stage.into()],
        };
        let opts = DeployOptions {
            tool_root: tool_root.clone(),
            acr_profile: profile.clone(),
            acr_stock_paks: Some(stock_paks.clone()),
            usmap_path: Some(tool_root.join("bin/acr_stage.usmap")),
            wait_for_game_exit: false,
        };

        let packed_utoc = prepare_merged_menu_triplet(&spec, &opts, &stock_dir.join("st_ok"), 11)
            .unwrap()
            .0
            .expect("expected packed menu utoc");
        assert!(!needs_repack(&IoStoreToc::open(&packed_utoc).unwrap()));

        let rt_tables = extract_menu_utoc_tables(
            &retoc,
            &stock_paks,
            &packed_utoc,
            &stock_dir.join("verify"),
            &usmap,
        );
        assert!(
            rt_tables["TrackSelection/DT_Tracks.uasset"]
                .row(new_stage)
                .is_some(),
            "updated canonical DT_Tracks row must win over older installed menu"
        );
        for extra_rel in &extra_rels {
            assert!(
                rt_tables.contains_key(extra_rel),
                "extra non-colliding package {extra_rel} was dropped during rebuild"
            );
        }

        write_dummy_triplet(&profile, &format!("{MENU_PACKAGE_PREFIX}_12_P"), b"corrupt");
        let corrupt_utoc =
            prepare_merged_menu_triplet(&spec, &opts, &stock_dir.join("st_corrupt"), 13)
                .unwrap()
                .0
                .expect("expected packed menu utoc despite corrupt prev");
        assert!(!needs_repack(&IoStoreToc::open(&corrupt_utoc).unwrap()));

        let _ = remove_dir_retry(&stock_dir);
    }
}
