//! Pure-Rust ACR Menu `DataTable` merger.
//!
//! Exact port of `_internal/wr_mounts.py:merge_menu_tables`, handling all 7 ACR menu tables:
//! - `DT_Levels`
//! - `DT_Tracks`
//! - `DT_TracksVariants`
//! - `DT_TracksLocations`
//! - `DT_TracksLocationsLogos`
//! - `DT_TracksLocationsBackgrounds`
//! - `DT_TracksTextures`
//!
//! Preserves every unmanaged baseline row, tracks exact per-track ownership without prefix
//! collisions (`SS1` never claims `SS1R`), remaps per-table import indices, deduplicates &
//! reindexes `DT_TracksLocations.Tracks`, repairs stale `DefaultVariant` pointers, and prunes
//! empty owned locations across `DT_TracksLocations`, `DT_TracksLocationsBackgrounds`, and
//! `DT_TracksLocationsLogos`.

use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use ue_asset::{DataTableAsset, Usmap};

/// Map of relative menu paths (e.g. `"Common/DT_Levels.uasset"`) to `UAssetAPI` `DataTable` JSON.
pub type MenuTables = BTreeMap<String, Value>;

/// Per-track owned row names keyed by table stem (or `"locations"`).
pub type TrackOwnership = BTreeMap<String, Vec<String>>;

/// Ownership ledger keyed by track row name (`DT_Tracks` row name).
pub type OwnershipLedger = BTreeMap<String, TrackOwnership>;

/// Map of relative menu paths (e.g. `"Common/DT_Levels.uasset"`) to binary UE 5.6 `DataTableAsset`.
pub type BinaryMenuTables = BTreeMap<String, DataTableAsset>;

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

/// All 7 ACR menu `DataTable` stems managed by `merge_menu_tables`.
pub const MENU_TABLE_STEMS: [&str; 7] = [
    "DT_Levels",
    "DT_Tracks",
    "DT_TracksVariants",
    "DT_TracksLocations",
    "DT_TracksLocationsLogos",
    "DT_TracksLocationsBackgrounds",
    "DT_TracksTextures",
];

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

fn table_stem(relative: &str) -> &str {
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
    let mut record: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for key in [
        "DT_Tracks",
        "DT_TracksVariants",
        "DT_Levels",
        "DT_TracksTextures",
        "locations",
    ] {
        record.insert(key.to_string(), BTreeSet::new());
    }
    record
        .entry("DT_Tracks".to_string())
        .or_default()
        .insert(track.to_string());

    let prefix = format!("{track}_");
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
            } else if tbl == "Levels" && (name == track || name.starts_with(&prefix)) {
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

    for (name, variant) in row_map(tables, "DT_TracksVariants") {
        if field(&variant, "Track").and_then(db_reference)
            == Some(("Tracks".to_string(), track.to_string()))
        {
            record
                .entry("DT_TracksVariants".to_string())
                .or_default()
                .insert(name);
        }
    }

    for tbl in ["DT_Levels", "DT_TracksTextures"] {
        for name in row_map(tables, tbl).into_keys() {
            if name == track || name.starts_with(&prefix) {
                record.entry(tbl.to_string()).or_default().insert(name);
            }
        }
    }

    record
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect()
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
            assert!(
                tables.keys().any(|k| table_stem(k) == stem),
                "Missing binary menu DataTable {stem}"
            );
        }
    }
}
