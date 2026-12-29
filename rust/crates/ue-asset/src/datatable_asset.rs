use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::package::{PACKAGE_TAG, UAssetHeader};
use crate::properties::{PropertyValue, read_unversioned_properties, write_unversioned_properties};
use crate::usmap::Usmap;

/// A single row inside a cooked UE 5.6 `UDataTable`.
#[derive(Debug, Clone, PartialEq)]
pub struct DataTableRow {
    pub row_name: String,
    pub row_name_number: i32,
    pub fields: BTreeMap<String, PropertyValue>,
}

impl DataTableRow {
    pub fn new(row_name: impl Into<String>, fields: BTreeMap<String, PropertyValue>) -> Self {
        Self {
            row_name: row_name.into(),
            row_name_number: 0,
            fields,
        }
    }
}

/// Typed row specification for an official ACR 0.7 `PacenoteSplineEntry` `UDataTable`
/// (`DT_Pacenote<Stage>`): `SplineDistanceM`, `LengthM`, `TokenList.Tokens`, `LinkToNext`,
/// `Description`, and optional `SavedLocation`.
#[derive(Debug, Clone, PartialEq)]
pub struct PacenoteEntry {
    pub row_name: String,
    pub spline_distance_m: f32,
    pub length_m: f32,
    pub tokens: Vec<String>,
    pub link_to_next: bool,
    pub description: String,
    pub saved_location_cm: Option<[f64; 3]>,
}

/// Pure-Rust binary UE 5.6 `UDataTable` `.uasset`/`.uexp` reader & writer.
/// Supports all 7 ACR menu `DataTable`s (`DT_Levels`, `DT_Tracks`, `DT_TracksVariants`,
/// `DT_TracksLocations`, `DT_TracksLocationsLogos`, `DT_TracksLocationsBackgrounds`,
/// `DT_TracksTextures`) and arbitrary `.usmap`-typed `DataTable`s.
#[derive(Debug, Clone)]
pub struct DataTableAsset {
    pub header: UAssetHeader,
    pub row_struct_import: i32,
    pub row_struct_name: String,
    pub table_properties: BTreeMap<String, PropertyValue>,
    pub rows: Vec<DataTableRow>,
}

impl DataTableAsset {
    /// Load a cooked UE 5.6 `UDataTable` from `.uasset` + sibling `.uexp`.
    pub fn read_from_files(uasset_path: &Path, usmap: &Usmap) -> Result<Self> {
        let uasset = fs::read(uasset_path)
            .with_context(|| format!("Failed to read {}", uasset_path.display()))?;
        let uexp_path = uasset_path.with_extension("uexp");
        let uexp = fs::read(&uexp_path)
            .with_context(|| format!("Failed to read {}", uexp_path.display()))?;
        Self::from_bytes(&uasset, &uexp, usmap)
    }

    /// Parse a cooked UE 5.6 `UDataTable` from raw `.uasset` + `.uexp` bytes using `.usmap`.
    pub fn from_bytes(uasset: &[u8], uexp: &[u8], usmap: &Usmap) -> Result<Self> {
        let header = UAssetHeader::parse(uasset)?;
        if header.exports.is_empty() {
            bail!("DataTable package has no exports");
        }
        let serial_end =
            if uexp.len() >= 4 && LittleEndian::read_u32(&uexp[uexp.len() - 4..]) == PACKAGE_TAG {
                uexp.len() - 4
            } else {
                uexp.len()
            };

        let mut pos = 0usize;
        let table_properties =
            read_unversioned_properties(&uexp[..serial_end], &mut pos, usmap, "DataTable")
                .context("Failed to read UDataTable unversioned properties")?;

        let row_struct_import = match table_properties.get("RowStruct") {
            Some(PropertyValue::Object(imp)) => *imp,
            other => bail!("DataTable missing RowStruct Object property (got {other:?})"),
        };
        if row_struct_import >= 0 {
            bail!(
                "Expected negative import index for DataTable RowStruct, got {row_struct_import}"
            );
        }
        let imp = header
            .imports
            .get((-row_struct_import - 1) as usize)
            .with_context(|| format!("RowStruct import {row_struct_import} out of bounds"))?;
        let row_struct_name = header
            .name_at(imp.object_name.0)
            .context("RowStruct import has invalid NameMap index")?
            .to_string();

        // UObject::Serialize trailing bHasGuid (i32)
        if pos + 4 > serial_end {
            bail!("Truncated DataTable bHasGuid at offset {pos}");
        }
        let has_guid = LittleEndian::read_i32(&uexp[pos..pos + 4]);
        pos += 4;
        if has_guid != 0 {
            if pos + 16 > serial_end {
                bail!("Truncated DataTable ObjectGuid");
            }
            pos += 16;
        }

        // UDataTable::Serialize: NumRows (i32), followed by (FName RowName, Unversioned RowStruct) * NumRows
        if pos + 4 > serial_end {
            bail!("Truncated DataTable NumRows at offset {pos}");
        }
        let num_rows = LittleEndian::read_i32(&uexp[pos..pos + 4]);
        pos += 4;
        if !(0..=1_000_000).contains(&num_rows) {
            bail!("Implausible DataTable row count {num_rows}");
        }

        let mut rows = Vec::with_capacity(num_rows as usize);
        for row_idx in 0..num_rows as usize {
            if pos + 8 > serial_end {
                bail!("Truncated RowName for row {row_idx} at offset {pos}");
            }
            let name_idx = LittleEndian::read_i32(&uexp[pos..pos + 4]);
            let name_num = LittleEndian::read_i32(&uexp[pos + 4..pos + 8]);
            pos += 8;
            let row_name = header
                .name_at(name_idx)
                .with_context(|| {
                    format!("Row {row_idx} has out-of-bounds NameMap index {name_idx}")
                })?
                .to_string();
            let fields = read_unversioned_properties(
                &uexp[..serial_end],
                &mut pos,
                usmap,
                &row_struct_name,
            )
            .with_context(|| {
                format!("Failed to parse row {row_idx} ('{row_name}') as '{row_struct_name}' at offset {pos}")
            })?;
            rows.push(DataTableRow {
                row_name,
                row_name_number: name_num,
                fields,
            });
        }

        if pos != serial_end {
            bail!(
                "DataTable '{}' trailing unparsed bytes: pos={pos}, serial_end={serial_end}",
                header.folder_name
            );
        }

        Ok(Self {
            header,
            row_struct_import,
            row_struct_name,
            table_properties,
            rows,
        })
    }

    /// Ensure `name` is in the `NameMap` and within `NamesReferencedFromExportDataCount`.
    /// Appends at the end so existing `NameMap` indices in other rows never shift.
    pub fn ensure_name(&mut self, name: &str) -> i32 {
        let idx = self.header.add_header_name(name);
        if self.header.names_referenced_from_export_data_count <= idx {
            self.header.names_referenced_from_export_data_count = self.header.names.len() as i32;
        }
        idx
    }

    /// Resolve a `NameMap` index to its string slice.
    pub fn name_at(&self, index: i32) -> Option<&str> {
        self.header.name_at(index)
    }

    pub fn row(&self, row_name: &str) -> Option<&DataTableRow> {
        self.rows.iter().find(|r| r.row_name == row_name)
    }

    pub fn row_mut(&mut self, row_name: &str) -> Option<&mut DataTableRow> {
        self.rows.iter_mut().find(|r| r.row_name == row_name)
    }

    /// Replace an existing row with the same `row_name` or append a new row.
    pub fn upsert_row(&mut self, row: DataTableRow) {
        self.ensure_name(&row.row_name);
        if let Some(existing) = self.rows.iter_mut().find(|r| r.row_name == row.row_name) {
            *existing = row;
        } else {
            self.rows.push(row);
        }
    }

    /// Remove a row by name; returns `true` if a row was removed.
    pub fn remove_row(&mut self, row_name: &str) -> bool {
        let before = self.rows.len();
        self.rows.retain(|r| r.row_name != row_name);
        self.rows.len() != before
    }

    /// Replace all rows in a `PacenoteSplineEntry` `DataTableAsset` with typed [`PacenoteEntry`]
    /// rows, registering every row name and pacenote token `FName` in `NameMap` safely.
    pub fn replace_pacenote_rows(&mut self, entries: &[PacenoteEntry]) {
        self.rows.clear();
        for entry in entries {
            let _ = self.ensure_name(&entry.row_name);
            let mut token_names = Vec::with_capacity(entry.tokens.len());
            for tok in &entry.tokens {
                let idx = self.ensure_name(tok);
                token_names.push(PropertyValue::Name {
                    index: idx,
                    number: 0,
                });
            }
            let mut token_list_fields = BTreeMap::new();
            token_list_fields.insert("Tokens".to_string(), PropertyValue::Array(token_names));

            let mut fields = BTreeMap::new();
            fields.insert(
                "SplineDistanceM".to_string(),
                PropertyValue::Float(entry.spline_distance_m),
            );
            fields.insert("LengthM".to_string(), PropertyValue::Float(entry.length_m));
            fields.insert(
                "TokenList".to_string(),
                PropertyValue::Struct {
                    struct_type: "PacenoteTokenList".to_string(),
                    fields: token_list_fields,
                },
            );
            fields.insert(
                "LinkToNext".to_string(),
                if entry.link_to_next {
                    PropertyValue::Bool(true)
                } else {
                    PropertyValue::Zero
                },
            );
            fields.insert(
                "Description".to_string(),
                PropertyValue::Str(entry.description.clone()),
            );
            fields.insert(
                "SavedLocation".to_string(),
                match entry.saved_location_cm {
                    Some(loc) => PropertyValue::Vector3(loc),
                    None => PropertyValue::Zero,
                },
            );
            self.rows.push(DataTableRow::new(&entry.row_name, fields));
        }
    }

    /// Serialize this `DataTableAsset` back to UE 5.6 cooked `.uasset` + `.uexp` bytes.
    pub fn to_bytes(&self, usmap: &Usmap) -> Result<(Vec<u8>, Vec<u8>)> {
        let mut header = self.header.clone();
        // Ensure every row_name exists in NameMap and is covered by NamesReferencedFromExportDataCount
        let mut row_name_indices = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            let idx = header.add_header_name(&row.row_name);
            row_name_indices.push((idx, row.row_name_number));
        }
        header.names_referenced_from_export_data_count = header.names.len() as i32;

        let mut uexp = Vec::new();
        write_unversioned_properties(&mut uexp, usmap, "DataTable", &self.table_properties)?;
        // bHasGuid = 0
        uexp.extend_from_slice(&0i32.to_le_bytes());
        // NumRows
        uexp.extend_from_slice(&(self.rows.len() as i32).to_le_bytes());
        for (row, &(name_idx, name_num)) in self.rows.iter().zip(row_name_indices.iter()) {
            uexp.extend_from_slice(&name_idx.to_le_bytes());
            uexp.extend_from_slice(&name_num.to_le_bytes());
            write_unversioned_properties(&mut uexp, usmap, &self.row_struct_name, &row.fields)
                .with_context(|| {
                    format!(
                        "Failed to serialize DataTable row '{}' as '{}'",
                        row.row_name, self.row_struct_name
                    )
                })?;
        }

        let serial_size = uexp.len() as i64;
        uexp.extend_from_slice(&PACKAGE_TAG.to_le_bytes());

        header.exports[0].serial_size = serial_size;
        let uasset = header.serialize(uexp.len());
        Ok((uasset, uexp))
    }

    /// Write `.uasset` and `.uexp` files to disk.
    pub fn write_to_files(&self, uasset_path: &Path, usmap: &Usmap) -> Result<()> {
        let (uasset, uexp) = self.to_bytes(usmap)?;
        if let Some(parent) = uasset_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(uasset_path, &uasset)?;
        fs::write(uasset_path.with_extension("uexp"), &uexp)?;
        Ok(())
    }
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

    #[test]
    fn oracle_roundtrip_all_seven_menu_datatables() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let legacy = root.join("work/acr/mods/selected_stages/legacy");
        let db = legacy.join("acr/Content/Data/Database/Main");
        if !usmap_path.is_file() || !db.is_dir() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();

        let tables = [
            ("Common/DT_Levels.uasset", "DBLevel", 12usize),
            ("TrackSelection/DT_Tracks.uasset", "DBTrack", 12),
            (
                "TrackSelection/DT_TracksVariants.uasset",
                "DBTrackVariant",
                61,
            ),
            (
                "TrackSelection/DT_TracksLocations.uasset",
                "DBTrackLocation",
                7,
            ),
            (
                "TrackSelection/DT_TracksLocationsLogos.uasset",
                "DBTexture",
                8,
            ),
            (
                "TrackSelection/DT_TracksLocationsBackgrounds.uasset",
                "DBTexture",
                8,
            ),
            ("TrackSelection/DT_TracksTextures.uasset", "DBTexture", 288),
        ];

        for (rel, expected_struct, min_rows) in tables {
            let path = db.join(rel);
            if !path.is_file() {
                continue;
            }
            let orig_uasset = fs::read(&path).unwrap();
            let orig_uexp = fs::read(path.with_extension("uexp")).unwrap();

            let dt = DataTableAsset::from_bytes(&orig_uasset, &orig_uexp, &usmap)
                .unwrap_or_else(|e| panic!("Failed on {rel}: {e:#}"));
            assert_eq!(dt.row_struct_name, expected_struct);
            assert!(
                dt.rows.len() >= min_rows,
                "{rel}: expected >= {min_rows} rows, got {}",
                dt.rows.len()
            );

            let (rt_uasset, rt_uexp) = dt.to_bytes(&usmap).unwrap();
            // Byte-for-byte identical .uexp!
            assert_eq!(rt_uexp, orig_uexp, "byte-exact .uexp mismatch on {rel}");
            // Exact .uasset length match!
            assert_eq!(
                rt_uasset.len(),
                orig_uasset.len(),
                ".uasset length mismatch on {rel}"
            );

            // Re-parse round-tripped bytes
            let dt2 = DataTableAsset::from_bytes(&rt_uasset, &rt_uexp, &usmap).unwrap();
            assert_eq!(dt2.rows, dt.rows);
        }
    }

    #[test]
    fn oracle_dt_tracks_upsert_row_and_verify_identity() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let path = root.join(
            "work/acr/mods/selected_stages/legacy/acr/Content/Data/Database/Main/TrackSelection/DT_Tracks.uasset",
        );
        if !usmap_path.is_file() || !path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        let mut dt = DataTableAsset::read_from_files(&path, &usmap).unwrap();
        let orig_count = dt.rows.len();

        // Clone an existing row under a new row name and upsert
        let mut new_row = dt.rows[0].clone();
        new_row.row_name = "WrcgCustomTestStage".to_string();
        dt.upsert_row(new_row);
        assert_eq!(dt.rows.len(), orig_count + 1);

        let tmp = std::env::temp_dir().join("ue_asset_dt_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Data/Database/Main/TrackSelection/DT_Tracks.uasset");
        dt.write_to_files(&dst, &usmap).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let reloaded = DataTableAsset::read_from_files(&dst, &usmap).unwrap();
        assert_eq!(reloaded.rows.len(), orig_count + 1);
        assert!(reloaded.row("WrcgCustomTestStage").is_some());
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn oracle_pacenote_datatable_byte_exact_roundtrip_and_synthesis() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();

        let official_path = root.join(
            "work/acr/native-compat/3522ae7b55456b98c3e858fcce36f9bb85b3c1517c6842c848b28afd9ca56bbc/legacy/acr/Content/Data/Pacenote/Tables/DT_PacenoteHafrenSouthForward.uasset",
        );
        if !official_path.is_file() {
            return;
        }
        let orig_uexp = fs::read(official_path.with_extension("uexp")).unwrap();
        let mut dt = DataTableAsset::read_from_files(&official_path, &usmap).unwrap();
        assert_eq!(dt.row_struct_name, "PacenoteSplineEntry");
        assert_eq!(dt.rows.len(), 84);
        let (_rt_uasset, rt_uexp) = dt.to_bytes(&usmap).unwrap();
        assert_eq!(
            rt_uexp, orig_uexp,
            "DT_PacenoteHafrenSouthForward must round-trip byte-for-byte"
        );

        // Synthesize new WRCG-translated pacenote rows & verify round-trip + package identity
        dt.header.folder_name = "/Game/Data/Pacenote/Tables/DT_PacenoteSyntheticStage".to_string();
        let obj_idx = dt.ensure_name("DT_PacenoteSyntheticStage");
        dt.header.exports[0].object_name = (obj_idx, 0);
        dt.replace_pacenote_rows(&[
            PacenoteEntry {
                row_name: "R0000".to_string(),
                spline_distance_m: 60.0,
                length_m: 35.0,
                tokens: vec!["Right".to_string(), "Four".to_string()],
                link_to_next: true,
                description: "60 right 4 into".to_string(),
                saved_location_cm: None,
            },
            PacenoteEntry {
                row_name: "R0001".to_string(),
                spline_distance_m: 120.0,
                length_m: 50.0,
                tokens: vec![
                    "Left".to_string(),
                    "Three".to_string(),
                    "Tightens".to_string(),
                ],
                link_to_next: false,
                description: "left 3 tightens".to_string(),
                saved_location_cm: Some([12_000.0, -450.0, 220.0]),
            },
        ]);

        let tmp = std::env::temp_dir().join("ue_asset_pacenote_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Data/Pacenote/Tables/DT_PacenoteSyntheticStage.uasset");
        dt.write_to_files(&dst, &usmap).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        let reloaded = DataTableAsset::read_from_files(&dst, &usmap).unwrap();
        assert_eq!(reloaded.row_struct_name, "PacenoteSplineEntry");
        assert_eq!(reloaded.rows.len(), 2);
        assert_eq!(
            reloaded.rows[0].fields.get("SplineDistanceM"),
            Some(&PropertyValue::Float(60.0))
        );
        assert_eq!(
            reloaded.rows[1].fields.get("SavedLocation"),
            Some(&PropertyValue::Vector3([12_000.0, -450.0, 220.0]))
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }
}
