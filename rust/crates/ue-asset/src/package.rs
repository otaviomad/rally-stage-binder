use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use std::fs;
use std::path::Path;

pub const PACKAGE_TAG: u32 = 0x9E2A_83C1;
pub const PKG_COOKED: u32 = 0x0000_0200;
pub const PKG_UNVERSIONED_PROPERTIES: u32 = 0x0000_2000;
pub const PKG_FILTER_EDITOR_ONLY: u32 = 0x8000_0000;
pub const DEFAULT_COOKED_PACKAGE_FLAGS: u32 =
    PKG_COOKED | PKG_UNVERSIONED_PROPERTIES | PKG_FILTER_EDITOR_ONLY;

#[derive(Debug, Clone)]
pub struct PackageFileSummary {
    pub tag: u32,
    pub legacy_file_version: i32,
    pub total_header_size: i32,
    pub custom_version_count: i32,
    pub folder_name: String,
    pub package_flags: u32,
    pub name_count: i32,
    pub name_offset: i32,
    pub names_referenced_from_export_data_count: i32,
    pub export_count: i32,
    pub export_offset: i32,
    pub import_count: i32,
    pub import_offset: i32,
    pub preload_dependency_count: i32,
    pub preload_dependency_offset: i32,
    pub data_resource_offset: i32,
    pub bulk_data_start_offset: i64,
}

#[derive(Debug, Clone)]
pub struct ImportEntry {
    pub class_package: i32,
    pub class_name: i32,
    pub outer_index: i32,
    pub object_name: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FullImportEntry {
    pub class_package: (i32, i32),
    pub class_name: (i32, i32),
    pub outer_index: i32,
    pub object_name: (i32, i32),
    pub b_import_optional: i32,
}

impl FullImportEntry {
    pub const SERIALIZED_SIZE: usize = 32;

    pub fn new(class_package: i32, class_name: i32, outer_index: i32, object_name: i32) -> Self {
        Self {
            class_package: (class_package, 0),
            class_name: (class_name, 0),
            outer_index,
            object_name: (object_name, 0),
            b_import_optional: 0,
        }
    }

    pub fn read(buf: &[u8], pos: &mut usize) -> Result<Self> {
        if *pos + Self::SERIALIZED_SIZE > buf.len() {
            bail!("Unexpected EOF reading FObjectImport at offset {}", *pos);
        }
        let d = &buf[*pos..*pos + Self::SERIALIZED_SIZE];
        *pos += Self::SERIALIZED_SIZE;
        Ok(Self {
            class_package: (
                LittleEndian::read_i32(&d[0..4]),
                LittleEndian::read_i32(&d[4..8]),
            ),
            class_name: (
                LittleEndian::read_i32(&d[8..12]),
                LittleEndian::read_i32(&d[12..16]),
            ),
            outer_index: LittleEndian::read_i32(&d[16..20]),
            object_name: (
                LittleEndian::read_i32(&d[20..24]),
                LittleEndian::read_i32(&d[24..28]),
            ),
            b_import_optional: LittleEndian::read_i32(&d[28..32]),
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.class_package.0.to_le_bytes());
        out.extend_from_slice(&self.class_package.1.to_le_bytes());
        out.extend_from_slice(&self.class_name.0.to_le_bytes());
        out.extend_from_slice(&self.class_name.1.to_le_bytes());
        out.extend_from_slice(&self.outer_index.to_le_bytes());
        out.extend_from_slice(&self.object_name.0.to_le_bytes());
        out.extend_from_slice(&self.object_name.1.to_le_bytes());
        out.extend_from_slice(&self.b_import_optional.to_le_bytes());
    }
}

#[derive(Debug, Clone)]
pub struct ExportEntry {
    pub class_index: i32,
    pub super_index: i32,
    pub template_index: i32,
    pub outer_index: i32,
    pub object_name: i32,
    pub object_flags: u32,
    pub serial_size: i64,
    pub serial_offset: i64,
}

/// Complete UE 5.6 `FObjectExport` (96 bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FullExportEntry {
    pub class_index: i32,
    pub super_index: i32,
    pub template_index: i32,
    pub outer_index: i32,
    pub object_name: (i32, i32),
    pub object_flags: u32,
    pub serial_size: i64,
    pub serial_offset: i64,
    pub b_forced_export: i32,
    pub b_not_for_client: i32,
    pub b_not_for_server: i32,
    pub b_is_inherited_instance: i32,
    pub package_flags: u32,
    pub b_not_always_loaded_for_editor_game: i32,
    pub b_is_asset: i32,
    pub b_generate_public_hash: i32,
    pub first_export_dependency: i32,
    pub ser_before_ser_deps: i32,
    pub create_before_ser_deps: i32,
    pub ser_before_create_deps: i32,
    pub create_before_create_deps: i32,
}

impl FullExportEntry {
    pub const SERIALIZED_SIZE: usize = 96;

    pub fn read(buf: &[u8], pos: &mut usize) -> Result<Self> {
        if *pos + Self::SERIALIZED_SIZE > buf.len() {
            bail!("Unexpected EOF reading FObjectExport at offset {}", *pos);
        }
        let d = &buf[*pos..*pos + Self::SERIALIZED_SIZE];
        *pos += Self::SERIALIZED_SIZE;
        Ok(Self {
            class_index: LittleEndian::read_i32(&d[0..4]),
            super_index: LittleEndian::read_i32(&d[4..8]),
            template_index: LittleEndian::read_i32(&d[8..12]),
            outer_index: LittleEndian::read_i32(&d[12..16]),
            object_name: (
                LittleEndian::read_i32(&d[16..20]),
                LittleEndian::read_i32(&d[20..24]),
            ),
            object_flags: LittleEndian::read_u32(&d[24..28]),
            serial_size: LittleEndian::read_i64(&d[28..36]),
            serial_offset: LittleEndian::read_i64(&d[36..44]),
            b_forced_export: LittleEndian::read_i32(&d[44..48]),
            b_not_for_client: LittleEndian::read_i32(&d[48..52]),
            b_not_for_server: LittleEndian::read_i32(&d[52..56]),
            b_is_inherited_instance: LittleEndian::read_i32(&d[56..60]),
            package_flags: LittleEndian::read_u32(&d[60..64]),
            b_not_always_loaded_for_editor_game: LittleEndian::read_i32(&d[64..68]),
            b_is_asset: LittleEndian::read_i32(&d[68..72]),
            b_generate_public_hash: LittleEndian::read_i32(&d[72..76]),
            first_export_dependency: LittleEndian::read_i32(&d[76..80]),
            ser_before_ser_deps: LittleEndian::read_i32(&d[80..84]),
            create_before_ser_deps: LittleEndian::read_i32(&d[84..88]),
            ser_before_create_deps: LittleEndian::read_i32(&d[88..92]),
            create_before_create_deps: LittleEndian::read_i32(&d[92..96]),
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.class_index.to_le_bytes());
        out.extend_from_slice(&self.super_index.to_le_bytes());
        out.extend_from_slice(&self.template_index.to_le_bytes());
        out.extend_from_slice(&self.outer_index.to_le_bytes());
        out.extend_from_slice(&self.object_name.0.to_le_bytes());
        out.extend_from_slice(&self.object_name.1.to_le_bytes());
        out.extend_from_slice(&self.object_flags.to_le_bytes());
        out.extend_from_slice(&self.serial_size.to_le_bytes());
        out.extend_from_slice(&self.serial_offset.to_le_bytes());
        out.extend_from_slice(&self.b_forced_export.to_le_bytes());
        out.extend_from_slice(&self.b_not_for_client.to_le_bytes());
        out.extend_from_slice(&self.b_not_for_server.to_le_bytes());
        out.extend_from_slice(&self.b_is_inherited_instance.to_le_bytes());
        out.extend_from_slice(&self.package_flags.to_le_bytes());
        out.extend_from_slice(&self.b_not_always_loaded_for_editor_game.to_le_bytes());
        out.extend_from_slice(&self.b_is_asset.to_le_bytes());
        out.extend_from_slice(&self.b_generate_public_hash.to_le_bytes());
        out.extend_from_slice(&self.first_export_dependency.to_le_bytes());
        out.extend_from_slice(&self.ser_before_ser_deps.to_le_bytes());
        out.extend_from_slice(&self.create_before_ser_deps.to_le_bytes());
        out.extend_from_slice(&self.ser_before_create_deps.to_le_bytes());
        out.extend_from_slice(&self.create_before_create_deps.to_le_bytes());
    }
}

/// UE 5.6 `FObjectDataResource` (44 bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataResourceEntry {
    pub flags: u32,
    pub serial_offset: i64,
    pub duplicate_serial_offset: i64,
    pub serial_size: i64,
    pub raw_size: i64,
    pub outer_index: i32,
    pub legacy_bulk_data_flags: u32,
}

impl DataResourceEntry {
    pub const SERIALIZED_SIZE: usize = 44;

    pub fn read(buf: &[u8], pos: &mut usize) -> Result<Self> {
        if *pos + Self::SERIALIZED_SIZE > buf.len() {
            bail!(
                "Unexpected EOF reading FObjectDataResource at offset {}",
                *pos
            );
        }
        let d = &buf[*pos..*pos + Self::SERIALIZED_SIZE];
        *pos += Self::SERIALIZED_SIZE;
        Ok(Self {
            flags: LittleEndian::read_u32(&d[0..4]),
            serial_offset: LittleEndian::read_i64(&d[4..12]),
            duplicate_serial_offset: LittleEndian::read_i64(&d[12..20]),
            serial_size: LittleEndian::read_i64(&d[20..28]),
            raw_size: LittleEndian::read_i64(&d[28..36]),
            outer_index: LittleEndian::read_i32(&d[36..40]),
            legacy_bulk_data_flags: LittleEndian::read_u32(&d[40..44]),
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.serial_offset.to_le_bytes());
        out.extend_from_slice(&self.duplicate_serial_offset.to_le_bytes());
        out.extend_from_slice(&self.serial_size.to_le_bytes());
        out.extend_from_slice(&self.raw_size.to_le_bytes());
        out.extend_from_slice(&self.outer_index.to_le_bytes());
        out.extend_from_slice(&self.legacy_bulk_data_flags.to_le_bytes());
    }
}

/// Complete structured representation of a cooked UE 5.6 v-9 `.uasset` header.
#[derive(Debug, Clone)]
pub struct UAssetHeader {
    pub folder_name: String,
    pub package_flags: u32,
    pub names: Vec<String>,
    pub names_referenced_from_export_data_count: i32,
    pub imports: Vec<FullImportEntry>,
    pub exports: Vec<FullExportEntry>,
    pub preload_dependencies: Vec<i32>,
    pub data_resources: Vec<DataResourceEntry>,
    pub trailing_null_bytes: usize,
}

impl UAssetHeader {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let (summary, _) = PackageFileSummary::parse_prefix(data)?;

        let mut names = Vec::with_capacity(summary.name_count.max(0) as usize);
        if summary.name_offset > 0 && summary.name_count > 0 {
            let mut p = summary.name_offset as usize;
            for _ in 0..summary.name_count {
                let s = read_fstring(data, &mut p)?;
                if p + 4 <= data.len() {
                    p += 4;
                }
                names.push(s);
            }
        }

        let mut imports = Vec::with_capacity(summary.import_count.max(0) as usize);
        if summary.import_offset > 0 && summary.import_count > 0 {
            let mut p = summary.import_offset as usize;
            for _ in 0..summary.import_count {
                imports.push(FullImportEntry::read(data, &mut p)?);
            }
        }

        let mut exports = Vec::with_capacity(summary.export_count.max(0) as usize);
        if summary.export_offset > 0 && summary.export_count > 0 {
            let mut p = summary.export_offset as usize;
            for _ in 0..summary.export_count {
                exports.push(FullExportEntry::read(data, &mut p)?);
            }
        }

        let mut preload_dependencies =
            Vec::with_capacity(summary.preload_dependency_count.max(0) as usize);
        let mut preload_end = if summary.preload_dependency_offset > 0 {
            summary.preload_dependency_offset as usize
        } else {
            data.len()
        };
        if summary.preload_dependency_offset > 0 && summary.preload_dependency_count > 0 {
            let mut p = summary.preload_dependency_offset as usize;
            for _ in 0..summary.preload_dependency_count {
                if p + 4 > data.len() {
                    bail!("Unexpected EOF reading PreloadDependencies");
                }
                preload_dependencies.push(LittleEndian::read_i32(&data[p..p + 4]));
                p += 4;
            }
            preload_end = p;
        }

        let mut data_resources = Vec::new();
        let mut dr_end = preload_end;
        if summary.data_resource_offset > 0
            && (summary.data_resource_offset as usize) + 8 <= data.len()
        {
            let mut p = summary.data_resource_offset as usize;
            let _version = LittleEndian::read_u32(&data[p..p + 4]);
            let count = LittleEndian::read_u32(&data[p + 4..p + 8]) as usize;
            p += 8;
            for _ in 0..count {
                data_resources.push(DataResourceEntry::read(data, &mut p)?);
            }
            dr_end = p;
        }
        let trailing_null_bytes = data.len().saturating_sub(dr_end);

        Ok(Self {
            folder_name: summary.folder_name,
            package_flags: summary.package_flags,
            names,
            names_referenced_from_export_data_count: summary
                .names_referenced_from_export_data_count,
            imports,
            exports,
            preload_dependencies,
            data_resources,
            trailing_null_bytes,
        })
    }

    pub fn name_at(&self, index: i32) -> Option<&str> {
        usize::try_from(index)
            .ok()
            .and_then(|i| self.names.get(i))
            .map(String::as_str)
    }

    pub fn find_name(&self, s: &str) -> Option<i32> {
        self.names.iter().position(|n| n == s).map(|i| i as i32)
    }

    /// Add a name to the `NameMap` (after the export-data prefix) if not present.
    pub fn add_header_name(&mut self, s: &str) -> i32 {
        if let Some(i) = self.find_name(s) {
            return i;
        }
        let idx = self.names.len() as i32;
        self.names.push(s.to_string());
        idx
    }

    /// Serialize into a valid UE 5.6 `LegacyFileVersion = -9` `.uasset` binary.
    /// `uexp_len` is the total length of the accompanying `.uexp` file (including the 4-byte trailing `PACKAGE_TAG`).
    /// Updates `exports[*].serial_offset` relative to the computed `TotalHeaderSize`.
    pub fn serialize(&self, uexp_len: usize) -> Vec<u8> {
        let mut name_map_bytes = Vec::new();
        for name in &self.names {
            write_fstring(&mut name_map_bytes, name);
            let (non_case, case_h) = ue_name_hashes(name);
            name_map_bytes.extend_from_slice(&non_case.to_le_bytes());
            name_map_bytes.extend_from_slice(&case_h.to_le_bytes());
        }

        let mut folder_bytes = Vec::new();
        write_fstring(&mut folder_bytes, &self.folder_name);

        let layout =
            HeaderLayout::compute(self, folder_bytes.len(), name_map_bytes.len(), uexp_len);
        let mut out = Vec::with_capacity(layout.total_header_size);
        self.write_summary_v9(&mut out, &folder_bytes, &layout);

        debug_assert_eq!(out.len(), layout.name_offset);
        out.extend_from_slice(&name_map_bytes);

        debug_assert_eq!(out.len(), layout.import_offset);
        for imp in &self.imports {
            imp.write(&mut out);
        }

        debug_assert_eq!(out.len(), layout.export_offset);
        let mut cursor = layout.total_header_size as i64;
        for exp in &self.exports {
            let mut e = exp.clone();
            e.serial_offset = cursor;
            cursor += e.serial_size;
            e.write(&mut out);
        }

        debug_assert_eq!(out.len(), layout.depends_offset);
        for _ in 0..self.exports.len() {
            out.extend_from_slice(&0i32.to_le_bytes());
        }

        debug_assert_eq!(out.len(), layout.asset_registry_offset);
        out.extend_from_slice(&0i32.to_le_bytes());

        debug_assert_eq!(out.len(), layout.preload_dep_offset);
        for dep in &self.preload_dependencies {
            out.extend_from_slice(&dep.to_le_bytes());
        }

        if !self.data_resources.is_empty() {
            debug_assert_eq!(out.len(), layout.data_resource_offset);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(self.data_resources.len() as u32).to_le_bytes());
            for dr in &self.data_resources {
                dr.write(&mut out);
            }
        }

        out.resize(layout.total_header_size, 0);
        out
    }

    fn write_summary_v9(&self, out: &mut Vec<u8>, folder_bytes: &[u8], layout: &HeaderLayout) {
        out.extend_from_slice(&PACKAGE_TAG.to_le_bytes());
        out.extend_from_slice(&(-9i32).to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&[0u8; 20]);
        out.extend_from_slice(&(layout.total_header_size as i32).to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(folder_bytes);

        let flags = self.package_flags | PKG_FILTER_EDITOR_ONLY;
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(self.names.len() as i32).to_le_bytes());
        out.extend_from_slice(&(layout.name_offset as i32).to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&(layout.import_offset as i32).to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&(self.exports.len() as i32).to_le_bytes());
        out.extend_from_slice(&(layout.export_offset as i32).to_le_bytes());
        out.extend_from_slice(&(self.imports.len() as i32).to_le_bytes());
        out.extend_from_slice(&(layout.import_offset as i32).to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&(layout.depends_offset as i32).to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&(layout.depends_offset as i32).to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&(layout.depends_offset as i32).to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1i32.to_le_bytes());
        out.extend_from_slice(&(self.exports.len() as i32).to_le_bytes());
        out.extend_from_slice(&(self.names.len() as i32).to_le_bytes());
        out.extend_from_slice(&[0u8; 44]);
        out.extend_from_slice(&(layout.asset_registry_offset as i32).to_le_bytes());
        out.extend_from_slice(&layout.bulk_data_start_offset.to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&(self.preload_dependencies.len() as i32).to_le_bytes());
        out.extend_from_slice(&(layout.preload_dep_offset as i32).to_le_bytes());
        let nref = self
            .names_referenced_from_export_data_count
            .clamp(0, self.names.len() as i32);
        out.extend_from_slice(&nref.to_le_bytes());
        out.extend_from_slice(&(-1i64).to_le_bytes());
        let dr_off_val = if self.data_resources.is_empty() {
            -1i32
        } else {
            layout.data_resource_offset as i32
        };
        out.extend_from_slice(&dr_off_val.to_le_bytes());
    }
}

struct HeaderLayout {
    name_offset: usize,
    import_offset: usize,
    export_offset: usize,
    depends_offset: usize,
    asset_registry_offset: usize,
    preload_dep_offset: usize,
    data_resource_offset: usize,
    total_header_size: usize,
    bulk_data_start_offset: i64,
}

impl HeaderLayout {
    fn compute(
        header: &UAssetHeader,
        folder_bytes_len: usize,
        name_map_len: usize,
        uexp_len: usize,
    ) -> Self {
        let name_offset = 52 + folder_bytes_len + 184;
        let import_offset = name_offset + name_map_len;
        let export_offset = import_offset + header.imports.len() * FullImportEntry::SERIALIZED_SIZE;
        let depends_offset =
            export_offset + header.exports.len() * FullExportEntry::SERIALIZED_SIZE;
        let asset_registry_offset = depends_offset + header.exports.len() * 4;
        let preload_dep_offset = asset_registry_offset + 4;
        let data_resource_offset = preload_dep_offset + header.preload_dependencies.len() * 4;
        let dr_block_len = if header.data_resources.is_empty() {
            0
        } else {
            8 + header.data_resources.len() * DataResourceEntry::SERIALIZED_SIZE
        };
        let trailing = if header.trailing_null_bytes > 0 {
            header.trailing_null_bytes
        } else if !header.data_resources.is_empty() {
            12
        } else {
            0
        };
        let total_header_size = data_resource_offset + dr_block_len + trailing;
        let bulk_data_start_offset =
            (total_header_size as i64) + (uexp_len.saturating_sub(4) as i64);
        Self {
            name_offset,
            import_offset,
            export_offset,
            depends_offset,
            asset_registry_offset,
            preload_dep_offset,
            data_resource_offset,
            total_header_size,
            bulk_data_start_offset,
        }
    }
}

/// Compute Unreal Engine `FNameEntry` hashes `(NonCasePreservingHash, CasePreservingHash)`.
/// Matches UE5's `FCrc::Strihash_DEPRECATED` (case-insensitive) and `FCrc::StrCrc32` (case-sensitive)
/// folded to 16 bits via `(h + (h >> 16)) & 0xFFFF`.
pub fn ue_name_hashes(s: &str) -> (u16, u16) {
    // UE CRCTable_DEPRECATED (non-reflected 0x04C11DB7) for FCrc::Strihash_DEPRECATED
    fn crc_deprecated(byte: u8) -> u32 {
        let mut c = u32::from(byte) << 24;
        for _ in 0..8 {
            if (c & 0x8000_0000) != 0 {
                c = (c << 1) ^ 0x04C1_1DB7;
            } else {
                c <<= 1;
            }
        }
        c
    }
    // UE CRCTablesSB[0] (reflected IEEE 0xEDB88320) for FCrc::StrCrc32
    fn crc_sb0(byte: u8) -> u32 {
        let mut c = u32::from(byte);
        for _ in 0..8 {
            if (c & 1) != 0 {
                c = (c >> 1) ^ 0xEDB8_8320;
            } else {
                c >>= 1;
            }
        }
        c
    }

    let mut non_case: u32 = 0;
    let mut case_crc: u32 = 0xFFFF_FFFF;
    for ch in s.chars() {
        // FCrc::Strihash_DEPRECATED: 2 bytes per uppercased UTF-16 char
        let cu = ch.to_ascii_uppercase() as u32;
        let b0 = (cu & 0xFF) as u8;
        let b1 = ((cu >> 8) & 0xFF) as u8;
        non_case = (non_case >> 8) ^ crc_deprecated(((non_case ^ u32::from(b0)) & 0xFF) as u8);
        non_case = (non_case >> 8) ^ crc_deprecated(((non_case ^ u32::from(b1)) & 0xFF) as u8);

        // FCrc::StrCrc32: 4 bytes per char
        let cs = ch as u32;
        for shift in [0u32, 8, 16, 24] {
            let b = ((cs >> shift) & 0xFF) as u8;
            case_crc = (case_crc >> 8) ^ crc_sb0(((case_crc ^ u32::from(b)) & 0xFF) as u8);
        }
    }
    case_crc = !case_crc;

    let nc = ((non_case & 0xFFFF).wrapping_add(non_case >> 16) & 0xFFFF) as u16;
    let cp = ((case_crc & 0xFFFF).wrapping_add(case_crc >> 16) & 0xFFFF) as u16;
    (nc, cp)
}

/// Zero-copy binary UE 5.6 `.uasset`/`.umap` + `.uexp` package container.
/// Allows selective binary export mutation while keeping untargeted exports byte-identical.
#[derive(Debug, Clone)]
pub struct UAssetPackage {
    pub summary: PackageFileSummary,
    pub name_map: Vec<String>,
    pub raw_header: Vec<u8>,
    pub raw_uexp: Vec<u8>,
}

impl PackageFileSummary {
    /// Parse `FPackageFileSummary` header (supports UE 5.6 `LegacyFileVersion = -9` and `-8`),
    /// matching `_internal/wr_asset_identity.py`.
    pub fn parse_prefix(data: &[u8]) -> Result<(Self, usize)> {
        if data.len() < 64 {
            bail!("Package header too short ({} bytes)", data.len());
        }
        let tag = LittleEndian::read_u32(&data[0..4]);
        if tag != PACKAGE_TAG {
            bail!("Invalid UE package magic 0x{tag:08X} (expected 0x9E2A83C1)");
        }
        let legacy_file_version = LittleEndian::read_i32(&data[4..8]);
        let (total_header_size, custom_version_count, mut pos) = match legacy_file_version {
            -9 => {
                let total_hdr = LittleEndian::read_i32(&data[44..48]);
                let cv_count = LittleEndian::read_i32(&data[48..52]);
                if !(0..=10_000).contains(&cv_count) {
                    bail!("Implausible CustomVersionCount {cv_count}");
                }
                let next = 52 + (cv_count as usize) * 20;
                (total_hdr, cv_count, next)
            }
            -8 => {
                let cv_count = LittleEndian::read_i32(&data[24..28]);
                if !(0..=10_000).contains(&cv_count) {
                    bail!("Implausible CustomVersionCount {cv_count}");
                }
                let hdr_off = 28 + (cv_count as usize) * 20;
                if hdr_off + 4 > data.len() {
                    bail!("Truncated v-8 package summary");
                }
                let total_hdr = LittleEndian::read_i32(&data[hdr_off..hdr_off + 4]);
                (total_hdr, cv_count, hdr_off + 4)
            }
            other => bail!("Unsupported LegacyFileVersion {other} (expected -9 or -8)"),
        };

        let folder_name = read_fstring(data, &mut pos)?;
        let post_folder = pos;
        if pos + 12 > data.len() {
            bail!("Truncated package flags / name table offsets");
        }
        let package_flags = LittleEndian::read_u32(&data[pos..pos + 4]);
        let name_count = LittleEndian::read_i32(&data[pos + 4..pos + 8]);
        let name_offset = LittleEndian::read_i32(&data[pos + 8..pos + 12]);
        pos += 12;

        let tail = parse_summary_tail(
            data,
            legacy_file_version,
            package_flags,
            post_folder,
            pos,
            name_count,
        );

        Ok((
            Self {
                tag,
                legacy_file_version,
                total_header_size,
                custom_version_count,
                folder_name,
                package_flags,
                name_count,
                name_offset,
                names_referenced_from_export_data_count: tail.names_referenced,
                export_count: tail.export_count,
                export_offset: tail.export_offset,
                import_count: tail.import_count,
                import_offset: tail.import_offset,
                preload_dependency_count: tail.preload_dependency_count,
                preload_dependency_offset: tail.preload_dependency_offset,
                data_resource_offset: tail.data_resource_offset,
                bulk_data_start_offset: tail.bulk_data_start_offset,
            },
            pos,
        ))
    }
}

struct SummaryTail {
    names_referenced: i32,
    export_count: i32,
    export_offset: i32,
    import_count: i32,
    import_offset: i32,
    preload_dependency_count: i32,
    preload_dependency_offset: i32,
    data_resource_offset: i32,
    bulk_data_start_offset: i64,
}

fn parse_summary_tail(
    data: &[u8],
    legacy_file_version: i32,
    package_flags: u32,
    post_folder: usize,
    pos: usize,
    name_count: i32,
) -> SummaryTail {
    let mut tail = SummaryTail {
        names_referenced: name_count,
        export_count: 0,
        export_offset: 0,
        import_count: 0,
        import_offset: 0,
        preload_dependency_count: 0,
        preload_dependency_offset: 0,
        data_resource_offset: -1,
        bulk_data_start_offset: 0,
    };

    let filter_editor_only = (package_flags & PKG_FILTER_EDITOR_ONLY) != 0;
    if legacy_file_version == -9 && filter_editor_only && post_folder + 184 <= data.len() {
        tail.export_count = LittleEndian::read_i32(&data[post_folder + 28..post_folder + 32]);
        tail.export_offset = LittleEndian::read_i32(&data[post_folder + 32..post_folder + 36]);
        tail.import_count = LittleEndian::read_i32(&data[post_folder + 36..post_folder + 40]);
        tail.import_offset = LittleEndian::read_i32(&data[post_folder + 40..post_folder + 44]);
        tail.bulk_data_start_offset =
            LittleEndian::read_i64(&data[post_folder + 144..post_folder + 152]);
        tail.preload_dependency_count =
            LittleEndian::read_i32(&data[post_folder + 160..post_folder + 164]);
        tail.preload_dependency_offset =
            LittleEndian::read_i32(&data[post_folder + 164..post_folder + 168]);
        tail.names_referenced = LittleEndian::read_i32(&data[post_folder + 168..post_folder + 172]);
        tail.data_resource_offset =
            LittleEndian::read_i32(&data[post_folder + 180..post_folder + 184]);
    } else if pos + 8 <= data.len() {
        let mut scan = pos + 8;
        let ok_loc = if filter_editor_only {
            true
        } else {
            read_fstring(data, &mut scan).is_ok()
        };
        if ok_loc && scan + 24 <= data.len() {
            scan += 8;
            tail.export_count = LittleEndian::read_i32(&data[scan..scan + 4]);
            tail.export_offset = LittleEndian::read_i32(&data[scan + 4..scan + 8]);
            tail.import_count = LittleEndian::read_i32(&data[scan + 8..scan + 12]);
            tail.import_offset = LittleEndian::read_i32(&data[scan + 12..scan + 16]);
        }
    }
    tail
}

impl UAssetPackage {
    pub fn open(uasset_path: &Path) -> Result<Self> {
        let raw_header = fs::read(uasset_path)
            .with_context(|| format!("Failed to read {}", uasset_path.display()))?;
        let uexp_path = uasset_path.with_extension("uexp");
        let raw_uexp = if uexp_path.is_file() {
            fs::read(&uexp_path)?
        } else {
            Vec::new()
        };
        Self::from_bytes(raw_header, raw_uexp)
    }

    pub fn from_bytes(raw_header: Vec<u8>, raw_uexp: Vec<u8>) -> Result<Self> {
        let (summary, _) = PackageFileSummary::parse_prefix(&raw_header)?;
        let mut name_map = Vec::with_capacity(summary.name_count.max(0) as usize);
        if summary.name_offset > 0 && summary.name_count > 0 {
            let mut p = summary.name_offset as usize;
            for _ in 0..summary.name_count {
                let s = read_fstring(&raw_header, &mut p)?;
                // Skip 4-byte NonCasePreservingHash + CasePreservingHash (2 x u16)
                if p + 4 <= raw_header.len() {
                    p += 4;
                }
                name_map.push(s);
            }
        }
        Ok(Self {
            summary,
            name_map,
            raw_header,
            raw_uexp,
        })
    }

    /// Enforce UE 5.6 `NameMap` prefix invariant: ensures `name` resides at an index
    /// `< NamesReferencedFromExportDataCount`.
    pub fn ensure_export_name(&mut self, name: &str) -> usize {
        let limit = (self.summary.names_referenced_from_export_data_count.max(0) as usize)
            .min(self.name_map.len());
        if let Some(pos) = self.name_map[..limit].iter().position(|n| n == name) {
            return pos;
        }
        // If present beyond limit, remove and insert at `limit`; otherwise insert fresh
        if let Some(existing) = self.name_map.iter().position(|n| n == name) {
            let val = self.name_map.remove(existing);
            self.name_map.insert(limit, val);
        } else {
            self.name_map.insert(limit, name.to_string());
        }
        self.summary.names_referenced_from_export_data_count = (limit + 1) as i32;
        self.summary.name_count = self.name_map.len() as i32;
        limit
    }
}

/// Port of `_internal/wr_asset_identity.py:verify()`:
/// Verifies that every `.uasset`/`.umap` under `<legacy_root>/acr/Content` (`/Game/...`)
/// or `<legacy_root>/Engine/Content` (`/Engine/...`) has a valid `FolderName` that matches
/// its mount path (preventing `IoStore` `PackageId` collisions).
pub fn verify_package_identity(legacy_root: &Path, asset_path: &Path) -> Result<()> {
    let raw = fs::read(asset_path)
        .with_context(|| format!("Failed to read asset {}", asset_path.display()))?;
    let (summary, _) = PackageFileSummary::parse_prefix(&raw)?;
    let folder = summary.folder_name.trim();
    if folder.is_empty() || folder == "None" || !folder.starts_with('/') {
        return Ok(());
    }

    let rel = asset_path
        .strip_prefix(legacy_root)
        .unwrap_or(asset_path)
        .with_extension("");
    let rel_posix = rel.to_string_lossy().replace('\\', "/");

    let expected = if let Some(rest) = rel_posix.strip_prefix("acr/Content/") {
        format!("/Game/{rest}")
    } else if let Some(rest) = rel_posix.strip_prefix("Engine/Content/") {
        format!("/Engine/{rest}")
    } else {
        return Ok(());
    };

    if !folder.eq_ignore_ascii_case(&expected) {
        bail!(
            "Package identity mismatch in {}: FolderName='{}', expected '{}'",
            asset_path.display(),
            folder,
            expected
        );
    }
    Ok(())
}

pub fn read_fstring(buf: &[u8], pos: &mut usize) -> Result<String> {
    if *pos + 4 > buf.len() {
        bail!("Unexpected EOF reading FString length at offset {}", *pos);
    }
    let len = LittleEndian::read_i32(&buf[*pos..*pos + 4]);
    *pos += 4;
    if len == 0 {
        return Ok(String::new());
    }
    if len > 0 {
        let n = len as usize;
        if *pos + n > buf.len() {
            bail!("Unexpected EOF reading UTF-8 FString (len={n})");
        }
        let slice = &buf[*pos..*pos + n];
        *pos += n;
        let trimmed = slice.strip_suffix(&[0]).unwrap_or(slice);
        Ok(String::from_utf8_lossy(trimmed).into_owned())
    } else {
        let units = (-len) as usize;
        let bytes = units * 2;
        if *pos + bytes > buf.len() {
            bail!("Unexpected EOF reading UTF-16 FString (units={units})");
        }
        let mut u16s = Vec::with_capacity(units);
        for i in 0..units {
            u16s.push(LittleEndian::read_u16(&buf[*pos + i * 2..*pos + i * 2 + 2]));
        }
        *pos += bytes;
        if u16s.last() == Some(&0) {
            u16s.pop();
        }
        Ok(String::from_utf16_lossy(&u16s))
    }
}

pub fn write_fstring(out: &mut Vec<u8>, s: &str) {
    if s.is_empty() {
        out.extend_from_slice(&0i32.to_le_bytes());
        return;
    }
    if s.is_ascii() {
        let bytes = s.as_bytes();
        let len = (bytes.len() + 1) as i32;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(bytes);
        out.push(0);
    } else {
        let u16s: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
        let len = -(u16s.len() as i32);
        out.extend_from_slice(&len.to_le_bytes());
        for u in u16s {
            out.extend_from_slice(&u.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn uasset_header_parse_and_serialize_real_cooked_package() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let path = root.join(
            "work/acr/mods/selected_stages/legacy/acr/Content/Environments/WrcgDePanzerplatte/Textures/T_WrcgRoadSimpleL.uasset",
        );
        if !path.is_file() {
            return;
        }
        let raw_uasset = fs::read(&path).unwrap();
        let raw_uexp = fs::read(path.with_extension("uexp")).unwrap();
        let hdr = UAssetHeader::parse(&raw_uasset).unwrap();
        assert_eq!(hdr.names.len(), 10);
        assert_eq!(hdr.names_referenced_from_export_data_count, 4);
        assert_eq!(hdr.imports.len(), 3);
        assert_eq!(hdr.exports.len(), 1);
        assert_eq!(hdr.data_resources.len(), 3);

        let reserialized = hdr.serialize(raw_uexp.len());
        assert_eq!(reserialized.len(), raw_uasset.len());
        let hdr2 = UAssetHeader::parse(&reserialized).unwrap();
        assert_eq!(hdr2.folder_name, hdr.folder_name);
        assert_eq!(hdr2.names, hdr.names);
        assert_eq!(hdr2.imports, hdr.imports);
        assert_eq!(hdr2.exports, hdr.exports);
        assert_eq!(hdr2.preload_dependencies, hdr.preload_dependencies);
        assert_eq!(hdr2.data_resources, hdr.data_resources);
    }
}
