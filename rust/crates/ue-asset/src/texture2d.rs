use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use std::fs;
use std::path::Path;

use crate::package::{
    DEFAULT_COOKED_PACKAGE_FLAGS, DataResourceEntry, FullExportEntry, FullImportEntry, PACKAGE_TAG,
    UAssetHeader, read_fstring, write_fstring,
};
use crate::properties::UnversionedHeader;

/// Legacy bulk data flags used in UE 5.6 `FObjectDataResource::LegacyBulkDataFlags`.
pub const BULKDATA_PAYLOAD_AT_END_OF_FILE: u32 = 0x0008;
pub const BULKDATA_FORCE_INLINE_PAYLOAD: u32 = 0x0040;
pub const BULKDATA_PAYLOAD_IN_SEPARATE_FILE: u32 = 0x0100;

pub const LEGACY_FLAGS_INLINE: u32 =
    BULKDATA_PAYLOAD_AT_END_OF_FILE | BULKDATA_FORCE_INLINE_PAYLOAD;
pub const LEGACY_FLAGS_UBULK: u32 =
    BULKDATA_PAYLOAD_AT_END_OF_FILE | BULKDATA_PAYLOAD_IN_SEPARATE_FILE;

/// Supported UE 5.6 cooked `Texture2D` pixel formats.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PixelFormat {
    Dxt1,
    Dxt5,
    Bc5,
    Bc7,
    B8G8R8A8,
    Other(String),
}

impl PixelFormat {
    pub fn as_ue_name(&self) -> &str {
        match self {
            Self::Dxt1 => "PF_DXT1",
            Self::Dxt5 => "PF_DXT5",
            Self::Bc5 => "PF_BC5",
            Self::Bc7 => "PF_BC7",
            Self::B8G8R8A8 => "PF_B8G8R8A8",
            Self::Other(s) => s.as_str(),
        }
    }

    pub fn from_ue_name(name: &str) -> Self {
        match name {
            "PF_DXT1" => Self::Dxt1,
            "PF_DXT5" => Self::Dxt5,
            "PF_BC5" => Self::Bc5,
            "PF_BC7" => Self::Bc7,
            "PF_B8G8R8A8" => Self::B8G8R8A8,
            other => Self::Other(other.to_string()),
        }
    }

    /// Expected byte size for a single 2D mip of dimensions `(width, height)`.
    pub fn mip_byte_size(&self, width: u32, height: u32) -> Option<usize> {
        let w = width.max(1) as usize;
        let h = height.max(1) as usize;
        match self {
            Self::Dxt1 => Some(w.div_ceil(4) * h.div_ceil(4) * 8),
            Self::Dxt5 | Self::Bc5 | Self::Bc7 => Some(w.div_ceil(4) * h.div_ceil(4) * 16),
            Self::B8G8R8A8 => Some(w * h * 4),
            Self::Other(_) => None,
        }
    }

    /// Default UE `TextureCompressionSettings` enum byte for this pixel format.
    pub fn default_compression_settings(&self) -> u8 {
        match self {
            Self::Bc5 => 1,  // TC_Normalmap
            Self::Bc7 => 11, // TC_BC7
            Self::Dxt1 | Self::Dxt5 | Self::Other(_) => 0,
            Self::B8G8R8A8 => 5, // TC_VectorDisplacementmap / uncompressed
        }
    }
}

/// Where a mip's bulk payload is stored in the cooked package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MipStorage {
    /// Stored inline inside `.uexp` (`LegacyBulkDataFlags = 0x48`).
    Inline,
    /// Stored externally inside `.ubulk` (`LegacyBulkDataFlags = 0x108`).
    ExternalUbulk,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Texture2DMip {
    pub size_x: i32,
    pub size_y: i32,
    pub size_z: i32,
    pub data: Vec<u8>,
    pub storage: MipStorage,
}

/// Serialized binary output of a cooked UE 5.6 `Texture2D`.
#[derive(Debug, Clone)]
pub struct Texture2DBinary {
    pub uasset: Vec<u8>,
    pub uexp: Vec<u8>,
    pub ubulk: Option<Vec<u8>>,
}

/// Pure-Rust binary UE 5.6 cooked `Texture2D` asset reader & writer.
#[derive(Debug, Clone)]
pub struct Texture2DAsset {
    pub package_path: String,
    pub object_name: String,
    pub pixel_format: PixelFormat,
    pub size_x: i32,
    pub size_y: i32,
    pub num_slices: u32,
    pub srgb: bool,
    pub never_stream: bool,
    pub compression_settings: u8,
    pub lighting_guid: [u8; 16],
    pub first_mip_to_serialize: i32,
    pub mips: Vec<Texture2DMip>,
    /// Optional raw unversioned property block (including trailing 4-byte `bHasGuid=0`)
    /// preserved verbatim on round-trip from an existing cooked asset.
    pub raw_property_bytes: Option<Vec<u8>>,
}

impl Texture2DAsset {
    /// Create a new UE 5.6 cooked `Texture2D` ready for direct binary serialization
    /// (zero JSON, zero `UaTool`).
    pub fn new(
        package_path: impl Into<String>,
        object_name: impl Into<String>,
        pixel_format: PixelFormat,
        size_x: i32,
        size_y: i32,
        srgb: bool,
        mips: Vec<Texture2DMip>,
    ) -> Self {
        let compression_settings = pixel_format.default_compression_settings();
        Self {
            package_path: package_path.into(),
            object_name: object_name.into(),
            pixel_format,
            size_x,
            size_y,
            num_slices: 1,
            srgb,
            never_stream: true,
            compression_settings,
            lighting_guid: [0x11; 16],
            first_mip_to_serialize: 0,
            mips,
            raw_property_bytes: None,
        }
    }

    /// Read a cooked UE 5.6 `Texture2D` from `.uasset` (plus sibling `.uexp` and optional `.ubulk`).
    pub fn read_from_files(uasset_path: &Path) -> Result<Self> {
        let uasset = fs::read(uasset_path)
            .with_context(|| format!("Failed to read {}", uasset_path.display()))?;
        let uexp_path = uasset_path.with_extension("uexp");
        let uexp = fs::read(&uexp_path)
            .with_context(|| format!("Failed to read {}", uexp_path.display()))?;
        let ubulk_path = uasset_path.with_extension("ubulk");
        let ubulk = if ubulk_path.is_file() {
            Some(
                fs::read(&ubulk_path)
                    .with_context(|| format!("Failed to read {}", ubulk_path.display()))?,
            )
        } else {
            None
        };
        Self::from_bytes(&uasset, &uexp, ubulk.as_deref())
    }

    /// Parse a cooked UE 5.6 `Texture2D` from raw `.uasset`, `.uexp`, and optional `.ubulk` bytes.
    pub fn from_bytes(uasset: &[u8], uexp: &[u8], ubulk: Option<&[u8]>) -> Result<Self> {
        let header = UAssetHeader::parse(uasset)?;
        if header.exports.is_empty() {
            bail!("Texture2D package has no exports");
        }
        let exp0 = &header.exports[0];
        let object_name = header
            .name_at(exp0.object_name.0)
            .unwrap_or("Texture2D")
            .to_string();

        if uexp.len() < 32 {
            bail!("Texture2D .uexp too short ({} bytes)", uexp.len());
        }
        let serial_end =
            if uexp.len() >= 4 && LittleEndian::read_u32(&uexp[uexp.len() - 4..]) == PACKAGE_TAG {
                uexp.len() - 4
            } else {
                uexp.len()
            };

        // Locate the start of UTexture::Serialize (FStripDataFlags 05 00, 05 00, bCooked=1, bHasPlatformData=1, PixelFormatName)
        let platform_start = find_texture_serialize_start(&header, uexp, serial_end)?;
        let raw_property_bytes = uexp[..platform_start].to_vec();

        // Parse basic properties from raw_property_bytes when possible
        let (srgb, never_stream, compression_settings, lighting_guid) =
            extract_basic_texture_props(&raw_property_bytes);

        let mut pos = platform_start;
        // Skip 2x FStripDataFlags (4B) + bCooked (4B) + bSerializeMipData (4B)
        pos += 12;
        if pos + 40 > serial_end {
            bail!("Truncated FTexturePlatformData header");
        }
        let pf_name_idx = LittleEndian::read_i32(&uexp[pos..pos + 4]);
        let _pf_name_num = LittleEndian::read_i32(&uexp[pos + 4..pos + 8]);
        pos += 8;

        let _skip_offset = LittleEndian::read_i64(&uexp[pos..pos + 8]);
        pos += 8;

        // 16-byte placeholder derived data / opt key
        pos += 16;

        let size_x = LittleEndian::read_i32(&uexp[pos..pos + 4]);
        let size_y = LittleEndian::read_i32(&uexp[pos + 4..pos + 8]);
        let packed_data = LittleEndian::read_u32(&uexp[pos + 8..pos + 12]);
        pos += 12;
        let num_slices = packed_data & 0x3FFF_FFFF;

        let pf_str = read_fstring(uexp, &mut pos)?;
        let pixel_format = if pf_str.is_empty() {
            PixelFormat::from_ue_name(header.name_at(pf_name_idx).unwrap_or("PF_Unknown"))
        } else {
            PixelFormat::from_ue_name(&pf_str)
        };

        if pos + 8 > serial_end {
            bail!("Truncated FirstMipToSerialize / NumMips");
        }
        let first_mip_to_serialize = LittleEndian::read_i32(&uexp[pos..pos + 4]);
        let num_mips = LittleEndian::read_i32(&uexp[pos + 4..pos + 8]);
        pos += 8;
        if !(0..=32).contains(&num_mips) {
            bail!("Implausible Texture2D NumMips {num_mips}");
        }

        let mips = parse_texture_mips(
            &header,
            uexp,
            ubulk,
            &mut pos,
            serial_end,
            num_mips as usize,
        )?;

        Ok(Self {
            package_path: header.folder_name,
            object_name,
            pixel_format,
            size_x,
            size_y,
            num_slices: num_slices.max(1),
            srgb,
            never_stream,
            compression_settings,
            lighting_guid,
            first_mip_to_serialize,
            mips,
            raw_property_bytes: Some(raw_property_bytes),
        })
    }

    /// Serialize this `Texture2DAsset` into UE 5.6 cooked `.uasset`, `.uexp`, and optional `.ubulk` bytes.
    pub fn to_bytes(&self) -> Result<Texture2DBinary> {
        if self.mips.is_empty() {
            bail!(
                "Cannot serialize Texture2D '{}' with 0 mips",
                self.object_name
            );
        }

        let pf_name = self.pixel_format.as_ue_name();

        let mut uexp = Vec::new();
        if let Some(raw_props) = &self.raw_property_bytes {
            uexp.extend_from_slice(raw_props);
        } else {
            write_default_texture2d_props(
                &mut uexp,
                self.size_x,
                self.size_y,
                &self.lighting_guid,
                self.compression_settings,
                self.srgb,
                self.never_stream,
            );
        }

        // UTexture::Serialize + UTexture2D::Serialize strip flags (2x 05 00)
        uexp.extend_from_slice(&[0x05, 0x00, 0x05, 0x00]);
        uexp.extend_from_slice(&1i32.to_le_bytes());
        uexp.extend_from_slice(&1i32.to_le_bytes());
        uexp.extend_from_slice(&1i32.to_le_bytes());
        uexp.extend_from_slice(&0i32.to_le_bytes());

        let skip_offset_pos = uexp.len();
        uexp.extend_from_slice(&0i64.to_le_bytes());
        uexp.extend_from_slice(&[0u8; 16]);

        uexp.extend_from_slice(&self.size_x.to_le_bytes());
        uexp.extend_from_slice(&self.size_y.to_le_bytes());
        uexp.extend_from_slice(&self.num_slices.max(1).to_le_bytes());

        write_fstring(&mut uexp, pf_name);

        uexp.extend_from_slice(&self.first_mip_to_serialize.to_le_bytes());
        uexp.extend_from_slice(&(self.mips.len() as i32).to_le_bytes());

        let (data_resources, ubulk) = serialize_texture_mips(&self.mips, &mut uexp);

        // bIsVirtual = 0
        uexp.extend_from_slice(&0i32.to_le_bytes());

        let none_pos = uexp.len();
        let skip_offset = (none_pos - skip_offset_pos) as i64;
        LittleEndian::write_i64(&mut uexp[skip_offset_pos..skip_offset_pos + 8], skip_offset);
        uexp.extend_from_slice(&0i64.to_le_bytes());

        let serial_size = uexp.len() as i64;
        uexp.extend_from_slice(&PACKAGE_TAG.to_le_bytes());

        let header = build_texture2d_header(
            &self.package_path,
            &self.object_name,
            pf_name,
            serial_size,
            data_resources,
        );

        let uasset = header.serialize(uexp.len());
        Ok(Texture2DBinary {
            uasset,
            uexp,
            ubulk,
        })
    }

    /// Write `.uasset`, `.uexp`, and (if any mip uses `ExternalUbulk`) `.ubulk` to disk.
    pub fn write_to_files(&self, uasset_path: &Path) -> Result<()> {
        let bin = self.to_bytes()?;
        if let Some(parent) = uasset_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(uasset_path, &bin.uasset)?;
        fs::write(uasset_path.with_extension("uexp"), &bin.uexp)?;
        if let Some(ubulk) = &bin.ubulk {
            fs::write(uasset_path.with_extension("ubulk"), ubulk)?;
        }
        Ok(())
    }
}

/// Locate the start of `UTexture::Serialize` inside `.uexp` by verifying the UE 5.6
/// strip flags + `bCooked=1` + `PixelFormatName` + self-consistent `SkipOffset`.
fn parse_texture_mips(
    header: &UAssetHeader,
    uexp: &[u8],
    ubulk: Option<&[u8]>,
    pos: &mut usize,
    serial_end: usize,
    num_mips: usize,
) -> Result<Vec<Texture2DMip>> {
    let mut mips = Vec::with_capacity(num_mips);
    for mip_idx in 0..num_mips {
        if *pos + 4 > serial_end {
            bail!("Truncated DataResourceIndex for mip {mip_idx}");
        }
        let dr_idx = LittleEndian::read_i32(&uexp[*pos..*pos + 4]);
        *pos += 4;

        let dr = header
            .data_resources
            .get(dr_idx as usize)
            .with_context(|| format!("Missing DataResource[{dr_idx}] for mip {mip_idx}"))?;

        let is_external = (dr.legacy_bulk_data_flags & BULKDATA_PAYLOAD_IN_SEPARATE_FILE) != 0
            && (dr.legacy_bulk_data_flags & BULKDATA_FORCE_INLINE_PAYLOAD) == 0;

        let data_len = dr.serial_size.max(0) as usize;
        let (storage, mip_bytes) = if is_external {
            let bulk = ubulk.with_context(|| {
                format!("Mip {mip_idx} references external .ubulk data, but no .ubulk provided")
            })?;
            let off = dr.serial_offset.max(0) as usize;
            if off + data_len > bulk.len() {
                bail!(
                    "Mip {mip_idx} .ubulk range {off}..{} exceeds .ubulk len {}",
                    off + data_len,
                    bulk.len()
                );
            }
            (
                MipStorage::ExternalUbulk,
                bulk[off..off + data_len].to_vec(),
            )
        } else {
            if *pos + data_len > serial_end {
                bail!(
                    "Mip {mip_idx} inline payload ({data_len}B at {}) exceeds .uexp serial_end {serial_end}",
                    *pos
                );
            }
            let bytes = uexp[*pos..*pos + data_len].to_vec();
            *pos += data_len;
            (MipStorage::Inline, bytes)
        };

        if *pos + 12 > serial_end {
            bail!("Truncated mip {mip_idx} dimensions");
        }
        let mip_x = LittleEndian::read_i32(&uexp[*pos..*pos + 4]);
        let mip_y = LittleEndian::read_i32(&uexp[*pos + 4..*pos + 8]);
        let mip_z = LittleEndian::read_i32(&uexp[*pos + 8..*pos + 12]);
        *pos += 12;

        mips.push(Texture2DMip {
            size_x: mip_x,
            size_y: mip_y,
            size_z: mip_z,
            data: mip_bytes,
            storage,
        });
    }
    Ok(mips)
}

fn serialize_texture_mips(
    mips: &[Texture2DMip],
    uexp: &mut Vec<u8>,
) -> (Vec<DataResourceEntry>, Option<Vec<u8>>) {
    let mut data_resources = Vec::with_capacity(mips.len());
    let mut ubulk_buf = Vec::new();
    let mut has_ubulk = false;

    for (i, mip) in mips.iter().enumerate() {
        uexp.extend_from_slice(&(i as i32).to_le_bytes());

        let len = mip.data.len() as i64;
        match mip.storage {
            MipStorage::Inline => {
                let serial_offset = uexp.len() as i64;
                uexp.extend_from_slice(&mip.data);
                data_resources.push(DataResourceEntry {
                    flags: 0,
                    serial_offset,
                    duplicate_serial_offset: -1,
                    serial_size: len,
                    raw_size: len,
                    outer_index: 0,
                    legacy_bulk_data_flags: LEGACY_FLAGS_INLINE,
                });
            }
            MipStorage::ExternalUbulk => {
                has_ubulk = true;
                let serial_offset = ubulk_buf.len() as i64;
                ubulk_buf.extend_from_slice(&mip.data);
                data_resources.push(DataResourceEntry {
                    flags: 0,
                    serial_offset,
                    duplicate_serial_offset: -1,
                    serial_size: len,
                    raw_size: len,
                    outer_index: 0,
                    legacy_bulk_data_flags: LEGACY_FLAGS_UBULK,
                });
            }
        }

        uexp.extend_from_slice(&mip.size_x.to_le_bytes());
        uexp.extend_from_slice(&mip.size_y.to_le_bytes());
        uexp.extend_from_slice(&mip.size_z.to_le_bytes());
    }

    (data_resources, has_ubulk.then_some(ubulk_buf))
}

fn build_texture2d_header(
    package_path: &str,
    object_name: &str,
    pf_name: &str,
    serial_size: i64,
    data_resources: Vec<DataResourceEntry>,
) -> UAssetHeader {
    let names = vec![
        "None".to_string(),
        pf_name.to_string(),
        object_name.to_string(),
        package_path.to_string(),
        "/Script/CoreUObject".to_string(),
        "Package".to_string(),
        "/Script/Engine".to_string(),
        "Class".to_string(),
        "Texture2D".to_string(),
        "Default__Texture2D".to_string(),
    ];

    let imports = vec![
        FullImportEntry::new(4, 7, -2, 8),
        FullImportEntry::new(4, 5, 0, 6),
        FullImportEntry::new(6, 8, -2, 9),
    ];

    let exports = vec![FullExportEntry {
        class_index: -1,
        super_index: 0,
        template_index: -3,
        outer_index: 0,
        object_name: (2, 0),
        object_flags: 0x0000_000B,
        serial_size,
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
        ser_before_create_deps: 2,
        create_before_create_deps: 0,
    }];

    UAssetHeader {
        folder_name: package_path.to_string(),
        package_flags: DEFAULT_COOKED_PACKAGE_FLAGS,
        names,
        names_referenced_from_export_data_count: 4,
        imports,
        exports,
        preload_dependencies: vec![-1, -3],
        data_resources,
        trailing_null_bytes: 12,
    }
}

fn find_texture_serialize_start(
    header: &UAssetHeader,
    uexp: &[u8],
    serial_end: usize,
) -> Result<usize> {
    let expected_none_pos = serial_end.saturating_sub(8);
    let max_scan = serial_end.saturating_sub(48).min(4096);
    for pos in 4..=max_scan {
        if uexp[pos] == 0x05
            && uexp[pos + 1] == 0x00
            && uexp[pos + 2] == 0x05
            && uexp[pos + 3] == 0x00
            && LittleEndian::read_i32(&uexp[pos + 4..pos + 8]) == 1
            && LittleEndian::read_i32(&uexp[pos + 8..pos + 12]) == 1
        {
            let pf_idx = LittleEndian::read_i32(&uexp[pos + 12..pos + 16]);
            let pf_num = LittleEndian::read_i32(&uexp[pos + 16..pos + 20]);
            if pf_num == 0
                && let Some(name) = header.name_at(pf_idx)
                && name.starts_with("PF_")
            {
                let skip_off_pos = pos + 20;
                let skip_off = LittleEndian::read_i64(&uexp[skip_off_pos..skip_off_pos + 8]);
                if skip_off > 0 && (skip_off_pos as i64 + skip_off) as usize == expected_none_pos {
                    return Ok(pos);
                }
            }
        }
    }
    bail!("Failed to locate UTexture2D cooked platform data in .uexp")
}

/// Extract basic fields (`srgb`, `never_stream`, `compression_settings`, `lighting_guid`)
/// from a UE 5.6 unversioned `UTexture2D` property block.
fn extract_basic_texture_props(raw_props: &[u8]) -> (bool, bool, u8, [u8; 16]) {
    let mut srgb = true;
    let mut never_stream = false;
    let mut compression_settings = 0u8;
    let mut lighting_guid = [0u8; 16];

    let mut pos = 0usize;
    if let Ok(hdr) = UnversionedHeader::read(raw_props, &mut pos) {
        for (slot, is_zero) in hdr.slots() {
            match slot {
                // Standard UE 5.6 UTexture2D schema slots observed in ACR:
                // 4: ImportedSize (IntPoint = 8B)
                4 if !is_zero && pos + 8 <= raw_props.len() => pos += 8,
                // 5: LightingGuid (Guid = 16B)
                5 if !is_zero && pos + 16 <= raw_props.len() => {
                    lighting_guid.copy_from_slice(&raw_props[pos..pos + 16]);
                    pos += 16;
                }
                // 8: CompressionSettings (u8)
                8 if !is_zero && pos < raw_props.len() => {
                    compression_settings = raw_props[pos];
                    pos += 1;
                }
                // 19: SRGB (bool)
                19 => {
                    if is_zero {
                        srgb = false;
                    } else if pos < raw_props.len() {
                        srgb = raw_props[pos] != 0;
                        pos += 1;
                    }
                }
                // 31: NeverStream (bool)
                31 => {
                    if is_zero {
                        never_stream = false;
                    } else if pos < raw_props.len() {
                        never_stream = raw_props[pos] != 0;
                        pos += 1;
                    }
                }
                _ => break,
            }
        }
    }
    (srgb, never_stream, compression_settings, lighting_guid)
}

/// Synthesize a standard UE 5.6 unversioned `UTexture2D` property block matching ACR cooked assets.
fn write_default_texture2d_props(
    out: &mut Vec<u8>,
    size_x: i32,
    size_y: i32,
    lighting_guid: &[u8; 16],
    compression_settings: u8,
    srgb: bool,
    never_stream: bool,
) {
    let mut slots = vec![(4usize, false), (5usize, false), (8usize, false)];
    if !srgb {
        slots.push((19, false));
    }
    if never_stream {
        slots.push((31, false));
    }
    let hdr = UnversionedHeader::from_slots(&slots);
    hdr.write(out);

    // Slot 4: ImportedSize (IntPoint)
    out.extend_from_slice(&size_x.to_le_bytes());
    out.extend_from_slice(&size_y.to_le_bytes());
    // Slot 5: LightingGuid (16B)
    out.extend_from_slice(lighting_guid);
    // Slot 8: CompressionSettings (u8)
    out.push(compression_settings);
    // Slot 19: SRGB (if false)
    if !srgb {
        out.push(0u8);
    }
    // Slot 31: NeverStream (if true)
    if never_stream {
        out.push(1u8);
    }
    // bHasGuid = 0
    out.extend_from_slice(&0i32.to_le_bytes());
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
    fn oracle_parse_and_roundtrip_real_cooked_textures() {
        let root = workspace_root();
        let legacy = root.join("work/acr/mods/selected_stages/legacy");
        let tex_dir = legacy.join("acr/Content/Environments/WrcgDePanzerplatte/Textures");
        if !tex_dir.is_dir() {
            return;
        }

        // 1. Small DXT1 texture (4x4, 3 mips)
        let dxt1_path = tex_dir.join("T_WrcgRoadSimpleL.uasset");
        if dxt1_path.is_file() {
            let tex = Texture2DAsset::read_from_files(&dxt1_path).unwrap();
            assert_eq!(tex.pixel_format, PixelFormat::Dxt1);
            assert_eq!(tex.size_x, 4);
            assert_eq!(tex.size_y, 4);
            assert_eq!(tex.mips.len(), 3);
            assert_eq!(tex.mips[0].data.len(), 8);
            assert!(!tex.srgb);
            assert!(tex.never_stream);

            let rt = tex.to_bytes().unwrap();
            assert!(rt.ubulk.is_none());
            let tex2 = Texture2DAsset::from_bytes(&rt.uasset, &rt.uexp, None).unwrap();
            assert_eq!(tex2.package_path, tex.package_path);
            assert_eq!(tex2.object_name, tex.object_name);
            assert_eq!(tex2.pixel_format, tex.pixel_format);
            assert_eq!(tex2.size_x, tex.size_x);
            assert_eq!(tex2.size_y, tex.size_y);
            assert_eq!(tex2.mips, tex.mips);
        }

        // 2. Large BC7 texture (2048x2048, 12 mips, ~5.59 MB)
        let bc7_path = tex_dir.join("T_WrcgRoadSimpleB.uasset");
        if bc7_path.is_file() {
            let tex = Texture2DAsset::read_from_files(&bc7_path).unwrap();
            assert_eq!(tex.pixel_format, PixelFormat::Bc7);
            assert_eq!(tex.size_x, 2048);
            assert_eq!(tex.size_y, 2048);
            assert_eq!(tex.mips.len(), 12);
            assert_eq!(tex.mips[0].data.len(), 2048 * 2048); // BC7 = 1 byte/px

            let rt = tex.to_bytes().unwrap();
            let tex2 = Texture2DAsset::from_bytes(&rt.uasset, &rt.uexp, None).unwrap();
            assert_eq!(tex2.pixel_format, PixelFormat::Bc7);
            assert_eq!(tex2.size_x, 2048);
            assert_eq!(tex2.size_y, 2048);
            assert_eq!(tex2.mips.len(), 12);
            assert_eq!(tex2.mips[0].data, tex.mips[0].data);
            assert_eq!(tex2.mips[11].data, tex.mips[11].data);
        }

        // 3. Normal map BC5 texture
        let bc5_path = tex_dir.join("T_WrcgRoadSimpleN.uasset");
        if bc5_path.is_file() {
            let tex = Texture2DAsset::read_from_files(&bc5_path).unwrap();
            assert_eq!(tex.pixel_format, PixelFormat::Bc5);
            assert_eq!(tex.size_x, 2048);
            assert_eq!(tex.size_y, 2048);
            assert_eq!(tex.mips.len(), 12);
        }
    }

    #[test]
    fn synthetic_texture2d_all_formats_and_ubulk_roundtrip() {
        for fmt in [
            PixelFormat::Dxt1,
            PixelFormat::Dxt5,
            PixelFormat::Bc5,
            PixelFormat::Bc7,
            PixelFormat::B8G8R8A8,
        ] {
            let m0_len = fmt.mip_byte_size(16, 16).unwrap();
            let m1_len = fmt.mip_byte_size(8, 8).unwrap();
            let m2_len = fmt.mip_byte_size(4, 4).unwrap();
            let tex = Texture2DAsset::new(
                "/Game/Test/T_Synthetic",
                "T_Synthetic",
                fmt.clone(),
                16,
                16,
                fmt != PixelFormat::Bc5,
                vec![
                    Texture2DMip {
                        size_x: 16,
                        size_y: 16,
                        size_z: 1,
                        data: vec![0xAA; m0_len],
                        storage: MipStorage::ExternalUbulk,
                    },
                    Texture2DMip {
                        size_x: 8,
                        size_y: 8,
                        size_z: 1,
                        data: vec![0xBB; m1_len],
                        storage: MipStorage::Inline,
                    },
                    Texture2DMip {
                        size_x: 4,
                        size_y: 4,
                        size_z: 1,
                        data: vec![0xCC; m2_len],
                        storage: MipStorage::Inline,
                    },
                ],
            );

            let bin = tex.to_bytes().unwrap();
            assert!(bin.ubulk.is_some());
            assert_eq!(bin.ubulk.as_ref().unwrap().len(), m0_len);

            let decoded =
                Texture2DAsset::from_bytes(&bin.uasset, &bin.uexp, bin.ubulk.as_deref()).unwrap();
            assert_eq!(decoded.pixel_format, fmt);
            assert_eq!(decoded.size_x, 16);
            assert_eq!(decoded.size_y, 16);
            assert_eq!(decoded.mips, tex.mips);

            // Verify package identity check passes on written file
            let tmp = std::env::temp_dir().join(format!("ue_asset_tex_test_{}", fmt.as_ue_name()));
            let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
            let out_uasset = tmp.join("acr/Content/Test/T_Synthetic.uasset");
            tex.write_to_files(&out_uasset).unwrap();
            verify_package_identity(&tmp, &out_uasset).unwrap();
            let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        }
    }
}
