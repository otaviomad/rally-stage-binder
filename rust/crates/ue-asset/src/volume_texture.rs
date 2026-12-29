use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use std::fs;
use std::path::Path;

use crate::package::{DataResourceEntry, PACKAGE_TAG, UAssetHeader, read_fstring, write_fstring};
use crate::properties::UnversionedHeader;
use crate::texture2d::{
    LEGACY_FLAGS_INLINE, PixelFormat, SingleTextureHeaderSpec, TA_CLAMP, TF_BILINEAR,
    Texture2DBinary, build_single_texture_header,
};

/// Pure-Rust binary UE 5.6 cooked `VolumeTexture` asset reader & writer (1 inline mip, zero `.ubulk`).
///
/// Matches stock ACR 0.7 `WalesS4HafrenSouthBakedOcclusionTextures` `VolumeTexture` packages
/// (`T_ProbesSHCoeff_0` as `PF_FloatRGBA`, `T_ProbesSHCoeff_1..5` and `T_BakedShadow_0..3` as
/// `PF_B8G8R8A8`) byte-for-byte.
#[derive(Debug, Clone)]
pub struct VolumeTextureAsset {
    pub package_path: String,
    pub object_name: String,
    pub pixel_format: PixelFormat,
    pub size_x: u32,
    pub size_y: u32,
    pub size_z: u32,
    /// UE `TextureAddress` (`AddressMode`, slot 0). Stock DM volumes use `TA_Clamp` (1).
    pub address_mode: u8,
    /// Optional `LightingGuid` (slot 1, 16 bytes). Stock `T_BakedShadow_*` emits one; `T_ProbesSHCoeff_*` omits it.
    pub lighting_guid: Option<[u8; 16]>,
    /// UE `TextureCompressionSettings` (slot 4). Stock `PF_B8G8R8A8` uses `TC_VectorDisplacementmap` (5);
    /// `PF_FloatRGBA` uses `TC_HDR` (6).
    pub compression_settings: u8,
    /// UE `TextureFilter` (slot 5). Stock DM volumes use `TF_Bilinear` (1).
    pub filter: u8,
    /// `SRGB` (slot 15). Stock DM volumes use `false`.
    pub srgb: bool,
    /// `NeverStream` (slot 27). Stock DM volumes use `true`.
    pub never_stream: bool,
    /// Raw inline voxel bytes in UE `[z][y][x]` layout (`size_x * size_y * size_z * bpp`).
    pub voxels: Vec<u8>,
    /// Optional raw unversioned property block (including trailing `bHasGuid=0`) preserved on round-trip.
    pub raw_property_bytes: Option<Vec<u8>>,
}

impl VolumeTextureAsset {
    /// Build a single-mip inline `PF_B8G8R8A8` `VolumeTexture` matching stock
    /// `T_ProbesSHCoeff_1..5` and `T_BakedShadow_0..3` (`AddressMode = TA_Clamp`,
    /// `CompressionSettings = TC_VectorDisplacementmap`, `Filter = TF_Bilinear`,
    /// `SRGB = false`, `NeverStream = true`).
    pub fn new_bgra8(
        package_path: impl Into<String>,
        object_name: impl Into<String>,
        size_x: u32,
        size_y: u32,
        size_z: u32,
        voxels_bgra: Vec<u8>,
    ) -> Result<Self> {
        Self::new_checked(
            package_path.into(),
            object_name.into(),
            PixelFormat::B8G8R8A8,
            [size_x, size_y, size_z],
            voxels_bgra,
        )
    }

    /// Build a single-mip inline `PF_FloatRGBA` `VolumeTexture` matching stock
    /// `T_ProbesSHCoeff_0` (`AddressMode = TA_Clamp`, `CompressionSettings = TC_HDR`,
    /// `Filter = TF_Bilinear`, `SRGB = false`, `NeverStream = true`).
    pub fn new_float_rgba(
        package_path: impl Into<String>,
        object_name: impl Into<String>,
        size_x: u32,
        size_y: u32,
        size_z: u32,
        voxels_rgba16f: Vec<u8>,
    ) -> Result<Self> {
        Self::new_checked(
            package_path.into(),
            object_name.into(),
            PixelFormat::FloatRgba,
            [size_x, size_y, size_z],
            voxels_rgba16f,
        )
    }

    fn new_checked(
        package_path: String,
        object_name: String,
        pixel_format: PixelFormat,
        dims: [u32; 3],
        voxels: Vec<u8>,
    ) -> Result<Self> {
        let [size_x, size_y, size_z] = dims;
        let compression_settings = pixel_format.default_compression_settings();
        let expected = expected_volume_bytes(&pixel_format, size_x, size_y, size_z)
            .context("Invalid VolumeTexture dimensions")?;
        if size_x == 0 || size_y == 0 || size_z == 0 || voxels.len() != expected {
            bail!(
                "VolumeTexture '{object_name}' ({}) expected {expected} bytes for {size_x}x{size_y}x{size_z}, got {}",
                pixel_format.as_ue_name(),
                voxels.len()
            );
        }
        Ok(Self {
            package_path,
            object_name,
            pixel_format,
            size_x,
            size_y,
            size_z,
            address_mode: TA_CLAMP,
            lighting_guid: None,
            compression_settings,
            filter: TF_BILINEAR,
            srgb: false,
            never_stream: true,
            voxels,
            raw_property_bytes: None,
        })
    }

    /// Set an optional `LightingGuid` (slot 1), clearing any preserved raw property header.
    #[must_use]
    pub fn with_lighting_guid(mut self, lighting_guid: Option<[u8; 16]>) -> Self {
        self.lighting_guid = lighting_guid;
        self.raw_property_bytes = None;
        self
    }

    /// Read a cooked UE 5.6 `VolumeTexture` from `.uasset` and sibling `.uexp`.
    pub fn read_from_files(uasset_path: &Path) -> Result<Self> {
        let uasset = fs::read(uasset_path)
            .with_context(|| format!("Failed to read {}", uasset_path.display()))?;
        let uexp_path = uasset_path.with_extension("uexp");
        let uexp = fs::read(&uexp_path)
            .with_context(|| format!("Failed to read {}", uexp_path.display()))?;
        Self::from_bytes(&uasset, &uexp)
    }

    /// Parse a cooked UE 5.6 inline `VolumeTexture` from raw `.uasset` and `.uexp` bytes.
    pub fn from_bytes(uasset: &[u8], uexp: &[u8]) -> Result<Self> {
        let header = UAssetHeader::parse(uasset)?;
        if header.exports.is_empty() {
            bail!("VolumeTexture package has no exports");
        }
        let exp0 = &header.exports[0];
        let base_name = header
            .name_at(exp0.object_name.0)
            .unwrap_or("VolumeTexture");
        let object_name = join_ue_fname(base_name, exp0.object_name.1);

        if uexp.len() < 44 {
            bail!("VolumeTexture .uexp too short ({} bytes)", uexp.len());
        }
        let serial_end = if LittleEndian::read_u32(&uexp[uexp.len() - 4..]) == PACKAGE_TAG {
            uexp.len() - 4
        } else {
            uexp.len()
        };

        let platform_start = find_volume_serialize_start(&header, uexp, serial_end)?;
        let raw_property_bytes = uexp[..platform_start].to_vec();
        let props = extract_volume_props(&raw_property_bytes);

        // Layout after FUnversionedHeader + bHasGuid(0):
        //   FStripDataFlags x2 (4B), bCooked=1 (4B), pf_name (8B), skip_offset (8B), key (16B),
        //   SizeX/Y/Z (12B), pf_fstring, FirstMipToSerialize (4B), NumMips (4B), dr_idx (4B), voxels.
        let mut pos = platform_start + 8;
        if pos + 44 > serial_end {
            bail!("Truncated VolumeTexture FTexturePlatformData header");
        }
        let pf_name_idx = LittleEndian::read_i32(&uexp[pos..pos + 4]);
        pos += 8;
        let _skip_offset = LittleEndian::read_i64(&uexp[pos..pos + 8]);
        pos += 8 + 16; // skip_offset + 16-byte placeholder derived data key

        let size_x = LittleEndian::read_i32(&uexp[pos..pos + 4]);
        let size_y = LittleEndian::read_i32(&uexp[pos + 4..pos + 8]);
        let size_z = LittleEndian::read_i32(&uexp[pos + 8..pos + 12]);
        pos += 12;
        if size_x <= 0 || size_y <= 0 || size_z <= 0 {
            bail!("Invalid VolumeTexture dimensions ({size_x}x{size_y}x{size_z})");
        }

        let pf_str = read_fstring(uexp, &mut pos)?;
        let pixel_format = if pf_str.is_empty() {
            PixelFormat::from_ue_name(header.name_at(pf_name_idx).unwrap_or("PF_Unknown"))
        } else {
            PixelFormat::from_ue_name(&pf_str)
        };

        if pos + 12 > serial_end {
            bail!("Truncated VolumeTexture mip header");
        }
        let _first_mip = LittleEndian::read_i32(&uexp[pos..pos + 4]);
        let num_mips = LittleEndian::read_i32(&uexp[pos + 4..pos + 8]);
        let dr_idx = LittleEndian::read_i32(&uexp[pos + 8..pos + 12]);
        pos += 12;
        if num_mips != 1 {
            bail!("Only 1-mip inline VolumeTexture is supported, got NumMips={num_mips}");
        }
        let dr = header
            .data_resources
            .get(usize::try_from(dr_idx).context("Negative VolumeTexture DataResourceIndex")?)
            .with_context(|| format!("Missing DataResource[{dr_idx}] in VolumeTexture"))?;
        let data_len = usize::try_from(dr.serial_size).context("Negative VolumeTexture size")?;
        if pos + data_len > serial_end {
            bail!(
                "VolumeTexture payload ({data_len}B at {pos}) exceeds .uexp serial_end {serial_end}"
            );
        }
        let voxels = uexp[pos..pos + data_len].to_vec();

        Ok(Self {
            package_path: header.folder_name,
            object_name,
            pixel_format,
            size_x: size_x as u32,
            size_y: size_y as u32,
            size_z: size_z as u32,
            address_mode: props.address_mode,
            lighting_guid: props.lighting_guid,
            compression_settings: props.compression_settings,
            filter: props.filter,
            srgb: props.srgb,
            never_stream: props.never_stream,
            voxels,
            raw_property_bytes: Some(raw_property_bytes),
        })
    }

    /// Serialize this `VolumeTextureAsset` into UE 5.6 cooked `.uasset` + `.uexp` bytes (`ubulk: None`),
    /// matching `Texture2DAsset`'s packaging return type.
    pub fn to_package_bytes(&self) -> Result<Texture2DBinary> {
        let expected =
            expected_volume_bytes(&self.pixel_format, self.size_x, self.size_y, self.size_z)
                .context("Unsupported VolumeTexture format or overflowing dimensions")?;
        if self.size_x == 0 || self.size_y == 0 || self.size_z == 0 || self.voxels.len() != expected
        {
            bail!(
                "VolumeTexture '{}' ({}) expected {expected} voxel bytes for {}x{}x{}, got {}",
                self.object_name,
                self.pixel_format.as_ue_name(),
                self.size_x,
                self.size_y,
                self.size_z,
                self.voxels.len()
            );
        }

        let pf_name = self.pixel_format.as_ue_name();
        let mut uexp = Vec::with_capacity(self.voxels.len() + 160);
        if let Some(raw_props) = &self.raw_property_bytes {
            uexp.extend_from_slice(raw_props);
        } else {
            write_default_volume_props(&mut uexp, self);
        }

        // UTexture::Serialize + UVolumeTexture::Serialize (no extra bSerializeMipData int32 unlike Texture2D)
        uexp.extend_from_slice(&[0x05, 0x00, 0x05, 0x00]);
        uexp.extend_from_slice(&1i32.to_le_bytes()); // bCooked = 1
        uexp.extend_from_slice(&1i32.to_le_bytes()); // pf_name index = 1
        uexp.extend_from_slice(&0i32.to_le_bytes()); // pf_name number = 0

        let skip_offset_pos = uexp.len();
        uexp.extend_from_slice(&0i64.to_le_bytes());
        uexp.extend_from_slice(&[0u8; 16]); // placeholder derived data key

        uexp.extend_from_slice(&(self.size_x as i32).to_le_bytes());
        uexp.extend_from_slice(&(self.size_y as i32).to_le_bytes());
        uexp.extend_from_slice(&(self.size_z as i32).to_le_bytes());
        write_fstring(&mut uexp, pf_name);
        uexp.extend_from_slice(&0i32.to_le_bytes()); // FirstMipToSerialize = 0
        uexp.extend_from_slice(&1i32.to_le_bytes()); // NumMips = 1
        uexp.extend_from_slice(&0i32.to_le_bytes()); // DataResourceIndex = 0

        let voxel_offset = uexp.len() as i64;
        let voxel_len = self.voxels.len() as i64;
        uexp.extend_from_slice(&self.voxels);

        // Trailing 28 bytes (including PACKAGE_TAG): SizeX, SizeY, SizeZ, bIsVirtual=0, None=0i64, PACKAGE_TAG
        uexp.extend_from_slice(&(self.size_x as i32).to_le_bytes());
        uexp.extend_from_slice(&(self.size_y as i32).to_le_bytes());
        uexp.extend_from_slice(&(self.size_z as i32).to_le_bytes());
        uexp.extend_from_slice(&0i32.to_le_bytes()); // bIsVirtual = 0

        let none_pos = uexp.len();
        let skip_offset = (none_pos - skip_offset_pos) as i64;
        LittleEndian::write_i64(&mut uexp[skip_offset_pos..skip_offset_pos + 8], skip_offset);
        uexp.extend_from_slice(&0i64.to_le_bytes()); // None = 0i64

        let serial_size = uexp.len() as i64;
        uexp.extend_from_slice(&PACKAGE_TAG.to_le_bytes());

        let (obj_base, obj_num) = split_ue_fname(&self.object_name);
        let (pkg_base, _pkg_num) = split_ue_fname(&self.package_path);
        let data_resources = vec![DataResourceEntry {
            flags: 0,
            serial_offset: voxel_offset,
            duplicate_serial_offset: -1,
            serial_size: voxel_len,
            raw_size: voxel_len,
            outer_index: 0,
            legacy_bulk_data_flags: LEGACY_FLAGS_INLINE,
        }];
        let header = build_single_texture_header(SingleTextureHeaderSpec {
            folder_name: &self.package_path,
            object_name_base: obj_base,
            object_name_number: obj_num,
            package_name_base: pkg_base,
            pf_name,
            class_name: "VolumeTexture",
            default_class_name: "Default__VolumeTexture",
            serial_size,
            data_resources,
            trailing_null_bytes: 1,
        });
        let uasset = header.serialize(uexp.len());
        Ok(Texture2DBinary {
            uasset,
            uexp,
            ubulk: None,
        })
    }

    /// Write cooked `.uasset` and `.uexp` to disk.
    pub fn write_to_files(&self, uasset_path: &Path) -> Result<()> {
        let bin = self.to_package_bytes()?;
        if let Some(parent) = uasset_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(uasset_path, &bin.uasset)?;
        fs::write(uasset_path.with_extension("uexp"), &bin.uexp)?;
        Ok(())
    }
}

/// Split a UE5 `FName` string with a trailing numeric suffix (`"T_BakedShadow_0"` -> `("T_BakedShadow", 1)`).
///
/// Leading zeroes on multi-digit suffixes (`"Foo_01"`) are left intact, matching UE5's `FName` parser.
pub(crate) fn split_ue_fname(name: &str) -> (&str, i32) {
    let Some((prefix, suffix)) = name.rsplit_once('_') else {
        return (name, 0);
    };
    if prefix.is_empty() || suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return (name, 0);
    }
    if suffix.len() > 1 && suffix.starts_with('0') {
        return (name, 0);
    }
    match suffix.parse::<i32>() {
        Ok(n) if (0..i32::MAX).contains(&n) => (prefix, n + 1),
        _ => (name, 0),
    }
}

fn join_ue_fname(base: &str, number: i32) -> String {
    if number > 0 {
        format!("{base}_{}", number - 1)
    } else {
        base.to_string()
    }
}

fn expected_volume_bytes(
    fmt: &PixelFormat,
    size_x: u32,
    size_y: u32,
    size_z: u32,
) -> Option<usize> {
    let slice = fmt.mip_byte_size(size_x, size_y)?;
    slice.checked_mul(size_z as usize)
}

fn find_volume_serialize_start(
    header: &UAssetHeader,
    uexp: &[u8],
    serial_end: usize,
) -> Result<usize> {
    let expected_none_pos = serial_end.saturating_sub(8);
    let max_scan = serial_end.saturating_sub(44).min(4096);
    for pos in 4..=max_scan {
        if uexp[pos] == 0x05
            && uexp[pos + 1] == 0x00
            && uexp[pos + 2] == 0x05
            && uexp[pos + 3] == 0x00
            && LittleEndian::read_i32(&uexp[pos + 4..pos + 8]) == 1
        {
            let pf_idx = LittleEndian::read_i32(&uexp[pos + 8..pos + 12]);
            let pf_num = LittleEndian::read_i32(&uexp[pos + 12..pos + 16]);
            if pf_num == 0
                && let Some(name) = header.name_at(pf_idx)
                && name.starts_with("PF_")
            {
                let skip_off_pos = pos + 16;
                let skip_off = LittleEndian::read_i64(&uexp[skip_off_pos..skip_off_pos + 8]);
                if skip_off > 0 && (skip_off_pos as i64 + skip_off) as usize == expected_none_pos {
                    return Ok(pos);
                }
            }
        }
    }
    bail!("Failed to locate UVolumeTexture cooked platform data in .uexp")
}

struct ParsedVolumeProps {
    address_mode: u8,
    lighting_guid: Option<[u8; 16]>,
    compression_settings: u8,
    filter: u8,
    srgb: bool,
    never_stream: bool,
}

/// Extract fields from a UE 5.6 unversioned `UVolumeTexture` property block (verified against
/// `bin/acr_stage.usmap`: [0] `AddressMode`, [1] `LightingGuid`, [4] `CompressionSettings`,
/// [5] `Filter`, [15] `SRGB`, [27] `NeverStream`).
fn extract_volume_props(raw_props: &[u8]) -> ParsedVolumeProps {
    let mut parsed = ParsedVolumeProps {
        address_mode: 0,
        lighting_guid: None,
        compression_settings: 0,
        filter: 3, // TF_Default
        srgb: true,
        never_stream: false,
    };
    let mut pos = 0usize;
    if let Ok(hdr) = UnversionedHeader::read(raw_props, &mut pos) {
        for (slot, is_zero) in hdr.slots() {
            if slot > 27 {
                break;
            }
            if is_zero {
                match slot {
                    0 => parsed.address_mode = 0,
                    4 => parsed.compression_settings = 0,
                    5 => parsed.filter = 0,
                    15 => parsed.srgb = false,
                    27 => parsed.never_stream = false,
                    _ => {}
                }
                continue;
            }
            match slot {
                0 if pos < raw_props.len() => {
                    parsed.address_mode = raw_props[pos];
                    pos += 1;
                }
                1 if pos + 16 <= raw_props.len() => {
                    let mut g = [0u8; 16];
                    g.copy_from_slice(&raw_props[pos..pos + 16]);
                    parsed.lighting_guid = Some(g);
                    pos += 16;
                }
                2 | 3 | 24 | 26 if pos + 4 <= raw_props.len() => pos += 4,
                4 if pos < raw_props.len() => {
                    parsed.compression_settings = raw_props[pos];
                    pos += 1;
                }
                5 if pos < raw_props.len() => {
                    parsed.filter = raw_props[pos];
                    pos += 1;
                }
                6..=11 | 13..=14 | 16..=21 if pos < raw_props.len() => pos += 1,
                15 if pos < raw_props.len() => {
                    parsed.srgb = raw_props[pos] != 0;
                    pos += 1;
                }
                22 if pos + 4 <= raw_props.len() => {
                    let count = LittleEndian::read_i32(&raw_props[pos..pos + 4]);
                    pos += 4;
                    if count < 0 {
                        break;
                    }
                    let Some(skip) = (count as usize).checked_mul(4) else {
                        break;
                    };
                    if pos + skip > raw_props.len() {
                        break;
                    }
                    pos += skip;
                }
                23 if pos + 8 <= raw_props.len() => pos += 8,
                27 if pos < raw_props.len() => {
                    parsed.never_stream = raw_props[pos] != 0;
                    pos += 1;
                }
                _ => break,
            }
        }
    }
    parsed
}

/// Synthesize a UE 5.6 unversioned `UVolumeTexture` property block matching stock ACR 0.7
/// `WalesS4HafrenSouthBakedOcclusionTextures` byte-for-byte.
fn write_default_volume_props(out: &mut Vec<u8>, asset: &VolumeTextureAsset) {
    let mut slots = Vec::with_capacity(6);
    slots.push((0usize, asset.address_mode == 0));
    if asset.lighting_guid.is_some() {
        slots.push((1usize, false));
    }
    slots.push((4usize, asset.compression_settings == 0));
    slots.push((5usize, asset.filter == 0));
    if !asset.srgb {
        slots.push((15usize, false));
    }
    if asset.never_stream {
        slots.push((27usize, false));
    }
    UnversionedHeader::from_slots(&slots).write(out);

    if asset.address_mode != 0 {
        out.push(asset.address_mode);
    }
    if let Some(guid) = asset.lighting_guid {
        out.extend_from_slice(&guid);
    }
    if asset.compression_settings != 0 {
        out.push(asset.compression_settings);
    }
    if asset.filter != 0 {
        out.push(asset.filter);
    }
    if !asset.srgb {
        out.push(0u8);
    }
    if asset.never_stream {
        out.push(1u8);
    }
    out.extend_from_slice(&0i32.to_le_bytes()); // bHasGuid = 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::package::verify_package_identity;
    use crate::properties::{PropertyValue, read_unversioned_properties};
    use crate::usmap::Usmap;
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
    fn split_ue_fname_matches_ue5_numeric_suffix_rules() {
        assert_eq!(split_ue_fname("T_BakedShadow_0"), ("T_BakedShadow", 1));
        assert_eq!(split_ue_fname("T_BakedShadow_3"), ("T_BakedShadow", 4));
        assert_eq!(split_ue_fname("T_ProbesSHCoeff_5"), ("T_ProbesSHCoeff", 6));
        assert_eq!(
            split_ue_fname("T_IndirectionTexture_M"),
            ("T_IndirectionTexture_M", 0)
        );
        assert_eq!(split_ue_fname("T_Foo_01"), ("T_Foo_01", 0));
    }

    use crate::texture2d::{TC_HDR, TC_VECTOR_DISPLACEMENTMAP};

    fn assert_voltex_usmap_props(usmap: &Usmap, raw_uexp: &[u8], expected_tc: u8) {
        let mut pos = 0usize;
        let props =
            read_unversioned_properties(raw_uexp, &mut pos, usmap, "VolumeTexture").unwrap();
        assert_eq!(
            props.get("AddressMode"),
            Some(&PropertyValue::Byte(TA_CLAMP))
        );
        assert_eq!(
            props.get("CompressionSettings"),
            Some(&PropertyValue::Byte(expected_tc))
        );
        assert_eq!(props.get("Filter"), Some(&PropertyValue::Byte(TF_BILINEAR)));
        assert_eq!(props.get("SRGB"), Some(&PropertyValue::Bool(false)));
        assert_eq!(props.get("NeverStream"), Some(&PropertyValue::Bool(true)));
    }

    #[test]
    fn volume_texture_float_rgba_matches_stock_wales_sh0() {
        let sh0_voxels: Vec<u8> = (0..(4 * 4 * 4 * 8)).map(|i| (i & 0xFF) as u8).collect();
        let sh0 = VolumeTextureAsset::new_float_rgba(
            "/Game/Levels/TestBakedOcclusionTextures/T_ProbesSHCoeff_0",
            "T_ProbesSHCoeff_0",
            4,
            4,
            4,
            sh0_voxels.clone(),
        )
        .unwrap();
        let bin0 = sh0.to_package_bytes().unwrap();
        assert!(bin0.ubulk.is_none());
        let expected_sh0_props = [
            0x00, 0x02, 0x03, 0x04, 0x09, 0x02, 0x0b, 0x03, // header
            0x01, 0x06, 0x01, 0x00, 0x01, // Clamp, TC_HDR, Bilinear, linear, NS
            0x00, 0x00, 0x00, 0x00, // bHasGuid=0
        ];
        assert_eq!(&bin0.uexp[..expected_sh0_props.len()], &expected_sh0_props);
        let rt0 = VolumeTextureAsset::from_bytes(&bin0.uasset, &bin0.uexp).unwrap();
        assert_eq!(rt0.object_name, "T_ProbesSHCoeff_0");
        assert_eq!(rt0.pixel_format, PixelFormat::FloatRgba);
        assert_eq!((rt0.size_x, rt0.size_y, rt0.size_z), (4, 4, 4));
        assert_eq!(rt0.compression_settings, TC_HDR);
        assert_eq!(rt0.address_mode, TA_CLAMP);
        assert_eq!(rt0.filter, TF_BILINEAR);
        assert!(!rt0.srgb && rt0.never_stream);
        assert_eq!(rt0.lighting_guid, None);
        assert_eq!(rt0.voxels, sh0_voxels);

        let usmap_path = workspace_root().join("bin/acr_stage.usmap");
        if usmap_path.is_file() {
            let usmap = Usmap::open(&usmap_path).unwrap();
            assert_voltex_usmap_props(&usmap, &bin0.uexp, TC_HDR);
        }

        let tmp = std::env::temp_dir().join("ue_asset_voltex_identity_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let out_uasset =
            tmp.join("acr/Content/Levels/TestBakedOcclusionTextures/T_ProbesSHCoeff_0.uasset");
        sh0.write_to_files(&out_uasset).unwrap();
        verify_package_identity(&tmp, &out_uasset).unwrap();
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        assert!(
            VolumeTextureAsset::new_float_rgba(
                "/Game/V",
                "V",
                4,
                4,
                4,
                vec![0u8; 4 * 4 * 4 * 8 - 1]
            )
            .is_err()
        );
    }

    #[test]
    fn volume_texture_bgra8_matches_stock_wales_sh1_and_baked_shadow() {
        let voxels: Vec<u8> = (0..(4 * 4 * 4 * 4))
            .map(|i| ((i * 3) & 0xFF) as u8)
            .collect();
        let sh1 = VolumeTextureAsset::new_bgra8(
            "/Game/Levels/TestBakedOcclusionTextures/T_ProbesSHCoeff_1",
            "T_ProbesSHCoeff_1",
            4,
            4,
            4,
            voxels.clone(),
        )
        .unwrap();
        let bin1 = sh1.to_package_bytes().unwrap();
        assert!(bin1.ubulk.is_none());
        let expected_sh1_props = [
            0x00, 0x02, 0x03, 0x04, 0x09, 0x02, 0x0b, 0x03, // header
            0x01, 0x05, 0x01, 0x00,
            0x01, // Clamp, TC_VectorDisplacementmap, Bilinear, linear, NS
            0x00, 0x00, 0x00, 0x00, // bHasGuid=0
        ];
        assert_eq!(&bin1.uexp[..expected_sh1_props.len()], &expected_sh1_props);
        let rt1 = VolumeTextureAsset::from_bytes(&bin1.uasset, &bin1.uexp).unwrap();
        assert_eq!(rt1.object_name, "T_ProbesSHCoeff_1");
        assert_eq!(rt1.pixel_format, PixelFormat::B8G8R8A8);
        assert_eq!(rt1.compression_settings, TC_VECTOR_DISPLACEMENTMAP);
        assert_eq!(rt1.voxels, voxels);

        // Verify FName split in .uasset and trailing 28-byte footer including PACKAGE_TAG
        let hdr1 = UAssetHeader::parse(&bin1.uasset).unwrap();
        assert_eq!(
            hdr1.name_at(hdr1.exports[0].object_name.0),
            Some("T_ProbesSHCoeff")
        );
        assert_eq!(hdr1.exports[0].object_name.1, 2);
        assert_eq!(
            hdr1.data_resources[0].legacy_bulk_data_flags,
            LEGACY_FLAGS_INLINE
        );
        assert_eq!(hdr1.trailing_null_bytes, 1);
        let tail = &bin1.uexp[bin1.uexp.len() - 28..];
        assert_eq!(LittleEndian::read_i32(&tail[0..4]), 4);
        assert_eq!(LittleEndian::read_i32(&tail[4..8]), 4);
        assert_eq!(LittleEndian::read_i32(&tail[8..12]), 4);
        assert_eq!(LittleEndian::read_i32(&tail[12..16]), 0);
        assert_eq!(LittleEndian::read_i64(&tail[16..24]), 0);
        assert_eq!(LittleEndian::read_u32(&tail[24..28]), PACKAGE_TAG);

        let guid = [
            0x64, 0x96, 0xf0, 0x9b, 0xb1, 0xab, 0x4c, 0x4f, 0x82, 0x16, 0x2c, 0x54, 0xa2, 0xf9,
            0x11, 0x09,
        ];
        let shad = VolumeTextureAsset::new_bgra8(
            "/Game/Levels/TestBakedOcclusionTextures/T_BakedShadow_0",
            "T_BakedShadow_0",
            4,
            4,
            4,
            voxels,
        )
        .unwrap()
        .with_lighting_guid(Some(guid));
        let bin_s = shad.to_package_bytes().unwrap();
        assert_eq!(
            &bin_s.uexp[..8],
            &[0x00, 0x04, 0x02, 0x04, 0x09, 0x02, 0x0b, 0x03]
        );
        assert_eq!(&bin_s.uexp[9..25], &guid);
        let rt_s = VolumeTextureAsset::from_bytes(&bin_s.uasset, &bin_s.uexp).unwrap();
        assert_eq!(rt_s.lighting_guid, Some(guid));
        assert_eq!(rt_s.object_name, "T_BakedShadow_0");

        let usmap_path = workspace_root().join("bin/acr_stage.usmap");
        if usmap_path.is_file() {
            let usmap = Usmap::open(&usmap_path).unwrap();
            assert_voltex_usmap_props(&usmap, &bin1.uexp, TC_VECTOR_DISPLACEMENTMAP);
            assert_voltex_usmap_props(&usmap, &bin_s.uexp, TC_VECTOR_DISPLACEMENTMAP);
        }
        assert!(
            VolumeTextureAsset::new_bgra8("/Game/V", "V", 4, 4, 4, vec![0u8; 4 * 4 * 4 * 4 - 1])
                .is_err()
        );
    }
}
