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

/// UE 5.6 `TextureCompressionSettings` enum values (verified against `bin/acr_stage.usmap`).
pub const TC_DEFAULT: u8 = 0;
pub const TC_NORMALMAP: u8 = 1;
pub const TC_MASKS: u8 = 2;
pub const TC_GRAYSCALE: u8 = 3;
pub const TC_VECTOR_DISPLACEMENTMAP: u8 = 5;
pub const TC_HDR: u8 = 6;
pub const TC_EDITOR_ICON: u8 = 7;
pub const TC_BC7: u8 = 11;

/// UE 5.6 `TextureAddress` enum values (verified against `bin/acr_stage.usmap`).
pub const TA_WRAP: u8 = 0;
pub const TA_CLAMP: u8 = 1;
pub const TA_MIRROR: u8 = 2;

/// UE 5.6 `TextureFilter` enum values (verified against `bin/acr_stage.usmap`).
pub const TF_NEAREST: u8 = 0;
pub const TF_BILINEAR: u8 = 1;
pub const TF_TRILINEAR: u8 = 2;
pub const TF_DEFAULT: u8 = 3;

/// UE 5.6 `TextureGroup` enum values (verified against `bin/acr_stage.usmap` and legacy UI assets).
pub const TEXTUREGROUP_WORLD_NORMAL_MAP: u8 = 1;
pub const TEXTUREGROUP_UI: u8 = 16;

/// Supported UE 5.6 cooked texture pixel formats.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PixelFormat {
    Dxt1,
    Dxt5,
    Bc5,
    Bc7,
    B8G8R8A8,
    G16,
    FloatRgba,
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
            Self::G16 => "PF_G16",
            Self::FloatRgba => "PF_FloatRGBA",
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
            "PF_G16" => Self::G16,
            "PF_FloatRGBA" => Self::FloatRgba,
            other => Self::Other(other.to_string()),
        }
    }

    /// Expected byte size for a single 2D mip of dimensions `(width, height)`.
    pub fn mip_byte_size(&self, width: u32, height: u32) -> Option<usize> {
        let w = width.max(1) as usize;
        let h = height.max(1) as usize;
        match self {
            Self::Dxt1 => w.div_ceil(4).checked_mul(h.div_ceil(4))?.checked_mul(8),
            Self::Dxt5 | Self::Bc5 | Self::Bc7 => {
                w.div_ceil(4).checked_mul(h.div_ceil(4))?.checked_mul(16)
            }
            Self::B8G8R8A8 => w.checked_mul(h)?.checked_mul(4),
            Self::G16 => w.checked_mul(h)?.checked_mul(2),
            Self::FloatRgba => w.checked_mul(h)?.checked_mul(8),
            Self::Other(_) => None,
        }
    }

    /// Default UE `TextureCompressionSettings` enum byte for this pixel format.
    pub fn default_compression_settings(&self) -> u8 {
        match self {
            Self::Bc5 => TC_NORMALMAP,
            Self::Bc7 => TC_BC7,
            Self::G16 => TC_GRAYSCALE,
            Self::FloatRgba => TC_HDR,
            Self::Dxt1 | Self::Dxt5 | Self::Other(_) => TC_DEFAULT,
            Self::B8G8R8A8 => TC_VECTOR_DISPLACEMENTMAP,
        }
    }
}

/// Controls whether an optional default-valued unversioned texture property slot is emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionalPropEmit {
    Emit,
    Omit,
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
    /// Optional explicit UE `TextureAddress` enum byte (`AddressX`, slot 2).
    pub address_x: Option<u8>,
    /// Optional explicit UE `TextureAddress` enum byte (`AddressY`, slot 3).
    pub address_y: Option<u8>,
    /// Optional explicit UE `TextureFilter` enum byte (`Filter`, slot 9).
    pub filter: Option<u8>,
    /// Optional explicit UE `TextureGroup` enum byte (`LODGroup`, slot 15).
    /// When `None`, `TC_Normalmap` emits `TEXTUREGROUP_WORLD_NORMAL_MAP` (1) and all other
    /// compression settings omit slot 15 for byte-exact parity with existing cooked textures.
    pub lod_group: Option<u8>,
    pub lighting_guid: [u8; 16],
    /// Controls whether `LightingGuid` (slot 5) is emitted when synthesizing unversioned properties.
    pub lighting_guid_mode: OptionalPropEmit,
    /// Controls whether `CompressionSettings` (slot 8) is emitted when equal to `TC_DEFAULT` (0).
    pub default_compression_mode: OptionalPropEmit,
    /// Trailing zero bytes after `FObjectDataResource` table in `.uasset`.
    pub header_trailing_null_bytes: usize,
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
        let all_inline = mips.iter().all(|m| m.storage == MipStorage::Inline);
        Self {
            package_path: package_path.into(),
            object_name: object_name.into(),
            pixel_format,
            size_x,
            size_y,
            num_slices: 1,
            srgb,
            never_stream: all_inline,
            compression_settings,
            address_x: None,
            address_y: None,
            filter: None,
            lod_group: None,
            lighting_guid: [0x11; 16],
            lighting_guid_mode: OptionalPropEmit::Emit,
            default_compression_mode: OptionalPropEmit::Emit,
            header_trailing_null_bytes: 12,
            first_mip_to_serialize: 0,
            mips,
            raw_property_bytes: None,
        }
    }

    /// Build a single-mip inline `PF_G16` linear lookup texture (`AddressX/Y = TA_Clamp`,
    /// `CompressionSettings = TC_Grayscale`, `Filter = TF_Nearest`, `SRGB = false`,
    /// `NeverStream = true`, zero `LightingGuid`), matching stock ACR 0.7
    /// `T_ProbeColumnsHeightAtlas_M` byte-for-byte.
    pub fn new_g16_inline(
        package_path: impl Into<String>,
        object_name: impl Into<String>,
        width: u32,
        height: u32,
        pixels_u16: &[u16],
    ) -> Result<Self> {
        let name = object_name.into();
        let expected_pixels = (width as usize)
            .checked_mul(height as usize)
            .context("Invalid G16 dimensions")?;
        if width == 0 || height == 0 || pixels_u16.len() != expected_pixels {
            bail!(
                "G16 texture '{name}' expected {expected_pixels} pixels for {width}x{height}, got {}",
                pixels_u16.len()
            );
        }
        let mut raw = Vec::with_capacity(
            expected_pixels
                .checked_mul(2)
                .context("G16 byte size overflow")?,
        );
        for &px in pixels_u16 {
            raw.extend_from_slice(&px.to_le_bytes());
        }
        let mut asset = Self::new(
            package_path,
            name,
            PixelFormat::G16,
            width as i32,
            height as i32,
            false,
            vec![Texture2DMip {
                size_x: width as i32,
                size_y: height as i32,
                size_z: 1,
                data: raw,
                storage: MipStorage::Inline,
            }],
        )
        .with_compression_settings(TC_GRAYSCALE)
        .with_address_mode(TA_CLAMP, TA_CLAMP)
        .with_filter(TF_NEAREST)
        .with_never_stream(true);
        asset.lighting_guid_mode = OptionalPropEmit::Omit;
        asset.default_compression_mode = OptionalPropEmit::Omit;
        asset.header_trailing_null_bytes = 1;
        Ok(asset)
    }

    /// Build a single-mip inline `PF_B8G8R8A8` linear lookup texture (`AddressX/Y = TA_Clamp`,
    /// `CompressionSettings = TC_Default` omitted, `Filter = TF_Nearest`, `SRGB = false`,
    /// `NeverStream = true`, zero `LightingGuid`), matching stock ACR 0.7
    /// `T_IndirectionTexture_M` byte-for-byte.
    pub fn new_bgra8_linear_inline(
        package_path: impl Into<String>,
        object_name: impl Into<String>,
        width: u32,
        height: u32,
        pixels_bgra: Vec<u8>,
    ) -> Result<Self> {
        let name = object_name.into();
        let expected = PixelFormat::B8G8R8A8
            .mip_byte_size(width, height)
            .context("Invalid linear BGRA8 dimensions")?;
        if width == 0 || height == 0 || pixels_bgra.len() != expected {
            bail!(
                "Linear BGRA8 texture '{name}' expected {expected} bytes for {width}x{height}, got {}",
                pixels_bgra.len()
            );
        }
        let mut asset = Self::new(
            package_path,
            name,
            PixelFormat::B8G8R8A8,
            width as i32,
            height as i32,
            false,
            vec![Texture2DMip {
                size_x: width as i32,
                size_y: height as i32,
                size_z: 1,
                data: pixels_bgra,
                storage: MipStorage::Inline,
            }],
        )
        .with_compression_settings(TC_DEFAULT)
        .with_address_mode(TA_CLAMP, TA_CLAMP)
        .with_filter(TF_NEAREST)
        .with_never_stream(true);
        asset.lighting_guid_mode = OptionalPropEmit::Omit;
        asset.default_compression_mode = OptionalPropEmit::Omit;
        asset.header_trailing_null_bytes = 1;
        Ok(asset)
    }

    /// Build a single-mip inline `PF_B8G8R8A8` UI texture (`TC_EditorIcon`, `TEXTUREGROUP_UI`,
    /// `NeverStream = true`, `sRGB = true`) matching stock ACR and legacy `DT_TracksTextures`.
    pub fn new_ui_bgra8(
        package_path: impl Into<String>,
        object_name: impl Into<String>,
        size_x: u32,
        size_y: u32,
        bgra_pixels: Vec<u8>,
    ) -> Result<Self> {
        let name = object_name.into();
        let expected = PixelFormat::B8G8R8A8
            .mip_byte_size(size_x, size_y)
            .context("Invalid UI BGRA8 dimensions")?;
        if size_x == 0 || size_y == 0 || bgra_pixels.len() != expected {
            bail!(
                "UI BGRA8 texture '{name}' expected {expected} bytes for {size_x}x{size_y}, got {}",
                bgra_pixels.len()
            );
        }
        Ok(Self::new(
            package_path,
            name,
            PixelFormat::B8G8R8A8,
            size_x as i32,
            size_y as i32,
            true,
            vec![Texture2DMip {
                size_x: size_x as i32,
                size_y: size_y as i32,
                size_z: 1,
                data: bgra_pixels,
                storage: MipStorage::Inline,
            }],
        )
        .with_compression_settings(TC_EDITOR_ICON)
        .with_lod_group(TEXTUREGROUP_UI)
        .with_never_stream(true))
    }

    /// Build a single-mip inline `PF_DXT1` wide UI backdrop (`TC_Default`, `TEXTUREGROUP_UI`,
    /// `NeverStream = true`, `sRGB = true`) matching stock ACR `DT_LoadingScreen` textures.
    pub fn new_ui_dxt1(
        package_path: impl Into<String>,
        object_name: impl Into<String>,
        size_x: u32,
        size_y: u32,
        dxt1_mip0: Vec<u8>,
    ) -> Result<Self> {
        let name = object_name.into();
        let expected = PixelFormat::Dxt1
            .mip_byte_size(size_x, size_y)
            .context("Invalid UI DXT1 dimensions")?;
        if size_x == 0 || size_y == 0 || dxt1_mip0.len() != expected {
            bail!(
                "UI DXT1 texture '{name}' expected {expected} bytes for {size_x}x{size_y}, got {}",
                dxt1_mip0.len()
            );
        }
        Ok(Self::new(
            package_path,
            name,
            PixelFormat::Dxt1,
            size_x as i32,
            size_y as i32,
            true,
            vec![Texture2DMip {
                size_x: size_x as i32,
                size_y: size_y as i32,
                size_z: 1,
                data: dxt1_mip0,
                storage: MipStorage::Inline,
            }],
        )
        .with_compression_settings(TC_DEFAULT)
        .with_lod_group(TEXTUREGROUP_UI)
        .with_never_stream(true))
    }

    /// Set an explicit UE `TextureGroup` (`LODGroup`, slot 15), clearing any preserved raw header.
    #[must_use]
    pub fn with_lod_group(mut self, lod_group: u8) -> Self {
        self.lod_group = Some(lod_group);
        self.raw_property_bytes = None;
        self
    }

    /// Set an explicit UE `TextureCompressionSettings` (slot 8), clearing any preserved raw header.
    #[must_use]
    pub fn with_compression_settings(mut self, compression_settings: u8) -> Self {
        self.compression_settings = compression_settings;
        self.raw_property_bytes = None;
        self
    }

    /// Set `NeverStream` (slot 31), clearing any preserved raw header.
    #[must_use]
    pub fn with_never_stream(mut self, never_stream: bool) -> Self {
        self.never_stream = never_stream;
        self.raw_property_bytes = None;
        self
    }

    /// Set explicit `AddressX` / `AddressY` (`TextureAddress` slots 2/3), clearing any raw header.
    #[must_use]
    pub fn with_address_mode(mut self, address_x: u8, address_y: u8) -> Self {
        self.address_x = Some(address_x);
        self.address_y = Some(address_y);
        self.raw_property_bytes = None;
        self
    }

    /// Set explicit `Filter` (`TextureFilter` slot 9), clearing any preserved raw header.
    #[must_use]
    pub fn with_filter(mut self, filter: u8) -> Self {
        self.filter = Some(filter);
        self.raw_property_bytes = None;
        self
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
        let parsed = extract_basic_texture_props(&raw_property_bytes);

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
            srgb: parsed.srgb,
            never_stream: parsed.never_stream,
            compression_settings: parsed.compression_settings,
            address_x: parsed.address_x,
            address_y: parsed.address_y,
            filter: parsed.filter,
            lod_group: parsed.lod_group,
            lighting_guid: parsed.lighting_guid,
            lighting_guid_mode: parsed.lighting_guid_mode,
            default_compression_mode: parsed.default_compression_mode,
            header_trailing_null_bytes: header.trailing_null_bytes,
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
            write_default_texture2d_props(&mut uexp, self);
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

        let header = build_single_texture_header(SingleTextureHeaderSpec {
            folder_name: &self.package_path,
            object_name_base: &self.object_name,
            object_name_number: 0,
            package_name_base: &self.package_path,
            pf_name,
            class_name: "Texture2D",
            default_class_name: "Default__Texture2D",
            serial_size,
            data_resources,
            trailing_null_bytes: self.header_trailing_null_bytes,
        });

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

pub(crate) struct SingleTextureHeaderSpec<'a> {
    pub folder_name: &'a str,
    pub object_name_base: &'a str,
    pub object_name_number: i32,
    pub package_name_base: &'a str,
    pub pf_name: &'a str,
    pub class_name: &'a str,
    pub default_class_name: &'a str,
    pub serial_size: i64,
    pub data_resources: Vec<DataResourceEntry>,
    pub trailing_null_bytes: usize,
}

pub(crate) fn build_single_texture_header(spec: SingleTextureHeaderSpec<'_>) -> UAssetHeader {
    let names = vec![
        "None".to_string(),
        spec.pf_name.to_string(),
        spec.object_name_base.to_string(),
        spec.package_name_base.to_string(),
        "/Script/CoreUObject".to_string(),
        "Package".to_string(),
        "/Script/Engine".to_string(),
        "Class".to_string(),
        spec.class_name.to_string(),
        spec.default_class_name.to_string(),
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
        object_name: (2, spec.object_name_number),
        object_flags: 0x0000_000B,
        serial_size: spec.serial_size,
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
        folder_name: spec.folder_name.to_string(),
        package_flags: DEFAULT_COOKED_PACKAGE_FLAGS,
        names,
        names_referenced_from_export_data_count: 4,
        imports,
        exports,
        preload_dependencies: vec![-1, -3],
        data_resources: spec.data_resources,
        trailing_null_bytes: spec.trailing_null_bytes,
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

struct ParsedTextureProps {
    srgb: bool,
    never_stream: bool,
    compression_settings: u8,
    default_compression_mode: OptionalPropEmit,
    address_x: Option<u8>,
    address_y: Option<u8>,
    filter: Option<u8>,
    lod_group: Option<u8>,
    lighting_guid: [u8; 16],
    lighting_guid_mode: OptionalPropEmit,
}

/// Extract basic fields from a UE 5.6 unversioned `UTexture2D` property block (derived-first slot
/// order verified against `bin/acr_stage.usmap`: `Texture2D` [0..5], `Texture` [5..27],
/// `StreamableRenderAsset` [27..38]).
fn extract_basic_texture_props(raw_props: &[u8]) -> ParsedTextureProps {
    let mut parsed = ParsedTextureProps {
        srgb: true,
        never_stream: false,
        compression_settings: 0,
        default_compression_mode: OptionalPropEmit::Omit,
        address_x: None,
        address_y: None,
        filter: None,
        lod_group: None,
        lighting_guid: [0u8; 16],
        lighting_guid_mode: OptionalPropEmit::Omit,
    };

    let mut pos = 0usize;
    if let Ok(hdr) = UnversionedHeader::read(raw_props, &mut pos) {
        for (slot, is_zero) in hdr.slots() {
            if slot > 31 {
                break;
            }
            if is_zero {
                match slot {
                    2 => parsed.address_x = Some(0),
                    3 => parsed.address_y = Some(0),
                    8 => parsed.default_compression_mode = OptionalPropEmit::Emit,
                    9 => parsed.filter = Some(0),
                    15 => parsed.lod_group = Some(0),
                    19 => parsed.srgb = false,
                    31 => parsed.never_stream = false,
                    _ => {}
                }
                continue;
            }
            match slot {
                // 0: FirstResourceMemMip, 6: LevelIndex, 7: LODBias, 28: NumCinematicMipLevels, 30: StreamingIndex
                0 | 6 | 7 | 28 | 30 if pos + 4 <= raw_props.len() => pos += 4,
                // 1: bTemporarilyDisableStreaming, 10..=14: MipLoadOptions..bOodlePreserveExtremes,
                // 17..=18: DownscaleOptions/Availability, 20..=25: bNoTiling..bAsyncResourceReleaseHasBeenStarted
                1 | 10..=14 | 17..=18 | 20..=25 if pos < raw_props.len() => pos += 1,
                2 if pos < raw_props.len() => {
                    parsed.address_x = Some(raw_props[pos]);
                    pos += 1;
                }
                3 if pos < raw_props.len() => {
                    parsed.address_y = Some(raw_props[pos]);
                    pos += 1;
                }
                // 4: ImportedSize (IntPoint = 8B), 27: ForceMipLevelsToBeResidentTimestamp (f64)
                4 | 27 if pos + 8 <= raw_props.len() => pos += 8,
                // 5: LightingGuid (Guid = 16B)
                5 if pos + 16 <= raw_props.len() => {
                    parsed
                        .lighting_guid
                        .copy_from_slice(&raw_props[pos..pos + 16]);
                    parsed.lighting_guid_mode = OptionalPropEmit::Emit;
                    pos += 16;
                }
                // 8: CompressionSettings (u8)
                8 if pos < raw_props.len() => {
                    parsed.compression_settings = raw_props[pos];
                    parsed.default_compression_mode = OptionalPropEmit::Emit;
                    pos += 1;
                }
                // 9: Filter (TextureFilter u8)
                9 if pos < raw_props.len() => {
                    parsed.filter = Some(raw_props[pos]);
                    pos += 1;
                }
                // 15: LODGroup (TextureGroup u8)
                15 if pos < raw_props.len() => {
                    parsed.lod_group = Some(raw_props[pos]);
                    pos += 1;
                }
                // 19: SRGB (bool)
                19 if pos < raw_props.len() => {
                    parsed.srgb = raw_props[pos] != 0;
                    pos += 1;
                }
                // 26: AssetUserData (TArray<UAssetUserData*>)
                26 if pos + 4 <= raw_props.len() => {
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
                // 31: NeverStream (bool)
                31 if pos < raw_props.len() => {
                    parsed.never_stream = raw_props[pos] != 0;
                    pos += 1;
                }
                // 16 (PerPlatformFloat), 29 (PerQualityLevelInt), or truncated payload
                _ => break,
            }
        }
    }
    parsed
}

/// Synthesize a standard UE 5.6 unversioned `UTexture2D` property block matching ACR cooked assets.
fn write_default_texture2d_props(out: &mut Vec<u8>, asset: &Texture2DAsset) {
    let effective_lod_group = asset.lod_group.or_else(|| {
        (asset.compression_settings == TC_NORMALMAP).then_some(TEXTUREGROUP_WORLD_NORMAL_MAP)
    });
    let emit_compression = asset.default_compression_mode == OptionalPropEmit::Emit
        || asset.compression_settings != TC_DEFAULT;

    let mut slots = Vec::with_capacity(9);
    if asset.address_x.is_some() {
        slots.push((2usize, false));
    }
    if asset.address_y.is_some() {
        slots.push((3usize, false));
    }
    slots.push((4usize, false));
    if asset.lighting_guid_mode == OptionalPropEmit::Emit {
        slots.push((5usize, false));
    }
    if emit_compression {
        slots.push((8usize, false));
    }
    if let Some(filter) = asset.filter {
        slots.push((9usize, filter == 0));
    }
    if effective_lod_group.is_some() {
        slots.push((15usize, false));
    }
    if !asset.srgb {
        slots.push((19usize, false));
    }
    if asset.never_stream {
        slots.push((31usize, false));
    }
    let hdr = UnversionedHeader::from_slots(&slots);
    hdr.write(out);

    if let Some(ax) = asset.address_x {
        out.push(ax);
    }
    if let Some(ay) = asset.address_y {
        out.push(ay);
    }
    // Slot 4: ImportedSize (IntPoint)
    out.extend_from_slice(&asset.size_x.to_le_bytes());
    out.extend_from_slice(&asset.size_y.to_le_bytes());
    // Slot 5: LightingGuid (16B)
    if asset.lighting_guid_mode == OptionalPropEmit::Emit {
        out.extend_from_slice(&asset.lighting_guid);
    }
    // Slot 8: CompressionSettings (u8)
    if emit_compression {
        out.push(asset.compression_settings);
    }
    // Slot 9: Filter (u8, omitted when TF_Nearest == 0 via zero mask)
    if let Some(filter) = asset.filter
        && filter != 0
    {
        out.push(filter);
    }
    // Slot 15: LODGroup (TextureGroup u8)
    if let Some(lg) = effective_lod_group {
        out.push(lg);
    }
    // Slot 19: SRGB (if false)
    if !asset.srgb {
        out.push(0u8);
    }
    // Slot 31: NeverStream (if true)
    if asset.never_stream {
        out.push(1u8);
    }
    // bHasGuid = 0
    out.extend_from_slice(&0i32.to_le_bytes());
}

/// Pure-Rust, zero-`unsafe` BC1 / DXT1 opaque block compressor (`4x4` pixels -> 8 bytes).
///
/// Uses covariance principal-axis projection followed by least-squares RGB565 endpoint refinement
/// (strictly 4-color opaque mode when endpoints differ, preserving `A = 255` across all blocks).
pub fn encode_rgba_to_bc1(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        bail!("BC1 encode requires non-zero dimensions (got {width}x{height})");
    }
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .context("BC1 image dimensions overflow")?;
    if rgba.len() != expected_len {
        bail!(
            "BC1 encode RGBA buffer length mismatch: expected {expected_len} for {width}x{height}, got {}",
            rgba.len()
        );
    }

    let blocks_x = (width as usize).div_ceil(4);
    let blocks_y = (height as usize).div_ceil(4);
    let mut out = Vec::with_capacity(blocks_x * blocks_y * 8);
    let w = width as usize;
    let h = height as usize;

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut block = [[0u8; 3]; 16];
            for py in 0..4 {
                let sy = (by * 4 + py).min(h - 1);
                for px in 0..4 {
                    let sx = (bx * 4 + px).min(w - 1);
                    let off = (sy * w + sx) * 4;
                    block[py * 4 + px] = [rgba[off], rgba[off + 1], rgba[off + 2]];
                }
            }
            let encoded = encode_bc1_block(&block);
            out.extend_from_slice(&encoded);
        }
    }
    Ok(out)
}

/// Re-encode only the BC1 RGB color half of an existing BC3 / `PF_DXT5` image, copying each
/// 8-byte BC4 alpha block from `source_bc3` verbatim so authored alpha masks stay bit-exact.
pub fn encode_rgba_to_bc3_with_source_alpha(
    rgba: &[u8],
    width: u32,
    height: u32,
    source_bc3: &[u8],
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        bail!("BC3 re-encode requires non-zero dimensions (got {width}x{height})");
    }
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .context("BC3 re-encode dimensions overflow")?;
    if rgba.len() != expected_len {
        bail!(
            "BC3 re-encode RGBA buffer length mismatch: expected {expected_len} for {width}x{height}, got {}",
            rgba.len()
        );
    }
    let blocks_x = (width as usize).div_ceil(4);
    let blocks_y = (height as usize).div_ceil(4);
    let block_count = blocks_x
        .checked_mul(blocks_y)
        .context("BC3 block count overflow")?;
    let expected_src = block_count
        .checked_mul(16)
        .context("BC3 source block length overflow")?;
    if source_bc3.len() < expected_src {
        bail!(
            "BC3 source buffer too short: expected >= {expected_src} bytes for {width}x{height}, got {}",
            source_bc3.len()
        );
    }

    let mut out = Vec::with_capacity(expected_src);
    let w = width as usize;
    let h = height as usize;
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut block = [[0u8; 3]; 16];
            for py in 0..4 {
                let sy = (by * 4 + py).min(h - 1);
                for px in 0..4 {
                    let sx = (bx * 4 + px).min(w - 1);
                    let off = (sy * w + sx) * 4;
                    block[py * 4 + px] = [rgba[off], rgba[off + 1], rgba[off + 2]];
                }
            }
            let src_block = (by * blocks_x + bx) * 16;
            out.extend_from_slice(&source_bc3[src_block..src_block + 8]);
            out.extend_from_slice(&encode_bc1_block(&block));
        }
    }
    Ok(out)
}

/// Build a complete inline BC1 / `PF_DXT1` mip chain down to `1x1` from top-level RGBA8 pixels.
///
/// Every mip uses [`MipStorage::Inline`] (never `.ubulk`), matching UE 5.6 / ACR 0.7 inline
/// `NeverStream` terrain and prop textures.
pub fn build_bc1_mip_chain(rgba: &[u8], width: u32, height: u32) -> Result<Vec<Texture2DMip>> {
    if width == 0 || height == 0 {
        bail!("BC1 mip chain requires non-zero dimensions (got {width}x{height})");
    }
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .context("BC1 mip dimensions overflow")?;
    if rgba.len() != expected_len {
        bail!(
            "BC1 mip chain RGBA buffer length mismatch: expected {expected_len} for {width}x{height}, got {}",
            rgba.len()
        );
    }

    let mut mips = Vec::new();
    let mut cur_w = width;
    let mut cur_h = height;
    let mut cur_rgba = rgba.to_vec();

    loop {
        let bc1_bytes = encode_rgba_to_bc1(&cur_rgba, cur_w, cur_h)?;
        mips.push(Texture2DMip {
            size_x: cur_w as i32,
            size_y: cur_h as i32,
            size_z: 1,
            data: bc1_bytes,
            storage: MipStorage::Inline,
        });
        if cur_w == 1 && cur_h == 1 {
            break;
        }
        let (next_w, next_h, next_rgba) = downsample_rgba8_box_2x(cur_w, cur_h, &cur_rgba);
        cur_w = next_w;
        cur_h = next_h;
        cur_rgba = next_rgba;
    }

    Ok(mips)
}

fn downsample_rgba8_box_2x(w: u32, h: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw as usize) * (nh as usize) * 4];
    let sw = w as usize;
    let sh = h as usize;
    let dnw = nw as usize;
    for y in 0..nh as usize {
        let sy0 = (y * 2).min(sh - 1);
        let sy1 = (y * 2 + 1).min(sh - 1);
        for x in 0..dnw {
            let sx0 = (x * 2).min(sw - 1);
            let sx1 = (x * 2 + 1).min(sw - 1);
            let o00 = (sy0 * sw + sx0) * 4;
            let o10 = (sy0 * sw + sx1) * 4;
            let o01 = (sy1 * sw + sx0) * 4;
            let o11 = (sy1 * sw + sx1) * 4;
            let d = (y * dnw + x) * 4;
            for c in 0..4 {
                let sum = u32::from(src[o00 + c])
                    + u32::from(src[o10 + c])
                    + u32::from(src[o01 + c])
                    + u32::from(src[o11 + c]);
                dst[d + c] = ((sum + 2) / 4) as u8;
            }
        }
    }
    (nw, nh, dst)
}

#[inline]
fn pack_rgb565(r: f32, g: f32, b: f32) -> u16 {
    let r5 = (r.clamp(0.0, 255.0) * (31.0 / 255.0)).round() as u16;
    let g6 = (g.clamp(0.0, 255.0) * (63.0 / 255.0)).round() as u16;
    let b5 = (b.clamp(0.0, 255.0) * (31.0 / 255.0)).round() as u16;
    (r5 << 11) | (g6 << 5) | b5
}

#[inline]
fn unpack_rgb565(c: u16) -> [i32; 3] {
    let r5 = i32::from((c >> 11) & 0x1F);
    let g6 = i32::from((c >> 5) & 0x3F);
    let b5 = i32::from(c & 0x1F);
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

#[inline]
fn bc1_palette_4(c0: u16, c1: u16) -> [[i32; 3]; 4] {
    let e0 = unpack_rgb565(c0);
    let e1 = unpack_rgb565(c1);
    let e2 = [
        (2 * e0[0] + e1[0] + 1) / 3,
        (2 * e0[1] + e1[1] + 1) / 3,
        (2 * e0[2] + e1[2] + 1) / 3,
    ];
    let e3 = [
        (e0[0] + 2 * e1[0] + 1) / 3,
        (e0[1] + 2 * e1[1] + 1) / 3,
        (e0[2] + 2 * e1[2] + 1) / 3,
    ];
    [e0, e1, e2, e3]
}

fn evaluate_bc1_endpoints(block: &[[u8; 3]; 16], c0: u16, c1: u16) -> (u32, u64) {
    let pal = bc1_palette_4(c0, c1);
    let mut bits = 0u32;
    let mut total_err = 0u64;
    for (i, px) in block.iter().enumerate() {
        let r = i32::from(px[0]);
        let g = i32::from(px[1]);
        let b = i32::from(px[2]);
        let mut best_k = 0u32;
        let mut best_d = i32::MAX;
        for (k, entry) in pal.iter().enumerate() {
            let dr = r - entry[0];
            let dg = g - entry[1];
            let db = b - entry[2];
            let d = dr * dr + dg * dg + db * db;
            if d < best_d {
                best_d = d;
                best_k = k as u32;
            }
        }
        bits |= best_k << (i * 2);
        total_err += best_d as u64;
    }
    (bits, total_err)
}

fn canonicalize_opaque_endpoints(mut c0: u16, mut c1: u16) -> (u16, u16) {
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    if c0 == c1 {
        if c0 < u16::MAX {
            c0 += 1;
        } else {
            c1 -= 1;
        }
    }
    (c0, c1)
}

fn principal_axis_endpoints(block: &[[u8; 3]; 16]) -> (u16, u16) {
    let mut mean = [0.0f32; 3];
    let mut min_c = [255.0f32; 3];
    let mut max_c = [0.0f32; 3];
    for px in block {
        for ch in 0..3 {
            let v = f32::from(px[ch]);
            mean[ch] += v;
            min_c[ch] = min_c[ch].min(v);
            max_c[ch] = max_c[ch].max(v);
        }
    }
    for m in &mut mean {
        *m *= 1.0 / 16.0;
    }

    // 3x3 symmetric covariance matrix
    let mut cov = [0.0f32; 6]; // xx, xy, xz, yy, yz, zz
    for px in block {
        let dx = f32::from(px[0]) - mean[0];
        let dy = f32::from(px[1]) - mean[1];
        let dz = f32::from(px[2]) - mean[2];
        cov[0] += dx * dx;
        cov[1] += dx * dy;
        cov[2] += dx * dz;
        cov[3] += dy * dy;
        cov[4] += dy * dz;
        cov[5] += dz * dz;
    }

    let mut axis = [
        max_c[0] - min_c[0],
        max_c[1] - min_c[1],
        max_c[2] - min_c[2],
    ];
    for _ in 0..4 {
        let nx = cov[0] * axis[0] + cov[1] * axis[1] + cov[2] * axis[2];
        let ny = cov[1] * axis[0] + cov[3] * axis[1] + cov[4] * axis[2];
        let nz = cov[2] * axis[0] + cov[4] * axis[1] + cov[5] * axis[2];
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if len < 1e-6 {
            break;
        }
        axis = [nx / len, ny / len, nz / len];
    }

    let mut min_proj = f32::INFINITY;
    let mut max_proj = f32::NEG_INFINITY;
    let mut lo_px = block[0];
    let mut hi_px = block[0];
    for &px in block {
        let proj = (f32::from(px[0]) - mean[0]) * axis[0]
            + (f32::from(px[1]) - mean[1]) * axis[1]
            + (f32::from(px[2]) - mean[2]) * axis[2];
        if proj < min_proj {
            min_proj = proj;
            lo_px = px;
        }
        if proj > max_proj {
            max_proj = proj;
            hi_px = px;
        }
    }

    let c0 = pack_rgb565(
        f32::from(hi_px[0]),
        f32::from(hi_px[1]),
        f32::from(hi_px[2]),
    );
    let c1 = pack_rgb565(
        f32::from(lo_px[0]),
        f32::from(lo_px[1]),
        f32::from(lo_px[2]),
    );
    canonicalize_opaque_endpoints(c0, c1)
}

fn refine_bc1_endpoints_lsq(block: &[[u8; 3]; 16], bits: u32) -> Option<(u16, u16)> {
    const WEIGHTS: [f32; 4] = [1.0, 0.0, 2.0 / 3.0, 1.0 / 3.0];
    let mut aa = 0.0f32;
    let mut bb = 0.0f32;
    let mut ab = 0.0f32;
    let mut sum_a = [0.0f32; 3];
    let mut sum_b = [0.0f32; 3];

    for (i, px) in block.iter().enumerate() {
        let code = ((bits >> (i * 2)) & 3) as usize;
        let a = WEIGHTS[code];
        let b = 1.0 - a;
        aa += a * a;
        bb += b * b;
        ab += a * b;
        for ch in 0..3 {
            let v = f32::from(px[ch]);
            sum_a[ch] += a * v;
            sum_b[ch] += b * v;
        }
    }

    let det = aa * bb - ab * ab;
    if det.abs() < 1e-5 {
        return None;
    }
    let inv_det = 1.0 / det;
    let e0 = [
        (bb * sum_a[0] - ab * sum_b[0]) * inv_det,
        (bb * sum_a[1] - ab * sum_b[1]) * inv_det,
        (bb * sum_a[2] - ab * sum_b[2]) * inv_det,
    ];
    let e1 = [
        (aa * sum_b[0] - ab * sum_a[0]) * inv_det,
        (aa * sum_b[1] - ab * sum_a[1]) * inv_det,
        (aa * sum_b[2] - ab * sum_a[2]) * inv_det,
    ];
    let c0 = pack_rgb565(e0[0], e0[1], e0[2]);
    let c1 = pack_rgb565(e1[0], e1[1], e1[2]);
    Some(canonicalize_opaque_endpoints(c0, c1))
}

fn encode_bc1_block(block: &[[u8; 3]; 16]) -> [u8; 8] {
    let first = block[0];
    if block.iter().all(|&p| p == first) {
        let c = pack_rgb565(
            f32::from(first[0]),
            f32::from(first[1]),
            f32::from(first[2]),
        );
        let mut out = [0u8; 8];
        out[0..2].copy_from_slice(&c.to_le_bytes());
        out[2..4].copy_from_slice(&c.to_le_bytes());
        return out;
    }

    let (mut best_c0, mut best_c1) = principal_axis_endpoints(block);
    let (mut best_bits, mut best_err) = evaluate_bc1_endpoints(block, best_c0, best_c1);

    if let Some((rc0, rc1)) = refine_bc1_endpoints_lsq(block, best_bits) {
        let (rbits, rerr) = evaluate_bc1_endpoints(block, rc0, rc1);
        if rerr < best_err {
            best_c0 = rc0;
            best_c1 = rc1;
            best_bits = rbits;
            best_err = rerr;
        }
    }
    let _ = best_err;

    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&best_c0.to_le_bytes());
    out[2..4].copy_from_slice(&best_c1.to_le_bytes());
    out[4..8].copy_from_slice(&best_bits.to_le_bytes());
    out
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

    fn assert_all_inline_bulk_flags(uasset_path: &Path) {
        let hdr = UAssetHeader::parse(&fs::read(uasset_path).unwrap()).unwrap();
        assert!(
            hdr.data_resources
                .iter()
                .all(|dr| dr.legacy_bulk_data_flags == LEGACY_FLAGS_INLINE),
            "{} must use inline bulkdata flags 0x48",
            uasset_path.display()
        );
    }

    fn assert_synthesized_props_match_legacy(tex: &Texture2DAsset) -> Texture2DAsset {
        let orig_props = tex.raw_property_bytes.clone().unwrap();
        let mut synth_src = tex.clone();
        synth_src.raw_property_bytes = None;
        let bin = synth_src.to_bytes().unwrap();
        assert!(bin.ubulk.is_none());
        let decoded = Texture2DAsset::from_bytes(&bin.uasset, &bin.uexp, None).unwrap();
        assert_eq!(
            decoded.raw_property_bytes.as_deref(),
            Some(orig_props.as_slice())
        );
        decoded
    }

    #[test]
    fn oracle_parse_and_roundtrip_real_cooked_textures() {
        let root = workspace_root();
        let legacy = root.join("work/acr/mods/selected_stages/legacy");
        let tex_dir = legacy.join("acr/Content/Environments/WrcgDePanzerplatte/Textures");
        if !tex_dir.is_dir() {
            return;
        }

        // 1. Small DXT1 masks texture (4x4, 3 mips)
        let dxt1_path = tex_dir.join("T_WrcgRoadSimpleL.uasset");
        if dxt1_path.is_file() {
            assert_all_inline_bulk_flags(&dxt1_path);
            let tex = Texture2DAsset::read_from_files(&dxt1_path).unwrap();
            assert_eq!(tex.pixel_format, PixelFormat::Dxt1);
            assert_eq!((tex.size_x, tex.size_y, tex.mips.len()), (4, 4, 3));
            assert_eq!(tex.mips[0].data.len(), 8);
            assert_eq!(tex.compression_settings, 2);
            assert!(!tex.srgb);
            assert!(tex.never_stream);
            let tex2 = assert_synthesized_props_match_legacy(&tex);
            assert_eq!(tex2.mips, tex.mips);
            assert!(tex2.never_stream && !tex2.srgb);
        }

        // 2. Large BC7 texture (2048x2048, 12 mips, ~5.59 MB)
        let bc7_path = tex_dir.join("T_WrcgRoadSimpleB.uasset");
        if bc7_path.is_file() {
            assert_all_inline_bulk_flags(&bc7_path);
            let tex = Texture2DAsset::read_from_files(&bc7_path).unwrap();
            assert_eq!(tex.pixel_format, PixelFormat::Bc7);
            assert_eq!((tex.size_x, tex.size_y, tex.mips.len()), (2048, 2048, 12));
            assert_eq!(tex.mips[0].data.len(), 2048 * 2048);
            assert_eq!(tex.compression_settings, 11);
            assert!(tex.srgb && tex.never_stream);
            let tex2 = assert_synthesized_props_match_legacy(&tex);
            assert_eq!(tex2.mips[0].data, tex.mips[0].data);
            assert_eq!(tex2.mips[11].data, tex.mips[11].data);
            assert!(tex2.never_stream);
        }

        // 3. Normal map BC5 textures (slot 15 LODGroup precedes slot 31 NeverStream)
        for rel in [
            "T_WrcgRoadSimpleN.uasset",
            "Terrain/T_TerrainDetailN_L2.uasset",
        ] {
            let bc5_path = tex_dir.join(rel);
            if bc5_path.is_file() {
                assert_all_inline_bulk_flags(&bc5_path);
                let tex = Texture2DAsset::read_from_files(&bc5_path).unwrap();
                assert_eq!(tex.pixel_format, PixelFormat::Bc5);
                assert_eq!((tex.size_x, tex.size_y, tex.mips.len()), (2048, 2048, 12));
                assert_eq!(tex.compression_settings, 1);
                assert!(tex.never_stream, "{rel} missing NeverStream=true");
            }
        }

        // 4. Baked 4096x4096 DXT1 terrain albedo tile (all inline mips, NeverStream=true)
        let terrain_path = tex_dir.join("Terrain/T_Terrain_4y8.uasset");
        if terrain_path.is_file() {
            assert_all_inline_bulk_flags(&terrain_path);
            let tex = Texture2DAsset::read_from_files(&terrain_path).unwrap();
            assert_eq!(tex.pixel_format, PixelFormat::Dxt1);
            assert_eq!((tex.size_x, tex.size_y, tex.mips.len()), (4096, 4096, 13));
            assert!(tex.srgb && tex.never_stream);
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

    fn decode_bc1_rgba_for_test(bc1: &[u8], width: u32, height: u32) -> Vec<u8> {
        let w = width as usize;
        let h = height as usize;
        let bx_count = w.div_ceil(4);
        let by_count = h.div_ceil(4);
        let mut rgba = vec![0u8; w * h * 4];
        for by in 0..by_count {
            for bx in 0..bx_count {
                let off = (by * bx_count + bx) * 8;
                let c0 = LittleEndian::read_u16(&bc1[off..off + 2]);
                let c1 = LittleEndian::read_u16(&bc1[off + 2..off + 4]);
                let bits = LittleEndian::read_u32(&bc1[off + 4..off + 8]);
                let e0 = unpack_rgb565(c0);
                let e1 = unpack_rgb565(c1);
                let pal = if c0 > c1 {
                    bc1_palette_4(c0, c1)
                } else {
                    [
                        e0,
                        e1,
                        [
                            i32::midpoint(e0[0], e1[0]),
                            i32::midpoint(e0[1], e1[1]),
                            i32::midpoint(e0[2], e1[2]),
                        ],
                        [0, 0, 0],
                    ]
                };
                for py in 0..4 {
                    let dy = by * 4 + py;
                    if dy >= h {
                        continue;
                    }
                    for px in 0..4 {
                        let dx = bx * 4 + px;
                        if dx >= w {
                            continue;
                        }
                        let code = ((bits >> ((py * 4 + px) * 2)) & 3) as usize;
                        let dst = (dy * w + dx) * 4;
                        rgba[dst] = pal[code][0] as u8;
                        rgba[dst + 1] = pal[code][1] as u8;
                        rgba[dst + 2] = pal[code][2] as u8;
                        rgba[dst + 3] = 255;
                    }
                }
            }
        }
        rgba
    }

    #[test]
    fn bc1_encoder_and_inline_mip_chain_roundtrip_and_rgb_accuracy() {
        let w = 64u32;
        let h = 64u32;
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let px = if x < 16 && y < 16 {
                    // Solid grass green block
                    [74u8, 128, 52, 255]
                } else if x >= 48 && y < 16 {
                    // Solid asphalt charcoal block
                    [42u8, 44, 48, 255]
                } else {
                    // Smooth multi-channel gradient
                    let r = ((x * 255) / (w - 1)) as u8;
                    let g = ((y * 255) / (h - 1)) as u8;
                    let b = (((x + y) * 127) / (w + h - 2)) as u8;
                    [r, g, b, 255]
                };
                rgba.extend_from_slice(&px);
            }
        }

        let mips = build_bc1_mip_chain(&rgba, w, h).unwrap();
        // 64, 32, 16, 8, 4, 2, 1 => 7 mips
        assert_eq!(mips.len(), 7);
        let mut expected_dim = 64u32;
        for mip in &mips {
            assert_eq!(mip.storage, MipStorage::Inline);
            assert_eq!(mip.size_x, expected_dim as i32);
            assert_eq!(mip.size_y, expected_dim as i32);
            assert_eq!(
                mip.data.len(),
                PixelFormat::Dxt1
                    .mip_byte_size(expected_dim, expected_dim)
                    .unwrap()
            );
            expected_dim = (expected_dim / 2).max(1);
        }

        // Verify RMS RGB error on mip0 is tight (< 4.0 / 255) and solid blocks stay within RGB565 quantization
        let decoded_rgba = decode_bc1_rgba_for_test(&mips[0].data, w, h);
        let mut sq_err = 0.0f64;
        for (a, b) in rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(decoded_rgba.as_chunks::<4>().0.iter())
        {
            for ch in 0..3 {
                let d = f64::from(a[ch]) - f64::from(b[ch]);
                sq_err += d * d;
            }
        }
        let rmse = (sq_err / f64::from(w * h * 3)).sqrt();
        assert!(rmse < 4.0, "BC1 RMSE too high: {rmse:.2}");

        // Solid grass pixel (0,0) must match RGB565 quantization closely
        assert!((i32::from(decoded_rgba[0]) - 74).abs() <= 4);
        assert!((i32::from(decoded_rgba[1]) - 128).abs() <= 3);
        assert!((i32::from(decoded_rgba[2]) - 52).abs() <= 4);

        // Full Texture2DAsset binary serialization must produce ZERO .ubulk
        let tex = Texture2DAsset::new(
            "/Game/Test/T_Bc1Encoded",
            "T_Bc1Encoded",
            PixelFormat::Dxt1,
            w as i32,
            h as i32,
            true,
            mips,
        );
        assert!(tex.never_stream);
        let bin = tex.to_bytes().unwrap();
        assert!(bin.ubulk.is_none());
        let rt = Texture2DAsset::from_bytes(&bin.uasset, &bin.uexp, None).unwrap();
        assert_eq!(rt.pixel_format, PixelFormat::Dxt1);
        assert_eq!(rt.mips.len(), 7);
    }

    fn build_streaming_test_texture() -> Texture2DAsset {
        Texture2DAsset::new(
            "/Game/Test/T_Streaming",
            "T_Streaming",
            PixelFormat::Dxt1,
            8,
            8,
            true,
            vec![
                Texture2DMip {
                    size_x: 8,
                    size_y: 8,
                    size_z: 1,
                    data: vec![0x11u8; PixelFormat::Dxt1.mip_byte_size(8, 8).unwrap()],
                    storage: MipStorage::ExternalUbulk,
                },
                Texture2DMip {
                    size_x: 4,
                    size_y: 4,
                    size_z: 1,
                    data: vec![0x22u8; PixelFormat::Dxt1.mip_byte_size(4, 4).unwrap()],
                    storage: MipStorage::Inline,
                },
            ],
        )
    }

    #[test]
    fn never_stream_true_and_false_roundtrip_and_usmap_verification() {
        use crate::properties::{PropertyValue, read_unversioned_properties};
        use crate::usmap::Usmap;

        let usmap_path = workspace_root().join("bin/acr_stage.usmap");
        let usmap = usmap_path
            .is_file()
            .then(|| Usmap::open(&usmap_path).unwrap());

        let inline_normal = Texture2DAsset::new(
            "/Game/Test/T_InlineNormal",
            "T_InlineNormal",
            PixelFormat::Bc5,
            8,
            8,
            false,
            vec![Texture2DMip {
                size_x: 8,
                size_y: 8,
                size_z: 1,
                data: vec![0x80u8; PixelFormat::Bc5.mip_byte_size(8, 8).unwrap()],
                storage: MipStorage::Inline,
            }],
        );
        assert!(inline_normal.never_stream);
        let nbin = inline_normal.to_bytes().unwrap();
        assert!(nbin.ubulk.is_none());
        let nhdr = UAssetHeader::parse(&nbin.uasset).unwrap();
        assert_eq!(
            nhdr.data_resources[0].legacy_bulk_data_flags,
            LEGACY_FLAGS_INLINE
        );
        let nrt = Texture2DAsset::from_bytes(&nbin.uasset, &nbin.uexp, None).unwrap();
        assert!(nrt.never_stream && !nrt.srgb && nrt.compression_settings == 1);
        if let Some(ref u) = usmap {
            let mut pos = 0usize;
            let raw = nrt.raw_property_bytes.as_deref().unwrap();
            let props = read_unversioned_properties(raw, &mut pos, u, "Texture2D").unwrap();
            assert_eq!(props.get("NeverStream"), Some(&PropertyValue::Bool(true)));
            assert_eq!(props.get("SRGB"), Some(&PropertyValue::Bool(false)));
            assert_eq!(props.get("LODGroup"), Some(&PropertyValue::Byte(1)));
            assert_eq!(
                props.get("CompressionSettings"),
                Some(&PropertyValue::Byte(1))
            );
        }

        let stream_tex = build_streaming_test_texture();
        assert!(!stream_tex.never_stream);
        let sbin = stream_tex.to_bytes().unwrap();
        assert!(sbin.ubulk.is_some());
        let shdr = UAssetHeader::parse(&sbin.uasset).unwrap();
        assert_eq!(
            shdr.data_resources[0].legacy_bulk_data_flags,
            LEGACY_FLAGS_UBULK
        );
        assert_eq!(
            shdr.data_resources[1].legacy_bulk_data_flags,
            LEGACY_FLAGS_INLINE
        );
        let srt =
            Texture2DAsset::from_bytes(&sbin.uasset, &sbin.uexp, sbin.ubulk.as_deref()).unwrap();
        assert!(!srt.never_stream && srt.srgb);
        if let Some(ref u) = usmap {
            let mut pos = 0usize;
            let raw = srt.raw_property_bytes.as_deref().unwrap();
            let props = read_unversioned_properties(raw, &mut pos, u, "Texture2D").unwrap();
            assert!(!matches!(
                props.get("NeverStream"),
                Some(PropertyValue::Bool(true))
            ));
        }

        let mut synthetic_props = Vec::new();
        UnversionedHeader::from_slots(&[(2, false), (15, false), (26, false), (31, false)])
            .write(&mut synthetic_props);
        synthetic_props.extend_from_slice(&[1, 1]); // AddressX, LODGroup
        synthetic_props.extend_from_slice(&2i32.to_le_bytes()); // AssetUserData len=2
        synthetic_props.extend_from_slice(&[0u8; 8]); // 2 dummy object refs
        synthetic_props.push(1); // NeverStream = true
        let parsed = extract_basic_texture_props(&synthetic_props);
        assert!(parsed.never_stream);
        assert_eq!(parsed.lod_group, Some(1));
        assert_eq!(parsed.address_x, Some(1));
    }

    #[test]
    fn ui_textures_lod_group_and_usmap_enum_roundtrip() {
        use crate::properties::{PropertyValue, read_unversioned_properties};
        use crate::usmap::Usmap;

        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();
        assert_eq!(
            usmap.enum_value("TextureGroup", "TEXTUREGROUP_WorldNormalMap"),
            Some(i64::from(TEXTUREGROUP_WORLD_NORMAL_MAP))
        );
        assert_eq!(
            usmap.enum_value("TextureGroup", "TEXTUREGROUP_UI"),
            Some(i64::from(TEXTUREGROUP_UI))
        );
        assert_eq!(
            usmap.enum_value("TextureCompressionSettings", "TC_Default"),
            Some(i64::from(TC_DEFAULT))
        );
        assert_eq!(
            usmap.enum_value("TextureCompressionSettings", "TC_Normalmap"),
            Some(i64::from(TC_NORMALMAP))
        );
        assert_eq!(
            usmap.enum_value("TextureCompressionSettings", "TC_Masks"),
            Some(i64::from(TC_MASKS))
        );
        assert_eq!(
            usmap.enum_value("TextureCompressionSettings", "TC_EditorIcon"),
            Some(i64::from(TC_EDITOR_ICON))
        );
        assert_eq!(
            usmap.enum_value("TextureCompressionSettings", "TC_BC7"),
            Some(i64::from(TC_BC7))
        );

        let bgra = vec![0x40u8; 8 * 4 * 4];
        let ui_bgra =
            Texture2DAsset::new_ui_bgra8("/Game/Test/T_UiCard", "T_UiCard", 8, 4, bgra.clone())
                .unwrap();
        let bbin = ui_bgra.to_bytes().unwrap();
        assert!(bbin.ubulk.is_none());
        let brt = Texture2DAsset::from_bytes(&bbin.uasset, &bbin.uexp, None).unwrap();
        assert_eq!(brt.pixel_format, PixelFormat::B8G8R8A8);
        assert_eq!(brt.compression_settings, TC_EDITOR_ICON);
        assert_eq!(brt.lod_group, Some(TEXTUREGROUP_UI));
        assert!(brt.never_stream && brt.srgb);
        assert_eq!(brt.mips.len(), 1);
        assert_eq!(brt.mips[0].data, bgra);
        let mut pos = 0usize;
        let props = read_unversioned_properties(
            brt.raw_property_bytes.as_deref().unwrap(),
            &mut pos,
            &usmap,
            "Texture2D",
        )
        .unwrap();
        assert_eq!(
            props.get("CompressionSettings"),
            Some(&PropertyValue::Byte(TC_EDITOR_ICON))
        );
        assert_eq!(
            props.get("LODGroup"),
            Some(&PropertyValue::Byte(TEXTUREGROUP_UI))
        );
        assert_eq!(props.get("NeverStream"), Some(&PropertyValue::Bool(true)));

        let dxt1 = vec![0xAAu8; PixelFormat::Dxt1.mip_byte_size(16, 8).unwrap()];
        let ui_dxt1 =
            Texture2DAsset::new_ui_dxt1("/Game/Test/T_UiWide", "T_UiWide", 16, 8, dxt1.clone())
                .unwrap();
        let dbin = ui_dxt1.to_bytes().unwrap();
        assert!(dbin.ubulk.is_none());
        let drt = Texture2DAsset::from_bytes(&dbin.uasset, &dbin.uexp, None).unwrap();
        assert_eq!(drt.pixel_format, PixelFormat::Dxt1);
        assert_eq!(drt.compression_settings, TC_DEFAULT);
        assert_eq!(drt.lod_group, Some(TEXTUREGROUP_UI));
        assert!(drt.never_stream && drt.srgb);
        assert_eq!(drt.mips[0].data, dxt1);

        let legacy_bg = root.join(
            "work/acr/mods/selected_stages/legacy/acr/Content/Data/UITextures/Tracks/Wrcg/T_WrcgDePanzerplatte_Background.uasset",
        );
        if legacy_bg.is_file() {
            let legacy = Texture2DAsset::read_from_files(&legacy_bg).unwrap();
            assert_eq!(legacy.pixel_format, PixelFormat::B8G8R8A8);
            assert_eq!(legacy.compression_settings, TC_EDITOR_ICON);
            assert_eq!(legacy.lod_group, Some(TEXTUREGROUP_UI));
            assert!(legacy.never_stream);
            assert_synthesized_props_match_legacy(&legacy);
        }
    }

    #[test]
    fn dmgi_indirection_bgra8_matches_stock_wales_layout() {
        use crate::properties::{PropertyValue, read_unversioned_properties};
        use crate::usmap::Usmap;

        let usmap_path = workspace_root().join("bin/acr_stage.usmap");
        let usmap = usmap_path
            .is_file()
            .then(|| Usmap::open(&usmap_path).unwrap());
        if let Some(ref u) = usmap {
            assert_eq!(
                u.enum_value("TextureCompressionSettings", "TC_Grayscale"),
                Some(i64::from(TC_GRAYSCALE))
            );
            assert_eq!(
                u.enum_value("TextureCompressionSettings", "TC_VectorDisplacementmap"),
                Some(i64::from(TC_VECTOR_DISPLACEMENTMAP))
            );
            assert_eq!(
                u.enum_value("TextureCompressionSettings", "TC_HDR"),
                Some(i64::from(TC_HDR))
            );
            assert_eq!(
                u.enum_value("TextureAddress", "TA_Clamp"),
                Some(i64::from(TA_CLAMP))
            );
            assert_eq!(
                u.enum_value("TextureFilter", "TF_Nearest"),
                Some(i64::from(TF_NEAREST))
            );
            assert_eq!(
                u.enum_value("TextureFilter", "TF_Bilinear"),
                Some(i64::from(TF_BILINEAR))
            );
        }

        // Exact property header bytes observed in stock WalesS4 T_IndirectionTexture_M
        let ind = Texture2DAsset::new_bgra8_linear_inline(
            "/Game/Levels/TestBakedOcclusionTextures/T_IndirectionTexture_M",
            "T_IndirectionTexture_M",
            4,
            2,
            (0u8..32).collect(),
        )
        .unwrap();
        let ibin = ind.to_bytes().unwrap();
        assert!(ibin.ubulk.is_none());
        let expected_ind_props = [
            0x02, 0x06, 0x84, 0x02, 0x09, 0x02, 0x0b, 0x03, 0x01, // header
            0x01, 0x01, // AddressX/Y = TA_Clamp
            0x04, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, // ImportedSize (4, 2)
            0x00, 0x01, // SRGB=false, NeverStream=true
            0x00, 0x00, 0x00, 0x00, // bHasGuid=0
        ];
        assert_eq!(&ibin.uexp[..expected_ind_props.len()], &expected_ind_props);
        let irt = Texture2DAsset::from_bytes(&ibin.uasset, &ibin.uexp, None).unwrap();
        assert_eq!(irt.pixel_format, PixelFormat::B8G8R8A8);
        assert_eq!((irt.size_x, irt.size_y), (4, 2));
        assert!(!irt.srgb && irt.never_stream);
        assert_eq!(irt.address_x, Some(TA_CLAMP));
        assert_eq!(irt.address_y, Some(TA_CLAMP));
        assert_eq!(irt.filter, Some(TF_NEAREST));
        assert_eq!(irt.compression_settings, TC_DEFAULT);
        assert_eq!(irt.mips[0].data, (0u8..32).collect::<Vec<_>>());
        if let Some(ref u) = usmap {
            let mut pos = 0usize;
            let props = read_unversioned_properties(
                irt.raw_property_bytes.as_deref().unwrap(),
                &mut pos,
                u,
                "Texture2D",
            )
            .unwrap();
            assert_eq!(props.get("AddressX"), Some(&PropertyValue::Byte(TA_CLAMP)));
            assert_eq!(props.get("AddressY"), Some(&PropertyValue::Byte(TA_CLAMP)));
            assert_eq!(props.get("Filter"), Some(&PropertyValue::Zero));
            assert_eq!(props.get("SRGB"), Some(&PropertyValue::Bool(false)));
            assert_eq!(props.get("NeverStream"), Some(&PropertyValue::Bool(true)));
            assert!(!props.contains_key("CompressionSettings"));
        }
        assert!(
            Texture2DAsset::new_bgra8_linear_inline("/Game/T", "T", 4, 4, vec![0u8; 63]).is_err()
        );
    }

    #[test]
    fn dmgi_height_atlas_g16_matches_stock_wales_layout() {
        use crate::properties::{PropertyValue, read_unversioned_properties};
        use crate::usmap::Usmap;

        let usmap_path = workspace_root().join("bin/acr_stage.usmap");
        let usmap = usmap_path
            .is_file()
            .then(|| Usmap::open(&usmap_path).unwrap());

        // Exact property header bytes observed in stock WalesS4 T_ProbeColumnsHeightAtlas_M
        let heights: Vec<u16> = (0u16..16).map(|i| i * 4096).collect();
        let htex = Texture2DAsset::new_g16_inline(
            "/Game/Levels/TestBakedOcclusionTextures/T_ProbeColumnsHeightAtlas_M",
            "T_ProbeColumnsHeightAtlas_M",
            4,
            4,
            &heights,
        )
        .unwrap();
        let hbin = htex.to_bytes().unwrap();
        assert!(hbin.ubulk.is_none());
        let expected_h_props = [
            0x02, 0x06, 0x83, 0x04, 0x09, 0x02, 0x0b, 0x03, 0x02, // header
            0x01, 0x01, // AddressX/Y = TA_Clamp
            0x04, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, // ImportedSize (4, 4)
            0x03, // CompressionSettings = TC_Grayscale
            0x00, 0x01, // SRGB=false, NeverStream=true
            0x00, 0x00, 0x00, 0x00, // bHasGuid=0
        ];
        assert_eq!(&hbin.uexp[..expected_h_props.len()], &expected_h_props);
        let hrt = Texture2DAsset::from_bytes(&hbin.uasset, &hbin.uexp, None).unwrap();
        assert_eq!(hrt.pixel_format, PixelFormat::G16);
        assert_eq!((hrt.size_x, hrt.size_y), (4, 4));
        assert_eq!(hrt.compression_settings, TC_GRAYSCALE);
        assert!(!hrt.srgb && hrt.never_stream);
        assert_eq!(hrt.address_x, Some(TA_CLAMP));
        assert_eq!(hrt.address_y, Some(TA_CLAMP));
        assert_eq!(hrt.filter, Some(TF_NEAREST));
        let expected_bytes: Vec<u8> = heights.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(hrt.mips[0].data, expected_bytes);
        if let Some(ref u) = usmap {
            let mut pos = 0usize;
            let props = read_unversioned_properties(
                hrt.raw_property_bytes.as_deref().unwrap(),
                &mut pos,
                u,
                "Texture2D",
            )
            .unwrap();
            assert_eq!(
                props.get("CompressionSettings"),
                Some(&PropertyValue::Byte(TC_GRAYSCALE))
            );
            assert_eq!(props.get("Filter"), Some(&PropertyValue::Zero));
            assert_eq!(props.get("SRGB"), Some(&PropertyValue::Bool(false)));
            assert_eq!(props.get("NeverStream"), Some(&PropertyValue::Bool(true)));
        }
        assert!(Texture2DAsset::new_g16_inline("/Game/T", "T", 4, 4, &[0u16; 15]).is_err());
    }
}
