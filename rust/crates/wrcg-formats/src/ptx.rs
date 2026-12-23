use anyhow::{Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use half::f16;

/// Pixel format stored inside a Kylotonn KT Engine `.PTX` texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PtxFormat {
    Bc1,
    Bc2,
    Bc3,
    Bc4,
    Bc5Snorm,
    Bc5Unorm,
    Bc6h,
    Bc7,
    Rgba8,
    Bgra8,
    Rgba16f,
}

impl PtxFormat {
    pub fn from_fourcc(fourcc: [u8; 4]) -> Result<Self> {
        match &fourcc {
            b"DXT1" | b"BC1 " => Ok(Self::Bc1),
            b"DXT3" | b"BC2 " => Ok(Self::Bc2),
            b"DXT5" | b"BC3 " => Ok(Self::Bc3),
            b"BC4 " | b"BC4U" | b"ATI1" => Ok(Self::Bc4),
            b"BC5S" => Ok(Self::Bc5Snorm),
            b"BC5U" | b"BC5 " | b"ATI2" => Ok(Self::Bc5Unorm),
            b"BC6H" => Ok(Self::Bc6h),
            b"BC7 " => Ok(Self::Bc7),
            b"RGBA" => Ok(Self::Rgba8),
            b"BGRA" => Ok(Self::Bgra8),
            b"4HLF" => Ok(Self::Rgba16f),
            _ => bail!(
                "Unsupported .PTX FourCC '{}'",
                String::from_utf8_lossy(&fourcc)
            ),
        }
    }

    pub fn fourcc(self) -> &'static [u8; 4] {
        match self {
            Self::Bc1 => b"DXT1",
            Self::Bc2 => b"DXT3",
            Self::Bc3 => b"DXT5",
            Self::Bc4 => b"BC4 ",
            Self::Bc5Snorm => b"BC5S",
            Self::Bc5Unorm => b"BC5U",
            Self::Bc6h => b"BC6H",
            Self::Bc7 => b"BC7 ",
            Self::Rgba8 => b"RGBA",
            Self::Bgra8 => b"BGRA",
            Self::Rgba16f => b"4HLF",
        }
    }

    /// Bytes per 4x4 block for block-compressed formats, or `None` for uncompressed formats.
    pub fn block_bytes(self) -> Option<usize> {
        match self {
            Self::Bc1 | Self::Bc4 => Some(8),
            Self::Bc2 | Self::Bc3 | Self::Bc5Snorm | Self::Bc5Unorm | Self::Bc6h | Self::Bc7 => {
                Some(16)
            }
            Self::Rgba8 | Self::Bgra8 | Self::Rgba16f => None,
        }
    }

    /// Expected byte size of a single 2D mip surface of dimensions `(width, height)`.
    pub fn mip_byte_size(self, width: u32, height: u32) -> usize {
        let w = width.max(1) as usize;
        let h = height.max(1) as usize;
        if let Some(bpb) = self.block_bytes() {
            let bw = w.div_ceil(4);
            let bh = h.div_ceil(4);
            bw * bh * bpb
        } else {
            let bpp = match self {
                Self::Rgba8 | Self::Bgra8 => 4,
                Self::Rgba16f => 8,
                _ => unreachable!(),
            };
            w * h * bpp
        }
    }

    /// Corresponding `DXGI_FORMAT` numeric value.
    pub fn dxgi_format(self, srgb: bool) -> u32 {
        match (self, srgb) {
            (Self::Bc1, false) => 71,   // DXGI_FORMAT_BC1_UNORM
            (Self::Bc1, true) => 72,    // DXGI_FORMAT_BC1_UNORM_SRGB
            (Self::Bc2, false) => 74,   // DXGI_FORMAT_BC2_UNORM
            (Self::Bc2, true) => 75,    // DXGI_FORMAT_BC2_UNORM_SRGB
            (Self::Bc3, false) => 77,   // DXGI_FORMAT_BC3_UNORM
            (Self::Bc3, true) => 78,    // DXGI_FORMAT_BC3_UNORM_SRGB
            (Self::Bc4, _) => 80,       // DXGI_FORMAT_BC4_UNORM
            (Self::Bc5Snorm, _) => 84,  // DXGI_FORMAT_BC5_SNORM
            (Self::Bc5Unorm, _) => 83,  // DXGI_FORMAT_BC5_UNORM
            (Self::Bc6h, _) => 95,      // DXGI_FORMAT_BC6H_UF16
            (Self::Bc7, false) => 98,   // DXGI_FORMAT_BC7_UNORM
            (Self::Bc7, true) => 99,    // DXGI_FORMAT_BC7_UNORM_SRGB
            (Self::Rgba8, false) => 28, // DXGI_FORMAT_R8G8B8A8_UNORM
            (Self::Rgba8, true) => 29,  // DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
            (Self::Bgra8, false) => 87, // DXGI_FORMAT_B8G8R8A8_UNORM
            (Self::Bgra8, true) => 91,  // DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
            (Self::Rgba16f, _) => 10,   // DXGI_FORMAT_R16G16B16A16_FLOAT
        }
    }

    /// Corresponding Unreal Engine `EPixelFormat` name for direct zero-recompress `Texture2D` writes.
    pub fn ue_pixel_format(self) -> &'static str {
        match self {
            Self::Bc1 => "PF_DXT1",
            Self::Bc2 => "PF_DXT3",
            Self::Bc3 => "PF_DXT5",
            Self::Bc4 => "PF_BC4",
            Self::Bc5Snorm | Self::Bc5Unorm => "PF_BC5",
            Self::Bc6h => "PF_BC6H",
            Self::Bc7 => "PF_BC7",
            Self::Rgba8 => "PF_R8G8B8A8",
            Self::Bgra8 => "PF_B8G8R8A8",
            Self::Rgba16f => "PF_FloatRGBA",
        }
    }
}

/// A single mipmap level from a `.PTX` texture.
#[derive(Debug, Clone)]
pub struct PtxMip {
    pub width: u32,
    pub height: u32,
    /// Raw pixel/BCn bytes for surface 0 (the full 2D mip payload for standard 2D textures).
    pub data: Vec<u8>,
    /// Number of surfaces (`Surf` chunks) present in this mip level (1 for 2D, 6 for cubemaps, >1 for 3D volumes).
    pub surface_count: usize,
}

/// Parsed KT Engine `.PTX` texture with raw mip slices ready for zero-recompress upload or RGBA8 decoding.
#[derive(Debug, Clone)]
pub struct PtxTexture {
    pub format: PtxFormat,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_count: u32,
    pub flags: u32,
    pub texture_type: u32,
    pub mips: Vec<PtxMip>,
}

impl PtxTexture {
    /// True when the PTX header flags indicate sRGB color data (`flags & 0x10000 != 0`).
    pub fn is_srgb(&self) -> bool {
        (self.flags & 0x0001_0000) != 0
    }

    /// Raw BCn/uncompressed byte slice for mip level `mip_index` (surface 0).
    pub fn mip_bytes(&self, mip_index: usize) -> Option<&[u8]> {
        self.mips.get(mip_index).map(|m| m.data.as_slice())
    }

    /// Decode mip level `mip_index` (surface 0) into tightly packed `width * height * 4` RGBA8 bytes.
    pub fn decode_mip_rgba8(&self, mip_index: usize) -> Result<Vec<u8>> {
        let mip = self.mips.get(mip_index).ok_or_else(|| {
            anyhow::anyhow!(
                "Mip index {mip_index} out of range (have {})",
                self.mips.len()
            )
        })?;
        decode_surface_rgba8(self.format, mip.width, mip.height, &mip.data)
    }

    /// Decode mip 0 (full resolution) into tightly packed `width * height * 4` RGBA8 bytes.
    pub fn decode_rgba8(&self) -> Result<Vec<u8>> {
        self.decode_mip_rgba8(0)
    }
}

/// Parse a Kylotonn KT Engine `.PTX` (`RIFF` / `PA__`) texture binary.
pub fn read_ptx(raw: &[u8]) -> Result<PtxTexture> {
    if raw.len() < 12 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"PA__" {
        bail!("Invalid .PTX RIFF/PA__ header");
    }

    let mut header_parsed = false;
    let mut format = PtxFormat::Rgba8;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut depth = 1u32;
    let mut mip_count = 0u32;
    let mut flags = 0u32;
    let mut texture_type = 0u32;
    let mut mips = Vec::new();

    let mut pos = 12usize;
    while pos + 8 <= raw.len() {
        let tag = &raw[pos..pos + 4];
        let size = LittleEndian::read_u32(&raw[pos + 4..pos + 8]) as usize;
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(size)
            .ok_or_else(|| anyhow::anyhow!("PTX chunk size overflow"))?;
        if data_end > raw.len() {
            bail!("Truncated .PTX chunk '{}'", String::from_utf8_lossy(tag));
        }
        let payload = &raw[data_start..data_end];

        if tag == b"Head" {
            if payload.len() < 60 || &payload[0..12] != b"PATX-SP2ENDI" {
                bail!("Invalid .PTX Head chunk");
            }
            flags = LittleEndian::read_u32(&payload[32..36]);
            texture_type = LittleEndian::read_u32(&payload[36..40]);
            let fourcc = [payload[40], payload[41], payload[42], payload[43]];
            format = PtxFormat::from_fourcc(fourcc)?;
            width = LittleEndian::read_u32(&payload[44..48]);
            height = LittleEndian::read_u32(&payload[48..52]);
            depth = LittleEndian::read_u32(&payload[52..56]);
            mip_count = LittleEndian::read_u32(&payload[56..60]);
            header_parsed = true;
        } else if tag == b"LIST" && payload.len() >= 4 && &payload[0..4] == b"Levl" {
            let mip_idx = mips.len() as u32;
            let mw = (width >> mip_idx).max(1);
            let mh = (height >> mip_idx).max(1);
            let (surf0, surf_count) = parse_levl_surfaces(&payload[4..])?;
            mips.push(PtxMip {
                width: mw,
                height: mh,
                data: surf0,
                surface_count: surf_count,
            });
        }

        pos = data_end;
    }

    if !header_parsed {
        bail!("Missing Head chunk in .PTX");
    }
    if mips.is_empty() {
        bail!("No mip levels found in .PTX");
    }

    Ok(PtxTexture {
        format,
        width,
        height,
        depth,
        mip_count,
        flags,
        texture_type,
        mips,
    })
}

fn parse_levl_surfaces(levl_body: &[u8]) -> Result<(Vec<u8>, usize)> {
    let mut pos = 0usize;
    let mut surface_count = 0usize;
    let mut first_surface = Vec::new();

    while pos + 8 <= levl_body.len() {
        let tag = &levl_body[pos..pos + 4];
        let size = LittleEndian::read_u32(&levl_body[pos + 4..pos + 8]) as usize;
        let start = pos + 8;
        let end = start + size;
        if end > levl_body.len() {
            bail!("Truncated .PTX Levl subchunk");
        }
        if tag == b"LIST" && size >= 4 && &levl_body[start..start + 4] == b"Surf" {
            let surf_body = &levl_body[start + 4..end];
            if surface_count == 0 {
                collect_pixl_chunks(surf_body, &mut first_surface)?;
            }
            surface_count += 1;
        }
        pos = end;
    }

    Ok((first_surface, surface_count))
}

fn collect_pixl_chunks(surf_body: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let mut pos = 0usize;
    while pos + 8 <= surf_body.len() {
        let tag = &surf_body[pos..pos + 4];
        let size = LittleEndian::read_u32(&surf_body[pos + 4..pos + 8]) as usize;
        let start = pos + 8;
        let end = start + size;
        if end > surf_body.len() {
            bail!("Truncated .PTX Surf subchunk");
        }
        if tag == b"Pixl" {
            out.extend_from_slice(&surf_body[start..end]);
        } else if tag == b"LIST" && size >= 4 && &surf_body[start..start + 4] == b"Surf" {
            // Nested Surf list (volume slices / cubemap faces) — only take slice 0 when out is empty.
            if out.is_empty() {
                collect_pixl_chunks(&surf_body[start + 4..end], out)?;
            }
        }
        pos = end;
    }
    Ok(())
}

/// Decode a raw surface of `format` and dimensions `(width, height)` into RGBA8.
pub fn decode_surface_rgba8(
    format: PtxFormat,
    width: u32,
    height: u32,
    src: &[u8],
) -> Result<Vec<u8>> {
    let w = width.max(1) as usize;
    let h = height.max(1) as usize;
    let expected = format.mip_byte_size(width, height);
    if src.len() < expected {
        bail!(
            "Truncated {:?} surface ({}x{}): need {expected} bytes, have {}",
            format,
            width,
            height,
            src.len()
        );
    }

    match format {
        PtxFormat::Rgba8 => Ok(src[..w * h * 4].to_vec()),
        PtxFormat::Bgra8 => {
            let mut out = vec![0u8; w * h * 4];
            for (dst, px) in out
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<4>().0.iter())
            {
                dst[0] = px[2];
                dst[1] = px[1];
                dst[2] = px[0];
                dst[3] = px[3];
            }
            Ok(out)
        }
        PtxFormat::Rgba16f => {
            let mut out = vec![0u8; w * h * 4];
            for (dst, px) in out
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<8>().0.iter())
            {
                for c in 0..4 {
                    let v = f16::from_le_bytes([px[c * 2], px[c * 2 + 1]]).to_f32();
                    dst[c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
            Ok(out)
        }
        PtxFormat::Bc1 => Ok(decode_bcn(w, h, src, 8, decode_bc1_block)),
        PtxFormat::Bc2 => Ok(decode_bcn(w, h, src, 16, decode_bc2_block)),
        PtxFormat::Bc3 => Ok(decode_bcn(w, h, src, 16, decode_bc3_block)),
        PtxFormat::Bc4 => Ok(decode_bcn(w, h, src, 8, decode_bc4_block)),
        PtxFormat::Bc5Snorm => Ok(decode_bcn(w, h, src, 16, decode_bc5s_block)),
        PtxFormat::Bc5Unorm => Ok(decode_bcn(w, h, src, 16, decode_bc5u_block)),
        PtxFormat::Bc7 => Ok(decode_bcn(w, h, src, 16, decode_bc7_block)),
        PtxFormat::Bc6h => bail!("RGBA8 decoding for HDR BC6H is not yet implemented"),
    }
}

fn decode_bcn(
    w: usize,
    h: usize,
    src: &[u8],
    block_bytes: usize,
    decode_block: fn(&[u8], &mut [[u8; 4]; 16]),
) -> Vec<u8> {
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let mut out = vec![0u8; w * h * 4];
    let mut block_rgba = [[0u8; 4]; 16];

    for by in 0..bh {
        for bx in 0..bw {
            let off = (by * bw + bx) * block_bytes;
            decode_block(&src[off..off + block_bytes], &mut block_rgba);
            for py in 0..4 {
                let y = by * 4 + py;
                if y >= h {
                    continue;
                }
                for px in 0..4 {
                    let x = bx * 4 + px;
                    if x >= w {
                        continue;
                    }
                    let dst = (y * w + x) * 4;
                    out[dst..dst + 4].copy_from_slice(&block_rgba[py * 4 + px]);
                }
            }
        }
    }
    out
}

#[inline]
fn rgb565_to_rgb8(c: u16) -> [u8; 3] {
    let r5 = ((c >> 11) & 0x1F) as u8;
    let g6 = ((c >> 5) & 0x3F) as u8;
    let b5 = (c & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

fn decode_bc1_colors(block: &[u8], allow_transparent: bool) -> ([[u8; 4]; 4], u32) {
    let c0_raw = LittleEndian::read_u16(&block[0..2]);
    let c1_raw = LittleEndian::read_u16(&block[2..4]);
    let c0 = rgb565_to_rgb8(c0_raw);
    let c1 = rgb565_to_rgb8(c1_raw);

    let mut pal = [[0u8; 4]; 4];
    pal[0] = [c0[0], c0[1], c0[2], 255];
    pal[1] = [c1[0], c1[1], c1[2], 255];

    if c0_raw > c1_raw || !allow_transparent {
        pal[2] = [
            ((2 * u16::from(c0[0]) + u16::from(c1[0]) + 1) / 3) as u8,
            ((2 * u16::from(c0[1]) + u16::from(c1[1]) + 1) / 3) as u8,
            ((2 * u16::from(c0[2]) + u16::from(c1[2]) + 1) / 3) as u8,
            255,
        ];
        pal[3] = [
            ((u16::from(c0[0]) + 2 * u16::from(c1[0]) + 1) / 3) as u8,
            ((u16::from(c0[1]) + 2 * u16::from(c1[1]) + 1) / 3) as u8,
            ((u16::from(c0[2]) + 2 * u16::from(c1[2]) + 1) / 3) as u8,
            255,
        ];
    } else {
        pal[2] = [
            c0[0].midpoint(c1[0]),
            c0[1].midpoint(c1[1]),
            c0[2].midpoint(c1[2]),
            255,
        ];
        pal[3] = [0, 0, 0, 0];
    }

    let indices = LittleEndian::read_u32(&block[4..8]);
    (pal, indices)
}

fn decode_bc1_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    let (pal, indices) = decode_bc1_colors(block, true);
    for (i, px) in out.iter_mut().enumerate() {
        *px = pal[((indices >> (i * 2)) & 3) as usize];
    }
}

fn decode_bc2_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    let alpha_bits = LittleEndian::read_u64(&block[0..8]);
    let (pal, indices) = decode_bc1_colors(&block[8..16], false);
    for (i, px) in out.iter_mut().enumerate() {
        let mut c = pal[((indices >> (i * 2)) & 3) as usize];
        let a4 = ((alpha_bits >> (i * 4)) & 0xF) as u8;
        c[3] = (a4 << 4) | a4;
        *px = c;
    }
}

fn decode_u8_interp_block(block: &[u8]) -> [u8; 16] {
    let a0 = block[0];
    let a1 = block[1];
    let mut pal = [0u8; 8];
    pal[0] = a0;
    pal[1] = a1;
    if a0 > a1 {
        for i in 1..=6 {
            pal[i + 1] = (((7 - i) * a0 as usize + i * a1 as usize + 3) / 7) as u8;
        }
    } else {
        for i in 1..=4 {
            pal[i + 1] = (((5 - i) * a0 as usize + i * a1 as usize + 2) / 5) as u8;
        }
        pal[6] = 0;
        pal[7] = 255;
    }
    let mut bits = 0u64;
    for i in 0..6 {
        bits |= u64::from(block[2 + i]) << (i * 8);
    }
    let mut out = [0u8; 16];
    for (i, v) in out.iter_mut().enumerate() {
        *v = pal[((bits >> (i * 3)) & 7) as usize];
    }
    out
}

fn decode_i8_interp_block(block: &[u8]) -> [f32; 16] {
    let a0_i = f32::from((block[0] as i8).max(-127));
    let a1_i = f32::from((block[1] as i8).max(-127));
    let mut pal = [0.0f32; 8];
    pal[0] = a0_i;
    pal[1] = a1_i;
    if a0_i > a1_i {
        for i in 1..=6 {
            pal[i + 1] = ((7 - i) as f32 * a0_i + i as f32 * a1_i) / 7.0;
        }
    } else {
        for i in 1..=4 {
            pal[i + 1] = ((5 - i) as f32 * a0_i + i as f32 * a1_i) / 5.0;
        }
        pal[6] = -127.0;
        pal[7] = 127.0;
    }
    let mut bits = 0u64;
    for i in 0..6 {
        bits |= u64::from(block[2 + i]) << (i * 8);
    }
    let mut out = [0.0f32; 16];
    for (i, v) in out.iter_mut().enumerate() {
        *v = (pal[((bits >> (i * 3)) & 7) as usize] / 127.0).clamp(-1.0, 1.0);
    }
    out
}

fn decode_bc3_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    let alphas = decode_u8_interp_block(&block[0..8]);
    let (pal, indices) = decode_bc1_colors(&block[8..16], false);
    for (i, px) in out.iter_mut().enumerate() {
        let mut c = pal[((indices >> (i * 2)) & 3) as usize];
        c[3] = alphas[i];
        *px = c;
    }
}

fn decode_bc4_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    let vals = decode_u8_interp_block(block);
    for (i, px) in out.iter_mut().enumerate() {
        let v = vals[i];
        *px = [v, v, v, 255];
    }
}

fn decode_bc5s_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    let xs = decode_i8_interp_block(&block[0..8]);
    let ys = decode_i8_interp_block(&block[8..16]);
    for i in 0..16 {
        let nx = xs[i];
        let ny = ys[i];
        let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
        out[i] = [
            ((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
            ((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
            ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
            255,
        ];
    }
}

fn decode_bc5u_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    let rs = decode_u8_interp_block(&block[0..8]);
    let gs = decode_u8_interp_block(&block[8..16]);
    for i in 0..16 {
        let nx = (f32::from(rs[i]) / 255.0) * 2.0 - 1.0;
        let ny = (f32::from(gs[i]) / 255.0) * 2.0 - 1.0;
        let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
        let b = ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        out[i] = [rs[i], gs[i], b, 255];
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust BC7 Decoder (Khronos / Direct3D 11 BC7 Specification, Modes 0..=7)
// ---------------------------------------------------------------------------

struct BitReader {
    lo: u64,
    hi: u64,
    pos: u32,
}

impl BitReader {
    fn new(block: &[u8]) -> Self {
        Self {
            lo: LittleEndian::read_u64(&block[0..8]),
            hi: LittleEndian::read_u64(&block[8..16]),
            pos: 0,
        }
    }

    #[inline]
    fn read(&mut self, bits: u32) -> u8 {
        if bits == 0 {
            return 0;
        }
        let val = if self.pos < 64 {
            let lo_part = self.lo >> self.pos;
            if self.pos + bits <= 64 {
                lo_part
            } else {
                let shift = 64 - self.pos;
                lo_part | (self.hi << shift)
            }
        } else {
            self.hi >> (self.pos - 64)
        };
        self.pos += bits;
        (val & ((1u64 << bits) - 1)) as u8
    }
}

struct Bc7ModeInfo {
    ns: usize, // number of subsets (1, 2, or 3)
    pb: u32,   // partition bits (0, 4, or 6)
    rb: u32,   // rotation bits (0 or 2)
    isb: u32,  // index selection bit (0 or 1)
    cb: u32,   // color bits per channel
    ab: u32,   // alpha bits (0 if opaque)
    epb: bool, // per-endpoint p-bit
    spb: bool, // shared per-subset p-bit
    ib: u32,   // primary index bits
    ib2: u32,  // secondary index bits (0 if single index set)
}

const BC7_MODES: [Bc7ModeInfo; 8] = [
    Bc7ModeInfo {
        ns: 3,
        pb: 4,
        rb: 0,
        isb: 0,
        cb: 4,
        ab: 0,
        epb: true,
        spb: false,
        ib: 3,
        ib2: 0,
    }, // Mode 0
    Bc7ModeInfo {
        ns: 2,
        pb: 6,
        rb: 0,
        isb: 0,
        cb: 6,
        ab: 0,
        epb: false,
        spb: true,
        ib: 3,
        ib2: 0,
    }, // Mode 1
    Bc7ModeInfo {
        ns: 3,
        pb: 6,
        rb: 0,
        isb: 0,
        cb: 5,
        ab: 0,
        epb: false,
        spb: false,
        ib: 2,
        ib2: 0,
    }, // Mode 2
    Bc7ModeInfo {
        ns: 2,
        pb: 6,
        rb: 0,
        isb: 0,
        cb: 7,
        ab: 0,
        epb: true,
        spb: false,
        ib: 2,
        ib2: 0,
    }, // Mode 3
    Bc7ModeInfo {
        ns: 1,
        pb: 0,
        rb: 2,
        isb: 1,
        cb: 5,
        ab: 6,
        epb: false,
        spb: false,
        ib: 2,
        ib2: 3,
    }, // Mode 4
    Bc7ModeInfo {
        ns: 1,
        pb: 0,
        rb: 2,
        isb: 0,
        cb: 7,
        ab: 8,
        epb: false,
        spb: false,
        ib: 2,
        ib2: 2,
    }, // Mode 5
    Bc7ModeInfo {
        ns: 1,
        pb: 0,
        rb: 0,
        isb: 0,
        cb: 7,
        ab: 7,
        epb: true,
        spb: false,
        ib: 4,
        ib2: 0,
    }, // Mode 6
    Bc7ModeInfo {
        ns: 2,
        pb: 6,
        rb: 0,
        isb: 0,
        cb: 5,
        ab: 5,
        epb: true,
        spb: false,
        ib: 2,
        ib2: 0,
    }, // Mode 7
];

const BC7_WEIGHTS2: [u16; 4] = [0, 21, 43, 64];
const BC7_WEIGHTS3: [u16; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const BC7_WEIGHTS4: [u16; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

// 64 2-subset partitions (16 texels each, values 0 or 1), packed as 16-bit bitmasks.
const BC7_PART2: [u16; 64] = [
    0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80, 0xC800, 0xFFEC, 0xFE80, 0xE800,
    0xFFE8, 0xFF00, 0xFFF0, 0xF000, 0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE,
    0x088C, 0x3110, 0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C, 0xAAAA, 0xF0F0, 0x5A5A, 0x33CC,
    0x3C3C, 0x55AA, 0x9696, 0xA55A, 0x73CE, 0x13C8, 0x324C, 0x3BDC, 0x6996, 0xC33C, 0x9966, 0x0660,
    0x0272, 0x04E4, 0x4E40, 0x2720, 0xC936, 0x936C, 0x39C6, 0x639C, 0x9336, 0x9CC6, 0x817E, 0xE718,
    0xCCF0, 0x0FCC, 0x7744, 0xEE22,
];

// Anchor index for subset 1 in 2-subset partitions.
const BC7_ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];

// 64 3-subset partitions (16 texels each, 2 bits per texel -> 32-bit packed).
const BC7_PART3: [u32; 64] = [
    0xAA68_5050,
    0x6A5A_5040,
    0x5A5A_4200,
    0x5450_A0A8,
    0xA5A5_0000,
    0xA0A0_5050,
    0x5555_A0A0,
    0x5A5A_5050,
    0xAA55_0000,
    0xAA55_5500,
    0xAAAA_5500,
    0x9090_9090,
    0x9494_9494,
    0xA4A4_A4A4,
    0xA9A5_9450,
    0x2A0A_4250,
    0xA594_5040,
    0x0A42_5054,
    0xA5A5_A500,
    0x55A0_A0A0,
    0xA8A8_5454,
    0x6A6A_4040,
    0xA4A4_5000,
    0x1A1A_0500,
    0x0050_A4A4,
    0xAAA5_9090,
    0x1469_6914,
    0x6969_1400,
    0xA085_85A0,
    0xAA82_1414,
    0x50A4_A450,
    0x6A5A_0200,
    0xA9A5_8000,
    0x5090_A0A8,
    0xA8A0_9050,
    0x2424_2424,
    0x00AA_5500,
    0x2492_4924,
    0x2449_9224,
    0x50A5_0A50,
    0x500A_A550,
    0xAAAA_4444,
    0x6666_0000,
    0xA5A0_A5A0,
    0x50A0_50A0,
    0x6928_6928,
    0x44AA_AA44,
    0x6666_6600,
    0xAA44_4444,
    0x54A8_54A8,
    0x9580_9580,
    0x9696_9600,
    0xA854_54A8,
    0x8095_9580,
    0xAA14_1414,
    0x9696_0000,
    0xAAAA_1414,
    0xA050_50A0,
    0xA0A5_A5A0,
    0x9600_0000,
    0x4080_4080,
    0xA9A8_A9A8,
    0xAAAA_AA44,
    0x2A4A_5254,
];

// Anchor index for subset 1 and subset 2 in 3-subset partitions.
const BC7_ANCHOR3_1: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const BC7_ANCHOR3_2: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

#[inline]
fn bc7_unquantize(val: u8, bits: u32) -> u8 {
    if bits >= 8 {
        return val;
    }
    let shift = 8 - bits;
    let v = val << shift;
    v | (v >> bits)
}

#[inline]
fn bc7_interp(e0: u8, e1: u8, weight: u16) -> u8 {
    (((64 - weight) * u16::from(e0) + weight * u16::from(e1) + 32) >> 6) as u8
}

fn bc7_subset_of(ns: usize, part: usize, i: usize) -> usize {
    match ns {
        2 => ((BC7_PART2[part] >> i) & 1) as usize,
        3 => ((BC7_PART3[part] >> (i * 2)) & 3) as usize,
        _ => 0,
    }
}

fn bc7_is_anchor(ns: usize, part: usize, i: usize) -> bool {
    if i == 0 {
        return true;
    }
    match ns {
        2 => i == BC7_ANCHOR2[part] as usize,
        3 => i == BC7_ANCHOR3_1[part] as usize || i == BC7_ANCHOR3_2[part] as usize,
        _ => false,
    }
}

fn decode_bc7_endpoints(br: &mut BitReader, m: &Bc7ModeInfo) -> [[[u8; 4]; 2]; 3] {
    // Endpoints: [subset][0|1][r,g,b,a]
    let mut ep = [[[0u8; 4]; 2]; 3];
    for c in 0..3 {
        for subset in ep.iter_mut().take(m.ns) {
            subset[0][c] = br.read(m.cb);
            subset[1][c] = br.read(m.cb);
        }
    }
    if m.ab > 0 {
        for subset in ep.iter_mut().take(m.ns) {
            subset[0][3] = br.read(m.ab);
            subset[1][3] = br.read(m.ab);
        }
    }

    let mut cbits = m.cb;
    let mut abits = m.ab;
    if m.epb {
        for subset in ep.iter_mut().take(m.ns) {
            for endpoint in subset.iter_mut() {
                let p = br.read(1);
                for ch in endpoint.iter_mut().take(3) {
                    *ch = (*ch << 1) | p;
                }
                if m.ab > 0 {
                    endpoint[3] = (endpoint[3] << 1) | p;
                }
            }
        }
        cbits += 1;
        if m.ab > 0 {
            abits += 1;
        }
    } else if m.spb {
        for subset in ep.iter_mut().take(m.ns) {
            let p = br.read(1);
            for endpoint in subset.iter_mut() {
                for ch in endpoint.iter_mut().take(3) {
                    *ch = (*ch << 1) | p;
                }
            }
        }
        cbits += 1;
    }

    for subset in ep.iter_mut().take(m.ns) {
        for endpoint in subset.iter_mut() {
            for ch in endpoint.iter_mut().take(3) {
                *ch = bc7_unquantize(*ch, cbits);
            }
            endpoint[3] = if abits > 0 {
                bc7_unquantize(endpoint[3], abits)
            } else {
                255
            };
        }
    }
    ep
}

fn decode_bc7_indices(br: &mut BitReader, m: &Bc7ModeInfo, part: usize) -> ([u8; 16], [u8; 16]) {
    let mut idx1 = [0u8; 16];
    for (i, slot) in idx1.iter_mut().enumerate() {
        let bits = if bc7_is_anchor(m.ns, part, i) {
            m.ib - 1
        } else {
            m.ib
        };
        *slot = br.read(bits);
    }

    let mut idx2 = [0u8; 16];
    if m.ib2 > 0 {
        for (i, slot) in idx2.iter_mut().enumerate() {
            let bits = if i == 0 { m.ib2 - 1 } else { m.ib2 };
            *slot = br.read(bits);
        }
    }
    (idx1, idx2)
}

fn decode_bc7_block(block: &[u8], out: &mut [[u8; 4]; 16]) {
    let first = block[0];
    if first == 0 {
        // Reserved mode (all 8 low bits zero) -> output transparent black per spec.
        *out = [[0, 0, 0, 0]; 16];
        return;
    }
    let mode_idx = first.trailing_zeros() as usize;
    let m = &BC7_MODES[mode_idx];
    let mut br = BitReader::new(block);
    br.pos = (mode_idx + 1) as u32;

    let part = br.read(m.pb) as usize;
    let rotation = br.read(m.rb);
    let idx_sel = br.read(m.isb);

    let ep = decode_bc7_endpoints(&mut br, m);
    let (idx1, idx2) = decode_bc7_indices(&mut br, m, part);

    let weight_for = |bits: u32, idx: u8| -> u16 {
        match bits {
            2 => BC7_WEIGHTS2[idx as usize],
            3 => BC7_WEIGHTS3[idx as usize],
            4 => BC7_WEIGHTS4[idx as usize],
            _ => 0,
        }
    };

    for (i, slot) in out.iter_mut().enumerate() {
        let s = bc7_subset_of(m.ns, part, i);
        let (wc, wa) = if m.ib2 == 0 {
            let w = weight_for(m.ib, idx1[i]);
            (w, w)
        } else if idx_sel == 0 {
            (weight_for(m.ib, idx1[i]), weight_for(m.ib2, idx2[i]))
        } else {
            (weight_for(m.ib2, idx2[i]), weight_for(m.ib, idx1[i]))
        };

        let mut rgba = [
            bc7_interp(ep[s][0][0], ep[s][1][0], wc),
            bc7_interp(ep[s][0][1], ep[s][1][1], wc),
            bc7_interp(ep[s][0][2], ep[s][1][2], wc),
            if m.ab > 0 {
                bc7_interp(ep[s][0][3], ep[s][1][3], wa)
            } else {
                255
            },
        ];

        match rotation {
            1 => rgba.swap(0, 3),
            2 => rgba.swap(1, 3),
            3 => rgba.swap(2, 3),
            _ => {}
        }

        *slot = rgba;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn wrcg_fs_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("work")
            .join("wrcg_fs")
            .join("WIN32")
    }

    #[test]
    fn ptx_parse_all_cached_textures() {
        let root = wrcg_fs_root();
        if !root.is_dir() {
            eprintln!("Skipping PTX scan test (missing {})", root.display());
            return;
        }
        let mut stack = vec![root];
        let mut parsed = 0usize;
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(dir).unwrap() {
                let p = entry.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else if p
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("ptx"))
                {
                    let raw = fs::read(&p).unwrap();
                    let tex = read_ptx(&raw)
                        .unwrap_or_else(|e| panic!("Failed to parse {}: {e}", p.display()));
                    assert!(tex.width > 0 && tex.height > 0);
                    assert!(!tex.mips.is_empty());
                    let expected_m0 = tex.format.mip_byte_size(tex.width, tex.height);
                    assert!(
                        tex.mips[0].data.len() >= expected_m0,
                        "{}: mip0 too small ({} < {})",
                        p.display(),
                        tex.mips[0].data.len(),
                        expected_m0
                    );
                    parsed += 1;
                }
            }
        }
        assert!(
            parsed >= 100,
            "Expected >= 100 cached PTX files, parsed {parsed}"
        );
    }

    #[test]
    fn ptx_oracle_decode_dxt1_bc4_bc5s_bc7_rgba() {
        let root = wrcg_fs_root();
        if !root.is_dir() {
            return;
        }

        let cases: &[(&str, PtxFormat, Option<[u8; 4]>)] = &[
            // Verified against work/wrcg/panzerplatte/textures/*.png pixel (0, 0)
            (
                "GRAPH/ROADS/OLD/GRAVEL/TEXTURES/GRAVEL_BRUTE_A_IOR.PTX",
                PtxFormat::Bc1,
                Some([255, 229, 0, 255]),
            ),
            (
                "GRAPH/ROADS/OLD/TARMAC/TEXTURES/MASK_D.PTX",
                PtxFormat::Bc4,
                Some([185, 185, 185, 255]),
            ),
            (
                "GRAPH/ROADS/OLD/TARMAC/TEXTURES/TARMAC_PANZER_1A_NRM.PTX",
                PtxFormat::Bc5Snorm,
                Some([41, 125, 221, 255]),
            ),
            (
                "GRAPH/ROADS/OLD/TARMAC/TEXTURES/TARMAC_PANZER_1A_DIFF.PTX",
                PtxFormat::Bc3,
                None,
            ),
            (
                "GRAPH/TEXTURES/TERRAIN/FOREST/LEAVES_LITTER_01/LEAVES_LITTER_NRM.PTX",
                PtxFormat::Bc7,
                Some([97, 93, 255, 164]),
            ),
            (
                "GRAPH/TEXTURES/TERRAIN/GRASS/GRASS_01_NRM.PTX",
                PtxFormat::Bc7,
                Some([128, 215, 255, 241]),
            ),
            ("EDITOR/PACENOTE.PTX", PtxFormat::Rgba8, None),
        ];

        let mut verified = 0usize;
        for &(rel, expected_fmt, expected_px0) in cases {
            let p = root.join(rel);
            assert!(p.is_file(), "Missing expected oracle PTX: {}", p.display());
            let raw = fs::read(&p).unwrap();
            let tex = read_ptx(&raw).unwrap();
            assert_eq!(tex.format, expected_fmt, "Format mismatch on {rel}");
            let rgba = tex.decode_rgba8().unwrap();
            assert_eq!(rgba.len(), (tex.width * tex.height * 4) as usize);
            if let Some(exp) = expected_px0 {
                let got = [rgba[0], rgba[1], rgba[2], rgba[3]];
                for c in 0..4 {
                    let diff = (i16::from(got[c]) - i16::from(exp[c])).abs();
                    assert!(
                        diff <= 1,
                        "Pixel (0,0) mismatch for {rel} ({expected_fmt:?}): got {got:?}, expected {exp:?}"
                    );
                }
            }
            verified += 1;
        }
        assert_eq!(verified, cases.len());
    }
}
