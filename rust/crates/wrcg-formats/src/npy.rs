use anyhow::{Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use flate2::read::DeflateDecoder;
use std::collections::BTreeMap;
use std::io::Read;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpyDType {
    U8,
    I8,
    U16,
    I16,
    I32,
    I64,
    U32,
    U64,
    F32,
    F64,
    Bool,
    /// Fixed-width UTF-32LE `NumPy` unicode string (`<U<len>`), where each element is `len * 4` bytes.
    Unicode(usize),
    /// Fixed-width `NumPy` byte string (`|S<len>`), where each element is `len` bytes.
    Bytes(usize),
}

impl NpyDType {
    pub fn descr(&self) -> String {
        match self {
            Self::U8 => "|u1".to_string(),
            Self::I8 => "|i1".to_string(),
            Self::U16 => "<u2".to_string(),
            Self::I16 => "<i2".to_string(),
            Self::I32 => "<i4".to_string(),
            Self::I64 => "<i8".to_string(),
            Self::U32 => "<u4".to_string(),
            Self::U64 => "<u8".to_string(),
            Self::F32 => "<f4".to_string(),
            Self::F64 => "<f8".to_string(),
            Self::Bool => "|b1".to_string(),
            Self::Unicode(n) => format!("<U{n}"),
            Self::Bytes(n) => format!("|S{n}"),
        }
    }

    pub fn from_descr(s: &str) -> Result<Self> {
        match s {
            "|u1" | "<u1" | "u1" => Ok(Self::U8),
            "|i1" | "<i1" | "i1" => Ok(Self::I8),
            "<u2" | "u2" => Ok(Self::U16),
            "<i2" | "i2" => Ok(Self::I16),
            "<i4" | "i4" => Ok(Self::I32),
            "<i8" | "i8" => Ok(Self::I64),
            "<u4" | "u4" => Ok(Self::U32),
            "<u8" | "u8" => Ok(Self::U64),
            "<f4" | "f4" => Ok(Self::F32),
            "<f8" | "f8" => Ok(Self::F64),
            "|b1" | "b1" => Ok(Self::Bool),
            other => {
                if let Some(rest) = other
                    .strip_prefix("<U")
                    .or_else(|| other.strip_prefix("|U"))
                    .or_else(|| other.strip_prefix("U"))
                    && let Ok(n) = rest.parse::<usize>()
                {
                    return Ok(Self::Unicode(n));
                }
                if let Some(rest) = other
                    .strip_prefix("|S")
                    .or_else(|| other.strip_prefix("<S"))
                    .or_else(|| other.strip_prefix("S"))
                    && let Ok(n) = rest.parse::<usize>()
                {
                    return Ok(Self::Bytes(n));
                }
                bail!("Unsupported .npy dtype '{other}'")
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct NpyArray {
    pub dtype: NpyDType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl NpyArray {
    pub fn as_f32(&self) -> Result<Vec<f32>> {
        if self.dtype != NpyDType::F32 {
            bail!("Expected F32 array, found {:?}", self.dtype);
        }
        Ok(self
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    pub fn as_u32(&self) -> Result<Vec<u32>> {
        match self.dtype {
            NpyDType::U32 => Ok(self
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect()),
            NpyDType::I32 => Ok(self
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c) as u32)
                .collect()),
            NpyDType::I64 => Ok(self
                .data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c) as u32)
                .collect()),
            _ => bail!("Expected integer index array, found {:?}", self.dtype),
        }
    }
}

pub fn read_npy(raw: &[u8]) -> Result<NpyArray> {
    if raw.len() < 10 || &raw[0..6] != b"\x93NUMPY" {
        bail!("Invalid .npy magic");
    }
    let major = raw[6];
    let (hdr_len, hdr_start) = match major {
        1 => (LittleEndian::read_u16(&raw[8..10]) as usize, 10usize),
        2 | 3 => (LittleEndian::read_u32(&raw[8..12]) as usize, 12usize),
        other => bail!("Unsupported .npy version {other}"),
    };
    let data_start = hdr_start + hdr_len;
    if data_start > raw.len() {
        bail!("Truncated .npy header");
    }
    let header = std::str::from_utf8(&raw[hdr_start..data_start])?;
    let descr = extract_quoted(header, "'descr'")?;
    let shape = parse_shape(header)?;
    Ok(NpyArray {
        dtype: NpyDType::from_descr(&descr)?,
        shape,
        data: raw[data_start..].to_vec(),
    })
}

pub fn write_npy(dtype: NpyDType, shape: &[usize], data: &[u8]) -> Vec<u8> {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let inner = shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        format!("({inner})")
    };
    let mut hdr = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
        dtype.descr(),
        shape_str
    );
    // Pad header + 10-byte preamble to 64-byte alignment ending with '\n'
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(' ');
    }
    hdr.push('\n');

    let mut out = Vec::with_capacity(10 + hdr.len() + data.len());
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(data);
    out
}

/// Pure-Rust `.npz` (ZIP32 & ZIP64 archive of `.npy` arrays) reader supporting Stored (0) and Deflate (8).
///
/// Parses the ZIP Central Directory (EOCD, optional ZIP64 EOCD Locator + ZIP64 EOCD, Central Directory
/// file headers, and ZIP64 extended information extra field `0x0001`) so archives written with
/// `allowZip64=True` or data descriptors (`comp_size == 0xFFFFFFFF` or `0` in Local File Headers)
/// are read cleanly.
pub fn read_npz(raw: &[u8]) -> Result<BTreeMap<String, NpyArray>> {
    let eocd_pos = find_eocd(raw)?;
    let cd_entries_16 = u64::from(LittleEndian::read_u16(&raw[eocd_pos + 10..eocd_pos + 12]));
    let cd_size_32 = u64::from(LittleEndian::read_u32(&raw[eocd_pos + 12..eocd_pos + 16]));
    let cd_offset_32 = u64::from(LittleEndian::read_u32(&raw[eocd_pos + 16..eocd_pos + 20]));

    let (cd_entries, cd_size, cd_offset) =
        resolve_zip64_eocd(raw, eocd_pos, cd_entries_16, cd_size_32, cd_offset_32)?;

    let cd_start = usize::try_from(cd_offset)
        .map_err(|_| anyhow::anyhow!("ZIP Central Directory offset overflows usize"))?;
    let cd_end = cd_start
        .checked_add(
            usize::try_from(cd_size)
                .map_err(|_| anyhow::anyhow!("ZIP Central Directory size overflows usize"))?,
        )
        .ok_or_else(|| anyhow::anyhow!("ZIP Central Directory range overflow"))?;
    if cd_end > raw.len() {
        bail!("Truncated .npz ZIP Central Directory");
    }

    let mut out = BTreeMap::new();
    let mut pos = cd_start;
    for _ in 0..cd_entries {
        if pos + 46 > cd_end || &raw[pos..pos + 4] != b"PK\x01\x02" {
            bail!("Invalid or truncated .npz Central Directory header at offset {pos}");
        }
        let method = LittleEndian::read_u16(&raw[pos + 10..pos + 12]);
        let mut comp_size = u64::from(LittleEndian::read_u32(&raw[pos + 20..pos + 24]));
        let mut uncomp_size = u64::from(LittleEndian::read_u32(&raw[pos + 24..pos + 28]));
        let name_len = LittleEndian::read_u16(&raw[pos + 28..pos + 30]) as usize;
        let extra_len = LittleEndian::read_u16(&raw[pos + 30..pos + 32]) as usize;
        let comment_len = LittleEndian::read_u16(&raw[pos + 32..pos + 34]) as usize;
        let mut local_header_off = u64::from(LittleEndian::read_u32(&raw[pos + 42..pos + 46]));

        let name_start = pos + 46;
        let extra_start = name_start + name_len;
        let next_pos = extra_start + extra_len + comment_len;
        if next_pos > cd_end {
            bail!("Truncated .npz Central Directory entry at offset {pos}");
        }

        let name = String::from_utf8_lossy(&raw[name_start..extra_start]).into_owned();
        if comp_size == 0xFFFF_FFFF || uncomp_size == 0xFFFF_FFFF || local_header_off == 0xFFFF_FFFF
        {
            parse_zip64_extra(
                &raw[extra_start..extra_start + extra_len],
                &mut uncomp_size,
                &mut comp_size,
                &mut local_header_off,
            )?;
        }

        let lfh = usize::try_from(local_header_off)
            .map_err(|_| anyhow::anyhow!("Local File Header offset overflows usize"))?;
        if lfh + 30 > raw.len() || &raw[lfh..lfh + 4] != b"PK\x03\x04" {
            bail!("Invalid or truncated .npz Local File Header at offset {lfh}");
        }
        let lfh_name_len = LittleEndian::read_u16(&raw[lfh + 26..lfh + 28]) as usize;
        let lfh_extra_len = LittleEndian::read_u16(&raw[lfh + 28..lfh + 30]) as usize;
        let data_start = lfh + 30 + lfh_name_len + lfh_extra_len;
        let comp_len = usize::try_from(comp_size)
            .map_err(|_| anyhow::anyhow!("ZIP entry compressed size overflows usize"))?;
        let data_end = data_start
            .checked_add(comp_len)
            .ok_or_else(|| anyhow::anyhow!("ZIP entry range overflow"))?;
        if data_end > raw.len() {
            bail!("Truncated .npz ZIP entry '{name}'");
        }

        if let Some(stem) = name.strip_suffix(".npy") {
            let slice = &raw[data_start..data_end];
            let payload = match method {
                0 => slice.to_vec(),
                8 => {
                    let mut dec = DeflateDecoder::new(slice);
                    let mut buf = Vec::new();
                    dec.read_to_end(&mut buf)?;
                    buf
                }
                other => bail!("Unsupported .npz ZIP method {other} for '{name}'"),
            };
            out.insert(stem.to_string(), read_npy(&payload)?);
        }

        pos = next_pos;
    }
    Ok(out)
}

fn find_eocd(raw: &[u8]) -> Result<usize> {
    if raw.len() < 22 {
        bail!("Invalid .npz archive: too short for ZIP EOCD");
    }
    let min_start = raw.len().saturating_sub(22 + 65535);
    for pos in (min_start..=raw.len() - 22).rev() {
        if &raw[pos..pos + 4] == b"PK\x05\x06" {
            let comment_len = LittleEndian::read_u16(&raw[pos + 20..pos + 22]) as usize;
            if pos + 22 + comment_len == raw.len() {
                return Ok(pos);
            }
        }
    }
    bail!("Invalid .npz archive: ZIP End of Central Directory not found")
}

fn resolve_zip64_eocd(
    raw: &[u8],
    eocd_pos: usize,
    cd_entries_16: u64,
    cd_size_32: u64,
    cd_offset_32: u64,
) -> Result<(u64, u64, u64)> {
    let needs_zip64 =
        cd_entries_16 == 0xFFFF || cd_size_32 == 0xFFFF_FFFF || cd_offset_32 == 0xFFFF_FFFF;
    if eocd_pos >= 20 && &raw[eocd_pos - 20..eocd_pos - 16] == b"PK\x06\x07" {
        let loc_pos = eocd_pos - 20;
        let z64_off_u64 = LittleEndian::read_u64(&raw[loc_pos + 8..loc_pos + 16]);
        let z64_off = usize::try_from(z64_off_u64)
            .map_err(|_| anyhow::anyhow!("ZIP64 EOCD offset overflows usize"))?;
        if z64_off + 56 > raw.len() || &raw[z64_off..z64_off + 4] != b"PK\x06\x06" {
            bail!("Invalid or truncated ZIP64 End of Central Directory record");
        }
        let entries = LittleEndian::read_u64(&raw[z64_off + 32..z64_off + 40]);
        let size = LittleEndian::read_u64(&raw[z64_off + 40..z64_off + 48]);
        let offset = LittleEndian::read_u64(&raw[z64_off + 48..z64_off + 56]);
        return Ok((entries, size, offset));
    }
    if needs_zip64 {
        bail!("ZIP64 sentinel in EOCD without ZIP64 EOCD locator");
    }
    Ok((cd_entries_16, cd_size_32, cd_offset_32))
}

fn parse_zip64_extra(
    extra: &[u8],
    uncomp_size: &mut u64,
    comp_size: &mut u64,
    local_header_off: &mut u64,
) -> Result<()> {
    let mut pos = 0usize;
    while pos + 4 <= extra.len() {
        let header_id = LittleEndian::read_u16(&extra[pos..pos + 2]);
        let data_size = LittleEndian::read_u16(&extra[pos + 2..pos + 4]) as usize;
        let field_start = pos + 4;
        let field_end = field_start + data_size;
        if field_end > extra.len() {
            bail!("Truncated ZIP extra field");
        }
        if header_id == 0x0001 {
            let mut cur = field_start;
            if *uncomp_size == 0xFFFF_FFFF {
                if cur + 8 > field_end {
                    bail!("Truncated ZIP64 uncompressed size");
                }
                *uncomp_size = LittleEndian::read_u64(&extra[cur..cur + 8]);
                cur += 8;
            }
            if *comp_size == 0xFFFF_FFFF {
                if cur + 8 > field_end {
                    bail!("Truncated ZIP64 compressed size");
                }
                *comp_size = LittleEndian::read_u64(&extra[cur..cur + 8]);
                cur += 8;
            }
            if *local_header_off == 0xFFFF_FFFF {
                if cur + 8 > field_end {
                    bail!("Truncated ZIP64 local header offset");
                }
                *local_header_off = LittleEndian::read_u64(&extra[cur..cur + 8]);
            }
            return Ok(());
        }
        pos = field_end;
    }
    bail!("Missing ZIP64 extra field (0x0001) for 0xFFFFFFFF sentinel")
}

/// Strip WRCG terrain hole triangles (`tri_layer >= 128`, bit `0x80` for tunnel portals),
/// matching `wr_fixes.py:_base_layers`.
pub fn strip_terrain_holes(triangles: &[[u32; 3]], tri_layers: &[u8]) -> (Vec<[u32; 3]>, Vec<u8>) {
    let mut out_tris = Vec::with_capacity(triangles.len());
    let mut out_layers = Vec::with_capacity(tri_layers.len());
    for (&tri, &layer) in triangles.iter().zip(tri_layers.iter()) {
        if (layer & 0x80) == 0 {
            out_tris.push(tri);
            out_layers.push(layer);
        }
    }
    (out_tris, out_layers)
}

fn extract_quoted(header: &str, key: &str) -> Result<String> {
    let pos = header
        .find(key)
        .ok_or_else(|| anyhow::anyhow!("Missing {key} in .npy header"))?;
    let rest = &header[pos + key.len()..];
    let colon = rest
        .find(':')
        .ok_or_else(|| anyhow::anyhow!("Malformed .npy header near {key}"))?;
    let after = rest[colon + 1..].trim_start();
    let quote = after.chars().next().unwrap_or('\'');
    let inner = &after[1..];
    let end = inner
        .find(quote)
        .ok_or_else(|| anyhow::anyhow!("Unterminated string in .npy header"))?;
    Ok(inner[..end].to_string())
}

fn parse_shape(header: &str) -> Result<Vec<usize>> {
    let pos = header
        .find("'shape'")
        .ok_or_else(|| anyhow::anyhow!("Missing 'shape' in .npy header"))?;
    let rest = &header[pos + 7..];
    let lp = rest
        .find('(')
        .ok_or_else(|| anyhow::anyhow!("Missing '(' in shape"))?;
    let rp = rest[lp..]
        .find(')')
        .ok_or_else(|| anyhow::anyhow!("Missing ')' in shape"))?;
    let inside = &rest[lp + 1..lp + rp];
    let mut dims = Vec::new();
    for tok in inside.split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            dims.push(t.parse::<usize>()?);
        }
    }
    Ok(dims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::DeflateEncoder;
    use std::io::Write;
    use std::path::PathBuf;

    #[test]
    fn npy_roundtrip() {
        let vals = [1.5f32, -2.25, 3.0, 4.75];
        let mut bytes = Vec::new();
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let encoded = write_npy(NpyDType::F32, &[2, 2], &bytes);
        let decoded = read_npy(&encoded).unwrap();
        assert_eq!(decoded.shape, vec![2, 2]);
        assert_eq!(decoded.as_f32().unwrap(), vals);
    }

    fn build_synthetic_npz(entries: &[(&str, &[u8], u16)], use_zip64: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();

        for &(name, raw_payload, method) in entries {
            let payload = if method == 8 {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                enc.write_all(raw_payload).unwrap();
                enc.finish().unwrap()
            } else {
                raw_payload.to_vec()
            };
            let lfh_off = out.len() as u64;
            let csize = payload.len() as u64;
            let usize_val = raw_payload.len() as u64;

            // Local File Header (if use_zip64, put 0xFFFFFFFF sentinels just like NumPy ZIP64!)
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&(if use_zip64 { 45u16 } else { 20u16 }).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&method.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // time/date
            out.extend_from_slice(&0u32.to_le_bytes()); // crc32
            let lfh_csize = if use_zip64 {
                0xFFFF_FFFFu32
            } else {
                csize as u32
            };
            let lfh_usize = if use_zip64 {
                0xFFFF_FFFFu32
            } else {
                usize_val as u32
            };
            out.extend_from_slice(&lfh_csize.to_le_bytes());
            out.extend_from_slice(&lfh_usize.to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra len
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&payload);

            // Central Directory File Header
            let mut extra = Vec::new();
            if use_zip64 {
                extra.extend_from_slice(&0x0001u16.to_le_bytes());
                extra.extend_from_slice(&24u16.to_le_bytes());
                extra.extend_from_slice(&usize_val.to_le_bytes());
                extra.extend_from_slice(&csize.to_le_bytes());
                extra.extend_from_slice(&lfh_off.to_le_bytes());
            }
            cd.extend_from_slice(b"PK\x01\x02");
            cd.extend_from_slice(&45u16.to_le_bytes()); // version made by
            cd.extend_from_slice(&45u16.to_le_bytes()); // version needed
            cd.extend_from_slice(&0u16.to_le_bytes()); // flags
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes()); // time/date
            cd.extend_from_slice(&0u32.to_le_bytes()); // crc32
            cd.extend_from_slice(&lfh_csize.to_le_bytes());
            cd.extend_from_slice(&lfh_usize.to_le_bytes());
            cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
            cd.extend_from_slice(&(extra.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // comment len
            cd.extend_from_slice(&0u16.to_le_bytes()); // disk start
            cd.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            cd.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            let cd_off_field = if use_zip64 {
                0xFFFF_FFFFu32
            } else {
                lfh_off as u32
            };
            cd.extend_from_slice(&cd_off_field.to_le_bytes());
            cd.extend_from_slice(name.as_bytes());
            cd.extend_from_slice(&extra);
        }

        let cd_offset = out.len() as u64;
        let cd_size = cd.len() as u64;
        let count = entries.len() as u64;
        out.extend_from_slice(&cd);
        append_zip_eocd(&mut out, count, cd_size, cd_offset, use_zip64);
        out
    }

    fn append_zip_eocd(
        out: &mut Vec<u8>,
        count: u64,
        cd_size: u64,
        cd_offset: u64,
        use_zip64: bool,
    ) {
        if use_zip64 {
            let z64_eocd_off = out.len() as u64;
            // ZIP64 EOCD (56 bytes)
            out.extend_from_slice(b"PK\x06\x06");
            out.extend_from_slice(&44u64.to_le_bytes());
            out.extend_from_slice(&45u16.to_le_bytes());
            out.extend_from_slice(&45u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&cd_size.to_le_bytes());
            out.extend_from_slice(&cd_offset.to_le_bytes());
            // ZIP64 EOCD Locator (20 bytes)
            out.extend_from_slice(b"PK\x06\x07");
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&z64_eocd_off.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
        }

        // Standard EOCD (22 bytes)
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        let eocd_cnt = if use_zip64 { 0xFFFFu16 } else { count as u16 };
        let eocd_sz = if use_zip64 {
            0xFFFF_FFFFu32
        } else {
            cd_size as u32
        };
        let eocd_off = if use_zip64 {
            0xFFFF_FFFFu32
        } else {
            cd_offset as u32
        };
        out.extend_from_slice(&eocd_cnt.to_le_bytes());
        out.extend_from_slice(&eocd_cnt.to_le_bytes());
        out.extend_from_slice(&eocd_sz.to_le_bytes());
        out.extend_from_slice(&eocd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    }

    #[test]
    fn npz_zip32_and_zip64_stored_and_deflate() {
        let a_data: Vec<u8> = [1.0f32, 2.0, 3.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b_data: Vec<u8> = [10u32, 20, 30, 40]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let a_npy = write_npy(NpyDType::F32, &[3], &a_data);
        let b_npy = write_npy(NpyDType::U32, &[2, 2], &b_data);

        for use_zip64 in [false, true] {
            let npz = build_synthetic_npz(&[("a.npy", &a_npy, 0), ("b.npy", &b_npy, 8)], use_zip64);
            let map = read_npz(&npz).unwrap();
            assert_eq!(map["a"].shape, vec![3]);
            assert_eq!(map["a"].as_f32().unwrap(), vec![1.0, 2.0, 3.0]);
            assert_eq!(map["b"].shape, vec![2, 2]);
            assert_eq!(map["b"].as_u32().unwrap(), vec![10, 20, 30, 40]);
        }
    }

    #[test]
    fn npz_oracle_panzerplatte_terrain_mesh_adj() {
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..");
        let path = workspace_root
            .join("work")
            .join("wrcg")
            .join("panzerplatte")
            .join("terrain")
            .join("terrain_mesh_adj.npz");
        if !path.is_file() {
            eprintln!("Skipping oracle test (missing {})", path.display());
            return;
        }
        let raw = std::fs::read(&path).unwrap();
        let map = read_npz(&raw).unwrap();

        let positions = map.get("positions").expect("missing positions");
        assert_eq!(positions.dtype, NpyDType::F32);
        assert_eq!(positions.shape, vec![481_689, 3]);
        assert_eq!(positions.data.len(), 481_689 * 3 * 4);

        let triangles = map.get("triangles").expect("missing triangles");
        assert_eq!(triangles.dtype, NpyDType::U32);
        assert_eq!(triangles.shape, vec![962_834, 3]);
        assert_eq!(triangles.data.len(), 962_834 * 3 * 4);

        let tri_layer = map.get("tri_layer").expect("missing tri_layer");
        assert_eq!(tri_layer.dtype, NpyDType::U8);
        assert_eq!(tri_layer.shape, vec![962_834]);
        assert_eq!(tri_layer.data.len(), 962_834);

        let layer_names = map.get("layer_names").expect("missing layer_names");
        assert_eq!(layer_names.dtype, NpyDType::Unicode(13));
        assert_eq!(layer_names.shape, vec![16]);
    }
}
