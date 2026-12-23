//! Low-level UE 5.6 binary read/write primitives for `BakedDataContainer` `.uexp`/`.uasset`.

use anyhow::{Result, bail};

pub(crate) fn read_u8(data: &[u8], pos: &mut usize) -> Result<u8> {
    let &v = data
        .get(*pos)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading u8 at {}", *pos))?;
    *pos += 1;
    Ok(v)
}

pub(crate) fn read_i8(data: &[u8], pos: &mut usize) -> Result<i8> {
    Ok(read_u8(data, pos)? as i8)
}

pub(crate) fn read_u16(data: &[u8], pos: &mut usize) -> Result<u16> {
    let slice = data
        .get(*pos..*pos + 2)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading u16 at {}", *pos))?;
    *pos += 2;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

pub(crate) fn read_u32(data: &[u8], pos: &mut usize) -> Result<u32> {
    let slice = data
        .get(*pos..*pos + 4)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading u32 at {}", *pos))?;
    *pos += 4;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

pub(crate) fn read_i32(data: &[u8], pos: &mut usize) -> Result<i32> {
    let slice = data
        .get(*pos..*pos + 4)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading i32 at {}", *pos))?;
    *pos += 4;
    Ok(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

pub(crate) fn read_f32(data: &[u8], pos: &mut usize) -> Result<f32> {
    let slice = data
        .get(*pos..*pos + 4)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading f32 at {}", *pos))?;
    *pos += 4;
    Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

pub(crate) fn read_f64(data: &[u8], pos: &mut usize) -> Result<f64> {
    let slice = data
        .get(*pos..*pos + 8)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading f64 at {}", *pos))?;
    *pos += 8;
    Ok(f64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

pub(crate) fn read_vec3_f64(data: &[u8], pos: &mut usize) -> Result<[f64; 3]> {
    Ok([
        read_f64(data, pos)?,
        read_f64(data, pos)?,
        read_f64(data, pos)?,
    ])
}

pub(crate) fn write_vec3_f64(v: [f64; 3], out: &mut Vec<u8>) {
    for c in v {
        out.extend_from_slice(&c.to_le_bytes());
    }
}

pub(crate) fn read_fname(data: &[u8], pos: &mut usize) -> Result<(i32, i32)> {
    Ok((read_i32(data, pos)?, read_i32(data, pos)?))
}

pub(crate) fn write_fname(name: (i32, i32), out: &mut Vec<u8>) {
    out.extend_from_slice(&name.0.to_le_bytes());
    out.extend_from_slice(&name.1.to_le_bytes());
}

pub(crate) fn read_f32_vec(data: &[u8], pos: &mut usize, count: usize) -> Result<Vec<f32>> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("f32 array length overflow: {count}"))?;
    let slice = data
        .get(*pos..*pos + byte_len)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading {count} f32s at {}", *pos))?;
    let out = slice
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect();
    *pos += byte_len;
    Ok(out)
}

pub(crate) fn read_u32_vec(data: &[u8], pos: &mut usize, count: usize) -> Result<Vec<u32>> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("u32 array length overflow: {count}"))?;
    let slice = data
        .get(*pos..*pos + byte_len)
        .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading {count} u32s at {}", *pos))?;
    let out = slice
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| u32::from_le_bytes(chunk))
        .collect();
    *pos += byte_len;
    Ok(out)
}

pub(crate) fn read_futf8string(data: &[u8], pos: &mut usize) -> Result<String> {
    let len = read_i32(data, pos)?;
    if len == 0 {
        return Ok(String::new());
    }
    if len < 0 {
        bail!("Negative FUtf8String length {len} at {}", *pos - 4);
    }
    let n = len as usize;
    let slice = data.get(*pos..*pos + n).ok_or_else(|| {
        anyhow::anyhow!("Unexpected EOF reading FUtf8String of len {n} at {}", *pos)
    })?;
    let s = String::from_utf8_lossy(slice).into_owned();
    *pos += n;
    Ok(s)
}

pub(crate) fn write_futf8string(s: &str, out: &mut Vec<u8>) {
    let bytes = s.as_bytes();
    out.extend_from_slice(&(bytes.len() as i32).to_le_bytes());
    out.extend_from_slice(bytes);
}

pub(crate) fn read_fstring(data: &[u8], pos: &mut usize) -> Result<String> {
    let len = read_i32(data, pos)?;
    if len == 0 {
        return Ok(String::new());
    }
    if len > 0 {
        let n = len as usize;
        let slice = data.get(*pos..*pos + n).ok_or_else(|| {
            anyhow::anyhow!("Unexpected EOF reading ANSI FString of len {n} at {}", *pos)
        })?;
        let s = String::from_utf8_lossy(&slice[..n - 1]).into_owned();
        *pos += n;
        Ok(s)
    } else {
        let n = (-len) as usize;
        let byte_len = n * 2;
        let slice = data.get(*pos..*pos + byte_len).ok_or_else(|| {
            anyhow::anyhow!(
                "Unexpected EOF reading UTF-16 FString of len {n} at {}",
                *pos
            )
        })?;
        let units: Vec<u16> = slice
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        *pos += byte_len;
        let trimmed = units.strip_suffix(&[0]).unwrap_or(&units);
        Ok(String::from_utf16_lossy(trimmed))
    }
}

pub(crate) fn is_zero_vec3(v: [f64; 3]) -> bool {
    v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0
}
