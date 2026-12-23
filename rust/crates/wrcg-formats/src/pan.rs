use anyhow::{Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use glam::{Quat, Vec3};
use half::f16;

use crate::riff::parse_riff_container;

#[derive(Debug, Clone)]
pub struct PanTrack<T> {
    pub node_index: u16,
    pub times: Vec<f32>,
    pub values: Vec<T>,
}

/// Decoded WRCG `.PAN` v3 skeletal/rigid animation (exact port of `wr_heli_source.py:read_pan`).
#[derive(Debug, Clone)]
pub struct PanAnimation {
    pub duration_s: f32,
    pub const_rot: Vec<(u16, Quat)>,
    pub const_pos: Vec<(u16, Vec3)>,
    pub const_scale: Vec<(u16, Vec3)>,
    pub anim_rot: Vec<PanTrack<Quat>>,
    pub anim_pos: Vec<PanTrack<Vec3>>,
    pub anim_scale: Vec<PanTrack<Vec3>>,
}

/// Decode a 6-byte (48-bit) smallest-three packed quaternion (XYZW).
#[inline]
pub fn decode_packed_quat48(bytes: &[u8; 6]) -> Quat {
    let mut raw = [0u8; 8];
    raw[0..6].copy_from_slice(bytes);
    let bits = u64::from_le_bytes(raw);

    let largest = (bits & 0x3) as usize;
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    let decode15 = |shift: u32| -> f32 {
        let v = ((bits >> shift) & 0x7FFF) as f32;
        (v / 32767.0 * 2.0 - 1.0) * inv_sqrt2
    };
    let s0 = decode15(2);
    let s1 = decode15(17);
    let s2 = decode15(32);

    let mut q = [0.0f32; 4];
    let small = [s0, s1, s2];
    let mut k = 0usize;
    for idx in (0..4).rev() {
        if idx == largest {
            continue;
        }
        q[idx] = small[k];
        k += 1;
    }
    let sum_sq = s0 * s0 + s1 * s1 + s2 * s2;
    q[largest] = (1.0 - sum_sq).max(0.0).sqrt();
    Quat::from_xyzw(q[0], q[1], q[2], q[3])
}

/// Encode a unit quaternion into the 6-byte 48-bit smallest-three format (for round-trip tests).
pub fn encode_packed_quat48(q_in: Quat) -> [u8; 6] {
    let q_norm = q_in.normalize();
    let mut arr = [q_norm.x, q_norm.y, q_norm.z, q_norm.w];
    let mut largest = 0usize;
    for i in 1..4 {
        if arr[i].abs() > arr[largest].abs() {
            largest = i;
        }
    }
    if arr[largest] < 0.0 {
        for v in &mut arr {
            *v = -*v;
        }
    }
    let sqrt2 = std::f32::consts::SQRT_2;
    let encode15 = |v: f32| -> u64 {
        let norm = f32::midpoint(v * sqrt2, 1.0).clamp(0.0, 1.0);
        (norm * 32767.0).round() as u64 & 0x7FFF
    };
    let mut small = [0u64; 3];
    let mut k = 0usize;
    for idx in (0..4).rev() {
        if idx == largest {
            continue;
        }
        small[k] = encode15(arr[idx]);
        k += 1;
    }
    let bits: u64 = (largest as u64) | (small[0] << 2) | (small[1] << 17) | (small[2] << 32);
    let le = bits.to_le_bytes();
    [le[0], le[1], le[2], le[3], le[4], le[5]]
}

pub fn read_pan(raw: &[u8]) -> Result<PanAnimation> {
    let (form, chunks) = parse_riff_container(raw)?;
    if &form != b"PA__" {
        bail!("Expected RIFF form 'PA__', got {form:?}");
    }
    let head = chunks
        .iter()
        .find(|c| c.id_str() == "Head")
        .ok_or_else(|| anyhow::anyhow!("PAN missing 'Head' chunk"))?
        .payload(raw);
    let data = chunks
        .iter()
        .find(|c| c.id_str() == "Data")
        .ok_or_else(|| anyhow::anyhow!("PAN missing 'Data' chunk"))?
        .payload(raw);

    if head.len() < 28 {
        bail!("PAN Head chunk truncated ({} bytes)", head.len());
    }
    let version = LittleEndian::read_u32(&head[0..4]);
    if version != 3 {
        bail!("Unsupported PAN version {version} (expected 3)");
    }
    let duration_s = LittleEndian::read_f32(&head[8..12]);
    let counts = [
        LittleEndian::read_u16(&head[16..18]) as usize, // const_rot
        LittleEndian::read_u16(&head[18..20]) as usize, // const_pos
        LittleEndian::read_u16(&head[20..22]) as usize, // const_scale
        LittleEndian::read_u16(&head[22..24]) as usize, // anim_rot
        LittleEndian::read_u16(&head[24..26]) as usize, // anim_pos
        LittleEndian::read_u16(&head[26..28]) as usize, // anim_scale
    ];

    let mut cur = 0usize;

    // 1. Six node index arrays
    let idx_const_rot = read_u16_vec(data, &mut cur, counts[0])?;
    let idx_const_pos = read_u16_vec(data, &mut cur, counts[1])?;
    let idx_const_scale = read_u16_vec(data, &mut cur, counts[2])?;
    let idx_anim_rot = read_u16_vec(data, &mut cur, counts[3])?;
    let idx_anim_pos = read_u16_vec(data, &mut cur, counts[4])?;
    let idx_anim_scale = read_u16_vec(data, &mut cur, counts[5])?;

    // 2. Three cumulative key-end arrays
    let ends_rot = read_u32_vec(data, &mut cur, counts[3])?;
    let ends_pos = read_u32_vec(data, &mut cur, counts[4])?;
    let ends_scale = read_u32_vec(data, &mut cur, counts[5])?;

    let tot_rot = ends_rot.last().copied().unwrap_or(0) as usize;
    let tot_pos = ends_pos.last().copied().unwrap_or(0) as usize;
    let tot_scale = ends_scale.last().copied().unwrap_or(0) as usize;

    // 3. Three timestamp arrays
    let times_rot = read_f32_vec(data, &mut cur, tot_rot)?;
    let times_pos = read_f32_vec(data, &mut cur, tot_pos)?;
    let times_scale = read_f32_vec(data, &mut cur, tot_scale)?;

    // 4. Constant values
    let const_rot = read_const_quats(data, &mut cur, &idx_const_rot)?;
    let const_pos = read_const_vec3s(data, &mut cur, &idx_const_pos)?;
    let const_scale = read_const_vec3s(data, &mut cur, &idx_const_scale)?;

    // 5. Animated values (4-byte aligned per family)
    cur = (cur + 3) & !3;
    let all_rot_vals = read_packed_quats(data, &mut cur, tot_rot)?;

    cur = (cur + 3) & !3;
    let all_pos_vals = read_f16_vec3s(data, &mut cur, tot_pos)?;

    cur = (cur + 3) & !3;
    let all_scale_vals = read_f16_vec3s(data, &mut cur, tot_scale)?;

    Ok(PanAnimation {
        duration_s,
        const_rot,
        const_pos,
        const_scale,
        anim_rot: slice_tracks(&idx_anim_rot, &ends_rot, &times_rot, &all_rot_vals),
        anim_pos: slice_tracks(&idx_anim_pos, &ends_pos, &times_pos, &all_pos_vals),
        anim_scale: slice_tracks(&idx_anim_scale, &ends_scale, &times_scale, &all_scale_vals),
    })
}

fn read_u16_vec(data: &[u8], cur: &mut usize, n: usize) -> Result<Vec<u16>> {
    if *cur + n * 2 > data.len() {
        bail!("PAN Data EOF reading {n} u16 node indices");
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(LittleEndian::read_u16(&data[*cur..*cur + 2]));
        *cur += 2;
    }
    Ok(out)
}

fn read_u32_vec(data: &[u8], cur: &mut usize, n: usize) -> Result<Vec<u32>> {
    if *cur + n * 4 > data.len() {
        bail!("PAN Data EOF reading {n} u32 cumulative key ends");
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(LittleEndian::read_u32(&data[*cur..*cur + 4]));
        *cur += 4;
    }
    Ok(out)
}

fn read_f32_vec(data: &[u8], cur: &mut usize, n: usize) -> Result<Vec<f32>> {
    if *cur + n * 4 > data.len() {
        bail!("PAN Data EOF reading {n} f32 timestamps");
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(LittleEndian::read_f32(&data[*cur..*cur + 4]));
        *cur += 4;
    }
    Ok(out)
}

fn read_const_quats(data: &[u8], cur: &mut usize, node_ids: &[u16]) -> Result<Vec<(u16, Quat)>> {
    let mut out = Vec::with_capacity(node_ids.len());
    for &nid in node_ids {
        let q = read_f32_vec(data, cur, 4)?;
        out.push((nid, Quat::from_xyzw(q[0], q[1], q[2], q[3])));
    }
    Ok(out)
}

fn read_const_vec3s(data: &[u8], cur: &mut usize, node_ids: &[u16]) -> Result<Vec<(u16, Vec3)>> {
    let mut out = Vec::with_capacity(node_ids.len());
    for &nid in node_ids {
        let v = read_f32_vec(data, cur, 3)?;
        out.push((nid, Vec3::new(v[0], v[1], v[2])));
    }
    Ok(out)
}

fn read_packed_quats(data: &[u8], cur: &mut usize, count: usize) -> Result<Vec<Quat>> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if *cur + 6 > data.len() {
            bail!("PAN Data EOF reading packed quat");
        }
        let mut b = [0u8; 6];
        b.copy_from_slice(&data[*cur..*cur + 6]);
        *cur += 6;
        out.push(decode_packed_quat48(&b));
    }
    Ok(out)
}

fn read_f16_vec3s(data: &[u8], cur: &mut usize, count: usize) -> Result<Vec<Vec3>> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(read_vec3_f16(data, cur)?);
    }
    Ok(out)
}

fn read_vec3_f16(data: &[u8], cur: &mut usize) -> Result<Vec3> {
    if *cur + 6 > data.len() {
        bail!("PAN Data EOF reading f16 vec3");
    }
    let x = f16::from_bits(LittleEndian::read_u16(&data[*cur..*cur + 2])).to_f32();
    let y = f16::from_bits(LittleEndian::read_u16(&data[*cur + 2..*cur + 4])).to_f32();
    let z = f16::from_bits(LittleEndian::read_u16(&data[*cur + 4..*cur + 6])).to_f32();
    *cur += 6;
    Ok(Vec3::new(x, y, z))
}

fn slice_tracks<T: Clone>(
    node_ids: &[u16],
    ends: &[u32],
    times: &[f32],
    vals: &[T],
) -> Vec<PanTrack<T>> {
    let mut out = Vec::with_capacity(node_ids.len());
    let mut start = 0usize;
    for (&nid, &end_u32) in node_ids.iter().zip(ends.iter()) {
        let end = (end_u32 as usize).min(times.len()).min(vals.len());
        out.push(PanTrack {
            node_index: nid,
            times: times[start..end].to_vec(),
            values: vals[start..end].to_vec(),
        });
        start = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_quat48_roundtrip() {
        let q = Quat::from_euler(glam::EulerRot::XYZ, 0.35, -1.1, 0.72).normalize();
        let enc = encode_packed_quat48(q);
        let dec = decode_packed_quat48(&enc);
        // q and -q represent the same rotation
        let dot = q.dot(dec).abs();
        assert!(
            dot > 0.9999,
            "Quaternion decode accuracy too low: dot={dot}"
        );
    }
}
