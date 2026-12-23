use glam::Vec3;
use rayon::prelude::*;

pub const TILE_SIZE_M: f32 = 128.0;
pub const SNOW_CHROMA: f32 = 0.15;
pub const SNOW_TARGET_SRGB_MEAN: f32 = 0.86;

#[derive(Debug, Clone)]
pub struct TerrainTile {
    pub tile_x: i32,
    pub tile_y: i32,
    pub positions_cm: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

type TileBucket = ((i32, i32), Vec<[u32; 3]>);

/// Memory-lean parallel terrain tile baker (`f32` tiled buffers -> ~10x less RAM than Python `f64` workers).
/// Converts WRCG Z-up meter mesh + `tri_layer` (stripping `0x80` hole bits) into 128 m UE5 cm tiles.
pub fn bake_terrain_tiles(
    positions_m: &[[f32; 3]],
    triangles: &[[u32; 3]],
    tri_layers: &[u8],
    shift_m: [f32; 3],
) -> Vec<TerrainTile> {
    use std::collections::BTreeMap;

    // Partition non-hole triangles by 128 m tile key
    let mut buckets: BTreeMap<(i32, i32), Vec<[u32; 3]>> = BTreeMap::new();
    for (&tri, &layer) in triangles.iter().zip(tri_layers.iter()) {
        if (layer & 0x80) != 0 {
            continue;
        }
        let p0 = positions_m[tri[0] as usize];
        let p1 = positions_m[tri[1] as usize];
        let p2 = positions_m[tri[2] as usize];
        let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
        let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
        let tx = (cx / TILE_SIZE_M).floor() as i32;
        let ty = (cy / TILE_SIZE_M).floor() as i32;
        buckets.entry((tx, ty)).or_default().push(tri);
    }

    let bucket_vec: Vec<TileBucket> = buckets.into_iter().collect();

    // Bake each tile independently in parallel via Rayon
    bucket_vec
        .into_par_iter()
        .map(|((tx, ty), tris)| {
            let mut remap = std::collections::HashMap::<u32, u32>::new();
            let mut local_pos: Vec<[f32; 3]> = Vec::new();
            let mut accum_norm: Vec<Vec3> = Vec::new();
            let mut indices: Vec<u32> = Vec::with_capacity(tris.len() * 3);

            for tri in tris {
                let mut local_tri = [0u32; 3];
                for (k, &orig_v) in tri.iter().enumerate() {
                    let lv = *remap.entry(orig_v).or_insert_with(|| {
                        let idx = local_pos.len() as u32;
                        let p = positions_m[orig_v as usize];
                        // WRCG meters -> UE5 cm (Y negated)
                        local_pos.push([
                            (p[0] - shift_m[0]) * 100.0,
                            -(p[1] - shift_m[1]) * 100.0,
                            (p[2] - shift_m[2]) * 100.0,
                        ]);
                        accum_norm.push(Vec3::ZERO);
                        idx
                    });
                    local_tri[k] = lv;
                }
                // Flip winding because Y negation has det = -1
                let a = Vec3::from_array(local_pos[local_tri[0] as usize]);
                let b = Vec3::from_array(local_pos[local_tri[2] as usize]);
                let c = Vec3::from_array(local_pos[local_tri[1] as usize]);
                let fnrm = (b - a).cross(c - a);
                accum_norm[local_tri[0] as usize] += fnrm;
                accum_norm[local_tri[1] as usize] += fnrm;
                accum_norm[local_tri[2] as usize] += fnrm;
                indices.push(local_tri[0]);
                indices.push(local_tri[2]);
                indices.push(local_tri[1]);
            }

            let normals = accum_norm
                .into_iter()
                .map(|n| n.normalize_or(Vec3::Z).to_array())
                .collect();

            TerrainTile {
                tile_x: tx,
                tile_y: ty,
                positions_cm: local_pos,
                normals,
                indices,
            }
        })
        .collect()
}

/// Linear-light road albedo toning (port of `wr_fixes.py:_road_tone`).
pub fn tone_road_rgb(rgb: &mut [u8], road_albedo: f32) {
    if (road_albedo - 1.0).abs() < 1e-4 {
        return;
    }
    rgb.par_chunks_exact_mut(3).for_each(|px| {
        for c in px.iter_mut() {
            let srgb = f32::from(*c) / 255.0;
            let lin = srgb_to_linear(srgb) * road_albedo;
            *c = (linear_to_srgb(lin.clamp(0.0, 1.0)) * 255.0).round() as u8;
        }
    });
}

/// Snow texture blue-tint desaturation (port of `wr_fixes.py:snow_tone`:
/// chroma = 0.15, target mean sRGB = 0.86).
pub fn tone_snow_rgb(rgb: &mut [u8]) {
    if rgb.len() < 3 {
        return;
    }
    let pixel_count = rgb.len() / 3;
    let sum: f64 = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]))
        .sum();
    let mean = (sum / (pixel_count as f64 * 255.0)).max(1e-4) as f32;
    let gain = (SNOW_TARGET_SRGB_MEAN / mean).clamp(0.5, 1.5);

    rgb.par_chunks_exact_mut(3).for_each(|px| {
        let r = f32::from(px[0]) / 255.0;
        let g = f32::from(px[1]) / 255.0;
        let b = f32::from(px[2]) / 255.0;
        let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let nr = ((lum + (r - lum) * SNOW_CHROMA) * gain).clamp(0.0, 1.0);
        let ng = ((lum + (g - lum) * SNOW_CHROMA) * gain).clamp(0.0, 1.0);
        let nb = ((lum + (b - lum) * SNOW_CHROMA) * gain).clamp(0.0, 1.0);
        px[0] = (nr * 255.0).round() as u8;
        px[1] = (ng * 255.0).round() as u8;
        px[2] = (nb * 255.0).round() as u8;
    });
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}
