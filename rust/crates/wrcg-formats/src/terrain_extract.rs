//! Native pure-Rust WRC Generations `.PWS` terrain extractor producing heightfield,
//! multi-resolution terrain mesh `(positions, triangles, tri_layers)` preserving the `0x80` hole
//! mask, and 2 m occlusion heightfield with zero `.npy`/`.npz` disk staging.

use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use flate2::read::ZlibDecoder;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::gamefs::WrcgFs;
use crate::pkg::PkgCollection;
use crate::plm::PlmTerrainLayer;
use crate::ptx::{PtxFormat, decode_surface_rgba8, read_ptx};
use crate::values::resolve_data_uri;

/// Expected `.PWS` header magic at byte offset `30..32` (`0xABCD`).
pub const PWS_HDR_MAGIC: u16 = 0xABCD;
/// Vertices per side of a `.PWS` quadtree tile height grid (`65 x 65`).
pub const PWS_TILE_VERTS: usize = 65;
/// Samples per side of a `.PWS` quadtree tile splat/layer grid (`68 x 68`).
pub const PWS_SPLAT_DIM: usize = 68;
/// Decompressed size of a `.PWS` tile without BC1 albedo (`flag == 0`).
pub const PWS_TILE_SMALL_BYTES: usize = 47_805;
/// Decompressed size of a `.PWS` tile with `256 x 256` BC1 albedo (`flag == 1`).
pub const PWS_TILE_BIG_BYTES: usize = 80_573;
/// Samples per side of the global 2 m `.PWS` heightfield (`2049 x 2049` covering `4096 m`).
pub const PWS_HEIGHT_2M_DIM: usize = 2049;
/// Total nodes in a full depth-7 `.PWS` quadtree (`sum_{k=0..=7} 4^k`).
pub const PWS_QUADTREE_NODES: usize = 21_845;

/// Dimensions of a `.PWS` quadtree tile's BC1 macro albedo texture (`256 x 256`).
pub const PWS_COLOR_DIM: usize = 256;

const PWS_WORLD_MIN_M: f32 = -2048.0;
const PWS_WORLD_SIZE_M: f32 = 4096.0;
const PWS_HEIGHT_2M_CELL_M: f32 = 2.0;
const PWS_FINE_LEAF_SIZE_M: f32 = 32.0;
const PWS_FINE_LEAF_DIM: usize = 128;

/// Single node in a `.PWS` depth-7 quadtree directory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PwsNode {
    pub index: usize,
    pub level: u8,
    /// Minimum X coordinate in WRCG meters (`[-2048, +2048]`).
    pub x0_m: f32,
    /// Minimum Y coordinate in WRCG meters (`[-2048, +2048]`).
    pub y0_m: f32,
    /// Tile span in meters (`4096.0 / 2^level`).
    pub size_m: f32,
    /// File byte offset of the zlib-compressed tile stream.
    pub offset: u64,
    /// Compressed byte size (`0` when this node has no tile payload).
    pub compressed_size: u32,
}

/// Native baked vegetation instance decoded from `.PWS` Section D (`off_meta` large trees)
/// or `.PWS` tile trailers (shrubs, bushes, grass, and wildflowers).
#[derive(Debug, Clone, Copy)]
pub struct PwsVegetationInstance {
    /// Index matching [`crate::plm::PlmVegetationType::index`] (`GenericInstanceComponent::Index`).
    pub type_index: u8,
    /// True for `.PWS` Section D large trees (`Bignay`, `Oak_2`, `Conifer`, `Douglas`, `Hazel`,
    /// `spreadmaple`); false for tile-trailer shrubs/grass/flowers.
    pub is_section_d_tree: bool,
    pub x_m: f32,
    pub y_m: f32,
    pub z_m: f32,
    pub yaw_deg: f32,
    pub scale: f32,
}

/// Decompressed `.PWS` quadtree terrain tile.
#[derive(Debug, Clone)]
pub struct PwsTile {
    pub node: PwsNode,
    pub has_color_bc1: bool,
    /// `65 * 65` heights in WRCG meters (row 0 = `y0_m + size_m`, row 64 = `y0_m`).
    pub heights: Vec<f32>,
    /// `68 * 68` `[layer0, layer1, weight]` splat triples (`layer0 & 0x80 != 0` marks a terrain hole).
    pub splat: Vec<[u8; 3]>,
    /// Optional `256 x 256` BC1 color texture (`32,768` bytes).
    pub color_bc1: Option<Vec<u8>>,
    /// Decoded 31-byte `SoA` tile-trailer vegetation instances (shrubs, grass, wildflowers).
    pub vegetation: Vec<PwsVegetationInstance>,
}

/// Parsed `.PWS` header, global 2 m occlusion heightfield, and quadtree directory.
#[derive(Debug, Clone)]
pub struct PwsTerrainFile {
    pub version: u16,
    pub world_min_xy_m: [f32; 2],
    pub world_size_m: f32,
    pub height_2m_width: usize,
    pub height_2m_height: usize,
    /// `2049 * 2049` global 2 m heightfield in WRCG meters (`row = 0` at `y = -2048`, `row = 2048` at `y = +2048`).
    pub heights_2m: Vec<f32>,
    pub nodes: Vec<PwsNode>,
}

impl PwsTerrainFile {
    /// Bilinearly sample the 2 m heightfield at WRCG `(x_m, y_m)`.
    #[must_use]
    pub fn sample_height_2m(&self, x_m: f32, y_m: f32) -> f32 {
        sample_grid_bilinear(
            &self.heights_2m,
            self.height_2m_width,
            self.height_2m_height,
            self.world_min_xy_m,
            PWS_HEIGHT_2M_CELL_M,
            x_m,
            y_m,
        )
    }

    /// Return all populated quadtree nodes (`compressed_size > 0`).
    #[must_use]
    pub fn populated_nodes(&self) -> Vec<PwsNode> {
        self.nodes
            .iter()
            .copied()
            .filter(|n| n.compressed_size > 0)
            .collect()
    }
}

/// Retained `.PWS` quadtree tile `256 x 256` BC1 macro albedo payload (`row 0 = y0_m`, Y-ascending).
#[derive(Debug, Clone)]
pub struct PwsColorTile {
    pub node: PwsNode,
    /// Compressed `256 x 256` BC1 payload (`32,768` bytes).
    pub color_bc1: Vec<u8>,
}

/// Retained `.PWS` quadtree tile `68 x 68` terrain splat payload (`[layer0, layer1, weight]`,
/// 2-texel border around inner `64 x 64`, `row 2 = y0_m + size_m`, Y-descending).
#[derive(Debug, Clone)]
pub struct PwsSplatTile {
    pub node: PwsNode,
    pub splat: Vec<[u8; 3]>,
}

/// Retained `.PWS` fine quadtree tile height grid (`65 x 65` heights, `row 0 = y0_m + size_m`,
/// `row 64 = y0_m`, matching [`PwsTile::heights`]). At depth 7 (`size_m = 32 m`), cell spacing
/// is exact `0.5 m`.
#[derive(Debug, Clone)]
pub struct PwsFineHeightTile {
    pub node: PwsNode,
    /// `65 * 65` heights in WRCG meters (`4,225` `f32`).
    pub heights: Vec<f32>,
}

/// Compact O(1) spatial index over retained `.PWS` fine (`level >= 6`) height tiles covering
/// `[-2048, +2048]` at `32 m` leaf granularity. `Default::default()` is empty with zero heap
/// allocation.
#[derive(Debug, Clone, Default)]
pub struct PwsFineHeightMap {
    tiles: Vec<PwsFineHeightTile>,
    leaf_lookup: Vec<u32>,
}

impl PwsFineHeightMap {
    /// Build an O(1) lookup map from fine height tiles. Finer quadtree levels overwrite coarser
    /// overlapping parents, and unreferenced tiles are pruned.
    #[must_use]
    pub fn from_tiles(mut tiles: Vec<PwsFineHeightTile>) -> Self {
        tiles.retain(|t| {
            t.heights.len() >= PWS_TILE_VERTS * PWS_TILE_VERTS
                && t.node.size_m.is_finite()
                && t.node.size_m > 1e-4
                && t.node.x0_m.is_finite()
                && t.node.y0_m.is_finite()
        });
        if tiles.is_empty() {
            return Self::default();
        }
        tiles.sort_by_key(|t| (t.node.level, t.node.index));
        let mut raw_lookup = vec![u32::MAX; PWS_FINE_LEAF_DIM * PWS_FINE_LEAF_DIM];
        let mut used = vec![false; tiles.len()];
        for (idx, tile) in tiles.iter().enumerate() {
            let lx0 = (((tile.node.x0_m - PWS_WORLD_MIN_M) / PWS_FINE_LEAF_SIZE_M)
                .round()
                .max(0.0) as usize)
                .min(PWS_FINE_LEAF_DIM);
            let lx1 = (((tile.node.x0_m + tile.node.size_m - PWS_WORLD_MIN_M)
                / PWS_FINE_LEAF_SIZE_M)
                .round()
                .max(0.0) as usize)
                .min(PWS_FINE_LEAF_DIM);
            let ly0 = (((tile.node.y0_m - PWS_WORLD_MIN_M) / PWS_FINE_LEAF_SIZE_M)
                .round()
                .max(0.0) as usize)
                .min(PWS_FINE_LEAF_DIM);
            let ly1 = (((tile.node.y0_m + tile.node.size_m - PWS_WORLD_MIN_M)
                / PWS_FINE_LEAF_SIZE_M)
                .round()
                .max(0.0) as usize)
                .min(PWS_FINE_LEAF_DIM);
            for ly in ly0..ly1 {
                for lx in lx0..lx1 {
                    raw_lookup[ly * PWS_FINE_LEAF_DIM + lx] = idx as u32;
                }
            }
        }
        for &idx in &raw_lookup {
            if idx != u32::MAX {
                used[idx as usize] = true;
            }
        }
        let mut remap = vec![u32::MAX; tiles.len()];
        let mut kept = Vec::new();
        for (i, tile) in tiles.into_iter().enumerate() {
            if used[i] {
                remap[i] = kept.len() as u32;
                kept.push(tile);
            }
        }
        if kept.is_empty() {
            return Self::default();
        }
        for slot in &mut raw_lookup {
            if *slot != u32::MAX {
                *slot = remap[*slot as usize];
            }
        }
        Self {
            tiles: kept,
            leaf_lookup: raw_lookup,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    /// Bilinearly sample exact fine (`0.5 m` at level 7) height in WRCG meters at `(wx, wy)`.
    /// Returns `None` when outside the populated fine-tile coverage.
    #[must_use]
    pub fn sample_height_05m(&self, wx: f32, wy: f32) -> Option<f32> {
        if self.leaf_lookup.is_empty() || !wx.is_finite() || !wy.is_finite() {
            return None;
        }
        let fx = (wx - PWS_WORLD_MIN_M) / PWS_FINE_LEAF_SIZE_M;
        let fy = (wy - PWS_WORLD_MIN_M) / PWS_FINE_LEAF_SIZE_M;
        if fx < -1e-4 || fy < -1e-4 {
            return None;
        }
        let max_world = PWS_WORLD_MIN_M + PWS_WORLD_SIZE_M;
        let lx = if wx > max_world + 1e-4 {
            return None;
        } else {
            (fx.max(0.0).floor() as usize).min(PWS_FINE_LEAF_DIM - 1)
        };
        let ly = if wy > max_world + 1e-4 {
            return None;
        } else {
            (fy.max(0.0).floor() as usize).min(PWS_FINE_LEAF_DIM - 1)
        };
        let idx = self.leaf_lookup[ly * PWS_FINE_LEAF_DIM + lx];
        if idx == u32::MAX {
            return None;
        }
        let tile = &self.tiles[idx as usize];
        let inv_size = 1.0 / tile.node.size_m;
        let tx = ((wx - tile.node.x0_m) * inv_size).clamp(0.0, 1.0);
        let ty = ((wy - tile.node.y0_m) * inv_size).clamp(0.0, 1.0);
        let max_i = (PWS_TILE_VERTS - 1) as f32;
        let gx = tx * max_i;
        // Row 0 of `tile.heights` is `y0_m + size_m`, row 64 is `y0_m`.
        let gy = (1.0 - ty) * max_i;
        let ix0 = (gx.floor() as usize).min(PWS_TILE_VERTS - 2);
        let iy0 = (gy.floor() as usize).min(PWS_TILE_VERTS - 2);
        let wx_t = gx - ix0 as f32;
        let wy_t = gy - iy0 as f32;

        let h00 = tile.heights[iy0 * PWS_TILE_VERTS + ix0];
        let h10 = tile.heights[iy0 * PWS_TILE_VERTS + ix0 + 1];
        let h01 = tile.heights[(iy0 + 1) * PWS_TILE_VERTS + ix0];
        let h11 = tile.heights[(iy0 + 1) * PWS_TILE_VERTS + ix0 + 1];
        let h0 = h00 + (h10 - h00) * wx_t;
        let h1 = h01 + (h11 - h01) * wx_t;
        Some(h0 + (h1 - h0) * wy_t)
    }
}

/// Maximum prefiltered base dimension (texels per detail repeat) kept for terrain layer
/// textures. Baked terrain tiles never exceed 32 px/m, so a `3 m` detail repeat needs at most
/// ~96 output texels; keeping a 256 px base (plus mips) stays alias-free with 1/64 the memory.
const TERRAIN_DETAIL_BASE_DIM: u32 = 256;

/// Pre-decoded terrain layer detail texture (RGBA8 sRGB) used for splat-blended micro-detail
/// compositing inside [`ExtractedTerrain::bake_tile_albedo_rgba`].
#[derive(Debug, Clone)]
pub struct DecodedTerrainLayerTexture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// Mean RGB color (`0.0..=1.0`) for high-pass detail modulation against `.PWS` macro albedo.
    pub mean_rgb: [f32; 3],
    /// Retained per-layer `.PLM` `TerrainLayerComponent::Color` swatch RGB (`0.0..=1.0`).
    /// KT Engine stores an absolute preview/swatch color here rather than a `0.502`-centered
    /// multiplier, so it is not multiplied into sampled `.PTX` diffuse colors.
    pub tint_rgb: [f32; 3],
    /// Box-filtered mip pyramid (`mips[0] == rgba`, each level halves dimensions down to `1x1`).
    mips: Vec<Vec<u8>>,
    /// True for distinct hard-surface/contrasting splat layers (tarmac, concrete, riverbed, rock)
    /// whose true texture hue must be preserved when fine `.PWS` `color_bc1` tiles are absent.
    is_hard_surface: bool,
}

impl DecodedTerrainLayerTexture {
    /// Construct a [`DecodedTerrainLayerTexture`] from decoded RGBA8 pixels, prefiltering the
    /// base to `<= 256 px` and building a full box-filtered mip chain for alias-free sampling.
    #[must_use]
    pub fn from_rgba(width: u32, height: u32, rgba: Vec<u8>, tint_rgb: [f32; 3]) -> Self {
        let (mut w, mut h) = (width.max(1), height.max(1));
        let mut base = rgba;
        while (w > TERRAIN_DETAIL_BASE_DIM || h > TERRAIN_DETAIL_BASE_DIM) && (w > 1 || h > 1) {
            let (nw, nh, next) = downsample_rgba_half(&base, w, h);
            base = next;
            w = nw;
            h = nh;
        }
        // Keep the capped base as level 0 and build the remaining mip pyramid from it.
        let base_w = w;
        let base_h = h;
        let mut mips = vec![base];
        while w > 1 || h > 1 {
            let last = &mips[mips.len() - 1];
            let (nw, nh, next) = downsample_rgba_half(last, w, h);
            mips.push(next);
            w = nw;
            h = nh;
        }
        let mut sum = [0.0f64; 3];
        let count = (mips[0].len() / 4).max(1);
        for px in mips[0].as_chunks::<4>().0 {
            sum[0] += f64::from(px[0]) / 255.0;
            sum[1] += f64::from(px[1]) / 255.0;
            sum[2] += f64::from(px[2]) / 255.0;
        }
        let inv = 1.0 / count as f64;
        Self {
            width: base_w,
            height: base_h,
            rgba: mips[0].clone(),
            mean_rgb: [
                (sum[0] * inv).max(0.05) as f32,
                (sum[1] * inv).max(0.05) as f32,
                (sum[2] * inv).max(0.05) as f32,
            ],
            tint_rgb,
            mips,
            is_hard_surface: false,
        }
    }

    #[cfg(test)]
    fn with_hard_surface(mut self, is_hard_surface: bool) -> Self {
        self.is_hard_surface = is_hard_surface;
        self
    }

    /// Select the box-filtered mip level for `px_per_m` output pixels over a `repeat_m` meter
    /// detail repeat. Biased 0.5 levels toward sharper mips (1.4-2.8x oversampled) to preserve
    /// legacy grass/gravel micro-detail crispness without point-sampling aliasing.
    fn mip_level(&self, px_per_m: f32, repeat_m: f32) -> (usize, usize, &[u8]) {
        let target = (repeat_m * px_per_m).max(1.0);
        let base = self.width.max(1) as f32;
        let lvl = ((base / target).max(1.0).log2() - 0.5)
            .max(0.0)
            .floor()
            .clamp(0.0, self.mips.len().saturating_sub(1) as f32) as usize;
        let w = (self.width as usize >> lvl).max(1);
        let h = (self.height as usize >> lvl).max(1);
        let level = lvl.min(self.mips.len() - 1);
        (w, h, &self.mips[level])
    }
}

fn downsample_rgba_half(rgba: &[u8], w: u32, h: u32) -> (u32, u32, Vec<u8>) {
    let (wu, hu) = (w as usize, h as usize);
    let nw = (wu / 2).max(1);
    let nh = (hu / 2).max(1);
    let mut out = vec![255u8; nw * nh * 4];
    for y in 0..nh {
        let y0 = (y * 2).min(hu - 1);
        let y1 = (y * 2 + 1).min(hu - 1);
        for x in 0..nw {
            let x0 = (x * 2).min(wu - 1);
            let x1 = (x * 2 + 1).min(wu - 1);
            let p00 = (y0 * wu + x0) * 4;
            let p10 = (y0 * wu + x1) * 4;
            let p01 = (y1 * wu + x0) * 4;
            let p11 = (y1 * wu + x1) * 4;
            let dst = (y * nw + x) * 4;
            for c in 0..4 {
                let sum = u16::from(rgba[p00 + c])
                    + u16::from(rgba[p10 + c])
                    + u16::from(rgba[p01 + c])
                    + u16::from(rgba[p11 + c]);
                out[dst + c] = ((sum + 2) / 4) as u8;
            }
        }
    }
    (nw as u32, nh as u32, out)
}

/// Decode all available `.PLM` [`PlmTerrainLayer`] diffuse `.PTX` textures in parallel for
/// splat-blended per-tile terrain albedo baking.
#[must_use]
pub fn load_terrain_layer_textures(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    layers: &[PlmTerrainLayer],
) -> BTreeMap<u8, DecodedTerrainLayerTexture> {
    load_terrain_layer_maps(fs, pkgs, layers, false)
}

/// Decode all available `.PLM` [`PlmTerrainLayer`] normal `.PTX` textures in parallel for
/// splat-blended per-tile terrain normal & Linear ORM `_L` baking.
#[must_use]
pub fn load_terrain_layer_normal_textures(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    layers: &[PlmTerrainLayer],
) -> BTreeMap<u8, DecodedTerrainLayerTexture> {
    load_terrain_layer_maps(fs, pkgs, layers, true)
}

const HARD_SURFACE_LAYER_TOKENS: &[&str] = &[
    "TARMAC",
    "ASPHALT",
    "CONCRETE",
    "PAVING",
    "COBBLE",
    "RIVER_BED",
    "RIVERBED",
];

fn is_hard_surface_layer(layer: &PlmTerrainLayer) -> bool {
    let matches = |text: &str| {
        let upper = text.to_ascii_uppercase();
        HARD_SURFACE_LAYER_TOKENS
            .iter()
            .any(|tok| upper.contains(tok))
    };
    if matches(&layer.name) {
        return true;
    }
    layer
        .diffuse_map
        .as_deref()
        .and_then(|uri| Path::new(uri).file_stem().and_then(|s| s.to_str()))
        .is_some_and(matches)
}

fn load_terrain_layer_maps(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    layers: &[PlmTerrainLayer],
    use_normal: bool,
) -> BTreeMap<u8, DecodedTerrainLayerTexture> {
    let raw_items: Vec<(u8, [f32; 3], bool, Vec<u8>)> = layers
        .iter()
        .filter_map(|layer| {
            let raw_uri = if use_normal {
                layer.normal_map.as_deref()?
            } else {
                layer.diffuse_map.as_deref()?
            };
            let vpath = resolve_data_uri(raw_uri).to_ascii_uppercase();
            let bytes = fs.read_bytes_with_pkg(&vpath, pkgs).ok()?;
            Some((
                layer.index,
                [layer.tint_rgba[0], layer.tint_rgba[1], layer.tint_rgba[2]],
                !use_normal && is_hard_surface_layer(layer),
                bytes,
            ))
        })
        .collect();

    raw_items
        .par_iter()
        .filter_map(|(idx, tint, hard_surface, raw)| {
            let ptx = read_ptx(raw).ok()?;
            let m0 = ptx.mips.first()?;
            let rgba = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data).ok()?;
            let mut tex = DecodedTerrainLayerTexture::from_rgba(m0.width, m0.height, rgba, *tint);
            tex.is_hard_surface = *hard_surface;
            Some((*idx, tex))
        })
        .collect()
}

/// Native pure-Rust extracted terrain ready for ACR 0.7 terrain tiling, SVT baking,
/// and groundcover EDT (zero `.npy`/`.npz` disk staging required).
#[derive(Debug, Clone)]
pub struct ExtractedTerrain {
    pub level: String,
    pub pws_path: String,
    /// Origin `(min_x_m, min_y_m)` of `heights_2m` (typically `[-2048.0, -2048.0]`).
    pub origin_xy_m: [f32; 2],
    /// Grid spacing of `heights_2m` in meters (`2.0`).
    pub height_2m_cell_m: f32,
    pub height_2m_width: usize,
    pub height_2m_height: usize,
    /// `height_2m_width * height_2m_height` 2 m occlusion heightfield (`row = 0` at `min_y_m`).
    pub heights_2m: Vec<f32>,
    /// Mesh vertex positions `(x, y, z)` in WRCG meters (Z-up, right-handed).
    pub positions: Vec<[f32; 3]>,
    /// Triangle vertex indices.
    pub triangles: Vec<[u32; 3]>,
    /// Per-triangle terrain material layer index (bit `0x80` preserved for tunnel/portal holes).
    pub tri_layers: Vec<u8>,
    /// Active mesh window `(min_x_m, min_y_m, size_m)` covered by `positions`/`triangles`.
    pub mesh_window_m: [f32; 3],
    /// Cell spacing in meters of the extracted terrain mesh.
    pub mesh_cell_m: f32,
    /// Number of `.PWS` quadtree tiles decoded into the composite.
    pub decoded_tile_count: usize,
    /// Retained `.PWS` BC1 macro color tiles covering the active window (sorted coarse-to-fine).
    pub macro_color_tiles: Vec<PwsColorTile>,
    /// Retained `.PWS` `68 x 68` splat tiles covering the active window (sorted coarse-to-fine).
    pub splat_tiles: Vec<PwsSplatTile>,
    /// Retained `.PWS` fine height tiles (`level >= 6`, `0.5 m` cell spacing at depth 7) indexed
    /// for O(1) bilinear queries via [`Self::sample_height_05m`].
    pub fine_tiles_05m: PwsFineHeightMap,
    /// Native `.PWS` Section D large trees (`Bignay`, `Oak_2`, `Conifer`, `Douglas`, `Hazel`,
    /// `spreadmaple`) across the full 4 km terrain domain.
    pub vegetation_trees: Vec<PwsVegetationInstance>,
    /// Native `.PWS` tile-trailer shrubs, bushes, grass, and wildflowers inside the active window.
    pub vegetation_ground: Vec<PwsVegetationInstance>,
}

/// Controls whether [`ExtractedTerrain::bake_tile_normal_and_orm_rgba_with_mode`] allocates and
/// evaluates per-pixel micro-AO/roughness (`ORM`) alongside tangent-space normals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrmBakeMode {
    Emit,
    Skip,
}

impl ExtractedTerrain {
    /// Bilinearly sample the 2 m occlusion heightfield at WRCG `(x_m, y_m)`.
    #[must_use]
    pub fn sample_height_2m(&self, x_m: f32, y_m: f32) -> f32 {
        sample_grid_bilinear(
            &self.heights_2m,
            self.height_2m_width,
            self.height_2m_height,
            self.origin_xy_m,
            self.height_2m_cell_m,
            x_m,
            y_m,
        )
    }

    /// Bilinearly sample the retained fine (`0.5 m` at depth 7) `.PWS` height tile at WRCG
    /// `(wx, wy)`, or `None` outside fine-tile coverage.
    #[must_use]
    pub fn sample_height_05m(&self, wx: f32, wy: f32) -> Option<f32> {
        self.fine_tiles_05m.sample_height_05m(wx, wy)
    }

    /// True when at least one fine (`level >= 6`) `.PWS` height tile is retained.
    #[must_use]
    pub fn has_fine_heights_05m(&self) -> bool {
        !self.fine_tiles_05m.is_empty()
    }

    /// Count triangles marked with the `0x80` terrain hole mask (tunnel/portal openings).
    #[must_use]
    pub fn hole_triangle_count(&self) -> usize {
        self.tri_layers.iter().filter(|&&l| (l & 0x80) != 0).count()
    }

    /// True if at least one retained `.PWS` macro `color_bc1` tile overlaps `bounds_m`
    /// (`[min_x_m, min_y_m, size_m]`).
    #[must_use]
    pub fn has_macro_color_for_bounds(&self, bounds_m: [f32; 3]) -> bool {
        let [x0, y0, size] = bounds_m;
        self.macro_color_tiles.iter().any(|t| {
            t.node.x0_m < x0 + size
                && t.node.x0_m + t.node.size_m > x0
                && t.node.y0_m < y0 + size
                && t.node.y0_m + t.node.size_m > y0
        })
    }

    /// Bake a `dim x dim` RGBA8 sRGB albedo image covering WRCG square bounds
    /// `bounds_m = [min_x_m, min_y_m, size_m]` (e.g. a `128 m x 128 m` terrain tile), combining
    /// the `.PWS` `color_bc1` macro map with optional splat-blended `.PLM` detail textures.
    ///
    /// **UV / Pixel Coordinate Contract** (matches UE5 `Texture2D` directly with zero flips):
    /// - Pixel column `px` in `0..dim` corresponds to `u = (px + 0.5) / dim` -> `wrcg_x = min_x_m + u * size_m`.
    /// - Pixel row `py` in `0..dim` corresponds to `v = (py + 0.5) / dim` -> `wrcg_y = min_y_m + v * size_m`.
    ///   Terrain mesh vertices at `(wrcg_x, wrcg_y)` should therefore use
    ///   `uv0 = [(wrcg_x - min_x_m) / size_m, (wrcg_y - min_y_m) / size_m]`.
    #[must_use]
    pub fn bake_tile_albedo_rgba(
        &self,
        bounds_m: [f32; 3],
        dim: u32,
        layer_textures: &BTreeMap<u8, DecodedTerrainLayerTexture>,
        detail_repeat_m: f32,
    ) -> Vec<u8> {
        let dim_usize = dim.max(1) as usize;
        let [min_x_m, min_y_m, size_m] = bounds_m;
        let repeat_m = if detail_repeat_m.is_finite() && detail_repeat_m > 0.25 {
            detail_repeat_m
        } else {
            8.0
        };

        // Composite overlapping `.PWS` macro `color_bc1` tiles into a native 256x256 RGB patch.
        let (macro_rgb, macro_valid, macro_level) =
            composite_macro_rgb_patch(&self.macro_color_tiles, bounds_m);
        let splat_field = if layer_textures.is_empty() {
            SplatField::empty()
        } else {
            SplatField::build(&self.splat_tiles, bounds_m)
        };

        let mut out = vec![255u8; dim_usize * dim_usize * 4];
        let inv_dim = 1.0 / dim_usize as f32;
        let px_per_m = dim_usize as f32 / size_m.max(1e-3);
        for py in 0..dim_usize {
            let v = (py as f32 + 0.5) * inv_dim;
            let wy = min_y_m + v * size_m;
            for px in 0..dim_usize {
                let u = (px as f32 + 0.5) * inv_dim;
                let wx = min_x_m + u * size_m;

                let macro_sample =
                    sample_patch_rgb_bilinear(&macro_rgb, &macro_valid, &macro_level, u, v);
                let detail_sample = splat_field.sample_taps(u, v, wx, wy).and_then(|taps| {
                    sample_splat_detail_taps(
                        taps,
                        layer_textures,
                        &DetailSample {
                            wx,
                            wy,
                            repeat_m,
                            px_per_m,
                        },
                    )
                });

                let rgb = blend_macro_and_detail(macro_sample, detail_sample);
                let base = (py * dim_usize + px) * 4;
                out[base] = (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                out[base + 1] = (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                out[base + 2] = (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                out[base + 3] = 255;
            }
        }
        out
    }

    /// Bake matching `dim x dim` RGBA8 tangent-space **Normal** (`[Nx, Ny, Nz, 255]`, `BC5_UNORM`-ready
    /// centered at `(128, 128, 255)`) and **Linear ORM `_L`** (`[AO, Roughness, Metallic=0, 255]`)
    /// images for WRCG square tile bounds `bounds_m = [min_x_m, min_y_m, size_m]`, using the exact
    /// same `[0, 1]` UV coordinate contract as [`Self::bake_tile_albedo_rgba`].
    #[must_use]
    pub fn bake_tile_normal_and_orm_rgba(
        &self,
        bounds_m: [f32; 3],
        dim: u32,
        layer_normals: &BTreeMap<u8, DecodedTerrainLayerTexture>,
        layers: &[PlmTerrainLayer],
        detail_repeat_m: f32,
    ) -> (Vec<u8>, Vec<u8>) {
        self.bake_tile_normal_and_orm_rgba_with_mode(
            bounds_m,
            dim,
            layer_normals,
            layers,
            detail_repeat_m,
            OrmBakeMode::Emit,
        )
    }

    /// Variant of [`Self::bake_tile_normal_and_orm_rgba`] allowing callers that discard `_orm_rgba`
    /// (far tiles and `M_ServiceParkTerrain` tiles) to skip allocation and per-pixel ORM math.
    #[must_use]
    pub fn bake_tile_normal_and_orm_rgba_with_mode(
        &self,
        bounds_m: [f32; 3],
        dim: u32,
        layer_normals: &BTreeMap<u8, DecodedTerrainLayerTexture>,
        layers: &[PlmTerrainLayer],
        detail_repeat_m: f32,
        orm_mode: OrmBakeMode,
    ) -> (Vec<u8>, Vec<u8>) {
        let dim_usize = dim.max(1) as usize;
        let [min_x_m, min_y_m, size_m] = bounds_m;
        let repeat_m = if detail_repeat_m.is_finite() && detail_repeat_m > 0.25 {
            detail_repeat_m
        } else {
            8.0
        };
        let emit_orm = orm_mode == OrmBakeMode::Emit;

        let mut roughness_by_layer = [0.92f32; 128];
        if emit_orm {
            for layer in layers {
                let idx = (layer.index & 0x7F) as usize;
                roughness_by_layer[idx] = layer.roughness.clamp(0.50, 0.99);
            }
        }

        let splat_field = SplatField::build(&self.splat_tiles, bounds_m);
        let mut normal_rgba = vec![255u8; dim_usize * dim_usize * 4];
        let mut orm_rgba = if emit_orm {
            vec![255u8; dim_usize * dim_usize * 4]
        } else {
            Vec::new()
        };
        let inv_dim = 1.0 / dim_usize as f32;
        let px_per_m = dim_usize as f32 / size_m.max(1e-3);

        for py in 0..dim_usize {
            let v = (py as f32 + 0.5) * inv_dim;
            let wy = min_y_m + v * size_m;
            for px in 0..dim_usize {
                let u = (px as f32 + 0.5) * inv_dim;
                let wx = min_x_m + u * size_m;

                let (nx, ny, nz, base_rough) =
                    if let Some(taps) = splat_field.sample_taps(u, v, wx, wy) {
                        let (nx, ny, nz) = sample_splat_normal_taps(
                            taps,
                            layer_normals,
                            &DetailSample {
                                wx,
                                wy,
                                repeat_m,
                                px_per_m,
                            },
                        );
                        let base_rough = if emit_orm {
                            taps.iter().fold(0.0f32, |acc, t| {
                                let r0 = roughness_by_layer[t.l0 as usize];
                                let r1 = roughness_by_layer[t.l1 as usize];
                                acc + t.corner_w * (r0 * t.w0 + r1 * (1.0 - t.w0))
                            })
                        } else {
                            0.92
                        };
                        (nx, ny, nz, base_rough)
                    } else {
                        (0.0, 0.0, 1.0, 0.92)
                    };

                let base = (py * dim_usize + px) * 4;
                normal_rgba[base] = ((nx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                normal_rgba[base + 1] = ((ny * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                normal_rgba[base + 2] = ((nz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                normal_rgba[base + 3] = 255;

                if emit_orm {
                    // Subtle micro-AO & roughness modulation from normal steepness (1.0 - nz).
                    let micro_relief = (1.0 - nz).clamp(0.0, 0.35);
                    let ao = (0.94 - micro_relief * 0.65).clamp(0.65, 1.0);
                    let rough = (base_rough - micro_relief * 0.12).clamp(0.45, 0.99);
                    orm_rgba[base] = (ao * 255.0).round() as u8;
                    orm_rgba[base + 1] = (rough * 255.0).round() as u8;
                    orm_rgba[base + 2] = 0; // Terrain is dielectric (metallic = 0)
                    orm_rgba[base + 3] = 255;
                }
            }
        }
        (normal_rgba, orm_rgba)
    }
}

/// Locate a level's `.PWS` terrain file in `cache_root` or `install_root`
/// (`WIN32/LEVELS/<LEVEL>/TILE_X00/TILE_X00_Y00/<LEVEL>.PWS`, case-insensitive on directory/file names).
#[must_use]
pub fn find_pws_path(fs: &WrcgFs, level: &str) -> Option<PathBuf> {
    let target_level = level.trim();
    if target_level.is_empty() {
        return None;
    }
    let rel = format!("WIN32/LEVELS/{target_level}/TILE_X00/TILE_X00_Y00/{target_level}.PWS");
    if let Some(p) = fs.resolve(&rel) {
        return Some(p);
    }

    // Fallback case-insensitive directory scan for mixed-case folders (e.g. `GB_WalesGB`).
    for root in [&fs.cache_root, &fs.install_root] {
        let levels_dir = root.join("WIN32").join("LEVELS");
        let Ok(entries) = fs::read_dir(&levels_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let dir = entry.path();
            if dir.is_dir()
                && dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case(target_level))
            {
                let tile_dir = dir.join("TILE_X00").join("TILE_X00_Y00");
                if let Ok(files) = fs::read_dir(&tile_dir) {
                    for f in files.flatten() {
                        let fp = f.path();
                        if fp.is_file()
                            && fp
                                .extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("pws"))
                        {
                            return Some(fp);
                        }
                    }
                }
            }
        }
    }
    None
}

/// Read `.PWS` header, global `2049 x 2049` 2 m heightfield, and `21,845`-node quadtree directory.
pub fn read_pws_header_and_heights(path: &Path) -> Result<PwsTerrainFile> {
    let mut file = File::open(path)
        .with_context(|| format!("Failed to open PWS terrain file {}", path.display()))?;
    let file_len = file.metadata()?.len();

    let mut hdr = [0u8; 32];
    file.read_exact(&mut hdr)
        .with_context(|| format!("Truncated PWS header in {}", path.display()))?;
    let version = LittleEndian::read_u16(&hdr[0..2]);
    let magic = LittleEndian::read_u16(&hdr[30..32]);
    if magic != PWS_HDR_MAGIC {
        bail!(
            "Invalid PWS header magic 0x{magic:04X} in {} (expected 0x{PWS_HDR_MAGIC:04X})",
            path.display()
        );
    }

    let off_normal = u64::from(LittleEndian::read_u32(&hdr[10..14]));
    let off_h2m = u64::from(LittleEndian::read_u32(&hdr[14..18]));
    let off_quadtree = u64::from(LittleEndian::read_u32(&hdr[18..22]));
    let off_meta = u64::from(LittleEndian::read_u32(&hdr[26..30]));

    let h2m_bytes_len = PWS_HEIGHT_2M_DIM * PWS_HEIGHT_2M_DIM * 4;
    if off_h2m + h2m_bytes_len as u64 > file_len || off_meta < off_h2m + h2m_bytes_len as u64 {
        bail!("Truncated PWS 2 m heightfield in {}", path.display());
    }

    file.seek(SeekFrom::Start(off_h2m))?;
    let mut raw_h2m = vec![0u8; h2m_bytes_len];
    file.read_exact(&mut raw_h2m)?;

    // `.PWS` stores `heights_2m` directly in Y-ascending row-major order:
    // `row = 0` is `y = -2048.0 m`, `row = 2048` is `y = +2048.0 m`.
    let heights_2m: Vec<f32> = raw_h2m
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();

    if off_normal <= off_quadtree || off_normal > file_len {
        bail!("Invalid PWS quadtree directory range in {}", path.display());
    }
    let qt_len = usize::try_from(off_normal - off_quadtree)
        .map_err(|_| anyhow::anyhow!("PWS quadtree table size overflows usize"))?;
    file.seek(SeekFrom::Start(off_quadtree))?;
    let mut qt_raw = vec![0u8; qt_len];
    file.read_exact(&mut qt_raw)?;

    let nodes = parse_pws_quadtree(&qt_raw, off_quadtree)?;

    Ok(PwsTerrainFile {
        version,
        world_min_xy_m: [PWS_WORLD_MIN_M, PWS_WORLD_MIN_M],
        world_size_m: PWS_WORLD_SIZE_M,
        height_2m_width: PWS_HEIGHT_2M_DIM,
        height_2m_height: PWS_HEIGHT_2M_DIM,
        heights_2m,
        nodes,
    })
}

fn parse_pws_quadtree(qt_raw: &[u8], tiles_end_offset: u64) -> Result<Vec<PwsNode>> {
    if qt_raw.len() < 4 + PWS_QUADTREE_NODES * 8 {
        bail!("Truncated PWS quadtree table ({} bytes)", qt_raw.len());
    }
    let n_nodes = LittleEndian::read_u32(&qt_raw[0..4]) as usize;
    if n_nodes != PWS_QUADTREE_NODES {
        bail!("Unsupported PWS quadtree node count {n_nodes} (expected {PWS_QUADTREE_NODES})");
    }

    let mut raw_pairs = Vec::with_capacity(n_nodes);
    for chunk in qt_raw[4..4 + n_nodes * 8].as_chunks::<8>().0 {
        let off = LittleEndian::read_u32(&chunk[0..4]);
        let csz = LittleEndian::read_u32(&chunk[4..8]);
        let valid_csz =
            if csz > 0 && off >= 32 && u64::from(off) + u64::from(csz) <= tiles_end_offset {
                csz
            } else {
                0
            };
        raw_pairs.push((u64::from(off), valid_csz));
    }

    let mut nodes = Vec::with_capacity(n_nodes);
    let mut cursor = 0usize;
    let (off0, csz0) = raw_pairs[cursor];
    nodes.push(PwsNode {
        index: cursor,
        level: 0,
        x0_m: PWS_WORLD_MIN_M,
        y0_m: PWS_WORLD_MIN_M,
        size_m: PWS_WORLD_SIZE_M,
        offset: off0,
        compressed_size: csz0,
    });
    cursor += 1;

    layout_quadtree_children(
        0,
        PWS_WORLD_MIN_M,
        PWS_WORLD_MIN_M,
        PWS_WORLD_SIZE_M,
        &mut cursor,
        &raw_pairs,
        &mut nodes,
    );
    Ok(nodes)
}

/// Emit children in KT Engine `.PWS` quadtree order:
/// each node allocates its 4 children `[SW, SE, NW, NE]` (Y-ascending, matching `heights_2m`)
/// contiguously, then recurses depth-first into each child up to depth 7 (`32 m` leaf tiles).
fn layout_quadtree_children(
    parent_level: u8,
    x0_m: f32,
    y0_m: f32,
    size_m: f32,
    cursor: &mut usize,
    raw_pairs: &[(u64, u32)],
    nodes: &mut Vec<PwsNode>,
) {
    let child_level = parent_level + 1;
    let half = size_m * 0.5;
    let child_origins = [
        (x0_m, y0_m),
        (x0_m + half, y0_m),
        (x0_m, y0_m + half),
        (x0_m + half, y0_m + half),
    ];

    let mut child_boxes = [(0.0f32, 0.0f32); 4];
    for (slot, &(cx, cy)) in child_boxes.iter_mut().zip(child_origins.iter()) {
        if *cursor >= raw_pairs.len() {
            return;
        }
        let (offset, compressed_size) = raw_pairs[*cursor];
        nodes.push(PwsNode {
            index: *cursor,
            level: child_level,
            x0_m: cx,
            y0_m: cy,
            size_m: half,
            offset,
            compressed_size,
        });
        *cursor += 1;
        *slot = (cx, cy);
    }

    if child_level < 7 {
        for (cx, cy) in child_boxes {
            layout_quadtree_children(child_level, cx, cy, half, cursor, raw_pairs, nodes);
        }
    }
}

/// Decompress and parse a single `.PWS` quadtree tile from an open `.PWS` file handle.
pub fn decode_pws_tile(file: &mut File, node: &PwsNode) -> Result<PwsTile> {
    if node.compressed_size == 0 {
        bail!("Cannot decode empty PWS node {}", node.index);
    }
    file.seek(SeekFrom::Start(node.offset))?;
    let mut comp = vec![0u8; node.compressed_size as usize];
    file.read_exact(&mut comp)?;

    let mut decoder = ZlibDecoder::new(comp.as_slice());
    let mut raw = Vec::with_capacity(PWS_TILE_BIG_BYTES);
    decoder
        .read_to_end(&mut raw)
        .with_context(|| format!("Zlib decode failed for PWS node {}", node.index))?;

    let (has_color_bc1, veg_base, veg_count) = if raw.len() >= PWS_TILE_BIG_BYTES
        && (LittleEndian::read_u32(&raw[PWS_TILE_BIG_BYTES - 4..PWS_TILE_BIG_BYTES]) as usize) * 31
            == raw.len() - PWS_TILE_BIG_BYTES
    {
        let cnt = LittleEndian::read_u32(&raw[PWS_TILE_BIG_BYTES - 4..PWS_TILE_BIG_BYTES]) as usize;
        (true, PWS_TILE_BIG_BYTES, cnt)
    } else if raw.len() >= PWS_TILE_SMALL_BYTES
        && (LittleEndian::read_u32(&raw[PWS_TILE_SMALL_BYTES - 4..PWS_TILE_SMALL_BYTES]) as usize)
            * 31
            == raw.len() - PWS_TILE_SMALL_BYTES
    {
        let cnt =
            LittleEndian::read_u32(&raw[PWS_TILE_SMALL_BYTES - 4..PWS_TILE_SMALL_BYTES]) as usize;
        (false, PWS_TILE_SMALL_BYTES, cnt)
    } else {
        bail!(
            "Unexpected decompressed PWS tile size {} for node {} (expected {} or {} + 31*N)",
            raw.len(),
            node.index,
            PWS_TILE_SMALL_BYTES,
            PWS_TILE_BIG_BYTES
        );
    };

    let h_start = 129usize;
    let h_len = PWS_TILE_VERTS * PWS_TILE_VERTS * 4; // 16,900
    let n_len = PWS_TILE_VERTS * PWS_TILE_VERTS * 4; // 16,900
    let color_start = h_start + h_len + n_len; // 33,929
    let color_len = if has_color_bc1 { 32_768 } else { 0 };
    let splat_start = color_start + color_len;
    let splat_len = PWS_SPLAT_DIM * PWS_SPLAT_DIM * 3; // 13,872

    let heights: Vec<f32> = raw[h_start..h_start + h_len]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();

    let color_bc1 = if has_color_bc1 {
        Some(raw[color_start..color_start + color_len].to_vec())
    } else {
        None
    };

    let splat: Vec<[u8; 3]> = raw[splat_start..splat_start + splat_len]
        .as_chunks::<3>()
        .0
        .to_vec();

    let mut vegetation = Vec::with_capacity(veg_count);
    if veg_count > 0 {
        decode_pws_veg_soa_block(&raw[veg_base..], veg_count, false, &mut vegetation);
    }

    Ok(PwsTile {
        node: *node,
        has_color_bc1,
        heights,
        splat,
        color_bc1,
        vegetation,
    })
}

/// Decode a `.PWS` 31-byte-per-instance `SoA` vegetation block (`meta[7N] | x[4N] | y[4N] | z[4N]
/// | pad[4N] | yaw_u16[2N] | scale_u16[2N] | color_rgba[4N]`).
fn decode_pws_veg_soa_block(
    block: &[u8],
    count: usize,
    is_section_d_tree: bool,
    out: &mut Vec<PwsVegetationInstance>,
) {
    if count == 0 || block.len() < count * 31 {
        return;
    }
    let meta_base = 0usize;
    let x_base = count * 7;
    let y_base = count * 11;
    let z_base = count * 15;
    let yaw_base = count * 23;
    let scale_base = count * 25;

    for i in 0..count {
        let type_index = block[meta_base + i * 7];
        let x_m = LittleEndian::read_f32(&block[x_base + i * 4..x_base + i * 4 + 4]);
        let y_m = LittleEndian::read_f32(&block[y_base + i * 4..y_base + i * 4 + 4]);
        let z_m = LittleEndian::read_f32(&block[z_base + i * 4..z_base + i * 4 + 4]);
        if !x_m.is_finite() || !y_m.is_finite() || !z_m.is_finite() {
            continue;
        }
        let yaw_u16 = LittleEndian::read_u16(&block[yaw_base + i * 2..yaw_base + i * 2 + 2]);
        let scale_u16 = LittleEndian::read_u16(&block[scale_base + i * 2..scale_base + i * 2 + 2]);
        let yaw_deg = f32::from(yaw_u16) * (360.0 / 65_536.0);
        let scale = (f32::from(scale_u16) * (50.0 / 65_536.0)).clamp(0.1, 20.0);
        out.push(PwsVegetationInstance {
            type_index,
            is_section_d_tree,
            x_m,
            y_m,
            z_m,
            yaw_deg,
            scale,
        });
    }
}

/// Read all native `.PWS` Section D (`off_meta`) large tree instances (`Bignay`, `Oak_2`,
/// `Conifer`, `Douglas`, `Hazel`, `spreadmaple`).
pub fn read_pws_section_d_trees(path: &Path) -> Result<Vec<PwsVegetationInstance>> {
    let mut file =
        File::open(path).with_context(|| format!("Failed to open PWS file {}", path.display()))?;
    let mut hdr = [0u8; 32];
    file.read_exact(&mut hdr)?;
    if LittleEndian::read_u16(&hdr[30..32]) != PWS_HDR_MAGIC {
        bail!("Invalid PWS header magic in {}", path.display());
    }
    let off_meta = u64::from(LittleEndian::read_u32(&hdr[26..30]));
    let file_len = file.metadata()?.len();
    if off_meta + 12 >= file_len {
        return Ok(Vec::new());
    }
    file.seek(SeekFrom::Start(off_meta))?;
    let mut sec_d = Vec::new();
    file.read_to_end(&mut sec_d)?;
    if sec_d.len() < 12 {
        return Ok(Vec::new());
    }
    let n_peaks = LittleEndian::read_u32(&sec_d[4..8]) as usize;
    let dir_header = 8 + n_peaks * 20;
    if dir_header + 4 > sec_d.len() {
        return Ok(Vec::new());
    }
    let dir_start = dir_header + 4; // skips 4-byte grid tag (typically 10)

    for cell_count in [16_384usize, 4_096, 1_024, 256] {
        let data_start = dir_start + cell_count * 4;
        if data_start > sec_d.len() {
            continue;
        }
        let mut total = 0usize;
        for chunk in sec_d[dir_start..data_start].as_chunks::<4>().0 {
            total = total.saturating_add(u32::from_le_bytes(*chunk) as usize);
        }
        if total
            .checked_mul(31)
            .is_some_and(|bytes| data_start + bytes == sec_d.len())
        {
            let mut trees = Vec::with_capacity(total);
            let mut pos = data_start;
            for chunk in sec_d[dir_start..data_start].as_chunks::<4>().0 {
                let cnt = u32::from_le_bytes(*chunk) as usize;
                if cnt > 0 {
                    decode_pws_veg_soa_block(&sec_d[pos..pos + cnt * 31], cnt, true, &mut trees);
                    pos += cnt * 31;
                }
            }
            return Ok(trees);
        }
    }
    Ok(Vec::new())
}

/// Extract a native pure-Rust [`ExtractedTerrain`] directly from `<LEVEL>.PWS`
/// (with zero `.npy`/`.npz` disk staging).
///
/// Decodes the highest-LOD quadtree tiles covering the active stage window in parallel,
/// composites heights and splat material layers (preserving the `0x80` hole mask), and
/// triangulates a clean 2 m terrain mesh alongside the full `2049 x 2049` 2 m occlusion grid.
pub fn extract_terrain_from_wrcg(fs: &WrcgFs, level: &str) -> Result<ExtractedTerrain> {
    let level_upper = level.trim().to_ascii_uppercase();
    let pws_path = find_pws_path(fs, &level_upper)
        .ok_or_else(|| anyhow::anyhow!("Terrain .PWS not found for level '{level_upper}'"))?;
    let pws = read_pws_header_and_heights(&pws_path)?;

    let (win_x0, win_y0, win_size) = compute_active_window(&pws);
    let cell_m = PWS_HEIGHT_2M_CELL_M;
    let grid_n = (win_size / cell_m).round() as usize + 1;

    // Seed composite heights from the exact global 2 m heightfield so there are never empty gaps.
    let mut comp_h = vec![0.0f32; grid_n * grid_n];
    for row in 0..grid_n {
        let y_m = win_y0 + row as f32 * cell_m;
        for col in 0..grid_n {
            let x_m = win_x0 + col as f32 * cell_m;
            comp_h[row * grid_n + col] = pws.sample_height_2m(x_m, y_m);
        }
    }

    // Select populated quadtree tiles overlapping the window, sorted coarse-to-fine (level 0 -> 7)
    // so fine high-LOD tiles overwrite coarser parents with exact heights and splat layers.
    let mut overlapping: Vec<PwsNode> = pws
        .nodes
        .iter()
        .copied()
        .filter(|n| {
            n.compressed_size > 0
                && n.x0_m < win_x0 + win_size
                && n.x0_m + n.size_m > win_x0
                && n.y0_m < win_y0 + win_size
                && n.y0_m + n.size_m > win_y0
        })
        .collect();
    overlapping.sort_by_key(|n| (n.level, n.index));

    // Decode tiles in parallel (each worker opens its own lightweight read handle).
    let decoded_tiles: Vec<PwsTile> = overlapping
        .par_iter()
        .filter_map(|node| {
            let mut f = File::open(&pws_path).ok()?;
            decode_pws_tile(&mut f, node).ok()
        })
        .collect();
    let decoded_tile_count = decoded_tiles.len();

    let cell_n = grid_n - 1;
    let mut cell_layers = vec![0u8; cell_n * cell_n];
    for tile in &decoded_tiles {
        composite_tile_into_window(
            tile,
            win_x0,
            win_y0,
            cell_m,
            grid_n,
            &mut comp_h,
            &mut cell_layers,
        );
    }

    let (positions, triangles, tri_layers) =
        triangulate_composite(win_x0, win_y0, cell_m, grid_n, &comp_h, &cell_layers);

    let mut macro_color_tiles = Vec::new();
    let mut splat_tiles = Vec::with_capacity(decoded_tiles.len());
    let mut fine_tiles = Vec::new();
    let mut vegetation_ground = Vec::new();
    for tile in decoded_tiles {
        if let Some(color_bc1) = tile.color_bc1 {
            macro_color_tiles.push(PwsColorTile {
                node: tile.node,
                color_bc1,
            });
        }
        splat_tiles.push(PwsSplatTile {
            node: tile.node,
            splat: tile.splat,
        });
        if tile.node.level >= 6 {
            fine_tiles.push(PwsFineHeightTile {
                node: tile.node,
                heights: tile.heights,
            });
        }
        vegetation_ground.extend(tile.vegetation);
    }
    let fine_tiles_05m = PwsFineHeightMap::from_tiles(fine_tiles);
    let vegetation_trees = read_pws_section_d_trees(&pws_path).unwrap_or_default();

    Ok(ExtractedTerrain {
        level: level_upper,
        pws_path: pws_path.display().to_string(),
        origin_xy_m: pws.world_min_xy_m,
        height_2m_cell_m: PWS_HEIGHT_2M_CELL_M,
        height_2m_width: pws.height_2m_width,
        height_2m_height: pws.height_2m_height,
        heights_2m: pws.heights_2m,
        positions,
        triangles,
        tri_layers,
        mesh_window_m: [win_x0, win_y0, win_size],
        mesh_cell_m: cell_m,
        decoded_tile_count,
        macro_color_tiles,
        splat_tiles,
        fine_tiles_05m,
        vegetation_trees,
        vegetation_ground,
    })
}

fn compute_active_window(pws: &PwsTerrainFile) -> (f32, f32, f32) {
    // Use the bounding box of fine quadtree tiles (level >= 6, 64 m / 32 m tiles) when present;
    // align outward to 128 m boundaries and cap to the 4096 m terrain domain.
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for n in &pws.nodes {
        if n.compressed_size > 0 && n.level >= 6 {
            min_x = min_x.min(n.x0_m);
            min_y = min_y.min(n.y0_m);
            max_x = max_x.max(n.x0_m + n.size_m);
            max_y = max_y.max(n.y0_m + n.size_m);
        }
    }

    if !min_x.is_finite() {
        return (-512.0, -512.0, 1024.0);
    }

    let x0 = ((min_x / 128.0).floor() * 128.0)
        .clamp(PWS_WORLD_MIN_M, PWS_WORLD_MIN_M + PWS_WORLD_SIZE_M - 128.0);
    let y0 = ((min_y / 128.0).floor() * 128.0)
        .clamp(PWS_WORLD_MIN_M, PWS_WORLD_MIN_M + PWS_WORLD_SIZE_M - 128.0);
    let x1 = ((max_x / 128.0).ceil() * 128.0).min(PWS_WORLD_MIN_M + PWS_WORLD_SIZE_M);
    let y1 = ((max_y / 128.0).ceil() * 128.0).min(PWS_WORLD_MIN_M + PWS_WORLD_SIZE_M);
    let span = (x1 - x0).max(y1 - y0).clamp(256.0, PWS_WORLD_SIZE_M);
    // Keep square power/multiple-of-128 window clamped inside [-2048, +2048].
    let clamped_x0 = x0.min(PWS_WORLD_MIN_M + PWS_WORLD_SIZE_M - span);
    let clamped_y0 = y0.min(PWS_WORLD_MIN_M + PWS_WORLD_SIZE_M - span);
    (clamped_x0, clamped_y0, span)
}

fn composite_tile_into_window(
    tile: &PwsTile,
    win_x0: f32,
    win_y0: f32,
    cell_m: f32,
    grid_n: usize,
    comp_h: &mut [f32],
    cell_layers: &mut [u8],
) {
    let n = tile.node;
    let c0 = (((n.x0_m - win_x0) / cell_m).ceil().max(0.0) as usize).min(grid_n - 1);
    let c1 = ((((n.x0_m + n.size_m) - win_x0) / cell_m).floor().max(0.0) as usize).min(grid_n - 1);
    let r0 = (((n.y0_m - win_y0) / cell_m).ceil().max(0.0) as usize).min(grid_n - 1);
    let r1 = ((((n.y0_m + n.size_m) - win_y0) / cell_m).floor().max(0.0) as usize).min(grid_n - 1);

    let inv_size = 1.0 / n.size_m;
    for r in r0..=r1 {
        let y_m = win_y0 + r as f32 * cell_m;
        let ty = ((y_m - n.y0_m) * inv_size).clamp(0.0, 1.0);
        // Inside each 65x65 tile, row 0 is at `y0_m + size_m` and row 64 is at `y0_m`.
        let fy = (1.0 - ty) * (PWS_TILE_VERTS - 1) as f32;
        let iy0 = (fy.floor() as usize).min(PWS_TILE_VERTS - 2);
        let wy = fy - iy0 as f32;

        for c in c0..=c1 {
            let x_m = win_x0 + c as f32 * cell_m;
            let tx = ((x_m - n.x0_m) * inv_size).clamp(0.0, 1.0);
            let fx = tx * (PWS_TILE_VERTS - 1) as f32;
            let ix0 = (fx.floor() as usize).min(PWS_TILE_VERTS - 2);
            let wx = fx - ix0 as f32;

            let h00 = tile.heights[iy0 * PWS_TILE_VERTS + ix0];
            let h10 = tile.heights[iy0 * PWS_TILE_VERTS + ix0 + 1];
            let h01 = tile.heights[(iy0 + 1) * PWS_TILE_VERTS + ix0];
            let h11 = tile.heights[(iy0 + 1) * PWS_TILE_VERTS + ix0 + 1];
            let h0 = h00 + (h10 - h00) * wx;
            let h1 = h01 + (h11 - h01) * wx;
            comp_h[r * grid_n + c] = h0 + (h1 - h0) * wy;
        }
    }

    // Composite dominant terrain material layer (preserving 0x80 hole flag) into per-cell grid.
    let cell_n = grid_n - 1;
    let cr1 = r1.min(cell_n.saturating_sub(1));
    let cc1 = c1.min(cell_n.saturating_sub(1));
    for r in r0..=cr1 {
        let y_m = win_y0 + (r as f32 + 0.5) * cell_m;
        let ty = ((y_m - n.y0_m) * inv_size).clamp(0.0, 1.0);
        // 68x68 splat includes a 2-texel border around the inner 64x64 tile cells (row 0 = top).
        let sy = (2 + ((1.0 - ty) * 63.0).round() as usize).min(PWS_SPLAT_DIM - 1);
        for c in c0..=cc1 {
            let x_m = win_x0 + (c as f32 + 0.5) * cell_m;
            let tx = ((x_m - n.x0_m) * inv_size).clamp(0.0, 1.0);
            let sx = (2 + (tx * 63.0).round() as usize).min(PWS_SPLAT_DIM - 1);
            let [l0, l1, w0] = tile.splat[sy * PWS_SPLAT_DIM + sx];
            // Only propagate the 0x80 hole bit from the active layer when it is a valid layer (< 0xFF),
            // so unused 0xFF secondary slots never synthesize bogus holes.
            let active = if w0 >= 128 { l0 } else { l1 };
            let (dom, hole_bit) = if active == 0xFF {
                let fallback = if l0 == 0xFF { 0 } else { l0 };
                (fallback & 0x7F, fallback & 0x80)
            } else {
                (active & 0x7F, active & 0x80)
            };
            cell_layers[r * cell_n + c] = dom | hole_bit;
        }
    }
}

fn triangulate_composite(
    win_x0: f32,
    win_y0: f32,
    cell_m: f32,
    grid_n: usize,
    comp_h: &[f32],
    cell_layers: &[u8],
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<u8>) {
    let mut positions = Vec::with_capacity(grid_n * grid_n);
    for r in 0..grid_n {
        let y = win_y0 + r as f32 * cell_m;
        for c in 0..grid_n {
            let x = win_x0 + c as f32 * cell_m;
            positions.push([x, y, comp_h[r * grid_n + c]]);
        }
    }

    let cell_n = grid_n - 1;
    let mut triangles = Vec::with_capacity(cell_n * cell_n * 2);
    let mut tri_layers = Vec::with_capacity(cell_n * cell_n * 2);
    for r in 0..cell_n {
        for c in 0..cell_n {
            let v00 = (r * grid_n + c) as u32;
            let v10 = (r * grid_n + c + 1) as u32;
            let v01 = ((r + 1) * grid_n + c) as u32;
            let v11 = ((r + 1) * grid_n + c + 1) as u32;
            let layer = cell_layers[r * cell_n + c];
            // CCW winding in Z-up right-handed WRCG coordinates (+Z normal); pick the shorter
            // height-delta diagonal so diagonal cliffs and shorelines do not sawtooth.
            let h00 = comp_h[v00 as usize];
            let h10 = comp_h[v10 as usize];
            let h01 = comp_h[v01 as usize];
            let h11 = comp_h[v11 as usize];
            if (h00 - h11).abs() <= (h10 - h01).abs() {
                triangles.push([v00, v10, v11]);
                tri_layers.push(layer);
                triangles.push([v00, v11, v01]);
                tri_layers.push(layer);
            } else {
                triangles.push([v00, v10, v01]);
                tri_layers.push(layer);
                triangles.push([v10, v11, v01]);
                tri_layers.push(layer);
            }
        }
    }

    (positions, triangles, tri_layers)
}

fn sample_grid_bilinear(
    grid: &[f32],
    width: usize,
    height: usize,
    origin_xy: [f32; 2],
    cell_m: f32,
    x_m: f32,
    y_m: f32,
) -> f32 {
    if width < 2 || height < 2 || grid.len() < width * height {
        return 0.0;
    }
    let fx = ((x_m - origin_xy[0]) / cell_m).clamp(0.0, (width - 1) as f32);
    let fy = ((y_m - origin_xy[1]) / cell_m).clamp(0.0, (height - 1) as f32);
    let ix = (fx.floor() as usize).min(width - 2);
    let iy = (fy.floor() as usize).min(height - 2);
    let wx = fx - ix as f32;
    let wy = fy - iy as f32;

    let h00 = grid[iy * width + ix];
    let h10 = grid[iy * width + ix + 1];
    let h01 = grid[(iy + 1) * width + ix];
    let h11 = grid[(iy + 1) * width + ix + 1];
    let h0 = h00 + (h10 - h00) * wx;
    let h1 = h01 + (h11 - h01) * wx;
    h0 + (h1 - h0) * wy
}

fn composite_macro_rgb_patch(
    macro_tiles: &[PwsColorTile],
    bounds_m: [f32; 3],
) -> (Vec<[f32; 3]>, Vec<bool>, Vec<u8>) {
    let [x0, y0, size] = bounds_m;
    let mut rgb = vec![[0.0f32; 3]; PWS_COLOR_DIM * PWS_COLOR_DIM];
    let mut valid = vec![false; PWS_COLOR_DIM * PWS_COLOR_DIM];
    let mut level = vec![0u8; PWS_COLOR_DIM * PWS_COLOR_DIM];

    for tile in macro_tiles {
        let n = tile.node;
        if n.x0_m >= x0 + size
            || n.x0_m + n.size_m <= x0
            || n.y0_m >= y0 + size
            || n.y0_m + n.size_m <= y0
        {
            continue;
        }
        let Ok(rgba) = decode_surface_rgba8(
            PtxFormat::Bc1,
            PWS_COLOR_DIM as u32,
            PWS_COLOR_DIM as u32,
            &tile.color_bc1,
        ) else {
            continue;
        };

        let inv_patch = size / PWS_COLOR_DIM as f32;
        let inv_tile = 1.0 / n.size_m;
        let max_idx = (PWS_COLOR_DIM - 1) as f32;

        let px_start = (((n.x0_m - x0) / inv_patch).floor().max(0.0) as usize).min(PWS_COLOR_DIM);
        let px_end =
            (((n.x0_m + n.size_m - x0) / inv_patch).ceil().max(0.0) as usize).min(PWS_COLOR_DIM);
        let py_start = (((n.y0_m - y0) / inv_patch).floor().max(0.0) as usize).min(PWS_COLOR_DIM);
        let py_end =
            (((n.y0_m + n.size_m - y0) / inv_patch).ceil().max(0.0) as usize).min(PWS_COLOR_DIM);

        for py in py_start..py_end {
            let wy = y0 + (py as f32 + 0.5) * inv_patch;
            if wy < n.y0_m || wy > n.y0_m + n.size_m {
                continue;
            }
            // `.PWS` `color_bc1` is Y-ascending (`row 0 = y0_m`, `row 255 = y0_m + size_m`).
            let fy = (((wy - n.y0_m) * inv_tile) * PWS_COLOR_DIM as f32 - 0.5).clamp(0.0, max_idx);
            let iy0 = (fy.floor() as usize).min(PWS_COLOR_DIM - 2);
            let ty = fy - iy0 as f32;

            for px in px_start..px_end {
                let wx = x0 + (px as f32 + 0.5) * inv_patch;
                if wx < n.x0_m || wx > n.x0_m + n.size_m {
                    continue;
                }
                let fx =
                    (((wx - n.x0_m) * inv_tile) * PWS_COLOR_DIM as f32 - 0.5).clamp(0.0, max_idx);
                let ix0 = (fx.floor() as usize).min(PWS_COLOR_DIM - 2);
                let tx = fx - ix0 as f32;

                let sample = bilinear_rgba8_rgb(&rgba, PWS_COLOR_DIM, ix0, iy0, tx, ty);
                let idx = py * PWS_COLOR_DIM + px;
                if !valid[idx] || n.level >= level[idx] {
                    rgb[idx] = sample;
                    valid[idx] = true;
                    level[idx] = n.level;
                }
            }
        }
    }

    (rgb, valid, level)
}

#[derive(Clone, Copy)]
struct SplatTap {
    l0: u8,
    l1: u8,
    w0: f32,
    corner_w: f32,
}

struct SplatField<'a> {
    tiles: Vec<&'a PwsSplatTile>,
    tile_idx: Vec<u16>,
}

impl<'a> SplatField<'a> {
    fn empty() -> Self {
        Self {
            tiles: Vec::new(),
            tile_idx: Vec::new(),
        }
    }

    fn build(splat_tiles: &'a [PwsSplatTile], bounds_m: [f32; 3]) -> Self {
        let [x0, y0, size] = bounds_m;
        let mut tiles = Vec::new();
        for tile in splat_tiles {
            if tile.splat.len() < PWS_SPLAT_DIM * PWS_SPLAT_DIM {
                continue;
            }
            let n = tile.node;
            if n.x0_m >= x0 + size
                || n.x0_m + n.size_m <= x0
                || n.y0_m >= y0 + size
                || n.y0_m + n.size_m <= y0
            {
                continue;
            }
            tiles.push(tile);
        }
        if tiles.is_empty() {
            return Self::empty();
        }
        // Sort coarse-to-fine so finer quadtree leaves always overwrite coarser parents.
        tiles.sort_by_key(|t| (t.node.level, t.node.index));
        let mut tile_idx = vec![u16::MAX; PWS_COLOR_DIM * PWS_COLOR_DIM];
        let inv_patch = size / PWS_COLOR_DIM as f32;

        for (idx, tile) in tiles.iter().enumerate() {
            let Ok(slot) = u16::try_from(idx) else {
                break;
            };
            let n = tile.node;
            let px_start =
                (((n.x0_m - x0) / inv_patch).floor().max(0.0) as usize).min(PWS_COLOR_DIM);
            let px_end = (((n.x0_m + n.size_m - x0) / inv_patch).ceil().max(0.0) as usize)
                .min(PWS_COLOR_DIM);
            let py_start =
                (((n.y0_m - y0) / inv_patch).floor().max(0.0) as usize).min(PWS_COLOR_DIM);
            let py_end = (((n.y0_m + n.size_m - y0) / inv_patch).ceil().max(0.0) as usize)
                .min(PWS_COLOR_DIM);

            for py in py_start..py_end {
                let wy = y0 + (py as f32 + 0.5) * inv_patch;
                if wy < n.y0_m || wy > n.y0_m + n.size_m {
                    continue;
                }
                for px in px_start..px_end {
                    let wx = x0 + (px as f32 + 0.5) * inv_patch;
                    if wx < n.x0_m || wx > n.x0_m + n.size_m {
                        continue;
                    }
                    tile_idx[py * PWS_COLOR_DIM + px] = slot;
                }
            }
        }
        Self { tiles, tile_idx }
    }

    fn sample_taps(&self, u: f32, v: f32, wx: f32, wy: f32) -> Option<[SplatTap; 4]> {
        if self.tile_idx.is_empty() {
            return None;
        }
        let sx = ((u * PWS_COLOR_DIM as f32).floor() as usize).min(PWS_COLOR_DIM - 1);
        let sy = ((v * PWS_COLOR_DIM as f32).floor() as usize).min(PWS_COLOR_DIM - 1);
        let idx = self.tile_idx[sy * PWS_COLOR_DIM + sx];
        if idx == u16::MAX {
            return None;
        }
        Some(splat_taps_from_tile(self.tiles[idx as usize], wx, wy))
    }
}

fn decode_splat_tap(raw: [u8; 3], corner_w: f32) -> SplatTap {
    let [raw_l0, raw_l1, raw_w0] = raw;
    let l0 = raw_l0 & 0x7F;
    let l1 = if raw_l1 == 0xFF { l0 } else { raw_l1 & 0x7F };
    let w0 = f32::from(raw_w0) / 255.0;
    SplatTap {
        l0,
        l1,
        w0,
        corner_w,
    }
}

fn bilinear_splat_taps(grid: &[[u8; 3]], dim: usize, gx: f32, gy: f32) -> [SplatTap; 4] {
    let max_g = (dim - 1) as f32;
    let cx = gx.clamp(0.0, max_g);
    let cy = gy.clamp(0.0, max_g);
    let ix0 = (cx.floor() as usize).min(dim - 2);
    let iy0 = (cy.floor() as usize).min(dim - 2);
    let ix1 = ix0 + 1;
    let iy1 = iy0 + 1;
    let fx = cx - ix0 as f32;
    let fy = cy - iy0 as f32;
    let inv_fx = 1.0 - fx;
    let inv_fy = 1.0 - fy;
    [
        decode_splat_tap(grid[iy0 * dim + ix0], inv_fx * inv_fy),
        decode_splat_tap(grid[iy0 * dim + ix1], fx * inv_fy),
        decode_splat_tap(grid[iy1 * dim + ix0], inv_fx * fy),
        decode_splat_tap(grid[iy1 * dim + ix1], fx * fy),
    ]
}

fn splat_taps_from_tile(tile: &PwsSplatTile, wx: f32, wy: f32) -> [SplatTap; 4] {
    let n = tile.node;
    let inv_tile = 1.0 / n.size_m.max(1e-4);
    let tx = ((wx - n.x0_m) * inv_tile).clamp(0.0, 1.0);
    let ty = ((wy - n.y0_m) * inv_tile).clamp(0.0, 1.0);
    // Inner 64x64 texels occupy indices [2..=65] inside the 68x68 splat array with exact neighbor
    // borders (col 1 == west col 65, col 66 == east col 2, row 1 == north row 65, row 66 == south
    // row 2). Cell-centered `1.5 + t * 64.0` evaluates `0.5 * inner + 0.5 * border` identically on
    // both sides of every tile edge for zero-seam C0 continuity.
    let gx = 1.5 + tx * 64.0;
    let gy = 1.5 + (1.0 - ty) * 64.0;
    bilinear_splat_taps(&tile.splat, PWS_SPLAT_DIM, gx, gy)
}

#[cfg(test)]
fn splat_taps_from_patch(splat_patch: &[[u8; 3]], u: f32, v: f32) -> [SplatTap; 4] {
    let gx = u * PWS_COLOR_DIM as f32 - 0.5;
    let gy = v * PWS_COLOR_DIM as f32 - 0.5;
    bilinear_splat_taps(splat_patch, PWS_COLOR_DIM, gx, gy)
}

fn accumulate_splat_weights(taps: [SplatTap; 4]) -> ([(u8, f32); 8], usize) {
    let mut weights = [(0u8, 0.0f32); 8];
    let mut count = 0usize;
    let mut add = |layer: u8, w: f32| {
        if w <= 1e-5 {
            return;
        }
        for slot in &mut weights[..count] {
            if slot.0 == layer {
                slot.1 += w;
                return;
            }
        }
        if count < weights.len() {
            weights[count] = (layer, w);
            count += 1;
        }
    };
    for tap in taps {
        if tap.l1 == tap.l0 {
            add(tap.l0, tap.corner_w);
        } else {
            add(tap.l0, tap.corner_w * tap.w0);
            add(tap.l1, tap.corner_w * (1.0 - tap.w0));
        }
    }
    (weights, count)
}

fn bilinear_rgba8_rgb(
    rgba: &[u8],
    dim: usize,
    ix0: usize,
    iy0: usize,
    tx: f32,
    ty: f32,
) -> [f32; 3] {
    let p00 = (iy0 * dim + ix0) * 4;
    let p10 = (iy0 * dim + ix0 + 1) * 4;
    let p01 = ((iy0 + 1) * dim + ix0) * 4;
    let p11 = ((iy0 + 1) * dim + ix0 + 1) * 4;
    let inv255 = 1.0 / 255.0;
    std::array::from_fn(|c| {
        let c00 = f32::from(rgba[p00 + c]) * inv255;
        let c10 = f32::from(rgba[p10 + c]) * inv255;
        let c01 = f32::from(rgba[p01 + c]) * inv255;
        let c11 = f32::from(rgba[p11 + c]) * inv255;
        let top = c00 + (c10 - c00) * tx;
        let bot = c01 + (c11 - c01) * tx;
        top + (bot - top) * ty
    })
}

fn sample_patch_rgb_bilinear(
    rgb: &[[f32; 3]],
    valid: &[bool],
    level: &[u8],
    u: f32,
    v: f32,
) -> Option<([f32; 3], f32)> {
    let max_idx = (PWS_COLOR_DIM - 1) as f32;
    let fx = (u * PWS_COLOR_DIM as f32 - 0.5).clamp(0.0, max_idx);
    let fy = (v * PWS_COLOR_DIM as f32 - 0.5).clamp(0.0, max_idx);
    let ix0 = (fx.floor() as usize).min(PWS_COLOR_DIM - 2);
    let iy0 = (fy.floor() as usize).min(PWS_COLOR_DIM - 2);
    let tx = fx - ix0 as f32;
    let ty = fy - iy0 as f32;

    let idxs = [
        (iy0 * PWS_COLOR_DIM + ix0, (1.0 - tx) * (1.0 - ty)),
        (iy0 * PWS_COLOR_DIM + ix0 + 1, tx * (1.0 - ty)),
        ((iy0 + 1) * PWS_COLOR_DIM + ix0, (1.0 - tx) * ty),
        ((iy0 + 1) * PWS_COLOR_DIM + ix0 + 1, tx * ty),
    ];
    let mut sum = [0.0f32; 3];
    let mut level_sum = 0.0f32;
    let mut w_sum = 0.0f32;
    for (idx, w) in idxs {
        if valid[idx] {
            let c = rgb[idx];
            sum[0] += c[0] * w;
            sum[1] += c[1] * w;
            sum[2] += c[2] * w;
            level_sum += f32::from(level[idx]) * w;
            w_sum += w;
        }
    }
    if w_sum > 1e-5 {
        let inv = 1.0 / w_sum;
        Some(([sum[0] * inv, sum[1] * inv, sum[2] * inv], level_sum * inv))
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct DetailSample {
    wx: f32,
    wy: f32,
    repeat_m: f32,
    px_per_m: f32,
}

/// Max-channel linear chromaticity delta where coarse `lvl 5` macro color still agrees with the
/// raw `.PTX` splat layer vs. diverging into cross-layer bleed.
const MACRO_CHROMA_AGREE_END: f32 = 0.035;
const MACRO_CHROMA_BLEED_START: f32 = 0.10;
const MACRO_CHROMA_PULL: f32 = 0.25;
const MACRO_LUMA_RATIO_MIN: f32 = 0.72;
const MACRO_LUMA_RATIO_MAX: f32 = 1.25;

#[derive(Clone, Copy)]
struct DetailBlendSample {
    /// Raw bilinearly splat-blended `.PTX` sRGB detail sample (`0.0..=1.0`).
    rgb: [f32; 3],
    /// Raw bilinearly splat-blended `.PTX` sRGB mean color of the active layers (`0.0..=1.0`).
    mean_rgb: [f32; 3],
    hard_surface_weight: f32,
}

fn srgb_to_linear(c: f32) -> f32 {
    let v = c.clamp(0.0, 1.0);
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    let v = c.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

fn srgb_to_linear_rgb(rgb: [f32; 3]) -> [f32; 3] {
    rgb.map(srgb_to_linear)
}

fn linear_to_srgb_rgb(rgb: [f32; 3]) -> [f32; 3] {
    rgb.map(linear_to_srgb)
}

fn linear_luma(lin: [f32; 3]) -> f32 {
    0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
}

fn linear_chroma(lin: [f32; 3]) -> [f32; 3] {
    let sum = (lin[0] + lin[1] + lin[2]).max(1e-4);
    [lin[0] / sum, lin[1] / sum, lin[2] / sum]
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
fn sample_splat_detail(
    splat_patch: &[[u8; 3]],
    layer_textures: &BTreeMap<u8, DecodedTerrainLayerTexture>,
    u: f32,
    v: f32,
    sample: &DetailSample,
) -> Option<DetailBlendSample> {
    let taps = splat_taps_from_patch(splat_patch, u, v);
    sample_splat_detail_taps(taps, layer_textures, sample)
}

fn sample_splat_detail_taps(
    taps: [SplatTap; 4],
    layer_textures: &BTreeMap<u8, DecodedTerrainLayerTexture>,
    sample: &DetailSample,
) -> Option<DetailBlendSample> {
    let (weights, count) = accumulate_splat_weights(taps);
    if count == 0 {
        return None;
    }

    let du = (sample.wx / sample.repeat_m).rem_euclid(1.0);
    let dv = (sample.wy / sample.repeat_m).rem_euclid(1.0);

    let mut rgb_sum = [0.0f32; 3];
    let mut mean_sum = [0.0f32; 3];
    let mut hard_sum = 0.0f32;
    let mut w_sum = 0.0f32;
    for &(layer, w) in &weights[..count] {
        let Some(tex) = layer_textures.get(&layer) else {
            continue;
        };
        let raw_srgb = sample_wrapped_texture(tex, du, dv, sample.px_per_m, sample.repeat_m);
        let raw_lin = srgb_to_linear_rgb(raw_srgb);
        let mean_lin = srgb_to_linear_rgb(tex.mean_rgb);
        for c in 0..3 {
            rgb_sum[c] += raw_lin[c] * w;
            mean_sum[c] += mean_lin[c] * w;
        }
        if tex.is_hard_surface {
            hard_sum += w;
        }
        w_sum += w;
    }
    if w_sum <= 1e-5 {
        return None;
    }
    let inv = 1.0 / w_sum;
    Some(DetailBlendSample {
        rgb: linear_to_srgb_rgb(rgb_sum.map(|c| (c * inv).clamp(0.0, 1.0))),
        mean_rgb: linear_to_srgb_rgb(mean_sum.map(|c| (c * inv).clamp(0.0, 1.0))),
        hard_surface_weight: (hard_sum * inv).clamp(0.0, 1.0),
    })
}

fn sample_wrapped_texture(
    tex: &DecodedTerrainLayerTexture,
    u: f32,
    v: f32,
    px_per_m: f32,
    repeat_m: f32,
) -> [f32; 3] {
    let (w, h, rgba) = tex.mip_level(px_per_m, repeat_m);
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return [0.3, 0.3, 0.25];
    }
    let fx = u * w as f32;
    let fy = v * h as f32;
    let x0 = (fx.floor() as usize) % w;
    let y0 = (fy.floor() as usize) % h;
    let x1 = (x0 + 1) % w;
    let y1 = (y0 + 1) % h;
    let tx = fx - fx.floor();
    let ty = fy - fy.floor();

    let p00 = (y0 * w + x0) * 4;
    let p10 = (y0 * w + x1) * 4;
    let p01 = (y1 * w + x0) * 4;
    let p11 = (y1 * w + x1) * 4;
    let inv255 = 1.0 / 255.0;
    std::array::from_fn(|c| {
        let c00 = f32::from(rgba[p00 + c]) * inv255;
        let c10 = f32::from(rgba[p10 + c]) * inv255;
        let c01 = f32::from(rgba[p01 + c]) * inv255;
        let c11 = f32::from(rgba[p11 + c]) * inv255;
        let top = c00 + (c10 - c00) * tx;
        let bot = c01 + (c11 - c01) * tx;
        top + (bot - top) * ty
    })
}

fn sample_splat_normal_taps(
    taps: [SplatTap; 4],
    layer_normals: &BTreeMap<u8, DecodedTerrainLayerTexture>,
    sample: &DetailSample,
) -> (f32, f32, f32) {
    let (weights, count) = accumulate_splat_weights(taps);
    let du = (sample.wx / sample.repeat_m).rem_euclid(1.0);
    let dv = (sample.wy / sample.repeat_m).rem_euclid(1.0);
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;
    let mut w_sum = 0.0f32;
    for &(layer, w) in &weights[..count] {
        let Some(tex) = layer_normals.get(&layer) else {
            continue;
        };
        let rgb = sample_wrapped_texture(tex, du, dv, sample.px_per_m, sample.repeat_m);
        sum_x += (rgb[0] * 2.0 - 1.0).clamp(-0.95, 0.95) * w;
        sum_y += (rgb[1] * 2.0 - 1.0).clamp(-0.95, 0.95) * w;
        w_sum += w;
    }
    let (mut nx, mut ny) = if w_sum > 1e-5 {
        (sum_x / w_sum, sum_y / w_sum)
    } else {
        (0.0, 0.0)
    };
    // Gently damp extreme 1-pixel normal spikes while preserving crisp off-track bump relief,
    // guaranteeing upward-facing unit tangent normals (`nz >= 0.5`).
    nx *= 0.92;
    ny *= 0.92;
    let len_sq = nx * nx + ny * ny;
    let (nx, ny, nz) = if len_sq > 0.75 {
        let inv = (0.75f32 / len_sq).sqrt();
        (nx * inv, ny * inv, 0.5)
    } else {
        (nx, ny, (1.0 - len_sq).sqrt())
    };
    (nx, ny, nz)
}

fn blend_macro_and_detail(
    macro_sample: Option<([f32; 3], f32)>,
    detail_sample: Option<DetailBlendSample>,
) -> [f32; 3] {
    match (macro_sample, detail_sample) {
        (Some((macro_srgb, macro_level)), Some(detail)) => {
            let macro_lin = srgb_to_linear_rgb(macro_srgb);
            let detail_lin = srgb_to_linear_rgb(detail.rgb);
            let mean_lin = srgb_to_linear_rgb(detail.mean_rgb);

            // Real WRCG `.PWS` stages have `color_bc1` only at coarse `lvl 5` (0.5 m/px), where
            // adjacent layers smear into each other (e.g. olive grass bleeding onto grey gravel,
            // grey road bleeding onto green grass). Suppress macro chroma bleed whenever coarse
            // macro chromaticity diverges from the raw `lvl 7` splat `.PTX` layer.
            let macro_chroma = linear_chroma(macro_lin);
            let detail_chroma = linear_chroma(mean_lin);
            let chroma_delta = (macro_chroma[0] - detail_chroma[0])
                .abs()
                .max((macro_chroma[1] - detail_chroma[1]).abs())
                .max((macro_chroma[2] - detail_chroma[2]).abs());
            let agree = 1.0
                - smoothstep(
                    MACRO_CHROMA_AGREE_END,
                    MACRO_CHROMA_BLEED_START,
                    chroma_delta,
                );
            let coarse_fade = (6.0 - macro_level).clamp(0.0, 1.0);
            let effective_agree = agree * (1.0 - detail.hard_surface_weight * coarse_fade);

            let macro_luma = linear_luma(macro_lin);
            let mean_luma = linear_luma(mean_lin).max(1e-3);
            let detail_luma = linear_luma(detail_lin);
            let luma_ratio =
                (macro_luma / mean_luma).clamp(MACRO_LUMA_RATIO_MIN, MACRO_LUMA_RATIO_MAX);
            let detail_rel_luma = (detail_luma / mean_luma).clamp(0.35, 2.10);
            let detail_mod_gain = 0.2 + 0.8 * detail_rel_luma;

            let coarse_lin: [f32; 3] = std::array::from_fn(|c| {
                let d_luma_mod = detail_lin[c] * luma_ratio;
                let m_clamped = if macro_luma > 1e-4 {
                    macro_lin[c] * (luma_ratio * mean_luma / macro_luma)
                } else {
                    d_luma_mod
                };
                let agreed = d_luma_mod * (1.0 - MACRO_CHROMA_PULL)
                    + (m_clamped * detail_mod_gain) * MACRO_CHROMA_PULL;
                (detail_lin[c] * (1.0 - effective_agree) + agreed * effective_agree).clamp(0.0, 1.0)
            });

            if coarse_fade >= 1.0 - 1e-4 {
                return linear_to_srgb_rgb(coarse_lin);
            }

            // If a fine `lvl >= 6` macro tile is present, fade smoothly from coarse raw `.PTX`
            // protection back to high-pass macro modulation so tile borders stay seamless.
            let fine_lin: [f32; 3] = std::array::from_fn(|c| {
                let ratio = (detail_lin[c] / mean_lin[c].max(0.0073)).clamp(0.35, 2.10);
                (macro_lin[c] * (0.2 + 0.8 * ratio)).clamp(0.0, 1.0)
            });
            let out_lin: [f32; 3] = std::array::from_fn(|c| {
                (coarse_lin[c] * coarse_fade + fine_lin[c] * (1.0 - coarse_fade)).clamp(0.0, 1.0)
            });
            linear_to_srgb_rgb(out_lin)
        }
        (Some((m, _)), None) => m,
        (None, Some(detail)) => detail.rgb,
        (None, None) => [0.24, 0.27, 0.17],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npy::read_npz;

    const DEFAULT_WRCG_INSTALL: &str =
        r"D:\SteamLibrary\steamapps\common\WRC Generations - The FIA WRC Official Game";

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
    }

    #[test]
    fn terrain_extract_panzerplatte_oracle_matches_npz() {
        let root = workspace_root();
        let cache_root = root.join("work").join("wrcg_fs");
        let install_root = PathBuf::from(DEFAULT_WRCG_INSTALL);
        let oracle_path = root
            .join("work")
            .join("wrcg")
            .join("panzerplatte")
            .join("terrain")
            .join("terrain_mesh_adj.npz");

        let fs = WrcgFs::new(install_root, cache_root);
        if find_pws_path(&fs, "SSS_DE_PANZERPLATTE").is_none() || !oracle_path.is_file() {
            eprintln!("Skipping Panzerplatte PWS terrain oracle test (missing PWS or NPZ)");
            return;
        }

        let terrain = extract_terrain_from_wrcg(&fs, "SSS_DE_PANZERPLATTE")
            .expect("extract Panzerplatte PWS");
        assert_eq!(terrain.height_2m_width, PWS_HEIGHT_2M_DIM);
        assert_eq!(terrain.height_2m_height, PWS_HEIGHT_2M_DIM);
        assert_eq!(
            terrain.heights_2m.len(),
            PWS_HEIGHT_2M_DIM * PWS_HEIGHT_2M_DIM
        );
        assert!(terrain.decoded_tile_count > 100);
        assert!(terrain.positions.len() > 10_000);
        assert_eq!(terrain.triangles.len(), terrain.tri_layers.len());

        // Compare BOTH `heights_2m` AND our composited `positions` mesh against `terrain_mesh_adj.npz`!
        let npz = read_npz(&fs::read(&oracle_path).unwrap()).unwrap();
        let pos_f32 = npz["positions"].as_f32().unwrap();
        let n_verts = npz["positions"].shape[0];
        let stride = (n_verts / 2000).max(1);
        let mut h2m_errs = Vec::with_capacity(2000);
        let mut mesh_errs = Vec::with_capacity(2000);
        let grid_n = (terrain.mesh_window_m[2] / terrain.mesh_cell_m).round() as usize + 1;
        let mesh_h: Vec<f32> = terrain.positions.iter().map(|p| p[2]).collect();

        for i in (0..n_verts).step_by(stride) {
            let x = pos_f32[i * 3];
            let y = pos_f32[i * 3 + 1];
            let z_oracle = pos_f32[i * 3 + 2];
            h2m_errs.push((terrain.sample_height_2m(x, y) - z_oracle).abs());
            if x >= terrain.mesh_window_m[0]
                && x <= terrain.mesh_window_m[0] + terrain.mesh_window_m[2]
                && y >= terrain.mesh_window_m[1]
                && y <= terrain.mesh_window_m[1] + terrain.mesh_window_m[2]
            {
                let z_mesh = sample_grid_bilinear(
                    &mesh_h,
                    grid_n,
                    grid_n,
                    [terrain.mesh_window_m[0], terrain.mesh_window_m[1]],
                    terrain.mesh_cell_m,
                    x,
                    y,
                );
                mesh_errs.push((z_mesh - z_oracle).abs());
            }
        }
        h2m_errs.sort_by(f32::total_cmp);
        mesh_errs.sort_by(f32::total_cmp);
        let h2m_med = h2m_errs[h2m_errs.len() / 2];
        let h2m_p95 = h2m_errs[(h2m_errs.len() * 95) / 100];
        let mesh_med = mesh_errs[mesh_errs.len() / 2];
        let mesh_p95 = mesh_errs[(mesh_errs.len() * 95) / 100];
        eprintln!(
            "Panzerplatte PWS vs terrain_mesh_adj.npz: h2m med={h2m_med:.4} m p95={h2m_p95:.4} m | mesh med={mesh_med:.4} m p95={mesh_p95:.4} m | tiles={}, tris={}, window={:?}",
            terrain.decoded_tile_count,
            terrain.triangles.len(),
            terrain.mesh_window_m
        );
        assert_eq!(
            terrain.hole_triangle_count(),
            0,
            "SSS_DE_PANZERPLATTE has 0 holes in oracle terrain_mesh_adj.npz, got {}",
            terrain.hole_triangle_count()
        );
        // Verify extended 31-byte-record tiles decode cleanly (Panzerplatte has 1,077+ populated tiles in window)
        assert!(
            terrain.decoded_tile_count >= 1000,
            "Expected extended 31-byte-record tiles to decode cleanly (got {} tiles)",
            terrain.decoded_tile_count
        );
        assert!(
            h2m_med < 0.05 && h2m_p95 < 0.25,
            "PWS heights_2m error vs oracle too high: med={h2m_med:.4} m, p95={h2m_p95:.4} m"
        );
        assert!(
            mesh_med < 0.05 && mesh_p95 < 0.25,
            "PWS composite mesh error vs oracle too high: med={mesh_med:.4} m, p95={mesh_p95:.4} m"
        );

        verify_panzerplatte_baked_tile_albedo(&root, &fs, &terrain);
    }

    fn verify_panzerplatte_baked_tile_albedo(root: &Path, fs: &WrcgFs, terrain: &ExtractedTerrain) {
        assert!(
            terrain.macro_color_tiles.len() >= 100,
            "Expected >= 100 retained macro color_bc1 tiles, got {}",
            terrain.macro_color_tiles.len()
        );
        assert_eq!(terrain.splat_tiles.len(), terrain.decoded_tile_count);

        let plm_path = root
            .join("work")
            .join("wrcg_fs")
            .join("WIN32")
            .join("LEVELS")
            .join("SSS_DE_PANZERPLATTE")
            .join("SSS_DE_PANZERPLATTE.PLM");
        let layer_textures = if plm_path.is_file() {
            let scene = crate::plm::read_plm(&fs::read(&plm_path).unwrap()).unwrap();
            let pkgs = fs.open_pkg_collection().ok();
            load_terrain_layer_textures(fs, pkgs.as_ref(), &scene.terrain_layers())
        } else {
            BTreeMap::new()
        };

        for bounds in [
            [-512.0, -128.0, 128.0],
            [-128.0, -128.0, 128.0],
            [0.0, 0.0, 128.0],
        ] {
            assert!(terrain.has_macro_color_for_bounds(bounds));
            let rgba = terrain.bake_tile_albedo_rgba(bounds, 256, &layer_textures, 8.0);
            assert_eq!(rgba.len(), 256 * 256 * 4);
            let mut min_luma = 255u32;
            let mut max_luma = 0u32;
            let mut sum_luma = 0u64;
            for px in rgba.as_chunks::<4>().0 {
                assert_eq!(px[3], 255);
                let luma =
                    (u32::from(px[0]) * 30 + u32::from(px[1]) * 59 + u32::from(px[2]) * 11) / 100;
                min_luma = min_luma.min(luma);
                max_luma = max_luma.max(luma);
                sum_luma += u64::from(luma);
            }
            let mean_luma = sum_luma as f32 / (256.0 * 256.0);
            assert!(
                mean_luma > 20.0 && (max_luma - min_luma) >= 35,
                "Tile {bounds:?} albedo appears blank or flat: mean={mean_luma:.1}, range=[{min_luma}..{max_luma}]"
            );
        }

        // Verify adjacent 128 m tiles have smooth north/south border continuity
        // (proving Y-ascending `color_bc1` orientation matches our UV contract with zero flips).
        let south =
            terrain.bake_tile_albedo_rgba([-128.0, -128.0, 128.0], 256, &BTreeMap::new(), 8.0);
        let north = terrain.bake_tile_albedo_rgba([-128.0, 0.0, 128.0], 256, &BTreeMap::new(), 8.0);
        let seam_mae = |row_a: usize, row_b: usize| -> f32 {
            let mut acc = 0u64;
            for x in 0..256 {
                let a = (row_a * 256 + x) * 4;
                let b = (row_b * 256 + x) * 4;
                for c in 0..3 {
                    acc += u64::from(south[a + c].abs_diff(north[b + c]));
                }
            }
            acc as f32 / (256.0 * 3.0)
        };
        let aligned_seam = seam_mae(255, 0);
        let flipped_seam = seam_mae(0, 255);
        assert!(
            aligned_seam < 6.0 && aligned_seam * 2.0 < flipped_seam,
            "Expected smooth Y-ascending tile border continuity (aligned={aligned_seam:.2} vs flipped={flipped_seam:.2})"
        );
        verify_panzerplatte_trees_and_normal_orm(&plm_path, fs, terrain);
    }

    fn verify_panzerplatte_trees_and_normal_orm(
        plm_path: &Path,
        fs: &WrcgFs,
        terrain: &ExtractedTerrain,
    ) {
        // Verify Section D tall trees (5,639) + exact oracle spreadmaple tree & tile Normal/ORM baking
        assert_eq!(terrain.vegetation_trees.len(), 5639);
        assert!(terrain.vegetation_ground.len() > 50_000);
        let oracle_maple = terrain
            .vegetation_trees
            .iter()
            .find(|t| {
                t.type_index == 7
                    && (t.x_m - 453.265).abs() < 0.05
                    && (t.y_m - (-289.372)).abs() < 0.05
            })
            .expect("Expected oracle spreadmaple tree at (453.265, -289.372)");
        // Raw PWS Section D tree root Z sits slightly below the terrain surface (~0.6 m root embed)
        let terrain_z = terrain.sample_height_2m(oracle_maple.x_m, oracle_maple.y_m);
        assert!(
            (oracle_maple.z_m - terrain_z).abs() < 1.5,
            "Tree root Z ({:.3}) should sit near terrain height ({terrain_z:.3})",
            oracle_maple.z_m
        );
        assert!((oracle_maple.yaw_deg - 5.04).abs() < 0.1);
        assert!((oracle_maple.scale - 1.31).abs() < 0.02);

        if plm_path.is_file() {
            let scene = crate::plm::read_plm(&fs::read(plm_path).unwrap()).unwrap();
            let layers = scene.terrain_layers();
            let pkgs = fs.open_pkg_collection().ok();
            let layer_normals = load_terrain_layer_normal_textures(fs, pkgs.as_ref(), &layers);
            // `512 px` over the `128 m` tile (`4 px/m`, matching near non-road tile density)
            // keeps detail normal variation after alias-free mip filtering.
            let (nrm, orm) = terrain.bake_tile_normal_and_orm_rgba(
                [-128.0, -128.0, 128.0],
                512,
                &layer_normals,
                &layers,
                8.0,
            );
            assert_eq!(nrm.len(), 512 * 512 * 4);
            assert_eq!(orm.len(), 512 * 512 * 4);
            let mut min_r = 255u8;
            let mut max_r = 0u8;
            for px in nrm.as_chunks::<4>().0 {
                assert!(px[2] >= 160, "Tangent normal Z must point upward (+Z)");
                min_r = min_r.min(px[0]);
                max_r = max_r.max(px[0]);
            }
            assert!(
                max_r.saturating_sub(min_r) >= 20,
                "Expected non-flat baked terrain normal detail"
            );
            for px in orm.as_chunks::<4>().0 {
                assert!(px[0] >= 160);
                assert!(px[1] >= 110);
                assert_eq!(px[2], 0);
            }
        }
    }

    #[test]
    fn terrain_extract_gb_walesgb_hafren_direct_from_install() {
        let install_root = PathBuf::from(DEFAULT_WRCG_INSTALL);
        let fs = WrcgFs::new(
            install_root,
            PathBuf::from("__nonexistent_cache_for_pws_test__"),
        );
        if find_pws_path(&fs, "GB_WALESGB").is_none() {
            eprintln!("Skipping GB_WALESGB PWS terrain test (WRCG install not found)");
            return;
        }

        let terrain = extract_terrain_from_wrcg(&fs, "GB_WALESGB").expect("extract GB_WALESGB PWS");
        assert_eq!(terrain.level, "GB_WALESGB");
        assert_eq!(
            terrain.heights_2m.len(),
            PWS_HEIGHT_2M_DIM * PWS_HEIGHT_2M_DIM
        );
        assert!(terrain.decoded_tile_count > 100);
        assert!(terrain.triangles.len() > 100_000);
        assert_eq!(terrain.triangles.len(), terrain.tri_layers.len());
        assert_eq!(terrain.vegetation_trees.len(), 40_749);

        // Sanity-check terrain elevations are realistic finite Wales hills (not all zero/NaN)
        let (mut zmin, mut zmax) = (f32::INFINITY, f32::NEG_INFINITY);
        for p in &terrain.positions {
            assert!(p[2].is_finite());
            zmin = zmin.min(p[2]);
            zmax = zmax.max(p[2]);
        }
        assert!(
            zmax - zmin > 20.0,
            "Expected realistic Wales elevation relief > 20 m, got [{zmin:.1}, {zmax:.1}]"
        );
        eprintln!(
            "GB_WALESGB PWS terrain stats: tiles={}, verts={}, tris={}, relief=[{zmin:.1}..{zmax:.1}] m, window={:?}",
            terrain.decoded_tile_count,
            terrain.positions.len(),
            terrain.triangles.len(),
            terrain.mesh_window_m
        );
    }

    #[test]
    fn terrain_hole_mask_bit_0x80_is_preserved_during_compositing() {
        let mut splat = vec![[3u8, 1u8, 255u8]; PWS_SPLAT_DIM * PWS_SPLAT_DIM];
        // Mark the center splat cells with bit 0x80 (tunnel portal terrain hole)
        for sy in 20..48 {
            for sx in 20..48 {
                splat[sy * PWS_SPLAT_DIM + sx] = [3 | 0x80, 1, 255];
            }
        }
        let tile = PwsTile {
            node: PwsNode {
                index: 1,
                level: 7,
                x0_m: 0.0,
                y0_m: 0.0,
                size_m: 32.0,
                offset: 32,
                compressed_size: 100,
            },
            has_color_bc1: false,
            heights: vec![10.0f32; PWS_TILE_VERTS * PWS_TILE_VERTS],
            splat,
            color_bc1: None,
            vegetation: Vec::new(),
        };
        let grid_n = 17usize; // 32 m at 2 m cell spacing
        let mut comp_h = vec![0.0f32; grid_n * grid_n];
        let mut cell_layers = vec![0u8; (grid_n - 1) * (grid_n - 1)];
        composite_tile_into_window(&tile, 0.0, 0.0, 2.0, grid_n, &mut comp_h, &mut cell_layers);
        let (_, triangles, tri_layers) =
            triangulate_composite(0.0, 0.0, 2.0, grid_n, &comp_h, &cell_layers);

        let hole_tris = tri_layers.iter().filter(|&&l| (l & 0x80) != 0).count();
        let solid_tris = tri_layers.iter().filter(|&&l| (l & 0x80) == 0).count();
        assert!(hole_tris > 0, "Expected 0x80 hole mask triangles");
        assert!(solid_tris > 0, "Expected non-hole solid triangles");
        assert_eq!(hole_tris + solid_tris, triangles.len());
        // Verify base layer index is preserved alongside hole bit
        assert!(tri_layers.iter().all(|&l| (l & 0x7F) == 3));

        // Verify unused 0xFF secondary layer does NOT synthesize fake 0x80 holes
        let unused_l1_tile = PwsTile {
            node: tile.node,
            has_color_bc1: false,
            heights: tile.heights,
            splat: vec![[4u8, 0xFFu8, 255u8]; PWS_SPLAT_DIM * PWS_SPLAT_DIM],
            color_bc1: None,
            vegetation: Vec::new(),
        };
        let mut cell_layers_clean = vec![0u8; (grid_n - 1) * (grid_n - 1)];
        composite_tile_into_window(
            &unused_l1_tile,
            0.0,
            0.0,
            2.0,
            grid_n,
            &mut comp_h,
            &mut cell_layers_clean,
        );
        assert!(
            cell_layers_clean.iter().all(|&l| l == 4),
            "Unused 0xFF secondary layer must not set 0x80 hole bit"
        );
    }

    fn make_synthetic_layer_terrain(macro_level: u8, macro_color_bc1: Vec<u8>) -> ExtractedTerrain {
        let mut splat = vec![[0u8, 0u8, 255u8]; PWS_SPLAT_DIM * PWS_SPLAT_DIM];
        // Left half: layer 3 (Tarmac); right half: layer 0 (Grass).
        for row in 0..PWS_SPLAT_DIM {
            for col in 0..(PWS_SPLAT_DIM / 2) {
                splat[row * PWS_SPLAT_DIM + col] = [3, 3, 255];
            }
        }
        let node = PwsNode {
            index: 1,
            level: macro_level,
            x0_m: 0.0,
            y0_m: 0.0,
            size_m: 128.0,
            offset: 32,
            compressed_size: 100,
        };
        ExtractedTerrain {
            level: "TEST".into(),
            pws_path: String::new(),
            origin_xy_m: [0.0, 0.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 0,
            height_2m_height: 0,
            heights_2m: Vec::new(),
            positions: Vec::new(),
            triangles: Vec::new(),
            tri_layers: Vec::new(),
            mesh_window_m: [0.0, 0.0, 128.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 1,
            macro_color_tiles: vec![PwsColorTile {
                node,
                color_bc1: macro_color_bc1,
            }],
            splat_tiles: vec![PwsSplatTile {
                node: PwsNode { level: 7, ..node },
                splat,
            }],
            fine_tiles_05m: PwsFineHeightMap::default(),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
        }
    }

    #[test]
    fn fine_height_map_05m_samples_exact_cliff_step_prefers_level7_and_respects_y_orientation() {
        let coarse_node = PwsNode {
            index: 10,
            level: 6,
            x0_m: 1696.0,
            y0_m: 96.0,
            size_m: 64.0,
            offset: 0,
            compressed_size: 1,
        };
        let leaf_node = PwsNode {
            index: 42,
            level: 7,
            x0_m: 1696.0,
            y0_m: 96.0,
            size_m: 32.0,
            offset: 0,
            compressed_size: 1,
        };
        let coarse = PwsFineHeightTile {
            node: coarse_node,
            heights: vec![200.0; PWS_TILE_VERTS * PWS_TILE_VERTS],
        };
        let mut leaf_h = vec![277.10f32; PWS_TILE_VERTS * PWS_TILE_VERTS];
        // Mexico cliff step profile at x = 1710.0..1712.0 (gx = 28..32), y = 108.0 (ty = 12/32 = 0.375 -> row 40).
        let row_y108 = 40usize;
        let step_vals = [277.10f32, 277.39, 281.44, 282.48, 282.71];
        for (i, &h) in step_vals.iter().enumerate() {
            leaf_h[row_y108 * PWS_TILE_VERTS + 28 + i] = h;
        }
        // Encode a Y-asymmetric marker at row 1 (y = 127.5) vs row 63 (y = 96.5) inside the leaf.
        leaf_h[PWS_TILE_VERTS] = 310.0;
        leaf_h[63 * PWS_TILE_VERTS] = 250.0;

        let map = PwsFineHeightMap::from_tiles(vec![
            PwsFineHeightTile {
                node: leaf_node,
                heights: leaf_h,
            },
            coarse, // passed after leaf to confirm level-7 overrides level-6 regardless of input order
        ]);
        assert_eq!(map.len(), 2);
        // Exact samples along the +4.05 m cliff step inside 0.5 m.
        for (i, &expected) in step_vals.iter().enumerate() {
            let x = 1710.0 + i as f32 * 0.5;
            let got = map.sample_height_05m(x, 108.0).expect("inside leaf");
            assert!(
                (got - expected).abs() < 1e-4,
                "at x={x} expected {expected}, got {got}"
            );
        }
        // Midpoint bilinear interpolation between 277.39 (x=1710.5) and 281.44 (x=1711.0).
        let mid = map.sample_height_05m(1710.75, 108.0).expect("midpoint");
        assert!((mid - 279.415).abs() < 1e-3, "got {mid}");
        // Verify row 0 = y0 + size_m and row 64 = y0 (row 1 = 127.5, row 63 = 96.5).
        assert!((map.sample_height_05m(1696.0, 127.5).unwrap() - 310.0).abs() < 1e-4);
        assert!((map.sample_height_05m(1696.0, 96.5).unwrap() - 250.0).abs() < 1e-4);
        // Neighboring quadrant covered only by level-6 tile falls back to 200.0.
        assert!((map.sample_height_05m(1740.0, 140.0).unwrap() - 200.0).abs() < 1e-4);
        // Uncovered region returns None.
        assert!(map.sample_height_05m(-1000.0, -1000.0).is_none());
    }

    #[test]
    fn coarse_macro_preserves_grey_tarmac_chroma_and_keeps_grass_organic() {
        // Solid olive-green grass RGB565 (R=66, G=61, B=33) matching JP_Japan level-5 macro tiles.
        let c565 = 0x41E4u16.to_le_bytes();
        let block = [c565[0], c565[1], c565[0], c565[1], 0, 0, 0, 0];
        let green_bc1: Vec<u8> = block.iter().copied().cycle().take(64 * 64 * 8).collect();
        let mk_layer = |index, name: &str, diff: &str| PlmTerrainLayer {
            index,
            name: name.into(),
            diffuse_map: Some(diff.into()),
            normal_map: None,
            physics_material: None,
            tint_rgba: [1.0; 4],
            roughness: 0.9,
            specular: 0.1,
        };
        assert!(is_hard_surface_layer(&mk_layer(
            3,
            "Tarmac",
            "DATA:/GRAPH/TERRAINS/TARMAC_01_B_DIFF.PTX"
        )));
        assert!(
            !is_hard_surface_layer(&mk_layer(0, "Grass", "DATA:/GRAPH/ROADSIDE/GRASS_DIFF.PTX")),
            "ROADSIDE parent directory must not classify Grass as hard-surface"
        );
        for (name, path) in [
            (
                "RoadsideGrass",
                "DATA:/GRAPH/TERRAINS/ROADSIDE_GRASS_DIFF.PTX",
            ),
            ("Gravel", "DATA:/GRAPH/TERRAINS/GRAVEL_01_DIFF.PTX"),
            ("Rock", "DATA:/GRAPH/TERRAINS/ROCK_01_DIFF.PTX"),
            ("Cliff", "DATA:/GRAPH/TERRAINS/CLIFF_01_DIFF.PTX"),
            ("Stone", "DATA:/GRAPH/TERRAINS/STONE_01_DIFF.PTX"),
        ] {
            assert!(
                !is_hard_surface_layer(&mk_layer(0, name, path)),
                "{name} ({path}) must stay organically macro-modulated"
            );
        }

        let layers = BTreeMap::from([
            (
                3,
                DecodedTerrainLayerTexture::from_rgba(2, 2, [96, 96, 96, 255].repeat(4), [1.0; 3])
                    .with_hard_surface(true),
            ),
            (
                0,
                DecodedTerrainLayerTexture::from_rgba(2, 2, [60, 66, 30, 255].repeat(4), [1.0; 3]),
            ),
        ]);
        let px_at = |buf: &[u8], x: usize, y: usize| -> [u8; 3] {
            let o = (y * 16 + x) * 4;
            [buf[o], buf[o + 1], buf[o + 2]]
        };

        let coarse = make_synthetic_layer_terrain(5, green_bc1.clone()).bake_tile_albedo_rgba(
            [0.0, 0.0, 128.0],
            16,
            &layers,
            8.0,
        );
        let tarmac_px = px_at(&coarse, 2, 8);
        let grass_px = px_at(&coarse, 13, 8);
        assert!(
            tarmac_px[0].abs_diff(tarmac_px[2]) <= 8 && tarmac_px[1].abs_diff(tarmac_px[2]) <= 8,
            "Coarse-macro Tarmac must remain neutral grey, got RGB {tarmac_px:?}"
        );
        assert!(
            grass_px[1] > grass_px[2].saturating_add(20),
            "Organic Grass must stay macro-modulated green, got RGB {grass_px:?}"
        );

        // Fine level-6 macro tile preserves legacy macro modulation even on hard-surface layers.
        let fine = make_synthetic_layer_terrain(6, green_bc1).bake_tile_albedo_rgba(
            [0.0, 0.0, 128.0],
            16,
            &layers,
            8.0,
        );
        let fine_tarmac_px = px_at(&fine, 2, 8);
        assert!(
            fine_tarmac_px[1] > fine_tarmac_px[2].saturating_add(20),
            "Fine level-6 macro color stays authoritative, got RGB {fine_tarmac_px:?}"
        );
    }

    #[test]
    fn nz09_grey_gravel_under_green_coarse_macro_stays_neutral_grey() {
        let gravel_raw = [103, 100, 94];
        let green_macro = [66.0 / 255.0, 69.0 / 255.0, 33.0 / 255.0];
        let tex = DecodedTerrainLayerTexture::from_rgba(
            2,
            2,
            [gravel_raw[0], gravel_raw[1], gravel_raw[2], 255].repeat(4),
            [0.502, 0.502, 0.502],
        );
        let splat_patch = vec![[15u8, 15u8, 255u8]; PWS_COLOR_DIM * PWS_COLOR_DIM];
        let layers = BTreeMap::from([(15, tex)]);
        let detail = sample_splat_detail(
            &splat_patch,
            &layers,
            0.5,
            0.5,
            &DetailSample {
                wx: 1.0,
                wy: 1.0,
                repeat_m: 8.0,
                px_per_m: 4.0,
            },
        )
        .expect("gravel detail sample");
        let out = blend_macro_and_detail(Some((green_macro, 5.0)), Some(detail));
        let rgb: [u8; 3] = out.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
        assert!(
            rgb[0].abs_diff(gravel_raw[0]) <= 3
                && rgb[1].abs_diff(gravel_raw[1]) <= 3
                && rgb[2].abs_diff(gravel_raw[2]) <= 3,
            "nz_09 L15 Gravel must stay neutral warm-grey, got {rgb:?}"
        );
        assert!(
            rgb[0] >= rgb[1] && rgb[1].abs_diff(rgb[2]) <= 10,
            "nz_09 L15 Gravel must not turn olive green, got {rgb:?}"
        );
    }

    #[test]
    fn ar10_raw_grass_under_grey_coarse_macro_stays_olive_green() {
        let grass_raw = [91, 88, 51];
        let stale_plm_swatch = [0.263, 0.314, 0.180];
        let grey_macro = [99.0 / 255.0, 97.0 / 255.0, 99.0 / 255.0];
        let tex = DecodedTerrainLayerTexture::from_rgba(
            2,
            2,
            [grass_raw[0], grass_raw[1], grass_raw[2], 255].repeat(4),
            stale_plm_swatch,
        );
        let splat_patch = vec![[0u8, 0u8, 255u8]; PWS_COLOR_DIM * PWS_COLOR_DIM];
        let layers = BTreeMap::from([(0, tex)]);
        let detail = sample_splat_detail(
            &splat_patch,
            &layers,
            0.5,
            0.5,
            &DetailSample {
                wx: 1.0,
                wy: 1.0,
                repeat_m: 8.0,
                px_per_m: 4.0,
            },
        )
        .expect("grass detail sample");
        let out = blend_macro_and_detail(Some((grey_macro, 5.0)), Some(detail));
        let rgb: [u8; 3] = out.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
        assert!(
            rgb[0].abs_diff(grass_raw[0]) <= 3
                && rgb[1].abs_diff(grass_raw[1]) <= 3
                && rgb[2].abs_diff(grass_raw[2]) <= 3,
            "ar_10 L0 Grass must preserve raw .PTX olive-green without swatch tinting or grey bleed, got {rgb:?}"
        );
        assert!(
            f32::from(rgb[1]) > f32::from(rgb[2]) * 1.4,
            "ar_10 L0 Grass must stay distinctly green-olive under grey road bleed, got {rgb:?}"
        );
    }

    #[test]
    fn ee08_golden_wheat_not_darkened_by_stale_plm_swatch() {
        let wheat_raw = [111u8, 96, 61];
        let stale_dark_swatch = [0.286, 0.224, 0.212];
        let tex = DecodedTerrainLayerTexture::from_rgba(
            2,
            2,
            [wheat_raw[0], wheat_raw[1], wheat_raw[2], 255].repeat(4),
            stale_dark_swatch,
        );
        let splat_patch = vec![[1u8, 1u8, 255u8]; PWS_COLOR_DIM * PWS_COLOR_DIM];
        let layers = BTreeMap::from([(1, tex)]);
        let detail = sample_splat_detail(
            &splat_patch,
            &layers,
            0.5,
            0.5,
            &DetailSample {
                wx: 1.0,
                wy: 1.0,
                repeat_m: 8.0,
                px_per_m: 4.0,
            },
        )
        .expect("wheat detail sample");
        let rgb: [u8; 3] = detail
            .rgb
            .map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
        assert!(
            rgb[0].abs_diff(wheat_raw[0]) <= 2
                && rgb[1].abs_diff(wheat_raw[1]) <= 2
                && rgb[2].abs_diff(wheat_raw[2]) <= 2,
            "ee_08 L01 Wheat must stay golden raw .PTX (not darkened by stale .PLM swatch), got {rgb:?}"
        );
        assert!(rgb[0] > rgb[1] && rgb[1] > rgb[2]);
    }

    #[test]
    fn bilinear_splat_sampling_eliminates_hard_checkerboard_step() {
        let green = [40u8, 160, 40];
        let tan = [200u8, 170, 110];
        let layers = BTreeMap::from([
            (
                0,
                DecodedTerrainLayerTexture::from_rgba(
                    2,
                    2,
                    [green[0], green[1], green[2], 255].repeat(4),
                    [1.0; 3],
                ),
            ),
            (
                1,
                DecodedTerrainLayerTexture::from_rgba(
                    2,
                    2,
                    [tan[0], tan[1], tan[2], 255].repeat(4),
                    [1.0; 3],
                ),
            ),
        ]);
        let mut splat_patch = vec![[1u8, 1u8, 255u8]; PWS_COLOR_DIM * PWS_COLOR_DIM];
        for row in 0..PWS_COLOR_DIM {
            splat_patch[row * PWS_COLOR_DIM + 10] = [0, 0, 255];
        }
        let sample = DetailSample {
            wx: 1.0,
            wy: 1.0,
            repeat_m: 8.0,
            px_per_m: 4.0,
        };
        let green_lin = srgb_to_linear_rgb(green.map(|c| f32::from(c) / 255.0));
        let tan_lin = srgb_to_linear_rgb(tan.map(|c| f32::from(c) / 255.0));
        for frac in [0.25f32, 0.50, 0.75] {
            let u = (10.5 + frac) / PWS_COLOR_DIM as f32;
            let v = 10.5 / PWS_COLOR_DIM as f32;
            let got = sample_splat_detail(&splat_patch, &layers, u, v, &sample)
                .expect("interpolated splat sample");
            let got_lin = srgb_to_linear_rgb(got.rgb);
            for c in 0..3 {
                let expected = green_lin[c] * (1.0 - frac) + tan_lin[c] * frac;
                assert!(
                    (got_lin[c] - expected).abs() < 0.015,
                    "frac={frac} channel {c}: expected linear {expected:.4}, got {:.4}",
                    got_lin[c]
                );
            }
        }

        // Adjacent 68x68 splat tiles with matching 2-texel borders must blend seamlessly across x=32.
        let mut splat_west = vec![[0u8, 0u8, 255u8]; PWS_SPLAT_DIM * PWS_SPLAT_DIM];
        let mut splat_east = vec![[1u8, 1u8, 255u8]; PWS_SPLAT_DIM * PWS_SPLAT_DIM];
        for r in 0..PWS_SPLAT_DIM {
            splat_west[r * PWS_SPLAT_DIM + 66] = [1, 1, 255];
            splat_west[r * PWS_SPLAT_DIM + 67] = [1, 1, 255];
            splat_east[r * PWS_SPLAT_DIM] = [0, 0, 255];
            splat_east[r * PWS_SPLAT_DIM + 1] = [0, 0, 255];
        }
        let mk_tile = |index, x0_m, splat| PwsSplatTile {
            node: PwsNode {
                index,
                level: 7,
                x0_m,
                y0_m: 0.0,
                size_m: 32.0,
                offset: 0,
                compressed_size: 1,
            },
            splat,
        };
        let field_tiles = [mk_tile(1, 0.0, splat_west), mk_tile(2, 32.0, splat_east)];
        let field = SplatField::build(&field_tiles, [0.0, 0.0, 64.0]);
        let west_edge = sample_splat_detail_taps(
            field.sample_taps(0.499, 0.25, 31.99, 16.0).expect("west"),
            &layers,
            &sample,
        )
        .expect("west detail");
        let east_edge = sample_splat_detail_taps(
            field.sample_taps(0.501, 0.25, 32.01, 16.0).expect("east"),
            &layers,
            &sample,
        )
        .expect("east detail");
        for c in 0..3 {
            let expected = f32::midpoint(green_lin[c], tan_lin[c]);
            assert!(
                (srgb_to_linear(west_edge.rgb[c]) - expected).abs() < 0.03
                    && (srgb_to_linear(east_edge.rgb[c]) - expected).abs() < 0.03
                    && (west_edge.rgb[c] - east_edge.rgb[c]).abs() < 0.03,
                "tile-edge seam at x=32 channel {c}: west={} east={}",
                west_edge.rgb[c],
                east_edge.rgb[c]
            );
        }
    }

    #[test]
    fn macro_agreement_modulates_luma_and_fades_smoothly_across_levels_5_to_6() {
        // Matching-chroma grass shadow darkens smoothly via low-frequency macro AO.
        let grass_detail = DetailBlendSample {
            rgb: [90.0 / 255.0, 95.0 / 255.0, 55.0 / 255.0],
            mean_rgb: [90.0 / 255.0, 95.0 / 255.0, 55.0 / 255.0],
            hard_surface_weight: 0.0,
        };
        let shadow_macro = [55.0 / 255.0, 58.0 / 255.0, 34.0 / 255.0];
        let shaded = blend_macro_and_detail(Some((shadow_macro, 5.0)), Some(grass_detail));
        assert!(
            shaded[1] < grass_detail.rgb[1] && shaded[1] > shadow_macro[1],
            "Matching-chroma shadow macro should gently modulate luma, got {shaded:?}"
        );

        // Smooth fade between level 5 and level 6 avoids hard seams across tile borders.
        let hard_grey = DetailBlendSample {
            rgb: [0.4, 0.4, 0.4],
            mean_rgb: [0.4, 0.4, 0.4],
            hard_surface_weight: 1.0,
        };
        let macro_green = [0.26, 0.24, 0.13];
        let at_5 = blend_macro_and_detail(Some((macro_green, 5.0)), Some(hard_grey));
        let at_55 = blend_macro_and_detail(Some((macro_green, 5.5)), Some(hard_grey));
        let at_6 = blend_macro_and_detail(Some((macro_green, 6.0)), Some(hard_grey));
        assert!(
            at_5[2] > at_55[2] && at_55[2] > at_6[2],
            "level 5.5 blend ({at_55:?}) must interpolate smoothly between level 5 ({at_5:?}) and 6 ({at_6:?})"
        );
    }

    #[test]
    fn triangulate_composite_flips_quad_diagonal_along_ridge_and_keeps_upward_normals() {
        // Diagonal shoreline/cliff rising toward (x=0, y=0) with flat water along (v10, v01, v11).
        // Cell (0,0): h00=10, h10=0, h01=0, h11=0 -> |h00-h11|=10 > |h10-h01|=0 -> split (v10, v01).
        // Cell (1,0): h00=0, h10=0, h01=0, h11=10 -> |h00-h11|=10 > |h10-h01|=0 -> split (v10, v01).
        // Cell (0,1): h00=0, h10=0, h01=0, h11=0  -> tie picks (v00, v11).
        // Cell (1,1): h00=0, h10=10, h01=10, h11=10 -> |h00-h11|=10 > |h10-h01|=0 -> split (v10, v01).
        // Construct a 3x3 grid (2x2 quads) covering both diagonals cleanly.
        let grid_n = 3usize;
        #[rustfmt::skip]
        let comp_h = [
            10.0, 0.0,  0.0, // row 0 (y=0)
             0.0, 0.0, 10.0, // row 1 (y=2)
             0.0, 10.0, 10.0, // row 2 (y=4)
        ];
        let cell_layers = [0u8; 4];
        let (positions, triangles, _) =
            triangulate_composite(0.0, 0.0, 2.0, grid_n, &comp_h, &cell_layers);
        assert_eq!(triangles.len(), 8);

        // Cell (0,0): v00=0(10), v10=1(0), v01=3(0), v11=4(0) -> flipped (1,3) diagonal.
        assert_eq!(&triangles[0..2], &[[0, 1, 3], [1, 4, 3]]);
        // Cell (1,0): v00=1(0), v10=2(0), v01=4(0), v11=5(10) -> |0-10|=10 > |0-0|=0 -> flipped (2,4).
        assert_eq!(&triangles[2..4], &[[1, 2, 4], [2, 5, 4]]);
        // Cell (0,1): v00=3(0), v10=4(0), v01=6(0), v11=7(10) -> flipped (4,6).
        assert_eq!(&triangles[4..6], &[[3, 4, 6], [4, 7, 6]]);
        // Cell (1,1): v00=4(0), v10=5(10), v01=7(10), v11=8(10) -> flipped (5,7).
        assert_eq!(&triangles[6..8], &[[4, 5, 7], [5, 8, 7]]);

        // Every triangle keeps CCW +Z upward normal and every interior edge is shared cleanly.
        let mut edge_counts = std::collections::HashMap::<(u32, u32), i32>::new();
        for &[i0, i1, i2] in &triangles {
            let a = positions[i0 as usize];
            let b = positions[i1 as usize];
            let c = positions[i2 as usize];
            let nz = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            assert!(nz > 0.0, "expected CCW +Z normal, got nz={nz}");
            for (u, v) in [(i0, i1), (i1, i2), (i2, i0)] {
                if u < v {
                    *edge_counts.entry((u, v)).or_insert(0) += 1;
                } else {
                    *edge_counts.entry((v, u)).or_insert(0) -= 1;
                }
            }
        }
        // Only the 8 outer perimeter edges may remain unpaired (count == ±1); interior shared edges cancel to 0.
        let open_edges: Vec<_> = edge_counts.iter().filter(|&(_, &c)| c != 0).collect();
        assert_eq!(open_edges.len(), 8, "open edges: {open_edges:?}");
        // Verify ridge-aligned cell (1,0) also has a flat water triangle (z == 0 everywhere).
        assert!(
            triangles[2]
                .iter()
                .all(|&vi| positions[vi as usize][2] == 0.0)
        );

        // Opposite diagonal ridge: |h00-h11|=0 <= |h10-h01|=10 keeps (v00, v11).
        let opp_h = [0.0, 10.0, 0.0, 0.0];
        let (_, opp_tris, _) = triangulate_composite(0.0, 0.0, 2.0, 2, &opp_h, &[0u8]);
        assert_eq!(opp_tris, vec![[0, 1, 3], [0, 3, 2]]);
    }
}
