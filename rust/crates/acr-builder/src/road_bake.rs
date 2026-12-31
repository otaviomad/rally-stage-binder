//! Hybrid road-into-terrain overlay baker.
//!
//! Rasterizes ground-level `.PRM` road surfaces (diffuse + tangent-space normal + WRCG
//! `vcol.A` edge fade + `.PLM` route tyre marks) directly into the baked `M_Simple` 128 m
//! terrain tiles with a union-mask `0.8 m` organic fringe so road-to-road junctions stay solid
//! asphalt while outer road-to-terrain borders feather smoothly into each stage's own `.PWS`
//! ground biome.

use glam::{Mat4, Vec3};
use std::collections::{BTreeMap, HashMap, HashSet};
use wrcg_formats::WrcgFs;
use wrcg_formats::pkg::PkgCollection;
use wrcg_formats::ptx::{decode_surface_rgba8, read_ptx};
use wrcg_formats::route::RoutePoint;
use wrcg_formats::stage_extract::{ExtractedPrmAsset, PrmSourceKind};
use wrcg_formats::terrain_extract::ExtractedTerrain;
use wrcg_formats::values::resolve_data_uri;

use crate::pipeline_pkg::{compute_prm_slot_uv_scale, select_prm_texture_uris};
use crate::terrain::{PrmJunctionConformer, TerrainSurfaceSampler, WorldTri};

/// Outer road-to-terrain fringe width (meters) for crisp tarmac/asphalt/concrete roads.
pub const ROAD_TILE_OVERLAY_FRINGE_M: f32 = 0.30;
/// Outer road-to-terrain fringe width (meters) for tarmac/asphalt/concrete roads.
pub const ROAD_TARMAC_OVERLAY_FRINGE_M: f32 = ROAD_TILE_OVERLAY_FRINGE_M;
/// Outer road-to-terrain fringe width (meters) for soft organic gravel/dirt roads.
pub const ROAD_GRAVEL_OVERLAY_FRINGE_M: f32 = 2.00;
/// Outer road-to-terrain fringe width (meters) for soft organic snow roads.
pub const ROAD_SNOW_OVERLAY_FRINGE_M: f32 = 1.50;
/// Widest outer road-to-terrain fringe across all surface classes (for tile proximity queries).
pub const ROAD_MAX_OVERLAY_FRINGE_M: f32 = ROAD_GRAVEL_OVERLAY_FRINGE_M;
/// Full-strength baked road collar (meters) extending outside trimmed Section 1 before feathering.
pub const ROAD_SECTION1_COLLAR_M: f32 = 0.08;
/// Smooth organic world-space noise modulation (`±m`) for crisp tarmac/asphalt/concrete borders.
pub const ROAD_FRINGE_NOISE_M: f32 = 0.02;
/// Smooth organic world-space noise modulation (`±m`) for tarmac/asphalt/concrete borders.
pub const ROAD_TARMAC_FRINGE_NOISE_M: f32 = ROAD_FRINGE_NOISE_M;
/// Smooth organic world-space noise modulation (`±m`) for gravel/dirt borders.
pub const ROAD_GRAVEL_FRINGE_NOISE_M: f32 = 0.35;
/// Smooth organic world-space noise modulation (`±m`) for snow borders.
pub const ROAD_SNOW_FRINGE_NOISE_M: f32 = 0.12;
/// Ground-level vs elevated bridge/overpass road height threshold (meters).
pub const ELEVATED_ROAD_THRESHOLD_M: f32 = 2.5;
/// Hysteresis elevation (meters) used by [`classify_prm_tri_zones_coherent`] to keep bridge
/// abutment ramps connected to their core `ElevatedBridge` span without swallowing ground roads.
pub const BRIDGE_ABUTMENT_HYSTERESIS_M: f32 = 1.8;
/// Maximum height above terrain (meters) of an inner road triangle that counts as ground support
/// for adjacent cliffside/retaining-wall outer lane triangles in [`classify_prm_tri_zones_coherent`].
const CLIFFSIDE_GROUND_SUPPORT_MAX_M: f32 = 1.0;
/// Maximum overhang height (meters) kept `Ground` when directly vertex-connected to ground-supported
/// road triangles or carrying a vertex resting on terrain (`dz <= 1.0 m`) in the same cross-section
/// (retaining-wall/cliff edges stay intact while detached/full-width viaduct spans remain `ElevatedBridge`).
const CLIFFSIDE_EDGE_MAX_HEIGHT_M: f32 = 7.0;
/// Tunnel cover depth (meters): road floors buried deeper than this below terrain on all three
/// corners are skipped from terrain road-bake so tunnel roads are not painted onto the hill above.
pub const TUNNEL_COVER_M: f32 = 3.0;
/// Planar world-space UV tile size (meters) for crossing/junction triangles with zero UVs.
pub const PLANAR_ROAD_UV_TILE_M: f32 = 4.0;
/// Default world-space tile size (meters) for WRCG procedural `MaterialWorldMap` layers
/// (`Tiling = 0.1` -> one repeat per `10 m`, matching legacy `WS_TILE_M`).
pub const DEFAULT_WORLD_ROAD_TILE_M: f32 = 10.0;
/// Fallback road-space UV density (`1 / 7 m`) when a triangle has degenerate UV/world area.
const FALLBACK_ROAD_UV_PER_M: f32 = 1.0 / 7.0;
/// Default V-scale applied to `Section1RoadTri.uv0[..][1]` when binding a `2x`-taller
/// `2048×4096` detiled `MI_<Stage>RoadSimple` strip (`14.6 m` repeat, `3.56 mm/px` grain kept).
pub const ROAD_SIMPLE_V_SCALE: f32 = 0.5;
/// Default separable high-pass detrending sigma (pixels) preserving the 1D U-profile (dark
/// crumbled edges + crown) and `sigma <= 4 px` pebble grain while attenuating meandering mid-band
/// waves on tarmac/asphalt/concrete diffuse `B` and tangent-space normal `N` textures.
pub const ROAD_DETREND_SIGMA_PX: f32 = 20.0;
/// Detrending sigma for gravel/dirt roads (`0.0` disables high-pass bleaching so rocky
/// micro-contrast and natural tonal variation survive untouched).
pub const ROAD_GRAVEL_DETREND_SIGMA_PX: f32 = 0.0;
/// Detrending sigma for snow roads (`0.0` preserves snowbank and rut shading).
pub const ROAD_SNOW_DETREND_SIGMA_PX: f32 = 0.0;
/// Edge-band tint strength blending outer gravel/dirt road pixels toward adjacent soil albedo.
const ROAD_GRAVEL_EDGE_TINT_BLEND: f32 = 0.82;
/// Terrain `M_Simple` `Global_ColorIntensity` applied to `Section 0` tiles (`MI_*Terrain_*`).
/// Matched 1:1 with `Section 1` `MI_*RoadSimple` (`1.00`) so terrain hills, snowbanks, and road
/// shoulders never wash out or brighten above the road mesh.
pub(crate) const TERRAIN_GLOBAL_COLOR_INTENSITY: f32 = 1.00;
/// Chromaticity blend strength pulling gravel toward the stage's own mean `.PWS` terrain albedo.
/// Disabled (`0.00`) to preserve WRCG's authored gravel road hues (e.g. Kenya red terracotta,
/// Estonia yellow sand, NZ neutral grey) instead of muddying them toward green grass/savanna;
/// Iter 16 keeps it at `0.00` because `gr_05` edge continuity belongs in `M_RoadSurface_Layered`
/// height+noise external blending rather than tinting gravel toward green terrain.
pub(crate) const GRAVEL_ROAD_CHROMA_HARMONIZE_STRENGTH: f32 = 0.00;
/// Edge-band tint strength blending outer snow road pixels toward adjacent terrain albedo.
const ROAD_SNOW_EDGE_TINT_BLEND: f32 = 0.35;
/// Maximum number of distinct stage road-space variants blended into the `2x`-taller strip.
const ROAD_DETREND_MAX_VARIANTS: usize = 4;
/// Maximum number of distinct per-surface `MI_<Stage>RoadSimple*` material slots preserved on
/// `Section 1` (`0` = primary, `1..MAX_ROAD_SIMPLE_SLOTS` = secondary surfaces, overflow -> `0`).
pub const MAX_ROAD_SIMPLE_SLOTS: usize = 16;
/// Interior U-band (`[0.15, 0.85]`) used to compare candidate variants without edge/curb bias.
const ROAD_VARIANT_INTERIOR_U_MIN: f32 = 0.15;
const ROAD_VARIANT_INTERIOR_U_MAX: f32 = 0.85;
/// Maximum allowed relative difference in raw interior mean luma vs the primary variant.
const ROAD_VARIANT_MAX_LUMA_REL_DIFF: f32 = 0.20;
/// Maximum allowed relative difference in interior fine-grain residual std vs the primary variant.
const ROAD_VARIANT_MAX_GRAIN_STD_REL_DIFF: f32 = 0.35;
/// Maximum allowed relative difference in interior paired normal slope RMS vs the primary variant.
const ROAD_VARIANT_MAX_NORMAL_SLOPE_REL_DIFF: f32 = 0.35;
/// Box-blur radius (`7x7` window) separating fine pebble grain from mid-band waves.
const ROAD_VARIANT_GRAIN_BLUR_RADIUS: usize = 3;
/// Downsampled road coverage mask cell size (meters) before bilinear upsampling.
pub const ROAD_OVERLAY_MASK_CELL_M: f32 = 0.25;
/// Maximum probe distance (meters) used when feathering trimmed `sub1` shoulders so wide
/// concrete/tarmac shoulders (`~1.14..1.75 m`) feather across their full width instead of
/// clamping at `0.30 m`.
const ROAD_SHOULDER_MAX_PROBE_M: f32 = 2.50;
/// Extra mask/scene padding (meters) around a 128 m tile to avoid false road-edge boundaries
/// (exact multiple of `ROAD_OVERLAY_MASK_CELL_M = 0.25` and `>= ROAD_SHOULDER_MAX_PROBE_M + 0.25`).
const ROAD_OVERLAY_PAD_M: f32 = 2.75;
/// Maximum alpha-weighted blend strength when compositing optional WRCG `MaterialTireMap` overlays
/// (`TARMAC_USURES_A` / `DAMAGEMARKS_ASPHALT_CRACKS_01`) into `RoadSimple` strips (skipped for
/// `COBBLE` / `PAVE` masonry surfaces).
const TIRE_MAP_COMPOSITE_STRENGTH: f32 = 0.45;
/// Spatial grid cell size (meters) over the stage's ground-level road triangles.
const ROAD_GRID_CELL_M: f32 = 4.0;
/// Twin wheel-track offset from route centerline (meters).
const TYRE_TRACK_OFFSET_M: f32 = 0.80;
/// Wheel-track half width sigma-like scale (meters); total track width ~0.45 m.
const TYRE_TRACK_SIGMA_M: f32 = 0.20;
/// Maximum rubber darkening multiplier (`1 - 0.12 = 0.88`, matching legacy `DARKEN 0.85`).
const TYRE_MARK_DARKEN: f32 = 0.12;

const FALLBACK_ROAD_RGB: [f32; 3] = [46.0, 44.0, 43.0];
const INF_DIST: f32 = 1.0e9;

/// Unified partition zone for a `.PRM` road triangle against the **raw** (pre-conformed) terrain.
///
/// Every road triangle belongs to exactly one zone so `Ground ∪ ElevatedBridge ∪ BuriedTunnel`
/// covers 100% of triangles with zero checkerboard holes and zero missing tunnel floors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrmTriZone {
    /// Emitted in `Section 1` and baked/conformed on terrain tiles.
    Ground,
    /// Elevated bridge/viaduct (`cz - tz > ELEVATED_ROAD_THRESHOLD_M`, plus coherent abutments).
    ElevatedBridge,
    /// Road floor buried inside terrain (`tz - cz > TUNNEL_COVER_M` at all three corners).
    BuriedTunnel,
}

/// Surface material family controlling road-to-terrain verge feathering, noise, edge tinting,
/// and whether high-pass detrending is applied to road textures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RoadSurfaceClass {
    #[default]
    Tarmac,
    GravelOrDirt,
    Snow,
}

/// Surface-aware verge and detrend policy derived from [`RoadSurfaceClass`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoadVergePolicy {
    pub fringe_m: f32,
    pub section1_collar_m: f32,
    pub noise_m: f32,
    pub detrend_sigma_px: f32,
    pub edge_tint_blend: f32,
}

impl RoadSurfaceClass {
    /// Classify a WRCG road diffuse URI into tarmac/asphalt/concrete, gravel/dirt, or snow.
    #[must_use]
    pub fn classify_uri(uri: Option<&str>) -> Self {
        let Some(raw) = uri else {
            return Self::Tarmac;
        };
        let up = raw.to_ascii_uppercase();
        if up.contains("SNOW") || up.contains("ICE") {
            Self::Snow
        } else if up.contains("COBBLE") {
            // Match masonry paving before color adjectives like "SANDY_BROWN".
            Self::Tarmac
        } else if up.contains("GRAVEL")
            || up.contains("DIRT")
            || up.contains("SAND")
            || up.contains("MUD")
            || up.contains("EARTH")
            || up.contains("SOIL")
            || up.contains("OFF_ROAD")
            || up.contains("OFFROAD")
        {
            Self::GravelOrDirt
        } else {
            Self::Tarmac
        }
    }

    #[must_use]
    pub const fn is_tarmac(self) -> bool {
        matches!(self, Self::Tarmac)
    }

    #[must_use]
    pub const fn verge_policy(self) -> RoadVergePolicy {
        match self {
            Self::Tarmac => RoadVergePolicy {
                fringe_m: ROAD_TARMAC_OVERLAY_FRINGE_M,
                section1_collar_m: ROAD_SECTION1_COLLAR_M,
                noise_m: ROAD_TARMAC_FRINGE_NOISE_M,
                detrend_sigma_px: ROAD_DETREND_SIGMA_PX,
                edge_tint_blend: 0.0,
            },
            Self::GravelOrDirt => RoadVergePolicy {
                fringe_m: ROAD_GRAVEL_OVERLAY_FRINGE_M,
                section1_collar_m: 0.0,
                noise_m: ROAD_GRAVEL_FRINGE_NOISE_M,
                detrend_sigma_px: ROAD_GRAVEL_DETREND_SIGMA_PX,
                edge_tint_blend: ROAD_GRAVEL_EDGE_TINT_BLEND,
            },
            Self::Snow => RoadVergePolicy {
                fringe_m: ROAD_SNOW_OVERLAY_FRINGE_M,
                section1_collar_m: ROAD_SECTION1_COLLAR_M,
                noise_m: ROAD_SNOW_FRINGE_NOISE_M,
                detrend_sigma_px: ROAD_SNOW_DETREND_SIGMA_PX,
                edge_tint_blend: ROAD_SNOW_EDGE_TINT_BLEND,
            },
        }
    }
}

#[inline]
fn sample_raw_terrain_z(
    raw_terrain_sampler: &TerrainSurfaceSampler,
    terrain: &ExtractedTerrain,
    x: f32,
    y: f32,
) -> f32 {
    raw_terrain_sampler
        .sample_z(x, y)
        .unwrap_or_else(|| terrain.sample_height_2m(x, y))
}

/// Classify a single world-space `.PRM` triangle against the **raw** (pre-conformed) terrain
/// using identical `sample_height_2m` fallback everywhere (`road_bake` and Wave 2 `pipeline_pkg`).
#[must_use]
pub fn classify_prm_tri_zone(
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    raw_terrain_sampler: &TerrainSurfaceSampler,
    terrain: &ExtractedTerrain,
) -> PrmTriZone {
    let cx = (a[0] + b[0] + c[0]) / 3.0;
    let cy = (a[1] + b[1] + c[1]) / 3.0;
    let cz = (a[2] + b[2] + c[2]) / 3.0;
    if is_elevated_road_height(
        cz,
        sample_raw_terrain_z(raw_terrain_sampler, terrain, cx, cy),
    ) {
        return PrmTriZone::ElevatedBridge;
    }
    if sample_raw_terrain_z(raw_terrain_sampler, terrain, a[0], a[1]) - a[2] > TUNNEL_COVER_M
        && sample_raw_terrain_z(raw_terrain_sampler, terrain, b[0], b[1]) - b[2] > TUNNEL_COVER_M
        && sample_raw_terrain_z(raw_terrain_sampler, terrain, c[0], c[1]) - c[2] > TUNNEL_COVER_M
    {
        return PrmTriZone::BuriedTunnel;
    }
    PrmTriZone::Ground
}

fn build_tri_edge_adjacency(tris: &[WorldTri]) -> Vec<Vec<usize>> {
    type EdgeKey = ((i64, i64, i64), (i64, i64, i64));
    let mut edge_owners: HashMap<EdgeKey, Vec<usize>> = HashMap::new();
    for (ti, &(a, b, c)) in tris.iter().enumerate() {
        let qa = quant_xyz_cm(a);
        let qb = quant_xyz_cm(b);
        let qc = quant_xyz_cm(c);
        if qa == qb && qb == qc {
            continue;
        }
        for (p, q) in [(qa, qb), (qb, qc), (qc, qa)] {
            if p == q {
                continue;
            }
            let key = if p < q { (p, q) } else { (q, p) };
            edge_owners.entry(key).or_default().push(ti);
        }
    }
    let mut adj = vec![Vec::new(); tris.len()];
    for owners in edge_owners.values() {
        if owners.len() < 2 {
            continue;
        }
        for &a in owners {
            for &b in owners {
                if a != b && !adj[a].contains(&b) {
                    adj[a].push(b);
                }
            }
        }
    }
    adj
}

/// Classify all triangles of a `.PRM` submesh cohesively against `raw_terrain_sampler` (with
/// identical `sample_height_2m` fallback), eliminating checkerboard holes at bridge abutments and
/// isolated single-triangle notches in bridge decks or tunnel floors.
#[must_use]
pub fn classify_prm_tri_zones_coherent(
    tris: &[WorldTri],
    raw_terrain_sampler: &TerrainSurfaceSampler,
    terrain: &ExtractedTerrain,
) -> Vec<PrmTriZone> {
    if tris.is_empty() {
        return Vec::new();
    }
    let mut zones = Vec::with_capacity(tris.len());
    let mut centroid_dz = Vec::with_capacity(tris.len());
    for &(a, b, c) in tris {
        let cx = (a[0] + b[0] + c[0]) / 3.0;
        let cy = (a[1] + b[1] + c[1]) / 3.0;
        let cz = (a[2] + b[2] + c[2]) / 3.0;
        centroid_dz.push(cz - sample_raw_terrain_z(raw_terrain_sampler, terrain, cx, cy));
        zones.push(classify_prm_tri_zone(a, b, c, raw_terrain_sampler, terrain));
    }

    // Pass 0: Keep cliffside/retaining-wall outer road triangles (dz <= 7.0 m) as `Ground` when
    // they either share a vertex directly with a ground-supported road triangle (centroid
    // dz <= 1.0 m) or carry a vertex resting on ground (v_dz <= 1.0 m), preventing holes in
    // drivable outer lanes (e.g. Monte Carlo cliff walls) while leaving detached/full-width
    // viaduct spans (all vertices > 1.0 m above terrain) and > 7.0 m edges as `ElevatedBridge`.
    let mut ground_support_verts: HashSet<(i64, i64, i64)> = HashSet::new();
    for (i, &(a, b, c)) in tris.iter().enumerate() {
        if zones[i] == PrmTriZone::Ground && centroid_dz[i] <= CLIFFSIDE_GROUND_SUPPORT_MAX_M {
            ground_support_verts.insert(quant_xyz_cm(a));
            ground_support_verts.insert(quant_xyz_cm(b));
            ground_support_verts.insert(quant_xyz_cm(c));
        }
    }
    let mut cliffside_pinned = vec![false; tris.len()];
    for (i, &(a, b, c)) in tris.iter().enumerate() {
        if zones[i] == PrmTriZone::BuriedTunnel || centroid_dz[i] > CLIFFSIDE_EDGE_MAX_HEIGHT_M {
            continue;
        }
        let needs_guard =
            zones[i] == PrmTriZone::ElevatedBridge || centroid_dz[i] > BRIDGE_ABUTMENT_HYSTERESIS_M;
        if !needs_guard {
            continue;
        }
        let touches_ground_tri = ground_support_verts.contains(&quant_xyz_cm(a))
            || ground_support_verts.contains(&quant_xyz_cm(b))
            || ground_support_verts.contains(&quant_xyz_cm(c));
        let has_grounded_vert = touches_ground_tri
            || [a, b, c].into_iter().any(|p| {
                p[2] - sample_raw_terrain_z(raw_terrain_sampler, terrain, p[0], p[1])
                    <= CLIFFSIDE_GROUND_SUPPORT_MAX_M
            });
        if has_grounded_vert {
            zones[i] = PrmTriZone::Ground;
            cliffside_pinned[i] = true;
        }
    }

    let adj = build_tri_edge_adjacency(tris);

    // Pass 1: Hysteresis flood-fill across connected bridge abutment triangles still well above
    // terrain (> BRIDGE_ABUTMENT_HYSTERESIS_M) so bridge decks terminate along a clean seam.
    let mut queue: Vec<usize> = zones
        .iter()
        .enumerate()
        .filter_map(|(i, &z)| (z == PrmTriZone::ElevatedBridge).then_some(i))
        .collect();
    while let Some(cur) = queue.pop() {
        for &nb in &adj[cur] {
            if !cliffside_pinned[nb]
                && zones[nb] == PrmTriZone::Ground
                && centroid_dz[nb] > BRIDGE_ABUTMENT_HYSTERESIS_M
            {
                zones[nb] = PrmTriZone::ElevatedBridge;
                queue.push(nb);
            }
        }
    }

    // Pass 2: Close isolated Ground notches flanked on >= 2 of 3 edges by ElevatedBridge or
    // BuriedTunnel triangles.
    for _ in 0..2 {
        let prev = zones.clone();
        let mut changed = false;
        for (i, slot) in zones.iter_mut().enumerate() {
            if *slot != PrmTriZone::Ground || cliffside_pinned[i] {
                continue;
            }
            let mut bridge_n = 0usize;
            let mut tunnel_n = 0usize;
            for &nb in &adj[i] {
                match prev[nb] {
                    PrmTriZone::ElevatedBridge => bridge_n += 1,
                    PrmTriZone::BuriedTunnel => tunnel_n += 1,
                    PrmTriZone::Ground => {}
                }
            }
            if bridge_n >= 2 {
                *slot = PrmTriZone::ElevatedBridge;
                changed = true;
            } else if tunnel_n >= 2 {
                *slot = PrmTriZone::BuriedTunnel;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    zones
}

/// True when a road triangle elevation is ground-level: not an elevated bridge/overpass and not
/// a tunnel floor buried deeper than [`TUNNEL_COVER_M`] below terrain. Recessed road cuts
/// (`road_z < terrain_z`) always bake into the terrain and conform it flush to the road.
#[must_use]
pub fn is_ground_level_road_height(road_z: f32, terrain_z: f32) -> bool {
    road_z - terrain_z <= ELEVATED_ROAD_THRESHOLD_M && terrain_z - road_z <= TUNNEL_COVER_M
}

/// True when a road triangle is an elevated bridge/viaduct (`z_road - z_terrain > 2.5 m`).
#[must_use]
pub fn is_elevated_road_height(road_z: f32, terrain_z: f32) -> bool {
    road_z - terrain_z > ELEVATED_ROAD_THRESHOLD_M
}

/// Decoded RGBA8 road texture with a box-filtered mip pyramid for alias-free bilinear sampling.
#[derive(Debug, Clone)]
pub struct RoadTexture {
    pub width: usize,
    pub height: usize,
    levels: Vec<Vec<u8>>,
}

impl RoadTexture {
    #[must_use]
    pub fn from_rgba(width: usize, height: usize, rgba: Vec<u8>) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let levels = build_road_mip_chain(width, height, rgba);
        Self {
            width,
            height,
            levels,
        }
    }

    fn mip_level(&self, lod: f32) -> (usize, usize, &[u8]) {
        let last = self.levels.len().saturating_sub(1);
        let lvl = (lod.max(0.0).floor() as usize).min(last);
        let w = (self.width >> lvl).max(1);
        let h = (self.height >> lvl).max(1);
        (w, h, &self.levels[lvl])
    }
}

fn build_road_mip_chain(width: usize, height: usize, rgba: Vec<u8>) -> Vec<Vec<u8>> {
    let mut levels = vec![rgba];
    let (mut w, mut h) = (width, height);
    while w > 1 || h > 1 {
        let nw = (w / 2).max(1);
        let nh = (h / 2).max(1);
        let src = &levels[levels.len() - 1];
        let mut next = vec![255u8; nw * nh * 4];
        for y in 0..nh {
            let y0 = (y * 2).min(h - 1);
            let y1 = (y * 2 + 1).min(h - 1);
            for x in 0..nw {
                let x0 = (x * 2).min(w - 1);
                let x1 = (x * 2 + 1).min(w - 1);
                let p00 = (y0 * w + x0) * 4;
                let p10 = (y0 * w + x1) * 4;
                let p01 = (y1 * w + x0) * 4;
                let p11 = (y1 * w + x1) * 4;
                let dst = (y * nw + x) * 4;
                for c in 0..4 {
                    let sum = u16::from(src[p00 + c])
                        + u16::from(src[p10 + c])
                        + u16::from(src[p01 + c])
                        + u16::from(src[p11 + c]);
                    next[dst + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        levels.push(next);
        w = nw;
        h = nh;
    }
    levels
}

#[derive(Debug, Clone)]
struct RoadBakeTri {
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    uva: [f32; 2],
    uvb: [f32; 2],
    uvc: [f32; 2],
    alpha: [f32; 3],
    diffuse: u32,
    normal: u32,
    /// `0.0` = road-space barycentric UVs; `> 0.0` = planar world XY tiling at this many meters/repeat.
    world_uv_tile_m: f32,
    /// Texture UV units per world meter (drives mip LOD selection).
    uv_per_m: f32,
}

/// Fallback road-space UV repeat size (meters) when a Section 1 triangle has degenerate zero UVs.
const SECTION1_FALLBACK_UV_TILE_M: f32 = 7.3;
/// Interior U crop span (`0.85 - 0.15 = 0.70`) shared by `crop_interior_u_rgba` and planar UVs.
const ROAD_VARIANT_INTERIOR_U_SPAN: f32 = ROAD_VARIANT_INTERIOR_U_MAX - ROAD_VARIANT_INTERIOR_U_MIN;
/// Horizontal proximity radius (meters) within which a tarmac outer edge triangle or shoulder
/// vertex is treated as bounded by a retaining wall or curb (staying in `Section 1` at `w = 1.0`).
pub(crate) const WALL_CURB_TARMAC_EDGE_RADIUS_M: f32 = 2.40;
const WALL_CURB_GRID_CELL_M: f32 = 2.0;
const WALL_CURB_Z_PAD_M: f32 = 2.5;

struct WallCurbTriEntry {
    pts_xy: [[f32; 2]; 3],
    min_z: f32,
    max_z: f32,
}

/// 2D+Z spatial index over retaining-wall and curb footprint triangles (`WALL_*`, `JP_WALL_*`,
/// spline walls, curbs, sidewalks/gutters) shared by `road_bake` and `pipeline_pkg`.
pub(crate) struct WallCurbProximityGrid {
    tris: Vec<WallCurbTriEntry>,
    grid: HashMap<(i32, i32), Vec<u32>>,
}

fn wall_curb_point_to_seg_xy_dist_sq(px: f32, py: f32, a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    let t = if len2 > 1e-8 {
        (((px - a[0]) * abx + (py - a[1]) * aby) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = px - (a[0] + abx * t);
    let dy = py - (a[1] + aby * t);
    dx * dx + dy * dy
}

fn wall_curb_point_in_tri_xy(px: f32, py: f32, a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let d1 = (px - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (py - b[1]);
    let d2 = (px - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (py - c[1]);
    let d3 = (px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1]);
    let has_neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
    let has_pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
    !(has_neg && has_pos)
}

impl WallCurbProximityGrid {
    pub(crate) fn build(wall_curb_tris: &[WorldTri]) -> Self {
        let mut tris = Vec::with_capacity(wall_curb_tris.len());
        let mut grid: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for &(a, b, c) in wall_curb_tris {
            let min_x = a[0].min(b[0]).min(c[0]);
            let max_x = a[0].max(b[0]).max(c[0]);
            let min_y = a[1].min(b[1]).min(c[1]);
            let max_y = a[1].max(b[1]).max(c[1]);
            let min_z = a[2].min(b[2]).min(c[2]);
            let max_z = a[2].max(b[2]).max(c[2]);
            let idx = tris.len() as u32;
            tris.push(WallCurbTriEntry {
                pts_xy: [[a[0], a[1]], [b[0], b[1]], [c[0], c[1]]],
                min_z,
                max_z,
            });
            let cx0 = (min_x / WALL_CURB_GRID_CELL_M).floor() as i32;
            let cx1 = (max_x / WALL_CURB_GRID_CELL_M).floor() as i32;
            let cy0 = (min_y / WALL_CURB_GRID_CELL_M).floor() as i32;
            let cy1 = (max_y / WALL_CURB_GRID_CELL_M).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    grid.entry((cx, cy)).or_default().push(idx);
                }
            }
        }
        Self { tris, grid }
    }

    #[must_use]
    pub(crate) fn is_near_xy_z(&self, wx: f32, wy: f32, wz: f32, radius_m: f32) -> bool {
        if self.tris.is_empty() {
            return false;
        }
        let r2 = radius_m * radius_m;
        let cell_r = (radius_m / WALL_CURB_GRID_CELL_M).ceil() as i32;
        let cx = (wx / WALL_CURB_GRID_CELL_M).floor() as i32;
        let cy = (wy / WALL_CURB_GRID_CELL_M).floor() as i32;
        for dy in -cell_r..=cell_r {
            for dx in -cell_r..=cell_r {
                let Some(indices) = self.grid.get(&(cx + dx, cy + dy)) else {
                    continue;
                };
                for &ti in indices {
                    let entry = &self.tris[ti as usize];
                    if wz < entry.min_z - WALL_CURB_Z_PAD_M || wz > entry.max_z + WALL_CURB_Z_PAD_M
                    {
                        continue;
                    }
                    let [a, b, c] = entry.pts_xy;
                    if wall_curb_point_in_tri_xy(wx, wy, a, b, c)
                        || wall_curb_point_to_seg_xy_dist_sq(wx, wy, a, b) <= r2
                        || wall_curb_point_to_seg_xy_dist_sq(wx, wy, b, c) <= r2
                        || wall_curb_point_to_seg_xy_dist_sq(wx, wy, c, a) <= r2
                    {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Ground-level `.PRM` triangle retained for opaque Section 1 (`MI_<Stage>RoadSimple`) of a
/// 2-section terrain tile, or outer shoulder triangle welded into Section 0.
#[derive(Debug, Clone, Copy)]
pub struct Section1RoadTri {
    /// World-space WRCG coordinates (meters, Z-up), exact `.PRM` Z (`+0.000 cm`).
    pub pos: [[f32; 3]; 3],
    /// World-space WRCG normals (unit Z-up, guaranteed upward `nz >= 0`).
    pub nrm: [[f32; 3]; 3],
    /// Road-aligned `.PRM` `UV0` coordinates (full `f32` precision; `V` can reach `1200+`).
    pub uv0: [[f32; 2]; 3],
    /// Per-vertex outer `.PRM` shoulder weight (`0.0` at inner `c1`/`c7`, `1.0` at outer
    /// `c0`/`c8`, linearly interpolated across midpoint splits and Sutherland-Hodgman clips).
    pub outer_weight: [f32; 3],
    /// Per-vertex distance from the nearest road UV edge (`min(u, 1 - u)`, or `0.5` when U is
    /// outside `[0, 1]` or planar). Linearly interpolated across splits and tile clips.
    pub edge_u: [f32; 3],
    /// Road surface material slot index matching [`RoadBakeScene::road_simple_material_slots`]
    /// (`0` = primary road surface, `1..N` = secondary road surfaces). Preserved across clips.
    pub material_slot: u16,
}

/// Pre-processed ground-level `.PRM` road surface overlay scene shared read-only across all
/// parallel terrain tile bakes (textures decoded once per unique `.PTX` path).
#[derive(Debug, Clone, Default)]
pub struct RoadBakeScene {
    tris: Vec<RoadBakeTri>,
    grid: HashMap<(i32, i32), Vec<u32>>,
    section1_tris: Vec<Section1RoadTri>,
    section1_outer_drape: Vec<OuterEdgeDrape>,
    /// Immutable pre-drape vertex Z snapshot of `section1_tris` so repeated calls to
    /// [`Self::conform_masked_section1_outer_edges_to_terrain`] are idempotent.
    section1_orig_z: Vec<[f32; 3]>,
    /// Immutable pre-drape vertex normal snapshot of `section1_tris`.
    section1_orig_nrm: Vec<[[f32; 3]; 3]>,
    section1_grid: HashMap<(i32, i32), Vec<u32>>,
    /// Dropped outer `.PRM` shoulder triangles (`keep == false`, e.g. `sub1` `c0->c1` & `c7->c8`)
    /// welded at exact `z_prm` (`0.000 cm`) into `Section 0` (`MI_Terrain_*`) with planar tile `UV0`.
    section0_shoulder_tris: Vec<Section1RoadTri>,
    section0_shoulder_grid: HashMap<(i32, i32), Vec<u32>>,
    buried_tunnel_tris: Vec<WorldTri>,
    diffuse_textures: Vec<RoadTexture>,
    normal_textures: Vec<RoadTexture>,
    tire_textures: Vec<RoadTexture>,
    overlay_diffuse_scales: Vec<f32>,
    overlay_diffuse_interior_luma: Vec<f32>,
    terrain_mean_linear_rgb: Option<[f32; 3]>,
    dominant_road_diffuse: Option<usize>,
    dominant_road_normal: Option<usize>,
    road_diffuse_variants: Vec<usize>,
    road_normal_variants: Vec<Option<usize>>,
    road_variant_uris: Vec<String>,
    road_variant_classes: Vec<RoadSurfaceClass>,
    road_variant_ior_uris: Vec<Option<String>>,
    road_variant_tire_uris: Vec<Option<String>>,
    road_variant_tire_textures: Vec<Option<usize>>,
    /// Dedicated slot index (`== road_diffuse_variants.len()`) for the curb-bevel-free,
    /// horizontally periodic planar intersection material bound to zero-UV `Section 1` triangles.
    planar_intersection_slot: Option<u16>,
    /// World-space `[tile_u_m, tile_v_m]` repeat period matching `rescale_planar_section1_uvs`,
    /// reused when promoting wall-bounded tarmac apron triangles into `RoadSimplePlanar`.
    planar_uv_tile_m: [f32; 2],
    surface_class: RoadSurfaceClass,
    route: Vec<[f32; 2]>,
    route_s: Vec<f32>,
    tyre_marks: bool,
}

/// Input bundle for building a [`RoadBakeScene`] directly from the extracted stage IR.
pub struct RoadBakeSceneInput<'a> {
    pub prm_assets: &'a [ExtractedPrmAsset],
    pub route: &'a [RoutePoint],
    pub terrain: &'a ExtractedTerrain,
    pub raw_terrain_sampler: &'a TerrainSurfaceSampler,
    pub wrcg_fs: &'a WrcgFs,
    pub conformer: &'a PrmJunctionConformer,
    pub road_albedo: f32,
    pub tyre_marks: bool,
}

struct LoadedRoadVariants {
    diffuse_variants: Vec<usize>,
    normal_variants: Vec<Option<usize>>,
    uris: Vec<String>,
    classes: Vec<RoadSurfaceClass>,
    ior_uris: Vec<Option<String>>,
    tire_uris: Vec<Option<String>>,
    tire_textures: Vec<Option<usize>>,
    slot_by_uri: HashMap<String, u16>,
    slot_textures: Vec<(u32, u32)>,
    planar_slot: Option<u16>,
}

fn load_road_simple_variants(
    prm_assets: &[ExtractedPrmAsset],
    textures: &mut RoadTextureLoader<'_>,
) -> LoadedRoadVariants {
    let variant_specs = collect_stage_road_texture_variants(prm_assets);
    let mut out = LoadedRoadVariants {
        diffuse_variants: Vec::new(),
        normal_variants: Vec::new(),
        uris: Vec::new(),
        classes: Vec::new(),
        ior_uris: Vec::new(),
        tire_uris: Vec::new(),
        tire_textures: Vec::new(),
        slot_by_uri: HashMap::new(),
        slot_textures: Vec::new(),
        planar_slot: None,
    };
    for variant in variant_specs.iter().take(MAX_ROAD_SIMPLE_SLOTS) {
        let d_idx = textures.load(&variant.diffuse_uri, true);
        if d_idx == u32::MAX {
            continue;
        }
        let n_idx = variant
            .normal_uri
            .as_deref()
            .map(|u| textures.load(u, false))
            .filter(|&i| i != u32::MAX)
            .map(|i| i as usize);
        let tire_tex = variant
            .tire_map_uri
            .as_deref()
            .map(|u| textures.load_tire(u))
            .filter(|&i| i != u32::MAX)
            .map(|i| i as usize);
        let slot_idx = out.diffuse_variants.len() as u16;
        out.slot_by_uri
            .insert(variant.diffuse_uri.clone(), slot_idx);
        out.slot_textures
            .push((d_idx, n_idx.map_or(u32::MAX, |i| i as u32)));
        out.diffuse_variants.push(d_idx as usize);
        out.normal_variants.push(n_idx);
        out.uris.push(variant.diffuse_uri.clone());
        out.classes
            .push(RoadSurfaceClass::classify_uri(Some(&variant.diffuse_uri)));
        out.ior_uris.push(variant.ior_uri.clone());
        out.tire_uris.push(variant.tire_map_uri.clone());
        out.tire_textures.push(tire_tex);
    }
    if !out.diffuse_variants.is_empty() {
        out.planar_slot = Some(out.diffuse_variants.len() as u16);
    }
    out
}

impl RoadBakeScene {
    /// Build the ground-level road overlay scene from all `.PRM` road/intersection assets.
    ///
    /// Ground-level triangles are sorted back-to-front by actual `.PRM` elevation (`Z`) dominance
    /// so higher-Z road/apron slabs composite on top regardless of `OFF_ROAD` vs `ROAD` naming.
    #[must_use]
    pub fn build(input: &RoadBakeSceneInput<'_>) -> Self {
        let pkgs = input.wrcg_fs.open_pkg_collection().ok();
        let mut textures = RoadTextureLoader {
            wrcg_fs: input.wrcg_fs,
            pkgs: pkgs.as_ref(),
            road_albedo: input.road_albedo,
            diffuse_cache: HashMap::new(),
            normal_cache: HashMap::new(),
            tire_cache: HashMap::new(),
            diffuse_textures: Vec::new(),
            normal_textures: Vec::new(),
            tire_textures: Vec::new(),
        };
        let selection = select_stage_road_textures(input.prm_assets);
        let variants = load_road_simple_variants(input.prm_assets, &mut textures);
        let surface_class = RoadSurfaceClass::classify_uri(
            selection
                .road_diffuse
                .as_deref()
                .or(selection.world_diffuse.as_deref()),
        );
        let bases = LoadedRoadBases {
            road_diffuse: selection
                .road_diffuse
                .as_deref()
                .map_or(u32::MAX, |u| textures.load(u, true)),
            road_normal: selection
                .road_normal
                .as_deref()
                .map_or(u32::MAX, |u| textures.load(u, false)),
            world_diffuse: selection
                .world_diffuse
                .as_deref()
                .map_or(u32::MAX, |u| textures.load(u, true)),
            world_normal: selection
                .world_normal
                .as_deref()
                .map_or(u32::MAX, |u| textures.load(u, false)),
        };
        let collected = collect_ground_triangles(
            input,
            &mut textures,
            bases,
            &variants.slot_by_uri,
            &variants.slot_textures,
            variants.planar_slot,
        );
        let section0_shoulder_tris = filter_section0_shoulder_under_gravel(
            collected.section0_shoulder_tris,
            &collected.section1_tris,
            &variants.classes,
            variants.planar_slot,
            surface_class,
        );
        let grid = build_road_grid(&collected.tris);
        let section1_grid = build_section1_grid(&collected.section1_tris);
        let section0_shoulder_grid = build_section1_grid(&section0_shoulder_tris);
        let (overlay_diffuse_scales, overlay_diffuse_interior_luma) =
            compute_overlay_diffuse_calibration(&textures.diffuse_textures, surface_class);
        let (route, route_s) = build_route_polyline(input.route);
        let dominant_road_diffuse =
            (bases.road_diffuse != u32::MAX).then_some(bases.road_diffuse as usize);
        let dominant_road_normal =
            (bases.road_normal != u32::MAX).then_some(bases.road_normal as usize);
        Self {
            tris: collected.tris,
            grid,
            section1_tris: collected.section1_tris,
            section1_outer_drape: collected.section1_outer_drape,
            section1_orig_z: Vec::new(),
            section1_orig_nrm: Vec::new(),
            section1_grid,
            section0_shoulder_tris,
            section0_shoulder_grid,
            buried_tunnel_tris: collected.buried_tunnel_tris,
            diffuse_textures: textures.diffuse_textures,
            normal_textures: textures.normal_textures,
            tire_textures: textures.tire_textures,
            overlay_diffuse_scales,
            overlay_diffuse_interior_luma,
            terrain_mean_linear_rgb: None,
            dominant_road_diffuse,
            dominant_road_normal,
            road_diffuse_variants: variants.diffuse_variants,
            road_normal_variants: variants.normal_variants,
            road_variant_uris: variants.uris,
            road_variant_classes: variants.classes,
            road_variant_ior_uris: variants.ior_uris,
            road_variant_tire_uris: variants.tire_uris,
            road_variant_tire_textures: variants.tire_textures,
            planar_intersection_slot: variants.planar_slot,
            planar_uv_tile_m: collected.planar_uv_tile_m,
            surface_class,
            route,
            route_s,
            tyre_marks: input.tyre_marks,
        }
    }

    /// Surface material family detected from this stage's dominant road texture URI.
    #[must_use]
    pub const fn surface_class(&self) -> RoadSurfaceClass {
        self.surface_class
    }

    /// Override the surface class (and resulting verge/noise/edge-tint policy) for this scene.
    #[must_use]
    pub const fn with_surface_class(mut self, surface_class: RoadSurfaceClass) -> Self {
        self.surface_class = surface_class;
        self
    }

    /// Supply the stage's mean `.PWS` terrain albedo linear RGB so gravel road overlays match
    /// `Section 1` `RoadSimpleB` chromaticity seamlessly across the road shoulder.
    #[must_use]
    pub const fn with_terrain_mean_linear_rgb(
        mut self,
        terrain_mean_linear_rgb: Option<[f32; 3]>,
    ) -> Self {
        self.terrain_mean_linear_rgb = terrain_mean_linear_rgb;
        self
    }

    /// `BuriedTunnel` `.PRM` road triangles in world WRCG meters, used to mark tunnel-bore zones
    /// for terrain curtain/spike culling.
    #[must_use]
    pub fn buried_tunnel_world_tris(&self) -> &[WorldTri] {
        &self.buried_tunnel_tris
    }

    /// Active verge feathering, noise, edge tint, and detrending policy for this scene.
    #[must_use]
    pub const fn verge_policy(&self) -> RoadVergePolicy {
        self.surface_class.verge_policy()
    }

    /// World-space `[tile_u_m, tile_v_m]` repeat period for `MI_<Stage>RoadSimplePlanar`,
    /// matching [`rescale_planar_section1_uvs`] so promoted wall-bounded tarmac apron triangles
    /// share the exact planar UV scale of intersection slabs.
    #[must_use]
    pub const fn planar_uv_tile_m(&self) -> [f32; 2] {
        if self.planar_uv_tile_m[0] > 1e-3 && self.planar_uv_tile_m[1] > 1e-3 {
            self.planar_uv_tile_m
        } else {
            [
                SECTION1_FALLBACK_UV_TILE_M * ROAD_VARIANT_INTERIOR_U_SPAN,
                SECTION1_FALLBACK_UV_TILE_M,
            ]
        }
    }

    /// Ground-level road triangles in world WRCG meters (used for terrain conformance, tile
    /// road-touching resolution planning, collision terrain recess, and grass clearance).
    #[must_use]
    pub fn ground_world_tris(&self) -> Vec<WorldTri> {
        self.tris.iter().map(|t| (t.a, t.b, t.c)).collect()
    }

    /// Kept Section 1 ground `.PRM` road triangles in world WRCG meters (post lateral
    /// outer-1-column trim), used to recess visual Section 0 strictly beneath kept Section 1.
    #[must_use]
    pub fn section1_world_tris(&self) -> Vec<WorldTri> {
        self.section1_tris
            .iter()
            .map(|t| (t.pos[0], t.pos[1], t.pos[2]))
            .collect()
    }

    /// Eligible masked `GravelOrDirt`/`Snow` `Section 1` triangles (after outer-edge draping)
    /// used for targeted post-bake `Section 0` bulge depression.
    #[must_use]
    pub fn masked_section1_tris(&self) -> Vec<Section1RoadTri> {
        self.section1_tris
            .iter()
            .enumerate()
            .filter_map(|(i, &tri)| {
                (self.section1_outer_drape.get(i).copied() != Some(OuterEdgeDrape::Skip)
                    && self.is_masked_outer_edge_slot(tri.material_slot))
                .then_some(tri)
            })
            .collect()
    }

    /// Native-resolution RGBA8 mip 0 of the stage's dominant road-space diffuse texture
    /// (`MaterialMap1/2`, e.g. `RS_ASPHALT_*`), already darkened by `road_albedo`.
    /// Never returns `MaterialWorldMap` (`WS_ASPHALT_*`) dot overlays.
    #[must_use]
    pub fn dominant_road_diffuse_rgba(&self) -> Option<(u32, u32, &[u8])> {
        let tex = self.diffuse_textures.get(self.dominant_road_diffuse?)?;
        let data = tex.levels.first()?;
        Some((tex.width as u32, tex.height as u32, data.as_slice()))
    }

    /// Native-resolution RGBA8 mip 0 of the stage's dominant road-space normal texture.
    #[must_use]
    pub fn dominant_road_normal_rgba(&self) -> Option<(u32, u32, &[u8])> {
        let tex = self.normal_textures.get(self.dominant_road_normal?)?;
        let data = tex.levels.first()?;
        Some((tex.width as u32, tex.height as u32, data.as_slice()))
    }

    /// Loaded distinct stage road-space `(diffuse_rgba, Option<normal_rgba>)` mip-0 variants
    /// (already darkened by `road_albedo`), ordered by descending usage count. Never includes
    /// `MaterialWorldMap` / `WS_ASPHALT_*` dot overlays.
    #[must_use]
    pub fn road_simple_variants_rgba(&self) -> Vec<RoadSimpleVariantRgba<'_>> {
        let mut out = Vec::with_capacity(self.road_diffuse_variants.len());
        for (i, &d_idx) in self.road_diffuse_variants.iter().enumerate() {
            let Some(dtex) = self.diffuse_textures.get(d_idx) else {
                continue;
            };
            let Some(ddata) = dtex.levels.first() else {
                continue;
            };
            let normal_rgba = self
                .road_normal_variants
                .get(i)
                .copied()
                .flatten()
                .and_then(|n_idx| self.normal_textures.get(n_idx))
                .and_then(|ntex| {
                    ntex.levels
                        .first()
                        .map(|n| (ntex.width as u32, ntex.height as u32, n.as_slice()))
                });
            out.push(RoadSimpleVariantRgba {
                width: dtex.width as u32,
                height: dtex.height as u32,
                diffuse_rgba: ddata.as_slice(),
                normal_rgba,
            });
        }
        out
    }

    /// Per-variant descriptor bundle (URI, surface class, RGBA mip-0) ready for multi-material
    /// `RoadSimple` cooking in Wave 2.
    ///
    /// When at least one regular road-space variant is loaded, appends a dedicated planar
    /// intersection slot (`is_planar_intersection == true`) at index `k = road_diffuse_variants.len()`
    /// borrowing the primary variant for interior-cropped, curb-bevel-free `MI_<Stage>RoadSimplePlanar`.
    #[must_use]
    pub fn road_simple_material_slots(&self) -> Vec<RoadSimpleMaterialSlot<'_>> {
        let variants = self.road_simple_variants_rgba();
        let mut out: Vec<RoadSimpleMaterialSlot<'_>> = variants
            .into_iter()
            .enumerate()
            .map(|(i, variant)| {
                let diffuse_uri = self.road_variant_uris.get(i).map_or("", String::as_str);
                let surface_class = self
                    .road_variant_classes
                    .get(i)
                    .copied()
                    .unwrap_or(self.surface_class);
                let ior_uri = self.road_variant_ior_uris.get(i).and_then(Option::as_deref);
                let tire_map_uri = self
                    .road_variant_tire_uris
                    .get(i)
                    .and_then(Option::as_deref);
                let tire_map_rgba = self
                    .road_variant_tire_textures
                    .get(i)
                    .copied()
                    .flatten()
                    .and_then(|ti| self.tire_textures.get(ti))
                    .and_then(|tex| {
                        tex.levels.first().map(|data| RoadTireMapRgba {
                            width: tex.width as u32,
                            height: tex.height as u32,
                            rgba: data.as_slice(),
                        })
                    });
                RoadSimpleMaterialSlot {
                    diffuse_uri,
                    surface_class,
                    variant,
                    ior_uri,
                    tire_map_uri,
                    tire_map_rgba,
                    is_planar_intersection: false,
                }
            })
            .collect();
        if self.planar_intersection_slot.is_some()
            && let Some(primary) = out.first().copied()
        {
            out.push(RoadSimpleMaterialSlot {
                diffuse_uri: primary.diffuse_uri,
                surface_class: primary.surface_class,
                variant: primary.variant,
                ior_uri: primary.ior_uri,
                tire_map_uri: primary.tire_map_uri,
                tire_map_rgba: primary.tire_map_rgba,
                is_planar_intersection: true,
            });
        }
        out
    }

    /// Sutherland-Hodgman clip kept Section 1 triangles cleanly to `[x0, x0+size] x [y0, y0+size]`
    /// in WRCG meters (linearly interpolating `pos`, `nrm`, and `uv0` in `f64` with zero overhang
    /// across tile seams).
    #[must_use]
    pub fn clipped_section1_tris_for_tile(&self, bounds_m: [f32; 3]) -> Vec<Section1RoadTri> {
        clipped_tris_for_tile(&self.section1_tris, &self.section1_grid, bounds_m)
    }

    /// Sutherland-Hodgman clip dropped outer `.PRM` shoulder triangles cleanly to
    /// `[x0, x0+size] x [y0, y0+size]` in WRCG meters for insertion into `Section 0`.
    #[must_use]
    pub fn clipped_section0_shoulder_tris_for_tile(
        &self,
        bounds_m: [f32; 3],
    ) -> Vec<Section1RoadTri> {
        clipped_tris_for_tile(
            &self.section0_shoulder_tris,
            &self.section0_shoulder_grid,
            bounds_m,
        )
    }

    /// Read-only slice of all kept `Section 1` road triangles.
    #[must_use]
    pub fn section1_tris(&self) -> &[Section1RoadTri] {
        &self.section1_tris
    }

    /// True when this scene contains any dropped outer `.PRM` shoulder triangle.
    #[must_use]
    pub fn has_section0_shoulder(&self) -> bool {
        !self.section0_shoulder_tris.is_empty()
    }

    /// Snap outer `.PRM` shoulder vertices (`outer_weight == 1.0`, `c0`/`c8`) toward the visual
    /// recessed Section 0 base terrain grid — clamping downward drops to `<= 0.25 m` relative to
    /// `orig_z` (`z_prm`) so sunken shoulder pockets close flush without raised ledges — and
    /// split mixed `c1--c0` edges symmetrically so convex-crest midpoints stay above the base grid
    /// with zero T-junctions. Run BEFORE tile clipping so adjacent terrain tiles share identical
    /// clipped seam edges.
    pub fn conform_section0_shoulder_to_terrain(&mut self, visual_sampler: &TerrainSurfaceSampler) {
        if self.section0_shoulder_tris.is_empty() {
            return;
        }
        let conformed =
            conform_shoulder_tris_to_terrain(&self.section0_shoulder_tris, visual_sampler);
        self.section0_shoulder_tris =
            suppress_section0_shoulder_over_section1(conformed, &self.section1_tris);
        self.section0_shoulder_grid = build_section1_grid(&self.section0_shoulder_tris);
    }

    fn section1_slot_surface_class(&self, slot: u16) -> RoadSurfaceClass {
        slot_surface_class(
            slot,
            &self.road_variant_classes,
            self.planar_intersection_slot,
            self.surface_class,
        )
    }

    fn build_mixed_junction_tarmac_index(&self) -> Option<WorldTriSpatialIndex> {
        let mut has_non_tarmac = false;
        let mut tarmac_tris: Vec<WorldTri> = Vec::new();
        for (i, tri) in self.section1_tris.iter().enumerate() {
            if self
                .section1_slot_surface_class(tri.material_slot)
                .is_tarmac()
            {
                tarmac_tris.push((tri.pos[0], tri.pos[1], tri.pos[2]));
            } else if self.section1_outer_drape.get(i).copied() != Some(OuterEdgeDrape::Skip)
                && Some(tri.material_slot) != self.planar_intersection_slot
            {
                has_non_tarmac = true;
            }
        }
        (has_non_tarmac && !tarmac_tris.is_empty())
            .then(|| WorldTriSpatialIndex::build(tarmac_tris))
    }

    fn is_masked_outer_edge_slot(&self, slot: u16) -> bool {
        if Some(slot) == self.planar_intersection_slot {
            return false;
        }
        matches!(
            self.section1_slot_surface_class(slot),
            RoadSurfaceClass::GravelOrDirt | RoadSurfaceClass::Snow
        )
    }

    #[cfg(test)]
    pub(crate) fn for_masked_seating_test(
        surface_class: RoadSurfaceClass,
        section1_tris: Vec<Section1RoadTri>,
    ) -> Self {
        let len = section1_tris.len();
        Self {
            surface_class,
            section1_outer_drape: vec![OuterEdgeDrape::Eligible; len],
            section1_tris,
            ..Self::default()
        }
    }

    /// True when this scene contains any masked `GravelOrDirt`/`Snow` procedural `Section 1`
    /// triangle eligible for outer `c0`/`c8` draping onto terrain.
    #[must_use]
    pub fn has_masked_section1_outer_edges(&self) -> bool {
        self.section1_tris.iter().enumerate().any(|(i, tri)| {
            self.section1_outer_drape.get(i).copied() != Some(OuterEdgeDrape::Skip)
                && self.is_masked_outer_edge_slot(tri.material_slot)
        })
    }

    /// Drape the outer band (`edge_u < 0.165`) of masked `GravelOrDirt`/`Snow` procedural
    /// `Section 1` triangles flush to `+3 mm` over the actual emitted `0.5 m` `Section 0` mesh
    /// (`terrain_sampler` built from rendered `baked_tiles`), using a flat flush outer plateau
    /// across `edge_u <= 0.092` (covering 100% of Greece `0.073`, Kenya `0.085`, Portugal
    /// `0.080..0.087`, and the BC3 `alpha >= 85` cutout band + `c0`/`c8`)
    /// and a smooth inner taper across `0.092..0.165` while leaving the entire inner drivable
    /// lane (`edge_u >= 0.165`) 100% untouched.
    ///
    /// Interior convex-crest poke-throughs are eliminated post-bake by depressing bulging
    /// `Section 0` vertices underneath masked `Section 1` triangles rather than hoisting outer
    /// `c0`/`c8` edges into the air (which previously produced dark GTAO skirt rims).
    ///
    /// Skips planar intersections, world-paving submeshes, non-procedural submeshes, and `Tarmac`
    /// slots. Downward drops clamp to [`SHOULDER_MAX_DOWNWARD_DROP_M`] (`0.45 m`) and fade smoothly
    /// to `0.0` across `[0.35, 0.55 m]` so retaining walls and cliff drops stay flat at road grade;
    /// upward lifts clamp to [`MASKED_SEC1_OUTER_MAX_UP_LIFT_M`] (`0.15 m`), and vertices within the
    /// cutbank lift envelope never plunge below `z_sec0 + 3 mm`.
    ///
    /// Computes all displacements against an immutable pre-drape snapshot of `section1_tris` so
    /// repeated calls (Pass 1 + Pass 2 re-drape) are idempotent.
    pub fn conform_masked_section1_outer_edges_to_terrain(
        &mut self,
        terrain_sampler: &TerrainSurfaceSampler,
    ) {
        if self.section1_orig_z.len() != self.section1_tris.len()
            || self.section1_orig_nrm.len() != self.section1_tris.len()
        {
            self.section1_orig_z = self
                .section1_tris
                .iter()
                .map(|t| [t.pos[0][2], t.pos[1][2], t.pos[2][2]])
                .collect();
            self.section1_orig_nrm = self.section1_tris.iter().map(|t| t.nrm).collect();
        }
        let tarmac_index = self.build_mixed_junction_tarmac_index();
        let ctx = MaskedDrapeCtx {
            terrain_sampler,
            tarmac_index: tarmac_index.as_ref(),
        };
        // Vertex draping onto emitted Section 0 terrain (+3 mm clearance, zero chord hoist),
        // keeping non-tarmac edges flush +4 mm over abutting tarmac at mixed junctions.
        for (i, tri) in self.section1_tris.iter_mut().enumerate() {
            if self.section1_outer_drape.get(i).copied() == Some(OuterEdgeDrape::Skip)
                || Some(tri.material_slot) == self.planar_intersection_slot
            {
                continue;
            }
            let class = self
                .road_variant_classes
                .get(tri.material_slot as usize)
                .copied()
                .unwrap_or(self.surface_class);
            if !matches!(
                class,
                RoadSurfaceClass::GravelOrDirt | RoadSurfaceClass::Snow
            ) {
                continue;
            }
            for k in 0..3 {
                drape_masked_section1_vertex(
                    &ctx,
                    tri,
                    k,
                    self.section1_orig_z[i][k],
                    self.section1_orig_nrm[i][k],
                );
            }
        }
    }

    /// Flatten open mid-ribbon staircase boundary edges (count == 1, both endpoints strictly
    /// inside `edge_u > MASKED_SEC1_FLUSH_PLATEAU_U`) of eligible masked `GravelOrDirt`/`Snow`
    /// `Section 1` triangles down to `+2 mm` above any overlapping lower `Section 1` ribbon
    /// (clamped above `Section 0` when sampled), keeping connected vertices crack-free.
    ///
    /// Single-ribbon stages without overlapping masked `Section 1` layers within `3..120 mm`
    /// are completely untouched.
    pub fn seat_masked_section1_overlapping_open_boundaries(
        &mut self,
        sample_sec0_z: &dyn Fn(f32, f32) -> Option<f32>,
    ) {
        let Some(index) = self.build_masked_overlap_index() else {
            return;
        };
        let mut open_verts: HashMap<QuantVertexCm, [f32; 3]> = HashMap::new();
        for (entry_idx, &tri_idx) in index.eligible_indices.iter().enumerate() {
            let tri = &self.section1_tris[tri_idx];
            let qkeys = index.tris[entry_idx].qkeys;
            for k in 0..3 {
                let kn = (k + 1) % 3;
                if qkeys[k] == qkeys[kn] {
                    continue;
                }
                if index
                    .edge_counts
                    .get(&canonical_quant_edge(qkeys[k], qkeys[kn]))
                    == Some(&1)
                    && tri.edge_u[k] > MASKED_SEC1_FLUSH_PLATEAU_U
                    && tri.edge_u[kn] > MASKED_SEC1_FLUSH_PLATEAU_U
                {
                    open_verts.entry(qkeys[k]).or_insert(tri.pos[k]);
                    open_verts.entry(qkeys[kn]).or_insert(tri.pos[kn]);
                }
            }
        }
        if open_verts.is_empty() {
            return;
        }
        let mut targets: HashMap<QuantVertexCm, f32> = HashMap::new();
        for (qkey, [vx, vy, vz]) in open_verts {
            let Some(other_z) = index.highest_lower_z_at(qkey, vx, vy, vz) else {
                continue;
            };
            let floor_z = sample_sec0_z(vx, vy).map_or(other_z, |sz| other_z.max(sz));
            let target_z = floor_z + MASKED_SEC1_OVERLAP_CLEARANCE_M;
            if target_z < vz - 1e-6 {
                targets.insert(qkey, target_z);
            }
        }
        if targets.is_empty() {
            return;
        }
        for &tri_idx in &index.eligible_indices {
            let tri = &mut self.section1_tris[tri_idx];
            for k in 0..3 {
                if let Some(&target_z) = targets.get(&quant_vertex_cm(tri.pos[k])) {
                    tri.pos[k][2] = target_z;
                }
            }
        }
    }

    /// Clamp UV0.x into `[0.12, 0.88]` (strictly inside solid `alpha >= 106` core) and skip outer
    /// terrain draping for masked `GravelOrDirt`/`Snow` `Section 1` triangles overlapping bridge
    /// props (`MC_BRIDGE_01`) or elevated `> 1.0 m` above raw terrain, preventing alpha-mask
    /// cutouts from punching holes through bridge decks along curbs (`mc_04`).
    pub fn clamp_masked_bridge_section1_u(
        &mut self,
        bridge_aabbs_m: &[([f32; 3], [f32; 3])],
        raw_terrain_sampler: &TerrainSurfaceSampler,
    ) -> usize {
        let mut clamped_tris = 0usize;
        for i in 0..self.section1_tris.len() {
            if !self.is_masked_outer_edge_slot(self.section1_tris[i].material_slot) {
                continue;
            }
            let pos = self.section1_tris[i].pos;
            let in_bridge_aabb = !bridge_aabbs_m.is_empty()
                && pos.iter().any(|&p| {
                    bridge_aabbs_m.iter().any(|&(bmin, bmax)| {
                        p[0] >= bmin[0] - BRIDGE_AABB_PAD_XY_M
                            && p[0] <= bmax[0] + BRIDGE_AABB_PAD_XY_M
                            && p[1] >= bmin[1] - BRIDGE_AABB_PAD_XY_M
                            && p[1] <= bmax[1] + BRIDGE_AABB_PAD_XY_M
                            && p[2] >= bmin[2] - BRIDGE_AABB_PAD_Z_M
                            && p[2] <= bmax[2] + BRIDGE_AABB_PAD_Z_M
                    })
                });
            let is_elevated = if in_bridge_aabb {
                false
            } else {
                let cx = (pos[0][0] + pos[1][0] + pos[2][0]) / 3.0;
                let cy = (pos[0][1] + pos[1][1] + pos[2][1]) / 3.0;
                let cz = (pos[0][2] + pos[1][2] + pos[2][2]) / 3.0;
                raw_terrain_sampler
                    .sample_z(cx, cy)
                    .is_some_and(|tz| cz - tz > BRIDGE_ELEVATED_DZ_M)
            };
            if !in_bridge_aabb && !is_elevated {
                continue;
            }
            let mut changed = false;
            let tri = &mut self.section1_tris[i];
            for k in 0..3 {
                let u = tri.uv0[k][0];
                if u.is_finite() && (-0.25..=1.25).contains(&u) {
                    let clamped_u = u.clamp(BRIDGE_UV_MIN_U, BRIDGE_UV_MAX_U);
                    if (clamped_u - u).abs() > f32::EPSILON {
                        tri.uv0[k][0] = clamped_u;
                        changed = true;
                    }
                    let new_edge_u = masked_outer_edge_u(tri.uv0[k]).unwrap_or(0.5);
                    if (new_edge_u - tri.edge_u[k]).abs() > f32::EPSILON {
                        tri.edge_u[k] = new_edge_u;
                        changed = true;
                    }
                }
            }
            if let Some(drape) = self.section1_outer_drape.get_mut(i)
                && *drape != OuterEdgeDrape::Skip
            {
                *drape = OuterEdgeDrape::Skip;
                changed = true;
            }
            if changed {
                clamped_tris += 1;
            }
        }
        clamped_tris
    }

    fn build_masked_overlap_index(&self) -> Option<MaskedOverlapIndex> {
        let mut edge_counts: HashMap<(QuantVertexCm, QuantVertexCm), u32> = HashMap::new();
        let mut tris: Vec<MaskedOverlapTri> = Vec::new();
        let mut grid: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        let mut eligible_indices: Vec<usize> = Vec::new();
        for (i, tri) in self.section1_tris.iter().enumerate() {
            if self.section1_outer_drape.get(i).copied() == Some(OuterEdgeDrape::Skip)
                || !self.is_masked_outer_edge_slot(tri.material_slot)
            {
                continue;
            }
            let qkeys = tri.pos.map(quant_vertex_cm);
            for k in 0..3 {
                let kn = (k + 1) % 3;
                if qkeys[k] != qkeys[kn] {
                    *edge_counts
                        .entry(canonical_quant_edge(qkeys[k], qkeys[kn]))
                        .or_insert(0) += 1;
                }
            }
            let min_x = tri.pos[0][0].min(tri.pos[1][0]).min(tri.pos[2][0]);
            let max_x = tri.pos[0][0].max(tri.pos[1][0]).max(tri.pos[2][0]);
            let min_y = tri.pos[0][1].min(tri.pos[1][1]).min(tri.pos[2][1]);
            let max_y = tri.pos[0][1].max(tri.pos[1][1]).max(tri.pos[2][1]);
            let entry_idx = tris.len() as u32;
            let cx0 = (min_x / MASKED_SEC1_OVERLAP_CELL_M).floor() as i32;
            let cx1 = (max_x / MASKED_SEC1_OVERLAP_CELL_M).floor() as i32;
            let cy0 = (min_y / MASKED_SEC1_OVERLAP_CELL_M).floor() as i32;
            let cy1 = (max_y / MASKED_SEC1_OVERLAP_CELL_M).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    grid.entry((cx, cy)).or_default().push(entry_idx);
                }
            }
            tris.push(MaskedOverlapTri {
                pos: tri.pos,
                qkeys,
                min_x,
                max_x,
                min_y,
                max_y,
            });
            eligible_indices.push(i);
        }
        (tris.len() >= 2).then_some(MaskedOverlapIndex {
            edge_counts,
            tris,
            grid,
            eligible_indices,
        })
    }

    /// True when this scene contains any ground-level road triangle (fallback safety).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    /// Overlay ground-level road diffuse + normal into a baked terrain tile in place.
    pub fn apply_tile_overlay(
        &self,
        bounds_m: [f32; 3],
        dim: u32,
        nrm_dim: u32,
        albedo: &mut [u8],
        normal: &mut [u8],
    ) {
        let dim_u = dim.max(1) as usize;
        let nrm_u = nrm_dim.max(1) as usize;
        let [x0, y0, size] = bounds_m;
        if self.tris.is_empty()
            || albedo.len() < dim_u * dim_u * 4
            || normal.len() < nrm_u * nrm_u * 4
            || size <= 0.0
        {
            return;
        }

        let tile_tris = self.query_tris(x0, y0, size);
        if tile_tris.is_empty() {
            return;
        }

        let pad = ROAD_OVERLAY_PAD_M;
        let cell = ROAD_OVERLAY_MASK_CELL_M;
        let span = size + 2.0 * pad;
        let n = (span / cell).ceil() as usize;
        let origin_x = x0 - pad;
        let origin_y = y0 - pad;
        let dist_out_grid = self.build_dist_out_mask(&tile_tris, n, origin_x, origin_y, cell);
        let outer_edges = OuterEdgeIndex::build(self, &tile_tris);
        let tyre_grid = if self.tyre_marks && self.route.len() >= 2 {
            Some(self.build_tyre_mask(n, origin_x, origin_y, cell))
        } else {
            None
        };
        let masks = MaskSampling {
            dist_out: &dist_out_grid,
            outer_edges: &outer_edges,
            tyre: tyre_grid.as_deref(),
            n,
            origin_x,
            origin_y,
            cell,
        };

        self.rasterize_albedo(&tile_tris, bounds_m, dim_u, &masks, albedo);
        self.rasterize_normal(&tile_tris, bounds_m, nrm_u, &masks, normal);
    }

    fn query_tris(&self, x0: f32, y0: f32, size: f32) -> Vec<u32> {
        let pad = ROAD_OVERLAY_PAD_M;
        let qmin_x = x0 - pad;
        let qmax_x = x0 + size + pad;
        let qmin_y = y0 - pad;
        let qmax_y = y0 + size + pad;
        let cx0 = (qmin_x / ROAD_GRID_CELL_M).floor() as i32;
        let cx1 = (qmax_x / ROAD_GRID_CELL_M).floor() as i32;
        let cy0 = (qmin_y / ROAD_GRID_CELL_M).floor() as i32;
        let cy1 = (qmax_y / ROAD_GRID_CELL_M).floor() as i32;
        let mut idxs = Vec::new();
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                if let Some(list) = self.grid.get(&(cx, cy)) {
                    idxs.extend_from_slice(list);
                }
            }
        }
        idxs.sort_unstable();
        idxs.dedup();
        idxs.retain(|&ti| {
            let t = &self.tris[ti as usize];
            let min_x = t.a[0].min(t.b[0]).min(t.c[0]);
            let max_x = t.a[0].max(t.b[0]).max(t.c[0]);
            let min_y = t.a[1].min(t.b[1]).min(t.c[1]);
            let max_y = t.a[1].max(t.b[1]).max(t.c[1]);
            !(max_x < qmin_x || min_x > qmax_x || max_y < qmin_y || min_y > qmax_y)
        });
        idxs
    }

    fn build_dist_out_mask(
        &self,
        tile_tris: &[u32],
        n: usize,
        origin_x: f32,
        origin_y: f32,
        cell: f32,
    ) -> Vec<f32> {
        let mut road = vec![false; n * n];
        for &ti in tile_tris {
            let t = &self.tris[ti as usize];
            mark_triangle_cells(&mut road, n, origin_x, origin_y, cell, t);
        }

        // Exact squared Euclidean distance to the nearest non-road cell, shifted by -0.5 * cell
        // so the zero contour lands directly on the road/terrain boundary instead of half a cell
        // inside the road (unclamped values keep bilinear interpolation unbiased at d = 0).
        let mut dist = vec![INF_DIST; n * n];
        for (slot, &is_road) in dist.iter_mut().zip(road.iter()) {
            if !is_road {
                *slot = 0.0;
            }
        }

        let mut tmp = vec![0.0f32; n * n];
        let mut f = vec![0.0f32; n];
        let mut d = vec![0.0f32; n];
        let mut v = vec![0usize; n];
        let mut z = vec![0.0f32; n + 1];
        for y in 0..n {
            f.copy_from_slice(&dist[y * n..(y + 1) * n]);
            edt_1d(&f, &mut d, &mut v, &mut z);
            tmp[y * n..(y + 1) * n].copy_from_slice(&d);
        }
        for x in 0..n {
            for y in 0..n {
                f[y] = tmp[y * n + x];
            }
            edt_1d(&f, &mut d, &mut v, &mut z);
            for y in 0..n {
                dist[y * n + x] = d[y];
            }
        }

        dist.into_iter()
            .map(|d2| d2.sqrt() * cell - 0.5 * cell)
            .collect()
    }

    fn distance_to_section1(&self, wx: f32, wy: f32, max_dist: f32) -> f32 {
        let cx0 = ((wx - max_dist) / ROAD_GRID_CELL_M).floor() as i32;
        let cx1 = ((wx + max_dist) / ROAD_GRID_CELL_M).floor() as i32;
        let cy0 = ((wy - max_dist) / ROAD_GRID_CELL_M).floor() as i32;
        let cy1 = ((wy + max_dist) / ROAD_GRID_CELL_M).floor() as i32;
        let mut best_d2 = max_dist * max_dist;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let Some(list) = self.section1_grid.get(&(cx, cy)) else {
                    continue;
                };
                for &ti in list {
                    let t = &self.section1_tris[ti as usize];
                    let (a, b, c) = (t.pos[0], t.pos[1], t.pos[2]);
                    if point_in_tri_xy(wx, wy, a, b, c) {
                        return 0.0;
                    }
                    for (p0, p1) in [(a, b), (b, c), (c, a)] {
                        let (d2, _) = closest_point_on_segment_xy(wx, wy, p0, p1);
                        if d2 < best_d2 {
                            best_d2 = d2;
                        }
                    }
                }
            }
        }
        best_d2.sqrt()
    }

    fn eval_road_overlay_alpha(
        &self,
        wx: f32,
        wy: f32,
        bary: (f32, f32, f32),
        tri: &RasterTri,
        masks: &MaskSampling<'_>,
    ) -> Option<(f32, f32, bool)> {
        let policy = self.verge_policy();
        let (wa, wb, wc) = bary;
        if self.section1_tris.is_empty() {
            let max_probe = policy.fringe_m + policy.noise_m + masks.cell;
            if masks.sample_dist_out(wx, wy) >= max_probe {
                return Some((1.0, 1.0, true));
            }
            let d_out = masks.outer_edges.distance(self, wx, wy, max_probe);
            if d_out <= 1e-4 {
                return None;
            }
            let eff = (d_out + policy.noise_m * road_fbm(wx, wy)).max(0.0);
            let fringe = smoothstep(0.0, policy.fringe_m, eff);
            if fringe <= 1e-4 {
                return None;
            }
            let vcol = wa * tri.va + wb * tri.vb + wc * tri.vc;
            let vcol_fade = smoothstep(0.35, 0.98, vcol);
            let alpha = fringe * (1.0 - (1.0 - vcol_fade) * (1.0 - fringe));
            return (alpha > 1e-4).then_some((fringe, alpha, false));
        }

        // Two-section path: probe across the full trimmed `sub1` shoulder (~1.14..1.75 m) instead
        // of clamping at 0.30 m so `vcol.A * DXT5.A` feathers smoothly all the way to `c1`.
        let probe_m = policy.fringe_m.max(ROAD_SHOULDER_MAX_PROBE_M) + policy.noise_m + masks.cell;
        if masks.sample_dist_out(wx, wy) >= probe_m {
            return Some((1.0, 1.0, true));
        }
        let d_sec1 = self.distance_to_section1(wx, wy, probe_m);
        if d_sec1 <= policy.section1_collar_m {
            // Keep Section 1 + its collar at full road tone (ignoring vcol.A / DXT5.A fade).
            return Some((1.0, 1.0, true));
        }
        let d_out = masks.outer_edges.distance(self, wx, wy, probe_m);
        if d_out >= probe_m {
            return Some((1.0, 1.0, true));
        }
        if d_out <= 1e-4 {
            return None;
        }
        let rem_dist = (d_sec1 - policy.section1_collar_m).max(0.0);
        let span = if d_sec1 >= probe_m - 1e-4 {
            policy.fringe_m
        } else {
            (d_out + rem_dist).clamp(1e-4, ROAD_SHOULDER_MAX_PROBE_M)
        };
        let t_raw = (d_out / span).clamp(0.0, 1.0);
        // Taper organic noise to 0 at both c0 and c1+collar so neither edge leaps or leaks.
        let noise_envelope = smoothstep(0.0, 0.25, t_raw) * (1.0 - smoothstep(0.70, 1.0, t_raw));
        let noise_m = policy.noise_m * (span / policy.fringe_m.max(1e-4)).min(1.0) * noise_envelope;
        let eff = (d_out + noise_m * road_fbm(wx, wy)).max(0.0);
        let fringe = smoothstep(0.0, span, eff);
        if fringe <= 1e-4 {
            return None;
        }
        let vcol = wa * tri.va + wb * tri.vb + wc * tri.vc;
        let vcol_fade = smoothstep(0.35, 0.98, vcol);
        let alpha = fringe * vcol_fade;
        (alpha > 1e-4).then_some((fringe, alpha, false))
    }

    fn build_tyre_mask(&self, n: usize, origin_x: f32, origin_y: f32, cell: f32) -> Vec<f32> {
        let mut out = vec![1.0f32; n * n];
        let max_x = origin_x + n as f32 * cell;
        let max_y = origin_y + n as f32 * cell;
        let reach = TYRE_TRACK_OFFSET_M + 3.0 * TYRE_TRACK_SIGMA_M;
        for i in 0..self.route.len() - 1 {
            let a = self.route[i];
            let b = self.route[i + 1];
            let seg_min_x = a[0].min(b[0]) - reach;
            let seg_max_x = a[0].max(b[0]) + reach;
            let seg_min_y = a[1].min(b[1]) - reach;
            let seg_max_y = a[1].max(b[1]) + reach;
            if seg_max_x < origin_x
                || seg_min_x > max_x
                || seg_max_y < origin_y
                || seg_min_y > max_y
            {
                continue;
            }
            let x0 = (((seg_min_x - origin_x) / cell).floor() as i64).max(0) as usize;
            let x1 = (((seg_max_x - origin_x) / cell).ceil() as i64).clamp(0, n as i64) as usize;
            let y0 = (((seg_min_y - origin_y) / cell).floor() as i64).max(0) as usize;
            let y1 = (((seg_max_y - origin_y) / cell).ceil() as i64).clamp(0, n as i64) as usize;
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len2 = dx * dx + dy * dy;
            if len2 <= 1e-8 {
                continue;
            }
            let len = len2.sqrt();
            let s0 = self.route_s[i];
            for cy in y0..y1 {
                let wy = origin_y + (cy as f32 + 0.5) * cell;
                for cx in x0..x1 {
                    let wx = origin_x + (cx as f32 + 0.5) * cell;
                    let t = (((wx - a[0]) * dx + (wy - a[1]) * dy) / len2).clamp(0.0, 1.0);
                    let px = a[0] + dx * t;
                    let py = a[1] + dy * t;
                    let cx_v = wx - px;
                    let cy_v = wy - py;
                    if cx_v * cx_v + cy_v * cy_v > reach * reach {
                        continue;
                    }
                    let lateral = (cx_v * dy - cy_v * dx).abs() / len;
                    let d = (lateral - TYRE_TRACK_OFFSET_M).abs() / TYRE_TRACK_SIGMA_M;
                    if d >= 2.5 {
                        continue;
                    }
                    let gauss = (-0.5 * d * d).exp();
                    let s = s0 + t * len;
                    let variation =
                        0.85 + 0.15 * (0.5 + 0.5 * (s * std::f32::consts::TAU / 23.0).sin());
                    let factor = 1.0 - TYRE_MARK_DARKEN * gauss * variation;
                    let idx = cy * n + cx;
                    if factor < out[idx] {
                        out[idx] = factor;
                    }
                }
            }
        }
        out
    }

    fn rasterize_albedo(
        &self,
        tile_tris: &[u32],
        bounds_m: [f32; 3],
        dim: usize,
        masks: &MaskSampling<'_>,
        albedo: &mut [u8],
    ) {
        let [x0, y0, size] = bounds_m;
        let px_per_m = dim as f32 / size;
        for &ti in tile_tris {
            let t = &self.tris[ti as usize];
            let Some(tri) = RasterTri::new(t) else {
                continue;
            };
            let (px0, px1, py0, py1) = tri.pixel_bounds(x0, y0, px_per_m, dim as i64, dim as i64);
            if px1 <= px0 || py1 <= py0 {
                continue;
            }
            let lod = if t.diffuse == u32::MAX {
                0.0
            } else {
                road_texture_lod(
                    &self.diffuse_textures[t.diffuse as usize],
                    t.uv_per_m,
                    px_per_m,
                )
            };
            for py_i in py0..py1 {
                let py = py_i as usize;
                let wy = y0 + (py_i as f32 + 0.5) / px_per_m;
                for px_i in px0..px1 {
                    let px = px_i as usize;
                    let wx = x0 + (px_i as f32 + 0.5) / px_per_m;
                    let Some((wa, wb, wc)) = tri.barycentric(wx, wy) else {
                        continue;
                    };
                    let Some((fringe, base_alpha, inside_collar)) =
                        self.eval_road_overlay_alpha(wx, wy, (wa, wb, wc), &tri, masks)
                    else {
                        continue;
                    };
                    let (u, v) = if t.world_uv_tile_m > 0.0 {
                        (wx / t.world_uv_tile_m, wy / t.world_uv_tile_m)
                    } else {
                        (
                            wa * tri.uva[0] + wb * tri.uvb[0] + wc * tri.uvc[0],
                            wa * tri.uva[1] + wb * tri.uvb[1] + wc * tri.uvc[1],
                        )
                    };
                    let (mut road, tex_alpha) = if t.diffuse == u32::MAX {
                        (FALLBACK_ROAD_RGB, 1.0)
                    } else {
                        let mut texel = [0.0f32; 4];
                        sample_texture_mip(
                            &self.diffuse_textures[t.diffuse as usize],
                            u,
                            v,
                            lod,
                            &mut texel,
                        );
                        (
                            [texel[0], texel[1], texel[2]],
                            (texel[3] / 255.0).clamp(0.0, 1.0),
                        )
                    };
                    let alpha = if inside_collar {
                        base_alpha
                    } else {
                        base_alpha * tex_alpha
                    };
                    if alpha <= 1e-4 {
                        continue;
                    }
                    if masks.tyre.is_some() && fringe > 0.5 {
                        let factor = masks.sample_tyre(wx, wy);
                        road[0] *= factor;
                        road[1] *= factor;
                        road[2] *= factor;
                    }
                    let tint = (1.0 - fringe).clamp(0.0, 1.0) * self.verge_policy().edge_tint_blend;
                    let dst = &mut albedo[(py * dim + px) * 4..(py * dim + px) * 4 + 4];
                    if self.surface_class == RoadSurfaceClass::GravelOrDirt {
                        self.adjust_gravel_overlay_pixel(
                            t.diffuse,
                            &mut road,
                            [f32::from(dst[0]), f32::from(dst[1]), f32::from(dst[2])],
                            inside_collar,
                        );
                    }
                    for c in 0..3 {
                        let base_lin = srgb_to_linear((f32::from(dst[c]) / 255.0).clamp(0.0, 1.0));
                        let road_lin = srgb_to_linear((road[c] / 255.0).clamp(0.0, 1.0));
                        let tinted_road_lin = road_lin + (base_lin - road_lin) * tint;
                        let out_lin = base_lin + (tinted_road_lin - base_lin) * alpha;
                        dst[c] = (linear_to_srgb(out_lin.clamp(0.0, 1.0)) * 255.0)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                    dst[3] = 255;
                }
            }
        }
    }

    fn rasterize_normal(
        &self,
        tile_tris: &[u32],
        bounds_m: [f32; 3],
        dim: usize,
        masks: &MaskSampling<'_>,
        normal: &mut [u8],
    ) {
        let [x0, y0, size] = bounds_m;
        let px_per_m = dim as f32 / size;
        let mut road = [0.0f32; 4];
        for &ti in tile_tris {
            let t = &self.tris[ti as usize];
            let Some(tri) = RasterTri::new(t) else {
                continue;
            };
            let (px0, px1, py0, py1) = tri.pixel_bounds(x0, y0, px_per_m, dim as i64, dim as i64);
            if px1 <= px0 || py1 <= py0 {
                continue;
            }
            let lod = if t.normal == u32::MAX {
                0.0
            } else {
                road_texture_lod(
                    &self.normal_textures[t.normal as usize],
                    t.uv_per_m,
                    px_per_m,
                )
            };
            let diff_lod = if t.diffuse == u32::MAX {
                0.0
            } else {
                road_texture_lod(
                    &self.diffuse_textures[t.diffuse as usize],
                    t.uv_per_m,
                    px_per_m,
                )
            };
            let mut diff_texel = [0.0f32; 4];
            for py_i in py0..py1 {
                let py = py_i as usize;
                let wy = y0 + (py_i as f32 + 0.5) / px_per_m;
                for px_i in px0..px1 {
                    let px = px_i as usize;
                    let wx = x0 + (px_i as f32 + 0.5) / px_per_m;
                    let Some((wa, wb, wc)) = tri.barycentric(wx, wy) else {
                        continue;
                    };
                    let Some((_, base_alpha, inside_collar)) =
                        self.eval_road_overlay_alpha(wx, wy, (wa, wb, wc), &tri, masks)
                    else {
                        continue;
                    };
                    let (u, v) = if t.world_uv_tile_m > 0.0 {
                        (wx / t.world_uv_tile_m, wy / t.world_uv_tile_m)
                    } else {
                        (
                            wa * tri.uva[0] + wb * tri.uvb[0] + wc * tri.uvc[0],
                            wa * tri.uva[1] + wb * tri.uvb[1] + wc * tri.uvc[1],
                        )
                    };
                    let alpha = if !inside_collar && t.diffuse != u32::MAX {
                        sample_texture_mip(
                            &self.diffuse_textures[t.diffuse as usize],
                            u,
                            v,
                            diff_lod,
                            &mut diff_texel,
                        );
                        base_alpha * (diff_texel[3] / 255.0).clamp(0.0, 1.0)
                    } else {
                        base_alpha
                    };
                    if alpha <= 1e-4 {
                        continue;
                    }
                    let (rnx, rny, rnz) = sample_road_normal_unit(
                        &self.normal_textures,
                        t.normal,
                        u,
                        v,
                        lod,
                        &mut road,
                    );
                    let idx = (py * dim + px) * 4;
                    blend_normal_pixel(&mut normal[idx..idx + 4], (rnx, rny, rnz), alpha);
                }
            }
        }
    }
}

impl RoadBakeScene {
    fn adjust_gravel_overlay_pixel(
        &self,
        diff_idx: u32,
        road: &mut [f32; 3],
        base_srgb: [f32; 3],
        inside_collar: bool,
    ) {
        let di = diff_idx as usize;
        let scale = self.overlay_diffuse_scales.get(di).copied().unwrap_or(1.0);
        let interior_luma = self.overlay_diffuse_interior_luma.get(di).copied();
        let mut lin = [
            srgb_to_linear((road[0] / 255.0).clamp(0.0, 1.0)) * scale,
            srgb_to_linear((road[1] / 255.0).clamp(0.0, 1.0)) * scale,
            srgb_to_linear((road[2] / 255.0).clamp(0.0, 1.0)) * scale,
        ];
        let blend = GRAVEL_ROAD_CHROMA_HARMONIZE_STRENGTH;
        if blend > 1e-5
            && let Some(terr_rgb) = self.terrain_mean_linear_rgb
        {
            let tr = terr_rgb[0].max(0.0);
            let tg = terr_rgb[1].max(0.0);
            let tb = terr_rgb[2].max(0.0);
            let terr_luma = 0.2126 * tr + 0.7152 * tg + 0.0722 * tb;
            let px_luma = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
            if terr_luma > 1e-5 && px_luma > 1e-5 {
                let terr_chroma = [tr / terr_luma, tg / terr_luma, tb / terr_luma];
                for c in 0..3 {
                    let ch = lin[c] / px_luma;
                    lin[c] = (px_luma * (ch * (1.0 - blend) + terr_chroma[c] * blend)).max(0.0);
                }
            }
        }
        let mut clamped = false;
        if !inside_collar && let Some(ref_luma) = interior_luma {
            let px_luma = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
            let base_luma = 0.2126 * srgb_to_linear((base_srgb[0] / 255.0).clamp(0.0, 1.0))
                + 0.7152 * srgb_to_linear((base_srgb[1] / 255.0).clamp(0.0, 1.0))
                + 0.0722 * srgb_to_linear((base_srgb[2] / 255.0).clamp(0.0, 1.0));
            let ceiling = ref_luma.max(base_luma);
            if px_luma > ceiling && px_luma > 1e-5 {
                let k = ceiling / px_luma;
                lin[0] *= k;
                lin[1] *= k;
                lin[2] *= k;
                clamped = true;
            }
        }
        if (scale - 1.0).abs() > 1e-6
            || (blend > 1e-5 && self.terrain_mean_linear_rgb.is_some())
            || clamped
        {
            for c in 0..3 {
                road[c] = (linear_to_srgb(lin[c].clamp(0.0, 1.0)) * 255.0).clamp(0.0, 255.0);
            }
        }
    }
}

fn compute_overlay_diffuse_calibration(
    diffuse_textures: &[RoadTexture],
    surface_class: RoadSurfaceClass,
) -> (Vec<f32>, Vec<f32>) {
    if surface_class != RoadSurfaceClass::GravelOrDirt {
        return (Vec::new(), Vec::new());
    }
    let mut scales = Vec::with_capacity(diffuse_textures.len());
    let mut lumas = Vec::with_capacity(diffuse_textures.len());
    for tex in diffuse_textures {
        let Some(m0) = tex.levels.first() else {
            scales.push(1.0);
            lumas.push(GRAVEL_ROAD_TARGET_LINEAR_LUMA / TERRAIN_GLOBAL_COLOR_INTENSITY);
            continue;
        };
        let (x0, x1) = interior_u_range(tex.width);
        let mut sum_luma = 0.0f64;
        let mut count = 0usize;
        for y in 0..tex.height {
            let row = y * tex.width;
            for x in x0..x1 {
                let p = (row + x) * 4;
                let r = srgb_to_linear(f32::from(m0[p]) / 255.0);
                let g = srgb_to_linear(f32::from(m0[p + 1]) / 255.0);
                let b = srgb_to_linear(f32::from(m0[p + 2]) / 255.0);
                sum_luma += 0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b);
                count += 1;
            }
        }
        let raw_mean = if count > 0 {
            (sum_luma / count as f64) as f32
        } else {
            GRAVEL_ROAD_TARGET_LINEAR_LUMA
        };
        let compress = if raw_mean.is_finite() && raw_mean > GRAVEL_ROAD_MAX_LINEAR_LUMA {
            GRAVEL_ROAD_TARGET_LINEAR_LUMA / raw_mean
        } else {
            1.0
        };
        let scale = compress / TERRAIN_GLOBAL_COLOR_INTENSITY;
        scales.push(scale);
        lumas.push(raw_mean * scale);
    }
    (scales, lumas)
}

fn sample_road_normal_unit(
    normal_textures: &[RoadTexture],
    normal_idx: u32,
    u: f32,
    v: f32,
    lod: f32,
    scratch: &mut [f32; 4],
) -> (f32, f32, f32) {
    if normal_idx == u32::MAX {
        return (0.0, 0.0, 1.0);
    }
    sample_texture_mip(&normal_textures[normal_idx as usize], u, v, lod, scratch);
    let nx = (scratch[0] / 255.0) * 2.0 - 1.0;
    let ny = (scratch[1] / 255.0) * 2.0 - 1.0;
    let nz = (scratch[2] / 255.0) * 2.0 - 1.0;
    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
    (nx / len, ny / len, nz / len)
}

fn blend_normal_pixel(base: &mut [u8], road_nrm: (f32, f32, f32), alpha: f32) {
    let bnx = (f32::from(base[0]) / 255.0) * 2.0 - 1.0;
    let bny = (f32::from(base[1]) / 255.0) * 2.0 - 1.0;
    let bnz = (f32::from(base[2]) / 255.0) * 2.0 - 1.0;
    let inv = 1.0 - alpha;
    let mx = bnx * inv + road_nrm.0 * alpha;
    let my = bny * inv + road_nrm.1 * alpha;
    let mz = bnz * inv + road_nrm.2 * alpha;
    let len = (mx * mx + my * my + mz * mz).sqrt().max(1e-5);
    base[0] = ((mx / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
    base[1] = ((my / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
    base[2] = ((mz / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
    base[3] = 255;
}

/// Stage-wide road texture bases chosen once from all procedural road `.PRM` materials.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct StageRoadTextures {
    /// Road-space diffuse (`MaterialMap1`/`MaterialMap2`, e.g. `RS_ASPHALT_*`) for `uv0` road coordinates.
    pub road_diffuse: Option<String>,
    pub road_normal: Option<String>,
    /// World-space detail diffuse (`MaterialWorldMap`, e.g. `WS_ASPHALT_*`) for planar world UVs.
    pub world_diffuse: Option<String>,
    pub world_normal: Option<String>,
}

/// Distinct stage road-space `MaterialMap1/2` + paired `NormalMap` `.PTX` variant, ordered
/// deterministically by descending usage weight (triangle count, falling back to material count
/// for section-less assets) and then ascending URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StageRoadTextureVariant {
    pub diffuse_uri: String,
    pub normal_uri: Option<String>,
    pub ior_uri: Option<String>,
    pub tire_map_uri: Option<String>,
    pub usage_count: usize,
}

fn is_world_overlay_uri(uri: &str) -> bool {
    let fname = uri.rsplit(['/', '\\']).next().unwrap_or(uri);
    fname.to_ascii_uppercase().starts_with("WS_")
}

fn asset_material_tri_count(asset: &ExtractedPrmAsset, mat_idx: usize) -> usize {
    if asset.prm.sections.is_empty() {
        return 1;
    }
    let mut tris = 0usize;
    for sec in &asset.prm.sections {
        if let Some(lod0) = sec.lods.first() {
            for sub in &lod0.submeshes {
                if sub.material_index as usize == mat_idx {
                    tris += sub.indices.len() / 3;
                }
            }
        }
    }
    tris
}

/// Collect all distinct stage road-space `MaterialMap1/2` + matching `NormalMap` `.PTX` variants
/// across procedural road `.PRM` materials (never `MaterialWorldMap` / `WS_*` dot overlays),
/// sorted deterministically by descending usage count and then ascending URI.
pub(crate) fn collect_stage_road_texture_variants(
    prm_assets: &[ExtractedPrmAsset],
) -> Vec<StageRoadTextureVariant> {
    struct VariantAccum {
        usage_count: usize,
        normal_uri: Option<String>,
        ior_uri: Option<String>,
        tire_map_uri: Option<String>,
    }
    let mut road_tally: BTreeMap<String, VariantAccum> = BTreeMap::new();
    for asset in prm_assets {
        if asset.kind == PrmSourceKind::SplineSkinned {
            continue;
        }
        for (mat_idx, mat) in asset.prm.materials.iter().enumerate() {
            if !mat.is_procedural_road() {
                continue;
            }
            let Some(uri) = mat.road_space_diffuse_map() else {
                continue;
            };
            if is_world_overlay_uri(uri) {
                continue;
            }
            let weight = asset_material_tri_count(asset, mat_idx);
            if weight == 0 {
                continue;
            }
            let entry = road_tally
                .entry(uri.to_string())
                .or_insert_with(|| VariantAccum {
                    usage_count: 0,
                    normal_uri: mat.road_space_normal_map().map(str::to_string),
                    ior_uri: mat
                        .road_space_ior_map()
                        .or_else(|| mat.ior_map())
                        .map(str::to_string),
                    tire_map_uri: mat.tire_marks_map().map(str::to_string),
                });
            entry.usage_count += weight;
            if entry.normal_uri.is_none() {
                entry.normal_uri = mat.road_space_normal_map().map(str::to_string);
            }
            if entry.ior_uri.is_none() {
                entry.ior_uri = mat
                    .road_space_ior_map()
                    .or_else(|| mat.ior_map())
                    .map(str::to_string);
            }
            if entry.tire_map_uri.is_none() {
                entry.tire_map_uri = mat.tire_marks_map().map(str::to_string);
            }
        }
    }
    let mut variants: Vec<StageRoadTextureVariant> = road_tally
        .into_iter()
        .map(|(diffuse_uri, acc)| {
            let normal_uri = acc
                .normal_uri
                .filter(|n| !is_world_overlay_uri(n))
                .or_else(|| normal_sibling(&diffuse_uri));
            StageRoadTextureVariant {
                diffuse_uri,
                normal_uri,
                ior_uri: acc.ior_uri,
                tire_map_uri: acc.tire_map_uri,
                usage_count: acc.usage_count,
            }
        })
        .collect();
    variants.sort_by(|a, b| {
        b.usage_count
            .cmp(&a.usage_count)
            .then_with(|| a.diffuse_uri.cmp(&b.diffuse_uri))
    });
    variants
}

/// Texture indices preloaded once into [`RoadTextureLoader`] for procedural road materials.
#[derive(Debug, Clone, Copy)]
struct LoadedRoadBases {
    road_diffuse: u32,
    road_normal: u32,
    world_diffuse: u32,
    world_normal: u32,
}

/// Pick the most referenced road-space and world-space procedural road textures across the
/// stage (ties broken lexicographically for determinism), matching legacy `road_texture_base`.
pub(crate) fn select_stage_road_textures(prm_assets: &[ExtractedPrmAsset]) -> StageRoadTextures {
    let variants = collect_stage_road_texture_variants(prm_assets);
    let mut world_tally: BTreeMap<String, (usize, Option<String>)> = BTreeMap::new();
    for asset in prm_assets {
        if asset.kind == PrmSourceKind::SplineSkinned {
            continue;
        }
        for mat in &asset.prm.materials {
            if !mat.is_procedural_road() {
                continue;
            }
            if let Some(uri) = mat.world_diffuse_map() {
                let entry = world_tally
                    .entry(uri.to_string())
                    .or_insert_with(|| (0, mat.world_normal_map().map(str::to_string)));
                entry.0 += 1;
                if entry.1.is_none() {
                    entry.1 = mat.world_normal_map().map(str::to_string);
                }
            }
        }
    }
    let (road_diffuse, road_normal) = match variants.into_iter().next() {
        Some(v) => (Some(v.diffuse_uri), v.normal_uri),
        None => (None, None),
    };
    let (world_diffuse, world_normal) = match world_tally
        .iter()
        .max_by(|a, b| a.1.0.cmp(&b.1.0).then_with(|| b.0.cmp(a.0)))
    {
        Some((diffuse, (_, normal))) => (
            Some(diffuse.clone()),
            normal.clone().or_else(|| normal_sibling(diffuse)),
        ),
        None => (None, None),
    };
    StageRoadTextures {
        road_diffuse,
        road_normal,
        world_diffuse,
        world_normal,
    }
}

/// Borrowed RGBA8 mip-0 pixels for a single road-space variant fed into
/// [`build_detiled_road_simple_strip`].
#[derive(Debug, Clone, Copy)]
pub struct RoadSimpleVariantRgba<'a> {
    pub width: u32,
    pub height: u32,
    pub diffuse_rgba: &'a [u8],
    pub normal_rgba: Option<(u32, u32, &'a [u8])>,
}

/// Borrowed RGBA8 mip-0 pixels for an optional WRCG `MaterialTireMap` overlay
/// (`TARMAC_USURES_A` / `DAMAGEMARKS_ASPHALT_CRACKS_01`).
#[derive(Debug, Clone, Copy)]
pub struct RoadTireMapRgba<'a> {
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
}

/// Borrowed descriptor + RGBA8 pixels for one distinct road material slot (Wave 2
/// multi-material `RoadSimple` cooking).
#[derive(Debug, Clone, Copy)]
pub struct RoadSimpleMaterialSlot<'a> {
    pub diffuse_uri: &'a str,
    pub surface_class: RoadSurfaceClass,
    pub variant: RoadSimpleVariantRgba<'a>,
    pub ior_uri: Option<&'a str>,
    pub tire_map_uri: Option<&'a str>,
    pub tire_map_rgba: Option<RoadTireMapRgba<'a>>,
    /// `true` for the appended curb-bevel-free, horizontally periodic intersection slot
    /// (`MI_<Stage>RoadSimplePlanar`), bound to zero-UV (`degenerate`) `Section 1` triangles.
    pub is_planar_intersection: bool,
}

/// Resolve the effective high-pass detrending sigma (pixels) for a road slot.
/// Concrete/slab/block/paving/cobblestone textures (including `03_02`) and gravel/snow maps
/// disable detrending (`0.0`) so expansion joints, masonry seams, tonal variety, and rocky
/// contrast remain sharp.
#[must_use]
pub fn effective_road_detrend_sigma_px(surface_class: RoadSurfaceClass, diffuse_uri: &str) -> f32 {
    let up = diffuse_uri.to_ascii_uppercase();
    if matches!(
        surface_class,
        RoadSurfaceClass::GravelOrDirt | RoadSurfaceClass::Snow
    ) || up.contains("CONCRETE")
        || up.contains("BLOCK")
        || up.contains("SLAB")
        || up.contains("PAV")
        || up.contains("COBBLE")
        || up.contains("03_02")
    {
        0.0
    } else {
        surface_class.verge_policy().detrend_sigma_px
    }
}

fn should_skip_tire_map_overlay(diffuse_uri: &str) -> bool {
    let up = diffuse_uri.to_ascii_uppercase();
    up.contains("COBBLE") || up.contains("PAVE")
}

fn composite_tire_map_rgba(diffuse_rgba: &mut [u8], w: usize, h: usize, tire: RoadTireMapRgba<'_>) {
    let tw = tire.width as usize;
    let th = tire.height as usize;
    if tw == 0 || th == 0 || tire.rgba.len() < tw * th * 4 || diffuse_rgba.len() < w * h * 4 {
        return;
    }
    for y in 0..h {
        let sy = ((y as f32 + 0.5) * th as f32 / h as f32 - 0.5).rem_euclid(th as f32);
        let y0 = sy.floor() as usize % th;
        let y1 = (y0 + 1) % th;
        let ty = sy - sy.floor();
        for x in 0..w {
            let sx = ((x as f32 + 0.5) * tw as f32 / w as f32 - 0.5).clamp(0.0, (tw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(tw - 1);
            let tx = sx - x0 as f32;
            let p00 = (y0 * tw + x0) * 4;
            let p10 = (y0 * tw + x1) * 4;
            let p01 = (y1 * tw + x0) * 4;
            let p11 = (y1 * tw + x1) * 4;
            let sample_ch = |c: usize| -> f32 {
                let top = f32::from(tire.rgba[p00 + c])
                    + (f32::from(tire.rgba[p10 + c]) - f32::from(tire.rgba[p00 + c])) * tx;
                let bot = f32::from(tire.rgba[p01 + c])
                    + (f32::from(tire.rgba[p11 + c]) - f32::from(tire.rgba[p01 + c])) * tx;
                top + (bot - top) * ty
            };
            let alpha = (sample_ch(3) / 255.0).clamp(0.0, 1.0) * TIRE_MAP_COMPOSITE_STRENGTH;
            if alpha <= 1e-4 {
                continue;
            }
            let dst = (y * w + x) * 4;
            for c in 0..3 {
                let base = f32::from(diffuse_rgba[dst + c]);
                let overlay = sample_ch(c);
                diffuse_rgba[dst + c] = (base * (1.0 - alpha) + overlay * alpha)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
}

const NON_SNOW_ROAD_MAX_LINEAR_LUMA: f32 = 0.28;
const NON_SNOW_ROAD_TARGET_LINEAR_LUMA: f32 = 0.26;
const GRAVEL_ROAD_MAX_LINEAR_LUMA: f32 = 0.175;
const GRAVEL_ROAD_TARGET_LINEAR_LUMA: f32 = 0.160;
const GRAVEL_NORMAL_NOISE_THRESHOLD: f32 = 18.0;
const GRAVEL_NORMAL_EXCESS_SLOPE: f32 = 0.10;

fn gravel_normal_xy_scale(mean_abs: f32) -> f32 {
    if !mean_abs.is_finite() || mean_abs <= GRAVEL_NORMAL_NOISE_THRESHOLD {
        return 1.0;
    }
    let target = GRAVEL_NORMAL_NOISE_THRESHOLD
        + (mean_abs - GRAVEL_NORMAL_NOISE_THRESHOLD) * GRAVEL_NORMAL_EXCESS_SLOPE;
    (target / mean_abs).clamp(0.0, 1.0)
}

/// Smoothly attenuate overly spiky `GravelOrDirt` tangent-space `RoadSimpleN` maps toward
/// `18.0 + (mean - 18.0) * 0.10` when mean `max(|nx - 128|, |ny - 128|) > 18.0`, then
/// renormalize unit `nz` while leaving alpha untouched. Calm gravel (`<= 18.0`), tarmac, and
/// snow normal maps are returned unchanged.
fn attenuate_noisy_gravel_normal_rgba(normal_rgba: &mut [u8], surface_class: RoadSurfaceClass) {
    if surface_class != RoadSurfaceClass::GravelOrDirt {
        return;
    }
    let pixels = normal_rgba.as_chunks_mut::<4>().0;
    if pixels.is_empty() {
        return;
    }
    let (sum_abs_dx, sum_abs_dy) = pixels.iter().fold((0.0_f64, 0.0_f64), |(ax, ay), px| {
        (
            ax + (f64::from(px[0]) - 128.0).abs(),
            ay + (f64::from(px[1]) - 128.0).abs(),
        )
    });
    let inv_len = 1.0 / pixels.len() as f64;
    let mean_abs = (sum_abs_dx * inv_len).max(sum_abs_dy * inv_len) as f32;
    let scale = gravel_normal_xy_scale(mean_abs);
    if scale >= 1.0 {
        return;
    }
    for px in pixels.iter_mut() {
        let dx = (f32::from(px[0]) - 128.0) * scale;
        let dy = (f32::from(px[1]) - 128.0) * scale;
        let nx = (dx / 127.5).clamp(-0.995, 0.995);
        let ny = (dy / 127.5).clamp(-0.995, 0.995);
        let xy_sq = nx * nx + ny * ny;
        let (ux, uy, uz) = if xy_sq > 0.99 {
            let s = (0.99 / xy_sq).sqrt();
            (nx * s, ny * s, 0.1_f32)
        } else {
            (nx, ny, (1.0 - xy_sq).sqrt())
        };
        px[0] = (128.0 + ux * 127.5).round().clamp(0.0, 255.0) as u8;
        px[1] = (128.0 + uy * 127.5).round().clamp(0.0, 255.0) as u8;
        px[2] = (128.0 + uz * 127.5).round().clamp(0.0, 255.0) as u8;
    }
}

/// Scale overly bright non-snow `RoadSimpleB` strips down while preserving linear chromaticity
/// and contrast: tarmac/concrete clamp above `0.28` -> `0.26`, gravel/dirt softly tame bright
/// sandy/chalky textures above `0.175` -> `0.160` (matching `M_ServiceParkTerrain` dry gravel
/// verges `0.160` and leaving Kenya terracotta ~`0.160` untouched while taming Greece, Estonia,
/// and Mexico gravel `0.19..0.30` against bright road-vs-verge splits). Snow/ice roads are left
/// untouched.
fn compress_chalky_non_snow_road_albedo(diffuse_rgba: &mut [u8], surface_class: RoadSurfaceClass) {
    let (max_luma, target_luma) = match surface_class {
        RoadSurfaceClass::Snow => return,
        RoadSurfaceClass::GravelOrDirt => {
            (GRAVEL_ROAD_MAX_LINEAR_LUMA, GRAVEL_ROAD_TARGET_LINEAR_LUMA)
        }
        RoadSurfaceClass::Tarmac => (
            NON_SNOW_ROAD_MAX_LINEAR_LUMA,
            NON_SNOW_ROAD_TARGET_LINEAR_LUMA,
        ),
    };
    let pixels = diffuse_rgba.as_chunks_mut::<4>().0;
    if pixels.is_empty() {
        return;
    }
    let mut sum_luma = 0.0f64;
    for px in pixels.iter() {
        let r = srgb_to_linear(f32::from(px[0]) / 255.0);
        let g = srgb_to_linear(f32::from(px[1]) / 255.0);
        let b = srgb_to_linear(f32::from(px[2]) / 255.0);
        sum_luma += 0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b);
    }
    let mean_luma = (sum_luma / pixels.len() as f64) as f32;
    if !mean_luma.is_finite() || mean_luma <= max_luma {
        return;
    }
    let scale = target_luma / mean_luma;
    for px in pixels.iter_mut() {
        for ch in &mut px[..3] {
            let lin = srgb_to_linear(f32::from(*ch) / 255.0) * scale;
            *ch = (linear_to_srgb(lin.clamp(0.0, 1.0)) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
}

/// Blend gravel/dirt road chromaticity toward `terrain_mean_linear_rgb` (e.g. a stage's mean
/// `.PWS` terrain albedo) at `strength` (`0.0..=1.0`, typical `0.65`) while preserving every
/// pixel's Rec.709 linear luminance and local pebble contrast.
pub(crate) fn harmonize_gravel_road_with_terrain_chroma(
    rgba: &mut [u8],
    terrain_mean_linear_rgb: [f32; 3],
    strength: f32,
) {
    let blend = strength.clamp(0.0, 1.0);
    if !blend.is_finite() || blend <= 1e-5 {
        return;
    }
    if !terrain_mean_linear_rgb.iter().all(|c| c.is_finite()) {
        return;
    }
    let tr = terrain_mean_linear_rgb[0].max(0.0);
    let tg = terrain_mean_linear_rgb[1].max(0.0);
    let tb = terrain_mean_linear_rgb[2].max(0.0);
    let terr_luma = 0.2126 * tr + 0.7152 * tg + 0.0722 * tb;
    if terr_luma <= 1e-5 {
        return;
    }
    let terr_chroma = [tr / terr_luma, tg / terr_luma, tb / terr_luma];
    for px in rgba.as_chunks_mut::<4>().0 {
        let lin = [
            srgb_to_linear(f32::from(px[0]) / 255.0),
            srgb_to_linear(f32::from(px[1]) / 255.0),
            srgb_to_linear(f32::from(px[2]) / 255.0),
        ];
        let luma = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
        if luma <= 1e-5 {
            continue;
        }
        for c in 0..3 {
            let px_chroma = lin[c] / luma;
            let blended = px_chroma * (1.0 - blend) + terr_chroma[c] * blend;
            let out_lin = (luma * blended).clamp(0.0, 1.0);
            px[c] = (linear_to_srgb(out_lin) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Build a detiled `2x`-taller `RoadSimple` strip with URI-aware detrending (concrete/slab maps
/// keep crisp joints at `0.0 px`), disabled `flip_v` normal inversion, optional
/// `MaterialTireMap` alpha wear/crack compositing (skipped on `COBBLE` / `PAVE` masonry roads),
/// and non-snow chalk-albedo clamping.
#[must_use]
pub fn build_detiled_road_simple_strip_for_surface_with_tire_map(
    variants: &[RoadSimpleVariantRgba<'_>],
    max_width: u32,
    surface_class: RoadSurfaceClass,
    diffuse_uri: &str,
    tire_map: Option<RoadTireMapRgba<'_>>,
) -> Option<DetiledRoadSimpleStrip> {
    let sigma = effective_road_detrend_sigma_px(surface_class, diffuse_uri);
    let mut strip = build_detiled_road_simple_strip(variants, max_width, sigma)?;
    if let Some(tire) = tire_map
        && !should_skip_tire_map_overlay(diffuse_uri)
    {
        composite_tire_map_rgba(
            &mut strip.diffuse_rgba,
            strip.width as usize,
            strip.height as usize,
            tire,
        );
    }
    compress_chalky_non_snow_road_albedo(&mut strip.diffuse_rgba, surface_class);
    if let Some(nrm) = strip.normal_rgba.as_mut() {
        attenuate_noisy_gravel_normal_rgba(nrm, surface_class);
    }
    Some(strip)
}

/// Build an interior-cropped (`[0.15, 0.85]`), curb-bevel-free, horizontally periodic
/// `out_w × (2 * out_w)` road strip for zero-UV (`degenerate`) planar crossroad triangles.
///
/// Detrends diffuse RGB toward a flat interior mean and tangent normals `(nx, ny)` toward `0.0`
/// (stripping baked outer curb bevels and road crown), applies a seam-free horizontal cosine
/// crossfade wrap in U (zero mirror crease), then stitches the same V-periodic strip layout
/// (`v_scale = ROAD_SIMPLE_V_SCALE = 0.5`) as regular `RoadSimple` lane strips so intersections
/// match incoming lane albedo/luma with zero ridge across `u = k`.
#[must_use]
pub fn build_detiled_planar_road_simple_strip_for_surface(
    variants: &[RoadSimpleVariantRgba<'_>],
    max_width: u32,
    surface_class: RoadSurfaceClass,
    diffuse_uri: &str,
) -> Option<DetiledRoadSimpleStrip> {
    build_detiled_planar_road_simple_strip_for_surface_with_tire_map(
        variants,
        max_width,
        surface_class,
        diffuse_uri,
        None,
    )
}

/// Build an interior-cropped (`[0.15, 0.85]`), curb-bevel-free, horizontally periodic
/// `out_w × (2 * out_w)` road strip for zero-UV (`degenerate`) planar crossroad triangles,
/// optionally compositing the primary lane's `MaterialTireMap` overlay before cropping so
/// `BPlanar` matches incoming `RoadSimpleB [0.15..0.85]` luma seamlessly.
#[must_use]
pub fn build_detiled_planar_road_simple_strip_for_surface_with_tire_map(
    variants: &[RoadSimpleVariantRgba<'_>],
    max_width: u32,
    surface_class: RoadSurfaceClass,
    diffuse_uri: &str,
    tire_map: Option<RoadTireMapRgba<'_>>,
) -> Option<DetiledRoadSimpleStrip> {
    if max_width == 0 {
        return None;
    }
    let primary = variants.iter().find(|v| {
        v.width > 0 && v.height > 0 && v.diffuse_rgba.len() >= (v.width * v.height * 4) as usize
    })?;
    let out_w = primary.width.min(max_width) as usize;
    let tile_h = out_w;
    let out_h = tile_h * 2;
    let sigma = effective_road_detrend_sigma_px(surface_class, diffuse_uri);
    let bands = build_strip_bands(1, tile_h);

    let mut pri_diff_raw = resample_rgba_bilinear(
        primary.width as usize,
        primary.height as usize,
        primary.diffuse_rgba,
        out_w,
        tile_h,
        false,
    );
    if let Some(tire) = tire_map
        && !should_skip_tire_map_overlay(diffuse_uri)
    {
        composite_tire_map_rgba(&mut pri_diff_raw, out_w, tile_h, tire);
    }
    let (cw, diff_crop) = crop_interior_u_rgba(out_w, tile_h, &pri_diff_raw);
    let diff_flat = detrend_diffuse_flat_u_rgba(cw, tile_h, &diff_crop, sigma);
    let diff_resamp = resample_rgba_bilinear(cw, tile_h, &diff_flat, out_w, tile_h, false);
    let diff_periodic = make_periodic_u_rgba(out_w, tile_h, &diff_resamp, false);
    let mut diffuse_rgba =
        stitch_periodic_strip(&[&diff_periodic], &bands, out_w, tile_h, out_h, false);
    compress_chalky_non_snow_road_albedo(&mut diffuse_rgba, surface_class);

    let normal_rgba = valid_normal_slice(primary).map(|(nw, nh, nrgba)| {
        let nrm_raw = resample_rgba_bilinear(nw, nh, nrgba, out_w, tile_h, true);
        let (ncw, nrm_crop) = crop_interior_u_rgba(out_w, tile_h, &nrm_raw);
        let zeros = vec![0.0_f32; ncw];
        let nrm_flat =
            detrend_road_normal_rgba_with_profile(ncw, tile_h, &nrm_crop, sigma, Some(&zeros));
        let nrm_resamp = resample_rgba_bilinear(ncw, tile_h, &nrm_flat, out_w, tile_h, true);
        let nrm_periodic = make_periodic_u_rgba(out_w, tile_h, &nrm_resamp, true);
        let mut stitched =
            stitch_periodic_strip(&[&nrm_periodic], &bands, out_w, tile_h, out_h, true);
        attenuate_noisy_gravel_normal_rgba(&mut stitched, surface_class);
        stitched
    });

    Some(DetiledRoadSimpleStrip {
        width: out_w as u32,
        height: out_h as u32,
        v_scale: ROAD_SIMPLE_V_SCALE,
        diffuse_rgba,
        normal_rgba,
    })
}

/// Crop the interior U band (`[0.15, 0.85]`) of the primary road's linear ORM (`L`) map, wrap
/// it seamlessly in U, and stitch the 2-band V-periodic strip (`out_w x 2*out_w`) matching
/// [`build_detiled_planar_road_simple_strip_for_surface`] without flat-mean detrending.
#[must_use]
pub fn build_planar_road_simple_orm_strip(
    width: u32,
    height: u32,
    orm_rgba: &[u8],
    max_width: u32,
) -> Option<(u32, u32, Vec<u8>)> {
    if max_width == 0
        || width == 0
        || height == 0
        || orm_rgba.len() < (width as usize) * (height as usize) * 4
    {
        return None;
    }
    let out_w = width.min(max_width) as usize;
    let tile_h = out_w;
    let out_h = tile_h * 2;
    let bands = build_strip_bands(1, tile_h);
    let raw = resample_rgba_bilinear(
        width as usize,
        height as usize,
        orm_rgba,
        out_w,
        tile_h,
        false,
    );
    let (cw, crop) = crop_interior_u_rgba(out_w, tile_h, &raw);
    let resamp = resample_rgba_bilinear(cw, tile_h, &crop, out_w, tile_h, false);
    let periodic = make_periodic_u_rgba(out_w, tile_h, &resamp, false);
    let stitched = stitch_periodic_strip(&[&periodic], &bands, out_w, tile_h, out_h, false);
    Some((out_w as u32, out_h as u32, stitched))
}

/// Build a detiled `2x`-taller `RoadSimple` strip using the detrending policy for `surface_class`
/// (tarmac detrends mid-band waves at `20.0 px`; gravel/dirt/snow keep raw rocky contrast at `0.0`).
#[must_use]
pub fn build_detiled_road_simple_strip_for_surface(
    variants: &[RoadSimpleVariantRgba<'_>],
    max_width: u32,
    surface_class: RoadSurfaceClass,
) -> Option<DetiledRoadSimpleStrip> {
    let mut strip = build_detiled_road_simple_strip(
        variants,
        max_width,
        surface_class.verge_policy().detrend_sigma_px,
    )?;
    if let Some(nrm) = strip.normal_rgba.as_mut() {
        attenuate_noisy_gravel_normal_rgba(nrm, surface_class);
    }
    Some(strip)
}

/// Detrended `2x`-taller non-repeating `M_Simple` road strip (`out_w × 2*out_w`).
///
/// `road_bake.rs` intentionally leaves `Section1RoadTri.uv0` unscaled; callers binding this
/// strip to `MI_<Stage>RoadSimple` must multiply Section 1 `uv0[..][1]` by `v_scale`
/// (`ROAD_SIMPLE_V_SCALE = 0.5`) so pebble density stays `3.56 mm/px` at half the repeat rate.
#[derive(Debug, Clone)]
pub struct DetiledRoadSimpleStrip {
    pub width: u32,
    pub height: u32,
    pub v_scale: f32,
    pub diffuse_rgba: Vec<u8>,
    pub normal_rgba: Option<Vec<u8>>,
}

fn box_blur_radii_for_sigma(sigma_px: f32) -> [usize; 3] {
    if !sigma_px.is_finite() || sigma_px <= 0.5 {
        return [0, 0, 0];
    }
    let var = sigma_px * sigma_px;
    let w_ideal = (12.0 * var / 3.0 + 1.0).sqrt();
    let mut wl = w_ideal.floor() as usize;
    if wl.is_multiple_of(2) {
        wl = wl.saturating_sub(1);
    }
    wl = wl.max(1);
    let wu = wl + 2;
    let m_ideal =
        (12.0 * var - 3.0 * (wl * wl) as f32 - 12.0 * wl as f32 - 9.0) / (-4.0 * wl as f32 - 4.0);
    let m = m_ideal.round().clamp(0.0, 3.0) as usize;
    [
        if 0 < m { wl / 2 } else { wu / 2 },
        if 1 < m { wl / 2 } else { wu / 2 },
        if 2 < m { wl / 2 } else { wu / 2 },
    ]
}

fn box_blur_h_clamp(src: &[f32], dst: &mut [f32], w: usize, h: usize, radius: usize) {
    if radius == 0 || w == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let norm = 1.0 / (2 * radius + 1) as f32;
    let max_x = (w - 1) as isize;
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out = &mut dst[y * w..(y + 1) * w];
        let mut sum = 0.0_f32;
        for k in -(radius as isize)..=(radius as isize) {
            sum += row[k.clamp(0, max_x) as usize];
        }
        out[0] = sum * norm;
        for (x, slot) in out.iter_mut().enumerate().take(w).skip(1) {
            let add_i = (x as isize + radius as isize).clamp(0, max_x) as usize;
            let sub_i = (x as isize - radius as isize - 1).clamp(0, max_x) as usize;
            sum += row[add_i] - row[sub_i];
            *slot = sum * norm;
        }
    }
}

fn box_blur_v_wrap(src: &[f32], dst: &mut [f32], w: usize, h: usize, radius: usize) {
    if radius == 0 || h == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let norm = 1.0 / (2 * radius + 1) as f32;
    let hi = h as isize;
    for x in 0..w {
        let mut sum = 0.0_f32;
        for k in -(radius as isize)..=(radius as isize) {
            let yi = k.rem_euclid(hi) as usize;
            sum += src[yi * w + x];
        }
        dst[x] = sum * norm;
        for y in 1..h {
            let add_y = (y as isize + radius as isize).rem_euclid(hi) as usize;
            let sub_y = (y as isize - radius as isize - 1).rem_euclid(hi) as usize;
            sum += src[add_y * w + x] - src[sub_y * w + x];
            dst[y * w + x] = sum * norm;
        }
    }
}

fn detrend_plane_preserving_u_profile(
    plane: &mut [f32],
    tmp: &mut [f32],
    w: usize,
    h: usize,
    radii: [usize; 3],
    target_u_prof: Option<&[f32]>,
) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut u_prof = vec![0.0_f32; w];
    for y in 0..h {
        let row = &plane[y * w..(y + 1) * w];
        for x in 0..w {
            u_prof[x] += row[x];
        }
    }
    let inv_h = 1.0 / h as f32;
    for v in &mut u_prof {
        *v *= inv_h;
    }
    let target = target_u_prof.filter(|t| t.len() == w);
    let out_prof = target.unwrap_or(&u_prof);
    if radii == [0, 0, 0] {
        if target.is_some() {
            for y in 0..h {
                let off = y * w;
                for x in 0..w {
                    plane[off + x] += out_prof[x] - u_prof[x];
                }
            }
        }
        return u_prof;
    }
    let mut lp = vec![0.0_f32; w * h];
    for y in 0..h {
        let off = y * w;
        for x in 0..w {
            let res = plane[off + x] - u_prof[x];
            plane[off + x] = res;
            lp[off + x] = res;
        }
    }
    for r in radii {
        if r == 0 {
            continue;
        }
        box_blur_h_clamp(&lp, tmp, w, h, r);
        box_blur_v_wrap(tmp, &mut lp, w, h, r);
    }
    for y in 0..h {
        let off = y * w;
        for x in 0..w {
            plane[off + x] = out_prof[x] + (plane[off + x] - lp[off + x]);
        }
    }
    u_prof
}

fn detrend_diffuse_with_u_profile(
    w: usize,
    h: usize,
    rgba: &[u8],
    sigma_px: f32,
    target_u_profile: Option<&[Vec<f32>; 3]>,
) -> (Vec<u8>, [Vec<f32>; 3]) {
    let px_count = w * h;
    if px_count == 0 || rgba.len() < px_count * 4 {
        return (rgba.to_vec(), [Vec::new(), Vec::new(), Vec::new()]);
    }
    let radii = box_blur_radii_for_sigma(sigma_px);
    let mut out = vec![255u8; px_count * 4];
    let mut plane = vec![0.0_f32; px_count];
    let mut tmp = vec![0.0_f32; px_count];
    let mut u_profiles: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (ch, u_slot) in u_profiles.iter_mut().enumerate() {
        for i in 0..px_count {
            plane[i] = f32::from(rgba[i * 4 + ch]);
        }
        let target = target_u_profile.map(|p| p[ch].as_slice());
        *u_slot = detrend_plane_preserving_u_profile(&mut plane, &mut tmp, w, h, radii, target);
        for i in 0..px_count {
            out[i * 4 + ch] = plane[i].round().clamp(0.0, 255.0) as u8;
        }
    }
    (out, u_profiles)
}

/// Apply separable high-pass detrending (`sigma_px`) to the 2D residual of a road diffuse
/// texture while preserving its exact 1D U-profile (dark edges + crown) and fine pebble grain.
#[cfg(test)]
pub(crate) fn detrend_road_diffuse_rgba(w: usize, h: usize, rgba: &[u8], sigma_px: f32) -> Vec<u8> {
    detrend_diffuse_with_u_profile(w, h, rgba, sigma_px, None).0
}

/// Apply separable high-pass detrending (`sigma_px`) to the 2D `(nx, ny)` residual of a tangent
/// normal map while preserving its exact 1D U-profile (curbs + crown), then reconstruct unit `nz`.
pub(crate) fn detrend_road_normal_rgba(w: usize, h: usize, rgba: &[u8], sigma_px: f32) -> Vec<u8> {
    detrend_road_normal_rgba_with_profile(w, h, rgba, sigma_px, None)
}

fn detrend_road_normal_rgba_with_profile(
    w: usize,
    h: usize,
    rgba: &[u8],
    sigma_px: f32,
    target_u_prof: Option<&[f32]>,
) -> Vec<u8> {
    let px_count = w * h;
    if px_count == 0 || rgba.len() < px_count * 4 {
        return rgba.to_vec();
    }
    let radii = box_blur_radii_for_sigma(sigma_px);
    let mut nx = vec![0.0_f32; px_count];
    let mut ny = vec![0.0_f32; px_count];
    let mut tmp = vec![0.0_f32; px_count];
    for i in 0..px_count {
        let r = f32::from(rgba[i * 4]) / 255.0 * 2.0 - 1.0;
        let g = f32::from(rgba[i * 4 + 1]) / 255.0 * 2.0 - 1.0;
        let b = f32::from(rgba[i * 4 + 2]) / 255.0 * 2.0 - 1.0;
        let len = (r * r + g * g + b * b).sqrt().max(1e-5);
        nx[i] = r / len;
        ny[i] = g / len;
    }
    detrend_plane_preserving_u_profile(&mut nx, &mut tmp, w, h, radii, target_u_prof);
    detrend_plane_preserving_u_profile(&mut ny, &mut tmp, w, h, radii, target_u_prof);
    let mut out = vec![255u8; px_count * 4];
    for i in 0..px_count {
        let mut x = nx[i].clamp(-0.99, 0.99);
        let mut y = ny[i].clamp(-0.99, 0.99);
        let xy2 = x * x + y * y;
        if xy2 > 0.98 {
            let s = (0.98 / xy2).sqrt();
            x *= s;
            y *= s;
        }
        let z = (1.0 - x * x - y * y).max(0.02).sqrt();
        let len = (x * x + y * y + z * z).sqrt().max(1e-5);
        out[i * 4] = ((x / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        out[i * 4 + 1] = ((y / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        out[i * 4 + 2] = ((z / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    out
}

fn crop_interior_u_rgba(w: usize, h: usize, rgba: &[u8]) -> (usize, Vec<u8>) {
    let (x0, x1) = interior_u_range(w);
    let cw = x1.saturating_sub(x0);
    if cw == 0 || h == 0 || rgba.len() < w * h * 4 {
        return (w, rgba.to_vec());
    }
    let mut out = vec![255u8; cw * h * 4];
    for y in 0..h {
        let src_off = (y * w + x0) * 4;
        let dst_off = y * cw * 4;
        out[dst_off..dst_off + cw * 4].copy_from_slice(&rgba[src_off..src_off + cw * 4]);
    }
    (cw, out)
}

fn detrend_diffuse_flat_u_rgba(w: usize, h: usize, rgba: &[u8], sigma_px: f32) -> Vec<u8> {
    let px_count = w * h;
    if px_count == 0 || rgba.len() < px_count * 4 {
        return rgba.to_vec();
    }
    let mut sums = [0.0_f64; 3];
    for px in rgba[..px_count * 4].as_chunks::<4>().0 {
        sums[0] += f64::from(px[0]);
        sums[1] += f64::from(px[1]);
        sums[2] += f64::from(px[2]);
    }
    let inv_n = 1.0 / px_count as f64;
    let flat_profile = [
        vec![(sums[0] * inv_n) as f32; w],
        vec![(sums[1] * inv_n) as f32; w],
        vec![(sums[2] * inv_n) as f32; w],
    ];
    detrend_diffuse_with_u_profile(w, h, rgba, sigma_px, Some(&flat_profile)).0
}

/// Blend a tile `A(x) = src[x]` with its half-shifted copy `B(x) = src[(x + w/2) % w]` so both
/// seams (`A`'s at `0/w`, `B`'s at `w/2`) vanish under cosine ramps centered at `w/4` and `3w/4`,
/// giving exact neighbor-pixel continuity across `u = 0/1` with no mirror-symmetry crease.
fn make_periodic_u_rgba(w: usize, h: usize, src: &[u8], is_normal: bool) -> Vec<u8> {
    if w < 8 || h == 0 || src.len() < w * h * 4 {
        return src.to_vec();
    }
    let half = w / 2;
    let q1 = half / 2;
    let q3 = half + q1;
    let ramp = (w / 6).clamp(2, q1.max(2));
    let half_ramp = ramp / 2;
    let alpha_for_x = |x: usize| -> f32 {
        let smooth = |pos: usize, start: usize, end: usize| -> f32 {
            let t = (pos.saturating_sub(start)) as f32 / end.saturating_sub(start).max(1) as f32;
            0.5 - 0.5 * (std::f32::consts::PI * t.clamp(0.0, 1.0)).cos()
        };
        let r0 = q1.saturating_sub(half_ramp);
        let r1 = (q1 + half_ramp).min(half);
        let r2 = q3.saturating_sub(half_ramp).max(half);
        let r3 = (q3 + half_ramp).min(w);
        if x <= r0 || x >= r3 {
            0.0
        } else if x < r1 {
            smooth(x, r0, r1)
        } else if x <= r2 {
            1.0
        } else {
            1.0 - smooth(x, r2, r3)
        }
    };
    let weights: Vec<f32> = (0..w).map(alpha_for_x).collect();
    let mut out = vec![255u8; w * h * 4];
    for y in 0..h {
        let row = y * w * 4;
        for (x, &alpha) in weights.iter().enumerate() {
            let pa = row + x * 4;
            let pb = row + ((x + half) % w) * 4;
            let d = row + x * 4;
            if alpha <= 0.0 {
                out[d..d + 4].copy_from_slice(&src[pb..pb + 4]);
            } else if alpha >= 1.0 {
                out[d..d + 4].copy_from_slice(&src[pa..pa + 4]);
            } else if is_normal {
                let inv = 1.0 - alpha;
                let mx =
                    (f32::from(src[pb]) * inv + f32::from(src[pa]) * alpha) / 255.0 * 2.0 - 1.0;
                let my = (f32::from(src[pb + 1]) * inv + f32::from(src[pa + 1]) * alpha) / 255.0
                    * 2.0
                    - 1.0;
                let mz = (f32::from(src[pb + 2]) * inv + f32::from(src[pa + 2]) * alpha) / 255.0
                    * 2.0
                    - 1.0;
                let len = (mx * mx + my * my + mz * mz).sqrt().max(1e-5);
                out[d] = ((mx / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[d + 1] = ((my / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[d + 2] = ((mz / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            } else {
                let inv = 1.0 - alpha;
                for c in 0..3 {
                    let v = f32::from(src[pb + c]) * inv + f32::from(src[pa + c]) * alpha;
                    out[d + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    out
}

fn resample_rgba_bilinear(
    src_w: usize,
    src_h: usize,
    src: &[u8],
    dst_w: usize,
    dst_h: usize,
    is_normal: bool,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h && src.len() >= dst_w * dst_h * 4 {
        return src[..dst_w * dst_h * 4].to_vec();
    }
    let mut out = vec![255u8; dst_w * dst_h * 4];
    for dy in 0..dst_h {
        let sy =
            ((dy as f32 + 0.5) * src_h as f32 / dst_h as f32 - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let ty = sy - y0 as f32;
        for dx in 0..dst_w {
            let sx = ((dx as f32 + 0.5) * src_w as f32 / dst_w as f32 - 0.5)
                .clamp(0.0, (src_w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let tx = sx - x0 as f32;
            let p00 = (y0 * src_w + x0) * 4;
            let p10 = (y0 * src_w + x1) * 4;
            let p01 = (y1 * src_w + x0) * 4;
            let p11 = (y1 * src_w + x1) * 4;
            let dst = (dy * dst_w + dx) * 4;
            let mut rgb = [0.0_f32; 3];
            for (c, slot) in rgb.iter_mut().enumerate() {
                let top = f32::from(src[p00 + c])
                    + (f32::from(src[p10 + c]) - f32::from(src[p00 + c])) * tx;
                let bot = f32::from(src[p01 + c])
                    + (f32::from(src[p11 + c]) - f32::from(src[p01 + c])) * tx;
                *slot = top + (bot - top) * ty;
            }
            if is_normal {
                let nx = rgb[0] / 255.0 * 2.0 - 1.0;
                let ny = rgb[1] / 255.0 * 2.0 - 1.0;
                let nz = rgb[2] / 255.0 * 2.0 - 1.0;
                let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
                out[dst] = ((nx / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[dst + 1] = ((ny / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[dst + 2] = ((nz / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            } else {
                for (c, &val) in rgb.iter().enumerate() {
                    out[dst + c] = val.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct RoadVariantStats {
    mean_luma: f32,
    grain_std: f32,
    normal_slope_rms: Option<f32>,
}

fn interior_u_range(w: usize) -> (usize, usize) {
    if w <= 2 {
        return (0, w);
    }
    let x0 = ((w as f32) * ROAD_VARIANT_INTERIOR_U_MIN).floor() as usize;
    let x1 = ((w as f32) * ROAD_VARIANT_INTERIOR_U_MAX).ceil() as usize;
    let x0 = x0.min(w - 1);
    let x1 = x1.clamp(x0 + 1, w);
    (x0, x1)
}

fn measure_diffuse_interior_stats(w: usize, h: usize, rgba: &[u8]) -> (f32, f32) {
    let px_count = w * h;
    if px_count == 0 || rgba.len() < px_count * 4 {
        return (0.0, 0.0);
    }
    let mut luma = vec![0.0_f32; px_count];
    for (dst, px) in luma.iter_mut().zip(rgba[..px_count * 4].as_chunks::<4>().0) {
        *dst = 0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2]);
    }
    let mut tmp = vec![0.0_f32; px_count];
    let mut blurred = vec![0.0_f32; px_count];
    box_blur_h_clamp(&luma, &mut tmp, w, h, ROAD_VARIANT_GRAIN_BLUR_RADIUS);
    box_blur_v_wrap(&tmp, &mut blurred, w, h, ROAD_VARIANT_GRAIN_BLUR_RADIUS);

    let (x0, x1) = interior_u_range(w);
    let mut luma_sum = 0.0_f64;
    let mut res_sum = 0.0_f64;
    let mut res_sq = 0.0_f64;
    let mut count = 0usize;
    for y in 0..h {
        let off = y * w;
        for x in x0..x1 {
            let l = f64::from(luma[off + x]);
            let r = l - f64::from(blurred[off + x]);
            luma_sum += l;
            res_sum += r;
            res_sq += r * r;
            count += 1;
        }
    }
    if count == 0 {
        return (0.0, 0.0);
    }
    let inv_n = 1.0 / count as f64;
    let mean_luma = (luma_sum * inv_n) as f32;
    let res_mean = res_sum * inv_n;
    let grain_var = (res_sq * inv_n - res_mean * res_mean).max(0.0);
    (mean_luma, grain_var.sqrt() as f32)
}

fn measure_normal_slope_rms(w: usize, h: usize, rgba: &[u8]) -> f32 {
    let px_count = w * h;
    if px_count == 0 || rgba.len() < px_count * 4 {
        return 0.0;
    }
    let (x0, x1) = interior_u_range(w);
    let mut slope_sq_sum = 0.0_f64;
    let mut count = 0usize;
    for y in 0..h {
        let row_off = y * w;
        for x in x0..x1 {
            let p = (row_off + x) * 4;
            let nx = f32::from(rgba[p]) / 255.0 * 2.0 - 1.0;
            let ny = f32::from(rgba[p + 1]) / 255.0 * 2.0 - 1.0;
            let nz = f32::from(rgba[p + 2]) / 255.0 * 2.0 - 1.0;
            let len_sq = (nx * nx + ny * ny + nz * nz).max(1e-10);
            slope_sq_sum += f64::from((nx * nx + ny * ny) / len_sq);
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (slope_sq_sum / count as f64).sqrt() as f32
    }
}

fn is_compatible_road_variant(primary: RoadVariantStats, secondary: RoadVariantStats) -> bool {
    let luma_diff = (secondary.mean_luma - primary.mean_luma).abs() / primary.mean_luma.max(1.0);
    if luma_diff > ROAD_VARIANT_MAX_LUMA_REL_DIFF {
        return false;
    }
    let grain_diff = (secondary.grain_std - primary.grain_std).abs() / primary.grain_std.max(0.5);
    if grain_diff > ROAD_VARIANT_MAX_GRAIN_STD_REL_DIFF {
        return false;
    }
    if let (Some(pri_rms), Some(sec_rms)) = (primary.normal_slope_rms, secondary.normal_slope_rms) {
        let slope_diff = (sec_rms - pri_rms).abs() / pri_rms.max(0.01);
        if slope_diff > ROAD_VARIANT_MAX_NORMAL_SLOPE_REL_DIFF {
            return false;
        }
    }
    true
}

fn valid_normal_slice<'a>(v: &RoadSimpleVariantRgba<'a>) -> Option<(usize, usize, &'a [u8])> {
    let (nw, nh, n) = v.normal_rgba?;
    (nw > 0 && nh > 0 && n.len() >= (nw * nh * 4) as usize).then_some((nw as usize, nh as usize, n))
}

#[derive(Clone, Copy)]
struct StripBand {
    variant_idx: usize,
    v_shift: usize,
    flip_v: bool,
}

fn build_strip_bands(variant_count: usize, tile_h: usize) -> Vec<StripBand> {
    // Keep `flip_v: false` across all bands so directional/concrete normal maps never suffer a
    // horizontal purple->cyan `ny`-inversion seam halfway down the `2x`-taller strip.
    match variant_count {
        0 => Vec::new(),
        1 => vec![
            StripBand {
                variant_idx: 0,
                v_shift: 0,
                flip_v: false,
            },
            StripBand {
                variant_idx: 0,
                v_shift: tile_h / 3,
                flip_v: false,
            },
        ],
        2 => vec![
            StripBand {
                variant_idx: 0,
                v_shift: 0,
                flip_v: false,
            },
            StripBand {
                variant_idx: 1,
                v_shift: tile_h / 3,
                flip_v: false,
            },
        ],
        3 => vec![
            StripBand {
                variant_idx: 0,
                v_shift: 0,
                flip_v: false,
            },
            StripBand {
                variant_idx: 1,
                v_shift: tile_h / 4,
                flip_v: false,
            },
            StripBand {
                variant_idx: 2,
                v_shift: tile_h / 2,
                flip_v: false,
            },
            StripBand {
                variant_idx: 0,
                v_shift: (tile_h * 3) / 4,
                flip_v: false,
            },
        ],
        _ => vec![
            StripBand {
                variant_idx: 0,
                v_shift: 0,
                flip_v: false,
            },
            StripBand {
                variant_idx: 1,
                v_shift: tile_h / 4,
                flip_v: false,
            },
            StripBand {
                variant_idx: 2,
                v_shift: tile_h / 2,
                flip_v: false,
            },
            StripBand {
                variant_idx: 3,
                v_shift: (tile_h * 3) / 4,
                flip_v: false,
            },
        ],
    }
}

fn band_source_row(band: StripBand, y: usize, tile_h: usize) -> usize {
    let wrapped = (y + band.v_shift) % tile_h;
    if band.flip_v {
        tile_h - 1 - wrapped
    } else {
        wrapped
    }
}

fn stitch_periodic_strip(
    tiles: &[&[u8]],
    bands: &[StripBand],
    w: usize,
    tile_h: usize,
    out_h: usize,
    is_normal: bool,
) -> Vec<u8> {
    let b_count = bands.len();
    let band_h = out_h / b_count;
    let half_fade = (band_h / 8).clamp(2, 128);
    let mut out = vec![255u8; w * out_h * 4];
    for y in 0..out_h {
        let bi = (y / band_h).min(b_count - 1);
        let y_in_band = y - bi * band_h;
        let (a_band, b_band, alpha) = if y_in_band < half_fade {
            let prev = (bi + b_count - 1) % b_count;
            let t = (y_in_band + half_fade) as f32 / (2 * half_fade) as f32;
            (
                bands[prev],
                bands[bi],
                0.5 - 0.5 * (std::f32::consts::PI * t).cos(),
            )
        } else if y_in_band >= band_h - half_fade {
            let next = (bi + 1) % b_count;
            let t = (y_in_band - (band_h - half_fade)) as f32 / (2 * half_fade) as f32;
            (
                bands[bi],
                bands[next],
                0.5 - 0.5 * (std::f32::consts::PI * t).cos(),
            )
        } else {
            (bands[bi], bands[bi], 0.0)
        };
        let sa = tiles[a_band.variant_idx];
        let sb = tiles[b_band.variant_idx];
        let ra = band_source_row(a_band, y, tile_h) * w * 4;
        let rb = band_source_row(b_band, y, tile_h) * w * 4;
        let dst_row = y * w * 4;
        if alpha <= 0.0 {
            if is_normal && a_band.flip_v {
                for x in 0..w {
                    let s = ra + x * 4;
                    let d = dst_row + x * 4;
                    out[d] = sa[s];
                    out[d + 1] = 255u8.saturating_sub(sa[s + 1]);
                    out[d + 2] = sa[s + 2];
                }
            } else {
                out[dst_row..dst_row + w * 4].copy_from_slice(&sa[ra..ra + w * 4]);
            }
            continue;
        }
        let inv = 1.0 - alpha;
        for x in 0..w {
            let p0 = ra + x * 4;
            let p1 = rb + x * 4;
            let d = dst_row + x * 4;
            if is_normal {
                let n0x = f32::from(sa[p0]) / 255.0 * 2.0 - 1.0;
                let mut n0y = f32::from(sa[p0 + 1]) / 255.0 * 2.0 - 1.0;
                let n0z = f32::from(sa[p0 + 2]) / 255.0 * 2.0 - 1.0;
                if a_band.flip_v {
                    n0y = -n0y;
                }
                let n1x = f32::from(sb[p1]) / 255.0 * 2.0 - 1.0;
                let mut n1y = f32::from(sb[p1 + 1]) / 255.0 * 2.0 - 1.0;
                let n1z = f32::from(sb[p1 + 2]) / 255.0 * 2.0 - 1.0;
                if b_band.flip_v {
                    n1y = -n1y;
                }
                let mx = n0x * inv + n1x * alpha;
                let my = n0y * inv + n1y * alpha;
                let mz = n0z * inv + n1z * alpha;
                let len = (mx * mx + my * my + mz * mz).sqrt().max(1e-5);
                out[d] = ((mx / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[d + 1] = ((my / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[d + 2] = ((mz / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            } else {
                for c in 0..3 {
                    let v = f32::from(sa[p0 + c]) * inv + f32::from(sb[p1 + c]) * alpha;
                    out[d + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    out
}

/// Stitch a single-variant `w × h` RGBA8 tile into a seamless `w × (2 * h)` strip using the exact
/// same periodic band layout (`v_shift = [0, h / 3]`, `flip_v = false`) and cosine-blended seams
/// as [`build_detiled_road_simple_strip`], keeping `L*` ORM maps pixel-aligned with `B*`/`N*`.
#[must_use]
pub(crate) fn stitch_road_simple_single_variant_bands(tile: &[u8], w: u32, h: u32) -> Vec<u8> {
    let w_usize = w as usize;
    let h_usize = h as usize;
    let expected = w_usize * h_usize * 4;
    if w_usize == 0 || h_usize == 0 || tile.len() < expected {
        return Vec::new();
    }
    let bands = build_strip_bands(1, h_usize);
    stitch_periodic_strip(
        &[&tile[..expected]],
        &bands,
        w_usize,
        h_usize,
        h_usize * 2,
        false,
    )
}

/// Filter secondary road variants against the primary dominant variant (interior `U ∈ [0.15, 0.85]`
/// mean luma `<= 20%`, fine-grain residual std `<= 35%`, and paired normal slope RMS `<= 35%`),
/// high-pass detrend (`sigma_px`) each accepted variant's 2D residual, match every secondary
/// variant's 1D U-column mean RGB exactly to the primary variant before crossfading, then stitch a
/// seamless `out_w × (2 * out_w)` (2× taller along V) strip with phase-shifted, V-mirrored halves
/// (`ny`-negated on normal maps) when 1 or 2 compatible variants remain.
///
/// Leaves `Section1RoadTri.uv0` unscaled; callers binding this strip should multiply Section 1
/// `uv0[..][1]` by [`DetiledRoadSimpleStrip::v_scale`] ([`ROAD_SIMPLE_V_SCALE`] = `0.5`).
#[must_use]
pub fn build_detiled_road_simple_strip(
    variants: &[RoadSimpleVariantRgba<'_>],
    max_width: u32,
    sigma_px: f32,
) -> Option<DetiledRoadSimpleStrip> {
    if max_width == 0 {
        return None;
    }
    let candidates: Vec<&RoadSimpleVariantRgba<'_>> = variants
        .iter()
        .filter(|v| {
            v.width > 0 && v.height > 0 && v.diffuse_rgba.len() >= (v.width * v.height * 4) as usize
        })
        .take(ROAD_DETREND_MAX_VARIANTS)
        .collect();
    let primary = *candidates.first()?;
    let out_w = primary.width.min(max_width) as usize;
    let tile_h = out_w;
    let out_h = tile_h * 2;

    let pri_diff_raw = resample_rgba_bilinear(
        primary.width as usize,
        primary.height as usize,
        primary.diffuse_rgba,
        out_w,
        tile_h,
        false,
    );
    let (pri_luma, pri_grain_std) = measure_diffuse_interior_stats(out_w, tile_h, &pri_diff_raw);
    let pri_nrm_raw = valid_normal_slice(primary)
        .map(|(nw, nh, nrgba)| resample_rgba_bilinear(nw, nh, nrgba, out_w, tile_h, true));
    let pri_stats = RoadVariantStats {
        mean_luma: pri_luma,
        grain_std: pri_grain_std,
        normal_slope_rms: pri_nrm_raw
            .as_deref()
            .map(|n| measure_normal_slope_rms(out_w, tile_h, n)),
    };

    let mut accepted_diff_raw = vec![pri_diff_raw];
    let mut accepted_nrm_raw = vec![pri_nrm_raw];
    for variant in &candidates[1..] {
        let diff_raw = resample_rgba_bilinear(
            variant.width as usize,
            variant.height as usize,
            variant.diffuse_rgba,
            out_w,
            tile_h,
            false,
        );
        let (mean_luma, grain_std) = measure_diffuse_interior_stats(out_w, tile_h, &diff_raw);
        let sec_diff_stats = RoadVariantStats {
            mean_luma,
            grain_std,
            normal_slope_rms: None,
        };
        if !is_compatible_road_variant(pri_stats, sec_diff_stats) {
            continue;
        }
        let nrm_raw = valid_normal_slice(variant)
            .map(|(nw, nh, nrgba)| resample_rgba_bilinear(nw, nh, nrgba, out_w, tile_h, true));
        let sec_stats = RoadVariantStats {
            normal_slope_rms: nrm_raw
                .as_deref()
                .map(|n| measure_normal_slope_rms(out_w, tile_h, n)),
            ..sec_diff_stats
        };
        if !is_compatible_road_variant(pri_stats, sec_stats) {
            continue;
        }
        accepted_diff_raw.push(diff_raw);
        accepted_nrm_raw.push(nrm_raw);
    }

    let (pri_diff_detrended, pri_u_profile) =
        detrend_diffuse_with_u_profile(out_w, tile_h, &accepted_diff_raw[0], sigma_px, None);
    let mut diff_tiles = Vec::with_capacity(accepted_diff_raw.len());
    diff_tiles.push(pri_diff_detrended);
    for diff_raw in &accepted_diff_raw[1..] {
        diff_tiles.push(
            detrend_diffuse_with_u_profile(out_w, tile_h, diff_raw, sigma_px, Some(&pri_u_profile))
                .0,
        );
    }
    let bands = build_strip_bands(diff_tiles.len(), tile_h);
    let diff_refs: Vec<&[u8]> = diff_tiles.iter().map(Vec::as_slice).collect();
    let diffuse_rgba = stitch_periodic_strip(&diff_refs, &bands, out_w, tile_h, out_h, false);

    let normal_rgba = if accepted_nrm_raw.iter().all(Option::is_some) {
        let nrm_tiles: Vec<Vec<u8>> = accepted_nrm_raw
            .into_iter()
            .flatten()
            .map(|resized| detrend_road_normal_rgba(out_w, tile_h, &resized, sigma_px))
            .collect();
        let nrm_refs: Vec<&[u8]> = nrm_tiles.iter().map(Vec::as_slice).collect();
        Some(stitch_periodic_strip(
            &nrm_refs, &bands, out_w, tile_h, out_h, true,
        ))
    } else {
        None
    };

    Some(DetiledRoadSimpleStrip {
        width: out_w as u32,
        height: out_h as u32,
        v_scale: ROAD_SIMPLE_V_SCALE,
        diffuse_rgba,
        normal_rgba,
    })
}

/// Fallback paired normal URI (`..._DIFF.PTX` -> `..._NRM.PTX`) when a material omits `NormalMap*`.
fn normal_sibling(diffuse_uri: &str) -> Option<String> {
    let upper = diffuse_uri.to_ascii_uppercase();
    let idx = upper.rfind("_DIFF.PTX")?;
    Some(format!("{}_NRM.PTX", &diffuse_uri[..idx]))
}

/// World-space repeat size (meters) of a procedural road's `MaterialWorldMap` (`Tiling = 0.1` -> 10 m).
fn material_world_tile_m(prm_mat: Option<&wrcg_formats::prm::PrmMaterial>) -> f32 {
    let Some(mat) = prm_mat else {
        return DEFAULT_WORLD_ROAD_TILE_M;
    };
    let tiling = mat.uv_tiling()[0];
    if tiling.is_finite() && tiling > 0.01 {
        (1.0 / tiling).clamp(2.0, 32.0)
    } else {
        DEFAULT_WORLD_ROAD_TILE_M
    }
}

/// Average texture UV units per world meter across a triangle (drives mip LOD selection).
fn road_uv_density_per_m(
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    uva: [f32; 2],
    uvb: [f32; 2],
    uvc: [f32; 2],
) -> f32 {
    let world_area = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs();
    let uv_area =
        ((uvb[0] - uva[0]) * (uvc[1] - uva[1]) - (uvb[1] - uva[1]) * (uvc[0] - uva[0])).abs();
    if world_area > 1e-8 && uv_area > 1e-12 {
        (uv_area / world_area).sqrt()
    } else {
        FALLBACK_ROAD_UV_PER_M
    }
}

/// Maximum elevation delta (meters) for trimming secondary `OFFROAD` `Section 1` triangles
/// that overlap a main `ROAD` ribbon (preserves bridges/overpasses with larger `|dz|`).
const OFFROAD_MAIN_ROAD_TRIM_MAX_DZ_M: f32 = 0.60;
/// Minimum inward distance (m) from a main `ROAD` triangle edge for a single overlapping
/// `OFFROAD` vertex to drop diagonal sawtooth triangles while keeping clean butt-joints intact.
const OFFROAD_MAIN_ROAD_TRIM_INSET_M: f32 = 0.08;
/// Minimum mean vertex-color red channel (`vc.R`) identifying uniform world-space paving plazas
/// (e.g. `PT2_SS4_ROAD_15/16` with `vc.R = 255` projecting `WS_COBBLESTONE_*` across all columns).
const WORLD_PAVING_MEAN_VC_RED_MIN: f32 = 240.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section1RoadRole {
    MainRoad,
    Offroad,
    Other,
}

fn prm_filename_upper(virtual_path: &str) -> String {
    virtual_path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(virtual_path)
        .to_ascii_uppercase()
}

fn is_secondary_offroad_prm(asset: &ExtractedPrmAsset) -> bool {
    if asset.kind == PrmSourceKind::Intersection {
        return false;
    }
    let file = prm_filename_upper(&asset.virtual_path);
    if file.contains("CROSSROAD") || (!file.contains("OFFROAD") && !file.contains("OFF_ROAD")) {
        return false;
    }
    let stripped = file.replace("OFFROAD", "").replace("OFF_ROAD", "");
    !stripped.contains("ROAD")
}

fn classify_section1_road_role(asset: &ExtractedPrmAsset) -> Section1RoadRole {
    if is_secondary_offroad_prm(asset) {
        return Section1RoadRole::Offroad;
    }
    if asset.kind == PrmSourceKind::Road {
        let file = prm_filename_upper(&asset.virtual_path);
        if file.contains("ROAD") && !file.contains("CROSSROAD") {
            return Section1RoadRole::MainRoad;
        }
    }
    Section1RoadRole::Other
}

fn is_world_paving_uri(uri: &str) -> bool {
    let name = prm_filename_upper(uri);
    !name.contains("UNPAVE")
        && ["COBBLE", "PAVING", "PAVE", "BRICK", "STONE"]
            .iter()
            .any(|tok| name.contains(tok))
}

/// True when a procedural road submesh projects a world-space cobble/paving/brick/stone
/// `MaterialWorldMap` across the entire ribbon (`mean vc.R >= 240`), so outer shoulder
/// columns must stay unified in `Section 1` rather than being split onto `Section 0`.
fn is_world_space_paving_submesh(
    sub: &wrcg_formats::prm::PrmSubmesh,
    mat: &wrcg_formats::prm::PrmMaterial,
) -> bool {
    if !mat.is_procedural_road()
        || sub.colors_raw.is_empty()
        || sub.colors_raw.len() != sub.positions.len()
    {
        return false;
    }
    let Some(world_uri) = mat.world_diffuse_map() else {
        return false;
    };
    if !is_world_paving_uri(world_uri) {
        return false;
    }
    let sum_r: u64 = sub.colors_raw.iter().map(|c| u64::from(c[0])).sum();
    (sum_r as f32 / sub.colors_raw.len() as f32) >= WORLD_PAVING_MEAN_VC_RED_MIN
}

struct SubmeshGroundCtx<'a, 'b> {
    input: &'a RoadBakeSceneInput<'b>,
    textures: &'a mut RoadTextureLoader<'b>,
    bases: LoadedRoadBases,
    slot_by_uri: &'a HashMap<String, u16>,
    slot_textures: &'a [(u32, u32)],
    planar_slot: Option<u16>,
    asset: &'a ExtractedPrmAsset,
    asset_idx: usize,
    role: Section1RoadRole,
    xf: Mat4,
}

struct OrderedBakeTri {
    z_avg: f32,
    primary: bool,
    seq: usize,
    tri: RoadBakeTri,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OuterEdgeDrape {
    Eligible,
    Skip,
}

struct CollectedGroundTriangles {
    tris: Vec<RoadBakeTri>,
    section1_tris: Vec<Section1RoadTri>,
    section1_outer_drape: Vec<OuterEdgeDrape>,
    section0_shoulder_tris: Vec<Section1RoadTri>,
    buried_tunnel_tris: Vec<WorldTri>,
    planar_uv_tile_m: [f32; 2],
}

struct TaggedSection1Tri {
    asset_idx: usize,
    priority: usize,
    role: Section1RoadRole,
    is_intersection: bool,
    has_explicit_road_slot: bool,
    is_planar_uv: bool,
    outer_drape: OuterEdgeDrape,
    tri: Section1RoadTri,
}

fn unify_intersection_section1_slots(tagged: &mut [TaggedSection1Tri]) {
    let mut non_int_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (i, item) in tagged.iter().enumerate() {
        if item.is_intersection || item.is_planar_uv {
            continue;
        }
        let p = item.tri.pos;
        let min_x = p[0][0].min(p[1][0]).min(p[2][0]);
        let max_x = p[0][0].max(p[1][0]).max(p[2][0]);
        let min_y = p[0][1].min(p[1][1]).min(p[2][1]);
        let max_y = p[0][1].max(p[1][1]).max(p[2][1]);
        for cy in
            (min_y / ROAD_GRID_CELL_M).floor() as i32..=(max_y / ROAD_GRID_CELL_M).floor() as i32
        {
            for cx in (min_x / ROAD_GRID_CELL_M).floor() as i32
                ..=(max_x / ROAD_GRID_CELL_M).floor() as i32
            {
                non_int_grid.entry((cx, cy)).or_default().push(i);
            }
        }
    }
    let mut updates: Vec<(usize, u16)> = Vec::new();
    for (i, item) in tagged.iter().enumerate() {
        if !item.is_intersection || item.has_explicit_road_slot || item.is_planar_uv {
            continue;
        }
        let p = item.tri.pos;
        let cx = ((p[0][0] + p[1][0] + p[2][0]) / 3.0 / ROAD_GRID_CELL_M).floor() as i32;
        let cy = ((p[0][1] + p[1][1] + p[2][1]) / 3.0 / ROAD_GRID_CELL_M).floor() as i32;
        let mut counts: [usize; MAX_ROAD_SIMPLE_SLOTS] = [0; MAX_ROAD_SIMPLE_SLOTS];
        for dy in -1..=1 {
            for dx in -1..=1 {
                let Some(cands) = non_int_grid.get(&(cx + dx, cy + dy)) else {
                    continue;
                };
                for &ni in cands {
                    let slot = tagged[ni].tri.material_slot as usize;
                    if slot < counts.len() {
                        counts[slot] += 1;
                    }
                }
            }
        }
        if let Some((best_slot, &best_cnt)) = counts
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            && best_cnt > 0
        {
            updates.push((i, best_slot as u16));
        }
    }
    for (i, slot) in updates {
        tagged[i].tri.material_slot = slot;
    }
}

fn tri_surface_z_if_inside(
    pt: [f32; 3],
    tri: &Section1RoadTri,
    max_dz: f32,
    edge_eps: f32,
) -> Option<f32> {
    let [a, b, c] = tri.pos;
    let v0x = b[0] - a[0];
    let v0y = b[1] - a[1];
    let v1x = c[0] - a[0];
    let v1y = c[1] - a[1];
    let denom = v0x * v1y - v1x * v0y;
    if denom.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / denom;
    let dx = pt[0] - a[0];
    let dy = pt[1] - a[1];
    let u = (dx * v1y - v1x * dy) * inv;
    let v = (v0x * dy - dx * v0y) * inv;
    if u < edge_eps || v < edge_eps || u + v > 1.0 - edge_eps {
        return None;
    }
    let w = 1.0 - u - v;
    let z = w * a[2] + u * b[2] + v * c[2];
    ((pt[2] - z).abs() <= max_dz).then_some(z)
}

fn point_in_tri_xy_within_dz(
    pt: [f32; 3],
    tri: &Section1RoadTri,
    max_dz: f32,
    edge_eps: f32,
) -> bool {
    tri_surface_z_if_inside(pt, tri, max_dz, edge_eps).is_some()
}

fn tri_surface_z_if_inside_inset_m(
    pt: [f32; 3],
    tri: &Section1RoadTri,
    max_dz: f32,
    inset_m: f32,
) -> Option<f32> {
    let z = tri_surface_z_if_inside(pt, tri, max_dz, 1e-4)?;
    let [a, b, c] = tri.pos;
    let dist_to_edge = |p0: [f32; 3], p1: [f32; 3]| -> f32 {
        let ex = p1[0] - p0[0];
        let ey = p1[1] - p0[1];
        let len = ex.hypot(ey);
        if len <= 1e-6 {
            return 0.0;
        }
        ((pt[0] - p0[0]) * ey - (pt[1] - p0[1]) * ex).abs() / len
    };
    (dist_to_edge(a, b) >= inset_m
        && dist_to_edge(b, c) >= inset_m
        && dist_to_edge(c, a) >= inset_m)
        .then_some(z)
}

fn point_in_tri_xy_within_dz_inset_m(
    pt: [f32; 3],
    tri: &Section1RoadTri,
    max_dz: f32,
    inset_m: f32,
) -> bool {
    tri_surface_z_if_inside_inset_m(pt, tri, max_dz, inset_m).is_some()
}

fn point_in_tri_xy_coplanar(pt: [f32; 3], tri: &Section1RoadTri) -> bool {
    point_in_tri_xy_within_dz(pt, tri, 0.02, -1e-4)
}

/// Drop secondary `OFFROAD` `Section 1` triangles whose centroid lands inside a main `ROAD`
/// triangle, that have `>= 2` strictly interior vertices, or that have `>= 1` vertex at least
/// `0.08 m` inside a main `ROAD` triangle edge in XY within `|dz| <= 0.60 m`, preventing diagonal
/// sawtooth spurs (e.g. `KE_SS1_OFFROAD_06`) from overlapping main rally ribbons while preserving
/// non-overlapping spur geometry, clean butt-joints, and overpasses.
fn trim_overlapping_offroad_section1_tris(
    tagged: Vec<TaggedSection1Tri>,
) -> Vec<TaggedSection1Tri> {
    let main_road_tris: Vec<Section1RoadTri> = tagged
        .iter()
        .filter_map(|item| (item.role == Section1RoadRole::MainRoad).then_some(item.tri))
        .collect();
    if main_road_tris.is_empty() || !tagged.iter().any(|t| t.role == Section1RoadRole::Offroad) {
        return tagged;
    }
    let grid = build_world_tri_grid(
        main_road_tris
            .iter()
            .map(|t| (t.pos[0], t.pos[1], t.pos[2])),
    );
    let point_hits_main_road = |pt: [f32; 3], edge_eps: f32| -> bool {
        let cx = (pt[0] / ROAD_GRID_CELL_M).floor() as i32;
        let cy = (pt[1] / ROAD_GRID_CELL_M).floor() as i32;
        grid.get(&(cx, cy)).is_some_and(|cands| {
            cands.iter().any(|&gi| {
                point_in_tri_xy_within_dz(
                    pt,
                    &main_road_tris[gi as usize],
                    OFFROAD_MAIN_ROAD_TRIM_MAX_DZ_M,
                    edge_eps,
                )
            })
        })
    };
    let point_deep_inside_main_road = |pt: [f32; 3]| -> bool {
        let cx = (pt[0] / ROAD_GRID_CELL_M).floor() as i32;
        let cy = (pt[1] / ROAD_GRID_CELL_M).floor() as i32;
        grid.get(&(cx, cy)).is_some_and(|cands| {
            cands.iter().any(|&gi| {
                point_in_tri_xy_within_dz_inset_m(
                    pt,
                    &main_road_tris[gi as usize],
                    OFFROAD_MAIN_ROAD_TRIM_MAX_DZ_M,
                    OFFROAD_MAIN_ROAD_TRIM_INSET_M,
                )
            })
        })
    };
    let mut kept = Vec::with_capacity(tagged.len());
    for item in tagged {
        if item.role != Section1RoadRole::Offroad {
            kept.push(item);
            continue;
        }
        let p = item.tri.pos;
        let centroid = [
            (p[0][0] + p[1][0] + p[2][0]) / 3.0,
            (p[0][1] + p[1][1] + p[2][1]) / 3.0,
            (p[0][2] + p[1][2] + p[2][2]) / 3.0,
        ];
        if point_hits_main_road(centroid, -1e-4) {
            continue;
        }
        let interior_verts = p.iter().filter(|&&v| point_hits_main_road(v, 1e-3)).count();
        if interior_verts >= 2
            || (interior_verts >= 1 && p.iter().any(|&v| point_deep_inside_main_road(v)))
        {
            continue;
        }
        kept.push(item);
    }
    kept
}

fn trim_occluded_coplanar_section1_tris(
    tagged: &[TaggedSection1Tri],
) -> (Vec<Section1RoadTri>, Vec<OuterEdgeDrape>) {
    let grid = build_world_tri_grid(
        tagged
            .iter()
            .map(|t| (t.tri.pos[0], t.tri.pos[1], t.tri.pos[2])),
    );
    let mut kept = Vec::with_capacity(tagged.len());
    let mut outer_drape = Vec::with_capacity(tagged.len());
    for item in tagged {
        let p = item.tri.pos;
        let mid = |a: [f32; 3], b: [f32; 3]| {
            [
                f32::midpoint(a[0], b[0]),
                f32::midpoint(a[1], b[1]),
                f32::midpoint(a[2], b[2]),
            ]
        };
        let samples = [
            p[0],
            p[1],
            p[2],
            mid(p[0], p[1]),
            mid(p[1], p[2]),
            mid(p[2], p[0]),
            [
                (p[0][0] + p[1][0] + p[2][0]) / 3.0,
                (p[0][1] + p[1][1] + p[2][1]) / 3.0,
                (p[0][2] + p[1][2] + p[2][2]) / 3.0,
            ],
        ];
        let fully_occluded = samples.iter().all(|&pt| {
            let cx = (pt[0] / ROAD_GRID_CELL_M).floor() as i32;
            let cy = (pt[1] / ROAD_GRID_CELL_M).floor() as i32;
            grid.get(&(cx, cy)).is_some_and(|cands| {
                cands.iter().any(|&oi| {
                    let other = &tagged[oi as usize];
                    other.asset_idx != item.asset_idx
                        && other.priority < item.priority
                        && point_in_tri_xy_coplanar(pt, &other.tri)
                })
            })
        });
        if !fully_occluded {
            kept.push(item.tri);
            outer_drape.push(item.outer_drape);
        }
    }
    (kept, outer_drape)
}

fn collect_ground_triangles<'a>(
    input: &RoadBakeSceneInput<'a>,
    textures: &mut RoadTextureLoader<'a>,
    bases: LoadedRoadBases,
    slot_by_uri: &HashMap<String, u16>,
    slot_textures: &[(u32, u32)],
    planar_slot: Option<u16>,
) -> CollectedGroundTriangles {
    let mut ordered_bake: Vec<OrderedBakeTri> = Vec::new();
    let mut tagged_section1: Vec<TaggedSection1Tri> = Vec::new();
    let mut section0_shoulder_tris: Vec<Section1RoadTri> = Vec::new();
    let mut buried_tunnel_tris: Vec<WorldTri> = Vec::new();
    let mut scratch_bake: Vec<RoadBakeTri> = Vec::new();
    let mut seq = 0usize;

    for (asset_idx, asset) in input.prm_assets.iter().enumerate() {
        if asset.kind == PrmSourceKind::SplineSkinned {
            continue;
        }
        let role = classify_section1_road_role(asset);
        let primary =
            asset.kind == PrmSourceKind::Intersection || role != Section1RoadRole::Offroad;
        let asset_priority = input.conformer.priority(asset_idx).unwrap_or(asset_idx);
        let mut ctx = SubmeshGroundCtx {
            input,
            textures,
            bases,
            slot_by_uri,
            slot_textures,
            planar_slot,
            asset,
            asset_idx,
            role,
            xf: Mat4::IDENTITY,
        };
        for section in &asset.prm.sections {
            let Some(lod0) = section.lods.first() else {
                continue;
            };
            ctx.xf = section.transform;
            let (welded_per_sub, lateral_verts) =
                collect_section_lateral_border_verts(asset, lod0, ctx.xf);
            let section_keep_masks =
                build_section_section1_keep_masks(asset, lod0, &welded_per_sub, &lateral_verts);
            for (sub_idx, sub) in lod0.submeshes.iter().enumerate() {
                if sub.positions.is_empty() || sub.indices.len() < 3 {
                    continue;
                }
                scratch_bake.clear();
                push_submesh_ground_tris(
                    &mut ctx,
                    asset_priority,
                    sub,
                    &welded_per_sub[sub_idx],
                    &lateral_verts,
                    &section_keep_masks[sub_idx],
                    &mut GroundTriBuffers {
                        bake: &mut scratch_bake,
                        section1: &mut tagged_section1,
                        section0_shoulder: &mut section0_shoulder_tris,
                        buried_tunnel: &mut buried_tunnel_tris,
                    },
                );
                for tri in scratch_bake.drain(..) {
                    let z_avg = (tri.a[2] + tri.b[2] + tri.c[2]) / 3.0;
                    ordered_bake.push(OrderedBakeTri {
                        z_avg,
                        primary,
                        seq,
                        tri,
                    });
                    seq += 1;
                }
            }
        }
    }
    let mut tagged_section1 = trim_overlapping_offroad_section1_tris(tagged_section1);
    unify_intersection_section1_slots(&mut tagged_section1);
    let planar_uv_tile_m = compute_planar_uv_tile_m(&tagged_section1);
    rescale_planar_section1_uvs(&mut tagged_section1, planar_slot, planar_uv_tile_m);
    let (section1_tris, section1_outer_drape) =
        trim_occluded_coplanar_section1_tris(&tagged_section1);
    // Sort overlapping ground triangles by actual .PRM elevation (5 mm quantization bands) so
    // higher-Z road/apron surfaces dominate junctions regardless of OFF_ROAD vs ROAD naming.
    ordered_bake.sort_by(|a, b| {
        let za = (a.z_avg * 200.0).round() as i64;
        let zb = (b.z_avg * 200.0).round() as i64;
        za.cmp(&zb)
            .then_with(|| a.primary.cmp(&b.primary))
            .then_with(|| a.seq.cmp(&b.seq))
    });
    let tris = ordered_bake.into_iter().map(|o| o.tri).collect();
    CollectedGroundTriangles {
        tris,
        section1_tris,
        section1_outer_drape,
        section0_shoulder_tris,
        buried_tunnel_tris,
        planar_uv_tile_m,
    }
}

fn quant_xyz_cm(p: [f32; 3]) -> (i64, i64, i64) {
    (
        (f64::from(p[0]) * 1000.0).round() as i64,
        (f64::from(p[1]) * 1000.0).round() as i64,
        (f64::from(p[2]) * 100.0).round() as i64,
    )
}

/// Weld all vertices within a `.PRM` section LOD0 by `(x_mm, y_mm, z_cm)` and identify vertices
/// incident to open longitudinal boundary edges (`|dv| > |du|` in road-space `UV0`).
///
/// Transverse start/end seam edges (`|du| >= |dv|`) are never marked lateral, so trimming
/// triangles touching `lateral_verts` drops only the outermost left/right quad columns while
/// preserving 100% of transverse rows across consecutive `.PRM` pieces.
fn collect_section_lateral_border_verts(
    asset: &ExtractedPrmAsset,
    lod0: &wrcg_formats::prm::PrmLod,
    xf: Mat4,
) -> (Vec<Vec<u32>>, HashSet<u32>) {
    struct EdgeUvStat {
        count: u32,
        uva: [f32; 2],
        uvb: [f32; 2],
    }
    let mut welded_per_sub = Vec::with_capacity(lod0.submeshes.len());
    if asset.kind == PrmSourceKind::Intersection {
        for sub in &lod0.submeshes {
            welded_per_sub.push(vec![0u32; sub.positions.len()]);
        }
        return (welded_per_sub, HashSet::new());
    }
    let mut coord_to_id: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let mut edge_info: HashMap<(u32, u32), EdgeUvStat> = HashMap::new();
    let mut next_id = 0u32;

    for sub in &lod0.submeshes {
        let uvs = sub.uv0();
        let mut ids = Vec::with_capacity(sub.positions.len());
        for &p in &sub.positions {
            let wp = xf.transform_point3(Vec3::from_array(p)).to_array();
            let id = *coord_to_id.entry(quant_xyz_cm(wp)).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            ids.push(id);
        }
        let n = ids.len();
        for tri in sub.indices.as_chunks::<3>().0 {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= n || i1 >= n || i2 >= n {
                continue;
            }
            for (ia, ib) in [(i0, i1), (i1, i2), (i2, i0)] {
                let (wa, wb) = (ids[ia], ids[ib]);
                if wa == wb {
                    continue;
                }
                let ua = uvs.get(ia).copied().unwrap_or([0.0, 0.0]);
                let ub = uvs.get(ib).copied().unwrap_or([0.0, 0.0]);
                let (key, u0, u1) = if wa < wb {
                    ((wa, wb), ua, ub)
                } else {
                    ((wb, wa), ub, ua)
                };
                let entry = edge_info.entry(key).or_insert(EdgeUvStat {
                    count: 0,
                    uva: u0,
                    uvb: u1,
                });
                entry.count += 1;
            }
        }
        welded_per_sub.push(ids);
    }

    let mut lateral_verts = HashSet::new();
    for (&(wa, wb), stat) in &edge_info {
        if stat.count != 1 {
            continue;
        }
        let du = (stat.uvb[0] - stat.uva[0]).abs();
        let dv = (stat.uvb[1] - stat.uva[1]).abs();
        if du.max(dv) > 1e-5 && dv > du {
            lateral_verts.insert(wa);
            lateral_verts.insert(wb);
        }
    }
    (welded_per_sub, lateral_verts)
}

/// True when a procedural road submesh uses `GravelOrDirt` or `Snow`, which render full-width
/// `u ∈ [0, 1]` through `M_MasterMaskedSurfaces` so outer columns `c0->c1` and `c7->c8` stay
/// inside `Section 1` without a `Section 0` shoulder seam.
fn is_masked_gravel_or_snow_submesh(mat: &wrcg_formats::prm::PrmMaterial) -> bool {
    let uri = mat
        .road_space_diffuse_map()
        .filter(|u| !is_world_overlay_uri(u))
        .or_else(|| mat.world_diffuse_map());
    matches!(
        RoadSurfaceClass::classify_uri(uri),
        RoadSurfaceClass::GravelOrDirt | RoadSurfaceClass::Snow
    )
}

/// Compute per-triangle Section 1 keep flags across **all submeshes of a `.PRM` section LOD0
/// combined** after dropping lateral outer-1-column triangles for tarmac roads.
///
/// `GravelOrDirt` and `Snow` procedural roads keep all columns (`c0..c8`) inside `Section 1` so
/// masked edge cutouts span the full `u = 0.0..1.0` ribbon over terrain without a `c1`/`c7` seam.
/// WRCG procedural tarmac `.PRM` pieces split inner columns (`sub0`: `c1..c7`) and outer border
/// columns (`sub1`: `c0->c1` & `c7->c8`) into separate submeshes sharing vertex positions;
/// evaluating the `> 75%` drop guard per-section instead of per-submesh prevents reinstating 100%
/// of `sub1`. Narrow (`C <= 3`) or non-grid sections where trimming would drop `> 75%` of
/// procedural triangles still reinstate 100% so narrow paths/driveways never vanish. (`C = 4` keeps
/// `33%`, `C = 9` keeps `75%`, `C = 11` keeps `80%`.)
fn median_f32(vals: &mut [f32]) -> Option<f32> {
    if vals.is_empty() {
        return None;
    }
    let mid = vals.len() / 2;
    vals.sort_by(f32::total_cmp);
    Some(vals[mid])
}

fn compute_planar_uv_tile_m(tagged: &[TaggedSection1Tri]) -> [f32; 2] {
    let mut u_samples = Vec::new();
    let mut v_samples = Vec::new();
    for item in tagged {
        if item.is_intersection || item.is_planar_uv || item.tri.material_slot != 0 {
            continue;
        }
        let [p0, p1, p2] = item.tri.pos.map(Vec3::from_array);
        let [uv0, uv1, uv2] = item.tri.uv0;
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() <= 1e-6 {
            continue;
        }
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let inv = 1.0 / det;
        let m_per_u = ((e1 * dv2 - e2 * dv1) * inv).length();
        let m_per_v = ((e2 * du1 - e1 * du2) * inv).length();
        if (0.5..=40.0).contains(&m_per_u) {
            u_samples.push(m_per_u);
        }
        if (0.5..=40.0).contains(&m_per_v) {
            v_samples.push(m_per_v);
        }
    }
    let med_u = median_f32(&mut u_samples).unwrap_or(SECTION1_FALLBACK_UV_TILE_M);
    let med_v = median_f32(&mut v_samples).unwrap_or(SECTION1_FALLBACK_UV_TILE_M);
    [med_u * ROAD_VARIANT_INTERIOR_U_SPAN, med_v]
}

fn rescale_planar_section1_uvs(
    tagged: &mut [TaggedSection1Tri],
    planar_slot: Option<u16>,
    tile_uv_m: [f32; 2],
) {
    let Some(ps) = planar_slot else {
        return;
    };
    if !tagged
        .iter()
        .any(|item| item.is_planar_uv || item.tri.material_slot == ps)
    {
        return;
    }
    let [tile_u_m, tile_v_m] = tile_uv_m;
    let inv_u = 1.0 / tile_u_m.max(1e-3);
    let inv_v = 1.0 / tile_v_m.max(1e-3);
    for item in tagged {
        if item.is_planar_uv || item.tri.material_slot == ps {
            for k in 0..3 {
                item.tri.uv0[k] = [item.tri.pos[k][0] * inv_u, item.tri.pos[k][1] * inv_v];
                item.tri.edge_u[k] = 0.5;
            }
        }
    }
}

fn build_section_section1_keep_masks(
    asset: &ExtractedPrmAsset,
    lod0: &wrcg_formats::prm::PrmLod,
    welded_per_sub: &[Vec<u32>],
    lateral_verts: &HashSet<u32>,
) -> Vec<Vec<bool>> {
    let mut masks = Vec::with_capacity(lod0.submeshes.len());
    let mut is_proc_sub = Vec::with_capacity(lod0.submeshes.len());
    let mut total_proc_tris = 0usize;
    let mut total_proc_kept = 0usize;

    for (sub_idx, sub) in lod0.submeshes.iter().enumerate() {
        let tri_count = sub.indices.len() / 3;
        let mat = asset.prm.materials.get(sub.material_index as usize);
        let is_proc = mat.is_some_and(wrcg_formats::prm::PrmMaterial::is_procedural_road);
        let keep_full_width = mat.is_some_and(|m| {
            is_world_space_paving_submesh(sub, m) || is_masked_gravel_or_snow_submesh(m)
        });
        if !is_proc || keep_full_width || lateral_verts.is_empty() || tri_count == 0 {
            masks.push(vec![true; tri_count]);
            is_proc_sub.push(false);
            continue;
        }
        let welded = &welded_per_sub[sub_idx];
        let n = welded.len();
        let mut keep = Vec::with_capacity(tri_count);
        for tri in sub.indices.as_chunks::<3>().0 {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let touches_border = i0 < n
                && i1 < n
                && i2 < n
                && (lateral_verts.contains(&welded[i0])
                    || lateral_verts.contains(&welded[i1])
                    || lateral_verts.contains(&welded[i2]));
            let kept = !touches_border;
            total_proc_tris += 1;
            if kept {
                total_proc_kept += 1;
            }
            keep.push(kept);
        }
        masks.push(keep);
        is_proc_sub.push(true);
    }

    if total_proc_tris > 0 && (total_proc_kept == 0 || total_proc_kept * 4 < total_proc_tris) {
        for (mask, is_proc) in masks.iter_mut().zip(is_proc_sub) {
            if is_proc {
                mask.fill(true);
            }
        }
    }
    masks
}

#[derive(Clone, Copy)]
enum SubmeshMaterialKind {
    Procedural {
        is_intersection: bool,
        has_explicit_road_slot: bool,
        proc_road_space: bool,
    },
    NonProcedural,
}

#[derive(Clone, Copy)]
struct SubmeshMaterial {
    kind: SubmeshMaterialKind,
    proc_diff: u32,
    proc_nrm: u32,
    proc_world_tile_m: f32,
    material_slot: u16,
    uv_scale: [f32; 2],
    non_proc_diff: u32,
    non_proc_nrm: u32,
}

#[derive(Clone, Copy)]
struct RoadTriLayer {
    diffuse: u32,
    normal: u32,
    world_uv_tile_m: f32,
}

impl SubmeshMaterial {
    const fn is_intersection(self) -> bool {
        matches!(
            self.kind,
            SubmeshMaterialKind::Procedural {
                is_intersection: true,
                ..
            }
        )
    }

    const fn has_explicit_road_slot(self) -> bool {
        matches!(
            self.kind,
            SubmeshMaterialKind::Procedural {
                has_explicit_road_slot: true,
                ..
            }
        )
    }

    fn layer(&self, bases: LoadedRoadBases, degenerate: bool) -> RoadTriLayer {
        if let SubmeshMaterialKind::Procedural {
            is_intersection,
            proc_road_space,
            ..
        } = self.kind
        {
            if proc_road_space && !degenerate {
                let diffuse = if self.proc_diff == u32::MAX {
                    bases.road_diffuse
                } else {
                    self.proc_diff
                };
                let normal = if self.proc_nrm == u32::MAX {
                    bases.road_normal
                } else {
                    self.proc_nrm
                };
                return RoadTriLayer {
                    diffuse,
                    normal,
                    world_uv_tile_m: 0.0,
                };
            }
            // Prefer dominant road-space RS_* asphalt over mismatched WS_* world overlays on
            // intersections so crossroad patches match incoming lanes seamlessly.
            if is_intersection && bases.road_diffuse != u32::MAX {
                return RoadTriLayer {
                    diffuse: bases.road_diffuse,
                    normal: bases.road_normal,
                    world_uv_tile_m: SECTION1_FALLBACK_UV_TILE_M,
                };
            }
            if bases.world_diffuse != u32::MAX {
                return RoadTriLayer {
                    diffuse: bases.world_diffuse,
                    normal: bases.world_normal,
                    world_uv_tile_m: self.proc_world_tile_m,
                };
            }
            if self.proc_diff != u32::MAX {
                return RoadTriLayer {
                    diffuse: self.proc_diff,
                    normal: if self.proc_nrm == u32::MAX {
                        bases.road_normal
                    } else {
                        self.proc_nrm
                    },
                    world_uv_tile_m: self.proc_world_tile_m,
                };
            }
            if bases.road_diffuse != u32::MAX {
                // No world-space layer on this stage: tile the road-space base in world space.
                return RoadTriLayer {
                    diffuse: bases.road_diffuse,
                    normal: bases.road_normal,
                    world_uv_tile_m: self.proc_world_tile_m,
                };
            }
            return RoadTriLayer {
                diffuse: u32::MAX,
                normal: u32::MAX,
                world_uv_tile_m: self.proc_world_tile_m,
            };
        }
        if degenerate {
            RoadTriLayer {
                diffuse: self.non_proc_diff,
                normal: self.non_proc_nrm,
                world_uv_tile_m: PLANAR_ROAD_UV_TILE_M,
            }
        } else {
            RoadTriLayer {
                diffuse: self.non_proc_diff,
                normal: self.non_proc_nrm,
                world_uv_tile_m: 0.0,
            }
        }
    }
}

fn resolve_submesh_material(ctx: &mut SubmeshGroundCtx<'_, '_>, mat_idx: usize) -> SubmeshMaterial {
    let prm_mat = ctx.asset.prm.materials.get(mat_idx);
    let extracted = ctx.asset.materials.get(mat_idx);
    let is_intersection = ctx.asset.kind == PrmSourceKind::Intersection;
    let is_proc = prm_mat.is_some_and(wrcg_formats::prm::PrmMaterial::is_procedural_road);
    if is_proc {
        let road_space_diff = prm_mat
            .and_then(wrcg_formats::prm::PrmMaterial::road_space_diffuse_map)
            .filter(|uri| !is_world_overlay_uri(uri));
        let slot_opt = road_space_diff.and_then(|uri| ctx.slot_by_uri.get(uri).copied());
        let (proc_diff, proc_nrm) = if let Some(slot) = slot_opt
            && let Some(&pair) = ctx.slot_textures.get(slot as usize)
        {
            pair
        } else if let Some(uri) = road_space_diff {
            let d = ctx.textures.load(uri, true);
            let n_uri = prm_mat
                .and_then(wrcg_formats::prm::PrmMaterial::road_space_normal_map)
                .filter(|n| !is_world_overlay_uri(n))
                .map(str::to_string)
                .or_else(|| normal_sibling(uri));
            let n = n_uri
                .as_deref()
                .map_or(u32::MAX, |u| ctx.textures.load(u, false));
            (d, n)
        } else {
            (u32::MAX, u32::MAX)
        };
        return SubmeshMaterial {
            kind: SubmeshMaterialKind::Procedural {
                is_intersection,
                has_explicit_road_slot: slot_opt.is_some(),
                proc_road_space: road_space_diff.is_some(),
            },
            proc_diff,
            proc_nrm,
            proc_world_tile_m: material_world_tile_m(prm_mat),
            material_slot: slot_opt.unwrap_or(0),
            uv_scale: [1.0, 1.0],
            non_proc_diff: u32::MAX,
            non_proc_nrm: u32::MAX,
        };
    }
    let (diff_uri, nrm_uri, _) = select_prm_texture_uris(prm_mat, extracted, false);
    SubmeshMaterial {
        kind: SubmeshMaterialKind::NonProcedural,
        proc_diff: u32::MAX,
        proc_nrm: u32::MAX,
        proc_world_tile_m: material_world_tile_m(prm_mat),
        material_slot: 0,
        uv_scale: compute_prm_slot_uv_scale(false, extracted),
        non_proc_diff: diff_uri.map_or(u32::MAX, |uri| ctx.textures.load(uri, true)),
        non_proc_nrm: nrm_uri.map_or(u32::MAX, |uri| ctx.textures.load(uri, false)),
    }
}

struct GroundTriBuffers<'a> {
    bake: &'a mut Vec<RoadBakeTri>,
    section1: &'a mut Vec<TaggedSection1Tri>,
    section0_shoulder: &'a mut Vec<Section1RoadTri>,
    buried_tunnel: &'a mut Vec<WorldTri>,
}

fn classify_submesh_tri_zones(
    raw_world: &[[f32; 3]],
    tri_chunks: &[[u32; 3]],
    raw_terrain_sampler: &TerrainSurfaceSampler,
    terrain: &ExtractedTerrain,
) -> Vec<PrmTriZone> {
    let raw_tris: Vec<WorldTri> = tri_chunks
        .iter()
        .map(|tri| {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 < raw_world.len() && i1 < raw_world.len() && i2 < raw_world.len() {
                (raw_world[i0], raw_world[i1], raw_world[i2])
            } else {
                ([0.0; 3], [0.0; 3], [0.0; 3])
            }
        })
        .collect();
    classify_prm_tri_zones_coherent(&raw_tris, raw_terrain_sampler, terrain)
}

fn submesh_can_drape_masked_outer(
    mat: SubmeshMaterial,
    sub: &wrcg_formats::prm::PrmSubmesh,
    prm_mat: Option<&wrcg_formats::prm::PrmMaterial>,
) -> bool {
    matches!(mat.kind, SubmeshMaterialKind::Procedural { .. })
        && prm_mat.is_some_and(|m| {
            !is_world_space_paving_submesh(sub, m) && is_masked_gravel_or_snow_submesh(m)
        })
}

fn tri_vertex_alphas(colors_raw: &[[u8; 4]], vert_count: usize, idx: [usize; 3]) -> [f32; 3] {
    if colors_raw.len() == vert_count {
        idx.map(|i| f32::from(colors_raw[i][3]) / 255.0)
    } else {
        [1.0, 1.0, 1.0]
    }
}

fn push_submesh_ground_tris(
    ctx: &mut SubmeshGroundCtx<'_, '_>,
    asset_priority: usize,
    sub: &wrcg_formats::prm::PrmSubmesh,
    welded: &[u32],
    lateral_verts: &HashSet<u32>,
    section1_keep_mask: &[bool],
    out: &mut GroundTriBuffers<'_>,
) {
    let mat = resolve_submesh_material(ctx, sub.material_index as usize);
    let can_drape_masked_outer = submesh_can_drape_masked_outer(
        mat,
        sub,
        ctx.asset.prm.materials.get(sub.material_index as usize),
    );
    let uvs = sub.uv0();
    let raw_world: Vec<[f32; 3]> = sub
        .positions
        .iter()
        .map(|&p| ctx.xf.transform_point3(Vec3::from_array(p)).to_array())
        .collect();
    let conf_world: Vec<[f32; 3]> = raw_world
        .iter()
        .map(|&p| ctx.input.conformer.conform_point(ctx.asset_idx, p))
        .collect();
    let world_normals = transform_submesh_upward_normals(&sub.normals, ctx.xf);
    let tri_chunks = sub.indices.as_chunks::<3>().0;
    let tri_zones = classify_submesh_tri_zones(
        &raw_world,
        tri_chunks,
        ctx.input.raw_terrain_sampler,
        ctx.input.terrain,
    );

    for (tri_idx, tri) in tri_chunks.iter().enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= raw_world.len() || i1 >= raw_world.len() || i2 >= raw_world.len() {
            continue;
        }
        let (a_raw, b_raw, c_raw) = (raw_world[i0], raw_world[i1], raw_world[i2]);
        let nrm = (Vec3::from_array(b_raw) - Vec3::from_array(a_raw))
            .cross(Vec3::from_array(c_raw) - Vec3::from_array(a_raw));
        let len = nrm.length();
        if len <= 1e-6 || (nrm.z.abs() / len) <= 0.5 {
            continue;
        }
        if tri_zones[tri_idx] == PrmTriZone::BuriedTunnel {
            out.buried_tunnel.push((a_raw, b_raw, c_raw));
            continue;
        }
        if tri_zones[tri_idx] != PrmTriZone::Ground {
            continue;
        }
        let raw_uv = [
            uvs.get(i0).copied().unwrap_or([0.0, 0.0]),
            uvs.get(i1).copied().unwrap_or([0.0, 0.0]),
            uvs.get(i2).copied().unwrap_or([0.0, 0.0]),
        ];
        let degenerate = raw_uv
            .iter()
            .all(|uv| uv[0].abs() < 1e-4 && uv[1].abs() < 1e-4);
        let layer = mat.layer(ctx.bases, degenerate);
        out.bake.push(build_road_bake_tri(
            [a_raw, b_raw, c_raw],
            [conf_world[i0], conf_world[i1], conf_world[i2]],
            raw_uv,
            mat.uv_scale,
            layer,
            tri_vertex_alphas(&sub.colors_raw, raw_world.len(), [i0, i1, i2]),
        ));

        let is_kept = section1_keep_mask.get(tri_idx).copied().unwrap_or(false);
        let input = Section1TriInput {
            pos: [conf_world[i0], conf_world[i1], conf_world[i2]],
            idx: [i0, i1, i2],
            world_normals: &world_normals,
            face_cross: nrm,
            face_len: len,
            raw_uv,
            uv_scale: mat.uv_scale,
            degenerate,
            outer_weight: if is_kept {
                [0.0; 3]
            } else {
                tri_outer_weights(welded, lateral_verts, [i0, i1, i2])
            },
            material_slot: kept_section1_slot(
                is_kept,
                degenerate,
                ctx.planar_slot,
                mat.material_slot,
            ),
        };
        let is_planar_uv = degenerate && ctx.planar_slot.is_some();
        let outer_drape = if can_drape_masked_outer && !mat.is_intersection() && !is_planar_uv {
            OuterEdgeDrape::Eligible
        } else {
            OuterEdgeDrape::Skip
        };
        let tag = Section1TriTag {
            asset_idx: ctx.asset_idx,
            priority: asset_priority,
            role: ctx.role,
            is_intersection: mat.is_intersection(),
            has_explicit_road_slot: mat.has_explicit_road_slot(),
            is_planar_uv,
            outer_drape,
        };
        push_section_tri(&input, is_kept, tag, out);
    }
}

const fn kept_section1_slot(
    is_kept: bool,
    degenerate: bool,
    planar_slot: Option<u16>,
    mat_slot: u16,
) -> u16 {
    if is_kept
        && degenerate
        && let Some(ps) = planar_slot
    {
        ps
    } else {
        mat_slot
    }
}

fn build_road_bake_tri(
    raw_pos: [[f32; 3]; 3],
    conf_pos: [[f32; 3]; 3],
    raw_uv: [[f32; 2]; 3],
    uv_scale: [f32; 2],
    layer: RoadTriLayer,
    alpha: [f32; 3],
) -> RoadBakeTri {
    let (uva, uvb, uvc) = if layer.world_uv_tile_m > 0.0 {
        ([0.0, 0.0], [0.0, 0.0], [0.0, 0.0])
    } else {
        (
            [raw_uv[0][0] * uv_scale[0], raw_uv[0][1] * uv_scale[1]],
            [raw_uv[1][0] * uv_scale[0], raw_uv[1][1] * uv_scale[1]],
            [raw_uv[2][0] * uv_scale[0], raw_uv[2][1] * uv_scale[1]],
        )
    };
    let uv_per_m = if layer.world_uv_tile_m > 0.0 {
        1.0 / layer.world_uv_tile_m
    } else {
        road_uv_density_per_m(raw_pos[0], raw_pos[1], raw_pos[2], uva, uvb, uvc)
    };
    RoadBakeTri {
        a: conf_pos[0],
        b: conf_pos[1],
        c: conf_pos[2],
        uva,
        uvb,
        uvc,
        alpha,
        diffuse: layer.diffuse,
        normal: layer.normal,
        world_uv_tile_m: layer.world_uv_tile_m,
        uv_per_m,
    }
}

#[derive(Clone, Copy)]
struct Section1TriTag {
    asset_idx: usize,
    priority: usize,
    role: Section1RoadRole,
    is_intersection: bool,
    has_explicit_road_slot: bool,
    is_planar_uv: bool,
    outer_drape: OuterEdgeDrape,
}

fn push_section_tri(
    input: &Section1TriInput<'_>,
    is_kept: bool,
    tag: Section1TriTag,
    out: &mut GroundTriBuffers<'_>,
) {
    let sec_tri = build_section1_road_tri(input);
    if is_kept {
        out.section1.push(TaggedSection1Tri {
            asset_idx: tag.asset_idx,
            priority: tag.priority,
            role: tag.role,
            is_intersection: tag.is_intersection,
            has_explicit_road_slot: tag.has_explicit_road_slot,
            is_planar_uv: tag.is_planar_uv,
            outer_drape: tag.outer_drape,
            tri: sec_tri,
        });
    } else {
        out.section0_shoulder.push(sec_tri);
    }
}

fn tri_outer_weights(welded: &[u32], lateral_verts: &HashSet<u32>, idx: [usize; 3]) -> [f32; 3] {
    idx.map(|i| {
        if welded.get(i).is_some_and(|w| lateral_verts.contains(w)) {
            1.0
        } else {
            0.0
        }
    })
}

fn transform_submesh_upward_normals(normals: &[[f32; 3]], xf: Mat4) -> Vec<[f32; 3]> {
    normals
        .iter()
        .map(|&n| {
            let mut wn = xf
                .transform_vector3(Vec3::from_array(n))
                .normalize_or(Vec3::Z);
            if wn.z < 0.0 {
                wn = -wn;
            }
            wn.to_array()
        })
        .collect()
}

struct Section1TriInput<'a> {
    pos: [[f32; 3]; 3],
    idx: [usize; 3],
    world_normals: &'a [[f32; 3]],
    face_cross: Vec3,
    face_len: f32,
    raw_uv: [[f32; 2]; 3],
    uv_scale: [f32; 2],
    degenerate: bool,
    outer_weight: [f32; 3],
    material_slot: u16,
}

fn build_section1_road_tri(input: &Section1TriInput<'_>) -> Section1RoadTri {
    let mut p = input.pos;
    let mut outer_weight = input.outer_weight;
    let mut face_nrm = input.face_cross / input.face_len;
    if face_nrm.z < 0.0 {
        face_nrm = -face_nrm;
    }
    let fn_arr = face_nrm.to_array();
    let mut vn = [
        input
            .world_normals
            .get(input.idx[0])
            .copied()
            .unwrap_or(fn_arr),
        input
            .world_normals
            .get(input.idx[1])
            .copied()
            .unwrap_or(fn_arr),
        input
            .world_normals
            .get(input.idx[2])
            .copied()
            .unwrap_or(fn_arr),
    ];
    let mut sec_uv = if input.degenerate {
        [
            [
                p[0][0] / SECTION1_FALLBACK_UV_TILE_M,
                p[0][1] / SECTION1_FALLBACK_UV_TILE_M,
            ],
            [
                p[1][0] / SECTION1_FALLBACK_UV_TILE_M,
                p[1][1] / SECTION1_FALLBACK_UV_TILE_M,
            ],
            [
                p[2][0] / SECTION1_FALLBACK_UV_TILE_M,
                p[2][1] / SECTION1_FALLBACK_UV_TILE_M,
            ],
        ]
    } else {
        [
            [
                input.raw_uv[0][0] * input.uv_scale[0],
                input.raw_uv[0][1] * input.uv_scale[1],
            ],
            [
                input.raw_uv[1][0] * input.uv_scale[0],
                input.raw_uv[1][1] * input.uv_scale[1],
            ],
            [
                input.raw_uv[2][0] * input.uv_scale[0],
                input.raw_uv[2][1] * input.uv_scale[1],
            ],
        ]
    };
    let mut edge_u = if input.degenerate {
        [0.5; 3]
    } else {
        sec_uv.map(|uv| masked_outer_edge_u(uv).unwrap_or(0.5))
    };
    // Guarantee upward CCW WRCG winding (`cross.z >= 0`), so UE5 Y-flip becomes CW.
    if input.face_cross.z < 0.0 {
        p.swap(1, 2);
        vn.swap(1, 2);
        sec_uv.swap(1, 2);
        outer_weight.swap(1, 2);
        edge_u.swap(1, 2);
    }
    Section1RoadTri {
        pos: p,
        nrm: vn,
        uv0: sec_uv,
        outer_weight,
        edge_u,
        material_slot: input.material_slot,
    }
}

/// Minimum height clearance (meters) enforced at split shoulder edge midpoints over convex crests.
const SHOULDER_MID_CREST_CLEARANCE_M: f32 = 0.005;
/// Maximum downward drop (meters) allowed when snapping outer `.PRM` shoulder vertices (`c0`/`c8`)
/// toward recessed or buried terrain, letting sunken cliff-side pockets close flush with zero
/// raised step / straight shadow stripe.
const SHOULDER_MAX_DOWNWARD_DROP_M: f32 = 0.45;
/// Maximum terrain-normal blend weight applied at outer `.PRM` shoulder vertices (`c0`/`c8`) so
/// steep climbing cutbanks soften into the flat inner road edge (`c1`) without a sharp concave
/// lighting crease.
const SHOULDER_OUTER_NORMAL_BLEND_MAX: f32 = 0.48;
/// Flat flush outer plateau (`edge_u <= 0.092`) of masked `GravelOrDirt`/`Snow` `Section 1`
/// strips, covering 100% of the BC3 cutout band plus outer road columns across Greece (`0.073`),
/// Portugal (`0.080..0.087`), and Kenya (`0.085`).
const MASKED_SEC1_FLUSH_PLATEAU_U: f32 = 0.092;
/// End of smooth outer-edge drape taper (`0.092..0.165`); leaves inner drivable lanes
/// (`edge_u >= 0.165`) 100% untouched (`0.0 mm`).
const MASKED_SEC1_TAPER_END_U: f32 = 0.165;
/// Flush clearance (meters) over emitted `0.5 m` `Section 0` terrain in the masked outer band.
const MASKED_SEC1_OUTER_CLEARANCE_M: f32 = 0.003;
/// Maximum upward lift (meters) allowed when draping masked outer edges along steep cutbanks.
const MASKED_SEC1_OUTER_MAX_UP_LIFT_M: f32 = 0.15;
/// Start of downward-drape cliff/retaining-wall fade (`orig_z - floor_z` in meters).
const MASKED_SEC1_CLIFF_FADE_START_M: f32 = 0.35;
/// End of downward-drape cliff/retaining-wall fade; drops at or above this leave road grade flat.
const MASKED_SEC1_CLIFF_FADE_END_M: f32 = 0.55;
/// Maximum terrain-normal blend weight applied at masked outer edge `c0`/`c8`.
const MASKED_SEC1_OUTER_NORMAL_BLEND_MAX: f32 = 0.40;
/// Minimum vertical separation (meters) distinguishing an overlapping upper ribbon's open
/// mid-ribbon boundary edge from coplanar triangles.
const MASKED_SEC1_OVERLAP_MIN_GAP_M: f32 = 0.003;
/// Maximum vertical separation (meters) allowed when seating an overlapping open mid-ribbon
/// boundary edge down onto the lower ribbon underneath (excludes bridges/overpasses).
const MASKED_SEC1_OVERLAP_MAX_GAP_M: f32 = 0.12;
/// Clearance (meters) maintained above the lower ribbon (or Section 0) when seating an
/// overlapping open mid-ribbon boundary edge.
const MASKED_SEC1_OVERLAP_CLEARANCE_M: f32 = 0.002;
/// Spatial grid cell size (meters) for overlapping masked `Section 1` boundary seating.
const MASKED_SEC1_OVERLAP_CELL_M: f32 = 4.0;
/// Solid interior UV0.x bounds (`alpha >= 106`) applied to masked `Section 1` bridge curbs.
const BRIDGE_UV_MIN_U: f32 = 0.12;
const BRIDGE_UV_MAX_U: f32 = 0.88;
/// Horizontal/vertical padding (meters) around bridge prop AABBs when clamping masked curbs.
const BRIDGE_AABB_PAD_XY_M: f32 = 1.5;
const BRIDGE_AABB_PAD_Z_M: f32 = 2.5;
/// Height above raw terrain (meters) classifying elevated bridge deck triangles without prop AABBs.
const BRIDGE_ELEVATED_DZ_M: f32 = 1.0;

type QuantVertexCm = (i32, i32, i32);

struct MaskedOverlapTri {
    pos: [[f32; 3]; 3],
    qkeys: [QuantVertexCm; 3],
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
}

struct MaskedOverlapIndex {
    edge_counts: HashMap<(QuantVertexCm, QuantVertexCm), u32>,
    tris: Vec<MaskedOverlapTri>,
    grid: HashMap<(i32, i32), Vec<u32>>,
    eligible_indices: Vec<usize>,
}

impl MaskedOverlapIndex {
    fn highest_lower_z_at(&self, qkey: QuantVertexCm, vx: f32, vy: f32, vz: f32) -> Option<f32> {
        let cx = (vx / MASKED_SEC1_OVERLAP_CELL_M).floor() as i32;
        let cy = (vy / MASKED_SEC1_OVERLAP_CELL_M).floor() as i32;
        let cands = self.grid.get(&(cx, cy))?;
        let mut best_other_z: Option<f32> = None;
        for &oti in cands {
            let other = &self.tris[oti as usize];
            if other.qkeys[0] == qkey
                || other.qkeys[1] == qkey
                || other.qkeys[2] == qkey
                || vx < other.min_x - 1e-4
                || vx > other.max_x + 1e-4
                || vy < other.min_y - 1e-4
                || vy > other.max_y + 1e-4
            {
                continue;
            }
            let Some(other_z) = overlap_tri_z_2d(vx, vy, other.pos) else {
                continue;
            };
            let gap = vz - other_z;
            if gap > MASKED_SEC1_OVERLAP_MIN_GAP_M && gap <= MASKED_SEC1_OVERLAP_MAX_GAP_M {
                best_other_z = Some(best_other_z.map_or(other_z, |cur| cur.max(other_z)));
            }
        }
        best_other_z
    }
}

fn quant_vertex_cm(p: [f32; 3]) -> QuantVertexCm {
    (
        (p[0] * 100.0).round() as i32,
        (p[1] * 100.0).round() as i32,
        (p[2] * 100.0).round() as i32,
    )
}

fn canonical_quant_edge(a: QuantVertexCm, b: QuantVertexCm) -> (QuantVertexCm, QuantVertexCm) {
    if a <= b { (a, b) } else { (b, a) }
}

fn overlap_tri_z_2d(px: f32, py: f32, pos: [[f32; 3]; 3]) -> Option<f32> {
    const EPS: f32 = -1e-4;
    let [a, b, c] = pos;
    let denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
    if denom.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / denom;
    let w0 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) * inv;
    let w1 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) * inv;
    let w2 = 1.0 - w0 - w1;
    if w0 >= EPS && w1 >= EPS && w2 >= EPS {
        Some(w0 * a[2] + w1 * b[2] + w2 * c[2])
    } else {
        None
    }
}

fn masked_outer_edge_u(uv0: [f32; 2]) -> Option<f32> {
    let u = uv0[0];
    (-0.001..=1.001).contains(&u).then(|| {
        let uc = u.clamp(0.0, 1.0);
        uc.min(1.0 - uc)
    })
}

#[derive(Clone, Copy)]
struct ShoulderVert {
    pos: [f32; 3],
    nrm: [f32; 3],
    uv0: [f32; 2],
    outer_weight: f32,
    edge_u: f32,
}

fn shoulder_edge_midpoint(
    a: ShoulderVert,
    b: ShoulderVert,
    visual_sampler: &TerrainSurfaceSampler,
) -> ShoulderVert {
    let mut pos = [
        f32::midpoint(a.pos[0], b.pos[0]),
        f32::midpoint(a.pos[1], b.pos[1]),
        f32::midpoint(a.pos[2], b.pos[2]),
    ];
    if let Some((z_grid, _)) = visual_sampler.sample_z_and_normal(pos[0], pos[1]) {
        pos[2] = pos[2].max(z_grid + SHOULDER_MID_CREST_CLEARANCE_M);
    }
    let mut nrm = (Vec3::from_array(a.nrm) + Vec3::from_array(b.nrm)).normalize_or(Vec3::Z);
    if nrm.z < 0.0 {
        nrm = -nrm;
    }
    ShoulderVert {
        pos,
        nrm: nrm.to_array(),
        uv0: [
            f32::midpoint(a.uv0[0], b.uv0[0]),
            f32::midpoint(a.uv0[1], b.uv0[1]),
        ],
        outer_weight: f32::midpoint(a.outer_weight, b.outer_weight),
        edge_u: f32::midpoint(a.edge_u, b.edge_u),
    }
}

fn push_shoulder_tri(
    out: &mut Vec<Section1RoadTri>,
    a: ShoulderVert,
    b: ShoulderVert,
    c: ShoulderVert,
    material_slot: u16,
) {
    out.push(Section1RoadTri {
        pos: [a.pos, b.pos, c.pos],
        nrm: [a.nrm, b.nrm, c.nrm],
        uv0: [a.uv0, b.uv0, c.uv0],
        outer_weight: [a.outer_weight, b.outer_weight, c.outer_weight],
        edge_u: [a.edge_u, b.edge_u, c.edge_u],
        material_slot,
    });
}

/// Snap outer shoulder vertices (`outer_weight == 1.0`) toward `z_grid_bary` and softly blend
/// their normals toward `nrm_grid_bary` (capped at [`SHOULDER_OUTER_NORMAL_BLEND_MAX`]) while
/// keeping inner vertices (`outer_weight == 0.0`) untouched and welded to Section 1.
/// Downward drops are clamped to [`SHOULDER_MAX_DOWNWARD_DROP_M`] (`0.45 m`) relative to `orig_z`
/// (`z_prm`) so sunken shoulder pockets close flush without raised ledges or shadow stripes.
/// Every mixed inner/outer shoulder triangle is split uniformly along its `c1--c0` edges with a
/// symmetric midpoint lifted to `>= z_grid_bary + 5 mm`, eliminating convex-crest dips with
/// zero T-junctions across shared transverse and diagonal edges.
#[must_use]
pub fn conform_shoulder_tris_to_terrain(
    tris: &[Section1RoadTri],
    visual_sampler: &TerrainSurfaceSampler,
) -> Vec<Section1RoadTri> {
    let mut out = Vec::with_capacity(tris.len() * 3);
    for tri in tris {
        let mut verts = [ShoulderVert {
            pos: [0.0; 3],
            nrm: [0.0, 0.0, 1.0],
            uv0: [0.0; 2],
            outer_weight: 0.0,
            edge_u: 0.5,
        }; 3];
        for (k, slot) in verts.iter_mut().enumerate() {
            let mut pos = tri.pos[k];
            let mut nrm = tri.nrm[k];
            let w = tri.outer_weight[k].clamp(0.0, 1.0);
            if w > 1e-4
                && let Some((z_grid, nrm_grid)) = visual_sampler.sample_z_and_normal(pos[0], pos[1])
            {
                let orig_z = pos[2];
                let raw_dz = z_grid - orig_z;
                let min_z = orig_z - SHOULDER_MAX_DOWNWARD_DROP_M;
                let raw_target_z = orig_z + raw_dz * w;
                let target_z = raw_target_z.max(min_z);
                let eff_w = if target_z > raw_target_z + 1e-6 && raw_dz.abs() > 1e-6 {
                    ((target_z - orig_z) / raw_dz).clamp(0.0, 1.0)
                } else {
                    w
                };
                pos[2] = target_z;
                let nrm_w = eff_w * SHOULDER_OUTER_NORMAL_BLEND_MAX;
                if nrm_w > 1e-4 {
                    let mut blended = (Vec3::from_array(nrm) * (1.0 - nrm_w)
                        + Vec3::from_array(nrm_grid) * nrm_w)
                        .normalize_or(Vec3::Z);
                    if blended.z < 0.0 {
                        blended = -blended;
                    }
                    nrm = blended.to_array();
                }
            }
            *slot = ShoulderVert {
                pos,
                nrm,
                uv0: tri.uv0[k],
                outer_weight: w,
                edge_u: tri.edge_u[k],
            };
        }

        let is_outer = [
            verts[0].outer_weight >= 0.5,
            verts[1].outer_weight >= 0.5,
            verts[2].outer_weight >= 0.5,
        ];
        let outer_count = is_outer.iter().filter(|&&b| b).count();
        if outer_count == 0 || outer_count == 3 {
            push_shoulder_tri(&mut out, verts[0], verts[1], verts[2], tri.material_slot);
            continue;
        }
        // Locate the lone vertex (either 1 inner + 2 outer, or 1 outer + 2 inner) preserving
        // cyclic CCW order `(apex, e0, e1)`.
        let lone_is_outer = outer_count == 1;
        let apex_idx = (0..3).find(|&k| is_outer[k] == lone_is_outer).unwrap_or(0);
        let apex = verts[apex_idx];
        let e0 = verts[(apex_idx + 1) % 3];
        let e1 = verts[(apex_idx + 2) % 3];
        let m0 = shoulder_edge_midpoint(apex, e0, visual_sampler);
        let m1 = shoulder_edge_midpoint(apex, e1, visual_sampler);
        push_shoulder_tri(&mut out, apex, m0, m1, tri.material_slot);
        push_shoulder_tri(&mut out, m0, e0, e1, tri.material_slot);
        push_shoulder_tri(&mut out, m0, e1, m1, tri.material_slot);
    }
    out
}

fn build_road_grid(tris: &[RoadBakeTri]) -> HashMap<(i32, i32), Vec<u32>> {
    build_world_tri_grid(tris.iter().map(|t| (t.a, t.b, t.c)))
}

fn clipped_tris_for_tile(
    tris: &[Section1RoadTri],
    grid: &HashMap<(i32, i32), Vec<u32>>,
    bounds_m: [f32; 3],
) -> Vec<Section1RoadTri> {
    let [x0, y0, size] = bounds_m;
    if tris.is_empty() || size <= 0.0 {
        return Vec::new();
    }
    let x1 = x0 + size;
    let y1 = y0 + size;
    let cx0 = (x0 / ROAD_GRID_CELL_M).floor() as i32;
    let cx1 = (x1 / ROAD_GRID_CELL_M).floor() as i32;
    let cy0 = (y0 / ROAD_GRID_CELL_M).floor() as i32;
    let cy1 = (y1 / ROAD_GRID_CELL_M).floor() as i32;
    let mut idxs = Vec::new();
    for cy in cy0..=cy1 {
        for cx in cx0..=cx1 {
            if let Some(list) = grid.get(&(cx, cy)) {
                idxs.extend_from_slice(list);
            }
        }
    }
    if idxs.is_empty() {
        return Vec::new();
    }
    idxs.sort_unstable();
    idxs.dedup();
    let mut out = Vec::with_capacity(idxs.len());
    let rect = [f64::from(x0), f64::from(y0), f64::from(x1), f64::from(y1)];
    for ti in idxs {
        clip_section1_tri_to_rect(&tris[ti as usize], rect, &mut out);
    }
    out
}

fn build_section1_grid(tris: &[Section1RoadTri]) -> HashMap<(i32, i32), Vec<u32>> {
    build_world_tri_grid(tris.iter().map(|t| (t.pos[0], t.pos[1], t.pos[2])))
}

fn build_world_tri_grid(tris: impl Iterator<Item = WorldTri>) -> HashMap<(i32, i32), Vec<u32>> {
    let mut grid: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
    for (idx, (a, b, c)) in tris.enumerate() {
        let min_x = a[0].min(b[0]).min(c[0]);
        let max_x = a[0].max(b[0]).max(c[0]);
        let min_y = a[1].min(b[1]).min(c[1]);
        let max_y = a[1].max(b[1]).max(c[1]);
        for cy in
            (min_y / ROAD_GRID_CELL_M).floor() as i32..=(max_y / ROAD_GRID_CELL_M).floor() as i32
        {
            for cx in (min_x / ROAD_GRID_CELL_M).floor() as i32
                ..=(max_x / ROAD_GRID_CELL_M).floor() as i32
            {
                grid.entry((cx, cy)).or_default().push(idx as u32);
            }
        }
    }
    grid
}

/// Horizontal search radius (m) from a non-`Tarmac` `Section 1` outer-edge vertex to nearby
/// `Tarmac` `Section 1` triangles at mixed tarmac/gravel junctions (`pt_05` `P8_P10`).
const MIXED_JUNCTION_TARMAC_RADIUS_M: f32 = 0.60;
/// Clearance (m) keeping gravel outer-edge vertices flush over abutting tarmac edges rather than
/// pulling them down into recessed `Section 0` troughs.
const MIXED_JUNCTION_GRAVEL_OVER_TARMAC_M: f32 = 0.004;
/// Horizontal centroid proximity (m) for dropping `section0_shoulder` triangles swallowed by a
/// `GravelOrDirt` `Section 1` junction mouth (`pt_05` `P8_P10 s=1`).
const MIXED_JUNCTION_SHOULDER_DROP_RADIUS_M: f32 = 0.25;
/// Vertical tolerance (m) for mixed tarmac/gravel junction matching (ignores overpasses).
const MIXED_JUNCTION_MAX_DZ_M: f32 = 0.45;

fn slot_surface_class(
    slot: u16,
    variant_classes: &[RoadSurfaceClass],
    planar_slot: Option<u16>,
    default_class: RoadSurfaceClass,
) -> RoadSurfaceClass {
    if Some(slot) == planar_slot {
        return variant_classes.first().copied().unwrap_or(default_class);
    }
    variant_classes
        .get(slot as usize)
        .copied()
        .unwrap_or(default_class)
}

fn closest_point_on_tri_xy_and_z(px: f32, py: f32, tri: WorldTri) -> (f32, f32) {
    let (a, b, c) = tri;
    let v0x = b[0] - a[0];
    let v0y = b[1] - a[1];
    let v1x = c[0] - a[0];
    let v1y = c[1] - a[1];
    let denom = v0x * v1y - v1x * v0y;
    if denom.abs() >= 1e-8 {
        let inv = 1.0 / denom;
        let dx = px - a[0];
        let dy = py - a[1];
        let u = (dx * v1y - v1x * dy) * inv;
        let v = (v0x * dy - dx * v0y) * inv;
        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
            let w = 1.0 - u - v;
            return (0.0, w * a[2] + u * b[2] + v * c[2]);
        }
    }
    let mut best_d2 = f32::INFINITY;
    let mut best_z = a[2];
    for (p0, p1) in [(a, b), (b, c), (c, a)] {
        let ex = p1[0] - p0[0];
        let ey = p1[1] - p0[1];
        let len2 = ex * ex + ey * ey;
        let t = if len2 > 1e-12 {
            (((px - p0[0]) * ex + (py - p0[1]) * ey) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let rx = px - (p0[0] + ex * t);
        let ry = py - (p0[1] + ey * t);
        let d2 = rx * rx + ry * ry;
        if d2 < best_d2 {
            best_d2 = d2;
            best_z = p0[2] + (p1[2] - p0[2]) * t;
        }
    }
    (best_d2, best_z)
}

struct WorldTriSpatialIndex {
    tris: Vec<WorldTri>,
    grid: HashMap<(i32, i32), Vec<u32>>,
}

impl WorldTriSpatialIndex {
    fn build(tris: Vec<WorldTri>) -> Self {
        let grid = build_world_tri_grid(tris.iter().copied());
        Self { tris, grid }
    }

    fn nearest_z_within(&self, pt: [f32; 3], max_xy_m: f32, max_dz_m: f32) -> Option<f32> {
        if self.tris.is_empty()
            || !pt[0].is_finite()
            || !pt[1].is_finite()
            || !pt[2].is_finite()
            || max_xy_m < 0.0
        {
            return None;
        }
        let max_d2 = max_xy_m * max_xy_m;
        let cx0 = ((pt[0] - max_xy_m) / ROAD_GRID_CELL_M).floor() as i32;
        let cx1 = ((pt[0] + max_xy_m) / ROAD_GRID_CELL_M).floor() as i32;
        let cy0 = ((pt[1] - max_xy_m) / ROAD_GRID_CELL_M).floor() as i32;
        let cy1 = ((pt[1] + max_xy_m) / ROAD_GRID_CELL_M).floor() as i32;
        let mut best: Option<(f32, f32)> = None;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let Some(list) = self.grid.get(&(cx, cy)) else {
                    continue;
                };
                for &ti in list {
                    let (d2, tz) =
                        closest_point_on_tri_xy_and_z(pt[0], pt[1], self.tris[ti as usize]);
                    if !d2.is_finite()
                        || !tz.is_finite()
                        || d2 > max_d2
                        || (tz - pt[2]).abs() > max_dz_m
                    {
                        continue;
                    }
                    let better = match best {
                        None => true,
                        Some((best_d2, best_z)) => {
                            d2 + 1e-6 < best_d2 || ((d2 - best_d2).abs() <= 1e-6 && tz > best_z)
                        }
                    };
                    if better {
                        best = Some((d2, tz));
                    }
                }
            }
        }
        best.map(|(_, z)| z)
    }
}

struct MaskedDrapeCtx<'a> {
    terrain_sampler: &'a TerrainSurfaceSampler,
    tarmac_index: Option<&'a WorldTriSpatialIndex>,
}

fn drape_masked_section1_vertex(
    ctx: &MaskedDrapeCtx<'_>,
    tri: &mut Section1RoadTri,
    k: usize,
    orig_z: f32,
    orig_nrm: [f32; 3],
) {
    let Some(edge_u) = masked_outer_edge_u(tri.uv0[k]) else {
        return;
    };
    if edge_u >= MASKED_SEC1_TAPER_END_U {
        return;
    }
    let outer_w = if edge_u <= MASKED_SEC1_FLUSH_PLATEAU_U {
        1.0
    } else {
        let t = (1.0
            - (edge_u - MASKED_SEC1_FLUSH_PLATEAU_U)
                / (MASKED_SEC1_TAPER_END_U - MASKED_SEC1_FLUSH_PLATEAU_U))
            .clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    if outer_w <= 1e-5 {
        return;
    }
    let Some((z_sec0, nrm_sec0)) = ctx
        .terrain_sampler
        .sample_z_and_normal(tri.pos[k][0], tri.pos[k][1])
    else {
        return;
    };
    let floor_z = z_sec0 + MASKED_SEC1_OUTER_CLEARANCE_M;
    let z_target = floor_z.clamp(
        orig_z - SHOULDER_MAX_DOWNWARD_DROP_M,
        orig_z + MASKED_SEC1_OUTER_MAX_UP_LIFT_M,
    );
    let delta = z_target - orig_z;
    let down_fade = if orig_z > floor_z {
        1.0 - smoothstep(
            MASKED_SEC1_CLIFF_FADE_START_M,
            MASKED_SEC1_CLIFF_FADE_END_M,
            orig_z - floor_z,
        )
    } else {
        1.0
    };
    let effective_delta = if delta < 0.0 {
        delta * down_fade
    } else {
        delta
    };
    let mut new_z = orig_z + effective_delta * outer_w;
    if orig_z >= z_sec0 - MASKED_SEC1_OUTER_MAX_UP_LIFT_M {
        new_z = new_z.max(floor_z);
    }
    let mut clamped_by_tarmac = false;
    if let Some(tarmac_z) = ctx.tarmac_index.and_then(|idx| {
        idx.nearest_z_within(
            [tri.pos[k][0], tri.pos[k][1], orig_z],
            MIXED_JUNCTION_TARMAC_RADIUS_M,
            MIXED_JUNCTION_MAX_DZ_M,
        )
    }) {
        let tarmac_floor_z = tarmac_z + MIXED_JUNCTION_GRAVEL_OVER_TARMAC_M;
        if tarmac_floor_z > new_z {
            new_z = tarmac_floor_z;
            clamped_by_tarmac = true;
        }
    }
    tri.pos[k][2] = new_z;
    let nrm_w = if clamped_by_tarmac {
        0.0
    } else {
        MASKED_SEC1_OUTER_NORMAL_BLEND_MAX * outer_w * down_fade
    };
    if nrm_w > 1e-4 {
        let mut blended = (Vec3::from_array(orig_nrm) * (1.0 - nrm_w)
            + Vec3::from_array(nrm_sec0) * nrm_w)
            .normalize_or(Vec3::Z);
        if blended.z < 0.0 {
            blended = -blended;
        }
        tri.nrm[k] = blended.to_array();
    } else {
        tri.nrm[k] = orig_nrm;
    }
}

const SHOULDER_OVER_SEC1_INSET_M: f32 = 0.02;
const SHOULDER_OVER_SEC1_RECESS_M: f32 = 0.010;

fn sample_sec1_min_z_if_inside(
    pt: [f32; 3],
    section1_tris: &[Section1RoadTri],
    sec1_grid: &HashMap<(i32, i32), Vec<u32>>,
    edge_eps: f32,
    inset_m: f32,
) -> Option<f32> {
    let cell = (
        (pt[0] / ROAD_GRID_CELL_M).floor() as i32,
        (pt[1] / ROAD_GRID_CELL_M).floor() as i32,
    );
    let list = sec1_grid.get(&cell)?;
    let mut best_z: Option<f32> = None;
    for &ti in list {
        let tri = &section1_tris[ti as usize];
        let hit = if inset_m > 0.0 {
            tri_surface_z_if_inside_inset_m(pt, tri, MIXED_JUNCTION_MAX_DZ_M, inset_m)
        } else {
            tri_surface_z_if_inside(pt, tri, MIXED_JUNCTION_MAX_DZ_M, edge_eps)
        };
        if let Some(z) = hit {
            best_z = Some(best_z.map_or(z, |cur| cur.min(z)));
        }
    }
    best_z
}

/// Prevent intersecting branch `section0_shoulder_tris` (`s1`, e.g. `de_09` `RoadSimple_05`) from
/// poking above any `Section 1` road ribbon (`s2`) while leaving adjacent non-overlapping shoulders
/// (touching `Section 1` only along the shared `c1`/`c7` boundary) and overpasses (`|dz| > 0.45 m`)
/// completely untouched.
fn suppress_section0_shoulder_over_section1(
    shoulder_tris: Vec<Section1RoadTri>,
    section1_tris: &[Section1RoadTri],
) -> Vec<Section1RoadTri> {
    if shoulder_tris.is_empty() || section1_tris.is_empty() {
        return shoulder_tris;
    }
    let sec1_grid = build_section1_grid(section1_tris);
    let mut out = Vec::with_capacity(shoulder_tris.len());
    for mut tri in shoulder_tris {
        let centroid = [
            (tri.pos[0][0] + tri.pos[1][0] + tri.pos[2][0]) / 3.0,
            (tri.pos[0][1] + tri.pos[1][1] + tri.pos[2][1]) / 3.0,
            (tri.pos[0][2] + tri.pos[1][2] + tri.pos[2][2]) / 3.0,
        ];
        if sample_sec1_min_z_if_inside(centroid, section1_tris, &sec1_grid, 1e-3, 0.0).is_some() {
            continue;
        }
        for pos in &mut tri.pos {
            if let Some(z_sec1) = sample_sec1_min_z_if_inside(
                *pos,
                section1_tris,
                &sec1_grid,
                1e-4,
                SHOULDER_OVER_SEC1_INSET_M,
            ) {
                pos[2] = pos[2].min(z_sec1 - SHOULDER_OVER_SEC1_RECESS_M);
            }
        }
        out.push(tri);
    }
    out
}

/// Drop `section0_shoulder` triangles whose centroid lies within
/// [`MIXED_JUNCTION_SHOULDER_DROP_RADIUS_M`] XY and [`MIXED_JUNCTION_MAX_DZ_M`] vertically of a
/// `GravelOrDirt` `Section 1` triangle, removing tarmac shoulder ramps across gravel junction
/// mouths (`pt_05` `P8_P10 s=1`) while keeping all other tarmac shoulders intact.
fn filter_section0_shoulder_under_gravel(
    shoulder_tris: Vec<Section1RoadTri>,
    section1_tris: &[Section1RoadTri],
    variant_classes: &[RoadSurfaceClass],
    planar_slot: Option<u16>,
    default_class: RoadSurfaceClass,
) -> Vec<Section1RoadTri> {
    if shoulder_tris.is_empty() || section1_tris.is_empty() {
        return shoulder_tris;
    }
    let gravel_tris: Vec<WorldTri> = section1_tris
        .iter()
        .filter(|tri| {
            slot_surface_class(
                tri.material_slot,
                variant_classes,
                planar_slot,
                default_class,
            ) == RoadSurfaceClass::GravelOrDirt
        })
        .map(|tri| (tri.pos[0], tri.pos[1], tri.pos[2]))
        .collect();
    if gravel_tris.is_empty() {
        return shoulder_tris;
    }
    let gravel_index = WorldTriSpatialIndex::build(gravel_tris);
    shoulder_tris
        .into_iter()
        .filter(|tri| {
            let centroid = [
                (tri.pos[0][0] + tri.pos[1][0] + tri.pos[2][0]) / 3.0,
                (tri.pos[0][1] + tri.pos[1][1] + tri.pos[2][1]) / 3.0,
                (tri.pos[0][2] + tri.pos[1][2] + tri.pos[2][2]) / 3.0,
            ];
            gravel_index
                .nearest_z_within(
                    centroid,
                    MIXED_JUNCTION_SHOULDER_DROP_RADIUS_M,
                    MIXED_JUNCTION_MAX_DZ_M,
                )
                .is_none()
        })
        .collect()
}

#[derive(Clone, Copy)]
struct ClipVert {
    pos: [f64; 3],
    nrm: [f64; 3],
    uv0: [f64; 2],
    outer_weight: f64,
    edge_u: f64,
}

impl ClipVert {
    fn lerp(self, other: Self, t: f64) -> Self {
        Self {
            pos: [
                self.pos[0] + (other.pos[0] - self.pos[0]) * t,
                self.pos[1] + (other.pos[1] - self.pos[1]) * t,
                self.pos[2] + (other.pos[2] - self.pos[2]) * t,
            ],
            nrm: [
                self.nrm[0] + (other.nrm[0] - self.nrm[0]) * t,
                self.nrm[1] + (other.nrm[1] - self.nrm[1]) * t,
                self.nrm[2] + (other.nrm[2] - self.nrm[2]) * t,
            ],
            uv0: [
                self.uv0[0] + (other.uv0[0] - self.uv0[0]) * t,
                self.uv0[1] + (other.uv0[1] - self.uv0[1]) * t,
            ],
            outer_weight: self.outer_weight + (other.outer_weight - self.outer_weight) * t,
            edge_u: self.edge_u + (other.edge_u - self.edge_u) * t,
        }
    }

    fn unit_nrm(self) -> [f32; 3] {
        let v = Vec3::new(self.nrm[0] as f32, self.nrm[1] as f32, self.nrm[2] as f32);
        let mut n = v.normalize_or(Vec3::Z);
        if n.z < 0.0 {
            n = -n;
        }
        n.to_array()
    }
}

/// Exact `f64` Sutherland-Hodgman clip of a Section 1 triangle against `[x0, y0, x1, y1]`.
fn clip_section1_tri_to_rect(
    tri: &Section1RoadTri,
    rect: [f64; 4],
    out: &mut Vec<Section1RoadTri>,
) {
    let [x0, y0, x1, y1] = rect;
    let zero = ClipVert {
        pos: [0.0; 3],
        nrm: [0.0, 0.0, 1.0],
        uv0: [0.0; 2],
        outer_weight: 0.0,
        edge_u: 0.5,
    };
    let mut poly = [zero; 12];
    for (k, slot) in poly.iter_mut().enumerate().take(3) {
        *slot = ClipVert {
            pos: [
                f64::from(tri.pos[k][0]),
                f64::from(tri.pos[k][1]),
                f64::from(tri.pos[k][2]),
            ],
            nrm: [
                f64::from(tri.nrm[k][0]),
                f64::from(tri.nrm[k][1]),
                f64::from(tri.nrm[k][2]),
            ],
            uv0: [f64::from(tri.uv0[k][0]), f64::from(tri.uv0[k][1])],
            outer_weight: f64::from(tri.outer_weight[k]),
            edge_u: f64::from(tri.edge_u[k]),
        };
    }
    let mut len = 3usize;
    let planes: [(usize, f64, f64); 4] = [
        (0, 1.0, -x0), // x >= x0
        (0, -1.0, x1), // x <= x1
        (1, 1.0, -y0), // y >= y0
        (1, -1.0, y1), // y <= y1
    ];
    for (axis, sign, offset) in planes {
        let mut next = [zero; 12];
        let mut next_len = 0usize;
        let mut prev = poly[len - 1];
        let mut d_prev = sign * prev.pos[axis] + offset;
        for &curr in &poly[..len] {
            let d_curr = sign * curr.pos[axis] + offset;
            let in_prev = d_prev >= -1e-9;
            let in_curr = d_curr >= -1e-9;
            if in_curr != in_prev && (d_prev - d_curr).abs() > 1e-15 && next_len < next.len() {
                let t = (d_prev / (d_prev - d_curr)).clamp(0.0, 1.0);
                next[next_len] = prev.lerp(curr, t);
                next_len += 1;
            }
            if in_curr && next_len < next.len() {
                next[next_len] = curr;
                next_len += 1;
            }
            prev = curr;
            d_prev = d_curr;
        }
        poly = next;
        len = next_len;
        if len < 3 {
            return;
        }
    }
    let v0 = poly[0];
    for k in 1..len - 1 {
        let (v1, v2) = (poly[k], poly[k + 1]);
        let area2 = (v1.pos[0] - v0.pos[0]) * (v2.pos[1] - v0.pos[1])
            - (v1.pos[1] - v0.pos[1]) * (v2.pos[0] - v0.pos[0]);
        if area2.abs() < 1e-8 {
            continue;
        }
        let (a, b, c) = if area2 < 0.0 {
            (v0, v2, v1)
        } else {
            (v0, v1, v2)
        };
        let clamp_pos = |v: ClipVert| -> [f32; 3] {
            [
                v.pos[0].clamp(x0, x1) as f32,
                v.pos[1].clamp(y0, y1) as f32,
                v.pos[2] as f32,
            ]
        };
        out.push(Section1RoadTri {
            pos: [clamp_pos(a), clamp_pos(b), clamp_pos(c)],
            nrm: [a.unit_nrm(), b.unit_nrm(), c.unit_nrm()],
            uv0: [
                [a.uv0[0] as f32, a.uv0[1] as f32],
                [b.uv0[0] as f32, b.uv0[1] as f32],
                [c.uv0[0] as f32, c.uv0[1] as f32],
            ],
            outer_weight: [
                a.outer_weight as f32,
                b.outer_weight as f32,
                c.outer_weight as f32,
            ],
            edge_u: [a.edge_u as f32, b.edge_u as f32, c.edge_u as f32],
            material_slot: tri.material_slot,
        });
    }
}

fn build_route_polyline(route_in: &[RoutePoint]) -> (Vec<[f32; 2]>, Vec<f32>) {
    let mut route: Vec<[f32; 2]> = Vec::with_capacity(route_in.len());
    let mut route_s: Vec<f32> = Vec::with_capacity(route_in.len());
    let mut acc = 0.0f32;
    for rp in route_in {
        let xy = [rp.pos.x as f32, rp.pos.y as f32];
        if let Some(&prev) = route.last() {
            acc += ((xy[0] - prev[0]).powi(2) + (xy[1] - prev[1]).powi(2)).sqrt();
        }
        route.push(xy);
        route_s.push(acc);
    }
    (route, route_s)
}

struct RasterTri {
    a: [f32; 2],
    b: [f32; 2],
    c: [f32; 2],
    va: f32,
    vb: f32,
    vc: f32,
    uva: [f32; 2],
    uvb: [f32; 2],
    uvc: [f32; 2],
    area2: f32,
    e: [(f32, f32); 3],
}

impl RasterTri {
    fn new(t: &RoadBakeTri) -> Option<Self> {
        let a = [t.a[0], t.a[1]];
        let mut b = [t.b[0], t.b[1]];
        let mut c = [t.c[0], t.c[1]];
        let va = t.alpha[0];
        let mut vb = t.alpha[1];
        let mut vc = t.alpha[2];
        let uva = t.uva;
        let mut uvb = t.uvb;
        let mut uvc = t.uvc;
        let mut area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area2 < 0.0 {
            // Keep vertex attributes in sync with the swapped `b`/`c` winding order.
            std::mem::swap(&mut b, &mut c);
            std::mem::swap(&mut vb, &mut vc);
            std::mem::swap(&mut uvb, &mut uvc);
            area2 = -area2;
        }
        if area2 <= 1e-8 {
            return None;
        }
        let e = [
            (b[0] - a[0], b[1] - a[1]),
            (c[0] - b[0], c[1] - b[1]),
            (a[0] - c[0], a[1] - c[1]),
        ];
        Some(Self {
            a,
            b,
            c,
            va,
            vb,
            vc,
            uva,
            uvb,
            uvc,
            area2,
            e,
        })
    }

    fn pixel_bounds(
        &self,
        x0: f32,
        y0: f32,
        px_per_m: f32,
        max_x: i64,
        max_y: i64,
    ) -> (i64, i64, i64, i64) {
        let min_x = self.a[0].min(self.b[0]).min(self.c[0]);
        let max_x_w = self.a[0].max(self.b[0]).max(self.c[0]);
        let min_y = self.a[1].min(self.b[1]).min(self.c[1]);
        let max_y_w = self.a[1].max(self.b[1]).max(self.c[1]);
        let px0 = (((min_x - x0) * px_per_m) - 0.5).floor() as i64;
        let px1 = (((max_x_w - x0) * px_per_m) - 0.5).ceil() as i64 + 1;
        let py0 = (((min_y - y0) * px_per_m) - 0.5).floor() as i64;
        let py1 = (((max_y_w - y0) * px_per_m) - 0.5).ceil() as i64 + 1;
        (px0.max(0), px1.min(max_x), py0.max(0), py1.min(max_y))
    }

    fn barycentric(&self, px: f32, py: f32) -> Option<(f32, f32, f32)> {
        let e0 =
            (self.b[0] - self.a[0]) * (py - self.a[1]) - (self.b[1] - self.a[1]) * (px - self.a[0]);
        let e1 =
            (self.c[0] - self.b[0]) * (py - self.b[1]) - (self.c[1] - self.b[1]) * (px - self.b[0]);
        let e2 =
            (self.a[0] - self.c[0]) * (py - self.c[1]) - (self.a[1] - self.c[1]) * (px - self.c[0]);
        let inside = |e: f32, edge: (f32, f32)| -> bool {
            e > 0.0 || (e == 0.0 && (edge.1 > 0.0 || (edge.1 == 0.0 && edge.0 < 0.0)))
        };
        if !inside(e0, self.e[0]) || !inside(e1, self.e[1]) || !inside(e2, self.e[2]) {
            return None;
        }
        let inv = 1.0 / self.area2;
        Some((e1 * inv, e2 * inv, e0 * inv))
    }
}

struct RoadTextureLoader<'a> {
    wrcg_fs: &'a WrcgFs,
    pkgs: Option<&'a PkgCollection>,
    road_albedo: f32,
    diffuse_cache: HashMap<String, usize>,
    normal_cache: HashMap<String, usize>,
    tire_cache: HashMap<String, usize>,
    diffuse_textures: Vec<RoadTexture>,
    normal_textures: Vec<RoadTexture>,
    tire_textures: Vec<RoadTexture>,
}

impl RoadTextureLoader<'_> {
    fn load(&mut self, uri: &str, is_diffuse: bool) -> u32 {
        let vpath = resolve_data_uri(uri).to_ascii_uppercase();
        let cache = if is_diffuse {
            &mut self.diffuse_cache
        } else {
            &mut self.normal_cache
        };
        if let Some(&idx) = cache.get(&vpath) {
            return idx as u32;
        }
        let Ok(raw) = self.wrcg_fs.read_bytes_with_pkg(&vpath, self.pkgs) else {
            return u32::MAX;
        };
        let Ok(ptx) = read_ptx(&raw) else {
            return u32::MAX;
        };
        let Some(m0) = ptx.mips.first() else {
            return u32::MAX;
        };
        let Ok(mut rgba) = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data) else {
            return u32::MAX;
        };
        if is_diffuse && (self.road_albedo - 1.0).abs() > 1e-6 {
            for px in rgba.as_chunks_mut::<4>().0 {
                for channel in &mut px[..3] {
                    let srgb = f32::from(*channel) / 255.0;
                    let lin = srgb_to_linear(srgb);
                    *channel = (linear_to_srgb((lin * self.road_albedo).clamp(0.0, 1.0)) * 255.0)
                        .round() as u8;
                }
                // Preserve decoded DXT5 alpha (`px[3]`) so trimmed shoulders feather organically.
            }
        }
        let tex = RoadTexture::from_rgba(m0.width as usize, m0.height as usize, rgba);
        let idx = if is_diffuse {
            let idx = self.diffuse_textures.len();
            self.diffuse_textures.push(tex);
            idx
        } else {
            let idx = self.normal_textures.len();
            self.normal_textures.push(tex);
            idx
        };
        cache.insert(vpath, idx);
        idx as u32
    }

    fn load_tire(&mut self, uri: &str) -> u32 {
        let vpath = resolve_data_uri(uri).to_ascii_uppercase();
        if let Some(&idx) = self.tire_cache.get(&vpath) {
            return idx as u32;
        }
        let Ok(raw) = self.wrcg_fs.read_bytes_with_pkg(&vpath, self.pkgs) else {
            return u32::MAX;
        };
        let Ok(ptx) = read_ptx(&raw) else {
            return u32::MAX;
        };
        let Some(m0) = ptx.mips.first() else {
            return u32::MAX;
        };
        let Ok(rgba) = decode_surface_rgba8(ptx.format, m0.width, m0.height, &m0.data) else {
            return u32::MAX;
        };
        let tex = RoadTexture::from_rgba(m0.width as usize, m0.height as usize, rgba);
        let idx = self.tire_textures.len();
        self.tire_textures.push(tex);
        self.tire_cache.insert(vpath, idx);
        idx as u32
    }
}

struct MaskSampling<'a> {
    dist_out: &'a [f32],
    outer_edges: &'a OuterEdgeIndex,
    tyre: Option<&'a [f32]>,
    n: usize,
    origin_x: f32,
    origin_y: f32,
    cell: f32,
}

impl MaskSampling<'_> {
    fn sample_dist_out(&self, x: f32, y: f32) -> f32 {
        sample_grid(
            self.dist_out,
            self.n,
            self.origin_x,
            self.origin_y,
            self.cell,
            x,
            y,
        )
        .max(0.0)
    }

    fn sample_tyre(&self, x: f32, y: f32) -> f32 {
        self.tyre.map_or(1.0, |grid| {
            sample_grid(grid, self.n, self.origin_x, self.origin_y, self.cell, x, y)
        })
    }
}

struct OuterEdge {
    a: [f32; 2],
    b: [f32; 2],
    out_nrm: [f32; 2],
    tri_idx: u32,
}

/// Verified open boundary edges of a tile's ground road union, used for phase-exact distance
/// to the untrimmed outer `.PRM` edge (`c0`) regardless of mask grid alignment or shoulder width.
struct OuterEdgeIndex {
    edges: Vec<OuterEdge>,
    grid: HashMap<(i32, i32), Vec<u32>>,
}

impl OuterEdgeIndex {
    fn build(scene: &RoadBakeScene, tile_tris: &[u32]) -> Self {
        type EdgeKey = ((i64, i64), (i64, i64));
        let quant = |p: [f32; 2]| -> (i64, i64) {
            (
                (f64::from(p[0]) * 1000.0).round() as i64,
                (f64::from(p[1]) * 1000.0).round() as i64,
            )
        };
        let mut counts: HashMap<EdgeKey, (u32, OuterEdge)> = HashMap::new();
        for &ti in tile_tris {
            let t = &scene.tris[ti as usize];
            let a = [t.a[0], t.a[1]];
            let mut b = [t.b[0], t.b[1]];
            let mut c = [t.c[0], t.c[1]];
            let area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if area2.abs() <= 1e-8 {
                continue;
            }
            if area2 < 0.0 {
                std::mem::swap(&mut b, &mut c);
            }
            for (p0, p1) in [(a, b), (b, c), (c, a)] {
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let len = dx.hypot(dy);
                if len <= 1e-5 {
                    continue;
                }
                let k0 = quant(p0);
                let k1 = quant(p1);
                let key = if k0 < k1 { (k0, k1) } else { (k1, k0) };
                let entry = counts.entry(key).or_insert_with(|| {
                    (
                        0,
                        OuterEdge {
                            a: p0,
                            b: p1,
                            out_nrm: [dy / len, -dx / len],
                            tri_idx: ti,
                        },
                    )
                });
                entry.0 += 1;
            }
        }
        let mut edges = Vec::new();
        let mut grid: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (count, edge) in counts.into_values() {
            if count != 1 {
                continue;
            }
            let idx = edges.len() as u32;
            let min_x = edge.a[0].min(edge.b[0]);
            let max_x = edge.a[0].max(edge.b[0]);
            let min_y = edge.a[1].min(edge.b[1]);
            let max_y = edge.a[1].max(edge.b[1]);
            for cy in (min_y / ROAD_GRID_CELL_M).floor() as i32
                ..=(max_y / ROAD_GRID_CELL_M).floor() as i32
            {
                for cx in (min_x / ROAD_GRID_CELL_M).floor() as i32
                    ..=(max_x / ROAD_GRID_CELL_M).floor() as i32
                {
                    grid.entry((cx, cy)).or_default().push(idx);
                }
            }
            edges.push(edge);
        }
        Self { edges, grid }
    }

    fn distance(&self, scene: &RoadBakeScene, wx: f32, wy: f32, max_dist: f32) -> f32 {
        let cx0 = ((wx - max_dist) / ROAD_GRID_CELL_M).floor() as i32;
        let cx1 = ((wx + max_dist) / ROAD_GRID_CELL_M).floor() as i32;
        let cy0 = ((wy - max_dist) / ROAD_GRID_CELL_M).floor() as i32;
        let cy1 = ((wy + max_dist) / ROAD_GRID_CELL_M).floor() as i32;
        let mut best_d2 = max_dist * max_dist;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let Some(list) = self.grid.get(&(cx, cy)) else {
                    continue;
                };
                for &ei in list {
                    let e = &self.edges[ei as usize];
                    let (d2, closest) = closest_point_on_segment_xy(
                        wx,
                        wy,
                        [e.a[0], e.a[1], 0.0],
                        [e.b[0], e.b[1], 0.0],
                    );
                    if d2 >= best_d2 {
                        continue;
                    }
                    // Reject hidden T-junction/overlap edges whose outward side lies inside
                    // another ground road triangle.
                    let qx = closest[0] + e.out_nrm[0] * 0.02;
                    let qy = closest[1] + e.out_nrm[1] * 0.02;
                    if scene.point_in_other_road_tri(qx, qy, e.tri_idx) {
                        continue;
                    }
                    best_d2 = d2;
                }
            }
        }
        best_d2.sqrt()
    }
}

impl RoadBakeScene {
    fn point_in_other_road_tri(&self, wx: f32, wy: f32, exclude_ti: u32) -> bool {
        let cx = (wx / ROAD_GRID_CELL_M).floor() as i32;
        let cy = (wy / ROAD_GRID_CELL_M).floor() as i32;
        let Some(list) = self.grid.get(&(cx, cy)) else {
            return false;
        };
        list.iter().any(|&ti| {
            if ti == exclude_ti {
                return false;
            }
            let t = &self.tris[ti as usize];
            point_in_tri_xy(wx, wy, t.a, t.b, t.c)
        })
    }
}

fn point_in_tri_xy(px: f32, py: f32, a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> bool {
    let e0 = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
    let e1 = (c[0] - b[0]) * (py - b[1]) - (c[1] - b[1]) * (px - b[0]);
    let e2 = (a[0] - c[0]) * (py - c[1]) - (a[1] - c[1]) * (px - c[0]);
    (e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0) || (e0 <= 0.0 && e1 <= 0.0 && e2 <= 0.0)
}

fn closest_point_on_segment_xy(px: f32, py: f32, a: [f32; 3], b: [f32; 3]) -> (f32, [f32; 2]) {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 1e-12 {
        (((px - a[0]) * dx + (py - a[1]) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cx = a[0] + dx * t;
    let cy = a[1] + dy * t;
    let rx = px - cx;
    let ry = py - cy;
    (rx * rx + ry * ry, [cx, cy])
}

fn mark_triangle_cells(
    road: &mut [bool],
    n: usize,
    origin_x: f32,
    origin_y: f32,
    cell: f32,
    t: &RoadBakeTri,
) {
    let min_x = t.a[0].min(t.b[0]).min(t.c[0]);
    let max_x = t.a[0].max(t.b[0]).max(t.c[0]);
    let min_y = t.a[1].min(t.b[1]).min(t.c[1]);
    let max_y = t.a[1].max(t.b[1]).max(t.c[1]);
    let x0 = (((min_x - origin_x) / cell).floor() as i64).max(0) as usize;
    let x1 = (((max_x - origin_x) / cell).ceil() as i64).clamp(0, n as i64) as usize;
    let y0 = (((min_y - origin_y) / cell).floor() as i64).max(0) as usize;
    let y1 = (((max_y - origin_y) / cell).ceil() as i64).clamp(0, n as i64) as usize;
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let a = [t.a[0], t.a[1]];
    let mut b = [t.b[0], t.b[1]];
    let mut c = [t.c[0], t.c[1]];
    if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0.0 {
        std::mem::swap(&mut b, &mut c);
    }
    for cy in y0..y1 {
        let wy = origin_y + (cy as f32 + 0.5) * cell;
        for cx in x0..x1 {
            let wx = origin_x + (cx as f32 + 0.5) * cell;
            let e0 = (b[0] - a[0]) * (wy - a[1]) - (b[1] - a[1]) * (wx - a[0]);
            let e1 = (c[0] - b[0]) * (wy - b[1]) - (c[1] - b[1]) * (wx - b[0]);
            let e2 = (a[0] - c[0]) * (wy - c[1]) - (a[1] - c[1]) * (wx - c[0]);
            if e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0 {
                road[cy * n + cx] = true;
            }
        }
    }
}

fn edt_1d(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = -INF_DIST;
    z[1] = INF_DIST;
    for q in 1..n {
        let mut s;
        loop {
            let p = v[k];
            let denom = 2.0 * (q as f32 - p as f32);
            s = ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / denom;
            if s <= z[k] && k > 0 {
                k -= 1;
            } else {
                break;
            }
        }
        if s <= z[k] {
            // Only possible when k == 0 and the new parabola dominates everywhere.
            v[0] = q;
            z[0] = -INF_DIST;
            z[1] = INF_DIST;
            continue;
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = INF_DIST;
    }
    let mut kk = 0usize;
    for (q, out_q) in d.iter_mut().enumerate().take(n) {
        while z[kk + 1] < q as f32 {
            kk += 1;
        }
        let p = v[kk];
        let dq = q as f32 - p as f32;
        *out_q = dq * dq + f[p];
    }
}

fn sample_grid(
    grid: &[f32],
    n: usize,
    origin_x: f32,
    origin_y: f32,
    cell: f32,
    x: f32,
    y: f32,
) -> f32 {
    let fx = ((x - origin_x) / cell - 0.5).clamp(0.0, (n - 1) as f32);
    let fy = ((y - origin_y) / cell - 0.5).clamp(0.0, (n - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(n - 1);
    let y1 = (y0 + 1).min(n - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let g00 = grid[y0 * n + x0];
    let g10 = grid[y0 * n + x1];
    let g01 = grid[y1 * n + x0];
    let g11 = grid[y1 * n + x1];
    let top = g00 + (g10 - g00) * tx;
    let bot = g01 + (g11 - g01) * tx;
    top + (bot - top) * ty
}

/// Mip LOD for a road texture sampled at `px_per_m` output pixels per meter. Biased 0.5 levels
/// toward sharper mips (~2.3x oversampled) so 32 px/m tiles keep crisp legacy asphalt grain
/// without aliasing into speckle noise.
fn road_texture_lod(tex: &RoadTexture, uv_per_m: f32, px_per_m: f32) -> f32 {
    let texels_per_pixel = tex.width as f32 * uv_per_m / px_per_m.max(1e-3);
    (texels_per_pixel.max(1.0).log2() - 0.5).max(0.0)
}

fn sample_texture_mip(tex: &RoadTexture, u: f32, v: f32, lod: f32, out: &mut [f32; 4]) {
    let (w, h, rgba) = tex.mip_level(lod);
    let x = u * w as f32 - 0.5;
    let y = v * h as f32 - 0.5;
    let x0f = x.floor();
    let y0f = y.floor();
    let tx = x - x0f;
    let ty = y - y0f;
    let ix0 = (x0f as i64).rem_euclid(w as i64) as usize;
    let iy0 = (y0f as i64).rem_euclid(h as i64) as usize;
    let ix1 = (ix0 + 1) % w;
    let iy1 = (iy0 + 1) % h;
    let p00 = (iy0 * w + ix0) * 4;
    let p10 = (iy0 * w + ix1) * 4;
    let p01 = (iy1 * w + ix0) * 4;
    let p11 = (iy1 * w + ix1) * 4;
    for c in 0..4 {
        let c00 = f32::from(rgba[p00 + c]);
        let c10 = f32::from(rgba[p10 + c]);
        let c01 = f32::from(rgba[p01 + c]);
        let c11 = f32::from(rgba[p11 + c]);
        let top = c00 + (c10 - c00) * tx;
        let bot = c01 + (c11 - c01) * tx;
        out[c] = top + (bot - top) * ty;
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn hash2(ix: i32, iy: i32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x27D4_EB2D) ^ (iy as u32).wrapping_mul(0x1656_67B1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn value_noise(x: f32, y: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let v00 = hash2(ix, iy);
    let v10 = hash2(ix + 1, iy);
    let v01 = hash2(ix, iy + 1);
    let v11 = hash2(ix + 1, iy + 1);
    let top = v00 + (v10 - v00) * ux;
    let bot = v01 + (v11 - v01) * ux;
    top + (bot - top) * uy
}

/// Smooth deterministic world-space fBm in `[-1, 1]` used to make the outer road fringe organic.
fn road_fbm(x: f32, y: f32) -> f32 {
    let n1 = value_noise(x / 4.5, y / 4.5) * 2.0 - 1.0;
    let n2 = value_noise(x / 2.1 + 17.3, y / 2.1 - 9.1) * 2.0 - 1.0;
    n1 * 0.65 + n2 * 0.35
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_tex(rgb: [u8; 3]) -> RoadTexture {
        RoadTexture::from_rgba(1, 1, vec![rgb[0], rgb[1], rgb[2], 255])
    }

    fn simple_scene(tris: Vec<RoadBakeTri>, tyre_marks: bool) -> RoadBakeScene {
        let mut grid: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (idx, t) in tris.iter().enumerate() {
            let min_x = t.a[0].min(t.b[0]).min(t.c[0]);
            let max_x = t.a[0].max(t.b[0]).max(t.c[0]);
            let min_y = t.a[1].min(t.b[1]).min(t.c[1]);
            let max_y = t.a[1].max(t.b[1]).max(t.c[1]);
            for cy in (min_y / ROAD_GRID_CELL_M).floor() as i32
                ..=(max_y / ROAD_GRID_CELL_M).floor() as i32
            {
                for cx in (min_x / ROAD_GRID_CELL_M).floor() as i32
                    ..=(max_x / ROAD_GRID_CELL_M).floor() as i32
                {
                    grid.entry((cx, cy)).or_default().push(idx as u32);
                }
            }
        }
        RoadBakeScene {
            tris,
            grid,
            section1_tris: Vec::new(),
            section1_outer_drape: Vec::new(),
            section1_orig_z: Vec::new(),
            section1_orig_nrm: Vec::new(),
            section1_grid: HashMap::new(),
            section0_shoulder_tris: Vec::new(),
            section0_shoulder_grid: HashMap::new(),
            buried_tunnel_tris: Vec::new(),
            diffuse_textures: vec![flat_tex([30, 30, 30])],
            normal_textures: vec![flat_tex([128, 128, 255])],
            tire_textures: Vec::new(),
            overlay_diffuse_scales: Vec::new(),
            overlay_diffuse_interior_luma: Vec::new(),
            terrain_mean_linear_rgb: None,
            dominant_road_diffuse: None,
            dominant_road_normal: None,
            road_diffuse_variants: Vec::new(),
            road_normal_variants: Vec::new(),
            road_variant_uris: Vec::new(),
            road_variant_classes: Vec::new(),
            road_variant_ior_uris: Vec::new(),
            road_variant_tire_uris: Vec::new(),
            road_variant_tire_textures: Vec::new(),
            planar_intersection_slot: None,
            planar_uv_tile_m: [0.0, 0.0],
            surface_class: RoadSurfaceClass::Tarmac,
            route: Vec::new(),
            route_s: Vec::new(),
            tyre_marks,
        }
    }

    fn tri(a: [f32; 3], b: [f32; 3], c: [f32; 3], alpha: [f32; 3]) -> RoadBakeTri {
        RoadBakeTri {
            a,
            b,
            c,
            uva: [0.0, 0.0],
            uvb: [1.0, 0.0],
            uvc: [0.0, 1.0],
            alpha,
            diffuse: 0,
            normal: 0,
            world_uv_tile_m: 0.0,
            uv_per_m: FALLBACK_ROAD_UV_PER_M,
        }
    }

    fn road_quad(x0: f32, x1: f32, y0: f32, y1: f32, alpha: [f32; 3]) -> Vec<RoadBakeTri> {
        vec![
            tri([x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], alpha),
            tri([x0, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0], alpha),
        ]
    }

    fn pixel_luma(albedo: &[u8], dim: usize, wx: f32, wy: f32) -> f32 {
        let px = (((wx - 64.0) * dim as f32 / 128.0).floor() as usize).min(dim - 1);
        let py = (((wy - 64.0) * dim as f32 / 128.0).floor() as usize).min(dim - 1);
        let o = (py * dim + px) * 4;
        0.2126 * f32::from(albedo[o])
            + 0.7152 * f32::from(albedo[o + 1])
            + 0.0722 * f32::from(albedo[o + 2])
    }

    #[test]
    fn union_mask_keeps_internal_junctions_solid_and_feathers_outer_border_smoothly() {
        // Two adjoining road slabs sharing the x = 66.0 seam, spanning x in [64, 68], y in [64, 84].
        let mut tris = road_quad(64.0, 66.0, 64.0, 84.0, [1.0; 3]);
        tris.extend(road_quad(66.0, 68.0, 64.0, 84.0, [1.0; 3]));
        let scene = simple_scene(tris, false);
        let dim = 1024usize;
        let mut albedo = vec![200u8; dim * dim * 4];
        for px in albedo.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        let mut normal = vec![255u8; (dim / 2) * (dim / 2) * 4];
        for px in normal.as_chunks_mut::<4>().0 {
            px[0] = 128;
            px[1] = 128;
            px[2] = 255;
            px[3] = 255;
        }
        scene.apply_tile_overlay(
            [64.0, 64.0, 128.0],
            dim as u32,
            (dim / 2) as u32,
            &mut albedo,
            &mut normal,
        );

        // Internal seam x = 66.0 stays 100% solid asphalt even with zero-fringe vcol.
        let seam = pixel_luma(&albedo, dim, 66.0, 74.0);
        let center = pixel_luma(&albedo, dim, 66.5, 74.0);
        assert!(
            (seam - 30.0).abs() < 2.0 && (center - 30.0).abs() < 2.0,
            "internal road junction must stay solid asphalt: seam={seam}, center={center}"
        );

        // Outer border x = 64.0 uses crisp tarmac fringe (0.30 m, noise 0.02 m).
        let tarmac_samples: Vec<f32> = [0.05, 0.15, 0.25, 0.40, 0.60]
            .iter()
            .map(|&d| pixel_luma(&albedo, dim, 64.0 + d, 74.0))
            .collect();
        assert!(
            tarmac_samples[0] > 140.0,
            "tarmac outer border must start near terrain color, got {tarmac_samples:?}"
        );
        assert!(
            tarmac_samples[3] < 32.0 && tarmac_samples[4] < 32.0,
            "tarmac must reach solid asphalt by 0.40 m (0.30 m fringe), got {tarmac_samples:?}"
        );
        assert!(
            tarmac_samples.windows(2).all(|w| w[1] <= w[0] + 1.0),
            "tarmac fringe must be monotonic, got {tarmac_samples:?}"
        );
    }

    #[test]
    fn vcol_alpha_fades_outer_border_but_never_opens_internal_road_seams() {
        // Same geometry twice: uniform vcol=1.0 vs WRCG-style edge alpha 0.38 / center 1.0.
        let make = |edge_alpha: f32| {
            let mut tris = vec![
                tri(
                    [64.0, 64.0, 0.0],
                    [66.0, 64.0, 0.0],
                    [66.0, 84.0, 0.0],
                    [edge_alpha, edge_alpha, 1.0],
                ),
                tri(
                    [64.0, 64.0, 0.0],
                    [66.0, 84.0, 0.0],
                    [64.0, 84.0, 0.0],
                    [edge_alpha, 1.0, edge_alpha],
                ),
                tri(
                    [66.0, 64.0, 0.0],
                    [68.0, 64.0, 0.0],
                    [68.0, 84.0, 0.0],
                    [1.0, edge_alpha, edge_alpha],
                ),
                tri(
                    [66.0, 64.0, 0.0],
                    [68.0, 84.0, 0.0],
                    [66.0, 84.0, 0.0],
                    [1.0, edge_alpha, edge_alpha],
                ),
            ];
            let scene = simple_scene(std::mem::take(&mut tris), false);
            let dim = 1024usize;
            let mut albedo = vec![200u8; dim * dim * 4];
            for px in albedo.as_chunks_mut::<4>().0 {
                px[3] = 255;
            }
            let mut normal = vec![255u8; (dim / 2) * (dim / 2) * 4];
            for px in normal.as_chunks_mut::<4>().0 {
                px[0] = 128;
                px[1] = 128;
                px[2] = 255;
                px[3] = 255;
            }
            scene.apply_tile_overlay(
                [64.0, 64.0, 128.0],
                dim as u32,
                (dim / 2) as u32,
                &mut albedo,
                &mut normal,
            );
            (
                pixel_luma(&albedo, dim, 64.15, 74.0),
                pixel_luma(&albedo, dim, 66.5, 74.0),
            )
        };
        let (outer_full, seam_full) = make(1.0);
        let (outer_faded, seam_faded) = make(0.38);
        assert!(
            outer_faded > outer_full + 5.0,
            "low vcol.A road edge must feather further into terrain: full={outer_full}, faded={outer_faded}"
        );
        assert!(
            (seam_faded - 30.0).abs() < 2.0,
            "internal junction must stay solid regardless of vcol.A: seam={seam_faded}"
        );
        assert!((seam_full - seam_faded).abs() < 1.0);
    }

    #[test]
    fn planar_uv_fallback_samples_crossing_triangles_without_uvs() {
        let mut t = tri(
            [64.0, 64.0, 0.0],
            [80.0, 64.0, 0.0],
            [80.0, 80.0, 0.0],
            [1.0; 3],
        );
        t.world_uv_tile_m = PLANAR_ROAD_UV_TILE_M;
        t.uv_per_m = 1.0 / PLANAR_ROAD_UV_TILE_M;
        t.uva = [0.0, 0.0];
        t.uvb = [0.0, 0.0];
        t.uvc = [0.0, 0.0];
        let mut scene = simple_scene(vec![t], false);
        // Horizontal black -> white gradient proves world-space planar UVs (not constant 0 UV).
        scene.diffuse_textures[0] =
            RoadTexture::from_rgba(2, 1, vec![0, 0, 0, 255, 255, 255, 255, 255]);
        let dim = 128usize;
        let mut albedo = vec![200u8; dim * dim * 4];
        for px in albedo.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        let mut normal = vec![255u8; (dim / 2) * (dim / 2) * 4];
        for px in normal.as_chunks_mut::<4>().0 {
            px[0] = 128;
            px[1] = 128;
            px[2] = 255;
            px[3] = 255;
        }
        scene.apply_tile_overlay([64.0, 64.0, 128.0], 128, 64, &mut albedo, &mut normal);
        let left = pixel_luma(&albedo, dim, 72.0, 70.0);
        let right = pixel_luma(&albedo, dim, 74.0, 70.0);
        assert!(
            left < 199.0 && right < 199.0,
            "crossing triangle interior must be road, got {left}/{right}"
        );
        assert!(
            (right - left).abs() > 15.0,
            "planar 4 m world UVs must vary across the triangle, got {left}/{right}"
        );
    }

    #[test]
    fn tyre_marks_darken_subtle_twin_wheel_tracks_along_route() {
        let scene = RoadBakeScene {
            tris: road_quad(60.0, 76.0, 60.0, 76.0, [1.0; 3]),
            grid: {
                let mut g = HashMap::new();
                for cy in 15..=19 {
                    for cx in 15..=19 {
                        g.insert((cx, cy), vec![0u32, 1]);
                    }
                }
                g
            },
            diffuse_textures: vec![flat_tex([100, 100, 100])],
            normal_textures: vec![flat_tex([128, 128, 255])],
            tire_textures: Vec::new(),
            overlay_diffuse_scales: Vec::new(),
            overlay_diffuse_interior_luma: Vec::new(),
            terrain_mean_linear_rgb: None,
            section1_tris: Vec::new(),
            section1_outer_drape: Vec::new(),
            section1_orig_z: Vec::new(),
            section1_orig_nrm: Vec::new(),
            section1_grid: HashMap::new(),
            section0_shoulder_tris: Vec::new(),
            section0_shoulder_grid: HashMap::new(),
            buried_tunnel_tris: Vec::new(),
            dominant_road_diffuse: None,
            dominant_road_normal: None,
            road_diffuse_variants: Vec::new(),
            road_normal_variants: Vec::new(),
            road_variant_uris: Vec::new(),
            road_variant_classes: Vec::new(),
            road_variant_ior_uris: Vec::new(),
            road_variant_tire_uris: Vec::new(),
            road_variant_tire_textures: Vec::new(),
            planar_intersection_slot: None,
            planar_uv_tile_m: [0.0, 0.0],
            surface_class: RoadSurfaceClass::Tarmac,
            route: vec![[64.0, 66.0], [64.0, 68.0], [64.0, 70.0]],
            route_s: vec![0.0, 2.0, 4.0],
            tyre_marks: true,
        };
        let dim = 512usize;
        let mut albedo = vec![200u8; dim * dim * 4];
        for px in albedo.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        let mut normal = vec![255u8; (dim / 2) * (dim / 2) * 4];
        for px in normal.as_chunks_mut::<4>().0 {
            px[0] = 128;
            px[1] = 128;
            px[2] = 255;
            px[3] = 255;
        }
        scene.apply_tile_overlay(
            [64.0, 64.0, 128.0],
            dim as u32,
            (dim / 2) as u32,
            &mut albedo,
            &mut normal,
        );
        let wheel = pixel_luma(&albedo, dim, 64.8, 66.0) / 100.0;
        assert!(
            (0.85..=0.90).contains(&wheel),
            "wheel track must darken road by ~0.85-0.90, got {wheel}"
        );
        let center = pixel_luma(&albedo, dim, 64.0, 66.0) / 100.0;
        assert!(
            center > 0.95,
            "route centerline between wheel tracks must stay undarkened, got {center}"
        );
    }

    #[test]
    fn cw_wound_triangle_keeps_exact_uv_interpolation() {
        // CW-wound triangle in plan (area2 < 0) so `RasterTri::new` swaps `b`/`c`:
        // a=(0.5,0.5), b=(0.5,7.5), c=(7.5,0.5) maps uv=(0,0), (0,1), (1,0) onto x/y.
        let mut t = tri([0.5, 0.5, 0.0], [0.5, 7.5, 0.0], [7.5, 0.5, 0.0], [1.0; 3]);
        t.uva = [0.0, 0.0];
        t.uvb = [0.0, 1.0];
        t.uvc = [1.0, 0.0];
        t.uv_per_m = FALLBACK_ROAD_UV_PER_M;
        let mut scene = simple_scene(vec![t], false);
        // R encodes u, G encodes v (256x256 ramp).
        let mut ramp = vec![0u8; 256 * 256 * 4];
        for y in 0..256usize {
            for x in 0..256usize {
                let o = (y * 256 + x) * 4;
                ramp[o] = x as u8;
                ramp[o + 1] = y as u8;
                ramp[o + 2] = 0;
                ramp[o + 3] = 255;
            }
        }
        scene.diffuse_textures[0] = RoadTexture::from_rgba(256, 256, ramp);
        let dim = 256usize;
        let mut albedo = vec![200u8; dim * dim * 4];
        for px in albedo.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        let mut normal = vec![255u8; (dim / 2) * (dim / 2) * 4];
        for px in normal.as_chunks_mut::<4>().0 {
            px[0] = 128;
            px[1] = 128;
            px[2] = 255;
            px[3] = 255;
        }
        scene.apply_tile_overlay(
            [0.0, 0.0, 8.0],
            dim as u32,
            (dim / 2) as u32,
            &mut albedo,
            &mut normal,
        );

        let sample_rgb = |wx: f32, wy: f32| -> [u8; 3] {
            let px = ((wx * 32.0).floor() as usize).min(dim - 1);
            let py = ((wy * 32.0).floor() as usize).min(dim - 1);
            let o = (py * dim + px) * 4;
            [albedo[o], albedo[o + 1], albedo[o + 2]]
        };
        // Near b (weight b = 0.5): expected uv = (0.25, 0.5) -> G >> R.
        let near_b = sample_rgb(2.25, 4.0);
        assert!(
            near_b[1] > near_b[0] + 40 && near_b[0] < 90,
            "CW triangle vertex b must sample uv (0.25, 0.5), got {near_b:?}"
        );
        // Near c (weight c = 0.5): expected uv = (0.5, 0.25) -> R >> G.
        let near_c = sample_rgb(4.0, 2.25);
        assert!(
            near_c[0] > near_c[1] + 40 && near_c[1] < 90,
            "CW triangle vertex c must sample uv (0.5, 0.25), got {near_c:?}"
        );
    }

    #[test]
    fn road_texture_mip_chain_downsample_halves_density() {
        let tex = RoadTexture::from_rgba(
            2,
            2,
            vec![
                0, 0, 0, 255, 200, 200, 200, 255, 100, 100, 100, 255, 255, 255, 255, 255,
            ],
        );
        assert_eq!(tex.levels.len(), 2);
        let (w1, h1, rgba1) = tex.mip_level(1.0);
        assert_eq!((w1, h1), (1, 1));
        // Box average of 0, 200, 100, 255 -> ~139.
        assert!((f32::from(rgba1[0]) - 138.75).abs() <= 1.0);
    }

    #[test]
    fn stage_road_texture_selection_prefers_dominant_road_space_textures() {
        let make_mat = |road_diff: &str, road_nrm: &str, world_diff: &str, world_nrm: &str| {
            let mut props = BTreeMap::new();
            props.insert(
                "MaterialMap1".to_string(),
                wrcg_formats::prm::PrmMatValue::Str(road_diff.to_string()),
            );
            props.insert(
                "NormalMap1".to_string(),
                wrcg_formats::prm::PrmMatValue::Str(road_nrm.to_string()),
            );
            props.insert(
                "MaterialWorldMap".to_string(),
                wrcg_formats::prm::PrmMatValue::Str(world_diff.to_string()),
            );
            props.insert(
                "NormalWorldMap".to_string(),
                wrcg_formats::prm::PrmMatValue::Str(world_nrm.to_string()),
            );
            props.insert(
                "Tiling".to_string(),
                wrcg_formats::prm::PrmMatValue::F32(0.1),
            );
            wrcg_formats::prm::PrmMaterial {
                shader: "DATA:/ENGINE/MATERIALS/PROCEDURALROAD.PMA".to_string(),
                flags: 0,
                properties: props,
            }
        };
        let make_asset = |mats: Vec<wrcg_formats::prm::PrmMaterial>| ExtractedPrmAsset {
            virtual_path: "COMMON/LEVELS/TEST/ROADBUILDSTEP/ROAD_01.1.PRM".to_string(),
            kind: PrmSourceKind::Road,
            node_id: None,
            materials: Vec::new(),
            prm: wrcg_formats::prm::PrmFile {
                materials: mats,
                sections: Vec::new(),
                phys_meshes: Vec::new(),
            },
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
        };
        let assets = vec![make_asset(vec![
            make_mat(
                "DATA:/RS_ASPHALT_A_DIFF.PTX",
                "DATA:/RS_ASPHALT_A_NRM.PTX",
                "DATA:/WS_TARMAC_DIFF.PTX",
                "DATA:/WS_TARMAC_NRM.PTX",
            ),
            make_mat(
                "DATA:/RS_ASPHALT_A_DIFF.PTX",
                "DATA:/RS_ASPHALT_A_NRM.PTX",
                "DATA:/WS_TARMAC_DIFF.PTX",
                "DATA:/WS_TARMAC_NRM.PTX",
            ),
            make_mat(
                "DATA:/RS_ASPHALT_B_DIFF.PTX",
                "DATA:/RS_ASPHALT_B_NRM.PTX",
                "DATA:/WS_TARMAC_DIFF.PTX",
                "DATA:/WS_TARMAC_NRM.PTX",
            ),
        ])];
        let picked = select_stage_road_textures(&assets);
        assert_eq!(
            picked.road_diffuse.as_deref(),
            Some("DATA:/RS_ASPHALT_A_DIFF.PTX")
        );
        assert_eq!(
            picked.road_normal.as_deref(),
            Some("DATA:/RS_ASPHALT_A_NRM.PTX")
        );
        assert_eq!(
            picked.world_diffuse.as_deref(),
            Some("DATA:/WS_TARMAC_DIFF.PTX")
        );
        assert_eq!(
            picked.world_normal.as_deref(),
            Some("DATA:/WS_TARMAC_NRM.PTX")
        );
        let mat = &assets[0].prm.materials[0];
        assert!((material_world_tile_m(Some(mat)) - 10.0).abs() < 1e-4);
        assert!((material_world_tile_m(None) - DEFAULT_WORLD_ROAD_TILE_M).abs() < 1e-4);
    }

    #[test]
    fn elevated_road_height_split_separates_bridges_from_ground_roads() {
        assert!(is_ground_level_road_height(10.0, 10.0));
        assert!(is_ground_level_road_height(12.5, 10.0));
        assert!(!is_elevated_road_height(12.5, 10.0));
        assert!(is_elevated_road_height(12.51, 10.0));
        assert!(!is_ground_level_road_height(12.6, 10.0));
        assert!(
            is_ground_level_road_height(9.5, 10.0),
            "recessed road cuts below terrain must stay ground-level"
        );
        assert!(
            is_ground_level_road_height(8.0, 10.0),
            "2 m recessed road cuts must stay ground-level"
        );
        assert!(!is_elevated_road_height(9.5, 10.0));
        assert!(!is_ground_level_road_height(5.0, 10.0));
        assert!(
            !is_ground_level_road_height(6.5, 10.0),
            "tunnel floors > 3 m below terrain must not be baked onto terrain above them"
        );
        assert!(
            !is_elevated_road_height(5.0, 10.0),
            "buried tunnel floors are skipped, not emitted as elevated actors"
        );
    }

    fn flat_test_terrain() -> ExtractedTerrain {
        ExtractedTerrain {
            level: "TEST".to_string(),
            pws_path: String::new(),
            origin_xy_m: [-16.0, -16.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 17,
            height_2m_height: 17,
            heights_2m: vec![10.0; 17 * 17],
            positions: vec![
                [-16.0, -16.0, 10.0],
                [16.0, -16.0, 10.0],
                [16.0, 16.0, 10.0],
                [-16.0, 16.0, 10.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            tri_layers: vec![0, 0],
            mesh_window_m: [-16.0, -16.0, 32.0],
            mesh_cell_m: 32.0,
            decoded_tile_count: 0,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
        }
    }

    fn synthetic_road_quads_asset() -> ExtractedPrmAsset {
        use wrcg_formats::prm::{
            PrmFile, PrmLod, PrmMatValue, PrmMaterial, PrmSection, PrmSubmesh,
        };

        let mut props = BTreeMap::new();
        props.insert(
            "MaterialMap1".to_string(),
            PrmMatValue::Str(
                "DATA:/GRAPH/ROADS_PROCEDURAL/ASPHALT/TEXTURES/RS_ASPHALT_PANZERPLATTE_01_01_DIFF.PTX"
                    .to_string(),
            ),
        );
        props.insert(
            "NormalMap1".to_string(),
            PrmMatValue::Str(
                "DATA:/GRAPH/ROADS_PROCEDURAL/ASPHALT/TEXTURES/RS_ASPHALT_PANZERPLATTE_01_01_NRM.PTX"
                    .to_string(),
            ),
        );
        props.insert(
            "MaterialWorldMap".to_string(),
            PrmMatValue::Str(
                "DATA:/GRAPH/ROADS_PROCEDURAL/ASPHALT/TEXTURES/WS_ASPHALT_PANZERPLATTE_01_DIFF.PTX"
                    .to_string(),
            ),
        );
        let mat = PrmMaterial {
            shader: "DATA:/ENGINE/MATERIALS/PROCEDURALROAD.PMA".to_string(),
            flags: 0,
            properties: props,
        };
        // Four 4 m x 4 m road quads: recessed cut (9.2), ground (10.0), bridge (13.0), tunnel (6.0).
        let mut positions = Vec::new();
        let mut uv_raw = Vec::new();
        let mut indices = Vec::new();
        for (qi, z) in [9.2f32, 10.0, 13.0, 6.0].into_iter().enumerate() {
            let base_x = qi as f32 * 5.0;
            let off = positions.len() as u32;
            for &(dx, dy) in &[(0.0f32, 0.0f32), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)] {
                positions.push([base_x + dx, dy, z]);
            }
            for &(u, v) in &[(0i16, 0i16), (4096, 0), (4096, 4096), (0, 4096)] {
                uv_raw.push([u, v, 0, 0]);
            }
            indices.extend_from_slice(&[off, off + 1, off + 2, off, off + 2, off + 3]);
        }
        let sub = PrmSubmesh {
            geom_index: 0,
            material_index: 0,
            positions,
            normals: Vec::new(),
            uv_raw,
            tangents_raw: Vec::new(),
            colors_raw: Vec::new(),
            wet_raw: Vec::new(),
            indices,
        };
        ExtractedPrmAsset {
            virtual_path: "COMMON/LEVELS/TEST/ROADBUILDSTEP/ROAD_01.1.PRM".to_string(),
            kind: PrmSourceKind::Road,
            node_id: None,
            materials: Vec::new(),
            prm: PrmFile {
                materials: vec![mat],
                sections: vec![PrmSection {
                    transform: Mat4::IDENTITY,
                    lods: vec![PrmLod {
                        lod_index: 0,
                        submeshes: vec![sub],
                    }],
                }],
                phys_meshes: Vec::new(),
            },
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
        }
    }

    #[test]
    fn ground_overlay_bakes_recessed_cuts_and_drops_bridges_and_tunnels() {
        let terrain = flat_test_terrain();
        let sampler = TerrainSurfaceSampler::build(
            &terrain.positions,
            &terrain.triangles,
            &terrain.tri_layers,
        );
        let assets = vec![synthetic_road_quads_asset()];
        let route: Vec<RoutePoint> = Vec::new();
        let conformer = crate::pipeline_pkg::build_prm_junction_conformer(&assets, &route);
        let fs = WrcgFs::new(
            std::path::PathBuf::from("__missing_install__"),
            std::path::PathBuf::from("__missing_cache__"),
        );
        let scene = RoadBakeScene::build(&RoadBakeSceneInput {
            prm_assets: &assets,
            route: &route,
            terrain: &terrain,
            raw_terrain_sampler: &sampler,
            wrcg_fs: &fs,
            conformer: &conformer,
            road_albedo: 1.0,
            tyre_marks: false,
        });
        assert_eq!(
            scene.tris.len(),
            4,
            "expected 2 ground + 2 recessed-cut triangles (bridge & tunnel dropped)"
        );
        let tris = scene.ground_world_tris();
        let mut ground = 0usize;
        let mut recessed = 0usize;
        for (a, _, _) in &tris {
            if (a[2] - 10.0).abs() < 1e-4 {
                ground += 1;
            } else if (a[2] - 9.2).abs() < 1e-4 {
                recessed += 1;
            } else {
                panic!("unexpected ground road triangle elevation {}", a[2]);
            }
        }
        assert_eq!((ground, recessed), (2, 2));
    }

    fn synthetic_grid_road_asset(cols: usize, rows: usize, x_step: f32) -> ExtractedPrmAsset {
        use wrcg_formats::prm::{
            PrmFile, PrmLod, PrmMatValue, PrmMaterial, PrmSection, PrmSubmesh,
        };

        let mut props = BTreeMap::new();
        props.insert(
            "MaterialMap1".to_string(),
            PrmMatValue::Str(
                "DATA:/GRAPH/ROADS_PROCEDURAL/ASPHALT/TEXTURES/RS_ASPHALT_PANZERPLATTE_01_02_DIFF.PTX"
                    .to_string(),
            ),
        );
        let mat = PrmMaterial {
            shader: "DATA:/ENGINE/MATERIALS/PROCEDURALROAD.PMA".to_string(),
            flags: 0,
            properties: props,
        };
        let mut positions = Vec::with_capacity(cols * rows);
        let mut uv_raw = Vec::with_capacity(cols * rows);
        let mut indices = Vec::with_capacity((cols - 1) * (rows - 1) * 6);
        for r in 0..rows {
            let y = r as f32 * 2.0;
            let v = (r as f32 * 0.25 * 4096.0).round() as i16;
            for c in 0..cols {
                let x = c as f32 * x_step;
                let u = ((c as f32 / (cols - 1) as f32) * 4096.0).round() as i16;
                positions.push([x, y, 10.0]);
                uv_raw.push([u, v, 0, 0]);
            }
        }
        for r in 0..rows - 1 {
            for c in 0..cols - 1 {
                let a = (r * cols + c) as u32;
                let b = a + 1;
                let d = ((r + 1) * cols + c) as u32;
                let e = d + 1;
                indices.extend_from_slice(&[a, b, e, a, e, d]);
            }
        }
        let sub = PrmSubmesh {
            geom_index: 0,
            material_index: 0,
            positions,
            normals: Vec::new(),
            uv_raw,
            tangents_raw: Vec::new(),
            colors_raw: Vec::new(),
            wet_raw: Vec::new(),
            indices,
        };
        ExtractedPrmAsset {
            virtual_path: "COMMON/LEVELS/TEST/ROADBUILDSTEP/ROAD_03.1.PRM".to_string(),
            kind: PrmSourceKind::Road,
            node_id: None,
            materials: Vec::new(),
            prm: PrmFile {
                materials: vec![mat],
                sections: vec![PrmSection {
                    transform: Mat4::IDENTITY,
                    lods: vec![PrmLod {
                        lod_index: 0,
                        submeshes: vec![sub],
                    }],
                }],
                phys_meshes: Vec::new(),
            },
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
        }
    }

    #[test]
    fn lateral_trim_drops_only_outer_columns_and_preserves_transverse_rows_and_narrow_roads() {
        let mut terrain = flat_test_terrain();
        terrain.positions = vec![
            [-16.0, -16.0, 10.0],
            [32.0, -16.0, 10.0],
            [32.0, 32.0, 10.0],
            [-16.0, 32.0, 10.0],
        ];
        let sampler = TerrainSurfaceSampler::build(
            &terrain.positions,
            &terrain.triangles,
            &terrain.tri_layers,
        );
        let route: Vec<RoutePoint> = Vec::new();
        let fs = WrcgFs::new(
            std::path::PathBuf::from("__missing_install__"),
            std::path::PathBuf::from("__missing_cache__"),
        );

        for (cols, expected_quad_cols) in [(9usize, 6usize), (11, 8), (3, 2)] {
            let rows = 5usize;
            let assets = vec![synthetic_grid_road_asset(cols, rows, 1.0)];
            let conformer = crate::pipeline_pkg::build_prm_junction_conformer(&assets, &route);
            let scene = RoadBakeScene::build(&RoadBakeSceneInput {
                prm_assets: &assets,
                route: &route,
                terrain: &terrain,
                raw_terrain_sampler: &sampler,
                wrcg_fs: &fs,
                conformer: &conformer,
                road_albedo: 1.0,
                tyre_marks: false,
            });
            let total_tris = (cols - 1) * (rows - 1) * 2;
            let expected_kept = expected_quad_cols * (rows - 1) * 2;
            assert_eq!(scene.tris.len(), total_tris, "bake overlay keeps full grid");
            assert_eq!(
                scene.section1_tris.len(),
                expected_kept,
                "cols={cols}: expected {expected_kept} kept Section 1 tris"
            );
            // Zero transverse row drops: both y=0 and y=(rows-1)*2 boundaries stay intact.
            let min_y = scene
                .section1_tris
                .iter()
                .flat_map(|t| t.pos.iter().map(|p| p[1]))
                .fold(f32::INFINITY, f32::min);
            let max_y = scene
                .section1_tris
                .iter()
                .flat_map(|t| t.pos.iter().map(|p| p[1]))
                .fold(f32::NEG_INFINITY, f32::max);
            assert!((min_y - 0.0).abs() < 1e-4);
            assert!((max_y - (rows - 1) as f32 * 2.0).abs() < 1e-4);
            if cols >= 4 {
                let min_x = scene
                    .section1_tris
                    .iter()
                    .flat_map(|t| t.pos.iter().map(|p| p[0]))
                    .fold(f32::INFINITY, f32::min);
                let max_x = scene
                    .section1_tris
                    .iter()
                    .flat_map(|t| t.pos.iter().map(|p| p[0]))
                    .fold(f32::NEG_INFINITY, f32::max);
                assert!((min_x - 1.0).abs() < 1e-4, "cols={cols} min_x={min_x}");
                assert!(
                    (max_x - (cols - 2) as f32).abs() < 1e-4,
                    "cols={cols} max_x={max_x}"
                );
            }
        }
    }

    #[test]
    fn section1_tile_clipping_interpolates_z_nrm_and_uv_inside_tile_bounds() {
        let mut scene = RoadBakeScene::default();
        let tri = Section1RoadTri {
            pos: [[0.0, 0.0, 10.0], [10.0, 0.0, 20.0], [0.0, 10.0, 10.0]],
            nrm: [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
            uv0: [[0.0, 0.0], [1.0, 100.0], [0.0, 0.0]],
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot: 0,
        };
        scene.section1_tris.push(tri);
        scene.section1_grid = build_section1_grid(&scene.section1_tris);

        let clipped = scene.clipped_section1_tris_for_tile([2.0, 0.0, 4.0]);
        assert!(!clipped.is_empty());
        let mut area_sum = 0.0f32;
        for t in &clipped {
            for k in 0..3 {
                let p = t.pos[k];
                let uv = t.uv0[k];
                assert!(
                    (2.0 - 1e-4..=6.0 + 1e-4).contains(&p[0])
                        && (0.0 - 1e-4..=4.0 + 1e-4).contains(&p[1]),
                    "clipped vertex outside tile: {p:?}"
                );
                assert!(
                    (p[2] - (10.0 + p[0])).abs() < 1e-3,
                    "Z interpolation mismatch at {p:?}"
                );
                assert!(
                    (uv[0] - p[0] * 0.1).abs() < 1e-3 && (uv[1] - p[0] * 10.0).abs() < 1e-2,
                    "UV0 interpolation mismatch at {p:?}: {uv:?}"
                );
            }
            let a = Vec3::from_array(t.pos[0]);
            let b = Vec3::from_array(t.pos[1]);
            let c = Vec3::from_array(t.pos[2]);
            let cz = (b - a).cross(c - a).z;
            assert!(cz > 0.0, "clipped WRCG tri must remain CCW +Z, got {cz}");
            area_sum += cz * 0.5;
        }
        // Analytical area of triangle (0,0)-(10,0)-(0,10) clipped to x in [2,6], y in [0,4]:
        // width 4, left height 4 (x=2, y<=4), right height 4 (x=6, y<=4 -> clipped at x+y=10):
        // full rectangle 4*4 = 16.
        assert!(
            (area_sum - 16.0).abs() < 1e-3,
            "expected area 16.0, got {area_sum}"
        );
    }

    #[test]
    fn visual_section0_recesses_under_kept_section1_but_stays_flush_on_dropped_shoulder() {
        // C=9 road with 1.0 m wide columns covering x in [0, 8], y in [0, 8]:
        // dropped outer columns cover x in [0, 1] and [7, 8]; kept Section 1 covers x in [1, 7].
        let assets = vec![synthetic_grid_road_asset(9, 5, 1.0)];
        let mut terrain = flat_test_terrain();
        terrain.positions = vec![
            [-2.0, 0.0, 10.02],
            [0.2, 0.0, 10.02],
            [0.2, 8.0, 10.02],
            [-2.0, 8.0, 10.02],
            [4.0, 4.0, 10.02],
            [4.0, 0.0, 10.02],
            [4.0, 8.0, 10.02],
            [1.0, 4.0, 10.02],
            [7.0, 4.0, 10.02],
        ];
        terrain.triangles = vec![[0, 1, 2], [0, 2, 3]];
        terrain.tri_layers = vec![0, 0];
        let sampler = TerrainSurfaceSampler::build(
            &terrain.positions,
            &terrain.triangles,
            &terrain.tri_layers,
        );
        let route: Vec<RoutePoint> = Vec::new();
        let conformer = crate::pipeline_pkg::build_prm_junction_conformer(&assets, &route);
        let fs = WrcgFs::new(
            std::path::PathBuf::from("__missing_install__"),
            std::path::PathBuf::from("__missing_cache__"),
        );
        let scene = RoadBakeScene::build(&RoadBakeSceneInput {
            prm_assets: &assets,
            route: &route,
            terrain: &terrain,
            raw_terrain_sampler: &sampler,
            wrcg_fs: &fs,
            conformer: &conformer,
            road_albedo: 1.0,
            tyre_marks: false,
        });
        let full_tris = scene.ground_world_tris();
        let sec1_tris = scene.section1_world_tris();
        let mut conformed = terrain.positions.clone();
        crate::terrain::conform_terrain_to_roads(&mut conformed, &full_tris);
        let sec1_sc = crate::terrain::RoadShoulderConformer::build(&sec1_tris);
        let vis_pos = sec1_sc.build_collision_terrain_positions(
            &conformed,
            &terrain.triangles,
            &terrain.tri_layers,
        );
        let full_sc = crate::terrain::RoadShoulderConformer::build(&full_tris);
        let col_pos = full_sc.build_collision_terrain_positions(
            &conformed,
            &terrain.triangles,
            &terrain.tri_layers,
        );

        // Vertex 1 (x = 0.2 m): inside dropped outer `.PRM` shoulder (0.8 m outside kept Sec 1).
        // Visual Section 0 stays exact 0.0 cm flush; BakedData collision is recessed -3.0 cm!
        assert!((vis_pos[1][2] - 10.0).abs() < 1e-5, "got {}", vis_pos[1][2]);
        assert!(
            col_pos[1][2] <= 10.0 - 0.025 + 1e-5,
            "collision must recess under dropped shoulder, got {}",
            col_pos[1][2]
        );
        // Vertex 4 (x = 4.0 m): inside kept Section 1 -> visual Section 0 recessed <= z_prm - 2.5 cm.
        assert!(
            vis_pos[4][2] <= 10.0 - 0.025 + 1e-5,
            "visual Sec 0 under kept Sec 1 must recess, got {}",
            vis_pos[4][2]
        );
    }

    fn synthetic_two_submesh_road_asset(
        cols: usize,
        rows: usize,
        x_step: f32,
        virtual_path: &str,
        split_outer: bool,
    ) -> ExtractedPrmAsset {
        use wrcg_formats::prm::{
            PrmFile, PrmLod, PrmMatValue, PrmMaterial, PrmSection, PrmSubmesh,
        };

        let make_mat = || {
            let mut props = BTreeMap::new();
            props.insert(
                "MaterialMap1".to_string(),
                PrmMatValue::Str(
                    "DATA:/GRAPH/ROADS_PROCEDURAL/ASPHALT/TEXTURES/RS_TEST_DIFF.PTX".to_string(),
                ),
            );
            PrmMaterial {
                shader: "DATA:/ENGINE/MATERIALS/PROCEDURALROAD.PMA".to_string(),
                flags: 0,
                properties: props,
            }
        };
        let mut positions = Vec::with_capacity(cols * rows);
        let mut uv_raw = Vec::with_capacity(cols * rows);
        for r in 0..rows {
            let y = r as f32 * 2.0;
            let v = (r as f32 * 0.25 * 4096.0).round() as i16;
            for c in 0..cols {
                let x = c as f32 * x_step;
                let u = ((c as f32 / (cols - 1) as f32) * 4096.0).round() as i16;
                positions.push([x, y, 10.0]);
                uv_raw.push([u, v, 0, 0]);
            }
        }
        let mut inner_idx = Vec::new();
        let mut outer_idx = Vec::new();
        for r in 0..rows - 1 {
            for c in 0..cols - 1 {
                let a = (r * cols + c) as u32;
                let b = a + 1;
                let d = ((r + 1) * cols + c) as u32;
                let e = d + 1;
                let target = if split_outer && (c == 0 || c == cols - 2) {
                    &mut outer_idx
                } else {
                    &mut inner_idx
                };
                target.extend_from_slice(&[a, b, e, a, e, d]);
            }
        }
        let make_sub = |material_index: u32, indices: Vec<u32>| PrmSubmesh {
            geom_index: material_index,
            material_index,
            positions: positions.clone(),
            normals: Vec::new(),
            uv_raw: uv_raw.clone(),
            tangents_raw: Vec::new(),
            colors_raw: Vec::new(),
            wet_raw: Vec::new(),
            indices,
        };
        let (materials, submeshes) = if split_outer {
            (
                vec![make_mat(), make_mat()],
                vec![make_sub(0, inner_idx), make_sub(1, outer_idx)],
            )
        } else {
            (vec![make_mat()], vec![make_sub(0, inner_idx)])
        };
        ExtractedPrmAsset {
            virtual_path: virtual_path.to_string(),
            kind: PrmSourceKind::Road,
            node_id: None,
            materials: Vec::new(),
            prm: PrmFile {
                materials,
                sections: vec![PrmSection {
                    transform: Mat4::IDENTITY,
                    lods: vec![PrmLod {
                        lod_index: 0,
                        submeshes,
                    }],
                }],
                phys_meshes: Vec::new(),
            },
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
        }
    }

    #[test]
    fn multi_submesh_road_trims_outer_submesh_to_section0_shoulder_and_keeps_narrow_strips() {
        let mut terrain = flat_test_terrain();
        terrain.positions = vec![
            [-16.0, -16.0, 10.0],
            [32.0, -16.0, 10.0],
            [32.0, 32.0, 10.0],
            [-16.0, 32.0, 10.0],
        ];
        let sampler = TerrainSurfaceSampler::build(
            &terrain.positions,
            &terrain.triangles,
            &terrain.tri_layers,
        );
        let route: Vec<RoutePoint> = Vec::new();
        let fs = WrcgFs::new(
            std::path::PathBuf::from("__missing_install__"),
            std::path::PathBuf::from("__missing_cache__"),
        );
        let rows = 5usize;

        for (cols, x_step, split_outer, exp_sec1_quads, exp_sh_quads) in [
            (9usize, 1.0f32, true, 6usize, 2usize),
            (11, 0.34, true, 8, 2),
            (3, 1.0, false, 2, 0),
            (3, 1.0, true, 2, 0),
        ] {
            let assets = vec![synthetic_two_submesh_road_asset(
                cols,
                rows,
                x_step,
                "COMMON/LEVELS/TEST/ROADBUILDSTEP/ROAD_03.1.PRM",
                split_outer,
            )];
            let conformer = crate::pipeline_pkg::build_prm_junction_conformer(&assets, &route);
            let scene = RoadBakeScene::build(&RoadBakeSceneInput {
                prm_assets: &assets,
                route: &route,
                terrain: &terrain,
                raw_terrain_sampler: &sampler,
                wrcg_fs: &fs,
                conformer: &conformer,
                road_albedo: 1.0,
                tyre_marks: false,
            });
            assert_eq!(
                scene.section1_tris.len(),
                exp_sec1_quads * (rows - 1) * 2,
                "cols={cols} split={split_outer} sec1 count mismatch"
            );
            assert_eq!(
                scene.section0_shoulder_tris.len(),
                exp_sh_quads * (rows - 1) * 2,
                "cols={cols} split={split_outer} shoulder count mismatch"
            );
            if exp_sh_quads > 0 {
                let min_u = scene
                    .section1_tris
                    .iter()
                    .flat_map(|t| t.uv0.iter().map(|uv| uv[0]))
                    .fold(f32::INFINITY, f32::min);
                let max_u = scene
                    .section1_tris
                    .iter()
                    .flat_map(|t| t.uv0.iter().map(|uv| uv[0]))
                    .fold(f32::NEG_INFINITY, f32::max);
                let exp_min_u = 1.0 / (cols - 1) as f32;
                let exp_max_u = (cols - 2) as f32 / (cols - 1) as f32;
                assert!(
                    (min_u - exp_min_u).abs() < 1e-3 && (max_u - exp_max_u).abs() < 1e-3,
                    "cols={cols}: expected trimmed U=[{exp_min_u}, {exp_max_u}], got [{min_u}, {max_u}]"
                );
                let clipped = scene.clipped_section0_shoulder_tris_for_tile([0.0, 0.0, 4.0]);
                assert!(!clipped.is_empty());
                assert!(clipped.iter().all(|t| {
                    t.pos
                        .iter()
                        .all(|p| p[0] >= -1e-4 && p[0] <= 4.0001 && p[1] >= -1e-4 && p[1] <= 4.0001)
                }));
            }
        }
    }

    #[test]
    fn narrow_dropped_shoulder_keeps_dark_road_collar_and_feathers_to_outer_edge() {
        // Off-grid outer edge c0=64.125 (worst-case 0.25 m mask phase), 0.34 m dropped shoulder
        // ending at trimmed Section 1 edge c1=64.465, with WRCG-style vcol.A=0.41 at c0 and 1.0 at c1.
        let c0 = 64.125f32;
        let c1 = 64.465f32;
        let c7 = 70.465f32;
        let c8 = 70.805f32;
        let mut tris = Vec::new();
        tris.extend(road_quad(c0, c1, 64.0, 84.0, [0.41, 1.0, 1.0]));
        tris[1].alpha = [0.41, 1.0, 0.41];
        tris.extend(road_quad(c1, c7, 64.0, 84.0, [1.0, 1.0, 1.0]));
        tris.extend(road_quad(c7, c8, 64.0, 84.0, [1.0, 0.41, 0.41]));
        tris[5].alpha = [1.0, 0.41, 1.0];

        let sec1 = vec![
            Section1RoadTri {
                pos: [[c1, 64.0, 0.0], [c7, 64.0, 0.0], [c7, 84.0, 0.0]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.05, 0.0], [0.95, 0.0], [0.95, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.5; 3],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[c1, 64.0, 0.0], [c7, 84.0, 0.0], [c1, 84.0, 0.0]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.05, 0.0], [0.95, 1.0], [0.05, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.5; 3],
                material_slot: 0,
            },
        ];
        let mut scene = simple_scene(tris, false);
        scene.diffuse_textures[0] = flat_tex([46, 46, 46]);
        scene.section1_grid = build_section1_grid(&sec1);
        scene.section1_tris = sec1;

        let dim = 4096usize;
        let mut albedo = vec![200u8; dim * dim * 4];
        for px in albedo.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        let mut normal = vec![255u8; 2048 * 2048 * 4];
        for px in normal.as_chunks_mut::<4>().0 {
            px[0] = 128;
            px[1] = 128;
            px[2] = 255;
            px[3] = 255;
        }
        scene.apply_tile_overlay(
            [64.0, 64.0, 128.0],
            dim as u32,
            2048,
            &mut albedo,
            &mut normal,
        );

        let alpha_at = |wx: f32| -> f32 {
            let luma = pixel_luma(&albedo, dim, wx, 74.0);
            let base_lin = srgb_to_linear(200.0 / 255.0);
            let road_lin = srgb_to_linear(46.0 / 255.0);
            let out_lin = srgb_to_linear(luma / 255.0);
            ((base_lin - out_lin) / (base_lin - road_lin)).clamp(0.0, 1.0)
        };
        let a_005 = alpha_at(c1 - 0.05);
        let a_008 = alpha_at(c1 - 0.08);
        let a_020 = alpha_at(c1 - 0.20);
        let a_edge = alpha_at(c0 + 0.015);
        let a_out = alpha_at(c0 - 0.015);
        assert!(
            a_005 >= 0.95 && a_008 >= 0.95,
            "collar outside trimmed Sec 1 must stay full dark road alpha >= 0.95: d+0.05={a_005:.3}, d+0.08={a_008:.3}"
        );
        assert!(
            (0.15..0.85).contains(&a_020),
            "mid-shoulder must blend smoothly between road and terrain: d+0.20={a_020:.3}"
        );
        assert!(
            a_edge <= 0.05 && a_out <= 0.001,
            "outer .PRM edge c0 must feather cleanly to 0.0: inside_c0={a_edge:.3}, outside_c0={a_out:.3}"
        );
        assert!(
            a_005 >= a_020 && a_020 >= a_edge && a_edge >= a_out,
            "shoulder fade must be monotonic: [{a_005:.3}, {a_020:.3}, {a_edge:.3}, {a_out:.3}]"
        );
    }

    #[test]
    fn section0_shoulder_snaps_c0_to_visual_terrain_and_keeps_c1_welded() {
        // Sloped visual base terrain sagging 4 cm below z_prm = 10.0 along the outer edge c0 (x = 0.0).
        // Within the 6 cm downward-drop cap, c0 snaps exact 0.0 cm onto z_grid_bary and nrm_grid_bary.
        let pos = vec![
            [-2.0, 0.0, 9.76],
            [2.0, 0.0, 10.16],
            [2.0, 4.0, 10.16],
            [-2.0, 4.0, 9.76],
        ];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        let layers = vec![0u8; 2];
        let visual_sampler = TerrainSurfaceSampler::build(&pos, &tris, &layers);
        let (z_c0_expected, nrm_c0_expected) =
            visual_sampler.sample_z_and_normal(0.0, 2.0).unwrap();
        assert!((z_c0_expected - 9.96).abs() < 1e-4);

        let prm_nrm = [0.0, 0.0, 1.0];
        let shoulder = vec![
            Section1RoadTri {
                pos: [[1.0, 1.0, 10.0], [0.0, 1.0, 10.0], [0.0, 3.0, 10.0]],
                nrm: [prm_nrm; 3],
                uv0: [[0.2, 0.0], [0.0, 0.0], [0.0, 1.0]],
                outer_weight: [0.0, 1.0, 1.0],
                edge_u: [0.5; 3],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[1.0, 1.0, 10.0], [0.0, 3.0, 10.0], [1.0, 3.0, 10.0]],
                nrm: [prm_nrm; 3],
                uv0: [[0.2, 0.0], [0.0, 1.0], [0.2, 1.0]],
                outer_weight: [0.0, 1.0, 0.0],
                edge_u: [0.5; 3],
                material_slot: 0,
            },
        ];
        let conformed = conform_shoulder_tris_to_terrain(&shoulder, &visual_sampler);
        assert_eq!(conformed.len(), 6);

        let mut c1_checked = 0usize;
        let mut c0_checked = 0usize;
        for tri in &conformed {
            for k in 0..3 {
                let p = tri.pos[k];
                let n = Vec3::from_array(tri.nrm[k]);
                if tri.outer_weight[k] < 1e-6 {
                    assert!(
                        (p[2] - 10.0).abs() < 1e-6,
                        "c1 inner vertex must stay welded at z_prm=10.0, got {p:?}"
                    );
                    let ang = n
                        .dot(Vec3::from_array(prm_nrm))
                        .clamp(-1.0, 1.0)
                        .acos()
                        .to_degrees();
                    assert!(ang < 0.01, "c1 normal must stay nrm_prm, got {ang} deg");
                    c1_checked += 1;
                } else if (tri.outer_weight[k] - 1.0).abs() < 1e-6 {
                    let (zg, ng) = visual_sampler.sample_z_and_normal(p[0], p[1]).unwrap();
                    assert!(
                        (p[2] - zg).abs() < 1e-4,
                        "c0 outer vertex must snap to z_grid_bary ({zg}), got {}",
                        p[2]
                    );
                    let expected_nrm = (Vec3::from_array(prm_nrm)
                        * (1.0 - SHOULDER_OUTER_NORMAL_BLEND_MAX)
                        + Vec3::from_array(ng) * SHOULDER_OUTER_NORMAL_BLEND_MAX)
                        .normalize_or(Vec3::Z);
                    let ang = n.dot(expected_nrm).clamp(-1.0, 1.0).acos().to_degrees();
                    assert!(
                        ang < 0.1,
                        "c0 normal must blend softly toward nrm_grid_bary, got {ang} deg"
                    );
                    c0_checked += 1;
                }
            }
        }
        assert!(c1_checked > 0 && c0_checked > 0);
        // Verify nrm_c0_expected actually differs from flat prm_nrm (non-vacuous normal test).
        assert!(
            Vec3::from_array(nrm_c0_expected)
                .dot(Vec3::from_array(prm_nrm))
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees()
                > 4.0
        );
    }

    #[test]
    fn section0_shoulder_softens_steep_embankment_outer_normal_without_kink() {
        // Climbing ~31 deg embankment outside x = 0.0 (separate vertices at the crease so the
        // embankment face keeps its true ~31 deg vertex normal) while road edge c1 sits flat at
        // z = 10.0.
        let pos = vec![
            [-2.0, 0.0, 11.2],
            [0.0, 0.0, 10.0],
            [-2.0, 4.0, 11.2],
            [0.0, 4.0, 10.0],
            [0.0, 0.0, 10.0],
            [2.0, 0.0, 10.0],
            [0.0, 4.0, 10.0],
            [2.0, 4.0, 10.0],
        ];
        let tris = vec![[0, 1, 3], [0, 3, 2], [4, 5, 7], [4, 7, 6]];
        let visual_sampler = TerrainSurfaceSampler::build(&pos, &tris, &[0u8; 4]);
        let prm_nrm = [0.0, 0.0, 1.0];
        let (_, embankment_nrm) = visual_sampler.sample_z_and_normal(-0.25, 2.0).unwrap();
        let terrain_tilt_deg = Vec3::from_array(embankment_nrm)
            .dot(Vec3::from_array(prm_nrm))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        assert!(terrain_tilt_deg > 28.0);

        let shoulder = vec![Section1RoadTri {
            pos: [[0.25, 1.0, 10.0], [-0.25, 1.0, 10.0], [-0.25, 3.0, 10.0]],
            nrm: [prm_nrm; 3],
            uv0: [[0.5, 0.0], [0.0, 0.0], [0.0, 1.0]],
            outer_weight: [0.0, 1.0, 1.0],
            edge_u: [0.5; 3],
            material_slot: 0,
        }];
        let conformed = conform_shoulder_tris_to_terrain(&shoulder, &visual_sampler);
        let mut checked_outer = 0usize;
        for tri in &conformed {
            for k in 0..3 {
                let n = Vec3::from_array(tri.nrm[k]);
                let tilt_deg = n
                    .dot(Vec3::from_array(prm_nrm))
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees();
                if tri.outer_weight[k] < 1e-6 {
                    assert!(
                        tilt_deg < 0.01,
                        "c1 inner normal must stay flat: {tilt_deg}"
                    );
                    assert!((tri.pos[k][2] - 10.0).abs() < 1e-6);
                } else if (tri.outer_weight[k] - 1.0).abs() < 1e-6 {
                    let (zg, _) = visual_sampler
                        .sample_z_and_normal(tri.pos[k][0], tri.pos[k][1])
                        .unwrap();
                    assert!((tri.pos[k][2] - zg).abs() < 1e-4);
                    assert!(
                        tilt_deg > terrain_tilt_deg * 0.35 && tilt_deg < terrain_tilt_deg * 0.55,
                        "c0 outer normal must soften (~48%) instead of snapping {terrain_tilt_deg:.1} deg, got {tilt_deg:.1} deg"
                    );
                    checked_outer += 1;
                }
            }
        }
        assert!(checked_outer > 0);
    }

    #[test]
    fn section0_shoulder_clamps_downward_drop_over_buried_terrain() {
        // 0.30 m outer shoulder strip (x=0.30 inner c1 -> x=0.00 outer c0) over terrain buried
        // -1.5 m below z_prm = 10.0: downward drop clamps to SHOULDER_MAX_DOWNWARD_DROP_M (0.45 m).
        let pos = vec![
            [-1.0, 0.0, 8.5],
            [1.0, 0.0, 8.5],
            [1.0, 4.0, 8.5],
            [-1.0, 4.0, 8.5],
        ];
        let visual_sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2], [0, 2, 3]], &[0, 0]);
        let prm_nrm = [0.0, 0.0, 1.0];
        let shoulder = vec![
            Section1RoadTri {
                pos: [[0.30, 1.0, 10.0], [0.0, 1.0, 10.0], [0.0, 3.0, 10.0]],
                nrm: [prm_nrm; 3],
                uv0: [[0.30, 0.0], [0.0, 0.0], [0.0, 1.0]],
                outer_weight: [0.0, 1.0, 1.0],
                edge_u: [0.5; 3],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[0.30, 1.0, 10.0], [0.0, 3.0, 10.0], [0.30, 3.0, 10.0]],
                nrm: [prm_nrm; 3],
                uv0: [[0.30, 0.0], [0.0, 1.0], [0.30, 1.0]],
                outer_weight: [0.0, 1.0, 0.0],
                edge_u: [0.5; 3],
                material_slot: 0,
            },
        ];
        let conformed = conform_shoulder_tris_to_terrain(&shoulder, &visual_sampler);
        assert_eq!(conformed.len(), 6);
        for tri in &conformed {
            let e1 = Vec3::from_array(tri.pos[1]) - Vec3::from_array(tri.pos[0]);
            let e2 = Vec3::from_array(tri.pos[2]) - Vec3::from_array(tri.pos[0]);
            let fnrm = e1.cross(e2).normalize_or_zero();
            assert!(
                fnrm.z.abs() > 0.45,
                "0.30 m shoulder strip folded too steeply: face_nrm={fnrm:?}, tri={:?}",
                tri.pos
            );
            for k in 0..3 {
                assert!(
                    tri.pos[k][2] >= 10.0 - SHOULDER_MAX_DOWNWARD_DROP_M - 1e-5
                        && tri.pos[k][2] <= 10.0 + 1e-5,
                    "shoulder vert dropped outside 0.45 m bevel: {:?}",
                    tri.pos[k]
                );
                assert!(
                    tri.nrm[k][2].abs() > 0.45,
                    "shoulder vertex normal tilted vertical: {:?}",
                    tri.nrm[k]
                );
            }
        }
    }

    #[test]
    fn section0_shoulder_closes_18cm_pocket_flush_and_preserves_gravel_chroma() {
        let pos = vec![
            [-1.0, 0.0, 9.82],
            [1.0, 0.0, 9.82],
            [1.0, 4.0, 9.82],
            [-1.0, 4.0, 9.82],
        ];
        let visual_sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2], [0, 2, 3]], &[0, 0]);
        let shoulder = vec![Section1RoadTri {
            pos: [[1.0, 1.0, 10.0], [0.0, 1.0, 10.0], [0.0, 3.0, 10.0]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
            outer_weight: [0.0, 1.0, 1.0],
            edge_u: [0.5; 3],
            material_slot: 0,
        }];
        let conformed = conform_shoulder_tris_to_terrain(&shoulder, &visual_sampler);
        let outer_min_z = conformed
            .iter()
            .flat_map(|t| {
                (0..3)
                    .filter(|&k| t.outer_weight[k] >= 0.99)
                    .map(|k| t.pos[k][2])
            })
            .fold(f32::INFINITY, f32::min);
        assert!(
            (outer_min_z - 9.82).abs() < 1e-5,
            "0.18 m sunken pocket must drop flush (> 0.06 m old clamp), got {outer_min_z}"
        );
        assert!((GRAVEL_ROAD_CHROMA_HARMONIZE_STRENGTH - 0.00).abs() < 1e-6);
        assert!((TERRAIN_GLOBAL_COLOR_INTENSITY - 1.00).abs() < 1e-6);
        assert!((ROAD_GRAVEL_OVERLAY_FRINGE_M - 2.00).abs() < 1e-6);
    }

    #[test]
    fn section0_shoulder_convex_crest_never_dips_and_has_zero_t_junctions() {
        // Convex ridge along x = 0.5 peaking +4 cm above the c1 (x=1, z=10) to c0 (x=0, z=10) chord.
        let pos = vec![
            [0.0, 0.0, 10.0],
            [0.5, 0.0, 10.04],
            [1.0, 0.0, 10.0],
            [0.0, 2.0, 10.0],
            [0.5, 2.0, 10.04],
            [1.0, 2.0, 10.0],
        ];
        let tris = vec![[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]];
        let layers = vec![0u8; 4];
        let visual_sampler = TerrainSurfaceSampler::build(&pos, &tris, &layers);
        let shoulder = vec![
            Section1RoadTri {
                pos: [[1.0, 0.0, 10.0], [0.0, 0.0, 10.0], [0.0, 2.0, 10.0]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
                outer_weight: [0.0, 1.0, 1.0],
                edge_u: [0.5; 3],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[1.0, 0.0, 10.0], [0.0, 2.0, 10.0], [1.0, 2.0, 10.0]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                outer_weight: [0.0, 1.0, 0.0],
                edge_u: [0.5; 3],
                material_slot: 0,
            },
        ];
        let conformed = conform_shoulder_tris_to_terrain(&shoulder, &visual_sampler);
        assert_eq!(conformed.len(), 6);

        // Every split midpoint vertex (outer_weight == 0.5) must clear the convex crest by +5 mm.
        let mut mid_positions = Vec::new();
        for tri in &conformed {
            for k in 0..3 {
                if (tri.outer_weight[k] - 0.5).abs() < 1e-4 {
                    let p = tri.pos[k];
                    let zg = visual_sampler.sample_z(p[0], p[1]).unwrap();
                    assert!(
                        p[2] >= zg + 0.0049,
                        "midpoint {p:?} dipped below convex crest z_grid={zg}"
                    );
                    mid_positions.push(p);
                }
            }
            let cx = (tri.pos[0][0] + tri.pos[1][0] + tri.pos[2][0]) / 3.0;
            let cy = (tri.pos[0][1] + tri.pos[1][1] + tri.pos[2][1]) / 3.0;
            let cz = (tri.pos[0][2] + tri.pos[1][2] + tri.pos[2][2]) / 3.0;
            let zg = visual_sampler.sample_z(cx, cy).unwrap();
            assert!(
                cz >= zg - 1e-4,
                "sub-triangle centroid ({cx}, {cy}, {cz}) dipped below z_grid={zg}"
            );
        }
        // Shared diagonal midpoint (0.5, 1.0) appears symmetrically in all 4 incident sub-tris.
        let diag_matches = mid_positions
            .iter()
            .filter(|p| (p[0] - 0.5).abs() < 1e-5 && (p[1] - 1.0).abs() < 1e-5)
            .collect::<Vec<_>>();
        assert_eq!(diag_matches.len(), 4);
        assert!(diag_matches.windows(2).all(|w| {
            (w[0][0] - w[1][0]).abs() < 1e-6
                && (w[0][1] - w[1][1]).abs() < 1e-6
                && (w[0][2] - w[1][2]).abs() < 1e-6
        }));
    }

    fn road_test_material(road_diff: &str, road_nrm: &str) -> wrcg_formats::prm::PrmMaterial {
        let mut props = BTreeMap::new();
        props.insert(
            "MaterialMap1".to_string(),
            wrcg_formats::prm::PrmMatValue::Str(road_diff.to_string()),
        );
        props.insert(
            "NormalMap1".to_string(),
            wrcg_formats::prm::PrmMatValue::Str(road_nrm.to_string()),
        );
        props.insert(
            "MaterialWorldMap".to_string(),
            wrcg_formats::prm::PrmMatValue::Str("DATA:/WS_ASPHALT_DOT_DIFF.PTX".to_string()),
        );
        wrcg_formats::prm::PrmMaterial {
            shader: "DATA:/ENGINE/MATERIALS/PROCEDURALROAD.PMA".to_string(),
            flags: 0,
            properties: props,
        }
    }

    #[test]
    fn collect_stage_road_texture_variants_ranks_road_space_and_skips_ws_overlays() {
        let assets = vec![ExtractedPrmAsset {
            virtual_path: "COMMON/LEVELS/TEST/ROADBUILDSTEP/ROAD_01.1.PRM".to_string(),
            kind: PrmSourceKind::Road,
            node_id: None,
            materials: Vec::new(),
            prm: wrcg_formats::prm::PrmFile {
                materials: vec![
                    road_test_material(
                        "DATA:/RS_ASPHALT_02_DIFF.PTX",
                        "DATA:/RS_ASPHALT_02_NRM.PTX",
                    ),
                    road_test_material(
                        "DATA:/RS_ASPHALT_01_DIFF.PTX",
                        "DATA:/RS_ASPHALT_01_NRM.PTX",
                    ),
                    road_test_material(
                        "DATA:/RS_ASPHALT_01_DIFF.PTX",
                        "DATA:/RS_ASPHALT_01_NRM.PTX",
                    ),
                    road_test_material(
                        "DATA:/WS_ASPHALT_OVERLAY_DIFF.PTX",
                        "DATA:/WS_ASPHALT_OVERLAY_NRM.PTX",
                    ),
                ],
                sections: Vec::new(),
                phys_meshes: Vec::new(),
            },
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
        }];
        let variants = collect_stage_road_texture_variants(&assets);
        assert_eq!(variants.len(), 2, "WS_* overlay must be excluded");
        assert_eq!(variants[0].diffuse_uri, "DATA:/RS_ASPHALT_01_DIFF.PTX");
        assert_eq!(variants[0].usage_count, 2);
        assert_eq!(
            variants[0].normal_uri.as_deref(),
            Some("DATA:/RS_ASPHALT_01_NRM.PTX")
        );
        assert_eq!(variants[1].diffuse_uri, "DATA:/RS_ASPHALT_02_DIFF.PTX");
        assert_eq!(variants[1].usage_count, 1);
    }

    fn synth_road_pair(w: usize, h: usize, seed: u32) -> (Vec<u8>, Vec<u8>) {
        let mut diff = vec![255u8; w * h * 4];
        let mut nrm = vec![255u8; w * h * 4];
        let tau = std::f32::consts::TAU;
        let phase = (seed as f32) * 1.73;
        for y in 0..h {
            let fy = y as f32 / h as f32;
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let edge_dist = fx.min(1.0 - fx);
                let u_luma = 38.0 + 16.0 * (edge_dist * 4.0).clamp(0.0, 1.0);
                let mid_wave = 10.0 * (tau * (fy + 2.0 * fx) + phase).sin()
                    + 7.0 * (tau * (2.0 * fy - 3.0 * fx) - phase * 0.7).cos();
                let grain = (hash2(x as i32 + seed as i32 * 97, y as i32) * 2.0 - 1.0) * 12.0;
                let val = (u_luma + mid_wave + grain).round().clamp(0.0, 255.0) as u8;
                let o = (y * w + x) * 4;
                diff[o] = val;
                diff[o + 1] = val;
                diff[o + 2] = val;

                let curb_nx = if fx < 0.15 {
                    -0.20 * (1.0 - fx / 0.15)
                } else if fx > 0.85 {
                    0.20 * ((fx - 0.85) / 0.15)
                } else {
                    0.0
                };
                let wave_nx = 0.08 * (tau * (fy + 3.0 * fx) + phase).sin();
                let grain_nx =
                    (hash2(x as i32 + 500 + seed as i32 * 53, y as i32) * 2.0 - 1.0) * 0.30;
                let grain_ny =
                    (hash2(x as i32, y as i32 + 900 + seed as i32 * 71) * 2.0 - 1.0) * 0.30;
                let nx = (curb_nx + wave_nx + grain_nx).clamp(-0.85, 0.85);
                let ny =
                    (0.06 * (tau * (2.0 * fy + fx) + phase).cos() + grain_ny).clamp(-0.85, 0.85);
                let nz = (1.0 - nx * nx - ny * ny).max(0.05).sqrt();
                nrm[o] = ((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                nrm[o + 1] = ((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                nrm[o + 2] = ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        (diff, nrm)
    }

    fn channel_u_profile(rgba: &[u8], w: usize, h: usize, ch: usize) -> Vec<f32> {
        let mut prof = vec![0.0_f32; w];
        for y in 0..h {
            for x in 0..w {
                prof[x] += f32::from(rgba[(y * w + x) * 4 + ch]);
            }
        }
        for v in &mut prof {
            *v /= h as f32;
        }
        prof
    }

    fn residual_band_vars(rgba: &[u8], w: usize, h: usize, ch: usize) -> (f32, f32) {
        let prof = channel_u_profile(rgba, w, h, ch);
        let mut res = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                res[y * w + x] = f32::from(rgba[(y * w + x) * 4 + ch]) - prof[x];
            }
        }
        // Low/mid-band via 16x16 box average (mimicking mip4 at long-straight distance).
        let (bw, bh) = (w / 16, h / 16);
        let mut lp_sum = 0.0_f64;
        let mut lp_sq = 0.0_f64;
        let mut lp_n = 0usize;
        let mut hp_sq = 0.0_f64;
        for by in 0..bh {
            for bx in 0..bw {
                let mut acc = 0.0_f32;
                for dy in 0..16 {
                    for dx in 0..16 {
                        acc += res[(by * 16 + dy) * w + (bx * 16 + dx)];
                    }
                }
                let mean = acc / 256.0;
                lp_sum += f64::from(mean);
                lp_sq += f64::from(mean) * f64::from(mean);
                lp_n += 1;
                for dy in 0..16 {
                    for dx in 0..16 {
                        let hp = res[(by * 16 + dy) * w + (bx * 16 + dx)] - mean;
                        hp_sq += f64::from(hp) * f64::from(hp);
                    }
                }
            }
        }
        let lp_mean = lp_sum / lp_n as f64;
        let lp_var = (lp_sq / lp_n as f64 - lp_mean * lp_mean).max(0.0) as f32;
        let hp_var = (hp_sq / (w * h) as f64) as f32;
        (lp_var, hp_var)
    }

    #[test]
    fn road_detrend_preserves_u_profile_and_pebbles_while_attenuating_mid_band_waves() {
        let (w, h) = (256usize, 256usize);
        let (diff, nrm) = synth_road_pair(w, h, 3);
        let diff_out = detrend_road_diffuse_rgba(w, h, &diff, ROAD_DETREND_SIGMA_PX);
        let nrm_out = detrend_road_normal_rgba(w, h, &nrm, ROAD_DETREND_SIGMA_PX);

        // Exact 1D U-profile (dark edges + crown) preserved within 1 luma level.
        let p_in = channel_u_profile(&diff, w, h, 0);
        let p_out = channel_u_profile(&diff_out, w, h, 0);
        let max_u_err = p_in
            .iter()
            .zip(p_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_u_err < 1.0, "diffuse U-profile drifted by {max_u_err}");

        let (lp_in, hp_in) = residual_band_vars(&diff, w, h, 0);
        let (lp_out, hp_out) = residual_band_vars(&diff_out, w, h, 0);
        assert!(
            lp_out <= lp_in * 0.70,
            "mid-band diffuse wave variance must drop >= 30%: {lp_in:.2} -> {lp_out:.2}"
        );
        assert!(
            hp_out >= hp_in * 0.90,
            "high-freq pebble grain variance must stay >= 90%: {hp_in:.2} -> {hp_out:.2}"
        );

        let np_in = channel_u_profile(&nrm, w, h, 0);
        let np_out = channel_u_profile(&nrm_out, w, h, 0);
        let max_n_err = np_in
            .iter()
            .zip(np_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_n_err < 2.0,
            "normal curb U-profile drifted by {max_n_err}"
        );
        let (nlp_in, nhp_in) = residual_band_vars(&nrm, w, h, 0);
        let (nlp_out, nhp_out) = residual_band_vars(&nrm_out, w, h, 0);
        assert!(
            nlp_out <= nlp_in * 0.70,
            "mid-band normal wave variance must drop >= 30%: {nlp_in:.2} -> {nlp_out:.2}"
        );
        assert!(
            nhp_out >= nhp_in * 0.90,
            "high-freq normal grain variance must stay >= 90%: {nhp_in:.2} -> {nhp_out:.2}"
        );

        for px in nrm_out.as_chunks::<4>().0 {
            let nx = f32::from(px[0]) / 255.0 * 2.0 - 1.0;
            let ny = f32::from(px[1]) / 255.0 * 2.0 - 1.0;
            let nz = f32::from(px[2]) / 255.0 * 2.0 - 1.0;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!(
                (len - 1.0).abs() < 0.03,
                "non-unit detrended normal |n|={len}"
            );
        }
    }

    fn row_step_mae(rgba: &[u8], w: usize, y0: usize, y1: usize) -> f32 {
        let mut sum = 0.0_f64;
        for x in 0..w {
            let a = (y0 * w + x) * 4;
            let b = (y1 * w + x) * 4;
            sum += f64::from((i32::from(rgba[a]) - i32::from(rgba[b])).abs());
        }
        (sum / w as f64) as f32
    }

    fn half_residual_corr(rgba: &[u8], w: usize, h: usize) -> f32 {
        let prof = channel_u_profile(rgba, w, h, 0);
        let half = h / 2;
        let mut sa = 0.0_f64;
        let mut sb = 0.0_f64;
        let mut saa = 0.0_f64;
        let mut sbb = 0.0_f64;
        let mut sab = 0.0_f64;
        let n = (w * half) as f64;
        for y in 0..half {
            for x in 0..w {
                let va = f64::from(f32::from(rgba[(y * w + x) * 4]) - prof[x]);
                let vb = f64::from(f32::from(rgba[((y + half) * w + x) * 4]) - prof[x]);
                sa += va;
                sb += vb;
                saa += va * va;
                sbb += vb * vb;
                sab += va * vb;
            }
        }
        let cov = sab - sa * sb / n;
        let va = (saa - sa * sa / n).max(1e-9);
        let vb = (sbb - sb * sb / n).max(1e-9);
        (cov / (va * vb).sqrt()) as f32
    }

    #[test]
    fn detiled_road_simple_strip_wraps_seamlessly_and_decorrelates_halves() {
        let (w, h) = (256usize, 256usize);
        let (d0, n0) = synth_road_pair(w, h, 1);
        let (d1, n1) = synth_road_pair(w, h, 9);
        let two_variants = [
            RoadSimpleVariantRgba {
                width: w as u32,
                height: h as u32,
                diffuse_rgba: &d0,
                normal_rgba: Some((w as u32, h as u32, &n0)),
            },
            RoadSimpleVariantRgba {
                width: w as u32,
                height: h as u32,
                diffuse_rgba: &d1,
                normal_rgba: Some((w as u32, h as u32, &n1)),
            },
        ];
        for (label, input) in [
            ("two_variants", &two_variants[..]),
            ("single_variant", &two_variants[..1]),
        ] {
            let strip = build_detiled_road_simple_strip(input, w as u32, ROAD_DETREND_SIGMA_PX)
                .expect("strip output");
            assert_eq!((strip.width, strip.height), (w as u32, (h * 2) as u32));
            assert!((strip.v_scale - 0.5).abs() < 1e-6);

            let wrap_mae = row_step_mae(&strip.diffuse_rgba, w, 0, strip.height as usize - 1);
            let interior_mae = row_step_mae(&strip.diffuse_rgba, w, h / 2, h / 2 + 1);
            assert!(
                wrap_mae <= interior_mae * 1.5 + 1.0,
                "{label} V-wrap seam discontinuity: wrap={wrap_mae:.2} interior={interior_mae:.2}"
            );
            let corr = half_residual_corr(&strip.diffuse_rgba, w, strip.height as usize);
            assert!(
                corr.abs() < 0.25,
                "{label} top/bottom halves too correlated: corr={corr:.3}"
            );

            let nrm = strip.normal_rgba.as_ref().expect("normal strip");
            for px in nrm.as_chunks::<4>().0 {
                let nx = f32::from(px[0]) / 255.0 * 2.0 - 1.0;
                let ny = f32::from(px[1]) / 255.0 * 2.0 - 1.0;
                let nz = f32::from(px[2]) / 255.0 * 2.0 - 1.0;
                let len = (nx * nx + ny * ny + nz * nz).sqrt();
                assert!(
                    (len - 1.0).abs() < 0.03,
                    "{label} non-unit strip normal |n|={len}"
                );
            }
        }
    }

    fn synth_road_variant(
        w: usize,
        h: usize,
        seed: u32,
        base_rgb: [f32; 3],
        grain_amp: f32,
        nrm_grain_amp: f32,
    ) -> (Vec<u8>, Vec<u8>) {
        let mut diff = vec![255u8; w * h * 4];
        let mut nrm = vec![255u8; w * h * 4];
        let tau = std::f32::consts::TAU;
        let phase = (seed as f32) * 1.91;
        for y in 0..h {
            let fy = y as f32 / h as f32;
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let edge_dist = fx.min(1.0 - fx);
                let edge_drop = 10.0 * (1.0 - (edge_dist * 4.0).clamp(0.0, 1.0));
                let mid_wave = 5.0 * (tau * (fy + 2.0 * fx) + phase).sin();
                let grain = (hash2(x as i32 + seed as i32 * 97, y as i32) * 2.0 - 1.0) * grain_amp;
                let o = (y * w + x) * 4;
                for c in 0..3 {
                    let val = base_rgb[c] - edge_drop + mid_wave + grain;
                    diff[o + c] = val.round().clamp(0.0, 255.0) as u8;
                }

                let grain_nx = (hash2(x as i32 + 500 + seed as i32 * 53, y as i32) * 2.0 - 1.0)
                    * nrm_grain_amp;
                let grain_ny = (hash2(x as i32, y as i32 + 900 + seed as i32 * 71) * 2.0 - 1.0)
                    * nrm_grain_amp;
                let nx = grain_nx.clamp(-0.85, 0.85);
                let ny = grain_ny.clamp(-0.85, 0.85);
                let nz = (1.0 - nx * nx - ny * ny).max(0.05).sqrt();
                nrm[o] = ((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                nrm[o + 1] = ((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                nrm[o + 2] = ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        (diff, nrm)
    }

    fn row_luma_span(rgba: &[u8], w: usize, h: usize) -> f32 {
        let mut min_l = f32::INFINITY;
        let mut max_l = f32::NEG_INFINITY;
        for y in 0..h {
            let mut sum = 0.0_f64;
            let row = &rgba[y * w * 4..(y + 1) * w * 4];
            for px in row.as_chunks::<4>().0 {
                sum += 0.2126 * f64::from(px[0])
                    + 0.7152 * f64::from(px[1])
                    + 0.0722 * f64::from(px[2]);
            }
            let mean = (sum / w as f64) as f32;
            min_l = min_l.min(mean);
            max_l = max_l.max(mean);
        }
        max_l - min_l
    }

    #[test]
    fn detiled_road_strip_rejects_concrete_and_normal_mismatch_and_prevents_banding() {
        let (w, h) = (512usize, 512usize);
        let (pri_d, pri_n) = synth_road_variant(w, h, 3, [48.0, 48.0, 48.0], 11.0, 0.30);
        let (conc_d, conc_n) = synth_road_variant(w, h, 7, [95.0, 95.0, 95.0], 1.5, 0.04);
        let (sec_d, sec_n) = synth_road_variant(w, h, 19, [56.0, 52.0, 46.0], 11.0, 0.30);
        let (flat_n_d, flat_n_n) = synth_road_variant(w, h, 29, [48.0, 48.0, 48.0], 11.0, 0.05);

        let pri = RoadSimpleVariantRgba {
            width: w as u32,
            height: h as u32,
            diffuse_rgba: &pri_d,
            normal_rgba: Some((w as u32, h as u32, &pri_n)),
        };
        let conc = RoadSimpleVariantRgba {
            width: w as u32,
            height: h as u32,
            diffuse_rgba: &conc_d,
            normal_rgba: Some((w as u32, h as u32, &conc_n)),
        };
        let sec = RoadSimpleVariantRgba {
            width: w as u32,
            height: h as u32,
            diffuse_rgba: &sec_d,
            normal_rgba: Some((w as u32, h as u32, &sec_n)),
        };
        let flat_n = RoadSimpleVariantRgba {
            width: w as u32,
            height: h as u32,
            diffuse_rgba: &flat_n_d,
            normal_rgba: Some((w as u32, h as u32, &flat_n_n)),
        };

        let strip_pri_only =
            build_detiled_road_simple_strip(&[pri], w as u32, ROAD_DETREND_SIGMA_PX)
                .expect("primary strip");
        let strip_pri_conc =
            build_detiled_road_simple_strip(&[pri, conc], w as u32, ROAD_DETREND_SIGMA_PX)
                .expect("concrete filtered strip");
        assert_eq!(
            strip_pri_conc.diffuse_rgba, strip_pri_only.diffuse_rgba,
            "smooth bright concrete slab must be rejected"
        );
        assert_eq!(strip_pri_conc.normal_rgba, strip_pri_only.normal_rgba);

        let strip_pri_flat_n =
            build_detiled_road_simple_strip(&[pri, flat_n], w as u32, ROAD_DETREND_SIGMA_PX)
                .expect("normal mismatch filtered strip");
        assert_eq!(
            strip_pri_flat_n.diffuse_rgba, strip_pri_only.diffuse_rgba,
            "secondary variant with incompatible normal slope RMS must be rejected"
        );

        let strip_with_conc =
            build_detiled_road_simple_strip(&[pri, conc, sec], w as u32, ROAD_DETREND_SIGMA_PX)
                .expect("mixed strip");
        let strip_pri_sec =
            build_detiled_road_simple_strip(&[pri, sec], w as u32, ROAD_DETREND_SIGMA_PX)
                .expect("accepted pair strip");
        assert_eq!(
            strip_with_conc.diffuse_rgba, strip_pri_sec.diffuse_rgba,
            "concrete slab must be rejected without affecting accepted secondary variant"
        );
        assert_eq!(strip_with_conc.normal_rgba, strip_pri_sec.normal_rgba);

        let out_h = strip_with_conc.height as usize;
        let span = row_luma_span(&strip_with_conc.diffuse_rgba, w, out_h);
        assert!(
            span <= 2.5,
            "row-mean luma banding exceeded 2.5 sRGB: span={span:.3}"
        );
        for ch in 0..3 {
            let pri_prof = channel_u_profile(&pri_d, w, h, ch);
            let out_prof = channel_u_profile(&strip_with_conc.diffuse_rgba, w, out_h, ch);
            let max_u_err = pri_prof
                .iter()
                .zip(out_prof.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_u_err < 1.0,
                "channel {ch} U-profile drifted from primary by {max_u_err:.3} sRGB"
            );
        }
        let corr = half_residual_corr(&strip_with_conc.diffuse_rgba, w, out_h);
        assert!(
            corr.abs() < 0.25,
            "top/bottom halves too correlated: corr={corr:.3}"
        );
    }

    #[test]
    fn classify_prm_tri_zones_partitions_ground_bridge_tunnel_with_abutment_coherence() {
        let terrain = flat_test_terrain(); // z = 10.0 everywhere in [-16, 16]^2
        let sampler = TerrainSurfaceSampler::build(
            &terrain.positions,
            &terrain.triangles,
            &terrain.tri_layers,
        );

        let ground = ([-2.0, -2.0, 10.0], [2.0, -2.0, 10.0], [0.0, 2.0, 10.0]);
        let bridge = ([-2.0, -2.0, 13.5], [2.0, -2.0, 13.5], [0.0, 2.0, 13.5]);
        let tunnel = ([-2.0, -2.0, -8.0], [2.0, -2.0, -8.0], [0.0, 2.0, -8.0]);
        assert_eq!(
            classify_prm_tri_zone(ground.0, ground.1, ground.2, &sampler, &terrain),
            PrmTriZone::Ground
        );
        assert_eq!(
            classify_prm_tri_zone(bridge.0, bridge.1, bridge.2, &sampler, &terrain),
            PrmTriZone::ElevatedBridge
        );
        assert_eq!(
            classify_prm_tri_zone(tunnel.0, tunnel.1, tunnel.2, &sampler, &terrain),
            PrmTriZone::BuriedTunnel
        );

        // Bridge span with an abutment triangle at +2.1 m (> 1.8 m hysteresis) and an isolated
        // Ground notch flanked on 2 edges by ElevatedBridge triangles -> promoted coherently!
        let p00 = [0.0, 0.0, 12.6];
        let p10 = [2.0, 0.0, 12.6];
        let p01 = [0.0, 2.0, 12.6];
        let p11 = [2.0, 2.0, 11.4]; // pulls notch centroid dz below 2.5 m
        let p20 = [4.0, 0.0, 12.6];
        let p21 = [4.0, 2.0, 12.6];
        let p02 = [0.0, 4.0, 11.6];
        let tris = [
            (p00, p10, p01),              // core bridge (dz = +2.6)
            (p10, p20, p21),              // core bridge (dz = +2.6)
            (p10, p21, p11), // notch flanked by tri 1 and tri 3 (dz = +2.2 -> hysteresis)
            (p01, p10, p11), // abutment shared with tri 0 & tri 2 (dz = +2.2 -> hysteresis)
            (p01, p11, p02), // ramp drop (dz = +1.87 -> hysteresis)
            (p02, p11, [0.0, 6.0, 10.2]), // far ramp (dz = +1.07 -> stays Ground)
            tunnel,          // separate buried tunnel (-18 m below z=10 terrain)
        ];
        let zones = classify_prm_tri_zones_coherent(&tris, &sampler, &terrain);
        assert_eq!(zones.len(), tris.len());
        assert_eq!(zones[0], PrmTriZone::ElevatedBridge);
        assert_eq!(zones[1], PrmTriZone::ElevatedBridge);
        assert_eq!(zones[2], PrmTriZone::ElevatedBridge);
        assert_eq!(zones[3], PrmTriZone::ElevatedBridge);
        assert_eq!(zones[4], PrmTriZone::ElevatedBridge);
        assert_eq!(zones[5], PrmTriZone::Ground);
        assert_eq!(zones[6], PrmTriZone::BuriedTunnel);
    }

    #[test]
    fn cliffside_overhang_connected_to_ground_lane_stays_ground_while_tall_and_detached_strip() {
        // Terrain shelf at z = 10.0 for x <= 2.0, vertical retaining wall dropping to z = 7.0
        // for x >= 2.2 (outer lane overhang dz ~ 2.78 m), and deep valley z = 4.0 beyond x >= 6.0.
        let terrain = ExtractedTerrain {
            level: "TEST".to_string(),
            pws_path: String::new(),
            origin_xy_m: [0.0, 0.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 8,
            height_2m_height: 8,
            heights_2m: vec![10.0; 64],
            positions: vec![
                [0.0, 0.0, 10.0],
                [2.0, 0.0, 10.0],
                [2.0, 10.0, 10.0],
                [0.0, 10.0, 10.0],
                [2.2, 0.0, 7.2],
                [6.0, 0.0, 7.2],
                [6.0, 10.0, 7.2],
                [2.2, 10.0, 7.2],
                [10.0, 0.0, 4.0],
                [16.0, 0.0, 4.0],
                [16.0, 10.0, 4.0],
                [10.0, 10.0, 4.0],
            ],
            triangles: vec![
                [0, 1, 2],
                [0, 2, 3],
                [4, 5, 6],
                [4, 6, 7],
                [8, 9, 10],
                [8, 10, 11],
            ],
            tri_layers: vec![0; 6],
            mesh_window_m: [0.0, 0.0, 16.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 0,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
        };
        let tris = [
            // 0: inner lane on shelf (dz = 0.0 m <= 1.0 m)
            ([0.2, 2.0, 10.0], [2.0, 2.0, 10.0], [2.0, 6.0, 10.0]),
            // 1: outer overhanging lane sharing edge (2,2)-(2,6) with tri 0 (dz = 2.8 m <= 7.0 m)
            ([2.0, 2.0, 10.0], [5.5, 2.0, 10.0], [2.0, 6.0, 10.0]),
            // 2: adjacent outer lane sharing only vertex (5.5,2) -> NOT touching shelf <= 1.0 m,
            // detached viaduct span (dz = 2.8 m) must stay ElevatedBridge.
            ([5.5, 2.0, 10.0], [5.5, 6.0, 10.0], [3.5, 6.0, 10.0]),
            // 3: full-width 7.5 m bridge span (mc_04 analog: all verts > 1.0 m, cen_dz > 7.0 m)
            // even touching ground vertex -> must stay ElevatedBridge.
            ([10.5, 2.0, 11.5], [14.0, 2.0, 11.5], [10.5, 6.0, 11.5]),
            // 4: half-cut cliffside triangle (p00/p01 dz=0.04 m on shelf, p11 dz=5.5 m over drop)
            // -> must stay Ground (mc_03 P5_M4 analog).
            ([1.8, 2.0, 10.04], [1.8, 6.0, 10.04], [12.0, 4.0, 9.5]),
        ];
        // Add an adjacent ground triangle only at (10.5, 2.0) to check the > 7.0 m cap.
        let mut terrain_with_cap = terrain;
        terrain_with_cap.positions.push([9.0, 0.0, 11.5]);
        terrain_with_cap.positions.push([10.5, 0.0, 11.5]);
        terrain_with_cap.positions.push([10.5, 2.0, 11.5]);
        terrain_with_cap.triangles.push([12, 13, 14]);
        terrain_with_cap.tri_layers.push(0);
        let sampler_cap = TerrainSurfaceSampler::build(
            &terrain_with_cap.positions,
            &terrain_with_cap.triangles,
            &terrain_with_cap.tri_layers,
        );
        let all_tris = [
            tris[0],
            tris[1],
            tris[2],
            tris[3],
            tris[4],
            ([9.0, 0.5, 11.5], [10.4, 0.5, 11.5], [10.5, 2.0, 11.5]),
        ];
        let zones = classify_prm_tri_zones_coherent(&all_tris, &sampler_cap, &terrain_with_cap);
        assert_eq!(zones[0], PrmTriZone::Ground);
        assert_eq!(
            zones[1],
            PrmTriZone::Ground,
            "cliffside overhang connected to ground lane must stay Ground"
        );
        assert_eq!(
            zones[2],
            PrmTriZone::ElevatedBridge,
            "detached bridge span must stay ElevatedBridge"
        );
        assert_eq!(
            zones[3],
            PrmTriZone::ElevatedBridge,
            "7.5 m full-width bridge span / > 7.0 m overhang must stay ElevatedBridge"
        );
        assert_eq!(
            zones[4],
            PrmTriZone::Ground,
            "half-cut cliffside triangle (p00/p01 dz=0.04, p11 dz=5.5) must stay Ground"
        );
        assert_eq!(zones[5], PrmTriZone::Ground);
    }

    #[test]
    fn road_surface_class_splits_tarmac_crisp_vs_gravel_soft_and_preserves_gravel_contrast() {
        assert_eq!(
            RoadSurfaceClass::classify_uri(Some("DATA:/ROADS/RS_ASPHALT_01_DIFF.PTX")),
            RoadSurfaceClass::Tarmac
        );
        assert_eq!(
            RoadSurfaceClass::classify_uri(Some("DATA:/ROADS/RS_GRAVEL_02_DIFF.PTX")),
            RoadSurfaceClass::GravelOrDirt
        );
        assert_eq!(
            RoadSurfaceClass::classify_uri(Some("DATA:/ROADS/RS_SNOW_BLUE_01_DIFF.PTX")),
            RoadSurfaceClass::Snow
        );

        let tarmac_pol = RoadSurfaceClass::Tarmac.verge_policy();
        let gravel_pol = RoadSurfaceClass::GravelOrDirt.verge_policy();
        assert!((tarmac_pol.fringe_m - 0.30).abs() < 1e-5);
        assert!((tarmac_pol.noise_m - 0.02).abs() < 1e-5);
        assert!((tarmac_pol.edge_tint_blend - 0.0).abs() < 1e-5);
        assert!(gravel_pol.fringe_m >= 1.5 && gravel_pol.fringe_m <= 2.0);
        assert!(gravel_pol.detrend_sigma_px.abs() < 1e-6);
        assert!(gravel_pol.edge_tint_blend > 0.0);

        // Verify gravel overlay feathers wider (> 1.0 m) than tarmac (0.30 m) and retains
        // intermediate edge-tinted pixels against orange desert earth.
        let dim = 1024usize;
        let run_overlay = |surface: RoadSurfaceClass| {
            let tris = road_quad(64.0, 72.0, 64.0, 84.0, [1.0; 3]);
            let mut scene = simple_scene(tris, false).with_surface_class(surface);
            scene.diffuse_textures[0] = flat_tex([170, 150, 125]); // pale gravel
            let mut albedo = vec![0u8; dim * dim * 4];
            for px in albedo.as_chunks_mut::<4>().0 {
                px[0] = 175;
                px[1] = 95;
                px[2] = 55;
                px[3] = 255;
            }
            let mut normal = vec![255u8; (dim / 2) * (dim / 2) * 4];
            for px in normal.as_chunks_mut::<4>().0 {
                px[0] = 128;
                px[1] = 128;
                px[2] = 255;
                px[3] = 255;
            }
            scene.apply_tile_overlay(
                [64.0, 64.0, 128.0],
                dim as u32,
                (dim / 2) as u32,
                &mut albedo,
                &mut normal,
            );
            albedo
        };
        let blue_at = |albedo: &[u8], wx: f32| -> u8 {
            let px = (((wx - 64.0) * dim as f32 / 128.0).floor() as usize).min(dim - 1);
            let py = (((74.0 - 64.0) * dim as f32 / 128.0).floor() as usize).min(dim - 1);
            albedo[(py * dim + px) * 4 + 2]
        };
        let tarmac_img = run_overlay(RoadSurfaceClass::Tarmac);
        let gravel_img = run_overlay(RoadSurfaceClass::GravelOrDirt);
        // At 0.80 m inside the road: tarmac is already 100% road (blue=125), gravel is still blending (< 120).
        assert_eq!(blue_at(&tarmac_img, 64.80), 125);
        assert!(
            blue_at(&gravel_img, 64.80) < 115 && blue_at(&gravel_img, 64.80) > 55,
            "gravel must still blend smoothly at 0.80 m, got blue={}",
            blue_at(&gravel_img, 64.80)
        );
        assert_eq!(blue_at(&gravel_img, 66.00), 125);
        assert_eq!(gravel_pol.section1_collar_m, 0.0);

        // Gravel detrending disabled (`sigma_px == 0.0`) leaves raw texture pixels untouched and
        // retains far stronger mid-band contrast than tarmac detrending (`sigma_px == 20.0`).
        let (w, h) = (128usize, 128usize);
        let (gd, gn) = synth_road_pair(w, h, 5);
        assert_eq!(
            detrend_road_diffuse_rgba(w, h, &gd, gravel_pol.detrend_sigma_px),
            gd,
            "gravel detrend sigma=0 must not bleach diffuse pixels"
        );
        let (_, hp_in) = residual_band_vars(&gd, w, h, 0);
        let (lp_in, _) = residual_band_vars(&gd, w, h, 0);
        let gravel_strip = build_detiled_road_simple_strip_for_surface(
            &[RoadSimpleVariantRgba {
                width: w as u32,
                height: h as u32,
                diffuse_rgba: &gd,
                normal_rgba: Some((w as u32, h as u32, &gn)),
            }],
            w as u32,
            RoadSurfaceClass::GravelOrDirt,
        )
        .expect("gravel strip");
        let tarmac_strip = build_detiled_road_simple_strip_for_surface(
            &[RoadSimpleVariantRgba {
                width: w as u32,
                height: h as u32,
                diffuse_rgba: &gd,
                normal_rgba: Some((w as u32, h as u32, &gn)),
            }],
            w as u32,
            RoadSurfaceClass::Tarmac,
        )
        .expect("tarmac strip");
        let (lp_g, hp_g) = residual_band_vars(&gravel_strip.diffuse_rgba[..w * h * 4], w, h, 0);
        let (lp_t, _) = residual_band_vars(&tarmac_strip.diffuse_rgba[..w * h * 4], w, h, 0);
        assert!(
            lp_g > lp_t * 1.15 && hp_g >= hp_in * 0.90 && lp_g >= lp_in * 0.85,
            "gravel strip must retain contrast over tarmac detrending: lp in={lp_in:.2} gravel={lp_g:.2} tarmac={lp_t:.2}, hp in={hp_in:.2} gravel={hp_g:.2}"
        );
    }

    #[test]
    fn gravel_overlay_bounds_bright_edge_pixels_between_road_and_terrain() {
        let dim = 1024usize;
        let mut bright_edge_rgba = vec![0u8; 32 * 32 * 4];
        for y in 0..32usize {
            for x in 0..32usize {
                let p = (y * 32 + x) * 4;
                let (r, g, b) = if (5..27).contains(&x) {
                    (150u8, 130u8, 106u8)
                } else {
                    (220u8, 205u8, 180u8)
                };
                bright_edge_rgba[p..p + 4].copy_from_slice(&[r, g, b, 255]);
            }
        }
        let mut edge_scene = simple_scene(road_quad(64.0, 72.0, 64.0, 84.0, [1.0; 3]), false)
            .with_surface_class(RoadSurfaceClass::GravelOrDirt)
            .with_terrain_mean_linear_rgb(Some([0.20, 0.14, 0.08]));
        edge_scene.diffuse_textures[0] = RoadTexture::from_rgba(32, 32, bright_edge_rgba);
        let (scales, lumas) = compute_overlay_diffuse_calibration(
            &edge_scene.diffuse_textures,
            RoadSurfaceClass::GravelOrDirt,
        );
        edge_scene.overlay_diffuse_scales = scales;
        edge_scene.overlay_diffuse_interior_luma = lumas;
        let mut edge_albedo = vec![0u8; dim * dim * 4];
        for px in edge_albedo.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[123, 105, 84, 255]);
        }
        let mut edge_nrm = vec![255u8; (dim / 2) * (dim / 2) * 4];
        for px in edge_nrm.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[128, 128, 255, 255]);
        }
        edge_scene.apply_tile_overlay(
            [64.0, 64.0, 128.0],
            dim as u32,
            (dim / 2) as u32,
            &mut edge_albedo,
            &mut edge_nrm,
        );
        let py = (((74.0 - 64.0) * dim as f32 / 128.0).floor() as usize).min(dim - 1);
        for x_off in [0.125f32, 0.25, 0.50, 0.80, 1.20] {
            let px = (((64.0 + x_off - 64.0) * dim as f32 / 128.0).floor() as usize).min(dim - 1);
            let q = &edge_albedo[(py * dim + px) * 4..(py * dim + px) * 4 + 4];
            let luma =
                0.2126 * f32::from(q[0]) + 0.7152 * f32::from(q[1]) + 0.0722 * f32::from(q[2]);
            assert!(
                luma <= 136.0,
                "gravel shoulder at +{x_off} m overshot into bright halo rgb={q:?} luma={luma:.1}"
            );
        }
    }

    fn make_test_rgba_ptx(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
        let pixels: Vec<u8> = rgba
            .into_iter()
            .cycle()
            .take((w * h * 4) as usize)
            .collect();
        let mut pixl_chunk = Vec::with_capacity(8 + pixels.len());
        pixl_chunk.extend_from_slice(b"Pixl");
        pixl_chunk.extend_from_slice(&(pixels.len() as u32).to_le_bytes());
        pixl_chunk.extend_from_slice(&pixels);
        let mut surf_chunk = Vec::with_capacity(12 + pixl_chunk.len());
        surf_chunk.extend_from_slice(b"LIST");
        surf_chunk.extend_from_slice(&((4 + pixl_chunk.len()) as u32).to_le_bytes());
        surf_chunk.extend_from_slice(b"Surf");
        surf_chunk.extend_from_slice(&pixl_chunk);
        let mut levl_chunk = Vec::with_capacity(12 + surf_chunk.len());
        levl_chunk.extend_from_slice(b"LIST");
        levl_chunk.extend_from_slice(&((4 + surf_chunk.len()) as u32).to_le_bytes());
        levl_chunk.extend_from_slice(b"Levl");
        levl_chunk.extend_from_slice(&surf_chunk);
        let mut head = Vec::with_capacity(68);
        head.extend_from_slice(b"Head");
        head.extend_from_slice(&60u32.to_le_bytes());
        head.extend_from_slice(b"PATX-SP2ENDI");
        head.extend_from_slice(&[0u8; 20]);
        head.extend_from_slice(&0u32.to_le_bytes()); // flags
        head.extend_from_slice(&0u32.to_le_bytes()); // texture_type
        head.extend_from_slice(b"RGBA");
        head.extend_from_slice(&w.to_le_bytes());
        head.extend_from_slice(&h.to_le_bytes());
        head.extend_from_slice(&1u32.to_le_bytes()); // depth
        head.extend_from_slice(&1u32.to_le_bytes()); // mip_count
        let body_len = 4 + head.len() + levl_chunk.len();
        let mut out = Vec::with_capacity(8 + body_len);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body_len as u32).to_le_bytes());
        out.extend_from_slice(b"PA__");
        out.extend_from_slice(&head);
        out.extend_from_slice(&levl_chunk);
        out
    }

    fn build_multislot_test_prm_asset(i: usize, uri: String) -> ExtractedPrmAsset {
        let mut properties = BTreeMap::new();
        properties.insert(
            "MaterialMap1".to_string(),
            wrcg_formats::prm::PrmMatValue::Str(uri),
        );
        let mat = wrcg_formats::prm::PrmMaterial {
            shader: "DATA:/ENGINE/MATERIALS/PROCEDURALROAD.PMA".to_string(),
            flags: 0,
            properties,
        };
        let x0 = (i as f32) * 20.0;
        let mut positions = Vec::new();
        let mut uv_raw = Vec::new();
        let mut indices = Vec::new();
        // Emit descending quad counts so usage order matches index order 0..=MAX_ROAD_SIMPLE_SLOTS.
        for q in 0..(MAX_ROAD_SIMPLE_SLOTS + 1).saturating_sub(i).max(1) {
            let y0 = (q as f32) * 10.0;
            let base = positions.len() as u32;
            positions.extend_from_slice(&[
                [x0, y0, 10.0],
                [x0 + 8.0, y0, 10.0],
                [x0 + 8.0, y0 + 8.0, 10.0],
                [x0, y0 + 8.0, 10.0],
            ]);
            uv_raw.extend_from_slice(&[
                [0i16, 0, 0, 0],
                [4096, 0, 0, 0],
                [4096, 4096, 0, 0],
                [0, 4096, 0, 0],
            ]);
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        ExtractedPrmAsset {
            virtual_path: format!("COMMON/LEVELS/TEST/ROADBUILDSTEP/PIECE_{i:02}.PRM"),
            kind: PrmSourceKind::Road,
            node_id: None,
            materials: Vec::new(),
            prm: wrcg_formats::prm::PrmFile {
                materials: vec![mat],
                sections: vec![wrcg_formats::prm::PrmSection {
                    transform: Mat4::IDENTITY,
                    lods: vec![wrcg_formats::prm::PrmLod {
                        lod_index: 0,
                        submeshes: vec![wrcg_formats::prm::PrmSubmesh {
                            geom_index: 0,
                            material_index: 0,
                            positions,
                            normals: Vec::new(),
                            uv_raw,
                            tangents_raw: Vec::new(),
                            colors_raw: Vec::new(),
                            wet_raw: Vec::new(),
                            indices,
                        }],
                    }],
                }],
                phys_meshes: Vec::new(),
            },
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
        }
    }

    #[test]
    fn section1_material_slot_survives_tile_clip_and_shoulder_split() {
        let mut scene = RoadBakeScene::default();
        let tri = Section1RoadTri {
            pos: [[0.0, 0.0, 10.0], [10.0, 0.0, 10.0], [0.0, 10.0, 10.0]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            outer_weight: [0.0, 1.0, 1.0],
            edge_u: [0.5; 3],
            material_slot: 2,
        };
        scene.section1_tris.push(tri);
        scene.section1_grid = build_section1_grid(&scene.section1_tris);

        let clipped = scene.clipped_section1_tris_for_tile([1.0, 1.0, 4.0]);
        assert!(!clipped.is_empty());
        assert!(clipped.iter().all(|t| t.material_slot == 2));

        let pos = vec![
            [0.0, 0.0, 10.0],
            [10.0, 0.0, 10.0],
            [0.0, 10.0, 10.0],
            [10.0, 10.0, 10.0],
        ];
        let visual_sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2], [1, 3, 2]], &[0, 0]);
        let split = conform_shoulder_tris_to_terrain(&[tri], &visual_sampler);
        assert_eq!(split.len(), 3);
        assert!(split.iter().all(|t| t.material_slot == 2));
    }

    #[test]
    fn road_bake_scene_assigns_material_slots_in_order_and_caps_at_max() {
        const {
            assert!(MAX_ROAD_SIMPLE_SLOTS >= 12);
        }
        let tmp_dir = std::env::temp_dir().join(format!(
            "road_bake_multislot_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(tmp_dir.join("WIN32").join("ROADS")).unwrap();
        let ptx_bytes = make_test_rgba_ptx(4, 4, [90, 90, 90, 255]);
        let mut assets = Vec::new();
        for i in 0..=MAX_ROAD_SIMPLE_SLOTS {
            let fname = format!("RS_SURF_{i:02}_DIFF.PTX");
            std::fs::write(tmp_dir.join("WIN32").join("ROADS").join(&fname), &ptx_bytes).unwrap();
            assets.push(build_multislot_test_prm_asset(
                i,
                format!("DATA:/ROADS/{fname}"),
            ));
        }
        let wrcg_fs = WrcgFs::new(tmp_dir.clone(), tmp_dir.clone());
        let terrain = ExtractedTerrain {
            level: "TEST".to_string(),
            pws_path: String::new(),
            origin_xy_m: [-50.0, -50.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 251,
            height_2m_height: 251,
            heights_2m: vec![10.0; 251 * 251],
            positions: vec![
                [-50.0, -50.0, 10.0],
                [450.0, -50.0, 10.0],
                [450.0, 450.0, 10.0],
                [-50.0, 450.0, 10.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            tri_layers: vec![0, 0],
            mesh_window_m: [-50.0, -50.0, 500.0],
            mesh_cell_m: 500.0,
            decoded_tile_count: 0,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
        };
        let raw_sampler = TerrainSurfaceSampler::build(
            &terrain.positions,
            &terrain.triangles,
            &terrain.tri_layers,
        );
        let conformer = PrmJunctionConformer::build(&[]);
        let built = RoadBakeScene::build(&RoadBakeSceneInput {
            prm_assets: &assets,
            route: &[],
            terrain: &terrain,
            raw_terrain_sampler: &raw_sampler,
            wrcg_fs: &wrcg_fs,
            conformer: &conformer,
            road_albedo: 1.0,
            tyre_marks: false,
        });
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp_dir);
        let slots = built.road_simple_material_slots();
        assert_eq!(slots.len(), MAX_ROAD_SIMPLE_SLOTS + 1);
        for (i, slot) in slots[..MAX_ROAD_SIMPLE_SLOTS].iter().enumerate() {
            assert!(!slot.is_planar_intersection);
            assert!(
                slot.diffuse_uri.contains(&format!("RS_SURF_{i:02}_DIFF")),
                "slot {i} unexpected uri {}",
                slot.diffuse_uri
            );
        }
        assert!(slots[MAX_ROAD_SIMPLE_SLOTS].is_planar_intersection);
        assert!(
            slots[MAX_ROAD_SIMPLE_SLOTS]
                .diffuse_uri
                .contains("RS_SURF_00_DIFF")
        );
        let mut slot_by_x: BTreeMap<i32, u16> = BTreeMap::new();
        for t in &built.section1_tris {
            slot_by_x.insert((t.pos[0][0] / 20.0).floor() as i32, t.material_slot);
        }
        for i in 0..MAX_ROAD_SIMPLE_SLOTS as i32 {
            assert_eq!(slot_by_x.get(&i).copied(), Some(i as u16));
        }
        assert_eq!(
            slot_by_x.get(&(MAX_ROAD_SIMPLE_SLOTS as i32)).copied(),
            Some(0),
            "surface beyond MAX_ROAD_SIMPLE_SLOTS must fall back to slot 0"
        );
    }

    fn make_concrete_shoulder_test_asset() -> ExtractedPrmAsset {
        let mut props = BTreeMap::new();
        props.insert(
            "MaterialMap1".to_string(),
            wrcg_formats::prm::PrmMatValue::Str(
                "DATA:/ROADS/RS_CONCRETE_03_02_DIFF.PTX".to_string(),
            ),
        );
        let conc_mat = wrcg_formats::prm::PrmMaterial {
            shader: "DATA:/ENGINE/MATERIALS/PROCEDURALROAD.PMA".to_string(),
            flags: 0,
            properties: props,
        };
        ExtractedPrmAsset {
            virtual_path: "COMMON/LEVELS/TEST/ROADBUILDSTEP/ROAD_02.PRM".to_string(),
            kind: PrmSourceKind::Road,
            node_id: None,
            materials: Vec::new(),
            prm: wrcg_formats::prm::PrmFile {
                materials: vec![conc_mat],
                sections: vec![wrcg_formats::prm::PrmSection {
                    transform: Mat4::IDENTITY,
                    lods: vec![wrcg_formats::prm::PrmLod {
                        lod_index: 0,
                        submeshes: vec![wrcg_formats::prm::PrmSubmesh {
                            geom_index: 0,
                            material_index: 0,
                            positions: vec![
                                [64.0, 64.0, 10.0],
                                [65.14, 64.0, 10.0],
                                [65.14, 84.0, 10.0],
                                [64.0, 84.0, 10.0],
                            ],
                            normals: Vec::new(),
                            uv_raw: vec![
                                [0, 0, 0, 0],
                                [1024, 0, 0, 0],
                                [1024, 4096, 0, 0],
                                [0, 4096, 0, 0],
                            ],
                            tangents_raw: Vec::new(),
                            colors_raw: vec![
                                [255, 255, 255, 115],
                                [255, 255, 255, 255],
                                [255, 255, 255, 255],
                                [255, 255, 255, 115],
                            ],
                            wet_raw: Vec::new(),
                            indices: vec![0, 1, 2, 0, 2, 3],
                        }],
                    }],
                }],
                phys_meshes: Vec::new(),
            },
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
        }
    }

    fn build_concrete_shoulder_test_scene() -> RoadBakeScene {
        let tmp_dir = std::env::temp_dir().join(format!(
            "road_bake_concrete_slot_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(tmp_dir.join("WIN32").join("ROADS")).unwrap();
        std::fs::write(
            tmp_dir
                .join("WIN32")
                .join("ROADS")
                .join("RS_TARMAC_01_01_DIFF.PTX"),
            make_test_rgba_ptx(4, 4, [38, 38, 38, 255]),
        )
        .unwrap();
        std::fs::write(
            tmp_dir
                .join("WIN32")
                .join("ROADS")
                .join("RS_CONCRETE_03_02_DIFF.PTX"),
            make_test_rgba_ptx(4, 4, [84, 84, 84, 128]),
        )
        .unwrap();

        let mut tarmac_asset =
            build_multislot_test_prm_asset(0, "DATA:/ROADS/RS_TARMAC_01_01_DIFF.PTX".to_string());
        tarmac_asset.virtual_path = "COMMON/LEVELS/TEST/ROADBUILDSTEP/ROAD_01.PRM".to_string();
        let conc_asset = make_concrete_shoulder_test_asset();
        let wrcg_fs = WrcgFs::new(tmp_dir.clone(), tmp_dir.clone());
        let terrain = flat_test_terrain();
        let raw_sampler = TerrainSurfaceSampler::build(
            &terrain.positions,
            &terrain.triangles,
            &terrain.tri_layers,
        );
        let conformer = PrmJunctionConformer::build(&[]);
        let scene = RoadBakeScene::build(&RoadBakeSceneInput {
            prm_assets: &[tarmac_asset, conc_asset],
            route: &[],
            terrain: &terrain,
            raw_terrain_sampler: &raw_sampler,
            wrcg_fs: &wrcg_fs,
            conformer: &conformer,
            road_albedo: 0.88,
            tyre_marks: false,
        });
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp_dir);
        scene
    }

    #[test]
    fn per_slot_concrete_shoulder_keeps_concrete_luma_and_feathers_dxt5_alpha_over_full_width() {
        let mut scene = build_concrete_shoulder_test_scene();
        let conc_tri = scene
            .tris
            .iter()
            .find(|t| t.a[0] >= 63.5)
            .expect("concrete road bake tri");
        assert_ne!(conc_tri.diffuse, scene.tris[0].diffuse);
        let conc_alpha = scene.diffuse_textures[conc_tri.diffuse as usize].levels[0][3];
        assert!(
            (126..=130).contains(&conc_alpha),
            "expected preserved DXT5 alpha ~128, got {conc_alpha}"
        );

        let sec1 = vec![
            Section1RoadTri {
                pos: [[65.14, 64.0, 10.0], [72.0, 64.0, 10.0], [72.0, 84.0, 10.0]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.15, 0.0], [1.0, 0.0], [1.0, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.5; 3],
                material_slot: 1,
            },
            Section1RoadTri {
                pos: [[65.14, 64.0, 10.0], [72.0, 84.0, 10.0], [65.14, 84.0, 10.0]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.15, 0.0], [1.0, 1.0], [0.15, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.5; 3],
                material_slot: 1,
            },
        ];
        scene.section1_grid = build_section1_grid(&sec1);
        scene.section1_tris = sec1;

        let dim = 1024usize;
        let mut albedo = vec![200u8; dim * dim * 4];
        for px in albedo.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        let mut normal = vec![255u8; (dim / 2) * (dim / 2) * 4];
        for px in normal.as_chunks_mut::<4>().0 {
            px[0] = 128;
            px[1] = 128;
            px[2] = 255;
            px[3] = 255;
        }
        scene.apply_tile_overlay(
            [64.0, 64.0, 128.0],
            dim as u32,
            (dim / 2) as u32,
            &mut albedo,
            &mut normal,
        );
        let mid_luma = pixel_luma(&albedo, dim, 64.57, 74.0);
        assert!(
            mid_luma > 150.0,
            "1.14 m concrete shoulder midpoint must feather smoothly (not opaque charcoal!), got luma={mid_luma:.1}"
        );
    }

    #[test]
    fn strip_bands_disable_flip_v_concrete_disables_detrend_and_tire_map_composites() {
        let bands = build_strip_bands(1, 256);
        assert!(bands.iter().all(|b| !b.flip_v));
        for n in [1, 2, 3, 4] {
            assert!(
                build_strip_bands(n, 256).iter().all(|b| !b.flip_v),
                "variant_count={n} must disable flip_v"
            );
        }

        // Uniform directional normal (ny = +0.5 -> G = 191) must NEVER invert to ny = -0.5 (G = 64).
        let (w, h) = (64usize, 64usize);
        let diff = [120u8, 120, 120, 255].repeat(w * h);
        let nrm = [128u8, 191, 238, 255].repeat(w * h);
        let tire_rgba = [0u8, 0, 0, 200].repeat(w * h);
        assert_eq!(
            effective_road_detrend_sigma_px(
                RoadSurfaceClass::Tarmac,
                "DATA:/ROADS/RS_ASPHALT_PANZERPLATTE_03_02_DIFF.PTX"
            ),
            0.0
        );
        assert_eq!(
            effective_road_detrend_sigma_px(
                RoadSurfaceClass::Tarmac,
                "DATA:/ROADS/RS_CONCRETE_SLAB_DIFF.PTX"
            ),
            0.0
        );
        assert_eq!(
            effective_road_detrend_sigma_px(
                RoadSurfaceClass::Tarmac,
                "DATA:/ROADS/RS_COBBLESTONE_SANDY_BROWN_01_01_DIFF.PTX"
            ),
            0.0
        );
        assert_eq!(
            RoadSurfaceClass::classify_uri(Some(
                "DATA:/ROADS/RS_COBBLESTONE_SANDY_BROWN_01_01_DIFF.PTX"
            )),
            RoadSurfaceClass::Tarmac
        );
        assert_eq!(
            effective_road_detrend_sigma_px(
                RoadSurfaceClass::Tarmac,
                "DATA:/ROADS/RS_ASPHALT_01_01_DIFF.PTX"
            ),
            ROAD_DETREND_SIGMA_PX
        );

        let strip = build_detiled_road_simple_strip_for_surface_with_tire_map(
            &[RoadSimpleVariantRgba {
                width: w as u32,
                height: h as u32,
                diffuse_rgba: &diff,
                normal_rgba: Some((w as u32, h as u32, &nrm)),
            }],
            w as u32,
            RoadSurfaceClass::Tarmac,
            "DATA:/ROADS/RS_ASPHALT_PANZERPLATTE_03_02_DIFF.PTX",
            Some(RoadTireMapRgba {
                width: w as u32,
                height: h as u32,
                rgba: &tire_rgba,
            }),
        )
        .expect("strip with tire map");
        let out_nrm = strip.normal_rgba.expect("normal strip");
        for px in out_nrm.as_chunks::<4>().0 {
            assert!(
                px[1] >= 180,
                "directional ny must NOT invert anywhere in strip, got G={}",
                px[1]
            );
        }
        // Pure-black tire map at alpha=200 (~0.784 * 0.45 = 0.353) darkens luma 120 -> ~78.
        let out_luma = f32::from(strip.diffuse_rgba[0]);
        assert!(
            (65.0..=90.0).contains(&out_luma),
            "expected tire map darkening around 78, got {out_luma}"
        );
    }

    #[test]
    fn cobblestone_and_paved_roads_skip_tire_map_compositing_while_gravel_and_asphalt_apply() {
        let (w, h) = (32u32, 32u32);
        let diff = [120u8, 100, 82, 255].repeat((w * h) as usize);
        let tire_rgba = [0u8, 0, 0, 200].repeat((w * h) as usize);
        let variant = [RoadSimpleVariantRgba {
            width: w,
            height: h,
            diffuse_rgba: &diff,
            normal_rgba: None,
        }];
        let tire = Some(RoadTireMapRgba {
            width: w,
            height: h,
            rgba: &tire_rgba,
        });

        for (surface_class, uri) in [
            (
                RoadSurfaceClass::Tarmac,
                "DATA:/ROADS/RS_COBBLESTONE_SANDY_BROWN_01_01_DIFF.PTX",
            ),
            (
                RoadSurfaceClass::Tarmac,
                "DATA:/ROADS/RS_PAVED_STONE_01_DIFF.PTX",
            ),
        ] {
            let without_tire = build_detiled_road_simple_strip_for_surface_with_tire_map(
                &variant,
                w,
                surface_class,
                uri,
                None,
            )
            .expect("strip without tire map")
            .diffuse_rgba;
            let with_tire = build_detiled_road_simple_strip_for_surface_with_tire_map(
                &variant,
                w,
                surface_class,
                uri,
                tire,
            )
            .expect("strip with skipped tire map")
            .diffuse_rgba;
            assert_eq!(
                with_tire, without_tire,
                "tire map must be skipped for {uri}"
            );
        }

        for (surface_class, uri) in [
            (
                RoadSurfaceClass::GravelOrDirt,
                "DATA:/ROADS/RS_GRAVEL_MX_DIFF.PTX",
            ),
            (
                RoadSurfaceClass::Tarmac,
                "DATA:/ROADS/RS_ASPHALT_01_01_DIFF.PTX",
            ),
        ] {
            let without_tire = build_detiled_road_simple_strip_for_surface_with_tire_map(
                &variant,
                w,
                surface_class,
                uri,
                None,
            )
            .expect("strip without tire map")
            .diffuse_rgba;
            let with_tire = build_detiled_road_simple_strip_for_surface_with_tire_map(
                &variant,
                w,
                surface_class,
                uri,
                tire,
            )
            .expect("strip with composited tire map")
            .diffuse_rgba;
            assert!(
                with_tire[0] < without_tire[0].saturating_sub(25),
                "expected tire-map darkening for {uri}: before={} after={}",
                without_tire[0],
                with_tire[0]
            );
        }
    }

    fn mean_linear_luma_rgba8(rgba: &[u8]) -> f32 {
        let px = rgba.as_chunks::<4>().0;
        let sum: f64 = px
            .iter()
            .map(|p| {
                0.2126 * f64::from(srgb_to_linear(f32::from(p[0]) / 255.0))
                    + 0.7152 * f64::from(srgb_to_linear(f32::from(p[1]) / 255.0))
                    + 0.0722 * f64::from(srgb_to_linear(f32::from(p[2]) / 255.0))
            })
            .sum();
        (sum / px.len() as f64) as f32
    }

    fn detiled_road_strip_diffuse(
        w: u32,
        h: u32,
        diffuse_rgba: &[u8],
        surface_class: RoadSurfaceClass,
        uri: &str,
        label: &str,
    ) -> Vec<u8> {
        build_detiled_road_simple_strip_for_surface_with_tire_map(
            &[RoadSimpleVariantRgba {
                width: w,
                height: h,
                diffuse_rgba,
                normal_rgba: None,
            }],
            w,
            surface_class,
            uri,
            None,
        )
        .expect(label)
        .diffuse_rgba
    }

    fn assert_chalky_and_regional_gravel_taming(w: u32, h: u32) {
        // Truly chalky warm gravel (~0.396 linear luma, ~sRGB [189, 165, 140]) with alternating
        // pebble contrast tames above 0.175 down to ~0.160 instead of blowing out chalk-white.
        let mut chalk = Vec::with_capacity((w * h * 4) as usize);
        for i in 0..(w * h) {
            let delta = if (i & 1) == 0 { 8i16 } else { -8i16 };
            chalk.push((189 + delta) as u8);
            chalk.push((165 + delta) as u8);
            chalk.push((140 + delta) as u8);
            chalk.push(255);
        }
        assert!(mean_linear_luma_rgba8(&chalk) > 0.38);
        let gravel_rgba = detiled_road_strip_diffuse(
            w,
            h,
            &chalk,
            RoadSurfaceClass::GravelOrDirt,
            "DATA:/ROADS/RS_GRAVEL_MX_DIFF.PTX",
            "gravel strip",
        );
        let out_luma = mean_linear_luma_rgba8(&gravel_rgba);
        assert!(
            (0.15..=0.17).contains(&out_luma),
            "expected chalky gravel tamed into [0.15, 0.17] linear luma, got {out_luma:.4}"
        );
        // Preserves warm hue ordering (R > G > B) and contrast between light and dark pebbles.
        let (first, second) = (&gravel_rgba[0..4], &gravel_rgba[4..8]);
        assert!(first[0] > first[1] && first[1] > first[2]);
        assert_ne!(first[0], second[0]);

        // Greece/Estonia-range bright gravel (~0.203 linear luma > 0.175) tames to ~0.160 so it
        // matches M_ServiceParkTerrain dry gravel verges without a brightness cliff.
        let gr_gravel = [138u8, 122, 105, 255].repeat((w * h) as usize);
        let gr_in_luma = mean_linear_luma_rgba8(&gr_gravel);
        assert!((0.195..=0.215).contains(&gr_in_luma));
        let gr_rgba = detiled_road_strip_diffuse(
            w,
            h,
            &gr_gravel,
            RoadSurfaceClass::GravelOrDirt,
            "DATA:/ROADS/RS_GRAVEL_GR_DIFF.PTX",
            "gr gravel strip",
        );
        let gr_out_luma = mean_linear_luma_rgba8(&gr_rgba);
        assert!(
            (0.15..=0.17).contains(&gr_out_luma),
            "expected GR/EE gravel tamed into [0.15, 0.17] linear luma, got {gr_out_luma:.4}"
        );

        // Mexico sandy gravel (167, 146, 124 -> lin_luma ~0.303) tames cleanly to ~0.160
        // and matches Section 0 overlay calibration 1:1.
        let mx_gravel = [167u8, 146, 124, 255].repeat((w * h) as usize);
        let mx_rgba = detiled_road_strip_diffuse(
            w,
            h,
            &mx_gravel,
            RoadSurfaceClass::GravelOrDirt,
            "DATA:/ROADS/RS_GRAVEL_MX_DIFF.PTX",
            "mx gravel strip",
        );
        let mx_out_luma = mean_linear_luma_rgba8(&mx_rgba);
        assert!(
            (0.15..=0.17).contains(&mx_out_luma),
            "expected MX sandy gravel tamed into [0.15, 0.17] linear luma, got {mx_out_luma:.4}"
        );
        let (_scales, overlay_lumas) = compute_overlay_diffuse_calibration(
            &[RoadTexture::from_rgba(w as usize, h as usize, mx_gravel)],
            RoadSurfaceClass::GravelOrDirt,
        );
        let overlay_effective = overlay_lumas[0] * TERRAIN_GLOBAL_COLOR_INTENSITY;
        assert!(
            (overlay_effective - mx_out_luma).abs() < 0.005,
            "Section 0 ({overlay_effective:.4}) and Section 1 ({mx_out_luma:.4}) must match 1:1"
        );
    }

    #[test]
    fn non_snow_chalky_gravel_albedo_guard_compresses_only_bright_non_snow_roads() {
        let (w, h) = (32u32, 32u32);
        assert_chalky_and_regional_gravel_taming(w, h);

        // Kenya terracotta (~0.160 linear luma <= 0.175) remains completely untouched (1.0x).
        let ke_gravel = [156u8, 97, 65, 255].repeat((w * h) as usize);
        let ke_in_luma = mean_linear_luma_rgba8(&ke_gravel);
        assert!((0.155..=0.165).contains(&ke_in_luma));
        let ke_rgba = detiled_road_strip_diffuse(
            w,
            h,
            &ke_gravel,
            RoadSurfaceClass::GravelOrDirt,
            "DATA:/ROADS/RS_GRAVEL_KE_DIFF.PTX",
            "ke gravel strip",
        );
        assert_eq!(
            &ke_rgba[0..4],
            &[156, 97, 65, 255],
            "Kenya terracotta (~0.160) must remain untouched"
        );

        // Bright concrete/tarmac above 0.28 still compresses to ~0.26 (not gravel's 0.120).
        let bright_tarmac = [180u8, 178, 175, 255].repeat((w * h) as usize);
        let bright_tarmac_rgba = detiled_road_strip_diffuse(
            w,
            h,
            &bright_tarmac,
            RoadSurfaceClass::Tarmac,
            "DATA:/ROADS/RS_CONCRETE_01_DIFF.PTX",
            "bright tarmac strip",
        );
        let tarmac_luma = mean_linear_luma_rgba8(&bright_tarmac_rgba);
        assert!(
            (0.24..=0.28).contains(&tarmac_luma),
            "expected bright tarmac/concrete compressed into [0.24, 0.28], got {tarmac_luma:.4}"
        );

        // Snow road at bright albedo remains untouched.
        let snow = [225u8, 228, 235, 255].repeat((w * h) as usize);
        let snow_rgba = detiled_road_strip_diffuse(
            w,
            h,
            &snow,
            RoadSurfaceClass::Snow,
            "DATA:/ROADS/RS_SNOW_01_DIFF.PTX",
            "snow strip",
        );
        assert_eq!(&snow_rgba[0..4], &[225, 228, 235, 255]);

        // Dark asphalt (~0.04 linear luma) remains untouched.
        let asphalt = [57u8, 56, 56, 255].repeat((w * h) as usize);
        let asphalt_rgba = detiled_road_strip_diffuse(
            w,
            h,
            &asphalt,
            RoadSurfaceClass::Tarmac,
            "DATA:/ROADS/RS_ASPHALT_01_DIFF.PTX",
            "asphalt strip",
        );
        assert_eq!(&asphalt_rgba[0..4], &[57, 56, 56, 255]);
    }

    #[test]
    fn kenya_terracotta_gravel_preserves_warm_hue() {
        let (w, h) = (32u32, 32u32);
        // Kenya terracotta (141, 104, 71 -> lin_luma ~0.160) stays warm terracotta (lin R/G > 1.8)
        // and is not muddied toward green savanna mean albedo.
        let ke_gravel = [141u8, 104, 71, 255].repeat((w * h) as usize);
        let mut ke_rgba = detiled_road_strip_diffuse(
            w,
            h,
            &ke_gravel,
            RoadSurfaceClass::GravelOrDirt,
            "DATA:/ROADS/RS_GRAVEL_KE_DIFF.PTX",
            "ke gravel strip",
        );
        harmonize_gravel_road_with_terrain_chroma(
            &mut ke_rgba,
            [0.06, 0.14, 0.04],
            GRAVEL_ROAD_CHROMA_HARMONIZE_STRENGTH,
        );
        let ke_lin_r = srgb_to_linear(f32::from(ke_rgba[0]) / 255.0);
        let ke_lin_g = srgb_to_linear(f32::from(ke_rgba[1]) / 255.0);
        let ke_rg = ke_lin_r / ke_lin_g;
        assert!(
            ke_rg > 1.8,
            "Kenya terracotta must stay warm (lin R/G > 1.8, not shifted green), got {ke_rg:.3} rgb={:?}",
            &ke_rgba[0..4]
        );
    }

    #[test]
    fn gravel_road_terrain_chroma_harmonization_warms_gravel_preserving_luma_and_contrast() {
        let px_lin = |px: &[u8]| {
            [
                srgb_to_linear(f32::from(px[0]) / 255.0),
                srgb_to_linear(f32::from(px[1]) / 255.0),
                srgb_to_linear(f32::from(px[2]) / 255.0),
            ]
        };
        let luma = |rgb: [f32; 3]| 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        let to_srgb_u8 = |lin: f32| {
            (linear_to_srgb(lin.clamp(0.0, 1.0)) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8
        };

        // Mexico-like chalky cool gravel ([0.33, 0.24, 0.17]) with light/dark pebbles.
        let mut rgba = vec![
            to_srgb_u8(0.36),
            to_srgb_u8(0.26),
            to_srgb_u8(0.19),
            255,
            to_srgb_u8(0.30),
            to_srgb_u8(0.22),
            to_srgb_u8(0.15),
            210,
        ];
        compress_chalky_non_snow_road_albedo(&mut rgba, RoadSurfaceClass::GravelOrDirt);
        let before_0 = px_lin(&rgba[0..4]);
        let before_1 = px_lin(&rgba[4..8]);
        let before_luma_0 = luma(before_0);
        let before_luma_1 = luma(before_1);
        let before_rb_ratio = before_0[0] / before_0[2];

        // strength = 0.0 is a bit-for-bit no-op.
        let snapshot = rgba.clone();
        harmonize_gravel_road_with_terrain_chroma(&mut rgba, [0.30, 0.18, 0.085], 0.0);
        assert_eq!(rgba, snapshot);

        // Blend 40% toward Mexico warm ochre terrain ([0.30, 0.18, 0.085]).
        harmonize_gravel_road_with_terrain_chroma(&mut rgba, [0.30, 0.18, 0.085], 0.40);
        let after_0 = px_lin(&rgba[0..4]);
        let after_1 = px_lin(&rgba[4..8]);
        let after_luma_0 = luma(after_0);
        let after_luma_1 = luma(after_1);
        assert!(
            (after_luma_0 - before_luma_0).abs() < 0.005,
            "luma shifted: {before_luma_0:.4} -> {after_luma_0:.4}"
        );
        assert!(
            (after_luma_1 - before_luma_1).abs() < 0.005,
            "luma shifted: {before_luma_1:.4} -> {after_luma_1:.4}"
        );
        let after_rb_ratio = after_0[0] / after_0[2];
        assert!(
            after_rb_ratio > before_rb_ratio + 0.30,
            "expected warm ochre R/B shift from {before_rb_ratio:.2}, got {after_rb_ratio:.2}"
        );
        // Preserves local pebble contrast and alpha channel byte-for-byte.
        assert!(after_luma_0 > after_luma_1 + 0.02);
        assert_eq!(rgba[3], 255);
        assert_eq!(rgba[7], 210);
    }

    #[test]
    fn single_variant_band_stitch_shifts_by_third_and_matches_detiled_strip() {
        let (w, h) = (64usize, 64usize);
        let mut tile = vec![255u8; w * h * 4];
        for y in 0..h {
            let r = (y * 3) as u8;
            let g = (y * 4) as u8;
            let b = (255 - y * 3) as u8;
            for x in 0..w {
                let off = (y * w + x) * 4;
                tile[off] = r;
                tile[off + 1] = g;
                tile[off + 2] = b;
            }
        }
        let stitched = stitch_road_simple_single_variant_bands(&tile, w as u32, h as u32);
        assert_eq!(stitched.len(), w * (h * 2) * 4);
        // Band 0 interior row 32 uses v_shift = 0; Band 1 interior row 96 uses v_shift = h / 3 (21).
        let row_px = |buf: &[u8], y: usize| -> [u8; 4] {
            let off = y * w * 4;
            [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
        };
        assert_eq!(row_px(&stitched, 32), row_px(&tile, 32));
        assert_eq!(row_px(&stitched, 96), row_px(&tile, (96 + h / 3) % h));
        assert_ne!(row_px(&stitched, 96), row_px(&tile, 32));

        let strip = build_detiled_road_simple_strip(
            &[RoadSimpleVariantRgba {
                width: w as u32,
                height: h as u32,
                diffuse_rgba: &tile,
                normal_rgba: None,
            }],
            w as u32,
            0.0,
        )
        .expect("single-variant strip");
        assert_eq!((strip.width, strip.height), (w as u32, (h * 2) as u32));
        assert_eq!(stitched, strip.diffuse_rgba);

        // Non-square tiles also shift Band 1 by h / 3 of their own height.
        let (nw, nh) = (32usize, 48usize);
        let mut rect = vec![255u8; nw * nh * 4];
        for y in 0..nh {
            for x in 0..nw {
                let off = (y * nw + x) * 4;
                rect[off] = (y * 5) as u8;
                rect[off + 1] = 180;
                rect[off + 2] = 90;
            }
        }
        let rect_stitched = stitch_road_simple_single_variant_bands(&rect, nw as u32, nh as u32);
        assert_eq!(rect_stitched.len(), nw * (nh * 2) * 4);
        assert_eq!(
            rect_stitched[72 * nw * 4],
            rect[((72 + nh / 3) % nh) * nw * 4]
        );
    }

    #[test]
    fn collect_ground_triangles_sorts_by_prm_z_dominance_over_off_road_name() {
        let mut road =
            build_multislot_test_prm_asset(0, "DATA:/ROADS/RS_ROAD_DIFF.PTX".to_string());
        road.virtual_path = "COMMON/LEVELS/TEST/ROADBUILDSTEP/ROAD_01.PRM".to_string();
        let mut off_road =
            build_multislot_test_prm_asset(0, "DATA:/ROADS/RS_OFFROAD_DIFF.PTX".to_string());
        off_road.virtual_path = "COMMON/LEVELS/TEST/ROADBUILDSTEP/OFF_ROAD_01.PRM".to_string();
        // Put OFF_ROAD 0.12 m HIGHER than ROAD at the exact same XY footprint.
        for p in &mut off_road.prm.sections[0].lods[0].submeshes[0].positions {
            p[2] = 10.12;
        }
        let terrain = flat_test_terrain();
        let raw_sampler = TerrainSurfaceSampler::build(
            &terrain.positions,
            &terrain.triangles,
            &terrain.tri_layers,
        );
        let conformer = PrmJunctionConformer::build(&[]);
        let fs = WrcgFs::new(
            std::path::PathBuf::from("__missing__"),
            std::path::PathBuf::from("__missing__"),
        );
        let scene = RoadBakeScene::build(&RoadBakeSceneInput {
            prm_assets: &[off_road, road],
            route: &[],
            terrain: &terrain,
            raw_terrain_sampler: &raw_sampler,
            wrcg_fs: &fs,
            conformer: &conformer,
            road_albedo: 1.0,
            tyre_marks: false,
        });
        assert!(scene.tris.len() >= 2);
        let first_z = scene.tris[0].a[2];
        let last_z = scene.tris[scene.tris.len() - 1].a[2];
        assert!(
            last_z > first_z + 0.08,
            "higher-Z OFF_ROAD must sort last (draw on top): first_z={first_z}, last_z={last_z}"
        );
    }

    #[test]
    fn intersection_unifies_slot_prefers_road_diffuse_and_trims_occluded_interior() {
        let mat = SubmeshMaterial {
            kind: SubmeshMaterialKind::Procedural {
                is_intersection: true,
                has_explicit_road_slot: false,
                proc_road_space: false,
            },
            proc_diff: u32::MAX,
            proc_nrm: u32::MAX,
            proc_world_tile_m: 10.0,
            material_slot: 0,
            uv_scale: [1.0, 1.0],
            non_proc_diff: u32::MAX,
            non_proc_nrm: u32::MAX,
        };
        let layer = mat.layer(
            LoadedRoadBases {
                road_diffuse: 3,
                road_normal: 4,
                world_diffuse: 9,
                world_normal: 10,
            },
            true,
        );
        assert_eq!(layer.diffuse, 3, "intersection must prefer RS_* over WS_*");
        assert_eq!(layer.normal, 4);

        let mk_tri = |x0: f32, x1: f32, y0: f32, y1: f32, z: f32, slot: u16| Section1RoadTri {
            pos: [[x0, y0, z], [x1, y0, z], [x1, y1, z]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot: slot,
        };
        let mut tagged = vec![
            TaggedSection1Tri {
                asset_idx: 0,
                priority: 0,
                role: Section1RoadRole::Other,
                is_intersection: true,
                has_explicit_road_slot: false,
                is_planar_uv: false,
                outer_drape: OuterEdgeDrape::Skip,
                tri: mk_tri(0.0, 10.0, 0.0, 10.0, 10.0, 0),
            },
            TaggedSection1Tri {
                asset_idx: 1,
                priority: 1,
                role: Section1RoadRole::MainRoad,
                is_intersection: false,
                has_explicit_road_slot: true,
                is_planar_uv: false,
                outer_drape: OuterEdgeDrape::Eligible,
                tri: mk_tri(2.0, 6.0, 1.0, 5.0, 9.9985, 2),
            },
            TaggedSection1Tri {
                asset_idx: 2,
                priority: 2,
                role: Section1RoadRole::MainRoad,
                is_intersection: false,
                has_explicit_road_slot: true,
                is_planar_uv: false,
                outer_drape: OuterEdgeDrape::Eligible,
                tri: mk_tri(0.0, 16.0, 0.0, 6.0, 9.998, 2),
            },
        ];
        unify_intersection_section1_slots(&mut tagged);
        assert_eq!(
            tagged[0].tri.material_slot, 2,
            "intersection must inherit dominant adjacent road slot"
        );
        let (kept, _) = trim_occluded_coplanar_section1_tris(&tagged);
        assert_eq!(
            kept.len(),
            2,
            "fully-occluded interior coplanar road tri must be trimmed while partial tri survives"
        );
        assert_eq!(kept[0].material_slot, 2);
    }

    #[test]
    fn planar_road_strip_removes_curb_bevel_normal_spikes_and_wraps_seamlessly() {
        let (w, h) = (128usize, 128usize);
        let (mut diff, mut nrm) = synth_road_pair(w, h, 17);
        // Set interior asphalt normal noise matching real JP RoadSimpleN (max |nx-128| ~ 11),
        // then inject sharp +-0.65 curb-bevel normal spikes near u = 0.014 and u = 0.984.
        for y in 0..h {
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let nx = if (0.008..=0.060).contains(&u) {
                    -0.65_f32
                } else if (0.940..=0.992).contains(&u) {
                    0.65_f32
                } else {
                    (hash2(x as i32 + 500, y as i32) * 2.0 - 1.0) * 0.06
                };
                let nz = (1.0 - nx * nx).sqrt();
                let p = (y * w + x) * 4;
                nrm[p] = ((nx * 0.5 + 0.5) * 255.0).round() as u8;
                nrm[p + 1] = 128;
                nrm[p + 2] = ((nz * 0.5 + 0.5) * 255.0).round() as u8;
                if nx.abs() > 0.5 {
                    diff[p] = 40;
                    diff[p + 1] = 40;
                    diff[p + 2] = 40;
                }
            }
        }
        let strip = build_detiled_planar_road_simple_strip_for_surface(
            &[RoadSimpleVariantRgba {
                width: w as u32,
                height: h as u32,
                diffuse_rgba: &diff,
                normal_rgba: Some((w as u32, h as u32, &nrm)),
            }],
            w as u32,
            RoadSurfaceClass::Tarmac,
            "DATA:/ROADS/RS_ASPHALT_01_DIFF.PTX",
        )
        .expect("planar strip");
        assert_eq!(strip.width, w as u32);
        assert_eq!(strip.height, (h * 2) as u32);
        assert!((strip.v_scale - ROAD_SIMPLE_V_SCALE).abs() < 1e-6);
        let pn = strip.normal_rgba.expect("planar normal");
        let mut max_nx_dev = 0i32;
        for px in pn.as_chunks::<4>().0 {
            max_nx_dev = max_nx_dev.max((i32::from(px[0]) - 128).abs());
        }
        assert!(
            max_nx_dev <= 12,
            "planar intersection normal must strip curb bevel spikes (max |nx-128| <= 12), got {max_nx_dev}"
        );
        let wrap_mae = (0..strip.height as usize)
            .map(|y| {
                let p0 = (y * w) * 4;
                let p1 = (y * w + (w - 1)) * 4;
                (0..3)
                    .map(|c| {
                        (f32::from(strip.diffuse_rgba[p0 + c])
                            - f32::from(strip.diffuse_rgba[p1 + c]))
                        .abs()
                    })
                    .sum::<f32>()
                    / 3.0
            })
            .sum::<f32>()
            / strip.height as f32;
        assert!(
            wrap_mae < 6.0,
            "planar diffuse U-wrap seam must be smooth, got mae={wrap_mae:.2}"
        );
    }

    #[test]
    fn planar_strip_with_tire_map_matches_road_simple_interior_luma() {
        let (w, h) = (32u32, 32u32);
        let mut diff = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = ((y * w + x) * 4) as usize;
                let base = 104u8 + ((x.wrapping_mul(3) ^ y.wrapping_mul(5)) % 9) as u8;
                diff[p..p + 4].copy_from_slice(&[base, base, base, 255]);
            }
        }
        // Darkening tire-map overlay covering the interior [0.15..0.85] lane wear band.
        let mut tire_rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let p = ((y * w + x) * 4) as usize;
                let alpha = if (0.15..=0.85).contains(&u) {
                    210u8
                } else {
                    0u8
                };
                tire_rgba[p..p + 4].copy_from_slice(&[38, 38, 38, alpha]);
            }
        }
        let tire = RoadTireMapRgba {
            width: w,
            height: h,
            rgba: &tire_rgba,
        };
        let uri = "DATA:/ROADS/RS_ASPHALT_01_DIFF.PTX";
        let variant = [RoadSimpleVariantRgba {
            width: w,
            height: h,
            diffuse_rgba: &diff,
            normal_rgba: None,
        }];
        let lane = build_detiled_road_simple_strip_for_surface_with_tire_map(
            &variant,
            w,
            RoadSurfaceClass::Tarmac,
            uri,
            Some(tire),
        )
        .expect("lane strip with tire map");
        let planar = build_detiled_planar_road_simple_strip_for_surface_with_tire_map(
            &variant,
            w,
            RoadSurfaceClass::Tarmac,
            uri,
            Some(tire),
        )
        .expect("planar strip with tire map");
        let planar_no_tire = build_detiled_planar_road_simple_strip_for_surface(
            &variant,
            w,
            RoadSurfaceClass::Tarmac,
            uri,
        )
        .expect("planar strip without tire map");

        let mean_luma_band = |rgba: &[u8], width: usize, height: usize, x0: usize, x1: usize| {
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for y in 0..height {
                for x in x0..x1 {
                    let p = (y * width + x) * 4;
                    sum += 0.2126 * f64::from(rgba[p])
                        + 0.7152 * f64::from(rgba[p + 1])
                        + 0.0722 * f64::from(rgba[p + 2]);
                    count += 1;
                }
            }
            sum / count as f64
        };
        let (x0, x1) = interior_u_range(w as usize);
        let lane_luma = mean_luma_band(&lane.diffuse_rgba, w as usize, (h * 2) as usize, x0, x1);
        let planar_luma = mean_luma_band(
            &planar.diffuse_rgba,
            w as usize,
            (h * 2) as usize,
            0,
            w as usize,
        );
        let bare_luma = mean_luma_band(
            &planar_no_tire.diffuse_rgba,
            w as usize,
            (h * 2) as usize,
            0,
            w as usize,
        );
        assert!(
            bare_luma - planar_luma > 5.0,
            "test setup must produce > 5 sRGB gap without tire map: bare={bare_luma:.2} planar={planar_luma:.2}"
        );
        assert!(
            (planar_luma - lane_luma).abs() <= 2.0,
            "BPlanar with tire map must match RoadSimpleB [0.15..0.85] within <= 2.0 sRGB: planar={planar_luma:.2} lane={lane_luma:.2}"
        );
    }

    fn multislot_flat_terrain() -> ExtractedTerrain {
        ExtractedTerrain {
            level: "TEST".to_string(),
            pws_path: String::new(),
            origin_xy_m: [-50.0, -50.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 101,
            height_2m_height: 101,
            heights_2m: vec![10.0; 101 * 101],
            positions: vec![
                [-50.0, -50.0, 10.0],
                [150.0, -50.0, 10.0],
                [150.0, 150.0, 10.0],
                [-50.0, 150.0, 10.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            tri_layers: vec![0, 0],
            mesh_window_m: [-50.0, -50.0, 200.0],
            mesh_cell_m: 200.0,
            decoded_tile_count: 0,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
        }
    }

    #[test]
    fn degenerate_uv_section1_tris_route_to_planar_slot_and_survive_unify() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "road_bake_planar_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(tmp_dir.join("WIN32").join("ROADS")).unwrap();
        let ptx_bytes = make_test_rgba_ptx(4, 4, [90, 90, 90, 255]);
        std::fs::write(
            tmp_dir.join("WIN32").join("ROADS").join("RS_LANE_DIFF.PTX"),
            &ptx_bytes,
        )
        .unwrap();
        let mut lane = build_multislot_test_prm_asset(0, "DATA:/ROADS/RS_LANE_DIFF.PTX".into());
        lane.kind = PrmSourceKind::Road;
        // Offset x by using i=1 so the lane does not fully occlude the intersection patch.
        let mut cross = build_multislot_test_prm_asset(1, "DATA:/ROADS/RS_LANE_DIFF.PTX".into());
        cross.kind = PrmSourceKind::Intersection;
        cross.prm.sections[0].lods[0].submeshes[0]
            .uv_raw
            .iter_mut()
            .for_each(|uv| *uv = [0, 0, 0, 0]);
        let wrcg_fs = WrcgFs::new(tmp_dir.clone(), tmp_dir.clone());
        let terrain = multislot_flat_terrain();
        let raw_sampler = TerrainSurfaceSampler::build(
            &terrain.positions,
            &terrain.triangles,
            &terrain.tri_layers,
        );
        let conformer = PrmJunctionConformer::build(&[]);
        let built = RoadBakeScene::build(&RoadBakeSceneInput {
            prm_assets: &[lane, cross],
            route: &[],
            terrain: &terrain,
            raw_terrain_sampler: &raw_sampler,
            wrcg_fs: &wrcg_fs,
            conformer: &conformer,
            road_albedo: 1.0,
            tyre_marks: false,
        });
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp_dir);
        let slots = built.road_simple_material_slots();
        assert_eq!(slots.len(), 2);
        assert!(!slots[0].is_planar_intersection);
        assert!(slots[1].is_planar_intersection);
        assert!(
            built.section1_tris.iter().any(|t| t.material_slot == 1),
            "degenerate intersection triangles must route to planar slot 1"
        );
        let mk_tri = |x0: f32, x1: f32, y0: f32, y1: f32, z: f32, slot: u16| Section1RoadTri {
            pos: [[x0, y0, z], [x1, y0, z], [x1, y1, z]],
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot: slot,
        };
        let mut tagged = vec![
            TaggedSection1Tri {
                asset_idx: 0,
                priority: 0,
                role: Section1RoadRole::Other,
                is_intersection: true,
                has_explicit_road_slot: false,
                is_planar_uv: true,
                outer_drape: OuterEdgeDrape::Skip,
                tri: mk_tri(0.0, 8.0, 0.0, 8.0, 10.0, 1),
            },
            TaggedSection1Tri {
                asset_idx: 1,
                priority: 1,
                role: Section1RoadRole::MainRoad,
                is_intersection: false,
                has_explicit_road_slot: true,
                is_planar_uv: false,
                outer_drape: OuterEdgeDrape::Eligible,
                tri: mk_tri(0.0, 8.0, 0.0, 8.0, 10.0, 0),
            },
        ];
        unify_intersection_section1_slots(&mut tagged);
        assert_eq!(
            tagged[0].tri.material_slot, 1,
            "planar slot must survive unify_intersection_section1_slots"
        );
    }

    fn make_flat_gravel_normal(w: u32, h: u32, dx: i16, dy: i16) -> Vec<u8> {
        let nx = f32::from(dx) / 127.5;
        let ny = f32::from(dy) / 127.5;
        let nz = (1.0 - nx * nx - ny * ny).max(0.01).sqrt();
        let px = [
            (128.0 + f32::from(dx)).round().clamp(0.0, 255.0) as u8,
            (128.0 + f32::from(dy)).round().clamp(0.0, 255.0) as u8,
            (128.0 + nz * 127.5).round().clamp(0.0, 255.0) as u8,
            255,
        ];
        px.repeat((w * h) as usize)
    }

    fn mean_abs_normal_dx(rgba: &[u8]) -> f32 {
        let px = rgba.as_chunks::<4>().0;
        px.iter()
            .map(|p| (f32::from(p[0]) - 128.0).abs())
            .sum::<f32>()
            / px.len() as f32
    }

    #[test]
    fn rocky_gravel_normal_40_attenuates_below_21_while_smooth_12_stays_untouched() {
        let (w, h) = (32u32, 32u32);
        let diff = [120u8, 100, 82, 255].repeat((w * h) as usize);
        let rocky_nrm = make_flat_gravel_normal(w, h, 40, -40);
        let rocky_strip = build_detiled_road_simple_strip_for_surface_with_tire_map(
            &[RoadSimpleVariantRgba {
                width: w,
                height: h,
                diffuse_rgba: &diff,
                normal_rgba: Some((w, h, &rocky_nrm)),
            }],
            w,
            RoadSurfaceClass::GravelOrDirt,
            "DATA:/ROADS/RS_GRAVEL_ROCKY_WHITE_01_01_DIFF.PTX",
            None,
        )
        .expect("rocky gravel strip");
        let rocky_out = rocky_strip.normal_rgba.expect("rocky gravel normal");
        let rocky_dx = mean_abs_normal_dx(&rocky_out);
        let rocky_dy = (f32::from(rocky_out[1]) - 128.0).abs();
        assert!(
            rocky_dx < 21.0 && rocky_dy < 21.0,
            "expected rocky gravel |dxy|=40 attenuated below 21.0, got ({rocky_dx:.2}, {rocky_dy:.2})"
        );
        assert!(
            rocky_out[2] > rocky_nrm[2],
            "renormalized nz must increase after XY attenuation: {} -> {}",
            rocky_nrm[2],
            rocky_out[2]
        );
        assert_eq!(rocky_out[3], 255);

        let mut smooth_nrm = make_flat_gravel_normal(w, h, 12, -10);
        let smooth_before = smooth_nrm.clone();
        attenuate_noisy_gravel_normal_rgba(&mut smooth_nrm, RoadSurfaceClass::GravelOrDirt);
        assert_eq!(smooth_nrm, smooth_before);
    }

    #[test]
    fn noisy_gravel_road_simple_normal_attenuates_xy_while_keeping_calm_and_tarmac() {
        let (w, h) = (32u32, 32u32);
        let diff = [120u8, 100, 82, 255].repeat((w * h) as usize);
        let make_normal = |dx: i16, dy: i16| make_flat_gravel_normal(w, h, dx, dy);
        let mean_abs_dx = mean_abs_normal_dx;

        // Noisy gravel (mean |nx - 128| = 50 > 18) attenuates progressively toward ~21.2.
        let noisy_nrm = make_normal(50, -40);
        let exp_noisy_scale = gravel_normal_xy_scale(50.0);
        let noisy_strip = build_detiled_road_simple_strip_for_surface_with_tire_map(
            &[RoadSimpleVariantRgba {
                width: w,
                height: h,
                diffuse_rgba: &diff,
                normal_rgba: Some((w, h, &noisy_nrm)),
            }],
            w,
            RoadSurfaceClass::GravelOrDirt,
            "DATA:/ROADS/RS_GRAVEL_MX_DIFF.PTX",
            None,
        )
        .expect("noisy gravel strip");
        let out_nrm = noisy_strip.normal_rgba.expect("noisy gravel normal");
        let out_dx = mean_abs_dx(&out_nrm);
        assert!(
            (out_dx - 50.0 * exp_noisy_scale).abs() <= 1.0,
            "expected noisy gravel |nx-128| attenuated to ~{:.2}, got {out_dx:.2}",
            50.0 * exp_noisy_scale
        );
        let out_dy = (f32::from(out_nrm[1]) - 128.0).abs();
        assert!(
            (out_dy - 40.0 * exp_noisy_scale).abs() <= 1.0,
            "expected noisy gravel |ny-128| attenuated to ~{:.2}, got {out_dy:.2}",
            40.0 * exp_noisy_scale
        );
        assert!(
            out_nrm[2] > noisy_nrm[2],
            "renormalized nz must increase after XY attenuation: {} -> {}",
            noisy_nrm[2],
            out_nrm[2]
        );
        assert_eq!(out_nrm[3], 255);

        // Planar gravel builder also attenuates noisy normals (alternating rows keep u_prof == 0
        // so the planar U-profile flattener cannot mask missing attenuation).
        let mut noisy_alt_nrm = Vec::with_capacity((w * h * 4) as usize);
        let pos_px = make_normal(50, -40);
        let neg_px = make_normal(-50, 40);
        for y in 0..h as usize {
            let row = if y.is_multiple_of(2) {
                &pos_px[..(w as usize * 4)]
            } else {
                &neg_px[..(w as usize * 4)]
            };
            noisy_alt_nrm.extend_from_slice(row);
        }
        let planar_strip = build_detiled_planar_road_simple_strip_for_surface(
            &[RoadSimpleVariantRgba {
                width: w,
                height: h,
                diffuse_rgba: &diff,
                normal_rgba: Some((w, h, &noisy_alt_nrm)),
            }],
            w,
            RoadSurfaceClass::GravelOrDirt,
            "DATA:/ROADS/RS_GRAVEL_MX_DIFF.PTX",
        )
        .expect("planar gravel strip");
        let planar_dx = mean_abs_dx(&planar_strip.normal_rgba.expect("planar gravel normal"));
        assert!(
            (planar_dx - 50.0 * exp_noisy_scale).abs() <= 1.5,
            "expected planar gravel |nx-128| attenuated to ~{:.2}, got {planar_dx:.2}",
            50.0 * exp_noisy_scale
        );

        // Moderate spiky gravel (mean |dxy| = 25 > 18) is softly attenuated too.
        let mut moderate_nrm = make_normal(25, -20);
        let exp_mod_scale = gravel_normal_xy_scale(25.0);
        attenuate_noisy_gravel_normal_rgba(&mut moderate_nrm, RoadSurfaceClass::GravelOrDirt);
        let moderate_dx = mean_abs_dx(&moderate_nrm);
        assert!(
            (moderate_dx - 25.0 * exp_mod_scale).abs() <= 1.0,
            "expected moderate gravel |nx-128| attenuated to ~{:.2}, got {moderate_dx:.2}",
            25.0 * exp_mod_scale
        );

        // Smooth gravel (mean |dxy| = 12 <= 18) and threshold boundary (18 <= 18) stay unchanged.
        for (dx, dy) in [(12, -10), (18, -12)] {
            let mut calm_nrm = make_normal(dx, dy);
            let calm_before = calm_nrm.clone();
            attenuate_noisy_gravel_normal_rgba(&mut calm_nrm, RoadSurfaceClass::GravelOrDirt);
            assert_eq!(calm_nrm, calm_before);
        }

        // Tarmac and Snow stay untouched even when mean |dxy| > 18.
        let mut tarmac_nrm = noisy_nrm.clone();
        attenuate_noisy_gravel_normal_rgba(&mut tarmac_nrm, RoadSurfaceClass::Tarmac);
        assert_eq!(tarmac_nrm, noisy_nrm);
        let mut snow_nrm = noisy_nrm.clone();
        attenuate_noisy_gravel_normal_rgba(&mut snow_nrm, RoadSurfaceClass::Snow);
        assert_eq!(snow_nrm, noisy_nrm);
    }

    fn make_test_road_tri_asset(
        path: &str,
        kind: PrmSourceKind,
        tris: Vec<[[f32; 3]; 3]>,
    ) -> ExtractedPrmAsset {
        use wrcg_formats::prm::{
            PrmFile, PrmLod, PrmMatValue, PrmMaterial, PrmSection, PrmSubmesh,
        };
        let mut positions = Vec::with_capacity(tris.len() * 3);
        let mut uv_raw = Vec::with_capacity(tris.len() * 3);
        let mut indices = Vec::with_capacity(tris.len() * 3);
        for tri in tris {
            let base = positions.len() as u32;
            for (k, p) in tri.into_iter().enumerate() {
                positions.push(p);
                let u = if k == 1 { 4096 } else { 0 };
                let v = if k == 2 { 4096 } else { 0 };
                uv_raw.push([u, v, 0, 0]);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
        let mut props = BTreeMap::new();
        props.insert(
            "MaterialMap1".to_string(),
            PrmMatValue::Str("DATA:/ROADS/RS_GRAVEL_DIFF.PTX".to_string()),
        );
        ExtractedPrmAsset {
            virtual_path: path.to_string(),
            kind,
            node_id: None,
            materials: Vec::new(),
            prm: PrmFile {
                materials: vec![PrmMaterial {
                    shader: "PROCEDURALROAD.PMA".to_string(),
                    flags: 0,
                    properties: props,
                }],
                sections: vec![PrmSection {
                    transform: Mat4::IDENTITY,
                    lods: vec![PrmLod {
                        lod_index: 0,
                        submeshes: vec![PrmSubmesh {
                            geom_index: 0,
                            material_index: 0,
                            positions,
                            normals: Vec::new(),
                            uv_raw,
                            tangents_raw: Vec::new(),
                            colors_raw: Vec::new(),
                            wet_raw: Vec::new(),
                            indices,
                        }],
                    }],
                }],
                phys_meshes: Vec::new(),
            },
            phys_triangle_count: 0,
            surface_tokens: Vec::new(),
        }
    }

    #[test]
    fn offroad_section1_overlap_trims_inside_main_road_and_keeps_spur_and_butt_joint() {
        let main_road = make_test_road_tri_asset(
            "COMMON/LEVELS/KE/ROADBUILDSTEP/KE_SS1_ROAD_16.2523533408.PRM",
            PrmSourceKind::Road,
            vec![
                [[0.0, 0.0, 10.0], [8.0, 0.0, 10.0], [8.0, 12.0, 10.0]],
                [[0.0, 0.0, 10.0], [8.0, 12.0, 10.0], [0.0, 12.0, 10.0]],
            ],
        );
        let offroad = make_test_road_tri_asset(
            "COMMON/LEVELS/KE/ROADBUILDSTEP/KE_SS1_OFFROAD_06.2355917712.PRM",
            PrmSourceKind::Road,
            vec![
                [[1.0, 2.0, 10.11], [7.0, 2.0, 10.11], [4.0, 9.0, 10.11]],
                [[8.0, 2.0, 10.05], [14.0, 5.0, 10.05], [8.0, 8.0, 10.05]],
                [[12.0, 2.0, 10.0], [18.0, 2.0, 10.0], [15.0, 8.0, 10.0]],
                [[1.0, 2.0, 15.0], [7.0, 2.0, 15.0], [4.0, 9.0, 15.0]],
            ],
        );
        let mut crossroad = make_test_road_tri_asset(
            "COMMON/LEVELS/KE/ROADBUILDSTEP/KE_SS1_CROSSROAD_01.PRM",
            PrmSourceKind::Intersection,
            vec![],
        );
        assert_eq!(
            classify_section1_road_role(&main_road),
            Section1RoadRole::MainRoad
        );
        assert_eq!(
            classify_section1_road_role(&offroad),
            Section1RoadRole::Offroad
        );
        assert_eq!(
            classify_section1_road_role(&crossroad),
            Section1RoadRole::Other
        );
        crossroad.kind = PrmSourceKind::Road;
        assert_eq!(
            classify_section1_road_role(&crossroad),
            Section1RoadRole::Other
        );

        let mut terrain = flat_test_terrain();
        terrain.positions = vec![
            [-16.0, -16.0, 10.0],
            [32.0, -16.0, 10.0],
            [32.0, 32.0, 10.0],
            [-16.0, 32.0, 10.0],
        ];
        let raw_sampler = TerrainSurfaceSampler::build(
            &terrain.positions,
            &terrain.triangles,
            &terrain.tri_layers,
        );
        let conformer = PrmJunctionConformer::build(&[]);
        let fs = WrcgFs::new(
            std::path::PathBuf::from("__missing__"),
            std::path::PathBuf::from("__missing__"),
        );
        let scene = RoadBakeScene::build(&RoadBakeSceneInput {
            prm_assets: &[main_road, offroad],
            route: &[],
            terrain: &terrain,
            raw_terrain_sampler: &raw_sampler,
            wrcg_fs: &fs,
            conformer: &conformer,
            road_albedo: 1.0,
            tyre_marks: false,
        });
        assert_eq!(
            scene.section1_tris.len(),
            4,
            "expected 2 main ROAD + 2 kept ground OFFROAD tris (overlap trimmed, butt-joint/spur kept; 5 m bridge filtered by zone split)"
        );
        assert!(
            scene
                .section1_tris
                .iter()
                .all(|t| !((t.pos[0][2] - 10.11).abs() < 1e-3 && t.pos[0][0] < 7.9)),
            "overlapping OFFROAD smudge triangle inside main ROAD must be trimmed"
        );
        assert!(
            scene
                .section1_tris
                .iter()
                .any(|t| (t.pos[0][0] - 8.0).abs() < 1e-3 && (t.pos[1][0] - 14.0).abs() < 1e-3),
            "clean butt-joint OFFROAD triangle touching x=8.0 edge must survive"
        );
    }

    #[test]
    fn offroad_overlap_trim_preserves_elevated_overpass_dz_5m() {
        let mk_tagged = |role: Section1RoadRole, pos: [[f32; 3]; 3]| TaggedSection1Tri {
            asset_idx: usize::from(role == Section1RoadRole::Offroad),
            priority: usize::from(role == Section1RoadRole::Offroad),
            role,
            is_intersection: false,
            has_explicit_road_slot: true,
            is_planar_uv: false,
            outer_drape: OuterEdgeDrape::Eligible,
            tri: Section1RoadTri {
                pos,
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.5; 3],
                material_slot: 0,
            },
        };
        let direct_kept = trim_overlapping_offroad_section1_tris(vec![
            mk_tagged(
                Section1RoadRole::MainRoad,
                [[0.0, 0.0, 10.0], [8.0, 0.0, 10.0], [8.0, 12.0, 10.0]],
            ),
            mk_tagged(
                Section1RoadRole::MainRoad,
                [[0.0, 0.0, 10.0], [8.0, 12.0, 10.0], [0.0, 12.0, 10.0]],
            ),
            mk_tagged(
                Section1RoadRole::Offroad,
                [[1.0, 2.0, 10.11], [7.0, 2.0, 10.11], [4.0, 9.0, 10.11]],
            ),
            mk_tagged(
                Section1RoadRole::Offroad,
                [[1.0, 2.0, 15.0], [7.0, 2.0, 15.0], [4.0, 9.0, 15.0]],
            ),
        ]);
        assert_eq!(
            direct_kept.len(),
            3,
            "coplanar overlap must drop while |dz|=5.0 m overpass survives"
        );
        assert!(
            direct_kept
                .iter()
                .any(|t| (t.tri.pos[0][2] - 15.0).abs() < 1e-3),
            "elevated OFFROAD overpass (dz=5.0 m) must survive trim_overlapping_offroad_section1_tris"
        );
    }

    #[test]
    fn offroad_overlap_trim_drops_single_vertex_sawtooth_and_keeps_butt_joint() {
        let mk_tagged = |role: Section1RoadRole, pos: [[f32; 3]; 3]| TaggedSection1Tri {
            asset_idx: usize::from(role == Section1RoadRole::Offroad),
            priority: usize::from(role == Section1RoadRole::Offroad),
            role,
            is_intersection: false,
            has_explicit_road_slot: true,
            is_planar_uv: false,
            outer_drape: OuterEdgeDrape::Eligible,
            tri: Section1RoadTri {
                pos,
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.5; 3],
                material_slot: 0,
            },
        };
        let kept = trim_overlapping_offroad_section1_tris(vec![
            mk_tagged(
                Section1RoadRole::MainRoad,
                [[0.0, 0.0, 10.0], [8.0, 0.0, 10.0], [8.0, 12.0, 10.0]],
            ),
            mk_tagged(
                Section1RoadRole::MainRoad,
                [[0.0, 0.0, 10.0], [8.0, 12.0, 10.0], [0.0, 12.0, 10.0]],
            ),
            // Diagonal sawtooth: exactly 1 vertex pokes 0.15 m inside x=8.0 (centroid stays outside).
            mk_tagged(
                Section1RoadRole::Offroad,
                [[7.85, 4.0, 10.15], [14.0, 2.0, 10.15], [14.0, 7.0, 10.15]],
            ),
            // Clean butt-joint touching the exact x=8.0 edge must survive.
            mk_tagged(
                Section1RoadRole::Offroad,
                [[8.0, 2.0, 10.05], [14.0, 5.0, 10.05], [8.0, 8.0, 10.05]],
            ),
        ]);
        assert_eq!(kept.len(), 3);
        assert!(
            kept.iter().all(|t| (t.tri.pos[0][0] - 7.85).abs() > 1e-3),
            "1-vertex diagonal sawtooth poking 0.15 m into MainRoad must be dropped"
        );
        assert!(
            kept.iter().any(|t| (t.tri.pos[0][0] - 8.0).abs() < 1e-3),
            "clean butt-joint triangle touching x=8.0 must survive"
        );
    }

    #[test]
    fn masked_gravel_and_snow_roads_keep_full_width_in_section1_while_tarmac_splits() {
        use wrcg_formats::prm::PrmMatValue;
        let mut terrain = flat_test_terrain();
        terrain.positions = vec![
            [-16.0, -16.0, 10.0],
            [32.0, -16.0, 10.0],
            [32.0, 32.0, 10.0],
            [-16.0, 32.0, 10.0],
        ];
        let sampler = TerrainSurfaceSampler::build(
            &terrain.positions,
            &terrain.triangles,
            &terrain.tri_layers,
        );
        let fs = WrcgFs::new(
            std::path::PathBuf::from("__missing_install__"),
            std::path::PathBuf::from("__missing_cache__"),
        );
        let (cols, rows) = (9usize, 5usize);
        let full_tris = (cols - 1) * (rows - 1) * 2;
        let outer_tris = 2 * (rows - 1) * 2;

        for (uri, expect_full) in [
            (
                "DATA:/GRAPH/ROADS_PROCEDURAL/GRAVEL/TEXTURES/RS_GRAVEL_02_DIFF.PTX",
                true,
            ),
            (
                "DATA:/GRAPH/ROADS_PROCEDURAL/SNOW/TEXTURES/RS_SNOW_BLUE_01_DIFF.PTX",
                true,
            ),
            (
                "DATA:/GRAPH/ROADS_PROCEDURAL/ASPHALT/TEXTURES/RS_ASPHALT_01_DIFF.PTX",
                false,
            ),
        ] {
            let mut asset = synthetic_two_submesh_road_asset(
                cols,
                rows,
                1.0,
                "COMMON/LEVELS/TEST/ROADBUILDSTEP/ROAD_03.1.PRM",
                true,
            );
            for mat in &mut asset.prm.materials {
                mat.properties.insert(
                    "MaterialMap1".to_string(),
                    PrmMatValue::Str(uri.to_string()),
                );
            }
            let assets = [asset];
            let conformer = crate::pipeline_pkg::build_prm_junction_conformer(&assets, &[]);
            let scene = RoadBakeScene::build(&RoadBakeSceneInput {
                prm_assets: &assets,
                route: &[],
                terrain: &terrain,
                raw_terrain_sampler: &sampler,
                wrcg_fs: &fs,
                conformer: &conformer,
                road_albedo: 1.0,
                tyre_marks: false,
            });
            if expect_full {
                assert_eq!(
                    scene.section1_tris.len(),
                    full_tris,
                    "{uri} must keep full c0..c8 width in Section 1"
                );
                assert!(
                    scene.section0_shoulder_tris.is_empty(),
                    "{uri} must not split outer columns into Section 0"
                );
                let min_u = scene
                    .section1_tris
                    .iter()
                    .flat_map(|t| t.uv0.iter().map(|uv| uv[0]))
                    .fold(f32::INFINITY, f32::min);
                let max_u = scene
                    .section1_tris
                    .iter()
                    .flat_map(|t| t.uv0.iter().map(|uv| uv[0]))
                    .fold(f32::NEG_INFINITY, f32::max);
                assert!(min_u.abs() < 1e-3 && (max_u - 1.0).abs() < 1e-3);
            } else {
                assert_eq!(
                    scene.section1_tris.len(),
                    full_tris - outer_tris,
                    "{uri} tarmac must continue splitting outer columns"
                );
                assert_eq!(scene.section0_shoulder_tris.len(), outer_tris);
            }
        }
    }

    #[test]
    fn world_space_cobblestone_plaza_keeps_outer_shoulder_columns_in_section1() {
        use wrcg_formats::prm::PrmMatValue;
        let mut terrain = flat_test_terrain();
        terrain.positions = vec![
            [-16.0, -16.0, 10.0],
            [32.0, -16.0, 10.0],
            [32.0, 32.0, 10.0],
            [-16.0, 32.0, 10.0],
        ];
        let sampler = TerrainSurfaceSampler::build(
            &terrain.positions,
            &terrain.triangles,
            &terrain.tri_layers,
        );
        let fs = WrcgFs::new(
            std::path::PathBuf::from("__missing_install__"),
            std::path::PathBuf::from("__missing_cache__"),
        );
        let rows = 5usize;
        let cols = 9usize;

        let build_plaza_asset = |world_uri: &str, vc_red: u8| {
            let mut asset = synthetic_two_submesh_road_asset(
                cols,
                rows,
                1.0,
                "COMMON/LEVELS/PT/ROADBUILDSTEP/PT2_SS4_ROAD_15.PRM",
                true,
            );
            for mat in &mut asset.prm.materials {
                mat.properties.insert(
                    "MaterialWorldMap".to_string(),
                    PrmMatValue::Str(world_uri.to_string()),
                );
            }
            for sub in &mut asset.prm.sections[0].lods[0].submeshes {
                sub.colors_raw = vec![[vc_red, 0, 0, 255]; sub.positions.len()];
            }
            asset
        };

        // vc.R = 255 + WS_COBBLESTONE -> keep ALL 8 columns (inner + outer shoulders) in Section 1.
        let cobble_full =
            build_plaza_asset("DATA:/ROADS/WS_COBBLESTONE_SANDY_BROWN_01_DIFF.PTX", 255);
        let assets_full = [cobble_full];
        let conf_full = crate::pipeline_pkg::build_prm_junction_conformer(&assets_full, &[]);
        let scene_full = RoadBakeScene::build(&RoadBakeSceneInput {
            prm_assets: &assets_full,
            route: &[],
            terrain: &terrain,
            raw_terrain_sampler: &sampler,
            wrcg_fs: &fs,
            conformer: &conf_full,
            road_albedo: 1.0,
            tyre_marks: false,
        });
        assert_eq!(
            scene_full.section1_tris.len(),
            (cols - 1) * (rows - 1) * 2,
            "uniform world-space cobblestone plaza must keep all columns in Section 1"
        );
        assert!(
            scene_full.section0_shoulder_tris.is_empty(),
            "uniform world-space cobblestone plaza must not split shoulders into Section 0"
        );

        // Low vc.R (128) or non-paving WS_GRAVEL still splits outer shoulders to Section 0.
        for (world_uri, vc_red) in [
            ("DATA:/ROADS/WS_COBBLESTONE_SANDY_BROWN_01_DIFF.PTX", 128),
            ("DATA:/ROADS/WS_GRAVEL_SANDY_01_DIFF.PTX", 255),
        ] {
            let assets = [build_plaza_asset(world_uri, vc_red)];
            let conf = crate::pipeline_pkg::build_prm_junction_conformer(&assets, &[]);
            let scene = RoadBakeScene::build(&RoadBakeSceneInput {
                prm_assets: &assets,
                route: &[],
                terrain: &terrain,
                raw_terrain_sampler: &sampler,
                wrcg_fs: &fs,
                conformer: &conf,
                road_albedo: 1.0,
                tyre_marks: false,
            });
            assert_eq!(
                scene.section0_shoulder_tris.len(),
                2 * (rows - 1) * 2,
                "uri={world_uri} vc_red={vc_red} should still split outer shoulder columns"
            );
        }
    }

    #[test]
    fn rasterize_albedo_blends_shoulder_in_linear_rgb_without_boundary_cliff() {
        let dim = 512usize;
        let tile = [64.0, 64.0, 32.0];
        let tile_pixel_luma = |buf: &[u8], wx: f32, wy: f32| -> f32 {
            let px = (((wx - tile[0]) * dim as f32 / tile[2]).floor() as usize).min(dim - 1);
            let py = (((wy - tile[1]) * dim as f32 / tile[2]).floor() as usize).min(dim - 1);
            let o = (py * dim + px) * 4;
            0.2126 * f32::from(buf[o])
                + 0.7152 * f32::from(buf[o + 1])
                + 0.0722 * f32::from(buf[o + 2])
        };
        // High-contrast tarmac fringe midpoint (wx_center = 64.15625, fringe ~= 0.531,
        // edge_tint_blend = 0.0) proves linear RGB blending (~153 sRGB) vs raw sRGB (~125 sRGB).
        let mut tarmac_scene = simple_scene(road_quad(64.0, 72.0, 64.0, 84.0, [1.0; 3]), false);
        tarmac_scene.diffuse_textures[0] = flat_tex([200, 200, 200]);
        let mut tarmac_albedo = vec![40u8; dim * dim * 4];
        for px in tarmac_albedo.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        let mut normal = vec![255u8; (dim / 2) * (dim / 2) * 4];
        for px in normal.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[128, 128, 255, 255]);
        }
        tarmac_scene.apply_tile_overlay(
            tile,
            dim as u32,
            (dim / 2) as u32,
            &mut tarmac_albedo,
            &mut normal,
        );
        let mut sum_mid = 0.0f32;
        for y in 65..84 {
            sum_mid += tile_pixel_luma(&tarmac_albedo, 64.15, y as f32);
        }
        let mean_mid = sum_mid / 19.0;
        assert!(
            (142.0..=164.0).contains(&mean_mid),
            "expected linear RGB midpoint ~153 (not sRGB ~125), got {mean_mid:.2}"
        );

        // Matching calibrated Mexico sandy gravel (167, 146, 124 -> tamed to ~0.160 linear luma)
        // across Section 1 <-> Section 0 boundary stays continuous with zero brightness cliff even
        // with green terrain mean set.
        let sand = [167u8, 146, 124];
        let mut sand_cal = [sand[0], sand[1], sand[2], 255];
        compress_chalky_non_snow_road_albedo(&mut sand_cal, RoadSurfaceClass::GravelOrDirt);
        let mut gravel_scene = simple_scene(road_quad(64.0, 72.0, 64.0, 84.0, [1.0; 3]), false)
            .with_surface_class(RoadSurfaceClass::GravelOrDirt)
            .with_terrain_mean_linear_rgb(Some([0.06, 0.14, 0.04]));
        gravel_scene.diffuse_textures[0] = flat_tex(sand);
        let (scales, lumas) = compute_overlay_diffuse_calibration(
            &gravel_scene.diffuse_textures,
            RoadSurfaceClass::GravelOrDirt,
        );
        gravel_scene.overlay_diffuse_scales = scales;
        gravel_scene.overlay_diffuse_interior_luma = lumas;
        let sec1 = vec![
            Section1RoadTri {
                pos: [[66.0, 64.0, 0.0], [72.0, 64.0, 0.0], [72.0, 84.0, 0.0]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.15, 0.0], [1.0, 0.0], [1.0, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.5; 3],
                material_slot: 0,
            },
            Section1RoadTri {
                pos: [[66.0, 64.0, 0.0], [72.0, 84.0, 0.0], [66.0, 84.0, 0.0]],
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: [[0.15, 0.0], [1.0, 1.0], [0.15, 1.0]],
                outer_weight: [0.0; 3],
                edge_u: [0.5; 3],
                material_slot: 0,
            },
        ];
        gravel_scene.section1_grid = build_section1_grid(&sec1);
        gravel_scene.section1_tris = sec1;
        let mut gravel_albedo = vec![0u8; dim * dim * 4];
        for px in gravel_albedo.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&sand_cal);
        }
        gravel_scene.apply_tile_overlay(
            tile,
            dim as u32,
            (dim / 2) as u32,
            &mut gravel_albedo,
            &mut normal,
        );
        let inside = tile_pixel_luma(&gravel_albedo, 66.25, 74.0);
        let shoulder = tile_pixel_luma(&gravel_albedo, 65.75, 74.0);
        let outside = tile_pixel_luma(&gravel_albedo, 64.25, 74.0);
        let expected = 0.2126 * f32::from(sand_cal[0])
            + 0.7152 * f32::from(sand_cal[1])
            + 0.0722 * f32::from(sand_cal[2]);
        let cal_lin_luma = mean_linear_luma_rgba8(&sand_cal);
        assert!(
            (0.15..=0.17).contains(&cal_lin_luma),
            "expected calibrated MX gravel linear luma in [0.15, 0.17], got {cal_lin_luma:.4}"
        );
        assert!(
            (inside - expected).abs() <= 1.5
                && (shoulder - inside).abs() <= 1.5
                && (outside - shoulder).abs() <= 1.5,
            "expected seamless linear sandy gravel across Sec1<->Sec0: inside={inside:.1} shoulder={shoulder:.1} outside={outside:.1} expected={expected:.1}"
        );
    }

    #[test]
    fn masked_gravel_outer_edge_drapes_flush_to_terrain_and_keeps_inner_track_untouched() {
        let mk = |pos: [[f32; 3]; 3], uv0: [[f32; 2]; 3], material_slot: u16| Section1RoadTri {
            pos,
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0,
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot,
        };
        // Flat terrain at z = 10.0 spanning x = [-2, 14], y = [-2, 14].
        let pos = [
            [-2.0, -2.0, 10.0],
            [14.0, -2.0, 10.0],
            [14.0, 14.0, 10.0],
            [-2.0, 14.0, 10.0],
        ];
        let sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2], [0, 2, 3]], &[0, 0]);
        let mut scene = RoadBakeScene {
            surface_class: RoadSurfaceClass::GravelOrDirt,
            road_variant_classes: vec![RoadSurfaceClass::GravelOrDirt, RoadSurfaceClass::Tarmac],
            planar_intersection_slot: Some(2),
            section1_tris: vec![
                // 0: Flat flush plateau (u = 0.0, 0.073 Greece, 0.092) hovering +10 cm over z = 10.0.
                mk(
                    [[0.0, 0.0, 10.10], [1.0, 0.0, 10.10], [2.0, 2.0, 10.10]],
                    [[0.0, 0.0], [0.073, 0.0], [0.092, 1.0]],
                    0,
                ),
                // 1: Taper band (u = 0.125) plus inner track boundary/interior (u = 0.165, 0.80).
                mk(
                    [[2.0, 0.0, 10.10], [3.0, 0.0, 10.10], [6.0, 4.0, 10.10]],
                    [[0.125, 0.0], [0.165, 0.0], [0.80, 1.0]],
                    0,
                ),
                // 2: Right edge (u = 1.0), cliff/bridge drop (0.60 m > 0.55 m stays flat at orig_z),
                // and cutbank lift clamp.
                mk(
                    [[8.0, 0.0, 10.10], [9.0, 2.0, 10.60], [10.0, 4.0, 9.70]],
                    [[1.0, 0.0], [1.0, 0.5], [1.0, 1.0]],
                    0,
                ),
                // 3: Anti-plunge check over a 0.5 m bump (orig_z = 9.95 within +0.15 m of 10.0).
                mk(
                    [[4.0, 2.0, 9.95], [5.0, 2.0, 9.95], [6.0, 2.0, 9.95]],
                    [[0.05, 0.0], [0.12, 0.0], [0.165, 0.0]],
                    0,
                ),
                // 4: Tarmac slot hovering +10 cm at u = 0.0 / 1.0 (must stay untouched).
                mk(
                    [[0.0, 6.0, 10.10], [8.0, 6.0, 10.10], [8.0, 10.0, 10.10]],
                    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
                    1,
                ),
                // 5: Planar intersection slot at u = 0.0 (must stay untouched).
                mk(
                    [[0.0, 10.0, 10.10], [2.0, 10.0, 10.10], [2.0, 12.0, 10.10]],
                    [[0.0, 0.0], [0.05, 0.0], [0.05, 0.1]],
                    2,
                ),
            ],
            ..RoadBakeScene::default()
        };
        assert!(scene.has_masked_section1_outer_edges());
        scene.conform_masked_section1_outer_edges_to_terrain(&sampler);

        let zs = |ti: usize| scene.section1_tris[ti].pos.map(|p| p[2]);
        assert!(zs(0).into_iter().all(|z| (z - 10.003).abs() < 1e-5));
        let [z_125, z_165, z_80] = zs(1);
        assert!(z_125 > 10.003 && z_125 < 10.10, "u=0.125 got {z_125}");
        assert!((z_165 - 10.10).abs() < 1e-6 && (z_80 - 10.10).abs() < 1e-6);
        let [z_r, z_drop, z_lift] = zs(2);
        assert!((z_r - 10.003).abs() < 1e-5);
        assert!((z_drop - 10.60).abs() < 1e-5 && (z_lift - 9.85).abs() < 1e-5);
        let [z_ap0, z_ap1, z_ap_in] = zs(3);
        assert!((z_ap0 - 10.003).abs() < 1e-5 && (z_ap1 - 10.003).abs() < 1e-5);
        assert!((z_ap_in - 9.95).abs() < 1e-6);
        assert!(zs(4).into_iter().all(|z| (z - 10.10).abs() < 1e-6));
        assert!(zs(5).into_iter().all(|z| (z - 10.10).abs() < 1e-6));
    }

    #[test]
    fn conform_masked_section1_is_idempotent_and_protects_cliff_drop_offs() {
        let mk = |pos: [[f32; 3]; 3], uv0: [[f32; 2]; 3]| Section1RoadTri {
            pos,
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0,
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot: 0,
        };
        let pos = [
            [-2.0, -2.0, 10.0],
            [14.0, -2.0, 10.0],
            [14.0, 14.0, 10.0],
            [-2.0, 14.0, 10.0],
        ];
        let sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2], [0, 2, 3]], &[0, 0]);
        let mut scene = RoadBakeScene {
            surface_class: RoadSurfaceClass::Snow,
            road_variant_classes: vec![RoadSurfaceClass::Snow],
            section1_outer_drape: vec![OuterEdgeDrape::Eligible; 2],
            section1_tris: vec![
                // 0: 0.30 m shoulder drop (drapes flush), 0.45 m partial cliff fade, 2.50 m cliff drop (flat).
                mk(
                    [[0.0, 0.0, 10.303], [2.0, 0.0, 10.453], [4.0, 0.0, 12.503]],
                    [[0.0, 0.0], [0.0, 0.5], [0.0, 1.0]],
                ),
                // 1: Taper band (u = 0.125) whose repeated call must NOT compound downward.
                mk(
                    [[6.0, 0.0, 10.303], [8.0, 0.0, 10.303], [10.0, 2.0, 10.303]],
                    [[0.125, 0.0], [0.165, 0.0], [0.50, 1.0]],
                ),
            ],
            ..RoadBakeScene::default()
        };
        scene.conform_masked_section1_outer_edges_to_terrain(&sampler);
        let pass1_pos: Vec<_> = scene.section1_tris.iter().map(|t| t.pos).collect();
        let pass1_nrm: Vec<_> = scene.section1_tris.iter().map(|t| t.nrm).collect();
        assert!((pass1_pos[0][0][2] - 10.003).abs() < 1e-5);
        assert!(
            pass1_pos[0][1][2] > 10.003 && pass1_pos[0][1][2] < 10.453,
            "0.45 m drop should partially fade, got {}",
            pass1_pos[0][1][2]
        );
        assert!(
            (pass1_pos[0][2][2] - 12.503).abs() < 1e-5,
            "2.50 m cliff drop must remain flat at road grade, got {}",
            pass1_pos[0][2][2]
        );
        assert!(
            pass1_pos[1][0][2] > 10.003 && pass1_pos[1][0][2] < 10.303,
            "taper vertex must drape partway, got {}",
            pass1_pos[1][0][2]
        );

        // Pass 2 must be 100% idempotent (zero double-drop).
        scene.conform_masked_section1_outer_edges_to_terrain(&sampler);
        let pass2_pos: Vec<_> = scene.section1_tris.iter().map(|t| t.pos).collect();
        let pass2_nrm: Vec<_> = scene.section1_tris.iter().map(|t| t.nrm).collect();
        assert_eq!(pass1_pos, pass2_pos, "second drape call must be idempotent");
        assert_eq!(
            pass1_nrm, pass2_nrm,
            "second drape call must preserve normals"
        );
    }

    #[test]
    fn masked_gravel_outer_edge_stays_flush_at_3mm_without_crest_chord_hoist() {
        let mk = |pos: [[f32; 3]; 3], uv0: [[f32; 2]; 3]| Section1RoadTri {
            pos,
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0,
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot: 0,
        };
        let (nx, ny) = (29usize, 9usize);
        let mut pos = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            let y = -2.0 + iy as f32 * 0.5;
            for ix in 0..nx {
                let x = ix as f32 * 0.5;
                let z = if (x - 1.5).abs() < 1e-4 && y.abs() < 1e-4 {
                    10.025
                } else {
                    10.0
                };
                pos.push([x, y, z]);
            }
        }
        let mut tris = Vec::with_capacity((nx - 1) * (ny - 1) * 2);
        for iy in 0..(ny - 1) {
            for ix in 0..(nx - 1) {
                let a = (iy * nx + ix) as u32;
                let b = a + 1;
                let c = a + nx as u32;
                let d = c + 1;
                tris.push([a, b, d]);
                tris.push([a, d, c]);
            }
        }
        let layers = vec![0u8; tris.len()];
        let sampler = TerrainSurfaceSampler::build(&pos, &tris, &layers);
        let mut scene = RoadBakeScene {
            surface_class: RoadSurfaceClass::GravelOrDirt,
            road_variant_classes: vec![RoadSurfaceClass::GravelOrDirt],
            section1_outer_drape: vec![OuterEdgeDrape::Eligible; 2],
            section1_tris: vec![
                mk(
                    [[0.0, 0.0, 10.05], [3.0, 0.0, 10.05], [1.5, 1.5, 10.05]],
                    [[0.0, 0.0], [0.0, 1.0], [0.06, 0.5]],
                ),
                mk(
                    [[10.0, 0.0, 10.05], [13.0, 0.0, 10.05], [11.5, 1.5, 10.05]],
                    [[0.0, 0.0], [0.0, 1.0], [0.06, 0.5]],
                ),
            ],
            ..RoadBakeScene::default()
        };
        scene.conform_masked_section1_outer_edges_to_terrain(&sampler);

        for ti in 0..2 {
            assert!(
                scene.section1_tris[ti]
                    .pos
                    .into_iter()
                    .all(|v| (v[2] - 10.003).abs() < 1e-5),
                "outer verts must stay flush at +3 mm with zero chord hoist, got {:?}",
                scene.section1_tris[ti].pos
            );
        }
    }

    #[test]
    fn seat_masked_section1_overlapping_open_boundaries_flattens_trimmed_staircase_onto_lower_leg()
    {
        let mk = |pos: [[f32; 3]; 3], edge_u: [f32; 3]| Section1RoadTri {
            pos,
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0, 0.0]; 3],
            outer_weight: [0.0; 3],
            edge_u,
            material_slot: 0,
        };
        let mut scene = RoadBakeScene::for_masked_seating_test(
            RoadSurfaceClass::GravelOrDirt,
            vec![
                // legB: lower continuous ribbon at z = 10.000 covering x=[0, 4], y=[0, 4].
                mk(
                    [[0.0, 0.0, 10.000], [4.0, 0.0, 10.000], [4.0, 4.0, 10.000]],
                    [0.0, 0.5, 0.5],
                ),
                mk(
                    [[0.0, 0.0, 10.000], [4.0, 4.0, 10.000], [0.0, 4.0, 10.000]],
                    [0.0, 0.5, 0.0],
                ),
                // legA: upper trimmed staircase strip hovering +45 mm above legB, with two
                // triangles sharing the interior diagonal (1,1)-(2,2) and open trimmed mid-ribbon
                // edges at u=0.24 / u=0.50 on x=1..2, y=1..2, plus an exterior c0 edge at u=0.0.
                mk(
                    [[1.0, 1.0, 10.045], [2.0, 1.0, 10.045], [2.0, 2.0, 10.045]],
                    [0.50, 0.24, 0.50],
                ),
                mk(
                    [[1.0, 1.0, 10.045], [2.0, 2.0, 10.045], [1.0, 2.0, 10.045]],
                    [0.50, 0.50, 0.24],
                ),
                // legC: non-overlapping single-ribbon strip at x=[10, 12], exterior u=0.0 edge
                // and open mid-ribbon edge at u=0.50 (no ribbon underneath -> must stay untouched).
                mk(
                    [
                        [10.0, 0.0, 10.045],
                        [12.0, 0.0, 10.045],
                        [12.0, 2.0, 10.045],
                    ],
                    [0.0, 0.50, 0.50],
                ),
                // legD: overlapping strip with open edge at u=0.0 (exterior c0 <= 0.092 -> untouched).
                mk(
                    [[2.5, 1.0, 10.045], [3.5, 1.0, 10.045], [3.5, 2.0, 10.045]],
                    [0.0, 0.0, 0.05],
                ),
            ],
        );
        scene.seat_masked_section1_overlapping_open_boundaries(&|_, _| Some(9.997));

        // legB underneath stays at 10.000.
        for ti in 0..2 {
            assert!(
                scene.section1_tris[ti]
                    .pos
                    .into_iter()
                    .all(|v| (v[2] - 10.000).abs() < 1e-6)
            );
        }
        // legA open mid-ribbon vertices (u=0.24 / u=0.50) flatten flush to legB + 2 mm (10.002).
        for ti in 2..4 {
            assert!(
                scene.section1_tris[ti]
                    .pos
                    .into_iter()
                    .all(|v| (v[2] - 10.002).abs() < 1e-5),
                "legA tri {ti} should drop to 10.002, got {:?}",
                scene.section1_tris[ti].pos
            );
        }
        // Single-ribbon legC and exterior-plateau legD remain untouched at 10.045.
        for ti in 4..6 {
            assert!(
                scene.section1_tris[ti]
                    .pos
                    .into_iter()
                    .all(|v| (v[2] - 10.045).abs() < 1e-6),
                "tri {ti} must stay untouched, got {:?}",
                scene.section1_tris[ti].pos
            );
        }
    }

    #[test]
    fn clamp_masked_bridge_section1_u_seals_bridge_aabb_and_elevated_curbs_without_touching_ground_road()
     {
        let mk = |pos: [[f32; 3]; 3], u: [f32; 3], edge_u: [f32; 3], material_slot: u16| {
            Section1RoadTri {
                pos,
                nrm: [[0.0, 0.0, 1.0]; 3],
                uv0: u.map(|x| [x, 0.0]),
                outer_weight: [0.0; 3],
                edge_u,
                material_slot,
            }
        };
        let pos = [
            [-5.0, -5.0, 10.0],
            [30.0, -5.0, 10.0],
            [30.0, 30.0, 10.0],
            [-5.0, 30.0, 10.0],
        ];
        let sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2], [0, 2, 3]], &[0, 0]);
        let bridge_aabbs = [([0.0, 0.0, 10.0], [6.0, 6.0, 10.5])];
        let mut scene = RoadBakeScene {
            surface_class: RoadSurfaceClass::GravelOrDirt,
            road_variant_classes: vec![RoadSurfaceClass::GravelOrDirt, RoadSurfaceClass::Tarmac],
            section1_outer_drape: vec![OuterEdgeDrape::Eligible; 5],
            section1_tris: vec![
                // 0: mc_04 low-clearance 20 mm left curb inside bridge AABB.
                mk(
                    [[1.0, 1.0, 10.02], [2.0, 1.0, 10.02], [2.0, 2.0, 10.02]],
                    [0.04, 0.50, 0.50],
                    [0.04, 0.50, 0.50],
                    0,
                ),
                // 1: 2.3 m elevated right curb outside bridge AABB.
                mk(
                    [[10.0, 1.0, 12.30], [12.0, 1.0, 12.30], [12.0, 2.0, 12.30]],
                    [0.96, 0.50, 0.50],
                    [0.04, 0.50, 0.50],
                    0,
                ),
                // 2: adjacent ground road outside bridge AABB.
                mk(
                    [[20.0, 1.0, 10.02], [22.0, 1.0, 10.02], [22.0, 2.0, 10.02]],
                    [0.04, 0.50, 0.50],
                    [0.04, 0.50, 0.50],
                    0,
                ),
                // 3: world-space planar UV inside bridge AABB (skip drape, keep UV untouched).
                mk(
                    [[3.0, 3.0, 10.02], [4.0, 3.0, 10.02], [4.0, 4.0, 10.02]],
                    [2.40, 2.50, 2.60],
                    [0.50, 0.50, 0.50],
                    0,
                ),
                // 4: unmasked Tarmac slot inside bridge AABB (untouched).
                mk(
                    [[1.0, 3.0, 10.02], [2.0, 3.0, 10.02], [2.0, 4.0, 10.02]],
                    [0.04, 0.50, 0.50],
                    [0.04, 0.50, 0.50],
                    1,
                ),
            ],
            ..RoadBakeScene::default()
        };

        assert_eq!(
            scene.clamp_masked_bridge_section1_u(&bridge_aabbs, &sampler),
            3
        );
        // Tri 0: left curb clamped 0.04 -> 0.12 and skipped.
        assert!((scene.section1_tris[0].uv0[0][0] - 0.12).abs() < 1e-6);
        assert!((scene.section1_tris[0].edge_u[0] - 0.12).abs() < 1e-6);
        assert!((scene.section1_tris[0].uv0[1][0] - 0.50).abs() < 1e-6);
        assert_eq!(scene.section1_outer_drape[0], OuterEdgeDrape::Skip);
        // Tri 1: elevated right curb clamped 0.96 -> 0.88 and skipped.
        assert!((scene.section1_tris[1].uv0[0][0] - 0.88).abs() < 1e-6);
        assert!((scene.section1_tris[1].edge_u[0] - 0.12).abs() < 1e-6);
        assert_eq!(scene.section1_outer_drape[1], OuterEdgeDrape::Skip);
        // Tri 2: ground road untouched.
        assert!((scene.section1_tris[2].uv0[0][0] - 0.04).abs() < 1e-6);
        assert!((scene.section1_tris[2].edge_u[0] - 0.04).abs() < 1e-6);
        assert_eq!(scene.section1_outer_drape[2], OuterEdgeDrape::Eligible);
        // Tri 3: planar UV preserved while drape is skipped.
        assert!((scene.section1_tris[3].uv0[0][0] - 2.40).abs() < 1e-6);
        assert!((scene.section1_tris[3].edge_u[0] - 0.50).abs() < 1e-6);
        assert_eq!(scene.section1_outer_drape[3], OuterEdgeDrape::Skip);
        // Tri 4: Tarmac slot untouched.
        assert!((scene.section1_tris[4].uv0[0][0] - 0.04).abs() < 1e-6);
        assert_eq!(scene.section1_outer_drape[4], OuterEdgeDrape::Eligible);
        // Second pass is idempotent.
        assert_eq!(
            scene.clamp_masked_bridge_section1_u(&bridge_aabbs, &sampler),
            0
        );
    }

    #[test]
    fn tarmac_outer_border_columns_always_split_into_section0_shoulder() {
        use wrcg_formats::prm::PrmMatValue;
        let mut terrain = flat_test_terrain();
        terrain.positions = vec![
            [-16.0, -16.0, 10.0],
            [32.0, -16.0, 10.0],
            [32.0, 32.0, 10.0],
            [-16.0, 32.0, 10.0],
        ];
        let sampler = TerrainSurfaceSampler::build(
            &terrain.positions,
            &terrain.triangles,
            &terrain.tri_layers,
        );
        let fs = WrcgFs::new(
            std::path::PathBuf::from("__missing_install__"),
            std::path::PathBuf::from("__missing_cache__"),
        );
        let (cols, rows) = (9usize, 5usize);
        let mut asset = synthetic_two_submesh_road_asset(
            cols,
            rows,
            1.0,
            "COMMON/LEVELS/FR/ROADBUILDSTEP/FR_SS1_ROAD_27.PRM",
            true,
        );
        for mat in &mut asset.prm.materials {
            mat.properties.insert(
                "MaterialMap1".to_string(),
                PrmMatValue::Str("DATA:/ROADS/RS_ASPHALT_USED_GRASS_DARKGREY_01_DIFF.PTX".into()),
            );
        }
        let assets = [asset];
        let conf = crate::pipeline_pkg::build_prm_junction_conformer(&assets, &[]);
        let scene = RoadBakeScene::build(&RoadBakeSceneInput {
            prm_assets: &assets,
            route: &[],
            terrain: &terrain,
            raw_terrain_sampler: &sampler,
            wrcg_fs: &fs,
            conformer: &conf,
            road_albedo: 1.0,
            tyre_marks: false,
        });
        let one_side_tris = (rows - 1) * 2;
        assert_eq!(
            scene.section0_shoulder_tris.len(),
            one_side_tris * 2,
            "both outer tarmac border columns (c0..c1 and c7..c8) must always split into Section 0"
        );
    }

    #[test]
    fn planar_orm_strip_preserves_variation_and_planar_uv_scales_by_u_span() {
        let (w, h) = (32u32, 32u32);
        let mut orm = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let ao = if (x + y) % 2 == 0 { 165u8 } else { 245u8 };
                let rough = if (x / 2 + y / 2) % 2 == 0 {
                    224u8
                } else {
                    235u8
                };
                orm[i..i + 4].copy_from_slice(&[ao, rough, 0, 255]);
            }
        }
        let (ow, oh, stitched) = build_planar_road_simple_orm_strip(w, h, &orm, 32).unwrap();
        assert_eq!((ow, oh), (32, 64));
        let min_ao = stitched
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[0])
            .min()
            .unwrap();
        let max_ao = stitched
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[0])
            .max()
            .unwrap();
        let min_r = stitched
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[1])
            .min()
            .unwrap();
        let max_r = stitched
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[1])
            .max()
            .unwrap();
        assert!(
            max_ao > min_ao + 10,
            "AO variation lost: {min_ao}..{max_ao}"
        );
        assert!(
            max_r > min_r + 2,
            "roughness variation lost: {min_r}..{max_r}"
        );

        let mk_tag = |pos: [[f32; 3]; 3], uv0: [[f32; 2]; 3], slot: u16, is_planar_uv: bool| {
            TaggedSection1Tri {
                asset_idx: 0,
                priority: 0,
                role: Section1RoadRole::MainRoad,
                is_intersection: is_planar_uv,
                has_explicit_road_slot: !is_planar_uv,
                is_planar_uv,
                outer_drape: OuterEdgeDrape::Skip,
                tri: Section1RoadTri {
                    pos,
                    nrm: [[0.0, 0.0, 1.0]; 3],
                    uv0,
                    outer_weight: [0.0; 3],
                    edge_u: [0.5; 3],
                    material_slot: slot,
                },
            }
        };
        let mut tagged = vec![
            mk_tag(
                [[0.0, 0.0, 0.0], [5.8, 0.0, 0.0], [0.0, 5.685, 0.0]],
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                0,
                false,
            ),
            mk_tag(
                [[0.0, 0.0, 0.0], [4.06, 0.0, 0.0], [0.0, 5.685, 0.0]],
                [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                1,
                true,
            ),
        ];
        let tile_uv_m = compute_planar_uv_tile_m(&tagged);
        rescale_planar_section1_uvs(&mut tagged, Some(1), tile_uv_m);
        assert!(
            (tagged[1].tri.uv0[1][0] - 1.0).abs() < 1e-4,
            "U tile must equal 5.8 * 0.70 = 4.06 m, got {:?}",
            tagged[1].tri.uv0[1]
        );
        assert!(
            (tagged[1].tri.uv0[2][1] - 1.0).abs() < 1e-4,
            "V tile must equal 5.685 m, got {:?}",
            tagged[1].tri.uv0[2]
        );
    }

    #[test]
    fn mixed_tarmac_gravel_junction_clamps_gravel_edge_flush_over_tarmac() {
        let tilt = [0.0, 0.2, 0.98_f32];
        let mk = |pos: [[f32; 3]; 3], uv0: [[f32; 2]; 3], material_slot: u16| Section1RoadTri {
            pos,
            nrm: [tilt; 3],
            uv0,
            outer_weight: [0.0; 3],
            edge_u: [0.5; 3],
            material_slot,
        };
        // Recessed s=0 terrain at z = 9.88 (-12 cm below the tarmac road at z = 10.00).
        let pos = [
            [-4.0, -4.0, 9.88],
            [16.0, -4.0, 9.88],
            [16.0, 16.0, 9.88],
            [-4.0, 16.0, 9.88],
        ];
        let sampler = TerrainSurfaceSampler::build(&pos, &[[0, 1, 2], [0, 2, 3]], &[0, 0]);
        let mut scene = RoadBakeScene {
            surface_class: RoadSurfaceClass::GravelOrDirt,
            road_variant_classes: vec![RoadSurfaceClass::GravelOrDirt, RoadSurfaceClass::Tarmac],
            section1_outer_drape: vec![OuterEdgeDrape::Eligible; 4],
            section1_tris: vec![
                // 0: Tarmac slab at z = 10.00 spanning x = [0, 6], y = [0, 4].
                mk(
                    [[0.0, 0.0, 10.00], [6.0, 0.0, 10.00], [6.0, 4.0, 10.00]],
                    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
                    1,
                ),
                // 1: Gravel outer edge vertices:
                //    - v0 at (3.0, 1.0): directly over tarmac (d=0.0 m) -> clamped >= 10.004, keeps orig_nrm.
                //    - v1 at (6.4, 0.0): abutting tarmac (d=0.40 m <= 0.60 m) -> clamped >= 10.004, keeps orig_nrm.
                //    - v2 at (8.0, 0.0): clear of tarmac (d=2.00 m > 0.60 m) -> drapes flush to 9.883.
                mk(
                    [[3.0, 1.0, 10.00], [6.4, 0.0, 10.00], [8.0, 0.0, 10.00]],
                    [[0.0, 0.0], [0.05, 0.0], [0.0, 1.0]],
                    0,
                ),
                // 2: Tarmac overpass slab at z = 10.50 spanning x = [0, 6], y = [8, 12].
                mk(
                    [[0.0, 8.0, 10.50], [6.0, 8.0, 10.50], [6.0, 12.0, 10.50]],
                    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
                    1,
                ),
                // 3: Gravel edge underneath tarmac overpass (|10.50 - 10.00| = 0.50 > 0.45 m):
                //    must ignore the overhead tarmac slab and drape flush to s0 + 3 mm (9.883).
                mk(
                    [[3.0, 9.0, 10.00], [3.5, 9.0, 10.00], [4.0, 10.0, 10.00]],
                    [[0.0, 0.0], [0.0, 0.5], [0.5, 1.0]],
                    0,
                ),
            ],
            ..RoadBakeScene::default()
        };
        scene.conform_masked_section1_outer_edges_to_terrain(&sampler);

        let p1 = scene.section1_tris[1].pos;
        let n1 = scene.section1_tris[1].nrm;
        assert!(
            (p1[0][2] - 10.004).abs() < 1e-5,
            "overlapping gravel edge must clamp to tarmac+4mm, got {}",
            p1[0][2]
        );
        assert!(
            (p1[1][2] - 10.004).abs() < 1e-5,
            "abutting gravel edge (0.40 m) must clamp to tarmac+4mm, got {}",
            p1[1][2]
        );
        assert!(
            (p1[2][2] - 9.883).abs() < 1e-5,
            "gravel edge 2.0 m from tarmac must drape flush to s0+3mm, got {}",
            p1[2][2]
        );
        assert_eq!(n1[0], tilt, "tarmac-clamped vertex must keep orig_nrm");
        assert_eq!(n1[1], tilt, "tarmac-clamped vertex must keep orig_nrm");
        assert!(
            (scene.section1_tris[3].pos[0][2] - 9.883).abs() < 1e-5,
            "gravel under tarmac overpass (|dz|=0.50 > 0.45 m) must drape flush to s0+3mm, got {}",
            scene.section1_tris[3].pos[0][2]
        );
        // Pass 2 must be idempotent.
        let pass1 = scene.section1_tris.clone();
        scene.conform_masked_section1_outer_edges_to_terrain(&sampler);
        for (a, b) in pass1.iter().zip(&scene.section1_tris) {
            assert_eq!(a.pos, b.pos);
            assert_eq!(a.nrm, b.nrm);
        }
    }

    #[test]
    fn mixed_tarmac_gravel_junction_drops_swallowed_section0_shoulder_tris() {
        let mk = |pos: [[f32; 3]; 3], material_slot: u16| Section1RoadTri {
            pos,
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            outer_weight: [0.0, 1.0, 1.0],
            edge_u: [0.0; 3],
            material_slot,
        };
        let gravel_and_tarmac = vec![RoadSurfaceClass::GravelOrDirt, RoadSurfaceClass::Tarmac];
        let section1 = vec![
            mk([[0.0, 0.0, 10.0], [4.0, 0.0, 10.0], [0.0, 4.0, 10.0]], 0),
            mk([[10.0, 0.0, 10.0], [14.0, 0.0, 10.0], [10.0, 4.0, 10.0]], 1),
        ];
        let shoulders = vec![
            // Inside gravel Section 1 tri within |dz| <= 0.45 m -> dropped.
            mk([[0.5, 0.5, 10.20], [1.5, 0.5, 10.20], [0.5, 1.5, 10.20]], 1),
            // Centroid 0.15 m outside gravel bottom edge (<= 0.25 m XY) -> dropped.
            mk(
                [[0.0, -0.15, 10.0], [2.0, -0.15, 10.0], [1.0, -0.15, 10.0]],
                1,
            ),
            // Away from gravel along tarmac (> 0.25 m XY) -> kept.
            mk([[10.5, 0.5, 10.0], [11.5, 0.5, 10.0], [10.5, 1.5, 10.0]], 1),
            // Overpass shoulder above gravel (|dz| = 0.80 > 0.45 m) -> kept.
            mk([[0.5, 0.5, 10.80], [1.5, 0.5, 10.80], [0.5, 1.5, 10.80]], 1),
        ];
        let kept = filter_section0_shoulder_under_gravel(
            shoulders.clone(),
            &section1,
            &gravel_and_tarmac,
            None,
            RoadSurfaceClass::Tarmac,
        );
        assert_eq!(kept.len(), 2);
        assert!((kept[0].pos[0][0] - 10.5).abs() < 1e-5);
        assert!((kept[1].pos[0][2] - 10.80).abs() < 1e-5);

        // Pure-tarmac scene keeps every shoulder triangle untouched.
        let tarmac_only = filter_section0_shoulder_under_gravel(
            shoulders.clone(),
            &section1[1..],
            &gravel_and_tarmac,
            None,
            RoadSurfaceClass::Tarmac,
        );
        assert_eq!(tarmac_only.len(), shoulders.len());
    }

    #[test]
    fn overlapping_branch_shoulder_is_suppressed_beneath_other_section1_tri() {
        let mk = |pos: [[f32; 3]; 3], outer_weight: [f32; 3], material_slot: u16| Section1RoadTri {
            pos,
            nrm: [[0.0, 0.0, 1.0]; 3],
            uv0: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            outer_weight,
            edge_u: [0.0; 3],
            material_slot,
        };
        let sec1 = vec![mk(
            [[0.0, 0.0, 10.0], [4.0, 0.0, 10.0], [0.0, 4.0, 10.0]],
            [0.0; 3],
            0,
        )];
        let shoulders = vec![
            // Intersecting branch shoulder with centroid strictly inside `sec1` -> dropped.
            mk(
                [[0.5, 0.5, 10.005], [1.5, 0.5, 10.005], [0.5, 1.5, 10.005]],
                [0.0, 1.0, 1.0],
                1,
            ),
            // Intersecting branch shoulder with one outer tip poking +5 mm inside `sec1` -> tip
            // clamped to `z_sec1 - 0.010 m`, outside vertices untouched.
            mk(
                [
                    [-1.0, 0.5, 10.005],
                    [-0.5, -0.5, 10.005],
                    [0.5, 0.5, 10.005],
                ],
                [0.0, 0.0, 1.0],
                1,
            ),
            // Normal adjacent shoulder touching `sec1` only along `y = 0` boundary -> untouched.
            mk(
                [[0.0, 0.0, 10.0], [4.0, 0.0, 10.0], [2.0, -2.0, 9.95]],
                [0.0, 0.0, 1.0],
                0,
            ),
            // Overpass shoulder above `sec1` (|dz| = 0.80 > 0.45 m) -> untouched.
            mk(
                [[0.5, 0.5, 10.80], [1.5, 0.5, 10.80], [0.5, 1.5, 10.80]],
                [0.0, 1.0, 1.0],
                1,
            ),
        ];
        let out = suppress_section0_shoulder_over_section1(shoulders, &sec1);
        assert_eq!(out.len(), 3);
        // Tip vertex inside `sec1` recessed below `z_sec1` by 10 mm; outside vertices preserved.
        assert!((out[0].pos[0][2] - 10.005).abs() < 1e-5);
        assert!((out[0].pos[1][2] - 10.005).abs() < 1e-5);
        assert!((out[0].pos[2][2] - 9.990).abs() < 1e-5);
        // Adjacent boundary-sharing shoulder untouched.
        assert!((out[1].pos[0][2] - 10.0).abs() < 1e-5);
        assert!((out[1].pos[2][2] - 9.95).abs() < 1e-5);
        // Overpass shoulder untouched.
        assert!((out[2].pos[0][2] - 10.80).abs() < 1e-5);
    }

    #[test]
    fn dropped_section0_shoulder_preserves_source_road_material_slot() {
        assert_eq!(kept_section1_slot(false, false, Some(6), 5), 5);
        assert_eq!(kept_section1_slot(false, true, Some(6), 5), 5);
        assert_eq!(kept_section1_slot(true, true, Some(6), 5), 6);
        assert_eq!(kept_section1_slot(true, false, Some(6), 5), 5);
    }
}
