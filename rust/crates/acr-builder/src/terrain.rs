use anyhow::Result;
use glam::Vec3;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use ue_asset::texture2d::{MipStorage, Texture2DMip, build_bc1_mip_chain};
use wrcg_formats::plm::PlmTerrainLayer;
use wrcg_formats::route::RoutePoint;
use wrcg_formats::terrain_extract::{ExtractedTerrain, PwsSplatTile};

pub const TILE_SIZE_M: f32 = 128.0;
pub const SNOW_CHROMA: f32 = 0.15;
pub const SNOW_TARGET_SRGB_MEAN: f32 = 0.86;
/// Unit-luminance cool sky-snow tint matching Sweden's `RoadSimple` (`[186, 207, 214]`) and
/// `PWS` macro (`[203, 223, 229]`) hues (derived from sRGB `[192, 212, 222]`).
pub const SNOW_TINT_RGB: [f32; 3] = [0.921, 1.017, 1.065];

const CONFORM_GRID_CELL_M: f32 = 8.0;
const CONFORM_SHOULDER_M: f32 = 2.5;
/// Tight upward-lift feather (meters) strictly for roadside ground-resting props (`dz > 0`)
/// so snowbanks/rocks at `d = 0.54..1.32 m` never float upward while terrain vertices retain the
/// monotonic `2.5 m` [`CONFORM_SHOULDER_M`] feather.
const CONFORM_PROP_SKIRT_LIFT_DIST_M: f32 = 1.0;
/// Shallow downward deficit (meters) used to suppress upward terrain lifting inside retaining-wall
/// footprints while allowing shallow deck-edge pockets to meet the asphalt cleanly.
const CONFORM_MAX_UPWARD_LIFT_M: f32 = 0.45;
/// Maximum downward deficit (meters) lifted at full strength outside retaining-wall zones
/// before C1 smoothstep fading to zero at [`CONFORM_SHOULDER_LIFT_FADE_END_M`].
const CONFORM_MAX_SHOULDER_LIFT_M: f32 = 1.10;
/// Downward deficit (meters) where shoulder upward lifting smoothly finishes fading to zero
/// (bridges/viaducts `>= 2.20 m` remain completely untouched).
const CONFORM_SHOULDER_LIFT_FADE_END_M: f32 = 2.20;
/// Excess height above road edge (meters) where moderate roadside banks/snowbanks transition
/// from the wide `2.5 m` verge feather to the tighter [`CONFORM_HIGH_BANK_SKIRT_M`] ease-out.
const CONFORM_HIGH_BANK_START_M: f32 = 0.25;
/// Excess height above road edge (meters) where the tighter embankment skirt reaches full weight.
const CONFORM_HIGH_BANK_FULL_M: f32 = 0.45;
/// Tight downward skirt (meters) for moderate elevated embankments/snowbanks (`se_02`, `se_06`)
/// so terrain rising behind roadside snowbanks is never scooped into a dark recessed trough.
const CONFORM_HIGH_BANK_SKIRT_M: f32 = 1.25;
/// Excess height above road edge (meters) where steep open-air canyon walls begin blending back
/// to the full `2.5 m` shoulder feather so sheer cliff faces do not snap vertically beside asphalt.
const CONFORM_CANYON_WALL_START_M: f32 = 2.50;
/// Excess height above road edge (meters) where open-air canyon walls use the full `2.5 m` feather.
const CONFORM_CANYON_WALL_FULL_M: f32 = 4.00;
/// Horizontal exclusion/recess margin (meters) around retaining wall footprints. With adaptive
/// `0.5 m` terrain right up to walls, `0.75 m` clears residual bay/corner toes without gouging
/// elevated yards/driveways behind the wall.
const CONFORM_WALL_MARGIN_M: f32 = 0.75;
/// Minimum segment length (meters) for a wall face plane to override a closer perpendicular
/// pilaster side face on vertices in the front wall toe band.
const CONFORM_WALL_FRONT_FACE_MIN_LEN_M: f32 = 0.40;
/// Distance slack (meters) allowing a main masonry front face plane to win over a slightly closer
/// perpendicular pilaster/return edge in the wall toe band.
const CONFORM_WALL_FRONT_FACE_TIE_M: f32 = 0.25;
/// Horizontal distance (meters) behind a battered retaining-wall face plane before terrain is
/// treated as protected uphill backfill.
const CONFORM_WALL_BEHIND_FACE_M: f32 = 0.05;
/// Radius (meters) used to gather the true local minimum wall toe Z across a wall column.
const CONFORM_WALL_TOE_RADIUS_M: f32 = 0.85;
/// Radius (meters) used to propagate front-toe minimum Z / crest maximum Z across a wall column.
const CONFORM_WALL_COLUMN_RADIUS_M: f32 = 1.0;
const CONFORM_WALL_GRID_CELL_M: f32 = 2.0;
const CONFORM_WALL_TOE_CELL_M: f32 = 1.0;
/// Minimum recess (meters) below wall toe / road reference Z applied to low/road-side terrain
/// vertices inside [`CONFORM_WALL_MARGIN_M`] of a retaining wall footprint.
const CONFORM_WALL_RECESS_M: f32 = 0.20;
/// Vertical crest-protection band (meters): terrain vertices with raw height
/// `>= wall_crest_z - 0.50 m` are elevated yards/driveways/backfill and are never recessed.
const CONFORM_WALL_CREST_PROTECT_M: f32 = 0.50;
/// Maximum vertical wall-column span (meters) over which [`RoadShoulderConformer::recompute_wall_column_toe_z`]
/// propagates shared `base_z` / `crest_z` across stacked strips (`es_06`, `es_09`, `fr_10` are
/// `<= 6.5 m`, single-tier `it_07` retaining walls `<= 8.76 m`). Taller multi-tier or ramping
/// battered hairpin walls (`mc_05` `20 m`, `mc_09` `31 m`) retain per-triangle bounds so lower
/// toes never smear onto upper decks.
const CONFORM_WALL_LOCAL_COLUMN_HEIGHT_M: f32 = 10.0;
/// Maximum vertical air gap (meters) across which stacked wall strips in the same 1 m column
/// merge into a single shared `(base_z, crest_z)` span during
/// [`RoadShoulderConformer::recompute_wall_column_toe_z`]. Keeps thin sub-meter masonry gaps
/// connected (e.g. `es_09` parapet trim) while preventing disconnected lower-tier hairpin walls
/// (`mc_05` `SNOW_WALL` tiers) from inheriting an upper tier's crest elevation.
const CONFORM_WALL_TIER_GAP_M: f32 = 0.65;
/// Vertical locality guards (meters) in `query_wall_footprint_at`: skip unrelated upper tiers
/// whose toe sits `> 2.0 m` above `old_z`, and fade wall-toe recessing smoothly to `0.0` instead
/// of applying a binary cliff cutoff:
/// - Normal retaining walls (`height <= 10.0 m`, e.g. `es_06`, `es_09`, `it_07` `8.76 m`): full
///   recess up to [`CONFORM_WALL_MAX_RECESS_DROP_M`] (`6.5 m`), C1 smoothstep fade to `0.0` across
///   `[6.5, 8.0 m]`.
/// - Tall battered walls (`height > 10.0 m`, e.g. `mc_05` `20 m`, `mc_09` `31 m`): full recess up
///   to [`CONFORM_WALL_TALL_RECESS_DROP_FULL_M`] (`1.8 m`), C1 smoothstep fade to `0.0` across
///   `[1.8, 3.2 m]`, zero recess `>= 3.2 m`.
const CONFORM_WALL_BAND_ABOVE_M: f32 = 2.0;
const CONFORM_WALL_MAX_RECESS_DROP_M: f32 = 6.5;
const CONFORM_WALL_RECESS_DROP_FADE_END_M: f32 = 8.0;
const CONFORM_WALL_TALL_RECESS_DROP_FULL_M: f32 = 1.8;
const CONFORM_WALL_TALL_RECESS_DROP_ZERO_M: f32 = 3.2;
/// Immediate road-edge distance and elevation band (meters) where a road-grade terrain vertex
/// over a buried retaining-wall foundation stays at `lip_floor` even when the wall-crossing ray
/// triggers (`mc_03`, `mc_09`), without affecting `es_09`'s deeper (`<= -0.65 m`) outer masonry.
const CONFORM_WALL_ROAD_GRADE_LIP_M: f32 = 0.50;
const CONFORM_WALL_ROAD_GRADE_BELOW_M: f32 = 0.50;
const CONFORM_WALL_ROAD_GRADE_ABOVE_M: f32 = 0.50;
/// Depth thresholds (meters) below the road edge identifying buried retaining-wall foundations
/// so road-shoulder vertices sitting near the road deck are never yanked down into a deep trench
/// (`es_06`), while tall exterior downhill masonry faces (`es_09`) and truly low valley-floor
/// vertices remain cleanly recessed at the wall toe.
const CONFORM_WALL_BURIED_FOOT_M: f32 = 0.60;
const CONFORM_DEEP_WALL_FOOT_M: f32 = 1.50;
const CONFORM_WALL_EXTERIOR_DEEP_FOOT_M: f32 = 2.50;
const CONFORM_WALL_EXTERIOR_PROTECT_DIST_M: f32 = 0.90;
const CONFORM_WALL_ROAD_LIP_FULL_DEPTH_M: f32 = 1.25;
const CONFORM_WALL_ROAD_LIP_ZERO_DEPTH_M: f32 = 2.25;
const CONFORM_WALL_ROAD_LIP_FULL_M: f32 = 0.75;
const CONFORM_WALL_ROAD_LIP_FADE_END_M: f32 = 1.15;
const CONFORM_WALL_ROAD_LIP_MAX_DROP_M: f32 = 0.08;
/// Horizontal ray-cross test separating road-side parapet shoulders from terrain behind or
/// inside thin stone retaining walls (`es_09` `HIGHWAYWALLSPAWNER_16`, `es_06`) at overlapping
/// road-edge distances (`0.19..0.98 m`).
const CONFORM_WALL_CROSS_Z_OFFSET_M: f32 = 0.05;
const CONFORM_WALL_CROSS_Z_HALF_SLAB_M: f32 = 0.15;
const CONFORM_WALL_CROSS_Z_STEP_M: f32 = 0.12;
const CONFORM_WALL_CROSS_PROBE_BACK_M: f32 = 0.60;
/// Minimum horizontal penetration (meters) past a non-outer-facing wall slice before treating
/// a road-lip vertex as recessed exterior masonry instead of a shallow inner-face tuck.
const CONFORM_WALL_INNER_TUCK_M: f32 = 0.15;
/// Inner-face offset from the road edge (meters) at or inside which a wall starts within the
/// road lip (`es_09` thin parapet `<= -0.05 m`), so vertices past [`CONFORM_WALL_INNER_TUCK_M`]
/// still recess even before reaching [`CONFORM_WALL_THICK_INNER_TUCK_MAX_M`].
const CONFORM_WALL_INNER_EDGE_INSIDE_M: f32 = -0.05;
/// Maximum horizontal penetration (meters) past a road-outside inner face (`hit_from_cp > -0.05`)
/// before a vertex inside a thick battered retaining wall (`es_06`) is treated as outer masonry.
const CONFORM_WALL_THICK_INNER_TUCK_MAX_M: f32 = 0.50;
/// Minimum horizontal inner-to-outer cross-section thickness (meters) distinguishing thick
/// retaining walls (`es_06` `0.55..1.76 m`) from thin stone parapets/curbs (`< 0.55 m`).
const CONFORM_WALL_THICK_MIN_M: f32 = 0.55;
/// Maximum forward ray probe (meters) past `p_end` when checking whether an overlapping wall
/// inner face belongs to a thick retaining wall body whose outer face has not yet been crossed.
const CONFORM_WALL_THICK_PROBE_AHEAD_M: f32 = 2.50;
/// Maximum downward deficit (meters) allowed for road-lip upward lift inside a non-recessed
/// thick wall footprint so `sec 6` meets the stone wall flush instead of dragging `-55 cm`.
const CONFORM_WALL_LIP_LIFT_MAX_DEFICIT_M: f32 = 0.85;
const CONFORM_WALL_OUTER_FACE_MIN_DOT: f32 = 0.30;
/// Adaptive visual terrain subdivision constants (`2.0 m` base -> `4x4` `0.5 m` subquads).
const ADAPTIVE_CORRIDOR_RADIUS_M: f32 = 8.0;
const ADAPTIVE_HEIGHT_ERR_THRESHOLD_M: f32 = 0.10;
const ADAPTIVE_TILE_VERT_CAP: usize = 66_500;
const TILE_BASE_CELL_M: f32 = 2.0;
const TILE_BASE_CELLS: usize = 64; // 128 m / 2.0 m
const TILE_BASE_VERTS: usize = TILE_BASE_CELLS + 1;
/// Road asphalt edge protection band (meters): wall and river recess never trigger here.
const CONFORM_ROAD_INTERIOR_PROTECT_M: f32 = 0.15;
/// Padding (meters) added around roadside cliff/rock AABBs to skip deep upward skirt lifting.
const CONFORM_CLIFF_PAD_M: f32 = 0.50;
/// Maximum downward deficit (meters) lifted at full strength on cliff-adjacent shoulders
/// before C1 smoothstep fading to zero at [`CONFORM_CLIFF_LIFT_FADE_END_M`].
const CONFORM_CLIFF_MAX_LIFT_M: f32 = 0.65;
/// Downward deficit (meters) where cliff-adjacent upward lifting finishes fading to zero
/// beyond [`CONFORM_CLIFF_LIP_DIST_M`] from the road lip.
const CONFORM_CLIFF_LIFT_FADE_END_M: f32 = 1.55;
/// Road-lip distance (meters) within which cliff-adjacent lift bounds blend smoothly up to
/// [`CONFORM_MAX_SHOULDER_LIFT_M`] / [`CONFORM_SHOULDER_LIFT_FADE_END_M`] so no vertical step
/// opens directly against the asphalt edge next to a retaining or rock wall (`es_06`).
const CONFORM_CLIFF_LIP_DIST_M: f32 = 1.0;

fn smoothstep01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn shoulder_deficit_fade(deficit: f32, full_lift_m: f32, zero_lift_m: f32) -> f32 {
    if deficit <= full_lift_m {
        1.0
    } else if deficit >= zero_lift_m {
        0.0
    } else {
        1.0 - smoothstep01((deficit - full_lift_m) / (zero_lift_m - full_lift_m))
    }
}

fn wall_recess_drop_fade(drop_m: f32, is_tall_wall: bool) -> f32 {
    if is_tall_wall {
        shoulder_deficit_fade(
            drop_m,
            CONFORM_WALL_TALL_RECESS_DROP_FULL_M,
            CONFORM_WALL_TALL_RECESS_DROP_ZERO_M,
        )
    } else {
        shoulder_deficit_fade(
            drop_m,
            CONFORM_WALL_MAX_RECESS_DROP_M,
            CONFORM_WALL_RECESS_DROP_FADE_END_M,
        )
    }
}
/// Distance (meters) around concrete curb/border aprons where terrain stays recessed below curb base.
const CONFORM_CURB_MARGIN_M: f32 = 0.65;
/// Minimum recess (meters) enforced below concrete curb/gutter base Z in all conform branches.
const CONFORM_CURB_RECESS_M: f32 = 0.03;
/// Vertical ceiling above curb base Z (meters) within which terrain is clamped below the curb.
const CONFORM_CURB_PROTECT_CEIL_M: f32 = 1.50;
/// Bank margin (meters) and depth recess (meters) for `RIVER_SPAWNER` meshes below coarse terrain.
/// Terrain at or below `riv_z + CONFORM_RIVER_TAPER_START_M` recesses fully to `riv_z - 0.15 m`,
/// tapering linearly to untouched terrain at `riv_z + CONFORM_RIVER_CEILING_M` so dry sandy banks
/// never form sheer vertical canyon walls (`fr_07`).
const CONFORM_RIVER_MARGIN_M: f32 = 0.25;
const CONFORM_RIVER_RECESS_M: f32 = 0.15;
const CONFORM_RIVER_TAPER_START_M: f32 = 0.15;
const CONFORM_RIVER_CEILING_M: f32 = 0.45;

// Collision-only terrain recess under ground `.PRM` road slabs for Kunos DM `BakedData`.
const ROAD_COL_RECESS_M: f32 = 0.03;
const ROAD_COL_BLEND_M: f32 = 0.60;
const ROAD_COL_MIN_CLEARANCE_M: f32 = 0.025;
const ROAD_COL_RELAX_PASSES: usize = 8;
// Visual `Section 0` recess beneath kept `Section 1` road slabs (clears +0.36 cm straddling
// shoulder poke-through on es_02/es_08 while staying well below the 3.0 cm collision recess).
const VISUAL_SEC0_RECESS_M: f32 = 0.018;
const VISUAL_SEC0_MIN_CLEARANCE_M: f32 = 0.015;

fn quant_xyz_2cm(p: [f32; 3]) -> (i64, i64, i32) {
    (
        (f64::from(p[0]) * 1000.0).round() as i64,
        (f64::from(p[1]) * 1000.0).round() as i64,
        (p[2] * 50.0).round() as i32,
    )
}

const PRM_JUNCTION_TUCK_M: f32 = 0.008;
const PRM_JUNCTION_COPLANAR_DZ_M: f32 = 0.02;
const PRM_JUNCTION_COPLANAR_TUCK_M: f32 = 0.001;
const PRM_JUNCTION_COPLANAR_STEP_M: f32 = 0.0005;
const PRM_JUNCTION_COPLANAR_MAX_DROP_M: f32 = 0.003;
const PRM_JUNCTION_FLUSH_RAMP_M: f32 = 0.20;
const PRM_JUNCTION_UPPER_LIFT_M: f32 = 0.004;
const PRM_JUNCTION_UPPER_RAMP_M: f32 = 0.50;
const PRM_JUNCTION_BLEND_M: f32 = 2.0;
const PRM_JUNCTION_MAX_DZ_M: f32 = 0.80;
const PRM_OPEN_EDGE_STITCH_MAX_DXY_M: f32 = 1.10;
const PRM_OPEN_EDGE_STITCH_MIN_DZ_M: f32 = 0.02;
const PRM_OPEN_EDGE_STITCH_MAX_DZ_M: f32 = 0.70;
const PRM_OPEN_EDGE_STITCH_RAMP_M: f32 = 1.0;
const PRM_OPEN_EDGE_GRID_CELL_M: f32 = 2.0;
/// Minimum boundary-chain arc distance (meters) between two open edges on the same connected
/// `patch_id` before open-edge stitching treats them as separate facing ends (e.g. U-ramps).
const PRM_OPEN_EDGE_SAME_PATCH_MIN_CHAIN_M: f32 = 2.0;
/// Minimum boundary-chain arc distance (meters) between two open edges across a welded
/// multi-asset seam before open-edge stitching treats them as separate facing ends.
const PRM_OPEN_EDGE_WELDED_MIN_CHAIN_M: f32 = 3.5;
/// Minor horizontal edge overlap (meters) still allowed when stitching facing non-adjacent
/// open edges on the same `patch_id` without firing surface-interior rejection.
const PRM_OPEN_EDGE_MINOR_OVERLAP_M: f32 = 0.15;

/// Maximum vertical gap (meters) for conforming an overlapping non-bridge `.PRM` road slab's
/// open boundary onto a lower road patch's surface (bridges/overpasses > 0.60 m stay untouched).
const PRM_OVERLAP_CONFORM_MAX_DZ_M: f32 = 0.60;

/// Vertical roof clearance (meters) guarding tunnel roofs and overpasses from terrain conforming,
/// road-footprint recessing, and collision clearance relaxation.
const TUNNEL_ROOF_CLEAR_M: f32 = 2.5;
/// Minimum vertex Z span (meters) for a terrain triangle to be tested for tunnel-bore piercing.
const TUNNEL_BORE_MIN_SPAN_M: f32 = 1.3;
/// Maximum height above the road surface (meters) counted as the floor side of a tunnel bore.
const TUNNEL_BORE_LOW_M: f32 = 1.2;
/// Nominal tunnel masonry arch ceiling clearance above the road surface (meters). Overhanging
/// terrain triangles inside a tunnel zone carrying overburden (`max_dz >= TUNNEL_ROOF_CLEAR_M`)
/// while dipping strictly below this ceiling pierce the upper arch crown (`fr_10` keystone shard).
const TUNNEL_ARCH_CEILING_M: f32 = 4.8;
/// Horizontal padding (meters) around `BuriedTunnel` / `TUNNEL` `.PRM` meshes covering portal mouths.
const CONFORM_TUNNEL_ZONE_PAD_M: f32 = 4.0;

/// World-space WRCG triangle `(a, b, c)` in meters.
pub type WorldTri = ([f32; 3], [f32; 3], [f32; 3]);

struct PrioritizedTri {
    asset_idx: usize,
    priority: usize,
    patch_id: usize,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    orig_z: [f32; 3],
    open_edges: [bool; 3],
}

struct StitchSegment {
    patch_id: usize,
    p0: [f32; 3],
    p1: [f32; 3],
    delta_z0: f32,
    delta_z1: f32,
    is_overlap: bool,
}

type QuantKey = (i64, i64, i32);

struct OpenEdgeRef {
    patch_id: usize,
    priority: usize,
    p0: [f32; 3],
    p1: [f32; 3],
    v0: QuantKey,
    v1: QuantKey,
    tri_verts: [QuantKey; 3],
}

#[derive(Clone, Copy)]
struct OpenEdgeMatch {
    target_ei: usize,
    z_e: f32,
    t: f32,
    is_overlap: bool,
}

type OpenEdgeAdj = HashMap<QuantKey, Vec<(usize, QuantKey, f32)>>;

struct OpenEdgeStitchCtx<'a> {
    open_edges: &'a [OpenEdgeRef],
    open_grid: &'a SpatialGrid,
    open_adj: &'a OpenEdgeAdj,
    welded_patch_pairs: &'a HashSet<(usize, usize)>,
    tris: &'a [PrioritizedTri],
    tri_grid: &'a SpatialGrid,
}

fn patch_pair_key(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

fn is_welded_patch_pair(welded_patch_pairs: &HashSet<(usize, usize)>, a: usize, b: usize) -> bool {
    a != b && welded_patch_pairs.contains(&patch_pair_key(a, b))
}

fn collect_welded_patch_pairs(tris: &[PrioritizedTri]) -> HashSet<(usize, usize)> {
    enum EdgeOwner {
        One(usize),
        Many(Vec<usize>),
    }
    let mut owners: HashMap<EdgeKey3D, EdgeOwner> = HashMap::new();
    let mut welded = HashSet::new();
    for t in tris {
        for (p0, p1) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
            let key = edge_key_xyz_2cm(p0, p1);
            match owners.get_mut(&key) {
                None => {
                    owners.insert(key, EdgeOwner::One(t.patch_id));
                }
                Some(EdgeOwner::One(prev)) => {
                    if *prev != t.patch_id {
                        let p = *prev;
                        welded.insert(patch_pair_key(p, t.patch_id));
                        owners.insert(key, EdgeOwner::Many(vec![p, t.patch_id]));
                    }
                }
                Some(EdgeOwner::Many(list)) => {
                    if !list.contains(&t.patch_id) {
                        for &prev in list.iter() {
                            welded.insert(patch_pair_key(prev, t.patch_id));
                        }
                        list.push(t.patch_id);
                    }
                }
            }
        }
    }
    welded
}

fn collect_non_coplanar_overlap_pairs(
    tris: &[PrioritizedTri],
    grid: &SpatialGrid,
    welded_patch_pairs: &HashSet<(usize, usize)>,
) -> HashSet<(usize, usize)> {
    let mut overlaps = HashSet::new();
    for t in tris {
        let mid = |p: [f32; 3], q: [f32; 3]| {
            [
                f32::midpoint(p[0], q[0]),
                f32::midpoint(p[1], q[1]),
                f32::midpoint(p[2], q[2]),
            ]
        };
        let samples = [
            t.a,
            t.b,
            t.c,
            mid(t.a, t.b),
            mid(t.b, t.c),
            mid(t.c, t.a),
            [
                (t.a[0] + t.b[0] + t.c[0]) / 3.0,
                (t.a[1] + t.b[1] + t.c[1]) / 3.0,
                (t.a[2] + t.b[2] + t.c[2]) / 3.0,
            ],
        ];
        for pos in samples {
            let cx = (pos[0] / CONFORM_GRID_CELL_M).floor() as i32;
            let cy = (pos[1] / CONFORM_GRID_CELL_M).floor() as i32;
            let Some(candidates) = grid.get(&(cx, cy)) else {
                continue;
            };
            for &oi in candidates {
                let o = &tris[oi];
                if o.priority == t.priority
                    || o.patch_id == t.patch_id
                    || is_welded_patch_pair(welded_patch_pairs, t.patch_id, o.patch_id)
                {
                    continue;
                }
                let orig_a = [o.a[0], o.a[1], o.orig_z[0]];
                let orig_b = [o.b[0], o.b[1], o.orig_z[1]];
                let orig_c = [o.c[0], o.c[1], o.orig_z[2]];
                if let Some(z_orig) = barycentric_xy_z(pos[0], pos[1], orig_a, orig_b, orig_c) {
                    let raw_dz = (pos[2] - z_orig).abs();
                    let min_open_d2 = [(orig_a, orig_b), (orig_b, orig_c), (orig_c, orig_a)]
                        .into_iter()
                        .enumerate()
                        .filter(|&(ei, _)| o.open_edges[ei])
                        .map(|(_, (p0, p1))| closest_segment_xy_z(pos[0], pos[1], p0, p1).0)
                        .fold(f32::INFINITY, f32::min);
                    if min_open_d2 > 0.02 * 0.02
                        && raw_dz > PRM_JUNCTION_COPLANAR_DZ_M
                        && raw_dz <= PRM_JUNCTION_MAX_DZ_M
                    {
                        overlaps.insert(patch_pair_key(t.patch_id, o.patch_id));
                    }
                }
            }
        }
    }
    overlaps
}

type EdgeKey3D = (QuantKey, QuantKey);

fn edge_key_xyz_2cm(p: [f32; 3], q: [f32; 3]) -> EdgeKey3D {
    let a = quant_xyz_2cm(p);
    let b = quant_xyz_2cm(q);
    if a < b { (a, b) } else { (b, a) }
}

fn union_find_root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn assign_triangle_patches(tris: &mut [PrioritizedTri]) {
    let n = tris.len();
    let mut parent: Vec<usize> = (0..n).collect();
    let mut first_by_edge: HashMap<(usize, EdgeKey3D), usize> = HashMap::new();
    for (ti, t) in tris.iter().enumerate() {
        for (p, q) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
            let key = (t.asset_idx, edge_key_xyz_2cm(p, q));
            if let Some(&other) = first_by_edge.get(&key) {
                let ra = union_find_root(&mut parent, ti);
                let rb = union_find_root(&mut parent, other);
                if ra != rb {
                    parent[ra] = rb;
                }
            } else {
                first_by_edge.insert(key, ti);
            }
        }
    }
    for (ti, t) in tris.iter_mut().enumerate() {
        t.patch_id = union_find_root(&mut parent, ti);
    }
}

fn patch_barycentric_z(
    pos: [f32; 3],
    target_patch: usize,
    tris: &[PrioritizedTri],
    grid: &HashMap<(i32, i32), Vec<usize>>,
) -> Option<f32> {
    let cx = (pos[0] / CONFORM_GRID_CELL_M).floor() as i32;
    let cy = (pos[1] / CONFORM_GRID_CELL_M).floor() as i32;
    let candidates = grid.get(&(cx, cy))?;
    let mut best: Option<f32> = None;
    for &ti in candidates {
        let t = &tris[ti];
        if t.patch_id != target_patch {
            continue;
        }
        if let Some(z) = barycentric_xy_z(pos[0], pos[1], t.a, t.b, t.c)
            && (pos[2] - z).abs() <= PRM_JUNCTION_MAX_DZ_M
            && best.is_none_or(|prev| (pos[2] - z).abs() < (pos[2] - prev).abs())
        {
            best = Some(z);
        }
    }
    best
}

fn is_point_inside_patch_xy(
    pos: [f32; 3],
    target_patch: usize,
    tris: &[PrioritizedTri],
    grid: &HashMap<(i32, i32), Vec<usize>>,
) -> bool {
    patch_barycentric_z(pos, target_patch, tris, grid).is_some()
}

fn tri_shares_any_vert(a: [QuantKey; 3], b: [QuantKey; 3]) -> bool {
    a.iter().any(|va| b.contains(va))
}

fn is_within_open_edge_chain_m(
    patch_filter: Option<usize>,
    start: QuantKey,
    goal0: QuantKey,
    goal1: QuantKey,
    open_adj: &OpenEdgeAdj,
    max_dist_m: f32,
) -> bool {
    if start == goal0 || start == goal1 {
        return true;
    }
    let mut best: HashMap<QuantKey, f32> = HashMap::new();
    let mut frontier: Vec<(f32, QuantKey)> = vec![(0.0, start)];
    best.insert(start, 0.0);
    while !frontier.is_empty() {
        let mut min_idx = 0usize;
        for i in 1..frontier.len() {
            if frontier[i].0 < frontier[min_idx].0 {
                min_idx = i;
            }
        }
        let (dist, cur) = frontier.swap_remove(min_idx);
        if dist > max_dist_m {
            break;
        }
        if cur == goal0 || cur == goal1 {
            return true;
        }
        if best.get(&cur).is_some_and(|&d| dist > d + 1e-6) {
            continue;
        }
        let Some(neighbors) = open_adj.get(&cur) else {
            continue;
        };
        for &(np, next, w) in neighbors {
            if patch_filter.is_some_and(|pf| np != pf) {
                continue;
            }
            let nd = dist + w;
            if nd <= max_dist_m && best.get(&next).is_none_or(|&prev| nd + 1e-6 < prev) {
                best.insert(next, nd);
                frontier.push((nd, next));
            }
        }
    }
    false
}

fn closest_non_overlapping_open_edge_z(
    ctx: &OpenEdgeStitchCtx<'_>,
    src: &OpenEdgeRef,
    pos: [f32; 3],
    src_vert: QuantKey,
) -> Option<OpenEdgeMatch> {
    let cx = (pos[0] / PRM_OPEN_EDGE_GRID_CELL_M).floor() as i32;
    let cy = (pos[1] / PRM_OPEN_EDGE_GRID_CELL_M).floor() as i32;
    let candidates = ctx.open_grid.get(&(cx, cy))?;
    let mut best_d2 = PRM_OPEN_EDGE_STITCH_MAX_DXY_M * PRM_OPEN_EDGE_STITCH_MAX_DXY_M + 1e-6;
    let mut best_match = None;
    for &ei in candidates {
        let e = &ctx.open_edges[ei];
        let same_patch = e.patch_id == src.patch_id;
        if same_patch {
            if tri_shares_any_vert(src.tri_verts, e.tri_verts)
                || is_within_open_edge_chain_m(
                    Some(src.patch_id),
                    src_vert,
                    e.v0,
                    e.v1,
                    ctx.open_adj,
                    PRM_OPEN_EDGE_SAME_PATCH_MIN_CHAIN_M,
                )
            {
                continue;
            }
        } else if is_welded_patch_pair(ctx.welded_patch_pairs, src.patch_id, e.patch_id)
            || is_within_open_edge_chain_m(
                None,
                src_vert,
                e.v0,
                e.v1,
                ctx.open_adj,
                PRM_OPEN_EDGE_WELDED_MIN_CHAIN_M,
            )
        {
            // Never stitch across an authored welded multi-asset seam (or a short transitive
            // chain linking adjacent sloped pieces at a junction, e.g. JP_JAPAN BUG3 / JP_03 / JP_08).
            continue;
        }
        let (d2, z_e, t) = closest_segment_xy_zt(pos[0], pos[1], e.p0, e.p1);
        if d2 >= best_d2 {
            continue;
        }
        let dz = (pos[2] - z_e).abs();
        if !(PRM_OPEN_EDGE_STITCH_MIN_DZ_M..=PRM_OPEN_EDGE_STITCH_MAX_DZ_M).contains(&dz) {
            continue;
        }
        let q = [
            e.p0[0] + (e.p1[0] - e.p0[0]) * t,
            e.p0[1] + (e.p1[1] - e.p0[1]) * t,
            z_e,
        ];
        let dxy = d2.sqrt();
        let mid = [
            f32::midpoint(pos[0], q[0]),
            f32::midpoint(pos[1], q[1]),
            f32::midpoint(pos[2], q[2]),
        ];
        let mut is_overlap = false;
        let mut target_z = z_e;
        if same_patch {
            // Skip opposite edges across a narrow strip/curb surface while still allowing minor
            // overlaps (<= 0.15 m) between facing non-adjacent open ends of a U-ramp/hairpin.
            if dxy > PRM_OPEN_EDGE_MINOR_OVERLAP_M
                && is_point_inside_patch_xy(mid, src.patch_id, ctx.tris, ctx.tri_grid)
            {
                continue;
            }
        } else {
            let pos_in_e_z = patch_barycentric_z(pos, e.patch_id, ctx.tris, ctx.tri_grid);
            let q_in_src = is_point_inside_patch_xy(q, src.patch_id, ctx.tris, ctx.tri_grid);
            let mid_overlaps = dxy > PRM_OPEN_EDGE_MINOR_OVERLAP_M
                && (is_point_inside_patch_xy(mid, e.patch_id, ctx.tris, ctx.tri_grid)
                    || is_point_inside_patch_xy(mid, src.patch_id, ctx.tris, ctx.tri_grid));
            if pos_in_e_z.is_some() || q_in_src || mid_overlaps {
                // Strictly lower-priority slabs are already tucked/feathered by `conform_point`.
                if src.priority > e.priority {
                    continue;
                }
                // For non-bridge overlapping ground slabs (`|dz| <= 0.60 m`), conform only the
                // upper patch's open edge downward onto the lower patch's barycentric Z (never
                // lift the lower patch upward or pull down bridge decks > 0.60 m).
                target_z = pos_in_e_z.unwrap_or(z_e);
                let upper_dz = pos[2] - target_z;
                if !(PRM_JUNCTION_UPPER_LIFT_M..=PRM_OVERLAP_CONFORM_MAX_DZ_M).contains(&upper_dz) {
                    continue;
                }
                is_overlap = true;
            }
        }
        best_d2 = d2;
        best_match = Some(OpenEdgeMatch {
            target_ei: ei,
            z_e: target_z,
            t,
            is_overlap,
        });
    }
    best_match
}

type SpatialGrid = HashMap<(i32, i32), Vec<usize>>;

fn collect_open_edges_and_graph(
    tris: &[PrioritizedTri],
) -> (Vec<OpenEdgeRef>, SpatialGrid, OpenEdgeAdj) {
    let mut open_edges = Vec::new();
    let mut open_grid: SpatialGrid = HashMap::new();
    let mut open_adj: OpenEdgeAdj = HashMap::new();
    for t in tris {
        let tri_verts = [quant_xyz_2cm(t.a), quant_xyz_2cm(t.b), quant_xyz_2cm(t.c)];
        for (ei, (p0, p1)) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)].into_iter().enumerate() {
            if !t.open_edges[ei] {
                continue;
            }
            let v0 = tri_verts[ei];
            let v1 = tri_verts[(ei + 1) % 3];
            let len = (Vec3::from_array(p1) - Vec3::from_array(p0)).length();
            open_adj.entry(v0).or_default().push((t.patch_id, v1, len));
            open_adj.entry(v1).or_default().push((t.patch_id, v0, len));
            let idx = open_edges.len();
            open_edges.push(OpenEdgeRef {
                patch_id: t.patch_id,
                priority: t.priority,
                p0,
                p1,
                v0,
                v1,
                tri_verts,
            });
            let min_x = p0[0].min(p1[0]) - PRM_OPEN_EDGE_STITCH_MAX_DXY_M;
            let max_x = p0[0].max(p1[0]) + PRM_OPEN_EDGE_STITCH_MAX_DXY_M;
            let min_y = p0[1].min(p1[1]) - PRM_OPEN_EDGE_STITCH_MAX_DXY_M;
            let max_y = p0[1].max(p1[1]) + PRM_OPEN_EDGE_STITCH_MAX_DXY_M;
            let cx0 = (min_x / PRM_OPEN_EDGE_GRID_CELL_M).floor() as i32;
            let cx1 = (max_x / PRM_OPEN_EDGE_GRID_CELL_M).floor() as i32;
            let cy0 = (min_y / PRM_OPEN_EDGE_GRID_CELL_M).floor() as i32;
            let cy1 = (max_y / PRM_OPEN_EDGE_GRID_CELL_M).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    open_grid.entry((cx, cy)).or_default().push(idx);
                }
            }
        }
    }
    (open_edges, open_grid, open_adj)
}

fn build_open_edge_stitches(
    tris: &[PrioritizedTri],
    tri_grid: &SpatialGrid,
    welded_patch_pairs: &HashSet<(usize, usize)>,
) -> (Vec<StitchSegment>, SpatialGrid) {
    let (open_edges, open_grid, open_adj) = collect_open_edges_and_graph(tris);
    let ctx = OpenEdgeStitchCtx {
        open_edges: &open_edges,
        open_grid: &open_grid,
        open_adj: &open_adj,
        welded_patch_pairs,
        tris,
        tri_grid,
    };

    let matches: Vec<[Option<OpenEdgeMatch>; 2]> = open_edges
        .iter()
        .map(|e| {
            [
                closest_non_overlapping_open_edge_z(&ctx, e, e.p0, e.v0),
                closest_non_overlapping_open_edge_z(&ctx, e, e.p1, e.v1),
            ]
        })
        .collect();
    let raw_deltas: Vec<[f32; 2]> = open_edges
        .iter()
        .zip(matches.iter())
        .map(|(e, m)| {
            [
                m[0].filter(|hit| !hit.is_overlap)
                    .map_or(0.0, |hit| 0.5 * (hit.z_e - e.p0[2])),
                m[1].filter(|hit| !hit.is_overlap)
                    .map_or(0.0, |hit| 0.5 * (hit.z_e - e.p1[2])),
            ]
        })
        .collect();
    let resolve_delta = |p_z: f32, hit: Option<OpenEdgeMatch>| -> f32 {
        let Some(hit) = hit else {
            return 0.0;
        };
        if hit.is_overlap {
            return (hit.z_e + PRM_JUNCTION_UPPER_LIFT_M - p_z)
                .clamp(-PRM_OVERLAP_CONFORM_MAX_DZ_M, 0.0);
        }
        let full_dz = hit.z_e - p_z;
        let [td0, td1] = raw_deltas[hit.target_ei];
        let target_delta = td0 + (td1 - td0) * hit.t;
        let remaining = (hit.z_e + target_delta) - p_z;
        remaining.clamp(full_dz.min(0.0), full_dz.max(0.0))
    };

    let mut stitch_segments = Vec::new();
    let mut stitch_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (e, m) in open_edges.iter().zip(matches.iter()) {
        let delta_z0 = resolve_delta(e.p0[2], m[0]);
        let delta_z1 = resolve_delta(e.p1[2], m[1]);
        if delta_z0.abs() <= 1e-4 && delta_z1.abs() <= 1e-4 {
            continue;
        }
        let is_overlap =
            m[0].is_some_and(|hit| hit.is_overlap) || m[1].is_some_and(|hit| hit.is_overlap);
        let seg_idx = stitch_segments.len();
        stitch_segments.push(StitchSegment {
            patch_id: e.patch_id,
            p0: e.p0,
            p1: e.p1,
            delta_z0,
            delta_z1,
            is_overlap,
        });
        let min_x = e.p0[0].min(e.p1[0]) - PRM_OPEN_EDGE_STITCH_RAMP_M;
        let max_x = e.p0[0].max(e.p1[0]) + PRM_OPEN_EDGE_STITCH_RAMP_M;
        let min_y = e.p0[1].min(e.p1[1]) - PRM_OPEN_EDGE_STITCH_RAMP_M;
        let max_y = e.p0[1].max(e.p1[1]) + PRM_OPEN_EDGE_STITCH_RAMP_M;
        let cx0 = (min_x / CONFORM_GRID_CELL_M).floor() as i32;
        let cx1 = (max_x / CONFORM_GRID_CELL_M).floor() as i32;
        let cy0 = (min_y / CONFORM_GRID_CELL_M).floor() as i32;
        let cy1 = (max_y / CONFORM_GRID_CELL_M).floor() as i32;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                stitch_grid.entry((cx, cy)).or_default().push(seg_idx);
            }
        }
    }
    (stitch_segments, stitch_grid)
}

/// Spatial index of overlapping `.PRM` road slabs used to conform junctions identically across
/// visual road meshes, road-bake classification, and `BakedData` collision: lower-priority
/// overlapping vertices weld flush (`0.0 cm`) at crossing boundaries and tuck underneath inside,
/// higher-priority (and same-priority/intra-asset) open terminating edges hovering above a lower
/// slab smoothly ramp down onto `lower_z + 0.004 m` over `0.50 m`, and non-overlapping road open
/// edges separated by `<= 1.10 m` XY and `0.02..=0.70 m` Z ramp to meet flush over `1.0 m`
/// (including non-adjacent same-patch U-ramp/hairpin ends whose boundary-chain separation is
/// `> 2.0 m`).
pub struct PrmJunctionConformer {
    priorities: Vec<usize>,
    tris: Vec<PrioritizedTri>,
    grid: HashMap<(i32, i32), Vec<usize>>,
    welded_patch_pairs: HashSet<(usize, usize)>,
    non_coplanar_overlap_pairs: HashSet<(usize, usize)>,
    stitch_segments: Vec<StitchSegment>,
    stitch_grid: HashMap<(i32, i32), Vec<usize>>,
}

struct HigherPriorityOverlap {
    inside_z: Option<f32>,
    inside_orig_z: Option<f32>,
    has_non_coplanar_inside: bool,
    higher_asset_count: usize,
    best_open_d2: f32,
    best_edge_d2: f32,
    best_edge_z: f32,
    has_edge: bool,
}

impl PrmJunctionConformer {
    /// Build a junction conformer from per-asset `(is_primary_road, world_triangles_m)`.
    ///
    /// Primary roads (`ROAD_*`, intersections) outrank secondary/branch slabs (`OFF_ROAD_*`);
    /// ties break deterministically by earlier asset index. For route-aware junction priority
    /// use [`Self::build_with_priorities`] (route-carrying / route-closest slabs first).
    #[must_use]
    pub fn build(asset_tris: &[(bool, Vec<WorldTri>)]) -> Self {
        let mut order: Vec<usize> = (0..asset_tris.len()).collect();
        order.sort_by_key(|&i| (!asset_tris[i].0, i));
        let mut priorities = vec![0usize; asset_tris.len()];
        for (rank, &asset_idx) in order.iter().enumerate() {
            priorities[asset_idx] = rank;
        }
        Self::build_with_priorities(asset_tris, &priorities)
    }

    /// Build a junction conformer from explicit per-asset priority ranks (`0` = highest
    /// priority; overlapping vertices only tuck under strictly lower rank numbers, while
    /// same-priority/intra-asset overlaps ramp the upper open edge down onto the lower slab).
    #[must_use]
    pub fn build_with_priorities(asset_tris: &[(bool, Vec<WorldTri>)], ranks: &[usize]) -> Self {
        let priorities: Vec<usize> = (0..asset_tris.len())
            .map(|i| ranks.get(i).copied().unwrap_or(i))
            .collect();

        let mut tris = Vec::new();
        let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        for (asset_idx, (_, asset_mesh)) in asset_tris.iter().enumerate() {
            let priority = priorities[asset_idx];
            let mut counts: HashMap<EdgeKey3D, u32> = HashMap::new();
            for &(a, b, c) in asset_mesh {
                for (p, q) in [(a, b), (b, c), (c, a)] {
                    *counts.entry(edge_key_xyz_2cm(p, q)).or_insert(0) += 1;
                }
            }
            for &(a, b, c) in asset_mesh {
                let open_edges = [
                    counts.get(&edge_key_xyz_2cm(a, b)).copied().unwrap_or(0) == 1,
                    counts.get(&edge_key_xyz_2cm(b, c)).copied().unwrap_or(0) == 1,
                    counts.get(&edge_key_xyz_2cm(c, a)).copied().unwrap_or(0) == 1,
                ];
                let tri_idx = tris.len();
                tris.push(PrioritizedTri {
                    asset_idx,
                    priority,
                    patch_id: tri_idx,
                    a,
                    b,
                    c,
                    orig_z: [a[2], b[2], c[2]],
                    open_edges,
                });
                let min_x = a[0].min(b[0]).min(c[0]) - PRM_JUNCTION_BLEND_M;
                let max_x = a[0].max(b[0]).max(c[0]) + PRM_JUNCTION_BLEND_M;
                let min_y = a[1].min(b[1]).min(c[1]) - PRM_JUNCTION_BLEND_M;
                let max_y = a[1].max(b[1]).max(c[1]) + PRM_JUNCTION_BLEND_M;
                let cx0 = (min_x / CONFORM_GRID_CELL_M).floor() as i32;
                let cx1 = (max_x / CONFORM_GRID_CELL_M).floor() as i32;
                let cy0 = (min_y / CONFORM_GRID_CELL_M).floor() as i32;
                let cy1 = (max_y / CONFORM_GRID_CELL_M).floor() as i32;
                for cy in cy0..=cy1 {
                    for cx in cx0..=cx1 {
                        grid.entry((cx, cy)).or_default().push(tri_idx);
                    }
                }
            }
        }
        assign_triangle_patches(&mut tris);
        let welded_patch_pairs = collect_welded_patch_pairs(&tris);
        let non_coplanar_overlap_pairs =
            collect_non_coplanar_overlap_pairs(&tris, &grid, &welded_patch_pairs);
        // Pre-ramp open terminating edges of higher-priority (and upper same-priority/intra-asset)
        // slabs downward lowest-priority-first so stacked junctions converge monotonically.
        let mut by_asset: Vec<Vec<usize>> = vec![Vec::new(); asset_tris.len()];
        for (ti, t) in tris.iter().enumerate() {
            by_asset[t.asset_idx].push(ti);
        }
        let mut asset_order: Vec<usize> = (0..asset_tris.len()).collect();
        asset_order.sort_by_key(|&i| std::cmp::Reverse(priorities[i]));
        for asset_idx in asset_order {
            let my_prio = priorities[asset_idx];
            let mut updates: Vec<(usize, u8, f32)> = Vec::new();
            for &ti in &by_asset[asset_idx] {
                let my_patch = tris[ti].patch_id;
                let corners = [tris[ti].a, tris[ti].b, tris[ti].c];
                for (ci, pos) in corners.into_iter().enumerate() {
                    let cx = (pos[0] / CONFORM_GRID_CELL_M).floor() as i32;
                    let cy = (pos[1] / CONFORM_GRID_CELL_M).floor() as i32;
                    let Some(candidates) = grid.get(&(cx, cy)) else {
                        continue;
                    };
                    let new_z = Self::upper_open_edge_z(
                        asset_idx,
                        my_prio,
                        Some(my_patch),
                        pos,
                        &tris,
                        candidates,
                        &welded_patch_pairs,
                    );
                    if (new_z - pos[2]).abs() > 1e-6 {
                        updates.push((ti, ci as u8, new_z));
                    }
                }
            }
            for (ti, ci, new_z) in updates {
                match ci {
                    0 => tris[ti].a[2] = new_z,
                    1 => tris[ti].b[2] = new_z,
                    _ => tris[ti].c[2] = new_z,
                }
            }
        }
        let (stitch_segments, stitch_grid) =
            build_open_edge_stitches(&tris, &grid, &welded_patch_pairs);
        Self {
            priorities,
            tris,
            grid,
            welded_patch_pairs,
            non_coplanar_overlap_pairs,
            stitch_segments,
            stitch_grid,
        }
    }

    fn upper_open_edge_z(
        asset_idx: usize,
        my_prio: usize,
        my_patch: Option<usize>,
        pos: [f32; 3],
        tris: &[PrioritizedTri],
        candidates: &[usize],
        welded_patch_pairs: &HashSet<(usize, usize)>,
    ) -> f32 {
        let mut max_lower_z: Option<f32> = None;
        for &ti in candidates {
            let t = &tris[ti];
            if t.priority < my_prio
                || my_patch.is_some_and(|mp| {
                    t.patch_id == mp || is_welded_patch_pair(welded_patch_pairs, mp, t.patch_id)
                })
            {
                continue;
            }
            let orig_a = [t.a[0], t.a[1], t.orig_z[0]];
            let orig_b = [t.b[0], t.b[1], t.orig_z[1]];
            let orig_c = [t.c[0], t.c[1], t.orig_z[2]];
            if let Some(z_lo_orig) = barycentric_xy_z(pos[0], pos[1], orig_a, orig_b, orig_c) {
                let raw_dz = pos[2] - z_lo_orig;
                // Never cascade downward onto already-coplanar road slabs (|raw_dz| <= 2 cm).
                if raw_dz > PRM_JUNCTION_COPLANAR_DZ_M && raw_dz <= PRM_JUNCTION_MAX_DZ_M {
                    let z_lo = barycentric_xy_z(pos[0], pos[1], t.a, t.b, t.c).unwrap_or(z_lo_orig);
                    max_lower_z = Some(max_lower_z.map_or(z_lo, |prev| prev.max(z_lo)));
                }
            }
        }
        let Some(z_lo) = max_lower_z else {
            return pos[2];
        };
        let ramp2 = PRM_JUNCTION_UPPER_RAMP_M * PRM_JUNCTION_UPPER_RAMP_M;
        let mut best_open_d2 = ramp2;
        for &ti in candidates {
            let t = &tris[ti];
            if t.asset_idx != asset_idx || my_patch.is_some_and(|mp| t.patch_id != mp) {
                continue;
            }
            for (ei, (p0, p1)) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)].into_iter().enumerate() {
                if t.open_edges[ei] {
                    let (d2, z_e) = closest_segment_xy_z(pos[0], pos[1], p0, p1);
                    if d2 < best_open_d2 && (pos[2] - z_e).abs() <= PRM_JUNCTION_MAX_DZ_M {
                        best_open_d2 = d2;
                    }
                }
            }
        }
        if best_open_d2 >= ramp2 {
            return pos[2];
        }
        let target_z = (z_lo + PRM_JUNCTION_UPPER_LIFT_M).min(pos[2]);
        let s = (best_open_d2.sqrt() / PRM_JUNCTION_UPPER_RAMP_M).clamp(0.0, 1.0);
        let smooth = s * s * (3.0 - 2.0 * s);
        target_z + (pos[2] - target_z) * smooth
    }

    fn patch_id_at_point(
        &self,
        asset_idx: usize,
        pos: [f32; 3],
        candidates: &[usize],
    ) -> Option<usize> {
        let mut best_edge_d2 = 0.05f32 * 0.05;
        let mut edge_patch = None;
        for &ti in candidates {
            let t = &self.tris[ti];
            if t.asset_idx != asset_idx {
                continue;
            }
            let orig_a = [t.a[0], t.a[1], t.orig_z[0]];
            let orig_b = [t.b[0], t.b[1], t.orig_z[1]];
            let orig_c = [t.c[0], t.c[1], t.orig_z[2]];
            for corner in [orig_a, orig_b, orig_c, t.a, t.b, t.c] {
                let dx = pos[0] - corner[0];
                let dy = pos[1] - corner[1];
                let dz = pos[2] - corner[2];
                if dx * dx + dy * dy + dz * dz <= 1e-6 {
                    return Some(t.patch_id);
                }
            }
            if barycentric_xy_z(pos[0], pos[1], orig_a, orig_b, orig_c)
                .is_some_and(|z| (pos[2] - z).abs() <= 0.05)
                || barycentric_xy_z(pos[0], pos[1], t.a, t.b, t.c)
                    .is_some_and(|z| (pos[2] - z).abs() <= 0.05)
            {
                return Some(t.patch_id);
            }
            for (p0, p1) in [
                (orig_a, orig_b),
                (orig_b, orig_c),
                (orig_c, orig_a),
                (t.a, t.b),
                (t.b, t.c),
                (t.c, t.a),
            ] {
                let (d2, z_e) = closest_segment_xy_z(pos[0], pos[1], p0, p1);
                if d2 < best_edge_d2 && (pos[2] - z_e).abs() <= 0.05 {
                    best_edge_d2 = d2;
                    edge_patch = Some(t.patch_id);
                }
            }
        }
        edge_patch
    }

    fn stitch_open_edge_z(
        &self,
        asset_idx: usize,
        pos: [f32; 3],
        candidates: &[usize],
    ) -> Option<f32> {
        if self.stitch_segments.is_empty() {
            return None;
        }
        let cx = (pos[0] / CONFORM_GRID_CELL_M).floor() as i32;
        let cy = (pos[1] / CONFORM_GRID_CELL_M).floor() as i32;
        let stitch_candidates = self.stitch_grid.get(&(cx, cy))?;
        let my_patch = self.patch_id_at_point(asset_idx, pos, candidates)?;
        let mut best_d2 = PRM_OPEN_EDGE_STITCH_RAMP_M * PRM_OPEN_EDGE_STITCH_RAMP_M;
        let mut best_delta = 0.0f32;
        let mut matched = false;
        for &si in stitch_candidates {
            let seg = &self.stitch_segments[si];
            if seg.patch_id != my_patch {
                continue;
            }
            let (d2, delta) = if seg.is_overlap && (seg.delta_z0.abs() <= 1e-4) {
                let dx = pos[0] - seg.p1[0];
                let dy = pos[1] - seg.p1[1];
                (dx * dx + dy * dy, seg.delta_z1)
            } else if seg.is_overlap && (seg.delta_z1.abs() <= 1e-4) {
                let dx = pos[0] - seg.p0[0];
                let dy = pos[1] - seg.p0[1];
                (dx * dx + dy * dy, seg.delta_z0)
            } else {
                let (d2, _, t) = closest_segment_xy_zt(pos[0], pos[1], seg.p0, seg.p1);
                (d2, seg.delta_z0 + (seg.delta_z1 - seg.delta_z0) * t)
            };
            if d2 < best_d2 {
                best_d2 = d2;
                best_delta = delta;
                matched = true;
            }
        }
        if !matched {
            return None;
        }
        let s = (1.0 - best_d2.sqrt() / PRM_OPEN_EDGE_STITCH_RAMP_M).clamp(0.0, 1.0);
        let w = s * s * (3.0 - 2.0 * s);
        Some(pos[2] + best_delta * w)
    }

    /// Return the assigned junction priority rank (`0` = highest priority) for `asset_idx`.
    #[must_use]
    pub(crate) fn priority(&self, asset_idx: usize) -> Option<usize> {
        self.priorities.get(asset_idx).copied()
    }

    fn query_higher_priority_overlap(
        &self,
        my_prio: usize,
        my_patch: Option<usize>,
        pos: [f32; 3],
        candidates: &[usize],
    ) -> HigherPriorityOverlap {
        let mut hit = HigherPriorityOverlap {
            inside_z: None,
            inside_orig_z: None,
            has_non_coplanar_inside: false,
            higher_asset_count: 0,
            best_open_d2: PRM_JUNCTION_FLUSH_RAMP_M * PRM_JUNCTION_FLUSH_RAMP_M,
            best_edge_d2: PRM_JUNCTION_BLEND_M * PRM_JUNCTION_BLEND_M,
            best_edge_z: 0.0,
            has_edge: false,
        };
        if my_prio == 0 {
            return hit;
        }
        let mut higher_assets = [usize::MAX; 4];
        for &ti in candidates {
            let t = &self.tris[ti];
            if t.priority >= my_prio
                || my_patch.is_some_and(|mp| {
                    is_welded_patch_pair(&self.welded_patch_pairs, mp, t.patch_id)
                })
            {
                continue;
            }
            let orig_a = [t.a[0], t.a[1], t.orig_z[0]];
            let orig_b = [t.b[0], t.b[1], t.orig_z[1]];
            let orig_c = [t.c[0], t.c[1], t.orig_z[2]];
            if let Some(z_hi_orig) = barycentric_xy_z(pos[0], pos[1], orig_a, orig_b, orig_c) {
                let raw_dz = (pos[2] - z_hi_orig).abs();
                if raw_dz <= PRM_JUNCTION_MAX_DZ_M {
                    let z_hi = barycentric_xy_z(pos[0], pos[1], t.a, t.b, t.c).unwrap_or(z_hi_orig);
                    if raw_dz > PRM_JUNCTION_COPLANAR_DZ_M {
                        hit.has_non_coplanar_inside = true;
                    }
                    if hit.higher_asset_count < higher_assets.len()
                        && !higher_assets[..hit.higher_asset_count].contains(&t.asset_idx)
                    {
                        higher_assets[hit.higher_asset_count] = t.asset_idx;
                        hit.higher_asset_count += 1;
                    }
                    hit.inside_z = Some(hit.inside_z.map_or(z_hi, |prev| prev.min(z_hi)));
                    hit.inside_orig_z = Some(
                        hit.inside_orig_z
                            .map_or(z_hi_orig, |prev| prev.min(z_hi_orig)),
                    );
                }
            } else if hit.inside_z.is_none()
                && my_patch.is_some_and(|mp| {
                    self.non_coplanar_overlap_pairs
                        .contains(&patch_pair_key(mp, t.patch_id))
                })
            {
                for (p0, p1) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
                    let (d2, z_e) = closest_segment_xy_z(pos[0], pos[1], p0, p1);
                    if d2 <= hit.best_edge_d2 && (pos[2] - z_e).abs() <= PRM_JUNCTION_MAX_DZ_M {
                        hit.best_edge_d2 = d2;
                        hit.best_edge_z = z_e;
                        hit.has_edge = true;
                    }
                }
            }
            for (ei, (p0, p1)) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)].into_iter().enumerate() {
                if t.open_edges[ei] {
                    let (d2, z_e) = closest_segment_xy_z(pos[0], pos[1], p0, p1);
                    if d2 < hit.best_open_d2 && (pos[2] - z_e).abs() <= PRM_JUNCTION_MAX_DZ_M {
                        hit.best_open_d2 = d2;
                    }
                }
            }
        }
        hit
    }

    /// Conform a world-space WRCG vertex (`[x, y, z]` meters) belonging to `asset_idx` against
    /// overlapping `.PRM` slabs within `2.0 m` XY and `0.80 m` Z (preserving authored welded
    /// multi-asset seams untouched, tucking/welding non-welded lower-priority overlaps — using a
    /// tiny non-cascading `1.0..=2.5 mm` tuck capped at `3.0 mm` total drop on already-coplanar
    /// `|raw_dz| <= 2 cm` overlaps — restricting edge blending to genuinely overlapping patch
    /// pairs, ramping non-welded upper open edges down onto `lower_z + 0.004 m` over `0.50 m`,
    /// and stitching disconnected open road edges within `1.10 m` XY / `0.02..=0.70 m` Z).
    #[must_use]
    pub fn conform_point(&self, asset_idx: usize, pos: [f32; 3]) -> [f32; 3] {
        let Some(&my_prio) = self.priorities.get(asset_idx) else {
            return pos;
        };
        let cx = (pos[0] / CONFORM_GRID_CELL_M).floor() as i32;
        let cy = (pos[1] / CONFORM_GRID_CELL_M).floor() as i32;
        let Some(candidates) = self.grid.get(&(cx, cy)) else {
            return pos;
        };
        let my_patch = self.patch_id_at_point(asset_idx, pos, candidates);
        let ov = self.query_higher_priority_overlap(my_prio, my_patch, pos, candidates);

        let new_z = if let Some(z_hi) = ov.inside_z {
            let s = (ov.best_open_d2.sqrt() / PRM_JUNCTION_FLUSH_RAMP_M).clamp(0.0, 1.0);
            let smooth = s * s * (3.0 - 2.0 * s);
            if ov.has_non_coplanar_inside {
                // Weld flush (`0.0 cm` step) right at the higher-priority crossing edge, ramping
                // smoothly down to `-PRM_JUNCTION_TUCK_M` strictly inside (`>= 0.20 m`).
                z_hi - PRM_JUNCTION_TUCK_M * smooth
            } else {
                // Coplanar overlap (`|raw_dz| <= 2 cm`): anchor to raw `orig_z` with a tiny
                // non-cascading stagger (`1.0..=2.5 mm`, hard-clamped `<= 3.0 mm` total drop).
                let z_anchor = ov.inside_orig_z.unwrap_or(z_hi);
                let stagger = ov.higher_asset_count.saturating_sub(1).min(3) as f32;
                let tuck = (PRM_JUNCTION_COPLANAR_TUCK_M + PRM_JUNCTION_COPLANAR_STEP_M * stagger)
                    * smooth;
                let desired = (z_anchor - tuck).max(pos[2] - PRM_JUNCTION_COPLANAR_MAX_DROP_M);
                pos[2].min(desired)
            }
        } else {
            let ramped = Self::upper_open_edge_z(
                asset_idx,
                my_prio,
                my_patch,
                pos,
                &self.tris,
                candidates,
                &self.welded_patch_pairs,
            );
            if ramped < pos[2] - 1e-6 {
                ramped
            } else if let Some(stitched_z) = self.stitch_open_edge_z(asset_idx, pos, candidates) {
                stitched_z
            } else if ov.has_edge && (pos[2] - ov.best_edge_z).abs() > PRM_JUNCTION_COPLANAR_DZ_M {
                let dist = ov.best_edge_d2.sqrt();
                let s = (dist / PRM_JUNCTION_BLEND_M).clamp(0.0, 1.0);
                let smooth = s * s * (3.0 - 2.0 * s);
                ov.best_edge_z + (pos[2] - ov.best_edge_z) * smooth
            } else {
                pos[2]
            }
        };
        [pos[0], pos[1], new_z]
    }
}

/// Sample normalized 4-layer terrain splat weights `[w1, w2, w3, w4]` (`sum == 1.0`) at WRCG
/// `(wx_m, wy_m)` from the finest-level `.PWS` `68 x 68` splat tile covering that point.
///
/// `.PWS` Layer 0 is remapped to `layer_zero_id` (the stage's dry dirt/gravel source layer,
/// e.g. Panzerplatte `Gravel_Thin`) before matching `top4_ids`, so Layer 0 dirt/gravel renders
/// as crisp 2.5 m PBR instead of collapsing into `GRASS_01` or blurry `DetailColorMap`.
/// Any weight belonging to a layer outside `top4_ids` is distributed proportionally across the
/// active top-4 slots (falling back to slot 0 only when all four slots are zero).
#[must_use]
pub fn sample_pws_layer_weights(
    splat_tiles: &[PwsSplatTile],
    wx_m: f32,
    wy_m: f32,
    top4_ids: [u8; 4],
    layer_zero_id: Option<u8>,
) -> [f32; 4] {
    const PWS_SPLAT_DIM: usize = 68;
    let remap = |raw: u8| -> u8 {
        let id = raw & 0x7F;
        if id == 0 {
            layer_zero_id.unwrap_or(0)
        } else {
            id
        }
    };
    for tile in splat_tiles.iter().rev() {
        let n = tile.node;
        if wx_m < n.x0_m || wx_m > n.x0_m + n.size_m || wy_m < n.y0_m || wy_m > n.y0_m + n.size_m {
            continue;
        }
        if tile.splat.len() < PWS_SPLAT_DIM * PWS_SPLAT_DIM || n.size_m <= 1e-4 {
            continue;
        }
        let inv = 1.0 / n.size_m;
        let tx = ((wx_m - n.x0_m) * inv).clamp(0.0, 1.0);
        let ty = ((wy_m - n.y0_m) * inv).clamp(0.0, 1.0);
        let sx = (2 + (tx * 63.0).round() as usize).min(PWS_SPLAT_DIM - 1);
        let sy = (2 + ((1.0 - ty) * 63.0).round() as usize).min(PWS_SPLAT_DIM - 1);
        let [raw_l0, raw_l1, raw_w0] = tile.splat[sy * PWS_SPLAT_DIM + sx];
        let raw_l1 = if raw_l1 == 0xFF { raw_l0 } else { raw_l1 };
        let l0 = remap(raw_l0);
        let l1 = remap(raw_l1);
        let w0 = f32::from(raw_w0) / 255.0;
        let w1 = 1.0 - w0;
        let mut out = [0.0f32; 4];
        let mut unmapped = 0.0f32;
        for (layer_id, weight) in [(l0, w0), (l1, w1)] {
            match top4_ids.iter().position(|&id| id == layer_id) {
                Some(slot) => out[slot] += weight,
                None => unmapped += weight,
            }
        }
        if unmapped > 0.0 {
            let active: f32 = out.iter().sum();
            if active > 1e-6 {
                let scale = 1.0 + unmapped / active;
                for w in &mut out {
                    *w *= scale;
                }
            } else {
                out[0] = 1.0;
            }
        }
        return out;
    }
    [1.0, 0.0, 0.0, 0.0]
}

/// Bilinearly sample normalized `(0.0, [w1, w2, w3, w4])` (`sum(w) == 1.0`, `w_macro == 0.0`) at
/// WRCG `(wx_m, wy_m)` from the finest-level `.PWS` `68 x 68` splat tile covering that point.
///
/// Designed for `M_ServiceParkTerrain` vertex-color blending:
/// - 4-tap bilinear filtering prevents square splat stepping across vertices.
/// - `.PWS` Layer 0 is remapped to `layer_zero_id` before matching `top4_ids`.
/// - `w_macro` is ALWAYS `0.0` (`R = 255`) so `M_ServiceParkTerrain` never samples low-resolution
///   dark `MacroBase` / `DetailColorMap` puddles. Weight on layers outside `top4_ids` is dropped
///   and the remaining top-4 weights are renormalized to `1.0`.
/// - Returns `(0.0, [0.0, 1.0, 0.0, 0.0])` (`Material2`, the tile's most dominant off-road layer
///   when distinct from `Material1`) when no top-4 layer contributes or no splat tile covers
///   `(wx_m, wy_m)`, falling back to `[1.0, 0.0, 0.0, 0.0]` only when `top4_ids[1] == top4_ids[0]`.
#[must_use]
pub fn sample_pws_layer_weights_with_macro(
    splat_tiles: &[PwsSplatTile],
    wx_m: f32,
    wy_m: f32,
    top4_ids: [u8; 4],
    layer_zero_id: Option<u8>,
) -> (f32, [f32; 4]) {
    const PWS_SPLAT_DIM: usize = 68;
    // `select_tile_top4_layers` pins `top4_ids[0]` to the bright roadside gravel layer on
    // road-touching tiles; fall back to `top4_ids[1]` (dominant off-road terrain) so uncovered or
    // 5th-layer wedges inside fields never flash roadside gravel.
    let fallback = if top4_ids[1] == top4_ids[0] {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0, 0.0]
    };
    let remap = |raw: u8| -> u8 {
        let id = raw & 0x7F;
        if id == 0 {
            layer_zero_id.unwrap_or(0)
        } else {
            id
        }
    };
    for tile in splat_tiles.iter().rev() {
        let n = tile.node;
        if wx_m < n.x0_m || wx_m > n.x0_m + n.size_m || wy_m < n.y0_m || wy_m > n.y0_m + n.size_m {
            continue;
        }
        if tile.splat.len() < PWS_SPLAT_DIM * PWS_SPLAT_DIM || n.size_m <= 1e-4 {
            continue;
        }
        let inv = 1.0 / n.size_m;
        let tx = ((wx_m - n.x0_m) * inv).clamp(0.0, 1.0);
        let ty = ((wy_m - n.y0_m) * inv).clamp(0.0, 1.0);
        let fx = 2.0 + tx * 63.0;
        let fy = 2.0 + (1.0 - ty) * 63.0;
        let sx0 = (fx.floor() as usize).min(PWS_SPLAT_DIM - 2);
        let sy0 = (fy.floor() as usize).min(PWS_SPLAT_DIM - 2);
        let ux = (fx - sx0 as f32).clamp(0.0, 1.0);
        let uy = (fy - sy0 as f32).clamp(0.0, 1.0);
        let taps = [
            (sx0, sy0, (1.0 - ux) * (1.0 - uy)),
            (sx0 + 1, sy0, ux * (1.0 - uy)),
            (sx0, sy0 + 1, (1.0 - ux) * uy),
            (sx0 + 1, sy0 + 1, ux * uy),
        ];
        let mut out = [0.0f32; 4];
        for (sx, sy, tap_w) in taps {
            if tap_w <= 0.0 {
                continue;
            }
            let [raw_l0, raw_l1, raw_w0] = tile.splat[sy * PWS_SPLAT_DIM + sx];
            if raw_l0 == 0xFF {
                continue;
            }
            let raw_l1 = if raw_l1 == 0xFF { raw_l0 } else { raw_l1 };
            let l0 = remap(raw_l0);
            let l1 = remap(raw_l1);
            let w0 = f32::from(raw_w0) / 255.0;
            let w1 = 1.0 - w0;
            for (layer_id, weight) in [(l0, w0 * tap_w), (l1, w1 * tap_w)] {
                if let Some(slot) = top4_ids.iter().position(|&id| id == layer_id) {
                    out[slot] += weight;
                }
            }
        }
        let total = out.iter().sum::<f32>();
        if total > 1e-6 {
            let inv_total = 1.0 / total;
            for w in &mut out {
                *w *= inv_total;
            }
            return (0.0, out);
        }
        return (0.0, fallback);
    }
    (0.0, fallback)
}

/// True when any retained `.PWS` splat tile references Layer 0 with non-trivial weight
/// (`>= ~1%`). Layer 0 has no `.PLM` `TerrainLayerComponent` on stages like Panzerplatte, so it
/// needs an explicit synthesized dry dirt/gravel texture instead of collapsing to `GRASS_01`.
#[must_use]
pub fn terrain_uses_pws_layer_zero(splat_tiles: &[PwsSplatTile]) -> bool {
    const PWS_SPLAT_DIM: usize = 68;
    const MIN_WEIGHT: u8 = 3;
    splat_tiles.iter().any(|tile| {
        if tile.splat.len() < PWS_SPLAT_DIM * PWS_SPLAT_DIM {
            return false;
        }
        tile.splat.iter().any(|&[raw_l0, raw_l1, raw_w0]| {
            let l0 = raw_l0 & 0x7F;
            let l1 = if raw_l1 == 0xFF { l0 } else { raw_l1 & 0x7F };
            let l0_weight = if l0 == 0 {
                if l1 == 0 { 255 } else { raw_w0 }
            } else {
                0
            };
            let l1_weight = if l1 == 0 && l0 != 0 { 255 - raw_w0 } else { 0 };
            l0_weight.max(l1_weight) >= MIN_WEIGHT
        })
    })
}

/// Choose the best dry dirt/gravel source layer ID to supply `.PWS` Layer 0's explicit terrain
/// texture when the `.PLM` defines no `TerrainLayerComponent` for index 0. Prefers dry gravel
/// (`Gravel_Thin`/dust), then dirt/soil, then gravel/sand, then mud/rock; deterministic by ID.
#[must_use]
pub fn select_layer_zero_source_layer(
    terrain_layers: &[PlmTerrainLayer],
    available_ids: &std::collections::BTreeSet<u8>,
) -> Option<u8> {
    let mut best: Option<(i32, u8)> = None;
    for layer in terrain_layers {
        let id = layer.index & 0x7F;
        if id == 0 || !available_ids.contains(&id) {
            continue;
        }
        let hay = format!(
            "{} {}",
            layer.name,
            layer.diffuse_map.as_deref().unwrap_or("")
        )
        .to_ascii_uppercase();
        let score = if hay.contains("GRAVEL_THIN")
            || (hay.contains("GRAVEL")
                && (hay.contains("THIN") || hay.contains("DUST") || hay.contains("DRY")))
        {
            8
        } else if hay.contains("DIRT") || hay.contains("SOIL") {
            5
        } else if hay.contains("GRAVEL") || hay.contains("SAND") {
            4
        } else if hay.contains("MUD") {
            2
        } else if hay.contains("ROCK") || hay.contains("PEBBLE") {
            1
        } else {
            -1
        };
        if score < 0 {
            continue;
        }
        if best.is_none_or(|(best_score, best_id)| {
            score > best_score || (score == best_score && id < best_id)
        }) {
            best = Some((score, id));
        }
    }
    best.map(|(_, id)| id)
}

/// Maximum height difference (meters) between a roadside prop's base and the adjacent road edge
/// for the prop to follow terrain-shoulder conforming (prevents pulling down overhead signs/arches).
const PROP_SHOULDER_MAX_EDGE_DZ_M: f32 = 0.60;

/// Horizontal-normalized inward/uphill plane for a battered retaining-wall triangle:
/// `plane_n · [x, y, z] - plane_d` equals the signed horizontal distance (meters) behind the
/// wall face plane at elevation `z` (`> 0` uphill backfill, `< 0` in front of masonry face).
#[derive(Debug, Clone, Copy)]
struct WallFacePlane {
    normal: [f32; 3],
    d: f32,
}

#[derive(Debug, Clone, Copy)]
struct WallFootprint {
    p0: [f32; 2],
    p1: [f32; 2],
    base_z: Option<f32>,
    crest_z: Option<f32>,
    uphill_xy: Option<[f32; 2]>,
    face_plane: Option<WallFacePlane>,
}

impl WallFootprint {
    fn recess_fade(self, old_z_opt: Option<f32>, col_height: f32) -> Option<f32> {
        let (Some(z), Some(bz), Some(cz)) = (old_z_opt, self.base_z, self.crest_z) else {
            return Some(1.0);
        };
        if cz < z - CONFORM_WALL_BAND_ABOVE_M || bz > z + CONFORM_WALL_BAND_ABOVE_M {
            return None;
        }
        if cz < z + CONFORM_WALL_CREST_PROTECT_M || bz >= z {
            return Some(0.0);
        }
        let is_tall_wall = (cz - bz) > CONFORM_WALL_LOCAL_COLUMN_HEIGHT_M
            || col_height > CONFORM_WALL_LOCAL_COLUMN_HEIGHT_M;
        Some(wall_recess_drop_fade(z - bz, is_tall_wall))
    }

    fn is_behind_face(self, x: f32, y: f32, old_z_opt: Option<f32>, closest: [f32; 2]) -> bool {
        // Test signed horizontal distance behind the battered wall face plane at elevation `old_z`
        // instead of the closest toe edge so bulges poking through a sloped masonry face are
        // recessed, not protected as backfill.
        let d_behind = if let Some(z) = old_z_opt
            && let Some(plane) = self.face_plane
        {
            plane.normal[0] * x + plane.normal[1] * y + plane.normal[2] * z - plane.d
        } else if let Some(up) = self.uphill_xy {
            (x - closest[0]) * up[0] + (y - closest[1]) * up[1]
        } else {
            0.0
        };
        d_behind > CONFORM_WALL_BEHIND_FACE_M
    }
}

struct WallFootprintAccum {
    hit: bool,
    toe_z: Option<f32>,
    crest_z: Option<f32>,
    best_blended_z: f32,
    recess_fade: f32,
    best_uphill_d2: f32,
    best_front_d2: f32,
    is_behind_uphill: bool,
}

impl Default for WallFootprintAccum {
    fn default() -> Self {
        Self {
            hit: false,
            toe_z: None,
            crest_z: None,
            best_blended_z: f32::INFINITY,
            recess_fade: 0.0,
            best_uphill_d2: f32::INFINITY,
            best_front_d2: f32::INFINITY,
            is_behind_uphill: false,
        }
    }
}

impl WallFootprintAccum {
    fn visit(
        &mut self,
        fp: WallFootprint,
        x: f32,
        y: f32,
        old_z_opt: Option<f32>,
        col_height: f32,
    ) {
        let Some(fp_fade) = fp.recess_fade(old_z_opt, col_height) else {
            return;
        };
        let margin_d2 = CONFORM_WALL_MARGIN_M * CONFORM_WALL_MARGIN_M;
        let toe_d2 = CONFORM_WALL_TOE_RADIUS_M * CONFORM_WALL_TOE_RADIUS_M;
        let (d2, closest) = closest_segment_xy_point(x, y, fp.p0, fp.p1);
        if d2 <= margin_d2 {
            self.hit = true;
            if fp.face_plane.is_some() || fp.uphill_xy.is_some() {
                let behind = fp.is_behind_face(x, y, old_z_opt, closest);
                if d2 < self.best_uphill_d2 {
                    self.best_uphill_d2 = d2;
                    self.is_behind_uphill = behind;
                }
                let seg_len = (fp.p1[0] - fp.p0[0]).hypot(fp.p1[1] - fp.p0[1]);
                if !behind
                    && seg_len >= CONFORM_WALL_FRONT_FACE_MIN_LEN_M
                    && d2 < self.best_front_d2
                {
                    self.best_front_d2 = d2;
                }
            }
        }
        if d2 <= toe_d2 {
            if fp_fade > 0.0
                && let Some(wz) = fp.base_z
            {
                if let Some(z) = old_z_opt {
                    // Pick the footprint yielding the lowest blended height so a footprint fading
                    // smoothly to 0.0 never causes a discrete jump.
                    let blended_z = z + (wz - CONFORM_WALL_RECESS_M - z) * fp_fade;
                    if blended_z < self.best_blended_z {
                        self.best_blended_z = blended_z;
                        self.toe_z = Some(wz);
                        self.recess_fade = fp_fade;
                    }
                } else {
                    self.toe_z = Some(self.toe_z.map_or(wz, |prev| prev.min(wz)));
                    self.recess_fade = 1.0;
                }
            }
            if let Some(cz) = fp.crest_z {
                self.crest_z = Some(self.crest_z.map_or(cz, |prev| prev.max(cz)));
            }
        }
    }

    fn finish(self, old_z_opt: Option<f32>) -> WallFootprintQuery {
        // At bay pilasters and return corners, prefer the main masonry front face plane over a
        // slightly closer perpendicular side face for vertices in the toe band (crest stays intact).
        let in_toe_band = old_z_opt.is_some_and(|z| {
            self.toe_z.is_some_and(|tz| z > tz + 0.05)
                && self
                    .crest_z
                    .is_some_and(|cz| z < cz - CONFORM_WALL_CREST_PROTECT_M)
        });
        let final_is_behind = if in_toe_band
            && self.best_front_d2.is_finite()
            && self.best_uphill_d2.is_finite()
            && self.best_front_d2.sqrt()
                <= self.best_uphill_d2.sqrt() + CONFORM_WALL_FRONT_FACE_TIE_M
        {
            false
        } else {
            self.is_behind_uphill
        };
        let recess_fade = if self.hit && self.toe_z.is_none() && self.crest_z.is_none() {
            1.0
        } else {
            self.recess_fade
        };
        WallFootprintQuery {
            hit: self.hit,
            toe_z: self.hit.then_some(self.toe_z).flatten(),
            crest_z: self.hit.then_some(self.crest_z).flatten(),
            is_behind_uphill: self.hit && final_is_behind,
            recess_fade: if self.hit { recess_fade } else { 0.0 },
        }
    }
}

enum RoadHit {
    OverheadRoof,
    Surface {
        inside_z: Option<f32>,
        best_edge: Option<ClosestRoadEdge>,
    },
}

#[derive(Debug, Clone, Copy)]
struct CurbSegment {
    p0: [f32; 2],
    p1: [f32; 2],
    base_z: f32,
}

#[derive(Debug, Clone, Copy)]
struct CliffAabb {
    min_xy: [f32; 2],
    max_xy: [f32; 2],
}

fn closest_segment_xy_point(x: f32, y: f32, p0: [f32; 2], p1: [f32; 2]) -> (f32, [f32; 2]) {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 1e-8 {
        (((x - p0[0]) * dx + (y - p0[1]) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cx = p0[0] + dx * t;
    let cy = p0[1] + dy * t;
    let ex = x - cx;
    let ey = y - cy;
    (ex * ex + ey * ey, [cx, cy])
}

fn triangle_uphill_xy(
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    min_z: f32,
    max_z: f32,
) -> Option<[f32; 2]> {
    if max_z - min_z <= 0.25 {
        return None;
    }
    let verts = [a, b, c];
    let mut low_sum = [0.0f32; 2];
    let mut low_n = 0.0f32;
    let mut high_sum = [0.0f32; 2];
    let mut high_n = 0.0f32;
    let mid_z = f32::midpoint(min_z, max_z);
    for v in verts {
        if v[2] <= mid_z {
            low_sum[0] += v[0];
            low_sum[1] += v[1];
            low_n += 1.0;
        } else {
            high_sum[0] += v[0];
            high_sum[1] += v[1];
            high_n += 1.0;
        }
    }
    if low_n == 0.0 || high_n == 0.0 {
        return None;
    }
    let ux = high_sum[0] / high_n - low_sum[0] / low_n;
    let uy = high_sum[1] / high_n - low_sum[1] / low_n;
    let len = ux.hypot(uy);
    (len > 0.05).then_some([ux / len, uy / len])
}

fn triangle_wall_face_plane(
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    uphill_xy: [f32; 2],
) -> Option<WallFacePlane> {
    let mut n = (Vec3::from_array(b) - Vec3::from_array(a))
        .cross(Vec3::from_array(c) - Vec3::from_array(a));
    let dot_up = n.x * uphill_xy[0] + n.y * uphill_xy[1];
    if dot_up.abs() <= 1e-6 {
        return None;
    }
    if dot_up < 0.0 {
        n = -n;
    }
    let h_len = n.x.hypot(n.y);
    if h_len <= 1e-6 {
        return None;
    }
    let normal = [n.x / h_len, n.y / h_len, n.z / h_len];
    let d = normal[0] * a[0] + normal[1] * a[1] + normal[2] * a[2];
    Some(WallFacePlane { normal, d })
}

#[derive(Debug, Clone, Copy)]
struct ClosestRoadEdge {
    z: f32,
    dist: f32,
    cp: [f32; 2],
    p0: [f32; 2],
    p1: [f32; 2],
    opp: [f32; 2],
}

impl ClosestRoadEdge {
    fn probe_ray_xy(self, x: f32, y: f32) -> Option<([f32; 2], [f32; 2])> {
        let out_n = if self.dist > 1e-4 {
            [(x - self.cp[0]) / self.dist, (y - self.cp[1]) / self.dist]
        } else {
            let edx = self.p1[0] - self.p0[0];
            let edy = self.p1[1] - self.p0[1];
            let nlen = edx.hypot(edy);
            if nlen <= 1e-6 {
                return None;
            }
            let mut ox = -edy / nlen;
            let mut oy = edx / nlen;
            if ox * (self.opp[0] - self.p0[0]) + oy * (self.opp[1] - self.p0[1]) > 0.0 {
                ox = -ox;
                oy = -oy;
            }
            [ox, oy]
        };
        let p_start = [
            self.cp[0] - CONFORM_WALL_CROSS_PROBE_BACK_M * out_n[0],
            self.cp[1] - CONFORM_WALL_CROSS_PROBE_BACK_M * out_n[1],
        ];
        Some((p_start, out_n))
    }
}

fn triangle_horizontal_slice_xy(
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    z_slice: f32,
) -> Option<([f32; 2], [f32; 2])> {
    let mut pts = [[0.0f32; 2]; 3];
    let mut count = 0usize;
    for (u, v) in [(a, b), (b, c), (c, a)] {
        let du = u[2] - z_slice;
        let dv = v[2] - z_slice;
        if du.abs() <= 1e-5 {
            let p = [u[0], u[1]];
            if count < 3
                && pts[..count]
                    .iter()
                    .all(|q| (q[0] - p[0]).hypot(q[1] - p[1]) > 1e-6)
            {
                pts[count] = p;
                count += 1;
            }
        }
        if (du > 1e-5 && dv < -1e-5) || (du < -1e-5 && dv > 1e-5) {
            let t = du / (du - dv);
            let p = [u[0] + (v[0] - u[0]) * t, u[1] + (v[1] - u[1]) * t];
            if count < 3
                && pts[..count]
                    .iter()
                    .all(|q| (q[0] - p[0]).hypot(q[1] - p[1]) > 1e-6)
            {
                pts[count] = p;
                count += 1;
            }
        }
    }
    (count == 2).then_some((pts[0], pts[1]))
}

fn segment_intersection_2d(
    a0: [f32; 2],
    a1: [f32; 2],
    b0: [f32; 2],
    b1: [f32; 2],
) -> Option<[f32; 2]> {
    let rx = a1[0] - a0[0];
    let ry = a1[1] - a0[1];
    let sx = b1[0] - b0[0];
    let sy = b1[1] - b0[1];
    let qpx = b0[0] - a0[0];
    let qpy = b0[1] - a0[1];
    let denom = rx * sy - ry * sx;
    if denom.abs() <= 1e-8 {
        let r_len2 = rx * rx + ry * ry;
        if r_len2 <= 1e-10 {
            return (point_to_segment_xy_d2(a0[0], a0[1], b0, b1) <= 1e-6).then_some(a0);
        }
        if (qpx * ry - qpy * rx).abs() > 1e-5 * r_len2.sqrt() {
            return None;
        }
        let t0 = (qpx * rx + qpy * ry) / r_len2;
        let t1 = ((b1[0] - a0[0]) * rx + (b1[1] - a0[1]) * ry) / r_len2;
        let t_min = t0.min(t1);
        let t_max = t0.max(t1);
        if t_max < -1e-5 || t_min > 1.0 + 1e-5 {
            return None;
        }
        let t = t_min.clamp(0.0, 1.0);
        return Some([a0[0] + t * rx, a0[1] + t * ry]);
    }
    let t = (qpx * sy - qpy * sx) / denom;
    let u = (qpx * ry - qpy * rx) / denom;
    ((-1e-5..=1.0 + 1e-5).contains(&t) && (-1e-5..=1.0 + 1e-5).contains(&u))
        .then_some([a0[0] + t * rx, a0[1] + t * ry])
}

fn point_to_segment_xy_d2(x: f32, y: f32, p0: [f32; 2], p1: [f32; 2]) -> f32 {
    closest_segment_xy_point(x, y, p0, p1).0
}

fn cell_box_distance_m(ax: i32, ay: i32, bx: i32, by: i32, cell_m: f32) -> f32 {
    let dx = (ax - bx).abs().saturating_sub(1) as f32 * cell_m;
    let dy = (ay - by).abs().saturating_sub(1) as f32 * cell_m;
    dx.hypot(dy)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShoulderConformMode {
    Terrain,
    Prop,
}

#[derive(Debug, Clone, Copy)]
struct WallFootprintQuery {
    hit: bool,
    toe_z: Option<f32>,
    crest_z: Option<f32>,
    is_behind_uphill: bool,
    recess_fade: f32,
}

/// Spatial index of road triangles used by [`conform_terrain_to_roads`] AND roadside prop/fence
/// grounding so every roadside board, chevron sign, barrier, and yellow fence within the `0..2.5 m`
/// conformed verge follows the exact same `dz` offset applied to the terrain beneath it.
///
/// Optionally carries retaining-wall footprints (recessing low/road-side vertices `0.20 m` below
/// the wall column's minimum toe Z within `0.55 m` while protecting elevated yards/driveways near
/// or above the wall crest), cliff/rock AABBs (suppressing upward lift), concrete curb/border
/// footprints (capping skirt lift at curb base Z within `0.50 m`), and river spawner meshes
/// (recessing riverbed terrain `0.15 m` below flowing water outside road asphalt).
pub struct RoadShoulderConformer {
    road_tris: Vec<WorldTri>,
    grid: HashMap<(i32, i32), Vec<usize>>,
    wall_footprints: Vec<WallFootprint>,
    wall_grid: HashMap<(i32, i32), Vec<usize>>,
    wall_tris: Vec<WorldTri>,
    wall_tri_grid: HashMap<(i32, i32), Vec<usize>>,
    wall_toe_cells: HashMap<(i32, i32), f32>,
    wall_crest_cells: HashMap<(i32, i32), f32>,
    cliff_aabbs: Vec<CliffAabb>,
    cliff_grid: HashMap<(i32, i32), Vec<usize>>,
    curb_segments: Vec<CurbSegment>,
    curb_grid: HashMap<(i32, i32), Vec<usize>>,
    river_tris: Vec<WorldTri>,
    river_grid: HashMap<(i32, i32), Vec<usize>>,
    tunnel_tris: Vec<WorldTri>,
    tunnel_grid: HashMap<(i32, i32), Vec<usize>>,
    buried_tunnel_road_tris: Vec<WorldTri>,
    buried_tunnel_road_grid: HashMap<(i32, i32), Vec<usize>>,
}

fn merge_vertical_span(spans: &mut Vec<(f32, f32)>, mut lo: f32, mut hi: f32) {
    let mut i = 0;
    while i < spans.len() {
        let (s_lo, s_hi) = spans[i];
        if lo <= s_hi + CONFORM_WALL_TIER_GAP_M && s_lo <= hi + CONFORM_WALL_TIER_GAP_M {
            lo = lo.min(s_lo);
            hi = hi.max(s_hi);
            spans.swap_remove(i);
        } else {
            i += 1;
        }
    }
    spans.push((lo, hi));
}

impl RoadShoulderConformer {
    /// Build a shoulder conformer from world-space WRCG road triangles (meters).
    #[must_use]
    pub fn build(road_tris_m: &[WorldTri]) -> Self {
        let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        for (idx, &(a, b, c)) in road_tris_m.iter().enumerate() {
            let min_x = a[0].min(b[0]).min(c[0]) - CONFORM_SHOULDER_M;
            let max_x = a[0].max(b[0]).max(c[0]) + CONFORM_SHOULDER_M;
            let min_y = a[1].min(b[1]).min(c[1]) - CONFORM_SHOULDER_M;
            let max_y = a[1].max(b[1]).max(c[1]) + CONFORM_SHOULDER_M;
            let cx0 = (min_x / CONFORM_GRID_CELL_M).floor() as i32;
            let cx1 = (max_x / CONFORM_GRID_CELL_M).floor() as i32;
            let cy0 = (min_y / CONFORM_GRID_CELL_M).floor() as i32;
            let cy1 = (max_y / CONFORM_GRID_CELL_M).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    grid.entry((cx, cy)).or_default().push(idx);
                }
            }
        }
        Self {
            road_tris: road_tris_m.to_vec(),
            grid,
            wall_footprints: Vec::new(),
            wall_grid: HashMap::new(),
            wall_tris: Vec::new(),
            wall_tri_grid: HashMap::new(),
            wall_toe_cells: HashMap::new(),
            wall_crest_cells: HashMap::new(),
            cliff_aabbs: Vec::new(),
            cliff_grid: HashMap::new(),
            curb_segments: Vec::new(),
            curb_grid: HashMap::new(),
            river_tris: Vec::new(),
            river_grid: HashMap::new(),
            tunnel_tris: Vec::new(),
            tunnel_grid: HashMap::new(),
            buried_tunnel_road_tris: Vec::new(),
            buried_tunnel_road_grid: HashMap::new(),
        }
    }

    fn push_wall_footprint(&mut self, fp: WallFootprint) {
        if !(fp.p0[0].is_finite()
            && fp.p0[1].is_finite()
            && fp.p1[0].is_finite()
            && fp.p1[1].is_finite())
        {
            return;
        }
        let idx = self.wall_footprints.len();
        self.wall_footprints.push(fp);
        let min_x = fp.p0[0].min(fp.p1[0]);
        let max_x = fp.p0[0].max(fp.p1[0]);
        let min_y = fp.p0[1].min(fp.p1[1]);
        let max_y = fp.p0[1].max(fp.p1[1]);
        let cx0 = (min_x / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cx1 = (max_x / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cy0 = (min_y / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cy1 = (max_y / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                self.wall_grid.entry((cx, cy)).or_default().push(idx);
            }
        }
    }

    fn push_wall_tri(&mut self, tri: WorldTri) {
        let (a, b, c) = tri;
        let idx = self.wall_tris.len();
        self.wall_tris.push(tri);
        let min_x = a[0].min(b[0]).min(c[0]);
        let max_x = a[0].max(b[0]).max(c[0]);
        let min_y = a[1].min(b[1]).min(c[1]);
        let max_y = a[1].max(b[1]).max(c[1]);
        let cx0 = (min_x / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cx1 = (max_x / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cy0 = (min_y / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cy1 = (max_y / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                self.wall_tri_grid.entry((cx, cy)).or_default().push(idx);
            }
        }
    }

    fn record_wall_toe_edge(&mut self, u: [f32; 3], v: [f32; 3]) {
        if !(u[0].is_finite()
            && u[1].is_finite()
            && u[2].is_finite()
            && v[0].is_finite()
            && v[1].is_finite()
            && v[2].is_finite())
        {
            return;
        }
        let len_xy = (v[0] - u[0]).hypot(v[1] - u[1]);
        let steps = ((len_xy / (0.5 * CONFORM_WALL_TOE_CELL_M)).ceil() as usize).clamp(1, 512);
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let sx = u[0] + (v[0] - u[0]) * t;
            let sy = u[1] + (v[1] - u[1]) * t;
            let sz = u[2] + (v[2] - u[2]) * t;
            let key = (
                (sx / CONFORM_WALL_TOE_CELL_M).floor() as i32,
                (sy / CONFORM_WALL_TOE_CELL_M).floor() as i32,
            );
            self.wall_toe_cells
                .entry(key)
                .and_modify(|prev| *prev = prev.min(sz))
                .or_insert(sz);
            self.wall_crest_cells
                .entry(key)
                .and_modify(|prev| *prev = prev.max(sz))
                .or_insert(sz);
        }
    }

    fn recompute_wall_column_toe_z(&mut self) {
        if self.wall_footprints.is_empty() {
            return;
        }
        let mut cell_spans: HashMap<(i32, i32), Vec<(f32, f32)>> = HashMap::new();
        for fp in &self.wall_footprints {
            let (Some(bz), Some(cz)) = (fp.base_z, fp.crest_z) else {
                continue;
            };
            let len_xy = (fp.p1[0] - fp.p0[0]).hypot(fp.p1[1] - fp.p0[1]);
            let steps = ((len_xy / (0.5 * CONFORM_WALL_TOE_CELL_M)).ceil() as usize).clamp(1, 512);
            for s in 0..=steps {
                let t = s as f32 / steps as f32;
                let sx = fp.p0[0] + (fp.p1[0] - fp.p0[0]) * t;
                let sy = fp.p0[1] + (fp.p1[1] - fp.p0[1]) * t;
                let key = (
                    (sx / CONFORM_WALL_TOE_CELL_M).floor() as i32,
                    (sy / CONFORM_WALL_TOE_CELL_M).floor() as i32,
                );
                merge_vertical_span(cell_spans.entry(key).or_default(), bz, cz);
            }
        }
        let r_cells = (CONFORM_WALL_COLUMN_RADIUS_M / CONFORM_WALL_TOE_CELL_M).ceil() as i32;
        let mut column_spans: HashMap<(i32, i32), Vec<(f32, f32)>> =
            HashMap::with_capacity(cell_spans.len());
        for &(cx, cy) in cell_spans.keys() {
            let mut merged = Vec::new();
            for dy in -r_cells..=r_cells {
                for dx in -r_cells..=r_cells {
                    if cell_box_distance_m(cx, cy, cx + dx, cy + dy, CONFORM_WALL_TOE_CELL_M)
                        <= CONFORM_WALL_COLUMN_RADIUS_M
                        && let Some(spans) = cell_spans.get(&(cx + dx, cy + dy))
                    {
                        for &(lo, hi) in spans {
                            merge_vertical_span(&mut merged, lo, hi);
                        }
                    }
                }
            }
            column_spans.insert((cx, cy), merged);
        }
        for fp in &mut self.wall_footprints {
            let (Some(bz), Some(cz)) = (fp.base_z, fp.crest_z) else {
                continue;
            };
            let mut best_z = bz;
            let mut best_crest = cz;
            let mid = [
                f32::midpoint(fp.p0[0], fp.p1[0]),
                f32::midpoint(fp.p0[1], fp.p1[1]),
            ];
            for p in [fp.p0, fp.p1, mid] {
                let key = (
                    (p[0] / CONFORM_WALL_TOE_CELL_M).floor() as i32,
                    (p[1] / CONFORM_WALL_TOE_CELL_M).floor() as i32,
                );
                if let Some(spans) = column_spans.get(&key) {
                    for &(lo, hi) in spans {
                        if bz <= hi + CONFORM_WALL_TIER_GAP_M && lo <= cz + CONFORM_WALL_TIER_GAP_M
                        {
                            best_z = best_z.min(lo);
                            best_crest = best_crest.max(hi);
                        }
                    }
                }
            }
            if best_crest - best_z <= CONFORM_WALL_LOCAL_COLUMN_HEIGHT_M {
                fp.base_z = Some(best_z);
                fp.crest_z = Some(best_crest);
            }
        }
    }

    /// Register vertical retaining-wall footprint sample points (`[x, y]` WRCG meters) so low
    /// terrain vertices within `0.75 m` (outside road asphalt) stay recessed below the road/wall
    /// elevation instead of poking through the wall face.
    #[must_use]
    pub fn with_wall_footprints(mut self, points_xy_m: &[[f32; 2]]) -> Self {
        for &p in points_xy_m {
            self.push_wall_footprint(WallFootprint {
                p0: p,
                p1: p,
                base_z: None,
                crest_z: None,
                uphill_xy: None,
                face_plane: None,
            });
        }
        self
    }

    /// Register vertical retaining-wall XY footprint segments (`([x0, y0], [x1, y1])` meters).
    #[must_use]
    pub fn with_wall_segments(mut self, segments_xy_m: &[([f32; 2], [f32; 2])]) -> Self {
        for &(p0, p1) in segments_xy_m {
            self.push_wall_footprint(WallFootprint {
                p0,
                p1,
                base_z: None,
                crest_z: None,
                uphill_xy: None,
                face_plane: None,
            });
        }
        self
    }

    /// Register retaining-wall triangles (e.g. from `SplineSkinned` `WALL`/`TUNNEL`/`STONEWALL`
    /// `.PRM`s). Tracks both minimum toe Z and maximum crest Z (plus battered uphill backfill
    /// plane) across each wall column so low/road-side terrain stays tucked behind the masonry
    /// face without gouging elevated yards/driveways behind the wall.
    #[must_use]
    pub fn with_wall_footprint_tris(mut self, wall_tris_m: &[WorldTri]) -> Self {
        for &(a, b, c) in wall_tris_m {
            if !(a[0].is_finite()
                && a[1].is_finite()
                && a[2].is_finite()
                && b[0].is_finite()
                && b[1].is_finite()
                && b[2].is_finite()
                && c[0].is_finite()
                && c[1].is_finite()
                && c[2].is_finite())
            {
                continue;
            }
            let min_z = a[2].min(b[2]).min(c[2]);
            let max_z = a[2].max(b[2]).max(c[2]);
            let uphill_xy = triangle_uphill_xy(a, b, c, min_z, max_z);
            let face_plane = uphill_xy.and_then(|up| triangle_wall_face_plane(a, b, c, up));
            self.push_wall_tri((a, b, c));
            for (u, v) in [(a, b), (b, c), (c, a)] {
                self.record_wall_toe_edge(u, v);
                self.push_wall_footprint(WallFootprint {
                    p0: [u[0], u[1]],
                    p1: [v[0], v[1]],
                    base_z: Some(min_z),
                    crest_z: Some(max_z),
                    uphill_xy,
                    face_plane,
                });
            }
        }
        self.recompute_wall_column_toe_z();
        self
    }

    /// Register roadside cliff/rock XY AABBs (`(min_xy_m, max_xy_m)` in WRCG meters), padded by
    /// `0.50 m` internally. Upward terrain lifting is skipped inside every registered footprint so
    /// `RoadShoulderConformer` never yanks coarse terrain upward through roadside cliffs/boulders.
    #[must_use]
    pub fn with_cliff_footprints(mut self, aabbs_xy_m: &[([f32; 2], [f32; 2])]) -> Self {
        for &(p0, p1) in aabbs_xy_m {
            if !(p0[0].is_finite() && p0[1].is_finite() && p1[0].is_finite() && p1[1].is_finite()) {
                continue;
            }
            let min_xy = [
                p0[0].min(p1[0]) - CONFORM_CLIFF_PAD_M,
                p0[1].min(p1[1]) - CONFORM_CLIFF_PAD_M,
            ];
            let max_xy = [
                p0[0].max(p1[0]) + CONFORM_CLIFF_PAD_M,
                p0[1].max(p1[1]) + CONFORM_CLIFF_PAD_M,
            ];
            let idx = self.cliff_aabbs.len();
            self.cliff_aabbs.push(CliffAabb { min_xy, max_xy });
            let cx0 = (min_xy[0] / CONFORM_GRID_CELL_M).floor() as i32;
            let cx1 = (max_xy[0] / CONFORM_GRID_CELL_M).floor() as i32;
            let cy0 = (min_xy[1] / CONFORM_GRID_CELL_M).floor() as i32;
            let cy1 = (max_xy[1] / CONFORM_GRID_CELL_M).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    self.cliff_grid.entry((cx, cy)).or_default().push(idx);
                }
            }
        }
        self
    }

    /// Register `SplineSkinned` `KERB`/`BORDER_ROAD` world triangles (WRCG meters). Skips upward
    /// shoulder-skirt lifting above the local curb base Z within `0.50 m` so terrain never buries
    /// concrete curbs.
    #[must_use]
    pub fn with_curb_footprints(mut self, curb_tris_m: &[WorldTri]) -> Self {
        for &(a, b, c) in curb_tris_m {
            if !(a[0].is_finite()
                && a[1].is_finite()
                && a[2].is_finite()
                && b[0].is_finite()
                && b[1].is_finite()
                && b[2].is_finite()
                && c[0].is_finite()
                && c[1].is_finite()
                && c[2].is_finite())
            {
                continue;
            }
            let base_z = a[2].min(b[2]).min(c[2]);
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let idx = self.curb_segments.len();
                let p0 = [u[0], u[1]];
                let p1 = [v[0], v[1]];
                self.curb_segments.push(CurbSegment { p0, p1, base_z });
                let cx0 = (p0[0].min(p1[0]) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
                let cx1 = (p0[0].max(p1[0]) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
                let cy0 = (p0[1].min(p1[1]) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
                let cy1 = (p0[1].max(p1[1]) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
                for cy in cy0..=cy1 {
                    for cx in cx0..=cx1 {
                        self.curb_grid.entry((cx, cy)).or_default().push(idx);
                    }
                }
            }
        }
        self
    }

    /// Register `SplineSkinned` `RIVER_SPAWNER` (`WrcgMaterialClass::Water`) world triangles in
    /// WRCG meters. Recesses terrain `-0.15 m` below river Z inside the channel plus a `1.00 m`
    /// bank margin (skipped inside road asphalt `rdist <= 0.15 m`) so flowing `M_Water` clears
    /// coarse terrain dirt.
    #[must_use]
    pub fn with_river_footprints(mut self, river_tris_m: &[WorldTri]) -> Self {
        for &(a, b, c) in river_tris_m {
            if !(a[0].is_finite()
                && a[1].is_finite()
                && a[2].is_finite()
                && b[0].is_finite()
                && b[1].is_finite()
                && b[2].is_finite()
                && c[0].is_finite()
                && c[1].is_finite()
                && c[2].is_finite())
            {
                continue;
            }
            let idx = self.river_tris.len();
            self.river_tris.push((a, b, c));
            let min_x = a[0].min(b[0]).min(c[0]) - CONFORM_RIVER_MARGIN_M;
            let max_x = a[0].max(b[0]).max(c[0]) + CONFORM_RIVER_MARGIN_M;
            let min_y = a[1].min(b[1]).min(c[1]) - CONFORM_RIVER_MARGIN_M;
            let max_y = a[1].max(b[1]).max(c[1]) + CONFORM_RIVER_MARGIN_M;
            let cx0 = (min_x / CONFORM_GRID_CELL_M).floor() as i32;
            let cx1 = (max_x / CONFORM_GRID_CELL_M).floor() as i32;
            let cy0 = (min_y / CONFORM_GRID_CELL_M).floor() as i32;
            let cy1 = (max_y / CONFORM_GRID_CELL_M).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    self.river_grid.entry((cx, cy)).or_default().push(idx);
                }
            }
        }
        self
    }

    /// Register `TUNNEL` `.PRM` shell/portal triangles (WRCG meters) strictly as XY tunnel-zone
    /// bounds (walls, parapets, and roofs are never used as bore-floor surfaces in
    /// [`Self::tri_pierces_tunnel_bore`]).
    #[must_use]
    pub fn with_tunnel_zone_tris(mut self, tunnel_tris_m: &[WorldTri]) -> Self {
        Self::insert_tunnel_tris_into(tunnel_tris_m, &mut self.tunnel_tris, &mut self.tunnel_grid);
        self
    }

    /// Register upward-facing `PrmTriZone::BuriedTunnel` road-floor triangles (WRCG meters) as
    /// both XY tunnel-zone bounds and true bore-floor surfaces for
    /// [`Self::tri_pierces_tunnel_bore`].
    #[must_use]
    pub fn with_buried_tunnel_road_tris(mut self, road_tris_m: &[WorldTri]) -> Self {
        Self::insert_tunnel_tris_into(road_tris_m, &mut self.tunnel_tris, &mut self.tunnel_grid);
        Self::insert_tunnel_tris_into(
            road_tris_m,
            &mut self.buried_tunnel_road_tris,
            &mut self.buried_tunnel_road_grid,
        );
        self
    }

    fn insert_tunnel_tris_into(
        tris_m: &[WorldTri],
        dst: &mut Vec<WorldTri>,
        grid: &mut HashMap<(i32, i32), Vec<usize>>,
    ) {
        for &(a, b, c) in tris_m {
            if !(a[0].is_finite()
                && a[1].is_finite()
                && a[2].is_finite()
                && b[0].is_finite()
                && b[1].is_finite()
                && b[2].is_finite()
                && c[0].is_finite()
                && c[1].is_finite()
                && c[2].is_finite())
            {
                continue;
            }
            let idx = dst.len();
            dst.push((a, b, c));
            let min_x = a[0].min(b[0]).min(c[0]) - CONFORM_TUNNEL_ZONE_PAD_M;
            let max_x = a[0].max(b[0]).max(c[0]) + CONFORM_TUNNEL_ZONE_PAD_M;
            let min_y = a[1].min(b[1]).min(c[1]) - CONFORM_TUNNEL_ZONE_PAD_M;
            let max_y = a[1].max(b[1]).max(c[1]) + CONFORM_TUNNEL_ZONE_PAD_M;
            let cx0 = (min_x / CONFORM_GRID_CELL_M).floor() as i32;
            let cx1 = (max_x / CONFORM_GRID_CELL_M).floor() as i32;
            let cy0 = (min_y / CONFORM_GRID_CELL_M).floor() as i32;
            let cy1 = (max_y / CONFORM_GRID_CELL_M).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    grid.entry((cx, cy)).or_default().push(idx);
                }
            }
        }
    }

    fn tri_overlaps_tunnel_zone(&self, min_x: f32, max_x: f32, min_y: f32, max_y: f32) -> bool {
        if self.tunnel_grid.is_empty() {
            return false;
        }
        let cx0 = (min_x / CONFORM_GRID_CELL_M).floor() as i32;
        let cx1 = (max_x / CONFORM_GRID_CELL_M).floor() as i32;
        let cy0 = (min_y / CONFORM_GRID_CELL_M).floor() as i32;
        let cy1 = (max_y / CONFORM_GRID_CELL_M).floor() as i32;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let Some(indices) = self.tunnel_grid.get(&(cx, cy)) else {
                    continue;
                };
                for &ti in indices {
                    let (a, b, c) = self.tunnel_tris[ti];
                    let tmin_x = a[0].min(b[0]).min(c[0]) - CONFORM_TUNNEL_ZONE_PAD_M;
                    let tmax_x = a[0].max(b[0]).max(c[0]) + CONFORM_TUNNEL_ZONE_PAD_M;
                    let tmin_y = a[1].min(b[1]).min(c[1]) - CONFORM_TUNNEL_ZONE_PAD_M;
                    let tmax_y = a[1].max(b[1]).max(c[1]) + CONFORM_TUNNEL_ZONE_PAD_M;
                    if tmax_x >= min_x && tmin_x <= max_x && tmax_y >= min_y && tmin_y <= max_y {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn has_roof_vertex_over_road(verts: WorldTri, road: WorldTri) -> bool {
        [verts.0, verts.1, verts.2].into_iter().any(|v| {
            barycentric_xy_z(v[0], v[1], road.0, road.1, road.2)
                .is_some_and(|z_r| v[2] >= z_r + TUNNEL_ROOF_CLEAR_M)
        })
    }

    fn tri_pierces_road_tri(tri: WorldTri, road: WorldTri, in_tunnel_zone: bool) -> bool {
        let (ta, tb, tc) = tri;
        let (ra, rb, rc) = road;
        let (poly, len) = clip_road_to_terrain_tri_xy(ta, tb, tc, ra, rb, rc);
        if len < 3 {
            return false;
        }
        let mut min_dz = f32::INFINITY;
        let mut max_dz = f32::NEG_INFINITY;
        for &(px, py) in &poly[..len] {
            let Some(w) = barycentric_weights_local_xy(px, py, ta, tb, tc) else {
                continue;
            };
            let Some(z_r) = barycentric_z_local_xy(px, py, ta, ra, rb, rc) else {
                continue;
            };
            let z_t = w[0] * ta[2] + w[1] * tb[2] + w[2] * tc[2];
            let dz = z_t - z_r;
            min_dz = min_dz.min(dz);
            max_dz = max_dz.max(dz);
        }
        let floor_to_roof = min_dz <= TUNNEL_BORE_LOW_M
            && max_dz >= TUNNEL_ROOF_CLEAR_M
            && (in_tunnel_zone || Self::has_roof_vertex_over_road(tri, road));
        let upper_arch_pierce =
            in_tunnel_zone && min_dz < TUNNEL_ARCH_CEILING_M && max_dz >= TUNNEL_ROOF_CLEAR_M;
        floor_to_roof || upper_arch_pierce
    }

    /// True when terrain triangle `(ta, tb, tc)` (WRCG meters) slices vertically through a road
    /// tunnel bore (floor `<= z_road + 1.2 m` to roof `>= z_road + 2.5 m`) either inside a
    /// registered tunnel zone (`BuriedTunnel` / `TUNNEL` `.PRM` padded by `4.0 m`) or with a roof
    /// vertex directly overhead inside the road surface. Inside a tunnel zone, narrow-span
    /// (`< 1.3 m`) `0.5 m` arch shards dipping below `TUNNEL_ARCH_CEILING_M` with
    /// `max_dz >= TUNNEL_ROOF_CLEAR_M` are also culled while solid roofs
    /// (`min_dz >= TUNNEL_ARCH_CEILING_M`) and open-air steep cliffs stay intact.
    #[must_use]
    pub fn tri_pierces_tunnel_bore(&self, ta: [f32; 3], tb: [f32; 3], tc: [f32; 3]) -> bool {
        let t_min_x = ta[0].min(tb[0]).min(tc[0]);
        let t_max_x = ta[0].max(tb[0]).max(tc[0]);
        let t_min_y = ta[1].min(tb[1]).min(tc[1]);
        let t_max_y = ta[1].max(tb[1]).max(tc[1]);
        let in_tunnel_zone = self.tri_overlaps_tunnel_zone(t_min_x, t_max_x, t_min_y, t_max_y);
        let min_z = ta[2].min(tb[2]).min(tc[2]);
        let max_z = ta[2].max(tb[2]).max(tc[2]);
        if !in_tunnel_zone && max_z - min_z < TUNNEL_BORE_MIN_SPAN_M {
            return false;
        }
        let cx0 = (t_min_x / CONFORM_GRID_CELL_M).floor() as i32;
        let cx1 = (t_max_x / CONFORM_GRID_CELL_M).floor() as i32;
        let cy0 = (t_min_y / CONFORM_GRID_CELL_M).floor() as i32;
        let cy1 = (t_max_y / CONFORM_GRID_CELL_M).floor() as i32;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                if let Some(list) = self.grid.get(&(cx, cy)) {
                    for &ti in list {
                        if Self::tri_pierces_road_tri(
                            (ta, tb, tc),
                            self.road_tris[ti],
                            in_tunnel_zone,
                        ) {
                            return true;
                        }
                    }
                }
                if in_tunnel_zone && let Some(list) = self.buried_tunnel_road_grid.get(&(cx, cy)) {
                    for &ti in list {
                        if Self::tri_pierces_road_tri(
                            (ta, tb, tc),
                            self.buried_tunnel_road_tris[ti],
                            true,
                        ) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Mark any non-hole terrain triangle that slices vertically through a road tunnel bore with
    /// the `.PWS` hole bit (`0x80`), returning the number of newly culled triangles.
    pub fn cull_tunnel_bore_tri_layers(
        &self,
        positions_m: &[[f32; 3]],
        triangles: &[[u32; 3]],
        tri_layers: &mut [u8],
    ) -> usize {
        let mut culled = 0usize;
        let n = positions_m.len();
        for (&tri, layer) in triangles.iter().zip(tri_layers.iter_mut()) {
            if (*layer & 0x80) != 0 {
                continue;
            }
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 < n
                && i1 < n
                && i2 < n
                && self.tri_pierces_tunnel_bore(positions_m[i0], positions_m[i1], positions_m[i2])
            {
                *layer |= 0x80;
                culled += 1;
            }
        }
        culled
    }

    fn wall_column_height_at(&self, x: f32, y: f32) -> f32 {
        if self.wall_toe_cells.is_empty() {
            return 0.0;
        }
        let cx = (x / CONFORM_WALL_TOE_CELL_M).floor() as i32;
        let cy = (y / CONFORM_WALL_TOE_CELL_M).floor() as i32;
        let r_cells = (CONFORM_WALL_COLUMN_RADIUS_M / CONFORM_WALL_TOE_CELL_M).ceil() as i32;
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for dy in -r_cells..=r_cells {
            for dx in -r_cells..=r_cells {
                if cell_box_distance_m(cx, cy, cx + dx, cy + dy, CONFORM_WALL_TOE_CELL_M)
                    <= CONFORM_WALL_COLUMN_RADIUS_M
                {
                    if let Some(&bz) = self.wall_toe_cells.get(&(cx + dx, cy + dy)) {
                        min_z = min_z.min(bz);
                    }
                    if let Some(&cz) = self.wall_crest_cells.get(&(cx + dx, cy + dy)) {
                        max_z = max_z.max(cz);
                    }
                }
            }
        }
        if min_z.is_finite() && max_z.is_finite() {
            (max_z - min_z).max(0.0)
        } else {
            0.0
        }
    }

    fn query_wall_footprint_full(&self, x: f32, y: f32, old_z: f32) -> WallFootprintQuery {
        self.query_wall_footprint_at(x, y, Some(old_z))
    }

    fn query_wall_footprint_at(
        &self,
        x: f32,
        y: f32,
        old_z_opt: Option<f32>,
    ) -> WallFootprintQuery {
        if self.wall_grid.is_empty() {
            return WallFootprintQuery {
                hit: false,
                toe_z: None,
                crest_z: None,
                is_behind_uphill: false,
                recess_fade: 0.0,
            };
        }
        let cx0 = ((x - CONFORM_WALL_TOE_RADIUS_M) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cx1 = ((x + CONFORM_WALL_TOE_RADIUS_M) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cy0 = ((y - CONFORM_WALL_TOE_RADIUS_M) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cy1 = ((y + CONFORM_WALL_TOE_RADIUS_M) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let col_height = if old_z_opt.is_some() {
            self.wall_column_height_at(x, y)
        } else {
            0.0
        };
        let mut accum = WallFootprintAccum::default();
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let Some(indices) = self.wall_grid.get(&(cx, cy)) else {
                    continue;
                };
                for &wi in indices {
                    accum.visit(self.wall_footprints[wi], x, y, old_z_opt, col_height);
                }
            }
        }
        accum.finish(old_z_opt)
    }

    #[cfg(test)]
    fn query_wall_footprint(&self, x: f32, y: f32) -> (bool, Option<f32>) {
        let q = self.query_wall_footprint_at(x, y, None);
        (q.hit, q.toe_z)
    }

    fn is_near_cliff(&self, x: f32, y: f32) -> bool {
        if self.cliff_grid.is_empty() {
            return false;
        }
        let cx = (x / CONFORM_GRID_CELL_M).floor() as i32;
        let cy = (y / CONFORM_GRID_CELL_M).floor() as i32;
        let Some(indices) = self.cliff_grid.get(&(cx, cy)) else {
            return false;
        };
        indices.iter().any(|&ci| {
            let aabb = self.cliff_aabbs[ci];
            x >= aabb.min_xy[0] && x <= aabb.max_xy[0] && y >= aabb.min_xy[1] && y <= aabb.max_xy[1]
        })
    }

    fn query_curb_base_z(&self, x: f32, y: f32) -> Option<f32> {
        if self.curb_grid.is_empty() {
            return None;
        }
        let cx0 = ((x - CONFORM_CURB_MARGIN_M) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cx1 = ((x + CONFORM_CURB_MARGIN_M) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cy0 = ((y - CONFORM_CURB_MARGIN_M) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cy1 = ((y + CONFORM_CURB_MARGIN_M) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let max_d2 = CONFORM_CURB_MARGIN_M * CONFORM_CURB_MARGIN_M;
        let mut min_z: Option<f32> = None;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let Some(indices) = self.curb_grid.get(&(cx, cy)) else {
                    continue;
                };
                for &ci in indices {
                    let seg = self.curb_segments[ci];
                    if point_to_segment_xy_d2(x, y, seg.p0, seg.p1) <= max_d2 {
                        min_z = Some(min_z.map_or(seg.base_z, |prev| prev.min(seg.base_z)));
                    }
                }
            }
        }
        min_z
    }

    fn query_river_z(&self, x: f32, y: f32) -> Option<f32> {
        if self.river_grid.is_empty() {
            return None;
        }
        let cx = (x / CONFORM_GRID_CELL_M).floor() as i32;
        let cy = (y / CONFORM_GRID_CELL_M).floor() as i32;
        let indices = self.river_grid.get(&(cx, cy))?;
        let mut inside_z: Option<f32> = None;
        let mut best_edge_d2 = CONFORM_RIVER_MARGIN_M * CONFORM_RIVER_MARGIN_M;
        let mut edge_z: Option<f32> = None;
        for &ri in indices {
            let (a, b, c) = self.river_tris[ri];
            if let Some(rz) = barycentric_xy_z(x, y, a, b, c) {
                inside_z = Some(inside_z.map_or(rz, |prev| prev.min(rz)));
            } else if inside_z.is_none() {
                for (p0, p1) in [(a, b), (b, c), (c, a)] {
                    let (d2, z_e) = closest_segment_xy_z(x, y, p0, p1);
                    if d2 <= best_edge_d2 {
                        best_edge_d2 = d2;
                        edge_z = Some(z_e);
                    }
                }
            }
        }
        inside_z.or(edge_z)
    }

    fn query_road_hit(&self, x: f32, y: f32, old_z: f32) -> RoadHit {
        let cx = (x / CONFORM_GRID_CELL_M).floor() as i32;
        let cy = (y / CONFORM_GRID_CELL_M).floor() as i32;
        let mut inside_z: Option<f32> = None;
        let mut overhead_roof_strict = false;
        let mut best_edge_d2 = CONFORM_SHOULDER_M * CONFORM_SHOULDER_M;
        let mut best_edge: Option<ClosestRoadEdge> = None;

        if let Some(tri_indices) = self.grid.get(&(cx, cy)) {
            for &ti in tri_indices {
                let (a, b, c) = self.road_tris[ti];
                if let Some(z_road) = barycentric_xy_z(x, y, a, b, c) {
                    if old_z > z_road + TUNNEL_ROOF_CLEAR_M {
                        if self.is_interior_overhead_hit(x, y, ti, tri_indices) {
                            overhead_roof_strict = true;
                            continue;
                        }
                    } else {
                        inside_z = Some(inside_z.map_or(z_road, |prev| prev.min(z_road)));
                        continue;
                    }
                }
                if inside_z.is_none() {
                    for (p0, p1, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                        let (d2, z_e, t) = closest_segment_xy_zt(x, y, p0, p1);
                        if d2 <= best_edge_d2 {
                            best_edge_d2 = d2;
                            best_edge = Some(ClosestRoadEdge {
                                z: z_e,
                                dist: d2.sqrt(),
                                cp: [p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t],
                                p0: [p0[0], p0[1]],
                                p1: [p1[0], p1[1]],
                                opp: [opp[0], opp[1]],
                            });
                        }
                    }
                }
            }
        }
        if inside_z.is_none() && overhead_roof_strict {
            // Preserve tunnel-roof / overpass terrain vertices sitting > 2.5 m directly above
            // the road interior (including shared interior quad diagonals).
            return RoadHit::OverheadRoof;
        }
        RoadHit::Surface {
            inside_z,
            best_edge,
        }
    }

    /// Evaluate the conformed terrain height at `(x, y, old_z)` in WRCG meters.
    /// Returns `(new_z, is_inside_road, closest_edge_z)`.
    /// Under [`ShoulderConformMode::Prop`], wall/river cutouts are skipped and upward skirt lift
    /// tightens to [`CONFORM_PROP_SKIRT_LIFT_DIST_M`] (`1.0 m`) while downward conforming stays
    /// unchanged.
    fn eval_point_with_options(
        &self,
        x: f32,
        y: f32,
        old_z: f32,
        mode: ShoulderConformMode,
    ) -> (f32, bool, Option<f32>) {
        let allow_recess = mode == ShoulderConformMode::Terrain;
        let lift_dist_m = match mode {
            ShoulderConformMode::Terrain => CONFORM_SHOULDER_M,
            ShoulderConformMode::Prop => CONFORM_PROP_SKIRT_LIFT_DIST_M,
        };
        let RoadHit::Surface {
            inside_z,
            best_edge,
        } = self.query_road_hit(x, y, old_z)
        else {
            return (old_z, false, None);
        };

        let in_shoulder = best_edge.is_some();
        let best_edge_z = best_edge.map_or(0.0, |e| e.z);
        let dist = best_edge.map_or(f32::INFINITY, |e| e.dist);
        let in_road_interior =
            inside_z.is_some() || (in_shoulder && dist <= CONFORM_ROAD_INTERIOR_PROTECT_M);
        let toe_grazing_bulge = in_shoulder
            && inside_z.is_none()
            && dist <= CONFORM_ROAD_INTERIOR_PROTECT_M
            && old_z > best_edge_z + CONFORM_ROAD_INTERIOR_PROTECT_M;

        if allow_recess
            && (!in_road_interior || toe_grazing_bulge)
            && let Some(target) =
                self.eval_wall_river_recess(x, y, old_z, best_edge, toe_grazing_bulge)
        {
            return (target, false, in_shoulder.then_some(best_edge_z));
        }

        let (mut z, is_inside_road, edge_opt) = if let Some(z_road) = inside_z {
            let deficit = z_road - old_z;
            let z = if deficit <= 0.0 {
                // Baked road surface lives directly on the terrain tile: conform terrain vertices
                // FLUSH (`0.0 cm`) to the road elevation so visual Z == `BakedData` collision Z.
                z_road
            } else if deficit > CONFORM_MAX_UPWARD_LIFT_M
                && self.query_wall_footprint_full(x, y, old_z).hit
            {
                // Leave buried retaining-wall faces below road Z instead of thrusting terrain
                // through masonry.
                old_z
            } else {
                // Smoothly fade upward lift across `[1.10 m, 2.20 m]` to match
                // `eval_shoulder_edge_height` at the road lip (`d = 0`) with zero binary cliff
                // cutoff while keeping bridges/viaducts (`>= 2.20 m`) untouched.
                let fade = shoulder_deficit_fade(
                    deficit,
                    CONFORM_MAX_SHOULDER_LIFT_M,
                    CONFORM_SHOULDER_LIFT_FADE_END_M,
                );
                old_z + deficit * fade
            };
            (z, true, None)
        } else if in_shoulder {
            let z = if allow_recess
                && in_road_interior
                && !toe_grazing_bulge
                && best_edge_z - old_z > CONFORM_MAX_UPWARD_LIFT_M
                && let Some(e) = best_edge
                && let WallFootprintQuery {
                    hit: true,
                    toe_z: Some(wz),
                    is_behind_uphill: false,
                    ..
                } = self.query_wall_footprint_full(x, y, old_z)
            {
                let raw_wall_target = wz.min(e.z) - CONFORM_WALL_RECESS_M;
                self.eval_guarded_wall_lip_target(x, y, old_z, e, Some(wz), raw_wall_target)
                    .max(old_z)
            } else {
                self.eval_shoulder_edge_height_with_lift(ShoulderEdgeLiftQuery {
                    x,
                    y,
                    old_z,
                    dist,
                    best_edge_z,
                    lift_dist_m,
                    edge: best_edge,
                })
            };
            (z, false, Some(best_edge_z))
        } else {
            (old_z, false, None)
        };
        if allow_recess {
            z = self.clamp_to_curb_ceiling(x, y, old_z, z);
        }
        (z, is_inside_road, edge_opt)
    }

    fn find_outer_wall_dist_ahead(
        &self,
        p_start: [f32; 2],
        p_end: [f32; 2],
        out_n: [f32; 2],
        z_ref: f32,
        p_end_s: f32,
    ) -> Option<f32> {
        let p_far = [
            p_end[0] + out_n[0] * CONFORM_WALL_THICK_PROBE_AHEAD_M,
            p_end[1] + out_n[1] * CONFORM_WALL_THICK_PROBE_AHEAD_M,
        ];
        let z_min = z_ref - CONFORM_WALL_CROSS_Z_HALF_SLAB_M;
        let z_max = z_ref + CONFORM_WALL_CROSS_Z_HALF_SLAB_M;
        let cx0 = (p_end[0].min(p_far[0]) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cx1 = (p_end[0].max(p_far[0]) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cy0 = (p_end[1].min(p_far[1]) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cy1 = (p_end[1].max(p_far[1]) / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let mut nearest: Option<f32> = None;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let Some(indices) = self.wall_tri_grid.get(&(cx, cy)) else {
                    continue;
                };
                for &wi in indices {
                    let (a, b, c) = self.wall_tris[wi];
                    let tri_min_z = a[2].min(b[2]).min(c[2]);
                    let tri_max_z = a[2].max(b[2]).max(c[2]);
                    if tri_max_z < z_min || tri_min_z > z_max || tri_max_z - tri_min_z <= 1e-4 {
                        continue;
                    }
                    let fn_xyz = (Vec3::from_array(b) - Vec3::from_array(a))
                        .cross(Vec3::from_array(c) - Vec3::from_array(a));
                    let fn_len = fn_xyz.x.hypot(fn_xyz.y);
                    let is_outer_face = fn_len > 1e-6
                        && (fn_xyz.x * out_n[0] + fn_xyz.y * out_n[1]) / fn_len
                            > CONFORM_WALL_OUTER_FACE_MIN_DOT;
                    if !is_outer_face {
                        continue;
                    }
                    let hit_at_z = |zs: f32| {
                        (zs >= tri_min_z && zs <= tri_max_z)
                            .then(|| triangle_horizontal_slice_xy(a, b, c, zs))
                            .flatten()
                            .and_then(|(q0, q1)| segment_intersection_2d(p_end, p_far, q0, q1))
                    };
                    let hit = hit_at_z(z_ref.clamp(tri_min_z, tri_max_z))
                        .or_else(|| hit_at_z(z_ref - CONFORM_WALL_CROSS_Z_STEP_M))
                        .or_else(|| hit_at_z(z_ref + CONFORM_WALL_CROSS_Z_STEP_M));
                    if let Some(pt) = hit {
                        let s = (pt[0] - p_start[0]) * out_n[0] + (pt[1] - p_start[1]) * out_n[1];
                        if s > p_end_s + 0.05 {
                            nearest = Some(nearest.map_or(s, |prev| prev.min(s)));
                        }
                    }
                }
            }
        }
        nearest
    }

    fn is_behind_wall_at_road_lip(&self, x: f32, y: f32, edge: ClosestRoadEdge) -> bool {
        if self.wall_tri_grid.is_empty() {
            return false;
        }
        let Some((p_start, out_n)) = edge.probe_ray_xy(x, y) else {
            return false;
        };
        let p_end = [x, y];
        let p_end_s = (p_end[0] - p_start[0]) * out_n[0] + (p_end[1] - p_start[1]) * out_n[1];
        let z_ref = edge.z - CONFORM_WALL_CROSS_Z_OFFSET_M;
        let z_min = z_ref - CONFORM_WALL_CROSS_Z_HALF_SLAB_M;
        let z_max = z_ref + CONFORM_WALL_CROSS_Z_HALF_SLAB_M;
        let min_x = p_start[0].min(p_end[0]);
        let max_x = p_start[0].max(p_end[0]);
        let min_y = p_start[1].min(p_end[1]);
        let max_y = p_start[1].max(p_end[1]);
        let cx0 = (min_x / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cx1 = (max_x / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cy0 = (min_y / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let cy1 = (max_y / CONFORM_WALL_GRID_CELL_M).floor() as i32;
        let mut pending_inner_s: Option<f32> = None;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let Some(indices) = self.wall_tri_grid.get(&(cx, cy)) else {
                    continue;
                };
                for &wi in indices {
                    let (a, b, c) = self.wall_tris[wi];
                    let tri_min_z = a[2].min(b[2]).min(c[2]);
                    let tri_max_z = a[2].max(b[2]).max(c[2]);
                    if tri_max_z < z_min || tri_min_z > z_max || tri_max_z - tri_min_z <= 1e-4 {
                        continue;
                    }
                    let hit_at_z = |zs: f32| {
                        (zs >= tri_min_z && zs <= tri_max_z)
                            .then(|| triangle_horizontal_slice_xy(a, b, c, zs))
                            .flatten()
                            .and_then(|(q0, q1)| segment_intersection_2d(p_start, p_end, q0, q1))
                    };
                    let fn_xyz = (Vec3::from_array(b) - Vec3::from_array(a))
                        .cross(Vec3::from_array(c) - Vec3::from_array(a));
                    let fn_len = fn_xyz.x.hypot(fn_xyz.y);
                    let is_outer_face = fn_len > 1e-6
                        && (fn_xyz.x * out_n[0] + fn_xyz.y * out_n[1]) / fn_len
                            > CONFORM_WALL_OUTER_FACE_MIN_DOT;
                    if is_outer_face {
                        if hit_at_z(z_ref.clamp(tri_min_z, tri_max_z)).is_some()
                            || hit_at_z(z_ref - CONFORM_WALL_CROSS_Z_STEP_M).is_some()
                            || hit_at_z(z_ref + CONFORM_WALL_CROSS_Z_STEP_M).is_some()
                        {
                            return true;
                        }
                    } else {
                        // Skip z_lo and downward clamping on inner/other faces so buried curb toes
                        // protruding below z_ref do not falsely recess shallow inner-tuck vertices.
                        // Thick retaining walls (`>= 0.55 m` inner-to-outer span along `out_n`)
                        // keep inner-lip vertices flush at `edge.z - 0.08 m` until crossing the
                        // outer face or leaving `CONFORM_WALL_THICK_INNER_TUCK_MAX_M`.
                        let inner_hit = hit_at_z(z_ref.max(tri_min_z))
                            .or_else(|| hit_at_z(z_ref + CONFORM_WALL_CROSS_Z_STEP_M));
                        if let Some(pt) = inner_hit {
                            let past_in =
                                (p_end[0] - pt[0]) * out_n[0] + (p_end[1] - pt[1]) * out_n[1];
                            let hit_from_cp =
                                (pt[0] - edge.cp[0]) * out_n[0] + (pt[1] - edge.cp[1]) * out_n[1];
                            if past_in > CONFORM_WALL_INNER_TUCK_M
                                && (hit_from_cp <= CONFORM_WALL_INNER_EDGE_INSIDE_M
                                    || past_in > CONFORM_WALL_THICK_INNER_TUCK_MAX_M)
                            {
                                if edge.dist > CONFORM_WALL_THICK_INNER_TUCK_MAX_M {
                                    return true;
                                }
                                let inner_s = (pt[0] - p_start[0]) * out_n[0]
                                    + (pt[1] - p_start[1]) * out_n[1];
                                pending_inner_s =
                                    Some(pending_inner_s.map_or(inner_s, |prev| prev.min(inner_s)));
                            }
                        }
                    }
                }
            }
        }
        if let Some(inner_s) = pending_inner_s {
            let is_inside_thick_wall = self
                .find_outer_wall_dist_ahead(p_start, p_end, out_n, z_ref, p_end_s)
                .is_some_and(|outer_s| outer_s - inner_s >= CONFORM_WALL_THICK_MIN_M);
            return !is_inside_thick_wall;
        }
        false
    }

    fn eval_guarded_wall_lip_target(
        &self,
        x: f32,
        y: f32,
        old_z: f32,
        edge: ClosestRoadEdge,
        wall_base_z: Option<f32>,
        raw_wall_target: f32,
    ) -> f32 {
        let exterior_fallback = edge.dist > CONFORM_WALL_EXTERIOR_PROTECT_DIST_M
            && wall_base_z.is_some_and(|wz| wz < edge.z - CONFORM_WALL_EXTERIOR_DEEP_FOOT_M);
        let behind_wall = !exterior_fallback
            && edge.dist < CONFORM_WALL_ROAD_LIP_FADE_END_M
            && self.is_behind_wall_at_road_lip(x, y, edge);
        apply_wall_road_lip_guard(
            old_z,
            edge.z,
            edge.dist,
            wall_base_z,
            raw_wall_target,
            behind_wall,
        )
    }

    fn eval_wall_river_recess(
        &self,
        x: f32,
        y: f32,
        old_z: f32,
        edge: Option<ClosestRoadEdge>,
        toe_grazing_bulge: bool,
    ) -> Option<f32> {
        let q = self.query_wall_footprint_full(x, y, old_z);
        let river_z = if toe_grazing_bulge {
            None
        } else {
            self.query_river_z(x, y)
        };
        let allow_wall_hit = q.hit && (!toe_grazing_bulge || q.crest_z.is_some());
        if !allow_wall_hit && river_z.is_none() {
            return None;
        }
        let mut target = old_z;
        if allow_wall_hit {
            // Never gouge elevated yards/driveways sitting near/above the wall crest or
            // genuinely behind the battered wall face plane at elevation `old_z`.
            let protected_crest = q
                .crest_z
                .is_some_and(|cz| old_z >= cz - CONFORM_WALL_CREST_PROTECT_M);
            let protected_backfill = q.is_behind_uphill
                && q.toe_z
                    .is_some_and(|wz| old_z >= wz + CONFORM_WALL_CREST_PROTECT_M);
            if !protected_crest && !protected_backfill && q.recess_fade > 0.0 {
                let ref_z = match (q.toe_z, q.crest_z, edge) {
                    (Some(wz), _, Some(e)) => Some(wz.min(e.z)),
                    (Some(wz), _, None) => Some(wz),
                    (None, None, Some(e)) => Some(e.z),
                    (None, _, _) => None,
                };
                if let Some(rz) = ref_z {
                    let below_ceiling = if self.tri_overlaps_tunnel_zone(x, x, y, y) {
                        old_z <= rz + TUNNEL_ROOF_CLEAR_M
                    } else {
                        q.crest_z.map_or(old_z <= rz + TUNNEL_ROOF_CLEAR_M, |cz| {
                            old_z < cz - CONFORM_WALL_CREST_PROTECT_M
                        })
                    };
                    if below_ceiling {
                        let raw_wall_target = rz - CONFORM_WALL_RECESS_M;
                        let guarded = if let Some(e) = edge {
                            self.eval_guarded_wall_lip_target(
                                x,
                                y,
                                old_z,
                                e,
                                q.toe_z,
                                raw_wall_target,
                            )
                        } else {
                            target.min(raw_wall_target)
                        };
                        target = if q.recess_fade >= 1.0 {
                            guarded
                        } else {
                            old_z + (guarded - old_z) * q.recess_fade
                        };
                    }
                }
            }
        }
        if let Some(riv_z) = river_z {
            let recess_z = riv_z - CONFORM_RIVER_RECESS_M;
            let taper_start_z = riv_z + CONFORM_RIVER_TAPER_START_M;
            let taper_end_z = riv_z + CONFORM_RIVER_CEILING_M;
            if old_z <= taper_start_z {
                target = target.min(recess_z);
            } else if old_z < taper_end_z {
                let t = (old_z - taper_start_z) / (taper_end_z - taper_start_z);
                let taper_z = recess_z + (old_z - recess_z) * t;
                target = target.min(taper_z);
            }
        }
        Some(self.clamp_to_curb_ceiling(x, y, old_z, target))
    }

    fn clamp_to_curb_ceiling(&self, x: f32, y: f32, old_z: f32, z: f32) -> f32 {
        if let Some(curb_base_z) = self.query_curb_base_z(x, y)
            && old_z <= curb_base_z + CONFORM_CURB_PROTECT_CEIL_M
        {
            z.min(curb_base_z - CONFORM_CURB_RECESS_M)
        } else {
            z
        }
    }

    #[cfg(test)]
    fn eval_shoulder_edge_height(
        &self,
        x: f32,
        y: f32,
        old_z: f32,
        dist: f32,
        best_edge_z: f32,
    ) -> f32 {
        self.eval_shoulder_edge_height_with_lift(ShoulderEdgeLiftQuery {
            x,
            y,
            old_z,
            dist,
            best_edge_z,
            lift_dist_m: CONFORM_SHOULDER_M,
            edge: None,
        })
    }

    fn eval_shoulder_edge_height_with_lift(&self, q: ShoulderEdgeLiftQuery) -> f32 {
        let ShoulderEdgeLiftQuery {
            x,
            y,
            old_z,
            dist,
            best_edge_z,
            lift_dist_m,
            edge,
        } = q;
        // Never slam tunnel-roof or overpass vertices sitting > 2.5 m above the outer road edge
        // down into vertical hanging curtains, while preserving smooth feathering on open-air
        // steep canyon walls outside tunnel zones.
        if old_z > best_edge_z + TUNNEL_ROOF_CLEAR_M && self.tri_overlaps_tunnel_zone(x, x, y, y) {
            return old_z;
        }
        // Feather the `2.5 m` outside shoulder smoothly from the exact road edge elevation
        // (`dist = 0`) into surrounding high terrain, tightening moderate roadside embankments /
        // snowbanks (`0.45..2.50 m` above edge) to a `1.25 m` zero-initial-slope `smoothstep01`
        // skirt so snow hillsides are never scooped into troughs (`se_02`, `se_06`) and `0.5 m`
        // road-lip chords stay below curved/banked asphalt (`es_06`, `fr_09`). Steep open-air
        // canyon walls (`>= 4.0 m`) retain the full `2.5 m` feather.
        if old_z > best_edge_z && dist < CONFORM_SHOULDER_M {
            let excess = old_z - best_edge_z;
            let wide_blend = smoothstep01(dist / CONFORM_SHOULDER_M);
            let high_bank_w = if self.is_near_cliff(x, y) {
                // Keep rock/cliff-adjacent banks on the wide 2.5 m feather so rocks like
                // AUTUMN_ROCK_05 (`it_10` Forest_Rock_72) are never buried under a tight lift.
                0.0
            } else {
                smoothstep01(
                    (excess - CONFORM_HIGH_BANK_START_M)
                        / (CONFORM_HIGH_BANK_FULL_M - CONFORM_HIGH_BANK_START_M),
                ) * (1.0
                    - smoothstep01(
                        (excess - CONFORM_CANYON_WALL_START_M)
                            / (CONFORM_CANYON_WALL_FULL_M - CONFORM_CANYON_WALL_START_M),
                    ))
            };
            let blend = if high_bank_w > 0.0 {
                let tight_blend = smoothstep01(dist / CONFORM_HIGH_BANK_SKIRT_M);
                wide_blend + (tight_blend - wide_blend) * high_bank_w
            } else {
                wide_blend
            };
            return best_edge_z + excess * blend;
        }
        if old_z >= best_edge_z || dist >= lift_dist_m {
            return old_z;
        }
        let deficit = best_edge_z - old_z;
        if deficit > CONFORM_MAX_UPWARD_LIFT_M && self.query_wall_footprint_full(x, y, old_z).hit {
            if let Some(e) = edge
                && dist <= CONFORM_WALL_THICK_INNER_TUCK_MAX_M
                && deficit <= CONFORM_WALL_LIP_LIFT_MAX_DEFICIT_M
                && !self.is_behind_wall_at_road_lip(x, y, e)
            {
                let lip_cap = best_edge_z - CONFORM_WALL_ROAD_LIP_MAX_DROP_M;
                let lift_w = smoothstep01(1.0 - dist / lift_dist_m);
                return (old_z + deficit * lift_w).min(lip_cap).max(old_z);
            }
            return old_z;
        }
        let near_cliff = self.is_near_cliff(x, y);
        let (full_lift_m, fade_end_m) = if near_cliff {
            // Within the immediate road lip (`d < 1.0 m`), smoothly blend up to normal shoulder
            // lift bounds so retaining/rock walls never carve a vertical hole against asphalt.
            let lip_w = 1.0 - smoothstep01(dist / CONFORM_CLIFF_LIP_DIST_M);
            (
                CONFORM_CLIFF_MAX_LIFT_M
                    + (CONFORM_MAX_SHOULDER_LIFT_M - CONFORM_CLIFF_MAX_LIFT_M) * lip_w,
                CONFORM_CLIFF_LIFT_FADE_END_M
                    + (CONFORM_SHOULDER_LIFT_FADE_END_M - CONFORM_CLIFF_LIFT_FADE_END_M) * lip_w,
            )
        } else {
            (
                CONFORM_MAX_SHOULDER_LIFT_M,
                CONFORM_SHOULDER_LIFT_FADE_END_M,
            )
        };
        let fade = shoulder_deficit_fade(deficit, full_lift_m, fade_end_m);
        if fade <= 0.0 {
            return old_z;
        }
        // Terrain uses the fixed monotonic 2.5 m lift feather (preventing `ar_04`/`ar_05`
        // sawtooth ridges); props pass `CONFORM_PROP_SKIRT_LIFT_DIST_M` (1.0 m).
        let lift_w = smoothstep01(1.0 - dist / lift_dist_m);
        old_z + deficit * lift_w * fade
    }

    /// Evaluate the conformed terrain height at `(x, y, old_z)` in WRCG meters.
    /// Returns `(new_z, is_inside_road, closest_edge_z)`.
    fn is_interior_overhead_hit(
        &self,
        x: f32,
        y: f32,
        hit_ti: usize,
        tri_indices: &[usize],
    ) -> bool {
        let (a, b, c) = self.road_tris[hit_ti];
        let mut min_d2 = f32::INFINITY;
        let mut closest_edge = (a, b);
        for (p0, p1) in [(a, b), (b, c), (c, a)] {
            let (d2, _) = closest_segment_xy_z(x, y, p0, p1);
            if d2 < min_d2 {
                min_d2 = d2;
                closest_edge = (p0, p1);
            }
        }
        if min_d2 > 0.02 * 0.02 {
            return true;
        }
        // A vertex lying on an interior shared edge (e.g. a quad diagonal in the middle of a
        // lane) is still strictly inside the road surface; outer canyon-wall edges appear once.
        let target_key = edge_key_xyz_2cm(closest_edge.0, closest_edge.1);
        tri_indices.iter().any(|&oti| {
            if oti == hit_ti {
                return false;
            }
            let (oa, ob, oc) = self.road_tris[oti];
            [(oa, ob), (ob, oc), (oc, oa)]
                .into_iter()
                .any(|(q0, q1)| edge_key_xyz_2cm(q0, q1) == target_key)
        })
    }

    fn eval_point(&self, x: f32, y: f32, old_z: f32) -> (f32, bool, Option<f32>) {
        self.eval_point_with_options(x, y, old_z, ShoulderConformMode::Terrain)
    }

    /// Return the conformed visual terrain height (WRCG meters) at `(x, y)` for a raw height
    /// sample `raw_z` (e.g. a `0.5 m` adaptive terrain vertex).
    #[must_use]
    pub fn eval_visual_height(&self, x: f32, y: f32, raw_z: f32) -> f32 {
        self.eval_point(x, y, raw_z).0
    }

    /// Return the recessed height (WRCG meters) strictly beneath indexed road triangles (used to
    /// tuck fine `0.5 m` visual Section 0 vertices `-1.0 cm` beneath kept Section 1 slabs).
    /// Outside the trimmed Section 1 footprint, returns `visual_z` unchanged (`0.0 cm` flush).
    #[must_use]
    pub fn eval_recessed_height(&self, x: f32, y: f32, visual_z: f32) -> f32 {
        self.eval_recess_base(x, y, visual_z, false).0
    }

    /// Compute the exact vertical shift (`conformed_z - old_z`, meters) to apply to a ground-resting
    /// roadside prop or fence anchor on the `0..2.5 m` conformed shoulder.
    ///
    /// Returns `0.0` for props resting directly ON the `.PRM` road slab, far from the road, or
    /// elevated `> 0.60 m` above/below the road edge (overhead gantries, bridges, hanging signs).
    #[must_use]
    pub fn shoulder_prop_dz_m(&self, x: f32, y: f32, base_z: f32) -> f32 {
        let (new_z, is_inside_road, edge_z) =
            self.eval_point_with_options(x, y, base_z, ShoulderConformMode::Prop);
        if is_inside_road {
            return 0.0;
        }
        let Some(ez) = edge_z else {
            return 0.0;
        };
        if (base_z - ez).abs() > PROP_SHOULDER_MAX_EDGE_DZ_M {
            return 0.0;
        }
        new_z - base_z
    }

    /// Return the horizontal distance (meters) from WRCG `(x, y)` to the nearest road triangle
    /// (`0.0` inside a road, `>= CONFORM_SHOULDER_M` when outside the `2.5 m` road shoulder).
    #[must_use]
    pub fn distance_to_road_m(&self, x: f32, y: f32) -> f32 {
        let cx = (x / CONFORM_GRID_CELL_M).floor() as i32;
        let cy = (y / CONFORM_GRID_CELL_M).floor() as i32;
        let Some(tri_indices) = self.grid.get(&(cx, cy)) else {
            return CONFORM_SHOULDER_M;
        };
        let mut best_d2 = CONFORM_SHOULDER_M * CONFORM_SHOULDER_M;
        for &ti in tri_indices {
            let (a, b, c) = self.road_tris[ti];
            if barycentric_xy_z(x, y, a, b, c).is_some() {
                return 0.0;
            }
            for (p0, p1) in [(a, b), (b, c), (c, a)] {
                let (d2, _) = closest_segment_xy_z(x, y, p0, p1);
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
        }
        best_d2.sqrt()
    }

    /// Evaluate the recess height and eligibility `[0, 1]` at `(x, y)` relative to `visual_z`.
    /// When `blend_outside` is true (`BakedData` collision), smoothly blends `-3.0 cm -> 0.0 cm`
    /// over `0.60 m` outside the road border. When false (visual `Section 0` under kept
    /// `Section 1`), recesses `-1.0 cm` inside and stays strictly `0.0 cm` flush outside.
    fn eval_recess_base(&self, x: f32, y: f32, visual_z: f32, blend_outside: bool) -> (f32, f32) {
        let cx = (x / CONFORM_GRID_CELL_M).floor() as i32;
        let cy = (y / CONFORM_GRID_CELL_M).floor() as i32;
        let Some(tri_indices) = self.grid.get(&(cx, cy)) else {
            return (visual_z, 0.0);
        };

        let recess_m = if blend_outside {
            ROAD_COL_RECESS_M
        } else {
            VISUAL_SEC0_RECESS_M
        };
        let mut inside_z: Option<f32> = None;
        let mut best_edge_d2 = ROAD_COL_BLEND_M * ROAD_COL_BLEND_M;
        for &ti in tri_indices {
            let (a, b, c) = self.road_tris[ti];
            if let Some(z_road) = barycentric_xy_z(x, y, a, b, c) {
                if visual_z > z_road + TUNNEL_ROOF_CLEAR_M {
                    continue;
                }
                inside_z = Some(inside_z.map_or(z_road, |prev| prev.min(z_road)));
            } else if blend_outside && inside_z.is_none() {
                for (p0, p1) in [(a, b), (b, c), (c, a)] {
                    let (d2, z_e) = closest_segment_xy_z(x, y, p0, p1);
                    if visual_z <= z_e + TUNNEL_ROOF_CLEAR_M && d2 < best_edge_d2 {
                        best_edge_d2 = d2;
                    }
                }
            }
        }

        if let Some(z_road) = inside_z {
            (visual_z.min(z_road) - recess_m, 1.0)
        } else if blend_outside && best_edge_d2 < ROAD_COL_BLEND_M * ROAD_COL_BLEND_M {
            let t = (1.0 - best_edge_d2.sqrt() / ROAD_COL_BLEND_M).clamp(0.0, 1.0);
            let w = t * t * (3.0 - 2.0 * t);
            (visual_z - ROAD_COL_RECESS_M * w, w)
        } else {
            (visual_z, 0.0)
        }
    }

    fn collect_tri_clearance_constraints(
        &self,
        positions: &[[f32; 3]],
        tri: [u32; 3],
        min_clearance_m: f32,
        seen: &mut Vec<usize>,
        out: &mut Vec<ClearanceConstraint>,
    ) {
        let n = positions.len();
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= n || i1 >= n || i2 >= n {
            return;
        }
        let (ta, tb, tc) = (positions[i0], positions[i1], positions[i2]);
        let t_min_x = ta[0].min(tb[0]).min(tc[0]);
        let t_max_x = ta[0].max(tb[0]).max(tc[0]);
        let t_min_y = ta[1].min(tb[1]).min(tc[1]);
        let t_max_y = ta[1].max(tb[1]).max(tc[1]);
        let cx0 = (t_min_x / CONFORM_GRID_CELL_M).floor() as i32;
        let cx1 = (t_max_x / CONFORM_GRID_CELL_M).floor() as i32;
        let cy0 = (t_min_y / CONFORM_GRID_CELL_M).floor() as i32;
        let cy1 = (t_max_y / CONFORM_GRID_CELL_M).floor() as i32;

        seen.clear();
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                if let Some(list) = self.grid.get(&(cx, cy)) {
                    seen.extend_from_slice(list);
                }
            }
        }
        if seen.is_empty() {
            return;
        }
        seen.sort_unstable();
        seen.dedup();

        for &ti in seen.iter() {
            let (ra, rb, rc) = self.road_tris[ti];
            let r_min_x = ra[0].min(rb[0]).min(rc[0]);
            let r_max_x = ra[0].max(rb[0]).max(rc[0]);
            let r_min_y = ra[1].min(rb[1]).min(rc[1]);
            let r_max_y = ra[1].max(rb[1]).max(rc[1]);
            if r_max_x < t_min_x || r_min_x > t_max_x || r_max_y < t_min_y || r_min_y > t_max_y {
                continue;
            }
            let (poly, len) = clip_road_to_terrain_tri_xy(ta, tb, tc, ra, rb, rc);
            for &(px, py) in &poly[..len] {
                let Some(w) = barycentric_weights_local_xy(px, py, ta, tb, tc) else {
                    continue;
                };
                let Some(z_r) = barycentric_z_local_xy(px, py, ta, ra, rb, rc) else {
                    continue;
                };
                // Never constrain tunnel-roof / overpass triangles sitting well above the road
                // surface (prevents both roof curtains and steep-wall pit artifacts).
                let roof_limit = z_r + TUNNEL_ROOF_CLEAR_M;
                let z_t = w[0] * ta[2] + w[1] * tb[2] + w[2] * tc[2];
                if z_t > roof_limit
                    || (w[0] > 1e-4 && ta[2] > roof_limit)
                    || (w[1] > 1e-4 && tb[2] > roof_limit)
                    || (w[2] > 1e-4 && tc[2] > roof_limit)
                {
                    continue;
                }
                let max_z = z_r - min_clearance_m;
                if z_t > max_z + 1e-5 {
                    out.push(ClearanceConstraint {
                        v: [i0, i1, i2],
                        w,
                        max_z,
                    });
                }
            }
        }
    }

    fn relax_positions(
        &self,
        visual_positions_m: &[[f32; 3]],
        triangles: &[[u32; 3]],
        tri_layers: &[u8],
        blend_outside: bool,
    ) -> Vec<[f32; 3]> {
        if visual_positions_m.is_empty() || self.road_tris.is_empty() {
            return visual_positions_m.to_vec();
        }
        let mut out = visual_positions_m.to_vec();
        let mut elig = vec![0.0f32; out.len()];
        out.par_iter_mut()
            .zip(elig.par_iter_mut())
            .for_each(|(pos, e)| {
                let (new_z, w) = self.eval_recess_base(pos[0], pos[1], pos[2], blend_outside);
                pos[2] = new_z;
                *e = w;
            });

        let min_clearance_m = if blend_outside {
            ROAD_COL_MIN_CLEARANCE_M
        } else {
            VISUAL_SEC0_MIN_CLEARANCE_M
        };
        let constraints: Vec<ClearanceConstraint> = triangles
            .par_iter()
            .zip(tri_layers.par_iter())
            .filter(|&(_, &layer)| (layer & 0x80) == 0)
            .map_init(Vec::new, |seen, (&tri, _)| {
                let mut local = Vec::new();
                self.collect_tri_clearance_constraints(
                    &out,
                    tri,
                    min_clearance_m,
                    seen,
                    &mut local,
                );
                local
            })
            .reduce(Vec::new, |mut acc, mut part| {
                acc.append(&mut part);
                acc
            });

        relax_clearance_constraints(&mut out, &elig, &constraints, blend_outside);
        out
    }

    /// Build a collision-only copy of `visual_positions_m` for Kunos DM `BakedData`.
    ///
    /// Pass 1 recesses every terrain vertex inside the indexed ground `.PRM` footprint by `-3.0 cm`
    /// (`-0.03 m`), smoothly blending back to `0.0 cm` over `0.60 m` outside the road border.
    /// Pass 2 clips every non-hole terrain triangle against every overlapping ground road triangle
    /// in XY and lowers active triangles just enough so the interpolated terrain surface stays
    /// strictly `>= 2.5 cm` below the road surface across crowns, dips, banked turns, and crossings.
    #[must_use]
    pub fn build_collision_terrain_positions(
        &self,
        visual_positions_m: &[[f32; 3]],
        triangles: &[[u32; 3]],
        tri_layers: &[u8],
    ) -> Vec<[f32; 3]> {
        self.relax_positions(visual_positions_m, triangles, tri_layers, true)
    }

    /// Build a visual `Section 0` copy of `visual_positions_m` against kept `Section 1` triangles.
    ///
    /// Strictly recesses vertices *inside* the trimmed `Section 1` footprint (`-1.0 cm` plus
    /// `-0.8 cm` clearance relaxation restricted to inside-road vertices) while keeping every
    /// vertex outside `Section 1` exactly `0.0 cm` flush (zero outer lip or deep V-trough).
    #[must_use]
    pub fn build_visual_section0_terrain_positions(
        &self,
        visual_positions_m: &[[f32; 3]],
        triangles: &[[u32; 3]],
        tri_layers: &[u8],
    ) -> Vec<[f32; 3]> {
        self.relax_positions(visual_positions_m, triangles, tri_layers, false)
    }
}

struct ClearanceConstraint {
    v: [usize; 3],
    w: [f32; 3],
    max_z: f32,
}

const VISUAL_SEC0_MAX_CUMULATIVE_DROP_M: f32 = 0.12;

fn relax_clearance_constraints(
    positions: &mut [[f32; 3]],
    elig: &[f32],
    constraints: &[ClearanceConstraint],
    allow_outside_drop: bool,
) {
    if constraints.is_empty() {
        return;
    }
    let base_z: Vec<f32> = if allow_outside_drop {
        Vec::new()
    } else {
        positions.iter().map(|p| p[2]).collect()
    };
    for _ in 0..ROAD_COL_RELAX_PASSES {
        let mut any_changed = false;
        for c in constraints {
            let z_t = c.w[0] * positions[c.v[0]][2]
                + c.w[1] * positions[c.v[1]][2]
                + c.w[2] * positions[c.v[2]][2];
            let excess = z_t - c.max_z;
            if excess <= 1e-5 {
                continue;
            }
            // Prefer lowering inside-road and blend-band vertices so vertices outside the 0.60 m
            // blend band stay untouched unless eligible vertices lack sufficient leverage (> 4x).
            // In visual Section 0 mode (`!allow_outside_drop`), never pull outside vertices below
            // flush road-edge height, and still enforce the leverage guard plus a cumulative drop
            // cap relative to Pass-1 recessed Z so low-barycentric border triangles cannot dig
            // sinkholes.
            let eff = [
                c.w[0] * elig[c.v[0]],
                c.w[1] * elig[c.v[1]],
                c.w[2] * elig[c.v[2]],
            ];
            let eff_denom = c.w[0] * eff[0] + c.w[1] * eff[1] + c.w[2] * eff[2];
            let max_eff = eff[0].max(eff[1]).max(eff[2]);
            let (weights, denom) = if eff_denom > 1e-6 && max_eff <= 4.0 * eff_denom {
                (eff, eff_denom)
            } else if allow_outside_drop {
                let full_denom = c.w[0] * c.w[0] + c.w[1] * c.w[1] + c.w[2] * c.w[2];
                (c.w, full_denom)
            } else {
                continue;
            };
            if denom <= 1e-6 {
                continue;
            }
            for (&vi, &w_k) in c.v.iter().zip(&weights) {
                let drop = excess * w_k / denom;
                let drop = if allow_outside_drop {
                    drop
                } else {
                    let already_dropped = (base_z[vi] - positions[vi][2]).max(0.0);
                    let remaining = (VISUAL_SEC0_MAX_CUMULATIVE_DROP_M - already_dropped).max(0.0);
                    drop.min(remaining)
                };
                if drop > 1e-6 {
                    positions[vi][2] -= drop;
                    any_changed = true;
                }
            }
        }
        if !any_changed {
            break;
        }
    }
}

/// Sutherland-Hodgman clip of road triangle `(ra, rb, rc)` against terrain triangle `(ta, tb, tc)`
/// in XY, returned in `f64` coordinates relative to `ta` (`(x - ta.x, y - ta.y)`) for precision.
fn clip_road_to_terrain_tri_xy(
    ta: [f32; 3],
    tb: [f32; 3],
    tc: [f32; 3],
    ra: [f32; 3],
    rb: [f32; 3],
    rc: [f32; 3],
) -> ([(f64, f64); 12], usize) {
    let ox = f64::from(ta[0]);
    let oy = f64::from(ta[1]);
    let t0 = (0.0, 0.0);
    let t1 = (f64::from(tb[0]) - ox, f64::from(tb[1]) - oy);
    let t2 = (f64::from(tc[0]) - ox, f64::from(tc[1]) - oy);
    let area2 = t1.0 * t2.1 - t2.0 * t1.1;
    if area2.abs() < 1e-10 {
        return ([(0.0, 0.0); 12], 0);
    }
    let edges = if area2 > 0.0 {
        [(t0, t1), (t1, t2), (t2, t0)]
    } else {
        [(t0, t2), (t2, t1), (t1, t0)]
    };

    let mut poly = [(0.0f64, 0.0f64); 12];
    poly[0] = (f64::from(ra[0]) - ox, f64::from(ra[1]) - oy);
    poly[1] = (f64::from(rb[0]) - ox, f64::from(rb[1]) - oy);
    poly[2] = (f64::from(rc[0]) - ox, f64::from(rc[1]) - oy);
    let mut len = 3usize;

    for (e0, e1) in edges {
        let ex = e1.0 - e0.0;
        let ey = e1.1 - e0.1;
        let mut next = [(0.0f64, 0.0f64); 12];
        let mut next_len = 0usize;
        let mut prev = poly[len - 1];
        let mut d_prev = ex * (prev.1 - e0.1) - ey * (prev.0 - e0.0);
        for &curr in &poly[..len] {
            let d_curr = ex * (curr.1 - e0.1) - ey * (curr.0 - e0.0);
            let in_prev = d_prev >= -1e-9;
            let in_curr = d_curr >= -1e-9;
            if in_curr != in_prev && (d_prev - d_curr).abs() > 1e-15 && next_len < next.len() {
                let s = (d_prev / (d_prev - d_curr)).clamp(0.0, 1.0);
                next[next_len] = (
                    prev.0 + (curr.0 - prev.0) * s,
                    prev.1 + (curr.1 - prev.1) * s,
                );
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
        if len == 0 {
            break;
        }
    }
    (poly, len)
}

fn barycentric_weights_local_xy(
    px: f64,
    py: f64,
    ta: [f32; 3],
    tb: [f32; 3],
    tc: [f32; 3],
) -> Option<[f32; 3]> {
    let t1x = f64::from(tb[0]) - f64::from(ta[0]);
    let t1y = f64::from(tb[1]) - f64::from(ta[1]);
    let t2x = f64::from(tc[0]) - f64::from(ta[0]);
    let t2y = f64::from(tc[1]) - f64::from(ta[1]);
    let area2 = t1x * t2y - t2x * t1y;
    if area2.abs() < 1e-10 {
        return None;
    }
    let inv = 1.0 / area2;
    let u = ((px * t2y - t2x * py) * inv).max(0.0);
    let v = ((t1x * py - px * t1y) * inv).max(0.0);
    let w0 = (1.0 - (px * t2y - t2x * py) * inv - (t1x * py - px * t1y) * inv).max(0.0);
    let sum = w0 + u + v;
    if sum <= 1e-10 {
        return None;
    }
    Some([(w0 / sum) as f32, (u / sum) as f32, (v / sum) as f32])
}

fn barycentric_z_local_xy(
    px: f64,
    py: f64,
    origin: [f32; 3],
    ra: [f32; 3],
    rb: [f32; 3],
    rc: [f32; 3],
) -> Option<f32> {
    let ox = f64::from(origin[0]);
    let oy = f64::from(origin[1]);
    let r0x = f64::from(ra[0]) - ox;
    let r0y = f64::from(ra[1]) - oy;
    let v0x = f64::from(rb[0]) - f64::from(ra[0]);
    let v0y = f64::from(rb[1]) - f64::from(ra[1]);
    let v1x = f64::from(rc[0]) - f64::from(ra[0]);
    let v1y = f64::from(rc[1]) - f64::from(ra[1]);
    let area2 = v0x * v1y - v1x * v0y;
    if area2.abs() < 1e-10 {
        return None;
    }
    let inv = 1.0 / area2;
    let dx = px - r0x;
    let dy = py - r0y;
    let u = (dx * v1y - v1x * dy) * inv;
    let v = (v0x * dy - dx * v0y) * inv;
    let w = 1.0 - u - v;
    let z = w * f64::from(ra[2]) + u * f64::from(rb[2]) + v * f64::from(rc[2]);
    z.is_finite().then_some(z as f32)
}

/// True when any road triangle overlaps a terrain tile bounds `[min_x_m, min_y_m, size_m]`
/// expanded by `margin_m` (`0.0` = pure footprint overlap; `ROAD_OVERLAY_FRINGE_M` for baked
/// road-touching tile association).
#[must_use]
pub fn tile_touches_road_geometry(
    bounds_m: [f32; 3],
    road_tris_m: &[WorldTri],
    margin_m: f32,
) -> bool {
    let [x0, y0, size] = bounds_m;
    let margin = if margin_m.is_finite() {
        margin_m.max(0.0)
    } else {
        0.0
    };
    let min_x = x0 - margin;
    let max_x = x0 + size + margin;
    let min_y = y0 - margin;
    let max_y = y0 + size + margin;
    road_tris_m.iter().any(|&(a, b, c)| {
        let t_min_x = a[0].min(b[0]).min(c[0]);
        let t_max_x = a[0].max(b[0]).max(c[0]);
        let t_min_y = a[1].min(b[1]).min(c[1]);
        let t_max_y = a[1].max(b[1]).max(c[1]);
        !(t_max_x < min_x || t_min_x > max_x || t_max_y < min_y || t_min_y > max_y)
    })
}

/// Return `(route_carries, min_route_distance_m)` for one `.PRM` asset's world triangles vs the
/// route centerline. `route_carries` is true when any sampled route point lies inside an asset
/// triangle XY footprint (the slab actually carries the racing line); `min_route_distance_m` is
/// the closest sampled route-point distance to any asset edge (`0.0` when carried).
#[must_use]
pub fn asset_route_proximity_m(tris: &[WorldTri], route: &[RoutePoint]) -> (bool, f32) {
    if tris.is_empty() || route.is_empty() {
        return (false, f32::MAX);
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(a, b, c) in tris {
        for p in [a, b, c] {
            if p[0].is_finite() && p[1].is_finite() {
                min_x = min_x.min(p[0]);
                max_x = max_x.max(p[0]);
                min_y = min_y.min(p[1]);
                max_y = max_y.max(p[1]);
            }
        }
    }
    if !min_x.is_finite() || !min_y.is_finite() {
        return (false, f32::MAX);
    }

    let mut nearest_d2 = f32::INFINITY;
    let mut bbox_floor = f32::INFINITY;
    for rp in route.iter().step_by(2) {
        let rx = rp.pos.x as f32;
        let ry = rp.pos.y as f32;
        if !rx.is_finite() || !ry.is_finite() {
            continue;
        }
        let bdx = if rx < min_x {
            min_x - rx
        } else if rx > max_x {
            rx - max_x
        } else {
            0.0
        };
        let bdy = if ry < min_y {
            min_y - ry
        } else if ry > max_y {
            ry - max_y
        } else {
            0.0
        };
        bbox_floor = bbox_floor.min(bdx * bdx + bdy * bdy);
        // Route points well outside this asset's footprint cannot carry it; keep the cheap
        // AABB distance lower bound instead of scanning every triangle.
        if bdx > 12.0 || bdy > 12.0 {
            continue;
        }
        for &(a, b, c) in tris {
            if barycentric_xy_z(rx, ry, a, b, c).is_some() {
                return (true, 0.0);
            }
            for (p0, p1) in [(a, b), (b, c), (c, a)] {
                let (d2, _) = closest_segment_xy_z(rx, ry, p0, p1);
                if d2 < nearest_d2 {
                    nearest_d2 = d2;
                }
            }
        }
    }
    let dist = if nearest_d2.is_finite() {
        nearest_d2.sqrt()
    } else {
        bbox_floor.sqrt()
    };
    (false, dist)
}

/// Count valid WRCG terrain-layer triangles within `10 m` of road geometry.
#[must_use]
pub fn road_adjacent_layer_counts(
    terrain: &ExtractedTerrain,
    road_tris: &[WorldTri],
    valid_layer_ids: &[u8],
) -> [u64; 128] {
    let valid: HashSet<u8> = valid_layer_ids.iter().copied().collect();
    let mut road_cells: HashSet<(i32, i32)> = HashSet::new();
    let cell = 10.0f32;
    for &(a, b, c) in road_tris {
        let cx0 = (a[0].min(b[0]).min(c[0]) / cell).floor() as i32 - 1;
        let cx1 = (a[0].max(b[0]).max(c[0]) / cell).ceil() as i32 + 1;
        let cy0 = (a[1].min(b[1]).min(c[1]) / cell).floor() as i32 - 1;
        let cy1 = (a[1].max(b[1]).max(c[1]) / cell).ceil() as i32 + 1;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                road_cells.insert((cx, cy));
            }
        }
    }
    let mut counts = [0u64; 128];
    for (&tri, &raw_layer) in terrain.triangles.iter().zip(terrain.tri_layers.iter()) {
        if (raw_layer & 0x80) != 0 {
            continue;
        }
        let id = raw_layer & 0x7F;
        if !valid.contains(&id) {
            continue;
        }
        if !road_cells.is_empty() {
            let Some(p) = terrain.positions.get(tri[0] as usize) else {
                continue;
            };
            let cx = (p[0] / cell).floor() as i32;
            let cy = (p[1] / cell).floor() as i32;
            if !road_cells.contains(&(cx, cy)) {
                continue;
            }
        }
        counts[id as usize] += 1;
    }
    counts
}

/// Select the dominant valid WRCG terrain layer adjacent to roads (weighted by triangles within
/// `10 m` of road geometry), so `RoadSide.Material1` matches the actual roadside terrain layer.
#[must_use]
pub fn select_roadside_terrain_layer(
    terrain: &ExtractedTerrain,
    road_tris: &[WorldTri],
    valid_layer_ids: &[u8],
) -> Option<u8> {
    if valid_layer_ids.is_empty() {
        return None;
    }
    let counts = road_adjacent_layer_counts(terrain, road_tris, valid_layer_ids);
    valid_layer_ids.iter().copied().max_by(|&a, &b| {
        counts[a as usize]
            .cmp(&counts[b as usize])
            .then_with(|| b.cmp(&a))
    })
}

/// Select the pale roadside-dirt/gravel verge layer (`RoadTrim.Trim_TexColor`) from layers
/// actually present next to roads: prefers `GRAVEL|PEBBLE|SAND` tokens over dark forest
/// `DIRT|SOIL|EARTH|MUD`, ordered by road-adjacent triangle presence, so every map adapts to
/// its own shoulders instead of always taking the globally largest soil layer.
#[must_use]
pub fn select_gravel_verge_layer(
    terrain: &ExtractedTerrain,
    road_tris: &[WorldTri],
    valid_layer_ids: &[u8],
    terrain_layers: &[PlmTerrainLayer],
) -> Option<u8> {
    const PRIMARY: &[&str] = &["GRAVEL", "PEBBLE", "SAND"];
    const FALLBACK: &[&str] = &["DIRT", "SOIL", "EARTH", "MUD"];
    if valid_layer_ids.is_empty() {
        return None;
    }
    let counts = road_adjacent_layer_counts(terrain, road_tris, valid_layer_ids);
    let mut ordered = valid_layer_ids.to_vec();
    ordered.sort_by(|&a, &b| {
        counts[b as usize]
            .cmp(&counts[a as usize])
            .then_with(|| a.cmp(&b))
    });
    let road_adjacent: Vec<u8> = ordered
        .iter()
        .copied()
        .filter(|&id| counts[id as usize] > 0)
        .collect();
    let candidates: &[u8] = if road_adjacent.is_empty() {
        &ordered
    } else {
        &road_adjacent
    };
    let hay_of = |id: u8| -> String {
        terrain_layers
            .iter()
            .find(|l| (l.index & 0x7F) == id)
            .map(|meta| {
                // Only the layer name and the diffuse *file stem* identify the material:
                // e.g. WRCG `Scarp_Soil` lives under `.../GRAVEL/GRAVEL_RED_SCARP_01/` and must
                // not be misclassified as pale gravel because of its directory path.
                let stem = meta
                    .diffuse_map
                    .as_deref()
                    .and_then(|u| u.rsplit(['/', '\\']).next())
                    .unwrap_or("");
                format!("{} {stem}", meta.name).to_ascii_uppercase()
            })
            .unwrap_or_default()
    };
    for tokens in [PRIMARY, FALLBACK] {
        if let Some(&id) = candidates.iter().find(|&&id| {
            let hay = hay_of(id);
            tokens.iter().any(|tok| hay.contains(tok))
        }) {
            return Some(id);
        }
    }
    candidates.first().copied()
}

/// Select the top-4 WRCG terrain layer IDs for a single `128 m` terrain tile, preserving ALL
/// stage biomes (e.g. Panzerplatte `00=GRASS_01` and `08=MUD_GRASS_01`) instead of dropping
/// layers 5..14 globally. `.PWS` Layer 0 is remapped to `layer_zero_id` before weighting so its
/// dirt/gravel areas choose the stage's real crisp PBR source layer. Samples a `±4 m` border halo
/// at reduced weight so adjacent tiles agree on shared-edge biomes. On road-touching tiles, pins
/// slot 0 (`Material1`) to `roadside_layer_id` so `RoadSide.Material1` matches bit-for-bit.
#[must_use]
pub fn select_tile_top4_layers(
    tile_bounds_m: [f32; 3],
    splat_tiles: &[PwsSplatTile],
    valid_layer_ids: &[u8],
    roadside_layer_id: u8,
    layer_zero_id: Option<u8>,
    touches_road: bool,
) -> [u8; 4] {
    let valid: HashSet<u8> = valid_layer_ids.iter().copied().collect();
    let mut weights = [0.0f64; 128];
    let remap = |id: u8| {
        if id == 0 {
            layer_zero_id.unwrap_or(0)
        } else {
            id
        }
    };
    let mut sample_splat = |wx: f32, wy: f32, weight_scale: f64| {
        for tile in splat_tiles.iter().rev() {
            let n = tile.node;
            if wx < n.x0_m || wx > n.x0_m + n.size_m || wy < n.y0_m || wy > n.y0_m + n.size_m {
                continue;
            }
            if tile.splat.len() < 68 * 68 || n.size_m <= 1e-4 {
                continue;
            }
            let tx = ((wx - n.x0_m) / n.size_m).clamp(0.0, 1.0);
            let ty = ((wy - n.y0_m) / n.size_m).clamp(0.0, 1.0);
            let sx = (2 + (tx * 63.0).round() as usize).min(67);
            let sy = (2 + ((1.0 - ty) * 63.0).round() as usize).min(67);
            let [raw_l0, raw_l1, raw_w0] = tile.splat[sy * 68 + sx];
            let base_l0 = raw_l0 & 0x7F;
            let base_l1 = if raw_l1 == 0xFF {
                base_l0
            } else {
                raw_l1 & 0x7F
            };
            let l0 = remap(base_l0);
            let l1 = remap(base_l1);
            let w0 = f64::from(raw_w0) / 255.0;
            if valid.contains(&l0) {
                weights[l0 as usize] += w0 * weight_scale;
            }
            if valid.contains(&l1) {
                weights[l1 as usize] += (1.0 - w0) * weight_scale;
            }
            break;
        }
    };
    let [x0, y0, size] = tile_bounds_m;
    let step = size / 16.0;
    for gy in 0..16 {
        let wy = y0 + (gy as f32 + 0.5) * step;
        for gx in 0..16 {
            let wx = x0 + (gx as f32 + 0.5) * step;
            sample_splat(wx, wy, 1.0);
        }
    }
    let halo = 4.0_f32.min(size * 0.25);
    for g in 0..16 {
        let coord = (g as f32 + 0.5) * step;
        sample_splat(x0 + coord, y0 - halo, 0.5);
        sample_splat(x0 + coord, y0 + size + halo, 0.5);
        sample_splat(x0 - halo, y0 + coord, 0.5);
        sample_splat(x0 + size + halo, y0 + coord, 0.5);
    }

    let mut ranked: Vec<(u8, f64)> = valid_layer_ids
        .iter()
        .copied()
        .map(|id| (id, weights[id as usize]))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut chosen: Vec<u8> = Vec::with_capacity(4);
    if touches_road && valid.contains(&roadside_layer_id) {
        chosen.push(roadside_layer_id);
    }
    for (id, _) in ranked {
        if chosen.len() == 4 {
            break;
        }
        if !chosen.contains(&id) {
            chosen.push(id);
        }
    }
    let fallback = chosen.first().copied().unwrap_or(roadside_layer_id);
    while chosen.len() < 4 {
        chosen.push(fallback);
    }
    [chosen[0], chosen[1], chosen[2], chosen[3]]
}

/// Fast spatial-grid barycentric triangle Z sampler built from post-conformed terrain mesh
/// `(positions_m, triangles)`. Used to snap grass roots (`-3 cm`) and wide roadside signs cleanly
/// to the exact post-conformed terrain surface with zero floating!
pub struct TerrainSurfaceSampler {
    positions_m: Vec<[f32; 3]>,
    vert_normals: Vec<[f32; 3]>,
    tris: Vec<[u32; 3]>,
    grid: HashMap<(i32, i32), Vec<usize>>,
    cell_m: f32,
}

const RENDERED_SAMPLER_GRID_CELL_M: f32 = 4.0;

impl TerrainSurfaceSampler {
    /// Build a spatial sampler from post-conformed WRCG meter positions and non-hole triangles,
    /// accumulating area-weighted upward vertex normals matching [`bake_terrain_tiles`].
    #[must_use]
    pub fn build(positions_m: &[[f32; 3]], triangles: &[[u32; 3]], tri_layers: &[u8]) -> Self {
        let cell_m = CONFORM_GRID_CELL_M;
        let n = positions_m.len();
        let mut accum_nrm = vec![Vec3::ZERO; n];
        let mut tris = Vec::with_capacity(triangles.len());
        let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        for (&tri, &layer) in triangles.iter().zip(tri_layers.iter()) {
            if (layer & 0x80) != 0 {
                continue;
            }
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= n || i1 >= n || i2 >= n {
                continue;
            }
            let (a, b, c) = (positions_m[i0], positions_m[i1], positions_m[i2]);
            // Under UE5 Y-negation (`det = -1`), `(c_ue - a_ue) x (b_ue - a_ue)` in
            // `bake_terrain_tiles` equals `(b - a) x (c - a)` in WRCG with Y negated.
            let mut fnrm = (Vec3::from_array(b) - Vec3::from_array(a))
                .cross(Vec3::from_array(c) - Vec3::from_array(a));
            if fnrm.z < 0.0 {
                fnrm = -fnrm;
            }
            accum_nrm[i0] += fnrm;
            accum_nrm[i1] += fnrm;
            accum_nrm[i2] += fnrm;
            let ti = tris.len();
            tris.push(tri);
            let cx0 = (a[0].min(b[0]).min(c[0]) / cell_m).floor() as i32;
            let cx1 = (a[0].max(b[0]).max(c[0]) / cell_m).floor() as i32;
            let cy0 = (a[1].min(b[1]).min(c[1]) / cell_m).floor() as i32;
            let cy1 = (a[1].max(b[1]).max(c[1]) / cell_m).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    grid.entry((cx, cy)).or_default().push(ti);
                }
            }
        }
        let vert_normals = accum_nrm
            .into_iter()
            .map(|v| {
                let mut u = v.normalize_or(Vec3::Z);
                if u.z < 0.0 {
                    u = -u;
                }
                u.to_array()
            })
            .collect();
        Self {
            positions_m: positions_m.to_vec(),
            vert_normals,
            tris,
            grid,
            cell_m,
        }
    }

    /// Build a spatial sampler directly from final baked UE5 `TerrainTile` meshes (adaptive
    /// `0.5 m` corridor, `1.0 m` capped fallback, or standard `2.0 m` tiles), converting UE5 cm
    /// Y-flipped vertices/normals back to WRCG meters so foliage and props sample the exact
    /// rendered terrain surface (`< 1 mm` parity with `AdaptiveLatticeCtx::get_vert`).
    #[must_use]
    pub fn build_from_rendered_tiles(tiles: &[TerrainTile], shift_m: [f32; 3]) -> Self {
        let cell_m = RENDERED_SAMPLER_GRID_CELL_M;
        let total_verts: usize = tiles.iter().map(|t| t.positions_cm.len()).sum();
        let total_tris: usize = tiles.iter().map(|t| t.indices.len() / 3).sum();
        let mut positions_m = Vec::with_capacity(total_verts);
        let mut vert_normals = Vec::with_capacity(total_verts);
        let mut tris = Vec::with_capacity(total_tris);
        let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        for tile in tiles {
            let base = positions_m.len() as u32;
            let vn = tile.positions_cm.len();
            for (i, &p) in tile.positions_cm.iter().enumerate() {
                positions_m.push([
                    p[0] * 0.01 + shift_m[0],
                    -p[1] * 0.01 + shift_m[1],
                    p[2] * 0.01 + shift_m[2],
                ]);
                let raw_n = tile.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
                let mut u = Vec3::new(raw_n[0], -raw_n[1], raw_n[2]).normalize_or(Vec3::Z);
                if u.z < 0.0 {
                    u = -u;
                }
                vert_normals.push(u.to_array());
            }
            for tri in tile.indices.as_chunks::<3>().0 {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= vn || i1 >= vn || i2 >= vn {
                    continue;
                }
                let g0 = base + tri[0];
                let g1 = base + tri[1];
                let g2 = base + tri[2];
                let a = positions_m[g0 as usize];
                let b = positions_m[g1 as usize];
                let c = positions_m[g2 as usize];
                let ti = tris.len();
                tris.push([g0, g1, g2]);
                let cx0 = (a[0].min(b[0]).min(c[0]) / cell_m).floor() as i32;
                let cx1 = (a[0].max(b[0]).max(c[0]) / cell_m).floor() as i32;
                let cy0 = (a[1].min(b[1]).min(c[1]) / cell_m).floor() as i32;
                let cy1 = (a[1].max(b[1]).max(c[1]) / cell_m).floor() as i32;
                for cy in cy0..=cy1 {
                    for cx in cx0..=cx1 {
                        grid.entry((cx, cy)).or_default().push(ti);
                    }
                }
            }
        }
        Self {
            positions_m,
            vert_normals,
            tris,
            grid,
            cell_m,
        }
    }

    /// Sample exact rendered terrain height (WRCG meters) at `(x_m, y_m)`, or `None` if outside.
    #[must_use]
    pub fn sample_rendered_height_m(&self, x_m: f32, y_m: f32) -> Option<f32> {
        self.sample_z(x_m, y_m)
    }

    /// Sample exact barycentric terrain Z (WRCG meters) at `(x_m, y_m)`, or `None` if outside.
    #[must_use]
    pub fn sample_z(&self, x_m: f32, y_m: f32) -> Option<f32> {
        self.sample_z_and_normal(x_m, y_m).map(|(z, _)| z)
    }

    /// Sample exact barycentric terrain height (WRCG meters) and smooth upward unit vertex normal
    /// at `(x_m, y_m)`, matching the GPU-interpolated visual Section 0 base terrain mesh.
    #[must_use]
    pub fn sample_z_and_normal(&self, x_m: f32, y_m: f32) -> Option<(f32, [f32; 3])> {
        let cx = (x_m / self.cell_m).floor() as i32;
        let cy = (y_m / self.cell_m).floor() as i32;
        let candidates = self.grid.get(&(cx, cy))?;
        for &ti in candidates {
            let [i0, i1, i2] = self.tris[ti];
            let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
            let a = self.positions_m[i0];
            let b = self.positions_m[i1];
            let c = self.positions_m[i2];
            if let Some([w0, w1, w2]) = barycentric_xy_weights(x_m, y_m, a, b, c) {
                let z = w0 * a[2] + w1 * b[2] + w2 * c[2];
                let na = Vec3::from_array(self.vert_normals[i0]);
                let nb = Vec3::from_array(self.vert_normals[i1]);
                let nc = Vec3::from_array(self.vert_normals[i2]);
                let mut n = (na * w0 + nb * w1 + nc * w2).normalize_or(Vec3::Z);
                if n.z < 0.0 {
                    n = -n;
                }
                return Some((z, n.to_array()));
            }
        }
        None
    }
}

pub(crate) const HORIZON_SKIRT_MARGIN_M: f32 = 3_000.0;
pub(crate) const HORIZON_SKIRT_STEP_M: f32 = 128.0;

pub(crate) fn terrain_active_xy_bounds(terrain: &ExtractedTerrain) -> [f32; 4] {
    let [mut min_x, mut min_y, wsize] = terrain.mesh_window_m;
    let mut max_x = min_x + wsize;
    let mut max_y = min_y + wsize;
    if !terrain.positions.is_empty() {
        let mut pmin_x = f32::INFINITY;
        let mut pmax_x = f32::NEG_INFINITY;
        let mut pmin_y = f32::INFINITY;
        let mut pmax_y = f32::NEG_INFINITY;
        for p in &terrain.positions {
            pmin_x = pmin_x.min(p[0]);
            pmax_x = pmax_x.max(p[0]);
            pmin_y = pmin_y.min(p[1]);
            pmax_y = pmax_y.max(p[1]);
        }
        if pmin_x.is_finite() {
            min_x = min_x.min(pmin_x);
            max_x = max_x.max(pmax_x);
            min_y = min_y.min(pmin_y);
            max_y = max_y.max(pmax_y);
        }
    }
    [min_x, max_x, min_y, max_y]
}

pub(crate) fn horizon_skirt_bounds_xy_m(terrain: &ExtractedTerrain, margin_m: f32) -> [f32; 4] {
    let [inner_x0, inner_x1, inner_y0, inner_y1] = terrain_active_xy_bounds(terrain);
    let eff_margin = margin_m.max(HORIZON_SKIRT_MARGIN_M);
    [
        inner_x0 - eff_margin,
        inner_x1 + eff_margin,
        inner_y0 - eff_margin,
        inner_y1 + eff_margin,
    ]
}

fn horizon_skirt_vertex_z(
    terrain: &ExtractedTerrain,
    wx: f32,
    wy: f32,
    h_bounds: [f32; 4],
    eff_margin: f32,
) -> f32 {
    let [h_min_x, h_max_x, h_min_y, h_max_y] = h_bounds;
    let sx = wx.clamp(h_min_x, h_max_x);
    let sy = wy.clamp(h_min_y, h_max_y);
    let outside_h = (wx - sx).hypot(wy - sy);
    let horizon_taper = (outside_h / eff_margin).clamp(0.0, 1.0) * 12.0;
    terrain.sample_height_2m(sx, sy) - 1.5 - horizon_taper
}

/// Sample the exact `128 m` triangle-interpolated `HorizonSkirt` surface `(z_m, slope_deg)` at
/// WRCG `(wx, wy)`, matching [`build_distant_horizon_skirt_tile`] vertex positions and diagonal
/// split (`[a, b, d]` / `[a, d, c]`). Clamps height lookups cleanly beyond `heights_2m` bounds
/// (matching the outer skirt mesh taper) and returns `None` outside the skirt bounds or inside
/// the skipped active-terrain interior.
#[must_use]
pub(crate) fn sample_horizon_skirt_height_and_slope(
    terrain: &ExtractedTerrain,
    margin_m: f32,
    wx: f32,
    wy: f32,
) -> Option<(f32, f32)> {
    if terrain.heights_2m.is_empty() || terrain.height_2m_width < 2 || terrain.height_2m_height < 2
    {
        return None;
    }
    let h_min_x = terrain.origin_xy_m[0];
    let h_min_y = terrain.origin_xy_m[1];
    let h_max_x = h_min_x + (terrain.height_2m_width - 1) as f32 * terrain.height_2m_cell_m;
    let h_max_y = h_min_y + (terrain.height_2m_height - 1) as f32 * terrain.height_2m_cell_m;
    let [inner_x0, inner_x1, inner_y0, inner_y1] = terrain_active_xy_bounds(terrain);
    let eff_margin = margin_m.max(HORIZON_SKIRT_MARGIN_M);
    let [min_x, max_x, min_y, max_y] = horizon_skirt_bounds_xy_m(terrain, margin_m);
    let step = HORIZON_SKIRT_STEP_M;
    let nx = ((max_x - min_x) / step).ceil() as usize;
    let ny = ((max_y - min_y) / step).ceil() as usize;
    if nx < 2 || ny < 2 || wx < min_x || wx > max_x || wy < min_y || wy > max_y {
        return None;
    }
    let gx = (((wx - min_x) / step).floor().max(0.0) as usize).min(nx - 1);
    let gy = (((wy - min_y) / step).floor().max(0.0) as usize).min(ny - 1);
    let cx = min_x + (gx as f32 + 0.5) * step;
    let cy = min_y + (gy as f32 + 0.5) * step;
    if cx > inner_x0 + 64.0 && cx < inner_x1 - 64.0 && cy > inner_y0 + 64.0 && cy < inner_y1 - 64.0
    {
        return None;
    }
    let x0 = (min_x + gx as f32 * step).min(max_x);
    let x1 = (min_x + (gx + 1) as f32 * step).min(max_x);
    let y0 = (min_y + gy as f32 * step).min(max_y);
    let y1 = (min_y + (gy + 1) as f32 * step).min(max_y);
    let dx = (x1 - x0).max(1e-4);
    let dy = (y1 - y0).max(1e-4);
    let u = ((wx - x0) / dx).clamp(0.0, 1.0);
    let v = ((wy - y0) / dy).clamp(0.0, 1.0);
    let h_bounds = [h_min_x, h_max_x, h_min_y, h_max_y];
    let za = horizon_skirt_vertex_z(terrain, x0, y0, h_bounds, eff_margin);
    let zb = horizon_skirt_vertex_z(terrain, x1, y0, h_bounds, eff_margin);
    let zc = horizon_skirt_vertex_z(terrain, x0, y1, h_bounds, eff_margin);
    let zd = horizon_skirt_vertex_z(terrain, x1, y1, h_bounds, eff_margin);
    let (z, dz_dx, dz_dy) = if u >= v {
        // Triangle [a, b, d]: (0,0)->za, (1,0)->zb, (1,1)->zd
        (
            za + (zb - za) * u + (zd - zb) * v,
            (zb - za) / dx,
            (zd - zb) / dy,
        )
    } else {
        // Triangle [a, d, c]: (0,0)->za, (1,1)->zd, (0,1)->zc
        (
            za + (zd - zc) * u + (zc - za) * v,
            (zd - zc) / dx,
            (zc - za) / dy,
        )
    };
    let slope_deg = dz_dx.hypot(dz_dy).atan().to_degrees();
    Some((z, slope_deg))
}

/// Square WRCG UV bounds `[min_x_m, min_y_m, size_m]` matching
/// [`build_distant_horizon_skirt_tile`] and `build_terrain_tile_static_mesh`'s planar UV contract.
#[must_use]
pub fn horizon_skirt_uv_bounds_m(terrain: &ExtractedTerrain, margin_m: f32) -> [f32; 3] {
    let [min_x, max_x, min_y, max_y] = horizon_skirt_bounds_xy_m(terrain, margin_m);
    let size_m = (max_x - min_x).max(max_y - min_y).max(1.0);
    [min_x, min_y, size_m]
}

/// Build a low-poly distant horizon terrain skirt extending at least `3,000 m` outside the
/// actual terrain mesh bounds (clamping heightfield queries cleanly to `heights_2m` bounds with
/// a gentle horizon taper, skipping interior squares covered by active terrain tiles) so even
/// full `4 x 4 km` stages like Hafren get a continuous distant horizon ring with zero sky void.
#[must_use]
pub fn build_distant_horizon_skirt_tile(
    terrain: &ExtractedTerrain,
    shift_m: [f32; 3],
    margin_m: f32,
) -> Option<TerrainTile> {
    if terrain.heights_2m.is_empty() || terrain.height_2m_width < 2 || terrain.height_2m_height < 2
    {
        return None;
    }
    let [inner_x0, inner_x1, inner_y0, inner_y1] = terrain_active_xy_bounds(terrain);

    let h_min_x = terrain.origin_xy_m[0];
    let h_min_y = terrain.origin_xy_m[1];
    let h_max_x = h_min_x + (terrain.height_2m_width - 1) as f32 * terrain.height_2m_cell_m;
    let h_max_y = h_min_y + (terrain.height_2m_height - 1) as f32 * terrain.height_2m_cell_m;

    let eff_margin = margin_m.max(HORIZON_SKIRT_MARGIN_M);
    let [min_x, max_x, min_y, max_y] = horizon_skirt_bounds_xy_m(terrain, margin_m);
    let step = HORIZON_SKIRT_STEP_M;
    let nx = ((max_x - min_x) / step).ceil() as usize;
    let ny = ((max_y - min_y) / step).ceil() as usize;
    if nx < 2 || ny < 2 {
        return None;
    }

    let h_bounds = [h_min_x, h_max_x, h_min_y, h_max_y];
    let stride = nx + 1;
    let mut positions_cm = Vec::with_capacity((nx + 1) * (ny + 1));
    let mut accum_norm = vec![Vec3::ZERO; (nx + 1) * (ny + 1)];
    for gy in 0..=ny {
        let wy = (min_y + gy as f32 * step).min(max_y);
        for gx in 0..=nx {
            let wx = (min_x + gx as f32 * step).min(max_x);
            let wz = horizon_skirt_vertex_z(terrain, wx, wy, h_bounds, eff_margin);
            positions_cm.push([
                (wx - shift_m[0]) * 100.0,
                -(wy - shift_m[1]) * 100.0,
                (wz - shift_m[2]) * 100.0,
            ]);
        }
    }

    let mut indices = Vec::new();
    for gy in 0..ny {
        let cy = min_y + (gy as f32 + 0.5) * step;
        for gx in 0..nx {
            let cx = min_x + (gx as f32 + 0.5) * step;
            if cx > inner_x0 + 64.0
                && cx < inner_x1 - 64.0
                && cy > inner_y0 + 64.0
                && cy < inner_y1 - 64.0
            {
                continue;
            }
            let a = (gy * stride + gx) as u32;
            let b = a + 1;
            let c = ((gy + 1) * stride + gx) as u32;
            let d = c + 1;
            for tri in [[a, b, d], [a, d, c]] {
                let pa = Vec3::from_array(positions_cm[tri[0] as usize]);
                let pb = Vec3::from_array(positions_cm[tri[1] as usize]);
                let pc = Vec3::from_array(positions_cm[tri[2] as usize]);
                let fnrm = (pc - pa).cross(pb - pa);
                accum_norm[tri[0] as usize] += fnrm;
                accum_norm[tri[1] as usize] += fnrm;
                accum_norm[tri[2] as usize] += fnrm;
                indices.extend_from_slice(&tri);
            }
        }
    }
    if indices.is_empty() {
        return None;
    }
    let normals = accum_norm
        .into_iter()
        .map(|n| n.normalize_or(Vec3::Z).to_array())
        .collect();
    Some(TerrainTile {
        tile_x: 0,
        tile_y: 0,
        positions_cm,
        normals,
        indices,
    })
}

const HORIZON_SPLAT_GRID_DIM: usize = 128;

pub(crate) struct HorizonSplatLookup<'a> {
    tiles: Vec<&'a PwsSplatTile>,
    grid: Vec<u32>,
    bounds_xy: [f32; 4],
    inv_span_x: f32,
    inv_span_y: f32,
}

impl<'a> HorizonSplatLookup<'a> {
    pub(crate) fn build(splat_tiles: &'a [PwsSplatTile]) -> Option<Self> {
        const PWS_SPLAT_DIM: usize = 68;
        let mut tiles: Vec<&'a PwsSplatTile> = splat_tiles
            .iter()
            .filter(|t| {
                t.splat.len() >= PWS_SPLAT_DIM * PWS_SPLAT_DIM
                    && t.node.size_m.is_finite()
                    && t.node.size_m > 1e-4
                    && t.node.x0_m.is_finite()
                    && t.node.y0_m.is_finite()
            })
            .collect();
        if tiles.is_empty() {
            return None;
        }
        // Coarse-to-fine so finer quadtree leaves overwrite coarser parent coverage.
        tiles.sort_by_key(|t| (t.node.level, t.node.index));
        let (mut min_x, mut min_y) = (f32::INFINITY, f32::INFINITY);
        let (mut max_x, mut max_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for t in &tiles {
            min_x = min_x.min(t.node.x0_m);
            min_y = min_y.min(t.node.y0_m);
            max_x = max_x.max(t.node.x0_m + t.node.size_m);
            max_y = max_y.max(t.node.y0_m + t.node.size_m);
        }
        let span_x = (max_x - min_x).max(1e-3);
        let span_y = (max_y - min_y).max(1e-3);
        let inv_span_x = HORIZON_SPLAT_GRID_DIM as f32 / span_x;
        let inv_span_y = HORIZON_SPLAT_GRID_DIM as f32 / span_y;
        let mut grid = vec![u32::MAX; HORIZON_SPLAT_GRID_DIM * HORIZON_SPLAT_GRID_DIM];
        for (idx, tile) in tiles.iter().enumerate() {
            let Ok(slot) = u32::try_from(idx) else {
                break;
            };
            let n = tile.node;
            let gx0 = (((n.x0_m - min_x) * inv_span_x).floor().max(0.0) as usize)
                .min(HORIZON_SPLAT_GRID_DIM);
            let gx1 = (((n.x0_m + n.size_m - min_x) * inv_span_x).ceil().max(0.0) as usize)
                .min(HORIZON_SPLAT_GRID_DIM);
            let gy0 = (((n.y0_m - min_y) * inv_span_y).floor().max(0.0) as usize)
                .min(HORIZON_SPLAT_GRID_DIM);
            let gy1 = (((n.y0_m + n.size_m - min_y) * inv_span_y).ceil().max(0.0) as usize)
                .min(HORIZON_SPLAT_GRID_DIM);
            for gy in gy0..gy1 {
                for gx in gx0..gx1 {
                    grid[gy * HORIZON_SPLAT_GRID_DIM + gx] = slot;
                }
            }
        }
        Some(Self {
            tiles,
            grid,
            bounds_xy: [min_x, max_x, min_y, max_y],
            inv_span_x,
            inv_span_y,
        })
    }

    fn sample_linear_rgb(
        &self,
        wx: f32,
        wy: f32,
        layer_mean_lin: &[Option<[f32; 3]>; 128],
    ) -> Option<[f32; 3]> {
        const PWS_SPLAT_DIM: usize = 68;
        let sx = wx.clamp(self.bounds_xy[0], self.bounds_xy[1]);
        let sy = wy.clamp(self.bounds_xy[2], self.bounds_xy[3]);
        let gx = (((sx - self.bounds_xy[0]) * self.inv_span_x)
            .floor()
            .max(0.0) as usize)
            .min(HORIZON_SPLAT_GRID_DIM - 1);
        let gy = (((sy - self.bounds_xy[2]) * self.inv_span_y)
            .floor()
            .max(0.0) as usize)
            .min(HORIZON_SPLAT_GRID_DIM - 1);
        let slot = self.grid[gy * HORIZON_SPLAT_GRID_DIM + gx];
        if slot == u32::MAX {
            return None;
        }
        let tile = self.tiles[slot as usize];
        let n = tile.node;
        let inv_tile = 1.0 / n.size_m;
        let tx = ((sx - n.x0_m) * inv_tile).clamp(0.0, 1.0);
        let ty = ((sy - n.y0_m) * inv_tile).clamp(0.0, 1.0);
        // Inner 64x64 texels occupy [2..=65] inside the 68x68 border-padded splat tile.
        let fx = (1.5 + tx * 64.0).clamp(0.0, (PWS_SPLAT_DIM - 1) as f32);
        let fy = (1.5 + (1.0 - ty) * 64.0).clamp(0.0, (PWS_SPLAT_DIM - 1) as f32);
        let ix0 = (fx.floor() as usize).min(PWS_SPLAT_DIM - 2);
        let iy0 = (fy.floor() as usize).min(PWS_SPLAT_DIM - 2);
        let ux = fx - ix0 as f32;
        let uy = fy - iy0 as f32;
        let taps = [
            (ix0, iy0, (1.0 - ux) * (1.0 - uy)),
            (ix0 + 1, iy0, ux * (1.0 - uy)),
            (ix0, iy0 + 1, (1.0 - ux) * uy),
            (ix0 + 1, iy0 + 1, ux * uy),
        ];
        let mut sum = [0.0f32; 3];
        let mut w_sum = 0.0f32;
        for (px, py, corner_w) in taps {
            if corner_w <= 1e-5 {
                continue;
            }
            let [raw_l0, raw_l1, raw_w0] = tile.splat[py * PWS_SPLAT_DIM + px];
            if raw_l0 == 0xFF {
                continue;
            }
            let l0 = (raw_l0 & 0x7F) as usize;
            let l1 = if raw_l1 == 0xFF {
                l0
            } else {
                (raw_l1 & 0x7F) as usize
            };
            let w0 = f32::from(raw_w0) / 255.0;
            for (layer_idx, w) in [(l0, corner_w * w0), (l1, corner_w * (1.0 - w0))] {
                if w > 1e-5
                    && let Some(rgb) = layer_mean_lin[layer_idx]
                {
                    sum[0] += rgb[0] * w;
                    sum[1] += rgb[1] * w;
                    sum[2] += rgb[2] * w;
                    w_sum += w;
                }
            }
        }
        (w_sum > 1e-5).then(|| {
            let inv = 1.0 / w_sum;
            [sum[0] * inv, sum[1] * inv, sum[2] * inv]
        })
    }

    /// Sample the nearest splat blend `(layer0, weight0, layer1, weight1)` at WRCG `(wx, wy)`,
    /// clamping coordinates to the covered `.PWS` border so distant `HorizonSkirt` bands inherit
    /// adjacent forest density cleanly.
    pub(crate) fn sample_layer_blend_clamped(
        &self,
        wx: f32,
        wy: f32,
    ) -> Option<(u8, f32, u8, f32)> {
        let sx = wx.clamp(self.bounds_xy[0], self.bounds_xy[1]);
        let sy = wy.clamp(self.bounds_xy[2], self.bounds_xy[3]);
        self.sample_layer_blend(sx, sy)
    }

    /// Sample the nearest splat blend `(layer0, weight0, layer1, weight1)` at WRCG `(wx, wy)`
    /// strictly within the covered `.PWS` splat bounds.
    pub(crate) fn sample_layer_blend(&self, wx: f32, wy: f32) -> Option<(u8, f32, u8, f32)> {
        const PWS_SPLAT_DIM: usize = 68;
        if wx < self.bounds_xy[0]
            || wx > self.bounds_xy[1]
            || wy < self.bounds_xy[2]
            || wy > self.bounds_xy[3]
        {
            return None;
        }
        let gx = (((wx - self.bounds_xy[0]) * self.inv_span_x)
            .floor()
            .max(0.0) as usize)
            .min(HORIZON_SPLAT_GRID_DIM - 1);
        let gy = (((wy - self.bounds_xy[2]) * self.inv_span_y)
            .floor()
            .max(0.0) as usize)
            .min(HORIZON_SPLAT_GRID_DIM - 1);
        let slot = self.grid[gy * HORIZON_SPLAT_GRID_DIM + gx];
        if slot == u32::MAX {
            return None;
        }
        let tile = self.tiles[slot as usize];
        let n = tile.node;
        let inv_tile = 1.0 / n.size_m;
        let tx = ((wx - n.x0_m) * inv_tile).clamp(0.0, 1.0);
        let ty = ((wy - n.y0_m) * inv_tile).clamp(0.0, 1.0);
        let px = ((1.5 + tx * 64.0).round().max(0.0) as usize).min(PWS_SPLAT_DIM - 1);
        let py = ((1.5 + (1.0 - ty) * 64.0).round().max(0.0) as usize).min(PWS_SPLAT_DIM - 1);
        let [raw_l0, raw_l1, raw_w0] = tile.splat[py * PWS_SPLAT_DIM + px];
        if raw_l0 == 0xFF {
            return None;
        }
        let l0 = raw_l0 & 0x7F;
        let l1 = if raw_l1 == 0xFF { l0 } else { raw_l1 & 0x7F };
        let w0 = f32::from(raw_w0) / 255.0;
        Some((l0, w0, l1, 1.0 - w0))
    }
}

/// Bake a `dim x dim` RGBA8 sRGB macro albedo texture over square skirt UV bounds
/// `uv_bounds_m = [min_x_m, min_y_m, size_m]`, clamping `(wx, wy)` cleanly into the PWS domain
/// and blending per-layer mean linear RGB through bilinear-filtered `.PWS` splat weights with
/// subtle `heights_2m` slope shading. Zero repeating tiling or moiré at 2–4 km distance.
#[must_use]
pub fn bake_horizon_skirt_albedo_rgba(
    terrain: &ExtractedTerrain,
    uv_bounds_m: [f32; 3],
    dim: u32,
    layer_mean_rgb: &BTreeMap<u8, [f32; 3]>,
) -> Vec<u8> {
    let dim_usize = dim.max(1) as usize;
    let [min_x_m, min_y_m, size_m] = uv_bounds_m;
    let mut layer_mean_lin = [None; 128];
    let mut avg_sum = [0.0f32; 3];
    let mut avg_count = 0usize;
    for (&idx, &srgb) in layer_mean_rgb {
        let lin = [
            srgb_to_linear(srgb[0].clamp(0.0, 1.0)),
            srgb_to_linear(srgb[1].clamp(0.0, 1.0)),
            srgb_to_linear(srgb[2].clamp(0.0, 1.0)),
        ];
        layer_mean_lin[(idx & 0x7F) as usize] = Some(lin);
        avg_sum[0] += lin[0];
        avg_sum[1] += lin[1];
        avg_sum[2] += lin[2];
        avg_count += 1;
    }
    let fallback_lin = if avg_count > 0 {
        let inv = 1.0 / avg_count as f32;
        [avg_sum[0] * inv, avg_sum[1] * inv, avg_sum[2] * inv]
    } else {
        [0.06, 0.07, 0.04]
    };

    let has_heights = !terrain.heights_2m.is_empty()
        && terrain.height_2m_width >= 2
        && terrain.height_2m_height >= 2;
    let h_min_x = terrain.origin_xy_m[0];
    let h_min_y = terrain.origin_xy_m[1];
    let h_max_x =
        h_min_x + terrain.height_2m_width.saturating_sub(1) as f32 * terrain.height_2m_cell_m;
    let h_max_y =
        h_min_y + terrain.height_2m_height.saturating_sub(1) as f32 * terrain.height_2m_cell_m;
    let splat_lookup = HorizonSplatLookup::build(&terrain.splat_tiles);
    let inv_dim = 1.0 / dim_usize as f32;

    let mut out = vec![255u8; dim_usize * dim_usize * 4];
    out.par_chunks_mut(dim_usize * 4)
        .enumerate()
        .for_each(|(py, row)| {
            let v = (py as f32 + 0.5) * inv_dim;
            let wy = min_y_m + v * size_m;
            let sy = if has_heights {
                wy.clamp(h_min_y, h_max_y)
            } else {
                wy
            };
            for px in 0..dim_usize {
                let u = (px as f32 + 0.5) * inv_dim;
                let wx = min_x_m + u * size_m;
                let sx = if has_heights {
                    wx.clamp(h_min_x, h_max_x)
                } else {
                    wx
                };
                let base_lin = splat_lookup
                    .as_ref()
                    .and_then(|l| l.sample_linear_rgb(sx, sy, &layer_mean_lin))
                    .unwrap_or(fallback_lin);
                let shade = if has_heights {
                    let x0 = (sx - 4.0).max(h_min_x);
                    let x1 = (sx + 4.0).min(h_max_x);
                    let y0 = (sy - 4.0).max(h_min_y);
                    let y1 = (sy + 4.0).min(h_max_y);
                    let dz_dx = (terrain.sample_height_2m(x1, sy)
                        - terrain.sample_height_2m(x0, sy))
                        / (x1 - x0).max(1e-3);
                    let dz_dy = (terrain.sample_height_2m(sx, y1)
                        - terrain.sample_height_2m(sx, y0))
                        / (y1 - y0).max(1e-3);
                    let nz = 1.0 / dz_dx.mul_add(dz_dx, dz_dy.mul_add(dz_dy, 1.0)).sqrt();
                    1.0 - 0.14 * (1.0 - nz).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let base = px * 4;
                row[base] =
                    (linear_to_srgb((base_lin[0] * shade).clamp(0.0, 1.0)) * 255.0).round() as u8;
                row[base + 1] =
                    (linear_to_srgb((base_lin[1] * shade).clamp(0.0, 1.0)) * 255.0).round() as u8;
                row[base + 2] =
                    (linear_to_srgb((base_lin[2] * shade).clamp(0.0, 1.0)) * 255.0).round() as u8;
                row[base + 3] = 255;
            }
        });
    out
}

/// Bake a `dim x dim` RGBA8 tangent-space differential normal map (`BC5_UNORM`-ready) from
/// `heights_2m` central differences over `uv_bounds_m = [min_x_m, min_y_m, size_m]`.
///
/// Subtracts the coarse `128 m` mesh slope from the finer heightfield slope so distant ridges
/// catch realistic sun/shadow relief without double-darkening the coarse skirt vertex normals,
/// fading smoothly to flat `(128, 128, 255)` outside the `heights_2m` domain.
#[must_use]
pub fn bake_horizon_skirt_normal_rgba(
    terrain: &ExtractedTerrain,
    uv_bounds_m: [f32; 3],
    dim: u32,
) -> Vec<u8> {
    let dim_usize = dim.max(1) as usize;
    let mut out = vec![255u8; dim_usize * dim_usize * 4];
    let has_heights = !terrain.heights_2m.is_empty()
        && terrain.height_2m_width >= 2
        && terrain.height_2m_height >= 2;
    if !has_heights {
        for px in out.as_chunks_mut::<4>().0 {
            *px = [128, 128, 255, 255];
        }
        return out;
    }

    let [min_x_m, min_y_m, size_m] = uv_bounds_m;
    let h_min_x = terrain.origin_xy_m[0];
    let h_min_y = terrain.origin_xy_m[1];
    let h_max_x =
        h_min_x + terrain.height_2m_width.saturating_sub(1) as f32 * terrain.height_2m_cell_m;
    let h_max_y =
        h_min_y + terrain.height_2m_height.saturating_sub(1) as f32 * terrain.height_2m_cell_m;
    let fine_step = (size_m / dim_usize as f32).max(4.0) * 0.5;
    let coarse_step = 64.0f32;
    let inv_dim = 1.0 / dim_usize as f32;

    let slope_xy = |sx: f32, sy: f32, step: f32| -> (f32, f32) {
        let x0 = (sx - step).max(h_min_x);
        let x1 = (sx + step).min(h_max_x);
        let y0 = (sy - step).max(h_min_y);
        let y1 = (sy + step).min(h_max_y);
        let dx = (terrain.sample_height_2m(x1, sy) - terrain.sample_height_2m(x0, sy))
            / (x1 - x0).max(1e-3);
        let dy = (terrain.sample_height_2m(sx, y1) - terrain.sample_height_2m(sx, y0))
            / (y1 - y0).max(1e-3);
        (dx, dy)
    };

    out.par_chunks_mut(dim_usize * 4)
        .enumerate()
        .for_each(|(py, row)| {
            let v = (py as f32 + 0.5) * inv_dim;
            let wy = min_y_m + v * size_m;
            let sy = wy.clamp(h_min_y, h_max_y);
            for px in 0..dim_usize {
                let u = (px as f32 + 0.5) * inv_dim;
                let wx = min_x_m + u * size_m;
                let sx = wx.clamp(h_min_x, h_max_x);
                let outside_h = (wx - sx).hypot(wy - sy);
                let fade = (1.0 - outside_h / 512.0).clamp(0.0, 1.0);
                let n = if fade <= 1e-4 {
                    Vec3::Z
                } else {
                    let (fdx, fdy) = slope_xy(sx, sy, fine_step);
                    let (cdx, cdy) = slope_xy(sx, sy, coarse_step);
                    // UV0 maps +U -> +wrcg_x (+T), +V -> +wrcg_y (+B); normal tilts opposite slope.
                    let nx = (-(fdx - cdx) * fade).clamp(-1.5, 1.5);
                    let ny = (-(fdy - cdy) * fade).clamp(-1.5, 1.5);
                    Vec3::new(nx, ny, 1.0).normalize_or(Vec3::Z)
                };
                let base = px * 4;
                row[base] = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                row[base + 1] = ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                row[base + 2] = ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                row[base + 3] = 255;
            }
        });
    out
}

/// Build a tiny neutral `16x16` inline `PF_DXT1` macro variation mask (`[128, 128, 128, 255]`)
/// for `M_ServiceParkTerrain::T_MacroVarMask` so Wales/Alsace donor variation masks never leak.
pub fn build_neutral_macro_mask_bc1() -> Result<Vec<Texture2DMip>> {
    let rgba = [128u8, 128, 128, 255].repeat(16 * 16);
    build_bc1_mip_chain(&rgba, 16, 16)
}

/// Build a tiny neutral `16x16` inline `PF_BC5` flat tangent-space normal map `(128, 128)` so
/// props omitting a WRCG normal map never inherit donor stone/pole/fence normal maps.
pub fn build_flat_normal_bc5() -> Result<Vec<Texture2DMip>> {
    let rgba = [128u8, 128, 255, 255].repeat(16 * 16);
    build_bc5_normal_mip_chain(&rgba, 16, 16)
}

/// Conform raw terrain vertex heights (WRCG meters, Z-up) cleanly to road/intersection LOD0
/// triangles so 2 m terrain triangles never poke through road crowns or create sawtooth grass
/// edges along road borders, while lifting minor skirt dips right against the road edge.
///
/// Returns the number of terrain vertices whose Z elevation was adjusted.
/// Conform raw terrain vertex heights (WRCG meters, Z-up) using a pre-built
/// [`RoadShoulderConformer`] (which may include vertical retaining-wall footprints).
///
/// Returns the number of terrain vertices whose Z elevation was adjusted.
pub fn conform_terrain_with_conformer(
    positions_m: &mut [[f32; 3]],
    conformer: &RoadShoulderConformer,
) -> usize {
    if positions_m.is_empty() {
        return 0;
    }
    let adjusted = AtomicUsize::new(0);
    positions_m.par_iter_mut().for_each(|pos| {
        let old_z = pos[2];
        let (new_z, _, _) = conformer.eval_point(pos[0], pos[1], old_z);
        if (new_z - old_z).abs() > 1e-4 {
            pos[2] = new_z;
            adjusted.fetch_add(1, Ordering::Relaxed);
        }
    });

    adjusted.load(Ordering::Relaxed)
}

pub fn conform_terrain_to_roads(
    positions_m: &mut [[f32; 3]],
    road_tris_m: &[([f32; 3], [f32; 3], [f32; 3])],
) -> usize {
    if positions_m.is_empty() || road_tris_m.is_empty() {
        return 0;
    }
    let conformer = RoadShoulderConformer::build(road_tris_m);
    conform_terrain_with_conformer(positions_m, &conformer)
}

fn barycentric_xy_weights(
    px: f32,
    py: f32,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> Option<[f32; 3]> {
    let v0x = b[0] - a[0];
    let v0y = b[1] - a[1];
    let v1x = c[0] - a[0];
    let v1y = c[1] - a[1];
    let denom = v0x * v1y - v1x * v0y;
    if denom.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / denom;
    let dx = px - a[0];
    let dy = py - a[1];
    let u = (dx * v1y - v1x * dy) * inv;
    let v = (v0x * dy - dx * v0y) * inv;
    let eps = -1e-4;
    if u >= eps && v >= eps && (u + v) <= 1.0 - eps {
        Some([1.0 - u - v, u, v])
    } else {
        None
    }
}

fn barycentric_xy_z(px: f32, py: f32, a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Option<f32> {
    let [w, u, v] = barycentric_xy_weights(px, py, a, b, c)?;
    Some(w * a[2] + u * b[2] + v * c[2])
}

fn closest_segment_xy_zt(px: f32, py: f32, a: [f32; 3], b: [f32; 3]) -> (f32, f32, f32) {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 1e-8 {
        (((px - a[0]) * dx + (py - a[1]) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cx = a[0] + dx * t;
    let cy = a[1] + dy * t;
    let ex = px - cx;
    let ey = py - cy;
    (ex * ex + ey * ey, a[2] + (b[2] - a[2]) * t, t)
}

fn closest_segment_xy_z(px: f32, py: f32, a: [f32; 3], b: [f32; 3]) -> (f32, f32) {
    let (d2, z, _) = closest_segment_xy_zt(px, py, a, b);
    (d2, z)
}

/// Parameters controlling adaptive `0.5 m` visual terrain tile baking around roads,
/// retaining walls, steep cliffs, and any cell whose `0.5 m`-vs-`2.0 m` height error exceeds
/// `0.10 m`.
pub struct AdaptiveTerrainBakeInput<'a> {
    pub terrain: &'a ExtractedTerrain,
    pub visual_positions_2m_m: &'a [[f32; 3]],
    pub triangles_2m: &'a [[u32; 3]],
    pub tri_layers_2m: &'a [u8],
    pub conformer: Option<&'a RoadShoulderConformer>,
    pub section1_conformer: Option<&'a RoadShoulderConformer>,
    pub road_tris_m: &'a [WorldTri],
    pub wall_tris_m: &'a [WorldTri],
    pub cliff_footprints: &'a [([f32; 2], [f32; 2])],
    pub shift_m: [f32; 3],
}

fn apply_wall_road_lip_guard(
    old_z: f32,
    best_edge_z: f32,
    edge_dist: f32,
    wall_base_z: Option<f32>,
    raw_wall_target: f32,
    behind_wall: bool,
) -> f32 {
    let deep_buried_wall =
        wall_base_z.is_some_and(|wz| wz < best_edge_z - CONFORM_DEEP_WALL_FOOT_M);
    let shallow_buried_lip = old_z <= best_edge_z
        && old_z >= best_edge_z - CONFORM_WALL_ROAD_LIP_FULL_DEPTH_M
        && wall_base_z.is_some_and(|wz| wz < best_edge_z - CONFORM_WALL_BURIED_FOOT_M);
    let road_grade_immediate_lip = (deep_buried_wall || shallow_buried_lip)
        && edge_dist <= CONFORM_WALL_ROAD_GRADE_LIP_M
        && old_z >= best_edge_z - CONFORM_WALL_ROAD_GRADE_BELOW_M
        && old_z <= best_edge_z + CONFORM_WALL_ROAD_GRADE_ABOVE_M;
    let tall_exterior_face = (behind_wall && !road_grade_immediate_lip)
        || (edge_dist > CONFORM_WALL_EXTERIOR_PROTECT_DIST_M
            && wall_base_z.is_some_and(|wz| wz < best_edge_z - CONFORM_WALL_EXTERIOR_DEEP_FOOT_M));
    if tall_exterior_face || edge_dist >= CONFORM_WALL_ROAD_LIP_FADE_END_M {
        return old_z.min(raw_wall_target);
    }
    if !deep_buried_wall && !shallow_buried_lip {
        return old_z.min(raw_wall_target);
    }
    let dist_w = 1.0
        - smoothstep01(
            (edge_dist - CONFORM_WALL_ROAD_LIP_FULL_M)
                / (CONFORM_WALL_ROAD_LIP_FADE_END_M - CONFORM_WALL_ROAD_LIP_FULL_M),
        );
    let depth_w = shoulder_deficit_fade(
        best_edge_z - old_z,
        CONFORM_WALL_ROAD_LIP_FULL_DEPTH_M,
        CONFORM_WALL_ROAD_LIP_ZERO_DEPTH_M,
    );
    let lip_w = dist_w * depth_w;
    if lip_w <= 0.0 {
        return old_z.min(raw_wall_target);
    }
    let lip_floor = best_edge_z - CONFORM_WALL_ROAD_LIP_MAX_DROP_M;
    let wall_target = if lip_floor > raw_wall_target {
        raw_wall_target + (lip_floor - raw_wall_target) * lip_w
    } else {
        raw_wall_target
    };
    if deep_buried_wall && old_z < lip_floor {
        let lip_z = old_z + (lip_floor - old_z) * lip_w;
        lip_z.min(wall_target)
    } else {
        old_z.min(wall_target)
    }
}

#[derive(Clone, Copy)]
struct ShoulderEdgeLiftQuery {
    x: f32,
    y: f32,
    old_z: f32,
    dist: f32,
    best_edge_z: f32,
    lift_dist_m: f32,
    edge: Option<ClosestRoadEdge>,
}

struct CorridorProximityGrid {
    boxes: Vec<[f32; 4]>,
    grid: HashMap<(i32, i32), Vec<usize>>,
}

impl CorridorProximityGrid {
    fn build(road_tris_m: &[WorldTri], wall_tris_m: &[WorldTri]) -> Self {
        let mut boxes = Vec::with_capacity(road_tris_m.len() + wall_tris_m.len());
        let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        let mut push_box = |min_x: f32, min_y: f32, max_x: f32, max_y: f32| {
            if !(min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite()) {
                return;
            }
            let b = [
                min_x - ADAPTIVE_CORRIDOR_RADIUS_M,
                min_y - ADAPTIVE_CORRIDOR_RADIUS_M,
                max_x + ADAPTIVE_CORRIDOR_RADIUS_M,
                max_y + ADAPTIVE_CORRIDOR_RADIUS_M,
            ];
            let idx = boxes.len();
            boxes.push(b);
            let cx0 = (b[0] / CONFORM_GRID_CELL_M).floor() as i32;
            let cx1 = (b[2] / CONFORM_GRID_CELL_M).floor() as i32;
            let cy0 = (b[1] / CONFORM_GRID_CELL_M).floor() as i32;
            let cy1 = (b[3] / CONFORM_GRID_CELL_M).floor() as i32;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    grid.entry((cx, cy)).or_default().push(idx);
                }
            }
        };
        for &(a, b, c) in road_tris_m.iter().chain(wall_tris_m.iter()) {
            push_box(
                a[0].min(b[0]).min(c[0]),
                a[1].min(b[1]).min(c[1]),
                a[0].max(b[0]).max(c[0]),
                a[1].max(b[1]).max(c[1]),
            );
        }
        Self { boxes, grid }
    }

    fn overlaps_rect(&self, min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> bool {
        if self.grid.is_empty() {
            return false;
        }
        let cx0 = (min_x / CONFORM_GRID_CELL_M).floor() as i32;
        let cx1 = (max_x / CONFORM_GRID_CELL_M).floor() as i32;
        let cy0 = (min_y / CONFORM_GRID_CELL_M).floor() as i32;
        let cy1 = (max_y / CONFORM_GRID_CELL_M).floor() as i32;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let Some(list) = self.grid.get(&(cx, cy)) else {
                    continue;
                };
                for &bi in list {
                    let b = self.boxes[bi];
                    if b[2] >= min_x && b[0] <= max_x && b[3] >= min_y && b[1] <= max_y {
                        return true;
                    }
                }
            }
        }
        false
    }
}

struct AdaptiveTilePlan {
    tx: i32,
    ty: i32,
    tris: Vec<[u32; 3]>,
    /// `None` = standard `2.0 m` tile (unaligned or zero subdivided cells); `Some(sub)` = `4`
    /// (`0.5 m`) or `2` (`1.0 m` fallback when `0.5 m` exceeds `ADAPTIVE_TILE_VERT_CAP`).
    sub: Option<u8>,
    cell_tri_count: Vec<u8>,
    subdiv_mask: Vec<bool>,
    partial_tris: HashMap<(u8, u8), Vec<[u32; 3]>>,
}

fn splat_texel_has_hole_bit(texel: [u8; 3]) -> bool {
    let [l0, l1, w0] = texel;
    let active = if w0 >= 128 { l0 } else { l1 };
    let val = if active == 0xFF {
        if l0 == 0xFF { 0 } else { l0 }
    } else {
        active
    };
    (val & 0x80) != 0
}

fn collect_tile_lv7_hole_tiles(
    splat_tiles: &[PwsSplatTile],
    x0: f32,
    y0: f32,
    size_m: f32,
) -> Vec<&PwsSplatTile> {
    const PWS_SPLAT_DIM: usize = 68;
    let x1 = x0 + size_m;
    let y1 = y0 + size_m;
    splat_tiles
        .iter()
        .filter(|t| {
            let n = t.node;
            if n.level < 7
                || n.size_m <= 1e-4
                || t.splat.len() < PWS_SPLAT_DIM * PWS_SPLAT_DIM
                || n.x0_m >= x1
                || n.x0_m + n.size_m <= x0
                || n.y0_m >= y1
                || n.y0_m + n.size_m <= y0
            {
                return false;
            }
            for sy in 2..66 {
                let row = sy * PWS_SPLAT_DIM;
                if t.splat[row + 2..row + 66]
                    .iter()
                    .copied()
                    .any(splat_texel_has_hole_bit)
                {
                    return true;
                }
            }
            false
        })
        .collect()
}

fn is_lv7_hole_at(hole_tiles: &[&PwsSplatTile], wx: f32, wy: f32) -> bool {
    const PWS_SPLAT_DIM: usize = 68;
    for tile in hole_tiles.iter().rev() {
        let n = tile.node;
        if wx < n.x0_m || wx > n.x0_m + n.size_m || wy < n.y0_m || wy > n.y0_m + n.size_m {
            continue;
        }
        let inv = 1.0 / n.size_m;
        let tx = ((wx - n.x0_m) * inv).clamp(0.0, 1.0);
        let ty = ((wy - n.y0_m) * inv).clamp(0.0, 1.0);
        let sx = 2 + ((tx * 64.0).floor() as usize).min(63);
        let sy = 2 + (((1.0 - ty) * 64.0).floor() as usize).min(63);
        return splat_texel_has_hole_bit(tile.splat[sy * PWS_SPLAT_DIM + sx]);
    }
    false
}

struct AdaptiveLatticeCtx<'a> {
    input: &'a AdaptiveTerrainBakeInput<'a>,
    lv7_hole_tiles: &'a [&'a PwsSplatTile],
    x0: f32,
    y0: f32,
    sub: usize,
    stride: usize,
    base_z: &'a [f32],
    remap: &'a mut [u32],
    local_pos: &'a mut Vec<[f32; 3]>,
    vert_elig: &'a mut Vec<f32>,
    accum_norm: &'a mut Vec<Vec3>,
    indices: &'a mut Vec<u32>,
}

impl AdaptiveLatticeCtx<'_> {
    fn get_vert(&mut self, lx: usize, ly: usize) -> u32 {
        let slot = ly * self.stride + lx;
        let existing = self.remap[slot];
        if existing != u32::MAX {
            return existing;
        }
        let step_m = TILE_BASE_CELL_M / self.sub as f32;
        let wx = self.x0 + lx as f32 * step_m;
        let wy = self.y0 + ly as f32 * step_m;
        let is_tile_border = lx == 0 || lx + 1 == self.stride || ly == 0 || ly + 1 == self.stride;
        let mut elig = 0.0f32;
        let wz = if lx.is_multiple_of(self.sub) && ly.is_multiple_of(self.sub) {
            let cx = lx / self.sub;
            let cy = ly / self.sub;
            let z = self.base_z[cy * TILE_BASE_VERTS + cx];
            if let Some(s1c) = self.input.section1_conformer
                && !is_tile_border
            {
                elig = s1c.eval_recess_base(wx, wy, z, false).1;
            }
            z
        } else {
            let cx = (lx / self.sub).min(TILE_BASE_CELLS - 1);
            let cy = (ly / self.sub).min(TILE_BASE_CELLS - 1);
            let fx = (lx - cx * self.sub) as f32 / self.sub as f32;
            let fy = (ly - cy * self.sub) as f32 / self.sub as f32;
            let h00 = self.base_z[cy * TILE_BASE_VERTS + cx];
            let h10 = self.base_z[cy * TILE_BASE_VERTS + cx + 1];
            let h01 = self.base_z[(cy + 1) * TILE_BASE_VERTS + cx];
            let h11 = self.base_z[(cy + 1) * TILE_BASE_VERTS + cx + 1];
            let bilin_z = (h00 + (h10 - h00) * fx) * (1.0 - fy) + (h01 + (h11 - h01) * fx) * fy;
            if let Some(mut z) = self.input.terrain.sample_height_05m(wx, wy) {
                if let Some(sc) = self.input.conformer {
                    z = sc.eval_visual_height(wx, wy, z);
                }
                if let Some(s1c) = self.input.section1_conformer {
                    let (rz, w) = s1c.eval_recess_base(wx, wy, z, false);
                    z = rz;
                    if !is_tile_border {
                        elig = w;
                    }
                }
                z
            } else {
                // `base_z` is already conformed and recessed, so avoid applying `sc`/`s1c` twice.
                if let Some(s1c) = self.input.section1_conformer
                    && !is_tile_border
                {
                    elig = s1c.eval_recess_base(wx, wy, bilin_z, false).1;
                }
                bilin_z
            }
        };
        let shift = self.input.shift_m;
        let idx = self.local_pos.len() as u32;
        self.local_pos.push([
            (wx - shift[0]) * 100.0,
            -(wy - shift[1]) * 100.0,
            (wz - shift[2]) * 100.0,
        ]);
        if self.input.section1_conformer.is_some() {
            self.vert_elig.push(elig);
        }
        self.accum_norm.push(Vec3::ZERO);
        self.remap[slot] = idx;
        idx
    }

    fn emit_tri(&mut self, i0: u32, i1: u32, i2: u32) {
        let a = Vec3::from_array(self.local_pos[i0 as usize]);
        let b = Vec3::from_array(self.local_pos[i1 as usize]);
        let c = Vec3::from_array(self.local_pos[i2 as usize]);
        let s = self.input.shift_m;
        if !self.lv7_hole_tiles.is_empty() {
            let cx = (a.x + b.x + c.x) * (0.01 / 3.0) + s[0];
            let cy = -(a.y + b.y + c.y) * (0.01 / 3.0) + s[1];
            if is_lv7_hole_at(self.lv7_hole_tiles, cx, cy) {
                return;
            }
        }
        if let Some(sc) = self.input.conformer {
            let to_wrcg = |p: Vec3| [p.x * 0.01 + s[0], -p.y * 0.01 + s[1], p.z * 0.01 + s[2]];
            if sc.tri_pierces_tunnel_bore(to_wrcg(a), to_wrcg(b), to_wrcg(c)) {
                return;
            }
        }
        let fnrm = (c - a).cross(b - a);
        self.accum_norm[i0 as usize] += fnrm;
        self.accum_norm[i1 as usize] += fnrm;
        self.accum_norm[i2 as usize] += fnrm;
        self.indices.push(i0);
        self.indices.push(i1);
        self.indices.push(i2);
    }

    /// Emit a quad with CW upward UE5 winding using the shorter height-delta diagonal so
    /// diagonal cliffs and shorelines align along the ridge instead of sawtooth cross-stepping.
    fn emit_quad(&mut self, v00: u32, v10: u32, v11: u32, v01: u32) {
        let h00 = self.local_pos[v00 as usize][2];
        let h10 = self.local_pos[v10 as usize][2];
        let h11 = self.local_pos[v11 as usize][2];
        let h01 = self.local_pos[v01 as usize][2];
        if (h00 - h11).abs() <= (h10 - h01).abs() {
            self.emit_tri(v00, v10, v11);
            self.emit_tri(v00, v11, v01);
        } else {
            self.emit_tri(v00, v10, v01);
            self.emit_tri(v10, v11, v01);
        }
    }

    fn emit_strip_4(
        &mut self,
        outer_subdiv: bool,
        outer: [(usize, usize); 5],
        inner: [(usize, usize); 3],
    ) {
        let o0 = self.get_vert(outer[0].0, outer[0].1);
        let o4 = self.get_vert(outer[4].0, outer[4].1);
        let m0 = self.get_vert(inner[0].0, inner[0].1);
        let m1 = self.get_vert(inner[1].0, inner[1].1);
        let m2 = self.get_vert(inner[2].0, inner[2].1);
        if outer_subdiv {
            let o1 = self.get_vert(outer[1].0, outer[1].1);
            let o2 = self.get_vert(outer[2].0, outer[2].1);
            let o3 = self.get_vert(outer[3].0, outer[3].1);
            self.emit_tri(o0, o1, m0);
            self.emit_tri(o1, o2, m0);
            self.emit_tri(m0, o2, m1);
            self.emit_tri(o2, o3, m1);
            self.emit_tri(m1, o3, m2);
            self.emit_tri(o3, o4, m2);
        } else {
            self.emit_tri(o0, o4, m1);
            self.emit_tri(o0, m1, m0);
            self.emit_tri(o4, m2, m1);
        }
    }

    fn emit_subdiv_cell_4(&mut self, bx: usize, by: usize, edges: [bool; 4]) {
        if edges[0] && edges[1] && edges[2] && edges[3] {
            for sy in 0..4 {
                for sx in 0..4 {
                    let v00 = self.get_vert(bx + sx, by + sy);
                    let v10 = self.get_vert(bx + sx + 1, by + sy);
                    let v11 = self.get_vert(bx + sx + 1, by + sy + 1);
                    let v01 = self.get_vert(bx + sx, by + sy + 1);
                    self.emit_quad(v00, v10, v11, v01);
                }
            }
            return;
        }
        // Regular 2x2 interior box [1..=3, 1..=3].
        for sy in 1..3 {
            for sx in 1..3 {
                let v00 = self.get_vert(bx + sx, by + sy);
                let v10 = self.get_vert(bx + sx + 1, by + sy);
                let v11 = self.get_vert(bx + sx + 1, by + sy + 1);
                let v01 = self.get_vert(bx + sx, by + sy + 1);
                self.emit_quad(v00, v10, v11, v01);
            }
        }
        // 4 CCW trapezoidal border strips (S, E, N, W): zero T-junction verts on unsubdivided sides.
        self.emit_strip_4(
            edges[0],
            [
                (bx, by),
                (bx + 1, by),
                (bx + 2, by),
                (bx + 3, by),
                (bx + 4, by),
            ],
            [(bx + 1, by + 1), (bx + 2, by + 1), (bx + 3, by + 1)],
        );
        self.emit_strip_4(
            edges[1],
            [
                (bx + 4, by),
                (bx + 4, by + 1),
                (bx + 4, by + 2),
                (bx + 4, by + 3),
                (bx + 4, by + 4),
            ],
            [(bx + 3, by + 1), (bx + 3, by + 2), (bx + 3, by + 3)],
        );
        self.emit_strip_4(
            edges[2],
            [
                (bx + 4, by + 4),
                (bx + 3, by + 4),
                (bx + 2, by + 4),
                (bx + 1, by + 4),
                (bx, by + 4),
            ],
            [(bx + 3, by + 3), (bx + 2, by + 3), (bx + 1, by + 3)],
        );
        self.emit_strip_4(
            edges[3],
            [
                (bx, by + 4),
                (bx, by + 3),
                (bx, by + 2),
                (bx, by + 1),
                (bx, by),
            ],
            [(bx + 1, by + 3), (bx + 1, by + 2), (bx + 1, by + 1)],
        );
    }

    fn emit_subdiv_cell_2(&mut self, bx: usize, by: usize, edges: [bool; 4]) {
        struct LatticeSide {
            a: (usize, usize),
            mid: (usize, usize),
            b: (usize, usize),
            is_sub: bool,
        }
        let ctr = self.get_vert(bx + 1, by + 1);
        let sides = [
            LatticeSide {
                a: (bx, by),
                mid: (bx + 1, by),
                b: (bx + 2, by),
                is_sub: edges[0],
            },
            LatticeSide {
                a: (bx + 2, by),
                mid: (bx + 2, by + 1),
                b: (bx + 2, by + 2),
                is_sub: edges[1],
            },
            LatticeSide {
                a: (bx + 2, by + 2),
                mid: (bx + 1, by + 2),
                b: (bx, by + 2),
                is_sub: edges[2],
            },
            LatticeSide {
                a: (bx, by + 2),
                mid: (bx, by + 1),
                b: (bx, by),
                is_sub: edges[3],
            },
        ];
        for side in sides {
            let va = self.get_vert(side.a.0, side.a.1);
            let vb = self.get_vert(side.b.0, side.b.1);
            if side.is_sub {
                let vm = self.get_vert(side.mid.0, side.mid.1);
                self.emit_tri(va, vm, ctr);
                self.emit_tri(vm, vb, ctr);
            } else {
                self.emit_tri(va, vb, ctr);
            }
        }
    }

    fn emit_plan_cells(&mut self, plan: &AdaptiveTilePlan, sub_u8: u8, borders: &TileBorderMap) {
        let sub = self.sub;
        for cy in 0..TILE_BASE_CELLS {
            for cx in 0..TILE_BASE_CELLS {
                let ci = cy * TILE_BASE_CELLS + cx;
                let cnt = plan.cell_tri_count[ci];
                if cnt == 0 {
                    continue;
                }
                if cnt != 2 {
                    if let Some(ptris) = plan.partial_tris.get(&(cx as u8, cy as u8)) {
                        for &tri in ptris {
                            let mut lv = [0u32; 3];
                            for k in 0..3 {
                                let p = self.input.visual_positions_2m_m[tri[k] as usize];
                                let gx = ((p[0] - self.x0) / TILE_BASE_CELL_M).round() as usize;
                                let gy = ((p[1] - self.y0) / TILE_BASE_CELL_M).round() as usize;
                                lv[k] = self.get_vert(gx * sub, gy * sub);
                            }
                            self.emit_tri(lv[0], lv[1], lv[2]);
                        }
                    }
                    continue;
                }
                let bx = cx * sub;
                let by = cy * sub;
                if !plan.subdiv_mask[ci] {
                    let v00 = self.get_vert(bx, by);
                    let v10 = self.get_vert(bx + sub, by);
                    let v11 = self.get_vert(bx + sub, by + sub);
                    let v01 = self.get_vert(bx, by + sub);
                    self.emit_quad(v00, v10, v11, v01);
                    continue;
                }
                let edges = borders.cell_edges(plan, sub_u8, cx, cy);
                if sub == 4 {
                    self.emit_subdiv_cell_4(bx, by, edges);
                } else {
                    self.emit_subdiv_cell_2(bx, by, edges);
                }
            }
        }
    }
}

fn cell_exceeds_fine_height_error(
    terrain: &ExtractedTerrain,
    wx0: f32,
    wy0: f32,
    h00: f32,
    h10: f32,
    h01: f32,
    h11: f32,
) -> bool {
    if terrain.sample_height_05m(wx0 + 1.0, wy0 + 1.0).is_none() {
        return false;
    }
    for sy in 0..=4 {
        let fy = sy as f32 * 0.25;
        let wy = wy0 + sy as f32 * 0.5;
        for sx in 0..=4 {
            if (sx == 0 || sx == 4) && (sy == 0 || sy == 4) {
                continue;
            }
            let fx = sx as f32 * 0.25;
            let wx = wx0 + sx as f32 * 0.5;
            let Some(hf) = terrain.sample_height_05m(wx, wy) else {
                continue;
            };
            let hb = (h00 + (h10 - h00) * fx) * (1.0 - fy) + (h01 + (h11 - h01) * fx) * fy;
            if (hf - hb).abs() > ADAPTIVE_HEIGHT_ERR_THRESHOLD_M {
                return true;
            }
        }
    }
    false
}

fn estimate_subdiv_verts(subdiv_mask: &[bool], sub: usize) -> usize {
    let stride = TILE_BASE_CELLS * sub + 1;
    let mut used = vec![false; stride * stride];
    for cy in 0..TILE_BASE_CELLS {
        for cx in 0..TILE_BASE_CELLS {
            if !subdiv_mask[cy * TILE_BASE_CELLS + cx] {
                continue;
            }
            let bx = cx * sub;
            let by = cy * sub;
            let edges_s = cy > 0 && subdiv_mask[(cy - 1) * TILE_BASE_CELLS + cx];
            let edges_n = cy + 1 < TILE_BASE_CELLS && subdiv_mask[(cy + 1) * TILE_BASE_CELLS + cx];
            let edges_w = cx > 0 && subdiv_mask[cy * TILE_BASE_CELLS + cx - 1];
            let edges_e = cx + 1 < TILE_BASE_CELLS && subdiv_mask[cy * TILE_BASE_CELLS + cx + 1];
            for sy in 0..=sub {
                for sx in 0..=sub {
                    let on_s = sy == 0 && sx > 0 && sx < sub;
                    let on_n = sy == sub && sx > 0 && sx < sub;
                    let on_w = sx == 0 && sy > 0 && sy < sub;
                    let on_e = sx == sub && sy > 0 && sy < sub;
                    if (on_s && !edges_s && cy > 0)
                        || (on_n && !edges_n && cy + 1 < TILE_BASE_CELLS)
                        || (on_w && !edges_w && cx > 0)
                        || (on_e && !edges_e && cx + 1 < TILE_BASE_CELLS)
                    {
                        continue;
                    }
                    used[(by + sy) * stride + (bx + sx)] = true;
                }
            }
        }
    }
    // Include unsubdivided 2.0 m corners as an upper-bound-safe count.
    let mut count = 0usize;
    for gy in 0..TILE_BASE_VERTS {
        for gx in 0..TILE_BASE_VERTS {
            used[(gy * sub) * stride + (gx * sub)] = true;
        }
    }
    for &u in &used {
        if u {
            count += 1;
        }
    }
    count
}

fn bake_single_standard_tile(
    tx: i32,
    ty: i32,
    tris: Vec<[u32; 3]>,
    positions_m: &[[f32; 3]],
    shift_m: [f32; 3],
    conformer: Option<&RoadShoulderConformer>,
) -> TerrainTile {
    let mut remap = HashMap::<u32, u32>::new();
    let mut local_pos: Vec<[f32; 3]> = Vec::new();
    let mut accum_norm: Vec<Vec3> = Vec::new();
    let mut indices: Vec<u32> = Vec::with_capacity(tris.len() * 3);
    for tri in tris {
        if conformer.is_some_and(|sc| {
            sc.tri_pierces_tunnel_bore(
                positions_m[tri[0] as usize],
                positions_m[tri[1] as usize],
                positions_m[tri[2] as usize],
            )
        }) {
            continue;
        }
        let mut local_tri = [0u32; 3];
        for (k, &orig_v) in tri.iter().enumerate() {
            let lv = *remap.entry(orig_v).or_insert_with(|| {
                let idx = local_pos.len() as u32;
                let p = positions_m[orig_v as usize];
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
        let a = Vec3::from_array(local_pos[local_tri[0] as usize]);
        let b = Vec3::from_array(local_pos[local_tri[1] as usize]);
        let c = Vec3::from_array(local_pos[local_tri[2] as usize]);
        let fnrm = (c - a).cross(b - a);
        accum_norm[local_tri[0] as usize] += fnrm;
        accum_norm[local_tri[1] as usize] += fnrm;
        accum_norm[local_tri[2] as usize] += fnrm;
        indices.extend_from_slice(&local_tri);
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
}

struct AlignedTileCells {
    cell_tri_count: Vec<u8>,
    base_z: Vec<f32>,
    partial_tris: HashMap<(u8, u8), Vec<[u32; 3]>>,
}

fn fill_aligned_tile_cells(
    x0: f32,
    y0: f32,
    tris: &[[u32; 3]],
    positions_2m_m: &[[f32; 3]],
) -> Option<AlignedTileCells> {
    let mut cell_tri_count = vec![0u8; TILE_BASE_CELLS * TILE_BASE_CELLS];
    let mut base_z = vec![0.0f32; TILE_BASE_VERTS * TILE_BASE_VERTS];
    let mut partial_tris: HashMap<(u8, u8), Vec<[u32; 3]>> = HashMap::new();
    for &tri in tris {
        let mut lxs = [0usize; 3];
        let mut lys = [0usize; 3];
        for k in 0..3 {
            let p = positions_2m_m[tri[k] as usize];
            let fx = (p[0] - x0) / TILE_BASE_CELL_M;
            let fy = (p[1] - y0) / TILE_BASE_CELL_M;
            let gx = fx.round() as i32;
            let gy = fy.round() as i32;
            if (fx - gx as f32).abs() > 0.02
                || (fy - gy as f32).abs() > 0.02
                || !(0..=TILE_BASE_CELLS as i32).contains(&gx)
                || !(0..=TILE_BASE_CELLS as i32).contains(&gy)
            {
                return None;
            }
            lxs[k] = gx as usize;
            lys[k] = gy as usize;
            base_z[lys[k] * TILE_BASE_VERTS + lxs[k]] = p[2];
        }
        let cx = lxs[0].min(lxs[1]).min(lxs[2]);
        let cy = lys[0].min(lys[1]).min(lys[2]);
        let span_x = lxs[0].max(lxs[1]).max(lxs[2]) - cx;
        let span_y = lys[0].max(lys[1]).max(lys[2]) - cy;
        if span_x != 1 || span_y != 1 || cx >= TILE_BASE_CELLS || cy >= TILE_BASE_CELLS {
            return None;
        }
        let ci = cy * TILE_BASE_CELLS + cx;
        cell_tri_count[ci] = cell_tri_count[ci].saturating_add(1);
        partial_tris
            .entry((cx as u8, cy as u8))
            .or_default()
            .push(tri);
    }
    partial_tris
        .retain(|&(cx, cy), _| cell_tri_count[cy as usize * TILE_BASE_CELLS + cx as usize] != 2);
    Some(AlignedTileCells {
        cell_tri_count,
        base_z,
        partial_tris,
    })
}

fn plan_adaptive_tile(
    tx: i32,
    ty: i32,
    tris: Vec<[u32; 3]>,
    input: &AdaptiveTerrainBakeInput<'_>,
    corridor: &CorridorProximityGrid,
) -> (AdaptiveTilePlan, Vec<f32>) {
    let x0 = tx as f32 * TILE_SIZE_M;
    let y0 = ty as f32 * TILE_SIZE_M;
    let Some(aligned) = fill_aligned_tile_cells(x0, y0, &tris, input.visual_positions_2m_m) else {
        return (
            AdaptiveTilePlan {
                tx,
                ty,
                tris,
                sub: None,
                cell_tri_count: Vec::new(),
                subdiv_mask: Vec::new(),
                partial_tris: HashMap::new(),
            },
            Vec::new(),
        );
    };

    let mut subdiv_mask = vec![false; TILE_BASE_CELLS * TILE_BASE_CELLS];
    let mut any_sub = false;
    for cy in 0..TILE_BASE_CELLS {
        let wy0 = y0 + cy as f32 * TILE_BASE_CELL_M;
        for cx in 0..TILE_BASE_CELLS {
            let ci = cy * TILE_BASE_CELLS + cx;
            if aligned.cell_tri_count[ci] != 2 {
                continue;
            }
            let wx0 = x0 + cx as f32 * TILE_BASE_CELL_M;
            let h00 = aligned.base_z[cy * TILE_BASE_VERTS + cx];
            let h10 = aligned.base_z[cy * TILE_BASE_VERTS + cx + 1];
            let h01 = aligned.base_z[(cy + 1) * TILE_BASE_VERTS + cx];
            let h11 = aligned.base_z[(cy + 1) * TILE_BASE_VERTS + cx + 1];
            let near =
                corridor.overlaps_rect(wx0, wy0, wx0 + TILE_BASE_CELL_M, wy0 + TILE_BASE_CELL_M)
                    && input
                        .terrain
                        .sample_height_05m(wx0 + 1.0, wy0 + 1.0)
                        .is_some();
            let high_err = !near
                && cell_exceeds_fine_height_error(input.terrain, wx0, wy0, h00, h10, h01, h11);
            if near || high_err {
                subdiv_mask[ci] = true;
                any_sub = true;
            }
        }
    }

    let sub = if !any_sub {
        None
    } else if estimate_subdiv_verts(&subdiv_mask, 4) <= ADAPTIVE_TILE_VERT_CAP {
        Some(4)
    } else {
        Some(2)
    };
    (
        AdaptiveTilePlan {
            tx,
            ty,
            tris,
            sub,
            cell_tri_count: aligned.cell_tri_count,
            subdiv_mask,
            partial_tris: aligned.partial_tris,
        },
        aligned.base_z,
    )
}

struct TileBorderMap {
    tile_sub: HashMap<(i32, i32), u8>,
    border_sub: HashMap<(i32, i32), [Vec<bool>; 4]>,
}

impl TileBorderMap {
    fn from_plans(planned: &[(AdaptiveTilePlan, Vec<f32>)]) -> Self {
        let mut tile_sub = HashMap::with_capacity(planned.len());
        let mut border_sub = HashMap::new();
        for (plan, _) in planned {
            let Some(sub) = plan.sub else {
                continue;
            };
            tile_sub.insert((plan.tx, plan.ty), sub);
            let mut s = vec![false; TILE_BASE_CELLS];
            let mut e = vec![false; TILE_BASE_CELLS];
            let mut n = vec![false; TILE_BASE_CELLS];
            let mut w = vec![false; TILE_BASE_CELLS];
            for i in 0..TILE_BASE_CELLS {
                s[i] = plan.subdiv_mask[i];
                n[i] = plan.subdiv_mask[(TILE_BASE_CELLS - 1) * TILE_BASE_CELLS + i];
                w[i] = plan.subdiv_mask[i * TILE_BASE_CELLS];
                e[i] = plan.subdiv_mask[i * TILE_BASE_CELLS + TILE_BASE_CELLS - 1];
            }
            border_sub.insert((plan.tx, plan.ty), [s, e, n, w]);
        }
        Self {
            tile_sub,
            border_sub,
        }
    }

    fn neighbor_edge_sub(&self, tx: i32, ty: i32, my_sub: u8, side: usize, idx: usize) -> bool {
        let (ntx, nty, nside) = match side {
            0 => (tx, ty - 1, 2),
            1 => (tx + 1, ty, 3),
            2 => (tx, ty + 1, 0),
            _ => (tx - 1, ty, 1),
        };
        if self.tile_sub.get(&(ntx, nty)).copied() != Some(my_sub) {
            return false;
        }
        self.border_sub
            .get(&(ntx, nty))
            .is_some_and(|edges| edges[nside][idx])
    }

    fn cell_edges(&self, plan: &AdaptiveTilePlan, sub_u8: u8, cx: usize, cy: usize) -> [bool; 4] {
        [
            if cy > 0 {
                plan.subdiv_mask[(cy - 1) * TILE_BASE_CELLS + cx]
            } else {
                self.neighbor_edge_sub(plan.tx, plan.ty, sub_u8, 0, cx)
            },
            if cx + 1 < TILE_BASE_CELLS {
                plan.subdiv_mask[cy * TILE_BASE_CELLS + cx + 1]
            } else {
                self.neighbor_edge_sub(plan.tx, plan.ty, sub_u8, 1, cy)
            },
            if cy + 1 < TILE_BASE_CELLS {
                plan.subdiv_mask[(cy + 1) * TILE_BASE_CELLS + cx]
            } else {
                self.neighbor_edge_sub(plan.tx, plan.ty, sub_u8, 2, cx)
            },
            if cx > 0 {
                plan.subdiv_mask[cy * TILE_BASE_CELLS + cx - 1]
            } else {
                self.neighbor_edge_sub(plan.tx, plan.ty, sub_u8, 3, cy)
            },
        ]
    }
}

fn relax_adaptive_tile_clearance(
    s1c: &RoadShoulderConformer,
    shift_m: [f32; 3],
    local_pos: &mut [[f32; 3]],
    vert_elig: &[f32],
    indices: &[u32],
    accum_norm: &mut [Vec3],
) {
    if indices.is_empty() || s1c.road_tris.is_empty() || vert_elig.len() != local_pos.len() {
        return;
    }
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut orig_verts: Vec<u32> = Vec::new();
    let mut compact_pos: Vec<[f32; 3]> = Vec::new();
    let mut compact_elig: Vec<f32> = Vec::new();
    let mut compact_tris: Vec<[u32; 3]> = Vec::new();
    for tri in indices.as_chunks::<3>().0 {
        if vert_elig[tri[0] as usize] <= 0.0
            && vert_elig[tri[1] as usize] <= 0.0
            && vert_elig[tri[2] as usize] <= 0.0
        {
            continue;
        }
        let mut ct = [0u32; 3];
        for (k, &vi) in tri.iter().enumerate() {
            ct[k] = *remap.entry(vi).or_insert_with(|| {
                let ci = compact_pos.len() as u32;
                let p = local_pos[vi as usize];
                orig_verts.push(vi);
                compact_pos.push([
                    p[0] * 0.01 + shift_m[0],
                    -p[1] * 0.01 + shift_m[1],
                    p[2] * 0.01 + shift_m[2],
                ]);
                compact_elig.push(vert_elig[vi as usize]);
                ci
            });
        }
        compact_tris.push(ct);
    }
    if compact_tris.is_empty() {
        return;
    }
    let orig_z: Vec<f32> = compact_pos.iter().map(|p| p[2]).collect();
    let mut seen = Vec::new();
    let mut constraints = Vec::new();
    for &ct in &compact_tris {
        s1c.collect_tri_clearance_constraints(
            &compact_pos,
            ct,
            VISUAL_SEC0_MIN_CLEARANCE_M,
            &mut seen,
            &mut constraints,
        );
    }
    if constraints.is_empty() {
        return;
    }
    relax_clearance_constraints(&mut compact_pos, &compact_elig, &constraints, false);
    let mut moved = false;
    for ((&orig_vi, p), &oz) in orig_verts.iter().zip(&compact_pos).zip(&orig_z) {
        if (p[2] - oz).abs() > 1e-6 {
            local_pos[orig_vi as usize][2] = (p[2] - shift_m[2]) * 100.0;
            moved = true;
        }
    }
    if moved {
        accum_norm.fill(Vec3::ZERO);
        for tri in indices.as_chunks::<3>().0 {
            let a = Vec3::from_array(local_pos[tri[0] as usize]);
            let b = Vec3::from_array(local_pos[tri[1] as usize]);
            let c = Vec3::from_array(local_pos[tri[2] as usize]);
            let fnrm = (c - a).cross(b - a);
            accum_norm[tri[0] as usize] += fnrm;
            accum_norm[tri[1] as usize] += fnrm;
            accum_norm[tri[2] as usize] += fnrm;
        }
    }
}

fn emit_adaptive_tile(
    plan: AdaptiveTilePlan,
    base_z: &[f32],
    input: &AdaptiveTerrainBakeInput<'_>,
    borders: &TileBorderMap,
) -> TerrainTile {
    let Some(sub_u8) = plan.sub else {
        return bake_single_standard_tile(
            plan.tx,
            plan.ty,
            plan.tris,
            input.visual_positions_2m_m,
            input.shift_m,
            input.conformer,
        );
    };
    let sub = sub_u8 as usize;
    let stride = TILE_BASE_CELLS * sub + 1;
    let mut remap = vec![u32::MAX; stride * stride];
    let mut local_pos = Vec::with_capacity(TILE_BASE_VERTS * TILE_BASE_VERTS * 2);
    let mut vert_elig = if input.section1_conformer.is_some() {
        Vec::with_capacity(TILE_BASE_VERTS * TILE_BASE_VERTS * 2)
    } else {
        Vec::new()
    };
    let mut accum_norm = Vec::with_capacity(TILE_BASE_VERTS * TILE_BASE_VERTS * 2);
    let mut indices = Vec::with_capacity(TILE_BASE_CELLS * TILE_BASE_CELLS * 8);
    let x0 = plan.tx as f32 * TILE_SIZE_M;
    let y0 = plan.ty as f32 * TILE_SIZE_M;
    let lv7_hole_tiles =
        collect_tile_lv7_hole_tiles(&input.terrain.splat_tiles, x0, y0, TILE_SIZE_M);
    let mut ctx = AdaptiveLatticeCtx {
        input,
        lv7_hole_tiles: &lv7_hole_tiles,
        x0,
        y0,
        sub,
        stride,
        base_z,
        remap: &mut remap,
        local_pos: &mut local_pos,
        vert_elig: &mut vert_elig,
        accum_norm: &mut accum_norm,
        indices: &mut indices,
    };

    ctx.emit_plan_cells(&plan, sub_u8, borders);

    if let Some(s1c) = input.section1_conformer {
        relax_adaptive_tile_clearance(
            s1c,
            input.shift_m,
            &mut local_pos,
            &vert_elig,
            &indices,
            &mut accum_norm,
        );
    }

    let normals = accum_norm
        .into_iter()
        .map(|n| n.normalize_or(Vec3::Z).to_array())
        .collect();
    TerrainTile {
        tile_x: plan.tx,
        tile_y: plan.ty,
        positions_cm: local_pos,
        normals,
        indices,
    }
}

/// Build adaptive `128 m` visual terrain tiles preserving exact `0.5 m` `.PWS` height detail in
/// `±8.0 m` road/wall/cliff corridors AND any `2.0 m` cell whose `0.5 m`-vs-`2.0 m` error exceeds
/// `0.10 m`, stitched to unsubdivided `2.0 m` cells with crack-free T-junction triangle fans.
///
/// Distant/non-corridor tiles remain at `2.0 m`. Tiles whose pre-split `0.5 m` vertex count would
/// exceed `60,000` fall back to `1.0 m` subdivision; `StaticMeshAsset` automatically uses UE 5.6
/// 32-bit indices whenever multi-section vertex splitting exceeds `65,535`.
#[must_use]
pub fn bake_terrain_tiles_adaptive_05m(input: &AdaptiveTerrainBakeInput<'_>) -> Vec<TerrainTile> {
    use std::collections::BTreeMap;

    if !input.terrain.has_fine_heights_05m() {
        return bake_terrain_tiles(
            input.visual_positions_2m_m,
            input.triangles_2m,
            input.tri_layers_2m,
            input.shift_m,
        );
    }

    let mut buckets: BTreeMap<(i32, i32), Vec<[u32; 3]>> = BTreeMap::new();
    for (&tri, &layer) in input.triangles_2m.iter().zip(input.tri_layers_2m.iter()) {
        if (layer & 0x80) != 0 {
            continue;
        }
        let p0 = input.visual_positions_2m_m[tri[0] as usize];
        let p1 = input.visual_positions_2m_m[tri[1] as usize];
        let p2 = input.visual_positions_2m_m[tri[2] as usize];
        let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
        let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
        let tx = (cx / TILE_SIZE_M).floor() as i32;
        let ty = (cy / TILE_SIZE_M).floor() as i32;
        buckets.entry((tx, ty)).or_default().push(tri);
    }

    let corridor = CorridorProximityGrid::build(input.road_tris_m, input.wall_tris_m);
    let bucket_vec: Vec<TileBucket> = buckets.into_iter().collect();
    let planned: Vec<(AdaptiveTilePlan, Vec<f32>)> = bucket_vec
        .into_par_iter()
        .map(|((tx, ty), tris)| plan_adaptive_tile(tx, ty, tris, input, &corridor))
        .collect();
    let borders = TileBorderMap::from_plans(&planned);

    planned
        .into_par_iter()
        .map(|(plan, base_z)| emit_adaptive_tile(plan, &base_z, input, &borders))
        .collect()
}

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
    bake_terrain_tiles_with_conformer(positions_m, triangles, tri_layers, shift_m, None)
}

/// Same as [`bake_terrain_tiles`] while skipping triangles that slice vertically through a
/// tunnel bore on `conformer`.
pub fn bake_terrain_tiles_with_conformer(
    positions_m: &[[f32; 3]],
    triangles: &[[u32; 3]],
    tri_layers: &[u8],
    shift_m: [f32; 3],
    conformer: Option<&RoadShoulderConformer>,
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
        if conformer.is_some_and(|sc| sc.tri_pierces_tunnel_bore(p0, p1, p2)) {
            continue;
        }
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
            let mut remap = HashMap::<u32, u32>::new();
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
                // UE5 is left-handed CW: after Y-negation (det = -1), unswapped WRCG indices
                // [0, 1, 2] already yield CW front-facing upward triangles (cross.z < 0),
                // while (c - a) x (b - a) computes the upward +Z vertex normal.
                let a = Vec3::from_array(local_pos[local_tri[0] as usize]);
                let b = Vec3::from_array(local_pos[local_tri[1] as usize]);
                let c = Vec3::from_array(local_pos[local_tri[2] as usize]);
                let fnrm = (c - a).cross(b - a);
                accum_norm[local_tri[0] as usize] += fnrm;
                accum_norm[local_tri[1] as usize] += fnrm;
                accum_norm[local_tri[2] as usize] += fnrm;
                indices.push(local_tri[0]);
                indices.push(local_tri[1]);
                indices.push(local_tri[2]);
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

/// Cool-harmonize snow diffuse textures toward Sweden's sky-snow hue (`SNOW_TINT_RGB`) while
/// matching `SNOW_TARGET_SRGB_MEAN` (`0.86`) so `.PRM` snowbanks blend cleanly against cool cyan
/// `RoadSimple` snow roads and `PWS` macro terrain without turning warm pinkish-grey.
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
        let nr = ((lum + (r - lum) * SNOW_CHROMA) * SNOW_TINT_RGB[0] * gain).clamp(0.0, 1.0);
        let ng = ((lum + (g - lum) * SNOW_CHROMA) * SNOW_TINT_RGB[1] * gain).clamp(0.0, 1.0);
        let nb = ((lum + (b - lum) * SNOW_CHROMA) * SNOW_TINT_RGB[2] * gain).clamp(0.0, 1.0);
        px[0] = (nr * 255.0).round() as u8;
        px[1] = (ng * 255.0).round() as u8;
        px[2] = (nb * 255.0).round() as u8;
    });
}

#[inline]
pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub(crate) fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn hash_i32_unit(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x27D4_EB2D) ^ (y as u32).wrapping_mul(0x1656_67B1) ^ seed;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

/// Encode a tangent-space `RGBA8` normal image (`[Nx, Ny, Nz, 255]`) into a complete inline
/// `PF_BC5` (`TC_Normalmap`, `srgb = false`) mip chain down to `1x1`.
pub fn build_bc5_normal_mip_chain(
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<Texture2DMip>> {
    let pixels = (width as usize) * (height as usize);
    anyhow::ensure!(
        width >= 1 && height >= 1 && rgba.len() >= pixels * 4,
        "invalid RGBA8 normal buffer for {width}x{height} BC5 mip chain"
    );
    let mut cur_rg = Vec::with_capacity(pixels * 2);
    for px in rgba[..pixels * 4].as_chunks::<4>().0 {
        cur_rg.push(px[0]);
        cur_rg.push(px[1]);
    }
    Ok(encode_rg8_mip_chain_to_bc5(cur_rg, width, height))
}

fn encode_rg8_mip_chain_to_bc5(mut cur_rg: Vec<u8>, width: u32, height: u32) -> Vec<Texture2DMip> {
    let mut mips = Vec::new();
    let mut cur_w = width;
    let mut cur_h = height;
    loop {
        let bc5 = encode_rg8_to_bc5(&cur_rg, cur_w, cur_h);
        mips.push(Texture2DMip {
            size_x: cur_w as i32,
            size_y: cur_h as i32,
            size_z: 1,
            data: bc5,
            storage: MipStorage::Inline,
        });
        if cur_w == 1 && cur_h == 1 {
            break;
        }
        let (nw, nh, next_rg) = downsample_rg8_box_2x(cur_w, cur_h, &cur_rg);
        cur_w = nw;
        cur_h = nh;
        cur_rg = next_rg;
    }
    mips
}

/// Synthesize a crisp seamless tileable procedural pebble/earth tangent-space detail normal map
/// encoded as an inline `PF_BC5` (`TC_Normalmap`, `srgb = false`) mip chain for `M_Simple`'s
/// `Simple_Normal_Texture_Detail` slot.
pub fn synthesize_gravel_detail_normal_bc5(dim: u32) -> Result<Vec<Texture2DMip>> {
    anyhow::ensure!(
        dim >= 4 && dim.is_power_of_two(),
        "detail normal dimension must be a power of two >= 4, got {dim}"
    );
    let n = dim as usize;
    let mut height = vec![0.0f32; n * n];
    // Seamless multi-octave periodic value noise (4..128 cycles per tile for crisp close-up gravel).
    let octaves: [(usize, f32, u32); 6] = [
        (4, 0.24, 0x1111_2223),
        (8, 0.24, 0x3333_4445),
        (16, 0.22, 0x5555_6667),
        (32, 0.16, 0x7777_8889),
        (64, 0.10, 0x9999_AAAB),
        (128, 0.06, 0xBBBB_CCCD),
    ];
    for y in 0..n {
        let v = y as f32 / n as f32;
        for x in 0..n {
            let u = x as f32 / n as f32;
            let mut h_val = 0.0f32;
            for &(freq, amp, seed) in &octaves {
                h_val += periodic_value_noise(u, v, freq, seed) * amp;
            }
            height[y * n + x] = h_val;
        }
    }

    // Sobel-style periodic tangent-space normal `(nx, ny)` in `[0..255]` (`128` = flat).
    let mut rg = vec![128u8; n * n * 2];
    let strength = 9.5f32;
    for y in 0..n {
        let ym = (y + n - 1) % n;
        let yp = (y + 1) % n;
        for x in 0..n {
            let xm = (x + n - 1) % n;
            let xp = (x + 1) % n;
            let dx = (height[y * n + xp] - height[y * n + xm]) * strength;
            let dy = (height[yp * n + x] - height[ym * n + x]) * strength;
            let nrm = Vec3::new(-dx, -dy, 1.0).normalize_or(Vec3::Z);
            let idx = (y * n + x) * 2;
            rg[idx] = ((nrm.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            rg[idx + 1] = ((nrm.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }

    Ok(encode_rg8_mip_chain_to_bc5(rg, dim, dim))
}

/// Repeatedly halve a tangent-space normal `RGBA8` image with a 2x2 vector average and
/// re-normalization until `width <= max_dim` and `height <= max_dim`.
///
/// Zero-cost no-op when both dimensions are already `<= max_dim` (preserving native `2048^2`
/// WRCG normal maps verbatim without blurring).
#[must_use]
pub fn downsample_normal_rgba8_to_max_dim(
    mut rgba: Vec<u8>,
    mut width: u32,
    mut height: u32,
    max_dim: u32,
) -> (u32, u32, Vec<u8>) {
    let cap = max_dim.max(1);
    while width > cap || height > cap {
        let (nw, nh, next) = downsample_normal_rgba8_box_2x(width, height, &rgba);
        width = nw;
        height = nh;
        rgba = next;
    }
    (width, height, rgba)
}

fn downsample_normal_rgba8_box_2x(w: u32, h: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let sw = w as usize;
    let sh = h as usize;
    let dnw = nw as usize;
    let mut dst = vec![0u8; dnw * (nh as usize) * 4];
    for y in 0..nh as usize {
        let sy0 = (y * 2).min(sh - 1);
        let sy1 = (y * 2 + 1).min(sh - 1);
        for x in 0..dnw {
            let sx0 = (x * 2).min(sw - 1);
            let sx1 = (x * 2 + 1).min(sw - 1);
            let mut sum = Vec3::ZERO;
            for (sy, sx) in [(sy0, sx0), (sy0, sx1), (sy1, sx0), (sy1, sx1)] {
                let o = (sy * sw + sx) * 4;
                let nx = (f32::from(src[o]) / 255.0) * 2.0 - 1.0;
                let ny = (f32::from(src[o + 1]) / 255.0) * 2.0 - 1.0;
                let nz_raw = (f32::from(src[o + 2]) / 255.0) * 2.0 - 1.0;
                let nz = if nz_raw.abs() > 1e-4 {
                    nz_raw
                } else {
                    (1.0 - nx * nx - ny * ny).max(0.0).sqrt()
                };
                sum += Vec3::new(nx, ny, nz);
            }
            let n = sum.normalize_or(Vec3::Z);
            let d = (y * dnw + x) * 4;
            dst[d] = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[d + 1] = ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[d + 2] = ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[d + 3] = 255;
        }
    }
    (nw, nh, dst)
}

fn periodic_value_noise(u: f32, v: f32, freq: usize, seed: u32) -> f32 {
    let fx = u * freq as f32;
    let fy = v * freq as f32;
    let x0 = (fx.floor() as usize) % freq;
    let y0 = (fy.floor() as usize) % freq;
    let x1 = (x0 + 1) % freq;
    let y1 = (y0 + 1) % freq;
    let tx = fx - fx.floor();
    let ty = fy - fy.floor();
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);
    let v00 = hash_i32_unit(x0 as i32, y0 as i32, seed);
    let v10 = hash_i32_unit(x1 as i32, y0 as i32, seed);
    let v01 = hash_i32_unit(x0 as i32, y1 as i32, seed);
    let v11 = hash_i32_unit(x1 as i32, y1 as i32, seed);
    let top = v00 + (v10 - v00) * sx;
    let bot = v01 + (v11 - v01) * sx;
    top + (bot - top) * sy
}

fn downsample_rg8_box_2x(w: u32, h: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let sw = w as usize;
    let sh = h as usize;
    let dnw = nw as usize;
    let mut dst = vec![128u8; dnw * (nh as usize) * 2];
    for y in 0..nh as usize {
        let sy0 = (y * 2).min(sh - 1);
        let sy1 = (y * 2 + 1).min(sh - 1);
        for x in 0..dnw {
            let sx0 = (x * 2).min(sw - 1);
            let sx1 = (x * 2 + 1).min(sw - 1);
            let d = (y * dnw + x) * 2;
            for c in 0..2 {
                let sum = u32::from(src[(sy0 * sw + sx0) * 2 + c])
                    + u32::from(src[(sy0 * sw + sx1) * 2 + c])
                    + u32::from(src[(sy1 * sw + sx0) * 2 + c])
                    + u32::from(src[(sy1 * sw + sx1) * 2 + c]);
                dst[d + c] = ((sum + 2) / 4) as u8;
            }
        }
    }
    (nw, nh, dst)
}

fn encode_rg8_to_bc5(rg: &[u8], w: u32, h: u32) -> Vec<u8> {
    let bw = (w as usize).div_ceil(4);
    let bh = (h as usize).div_ceil(4);
    let sw = w as usize;
    let sh = h as usize;
    let mut out = Vec::with_capacity(bw * bh * 16);
    for by in 0..bh {
        for bx in 0..bw {
            let mut r_vals = [128u8; 16];
            let mut g_vals = [128u8; 16];
            for ly in 0..4 {
                let py = (by * 4 + ly).min(sh - 1);
                for lx in 0..4 {
                    let px = (bx * 4 + lx).min(sw - 1);
                    let o = (py * sw + px) * 2;
                    r_vals[ly * 4 + lx] = rg[o];
                    g_vals[ly * 4 + lx] = rg[o + 1];
                }
            }
            out.extend_from_slice(&encode_bc4_block(&r_vals));
            out.extend_from_slice(&encode_bc4_block(&g_vals));
        }
    }
    out
}

pub(crate) fn encode_bc4_block(vals: &[u8; 16]) -> [u8; 8] {
    const Q_TO_BC4_IDX: [u64; 8] = [1, 7, 6, 5, 4, 3, 2, 0];
    let mut min_v = 255u8;
    let mut max_v = 0u8;
    for &v in vals {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    if min_v == max_v {
        return [max_v, min_v, 0, 0, 0, 0, 0, 0];
    }
    // 8-level interpolation mode (`a0 > a1`): direct exact integer rounding quantization.
    // Verified exhaustively across all 32,640 `(a1, a0)` pairs and byte values to match the
    // 8-entry brute-force palette search with 0 error difference.
    let a0 = max_v;
    let a1 = min_v;
    let span = i32::from(a0 - a1);
    let half_span = span >> 1;
    let mut bits = 0u64;
    for (i, &v) in vals.iter().enumerate() {
        let q = ((i32::from(v - a1) * 7 + half_span) / span) as usize;
        bits |= Q_TO_BC4_IDX[q] << (i * 3);
    }
    let b = bits.to_le_bytes();
    [a0, a1, b[0], b[1], b[2], b[3], b[4], b[5]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_terrain_tiles_produces_ue5_cw_winding_and_upward_normals() {
        // Right-handed Z-up WRCG quad facing +Z (CCW when viewed from +Z).
        let positions_m = [
            [0.0f32, 0.0, 10.0],
            [10.0, 0.0, 10.0],
            [10.0, 10.0, 10.0],
            [0.0, 10.0, 10.0],
        ];
        let triangles = [[0u32, 1, 2], [0, 2, 3]];
        let tri_layers = [0u8, 0u8];

        let tiles = bake_terrain_tiles(&positions_m, &triangles, &tri_layers, [0.0, 0.0, 0.0]);
        assert_eq!(tiles.len(), 1);
        let tile = &tiles[0];
        assert_eq!(tile.indices.len(), 6);

        for tri in tile.indices.as_chunks::<3>().0 {
            let p0 = Vec3::from_array(tile.positions_cm[tri[0] as usize]);
            let p1 = Vec3::from_array(tile.positions_cm[tri[1] as usize]);
            let p2 = Vec3::from_array(tile.positions_cm[tri[2] as usize]);
            let cross = (p1 - p0).cross(p2 - p0);
            assert!(
                cross.z < 0.0,
                "UE5 left-handed CW upward triangle must have cross.z < 0, got {}",
                cross.z
            );
        }

        for n in &tile.normals {
            assert!(
                n[2] > 0.99,
                "terrain vertex normal must point +Z, got {n:?}"
            );
        }
    }

    #[test]
    fn conform_terrain_to_roads_conforms_flush_smooths_shoulder_and_lifts_skirt_dips() {
        // Flat road quad at z = 10.0 covering x in [0, 10], y in [0, 6].
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [10.0, 0.0, 10.0], [10.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [10.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let mut terrain_pos = vec![
            // 0: Inside road poking +0.15 m above asphalt -> conformed FLUSH to 10.0.
            [5.0f32, 3.0, 10.15],
            // 1: Shoulder 1.25 m outside road edge poking slightly above road -> smoothstep midpoint 10.05.
            [5.0, 7.25, 10.10],
            // 2: Skirt dip 0.25 m outside road edge at z = 9.60 -> lifted gently toward 10.0.
            [5.0, 6.25, 9.60],
            // 3: Far terrain 10 m away -> untouched.
            [5.0, 16.0, 12.50],
        ];

        let changed = conform_terrain_to_roads(&mut terrain_pos, &road_tris);
        assert_eq!(changed, 3);
        assert!((terrain_pos[0][2] - 10.0).abs() < 1e-5);
        assert!(
            (terrain_pos[1][2] - 10.05).abs() < 1e-5,
            "1.25 m midpoint on 2.5 m shoulder must smoothstep +0.10 m rise to 10.05, got {}",
            terrain_pos[1][2]
        );
        assert!(terrain_pos[2][2] > 9.90 && terrain_pos[2][2] <= 10.0);
        assert!((terrain_pos[3][2] - 12.50).abs() < 1e-6);

        // Verify RoadShoulderConformer grounds roadside boards on the shoulder while leaving
        // on-road chicanes and overhead signs untouched.
        let sc = RoadShoulderConformer::build(&road_tris);
        // Roadside sponsor board on a +10 cm verge at y=7.25 -> follows exact terrain drop!
        let board_dz = sc.shoulder_prop_dz_m(5.0, 7.25, 10.10);
        assert!(
            ((10.10 + board_dz) - terrain_pos[1][2]).abs() < 1e-5,
            "roadside board must follow exact shoulder conform dz, got {board_dz}"
        );
        // Prop ON the road (y=3.0) -> 0.0 (stays flush on asphalt).
        assert_eq!(sc.shoulder_prop_dz_m(5.0, 3.0, 10.0), 0.0);
        // Overhead sign +3.0 m above shoulder -> 0.0 (never pulled down).
        assert_eq!(sc.shoulder_prop_dz_m(5.0, 7.25, 13.0), 0.0);
    }

    #[test]
    fn conform_terrain_is_flush_inside_road_and_lifts_verge_dip() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [10.0, 0.0, 10.0], [10.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [10.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let mut terrain_pos = vec![
            // Inside road -> flush at exactly z_road (0.0 cm offset vs BakedData collision).
            [5.0f32, 3.0, 10.05],
            // 3 cm dip 0.30 m outside the road edge -> lifted cleanly toward edge_z.
            [5.0, 6.30, 9.97],
            // Same 3 cm dip exactly at the 2.5 m fixed lift boundary -> feather weight is zero (no step).
            [5.0, 8.50, 9.97],
        ];
        let changed = conform_terrain_to_roads(&mut terrain_pos, &road_tris);
        assert_eq!(changed, 2);
        assert!(
            (terrain_pos[0][2] - 10.0).abs() < 1e-5,
            "inside-road terrain must conform flush to z_road (10.0), got {}",
            terrain_pos[0][2]
        );
        let lifted = terrain_pos[1][2];
        assert!(
            lifted > 9.99 && lifted <= 10.0 + 1e-5,
            "3 cm dip at 0.30 m must lift smoothly toward edge_z (10.0), got {lifted}"
        );
        assert!(
            (lifted - 9.97) > 0.019,
            "3 cm dip must lift substantially, got delta {}",
            lifted - 9.97
        );
        assert!(
            (terrain_pos[2][2] - 9.97).abs() < 1e-5,
            "2.5 m fixed lift feather must reach zero at 2.5 m with no step, got {}",
            terrain_pos[2][2]
        );
    }

    #[test]
    fn conform_terrain_feathers_steep_canyon_wall_smoothly_without_cliff_spike() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [10.0, 0.0, 10.0], [10.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [10.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        // Steep +5.0 m canyon wall rising right beside the y = 6.0 road edge (d = 0.0..3.0 m).
        let distances = [0.0f32, 0.5, 1.0, 1.25, 1.5, 2.0, 2.25, 2.5, 3.0];
        let mut wall_pos: Vec<[f32; 3]> = distances.iter().map(|&d| [5.0, 6.0 + d, 15.0]).collect();

        conform_terrain_to_roads(&mut wall_pos, &road_tris);

        // Flush at road edge (d = 0) and exact original cliff height at/beyond 2.5 m.
        assert!((wall_pos[0][2] - 10.0).abs() < 1e-5, "d=0 must be flush");
        assert!((wall_pos[3][2] - 12.5).abs() < 1e-5, "d=1.25 midpoint");
        assert!((wall_pos[7][2] - 15.0).abs() < 1e-5, "d=2.5 reaches cliff");
        assert!((wall_pos[8][2] - 15.0).abs() < 1e-5, "d=3.0 untouched");

        // Strictly monotonic rise over 0..2.5 m with no sudden +5 m jump at 2.5 m.
        for w in wall_pos[..8].windows(2) {
            let dz = w[1][2] - w[0][2];
            assert!(
                dz > 0.0 && dz < 1.8,
                "expected smooth monotonic rise without vertical spike, step {dz:.3} m ({w:?})"
            );
        }
        let edge_step_at_2_5 = wall_pos[7][2] - wall_pos[6][2];
        assert!(
            edge_step_at_2_5 < 0.25,
            "last 0.25 m before 2.5 m must taper smoothly (not a +5 m step), got {edge_step_at_2_5:.3} m"
        );
    }

    #[test]
    fn prm_junction_conformer_tucks_overlapping_secondary_end_smoothly_without_touching_overpasses()
    {
        let primary = vec![
            ([0.0f32, 0.0, 10.0], [10.0, 0.0, 10.0], [10.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [10.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let secondary = vec![
            ([8.0f32, 0.0, 10.05], [18.0, 0.0, 10.05], [18.0, 6.0, 10.05]),
            ([8.0, 0.0, 10.05], [18.0, 6.0, 10.05], [8.0, 6.0, 10.05]),
        ];
        // Asset 0 = secondary (OFF_ROAD), Asset 1 = primary (ROAD) -> Asset 1 outranks Asset 0!
        let conf = PrmJunctionConformer::build(&[(false, secondary), (true, primary)]);

        // Primary slab vertex stays 100% untouched.
        assert_eq!(conf.conform_point(1, [9.0, 3.0, 10.0]), [9.0, 3.0, 10.0]);
        // Secondary vertex overlapping inside primary (+5 cm above!) tucks cleanly -0.8 cm below.
        let tucked = conf.conform_point(0, [9.0, 3.0, 10.05]);
        assert!((tucked[2] - 9.992).abs() < 1e-4, "got {tucked:?}");
        // Secondary vertex 1.0 m past edge (halfway across 2.0 m smoothstep) blends smoothly.
        let mid = conf.conform_point(0, [11.0, 3.0, 10.05]);
        assert!(mid[2] > 9.995 && mid[2] < 10.045, "got {mid:?}");
        // Secondary vertex 5.0 m away stays untouched.
        assert_eq!(
            conf.conform_point(0, [15.0, 3.0, 10.05]),
            [15.0, 3.0, 10.05]
        );
        // Overpass 4.0 m above primary (> 0.80 m dz cap) stays untouched.
        assert_eq!(conf.conform_point(0, [5.0, 3.0, 14.0]), [5.0, 3.0, 14.0]);
    }

    #[test]
    fn junction_conformer_ramps_higher_priority_open_end_down_to_eliminate_step_lip() {
        // Primary (rank 0) has a 0.50 m end band (x=9.5..10.0) and interior (x=0..9.5) at z=10.12,
        // overlapping secondary (rank 1) at z=10.00 across x=8..18 (12 cm floating lip before fix).
        let primary = vec![
            ([0.0f32, 0.0, 10.12], [9.0, 0.0, 10.12], [9.0, 6.0, 10.12]),
            ([0.0, 0.0, 10.12], [9.0, 6.0, 10.12], [0.0, 6.0, 10.12]),
            ([9.0, 0.0, 10.12], [10.0, 0.0, 10.12], [10.0, 6.0, 10.12]),
            ([9.0, 0.0, 10.12], [10.0, 6.0, 10.12], [9.0, 6.0, 10.12]),
        ];
        let secondary = vec![
            ([8.0f32, 0.0, 10.0], [18.0, 0.0, 10.0], [18.0, 6.0, 10.0]),
            ([8.0, 0.0, 10.0], [18.0, 6.0, 10.0], [8.0, 6.0, 10.0]),
        ];
        // Asset 0 = secondary (rank 1), Asset 1 = primary (rank 0).
        let conf = PrmJunctionConformer::build(&[(false, secondary), (true, primary)]);

        // Primary's open terminating edge ramps smoothly down to lower_z + 0.004 m (zero step lip).
        let pri_end = conf.conform_point(1, [10.0, 3.0, 10.12]);
        assert!((pri_end[2] - 10.004).abs() < 1e-4, "got {pri_end:?}");
        // Halfway across the 0.50 m ramp stays smoothly midway between 10.004 and 10.12.
        let pri_mid = conf.conform_point(1, [9.75, 3.0, 10.12]);
        assert!((pri_mid[2] - 10.062).abs() < 1e-3, "got {pri_mid:?}");
        // Farther than 0.50 m behind open end (centerline y=3.0) stays untouched.
        assert_eq!(conf.conform_point(1, [9.0, 3.0, 10.12]), [9.0, 3.0, 10.12]);
        // Secondary vertex at primary's open edge welds flush to primary's lowered edge.
        let sec_seam = conf.conform_point(0, [10.0, 3.0, 10.0]);
        assert!(
            (sec_seam[2] - pri_end[2]).abs() < 1e-4,
            "seam gap: pri={pri_end:?} sec={sec_seam:?}"
        );
        // Wider 0.50 m step (jp_03) conforms cleanly under 0.80 m cap, while 0.90 m still skips.
        let high_pri = vec![
            ([0.0f32, 0.0, 10.50], [10.0, 0.0, 10.50], [10.0, 6.0, 10.50]),
            ([0.0, 0.0, 10.50], [10.0, 6.0, 10.50], [0.0, 6.0, 10.50]),
        ];
        let low_sec = vec![
            ([8.0f32, 0.0, 10.0], [18.0, 0.0, 10.0], [18.0, 6.0, 10.0]),
            ([8.0, 0.0, 10.0], [18.0, 6.0, 10.0], [8.0, 6.0, 10.0]),
        ];
        let wide_conf = PrmJunctionConformer::build(&[(false, low_sec), (true, high_pri)]);
        assert!((wide_conf.conform_point(1, [10.0, 3.0, 10.50])[2] - 10.004).abs() < 1e-4);
        assert_eq!(
            wide_conf.conform_point(1, [10.0, 3.0, 10.90]),
            [10.0, 3.0, 10.90]
        );
    }

    #[test]
    fn junction_conformer_handles_50cm_and_same_priority_intra_asset_overlaps() {
        // Reproduces jp_03: two vertically separated slabs inside the same `.PRM` overlapping with
        // dz = 0.5003 m (> old 0.45 m cap, same priority & same asset_idx).
        let intra_asset = vec![
            // Lower slab (main road) at z = 473.799
            (
                [8.0f32, 0.0, 473.799],
                [18.0, 0.0, 473.799],
                [18.0, 6.0, 473.799],
            ),
            (
                [8.0, 0.0, 473.799],
                [18.0, 6.0, 473.799],
                [8.0, 6.0, 473.799],
            ),
            // Upper slab (van ramp) overlapping x in [8, 10] at z = 474.2993
            (
                [0.0, 0.0, 474.2993],
                [10.0, 0.0, 474.2993],
                [10.0, 6.0, 474.2993],
            ),
            (
                [0.0, 0.0, 474.2993],
                [10.0, 6.0, 474.2993],
                [0.0, 6.0, 474.2993],
            ),
        ];
        let conf = PrmJunctionConformer::build_with_priorities(&[(true, intra_asset)], &[0]);
        // Upper open overlapping edge ramps smoothly down onto lower_z + 0.004 m.
        let upper_edge = conf.conform_point(0, [10.0, 3.0, 474.2993]);
        assert!(
            (upper_edge[2] - 473.803).abs() < 1e-3,
            "jp_03 upper edge must ramp down onto lower slab, got {upper_edge:?}"
        );
        // Lower slab stays at its true elevation (never bumped up +50 cm into a mound).
        let lower_pt = conf.conform_point(0, [9.0, 3.0, 473.799]);
        assert!((lower_pt[2] - 473.799).abs() < 1e-4, "got {lower_pt:?}");
        // Same-asset distinct-Z triangles sharing identical XY edge coords stay distinct open edges.
        let stacked = vec![
            ([0.0f32, 0.0, 10.0], [5.0, 0.0, 10.0], [5.0, 4.0, 10.0]),
            ([0.0, 0.0, 10.50], [5.0, 0.0, 10.50], [5.0, 4.0, 10.50]),
        ];
        let stacked_conf = PrmJunctionConformer::build_with_priorities(&[(true, stacked)], &[0]);
        let stacked_edge = stacked_conf.conform_point(0, [2.5, 0.0, 10.50]);
        assert!(
            (stacked_edge[2] - 10.004).abs() < 1e-3,
            "Z-aware edge key must keep stacked edges open, got {stacked_edge:?}"
        );
    }

    #[test]
    fn junction_conformer_stitches_non_overlapping_open_edge_steps_to_midpoint() {
        // Reproduces jp_08 non-overlapping open-edge steps inside one `.PRM`:
        // (1) dz = 0.19 m / dxy = 0.685 m, (2) dz = 0.08 m / dxy = 0.332 m.
        let mesh = vec![
            // Patch A: x in [0, 10], z = 502.13
            (
                [0.0f32, 0.0, 502.13],
                [10.0, 0.0, 502.13],
                [10.0, 6.0, 502.13],
            ),
            ([0.0, 0.0, 502.13], [10.0, 6.0, 502.13], [0.0, 6.0, 502.13]),
            // Patch B: x in [10.685, 16.0], z = 502.32 (dxy = 0.685, dz = 0.19)
            (
                [10.685, 0.0, 502.32],
                [16.0, 0.0, 502.32],
                [16.0, 6.0, 502.32],
            ),
            (
                [10.685, 0.0, 502.32],
                [16.0, 6.0, 502.32],
                [10.685, 6.0, 502.32],
            ),
            // Patch C: x in [16.332, 24.0], z = 502.24 (dxy = 0.332, dz = 0.08)
            (
                [16.332, 0.0, 502.24],
                [24.0, 0.0, 502.24],
                [24.0, 6.0, 502.24],
            ),
            (
                [16.332, 0.0, 502.24],
                [24.0, 6.0, 502.24],
                [16.332, 6.0, 502.24],
            ),
            // Patch D: separated by dz = 0.90 m (> 0.70 m stitch cap) -> must stay untouched.
            (
                [24.40, 0.0, 503.14],
                [30.0, 0.0, 503.14],
                [30.0, 6.0, 503.14],
            ),
        ];
        let conf = PrmJunctionConformer::build_with_priorities(&[(true, mesh)], &[0]);
        let a_edge = conf.conform_point(0, [10.0, 3.0, 502.13]);
        let b_left = conf.conform_point(0, [10.685, 3.0, 502.32]);
        assert!(
            (a_edge[2] - 502.225).abs() < 1e-3 && (b_left[2] - 502.225).abs() < 1e-3,
            "19 cm / 68.5 cm gap must stitch to midpoint 502.225: a={a_edge:?} b={b_left:?}"
        );
        // Smoothstep midpoint at 0.50 m inside Patch A.
        let a_mid = conf.conform_point(0, [9.5, 3.0, 502.13]);
        assert!((a_mid[2] - 502.1775).abs() < 1e-3, "got {a_mid:?}");
        // Beyond 1.0 m ramp stays untouched.
        let a_far = conf.conform_point(0, [8.9, 3.0, 502.13]);
        assert!((a_far[2] - 502.13).abs() < 1e-4, "got {a_far:?}");
        // Second jp_08 step: 8 cm / 33.2 cm stitches to midpoint 502.28.
        let b_right = conf.conform_point(0, [16.0, 3.0, 502.32]);
        let c_left = conf.conform_point(0, [16.332, 3.0, 502.24]);
        assert!(
            (b_right[2] - 502.28).abs() < 1e-3 && (c_left[2] - 502.28).abs() < 1e-3,
            "8 cm / 33.2 cm gap must stitch to midpoint 502.28: b={b_right:?} c={c_left:?}"
        );
        // 0.90 m step (> 0.70 m cap) stays untouched.
        let d_left = conf.conform_point(0, [24.40, 3.0, 503.14]);
        assert!((d_left[2] - 503.14).abs() < 1e-4, "got {d_left:?}");
    }

    #[test]
    fn junction_conformer_stitches_same_patch_u_ramp_and_skips_narrow_strip_and_bridges() {
        // Single connected U-ramp (all triangles share one patch_id):
        // End A (x in [0, 4], y = 0.0, z = 10.00) wraps around y = -10 and x = 10 back to
        // End B (x in [0, 6], y = 0.60, z = 10.25), facing across a 0.60 m XY gap with a 25 cm step
        // and boundary-chain length >> 2.0 m.
        let u_ramp = vec![
            // Leg A: x in [0, 6], y in [-6, 0], z = 10.00
            ([0.0f32, 0.0, 10.0], [0.0, -6.0, 10.0], [6.0, -6.0, 10.0]),
            ([0.0, 0.0, 10.0], [6.0, -6.0, 10.0], [6.0, 0.0, 10.0]),
            // Bottom turnaround fan connecting (0,-6)-(6,-6) continuously to (8,-6)-(12,-6)
            ([0.0, -6.0, 10.0], [0.0, -10.0, 10.0], [6.0, -6.0, 10.0]),
            ([6.0, -6.0, 10.0], [0.0, -10.0, 10.0], [12.0, -10.0, 10.25]),
            ([6.0, -6.0, 10.0], [12.0, -10.0, 10.25], [8.0, -6.0, 10.25]),
            (
                [8.0, -6.0, 10.25],
                [12.0, -10.0, 10.25],
                [12.0, -6.0, 10.25],
            ),
            // Outer right return: x in [8, 12], y in [-6, 6], z = 10.25
            ([8.0, -6.0, 10.25], [12.0, -6.0, 10.25], [12.0, 6.0, 10.25]),
            ([8.0, -6.0, 10.25], [12.0, 6.0, 10.25], [8.0, 6.0, 10.25]),
            // Top return bridge: x in [6, 8], y in [0.60, 6.0], z = 10.25
            ([6.0, 6.0, 10.25], [8.0, 6.0, 10.25], [8.0, 0.60, 10.25]),
            ([6.0, 6.0, 10.25], [8.0, 0.60, 10.25], [6.0, 0.60, 10.25]),
            // End B facing Leg A symmetrically across x in [0, 6] at y = 0.60 (chain len >> 2 m)
            ([0.0, 6.0, 10.25], [6.0, 6.0, 10.25], [6.0, 0.60, 10.25]),
            ([0.0, 6.0, 10.25], [6.0, 0.60, 10.25], [0.0, 0.60, 10.25]),
            // Narrow 0.80 m wide curb strip with 5% cross-slope (same patch: opposite edges must
            // NOT stitch across the strip interior even though dxy = 0.80 <= 1.10 and dz = 0.04).
            ([20.0, 0.0, 10.0], [20.8, 0.0, 10.04], [20.8, 6.0, 10.04]),
            ([20.0, 0.0, 10.0], [20.8, 6.0, 10.04], [20.0, 6.0, 10.0]),
            // Asymmetric T-gap across two patches: short edge (x=[30,32], y=0, z=10.0) faces
            // long edge (x=[26,36], y=0.95, z=10.32 -> dxy=0.95 <= 1.10, dz=0.32 <= 0.70).
            ([30.0, -4.0, 10.0], [32.0, -4.0, 10.0], [32.0, 0.0, 10.0]),
            ([30.0, -4.0, 10.0], [32.0, 0.0, 10.0], [30.0, 0.0, 10.0]),
            ([26.0, 0.95, 10.32], [36.0, 0.95, 10.32], [36.0, 5.0, 10.32]),
            ([26.0, 0.95, 10.32], [36.0, 5.0, 10.32], [26.0, 5.0, 10.32]),
        ];

        let conf = PrmJunctionConformer::build_with_priorities(&[(true, u_ramp)], &[0]);
        let end_a = conf.conform_point(0, [2.0, 0.0, 10.0]);
        let end_b = conf.conform_point(0, [2.0, 0.60, 10.25]);
        assert!(
            (end_a[2] - 10.125).abs() < 1e-3 && (end_b[2] - 10.125).abs() < 1e-3,
            "same-patch U-ramp 25 cm / 60 cm gap must meet flush at 10.125: a={end_a:?} b={end_b:?}"
        );
        // Narrow curb strip edges must stay undistorted at 10.00 / 10.04.
        assert!((conf.conform_point(0, [20.0, 3.0, 10.0])[2] - 10.0).abs() < 1e-4);
        assert!((conf.conform_point(0, [20.8, 3.0, 10.04])[2] - 10.04).abs() < 1e-4);
        // Asymmetric T-gap (0.95 m XY, 0.32 m Z): unmatched long edge stays at 10.32, so short
        // edge takes the full +0.32 m lift to meet flush with zero residual step.
        let t_short = conf.conform_point(0, [31.0, 0.0, 10.0]);
        let t_long = conf.conform_point(0, [31.0, 0.95, 10.32]);
        assert!(
            (t_short[2] - 10.32).abs() < 1e-3 && (t_long[2] - 10.32).abs() < 1e-3,
            "asymmetric 0.95 m / 0.32 m open-edge gap must close flush at 10.32: short={t_short:?} long={t_long:?}"
        );
    }

    #[test]
    fn synthesize_gravel_detail_normal_bc5_builds_complete_inline_mip_chain() {
        let mips = synthesize_gravel_detail_normal_bc5(64).expect("bc5 detail normal");
        assert_eq!(mips.len(), 7); // 64, 32, 16, 8, 4, 2, 1
        assert_eq!((mips[0].size_x, mips[0].size_y), (64, 64));
        assert_eq!(mips[0].data.len(), 16 * 16 * 16); // 16x16 blocks * 16 bytes
        assert_eq!(mips[6].data.len(), 16); // 1x1 -> 1 BC5 block
        assert!(mips.iter().all(|m| m.storage == MipStorage::Inline));
        // Must contain genuine surface normal variation (not all flat 128).
        let non_flat_blocks = mips[0]
            .data
            .as_chunks::<16>()
            .0
            .iter()
            .filter(|b| b[0] != b[1] || b[8] != b[9])
            .count();
        assert!(
            non_flat_blocks > 200,
            "expected varied pebble detail normal blocks, got {non_flat_blocks}"
        );
    }

    #[test]
    fn build_bc5_normal_mip_chain_encodes_tangent_rg_channels_through_1x1() {
        let dim = 32u32;
        let mut rgba = vec![0u8; (dim as usize) * (dim as usize) * 4];
        for y in 0..dim as usize {
            for x in 0..dim as usize {
                let o = (y * dim as usize + x) * 4;
                rgba[o] = (64 + (x * 4)) as u8;
                rgba[o + 1] = (192 - (y * 4)) as u8;
                rgba[o + 2] = 255;
                rgba[o + 3] = 255;
            }
        }
        let mips = build_bc5_normal_mip_chain(&rgba, dim, dim).expect("bc5 mips");
        assert_eq!(mips.len(), 6); // 32, 16, 8, 4, 2, 1
        assert_eq!((mips[0].size_x, mips[0].size_y), (32, 32));
        assert_eq!(mips[0].data.len(), 8 * 8 * 16);
        assert_eq!((mips[5].size_x, mips[5].size_y), (1, 1));
        assert_eq!(mips[5].data.len(), 16);
        assert!(mips.iter().all(|m| m.storage == MipStorage::Inline));
        // Top mip blocks must carry non-flat RG endpoint spread from the input slope gradient.
        assert!(
            mips[0]
                .data
                .as_chunks::<16>()
                .0
                .iter()
                .all(|b| b[0] != b[1] && b[8] != b[9])
        );
    }

    #[test]
    fn sample_pws_layer_weights_remaps_layer_zero_and_normalizes_top4() {
        use wrcg_formats::terrain_extract::PwsNode;
        let node = PwsNode {
            index: 0,
            level: 5,
            x0_m: 0.0,
            y0_m: 0.0,
            size_m: 128.0,
            offset: 0,
            compressed_size: 1,
        };
        let mut splat = vec![[1u8, 3u8, 128u8]; 68 * 68];
        // Unmapped layer 9 blended with mapped layer 2 at (64, 64): its weight is distributed
        // across the active mapped top-4 slots instead of leaking into a macro channel.
        let sy = 2 + ((1.0 - 64.0f32 / 128.0) * 63.0).round() as usize;
        let sx = 2 + (64.0f32 / 128.0 * 63.0).round() as usize;
        splat[sy * 68 + sx] = [9u8, 2u8, 128u8];
        // Layer 0 blended with layer 2 at (96, 64) -> Layer 0 maps to Gravel_Thin (6).
        let sy0 = 2 + ((1.0 - 64.0f32 / 128.0) * 63.0).round() as usize;
        let sx0 = 2 + (96.0f32 / 128.0 * 63.0).round() as usize;
        splat[sy0 * 68 + sx0] = [0u8, 2u8, 51u8];
        let tiles = vec![PwsSplatTile { node, splat }];
        let top4 = [1u8, 2u8, 3u8, 4u8];

        let w = sample_pws_layer_weights(&tiles, 10.0, 10.0, top4, Some(6));
        assert!((w[0] - 128.0 / 255.0).abs() < 2e-3);
        assert!((w[2] - 127.0 / 255.0).abs() < 2e-3);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        let w_unmapped = sample_pws_layer_weights(&tiles, 64.0, 64.0, top4, Some(6));
        assert!(
            (w_unmapped[1] - 1.0).abs() < 2e-3,
            "unmapped layer weight must redistribute onto active layer 2, got {w_unmapped:?}"
        );
        assert!((w_unmapped.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        // Layer 0 remaps to layer_zero_id (Gravel_Thin = 6) before matching top4_ids.
        let remapped_top4 = [6u8, 2u8, 3u8, 4u8];
        let w_l0 = sample_pws_layer_weights(&tiles, 96.0, 64.0, remapped_top4, Some(6));
        assert!((w_l0[0] - 51.0 / 255.0).abs() < 2e-3);
        assert!((w_l0[1] - 204.0 / 255.0).abs() < 2e-3);
        assert!((w_l0.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        // Cached `[0,0,255]` single-layer pixel (l0 == l1 == 0) becomes full Gravel_Thin weight.
        let tiles_zero = vec![PwsSplatTile {
            node,
            splat: vec![[0u8, 0u8, 255u8]; 68 * 68],
        }];
        let wz = sample_pws_layer_weights(&tiles_zero, 64.0, 64.0, remapped_top4, Some(6));
        assert!((wz[0] - 1.0).abs() < 1e-5);

        // No matching splat tile falls back to slot 0 with total weight 1.0.
        assert_eq!(
            sample_pws_layer_weights(&tiles, 500.0, 500.0, top4, Some(6)),
            [1.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn sample_pws_layer_weights_with_macro_bilinear_and_macro_fallback() {
        use wrcg_formats::terrain_extract::PwsNode;
        let node = PwsNode {
            index: 0,
            level: 5,
            x0_m: 0.0,
            y0_m: 0.0,
            size_m: 128.0,
            offset: 0,
            compressed_size: 1,
        };
        let mut splat = vec![[1u8, 3u8, 128u8]; 68 * 68];
        // Adjacent texels in row sy = 33: sx = 33 is 100% layer 1, sx = 34 is 100% layer 2.
        splat[33 * 68 + 33] = [1u8, 1u8, 255u8];
        splat[33 * 68 + 34] = [2u8, 2u8, 255u8];
        // Texel (sx=10, sy=10) mixes unmapped layer 9 (50%) with mapped layer 2 (50%).
        splat[10 * 68 + 10] = [9u8, 2u8, 128u8];
        // Texel (sx=50, sy=33) mixes Layer 0 (20%) with mapped layer 2 (80%).
        splat[33 * 68 + 50] = [0u8, 2u8, 51u8];
        let tiles = vec![PwsSplatTile { node, splat }];
        let top4 = [1u8, 2u8, 3u8, 4u8];

        // All contributing layers in top4 -> w_macro == 0.0 and exact slot weights.
        let (wm_all, w_all) =
            sample_pws_layer_weights_with_macro(&tiles, 10.0, 10.0, top4, Some(6));
        assert!(wm_all.abs() < 1e-6, "expected w_macro == 0, got {wm_all}");
        assert!((w_all[0] - 128.0 / 255.0).abs() < 2e-3);
        assert!((w_all[2] - 127.0 / 255.0).abs() < 2e-3);
        assert!((wm_all + w_all.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        // Exact midpoint between (sx=33, sy=33) and (sx=34, sy=33) blends 50/50 bilinearly.
        let mid_x = 128.0 * 31.5 / 63.0;
        let mid_y = 128.0 * (1.0 - 31.0 / 63.0);
        let (wm_mid, w_mid) =
            sample_pws_layer_weights_with_macro(&tiles, mid_x, mid_y, top4, Some(6));
        assert!(wm_mid.abs() < 1e-6);
        assert!(
            (w_mid[0] - 0.5).abs() < 1e-3 && (w_mid[1] - 0.5).abs() < 1e-3,
            "expected bilinear 50/50 blend between adjacent texels, got {w_mid:?}"
        );
        assert!((wm_mid + w_mid.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        // Unmapped 5th layer 9 folds proportionally into remaining top-4 layers with w_macro == 0.0.
        let u_x = 128.0 * 8.0 / 63.0;
        let u_y = 128.0 * (1.0 - 8.0 / 63.0);
        let (wm_5th, w_5th) = sample_pws_layer_weights_with_macro(&tiles, u_x, u_y, top4, Some(6));
        assert!(wm_5th.abs() < 1e-6, "expected w_macro == 0, got {wm_5th}");
        assert!(
            (w_5th[1] - 1.0).abs() < 1e-5 && w_5th[0].abs() < 1e-6,
            "expected layer 2 to renorm to 1.0 when layer 9 is unmapped, got {w_5th:?}"
        );
        assert!((w_5th.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        // Layer 0 remaps onto Gravel_Thin (6): inside top4 -> exact slot weight; absent -> renorm to top4.
        let l0_x = 128.0 * 48.0 / 63.0;
        let l0_y = 128.0 * (1.0 - 31.0 / 63.0);
        let (wm_l0_in, w_l0_in) =
            sample_pws_layer_weights_with_macro(&tiles, l0_x, l0_y, [6u8, 2, 3, 4], Some(6));
        assert!(wm_l0_in.abs() < 1e-6);
        assert!((w_l0_in[0] - 51.0 / 255.0).abs() < 2e-3);
        let (wm_l0_out, w_l0_out) =
            sample_pws_layer_weights_with_macro(&tiles, l0_x, l0_y, top4, None);
        assert!(wm_l0_out.abs() < 1e-6);
        assert!((w_l0_out[1] - 1.0).abs() < 1e-5);

        // Uncovered point and all-unmapped point fall back to Material2 (dominant off-road layer)
        // when distinct from Material1, keeping Material1 only when top4_ids[1] == top4_ids[0].
        assert_eq!(
            sample_pws_layer_weights_with_macro(&tiles, 500.0, 500.0, top4, Some(6)),
            (0.0, [0.0, 1.0, 0.0, 0.0])
        );
        assert_eq!(
            sample_pws_layer_weights_with_macro(&tiles, u_x, u_y, [41, 42, 43, 44], None),
            (0.0, [0.0, 1.0, 0.0, 0.0])
        );
        assert_eq!(
            sample_pws_layer_weights_with_macro(&tiles, u_x, u_y, [41, 41, 41, 41], None),
            (0.0, [1.0, 0.0, 0.0, 0.0])
        );
        assert_eq!(
            sample_pws_layer_weights_with_macro(&tiles, 500.0, 500.0, [41, 41, 41, 41], None),
            (0.0, [1.0, 0.0, 0.0, 0.0])
        );
    }

    #[test]
    fn terrain_layer_zero_detection_and_dry_dirt_source_selection() {
        use wrcg_formats::terrain_extract::PwsNode;
        let node = PwsNode {
            index: 0,
            level: 5,
            x0_m: 0.0,
            y0_m: 0.0,
            size_m: 128.0,
            offset: 0,
            compressed_size: 1,
        };
        let no_l0 = vec![PwsSplatTile {
            node,
            splat: vec![[2u8, 2u8, 255u8]; 68 * 68],
        }];
        assert!(!terrain_uses_pws_layer_zero(&no_l0));
        let mut splat = vec![[2u8, 2u8, 255u8]; 68 * 68];
        splat[10] = [0u8, 2u8, 64u8];
        assert!(terrain_uses_pws_layer_zero(&[PwsSplatTile { node, splat }]));

        let layers = vec![
            PlmTerrainLayer {
                index: 1,
                name: "Grass_Dry".into(),
                diffuse_map: Some("GRASS_DRY_01B_DIFF.PTX".into()),
                normal_map: None,
                physics_material: None,
                tint_rgba: [1.0; 4],
                roughness: 0.9,
                specular: 0.5,
            },
            PlmTerrainLayer {
                index: 3,
                name: "Scarp_Soil".into(),
                diffuse_map: Some("GRAVEL_RED_SCARP_01_DIFF.PTX".into()),
                normal_map: None,
                physics_material: None,
                tint_rgba: [1.0; 4],
                roughness: 0.9,
                specular: 0.5,
            },
            PlmTerrainLayer {
                index: 6,
                name: "Gravel_Thin".into(),
                diffuse_map: Some("GRAVEL_THIN_01_DIFF.PTX".into()),
                normal_map: None,
                physics_material: None,
                tint_rgba: [1.0; 4],
                roughness: 0.88,
                specular: 0.5,
            },
            PlmTerrainLayer {
                index: 8,
                name: "Gravel_Pebble".into(),
                diffuse_map: Some("GRAVEL_PEBBLE_01_DIFF.PTX".into()),
                normal_map: None,
                physics_material: None,
                tint_rgba: [1.0; 4],
                roughness: 0.95,
                specular: 0.5,
            },
        ];
        let available: std::collections::BTreeSet<u8> = [1u8, 3, 6, 8].into_iter().collect();
        assert_eq!(select_layer_zero_source_layer(&layers, &available), Some(6));
        let only_grass: std::collections::BTreeSet<u8> = [1u8].into_iter().collect();
        assert_eq!(select_layer_zero_source_layer(&layers, &only_grass), None);
    }

    #[test]
    fn select_tile_top4_layers_maps_pws_layer_zero_to_source_layer() {
        use wrcg_formats::terrain_extract::{PwsNode, PwsSplatTile};
        let node = PwsNode {
            index: 0,
            level: 5,
            x0_m: 0.0,
            y0_m: 0.0,
            size_m: 128.0,
            offset: 0,
            compressed_size: 1,
        };
        let tiles = vec![PwsSplatTile {
            node,
            splat: vec![[0u8, 2u8, 128u8]; 68 * 68],
        }];
        let valid_ids = [1u8, 2, 3, 4, 6, 9];
        let mapped =
            select_tile_top4_layers([0.0, 0.0, 128.0], &tiles, &valid_ids, 1, Some(6), false);
        assert_eq!(
            mapped[0], 6,
            "Layer 0 must remap onto Gravel_Thin before top-4 selection: {mapped:?}"
        );
        assert!(
            mapped.contains(&2),
            "Layer 2 must remain in top-4: {mapped:?}"
        );
        let unmapped =
            select_tile_top4_layers([0.0, 0.0, 128.0], &tiles, &valid_ids, 1, None, false);
        assert!(
            !unmapped.contains(&6),
            "without layer_zero_id, raw Layer 0 must not select Gravel_Thin: {unmapped:?}"
        );

        // Border halo (±4 m): biome strip right across the shared edge x = [128, 132] is picked up
        // by tile [0, 0, 128] so adjacent tiles share edge layers.
        let left_tile = PwsSplatTile {
            node,
            splat: vec![[1u8, 1u8, 255u8]; 68 * 68],
        };
        let mut right_splat = vec![[1u8, 1u8, 255u8]; 68 * 68];
        for sy in 2..66 {
            for sx in 2..6 {
                right_splat[sy * 68 + sx] = [9u8, 9u8, 255u8];
            }
        }
        let right_tile = PwsSplatTile {
            node: PwsNode {
                index: 1,
                x0_m: 128.0,
                ..node
            },
            splat: right_splat,
        };
        let halo_pick = select_tile_top4_layers(
            [0.0, 0.0, 128.0],
            &[left_tile, right_tile],
            &[1, 2, 3, 4, 9],
            1,
            None,
            false,
        );
        assert!(
            halo_pick.contains(&9),
            "±4 m border halo must pick up shared-edge biome layer 9: {halo_pick:?}"
        );
    }

    #[test]
    fn tile_road_proximity_and_asset_route_priority_follow_actual_geometry() {
        let road_strip = [
            ([0.0f32, 60.0, 0.0], [128.0, 60.0, 0.0], [128.0, 66.0, 0.0]),
            ([0.0, 60.0, 0.0], [128.0, 66.0, 0.0], [0.0, 66.0, 0.0]),
        ];
        assert!(tile_touches_road_geometry(
            [0.0, 0.0, 128.0],
            &road_strip,
            0.0
        ));
        assert!(!tile_touches_road_geometry(
            [128.5, 0.0, 128.0],
            &road_strip,
            0.0
        ));
        assert!(tile_touches_road_geometry(
            [128.5, 0.0, 128.0],
            &road_strip,
            0.8
        ));
        assert!(!tile_touches_road_geometry(
            [200.0, 200.0, 128.0],
            &road_strip,
            0.8
        ));

        let slab = [
            ([0.0f32, 0.0, 10.0], [10.0, 0.0, 10.0], [10.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [10.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let route_on_slab: Vec<RoutePoint> = (0..=20)
            .map(|i| RoutePoint {
                s_m: f64::from(i),
                pos: glam::DVec3::new(5.0, f64::from(i) * 0.3, 10.0),
            })
            .collect();
        let (carries, dist) = asset_route_proximity_m(&slab, &route_on_slab);
        assert!(
            carries,
            "route passing over the slab must mark it route-carrying"
        );
        assert_eq!(dist, 0.0);

        let route_beside: Vec<RoutePoint> = (0..=10)
            .map(|i| RoutePoint {
                s_m: f64::from(i),
                pos: glam::DVec3::new(5.0, 8.0 + f64::from(i) * 0.01, 10.0),
            })
            .collect();
        let (carries, dist) = asset_route_proximity_m(&slab, &route_beside);
        assert!(!carries);
        assert!(
            (dist - 2.0).abs() < 0.01,
            "route 2 m beside slab edge must report ~2 m, got {dist}"
        );
    }

    #[test]
    fn junction_conformer_route_priority_can_protect_offroad_apron_from_road_tuck() {
        let apron = vec![
            ([0.0f32, 0.0, 10.0], [10.0, 0.0, 10.0], [10.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [10.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let road = vec![
            ([8.0f32, 0.0, 10.02], [18.0, 0.0, 10.02], [18.0, 6.0, 10.02]),
            ([8.0, 0.0, 10.02], [18.0, 6.0, 10.02], [8.0, 6.0, 10.02]),
        ];
        // Route-prioritized ranks: OFF_ROAD apron carrying the route rank 0 (highest), ROAD rank 1.
        let conf =
            PrmJunctionConformer::build_with_priorities(&[(true, road), (false, apron)], &[1, 0]);
        // Higher-ranked apron stays untouched even though it is named OFF_ROAD_*.
        assert_eq!(conf.conform_point(1, [9.0, 3.0, 10.0]), [9.0, 3.0, 10.0]);
        // Lower-ranked ROAD slab overlapping the apron tucks cleanly below it instead.
        let tucked = conf.conform_point(0, [9.0, 3.0, 10.02]);
        assert!(
            (tucked[2] - 9.992).abs() < 1e-4,
            "route-carrying apron must outrank overlapping off-route road, got {tucked:?}"
        );
    }

    #[test]
    fn distant_horizon_skirt_expands_3km_outside_full_4km_terrain() {
        let terrain = ExtractedTerrain {
            level: "GB_WALESGB".into(),
            pws_path: String::new(),
            origin_xy_m: [-2048.0, -2048.0],
            height_2m_cell_m: 1024.0,
            height_2m_width: 5,
            height_2m_height: 5,
            heights_2m: vec![100.0; 25],
            positions: vec![[-2048.0, -2048.0, 100.0], [2048.0, 2048.0, 100.0]],
            triangles: Vec::new(),
            tri_layers: Vec::new(),
            mesh_window_m: [-2048.0, -2048.0, 4096.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 1,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
        };
        let skirt =
            build_distant_horizon_skirt_tile(&terrain, [0.0, 0.0, 0.0], 1_800.0).expect("skirt");
        let tri_count = skirt.indices.len() / 3;
        assert!(
            tri_count > 3_000,
            "full 4km stage must still get a continuous 3km distant ring, got {tri_count} tris"
        );
        let max_x_m = skirt
            .positions_cm
            .iter()
            .map(|p| p[0].abs() / 100.0)
            .fold(0.0f32, f32::max);
        assert!(
            max_x_m >= 4_900.0,
            "skirt must reach >= 2048 + 3000 m, got {max_x_m}"
        );
    }

    #[test]
    fn horizon_skirt_macro_albedo_maps_uv_to_pws_splat_and_normal_relief() {
        use wrcg_formats::terrain_extract::{PwsNode, PwsSplatTile};

        let dim_h = 65usize;
        let cell_m = 2.0f32; // spans [0.0, 128.0]
        let mut heights = vec![0.0f32; dim_h * dim_h];
        for y in 0..dim_h {
            for x in 0..dim_h {
                let xm = x as f32 * cell_m;
                heights[y * dim_h + x] = (xm * 0.15).sin() * 20.0;
            }
        }
        // West half (x < 64 m) = layer 1 (olive green); East half (x >= 64 m) = layer 2 (rock).
        let mut splat = vec![[1u8, 1u8, 255u8]; 68 * 68];
        for row in 0..68 {
            for col in 34..68 {
                splat[row * 68 + col] = [2u8, 2u8, 255u8];
            }
        }
        let terrain = ExtractedTerrain {
            level: "TEST_SKIRT".to_string(),
            pws_path: String::new(),
            origin_xy_m: [0.0, 0.0],
            height_2m_cell_m: cell_m,
            height_2m_width: dim_h,
            height_2m_height: dim_h,
            heights_2m: heights,
            positions: vec![[0.0, 0.0, 0.0], [128.0, 128.0, 0.0]],
            triangles: Vec::new(),
            tri_layers: Vec::new(),
            mesh_window_m: [0.0, 0.0, 128.0],
            mesh_cell_m: cell_m,
            decoded_tile_count: 1,
            macro_color_tiles: Vec::new(),
            splat_tiles: vec![PwsSplatTile {
                node: PwsNode {
                    index: 0,
                    level: 0,
                    x0_m: 0.0,
                    y0_m: 0.0,
                    size_m: 128.0,
                    offset: 0,
                    compressed_size: 1,
                },
                splat,
            }],
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
        };
        let mut means = BTreeMap::new();
        means.insert(1u8, [0.18, 0.42, 0.14]); // green
        means.insert(2u8, [0.62, 0.44, 0.30]); // terracotta rock

        let uv_bounds = [0.0, 0.0, 128.0];
        let tex_dim = 64u32;
        let rgba = bake_horizon_skirt_albedo_rgba(&terrain, uv_bounds, tex_dim, &means);
        let px_at = |x: usize, y: usize| -> [u8; 3] {
            let i = (y * tex_dim as usize + x) * 4;
            [rgba[i], rgba[i + 1], rgba[i + 2]]
        };
        let west = px_at(8, 32);
        let east = px_at(56, 32);
        assert!(
            west[1] > west[0] + 20,
            "west skirt pixel must stay green from layer 1, got {west:?}"
        );
        assert!(
            east[0] > east[1] + 20,
            "east skirt pixel must stay terracotta from layer 2, got {east:?}"
        );

        // Far-outside corner clamps cleanly to the PWS edges (west/east hue preserved).
        let outer_bounds = horizon_skirt_uv_bounds_m(&terrain, 3_000.0);
        let outer_rgba = bake_horizon_skirt_albedo_rgba(&terrain, outer_bounds, 32, &means);
        let outer_west = [outer_rgba[0], outer_rgba[1], outer_rgba[2]];
        let outer_east_idx = 31 * 4;
        let outer_east = [
            outer_rgba[outer_east_idx],
            outer_rgba[outer_east_idx + 1],
            outer_rgba[outer_east_idx + 2],
        ];
        assert!(
            outer_west[1] > outer_west[0] + 15,
            "clamped far-west UV must match layer 1, got {outer_west:?}"
        );
        assert!(
            outer_east[0] > outer_east[1] + 15,
            "clamped far-east UV must match layer 2, got {outer_east:?}"
        );

        let nrm_rgba = bake_horizon_skirt_normal_rgba(&terrain, uv_bounds, 64);
        let has_relief = nrm_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .any(|p| p[0].abs_diff(128) > 8);
        assert!(
            has_relief,
            "differential heightfield normal must encode non-flat X ridge relief"
        );
        let outer_nrm = bake_horizon_skirt_normal_rgba(&terrain, outer_bounds, 32);
        assert_eq!(
            &outer_nrm[0..4],
            &[128, 128, 255, 255],
            "far outer clamped skirt normal must fade to flat tangent up"
        );
    }

    #[test]
    fn junction_conformer_welds_crossing_boundary_flush_and_tucks_deep_interior() {
        let primary = vec![
            ([0.0f32, 0.0, 10.0], [10.0, 0.0, 10.0], [10.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [10.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let secondary = vec![
            ([8.0f32, 0.0, 10.05], [18.0, 0.0, 10.05], [18.0, 6.0, 10.05]),
            ([8.0, 0.0, 10.05], [18.0, 6.0, 10.05], [8.0, 6.0, 10.05]),
        ];
        let conf = PrmJunctionConformer::build(&[(false, secondary), (true, primary)]);
        let boundary = conf.conform_point(0, [10.0, 3.0, 10.05]);
        assert!(
            (boundary[2] - 10.0).abs() < 1e-4,
            "crossing boundary must weld flush, got {boundary:?}"
        );
        let deep = conf.conform_point(0, [9.0, 3.0, 10.05]);
        assert!((deep[2] - 9.992).abs() < 1e-4, "got {deep:?}");
    }

    #[test]
    fn terrain_surface_sampler_and_neutral_mask_helpers() {
        let pos = [[0.0f32, 0.0, 10.0], [10.0, 0.0, 12.0], [0.0, 10.0, 10.0]];
        let tris = [[0u32, 1, 2]];
        let layers = [0u8];
        let sampler = TerrainSurfaceSampler::build(&pos, &tris, &layers);
        let z = sampler.sample_z(2.5, 2.5).expect("inside triangle");
        assert!((z - 10.5).abs() < 1e-4, "expected 10.5, got {z}");
        assert!(sampler.sample_z(20.0, 20.0).is_none());

        assert_eq!(build_neutral_macro_mask_bc1().unwrap().len(), 5);
        assert_eq!(build_flat_normal_bc5().unwrap().len(), 5);
    }

    #[test]
    fn gravel_verge_selection_prefers_pale_road_adjacent_gravel_over_dark_soil() {
        let layer = |index: u8, name: &str, diffuse: Option<&str>| PlmTerrainLayer {
            index,
            name: name.to_string(),
            diffuse_map: diffuse.map(str::to_string),
            normal_map: None,
            physics_material: None,
            tint_rgba: [1.0; 4],
            roughness: 0.8,
            specular: 0.5,
        };
        // One 2 m triangle near the road at (5, 5), repeated per layer count.
        let positions = vec![[5.0f32, 5.0, 0.0], [6.0, 5.0, 0.0], [5.0, 6.0, 0.0]];
        let make_terrain = |layers: &[u8]| ExtractedTerrain {
            level: "TEST".into(),
            pws_path: String::new(),
            origin_xy_m: [0.0, 0.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 0,
            height_2m_height: 0,
            heights_2m: Vec::new(),
            positions: positions.clone(),
            triangles: vec![[0u32, 1, 2]; layers.len()],
            tri_layers: layers.to_vec(),
            mesh_window_m: [0.0, 0.0, 512.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 1,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap::default(),
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
        };
        let road_tris = vec![([-5.0f32, -5.0, 0.0], [5.0, -5.0, 0.0], [-5.0, 5.0, 0.0])];
        let terrain_layers = vec![
            layer(2, "Grass_2", None),
            layer(
                3,
                "Scarp_Soil",
                Some("DATA:/GRAPH/TEXTURES/TERRAIN/GRAVEL/GRAVEL_RED_SCARP_01/RED_SCARPS_DIFF.PTX"),
            ),
            layer(
                6,
                "Gravel_Thin",
                Some("DATA:/GRAPH/TEXTURES/TERRAIN/GRAVEL/GRAVEL_THIN_01/GRAVEL_THIN_01_DIFF.PTX"),
            ),
            layer(7, "Beach_Sand", None),
        ];

        // Global triangle ranking puts dark soil first; road-adjacent tokens must prefer pale gravel.
        let mut layers = vec![2u8; 1];
        layers.extend(std::iter::repeat_n(3u8, 10));
        layers.extend(std::iter::repeat_n(6u8, 4));
        let terrain = make_terrain(&layers);
        let valid = vec![3u8, 6, 2];
        assert_eq!(
            select_roadside_terrain_layer(&terrain, &road_tris, &valid),
            Some(3)
        );
        assert_eq!(
            select_gravel_verge_layer(&terrain, &road_tris, &valid, &terrain_layers),
            Some(6),
            "pale GRAVEL must beat dark SOIL for RoadTrim.Trim_TexColor"
        );

        // Without GRAVEL, PEBBLE/SAND still wins over SOIL; without any pale candidate, SOIL adapts.
        layers.extend(std::iter::repeat_n(7u8, 2));
        let terrain_sand = make_terrain(&layers);
        assert_eq!(
            select_gravel_verge_layer(&terrain_sand, &road_tris, &[3, 7, 2], &terrain_layers),
            Some(7)
        );
        let soil_only = make_terrain(&[3u8; 8]);
        assert_eq!(
            select_gravel_verge_layer(&soil_only, &road_tris, &[3, 2], &terrain_layers),
            Some(3)
        );
    }

    fn build_2m_grid(
        nx: usize,
        ny: usize,
        x0: f32,
        y0: f32,
        z_fn: impl Fn(f32, f32) -> f32,
    ) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<u8>) {
        let stride = nx + 1;
        let mut pos = Vec::with_capacity((nx + 1) * (ny + 1));
        for iy in 0..=ny {
            let y = y0 + (iy as f32) * 2.0;
            for ix in 0..=nx {
                let x = x0 + (ix as f32) * 2.0;
                pos.push([x, y, z_fn(x, y)]);
            }
        }
        let mut tris = Vec::with_capacity(nx * ny * 2);
        for iy in 0..ny {
            for ix in 0..nx {
                let a = (iy * stride + ix) as u32;
                let b = a + 1;
                let c = ((iy + 1) * stride + ix) as u32;
                let d = c + 1;
                tris.push([a, b, d]);
                tris.push([a, d, c]);
            }
        }
        let layers = vec![0u8; tris.len()];
        (pos, tris, layers)
    }

    #[test]
    fn collision_terrain_recesses_under_road_while_visual_stays_flush_and_blends_smoothly() {
        // Flat road covering x in [1.0, 9.0], y in [0.0, 12.0] at z = 10.0 m.
        let road_tris = [
            ([1.0f32, 0.0, 10.0], [9.0, 0.0, 10.0], [9.0, 12.0, 10.0]),
            ([1.0, 0.0, 10.0], [9.0, 12.0, 10.0], [1.0, 12.0, 10.0]),
        ];
        // Dense probe vertices at exact road offsets plus a regular 2 m grid covering the road.
        let mut visual_pos = vec![
            [5.0f32, 6.0, 10.08], // 0: well inside road
            [1.0, 6.0, 10.05],    // 1: right on road border
            [0.7, 6.0, 10.03],    // 2: 0.30 m outside (midpoint of 0.60 m blend band)
            [0.4, 6.0, 10.00],    // 3: 0.60 m outside (blend band outer edge)
            [0.0, 6.0, 10.00],    // 4: 1.00 m outside (untouched)
            [-4.0, 6.0, 10.25],   // 5: 5.00 m outside (untouched)
        ];
        let mut tris = Vec::new();
        let mut layers = Vec::new();
        let (g_pos, g_tris, g_layers) = build_2m_grid(8, 6, -4.0, 0.0, |_, _| 10.02);
        let base = visual_pos.len() as u32;
        visual_pos.extend(g_pos);
        tris.extend(
            g_tris
                .into_iter()
                .map(|[a, b, c]| [a + base, b + base, c + base]),
        );
        layers.extend(g_layers);

        conform_terrain_to_roads(&mut visual_pos, &road_tris);
        let sc = RoadShoulderConformer::build(&road_tris);
        let col_pos = sc.build_collision_terrain_positions(&visual_pos, &tris, &layers);

        // Visual terrain inside the road stays exact 0.0 cm flush with road Z.
        assert!((visual_pos[0][2] - 10.0).abs() < 1e-5);
        assert!((visual_pos[1][2] - 10.0).abs() < 1e-5);

        // Collision terrain inside the road is <= z_road - 0.025 m (recessed -3.0 cm).
        assert!(
            col_pos[0][2] <= 10.0 - 0.025 + 1e-5,
            "inside road col z={}, expected <= 9.975",
            col_pos[0][2]
        );
        assert!((col_pos[0][2] - 9.97).abs() < 1e-4);
        assert!((col_pos[1][2] - 9.97).abs() < 1e-4);

        // At 0.30 m outside (halfway through 0.60 m smoothstep), offset is ~ -1.5 cm.
        let mid_dz = col_pos[2][2] - visual_pos[2][2];
        assert!(
            (-0.020..=-0.010).contains(&mid_dz),
            "expected smooth mid-blend dz around -0.015 m, got {mid_dz}"
        );
        // At and outside 0.60 m, collision terrain matches visual terrain 0.0 cm.
        assert!((col_pos[3][2] - visual_pos[3][2]).abs() < 1e-5);
        assert!((col_pos[4][2] - visual_pos[4][2]).abs() < 1e-5);
        assert!((col_pos[5][2] - visual_pos[5][2]).abs() < 1e-5);

        // Verify vertices on the 2 m grid inside the road are <= z_road - 0.025 m and far
        // vertices outside the blend band remain unchanged.
        for (idx, p) in col_pos.iter().enumerate().skip(base as usize) {
            if p[0] >= 1.0 && p[0] <= 9.0 && p[1] >= 0.0 && p[1] <= 12.0 {
                assert!(
                    p[2] <= 10.0 - 0.025 + 1e-5,
                    "grid vert {idx} at ({}, {}) has col z={}, expected <= 9.975",
                    p[0],
                    p[1],
                    p[2]
                );
            } else if p[0] <= 0.0 || p[0] >= 10.0 {
                assert!(
                    (p[2] - visual_pos[idx][2]).abs() < 1e-5,
                    "far vert {idx} at ({}, {}) shifted by {}",
                    p[0],
                    p[1],
                    p[2] - visual_pos[idx][2]
                );
            }
        }
    }

    #[test]
    fn collision_terrain_triangles_stay_strictly_below_crowned_and_sloped_road_crossings() {
        // Road running along +Y with x in [1.3, 7.3], y in [0.0, 12.0]:
        // - Cross-slope / concave dip profile where chord interpolation across a 2 m cell rises
        //   above a flat -3.0 cm vertex offset: z(x, y) = 10.0 + 0.04 * (x - 4.3)^2 * 0.5 + 0.05 * y.
        // - Road border at x = 1.3 sits 0.70 m away from outside grid column x = 0.0 -> outside
        //   vertex sits just past the 0.60 m blend band while its triangle spans into the road!
        let road_z = |x: f32, y: f32| {
            let dx = x - 4.3;
            10.0 + 0.03 * dx * dx + 0.05 * y
        };
        let xs = [1.3f32, 3.3, 5.3, 7.3];
        let mut road_tris = Vec::new();
        for w in xs.windows(2) {
            let (xa, xb) = (w[0], w[1]);
            for iy in 0..6 {
                let ya = (iy as f32) * 2.0;
                let yb = ya + 2.0;
                let p00 = [xa, ya, road_z(xa, ya)];
                let p10 = [xb, ya, road_z(xb, ya)];
                let p11 = [xb, yb, road_z(xb, yb)];
                let p01 = [xa, yb, road_z(xa, yb)];
                road_tris.push((p00, p10, p11));
                road_tris.push((p00, p11, p01));
            }
        }

        let (mut visual_pos, tris, layers) = build_2m_grid(6, 6, -2.0, 0.0, |x, y| {
            // Start terrain slightly proud of the road and shoulder to stress conforming + recess.
            road_z(x.clamp(1.3, 7.3), y) + 0.04
        });
        conform_terrain_to_roads(&mut visual_pos, &road_tris);
        let sc = RoadShoulderConformer::build(&road_tris);
        let col_pos = sc.build_collision_terrain_positions(&visual_pos, &tris, &layers);

        // Visual vertices strictly inside the road match the road triangle surface flush (0.0 cm).
        let road_surface_z = |x: f32, y: f32| -> Option<f32> {
            road_tris
                .iter()
                .filter_map(|&(a, b, c)| barycentric_xy_z(x, y, a, b, c))
                .reduce(f32::min)
        };
        for p in &visual_pos {
            if p[0] > 1.31 && p[0] < 7.29 && p[1] > 0.01 && p[1] < 11.99 {
                let zr = road_surface_z(p[0], p[1]).expect("point inside road tris");
                assert!(
                    (p[2] - zr).abs() < 1e-4,
                    "visual vertex ({}, {}) expected flush z={zr}, got {}",
                    p[0],
                    p[1],
                    p[2]
                );
            }
        }

        // Sample a dense 0.10 m grid across the ENTIRE road footprint (including borders and
        // concave dips inside 2 m crossing cells) and verify interpolated collision terrain Z is
        // strictly >= 2.0 cm below the road triangle surface everywhere.
        let mut worst_clearance = f32::INFINITY;
        let mut checked = 0usize;
        for &[i0, i1, i2] in &tris {
            let (a, b, c) = (
                col_pos[i0 as usize],
                col_pos[i1 as usize],
                col_pos[i2 as usize],
            );
            for iy in 0..=120 {
                let y = (iy as f32) * 0.10;
                for ix in 0..=60 {
                    let x = 1.3 + (ix as f32) * 0.10;
                    if let (Some(z_col), Some(zr)) =
                        (barycentric_xy_z(x, y, a, b, c), road_surface_z(x, y))
                    {
                        let clearance = zr - z_col;
                        worst_clearance = worst_clearance.min(clearance);
                        checked += 1;
                    }
                }
            }
        }
        assert!(
            checked > 5_000,
            "expected dense road samples, got {checked}"
        );
        assert!(
            worst_clearance >= 0.020,
            "interpolated terrain collision must stay >= 2.0 cm below sloped/dipping road everywhere, worst clearance was {worst_clearance:.4} m"
        );
    }

    #[test]
    fn downsample_normal_rgba8_is_noop_within_cap_and_renormalizes_when_shrinking() {
        // 4x4 image already <= max_dim=4 -> returned verbatim.
        let src = [200u8, 128, 220, 255].repeat(16);
        let (w, h, out) = downsample_normal_rgba8_to_max_dim(src.clone(), 4, 4, 4);
        assert_eq!((w, h), (4, 4));
        assert_eq!(out, src);

        // 4x4 tilted opposing normals (+X/-X with +Z) -> average points straight +Z (renormalized
        // to nz=1.0 -> 255, NOT shrunk by plain RGBA8 averaging).
        let mut tilted = vec![0u8; 4 * 4 * 4];
        for y in 0..4usize {
            for x in 0..4usize {
                let o = (y * 4 + x) * 4;
                tilted[o] = if x % 2 == 0 { 230 } else { 26 };
                tilted[o + 1] = 128;
                tilted[o + 2] = 179; // ~ +0.4 Z
                tilted[o + 3] = 255;
            }
        }
        let (dw, dh, down) = downsample_normal_rgba8_to_max_dim(tilted, 4, 4, 2);
        assert_eq!((dw, dh), (2, 2));
        for px in down.as_chunks::<4>().0 {
            assert!(
                (i32::from(px[0]) - 128).abs() <= 1,
                "expected flat X, got {px:?}"
            );
            assert!(
                (i32::from(px[1]) - 128).abs() <= 1,
                "expected flat Y, got {px:?}"
            );
            assert!(px[2] >= 254, "expected renormalized Z=255, got {px:?}");
            assert_eq!(px[3], 255);
        }
    }

    #[test]
    fn normal_roadbed_conforms_flush_visually_and_recesses_collision_minus_3cm() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [10.0, 0.0, 10.0], [10.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [10.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        // Shallow dip (-0.25 m <= 0.45 m) and slight poke (+0.12 m) both conform 0.0 cm visually.
        let mut visual_pos = vec![[3.0f32, 3.0, 9.75], [7.0, 3.0, 10.12]];
        let tris = [[0u32, 1, 0]];
        let layers = [0u8];
        conform_terrain_to_roads(&mut visual_pos, &road_tris);
        assert!((visual_pos[0][2] - 10.0).abs() < 1e-5);
        assert!((visual_pos[1][2] - 10.0).abs() < 1e-5);

        let sc = RoadShoulderConformer::build(&road_tris);
        let col_pos = sc.build_collision_terrain_positions(&visual_pos, &tris, &layers);
        assert!((col_pos[0][2] - 9.97).abs() < 1e-4);
        assert!((col_pos[1][2] - 9.97).abs() < 1e-4);
    }

    #[test]
    fn buried_terrain_behind_retaining_wall_is_never_yanked_up_to_road() {
        // Reproduces JP_WALL_02 case (#282) plus jp_08/jp_09 hovering edges outside walls:
        let road_tris = [
            (
                [0.0f32, 0.0, 404.65],
                [20.0, 0.0, 404.65],
                [20.0, 6.0, 404.65],
            ),
            ([0.0, 0.0, 404.65], [20.0, 6.0, 404.65], [0.0, 6.0, 404.65]),
        ];
        // Retaining wall spanning x in [0, 10] along y = 6.26 (margin 0.55 m).
        let wall_tris = [(
            [0.0f32, 6.26, 403.55],
            [10.0, 6.26, 403.55],
            [10.0, 6.26, 405.50],
        )];
        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        let mut terrain_pos = vec![
            [5.0f32, 5.9, 403.55], // inside road within wall margin, -1.10 m buried -> untouched
            [5.0, 6.26, 404.19],   // within wall margin, -0.46 m buried -> untouched/recessed
            [15.0, 6.26, 403.30], // outside wall, -1.35 m fade zone [1.10, 2.20] -> smooth partial lift
            [15.0, 6.26, 403.90], // outside wall, -0.75 m hovering edge -> lifts smoothly!
            [15.0, 8.00, 403.90], // outside wall, 2.0 m out across 2.5 m feather -> partial lift
            [15.0, 9.60, 403.90], // outside wall, 3.6 m out (> 2.5 m feather) -> untouched
            [15.0, 6.26, 404.25], // shallow -0.40 m dip (<= 0.45 m) lifts on 2.5 m feather
            [15.0, 6.26, 402.15], // outside wall, true bridge drop -2.50 m (>= 2.20 m) -> untouched
        ];
        conform_terrain_with_conformer(&mut terrain_pos, &sc);
        assert!((terrain_pos[0][2] - 403.55).abs() < 1e-5);
        assert!(terrain_pos[1][2] <= 404.19 + 1e-5);
        assert!(
            terrain_pos[2][2] > 403.30 && terrain_pos[2][2] < 404.65,
            "-1.35 m drop inside [1.10, 2.20] fade must lift smoothly without a binary cliff step, got {}",
            terrain_pos[2][2]
        );
        assert!(
            terrain_pos[3][2] > 404.55 && terrain_pos[3][2] <= 404.65 + 1e-5,
            "jp_08/jp_09 hovering edge (-0.75 m) must lift smoothly, got {}",
            terrain_pos[3][2]
        );
        assert!(
            terrain_pos[4][2] > 403.95 && terrain_pos[4][2] < 404.20,
            "2.0 m out on fixed 2.5 m shoulder feather must partially lift, got {}",
            terrain_pos[4][2]
        );
        assert!((terrain_pos[5][2] - 403.90).abs() < 1e-5);
        assert!(terrain_pos[6][2] > 404.55 && terrain_pos[6][2] <= 404.65 + 1e-5);
        assert!(
            (terrain_pos[7][2] - 402.15).abs() < 1e-5,
            "bridge drop >= 2.20 m must remain untouched, got {}",
            terrain_pos[7][2]
        );
    }

    #[test]
    fn eval_recessed_height_keeps_outer_section0_flush_outside_section1() {
        // Reproduces de_02 / ke_02 / ke_09 / es_02: visual Section 0 outside trimmed Section 1
        // stays 0.0 cm flush, interior recesses -1.8 cm (min clearance -1.5 cm), while BakedData
        // collision still recesses -3.0 cm (min clearance -2.5 cm) and blends outside over 0.60 m.
        let section1 = [
            ([2.0f32, 0.0, 10.0], [8.0, 0.0, 10.0], [8.0, 6.0, 10.0]),
            ([2.0, 0.0, 10.0], [8.0, 6.0, 10.0], [2.0, 6.0, 10.0]),
        ];
        let s1c = RoadShoulderConformer::build(&section1);
        assert!((s1c.eval_recessed_height(1.99, 3.0, 10.0) - 10.0).abs() < 1e-6);
        assert!((s1c.eval_recessed_height(1.70, 3.0, 10.0) - 10.0).abs() < 1e-6);
        assert!((s1c.eval_recessed_height(5.0, 3.0, 10.0) - 9.982).abs() < 1e-4);

        let (pos, tris, layers) = build_2m_grid(5, 3, 0.0, 0.0, |_, _| 10.0);
        let vis = s1c.build_visual_section0_terrain_positions(&pos, &tris, &layers);
        let col = s1c.build_collision_terrain_positions(&pos, &tris, &layers);
        for (idx, p) in pos.iter().enumerate() {
            if p[0] < 2.0 || p[0] > 8.0 {
                assert!(
                    (vis[idx][2] - 10.0).abs() < 1e-6,
                    "visual Sec 0 outside Sec 1 at {p:?} must stay flush, got {}",
                    vis[idx][2]
                );
            } else if p[0] > 2.0 && p[0] < 8.0 {
                assert!(
                    (vis[idx][2] - 9.982).abs() < 1e-4,
                    "visual Sec 0 interior expected -1.8 cm (9.982), got {}",
                    vis[idx][2]
                );
                assert!(col[idx][2] <= 9.975, "got {}", col[idx][2]);
            }
        }
        // Check a point 0.30 m outside Section 1 still blends in BakedData collision mode.
        let probe = vec![[1.70f32, 3.0, 10.0], [3.0, 3.0, 10.0], [5.0, 3.0, 10.0]];
        let col_probe = s1c.build_collision_terrain_positions(&probe, &[[0, 1, 2]], &[0]);
        assert!(
            col_probe[0][2] < 9.99 && col_probe[0][2] > 9.98,
            "collision blend band must stay active, got {}",
            col_probe[0][2]
        );
    }

    #[test]
    fn visual_sec0_recess_clears_shoulder_poke_and_keeps_collision_3cm() {
        // Reproduces de_02 / es_02: a 0.32 m narrow Section 1 strip crossing a 0.50 m visual cell
        // drops by 1.8 cm under the road edge (vs 3.0 cm collision), keeping the straddling cell
        // dip strictly < 1.0 cm while collision stays -3.0 cm / -2.5 cm.
        let narrow_s1 = [
            ([0.0f32, 0.0, 10.0], [0.32, 0.0, 10.0], [0.32, 4.0, 10.0]),
            ([0.0, 0.0, 10.0], [0.32, 4.0, 10.0], [0.0, 4.0, 10.0]),
        ];
        let s1c = RoadShoulderConformer::build(&narrow_s1);
        let pos = vec![
            [0.25f32, 2.0, 10.0], // inside narrow s1
            [0.75, 2.0, 10.0],    // 0.43 m outside s1 (straddling 0.5 m cell)
            [0.25, 3.0, 10.0],
        ];
        let tris = [[0, 1, 2]];
        let layers = [0u8];
        let vis = s1c.build_visual_section0_terrain_positions(&pos, &tris, &layers);
        let col = s1c.build_collision_terrain_positions(&pos, &tris, &layers);
        let vis_dip_at_mid = 10.0 - f32::midpoint(vis[0][2], vis[1][2]);
        assert!(
            (vis[0][2] - (10.0 - VISUAL_SEC0_RECESS_M)).abs() < 1e-4
                && (vis[1][2] - 10.0).abs() < 1e-6,
            "visual endpoints expected (9.982, 10.0), got ({}, {})",
            vis[0][2],
            vis[1][2]
        );
        assert!(
            vis_dip_at_mid < 0.010,
            "expected straddling visual shoulder dip < 1.0 cm, got {vis_dip_at_mid:.4} m"
        );
        assert!(
            (col[0][2] - 9.97).abs() < 1e-4 && col[1][2] < 9.999,
            "collision must remain at 3.0 cm recess with blend band, got ({}, {})",
            col[0][2],
            col[1][2]
        );
    }

    #[test]
    fn relax_clearance_visual_sec0_blocks_low_barycentric_sinkhole_and_caps_drop() {
        // Reproduces border triangle with only v0 inside (elig = [1, 0, 0]) and tiny weight
        // c.w = [0.002, 0.499, 0.499]: leverage guard must reject digging a -2.0 m sinkhole.
        let mut pos = vec![[0.0f32, 0.0, 10.0], [1.0, 0.0, 10.0], [0.5, 1.0, 10.0]];
        let elig = [1.0f32, 0.0, 0.0];
        let low_bary = [ClearanceConstraint {
            v: [0, 1, 2],
            w: [0.002, 0.499, 0.499],
            max_z: 9.97,
        }];
        relax_clearance_constraints(&mut pos, &elig, &low_bary, false);
        assert!(
            (pos[0][2] - 10.0).abs() < 1e-6,
            "low-barycentric visual Sec 0 constraint must not lower v0, got {}",
            pos[0][2]
        );
        assert!((pos[1][2] - 10.0).abs() < 1e-6 && (pos[2][2] - 10.0).abs() < 1e-6);

        // Even with sufficient leverage (w0 = 0.5), cumulative visual drop stays <= 0.12 m.
        let mut pos_capped = vec![[0.0f32, 0.0, 10.0], [1.0, 0.0, 10.0], [0.5, 1.0, 10.0]];
        let deep = [ClearanceConstraint {
            v: [0, 1, 2],
            w: [0.5, 0.25, 0.25],
            max_z: 9.50,
        }];
        relax_clearance_constraints(&mut pos_capped, &elig, &deep, false);
        let drop = 10.0 - pos_capped[0][2];
        assert!(
            (drop - 0.12).abs() <= 1e-5,
            "visual Sec 0 cumulative drop must cap at 0.12 m, got {drop}"
        );
        assert!((pos_capped[1][2] - 10.0).abs() < 1e-6 && (pos_capped[2][2] - 10.0).abs() < 1e-6);
    }

    #[test]
    fn wall_footprint_recesses_adjacent_vertices_below_road_and_wall_z() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [20.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let wall_tri = ([16.0f32, 6.0, 9.2], [20.0, 6.0, 9.2], [20.0, 6.0, 11.2]);
        let sc = RoadShoulderConformer::build(&road_tris)
            .with_wall_footprints(&[[5.0, 6.0]])
            .with_wall_segments(&[([10.0, 6.0], [15.0, 6.0])])
            .with_wall_footprint_tris(&[wall_tri]);
        let mut terrain_pos = vec![
            [5.0f32, 6.5, 10.8], // within 0.55 m of point footprint -> recessed <= 9.80
            [12.5, 6.45, 10.4],  // within 0.55 m of segment footprint -> recessed <= 9.80
            [18.0, 6.5, 8.9],    // already buried <= toe - 0.20 -> stays buried (never lifted)
            [12.5, 6.8, 10.4],   // 0.8 m away (> 0.55 m) -> normal smoothstep shoulder
            [18.0, 6.5, 10.5],   // near vertical wall tri (< crest 11.2 - 0.50) -> recessed <= 9.00
            [12.5, 6.0, 10.2],   // right on road asphalt edge (rdist == 0.0) -> stays 0.0 cm flush
            [18.0, 6.5, 10.8],   // near vertical wall tri (>= crest 11.2 - 0.50) -> protected
        ];
        conform_terrain_with_conformer(&mut terrain_pos, &sc);
        assert!(
            terrain_pos[0][2] <= 9.80 + 1e-5,
            "got {}",
            terrain_pos[0][2]
        );
        assert!(
            terrain_pos[1][2] <= 9.80 + 1e-5,
            "got {}",
            terrain_pos[1][2]
        );
        assert!((terrain_pos[2][2] - 8.9).abs() < 1e-5);
        assert!(terrain_pos[3][2] > 10.0 && terrain_pos[3][2] < 10.4);
        assert!(
            terrain_pos[4][2] <= 9.00 + 1e-5,
            "got {}",
            terrain_pos[4][2]
        );
        assert!(
            (terrain_pos[5][2] - 10.0).abs() < 1e-5,
            "road edge asphalt must stay flush at 10.0, got {}",
            terrain_pos[5][2]
        );
        assert!(
            (terrain_pos[6][2] - 10.8).abs() < 1e-5,
            "crest-protected terrain must lose 0.00 m, got {}",
            terrain_pos[6][2]
        );
    }

    #[test]
    fn query_wall_footprint_uses_local_column_minimum_toe_z_order_independently() {
        let road_tris = [([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0])];
        let far_lower = ([0.0f32, 6.5, 10.0], [10.0, 6.5, 10.0], [10.0, 6.5, 12.0]);
        let near_higher = ([0.0f32, 6.2, 12.0], [10.0, 6.2, 12.0], [10.0, 6.2, 14.0]);
        let sc_far_first = RoadShoulderConformer::build(&road_tris)
            .with_wall_footprint_tris(&[far_lower, near_higher]);
        let sc_near_first = RoadShoulderConformer::build(&road_tris)
            .with_wall_footprint_tris(&[near_higher, far_lower]);
        assert_eq!(
            sc_far_first.query_wall_footprint(5.0, 6.0),
            (true, Some(10.0))
        );
        assert_eq!(
            sc_near_first.query_wall_footprint(5.0, 6.0),
            (true, Some(10.0))
        );

        let tie_high = ([0.0f32, 6.3, 12.5], [10.0, 6.3, 12.5], [10.0, 6.3, 14.5]);
        let tie_low = ([0.0f32, 6.3, 10.5], [10.0, 6.3, 10.5], [10.0, 6.3, 12.5]);
        let sc_tie_a =
            RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&[tie_high, tie_low]);
        let sc_tie_b =
            RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&[tie_low, tie_high]);
        assert_eq!(sc_tie_a.query_wall_footprint(5.0, 6.0), (true, Some(10.5)));
        assert_eq!(sc_tie_b.query_wall_footprint(5.0, 6.0), (true, Some(10.5)));
    }

    #[test]
    fn battered_retaining_wall_keeps_2m_grid_behind_wall_face_and_road_flush() {
        // Battered JP_WALL_02-style retaining wall (toe y=6.0 @ 402.7 m, crest y=8.2 @ 405.3 m),
        // including flat buttress cap triangles (|n.z| == 1.0) that must NOT be dropped.
        let road_tris = [
            ([0.0f32, 0.0, 402.7], [20.0, 0.0, 402.7], [20.0, 6.0, 402.7]),
            ([0.0, 0.0, 402.7], [20.0, 6.0, 402.7], [0.0, 6.0, 402.7]),
        ];
        let wall_tris = [
            // Battered masonry slope (|n.z| = 2.2 / hypot(2.2, 2.6) ~= 0.65).
            ([0.0f32, 6.0, 402.7], [20.0, 6.0, 402.7], [20.0, 8.2, 405.3]),
            ([0.0, 6.0, 402.7], [20.0, 8.2, 405.3], [0.0, 8.2, 405.3]),
            // Flat crest cap (|n.z| == 1.0) sitting at 405.3 m behind the wall slope.
            ([0.0, 8.2, 405.3], [20.0, 8.2, 405.3], [20.0, 8.5, 405.3]),
            ([0.0, 8.2, 405.3], [20.0, 8.5, 405.3], [0.0, 8.5, 405.3]),
        ];
        let (mut pos, tris, layers) = build_2m_grid(10, 6, 0.0, 0.0, |_, y| {
            if y <= 6.0 {
                402.7
            } else if y < 8.2 {
                402.7 + (y - 6.0) / 2.2 * 2.6
            } else {
                405.3
            }
        });
        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        conform_terrain_with_conformer(&mut pos, &sc);

        // Road asphalt vertices (y <= 6.0) stay exact 0.0 cm flush; elevated crest/backfill
        // behind the retaining wall (z = 405.3 >= crest - 0.50) loses 0.00 m (no symmetric gouge!).
        for p in &pos {
            if p[1] <= 6.0 {
                assert!(
                    (p[2] - 402.7).abs() < 1e-4,
                    "road vertex {p:?} must stay flush at 402.7"
                );
            } else if p[1] >= 8.0 {
                assert!(
                    (p[2] - 405.3).abs() < 1e-4 || p[2] >= 404.8,
                    "elevated backfill vertex {p:?} must not be gouged down to wall toe"
                );
            }
        }
        // Collision terrain still recesses -3.0 cm under road asphalt.
        let col = sc.build_collision_terrain_positions(&pos, &tris, &layers);
        for p in &col {
            if p[1] <= 6.0 {
                assert!(
                    p[2] <= 402.7 - 0.025 + 1e-4,
                    "collision road vertex {p:?} must recess >= 2.5 cm"
                );
            }
        }
        // Roadside guardrail on road edge (rdist = 0.5 m) must NOT sink to wall toe via prop grounding.
        assert_eq!(sc.shoulder_prop_dz_m(10.0, 6.5, 402.7), 0.0);
    }

    #[test]
    fn elevated_parking_lot_behind_curved_stone_wall_loses_zero_meters() {
        // Reproduces Japan ambulance-yard / Prius-garage scenario (#371 §1):
        // curved stone wall toe 429.6 m, crest 433.6 m, river-side road below at 429.6 m,
        // elevated parking lot immediately behind crest at 433.8 m.
        let road_tris = [
            ([0.0f32, 0.0, 429.6], [20.0, 0.0, 429.6], [20.0, 5.0, 429.6]),
            ([0.0, 0.0, 429.6], [20.0, 5.0, 429.6], [0.0, 5.0, 429.6]),
        ];
        // Curved battered wall rising from y=5.5 (toe 429.6) to y=6.3 (crest 433.6).
        let wall_tris = [
            ([0.0f32, 5.5, 429.6], [10.0, 5.8, 429.6], [10.0, 6.5, 433.6]),
            ([0.0, 5.5, 429.6], [10.0, 6.5, 433.6], [0.0, 6.2, 433.6]),
            ([10.0, 5.8, 429.6], [20.0, 5.5, 429.6], [20.0, 6.2, 433.6]),
            ([10.0, 5.8, 429.6], [20.0, 6.2, 433.6], [10.0, 6.5, 433.6]),
        ];
        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        let mut pts = vec![
            // Elevated parking lot behind crest (within 0.55 m of wall crest AND within 2.5 m of road!).
            [10.0f32, 6.8, 433.8],
            [5.0, 6.6, 433.8],
            [15.0, 6.6, 433.8],
            // Backfill plateau slightly below crest - 0.50 m on the uphill side behind battered wall.
            [10.0, 6.9, 432.5],
            // Low river/road-side terrain right in front of the wall toe (must stay recessed <= 429.40).
            [10.0, 5.4, 430.0],
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        assert!(
            (pts[0][2] - 433.8).abs() < 1e-6,
            "ambulance lot lost {:.3} m (got {})",
            433.8 - pts[0][2],
            pts[0][2]
        );
        assert!((pts[1][2] - 433.8).abs() < 1e-6);
        assert!((pts[2][2] - 433.8).abs() < 1e-6);
        assert!(
            (pts[3][2] - 432.5).abs() < 1e-6,
            "uphill backfill behind battered wall must lose 0.00 m, got {}",
            pts[3][2]
        );
        assert!(
            pts[4][2] <= 429.40 + 1e-4,
            "low road-side terrain in front of wall face must stay recessed, got {}",
            pts[4][2]
        );
    }

    fn assert_tile_interior_watertight_and_cw(tile: &TerrainTile) {
        let mut edge_counts: HashMap<(u32, u32), i32> = HashMap::new();
        for tri in tile.indices.as_chunks::<3>().0 {
            let p0 = Vec3::from_array(tile.positions_cm[tri[0] as usize]);
            let p1 = Vec3::from_array(tile.positions_cm[tri[1] as usize]);
            let p2 = Vec3::from_array(tile.positions_cm[tri[2] as usize]);
            let cz = (p1 - p0).cross(p2 - p0).z;
            assert!(cz < 0.0, "non-CW upward UE5 tri cross.z={cz}");
            for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let pa = tile.positions_cm[u as usize];
                let pb = tile.positions_cm[v as usize];
                let on_outer_border = |p: [f32; 3]| {
                    p[0].abs() < 1e-2
                        || (p[0] - 12_800.0).abs() < 1e-2
                        || p[1].abs() < 1e-2
                        || (p[1] + 12_800.0).abs() < 1e-2
                };
                if on_outer_border(pa) && on_outer_border(pb) {
                    continue;
                }
                if u < v {
                    *edge_counts.entry((u, v)).or_insert(0) += 1;
                } else {
                    *edge_counts.entry((v, u)).or_insert(0) -= 1;
                }
            }
        }
        let open_edges: Vec<_> = edge_counts.iter().filter(|&(_, &c)| c != 0).collect();
        assert!(
            open_edges.is_empty(),
            "detected {} T-junction/open interior edges: {:?}",
            open_edges.len(),
            &open_edges[..open_edges.len().min(5)]
        );
    }

    #[test]
    fn adaptive_05m_cliff_step_achieves_sub_cm_error_with_zero_t_junction_cracks_and_u16_safe() {
        use wrcg_formats::terrain_extract::{
            PWS_TILE_VERTS, PwsFineHeightMap, PwsFineHeightTile, PwsNode,
        };
        let step_vals = [277.10f32, 277.39, 281.44, 282.48, 282.71];
        let mut fine_h = vec![277.10f32; PWS_TILE_VERTS * PWS_TILE_VERTS];
        for row in 0..PWS_TILE_VERTS {
            let y = 32.0 - row as f32 * 0.5;
            if (16.0..=28.0).contains(&y) {
                for (i, &h) in step_vals.iter().enumerate() {
                    fine_h[row * PWS_TILE_VERTS + 20 + i] = h;
                }
                for col in 25..PWS_TILE_VERTS {
                    fine_h[row * PWS_TILE_VERTS + col] = 282.71;
                }
            }
        }
        let fine_tiles_05m = PwsFineHeightMap::from_tiles(vec![PwsFineHeightTile {
            node: PwsNode {
                index: 1,
                level: 7,
                x0_m: 0.0,
                y0_m: 0.0,
                size_m: 32.0,
                offset: 0,
                compressed_size: 1,
            },
            heights: fine_h,
        }]);
        let (pos, tris, layers) = build_2m_grid(64, 64, 0.0, 0.0, |x, y| {
            fine_tiles_05m.sample_height_05m(x, y).unwrap_or(277.10)
        });
        let terrain = ExtractedTerrain {
            level: "MX_TEST".into(),
            pws_path: String::new(),
            origin_xy_m: [0.0, 0.0],
            height_2m_cell_m: 2.0,
            height_2m_width: 0,
            height_2m_height: 0,
            heights_2m: Vec::new(),
            positions: pos.clone(),
            triangles: tris.clone(),
            tri_layers: layers.clone(),
            mesh_window_m: [0.0, 0.0, 128.0],
            mesh_cell_m: 2.0,
            decoded_tile_count: 1,
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            fine_tiles_05m,
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
        };
        let tiles = bake_terrain_tiles_adaptive_05m(&AdaptiveTerrainBakeInput {
            terrain: &terrain,
            visual_positions_2m_m: &pos,
            triangles_2m: &tris,
            tri_layers_2m: &layers,
            conformer: None,
            section1_conformer: None,
            road_tris_m: &[],
            wall_tris_m: &[],
            cliff_footprints: &[],
            shift_m: [0.0, 0.0, 0.0],
        });
        assert_eq!(tiles.len(), 1);
        let tile = &tiles[0];
        assert!(
            tile.positions_cm.len() > 65 * 65 && u16::try_from(tile.positions_cm.len()).is_ok(),
            "unexpected adaptive vert count {}",
            tile.positions_cm.len()
        );
        assert_tile_interior_watertight_and_cw(tile);
        for (i, &expected_z) in step_vals.iter().enumerate() {
            let target_x_cm = (10.0 + i as f32 * 0.5) * 100.0;
            let vert = tile
                .positions_cm
                .iter()
                .find(|p| (p[0] - target_x_cm).abs() < 0.5 && (p[1] + 2200.0).abs() < 0.5)
                .expect("0.5 m cliff vertex must be present");
            let err_m = (vert[2] / 100.0 - expected_z).abs();
            assert!(
                err_m < 0.01,
                "cliff sample {i} height error {err_m:.4} m >= 1 cm (got {:.3}, expected {expected_z:.3})",
                vert[2] / 100.0
            );
        }
    }

    #[test]
    fn adaptive_05m_diagonal_cliff_flips_quads_and_stays_watertight_with_upward_normals() {
        use wrcg_formats::terrain_extract::{
            PWS_TILE_VERTS, PwsFineHeightMap, PwsFineHeightTile, PwsNode,
        };
        // Diagonal ridge across a 32x32 m fine tile: high where x + y < 18 m, low elsewhere.
        let mut fine_h = vec![10.0f32; PWS_TILE_VERTS * PWS_TILE_VERTS];
        for row in 0..PWS_TILE_VERTS {
            let y = 32.0 - row as f32 * 0.5;
            for col in 0..PWS_TILE_VERTS {
                let x = col as f32 * 0.5;
                if x + y < 18.0 {
                    fine_h[row * PWS_TILE_VERTS + col] = 16.0;
                }
            }
        }
        let fine_tiles_05m = PwsFineHeightMap::from_tiles(vec![PwsFineHeightTile {
            node: PwsNode {
                index: 1,
                level: 7,
                x0_m: 0.0,
                y0_m: 0.0,
                size_m: 32.0,
                offset: 0,
                compressed_size: 1,
            },
            heights: fine_h,
        }]);
        let (pos, tris, layers) = build_2m_grid(64, 64, 0.0, 0.0, |x, y| {
            fine_tiles_05m.sample_height_05m(x, y).unwrap_or(10.0)
        });
        let terrain = empty_terrain_with_fine_map(fine_tiles_05m);
        let tiles = bake_terrain_tiles_adaptive_05m(&AdaptiveTerrainBakeInput {
            terrain: &terrain,
            visual_positions_2m_m: &pos,
            triangles_2m: &tris,
            tri_layers_2m: &layers,
            conformer: None,
            section1_conformer: None,
            road_tris_m: &[],
            wall_tris_m: &[],
            cliff_footprints: &[],
            shift_m: [0.0, 0.0, 0.0],
        });
        assert_eq!(tiles.len(), 1);
        let tile = &tiles[0];
        assert_tile_interior_watertight_and_cw(tile);
        assert!(tile.normals.iter().all(|n| n[2] > 0.0));
        // Across the diagonal step, verify interior quad [x=8.5..9.0, y=8.5..9.0] (always inside
        // the 2x2 interior box of cell (4,4)) chose the (v10, v01) ridge diagonal.
        let has_ridge_edge = tile.indices.as_chunks::<3>().0.iter().any(|&tri| {
            let mut has_10 = false;
            let mut has_01 = false;
            for &vi in &tri {
                let p = tile.positions_cm[vi as usize];
                if (p[0] - 900.0).abs() < 0.5 && (p[1] + 850.0).abs() < 0.5 {
                    has_10 = true;
                }
                if (p[0] - 850.0).abs() < 0.5 && (p[1] + 900.0).abs() < 0.5 {
                    has_01 = true;
                }
            }
            has_10 && has_01
        });
        assert!(
            has_ridge_edge,
            "expected ridge-aligned (v10, v01) diagonal on diagonal cliff quad"
        );
    }

    fn empty_terrain_with_fine_map(
        fine_tiles_05m: wrcg_formats::terrain_extract::PwsFineHeightMap,
    ) -> ExtractedTerrain {
        ExtractedTerrain {
            level: "MX_TEST".into(),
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
            macro_color_tiles: Vec::new(),
            splat_tiles: Vec::new(),
            fine_tiles_05m,
            vegetation_trees: Vec::new(),
            vegetation_ground: Vec::new(),
        }
    }

    #[test]
    fn adaptive_05m_none_fallback_in_section1_blend_band_does_not_double_recess() {
        use wrcg_formats::terrain_extract::{
            PWS_TILE_VERTS, PwsFineHeightMap, PwsFineHeightTile, PwsNode,
        };
        let fine_tiles_05m = PwsFineHeightMap::from_tiles(vec![PwsFineHeightTile {
            node: PwsNode {
                index: 1,
                level: 7,
                x0_m: 0.0,
                y0_m: 0.0,
                size_m: 32.0,
                offset: 0,
                compressed_size: 1,
            },
            heights: vec![10.0f32; PWS_TILE_VERTS * PWS_TILE_VERTS],
        }]);
        assert!(fine_tiles_05m.sample_height_05m(31.0, 13.0).is_some());
        assert!(fine_tiles_05m.sample_height_05m(32.0, 13.0).is_none());

        let road_tris = [
            (
                [31.0f32, 10.0, 10.0],
                [40.0, 10.0, 10.0],
                [40.0, 20.0, 10.0],
            ),
            ([31.0, 10.0, 10.0], [40.0, 20.0, 10.0], [31.0, 20.0, 10.0]),
        ];
        let s1c = RoadShoulderConformer::build(&road_tris);
        let mut base_z = vec![10.0f32; TILE_BASE_VERTS * TILE_BASE_VERTS];
        for cy in 0..TILE_BASE_VERTS {
            for cx in 0..TILE_BASE_VERTS {
                base_z[cy * TILE_BASE_VERTS + cx] =
                    s1c.eval_recessed_height((cx * 2) as f32, (cy * 2) as f32, 10.0);
            }
        }
        // `(32.0, 13.0)` sits strictly inside Section 1 on the empty side of the 32 m fine-tile
        // boundary, so `sample_height_05m` returns `None`.
        let expected_bilin_z = f32::midpoint(
            base_z[6 * TILE_BASE_VERTS + 16],
            base_z[7 * TILE_BASE_VERTS + 16],
        );
        assert!(
            s1c.eval_recessed_height(32.0, 13.0, expected_bilin_z) < expected_bilin_z - 0.008,
            "test precondition: interior Section 1 must recess > 0.8 cm if applied twice"
        );
        let expected_some_z = s1c.eval_recessed_height(31.5, 13.0, 10.0);
        assert!(expected_some_z < 10.0);

        let terrain = empty_terrain_with_fine_map(fine_tiles_05m);
        let input = AdaptiveTerrainBakeInput {
            terrain: &terrain,
            visual_positions_2m_m: &[],
            triangles_2m: &[],
            tri_layers_2m: &[],
            conformer: None,
            section1_conformer: Some(&s1c),
            road_tris_m: &road_tris,
            wall_tris_m: &[],
            cliff_footprints: &[],
            shift_m: [0.0, 0.0, 0.0],
        };
        let sub = 4usize;
        let stride = TILE_BASE_CELLS * sub + 1;
        let (mut remap, mut local_pos, mut vert_elig, mut accum_norm, mut indices) = (
            vec![u32::MAX; stride * stride],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let mut ctx = AdaptiveLatticeCtx {
            input: &input,
            lv7_hole_tiles: &[],
            x0: 0.0,
            y0: 0.0,
            sub,
            stride,
            base_z: &base_z,
            remap: &mut remap,
            local_pos: &mut local_pos,
            vert_elig: &mut vert_elig,
            accum_norm: &mut accum_norm,
            indices: &mut indices,
        };
        // `lx = 64, ly = 26` -> `(32.0, 13.0)` (`None` fallback: must keep `bilin_z` untouched).
        let none_idx = ctx.get_vert(64, 26) as usize;
        let got_none_z = ctx.local_pos[none_idx][2] / 100.0;
        assert!(
            (got_none_z - expected_bilin_z).abs() < 1e-4,
            "None fallback double-recessed: got {got_none_z:.5} m, expected {expected_bilin_z:.5} m"
        );
        // `lx = 63, ly = 26` -> `(31.5, 13.0)` (`Some` path: must still apply `s1c` once).
        let some_idx = ctx.get_vert(63, 26) as usize;
        let got_some_z = ctx.local_pos[some_idx][2] / 100.0;
        assert!(
            (got_some_z - expected_some_z).abs() < 1e-4,
            "Some path did not apply s1c once: got {got_some_z:.5} m, expected {expected_some_z:.5} m"
        );
    }

    #[test]
    fn tunnel_roof_above_road_stays_untouched_in_visual_and_collision_passes() {
        // Road slab at z = 10.0 covering x in [0, 12], y in [0, 6], with a non-hole terrain roof
        // sitting 6.0 m overhead (z = 16.0, reproducing fr_10 IT_TUNNEL_01_START portal curtains)
        // plus road-level terrain at z = 10.05 right outside the tunnel mouth (x = 14..20).
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [12.0, 0.0, 10.0], [12.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [12.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
            ([12.0, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([12.0, 0.0, 10.0], [20.0, 6.0, 10.0], [12.0, 6.0, 10.0]),
        ];
        let (raw_pos, tris, layers) =
            build_2m_grid(10, 3, 0.0, 0.0, |x, _| if x <= 10.0 { 16.0 } else { 10.05 });
        let sc = RoadShoulderConformer::build(&road_tris);

        // Conform pass (visual_z) must leave tunnel-roof interior vertices (including quad
        // diagonal vertex (6.0, 3.0)) untouched at 16.0 m while conforming road-level terrain
        // flush to 10.0 m.
        let mut conformed = raw_pos.clone();
        conform_terrain_with_conformer(&mut conformed, &sc);
        let vis = sc.build_visual_section0_terrain_positions(&conformed, &tris, &layers);
        let col = sc.build_collision_terrain_positions(&conformed, &tris, &layers);

        for (i, p) in raw_pos.iter().enumerate() {
            let is_interior_roof = p[0] >= 2.0 && p[0] <= 10.0 && p[1] >= 2.0 && p[1] <= 4.0;
            let is_interior_road = p[0] >= 14.0 && p[0] <= 18.0 && p[1] >= 2.0 && p[1] <= 4.0;
            if is_interior_roof {
                assert!(
                    (conformed[i][2] - 16.0).abs() < 1e-5,
                    "conform pulled tunnel roof down at {p:?}: {}",
                    conformed[i][2]
                );
                assert!(
                    (vis[i][2] - 16.0).abs() < 1e-5,
                    "visual Sec 0 pulled tunnel roof down at {p:?}: {}",
                    vis[i][2]
                );
                assert!(
                    (col[i][2] - 16.0).abs() < 1e-5,
                    "collision pulled tunnel roof down at {p:?}: {}",
                    col[i][2]
                );
            } else if is_interior_road {
                assert!(
                    (conformed[i][2] - 10.0).abs() < 1e-5,
                    "road-level vertex at {p:?} must conform flush to 10.0, got {}",
                    conformed[i][2]
                );
                assert!(
                    (vis[i][2] - (10.0 - VISUAL_SEC0_RECESS_M)).abs() < 1e-4,
                    "visual Sec 0 road-level vertex at {p:?} must recess -1.8 cm, got {}",
                    vis[i][2]
                );
                assert!(
                    (col[i][2] - 9.97).abs() < 1e-4,
                    "collision road-level vertex at {p:?} must recess -3 cm, got {}",
                    col[i][2]
                );
            }
        }

        // Also test direct recess/collision on an un-conformed 16.0 m roof + 0.30 m blend-band
        // edge point AND a steep roof-to-road portal wall triangle (must neither pull roof down
        // nor dig a pit at road level).
        let direct_vis = sc.build_visual_section0_terrain_positions(&raw_pos, &tris, &layers);
        let direct_col = sc.build_collision_terrain_positions(&raw_pos, &tris, &layers);
        for (i, p) in raw_pos.iter().enumerate() {
            if p[0] <= 10.0 {
                assert!(
                    (direct_vis[i][2] - 16.0).abs() < 1e-5
                        && (direct_col[i][2] - 16.0).abs() < 1e-5,
                    "direct roof vertex {p:?} dropped: vis={} col={}",
                    direct_vis[i][2],
                    direct_col[i][2]
                );
            } else if p[0] >= 14.0 && p[0] <= 18.0 && p[1] >= 2.0 && p[1] <= 4.0 {
                assert!(
                    (direct_col[i][2] - 9.97).abs() < 1e-4,
                    "direct road vertex {p:?} expected 9.97, got {}",
                    direct_col[i][2]
                );
            }
        }
        // Verify blend_outside edge guard 0.30 m outside tunnel edge at roof height 16.0 m.
        assert_eq!(sc.eval_recess_base(6.0, 6.30, 16.0, true), (16.0, 0.0));
        // Road-level vertex within 0.30 m of the portal mouth must not be dug into a pit by a
        // triangle connecting roof (16.0) to road (10.05).
        let portal_pos = vec![[10.0f32, 3.0, 16.0], [12.0, 3.0, 10.05], [12.0, 5.0, 10.05]];
        let portal_col = sc.build_collision_terrain_positions(&portal_pos, &[[0, 1, 2]], &[0]);
        assert!((portal_col[0][2] - 16.0).abs() < 1e-5);
        assert!(portal_col[1][2] >= 9.96 && portal_col[2][2] >= 9.96);
    }

    #[test]
    fn junction_conformer_ramps_diagonally_overlapping_ground_slab_and_preserves_bridge() {
        // Reproduces jp_03 / jp_08: lower ground road slab (x in [0, 20], y in [0, 6], z = 10.00)
        // overlapped diagonally by an upper non-bridge road patch (z = 10.22, 22 cm step) whose
        // open boundary vertex p0 sits 0.25 m outside the lower edge (so q and mid lie inside the
        // opposing patch) while p1 extends diagonally into the lower patch interior.
        let lower_and_upper = vec![
            // Patch A (lower): x in [0, 20], y in [0, 6], z = 10.00
            ([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [20.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
            // Patch B (upper diagonal non-bridge slab, z = 10.22): crosses y = 6.0 diagonally
            // from p0 = (8.0, 6.25) (0.25 m outside A) to p1 = (12.0, 3.0) (inside A).
            ([8.0, 6.25, 10.22], [12.0, 3.0, 10.22], [14.0, 9.0, 10.22]),
            ([8.0, 6.25, 10.22], [14.0, 9.0, 10.22], [6.0, 9.0, 10.22]),
            // Patch C (elevated bridge overpass, z = 14.00, +4.0 m above A): must stay untouched.
            ([2.0, 6.20, 14.0], [5.0, 3.0, 14.0], [5.0, 9.0, 14.0]),
        ];
        let conf = PrmJunctionConformer::build_with_priorities(&[(true, lower_and_upper)], &[0]);

        let p0 = conf.conform_point(0, [8.0, 6.25, 10.22]);
        let p1 = conf.conform_point(0, [12.0, 3.0, 10.22]);
        let back = conf.conform_point(0, [14.0, 9.0, 10.22]);
        // Upper open edge vertices must conform down to within <= 2 cm of lower patch (10.004 m).
        assert!(
            (p0[2] - 10.0).abs() <= 0.02,
            "overlapping outer corner p0 must ramp down to <= 2 cm above lower slab, got {p0:?}"
        );
        assert!(
            (p1[2] - 10.0).abs() <= 0.02,
            "overlapping interior corner p1 must conform down to <= 2 cm above lower slab, got {p1:?}"
        );
        // Farther interior of Patch B stays at 10.22 m (smooth ramp, not entire slab dropped).
        assert!((back[2] - 10.22).abs() < 1e-4, "got {back:?}");
        // Lower ground patch stays completely flat at 10.00 m (never pulled upward).
        assert!(
            (conf.conform_point(0, [8.0, 6.0, 10.0])[2] - 10.0).abs() < 1e-4
                && (conf.conform_point(0, [12.0, 3.0, 10.0])[2] - 10.0).abs() < 1e-4
        );
        // Elevated 4 m bridge overpass stays untouched at 14.00 m.
        assert!((conf.conform_point(0, [2.0, 6.20, 14.0])[2] - 14.0).abs() < 1e-5);
        assert!((conf.conform_point(0, [5.0, 3.0, 14.0])[2] - 14.0).abs() < 1e-5);
    }

    #[test]
    fn cliff_curb_and_river_footprints_prevent_pokethrough_and_burial() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [30.0, 0.0, 10.0], [30.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [30.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        // Cliff pocket covering x in [2.0, 6.0], y in [5.8, 9.0] (+0.5 m pad -> [1.5..6.5, 5.3..9.5]).
        let cliff_aabbs = [([2.0f32, 5.8], [6.0, 9.0])];
        // Curb apron along x in [10.0, 16.0], y = 6.05 with base Z = 9.94 m.
        let curb_tris = [(
            [10.0f32, 6.05, 9.94],
            [16.0, 6.05, 9.94],
            [16.0, 6.20, 10.06],
        )];
        // River channel crossing x in [20.0, 26.0], y in [4.0, 12.0] at z = 9.5 m (below terrain 10.2).
        let river_tris = [
            ([20.0f32, 4.0, 9.5], [26.0, 4.0, 9.5], [26.0, 12.0, 9.5]),
            ([20.0, 4.0, 9.5], [26.0, 12.0, 9.5], [20.0, 12.0, 9.5]),
        ];
        let sc = RoadShoulderConformer::build(&road_tris)
            .with_cliff_footprints(&cliff_aabbs)
            .with_curb_footprints(&curb_tris)
            .with_river_footprints(&river_tris);

        let mut pos = vec![
            [4.0f32, 6.3, 9.80], // 0: shallow cliff pocket (<= 0.45 m, 0.30 m out) -> lifts smoothly
            [4.0, 5.7, 9.85],    // 1: shallow cliff pocket inside road -> conforms flush to 10.0
            [4.0, 5.7, 10.20], // 2: inside padded cliff inside road above z_road -> conforms to 10.0
            [13.0, 6.25, 9.90], // 3: within 0.5 m of curb (old < 9.94) -> capped <= 9.91 (-3 cm)
            [13.0, 6.25, 9.96], // 4: within 0.5 m of curb (old >= 9.94) -> recessed <= 9.91 (-3 cm)
            [13.0, 7.20, 9.90], // 5: 1.2 m from curb (> 0.5 m) -> normal (outside lift dist)
            [23.0, 8.0, 9.60], // 6: z-fighting riverbed inside river (riv_z + 0.10) -> recessed to 9.35 (-0.15 m)
            [23.0, 5.0, 10.00], // 7: river under road asphalt -> stays flush at 10.0 (no trench)
            [26.15, 8.0, 9.60], // 8: 0.15 m river bank margin (<= 0.25 m) -> recessed to 9.35 (-0.15 m)
            [4.0, 6.3, 9.20],   // 9: 0.80 m cliff pocket near road lip (0.30 m) -> smooth lip lift
            [13.0, 6.25, 11.94], // 10: well above curb (> +1.50 m ceiling) -> not recessed to 9.91
            [4.0, 6.3, 7.50],   // 11: deep 2.50 m cliff wall -> stays unlifted at 7.50
        ];
        conform_terrain_with_conformer(&mut pos, &sc);

        assert!(
            pos[0][2] > 9.90 && pos[0][2] <= 10.0 + 1e-5,
            "shallow cliff pocket must lift smoothly, got {}",
            pos[0][2]
        );
        assert!((pos[1][2] - 10.0).abs() < 1e-5, "got {}", pos[1][2]);
        assert!((pos[2][2] - 10.0).abs() < 1e-5, "got {}", pos[2][2]);
        assert!(
            pos[3][2] <= 9.91 + 1e-5,
            "curb-adjacent terrain must stay <= curb_base - 0.03 (9.91), got {}",
            pos[3][2]
        );
        assert!(
            pos[4][2] <= 9.91 + 1e-5,
            "curb-adjacent terrain >= base must clamp <= 9.91, got {}",
            pos[4][2]
        );
        assert!(
            pos[5][2] > 9.91 + 1e-4 && pos[5][2] < 10.0,
            "1.2 m from curb must bypass curb ceiling (9.91) and lift smoothly on 2.5 m skirt, got {}",
            pos[5][2]
        );
        assert!(
            (pos[6][2] - 9.35).abs() < 1e-5,
            "river channel must recess to 9.35, got {}",
            pos[6][2]
        );
        assert!(
            (pos[7][2] - 10.0).abs() < 1e-5,
            "road/bridge crossing river must stay flush at 10.0, got {}",
            pos[7][2]
        );
        assert!(
            (pos[8][2] - 9.35).abs() < 1e-5,
            "river bank margin must recess to 9.35, got {}",
            pos[8][2]
        );
        assert!(
            pos[9][2] > 9.20 && pos[9][2] <= 10.0 + 1e-5,
            "0.80 m cliff pocket near road lip must lift smoothly without a vertical hole, got {}",
            pos[9][2]
        );
        assert!(
            pos[10][2] > 10.0,
            "terrain > 1.50 m above curb base must bypass curb ceiling (9.91) and follow shoulder feather, got {}",
            pos[10][2]
        );
        assert!(
            (pos[11][2] - 7.50).abs() < 1e-5,
            "deep 2.50 m cliff drop must remain unlifted, got {}",
            pos[11][2]
        );
    }

    #[test]
    fn tunnel_roof_guards_preserve_outer_edge_and_wall_roof_and_cull_bore_tris() {
        // Road x in [0, 20], y in [0, 6], z = 10.0; tunnel portal/buried bore covers x in [0, 10].
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [20.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let tunnel_tris = [
            ([0.0f32, 0.0, 10.0], [10.0, 0.0, 10.0], [10.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [10.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let tunnel_shell_roof_tris = [
            ([0.0f32, 0.0, 16.0], [10.0, 0.0, 16.0], [10.0, 6.0, 16.0]),
            ([0.0, 0.0, 16.0], [10.0, 6.0, 16.0], [0.0, 6.0, 16.0]),
        ];
        // Retaining wall along the outer road edge y = 6.0, z in [10.0, 16.0] (reproduces fr_10).
        let wall_tris = [([0.0f32, 6.0, 10.0], [12.0, 6.0, 10.0], [12.0, 6.0, 16.0])];
        let sc = RoadShoulderConformer::build(&road_tris)
            .with_wall_footprint_tris(&wall_tris)
            .with_tunnel_zone_tris(&tunnel_shell_roof_tris)
            .with_buried_tunnel_road_tris(&tunnel_tris);

        // fr_10: roof vertex 0.05 m outside road edge AND wall-adjacent roof vertex at 0.35 m
        // must both stay untouched at 16.0 m instead of slamming down to road Z (10.0 / 9.8 m).
        let mut roof_verts = vec![[5.0f32, 6.05, 16.0], [5.0, 6.35, 16.0]];
        conform_terrain_with_conformer(&mut roof_verts, &sc);
        assert!(
            (roof_verts[0][2] - 16.0).abs() < 1e-5,
            "got {:?}",
            roof_verts[0]
        );
        assert!(
            (roof_verts[1][2] - 16.0).abs() < 1e-5,
            "got {:?}",
            roof_verts[1]
        );

        // Tunnel-bore culling: fr_10 hanging portal curtain (wall-adjacent roof vert 0.35 m
        // outside road connected to road-level interior vert) AND it_10 road-to-roof spike
        // triangle inside the tunnel must both be culled; roof, overburden hillside above the
        // shell roof (16.2..19.0 m), and open-air steep cliff outside the tunnel zone must survive.
        let positions = vec![
            [5.0f32, 6.35, 16.0], // 0: fr_10 roof vert 0.35 m outside road
            [4.0, 4.0, 10.0],     // 1: road floor inside tunnel
            [6.0, 4.0, 10.0],     // 2: road floor inside tunnel
            [5.0, 3.0, 13.0],     // 3: it_10 spike tip +3.0 m above road center
            [4.0, 3.0, 16.0],     // 4: pure tunnel roof
            [6.0, 3.0, 16.0],     // 5: pure tunnel roof
            [5.0, 5.0, 16.2],     // 6: pure tunnel roof
            [18.0, 5.0, 10.0],    // 7: open-air road edge (outside tunnel zone)
            [18.0, 7.0, 18.0],    // 8: open-air vertical cliff 1.0 m outside road
            [19.5, 5.0, 10.0],    // 9: open-air road edge
            [3.0, 2.0, 16.2],     // 10: overburden hillside above shell roof
            [7.0, 2.0, 16.4],     // 11: overburden hillside above shell roof
            [5.0, 4.5, 19.0],     // 12: overburden hillside crest (+3.0 m above roof)
        ];
        let tris = [
            [0, 1, 2],    // 0: fr_10 hanging portal curtain -> CULL
            [1, 2, 3],    // 1: it_10 upward floor spike -> CULL
            [4, 5, 6],    // 2: pure tunnel roof -> KEEP
            [7, 8, 9],    // 3: open-air vertical roadside cliff -> KEEP
            [10, 11, 12], // 4: overburden hillside above shell roof -> KEEP
        ];
        let mut layers = [0u8; 5];
        assert_eq!(
            sc.cull_tunnel_bore_tri_layers(&positions, &tris, &mut layers),
            2
        );
        assert_ne!(layers[0] & 0x80, 0, "fr_10 portal curtain must be culled");
        assert_ne!(layers[1] & 0x80, 0, "it_10 floor spike must be culled");
        assert_eq!(layers[2] & 0x80, 0, "pure tunnel roof must remain");
        assert_eq!(layers[3] & 0x80, 0, "open-air cliff must not be culled");
        assert_eq!(
            layers[4] & 0x80,
            0,
            "overburden hillside above tunnel shell roof must not be culled"
        );

        // Visual Section 0 standard tile baker must drop the exact same 2 piercing triangles.
        let tiles =
            bake_terrain_tiles_with_conformer(&positions, &tris, &[0u8; 5], [0.0; 3], Some(&sc));
        let emitted_tris: usize = tiles.iter().map(|t| t.indices.len() / 3).sum();
        assert_eq!(
            emitted_tris, 3,
            "roof, overburden hillside, and open-air cliff should remain"
        );
    }

    #[test]
    fn junction_conformer_overlaps_up_to_60cm_without_dropping_bridges() {
        let lower_and_upper = vec![
            ([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [20.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
            // 0.50 m diagonal overlapping ramp (jp_03 scale: > old 0.35 m cap, <= 0.60 m).
            ([8.0, 6.25, 10.50], [12.0, 3.0, 10.50], [14.0, 9.0, 10.50]),
            // 4.0 m bridge overpass stays untouched.
            ([2.0, 6.20, 14.0], [5.0, 3.0, 14.0], [5.0, 9.0, 14.0]),
        ];
        let conf = PrmJunctionConformer::build_with_priorities(&[(true, lower_and_upper)], &[0]);
        let p0 = conf.conform_point(0, [8.0, 6.25, 10.50]);
        assert!(
            (p0[2] - 10.0).abs() <= 0.02,
            "0.50 m overlap must ramp down, got {p0:?}"
        );
        assert!((conf.conform_point(0, [2.0, 6.20, 14.0])[2] - 14.0).abs() < 1e-5);
    }

    #[test]
    fn adaptive_05m_tile_bake_culls_tunnel_bore_tris() {
        use wrcg_formats::terrain_extract::{
            PWS_TILE_VERTS, PwsFineHeightMap, PwsFineHeightTile, PwsNode,
        };
        let road_tris = [
            ([0.0f32, 2.0, 10.0], [16.0, 2.0, 10.0], [16.0, 8.0, 10.0]),
            ([0.0, 2.0, 10.0], [16.0, 8.0, 10.0], [0.0, 8.0, 10.0]),
        ];
        let tunnel_tris = [
            ([0.0f32, 2.0, 10.0], [8.0, 2.0, 10.0], [8.0, 8.0, 10.0]),
            ([0.0, 2.0, 10.0], [8.0, 8.0, 10.0], [0.0, 8.0, 10.0]),
        ];
        let sc =
            RoadShoulderConformer::build(&road_tris).with_buried_tunnel_road_tris(&tunnel_tris);
        let (raw_pos, tris, layers) = build_2m_grid(64, 64, 0.0, 0.0, |x, y| {
            if (2.0..=5.0).contains(&x) && (2.0..=8.0).contains(&y) {
                16.0
            } else {
                10.0
            }
        });
        let mut heights = vec![10.0f32; PWS_TILE_VERTS * PWS_TILE_VERTS];
        for gy in 0..PWS_TILE_VERTS {
            let y = gy as f32 * 0.5;
            for gx in 0..PWS_TILE_VERTS {
                let x = gx as f32 * 0.5;
                if (2.0..=5.0).contains(&x) && (2.0..=8.0).contains(&y) {
                    heights[gy * PWS_TILE_VERTS + gx] = 16.0;
                }
            }
        }
        let fine_tiles_05m = PwsFineHeightMap::from_tiles(vec![PwsFineHeightTile {
            node: PwsNode {
                index: 1,
                level: 7,
                x0_m: 0.0,
                y0_m: 0.0,
                size_m: 32.0,
                offset: 0,
                compressed_size: 1,
            },
            heights,
        }]);
        let terrain = empty_terrain_with_fine_map(fine_tiles_05m);
        let mut conformed = raw_pos;
        conform_terrain_with_conformer(&mut conformed, &sc);
        let mut probe_layers = layers.clone();
        assert!(
            sc.cull_tunnel_bore_tri_layers(&conformed, &tris, &mut probe_layers) > 0,
            "test setup must contain at least one tunnel-bore piercing triangle"
        );
        let tiles = bake_terrain_tiles_adaptive_05m(&AdaptiveTerrainBakeInput {
            terrain: &terrain,
            visual_positions_2m_m: &conformed,
            triangles_2m: &tris,
            tri_layers_2m: &layers,
            conformer: Some(&sc),
            section1_conformer: None,
            road_tris_m: &road_tris,
            wall_tris_m: &[],
            cliff_footprints: &[],
            shift_m: [0.0; 3],
        });
        assert!(!tiles.is_empty());
        for tile in &tiles {
            for tri in tile.indices.as_chunks::<3>().0 {
                let p = |i: u32| {
                    let v = tile.positions_cm[i as usize];
                    [v[0] * 0.01, -v[1] * 0.01, v[2] * 0.01]
                };
                assert!(
                    !sc.tri_pierces_tunnel_bore(p(tri[0]), p(tri[1]), p(tri[2])),
                    "adaptive tile emitted a tunnel-bore piercing triangle"
                );
            }
        }
    }

    #[test]
    fn fr07_river_conform_tapers_bank_and_preserves_dry_sandy_banks() {
        let river_tris = [
            ([0.0f32, 0.0, 10.0], [10.0, 0.0, 10.0], [10.0, 10.0, 10.0]),
            ([0.0, 0.0, 10.0], [10.0, 10.0, 10.0], [0.0, 10.0, 10.0]),
        ];
        let sc = RoadShoulderConformer::build(&[]).with_river_footprints(&river_tris);
        let mut pos = vec![
            [5.0f32, 5.0, 10.10], // 0: z-fighting bed (riv_z + 0.10) -> recessed to 9.85
            [5.0, 5.0, 10.30],    // 1: mid-taper (riv_z + 0.30) -> smoothly blended to 10.075
            [5.0, 5.0, 10.45],    // 2: taper ceiling (riv_z + 0.45) -> untouched
            [5.0, 5.0, 11.50],    // 3: dry sandy bank (riv_z + 1.50) -> 0 m drop
            [5.0, 5.0, 12.40],    // 4: higher dry bank (riv_z + 2.40) -> 0 m drop
            [10.15, 5.0, 10.10],  // 5: within 0.25 m bank margin -> recessed to 9.85
            [10.80, 5.0, 10.10],  // 6: outside 0.25 m margin -> untouched
        ];
        conform_terrain_with_conformer(&mut pos, &sc);
        assert!((pos[0][2] - 9.85).abs() < 1e-5, "got {}", pos[0][2]);
        assert!(
            (pos[1][2] - 10.075).abs() < 1e-5,
            "mid-taper must blend smoothly to 10.075, got {}",
            pos[1][2]
        );
        assert!((pos[2][2] - 10.45).abs() < 1e-5, "got {}", pos[2][2]);
        assert!(
            (pos[3][2] - 11.50).abs() < 1e-5,
            "dry bank +1.5 m must not drop, got {}",
            pos[3][2]
        );
        assert!(
            (pos[4][2] - 12.40).abs() < 1e-5,
            "dry bank +2.4 m must not drop, got {}",
            pos[4][2]
        );
        assert!((pos[5][2] - 9.85).abs() < 1e-5, "got {}", pos[5][2]);
        assert!(
            (pos[6][2] - 10.10).abs() < 1e-5,
            "point outside 0.25 m margin must stay untouched, got {}",
            pos[6][2]
        );
    }

    #[test]
    fn fr10_tunnel_arch_overburden_shard_culled_while_solid_roof_kept() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [20.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let tunnel_tris = [
            ([0.0f32, 0.0, 10.0], [10.0, 0.0, 10.0], [10.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [10.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let sc =
            RoadShoulderConformer::build(&road_tris).with_buried_tunnel_road_tris(&tunnel_tris);
        // A: keystone shard spanning dz = [2.2 .. 6.0] inside tunnel bore -> CULL
        assert!(sc.tri_pierces_tunnel_bore([3.0, 2.0, 12.2], [6.0, 2.0, 16.0], [4.5, 4.5, 14.5]));
        // B: solid roof overburden spanning dz = [5.5 .. 8.0] inside tunnel bore -> KEEP
        assert!(!sc.tri_pierces_tunnel_bore([3.0, 2.0, 15.5], [6.0, 2.0, 18.0], [4.5, 4.5, 16.5]));
        // C: dipping arch shard spanning dz = [1.4 .. 3.6] inside tunnel bore -> CULL
        assert!(sc.tri_pierces_tunnel_bore([3.0, 2.0, 11.4], [6.0, 2.0, 13.6], [4.5, 4.5, 12.8]));
        // D: open-air cliff spanning dz = [2.2 .. 6.0] outside tunnel zone -> KEEP
        assert!(!sc.tri_pierces_tunnel_bore(
            [17.0, 2.0, 12.2],
            [19.0, 2.0, 16.0],
            [18.0, 4.5, 14.5]
        ));
    }

    #[test]
    fn fr10_lv7_05m_narrow_span_tunnel_arch_shard_culled() {
        // Exact micro-probe geometry from fr_10 FR_TUNNEL_01: 0.5 m lv7 sub-triangle with
        // dz = [4.13, 4.93, 4.76] m (span = 0.78 m < TUNNEL_BORE_MIN_SPAN_M = 1.3 m).
        let road_z = 382.84_f32;
        let road_tris = [
            (
                [1120.0, -365.0, road_z],
                [1150.0, -365.0, road_z],
                [1150.0, -350.0, road_z],
            ),
            (
                [1120.0, -365.0, road_z],
                [1150.0, -350.0, road_z],
                [1120.0, -350.0, road_z],
            ),
        ];
        let tunnel_tris = [
            (
                [1125.0, -362.0, road_z],
                [1138.0, -362.0, road_z],
                [1138.0, -352.0, road_z],
            ),
            (
                [1125.0, -362.0, road_z],
                [1138.0, -352.0, road_z],
                [1125.0, -352.0, road_z],
            ),
        ];
        let sc =
            RoadShoulderConformer::build(&road_tris).with_buried_tunnel_road_tris(&tunnel_tris);
        // Narrow-span 0.5 m hanging arch shard inside FR_TUNNEL_01 -> CULL.
        assert!(sc.tri_pierces_tunnel_bore(
            [1130.50, -356.50, 386.97],
            [1131.00, -356.50, 387.75],
            [1130.50, -357.00, 387.60],
        ));
        // Flat solid overburden strictly above TUNNEL_ARCH_CEILING_M (4.8 m) -> KEEP.
        assert!(!sc.tri_pierces_tunnel_bore(
            [1130.50, -356.50, road_z + 5.1],
            [1131.00, -356.50, road_z + 5.3],
            [1130.50, -357.00, road_z + 5.2],
        ));
        // Same narrow-span shard outside tunnel zone -> KEEP.
        assert!(!sc.tri_pierces_tunnel_bore(
            [1146.50, -356.50, 386.97],
            [1147.00, -356.50, 387.75],
            [1146.50, -357.00, 387.60],
        ));
    }

    #[test]
    fn fr10_lv7_05m_hole_bit_culled_without_affecting_solid_neighbor() {
        use wrcg_formats::terrain_extract::{
            PWS_SPLAT_DIM, PWS_TILE_VERTS, PwsFineHeightMap, PwsFineHeightTile, PwsNode,
            PwsSplatTile,
        };
        // Verify bake_terrain_tiles_adaptive_05m honors explicit lv7 0x80 hole bit (0x81) even
        // when the parent 2 m tri_layers_2m has no 0x80 bit, without turning 0xFF into a hole.
        let (raw_pos, tris, layers) = build_2m_grid(64, 64, 0.0, 0.0, |_x, _y| 10.0);
        let fine_tiles_05m = PwsFineHeightMap::from_tiles(vec![PwsFineHeightTile {
            node: PwsNode {
                index: 1,
                level: 7,
                x0_m: 0.0,
                y0_m: 0.0,
                size_m: 32.0,
                offset: 0,
                compressed_size: 1,
            },
            heights: vec![10.0f32; PWS_TILE_VERTS * PWS_TILE_VERTS],
        }]);
        let mut splat = vec![[1u8, 0xFFu8, 0u8]; PWS_SPLAT_DIM * PWS_SPLAT_DIM];
        // Mark the single 0.5 m cell x=[4.0, 4.5], y=[4.0, 4.5] with hole bit 0x81.
        let hole_col = 2 + 8; // 4.0 / 0.5 = 8
        let hole_row = 2 + 55; // (32.0 - 4.5) / 0.5 = 55
        splat[hole_row * PWS_SPLAT_DIM + hole_col] = [0x81, 0x01, 255];
        let mut terrain = empty_terrain_with_fine_map(fine_tiles_05m);
        terrain.splat_tiles.push(PwsSplatTile {
            node: PwsNode {
                index: 1,
                level: 7,
                x0_m: 0.0,
                y0_m: 0.0,
                size_m: 32.0,
                offset: 0,
                compressed_size: 1,
            },
            splat,
        });
        let local_road = [
            ([2.0f32, 2.0, 10.0], [8.0, 2.0, 10.0], [8.0, 8.0, 10.0]),
            ([2.0, 2.0, 10.0], [8.0, 8.0, 10.0], [2.0, 8.0, 10.0]),
        ];
        let tiles = bake_terrain_tiles_adaptive_05m(&AdaptiveTerrainBakeInput {
            terrain: &terrain,
            visual_positions_2m_m: &raw_pos,
            triangles_2m: &tris,
            tri_layers_2m: &layers,
            conformer: None,
            section1_conformer: None,
            road_tris_m: &local_road,
            wall_tris_m: &[],
            cliff_footprints: &[],
            shift_m: [0.0; 3],
        });
        assert_eq!(tiles.len(), 1);
        let tile = &tiles[0];
        let mut hole_emitted = 0usize;
        let mut solid_neighbor_emitted = 0usize;
        for tri in tile.indices.as_chunks::<3>().0 {
            let p = |i: u32| {
                let v = tile.positions_cm[i as usize];
                [v[0] * 0.01, -v[1] * 0.01]
            };
            let [a, b, c] = [p(tri[0]), p(tri[1]), p(tri[2])];
            let cx = (a[0] + b[0] + c[0]) / 3.0;
            let cy = (a[1] + b[1] + c[1]) / 3.0;
            if (4.0..4.5).contains(&cx) && (4.0..4.5).contains(&cy) {
                hole_emitted += 1;
            } else if (4.5..5.0).contains(&cx) && (4.0..4.5).contains(&cy) {
                solid_neighbor_emitted += 1;
            }
        }
        assert_eq!(
            hole_emitted, 0,
            "0.5 m sub-triangles carrying lv7 hole bit 0x81 must be skipped"
        );
        assert_eq!(
            solid_neighbor_emitted, 2,
            "neighboring non-hole 0.5 m sub-triangles (with 0xFF secondary) must remain"
        );
    }

    #[test]
    fn snow_tone_harmonizes_warm_snowbank_to_cool_sky_snow() {
        let mut rgb = [206u8, 200, 184].repeat(64);
        tone_snow_rgb(&mut rgb);
        let [r, g, b] = [f32::from(rgb[0]), f32::from(rgb[1]), f32::from(rgb[2])];
        assert!(
            b > g && g > r,
            "toned snowbank must match cool blue-white snow (B > G > R), got {r},{g},{b}"
        );
        let lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0;
        assert!(
            (lum - SNOW_TARGET_SRGB_MEAN).abs() < 0.02,
            "toned snowbank lum must stay near {SNOW_TARGET_SRGB_MEAN}, got {lum}"
        );
        let r_over_g = r / g;
        let b_over_g = b / g;
        assert!(
            (r_over_g - 192.0 / 212.0).abs() < 0.03 && (b_over_g - 222.0 / 212.0).abs() < 0.03,
            "snowbank chroma ratios must match cool target [192,212,222], got R/G={r_over_g:.3} B/G={b_over_g:.3}"
        );
    }

    #[test]
    fn battered_4m_retaining_wall_recesses_mid_face_bulge_and_protects_crest_backfill() {
        // 4 m-tall 70-degree battered wall: toe at y = 6.0 (z = 10.0), crest at y = 7.456 (z = 14.0).
        let batter = 4.0 / 70.0f32.to_radians().tan();
        let crest_y = 6.0 + batter;
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [20.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let wall_tris = [
            (
                [0.0f32, 6.0, 10.0],
                [20.0, 6.0, 10.0],
                [20.0, crest_y, 14.0],
            ),
            (
                [0.0, 6.0, 10.0],
                [20.0, crest_y, 14.0],
                [0.0, crest_y, 14.0],
            ),
        ];
        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        let mut pts = vec![
            // Bulge poking through lower battered face at height 2 m (wall face is at y = 6.728).
            [10.0f32, 6.45, 12.0],
            // Tall wall (> 2.5 m) toe-grazing bulge at rd = 0.10 m, below crest - 0.50 (13.5).
            [10.0, 6.10, 12.8],
            // Genuine backfill behind the battered face at height 2 m (y = 7.10 > 6.728).
            [10.0, 7.10, 12.0],
            // Elevated yard above the wall crest (>= 13.5).
            [10.0, crest_y + 0.25, 14.1],
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        assert!(
            pts[0][2] <= 9.80 + 1e-4,
            "mid-face bulge on 4 m battered wall must recess <= 9.80, got {}",
            pts[0][2]
        );
        assert!(
            pts[1][2] <= 9.80 + 1e-4,
            "toe-grazing bulge inside rd <= 0.15 m must recess <= 9.80, got {}",
            pts[1][2]
        );
        assert!(
            (pts[2][2] - 12.0).abs() < 1e-5,
            "backfill behind battered face plane must stay untouched, got {}",
            pts[2][2]
        );
        assert!(
            (pts[3][2] - 14.1).abs() < 1e-5,
            "elevated yard above crest must stay untouched, got {}",
            pts[3][2]
        );
    }

    #[test]
    fn curb_ceiling_clamps_all_conform_branches_including_road_interior() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [20.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let curb_tris = [(
            [4.0f32, 5.80, 9.98],
            [16.0, 5.80, 9.98],
            [16.0, 6.20, 10.04],
        )];
        let sc = RoadShoulderConformer::build(&road_tris).with_curb_footprints(&curb_tris);
        let mut pts = vec![
            // rd = 0.00 m inside road overlap: previously lifted flush to z_road = 10.0.
            [10.0f32, 5.90, 9.95],
            // Feather branch (old_z > road_z = 10.0, outside road edge at y = 6.20).
            [10.0, 6.25, 10.30],
            // Lift branch (old_z < road_z = 10.0, outside road edge at y = 6.20).
            [10.0, 6.25, 9.85],
            // Far above curb ceiling (old_z > curb_base + 1.50 = 11.48) -> untouched by curb cap.
            [10.0, 6.25, 11.80],
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        let ceiling = 9.98 - CONFORM_CURB_RECESS_M;
        for (idx, p) in pts[..3].iter().enumerate() {
            assert!(
                p[2] <= ceiling + 1e-5,
                "branch {idx} at {p:?} exceeded curb ceiling {ceiling}"
            );
        }
        assert!(
            pts[3][2] > 10.0,
            "high terrain > 1.5 m above curb must bypass curb ceiling, got {}",
            pts[3][2]
        );
    }

    #[test]
    fn prm_junction_conformer_four_way_coplanar_never_cascades() {
        let quad = |x0: f32, x1: f32, y0: f32, y1: f32, z: f32| {
            vec![
                ([x0, y0, z], [x1, y0, z], [x1, y1, z]),
                ([x0, y0, z], [x1, y1, z], [x0, y1, z]),
            ]
        };
        let assets = vec![
            (true, quad(0.0, 12.0, 0.0, 12.0, 10.0)), // rank 0: crossroad
            (true, quad(2.0, 10.0, -4.0, 10.0, 10.0)), // rank 1: road A
            (true, quad(-4.0, 10.0, 2.0, 10.0, 10.0)), // rank 2: road B
            (true, quad(2.0, 16.0, 2.0, 10.0, 10.0)), // rank 3: road C
        ];
        let conf = PrmJunctionConformer::build(&assets);
        let center = [6.0f32, 6.0, 10.0];
        let zs: Vec<f32> = (0..4).map(|i| conf.conform_point(i, center)[2]).collect();
        let min_z = zs.iter().copied().fold(f32::INFINITY, f32::min);
        let max_z = zs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_z - min_z <= 0.004 + 1e-5,
            "4-way coplanar junction cascaded beyond 4 mm: zs={zs:?}"
        );
        assert!((zs[0] - 10.0).abs() < 1e-6);
        // Ranks 1..3 keep tiny monotonic non-cascading stagger within 1.0..=3.0 mm.
        assert!(zs[1] < zs[0] && zs[2] < zs[1] && zs[3] < zs[2]);
    }

    #[test]
    fn prm_junction_conformer_preserves_welded_sloped_t_junction_and_ramp() {
        // Reproduces JP_JAPAN BUG3 (SS1_CROSSROAD_01 + sloped SS1_ROAD_04/05),
        // JP_08 3-asset transitive chain, and JP_03 steep welded ramp overhanging chord.
        let crossroad = vec![
            ([0.0f32, 0.0, 10.0], [6.0, 0.0, 10.0], [5.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [5.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
            ([6.0, 0.0, 10.0], [6.0, 6.0, 10.0], [5.0, 6.0, 10.0]),
            // Outer chord triangle sweeping slightly beneath welded ramp side.
            ([6.0, 0.0, 10.0], [7.5, 0.0, 9.9], [6.0, 6.0, 10.0]),
        ];
        // Sloped ROAD_04 (11% grade) welded flush along x = 6.0, y in [0, 6], z = 10.0.
        let road_04 = vec![
            (
                [6.0f32, 0.0, 10.0],
                [6.93, 0.0, 10.103],
                [6.93, 6.0, 10.103],
            ),
            ([6.0, 0.0, 10.0], [6.93, 6.0, 10.103], [6.0, 6.0, 10.0]),
        ];
        // Sloped ROAD_05 (3.5% grade) welded flush along y = 0.0, x in [0, 6], z = 10.0.
        let road_05 = vec![
            (
                [0.0f32, 0.0, 10.0],
                [0.0, -0.67, 10.023],
                [6.0, -0.67, 10.023],
            ),
            ([0.0, 0.0, 10.0], [6.0, -0.67, 10.023], [6.0, 0.0, 10.0]),
        ];
        // Steep 20% ramp (OFFROAD_03) welded along y = 6.0, x in [0, 5] plus overhang at (2.5,5.2).
        let ramp = vec![
            ([0.0f32, 6.0, 10.0], [5.0, 6.0, 10.0], [5.0, 7.0, 10.20]),
            ([0.0, 6.0, 10.0], [5.0, 7.0, 10.20], [0.0, 7.0, 10.20]),
            ([0.0, 6.0, 10.0], [2.5, 5.2, 10.40], [5.0, 6.0, 10.0]),
        ];
        // Transitive 3rd asset welded to crossroad corner (5..6, y=6.0), sloping down outward.
        let offroad_10 = vec![
            ([5.0f32, 6.0, 10.0], [6.0, 6.0, 10.0], [6.0, 6.9, 9.75]),
            ([5.0, 6.0, 10.0], [6.0, 6.9, 9.75], [5.0, 6.9, 9.75]),
        ];
        let conf = PrmJunctionConformer::build_with_priorities(
            &[
                (true, crossroad),
                (true, road_04),
                (true, road_05),
                (false, ramp),
                (false, offroad_10),
            ],
            &[0, 1, 2, 3, 4],
        );
        let checks = [
            (0, [6.0, 0.0, 10.0]),
            (0, [6.0, 6.0, 10.0]),
            (1, [6.93, 0.0, 10.103]),
            (1, [6.93, 3.0, 10.103]),
            (1, [6.93, 6.0, 10.103]),
            (2, [0.0, -0.67, 10.023]),
            (2, [3.0, -0.67, 10.023]),
            (3, [2.5, 5.2, 10.40]),
            (4, [6.0, 6.9, 9.75]),
        ];
        for (ai, p) in checks {
            let got = conf.conform_point(ai, p);
            let drop = (got[2] - p[2]).abs();
            assert!(
                drop <= 0.0025,
                "welded seam asset={ai} p={p:?} shifted by {drop:.4} m -> {got:?}"
            );
        }
    }

    #[test]
    fn cliff_adjacent_sunken_shoulder_fades_smoothly_and_preserves_deep_drops() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [20.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let sc = RoadShoulderConformer::build(&road_tris)
            .with_cliff_footprints(&[([0.0f32, 5.5], [20.0, 12.0])]);
        let mut pts = vec![
            [10.0f32, 6.20, 9.42], // 0: 0.58 m deficit (<= 0.65 m), 0.20 m out -> lifts smoothly
            [10.0, 6.20, 9.25],    // 1: 0.75 m deficit at road lip (0.20 m) -> smooth lip lift
            [10.0, 7.05, 8.90],    // 2: 1.10 m deficit at 1.05 m -> partial fade in [0.65, 1.55]
            [10.0, 6.20, 7.50],    // 3: deep 2.50 m cliff drop at 0.20 m -> stays suppressed
            [10.0, 7.10, 8.40],    // 4: 1.60 m deficit at 1.10 m (>= 1.55 m) -> stays suppressed
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        assert!(
            pts[0][2] > 9.90 && pts[0][2] <= 10.0 + 1e-5,
            "gentle sunken cliff pocket (<= 0.65 m) must lift smoothly, got {}",
            pts[0][2]
        );
        assert!(
            pts[1][2] > 9.85 && pts[1][2] <= 10.0 + 1e-5,
            "road-lip cliff pocket (0.75 m at 0.20 m) must lift smoothly without a hole, got {}",
            pts[1][2]
        );
        assert!(
            pts[2][2] > 8.90 && pts[2][2] < 9.45,
            "outer cliff fade (1.10 m at 1.05 m) must lift partially, got {}",
            pts[2][2]
        );
        assert!(
            (pts[3][2] - 7.50).abs() < 1e-5,
            "deep cliff drop (2.50 m) must stay unlifted, got {}",
            pts[3][2]
        );
        assert!(
            (pts[4][2] - 8.40).abs() < 1e-5,
            "outer cliff drop (1.60 m at 1.10 m) must stay unlifted, got {}",
            pts[4][2]
        );
    }

    #[test]
    fn wall_toe_band_prefers_front_face_over_closer_pilaster_side_and_curb_margin_65cm() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [20.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        // Main retaining wall bay along y = 6.20 (toe 10.0, crest 13.0) plus a perpendicular
        // pilaster side cheek at x = 10.0 whose uphill normal points +X.
        let main_wall = ([6.0f32, 6.20, 10.0], [14.0, 6.20, 10.0], [14.0, 6.60, 13.0]);
        let pilaster_side = (
            [10.0f32, 6.00, 10.0],
            [10.0, 6.35, 10.0],
            [10.30, 6.35, 13.0],
        );
        let curb_tris = [([15.0f32, 6.0, 10.0], [19.0, 6.0, 10.0], [19.0, 6.0, 10.12])];
        let sc = RoadShoulderConformer::build(&road_tris)
            .with_wall_footprint_tris(&[main_wall, pilaster_side])
            .with_curb_footprints(&curb_tris);
        let mut pts = vec![
            // Closer to pilaster cheek (x=10.10, +0.10 behind cheek) yet in front of main wall
            // face (y=6.12 < 6.20) inside the toe band -> must recess <= 9.80.
            [10.10f32, 6.12, 10.60],
            // Elevated yard above wall crest - 0.50 -> must stay protected.
            [10.10, 6.50, 12.80],
            // 0.60 m behind curb (inside padded 0.65 m margin) -> must clamp <= 9.97.
            [17.0, 6.60, 10.25],
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        assert!(
            pts[0][2] <= 9.80 + 1e-4,
            "pilaster corner toe poke must recess <= 9.80, got {}",
            pts[0][2]
        );
        assert!(
            (pts[1][2] - 12.80).abs() < 1e-5,
            "crest yard must stay protected, got {}",
            pts[1][2]
        );
        assert!(
            pts[2][2] <= 10.0 - CONFORM_CURB_RECESS_M + 1e-5,
            "0.60 m curb-edge vertex must recess below curb base, got {}",
            pts[2][2]
        );
    }

    #[test]
    fn rendered_tiles_sampler_matches_adaptive_05m_verge_within_1mm() {
        use wrcg_formats::terrain_extract::{
            PWS_TILE_VERTS, PwsFineHeightMap, PwsFineHeightTile, PwsNode,
        };
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [16.0, 0.0, 10.0], [16.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [16.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        // Steep 0.5 m verge dip just outside the road: 2 m bilinear overshoots by ~0.20 m at x=7.0.
        let mut heights = vec![10.0f32; PWS_TILE_VERTS * PWS_TILE_VERTS];
        for row in 0..PWS_TILE_VERTS {
            let y = 32.0 - row as f32 * 0.5;
            for col in 0..PWS_TILE_VERTS {
                let x = col as f32 * 0.5;
                if (6.5..=7.5).contains(&y) && x >= 0.0 {
                    heights[row * PWS_TILE_VERTS + col] = 9.60;
                }
            }
        }
        let fine = PwsFineHeightMap::from_tiles(vec![PwsFineHeightTile {
            node: PwsNode {
                index: 1,
                level: 7,
                x0_m: 0.0,
                y0_m: 0.0,
                size_m: 32.0,
                offset: 0,
                compressed_size: 1,
            },
            heights,
        }]);
        let (mut pos_2m, tris_2m, layers_2m) = build_2m_grid(64, 64, 0.0, 0.0, |x, y| {
            fine.sample_height_05m(x, y).unwrap_or(10.0)
        });
        let sc = RoadShoulderConformer::build(&road_tris);
        conform_terrain_with_conformer(&mut pos_2m, &sc);
        let terrain = empty_terrain_with_fine_map(fine);
        let shift = [4.0, 2.0, 1.0];
        let tiles = bake_terrain_tiles_adaptive_05m(&AdaptiveTerrainBakeInput {
            terrain: &terrain,
            visual_positions_2m_m: &pos_2m,
            triangles_2m: &tris_2m,
            tri_layers_2m: &layers_2m,
            conformer: Some(&sc),
            section1_conformer: None,
            road_tris_m: &road_tris,
            wall_tris_m: &[],
            cliff_footprints: &[],
            shift_m: shift,
        });
        let rendered = TerrainSurfaceSampler::build_from_rendered_tiles(&tiles, shift);
        let coarse = TerrainSurfaceSampler::build(&pos_2m, &tris_2m, &layers_2m);
        let expected = sc.eval_visual_height(8.0, 7.0, 9.60);
        let got = rendered
            .sample_rendered_height_m(8.0, 7.0)
            .expect("rendered sample");
        let coarse_z = coarse.sample_z(8.0, 7.0).expect("coarse sample");
        assert!(
            (coarse_z - expected).abs() > 0.10,
            "test setup must show coarse 2 m overshoot: coarse={coarse_z}, expected={expected}"
        );
        assert!(
            (got - expected).abs() < 0.001,
            "rendered 0.5 m sampler mismatch: got={got}, expected={expected}"
        );
    }

    #[test]
    fn shoulder_lift_ramp_is_continuous_across_065_and_110_and_leaves_bridges_untouched() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [20.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let normal_sc = RoadShoulderConformer::build(&road_tris);
        let cliff_sc = RoadShoulderConformer::build(&road_tris)
            .with_cliff_footprints(&[([0.0f32, 5.5], [20.0, 12.0])]);

        for (label, sc, dists) in [
            ("normal", &normal_sc, [0.0f32, 0.25, 0.80]),
            ("cliff", &cliff_sc, [0.0f32, 0.25, 1.05]),
        ] {
            for dist in dists {
                let mut prev_z: Option<f32> = None;
                for step in 0..=52 {
                    let deficit = step as f32 * 0.05; // 0.00..=2.60 m
                    let old_z = 10.0 - deficit;
                    let z = sc.eval_shoulder_edge_height(10.0, 6.0 + dist, old_z, dist, 10.0);
                    if let Some(pz) = prev_z {
                        let jump = (z - pz).abs();
                        assert!(
                            jump <= 0.25,
                            "{label} shoulder dist={dist:.2} jumped {jump:.3} m across deficit {:.2}->{deficit:.2}",
                            deficit - 0.05
                        );
                    }
                    if dist == 0.0 {
                        let inside_z = sc
                            .eval_point_with_options(
                                10.0,
                                5.99,
                                old_z,
                                ShoulderConformMode::Terrain,
                            )
                            .0;
                        assert!(
                            (z - inside_z).abs() < 1e-5,
                            "{label} lip mismatch at deficit={deficit:.2}: shoulder={z}, inside={inside_z}"
                        );
                    }
                    if deficit >= 2.50 {
                        assert!(
                            (z - old_z).abs() < 1e-5,
                            "{label} tall bridge/cliff deficit={deficit:.2} must not lift, got {z} vs {old_z}"
                        );
                    }
                    prev_z = Some(z);
                }
            }
        }
    }

    #[test]
    fn high_snowbank_embankment_does_not_carve_trough_behind_125cm_skirt() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [20.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let distances = [0.0f32, 0.25, 0.50, 1.00, 1.25, 1.50, 2.00, 2.50];
        let mut bank_pos: Vec<[f32; 3]> =
            distances.iter().map(|&d| [10.0, 6.0 + d, 11.50]).collect();
        conform_terrain_to_roads(&mut bank_pos, &road_tris);

        assert!((bank_pos[0][2] - 10.0).abs() < 1e-5, "d=0 stays flush");
        let lift_frac_25cm = (bank_pos[1][2] - 10.0) / 1.50;
        assert!(
            lift_frac_25cm > 0.0 && lift_frac_25cm < 0.12,
            "smoothstep skirt at d=0.25 m must lift < 12% of excess (was 36%), got {lift_frac_25cm:.4}"
        );
        assert!(
            bank_pos[2][2] > 10.50,
            "0.5 m behind road should retain embankment rise under smoothstep01, got {}",
            bank_pos[2][2]
        );
        assert!(
            bank_pos[3][2] > 11.30,
            "1.0 m behind road should retain ~90% embankment rise, got {}",
            bank_pos[3][2]
        );
        for (idx, &d) in distances[4..].iter().enumerate() {
            let z = bank_pos[idx + 4][2];
            assert!(
                (z - 11.50).abs() < 1e-5,
                "snowbank at d={d:.2} m must not be excavated downward, got {z}"
            );
        }
        for w in bank_pos[..5].windows(2) {
            assert!(
                w[1][2] > w[0][2],
                "bank skirt must rise monotonically: {w:?}"
            );
        }
    }

    #[test]
    fn buried_wall_foot_at_road_lip_never_yanks_shoulder_into_death_hole() {
        // Reproduces both:
        // - es_06 right inner curve: road-side shoulder between asphalt and stone parapet wall
        //   (edge_dist = 0.35..0.75 m, old_z = 238.40 m) over buried foundation z = 234.40 m.
        // - es_09 downhill curved stone wall: exterior masonry face (edge_dist = 1.00..1.40 m,
        //   old_z dropping -1.10 m below deck) on a tall retaining wall footed at z = 234.02 m.
        let road_tris = [
            (
                [0.0f32, 0.0, 239.02],
                [45.0, 0.0, 239.02],
                [45.0, 6.0, 239.02],
            ),
            ([0.0, 0.0, 239.02], [45.0, 6.0, 239.02], [0.0, 6.0, 239.02]),
        ];
        let wall_tris = [
            (
                [0.0f32, 6.45, 234.40],
                [15.0, 6.45, 234.40],
                [15.0, 6.45, 240.50],
            ),
            (
                [15.0, 7.55, 234.02],
                [30.0, 7.55, 234.02],
                [30.0, 7.55, 240.50],
            ),
            (
                [30.0, 6.85, 234.40],
                [45.0, 6.85, 234.40],
                [45.0, 6.85, 240.50],
            ),
        ];
        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        let mut pts = vec![
            [5.0f32, 6.35, 238.40], // 0: es_06 rd=0.35 m, raw just below road deck -> lip_floor
            [5.0, 6.35, 239.02],    // 1: es_06 rd=0.35 m, raw flush with road deck -> lip_floor
            [5.0, 6.35, 239.25],    // 2: es_06 rd=0.35 m, raw slightly above road -> lip_floor
            [5.0, 6.10, 239.30],    // 3: es_06 rd=0.10 m toe-grazing bulge -> lip_floor
            [37.0, 6.75, 238.40],   // 4: es_06 rd=0.75 m outer lip edge -> lip_floor
            [22.0, 7.40, 237.92],   // 5: es_09 rd=1.40 m, old_z=-1.10 m exterior face -> 233.82
            [22.0, 7.00, 238.90],   // 6: es_09 rd=1.00 m tall wall exterior face -> 233.82
            [5.0, 6.35, 234.60],    // 7: truly down at valley floor -> still recessed to 234.20
            [5.0, 6.35, 238.07],    // 8: es_06 rd=0.35 m, old_z=-0.95 m parapet gap -> lip_floor
            [37.0, 6.74, 238.07],   // 9: es_06 rd=0.74 m, old_z=-0.95 m parapet gap -> lip_floor
            [22.0, 7.40, 236.02],   // 10: es_09 rd=1.40 m, old_z=-3.00 m exterior face -> 233.82
            [5.0, 6.35, 233.02], // 11: mc_05 rd=0.35 m, old_z=-6.00 m deep drop -> stays recessed
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        for (i, label) in [
            (0, "es_06 rd=0.35 -0.62m"),
            (1, "rd=0.35 flush"),
            (2, "rd=0.35 +0.23m"),
            (3, "rd=0.10 toe-grazing"),
            (4, "es_06 rd=0.75 -0.62m"),
            (8, "es_06 rd=0.35 -0.95m gap"),
            (9, "es_06 rd=0.74 -0.95m gap"),
        ] {
            assert!(
                pts[i][2] >= 239.02 - CONFORM_WALL_ROAD_LIP_MAX_DROP_M - 1e-4
                    && pts[i][2] <= 239.02 + 1e-4
                    && (239.02 - pts[i][2]) <= 0.10,
                "{label} must stay within 0.10 m of road edge without hole of death, got {}",
                pts[i][2]
            );
        }
        for (i, label) in [
            (5, "es_09 rd=1.40 exterior"),
            (6, "es_09 rd=1.00 tall face"),
            (10, "es_09 rd=1.40 -3.00m exterior"),
        ] {
            assert!(
                pts[i][2] <= 233.82 + 1e-4,
                "{label} must stay recessed at wall_base_z - 0.20 (233.82) to prevent poke-through, got {}",
                pts[i][2]
            );
        }
        assert!(
            pts[7][2] <= 234.20 + 1e-4,
            "valley-floor vertex truly near buried wall foot must stay recessed, got {}",
            pts[7][2]
        );
        assert!(
            pts[11][2] <= 233.02 + 1e-4,
            "mc_05 deep -6.0 m drop behind parapet must stay recessed, got {}",
            pts[11][2]
        );
    }

    #[test]
    fn thin_stone_parapet_crossing_separates_road_side_from_outer_masonry() {
        let ez = 239.02f32;
        let base_z = ez - 4.70;
        let top_z = ez + 0.80;
        let road_tris = [
            ([-10.0f32, 0.0, ez], [0.0, 0.0, ez], [0.0, 20.0, ez]),
            ([-10.0, 0.0, ez], [0.0, 20.0, ez], [-10.0, 20.0, ez]),
        ];
        // Thin stone parapet along x = +0.20..+0.60 m (y = 0..10), plus a wide inner parapet gap
        // with wall at x = +1.05 m (y = 11..19), and a thin sloped masonry strip overlapping
        // [z_ref - 0.15, z_ref + 0.15] (z = ez + 0.02..ez + 0.09) along x = +0.30 m (y = 19..20).
        let wall_tris = [
            (
                [0.20f32, 0.0, base_z],
                [0.20, 10.0, base_z],
                [0.20, 10.0, top_z],
            ),
            ([0.20, 0.0, base_z], [0.20, 10.0, top_z], [0.20, 0.0, top_z]),
            (
                [0.60, 0.0, base_z],
                [0.60, 10.0, base_z],
                [0.60, 10.0, top_z],
            ),
            ([0.60, 0.0, base_z], [0.60, 10.0, top_z], [0.60, 0.0, top_z]),
            (
                [1.05, 11.0, base_z],
                [1.05, 19.0, base_z],
                [1.05, 19.0, top_z],
            ),
            (
                [1.05, 11.0, base_z],
                [1.05, 19.0, top_z],
                [1.05, 11.0, top_z],
            ),
            (
                [0.30, 19.0, ez + 0.02],
                [0.30, 20.0, ez + 0.02],
                [0.30, 20.0, ez + 0.09],
            ),
            // Anchor toe for the sloped masonry strip above so wall_base_z stays deep.
            (
                [0.30, 19.0, base_z],
                [0.30, 20.0, base_z],
                [0.30, 20.0, ez - 0.50],
            ),
        ];
        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        let mut pts = vec![
            [0.15f32, 5.0, ez - 0.95], // 0: road side (inside 0.15 m road protect), no crossing
            [0.18, 5.0, ez - 0.95],    // 1: road side (lip guard branch), no crossing -> ez - 0.08
            [0.40, 5.0, ez - 0.95],    // 2: inside parapet, crosses x=0.20 -> base_z - 0.20
            [0.70, 5.0, ez - 0.95], // 3: behind parapet (edge_d < 0.90), crosses -> base_z - 0.20
            [0.75, 15.0, ez - 0.95], // 4: wide gap road side (full lip weight) -> ez - 0.08
            [0.85, 15.0, ez - 0.95], // 5: wide gap road side (0.85 <= 0.90, fades on [0.75, 1.15])
            [0.50, 19.5, ez - 0.95], // 6: behind sub-slab masonry strip (z_ref+0.07..+0.14)
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        assert!(
            (pts[0][2] - (ez - CONFORM_WALL_ROAD_LIP_MAX_DROP_M)).abs() < 1e-4,
            "road-side x=0.15 must stay at lip_floor (ez - 0.08) without hole of death, got {}",
            pts[0][2]
        );
        assert!(
            (pts[1][2] - (ez - CONFORM_WALL_ROAD_LIP_MAX_DROP_M)).abs() < 1e-4,
            "road-side x=0.18 must stay at lip_floor (ez - 0.08), got {}",
            pts[1][2]
        );
        for (idx, label) in [
            (2, "inside parapet x=0.40"),
            (3, "behind parapet x=0.70"),
            (6, "behind sub-slab masonry x=0.50"),
        ] {
            assert!(
                pts[idx][2] <= base_z - CONFORM_WALL_RECESS_M + 1e-4,
                "{label} must recess to wall_base_z - 0.20 ({}), got {}",
                base_z - CONFORM_WALL_RECESS_M,
                pts[idx][2]
            );
        }
        assert!(
            (pts[4][2] - (ez - CONFORM_WALL_ROAD_LIP_MAX_DROP_M)).abs() < 1e-4,
            "wide gap road-side x=0.75 must stay at lip_floor (ez - 0.08), got {}",
            pts[4][2]
        );
        assert!(
            pts[5][2] > ez - 0.95,
            "wide gap road-side x=0.85 must not recess behind wall, got {}",
            pts[5][2]
        );
    }

    #[test]
    fn thick_stone_parapet_inner_tuck_stays_flush_while_outer_recesses() {
        let ez = 239.02f32;
        let base_z = ez - 4.70;
        let top_z = ez + 0.80;
        let z_ref = ez - CONFORM_WALL_CROSS_Z_OFFSET_M;
        let road_tris = [
            ([-10.0f32, 0.0, ez], [0.0, 0.0, ez], [0.0, 30.0, ez]),
            ([-10.0, 0.0, ez], [0.0, 30.0, ez], [-10.0, 30.0, ez]),
        ];
        // Vertical quad helper: face normal points along -X when outward=false, +X when outward=true.
        let quad = |x: f32, y0: f32, y1: f32, z0: f32, z1: f32, outward: bool| {
            if outward {
                [
                    ([x, y0, z0], [x, y1, z0], [x, y1, z1]),
                    ([x, y0, z0], [x, y1, z1], [x, y0, z1]),
                ]
            } else {
                [
                    ([x, y0, z0], [x, y1, z1], [x, y1, z0]),
                    ([x, y0, z0], [x, y0, z1], [x, y1, z1]),
                ]
            }
        };
        let mut wall_tris = Vec::new();
        // Band 1 (y = 0..10): es_06 thick stone parapet (w_in = +0.25, w_out = +1.07) plus a
        // protruding inward-facing buried curb toe at x = +0.10 spanning through z_lo.
        wall_tris.extend(quad(0.25, 0.0, 10.0, base_z, top_z, false));
        wall_tris.extend(quad(1.07, 0.0, 10.0, base_z, top_z, true));
        wall_tris.extend(quad(0.10, 0.0, 10.0, base_z, z_ref - 0.08, false));
        // Band 2 (y = 11..20): es_09 thin parapet (w_in = -0.20, w_out = +0.30, 0.50 m < 0.55 m).
        wall_tris.extend(quad(-0.20, 11.0, 20.0, base_z, top_z, false));
        wall_tris.extend(quad(0.30, 11.0, 20.0, base_z, top_z, true));
        // Band 3 (y = 21..30): outer-facing wall face at x = +0.20.
        wall_tris.extend(quad(0.20, 21.0, 30.0, base_z, top_z, true));

        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        let mut pts = vec![
            [0.30f32, 5.0, ez - 0.95], // 0: es_06 inner tuck (past_in = 0.05 <= 0.15)
            [0.80, 5.0, ez - 0.95],    // 1: es_06 outer masonry (past_in = 0.55 > 0.15)
            [0.23, 15.0, ez - 0.95],   // 2: es_09 thin parapet (past_in = 0.43 > 0.15)
            [0.22, 25.0, ez - 0.95],   // 3: outer-facing hit (past_in = 0.02)
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        assert!(
            (pts[0][2] - (ez - CONFORM_WALL_ROAD_LIP_MAX_DROP_M)).abs() < 1e-4,
            "es_06 inner tuck (past_in = 0.05 m, curb toe below z_ref) must stay flush at {}, got {}",
            ez - CONFORM_WALL_ROAD_LIP_MAX_DROP_M,
            pts[0][2]
        );
        for (idx, label) in [
            (1, "es_06 outer masonry x=0.80"),
            (2, "es_09 thin parapet x=0.23"),
            (3, "outer-facing face x=0.22"),
        ] {
            assert!(
                pts[idx][2] <= base_z - CONFORM_WALL_RECESS_M + 1e-4,
                "{label} must recess to wall_base_z - 0.20 ({}), got {}",
                base_z - CONFORM_WALL_RECESS_M,
                pts[idx][2]
            );
        }
    }

    #[test]
    fn thick_battered_wall_inner_tuck_stays_flush_beyond_road_edge() {
        let ez = 239.02f32;
        let base_z = ez - 4.70;
        let top_z = ez + 0.80;
        let road_tris = [
            ([-10.0f32, 0.0, ez], [0.0, 0.0, ez], [0.0, 40.0, ez]),
            ([-10.0, 0.0, ez], [0.0, 40.0, ez], [-10.0, 40.0, ez]),
        ];
        let quad = |x: f32, y0: f32, y1: f32, z0: f32, z1: f32, outward: bool| {
            if outward {
                [
                    ([x, y0, z0], [x, y1, z0], [x, y1, z1]),
                    ([x, y0, z0], [x, y1, z1], [x, y0, z1]),
                ]
            } else {
                [
                    ([x, y0, z0], [x, y1, z1], [x, y1, z0]),
                    ([x, y0, z0], [x, y0, z1], [x, y1, z1]),
                ]
            }
        };
        let mut wall_tris = Vec::new();
        // Band 1 (y = 0..10): es_06 thick battered wall (w_in = +0.07, w_out = +1.15).
        wall_tris.extend(quad(0.07, 0.0, 10.0, base_z, top_z, false));
        wall_tris.extend(quad(1.15, 0.0, 10.0, base_z, top_z, true));
        // Band 2 (y = 11..20): es_06 thick battered wall (w_in = +0.15, w_out = +1.15).
        wall_tris.extend(quad(0.15, 11.0, 20.0, base_z, top_z, false));
        wall_tris.extend(quad(1.15, 11.0, 20.0, base_z, top_z, true));
        // Band 3 (y = 21..30): es_09 thin parapet (w_in = -0.20, w_out = +0.30, 0.50 m < 0.55 m).
        wall_tris.extend(quad(-0.20, 21.0, 30.0, base_z, top_z, false));
        wall_tris.extend(quad(0.30, 21.0, 30.0, base_z, top_z, true));
        // Band 4 (y = 31..40): outer-facing wall face at x = +0.20.
        wall_tris.extend(quad(0.20, 31.0, 40.0, base_z, top_z, true));

        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        let mut pts = vec![
            [0.50f32, 5.0, ez - 0.95], // 0: w_in=+0.07, past_in=0.43, hit_from_cp=+0.07 -> flush
            [0.62, 5.0, ez - 0.95],    // 1: w_in=+0.07, past_in=0.55 > 0.50 -> recess
            [0.50, 15.0, ez - 0.95],   // 2: w_in=+0.15, past_in=0.35, hit_from_cp=+0.15 -> flush
            [0.23, 25.0, ez - 0.95],   // 3: es_09 w_in=-0.20 <= -0.05, past_in=0.43 -> recess
            [0.22, 35.0, ez - 0.95],   // 4: outer-facing hit -> recess
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        for (idx, label) in [
            (0, "es_06 thick wall w_in=+0.07 x=0.50"),
            (2, "es_06 thick wall w_in=+0.15 x=0.50"),
        ] {
            assert!(
                (pts[idx][2] - (ez - CONFORM_WALL_ROAD_LIP_MAX_DROP_M)).abs() < 1e-4,
                "{label} must stay flush at {}, got {}",
                ez - CONFORM_WALL_ROAD_LIP_MAX_DROP_M,
                pts[idx][2]
            );
        }
        for (idx, label) in [
            (1, "es_06 outer masonry past_in=0.55 x=0.62"),
            (3, "es_09 thin parapet w_in=-0.20 x=0.23"),
            (4, "outer-facing face x=0.22"),
        ] {
            assert!(
                pts[idx][2] <= base_z - CONFORM_WALL_RECESS_M + 1e-4,
                "{label} must recess to wall_base_z - 0.20 ({}), got {}",
                base_z - CONFORM_WALL_RECESS_M,
                pts[idx][2]
            );
        }
    }

    #[test]
    fn steep_embankment_conforms_monotonically_without_sawtooth_oscillation() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [30.0, 0.0, 10.0], [30.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [30.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let normal_sc = RoadShoulderConformer::build(&road_tris);
        let cliff_sc = RoadShoulderConformer::build(&road_tris)
            .with_cliff_footprints(&[([10.0f32, 5.5], [20.0, 12.0])]);

        // Across deficit 0.20..=1.10 m at fixed distances (including across cliff AABB edge at
        // x=9.4 vs x=9.6 when deficit=0.55 m), conformed height must decrease monotonically with
        // zero upward ridge jump across the former 0.45..0.70 m lift-dist discontinuity.
        for (label, sc, x, dists) in [
            ("normal", &normal_sc, 5.0f32, [0.50f32, 0.90, 1.40]),
            ("cliff", &cliff_sc, 15.0f32, [0.50f32, 0.90, 1.40]),
        ] {
            for dist in dists {
                let full_deficit = if label == "cliff" && dist >= CONFORM_CLIFF_LIP_DIST_M {
                    CONFORM_CLIFF_MAX_LIFT_M
                } else {
                    CONFORM_MAX_SHOULDER_LIFT_M
                };
                let mut prev = f32::INFINITY;
                let mut d = 0.20f32;
                while d <= full_deficit + 1e-4 {
                    let z = sc.eval_shoulder_edge_height(x, 6.0 + dist, 10.0 - d, dist, 10.0);
                    assert!(
                        z <= prev + 1e-5 && z <= 10.0 + 1e-5,
                        "{label} dist={dist:.2} deficit={d:.2} oscillated upward: {prev:.4} -> {z:.4}"
                    );
                    prev = z;
                    d += 0.05;
                }
            }
        }
        let z_out = cliff_sc.eval_shoulder_edge_height(9.4, 6.90, 9.45, 0.90, 10.0);
        let z_in = cliff_sc.eval_shoulder_edge_height(9.6, 6.90, 9.45, 0.90, 10.0);
        assert!(
            (z_out - z_in).abs() < 1e-5,
            "cliff AABB edge must not cause a hard lift_dist step: out={z_out:.5}, in={z_in:.5}"
        );

        // Steep embankment slope decaying outward over 0..2.5 m stays strictly monotonic.
        for slope in [0.8f32, 1.0] {
            let mut prev = f32::INFINITY;
            for step in 0..=25 {
                let dist = step as f32 * 0.1;
                let z = normal_sc.eval_shoulder_edge_height(
                    5.0,
                    6.0 + dist,
                    10.0 - slope * dist,
                    dist,
                    10.0,
                );
                assert!(
                    z <= prev + 1e-5,
                    "slope={slope} dist={dist:.2} rose upward: {prev:.4} -> {z:.4}"
                );
                prev = z;
            }
        }
    }

    #[test]
    fn high_bank_skirt_reverts_to_wide_feather_near_cliff_and_rock_aabbs() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [20.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        // Analog of it_10 Forest_Rock_72 (AUTUMN_ROCK_05.PSI) beside the right shoulder.
        let sc = RoadShoulderConformer::build(&road_tris)
            .with_cliff_footprints(&[([10.0f32, 5.5], [20.0, 10.0])]);
        let mut pts = vec![
            [2.0f32, 6.50, 11.50], // non-cliff snowbank analog -> tight 1.25 m skirt
            [15.0, 6.50, 11.50],   // rock-adjacent bank -> wide 2.5 m skirt
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        let expected_wide = 10.0 + 1.50 * smoothstep01(0.50 / CONFORM_SHOULDER_M);
        assert!(
            pts[0][2] > 10.50,
            "non-cliff high bank keeps tight 1.25 m skirt, got {}",
            pts[0][2]
        );
        assert!(
            (pts[1][2] - expected_wide).abs() < 1e-4,
            "cliff/rock-adjacent bank must revert to wide 2.5 m feather ({expected_wide:.4}), got {}",
            pts[1][2]
        );
    }

    #[test]
    fn corridor_proximity_grid_ignores_cliff_footprints_and_keeps_05m_tile_resolution() {
        use wrcg_formats::terrain_extract::{
            PWS_TILE_VERTS, PwsFineHeightMap, PwsFineHeightTile, PwsNode,
        };
        let road_tris = [
            (
                [0.0f32, 60.0, 10.0],
                [128.0, 60.0, 10.0],
                [128.0, 66.0, 10.0],
            ),
            ([0.0, 60.0, 10.0], [128.0, 66.0, 10.0], [0.0, 66.0, 10.0]),
        ];
        let giant_cliffs = [([0.0f32, 0.0], [128.0, 128.0])];
        let corridor = CorridorProximityGrid::build(&road_tris, &[]);
        assert!(corridor.overlaps_rect(10.0, 60.0, 12.0, 62.0));
        assert!(
            !corridor.overlaps_rect(10.0, 10.0, 12.0, 12.0),
            "giant cliff footprints must not flood CorridorProximityGrid far from road"
        );

        let mut fine_tiles = Vec::new();
        for ty in 0..4 {
            for tx in 0..4 {
                fine_tiles.push(PwsFineHeightTile {
                    node: PwsNode {
                        index: ty * 4 + tx + 1,
                        level: 7,
                        x0_m: (tx * 32) as f32,
                        y0_m: (ty * 32) as f32,
                        size_m: 32.0,
                        offset: 0,
                        compressed_size: 1,
                    },
                    heights: vec![10.0f32; PWS_TILE_VERTS * PWS_TILE_VERTS],
                });
            }
        }
        let terrain = empty_terrain_with_fine_map(PwsFineHeightMap::from_tiles(fine_tiles));
        let (pos_2m, tris_2m, layers_2m) = build_2m_grid(64, 64, 0.0, 0.0, |_, _| 10.0);
        let input = AdaptiveTerrainBakeInput {
            terrain: &terrain,
            visual_positions_2m_m: &pos_2m,
            triangles_2m: &tris_2m,
            tri_layers_2m: &layers_2m,
            conformer: None,
            section1_conformer: None,
            road_tris_m: &road_tris,
            wall_tris_m: &[],
            cliff_footprints: &giant_cliffs,
            shift_m: [0.0, 0.0, 0.0],
        };
        let (plan, _) = plan_adaptive_tile(0, 0, tris_2m.clone(), &input, &corridor);
        assert_eq!(plan.sub, Some(4), "road corridor tile must stay at 0.5 m");
        let subdiv_count = plan.subdiv_mask.iter().filter(|&&b| b).count();
        assert!(
            subdiv_count < 1024,
            "expected only road corridor cells subdivided, got {subdiv_count}/4096"
        );

        // Even a fully subdivided 128x128 m 0.5 m tile (66,049 verts) fits under ADAPTIVE_TILE_VERT_CAP.
        let full_mask = vec![true; TILE_BASE_CELLS * TILE_BASE_CELLS];
        assert!(
            estimate_subdiv_verts(&full_mask, 4) <= ADAPTIVE_TILE_VERT_CAP,
            "full 257x257 0.5 m tile must fit under ADAPTIVE_TILE_VERT_CAP ({ADAPTIVE_TILE_VERT_CAP})"
        );
    }

    #[test]
    fn adaptive_05m_bake_relaxes_banked_road_edge_chords_and_locks_tile_borders() {
        use wrcg_formats::terrain_extract::{
            PWS_TILE_VERTS, PwsFineHeightMap, PwsFineHeightTile, PwsNode,
        };

        // Road slab spans x in [0, 27.8], y in [20, 28], sloping down 4% toward x = 27.8
        // (between 0.5 m lattice lines x=27.5 and x=28.0), meeting a +0.60 m raised bank
        // outside x = 27.8 (without relaxation, even smoothstep01 leaves +17 mm poke-through
        // at x = 27.8). Also touches x = 0.0 to verify tile-border vertices stay locked.
        let road_z = |x: f32| 10.0 - 0.04 * (x - 20.0).max(0.0);
        let z_edge = road_z(27.8);
        let road_tris = [
            (
                [0.0f32, 20.0, road_z(0.0)],
                [27.8, 20.0, z_edge],
                [27.8, 28.0, z_edge],
            ),
            (
                [0.0, 20.0, road_z(0.0)],
                [27.8, 28.0, z_edge],
                [0.0, 28.0, road_z(0.0)],
            ),
        ];
        let raw_z = |x: f32, _y: f32| {
            if x <= 27.8 { road_z(x) } else { z_edge + 0.60 }
        };
        let mut heights = vec![10.0f32; PWS_TILE_VERTS * PWS_TILE_VERTS];
        for r in 0..PWS_TILE_VERTS {
            let wy = 32.0 - r as f32 * 0.5;
            for c in 0..PWS_TILE_VERTS {
                let wx = c as f32 * 0.5;
                heights[r * PWS_TILE_VERTS + c] = raw_z(wx, wy);
            }
        }
        let fine = PwsFineHeightMap::from_tiles(vec![PwsFineHeightTile {
            node: PwsNode {
                index: 1,
                level: 7,
                x0_m: 0.0,
                y0_m: 0.0,
                size_m: 32.0,
                offset: 0,
                compressed_size: 1,
            },
            heights,
        }]);
        let (mut pos_2m, tris_2m, layers_2m) = build_2m_grid(64, 64, 0.0, 0.0, raw_z);
        let sc = RoadShoulderConformer::build(&road_tris);
        conform_terrain_with_conformer(&mut pos_2m, &sc);
        let vis_2m = sc.build_visual_section0_terrain_positions(&pos_2m, &tris_2m, &layers_2m);
        let terrain = empty_terrain_with_fine_map(fine);
        let tiles = bake_terrain_tiles_adaptive_05m(&AdaptiveTerrainBakeInput {
            terrain: &terrain,
            visual_positions_2m_m: &vis_2m,
            triangles_2m: &tris_2m,
            tri_layers_2m: &layers_2m,
            conformer: Some(&sc),
            section1_conformer: Some(&sc),
            road_tris_m: &road_tris,
            wall_tris_m: &[],
            cliff_footprints: &[],
            shift_m: [0.0, 0.0, 0.0],
        });
        assert_eq!(tiles.len(), 1);
        assert_banked_road_tile_clearance(&tiles[0], &road_tris, road_z(0.0));
    }

    fn assert_banked_road_tile_clearance(
        tile: &TerrainTile,
        road_tris: &[([f32; 3], [f32; 3], [f32; 3])],
        road_z_0: f32,
    ) {
        let mut saw_border_road = false;
        let mut max_over_road = f32::NEG_INFINITY;
        for tri in tile.indices.as_chunks::<3>().0 {
            let p = [
                tile.positions_cm[tri[0] as usize],
                tile.positions_cm[tri[1] as usize],
                tile.positions_cm[tri[2] as usize],
            ]
            .map(|v| [v[0] * 0.01, -v[1] * 0.01, v[2] * 0.01]);
            for v in p {
                if v[0].abs() < 1e-4 && (22.0..=26.0).contains(&v[1]) {
                    saw_border_road = true;
                    assert!(
                        (v[2] - (road_z_0 - VISUAL_SEC0_RECESS_M)).abs() < 1e-4,
                        "tile-border vertex must stay locked at base_z, got {}",
                        v[2]
                    );
                }
            }
            for &r_tri in road_tris {
                let (poly, len) =
                    clip_road_to_terrain_tri_xy(p[0], p[1], p[2], r_tri.0, r_tri.1, r_tri.2);
                for &(px, py) in &poly[..len] {
                    let wx = f64::from(p[0][0]) + px;
                    let wy = f64::from(p[0][1]) + py;
                    if !((20.5..=27.8).contains(&wx) && (21.0..=27.0).contains(&wy)) {
                        continue;
                    }
                    let Some(w) = barycentric_weights_local_xy(px, py, p[0], p[1], p[2]) else {
                        continue;
                    };
                    let Some(zr) = barycentric_z_local_xy(px, py, p[0], r_tri.0, r_tri.1, r_tri.2)
                    else {
                        continue;
                    };
                    let zt = w[0] * p[0][2] + w[1] * p[1][2] + w[2] * p[2][2];
                    max_over_road = max_over_road.max(zt - zr);
                }
            }
        }
        assert!(saw_border_road, "expected road vertices on x=0 tile border");
        assert!(
            max_over_road < 0.0,
            "adaptive 0.5 m chords near banked road edge must stay strictly below asphalt, got max delta {max_over_road:+.5} m"
        );
    }

    #[test]
    fn tall_multi_tier_battered_wall_preserves_upper_deck_snowbank_mc05_mc09() {
        let quad_out = |x: f32, y0: f32, y1: f32, z0: f32, z1: f32| {
            [
                ([x, y0, z0], [x, y1, z0], [x, y1, z1]),
                ([x, y0, z0], [x, y1, z1], [x, y0, z1]),
            ]
        };
        let road_tris = [
            // Band 1 (mc_05 single tall wall): upper road z = 1116.33, edge x = 0.0.
            (
                [-10.0f32, 0.0, 1116.33],
                [0.0, 0.0, 1116.33],
                [0.0, 10.0, 1116.33],
            ),
            (
                [-10.0, 0.0, 1116.33],
                [0.0, 10.0, 1116.33],
                [-10.0, 10.0, 1116.33],
            ),
            // Band 2 (mc_05 stacked/multi-tier wall): upper road z = 1116.33, edge x = 0.0.
            (
                [-10.0, 12.0, 1116.33],
                [0.0, 12.0, 1116.33],
                [0.0, 22.0, 1116.33],
            ),
            (
                [-10.0, 12.0, 1116.33],
                [0.0, 22.0, 1116.33],
                [-10.0, 22.0, 1116.33],
            ),
            // Band 3 (mc_09 31 m tall wall): upper road z = 1097.60, edge x = 0.0.
            (
                [-10.0, 24.0, 1097.60],
                [0.0, 24.0, 1097.60],
                [0.0, 34.0, 1097.60],
            ),
            (
                [-10.0, 24.0, 1097.60],
                [0.0, 34.0, 1097.60],
                [-10.0, 34.0, 1097.60],
            ),
        ];
        let mut wall_tris = Vec::new();
        // WALL_INCLINED_SPWN_01 (20.3 m tall single wall spanning z = [1100.5, 1120.8]).
        wall_tris.extend(quad_out(0.25, 0.0, 10.0, 1100.5, 1120.8));
        // Stacked/multi-tier column spanning z = [1100.5, 1120.8] (lower/mid/upper strips).
        wall_tris.extend(quad_out(0.25, 12.0, 22.0, 1100.5, 1106.5));
        wall_tris.extend(quad_out(0.25, 12.0, 22.0, 1106.5, 1116.4));
        wall_tris.extend(quad_out(0.25, 12.0, 22.0, 1116.4, 1120.8));
        // WALL_INCLINED_SPWN_2 (31.0 m tall single wall spanning z = [1082.9, 1113.9]).
        wall_tris.extend(quad_out(0.20, 24.0, 34.0, 1082.9, 1113.9));

        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        let mut pts = vec![
            [0.35f32, 5.0, 1116.33], // 0: mc_05 upper-deck snowbank 0.35 m from edge
            [0.70, 5.0, 1116.33],    // 1: mc_05 upper-deck corner 0.70 m from edge
            [0.35, 17.0, 1116.33],   // 2: mc_05 multi-tier/stacked upper-deck snowbank
            [0.25, 29.0, 1097.60],   // 3: mc_09 upper road edge 0.25 m
            [0.48, 29.0, 1097.60],   // 4: mc_09 upper road edge 0.48 m
            [0.35, 5.0, 1102.00], // 5: genuine lower-face poke-through (1.5 m <= 1.8 m above toe)
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        for (idx, label, expected) in [
            (0, "mc_05 single tall wall x=0.35", 1116.33f32),
            (1, "mc_05 single tall wall x=0.70", 1116.33),
            (2, "mc_05 stacked/multi-tier x=0.35", 1116.33),
            (3, "mc_09 31 m tall wall x=0.25", 1097.60),
            (4, "mc_09 31 m tall wall x=0.48", 1097.60),
        ] {
            assert!(
                (pts[idx][2] - expected).abs() <= 0.15,
                "{label} must remain smooth near {expected:.2} m without plunging to lower hairpin toe, got {:.3} m",
                pts[idx][2]
            );
        }
        assert!(
            pts[5][2] <= 1100.5 - CONFORM_WALL_RECESS_M + 1e-4,
            "lower-face poke-through within 1.8 m of toe must still recess <= 1100.30, got {:.3}",
            pts[5][2]
        );
    }

    #[test]
    fn shoulder_prop_uses_1m_upward_lift_while_terrain_keeps_25m_monotonic_conform() {
        let road_tris = [
            ([0.0f32, 0.0, 10.0], [20.0, 0.0, 10.0], [20.0, 6.0, 10.0]),
            ([0.0, 0.0, 10.0], [20.0, 6.0, 10.0], [0.0, 6.0, 10.0]),
        ];
        let sc = RoadShoulderConformer::build(&road_tris);
        let deficit = 0.15f32;
        let base_z = 10.0 - deficit;

        // Props at d >= 1.0 m (Sweden snowbanks/rocks) get zero upward lift; d = 0.54/0.77 m
        // match the tight 1.0 m smoothstep feather.
        for d in [1.00f32, 1.15, 1.32, 2.00] {
            let prop_dz = sc.shoulder_prop_dz_m(10.0, 6.0 + d, base_z);
            assert!(
                prop_dz.abs() < 1e-6,
                "prop at d={d:.2} m must get 0.0 upward lift, got {prop_dz:+.5}"
            );
            let terrain_z = sc.eval_visual_height(10.0, 6.0 + d, base_z);
            let expected_terrain = base_z + deficit * smoothstep01(1.0 - d / CONFORM_SHOULDER_M);
            assert!(
                (terrain_z - expected_terrain).abs() < 1e-5,
                "terrain at d={d:.2} m must retain 2.5 m monotonic lift ({expected_terrain:.5}), got {terrain_z:.5}"
            );
        }
        for d in [0.54f32, 0.77] {
            let prop_dz = sc.shoulder_prop_dz_m(10.0, 6.0 + d, base_z);
            let expected_prop = deficit * smoothstep01(1.0 - d / CONFORM_PROP_SKIRT_LIFT_DIST_M);
            assert!(
                (prop_dz - expected_prop).abs() < 1e-5,
                "prop at d={d:.2} m must match 1.0 m lift ({expected_prop:.5}), got {prop_dz:.5}"
            );
            let terrain_z = sc.eval_visual_height(10.0, 6.0 + d, base_z);
            let expected_terrain = base_z + deficit * smoothstep01(1.0 - d / CONFORM_SHOULDER_M);
            assert!(
                terrain_z > base_z + prop_dz + 0.03 && (terrain_z - expected_terrain).abs() < 1e-5,
                "terrain at d={d:.2} m must stay on wider 2.5 m curve above prop lift"
            );
        }

        // Downward conforming (`dz < 0`) for props beyond 1.0 m remains untouched.
        let high_z = 10.20f32;
        let prop_down_dz = sc.shoulder_prop_dz_m(10.0, 7.25, high_z);
        let terrain_down_z = sc.eval_visual_height(10.0, 7.25, high_z);
        assert!(
            prop_down_dz < -0.05 && ((high_z + prop_down_dz) - terrain_down_z).abs() < 1e-5,
            "downward prop conform at d=1.25 m must match terrain ({terrain_down_z:.5}), got dz={prop_down_dz:.5}"
        );
    }

    #[test]
    fn tall_battered_wall_drop_fade_eliminates_mc05_chasm_and_preserves_spain_parapet() {
        let quad_out = |x: f32, y0: f32, y1: f32, z0: f32, z1: f32| {
            [
                ([x, y0, z0], [x, y1, z0], [x, y1, z1]),
                ([x, y0, z0], [x, y1, z1], [x, y0, z1]),
            ]
        };
        let road_tris = [
            // Band 1 (mc_05 P8_M4 WALL_INCLINED_SPWN + intermediate tier): road at z = 1116.33.
            (
                [-10.0f32, 0.0, 1116.33],
                [0.0, 0.0, 1116.33],
                [0.0, 20.0, 1116.33],
            ),
            (
                [-10.0, 0.0, 1116.33],
                [0.0, 20.0, 1116.33],
                [-10.0, 20.0, 1116.33],
            ),
            // Band 2 (Spain es_09 4.7 m parapet control): road at z = 239.02.
            (
                [-10.0, 30.0, 239.02],
                [0.0, 30.0, 239.02],
                [0.0, 40.0, 239.02],
            ),
            (
                [-10.0, 30.0, 239.02],
                [0.0, 40.0, 239.02],
                [-10.0, 40.0, 239.02],
            ),
        ];
        let mut wall_tris = Vec::new();
        // Tall single wall analog spanning z = [1107.86, 1120.83] (height = 12.97 m > 8.0 m).
        wall_tris.extend(quad_out(0.25, 0.0, 10.0, 1107.86, 1120.83));
        // Stacked multi-tier column containing a 4.62 m intermediate tier [1111.78, 1116.40]
        // inside the tall [1082.85, 1120.83] column (height = 37.98 m > 8.0 m).
        wall_tris.extend(quad_out(0.25, 10.0, 20.0, 1082.85, 1111.78));
        wall_tris.extend(quad_out(0.25, 10.0, 20.0, 1111.78, 1116.40));
        wall_tris.extend(quad_out(0.25, 10.0, 20.0, 1116.40, 1120.83));
        // Normal Spain parapet analog: 4.7 m tall below road + 0.8 m parapet (5.5 m <= 8.0 m).
        wall_tris.extend(quad_out(0.25, 30.0, 40.0, 234.32, 239.82));

        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        let mut pts = vec![
            [0.35f32, 5.0, 1114.20], // 0: drop 6.34 m over 1107.86 -> ZERO chasm (was -6.4 m)
            [0.35, 5.0, 1114.71],    // 1: drop 6.85 m over 1107.86 -> ZERO jump vs neighbor
            [0.35, 15.0, 1115.20],   // 2: drop 3.42 m over 1111.78 tier -> ZERO notch
            [0.35, 15.0, 1116.20],   // 3: drop 4.42 m over 1111.78 tier -> ZERO notch
            [0.35, 5.0, 1109.40],    // 4: drop 1.54 m <= 1.8 m -> full recess <= 1107.66
            [0.35, 35.0, 238.22],    // 5: es_09 outer masonry drop 3.90 m -> full recess <= 234.12
            [0.65, 35.0, 238.82],    // 6: es_09 outer masonry (d=0.65 m) drop 4.50 m -> <= 234.12
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        for (idx, raw_z, label) in [
            (0, 1114.20f32, "mc_05 drop=6.34 m"),
            (1, 1114.71, "mc_05 drop=6.85 m"),
            (2, 1115.20, "mc_05 tier drop=3.42 m"),
            (3, 1116.20, "mc_05 tier drop=4.42 m"),
        ] {
            assert!(
                (pts[idx][2] - raw_z).abs() < 1e-4,
                "{label} must remain unrecessed at {raw_z:.2}, got {:.3}",
                pts[idx][2]
            );
        }
        assert!(
            pts[4][2] <= 1107.86 - CONFORM_WALL_RECESS_M + 1e-4,
            "tall wall lower toe drop=1.54 m must recess <= 1107.66, got {:.3}",
            pts[4][2]
        );
        for (idx, label) in [
            (5, "es_09 parapet drop=3.90 m"),
            (6, "es_09 parapet drop=4.50 m"),
        ] {
            assert!(
                pts[idx][2] <= 234.32 - CONFORM_WALL_RECESS_M + 1e-4,
                "{label} must remain fully recessed <= 234.12, got {:.3}",
                pts[idx][2]
            );
        }

        // Verify smooth C0 continuity across the tall-wall [1.8, 3.2 m] fade (no binary cliff).
        let mut prev = sc.eval_visual_height(0.35, 5.0, 1107.86 + 1.50);
        for step in 16..=40 {
            let z_raw = 1107.86 + step as f32 * 0.10;
            let z_out = sc.eval_visual_height(0.35, 5.0, z_raw);
            let jump = z_out - prev;
            assert!(
                (-1e-4..=0.45).contains(&jump),
                "tall wall drop={:.2} m jumped {jump:+.3} m ({prev:.3} -> {z_out:.3})",
                step as f32 * 0.10
            );
            prev = z_out;
        }
    }

    #[test]
    fn mc03_road_interior_and_immediate_road_grade_lip_never_plunge_into_pit() {
        let ez = 982.15f32;
        let base_z = 980.27f32;
        let top_z = 983.50f32;
        let road_tris = [
            ([-10.0f32, 0.0, ez], [0.0, 0.0, ez], [0.0, 10.0, ez]),
            ([-10.0, 0.0, ez], [0.0, 10.0, ez], [-10.0, 10.0, ez]),
        ];
        // Outer-facing retaining wall face right along the road lip (x = +0.18 m).
        let wall_tris = [
            (
                [0.18f32, 0.0, base_z],
                [0.18, 10.0, base_z],
                [0.18, 10.0, top_z],
            ),
            ([0.18, 0.0, base_z], [0.18, 10.0, top_z], [0.18, 0.0, top_z]),
        ];
        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        let mut pts = vec![
            [-0.50f32, 5.0, ez],    // 0: strictly inside road_tris over buried wall
            [0.25, 5.0, ez],        // 1: isolated road-grade lip vertex behind wall face
            [0.48, 5.0, ez - 0.40], // 2: road-grade lip vertex (-0.40 m, edge_dist = 0.48 m)
            [0.25, 5.0, ez - 0.95], // 3: es_09 control (-0.95 m) -> still recesses
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        assert!(
            (pts[0][2] - ez).abs() < 1e-4,
            "road-interior vertex must stay flush at {ez}, got {}",
            pts[0][2]
        );
        for (idx, label) in [
            (1, "mc_03 road-grade x=0.25"),
            (2, "mc_03 road-grade x=0.48 -0.40m"),
        ] {
            assert!(
                (pts[idx][2] - (ez - CONFORM_WALL_ROAD_LIP_MAX_DROP_M)).abs() < 1e-4,
                "{label} must stay held at lip_floor ({:.2}), got {:.3}",
                ez - CONFORM_WALL_ROAD_LIP_MAX_DROP_M,
                pts[idx][2]
            );
        }
        assert!(
            pts[3][2] <= base_z - CONFORM_WALL_RECESS_M + 1e-4,
            "es_09 -0.95 m outer masonry control must still recess <= {:.2}, got {:.3}",
            base_z - CONFORM_WALL_RECESS_M,
            pts[3][2]
        );
    }

    #[test]
    fn disconnected_lower_tier_hairpin_wall_preserves_upper_snow_apron_and_spain_parapet() {
        let quad_out = |x: f32, y0: f32, y1: f32, z0: f32, z1: f32| {
            [
                ([x, y0, z0], [x, y1, z0], [x, y1, z1]),
                ([x, y0, z0], [x, y1, z1], [x, y0, z1]),
            ]
        };
        let road_tris = [
            // Band 1 (mc_05 5b analog): upper hairpin road deck at z = 1116.0.
            (
                [-10.0f32, 0.0, 1116.0],
                [0.0, 0.0, 1116.0],
                [0.0, 10.0, 1116.0],
            ),
            (
                [-10.0, 0.0, 1116.0],
                [0.0, 10.0, 1116.0],
                [-10.0, 10.0, 1116.0],
            ),
            // Band 2 (Spain es_09 4.7 m parapet control): road deck at z = 239.6.
            ([-10.0, 20.0, 239.6], [0.0, 20.0, 239.6], [0.0, 30.0, 239.6]),
            (
                [-10.0, 20.0, 239.6],
                [0.0, 30.0, 239.6],
                [-10.0, 30.0, 239.6],
            ),
        ];
        let mut wall_tris = Vec::new();
        // Lower-tier SNOW_WALL [1111.8, 1113.5] beside upper-tier curb [1114.8, 1117.0] within
        // 1.0 m XY (air gap 1.3 m > 0.65 m, combined span 5.2 m <= 10.0 m).
        wall_tris.extend(quad_out(1.50, 0.0, 10.0, 1111.8, 1113.5));
        wall_tris.extend(quad_out(2.10, 0.0, 10.0, 1114.8, 1117.0));
        // Spain es_09 same-tier parapet [234.3, 239.82].
        wall_tris.extend(quad_out(0.25, 20.0, 30.0, 234.3, 239.82));

        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        let mut pts = vec![
            [1.20f32, 5.0, 1116.0], // 0: upper snow apron (0.30 m from lower wall, 0.90 m from upper)
            [1.20, 5.0, 1115.2],    // 1: upper snow apron slope below road deck
            [1.20, 5.0, 1112.8], // 2: genuine lower-tier wall poke-through -> recesses <= 1111.60
            [0.35, 25.0, 238.2], // 3: es_09 outer masonry drop 3.9 m -> recesses <= 234.10
            [0.65, 25.0, 238.8], // 4: es_09 outer masonry drop 4.5 m -> recesses <= 234.10
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        assert!(
            (pts[0][2] - 1116.0).abs() < 1e-4,
            "upper hairpin snow apron must stay at 1116.0 without inheriting upper tier crest, got {:.3}",
            pts[0][2]
        );
        assert!(
            (pts[1][2] - 1115.2).abs() < 1e-4,
            "upper hairpin snow apron at 1115.2 must stay untouched without plunging to lower tier toe, got {:.3}",
            pts[1][2]
        );
        assert!(
            pts[2][2] <= 1111.8 - CONFORM_WALL_RECESS_M + 1e-4,
            "lower-tier wall poke-through must still recess <= 1111.60, got {:.3}",
            pts[2][2]
        );
        for (idx, label) in [
            (3, "es_09 parapet drop=3.9 m"),
            (4, "es_09 parapet drop=4.5 m"),
        ] {
            assert!(
                pts[idx][2] <= 234.3 - CONFORM_WALL_RECESS_M + 1e-4,
                "{label} must remain fully recessed <= 234.10, got {:.3}",
                pts[idx][2]
            );
        }
    }

    #[test]
    fn wall_column_height_10m_keeps_876cm_single_tier_normal_and_20m_tall_fade() {
        let quad_out = |x: f32, y0: f32, y1: f32, z0: f32, z1: f32| {
            [
                ([x, y0, z0], [x, y1, z0], [x, y1, z1]),
                ([x, y0, z0], [x, y1, z1], [x, y0, z1]),
            ]
        };
        let road_tris = [
            // Band 1 (it_07 GREY_WALL_02_MIDDLE_* 8.76 m single-tier wall): road at z = 100.0.
            (
                [-10.0f32, 0.0, 100.0],
                [0.0, 0.0, 100.0],
                [0.0, 10.0, 100.0],
            ),
            (
                [-10.0, 0.0, 100.0],
                [0.0, 10.0, 100.0],
                [-10.0, 10.0, 100.0],
            ),
            // Band 2 (mc_05 WALL_INCLINED_SPWN 20.3 m tall wall): road at z = 1116.33.
            (
                [-10.0, 20.0, 1116.33],
                [0.0, 20.0, 1116.33],
                [0.0, 30.0, 1116.33],
            ),
            (
                [-10.0, 20.0, 1116.33],
                [0.0, 30.0, 1116.33],
                [-10.0, 30.0, 1116.33],
            ),
        ];
        let mut wall_tris = Vec::new();
        wall_tris.extend(quad_out(0.25, 0.0, 10.0, 91.24, 100.0));
        wall_tris.extend(quad_out(0.25, 20.0, 30.0, 1100.5, 1120.8));

        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        let mut pts = vec![
            [0.35f32, 5.0, 96.44], // 0: 8.76 m wall drop=5.20 m <= 6.5 -> full recess <= 91.04
            [0.35, 5.0, 98.49], // 1: 8.76 m wall drop=7.25 m -> normal [6.5, 8.0] midpoint 94.765
            [0.35, 25.0, 1105.70], // 2: 20.3 m wall drop=5.20 m >= 3.2 -> untouched 1105.70
            [0.35, 25.0, 1102.00], // 3: 20.3 m wall drop=1.50 m <= 1.8 -> full recess <= 1100.30
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        assert!(
            pts[0][2] <= 91.24 - CONFORM_WALL_RECESS_M + 1e-4,
            "8.76 m wall drop=5.20 m must stay on normal full-recess curve <= 91.04, got {:.3}",
            pts[0][2]
        );
        let expected_mid = 98.49 + ((91.24 - CONFORM_WALL_RECESS_M) - 98.49) * 0.5;
        assert!(
            (pts[1][2] - expected_mid).abs() < 1e-3,
            "8.76 m wall drop=7.25 m must fade at normal [6.5, 8.0] midpoint {expected_mid:.3}, got {:.3}",
            pts[1][2]
        );
        assert!(
            (pts[2][2] - 1105.70).abs() < 1e-4,
            "20.3 m tall wall drop=5.20 m must remain untouched at 1105.70, got {:.3}",
            pts[2][2]
        );
        assert!(
            pts[3][2] <= 1100.5 - CONFORM_WALL_RECESS_M + 1e-4,
            "20.3 m tall wall drop=1.50 m must still recess <= 1100.30, got {:.3}",
            pts[3][2]
        );
    }

    #[test]
    fn thick_battered_overlapping_wall_guards_inner_lip_and_recesses_exterior_and_thin_parapet() {
        let ez = 239.02f32;
        let base_z = ez - 4.70;
        let top_z = ez + 0.80;
        let road_tris = [
            ([-10.0f32, 0.0, ez], [0.0, 0.0, ez], [0.0, 30.0, ez]),
            ([-10.0, 0.0, ez], [0.0, 30.0, ez], [-10.0, 30.0, ez]),
        ];
        let quad = |x: f32, y0: f32, y1: f32, z0: f32, z1: f32, outward: bool| {
            if outward {
                [
                    ([x, y0, z0], [x, y1, z0], [x, y1, z1]),
                    ([x, y0, z0], [x, y1, z1], [x, y0, z1]),
                ]
            } else {
                [
                    ([x, y0, z0], [x, y1, z1], [x, y1, z0]),
                    ([x, y0, z0], [x, y0, z1], [x, y1, z1]),
                ]
            }
        };
        let mut wall_tris = Vec::new();
        // Band 1 (y = 0..10): es_06 thick battered stone wall (0.80 m thick, overlapping road edge
        // from x = -0.30 to x = +0.50).
        wall_tris.extend(quad(-0.30, 0.0, 10.0, base_z, top_z, false));
        wall_tris.extend(quad(0.50, 0.0, 10.0, base_z, top_z, true));
        // Band 2 (y = 15..25): genuinely thin parapet (0.20 m thick, x = -0.10 to x = +0.10).
        wall_tris.extend(quad(-0.10, 15.0, 25.0, base_z, top_z, false));
        wall_tris.extend(quad(0.10, 15.0, 25.0, base_z, top_z, true));

        let sc = RoadShoulderConformer::build(&road_tris).with_wall_footprint_tris(&wall_tris);
        let mut pts = vec![
            [0.30f32, 5.0, ez - 0.55], // 0: thick wall inner lip (dist=0.30, deficit=0.55) -> flush
            [1.00, 5.0, ez - 0.55],    // 1: past outer face -> recessed
            [0.25, 20.0, ez - 0.55],   // 2: past thin 0.20 m parapet (> 0.15 m) -> recessed
        ];
        conform_terrain_with_conformer(&mut pts, &sc);
        assert!(
            (pts[0][2] - (ez - CONFORM_WALL_ROAD_LIP_MAX_DROP_M)).abs() < 1e-4,
            "thick battered wall inner lip must lift/stay flush at {}, got {}",
            ez - CONFORM_WALL_ROAD_LIP_MAX_DROP_M,
            pts[0][2]
        );
        assert!(
            pts[1][2] <= base_z - CONFORM_WALL_RECESS_M + 1e-4,
            "vertex past outer face must recess <= {}, got {}",
            base_z - CONFORM_WALL_RECESS_M,
            pts[1][2]
        );
        assert!(
            pts[2][2] <= base_z - CONFORM_WALL_RECESS_M + 1e-4,
            "vertex past thin 0.20 m parapet must recess <= {}, got {}",
            base_z - CONFORM_WALL_RECESS_M,
            pts[2][2]
        );

        // Also exercise eval_shoulder_edge_height_with_lift directly when wall_river_recess is
        // bypassed: dist = 0.30 m, deficit = 0.55 m inside thick wall lifts to edge.z - 0.08 m.
        let edge = Some(ClosestRoadEdge {
            z: ez,
            dist: 0.30,
            cp: [0.0, 5.0],
            p0: [0.0, 0.0],
            p1: [0.0, 30.0],
            opp: [-10.0, 0.0],
        });
        let lifted = sc.eval_shoulder_edge_height_with_lift(ShoulderEdgeLiftQuery {
            x: 0.30,
            y: 5.0,
            old_z: ez - 0.55,
            dist: 0.30,
            best_edge_z: ez,
            lift_dist_m: CONFORM_SHOULDER_M,
            edge,
        });
        assert!(
            (lifted - (ez - CONFORM_WALL_ROAD_LIP_MAX_DROP_M)).abs() < 1e-4,
            "road-lip lift inside thick wall must reach {}, got {lifted}",
            ez - CONFORM_WALL_ROAD_LIP_MAX_DROP_M
        );
    }

    #[test]
    fn encode_bc4_block_matches_bruteforce_palette_search_with_zero_error_diff() {
        let decode_val = |a0: u8, a1: u8, idx: u64| -> i32 {
            match idx {
                0 => i32::from(a0),
                1 => i32::from(a1),
                k => {
                    (i32::from(8 - k as u8) * i32::from(a0)
                        + i32::from(k as u8 - 1) * i32::from(a1)
                        + 3)
                        / 7
                }
            }
        };
        let mut checked = 0usize;
        for a1 in (0u8..=254).step_by(3) {
            for a0 in (a1 + 1..=255).step_by(3) {
                let pal: [i32; 8] = std::array::from_fn(|k| decode_val(a0, a1, k as u64));
                let mut v = a1;
                loop {
                    let mut block_vals = [a1; 16];
                    block_vals[0] = a0;
                    block_vals[1] = v;
                    let enc = encode_bc4_block(&block_vals);
                    assert_eq!((enc[0], enc[1]), (a0, a1));
                    let bits =
                        u64::from_le_bytes([enc[2], enc[3], enc[4], enc[5], enc[6], enc[7], 0, 0]);
                    let got_idx = (bits >> 3) & 0x7;
                    let got_err = (i32::from(v) - decode_val(a0, a1, got_idx)).abs();
                    let best_err = pal
                        .iter()
                        .map(|&pv| (i32::from(v) - pv).abs())
                        .min()
                        .unwrap();
                    assert_eq!(
                        got_err, best_err,
                        "mismatch for a0={a0} a1={a1} v={v}: got_idx={got_idx} got_err={got_err} best_err={best_err}"
                    );
                    checked += 1;
                    if v == a0 {
                        break;
                    }
                    v += 1;
                }
            }
        }
        assert!(checked > 100_000);
    }
}
