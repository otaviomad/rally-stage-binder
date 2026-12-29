//! Pure-Rust Kunos `DarkMatter` global illumination (`DMSHTextures`) and precomputed sun shadow
//! (`PrecomputedShadowsMaps`) baker.
//!
//! Both systems share one unified sparse 2.5D brick atlas matching stock Assetto Corsa Rally:
//! - `T_IndirectionTexture_M` (`Texture2D`, `PF_B8G8R8A8`, `IX × IY`, memory `[B, G, R, A]` =
//!   `[0, brick_y, brick_x, lod]`, empty sentinel `[255, 255, 255, 255]`).
//! - `T_ProbeColumnsHeightAtlas_M` (`Texture2D`, `PF_G16`, `W × H`, `W = H = 8 * N_bricks`).
//! - `T_ProbesSHCoeff_0` (`VolumeTexture`, `PF_FloatRGBA`, `W × H × 4`, ground-bounce L0 RGB +
//!   AO SH0 A).
//! - `T_ProbesSHCoeff_1..5` (`VolumeTexture`, `PF_B8G8R8A8`, `W × H × 4`, AO SH1..8 + ground-bounce
//!   L1 RGB + unit bent normal packed into `SH5.{G,B,A}`).
//! - `T_BakedShadow_0..3` (`VolumeTexture`, `PF_B8G8R8A8`, `W × H × 4`, 16 time-of-day sun shadow
//!   slices spanning `sun_time_range`).
//!
//! Empirical constants verified offline against stock `WalesS4HafrenSouth` (`pakchunk23`):
//! - Adjacent bricks share border vertices (`col7 == next col0`, `row7 == next row0`, exact 0 diff).
//! - Vertical probe offsets inside the `4000 cm` (`40 m`) `DMIrradianceBrickExtent.Z` span follow
//!   quadratic texel-center warping `((z + 0.5) / 4.0)^2 * 40.0 = [0.625, 5.625, 15.625, 30.625] m`.
//! - Sun direction follows standard NOAA/UDS solar geometry in UE world axes (`+X = North`,
//!   `+Y = East`, `+Z = Up`), matching `WalesS4` `TimeRange = [735, 1649]` across slices `0..15`.
//! - SH basis uses UE5 `FSHVector3` signs (`Y1,-1 = -c*y`, `Y1,0 = +c*z`, `Y1,1 = -c*x`).

use anyhow::{Result, bail};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::time::Instant;

/// Horizontal probe count per brick (`8 × 8`, sharing border vertices with neighbors).
pub const BRICK_SIZE_XY: usize = 8;
/// Vertical probe count per brick column.
pub const BRICK_SIZE_Z: usize = 4;
/// Number of precomputed sun shadow time-of-day slices packed across `T_BakedShadow_0..3`.
pub const NUM_SHADOW_SLICES: usize = 16;
/// Maximum atlas brick count per axis (`u8` `255` is reserved for empty indirection sentinel).
pub const MAX_ATLAS_BRICKS_PER_AXIS: usize = 254;
/// Default cap on total allocated bricks across all LODs.
pub const DEFAULT_MAX_TOTAL_BRICKS: usize = 16_000;

/// Brick XY extents in UE centimeters for LOD0, LOD1, and LOD2 (shared by all 5 stock stages).
pub const BRICK_EXTENT_XY_CM: [f32; 3] = [1_400.0, 5_600.0, 11_200.0];
/// Brick XY extents in meters for LOD0, LOD1, and LOD2.
pub const BRICK_EXTENT_XY_M: [f32; 3] = [14.0, 56.0, 112.0];
/// Brick Z extent in UE centimeters.
pub const BRICK_EXTENT_Z_CM: f32 = 4_000.0;
/// Brick Z extent in meters.
pub const BRICK_EXTENT_Z_M: f32 = 40.0;
/// Probe XY spacing in meters per LOD (`extent / (8 - 1)` for shared brick borders).
pub const PROBE_STEP_M: [f32; 3] = [2.0, 8.0, 16.0];
/// Indirection cell span per brick per LOD (`1×1`, `4×4`, `8×8`).
const LOD_CELL_SPAN: [usize; 3] = [1, 4, 8];

/// Vertical probe heights above column terrain base (`m`), matching stock quadratic texel-center
/// warping `((z + 0.5) / 4.0)^2 * 40.0` verified against `WalesS4HafrenSouth`.
pub const PROBE_Z_OFFSETS_M: [f32; BRICK_SIZE_Z] = [0.625, 5.625, 15.625, 30.625];

/// `sqrt(4 * pi)` — full-sphere AO SH0 value and `DMSHScaleOffsets[0].scale`.
pub const SQRT_4PI: f32 = 3.544_907_7;
/// `sqrt(pi)` — flat open upper-hemisphere AO SH0 value.
pub const SQRT_PI: f32 = 1.772_453_9;

// Exact UE5 FSHVector3 real spherical harmonics normalization constants.
const SH_C0: f32 = 0.282_094_8;
const SH_C1: f32 = 0.488_602_52;
const SH_C2_M2: f32 = 1.092_548_4;
const SH_C2_0: f32 = 0.315_391_57;
const SH_C2_2: f32 = 0.546_274_24;

const CANOPY_GRID_CELL_M: f32 = 16.0;
const MIN_SUN_ELEVATION_DEG: f32 = 3.5;
const MIN_SH_SCALE: f32 = 1e-4;
const MAX_HEIGHT_MIP_LEVELS: usize = 10;

/// Borrowed view over a stage's 2D terrain heightfield (and optional linear ground albedo).
#[derive(Debug, Clone, Copy)]
pub struct DmHeightfieldView<'a> {
    /// Grid column count (`+X` direction).
    pub nx: usize,
    /// Grid row count (`+Y` direction).
    pub ny: usize,
    /// World UE `+X` coordinate (meters) of column `0`.
    pub origin_x_m: f32,
    /// World UE `+Y` coordinate (meters) of row `0`.
    pub origin_y_m: f32,
    /// Uniform grid spacing (meters), typically `2.0 m`.
    pub cell_size_m: f32,
    /// Row-major (`y * nx + x`) terrain heights in UE meters.
    pub heights_m: &'a [f32],
    /// Optional row-major linear RGB ground albedo per height cell (`[0.0..=1.0]`).
    pub albedo_rgb: Option<&'a [[f32; 3]]>,
}

impl DmHeightfieldView<'_> {
    /// Validate grid dimensions, spacing, and slice lengths.
    pub fn validate(&self) -> Result<()> {
        if self.nx < 2 || self.ny < 2 {
            bail!(
                "DmHeightfieldView requires at least 2x2 grid, got {}x{}",
                self.nx,
                self.ny
            );
        }
        if !self.cell_size_m.is_finite() || self.cell_size_m <= 0.0 {
            bail!(
                "DmHeightfieldView cell_size_m must be finite and > 0, got {}",
                self.cell_size_m
            );
        }
        let expected = self.nx.saturating_mul(self.ny);
        if self.heights_m.len() != expected {
            bail!(
                "DmHeightfieldView heights_m length {} != nx*ny ({expected})",
                self.heights_m.len()
            );
        }
        if let Some(alb) = self.albedo_rgb
            && alb.len() != expected
        {
            bail!(
                "DmHeightfieldView albedo_rgb length {} != nx*ny ({expected})",
                alb.len()
            );
        }
        Ok(())
    }

    #[inline]
    fn world_max_x_m(&self) -> f32 {
        self.origin_x_m + (self.nx - 1) as f32 * self.cell_size_m
    }

    #[inline]
    fn world_max_y_m(&self) -> f32 {
        self.origin_y_m + (self.ny - 1) as f32 * self.cell_size_m
    }

    /// Bilinearly sample terrain height at UE `(x_m, y_m)`, clamping to grid borders.
    #[inline]
    pub fn sample_height(&self, x_m: f32, y_m: f32) -> f32 {
        let fx = ((x_m - self.origin_x_m) / self.cell_size_m).clamp(0.0, (self.nx - 1) as f32);
        let fy = ((y_m - self.origin_y_m) / self.cell_size_m).clamp(0.0, (self.ny - 1) as f32);
        let x0 = (fx.floor() as usize).min(self.nx - 1);
        let y0 = (fy.floor() as usize).min(self.ny - 1);
        let x1 = (x0 + 1).min(self.nx - 1);
        let y1 = (y0 + 1).min(self.ny - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let h00 = self.heights_m[y0 * self.nx + x0];
        let h10 = self.heights_m[y0 * self.nx + x1];
        let h01 = self.heights_m[y1 * self.nx + x0];
        let h11 = self.heights_m[y1 * self.nx + x1];
        let hx0 = h00 + (h10 - h00) * tx;
        let hx1 = h01 + (h11 - h01) * tx;
        hx0 + (hx1 - hx0) * ty
    }

    /// Nearest-cell linear ground albedo RGB at UE `(x_m, y_m)`, falling back to `fallback`.
    #[inline]
    pub fn sample_albedo(&self, x_m: f32, y_m: f32, fallback: [f32; 3]) -> [f32; 3] {
        let Some(alb) = self.albedo_rgb else {
            return fallback;
        };
        let ix = ((x_m - self.origin_x_m) / self.cell_size_m)
            .round()
            .clamp(0.0, (self.nx - 1) as f32) as usize;
        let iy = ((y_m - self.origin_y_m) / self.cell_size_m)
            .round()
            .clamp(0.0, (self.ny - 1) as f32) as usize;
        alb[iy * self.nx + ix]
    }
}

/// Compact tree or shrub canopy proxy used for ambient occlusion, bounce, and sun shadow rays.
///
/// Interpreted as an axis-aligned ellipsoid centered at `center_ue_m` with horizontal radius
/// `radius_m` and vertical semi-axis `half_height_m` (if `half_height_m <= 0.0`, treated as a
/// sphere of radius `radius_m`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DmCanopyPrimitive {
    /// Canopy center in UE meters `[x, y, z]`.
    pub center_ue_m: [f32; 3],
    /// Horizontal radius in meters.
    pub radius_m: f32,
    /// Vertical half-height in meters (`<= 0.0` falls back to `radius_m`).
    pub half_height_m: f32,
    /// Transmittance attenuation per hit (`0.0` transparent .. `1.0` fully opaque).
    pub opacity: f32,
    /// Linear RGB foliage bounce albedo.
    pub albedo_rgb: [f32; 3],
}

/// Stock-matched Assetto Corsa Rally biome archetypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmBiome {
    /// Wales-like damp forest & moorland (`WalesS4HafrenSouth`).
    Temperate,
    /// Greece-like dry gravel hills (`GreeceS3Elatia`).
    MediterraneanDry,
    /// Sweden-like winter snow forest (`SwedenS1Vargasen`).
    NordicSnow,
    /// Monte Carlo / high alpine mountain stage (`MonteCarloS1Bollene`).
    Alpine,
    /// High-sun savanna / tropical dirt stage.
    TropicalSavanna,
}

/// Biome lighting preset matched to stock ACR `SkyLight`, `Sun`, `PostProcess`, and fog values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DmBiomeLightingPreset {
    pub biome: DmBiome,
    /// Latitude (degrees, north positive) driving solar trajectory.
    pub latitude_deg: f32,
    /// Day of year (`1..=365`) driving solar declination.
    pub day_of_year: f32,
    /// Default UDS `PrecomputedShadowsDayTime` (`0..2400`).
    pub sun_day_time: f32,
    /// UDS `PrecomputedShadowsTimeRange` `[start, end]` (`0..2400`) across 16 shadow slices.
    pub sun_time_range: [f32; 2],
    pub dm_occlusion_pow: f32,
    pub dm_sky_bounce: f32,
    pub dm_sun_bounce: f32,
    pub skylight_intensity: f32,
    pub skylight_lower_hemisphere_color: [f32; 3],
    pub ground_bounce_scale: f32,
    pub default_ground_albedo: [f32; 3],
    pub cloud_coverage: f32,
    pub fog_amount: f32,
    /// Exposure compensation applied after `DMSHTextures` are bound, balanced per biome so dense
    /// forested canopies retain shadow separation without blowing out arid gravel or snow.
    pub auto_exposure_bias: f32,
    /// `BC_DMSky_*::SkyAtmosphere.MieScatteringScale` (Wales donor `0.012`, stock Greece `0.0072`).
    pub mie_scattering_scale: f32,
    /// `BC_DMSky_*::SkyAtmosphere.HeightFogContribution` (Wales donor `4.124`, stock Greece `3.011`).
    pub height_fog_contribution: f32,
}

/// Minimum isotropic shadow-fill L0 bounce per biome preventing crushed-black foliage/bark/cliff
/// shadows on low-albedo stages (JP/DE/KE) while leaving bright desert (MX) and snow (SE) intact.
const fn shadow_bounce_floor_rgb(biome: DmBiome) -> [f32; 3] {
    match biome {
        DmBiome::Temperate => [0.35, 0.37, 0.27],
        DmBiome::MediterraneanDry => [0.24, 0.21, 0.14],
        DmBiome::NordicSnow => [0.22, 0.23, 0.25],
        DmBiome::Alpine => [0.28, 0.28, 0.22],
        DmBiome::TropicalSavanna => [0.36, 0.32, 0.22],
    }
}

impl DmBiomeLightingPreset {
    /// Stock-matched preset for a biome archetype.
    pub const fn for_biome(biome: DmBiome) -> Self {
        match biome {
            DmBiome::Temperate => Self {
                biome,
                latitude_deg: 52.45,
                day_of_year: 305.0,
                sun_day_time: 1_315.0,
                sun_time_range: [735.0, 1_649.0],
                dm_occlusion_pow: 1.12,
                dm_sky_bounce: 0.70,
                dm_sun_bounce: 0.58,
                skylight_intensity: 1.55,
                skylight_lower_hemisphere_color: [0.68, 0.65, 0.58],
                ground_bounce_scale: 1.05,
                default_ground_albedo: [0.14, 0.15, 0.08],
                cloud_coverage: 1.05,
                fog_amount: 1.40,
                auto_exposure_bias: 1.05,
                mie_scattering_scale: 0.011,
                height_fog_contribution: 3.2,
            },
            DmBiome::MediterraneanDry => Self {
                biome,
                latitude_deg: 38.70,
                day_of_year: 155.0,
                sun_day_time: 950.0,
                sun_time_range: [497.0, 1_991.0],
                dm_occlusion_pow: 1.25,
                dm_sky_bounce: 0.5,
                dm_sun_bounce: 0.5,
                skylight_intensity: 1.47,
                skylight_lower_hemisphere_color: [0.67, 0.80, 0.96],
                ground_bounce_scale: 1.00,
                default_ground_albedo: [0.175, 0.145, 0.085],
                cloud_coverage: 0.55,
                fog_amount: 1.05,
                auto_exposure_bias: 0.50,
                mie_scattering_scale: 0.0058,
                height_fog_contribution: 2.60,
            },
            DmBiome::NordicSnow => Self {
                biome,
                latitude_deg: 59.90,
                day_of_year: 46.0,
                sun_day_time: 1_250.0,
                sun_time_range: [785.0, 1_671.0],
                dm_occlusion_pow: 2.00,
                dm_sky_bounce: 0.5,
                dm_sun_bounce: 0.5,
                skylight_intensity: 0.70,
                skylight_lower_hemisphere_color: [0.62, 0.64, 0.60],
                ground_bounce_scale: 1.02,
                default_ground_albedo: [0.80, 0.80, 0.80],
                cloud_coverage: 0.65,
                fog_amount: 1.05,
                auto_exposure_bias: 0.45,
                mie_scattering_scale: 0.0085,
                height_fog_contribution: 3.3,
            },
            DmBiome::Alpine => Self {
                biome,
                latitude_deg: 44.00,
                day_of_year: 20.0,
                sun_day_time: 1_293.0,
                sun_time_range: [800.0, 1_742.0],
                dm_occlusion_pow: 1.59,
                dm_sky_bounce: 0.60,
                dm_sun_bounce: 0.55,
                skylight_intensity: 1.5,
                skylight_lower_hemisphere_color: [0.54, 0.54, 0.52],
                ground_bounce_scale: 1.00,
                default_ground_albedo: [0.19, 0.175, 0.115],
                cloud_coverage: 0.60,
                fog_amount: 1.00,
                auto_exposure_bias: 0.60,
                mie_scattering_scale: 0.0085,
                height_fog_contribution: 3.3,
            },
            DmBiome::TropicalSavanna => Self {
                biome,
                latitude_deg: -0.70,
                day_of_year: 170.0,
                sun_day_time: 1_100.0,
                sun_time_range: [650.0, 1_800.0],
                dm_occlusion_pow: 1.35,
                dm_sky_bounce: 0.62,
                dm_sun_bounce: 0.55,
                skylight_intensity: 1.5,
                skylight_lower_hemisphere_color: [0.85, 0.74, 0.60],
                ground_bounce_scale: 1.05,
                default_ground_albedo: [0.22, 0.17, 0.10],
                cloud_coverage: 0.50,
                fog_amount: 1.00,
                auto_exposure_bias: 0.60,
                mie_scattering_scale: 0.0072,
                height_fog_contribution: 3.011,
            },
        }
    }
}

/// Tunable sampling and atlas budget parameters for `bake_dm_gi`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DmGiBakeConfig {
    /// Upper-hemisphere stratified Fibonacci rays per probe (clamped `16..=128`).
    pub hemisphere_rays: usize,
    /// Lower-hemisphere stratified Fibonacci rays per probe for ground bounce (clamped `4..=32`).
    pub ground_rays: usize,
    /// Road-corridor distance (meters) receiving `14 m` LOD0 bricks.
    pub lod0_radius_m: f32,
    /// Mid-field distance (meters) receiving `56 m` LOD1 bricks.
    pub lod1_radius_m: f32,
    /// Hard cap on total allocated bricks (clamped `<= 16_000` default / `<= 254^2`).
    pub max_total_bricks: usize,
    /// Maximum raymarch distance (meters) for directional sun shadows.
    pub max_shadow_ray_dist_m: f32,
    /// Maximum raymarch distance (meters) for upper-hemisphere GI/AO rays.
    pub max_gi_ray_dist_m: f32,
    /// Maximum DDA traversal distance (meters) against tree/shrub canopies.
    pub max_canopy_ray_dist_m: f32,
    /// Whether to raymarch the 16 `T_BakedShadow_0..3` time-of-day slices.
    pub bake_shadows: bool,
}

impl Default for DmGiBakeConfig {
    fn default() -> Self {
        Self {
            hemisphere_rays: 48,
            ground_rays: 12,
            lod0_radius_m: 70.0,
            lod1_radius_m: 320.0,
            max_total_bricks: DEFAULT_MAX_TOTAL_BRICKS,
            max_shadow_ray_dist_m: 1_200.0,
            max_gi_ray_dist_m: 240.0,
            max_canopy_ray_dist_m: 120.0,
            bake_shadows: true,
        }
    }
}

/// Complete input bundle passed into [`bake_dm_gi`].
#[derive(Debug, Clone, Copy)]
pub struct DmGiBakeInput<'a> {
    pub heightfield: DmHeightfieldView<'a>,
    pub canopy: &'a [DmCanopyPrimitive],
    pub route_points_ue_m: &'a [[f32; 3]],
    pub preset: DmBiomeLightingPreset,
    pub config: DmGiBakeConfig,
}

/// Per-stage brick allocation and timing telemetry returned by [`bake_dm_gi`].
#[derive(Debug, Clone, PartialEq)]
pub struct DmGiBakeTelemetry {
    pub lod0_bricks: usize,
    pub lod1_bricks: usize,
    pub lod2_bricks: usize,
    pub total_bricks: usize,
    pub atlas_bricks_per_axis: usize,
    pub indirection_dims: [u32; 2],
    pub atlas_dims: [u32; 3],
    pub atlas_build_ms: f64,
    pub gi_bake_ms: f64,
    pub shadow_bake_ms: f64,
    pub pack_ms: f64,
    pub total_ms: f64,
    pub sh0_a_z0_median: f32,
    pub sh0_a_z3_median: f32,
}

/// All 12 raw uncompressed textures and `SkyLight`/`Sun` metadata ready for `ue-asset`.
#[derive(Debug, Clone)]
pub struct BakedDmGiOutput {
    /// `IX × IY`, `PF_B8G8R8A8` memory `[B, G, R, A]`.
    pub indirection_bgra: Vec<u8>,
    /// `W × H`, `PF_G16` little-endian `u16`.
    pub height_atlas_g16: Vec<u8>,
    /// `W × H × 4`, `PF_FloatRGBA` little-endian IEEE-754 binary16 `[R, G, B, A]`.
    pub sh0_rgba16f: Vec<u8>,
    /// `T_ProbesSHCoeff_1..5`, each `W × H × 4`, `PF_B8G8R8A8` memory `[B, G, R, A]`.
    pub sh1_to_5_bgra: [Vec<u8>; 5],
    /// `T_BakedShadow_0..3`, each `W × H × 4`, `PF_B8G8R8A8` memory `[B, G, R, A]`.
    pub baked_shadows_bgra: [Vec<u8>; 4],
    pub indirection_dims: [u32; 2],
    pub atlas_dims: [u32; 3],
    pub dm_global_bounds_min_cm: [f64; 3],
    pub dm_global_bounds_max_cm: [f64; 3],
    /// `[scale_cm, offset_cm]`: `base_z_cm = u16 / 65535.0 * scale_cm + offset_cm`.
    pub dm_height_scale_offset_cm: [f32; 2],
    /// `[scale, offset]` for SH coeffs `0..8` (`[0] = [SQRT_4PI, 0.0]`).
    pub dm_sh_scale_offsets: [[f32; 2]; 9],
    pub dm_irradiance_brick_size: [[i32; 3]; 3],
    pub dm_irradiance_brick_extent_cm: [[f32; 3]; 3],
    pub dm_num_brick_lods: i32,
    pub sun_directions_ue: [[f32; 3]; NUM_SHADOW_SLICES],
    pub telemetry: DmGiBakeTelemetry,
}

// ---------------------------------------------------------------------------
// IEEE-754 binary16 conversion (zero external crate dependency)
// ---------------------------------------------------------------------------

/// Convert an `f32` to IEEE-754 binary16 bits with round-to-nearest-even semantics.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        if frac == 0 {
            return sign | 0x7c00;
        }
        // Quiet NaN preserving payload hint
        return sign | 0x7e00 | ((frac >> 13) as u16);
    }

    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let half_mant = mant >> shift;
        let rem_mask = (1u32 << shift) - 1;
        let rem = mant & rem_mask;
        let half_way = 1u32 << (shift - 1);
        let round = u16::from(rem > half_way || (rem == half_way && (half_mant & 1) != 0));
        return sign | (half_mant as u16).saturating_add(round);
    }

    let half_mant = frac >> 13;
    let rem = frac & 0x1fff;
    let round = u16::from(rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0));
    sign | ((half_exp as u16) << 10) | ((half_mant as u16) + round)
}

/// Convert IEEE-754 binary16 bits back to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = (u32::from(h & 0x8000)) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = h & 0x03ff;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = u32::from(frac);
        let mut e: i32 = -14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03ff;
        let exp32 = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | exp32 | (f << 13));
    }
    if exp == 31 {
        let frac32 = if frac == 0 {
            0
        } else {
            0x0040_0000 | (u32::from(frac) << 13)
        };
        return f32::from_bits(sign | 0x7f80_0000 | frac32);
    }
    let exp32 = ((i32::from(exp) - 15 + 127) as u32) << 23;
    f32::from_bits(sign | exp32 | (u32::from(frac) << 13))
}

// ---------------------------------------------------------------------------
// Solar geometry (UE world axes: +X = North, +Y = East, +Z = Up)
// ---------------------------------------------------------------------------

/// Compute a unit vector pointing *toward* the sun in UE world XYZ (`+X = North`, `+Y = East`,
/// `+Z = Up`) using standard NOAA/UDS solar geometry, clamped above `MIN_SUN_ELEVATION_DEG` so
/// low sunrise/sunset slices trace meaningful terrain/tree shadows.
pub fn sun_direction_ue(latitude_deg: f32, day_of_year: f32, day_time: f32) -> [f32; 3] {
    let lat = latitude_deg.to_radians();
    let decl_deg = 23.44 * (TAU * (day_of_year - 81.0) / 365.0).sin();
    let decl = decl_deg.to_radians();
    let hour = day_time / 100.0;
    let hour_angle = ((hour - 12.0) * 15.0).to_radians();

    let sin_el = lat.sin() * decl.sin() + lat.cos() * decl.cos() * hour_angle.cos();
    let north = lat.cos() * decl.sin() - lat.sin() * decl.cos() * hour_angle.cos();
    let east = -decl.cos() * hour_angle.sin();

    let min_z = MIN_SUN_ELEVATION_DEG.to_radians().sin();
    let z = sin_el.max(min_z);
    let horiz_len = (north * north + east * east).sqrt();
    if horiz_len <= 1e-6 {
        return [0.0, 0.0, 1.0];
    }
    let horiz_scale = (1.0 - z * z).max(0.0).sqrt() / horiz_len;
    [north * horiz_scale, east * horiz_scale, z]
}

/// Compute all 16 unit sun vectors spanning `preset.sun_time_range`.
pub fn sun_directions_for_range(preset: &DmBiomeLightingPreset) -> [[f32; 3]; NUM_SHADOW_SLICES] {
    let [t0, t1] = preset.sun_time_range;
    let mut dirs = [[0.0_f32; 3]; NUM_SHADOW_SLICES];
    for (s, slot) in dirs.iter_mut().enumerate() {
        let u = s as f32 / (NUM_SHADOW_SLICES - 1) as f32;
        let t = t0 + (t1 - t0) * u;
        *slot = sun_direction_ue(preset.latitude_deg, preset.day_of_year, t);
    }
    dirs
}

// ---------------------------------------------------------------------------
// Acceleration structures: 2D max-height mip pyramid + 2D canopy CSR grid
// ---------------------------------------------------------------------------

struct HeightMipLevel {
    nx: usize,
    ny: usize,
    max_h: Vec<f32>,
}

struct HeightMipPyramid<'a> {
    hf: DmHeightfieldView<'a>,
    levels: Vec<HeightMipLevel>,
    min_h: f32,
    max_h: f32,
}

impl<'a> HeightMipPyramid<'a> {
    fn build(hf: DmHeightfieldView<'a>) -> Self {
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        for &h in hf.heights_m {
            if h < min_h {
                min_h = h;
            }
            if h > max_h {
                max_h = h;
            }
        }
        if !min_h.is_finite() || !max_h.is_finite() {
            min_h = 0.0;
            max_h = 0.0;
        }

        // Level 0 stores per-cell max of the 4 quad corners so bilinear terrain inside cell (x,y)
        // is guaranteed <= levels[0].max_h[y * nx + x].
        let mut base = Vec::with_capacity(hf.nx * hf.ny);
        for y in 0..hf.ny {
            let y1 = (y + 1).min(hf.ny - 1);
            for x in 0..hf.nx {
                let x1 = (x + 1).min(hf.nx - 1);
                let h00 = hf.heights_m[y * hf.nx + x];
                let h10 = hf.heights_m[y * hf.nx + x1];
                let h01 = hf.heights_m[y1 * hf.nx + x];
                let h11 = hf.heights_m[y1 * hf.nx + x1];
                base.push(h00.max(h10).max(h01).max(h11));
            }
        }

        let mut levels = Vec::with_capacity(MAX_HEIGHT_MIP_LEVELS);
        levels.push(HeightMipLevel {
            nx: hf.nx,
            ny: hf.ny,
            max_h: base,
        });

        while levels.len() < MAX_HEIGHT_MIP_LEVELS {
            let prev = &levels[levels.len() - 1];
            if prev.nx <= 2 && prev.ny <= 2 {
                break;
            }
            let nx = prev.nx.div_ceil(2);
            let ny = prev.ny.div_ceil(2);
            let mut next = Vec::with_capacity(nx * ny);
            for y in 0..ny {
                let py0 = y * 2;
                let py1 = (py0 + 1).min(prev.ny - 1);
                for x in 0..nx {
                    let px0 = x * 2;
                    let px1 = (px0 + 1).min(prev.nx - 1);
                    let m = prev.max_h[py0 * prev.nx + px0]
                        .max(prev.max_h[py0 * prev.nx + px1])
                        .max(prev.max_h[py1 * prev.nx + px0])
                        .max(prev.max_h[py1 * prev.nx + px1]);
                    next.push(m);
                }
            }
            levels.push(HeightMipLevel {
                nx,
                ny,
                max_h: next,
            });
        }

        Self {
            hf,
            levels,
            min_h,
            max_h,
        }
    }

    #[inline]
    fn world_bounds(&self) -> (f32, f32, f32, f32) {
        (
            self.hf.origin_x_m,
            self.hf.origin_y_m,
            self.hf.world_max_x_m(),
            self.hf.world_max_y_m(),
        )
    }

    #[inline]
    fn cell_max_h(&self, mip: usize, wx: f32, wy: f32) -> f32 {
        let lvl = &self.levels[mip];
        let scale = self.hf.cell_size_m * (1usize << mip) as f32;
        let ix = ((wx - self.hf.origin_x_m) / scale).floor();
        let iy = ((wy - self.hf.origin_y_m) / scale).floor();
        if ix < 0.0 || iy < 0.0 || ix >= lvl.nx as f32 || iy >= lvl.ny as f32 {
            return f32::NEG_INFINITY;
        }
        lvl.max_h[iy as usize * lvl.nx + ix as usize]
    }

    /// Raymarch terrain heightfield using hierarchical mip skipping.
    ///
    /// Returns `Some((t_hit, hit_x, hit_y))` if the ray strikes terrain within `max_dist`.
    fn trace_ray(&self, origin: [f32; 3], dir: [f32; 3], max_dist: f32) -> Option<(f32, f32, f32)> {
        let [ox, oy, oz] = origin;
        let [dx, dy, dz] = dir;
        let (x_min, y_min, x_max, y_max) = self.world_bounds();
        let cs = self.hf.cell_size_m;
        let start_t = (0.25 * cs).max(0.35);

        if dz >= 0.0 && oz >= self.max_h + 0.05 {
            return None;
        }

        let top_mip = self.levels.len().saturating_sub(1).min(5);
        let mut mip = top_mip;
        let mut t = start_t;

        while t < max_dist {
            if dz >= 0.0 && oz + dz * t > self.max_h + 0.05 {
                return None;
            }
            let px = ox + dx * t;
            let py = oy + dy * t;
            let pz = oz + dz * t;
            if px < x_min || px > x_max || py < y_min || py > y_max {
                if (px < x_min && dx <= 0.0)
                    || (px > x_max && dx >= 0.0)
                    || (py < y_min && dy <= 0.0)
                    || (py > y_max && dy >= 0.0)
                {
                    return None;
                }
                t += cs * 4.0;
                continue;
            }

            if mip == 0 {
                let h = self.hf.sample_height(px, py);
                if h >= pz {
                    return Some((t, px, py));
                }
                // Advance conservatively at fine resolution; widen gently once far away
                let step = if t < 24.0 {
                    cs * 0.5
                } else {
                    cs * (1.0 + (t - 24.0) * 0.015).min(2.5)
                };
                // Allow stepping back up one mip if well above local max
                let next_pz = pz.min(oz + dz * (t + step));
                if next_pz > self.cell_max_h(1.min(top_mip), px, py) + 0.1 && top_mip >= 1 {
                    mip = 1;
                }
                t += step;
            } else {
                let mip_cell = cs * (1usize << mip) as f32;
                let step = (mip_cell * 0.5).min(max_dist - t).max(cs * 0.5);
                let ex = ox + dx * (t + step);
                let ey = oy + dy * (t + step);
                let z_lo = pz.min(oz + dz * (t + step));
                let mx_h = self
                    .cell_max_h(mip, px, py)
                    .max(self.cell_max_h(mip, ex, ey));
                if z_lo > mx_h + 0.05 {
                    t += step;
                    if mip < top_mip {
                        let up_h =
                            self.cell_max_h(mip + 1, px, py)
                                .max(self.cell_max_h(mip + 1, ex, ey));
                        if z_lo > up_h + 0.05 {
                            mip += 1;
                        }
                    }
                } else {
                    mip -= 1;
                }
            }
        }
        None
    }

    /// Fast boolean occlusion test against terrain for directional sun shadows.
    #[inline]
    fn is_occluded(&self, origin: [f32; 3], dir: [f32; 3], max_dist: f32) -> bool {
        self.trace_ray(origin, dir, max_dist).is_some()
    }
}

#[derive(Clone, Copy)]
struct PackedCanopy {
    center: [f32; 3],
    inv_r: f32,
    inv_rz: f32,
    opacity: f32,
    albedo: [f32; 3],
}

struct CanopyGrid {
    origin_x: f32,
    origin_y: f32,
    cell_size: f32,
    nx: usize,
    ny: usize,
    offsets: Vec<u32>,
    indices: Vec<u32>,
    prims: Vec<PackedCanopy>,
}

impl CanopyGrid {
    fn build(canopy: &[DmCanopyPrimitive]) -> Option<Self> {
        let mut prims = Vec::new();
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for c in canopy {
            if !c.radius_m.is_finite() || c.radius_m <= 0.05 || c.opacity <= 0.01 {
                continue;
            }
            let rz = if c.half_height_m.is_finite() && c.half_height_m > 0.05 {
                c.half_height_m
            } else {
                c.radius_m
            };
            min_x = min_x.min(c.center_ue_m[0] - c.radius_m);
            min_y = min_y.min(c.center_ue_m[1] - c.radius_m);
            max_x = max_x.max(c.center_ue_m[0] + c.radius_m);
            max_y = max_y.max(c.center_ue_m[1] + c.radius_m);
            prims.push(PackedCanopy {
                center: c.center_ue_m,
                inv_r: 1.0 / c.radius_m,
                inv_rz: 1.0 / rz,
                opacity: c.opacity.clamp(0.0, 1.0),
                albedo: c.albedo_rgb,
            });
        }
        if prims.is_empty() {
            return None;
        }

        let cell_size = CANOPY_GRID_CELL_M;
        let nx = (((max_x - min_x) / cell_size).ceil() as usize + 1).max(1);
        let ny = (((max_y - min_y) / cell_size).ceil() as usize + 1).max(1);
        let cell_count = nx * ny;
        let mut counts = vec![0u32; cell_count];

        let cell_span = |p: &PackedCanopy| -> (usize, usize, usize, usize) {
            let r = 1.0 / p.inv_r;
            let cx0 = ((p.center[0] - r - min_x) / cell_size).floor().max(0.0) as usize;
            let cy0 = ((p.center[1] - r - min_y) / cell_size).floor().max(0.0) as usize;
            let cx1 = (((p.center[0] + r - min_x) / cell_size).floor() as usize).min(nx - 1);
            let cy1 = (((p.center[1] + r - min_y) / cell_size).floor() as usize).min(ny - 1);
            (cx0.min(nx - 1), cy0.min(ny - 1), cx1, cy1)
        };

        for p in &prims {
            let (x0, y0, x1, y1) = cell_span(p);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    counts[y * nx + x] += 1;
                }
            }
        }

        let mut offsets = Vec::with_capacity(cell_count + 1);
        let mut running = 0u32;
        offsets.push(0);
        for c in &counts {
            running += *c;
            offsets.push(running);
        }

        let mut cursors = offsets[..cell_count].to_vec();
        let mut indices = vec![0u32; running as usize];
        for (pi, p) in prims.iter().enumerate() {
            let (x0, y0, x1, y1) = cell_span(p);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let ci = y * nx + x;
                    let slot = cursors[ci] as usize;
                    indices[slot] = pi as u32;
                    cursors[ci] += 1;
                }
            }
        }

        Some(Self {
            origin_x: min_x,
            origin_y: min_y,
            cell_size,
            nx,
            ny,
            offsets,
            indices,
            prims,
        })
    }

    /// Trace ray through canopy CSR grid via 2D Amanatides–Woo DDA.
    ///
    /// Returns `(transmittance, closest_hit_t, closest_hit_albedo)`.
    fn trace_ray(&self, origin: [f32; 3], dir: [f32; 3], max_dist: f32) -> (f32, f32, [f32; 3]) {
        let mut transmittance = 1.0_f32;
        let mut closest_t = max_dist;
        let mut hit_albedo = [0.0_f32; 3];

        let max_x = self.origin_x + self.nx as f32 * self.cell_size;
        let max_y = self.origin_y + self.ny as f32 * self.cell_size;
        let Some((t_enter, t_exit)) = clip_ray_aabb_2d(
            [origin[0], origin[1]],
            [dir[0], dir[1]],
            [self.origin_x, self.origin_y],
            [max_x, max_y],
            max_dist,
        ) else {
            return (1.0, max_dist, hit_albedo);
        };

        let start_x = origin[0] + dir[0] * t_enter;
        let start_y = origin[1] + dir[1] * t_enter;
        let mut cx = (((start_x - self.origin_x) / self.cell_size).floor() as i32)
            .clamp(0, self.nx as i32 - 1);
        let mut cy = (((start_y - self.origin_y) / self.cell_size).floor() as i32)
            .clamp(0, self.ny as i32 - 1);

        let (step_x, t_delta_x, mut t_max_x) = dda_axis(
            origin[0],
            dir[0],
            self.origin_x,
            self.cell_size,
            cx,
            t_enter,
        );
        let (step_y, t_delta_y, mut t_max_y) = dda_axis(
            origin[1],
            dir[1],
            self.origin_y,
            self.cell_size,
            cy,
            t_enter,
        );

        let mut t_cur = t_enter;
        while t_cur <= t_exit
            && cx >= 0
            && cy >= 0
            && (cx as usize) < self.nx
            && (cy as usize) < self.ny
        {
            let t_next = t_max_x.min(t_max_y).min(t_exit);
            let ci = cy as usize * self.nx + cx as usize;
            let lo = self.offsets[ci] as usize;
            let hi = self.offsets[ci + 1] as usize;
            for &pi in &self.indices[lo..hi] {
                let p = &self.prims[pi as usize];
                if let Some(t_hit) =
                    intersect_ellipsoid(origin, dir, p, t_cur, t_next.min(max_dist))
                {
                    // Check exact cell ownership on the entry point so multi-cell canopies are
                    // attenuated once rather than once per visited cell.
                    let hx = origin[0] + dir[0] * t_hit;
                    let hy = origin[1] + dir[1] * t_hit;
                    let hcx = (((hx - self.origin_x) / self.cell_size).floor() as i32)
                        .clamp(0, self.nx as i32 - 1);
                    let hcy = (((hy - self.origin_y) / self.cell_size).floor() as i32)
                        .clamp(0, self.ny as i32 - 1);
                    if hcx == cx && hcy == cy {
                        transmittance *= 1.0 - p.opacity;
                        if t_hit < closest_t {
                            closest_t = t_hit;
                            hit_albedo = p.albedo;
                        }
                        if transmittance <= 0.02 {
                            return (0.0, closest_t, hit_albedo);
                        }
                    }
                }
            }

            if t_max_x < t_max_y {
                t_cur = t_max_x;
                t_max_x += t_delta_x;
                cx += step_x;
            } else {
                t_cur = t_max_y;
                t_max_y += t_delta_y;
                cy += step_y;
            }
        }
        (transmittance, closest_t, hit_albedo)
    }
}

#[inline]
fn dda_axis(
    o: f32,
    d: f32,
    origin: f32,
    cell_size: f32,
    cell: i32,
    t_enter: f32,
) -> (i32, f32, f32) {
    if d.abs() < 1e-6 {
        return (0, f32::INFINITY, f32::INFINITY);
    }
    if d > 0.0 {
        let next_edge = origin + (cell + 1) as f32 * cell_size;
        (1, cell_size / d, ((next_edge - o) / d).max(t_enter))
    } else {
        let next_edge = origin + cell as f32 * cell_size;
        (-1, -cell_size / d, ((next_edge - o) / d).max(t_enter))
    }
}

#[inline]
fn clip_ray_aabb_2d(
    origin: [f32; 2],
    dir: [f32; 2],
    min_b: [f32; 2],
    max_b: [f32; 2],
    max_dist: f32,
) -> Option<(f32, f32)> {
    let [ox, oy] = origin;
    let [dx, dy] = dir;
    let [x_min, y_min] = min_b;
    let [x_max, y_max] = max_b;
    let mut t0 = 0.0_f32;
    let mut t1 = max_dist;

    if dx.abs() < 1e-6 {
        if ox < x_min || ox > x_max {
            return None;
        }
    } else {
        let inv = 1.0 / dx;
        let a = (x_min - ox) * inv;
        let b = (x_max - ox) * inv;
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
    }

    if dy.abs() < 1e-6 {
        if oy < y_min || oy > y_max {
            return None;
        }
    } else {
        let inv = 1.0 / dy;
        let a = (y_min - oy) * inv;
        let b = (y_max - oy) * inv;
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
    }

    if t1 < t0 {
        return None;
    }
    Some((t0, t1))
}

#[inline]
fn intersect_ellipsoid(
    origin: [f32; 3],
    dir: [f32; 3],
    p: &PackedCanopy,
    t_min: f32,
    t_max: f32,
) -> Option<f32> {
    let rx = (origin[0] - p.center[0]) * p.inv_r;
    let ry = (origin[1] - p.center[1]) * p.inv_r;
    let rz = (origin[2] - p.center[2]) * p.inv_rz;

    let dx = dir[0] * p.inv_r;
    let dy = dir[1] * p.inv_r;
    let dz = dir[2] * p.inv_rz;

    let a = dx * dx + dy * dy + dz * dz;
    if a <= 1e-8 {
        return None;
    }
    let b = rx * dx + ry * dy + rz * dz;
    let c = rx * rx + ry * ry + rz * rz - 1.0;
    let disc = b * b - a * c;
    if disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    let t_near = (-b - s) / a;
    if t_near >= t_min && t_near <= t_max {
        return Some(t_near);
    }
    // Probe starts inside canopy: report exit hit only if checking at start cell (t_min == 0.0)
    let t_far = (-b + s) / a;
    if t_min == 0.0 && c < 0.0 && t_far > 0.0 && t_far <= t_max {
        return Some(0.0);
    }
    None
}

// ---------------------------------------------------------------------------
// Sparse 2.5D Brick Atlas Builder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BrickEntry {
    /// Atlas brick coordinates `(bx, by)`.
    atlas_bx: u8,
    atlas_by: u8,
    /// LOD (`0`, `1`, or `2`).
    lod: u8,
    /// World UE origin (meters) of probe `(0, 0)`.
    origin_x_m: f32,
    origin_y_m: f32,
}

struct BrickAtlasPlan {
    ix: usize,
    iy: usize,
    bounds_min_x_m: f32,
    bounds_min_y_m: f32,
    bounds_max_x_m: f32,
    bounds_max_y_m: f32,
    n_bricks_axis: usize,
    bricks: Vec<BrickEntry>,
    indirection_bgra: Vec<u8>,
    lod0_bricks: usize,
    lod1_bricks: usize,
    lod2_bricks: usize,
    num_lods: i32,
}

struct RouteDistGrid {
    origin_x: f32,
    origin_y: f32,
    cell_size: f32,
    nx: usize,
    ny: usize,
    offsets: Vec<u32>,
    pts: Vec<[f32; 2]>,
}

impl RouteDistGrid {
    fn build(route_pts: &[[f32; 3]], bounds: (f32, f32, f32, f32)) -> Option<Self> {
        if route_pts.is_empty() {
            return None;
        }
        let cell_size = 64.0_f32;
        let (x_min, y_min, x_max, y_max) = bounds;
        let nx = (((x_max - x_min) / cell_size).ceil() as usize + 1).max(1);
        let ny = (((y_max - y_min) / cell_size).ceil() as usize + 1).max(1);
        let count = nx * ny;
        let mut counts = vec![0u32; count];

        let to_cell = |p: &[f32; 3]| -> (usize, usize) {
            let cx = (((p[0] - x_min) / cell_size).floor() as isize).clamp(0, nx as isize - 1);
            let cy = (((p[1] - y_min) / cell_size).floor() as isize).clamp(0, ny as isize - 1);
            (cx as usize, cy as usize)
        };

        for p in route_pts {
            let (cx, cy) = to_cell(p);
            counts[cy * nx + cx] += 1;
        }

        let mut offsets = Vec::with_capacity(count + 1);
        let mut running = 0u32;
        offsets.push(0);
        for &c in &counts {
            running += c;
            offsets.push(running);
        }
        let mut cursors = offsets[..count].to_vec();
        let mut pts = vec![[0.0_f32; 2]; running as usize];
        for p in route_pts {
            let (cx, cy) = to_cell(p);
            let ci = cy * nx + cx;
            pts[cursors[ci] as usize] = [p[0], p[1]];
            cursors[ci] += 1;
        }

        Some(Self {
            origin_x: x_min,
            origin_y: y_min,
            cell_size,
            nx,
            ny,
            offsets,
            pts,
        })
    }

    fn min_dist_within(&self, wx: f32, wy: f32, max_radius: f32) -> f32 {
        let r_cells = (max_radius / self.cell_size).ceil() as isize + 1;
        let cx0 = ((wx - self.origin_x) / self.cell_size).floor() as isize;
        let cy0 = ((wy - self.origin_y) / self.cell_size).floor() as isize;
        let x_lo = (cx0 - r_cells).max(0) as usize;
        let y_lo = (cy0 - r_cells).max(0) as usize;
        let x_hi = (cx0 + r_cells).min(self.nx as isize - 1) as usize;
        let y_hi = (cy0 + r_cells).min(self.ny as isize - 1) as usize;
        let mut best_sq = max_radius * max_radius;
        for y in y_lo..=y_hi {
            for x in x_lo..=x_hi {
                let ci = y * self.nx + x;
                let lo = self.offsets[ci] as usize;
                let hi = self.offsets[ci + 1] as usize;
                for &[px, py] in &self.pts[lo..hi] {
                    let dx = px - wx;
                    let dy = py - wy;
                    let d2 = dx * dx + dy * dy;
                    if d2 < best_sq {
                        best_sq = d2;
                    }
                }
            }
        }
        best_sq.sqrt()
    }
}

struct ClassifiedBricks {
    lod0_cells: Vec<(usize, usize)>,
    lod1_blocks: Vec<(usize, usize)>,
    lod2_blocks: Vec<(usize, usize)>,
}

fn fit_bricks_to_budget(
    ix: usize,
    iy: usize,
    cell_dist: &[f32],
    config: &DmGiBakeConfig,
    max_bricks: usize,
) -> Result<ClassifiedBricks> {
    let mut lod0_r = config.lod0_radius_m.max(0.0);
    let mut lod1_r = config.lod1_radius_m.max(lod0_r);
    loop {
        let classified = classify_bricks(ix, iy, cell_dist, lod0_r, lod1_r);
        let total = classified.lod0_cells.len()
            + classified.lod1_blocks.len()
            + classified.lod2_blocks.len();
        if total <= max_bricks || (lod0_r <= 0.0 && lod1_r <= 0.0) {
            if total > max_bricks {
                bail!(
                    "Terrain requires {total} LOD2 bricks, exceeding max_total_bricks ({max_bricks})"
                );
            }
            return Ok(classified);
        }
        if lod0_r > 10.0 {
            lod0_r *= 0.80;
        } else {
            lod0_r = 0.0;
        }
        if lod1_r > 40.0 && lod0_r == 0.0 {
            lod1_r *= 0.80;
        } else if lod0_r == 0.0 {
            lod1_r = 0.0;
        }
    }
}

fn allocate_brick_indirection(
    ix: usize,
    iy: usize,
    bounds_min_m: [f32; 2],
    classified: &ClassifiedBricks,
    n_bricks_axis: usize,
) -> (Vec<BrickEntry>, Vec<u8>, i32) {
    let cell_m = BRICK_EXTENT_XY_M[0];
    let total_bricks =
        classified.lod0_cells.len() + classified.lod1_blocks.len() + classified.lod2_blocks.len();
    let mut bricks = Vec::with_capacity(total_bricks);
    let mut indirection_bgra = vec![255u8; ix * iy * 4];
    let mut max_lod_used = 0u8;

    let mut push_brick = |lod: u8, cell_x0: usize, cell_y0: usize| {
        let idx = bricks.len();
        let abx = (idx % n_bricks_axis) as u8;
        let aby = (idx / n_bricks_axis) as u8;
        max_lod_used = max_lod_used.max(lod);
        bricks.push(BrickEntry {
            atlas_bx: abx,
            atlas_by: aby,
            lod,
            origin_x_m: bounds_min_m[0] + cell_x0 as f32 * cell_m,
            origin_y_m: bounds_min_m[1] + cell_y0 as f32 * cell_m,
        });
        let span = LOD_CELL_SPAN[lod as usize];
        let y_end = (cell_y0 + span).min(iy);
        let x_end = (cell_x0 + span).min(ix);
        for cy in cell_y0..y_end {
            for cx in cell_x0..x_end {
                let p = (cy * ix + cx) * 4;
                // Only write empty cells so higher-detail LOD0/LOD1 entries are preserved.
                if indirection_bgra[p + 3] == 255 {
                    indirection_bgra[p] = 0; // B
                    indirection_bgra[p + 1] = aby; // G = brick_y
                    indirection_bgra[p + 2] = abx; // R = brick_x
                    indirection_bgra[p + 3] = lod; // A = lod
                }
            }
        }
    };

    for &(cx, cy) in &classified.lod0_cells {
        push_brick(0, cx, cy);
    }
    for &(bx1, by1) in &classified.lod1_blocks {
        push_brick(1, bx1 * LOD_CELL_SPAN[1], by1 * LOD_CELL_SPAN[1]);
    }
    for &(bx2, by2) in &classified.lod2_blocks {
        push_brick(2, bx2 * LOD_CELL_SPAN[2], by2 * LOD_CELL_SPAN[2]);
    }

    (bricks, indirection_bgra, i32::from(max_lod_used) + 1)
}

fn build_brick_atlas_plan(
    hf: DmHeightfieldView<'_>,
    route_pts: &[[f32; 3]],
    config: &DmGiBakeConfig,
) -> Result<BrickAtlasPlan> {
    let cell_m = BRICK_EXTENT_XY_M[0]; // 14.0 m
    let bounds_min_x_m = (hf.origin_x_m / cell_m).floor() * cell_m;
    let bounds_min_y_m = (hf.origin_y_m / cell_m).floor() * cell_m;
    let ix = (((hf.world_max_x_m() - bounds_min_x_m) / cell_m).ceil() as usize).max(1);
    let iy = (((hf.world_max_y_m() - bounds_min_y_m) / cell_m).ceil() as usize).max(1);
    let bounds_max_x_m = bounds_min_x_m + ix as f32 * cell_m;
    let bounds_max_y_m = bounds_min_y_m + iy as f32 * cell_m;

    let max_bricks = config
        .max_total_bricks
        .clamp(1, MAX_ATLAS_BRICKS_PER_AXIS * MAX_ATLAS_BRICKS_PER_AXIS);
    let route_grid = RouteDistGrid::build(
        route_pts,
        (
            bounds_min_x_m,
            bounds_min_y_m,
            bounds_max_x_m,
            bounds_max_y_m,
        ),
    );
    let search_cap = config.lod1_radius_m.max(config.lod0_radius_m).max(0.0) + BRICK_EXTENT_XY_M[2];

    let cell_dist: Vec<f32> = if let Some(rg) = &route_grid {
        (0..iy)
            .into_par_iter()
            .flat_map_iter(|cy| {
                let wy = bounds_min_y_m + (cy as f32 + 0.5) * cell_m;
                (0..ix).map(move |cx| {
                    let wx = bounds_min_x_m + (cx as f32 + 0.5) * cell_m;
                    rg.min_dist_within(wx, wy, search_cap)
                })
            })
            .collect()
    } else {
        vec![f32::INFINITY; ix * iy]
    };

    let classified = fit_bricks_to_budget(ix, iy, &cell_dist, config, max_bricks)?;
    let total_bricks =
        classified.lod0_cells.len() + classified.lod1_blocks.len() + classified.lod2_blocks.len();
    let n_bricks_axis = ((total_bricks as f64).sqrt().ceil() as usize).max(1);
    if n_bricks_axis > MAX_ATLAS_BRICKS_PER_AXIS {
        bail!("Atlas grid dimension {n_bricks_axis} exceeds max {MAX_ATLAS_BRICKS_PER_AXIS}");
    }

    let (bricks, indirection_bgra, num_lods) = allocate_brick_indirection(
        ix,
        iy,
        [bounds_min_x_m, bounds_min_y_m],
        &classified,
        n_bricks_axis,
    );

    Ok(BrickAtlasPlan {
        ix,
        iy,
        bounds_min_x_m,
        bounds_min_y_m,
        bounds_max_x_m,
        bounds_max_y_m,
        n_bricks_axis,
        bricks,
        indirection_bgra,
        lod0_bricks: classified.lod0_cells.len(),
        lod1_bricks: classified.lod1_blocks.len(),
        lod2_bricks: classified.lod2_blocks.len(),
        num_lods,
    })
}

fn classify_bricks(
    ix: usize,
    iy: usize,
    cell_dist: &[f32],
    lod0_r: f32,
    lod1_r: f32,
) -> ClassifiedBricks {
    let mut cell_is_l0 = vec![false; ix * iy];
    let mut l0 = Vec::new();
    if lod0_r > 0.0 {
        for cy in 0..iy {
            for cx in 0..ix {
                if cell_dist[cy * ix + cx] <= lod0_r {
                    cell_is_l0[cy * ix + cx] = true;
                    l0.push((cx, cy));
                }
            }
        }
    }

    let nx1 = ix.div_ceil(LOD_CELL_SPAN[1]);
    let ny1 = iy.div_ceil(LOD_CELL_SPAN[1]);
    let mut blk_is_l1 = vec![false; nx1 * ny1];
    let mut l1 = Vec::new();
    if lod1_r > 0.0 {
        for by1 in 0..ny1 {
            let cy0 = by1 * LOD_CELL_SPAN[1];
            let cy_end = (cy0 + LOD_CELL_SPAN[1]).min(iy);
            for bx1 in 0..nx1 {
                let cx0 = bx1 * LOD_CELL_SPAN[1];
                let cx_end = (cx0 + LOD_CELL_SPAN[1]).min(ix);
                let mut needs_l1 = false;
                let mut has_uncovered = false;
                for cy in cy0..cy_end {
                    for cx in cx0..cx_end {
                        let idx = cy * ix + cx;
                        if !cell_is_l0[idx] {
                            has_uncovered = true;
                            if cell_dist[idx] <= lod1_r {
                                needs_l1 = true;
                            }
                        }
                    }
                }
                if needs_l1 && has_uncovered {
                    blk_is_l1[by1 * nx1 + bx1] = true;
                    l1.push((bx1, by1));
                }
            }
        }
    }

    let nx2 = ix.div_ceil(LOD_CELL_SPAN[2]);
    let ny2 = iy.div_ceil(LOD_CELL_SPAN[2]);
    let mut l2 = Vec::new();
    for by2 in 0..ny2 {
        let cy0 = by2 * LOD_CELL_SPAN[2];
        let cy_end = (cy0 + LOD_CELL_SPAN[2]).min(iy);
        for bx2 in 0..nx2 {
            let cx0 = bx2 * LOD_CELL_SPAN[2];
            let cx_end = (cx0 + LOD_CELL_SPAN[2]).min(ix);
            let mut has_uncovered = false;
            'scan: for cy in cy0..cy_end {
                for cx in cx0..cx_end {
                    let bx1 = cx / LOD_CELL_SPAN[1];
                    let by1 = cy / LOD_CELL_SPAN[1];
                    if !cell_is_l0[cy * ix + cx] && !blk_is_l1[by1 * nx1 + bx1] {
                        has_uncovered = true;
                        break 'scan;
                    }
                }
            }
            if has_uncovered {
                l2.push((bx2, by2));
            }
        }
    }

    ClassifiedBricks {
        lod0_cells: l0,
        lod1_blocks: l1,
        lod2_blocks: l2,
    }
}

// ---------------------------------------------------------------------------
// Stratified Fibonacci Hemisphere Sampling & UE5 FSHVector3 Basis
// ---------------------------------------------------------------------------

struct RaySample {
    dir: [f32; 3],
    sh: [f32; 9],
}

fn eval_sh_basis(d: [f32; 3]) -> [f32; 9] {
    let [x, y, z] = d;
    [
        SH_C0,
        -SH_C1 * y,
        SH_C1 * z,
        -SH_C1 * x,
        SH_C2_M2 * x * y,
        -SH_C2_M2 * y * z,
        SH_C2_0 * (3.0 * z * z - 1.0),
        -SH_C2_M2 * x * z,
        SH_C2_2 * (x * x - y * y),
    ]
}

fn build_hemisphere_samples(count: usize, upper: bool) -> Vec<RaySample> {
    let golden_angle = PI * (3.0 - 5.0_f32.sqrt());
    let sign = if upper { 1.0_f32 } else { -1.0_f32 };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let z_abs = (i as f32 + 0.5) / count as f32;
        let r = (1.0 - z_abs * z_abs).max(0.0).sqrt();
        let phi = i as f32 * golden_angle;
        let dir = [r * phi.cos(), r * phi.sin(), sign * z_abs];
        out.push(RaySample {
            dir,
            sh: eval_sh_basis(dir),
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Per-brick baking
// ---------------------------------------------------------------------------

const PROBES_PER_BRICK: usize = BRICK_SIZE_XY * BRICK_SIZE_XY * BRICK_SIZE_Z;

/// Compact intermediate GI values stored per probe so `DMSHScaleOffsets[1..8]` can be computed
/// globally without double quantization.
#[derive(Clone, Copy)]
struct ProbeShRaw {
    /// Ground-bounce DC (`SH0.RGB`) + AO DC (`SH0.A`).
    sh0: [f32; 4],
    /// AO higher-order coeffs `SH[1..=8]`.
    ao_hi: [f32; 8],
    /// Ground-bounce L1 coeffs `[r1, r2, r3, g1, g2, g3, b1, b2, b3]`.
    bounce_l1: [f32; 9],
    /// Packed unit bent normal `bn * 0.5 + 0.5` as `[x, y, z]` bytes.
    bn_u8: [u8; 3],
}

impl Default for ProbeShRaw {
    fn default() -> Self {
        Self {
            sh0: [0.0, 0.0, 0.0, SQRT_PI],
            ao_hi: [0.0; 8],
            bounce_l1: [0.0; 9],
            bn_u8: [128, 128, 255],
        }
    }
}

struct BrickGiResult {
    heights_m: [f32; BRICK_SIZE_XY * BRICK_SIZE_XY],
    probes: Box<[ProbeShRaw]>,
}

struct GiBakeContext<'a> {
    pyramid: &'a HeightMipPyramid<'a>,
    canopy: Option<&'a CanopyGrid>,
    upper_rays: &'a [RaySample],
    lower_rays: &'a [RaySample],
    preset: &'a DmBiomeLightingPreset,
    config: &'a DmGiBakeConfig,
}

fn accumulate_lower_hemisphere_bounce(
    origin: [f32; 3],
    ctx: &GiBakeContext<'_>,
    sky_open: f32,
    bounce_rgb: &mut [[f32; 4]; 3],
) {
    let d_omega_dn = TAU / ctx.lower_rays.len() as f32;
    let fallback_alb = ctx.preset.default_ground_albedo;
    let bounce_scale = ctx.preset.ground_bounce_scale;
    for ray in ctx.lower_rays {
        let hit_alb = if let Some((_, hx, hy)) =
            ctx.pyramid
                .trace_ray(origin, ray.dir, ctx.config.max_gi_ray_dist_m)
        {
            ctx.pyramid.hf.sample_albedo(hx, hy, fallback_alb)
        } else {
            ctx.pyramid
                .hf
                .sample_albedo(origin[0], origin[1], fallback_alb)
        };
        let canopy_trans = ctx
            .canopy
            .map_or(1.0, |g| g.trace_ray(origin, ray.dir, 24.0).0);
        let shade = bounce_scale * sky_open * (0.35 + 0.65 * canopy_trans);
        accumulate_l1(&mut bounce_rgb[0], hit_alb[0] * shade, &ray.sh, d_omega_dn);
        accumulate_l1(&mut bounce_rgb[1], hit_alb[1] * shade, &ray.sh, d_omega_dn);
        accumulate_l1(&mut bounce_rgb[2], hit_alb[2] * shade, &ray.sh, d_omega_dn);
    }
}

fn bake_single_probe(origin: [f32; 3], ctx: &GiBakeContext<'_>) -> ProbeShRaw {
    let d_omega_up = TAU / ctx.upper_rays.len() as f32;
    let fallback_alb = ctx.preset.default_ground_albedo;
    let bounce_scale = ctx.preset.ground_bounce_scale;

    let mut ao_sh = [0.0_f32; 9];
    let mut bounce_rgb = [[0.0_f32; 4]; 3];
    let mut bn = [0.0_f32; 3];

    for ray in ctx.upper_rays {
        let vis_terrain = if let Some((t_hit, hx, hy)) =
            ctx.pyramid
                .trace_ray(origin, ray.dir, ctx.config.max_gi_ray_dist_m)
        {
            (t_hit, Some((hx, hy)))
        } else {
            (ctx.config.max_gi_ray_dist_m, None)
        };
        let (canopy_trans, canopy_t, canopy_alb) = ctx
            .canopy
            .map_or((1.0, ctx.config.max_canopy_ray_dist_m, [0.0; 3]), |g| {
                g.trace_ray(origin, ray.dir, ctx.config.max_canopy_ray_dist_m)
            });

        let vis = if vis_terrain.1.is_some() {
            0.0
        } else {
            canopy_trans
        };
        let w = vis * d_omega_up;
        for (dst, &basis) in ao_sh.iter_mut().zip(&ray.sh) {
            *dst += basis * w;
        }
        bn[0] += ray.dir[0] * vis;
        bn[1] += ray.dir[1] * vis;
        bn[2] += ray.dir[2] * vis;

        let hit_alb = if canopy_t < vis_terrain.0 && canopy_trans < 0.99 {
            let c = (1.0 - canopy_trans) * 0.45 * bounce_scale;
            Some([canopy_alb[0] * c, canopy_alb[1] * c, canopy_alb[2] * c])
        } else if let Some((hx, hy)) = vis_terrain.1 {
            let g = ctx.pyramid.hf.sample_albedo(hx, hy, fallback_alb);
            let c = 0.70 * bounce_scale;
            Some([g[0] * c, g[1] * c, g[2] * c])
        } else {
            None
        };
        if let Some(rad) = hit_alb {
            accumulate_l1(&mut bounce_rgb[0], rad[0], &ray.sh, d_omega_up);
            accumulate_l1(&mut bounce_rgb[1], rad[1], &ray.sh, d_omega_up);
            accumulate_l1(&mut bounce_rgb[2], rad[2], &ray.sh, d_omega_up);
        }
    }

    // Modulate ground bounce by sky openness so deep forests & canyons retain depth without
    // collapsing shadowed trunks/cliffs/bamboo fences into crushed black.
    let sky_open = (ao_sh[0] / SQRT_PI).clamp(0.40, 1.15);
    accumulate_lower_hemisphere_bounce(origin, ctx, sky_open, &mut bounce_rgb);

    let floor_rgb = shadow_bounce_floor_rgb(ctx.preset.biome);
    let floor_scale = 0.75 + 0.25 * (ao_sh[0] / SQRT_PI).clamp(0.0, 1.0);
    for (ch, &floor) in bounce_rgb.iter_mut().zip(&floor_rgb) {
        ch[0] = ch[0].max(floor * floor_scale);
    }

    let bn_len = (bn[0] * bn[0] + bn[1] * bn[1] + bn[2] * bn[2]).sqrt();
    let bn_unit = if bn_len > 1e-5 {
        [bn[0] / bn_len, bn[1] / bn_len, bn[2] / bn_len]
    } else {
        [0.0, 0.0, 1.0]
    };
    let [bounce_r, bounce_g, bounce_b] = bounce_rgb;

    ProbeShRaw {
        sh0: [bounce_r[0], bounce_g[0], bounce_b[0], ao_sh[0]],
        ao_hi: [
            ao_sh[1], ao_sh[2], ao_sh[3], ao_sh[4], ao_sh[5], ao_sh[6], ao_sh[7], ao_sh[8],
        ],
        bounce_l1: [
            bounce_r[1],
            bounce_r[2],
            bounce_r[3],
            bounce_g[1],
            bounce_g[2],
            bounce_g[3],
            bounce_b[1],
            bounce_b[2],
            bounce_b[3],
        ],
        bn_u8: [
            pack_unorm8(bn_unit[0] * 0.5 + 0.5),
            pack_unorm8(bn_unit[1] * 0.5 + 0.5),
            pack_unorm8(bn_unit[2] * 0.5 + 0.5),
        ],
    }
}

fn bake_brick_gi(brick: &BrickEntry, ctx: &GiBakeContext<'_>) -> BrickGiResult {
    let step_m = PROBE_STEP_M[brick.lod as usize];
    let mut heights_m = [0.0_f32; BRICK_SIZE_XY * BRICK_SIZE_XY];
    let mut probes = vec![ProbeShRaw::default(); PROBES_PER_BRICK].into_boxed_slice();

    for py in 0..BRICK_SIZE_XY {
        let wy = brick.origin_y_m + py as f32 * step_m;
        for px in 0..BRICK_SIZE_XY {
            let wx = brick.origin_x_m + px as f32 * step_m;
            let base_z = ctx.pyramid.hf.sample_height(wx, wy);
            heights_m[py * BRICK_SIZE_XY + px] = base_z;

            for (pz, &z_off) in PROBE_Z_OFFSETS_M.iter().enumerate() {
                let pi = (pz * BRICK_SIZE_XY + py) * BRICK_SIZE_XY + px;
                probes[pi] = bake_single_probe([wx, wy, base_z + z_off], ctx);
            }
        }
    }

    BrickGiResult { heights_m, probes }
}

#[inline]
fn accumulate_l1(dst: &mut [f32; 4], rad: f32, sh: &[f32; 9], d_omega: f32) {
    let w = rad * d_omega;
    dst[0] += sh[0] * w;
    dst[1] += sh[1] * w;
    dst[2] += sh[2] * w;
    dst[3] += sh[3] * w;
}

fn bake_brick_shadows(
    brick: &BrickEntry,
    heights_m: &[f32; BRICK_SIZE_XY * BRICK_SIZE_XY],
    pyramid: &HeightMipPyramid<'_>,
    canopy: Option<&CanopyGrid>,
    sun_dirs: &[[f32; 3]; NUM_SHADOW_SLICES],
    config: &DmGiBakeConfig,
) -> Box<[[u8; NUM_SHADOW_SLICES]; PROBES_PER_BRICK]> {
    let step_m = PROBE_STEP_M[brick.lod as usize];
    let mut out = Box::new([[255u8; NUM_SHADOW_SLICES]; PROBES_PER_BRICK]);
    for py in 0..BRICK_SIZE_XY {
        let wy = brick.origin_y_m + py as f32 * step_m;
        for px in 0..BRICK_SIZE_XY {
            let wx = brick.origin_x_m + px as f32 * step_m;
            let base_z = heights_m[py * BRICK_SIZE_XY + px];
            for (pz, &z_off) in PROBE_Z_OFFSETS_M.iter().enumerate() {
                let origin = [wx, wy, base_z + z_off];
                let pi = (pz * BRICK_SIZE_XY + py) * BRICK_SIZE_XY + px;
                let row = &mut out[pi];
                for (s, &dir) in sun_dirs.iter().enumerate() {
                    if pyramid.is_occluded(origin, dir, config.max_shadow_ray_dist_m) {
                        row[s] = 0;
                    } else if let Some(g) = canopy {
                        let trans = g.trace_ray(origin, dir, config.max_canopy_ray_dist_m).0;
                        row[s] = pack_unorm8(trans);
                    } else {
                        row[s] = 255;
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Global SH min/max bounds & texture packing
// ---------------------------------------------------------------------------

fn compute_sh_scale_offsets(results: &[BrickGiResult]) -> [[f32; 2]; 9] {
    let (mins, maxs) = results
        .par_iter()
        .fold(
            || ([f32::INFINITY; 8], [f32::NEG_INFINITY; 8]),
            |(mut mn, mut mx), br| {
                for p in &br.probes {
                    for k in 0..8 {
                        let v = p.ao_hi[k];
                        if v < mn[k] {
                            mn[k] = v;
                        }
                        if v > mx[k] {
                            mx[k] = v;
                        }
                    }
                    // Slots 1..=3 are reused by ground-bounce L1 RGB in SH3..SH5.
                    for c in 0..3 {
                        for k in 0..3 {
                            let v = p.bounce_l1[c * 3 + k];
                            if v < mn[k] {
                                mn[k] = v;
                            }
                            if v > mx[k] {
                                mx[k] = v;
                            }
                        }
                    }
                }
                (mn, mx)
            },
        )
        .reduce(
            || ([f32::INFINITY; 8], [f32::NEG_INFINITY; 8]),
            |(mut mn_a, mut mx_a), (mn_b, mx_b)| {
                for k in 0..8 {
                    mn_a[k] = mn_a[k].min(mn_b[k]);
                    mx_a[k] = mx_a[k].max(mx_b[k]);
                }
                (mn_a, mx_a)
            },
        );

    let mut out = [[0.0_f32; 2]; 9];
    out[0] = [SQRT_4PI, 0.0];
    for k in 0..8 {
        let lo = if mins[k].is_finite() { mins[k] } else { -1.0 };
        let hi = if maxs[k].is_finite() { maxs[k] } else { 1.0 };
        let span = (hi - lo).max(MIN_SH_SCALE);
        out[k + 1] = [span, lo];
    }
    out
}

#[inline]
fn pack_unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn pack_sh_u8(v: f32, scale_offset: [f32; 2]) -> u8 {
    pack_unorm8((v - scale_offset[1]) / scale_offset[0])
}

#[inline]
fn write_bgra(dst: &mut [u8], voxel_idx: usize, r: u8, g: u8, b: u8, a: u8) {
    let o = voxel_idx * 4;
    dst[o] = b;
    dst[o + 1] = g;
    dst[o + 2] = r;
    dst[o + 3] = a;
}

struct PackedTextures {
    height_atlas_g16: Vec<u8>,
    sh0_rgba16f: Vec<u8>,
    sh1_to_5_bgra: [Vec<u8>; 5],
    baked_shadows_bgra: [Vec<u8>; 4],
    sh0_a_z0_median: f32,
    sh0_a_z3_median: f32,
}

fn pack_probe_sh_and_shadows(
    targets: &mut PackedTextures,
    vi: usize,
    p: &ProbeShRaw,
    sh_so: &[[f32; 2]; 9],
    srow: Option<&[u8; NUM_SHADOW_SLICES]>,
) {
    let so = vi * 8;
    for (c, &val) in p.sh0.iter().enumerate() {
        let b = f32_to_f16(val).to_le_bytes();
        targets.sh0_rgba16f[so + c * 2] = b[0];
        targets.sh0_rgba16f[so + c * 2 + 1] = b[1];
    }

    // SH1: AO SH[1,2,3,4]
    write_bgra(
        &mut targets.sh1_to_5_bgra[0],
        vi,
        pack_sh_u8(p.ao_hi[0], sh_so[1]),
        pack_sh_u8(p.ao_hi[1], sh_so[2]),
        pack_sh_u8(p.ao_hi[2], sh_so[3]),
        pack_sh_u8(p.ao_hi[3], sh_so[4]),
    );
    // SH2: AO SH[5,6,7,8]
    write_bgra(
        &mut targets.sh1_to_5_bgra[1],
        vi,
        pack_sh_u8(p.ao_hi[4], sh_so[5]),
        pack_sh_u8(p.ao_hi[5], sh_so[6]),
        pack_sh_u8(p.ao_hi[6], sh_so[7]),
        pack_sh_u8(p.ao_hi[7], sh_so[8]),
    );
    // SH3: (R1, R2, R3, G1)
    write_bgra(
        &mut targets.sh1_to_5_bgra[2],
        vi,
        pack_sh_u8(p.bounce_l1[0], sh_so[1]),
        pack_sh_u8(p.bounce_l1[1], sh_so[2]),
        pack_sh_u8(p.bounce_l1[2], sh_so[3]),
        pack_sh_u8(p.bounce_l1[3], sh_so[1]),
    );
    // SH4: (G2, G3, B1, B2)
    write_bgra(
        &mut targets.sh1_to_5_bgra[3],
        vi,
        pack_sh_u8(p.bounce_l1[4], sh_so[2]),
        pack_sh_u8(p.bounce_l1[5], sh_so[3]),
        pack_sh_u8(p.bounce_l1[6], sh_so[1]),
        pack_sh_u8(p.bounce_l1[7], sh_so[2]),
    );
    // SH5: (B3, bn.x, bn.y, bn.z)
    write_bgra(
        &mut targets.sh1_to_5_bgra[4],
        vi,
        pack_sh_u8(p.bounce_l1[8], sh_so[3]),
        p.bn_u8[0],
        p.bn_u8[1],
        p.bn_u8[2],
    );

    if let Some(row) = srow {
        for (t, dst) in targets.baked_shadows_bgra.iter_mut().enumerate() {
            write_bgra(
                dst,
                vi,
                row[t * 4],
                row[t * 4 + 1],
                row[t * 4 + 2],
                row[t * 4 + 3],
            );
        }
    }
}

fn pack_all_textures(
    plan: &BrickAtlasPlan,
    gi_results: &[BrickGiResult],
    shadow_results: Option<&[Box<[[u8; NUM_SHADOW_SLICES]; PROBES_PER_BRICK]>]>,
    height_scale_offset_m: [f32; 2],
    sh_so: &[[f32; 2]; 9],
) -> PackedTextures {
    let w = plan.n_bricks_axis * BRICK_SIZE_XY;
    let h = w;
    let voxels_2d = w * h;
    let voxels_3d = voxels_2d * BRICK_SIZE_Z;

    let mut out = PackedTextures {
        height_atlas_g16: vec![0u8; voxels_2d * 2],
        sh0_rgba16f: vec![0u8; voxels_3d * 8],
        sh1_to_5_bgra: [
            vec![0u8; voxels_3d * 4],
            vec![0u8; voxels_3d * 4],
            vec![0u8; voxels_3d * 4],
            vec![0u8; voxels_3d * 4],
            vec![0u8; voxels_3d * 4],
        ],
        baked_shadows_bgra: [
            vec![255u8; voxels_3d * 4],
            vec![255u8; voxels_3d * 4],
            vec![255u8; voxels_3d * 4],
            vec![255u8; voxels_3d * 4],
        ],
        sh0_a_z0_median: 0.0,
        sh0_a_z3_median: 0.0,
    };

    let h_scale = height_scale_offset_m[0].max(MIN_SH_SCALE);
    let h_off = height_scale_offset_m[1];
    let mut z0_vals = Vec::with_capacity(plan.bricks.len() * 64);
    let mut z3_vals = Vec::with_capacity(plan.bricks.len() * 64);

    for (bi, brick) in plan.bricks.iter().enumerate() {
        let ax0 = usize::from(brick.atlas_bx) * BRICK_SIZE_XY;
        let ay0 = usize::from(brick.atlas_by) * BRICK_SIZE_XY;
        let gi = &gi_results[bi];

        for py in 0..BRICK_SIZE_XY {
            let gy = ay0 + py;
            for px in 0..BRICK_SIZE_XY {
                let gx = ax0 + px;
                let hm = gi.heights_m[py * BRICK_SIZE_XY + px];
                let q = (((hm - h_off) / h_scale).clamp(0.0, 1.0) * 65_535.0).round() as u16;
                let ho = (gy * w + gx) * 2;
                let hb = q.to_le_bytes();
                out.height_atlas_g16[ho] = hb[0];
                out.height_atlas_g16[ho + 1] = hb[1];

                for pz in 0..BRICK_SIZE_Z {
                    let pi = (pz * BRICK_SIZE_XY + py) * BRICK_SIZE_XY + px;
                    let p = &gi.probes[pi];
                    let vi = (pz * h + gy) * w + gx;
                    if pz == 0 {
                        z0_vals.push(p.sh0[3]);
                    } else if pz == 3 {
                        z3_vals.push(p.sh0[3]);
                    }
                    let srow = shadow_results.map(|all| &all[bi][pi]);
                    pack_probe_sh_and_shadows(&mut out, vi, p, sh_so, srow);
                }
            }
        }
    }

    out.sh0_a_z0_median = median_in_place(&mut z0_vals);
    out.sh0_a_z3_median = median_in_place(&mut z3_vals);
    out
}

fn median_in_place(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable_by(f32::total_cmp);
    vals[vals.len() / 2]
}

// ---------------------------------------------------------------------------
// Public entrypoint
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BakeTimingsMs {
    atlas_build: f64,
    gi_bake: f64,
    shadow_bake: f64,
    pack: f64,
    total: f64,
}

fn assemble_baked_output(
    plan: BrickAtlasPlan,
    packed: PackedTextures,
    h_min_m: f32,
    h_span_m: f32,
    dm_sh_scale_offsets: [[f32; 2]; 9],
    sun_directions_ue: [[f32; 3]; NUM_SHADOW_SLICES],
    timings: BakeTimingsMs,
) -> BakedDmGiOutput {
    let w = (plan.n_bricks_axis * BRICK_SIZE_XY) as u32;
    let indirection_dims = [plan.ix as u32, plan.iy as u32];
    let atlas_dims = [w, w, BRICK_SIZE_Z as u32];
    let telemetry = DmGiBakeTelemetry {
        lod0_bricks: plan.lod0_bricks,
        lod1_bricks: plan.lod1_bricks,
        lod2_bricks: plan.lod2_bricks,
        total_bricks: plan.bricks.len(),
        atlas_bricks_per_axis: plan.n_bricks_axis,
        indirection_dims,
        atlas_dims,
        atlas_build_ms: timings.atlas_build,
        gi_bake_ms: timings.gi_bake,
        shadow_bake_ms: timings.shadow_bake,
        pack_ms: timings.pack,
        total_ms: timings.total,
        sh0_a_z0_median: packed.sh0_a_z0_median,
        sh0_a_z3_median: packed.sh0_a_z3_median,
    };

    BakedDmGiOutput {
        indirection_bgra: plan.indirection_bgra,
        height_atlas_g16: packed.height_atlas_g16,
        sh0_rgba16f: packed.sh0_rgba16f,
        sh1_to_5_bgra: packed.sh1_to_5_bgra,
        baked_shadows_bgra: packed.baked_shadows_bgra,
        indirection_dims,
        atlas_dims,
        dm_global_bounds_min_cm: [
            f64::from(plan.bounds_min_x_m) * 100.0,
            f64::from(plan.bounds_min_y_m) * 100.0,
            f64::from(h_min_m) * 100.0,
        ],
        dm_global_bounds_max_cm: [
            f64::from(plan.bounds_max_x_m) * 100.0,
            f64::from(plan.bounds_max_y_m) * 100.0,
            f64::from(h_min_m + h_span_m + BRICK_EXTENT_Z_M) * 100.0,
        ],
        dm_height_scale_offset_cm: [h_span_m * 100.0, h_min_m * 100.0],
        dm_sh_scale_offsets,
        dm_irradiance_brick_size: [[
            BRICK_SIZE_XY as i32,
            BRICK_SIZE_XY as i32,
            BRICK_SIZE_Z as i32,
        ]; 3],
        dm_irradiance_brick_extent_cm: [
            [
                BRICK_EXTENT_XY_CM[0],
                BRICK_EXTENT_XY_CM[0],
                BRICK_EXTENT_Z_CM,
            ],
            [
                BRICK_EXTENT_XY_CM[1],
                BRICK_EXTENT_XY_CM[1],
                BRICK_EXTENT_Z_CM,
            ],
            [
                BRICK_EXTENT_XY_CM[2],
                BRICK_EXTENT_XY_CM[2],
                BRICK_EXTENT_Z_CM,
            ],
        ],
        dm_num_brick_lods: plan.num_lods,
        sun_directions_ue,
        telemetry,
    }
}

/// Bake unified `DarkMatter` GI (`DMSHTextures`) and `PrecomputedShadowsMaps` textures for a stage.
pub fn bake_dm_gi(input: &DmGiBakeInput<'_>) -> Result<BakedDmGiOutput> {
    let t_start = Instant::now();
    input.heightfield.validate()?;

    let config = DmGiBakeConfig {
        hemisphere_rays: input.config.hemisphere_rays.clamp(16, 128),
        ground_rays: input.config.ground_rays.clamp(4, 32),
        ..input.config
    };

    let t_atlas = Instant::now();
    let plan = build_brick_atlas_plan(input.heightfield, input.route_points_ue_m, &config)?;
    let pyramid = HeightMipPyramid::build(input.heightfield);
    let canopy = CanopyGrid::build(input.canopy);
    let atlas_build_ms = t_atlas.elapsed().as_secs_f64() * 1_000.0;

    let upper_rays = build_hemisphere_samples(config.hemisphere_rays, true);
    let lower_rays = build_hemisphere_samples(config.ground_rays, false);
    let sun_directions_ue = sun_directions_for_range(&input.preset);

    let ctx = GiBakeContext {
        pyramid: &pyramid,
        canopy: canopy.as_ref(),
        upper_rays: &upper_rays,
        lower_rays: &lower_rays,
        preset: &input.preset,
        config: &config,
    };

    let t_gi = Instant::now();
    let gi_results: Vec<BrickGiResult> = plan
        .bricks
        .par_iter()
        .map(|brick| bake_brick_gi(brick, &ctx))
        .collect();
    let gi_bake_ms = t_gi.elapsed().as_secs_f64() * 1_000.0;

    let t_shd = Instant::now();
    let shadow_results = if config.bake_shadows {
        Some(
            plan.bricks
                .par_iter()
                .zip(gi_results.par_iter())
                .map(|(brick, gi)| {
                    bake_brick_shadows(
                        brick,
                        &gi.heights_m,
                        &pyramid,
                        canopy.as_ref(),
                        &sun_directions_ue,
                        &config,
                    )
                })
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };
    let shadow_bake_ms = t_shd.elapsed().as_secs_f64() * 1_000.0;

    let t_pack = Instant::now();
    let dm_sh_scale_offsets = compute_sh_scale_offsets(&gi_results);
    let h_min_m = pyramid.min_h;
    let h_span_m = (pyramid.max_h - h_min_m).max(1.0);
    let packed = pack_all_textures(
        &plan,
        &gi_results,
        shadow_results.as_deref(),
        [h_span_m, h_min_m],
        &dm_sh_scale_offsets,
    );
    let pack_ms = t_pack.elapsed().as_secs_f64() * 1_000.0;
    let total_ms = t_start.elapsed().as_secs_f64() * 1_000.0;

    Ok(assemble_baked_output(
        plan,
        packed,
        h_min_m,
        h_span_m,
        dm_sh_scale_offsets,
        sun_directions_ue,
        BakeTimingsMs {
            atlas_build: atlas_build_ms,
            gi_bake: gi_bake_ms,
            shadow_bake: shadow_bake_ms,
            pack: pack_ms,
            total: total_ms,
        },
    ))
}

// ---------------------------------------------------------------------------
// High-signal unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_sh0(out: &BakedDmGiOutput, x: usize, y: usize, z: usize) -> [f32; 4] {
        let w = out.atlas_dims[0] as usize;
        let h = out.atlas_dims[1] as usize;
        let o = ((z * h + y) * w + x) * 8;
        [
            f16_to_f32(u16::from_le_bytes([
                out.sh0_rgba16f[o],
                out.sh0_rgba16f[o + 1],
            ])),
            f16_to_f32(u16::from_le_bytes([
                out.sh0_rgba16f[o + 2],
                out.sh0_rgba16f[o + 3],
            ])),
            f16_to_f32(u16::from_le_bytes([
                out.sh0_rgba16f[o + 4],
                out.sh0_rgba16f[o + 5],
            ])),
            f16_to_f32(u16::from_le_bytes([
                out.sh0_rgba16f[o + 6],
                out.sh0_rgba16f[o + 7],
            ])),
        ]
    }

    fn decode_bgra_rgba(buf: &[u8], w: usize, h: usize, x: usize, y: usize, z: usize) -> [u8; 4] {
        let o = ((z * h + y) * w + x) * 4;
        // memory [B, G, R, A] -> shader [R, G, B, A]
        [buf[o + 2], buf[o + 1], buf[o], buf[o + 3]]
    }

    fn unpack_sh(val_u8: u8, so: [f32; 2]) -> f32 {
        f32::from(val_u8) / 255.0 * so[0] + so[1]
    }

    fn lookup_indirection(out: &BakedDmGiOutput, cx: usize, cy: usize) -> (u8, u8, u8, u8) {
        let ix = out.indirection_dims[0] as usize;
        let o = (cy * ix + cx) * 4;
        // [B, G, R, A] -> (brick_x=R, brick_y=G, bz=B, lod=A)
        (
            out.indirection_bgra[o + 2],
            out.indirection_bgra[o + 1],
            out.indirection_bgra[o],
            out.indirection_bgra[o + 3],
        )
    }

    fn decode_height_m(out: &BakedDmGiOutput, ax: usize, ay: usize) -> f32 {
        let w = out.atlas_dims[0] as usize;
        let o = (ay * w + ax) * 2;
        let q = u16::from_le_bytes([out.height_atlas_g16[o], out.height_atlas_g16[o + 1]]);
        (f32::from(q) / 65_535.0 * out.dm_height_scale_offset_cm[0]
            + out.dm_height_scale_offset_cm[1])
            / 100.0
    }

    fn flat_plane_grid(nx: usize, ny: usize, z_m: f32) -> Vec<f32> {
        vec![z_m; nx * ny]
    }

    #[test]
    fn f32_f16_roundtrip_special_and_normal_values() {
        let cases = [
            0.0_f32, -0.0, 1.0, -1.0, 0.18, 1.7725, 3.5449, 0.0001, 65_504.0,
        ];
        for &v in &cases {
            let back = f16_to_f32(f32_to_f16(v));
            let tol = (v.abs() * 0.002).max(1e-6);
            assert!(
                (back - v).abs() <= tol,
                "f16 roundtrip failed for {v}: got {back}"
            );
        }
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NEG_INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn flat_open_plane_matches_exact_upper_hemisphere_sh() {
        let nx = 29; // 56 m
        let ny = 29;
        let heights = flat_plane_grid(nx, ny, 100.0);
        let route = [[28.0, 28.0, 100.0]];
        let preset = DmBiomeLightingPreset::for_biome(DmBiome::Temperate);
        let out = bake_dm_gi(&DmGiBakeInput {
            heightfield: DmHeightfieldView {
                nx,
                ny,
                origin_x_m: 0.0,
                origin_y_m: 0.0,
                cell_size_m: 2.0,
                heights_m: &heights,
                albedo_rgb: None,
            },
            canopy: &[],
            route_points_ue_m: &route,
            preset,
            config: DmGiBakeConfig {
                hemisphere_rays: 48,
                lod0_radius_m: 60.0,
                ..DmGiBakeConfig::default()
            },
        })
        .expect("flat plane bake should succeed");

        let w = out.atlas_dims[0] as usize;
        let h = out.atlas_dims[1] as usize;
        let (bx, by, bz, lod) = lookup_indirection(&out, 2, 2);
        assert_eq!(bz, 0);
        assert_eq!(lod, 0);
        let ax = usize::from(bx) * 8 + 3;
        let ay = usize::from(by) * 8 + 3;

        let sh0 = decode_sh0(&out, ax, ay, 0);
        assert!(
            (sh0[3] - SQRT_PI).abs() < 0.01,
            "expected SH0.A≈{SQRT_PI}, got {}",
            sh0[3]
        );
        assert!(sh0[0] > 0.10 && sh0[1] > 0.10 && sh0[2] > 0.02);

        let sh1 = decode_bgra_rgba(&out.sh1_to_5_bgra[0], w, h, ax, ay, 0);
        let y1_m1 = unpack_sh(sh1[0], out.dm_sh_scale_offsets[1]);
        let y1_0 = unpack_sh(sh1[1], out.dm_sh_scale_offsets[2]);
        let y1_1 = unpack_sh(sh1[2], out.dm_sh_scale_offsets[3]);
        let y2_m2 = unpack_sh(sh1[3], out.dm_sh_scale_offsets[4]);
        assert!(
            (y1_0 - 1.5350).abs() < 0.03,
            "expected Y1,0≈1.5350, got {y1_0}"
        );
        assert!(y1_m1.abs() < 0.08, "Y1,-1 should be near 0, got {y1_m1}");
        assert!(y1_1.abs() < 0.08, "Y1,1 should be near 0, got {y1_1}");
        assert!(y2_m2.abs() < 0.08, "Y2,-2 should be near 0, got {y2_m2}");

        let sh2 = decode_bgra_rgba(&out.sh1_to_5_bgra[1], w, h, ax, ay, 0);
        for (k, &byte) in sh2.iter().enumerate() {
            let v = unpack_sh(byte, out.dm_sh_scale_offsets[5 + k]);
            assert!(v.abs() < 0.08, "Y2[{k}] should be near 0, got {v}");
        }

        let sh5 = decode_bgra_rgba(&out.sh1_to_5_bgra[4], w, h, ax, ay, 0);
        let bnx = f32::from(sh5[1]) / 255.0 * 2.0 - 1.0;
        let bny = f32::from(sh5[2]) / 255.0 * 2.0 - 1.0;
        let bnz = f32::from(sh5[3]) / 255.0 * 2.0 - 1.0;
        assert!(bnx.abs() < 0.06 && bny.abs() < 0.06 && bnz > 0.98);

        for t in 0..4 {
            let s = decode_bgra_rgba(&out.baked_shadows_bgra[t], w, h, ax, ay, 0);
            assert_eq!(s, [255, 255, 255, 255], "open flat plane must be sunlit");
        }
    }

    #[test]
    fn ridge_on_plus_x_tilts_bent_normal_and_matches_sh1_sign() {
        let nx = 64;
        let ny = 40;
        let mut heights = vec![0.0_f32; nx * ny];
        for y in 0..ny {
            for x in 0..nx {
                // Tall steep ridge on +X side starting at x = 70 m
                let xm = x as f32 * 2.0;
                if xm >= 70.0 {
                    heights[y * nx + x] = ((xm - 70.0) * 1.4).min(55.0);
                }
            }
        }
        let route = [[56.0, 40.0, 0.0]];
        let preset = DmBiomeLightingPreset::for_biome(DmBiome::MediterraneanDry);
        let out = bake_dm_gi(&DmGiBakeInput {
            heightfield: DmHeightfieldView {
                nx,
                ny,
                origin_x_m: 0.0,
                origin_y_m: 0.0,
                cell_size_m: 2.0,
                heights_m: &heights,
                albedo_rgb: None,
            },
            canopy: &[],
            route_points_ue_m: &route,
            preset,
            config: DmGiBakeConfig {
                hemisphere_rays: 48,
                lod0_radius_m: 70.0,
                ..DmGiBakeConfig::default()
            },
        })
        .expect("ridge bake should succeed");

        let w = out.atlas_dims[0] as usize;
        let h = out.atlas_dims[1] as usize;
        // Cell (4, 2) spans x=[56..70] m, right at the base of the +X ridge.
        let (bx, by, _, lod) = lookup_indirection(&out, 4, 2);
        assert_eq!(lod, 0);
        let ax = usize::from(bx) * 8 + 4; // x = 64 m
        let ay = usize::from(by) * 8 + 4;

        let sh0 = decode_sh0(&out, ax, ay, 0);
        assert!(
            sh0[3] < SQRT_PI * 0.85,
            "SH0.A must darken beside +X ridge, got {}",
            sh0[3]
        );
        let sh5 = decode_bgra_rgba(&out.sh1_to_5_bgra[4], w, h, ax, ay, 0);
        assert!(
            sh5[1] < 115,
            "bent normal X (SH5.G) must tilt -X (<0.5), got byte {}",
            sh5[1]
        );

        // Check sign matching #253: corr(-dH/dx, SH1.B) < 0.
        // At x=64 m beside +X ridge, slope dH/dx > 0 so -dH/dx < 0 -> Y1,1 = -c*x > 0 (since
        // visible sky is toward -X!).
        let sh1 = decode_bgra_rgba(&out.sh1_to_5_bgra[0], w, h, ax, ay, 0);
        let y1_1 = unpack_sh(sh1[2], out.dm_sh_scale_offsets[3]);
        assert!(
            y1_1 > 0.15,
            "expected Y1,1 (SH1.B) > 0 when sky lies on -X, got {y1_1}"
        );

        // Sun shadow check: morning/midday slices with -X sun azimuth stay lit while a ridge on
        // the sun side occludes (test with a ridge placed on the +Y morning-sun side too).
        let mut east_ridge = vec![0.0_f32; nx * ny];
        for y in 0..ny {
            for x in 0..nx {
                if y as f32 * 2.0 >= 56.0 {
                    east_ridge[y * nx + x] = ((y as f32 * 2.0 - 56.0) * 1.5).min(60.0);
                }
            }
        }
        let out_e = bake_dm_gi(&DmGiBakeInput {
            heightfield: DmHeightfieldView {
                nx,
                ny,
                origin_x_m: 0.0,
                origin_y_m: 0.0,
                cell_size_m: 2.0,
                heights_m: &east_ridge,
                albedo_rgb: None,
            },
            canopy: &[],
            route_points_ue_m: &[[50.0, 44.0, 0.0]],
            preset: DmBiomeLightingPreset::for_biome(DmBiome::Temperate),
            config: DmGiBakeConfig {
                lod0_radius_m: 70.0,
                ..DmGiBakeConfig::default()
            },
        })
        .expect("east ridge bake should succeed");
        let ew = out_e.atlas_dims[0] as usize;
        let eh = out_e.atlas_dims[1] as usize;
        let (ebx, eby, _, _) = lookup_indirection(&out_e, 3, 3); // x=[42..56], y=[42..56]
        let eax = usize::from(ebx) * 8 + 4;
        let eay = usize::from(eby) * 8 + 3; // y = 48 m, right beside +Y ridge
        let s_morn = decode_bgra_rgba(&out_e.baked_shadows_bgra[0], ew, eh, eax, eay, 0)[0];
        let s_eve = decode_bgra_rgba(&out_e.baked_shadows_bgra[3], ew, eh, eax, eay, 0)[3];
        assert!(
            s_morn < s_eve,
            "morning east (+Y) ridge must shadow slice 0 ({s_morn}) relative to evening slice 15 ({s_eve})"
        );
    }

    #[test]
    fn overhead_canopy_shades_z0_while_z3_stays_sunlit() {
        let nx = 29;
        let ny = 29;
        let heights = flat_plane_grid(nx, ny, 0.0);
        let canopy = [DmCanopyPrimitive {
            center_ue_m: [28.0, 28.0, 5.5],
            radius_m: 10.0,
            half_height_m: 4.0,
            opacity: 0.92,
            albedo_rgb: [0.06, 0.14, 0.03],
        }];
        let out = bake_dm_gi(&DmGiBakeInput {
            heightfield: DmHeightfieldView {
                nx,
                ny,
                origin_x_m: 0.0,
                origin_y_m: 0.0,
                cell_size_m: 2.0,
                heights_m: &heights,
                albedo_rgb: None,
            },
            canopy: &canopy,
            route_points_ue_m: &[[28.0, 28.0, 0.0]],
            preset: DmBiomeLightingPreset::for_biome(DmBiome::Temperate),
            config: DmGiBakeConfig {
                hemisphere_rays: 48,
                lod0_radius_m: 60.0,
                ..DmGiBakeConfig::default()
            },
        })
        .expect("canopy bake should succeed");

        let w = out.atlas_dims[0] as usize;
        let h = out.atlas_dims[1] as usize;
        let (bx, by, _, _) = lookup_indirection(&out, 2, 2);
        let ax = usize::from(bx) * 8; // x = 28 m directly under canopy center
        let ay = usize::from(by) * 8; // y = 28 m

        let ao_z0 = decode_sh0(&out, ax, ay, 0)[3];
        let ao_z3 = decode_sh0(&out, ax, ay, 3)[3];
        assert!(
            ao_z0 < 1.0 && ao_z3 > 1.70,
            "canopy must shade z=0 ({ao_z0}) while z=3 stays open ({ao_z3})"
        );

        let shd_z0 = decode_bgra_rgba(&out.baked_shadows_bgra[1], w, h, ax, ay, 0)[3]; // midday
        let shd_z3 = decode_bgra_rgba(&out.baked_shadows_bgra[1], w, h, ax, ay, 3)[3];
        assert!(
            shd_z0 < 40 && shd_z3 == 255,
            "canopy must block sun at z=0 ({shd_z0}) and leave z=3 lit ({shd_z3})"
        );
    }

    #[test]
    fn brick_borders_are_shared_and_bounds_align_exactly_to_1400cm() {
        let nx = 65; // 128 m
        let ny = 49; // 96 m
        let mut heights = vec![0.0_f32; nx * ny];
        for y in 0..ny {
            for x in 0..nx {
                let xm = x as f32 * 2.0 + 13.7;
                let ym = y as f32 * 2.0 - 9.3;
                heights[y * nx + x] = 120.0 + (xm * 0.09).sin() * 8.0 + (ym * 0.11).cos() * 6.0;
            }
        }
        let out = bake_dm_gi(&DmGiBakeInput {
            heightfield: DmHeightfieldView {
                nx,
                ny,
                origin_x_m: 13.7,
                origin_y_m: -9.3,
                cell_size_m: 2.0,
                heights_m: &heights,
                albedo_rgb: None,
            },
            canopy: &[],
            route_points_ue_m: &[[70.0, 40.0, 120.0]],
            preset: DmBiomeLightingPreset::for_biome(DmBiome::NordicSnow),
            config: DmGiBakeConfig {
                hemisphere_rays: 24,
                lod0_radius_m: 90.0,
                lod1_radius_m: 180.0,
                ..DmGiBakeConfig::default()
            },
        })
        .expect("alignment bake should succeed");

        let ix = out.indirection_dims[0] as usize;
        let iy = out.indirection_dims[1] as usize;
        let dx_cells = (out.dm_global_bounds_max_cm[0] - out.dm_global_bounds_min_cm[0]) / 1_400.0;
        let dy_cells = (out.dm_global_bounds_max_cm[1] - out.dm_global_bounds_min_cm[1]) / 1_400.0;
        assert!((dx_cells - ix as f64).abs() < 1e-6);
        assert!((dy_cells - iy as f64).abs() < 1e-6);
        assert!(out.telemetry.atlas_bricks_per_axis <= MAX_ATLAS_BRICKS_PER_AXIS);

        // Verify adjacent LOD0 bricks share exact col7 == next col0 and row7 == next row0.
        let mut checked_x = 0usize;
        let mut checked_y = 0usize;
        for cy in 0..iy {
            for cx in 0..ix {
                let (bx, by, _, lod) = lookup_indirection(&out, cx, cy);
                assert!(bx <= 254 && by <= 254);
                if lod != 0 {
                    continue;
                }
                if cx + 1 < ix {
                    let (bx2, by2, _, lod2) = lookup_indirection(&out, cx + 1, cy);
                    if lod2 == 0 {
                        for r in 0..8 {
                            let h1 = decode_height_m(
                                &out,
                                usize::from(bx) * 8 + 7,
                                usize::from(by) * 8 + r,
                            );
                            let h2 = decode_height_m(
                                &out,
                                usize::from(bx2) * 8,
                                usize::from(by2) * 8 + r,
                            );
                            assert!((h1 - h2).abs() == 0.0, "X border mismatch: {h1} vs {h2}");
                        }
                        checked_x += 1;
                    }
                }
                if cy + 1 < iy {
                    let (bx2, by2, _, lod2) = lookup_indirection(&out, cx, cy + 1);
                    if lod2 == 0 {
                        for c in 0..8 {
                            let h1 = decode_height_m(
                                &out,
                                usize::from(bx) * 8 + c,
                                usize::from(by) * 8 + 7,
                            );
                            let h2 = decode_height_m(
                                &out,
                                usize::from(bx2) * 8 + c,
                                usize::from(by2) * 8,
                            );
                            assert!((h1 - h2).abs() == 0.0, "Y border mismatch: {h1} vs {h2}");
                        }
                        checked_y += 1;
                    }
                }
            }
        }
        assert!(checked_x > 0 && checked_y > 0);
        assert_eq!(out.dm_sh_scale_offsets[0], [SQRT_4PI, 0.0]);
    }

    #[test]
    fn boundary_probe_west_of_xmin_shooting_inward_hits_ridge() {
        let nx = 32;
        let ny = 16;
        let mut heights = vec![0.0_f32; nx * ny];
        for y in 0..ny {
            for x in 0..nx {
                let xm = 20.0 + x as f32 * 2.0;
                if xm >= 30.0 {
                    heights[y * nx + x] = 40.0;
                }
            }
        }
        let pyramid = HeightMipPyramid::build(DmHeightfieldView {
            nx,
            ny,
            origin_x_m: 20.0,
            origin_y_m: 0.0,
            cell_size_m: 2.0,
            heights_m: &heights,
            albedo_rgb: None,
        });

        // Probe west of x_min (20.0 m) shooting inward (+X) and upward (dz > 0) must strike ridge.
        let dir_in = {
            let len = (1.0_f32 * 1.0 + 0.1_f32 * 0.1).sqrt();
            [1.0 / len, 0.0, 0.1 / len]
        };
        let hit = pyramid.trace_ray([12.0, 16.0, 1.0], dir_in, 200.0);
        assert!(
            hit.is_some(),
            "ray from x<x_min heading +X into terrain ridge must hit"
        );

        // Moving further away (-X) from west of x_min must return None immediately.
        let dir_out = {
            let len = (1.0_f32 * 1.0 + 0.1_f32 * 0.1).sqrt();
            [-1.0 / len, 0.0, 0.1 / len]
        };
        assert!(
            pyramid
                .trace_ray([12.0, 16.0, 1.0], dir_out, 200.0)
                .is_none()
        );
    }

    #[test]
    fn biome_presets_balance_exposure_sky_haze_and_shadow_bounce() {
        let expected = [
            (DmBiome::Temperate, 1.05_f32, 0.011_f32, 3.2_f32),
            (DmBiome::TropicalSavanna, 0.60, 0.0072, 3.011),
            (DmBiome::MediterraneanDry, 0.50, 0.0058, 2.60),
            (DmBiome::Alpine, 0.60, 0.0085, 3.3),
            (DmBiome::NordicSnow, 0.45, 0.0085, 3.3),
        ];
        for (biome, ev, mie, hfc) in expected {
            let preset = DmBiomeLightingPreset::for_biome(biome);
            assert!(
                (preset.auto_exposure_bias - ev).abs() < 1e-6,
                "{biome:?} auto_exposure_bias {} != {ev}",
                preset.auto_exposure_bias
            );
            assert!(
                (preset.mie_scattering_scale - mie).abs() < 1e-6,
                "{biome:?} mie_scattering_scale {} != {mie}",
                preset.mie_scattering_scale
            );
            assert!(
                (preset.height_fog_contribution - hfc).abs() < 1e-5,
                "{biome:?} height_fog_contribution {} != {hfc}",
                preset.height_fog_contribution
            );
            assert!(
                preset.mie_scattering_scale < 0.012 && preset.height_fog_contribution < 4.124,
                "{biome:?} haze must stay below overcast Wales donor"
            );
        }
        let temperate = DmBiomeLightingPreset::for_biome(DmBiome::Temperate);
        assert_eq!(
            temperate.skylight_lower_hemisphere_color,
            [0.68, 0.65, 0.58]
        );
        assert_eq!(
            (
                temperate.cloud_coverage,
                temperate.fog_amount,
                temperate.sun_day_time,
                temperate.dm_occlusion_pow,
                temperate.skylight_intensity,
            ),
            (1.05, 1.40, 1_315.0, 1.12, 1.55)
        );
        assert_eq!(
            DmBiomeLightingPreset::for_biome(DmBiome::Alpine).skylight_lower_hemisphere_color,
            [0.54, 0.54, 0.52]
        );
        assert_biome_shadow_bounce_probes();
    }

    fn assert_biome_shadow_bounce_probes() {
        let nx = 29;
        let ny = 29;
        let heights = flat_plane_grid(nx, ny, 0.0);
        let dark_alb = vec![[0.03_f32, 0.025, 0.02]; nx * ny];
        let canopy = [DmCanopyPrimitive {
            center_ue_m: [28.0, 28.0, 5.5],
            radius_m: 10.0,
            half_height_m: 4.0,
            opacity: 0.85,
            albedo_rgb: [0.04, 0.06, 0.02],
        }];
        let bake_for = |biome: DmBiome, alb: &[[f32; 3]], trees: &[DmCanopyPrimitive]| {
            let out = bake_dm_gi(&DmGiBakeInput {
                heightfield: DmHeightfieldView {
                    nx,
                    ny,
                    origin_x_m: 0.0,
                    origin_y_m: 0.0,
                    cell_size_m: 2.0,
                    heights_m: &heights,
                    albedo_rgb: Some(alb),
                },
                canopy: trees,
                route_points_ue_m: &[[28.0, 28.0, 0.0]],
                preset: DmBiomeLightingPreset::for_biome(biome),
                config: DmGiBakeConfig {
                    hemisphere_rays: 32,
                    ground_rays: 8,
                    lod0_radius_m: 60.0,
                    bake_shadows: false,
                    ..DmGiBakeConfig::default()
                },
            })
            .expect("biome shadow bounce bake should succeed");
            let (bx, by, _, _) = lookup_indirection(&out, 2, 2);
            decode_sh0(&out, usize::from(bx) * 8, usize::from(by) * 8, 0)
        };

        let jp_sh0 = bake_for(DmBiome::Temperate, &dark_alb, &canopy);
        assert!(
            jp_sh0[0] >= 0.24 && jp_sh0[1] >= 0.25 && jp_sh0[2] >= 0.18,
            "Temperate shadowed dark-albedo probe must stay above lifted floor, got {jp_sh0:?}"
        );
        let ke_sh0 = bake_for(DmBiome::TropicalSavanna, &dark_alb, &canopy);
        assert!(
            ke_sh0[0] >= 0.27 && ke_sh0[1] >= 0.24 && ke_sh0[2] >= 0.16,
            "TropicalSavanna shadowed dark-albedo probe must stay warm & readable, got {ke_sh0:?}"
        );
        let bright_mx = vec![[0.35_f32, 0.20, 0.10]; nx * ny];
        let mx_sh0 = bake_for(DmBiome::MediterraneanDry, &bright_mx, &[]);
        assert!(
            mx_sh0[0] > 0.55,
            "Bright MediterraneanDry ground bounce must remain untouched by floor, got {mx_sh0:?}"
        );
    }
}
