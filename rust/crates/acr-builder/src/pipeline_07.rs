//! ACR 0.7 Supernova pipeline passes wired into `pipeline.rs`:
//! - In-memory WRCG `_IOR` (`StructureMap`) -> ACR 0.7 Linear ORM `_L` texture transcoding.
//! - Semantic PBR `MaterialCloneSpec` wiring via `ue_asset::pbr::PbrMaterialBuilder`.
//! - Pre-baked `SVT_<Stage>` / `RVT_<Stage>` terrain albedo baking (`bUseStreamingMipsOnly = true`).
//! - True 350 m World Partition level emission (`WorldPartitionBuilder`) with `WorldPartitionHLOD`,
//!   road-corridor `BoxReflectionCapture`s, true-GPS `BC_DMSky_*`, `WeatherOcclusionVolume`s, and
//!   Gameplay sublevel (`SplinesActor` + `BC_ReplayCamerasActor_C`).

use anyhow::Result;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use ue_asset::Usmap;
use ue_asset::gameplay::{GameplayStageData, GameplaySublevelBuilder, ReplayCameraSpec};
use ue_asset::pbr::{IorChannelLayout, SurfaceClass, transcode_ior_to_orm_rgba_with_hint};
use ue_asset::svt::{BakedSvt, SvtBakeConfig, SvtBounds, TerrainTileAlbedo, bake_svt_albedo};
use ue_asset::texture2d::{PixelFormat, Texture2DAsset, Texture2DMip, build_bc1_mip_chain};
use ue_asset::umap::{
    BakedDmLightingSpec, CALIBRATED_AUTO_EXPOSURE_BIAS, CrowdAdditionalMeshSpec,
    CrowdAmbientSoundSpec, CrowdElementSpec, CrowdPropType, CrowdSpawnerSpec, DayPhaseFloatSpec,
    DayPhaseWeatherFloatSpec, DayPhaseWeatherLinearColorSpec, DecalActorSpec, FoggyCloudyBlendMode,
    HismActorSpec, HismRenderFlags, NightLightKind, NightLightSpec, PhysicsActorSpec,
    StageAtmospherePatchSpec, StaticMeshActorSpec, UmapBuilder,
};
use ue_asset::world_partition::{
    GameplaySublevelSpec, ReflectionCaptureSpec, SkySpec, StockRvtVolumeSpec, SvtRvtSpec,
    WeatherOcclusionSpec, WorldPartitionBuilder, WorldPartitionGrid, add_stock_rvt_volume,
};
use wrcg_formats::route::RoutePoint;
use wrcg_formats::stage_extract::PlacedLightInstance;

use crate::atmosphere::{NightLampSpec, StageAtmospherePlan};
use crate::cameras::ReplayCamera;
use crate::crowd_07::{
    ACR07_CROWD_ACCESSORY_IDS, ACR07_CROWD_BODY_IDS, ACR07_CROWD_HEAD_IDS, CrowdRegion,
    CrowdSpawnerActorSpec, StageCrowdPlan,
};
use crate::dm_gi_bake::DmBiome;
use crate::foliage_07::{
    FoliageRegion, RVT_VOLUME_ACTOR_PREFIX, RVT_WRITER_ACTOR_PREFIX, RVT_WRITER_MATERIAL,
    apply_silhouette_jitter_to_matrices, grass_cull_distances_cm, is_grass_groundcover_species,
    is_groundcover_extra_species, is_native_flora_species, is_silhouette_jitter_species,
    native_flora_cull_and_flags, regional_groundcover_by_hash, regional_groundcover_def,
    regional_rvt_assets, regional_tree_mesh,
};
use crate::pipeline::CookedHismGroup;
use crate::prop_cook::{CookedNativeFloraMesh, sanitize_ue_asset_token, wrcg_transform_to_ue_trs};
use crate::spawn_anchors::{ResolvedStageAnchors, StageEndpoints};
use crate::terrain::{TerrainSurfaceSampler, TerrainTile};

/// Pre-baked SVT resolution for stage terrain albedo (`512x512` -> 10 mips down to `1x1`).
pub(crate) const DEFAULT_STAGE_SVT_RESOLUTION: u32 = 512;
/// Maximum edge dimension for transcoded ACR 0.7 Linear ORM `_L` BC1 textures (`1024x1024`).
pub(crate) const MAX_ORM_TEXTURE_DIM: u32 = 1024;
/// Maximum hero night lamps (`PointLight` / `SpotLight`) emitted per stage.
pub(crate) const MAX_HERO_NIGHT_LIGHTS: usize = 72;
/// Calibrated ACR 0.7 `ELightUnits::Candelas` base intensity for hero stage night lamps.
pub(crate) const HERO_NIGHT_LIGHT_INTENSITY_CANDELAS: f32 = 12.0;
/// Shrub (`SM_Boxthorn*`) HISM start cull distance in cm (`500 m`).
pub(crate) const SHRUB_START_CULL_CM: i32 = 50_000;
/// Shrub (`SM_Boxthorn*`) HISM end cull distance in cm (`800 m`).
pub(crate) const SHRUB_END_CULL_CM: i32 = 80_000;
/// Herbaceous tuft and native wildflower HISM start cull distance in cm (`260 m`).
pub(crate) const HERBACEOUS_START_CULL_CM: i32 = 26_000;
/// Herbaceous tuft and native wildflower HISM end cull distance in cm (`400 m`).
pub(crate) const HERBACEOUS_END_CULL_CM: i32 = 40_000;
/// Sparse distant `HorizonSkirt` / `*_FAR_MESH` macro forest start cull distance in cm (`4,200 m`).
pub(crate) const FAR_HORIZON_START_CULL_CM: i32 = 420_000;
/// Sparse distant `HorizonSkirt` / `*_FAR_MESH` macro forest end cull distance in cm (`4,800 m`).
pub(crate) const FAR_HORIZON_END_CULL_CM: i32 = 480_000;
/// Maximum instances allowed in a single non-grass HISM component before spatial chunking
/// (matches stock `SwedenS1Vargasen`'s `<= 2,675` instances/component).
pub(crate) const HISM_MAX_INSTANCES_PER_COMPONENT: usize = 2_500;
/// Spatial XY grid size (cm) used when chunking oversized non-grass HISM batches (`256 m`).
pub(crate) const HISM_SPATIAL_CELL_SIZE_CM: f64 = 25_600.0;

const STOCK_FOLIAGE_MESH_BOUNDS: &[(&str, [f64; 3], [f64; 3], f64)] = &[
    (
        "SM_AleppoPine01",
        [-13.891, 42.303, 496.897],
        [334.049, 365.465, 515.119],
        523.688,
    ),
    (
        "SM_AleppoPine02",
        [1.497, -3.755, 779.858],
        [523.475, 552.438, 808.699],
        813.267,
    ),
    (
        "SM_AleppoPine03",
        [8.273, 10.309, 351.688],
        [290.610, 288.398, 378.503],
        395.779,
    ),
    (
        "SM_BaretreeWhiteSweden01",
        [66.750, -12.754, 879.267],
        [638.459, 614.011, 879.917],
        886.754,
    ),
    (
        "SM_BaretreeWhiteSweden02",
        [-2.196, 8.571, 1_091.170],
        [516.010, 488.871, 1_094.227],
        1_105.332,
    ),
    (
        "SM_BaretreeWhiteSweden06",
        [51.486, 76.379, 956.410],
        [492.385, 502.190, 988.754],
        1_003.210,
    ),
    (
        "SM_BaretreeWhiteSweden14",
        [27.546, 13.547, 1_294.808],
        [531.312, 527.876, 1_295.558],
        1_296.097,
    ),
    (
        "SM_BeechBare01",
        [16.586, -3.491, 758.815],
        [650.776, 580.719, 782.264],
        845.270,
    ),
    (
        "SM_BeechBare02",
        [-8.660, -30.508, 287.553],
        [174.148, 174.137, 312.529],
        315.529,
    ),
    (
        "SM_BeechBare03",
        [-16.803, -95.348, 242.681],
        [182.259, 238.987, 357.391],
        368.885,
    ),
    (
        "SM_BeechBareSweden01",
        [16.586, -3.491, 758.815],
        [650.776, 580.719, 782.264],
        845.270,
    ),
    (
        "SM_BirchBareSweden01",
        [5.275, -41.976, 793.369],
        [307.335, 294.387, 809.670],
        819.000,
    ),
    (
        "SM_BirchBareSweden02",
        [14.832, -52.178, 950.648],
        [348.639, 354.938, 966.949],
        971.211,
    ),
    (
        "SM_BirchBareSweden03",
        [-54.291, -18.846, 528.306],
        [270.418, 289.363, 544.585],
        552.422,
    ),
    (
        "SM_BirchBareSweden04",
        [4.002, -17.547, 716.856],
        [398.067, 475.240, 733.150],
        757.851,
    ),
    (
        "SM_Blackmaple01",
        [95.876, 48.930, 981.986],
        [612.120, 599.209, 983.737],
        992.676,
    ),
    (
        "SM_Blackmaple02",
        [27.582, 72.612, 633.865],
        [597.077, 589.197, 652.157],
        788.716,
    ),
    (
        "SM_Blackmaple06",
        [55.793, 133.381, 1_102.650],
        [926.596, 860.447, 1_102.762],
        1_242.607,
    ),
    (
        "SM_Blackpine06",
        [-20.052, 30.769, 914.901],
        [357.223, 376.573, 929.234],
        929.443,
    ),
    (
        "SM_Blackpine09",
        [-37.480, 27.232, 930.015],
        [262.792, 269.718, 944.347],
        944.961,
    ),
    (
        "SM_Blackpine10",
        [-42.339, 17.586, 1_123.688],
        [252.124, 244.067, 1_138.021],
        1_138.786,
    ),
    (
        "SM_BlackpineSweden01",
        [-47.975, 34.703, 876.944],
        [275.385, 274.431, 915.203],
        916.983,
    ),
    (
        "SM_BlackpineSweden02",
        [29.307, 29.627, 878.243],
        [401.365, 399.345, 916.342],
        919.525,
    ),
    (
        "SM_BlackpineSweden03",
        [-21.071, 8.908, 820.253],
        [190.659, 200.863, 858.016],
        858.620,
    ),
    (
        "SM_BlackpineSweden04",
        [-11.639, 19.988, 921.239],
        [475.170, 469.988, 1_048.677],
        1_051.386,
    ),
    (
        "SM_BlackpineSweden05",
        [-244.802, -17.383, 907.068],
        [734.346, 365.644, 1_034.343],
        1_078.194,
    ),
    (
        "SM_BlackpineSweden06",
        [11.868, 23.742, 175.129],
        [254.318, 209.678, 258.792],
        294.551,
    ),
    (
        "SM_BlackpineSweden07",
        [-21.490, 27.458, 671.759],
        [414.951, 386.507, 709.859],
        710.438,
    ),
    (
        "SM_BlackpineSweden08",
        [-16.801, 8.210, 819.134],
        [161.986, 172.156, 856.896],
        858.326,
    ),
    (
        "SM_BlackpineSweden09",
        [20.648, 16.692, 122.998],
        [187.282, 177.025, 176.873],
        201.336,
    ),
    (
        "SM_Boxthorn01",
        [-3.371, 0.407, 149.231],
        [192.584, 192.853, 198.839],
        237.137,
    ),
    (
        "SM_Boxthorn02",
        [11.272, 34.173, 255.790],
        [265.452, 210.977, 285.292],
        349.983,
    ),
    (
        "SM_Boxthorn03",
        [-12.082, 22.177, 182.571],
        [405.621, 411.326, 240.204],
        442.608,
    ),
    (
        "SM_Cypress01",
        [2.091, -1.303, 237.597],
        [78.086, 78.459, 237.860],
        238.494,
    ),
    (
        "SM_Cypress02",
        [3.636, 3.502, 386.450],
        [80.214, 79.281, 386.670],
        387.235,
    ),
    (
        "SM_DryStrawGrass_01",
        [5.359, -6.271, 11.512],
        [35.483, 35.320, 18.379],
        37.645,
    ),
    (
        "SM_Drygrass05",
        [-4.766, -6.463, 13.992],
        [72.021, 73.261, 18.543],
        82.041,
    ),
    (
        "SM_Drygrass06",
        [5.385, 2.703, 40.210],
        [62.759, 76.376, 41.762],
        89.238,
    ),
    (
        "SM_LarchBare01",
        [21.989, -6.786, 1_020.439],
        [402.654, 416.960, 1_029.250],
        1_067.702,
    ),
    (
        "SM_LarchBare02",
        [17.995, -7.674, 1_036.015],
        [331.475, 320.571, 1_044.743],
        1_049.236,
    ),
    (
        "SM_Olivetree01",
        [-84.388, 35.321, 600.898],
        [708.213, 783.017, 641.812],
        935.548,
    ),
    (
        "SM_Olivetree02",
        [103.695, -34.041, 594.666],
        [647.621, 891.198, 625.457],
        971.837,
    ),
    (
        "SM_Olivetree03",
        [44.139, 4.528, 464.725],
        [497.833, 475.242, 505.160],
        594.139,
    ),
    (
        "SM_Silverbirch03",
        [48.595, 43.479, 850.111],
        [555.023, 526.128, 851.910],
        861.238,
    ),
    (
        "SM_Silverbirch06",
        [-105.977, -45.099, 905.567],
        [741.003, 817.441, 907.304],
        989.184,
    ),
    (
        "SM_Silverbirch12",
        [-3.855, 9.447, 904.758],
        [356.146, 404.418, 904.963],
        914.191,
    ),
    (
        "SM_Silverbirch14",
        [65.159, -96.876, 775.228],
        [550.257, 590.574, 808.962],
        842.580,
    ),
    (
        "SM_Smoketree01",
        [7.735, -28.283, 343.437],
        [337.667, 302.647, 381.818],
        430.103,
    ),
    (
        "SM_SpruceMonteCarlo01",
        [-13.131, 7.655, 1_119.008],
        [418.252, 450.534, 1_127.814],
        1_128.351,
    ),
    (
        "SM_SpruceMonteCarlo02",
        [-8.561, 2.839, 901.250],
        [304.401, 307.866, 909.982],
        910.494,
    ),
    (
        "SM_SpruceMonteCarlo03",
        [2.400, -28.663, 908.085],
        [258.474, 263.238, 916.714],
        918.130,
    ),
    (
        "SM_SpruceMonteCarlo04",
        [5.268, -11.418, 138.557],
        [180.468, 152.870, 171.931],
        235.248,
    ),
    (
        "SM_SpruceMonteCarlo05",
        [18.340, 16.740, 963.812],
        [495.856, 460.352, 972.516],
        973.921,
    ),
    (
        "SM_SpruceMonteCarlo06",
        [6.526, 18.963, 545.654],
        [348.462, 317.476, 576.134],
        577.335,
    ),
    (
        "SM_SpruceMonteCarlo07",
        [-7.274, -14.723, 158.243],
        [122.961, 109.401, 166.600],
        170.352,
    ),
    (
        "SM_SpruceMonteCarlo08",
        [12.845, -1.675, 308.186],
        [221.039, 211.382, 338.398],
        374.324,
    ),
    (
        "SM_SpruceSweden01",
        [-14.609, 8.497, 1_030.656],
        [417.941, 439.844, 1_194.210],
        1_194.785,
    ),
    (
        "SM_SpruceSweden02",
        [-9.138, 3.100, 838.529],
        [279.154, 282.553, 972.702],
        973.535,
    ),
    (
        "SM_SpruceSweden04",
        [5.354, -13.723, 146.448],
        [172.491, 143.737, 164.040],
        231.115,
    ),
    (
        "SM_SpruceSweden06",
        [2.052, 4.059, 545.654],
        [369.197, 358.015, 576.134],
        611.228,
    ),
    (
        "SM_SpruceSweden07",
        [-10.943, -9.973, 138.516],
        [127.023, 100.744, 146.872],
        161.600,
    ),
    (
        "SM_SpruceSweden08",
        [9.524, -2.942, 308.605],
        [211.487, 202.317, 338.818],
        368.015,
    ),
    (
        "SM_SpruceSweden09",
        [2.284, 8.392, 841.561],
        [294.567, 293.570, 975.794],
        976.988,
    ),
    (
        "SM_SpruceSweden10",
        [-0.067, 3.122, 11.161],
        [12.181, 7.224, 13.906],
        16.352,
    ),
    (
        "SM_SpruceSweden11",
        [1.618, 1.637, 14.205],
        [23.270, 10.273, 16.788],
        23.471,
    ),
    (
        "SM_Willow_01",
        [1.080, 2.746, 23.213],
        [44.559, 41.816, 26.905],
        49.792,
    ),
];

/// Measured local bounds `(origin_cm, extent_cm, sphere_radius_cm)` for stock ACR 0.7 tree and
/// shrub meshes, embedded from `work/acr/rt/foliage/mesh_bounds.json` so builds never depend on
/// gitignored `work/` files. Falls back to generous safe bounds rather than tiny `250 cm` spheres.
pub(crate) fn stock_foliage_mesh_bounds_cm(mesh_obj: &str) -> ([f64; 3], [f64; 3], f64) {
    if let Some(&(_, origin, extent, radius)) = STOCK_FOLIAGE_MESH_BOUNDS
        .iter()
        .find(|&&(name, _, _, _)| name == mesh_obj)
    {
        return (origin, extent, radius);
    }
    let lower = mesh_obj.to_ascii_lowercase();
    if lower.contains("boxthorn") || lower.contains("shrub") || lower.contains("bush") {
        ([0.0, 0.0, 200.0], [260.0, 260.0, 260.0], 400.0)
    } else {
        ([0.0, 0.0, 500.0], [450.0, 450.0, 600.0], 800.0)
    }
}

fn rebuild_hism_with_bounds_from_matrices(
    matrices: &[[f64; 16]],
    origin: [f64; 3],
    extent: [f64; 3],
    radius: f64,
) -> (crate::hism::HismBuiltData, Vec<u8>) {
    let bounds = crate::hism::MeshBounds::new(
        [origin[0] as f32, origin[1] as f32, origin[2] as f32],
        [extent[0] as f32, extent[1] as f32, extent[2] as f32],
        radius as f32,
    );
    let rebuilt = crate::hism::HismClusterBuilder::default().build(matrices, bounds);
    let extras = rebuilt.to_extras(Vec::new()).to_bytes();
    (rebuilt, extras)
}

/// Repeatedly halve an `RGBA8` image with a 2x2 box filter until `width <= max_dim` and
/// `height <= max_dim`.
pub(crate) fn downsample_rgba8_to_max_dim(
    mut rgba: Vec<u8>,
    mut width: u32,
    mut height: u32,
    max_dim: u32,
) -> (u32, u32, Vec<u8>) {
    let cap = max_dim.max(1);
    while width > cap || height > cap {
        let (nw, nh, next) = downsample_rgba8_box_2x(width, height, &rgba);
        width = nw;
        height = nh;
        rgba = next;
    }
    (width, height, rgba)
}

fn downsample_rgba8_box_2x(w: u32, h: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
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

/// Transcode decoded WRCG `_IOR` RGBA8 pixels into ACR 0.7 Linear ORM `_L` (`R=AO, G=Roughness,
/// B=Metallic, A=255`), downsample to `<= 1024x1024`, and encode a complete inline BC1 (`PF_DXT1`,
/// `srgb = false`) mip chain. Returns `(out_width, out_height, mips)`.
pub(crate) fn transcode_ior_ptx_to_orm_mips(
    rgba_mip0: &[u8],
    width: u32,
    height: u32,
    stem: &str,
) -> Result<(u32, u32, Vec<Texture2DMip>)> {
    let surface = SurfaceClass::classify(stem, "");
    let orm_rgba = transcode_ior_to_orm_rgba_with_hint(
        rgba_mip0,
        surface,
        IorChannelLayout::KtAoRoughMetal,
        stem,
    )?;
    let (out_w, out_h, capped_rgba) =
        downsample_rgba8_to_max_dim(orm_rgba, width, height, MAX_ORM_TEXTURE_DIM);
    let mips = build_bc1_mip_chain(&capped_rgba, out_w, out_h)?;
    Ok((out_w, out_h, mips))
}

/// Bake a pre-baked ACR 0.7 `SVT_<Stage>` (`PF_DXT1`, `bUseStreamingMipsOnly = true`) directly
/// from stage terrain bounds and elevation/biome colors, writing `SVT_<Stage>.uasset`/`.uexp`
/// under `env_dir/VirtualTexture/`.
pub(crate) fn bake_and_write_stage_svt(
    stage_name: &str,
    env_dir: &Path,
    env_ue_base: &str,
    is_snow: bool,
    baked_tiles: &[TerrainTile],
    h2_grid: Option<&(Vec<f32>, usize, usize)>,
    shift_m: [f32; 3],
) -> Result<BakedSvt> {
    let world_bounds = compute_stage_svt_bounds(baked_tiles)?;
    let bg_rgba = if is_snow {
        [216, 222, 230, 255]
    } else {
        [72, 84, 58, 255]
    };

    let tile_albedos = build_heightfield_albedo_tiles(world_bounds, is_snow, h2_grid, shift_m)?;
    let mut cfg = SvtBakeConfig::new(
        stage_name,
        format!("{env_ue_base}/VirtualTexture"),
        DEFAULT_STAGE_SVT_RESOLUTION,
        world_bounds,
    );
    cfg.use_streaming_mips_only = true;
    cfg.background_rgba = bg_rgba;

    let mut baked_svt = bake_svt_albedo(&cfg, &tile_albedos)?;
    // Re-encode the composited mip0 to inline BC1 (`PF_DXT1`) so ZERO `PF_B8G8R8A8` textures
    // are emitted anywhere in the stage pipeline.
    if let Some(m0) = baked_svt.texture.mips.first() {
        let mut rgba = m0.data.clone();
        for px in rgba.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
        }
        let w = m0.size_x.max(1) as u32;
        let h = m0.size_y.max(1) as u32;
        let bc1_mips = build_bc1_mip_chain(&rgba, w, h)?;
        baked_svt.texture = Texture2DAsset::new(
            baked_svt.metadata.svt_package_path.clone(),
            baked_svt.metadata.svt_object_name.clone(),
            PixelFormat::Dxt1,
            w as i32,
            h as i32,
            true,
            bc1_mips,
        );
    }
    let vt_dir = env_dir.join("VirtualTexture");
    fs::create_dir_all(&vt_dir)?;
    let svt_path = vt_dir.join(format!("{}.uasset", baked_svt.metadata.svt_object_name));
    baked_svt.texture.write_to_files(&svt_path)?;
    Ok(baked_svt)
}

fn compute_stage_svt_bounds(baked_tiles: &[TerrainTile]) -> Result<SvtBounds> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for tile in baked_tiles {
        for p in &tile.positions_cm {
            let x = f64::from(p[0]);
            let y = f64::from(p[1]);
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }

    if !min_x.is_finite() || max_x <= min_x || max_y <= min_y {
        return SvtBounds::new(-204_800.0, -204_800.0, 204_800.0, 204_800.0);
    }
    let pad = 6_400.0;
    SvtBounds::new(min_x - pad, min_y - pad, max_x + pad, max_y + pad)
}

fn build_heightfield_albedo_tiles(
    world_bounds: SvtBounds,
    is_snow: bool,
    h2_grid: Option<&(Vec<f32>, usize, usize)>,
    shift_m: [f32; 3],
) -> Result<Vec<TerrainTileAlbedo>> {
    let Some((grid, w, h)) = h2_grid else {
        return Ok(Vec::new());
    };
    if *w < 4 || *h < 4 || grid.len() < w * h {
        return Ok(Vec::new());
    }

    // Sample a clean 128x128 biome-shaded albedo proxy over `world_bounds` for SVT compositing.
    let dim = 128u32;
    let mut rgba = Vec::with_capacity((dim as usize) * (dim as usize) * 4);
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    for &z in grid {
        if z.is_finite() {
            z_min = z_min.min(z);
            z_max = z_max.max(z);
        }
    }
    let z_span = (z_max - z_min).max(1.0);

    for py in 0..dim {
        let v = (f64::from(py) + 0.5) / f64::from(dim);
        for px in 0..dim {
            let u = (f64::from(px) + 0.5) / f64::from(dim);
            let [wx_cm, wy_cm] = world_bounds.uv_to_world(u, v);
            let wrcg_x = wx_cm / 100.0 + f64::from(shift_m[0]);
            let wrcg_y = -wy_cm / 100.0 + f64::from(shift_m[1]);
            let gx = f64::midpoint(wrcg_x, 2048.0).round() as isize;
            let gy = f64::midpoint(wrcg_y, 2048.0).round() as isize;
            let elev = if gx >= 0 && gy >= 0 && (gx as usize) < *w && (gy as usize) < *h {
                ((grid[(gy as usize) * *w + (gx as usize)] - z_min) / z_span).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let px_rgba = if is_snow {
                let c = (195.0 + elev * 45.0).clamp(0.0, 255.0) as u8;
                [c, c, c.saturating_add(6), 255]
            } else {
                let r = (58.0 + elev * 44.0).clamp(0.0, 255.0) as u8;
                let g = (78.0 + elev * 36.0).clamp(0.0, 255.0) as u8;
                let b = (48.0 + elev * 28.0).clamp(0.0, 255.0) as u8;
                [r, g, b, 255]
            };
            rgba.extend_from_slice(&px_rgba);
        }
    }

    Ok(vec![TerrainTileAlbedo::from_rgba(
        world_bounds,
        dim,
        dim,
        rgba,
    )?])
}

/// Material binding policy for `StaticMeshActor`s emitted into the level.
#[derive(Debug, Clone)]
pub(crate) enum ActorMaterialMode {
    /// Respect the `StaticMeshAsset`'s own per-section / per-tile `StaticMaterials` (no override).
    UseMeshStaticMaterials,
    /// Legacy fallback: override material slot 0 with a single stage-wide material.
    OverrideSingle(String, String),
}

/// Inputs for emitting a true 350 m ACR 0.7 World Partition level set.
pub(crate) struct WorldPartitionComposeInput<'a> {
    pub donor_umap_path: &'a Path,
    pub usmap: &'a Usmap,
    pub legacy_root: &'a Path,
    pub stage_name: &'a str,
    pub env_ue_base: &'a str,
    pub terrain_actors: &'a [(String, String, String, [f64; 3])],
    pub prm_actors: &'a [(String, String, String, [f64; 3])],
    pub prop_actors: &'a [StaticMeshActorSpec],
    pub physics_actors: &'a [PhysicsActorSpec],
    /// Optional hidden Chaos ground-support actor `(actor_name, mesh_pkg, mesh_name)`.
    pub physics_support_actor: Option<&'a (String, String, String)>,
    pub decal_actors: &'a [DecalActorSpec],
    pub terrain_material_mode: ActorMaterialMode,
    pub road_material_mode: ActorMaterialMode,
    pub hism_groups: &'a [CookedHismGroup],
    pub native_flora_meshes: &'a HashMap<String, CookedNativeFloraMesh>,
    /// Optional cooked `MI_Wrcg<Stage>BirchWhiteBark` MIC overriding `Bark_Mat` (slot 0) and
    /// `Bark_Mat_Transition` (slot 2) on `SILVER_BIRCH_TREES` HISMs while keeping leaves intact.
    pub birch_white_bark_mat: Option<&'a (String, String)>,
    pub atmosphere: &'a StageAtmospherePlan,
    pub plm_lights: &'a [PlacedLightInstance],
    pub crowd_plan: &'a StageCrowdPlan,
    pub svt: Option<&'a BakedSvt>,
    pub pacenote_table_pkg: Option<&'a str>,
    pub foliage_region: FoliageRegion,
    /// True when the stage's dominant road surface is gravel/dirt (controls `TrackDustType`),
    /// derived from actual `.PRM` road surfaces rather than `weather_row`.
    pub is_gravel_surface: bool,
    /// Post-conformed terrain surface sampler for exact ground-snapping of marshals & `HighRes` crowds.
    pub surface_sampler: Option<&'a TerrainSurfaceSampler>,
    pub route: &'a [RoutePoint],
    /// Measured per-route-point `[left_cm, right_cm]` road+apron widths in UE5 cm (`[250, 800]`).
    pub route_side_widths_cm: &'a [[f64; 2]],
    pub shift_m: [f32; 3],
    pub replay_cameras: &'a [ReplayCamera],
    pub resolved_anchors: Option<&'a ResolvedStageAnchors>,
    pub baked_dm_lighting: Option<&'a BakedDmLightingSpec>,
}

/// Emit persistent `.umap`, N× 350 m `_Generated_/<CellHash>.umap` streaming cells, and Gameplay
/// sublevel `.umap` using `ue_asset::world_partition::WorldPartitionBuilder`.
///
/// Returns `(total_actors_written, wp_cell_count, lights_emitted, crowds_emitted)`.
pub(crate) fn compose_world_partition_stage(
    input: &WorldPartitionComposeInput<'_>,
) -> Result<(usize, usize, usize, usize)> {
    let donor_umap = fs::read(input.donor_umap_path)?;
    let donor_uexp = fs::read(input.donor_umap_path.with_extension("uexp"))?;

    let mut wp = WorldPartitionBuilder::new(input.stage_name);
    add_wp_static_meshes(&mut wp, input);
    add_wp_hisms(&mut wp, input);
    add_wp_atmosphere_and_svt(&mut wp, input);
    let mut gameplay_data = if input.route.len() >= 2 {
        let mut data = build_gameplay_stage_data(
            input.stage_name,
            input.route,
            input.route_side_widths_cm,
            input.shift_m,
            input.replay_cameras,
        )?;
        if let Some(pkg) = input.pacenote_table_pkg {
            data = data.with_pacenote_table(pkg);
        }
        wp.set_gameplay_stage_data(data.clone());
        Some(data)
    } else {
        wp.set_gameplay(build_gameplay_spec(
            input.route,
            input.shift_m,
            input.replay_cameras,
        ));
        None
    };

    let plan = wp.build_plan()?;

    // Compose the persistent .umap from the official ACR 0.7 stage spine (WorldSettings + 23 Kunos
    // DM singletons + BC_TrackAvatar_C.BakedData -> DA_<Stage>BakedData, with all donor geometry &
    // WP streaming stripped) plus repositioned spine actors, full Gameplay actors, and our
    // binary-verified StaticMeshActor and HISM exports.
    let mut persistent = UmapBuilder::from_donor_bytes(&donor_umap, &donor_uexp)?;
    let persistent_pkg_path = WorldPartitionGrid::persistent_package_path(input.stage_name);
    persistent.set_target_package(&persistent_pkg_path, input.stage_name);
    let baked_obj = format!("DA_{}BakedData", input.stage_name);
    let baked_pkg = format!("{}/DataAssets/{baked_obj}", input.env_ue_base);
    let _ = persistent.prepare_acr07_stage_spine(&baked_pkg, &baked_obj);
    let _ = persistent.add_limbo_plane_actor(input.usmap)?;
    if let Some(ref mut gp) = gameplay_data {
        if let Some(anchors) = input.resolved_anchors {
            gp.start_trigger.location_cm[2] = anchors.start_trigger_z_cm;
            gp.end_trigger.location_cm[2] = anchors.end_trigger_z_cm;
            let _ = persistent.reposition_spine_actors_with_anchors(&anchors.spine, input.usmap);
        } else {
            let _ = persistent.reposition_spine_actors(
                gp.start_trigger.location_cm,
                gp.start_trigger.heading_deg,
                input.usmap,
            );
        }
        GameplaySublevelBuilder::new(gp.clone()).emit_into_umap(&mut persistent, input.usmap)?;
    }
    for cell in &plan.cells {
        for sm in &cell.static_meshes {
            persistent.add_static_mesh_actor(sm, input.usmap)?;
        }
        for hism in &cell.hisms {
            persistent.add_hism_actor(hism, input.usmap)?;
        }
    }
    for decal in input.decal_actors {
        persistent.add_decal_actor(decal, input.usmap)?;
    }
    for phys in input.physics_actors {
        persistent.add_physics_actor(phys, input.usmap)?;
    }
    if let Some((actor_name, mesh_pkg, mesh_name)) = input.physics_support_actor {
        persistent.add_hidden_physics_support_actor(
            actor_name,
            mesh_pkg,
            mesh_name,
            input.usmap,
        )?;
    }
    let (lights_emitted, crowds_emitted) = emit_acr07_runtime_actors(&mut persistent, input)?;
    if let Some(dm_spec) = input.baked_dm_lighting {
        let report = persistent.apply_baked_dm_lighting(input.usmap, dm_spec)?;
        eprintln!(
            "[rust-exporter] applied native DarkMatter GI & PrecomputedShadows (LODs={}, intensity={:.2}, exposure={:.2}, cubemap_neutralized={}, pp_patched={})",
            dm_spec.dm_num_brick_lods,
            dm_spec.skylight_intensity,
            dm_spec.auto_exposure_bias,
            report.cubemap_skylight_neutralized,
            report.post_process_patched,
        );
    }
    let persistent_dst = input
        .legacy_root
        .join("acr/Content/Levels")
        .join(format!("{}.umap", input.stage_name));
    persistent.write_to_files(&persistent_dst)?;
    let total_actors = persistent.level_actors()?.len();

    Ok((
        total_actors,
        plan.cells.len(),
        lights_emitted,
        crowds_emitted,
    ))
}

fn stock_rvt_volume_bounds(input: &WorldPartitionComposeInput<'_>) -> Option<([f64; 3], [f64; 3])> {
    if input.terrain_actors.is_empty() {
        return None;
    }
    let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
    let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (_, _, _, loc) in input.terrain_actors {
        min_x = min_x.min(loc[0]);
        max_x = max_x.max(loc[0]);
        min_y = min_y.min(loc[1]);
        max_y = max_y.max(loc[1]);
    }
    let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in input.route {
        let z = (p.pos.z - f64::from(input.shift_m[2])) * 100.0;
        z_min = z_min.min(z);
        z_max = z_max.max(z);
    }
    if !z_min.is_finite() {
        z_min = 0.0;
        z_max = 0.0;
    }
    let pad = 25_600.0;
    Some((
        [min_x - pad, min_y - pad, z_min - 30_000.0],
        [max_x + pad, max_y + pad, z_max + 30_000.0],
    ))
}

fn emit_stock_rvt_volumes(
    persistent: &mut UmapBuilder,
    input: &WorldPartitionComposeInput<'_>,
) -> Result<usize> {
    let assets = regional_rvt_assets(input.foliage_region);
    if assets.is_empty() {
        return Ok(0);
    }
    let Some((lo, hi)) = stock_rvt_volume_bounds(input) else {
        return Ok(0);
    };
    for (pkg, obj) in assets {
        add_stock_rvt_volume(
            persistent,
            &StockRvtVolumeSpec {
                actor_name: format!("{RVT_VOLUME_ACTOR_PREFIX}{obj}"),
                rvt_package_path: (*pkg).to_string(),
                rvt_object_name: (*obj).to_string(),
                bounds_min_cm: lo,
                bounds_max_cm: hi,
            },
            input.usmap,
        )?;
    }
    Ok(assets.len())
}

fn emit_acr07_runtime_actors(
    persistent: &mut UmapBuilder,
    input: &WorldPartitionComposeInput<'_>,
) -> Result<(usize, usize)> {
    let patch_spec = build_stage_atmosphere_patch_spec(input);
    let atmo_patched = persistent.patch_stage_atmosphere(&patch_spec, input.usmap)?;
    if atmo_patched > 0 {
        eprintln!(
            "[rust-exporter] patched {atmo_patched} spine atmosphere/fog/MPC/crowd-manager objects (HeightFog Z = {:.1} m, dust = {:.1})",
            (patch_spec.stage_min_z_cm - 6_800.0) / 100.0,
            patch_spec.track_dust_type,
        );
    }

    // When no per-stage DarkMatter GI was baked, strip donor Wales baked precomputed shadows &
    // underground GI probe volumes so real-time SkyLight fill illuminates shifted custom stages.
    // When `baked_dm_lighting` is Some, `apply_baked_dm_lighting` runs last in
    // `compose_world_partition_stage`, replacing donor refs cleanly and restoring stock exposure.
    if input.baked_dm_lighting.is_none() {
        let neutralized = persistent.neutralize_donor_baked_lighting(input.usmap)?;
        if neutralized > 0 {
            eprintln!(
                "[rust-exporter] neutralized {neutralized} donor baked lighting components (Sun/SkyLight)"
            );
        }
    }

    let rvt_volumes = emit_stock_rvt_volumes(persistent, input)?;
    if rvt_volumes > 0 {
        eprintln!(
            "[rust-exporter] emitted {rvt_volumes} stock RuntimeVirtualTextureVolume actors ({})",
            regional_rvt_assets(input.foliage_region)
                .iter()
                .map(|(_, obj)| *obj)
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    // Emit road-corridor `BoxReflectionCapture` actors (car paint/glass & wet tarmac reflections).
    for cap in &input.atmosphere.reflection_captures {
        persistent.add_box_reflection_capture(
            &ReflectionCaptureSpec {
                actor_name: cap.name.clone(),
                location: cap.position_cm,
                yaw_deg: cap.yaw_deg,
                scale: cap.box_extent_cm,
                relight: cap.relight,
                box_center_follows_camera: cap.box_center_follows_camera,
                box_transition_distance: cap.box_transition_distance_cm,
                box_transition_multiplier_x_axis: cap.box_transition_multiplier_x_axis,
            },
            input.usmap,
        )?;
    }

    let crowds_emitted = emit_acr07_crowds_and_audio(persistent, input)?;
    // Sequence marshals are intentionally omitted: emitting bare `BC_Marshal_C` without full SCS
    // body/cloth setup renders disembodied floating heads (seen on `gr_01` / `fr_01`
    // `BC_StopMarshalStartSequence_0`). `BC_StartSequenceTrigger_C` / `BC_EndSequenceTrigger_C`
    // in the Gameplay sublevel handle start/end sequencing independently.

    for occ in &input.atmosphere.weather_occlusion_volumes {
        persistent.add_weather_occlusion_volume(
            &WeatherOcclusionSpec {
                actor_name: occ.name.clone(),
                location: occ.center_cm,
                rotation: [0.0, occ.yaw_deg, 0.0],
                extent_cm: occ.half_extent_cm,
            },
            input.usmap,
        )?;
    }

    let lights_emitted = emit_acr07_night_lights(persistent, input)?;
    Ok((lights_emitted, crowds_emitted))
}

struct UdsDrivingInputs {
    cloud_coverage: f64,
    fog_amount: f64,
    mie_scattering_scale: f32,
    mie_anisotropy: f32,
    height_fog_contribution: f32,
    weather_fog_range: [f64; 2],
    weather_cloudy_range: [f64; 2],
    rayleigh_scattering_scale: DayPhaseFloatSpec,
    overall_intensity: DayPhaseWeatherFloatSpec,
    overall_intensity_internal: f64,
    sky_light_color_multiplier: Option<DayPhaseWeatherLinearColorSpec>,
    lower_hemisphere_tint: [f32; 4],
    exposure_brightness_range: [f32; 2],
    global_gloominess: f32,
    global_fogginess: f32,
}

const fn dry_rayleigh() -> DayPhaseFloatSpec {
    DayPhaseFloatSpec {
        sunrise: 0.04,
        day: 0.06,
        sunset: 0.04,
        night: 0.0331,
    }
}

const fn dry_overall_intensity() -> DayPhaseWeatherFloatSpec {
    DayPhaseWeatherFloatSpec {
        foggy_cloudy_blend_mode: FoggyCloudyBlendMode::Add,
        foggy_additive: -0.3,
        cloudy_additive: -0.3,
        sunrise: 1.3,
        day: 1.5,
        sunset: 1.3,
        night: 1.3,
    }
}

const fn warm_day_skylight_multiplier(day: [f32; 4]) -> DayPhaseWeatherLinearColorSpec {
    DayPhaseWeatherLinearColorSpec {
        foggy_additive: [0.0; 4],
        cloudy_additive: [0.0; 4],
        sunrise: [1.0; 4],
        day,
        sunset: [1.0; 4],
        night: [1.0; 4],
    }
}

const fn uds_dry_inputs(is_arid: bool) -> UdsDrivingInputs {
    if is_arid {
        UdsDrivingInputs {
            cloud_coverage: 0.18,
            fog_amount: 0.25,
            mie_scattering_scale: 0.0028,
            mie_anisotropy: 0.50,
            height_fog_contribution: 1.0,
            weather_fog_range: [0.0, 1.0],
            weather_cloudy_range: [0.15, 0.85],
            rayleigh_scattering_scale: dry_rayleigh(),
            overall_intensity: dry_overall_intensity(),
            overall_intensity_internal: 1.5,
            sky_light_color_multiplier: Some(warm_day_skylight_multiplier([1.06, 0.99, 0.88, 1.0])),
            lower_hemisphere_tint: [0.62, 0.50, 0.36, 1.0],
            exposure_brightness_range: [-8.0, 3.8],
            global_gloominess: 0.0,
            global_fogginess: 0.0,
        }
    } else {
        UdsDrivingInputs {
            cloud_coverage: 0.22,
            fog_amount: 0.32,
            mie_scattering_scale: 0.0032,
            mie_anisotropy: 0.55,
            height_fog_contribution: 1.2,
            weather_fog_range: [0.0, 1.4],
            weather_cloudy_range: [0.20, 1.05],
            rayleigh_scattering_scale: dry_rayleigh(),
            overall_intensity: dry_overall_intensity(),
            overall_intensity_internal: 1.5,
            sky_light_color_multiplier: Some(warm_day_skylight_multiplier([1.04, 0.99, 0.90, 1.0])),
            lower_hemisphere_tint: [0.58, 0.49, 0.38, 1.0],
            exposure_brightness_range: [-8.0, 3.8],
            global_gloominess: 0.0,
            global_fogginess: 0.0,
        }
    }
}

const fn uds_cool_inputs(biome: DmBiome) -> UdsDrivingInputs {
    match biome {
        DmBiome::Temperate => UdsDrivingInputs {
            cloud_coverage: 1.05,
            fog_amount: 1.40,
            mie_scattering_scale: 0.011,
            mie_anisotropy: 0.62,
            height_fog_contribution: 3.2,
            weather_fog_range: [0.0, 3.0],
            weather_cloudy_range: [0.3, 1.6],
            rayleigh_scattering_scale: DayPhaseFloatSpec {
                sunrise: 0.04,
                day: 0.045,
                sunset: 0.04,
                night: 0.0331,
            },
            overall_intensity: DayPhaseWeatherFloatSpec {
                foggy_cloudy_blend_mode: FoggyCloudyBlendMode::Add,
                foggy_additive: -0.2,
                cloudy_additive: -0.2,
                sunrise: 1.55,
                day: 2.0,
                sunset: 1.55,
                night: 1.3,
            },
            overall_intensity_internal: 2.0,
            sky_light_color_multiplier: None,
            lower_hemisphere_tint: [0.68, 0.65, 0.58, 1.0],
            exposure_brightness_range: [-8.0, 4.0],
            global_gloominess: 0.52,
            global_fogginess: 0.22,
        },
        DmBiome::Alpine => UdsDrivingInputs {
            cloud_coverage: 0.35,
            fog_amount: 0.45,
            mie_scattering_scale: 0.0045,
            mie_anisotropy: 0.62,
            height_fog_contribution: 1.8,
            weather_fog_range: [0.0, 2.5],
            weather_cloudy_range: [0.25, 1.4],
            rayleigh_scattering_scale: DayPhaseFloatSpec {
                day: 0.055,
                ..dry_rayleigh()
            },
            overall_intensity: DayPhaseWeatherFloatSpec {
                foggy_additive: -0.25,
                cloudy_additive: -0.25,
                ..dry_overall_intensity()
            },
            overall_intensity_internal: 1.5,
            sky_light_color_multiplier: None,
            lower_hemisphere_tint: [0.46, 0.48, 0.52, 1.0],
            exposure_brightness_range: [-8.0, 3.8],
            global_gloominess: 0.05,
            global_fogginess: 0.03,
        },
        DmBiome::NordicSnow => UdsDrivingInputs {
            cloud_coverage: 0.45,
            fog_amount: 0.45,
            mie_scattering_scale: 0.0045,
            mie_anisotropy: 0.62,
            height_fog_contribution: 1.8,
            weather_fog_range: [0.0, 2.5],
            weather_cloudy_range: [0.25, 1.4],
            rayleigh_scattering_scale: DayPhaseFloatSpec {
                day: 0.05,
                ..dry_rayleigh()
            },
            overall_intensity: DayPhaseWeatherFloatSpec {
                foggy_additive: -0.25,
                cloudy_additive: -0.25,
                ..dry_overall_intensity()
            },
            overall_intensity_internal: 1.5,
            sky_light_color_multiplier: None,
            lower_hemisphere_tint: [0.46, 0.48, 0.52, 1.0],
            exposure_brightness_range: [-8.0, 3.6],
            global_gloominess: 0.05,
            global_fogginess: 0.05,
        },
        DmBiome::MediterraneanDry | DmBiome::TropicalSavanna => uds_dry_inputs(false),
    }
}

const fn uds_driving_inputs_for_biome(biome: DmBiome, is_arid: bool) -> UdsDrivingInputs {
    if is_arid {
        return uds_dry_inputs(true);
    }
    match biome {
        DmBiome::MediterraneanDry | DmBiome::TropicalSavanna => uds_dry_inputs(false),
        DmBiome::Temperate | DmBiome::Alpine | DmBiome::NordicSnow => uds_cool_inputs(biome),
    }
}

fn infer_dm_biome_for_atmosphere(input: &WorldPartitionComposeInput<'_>) -> DmBiome {
    if matches!(
        input.crowd_plan.manager_region,
        CrowdRegion::Sweden | CrowdRegion::Winter
    ) || input.foliage_region == FoliageRegion::NordicSnow
    {
        return DmBiome::NordicSnow;
    }
    let hint = format!(
        "{} {}",
        input.stage_name, input.atmosphere.sky.weather_region
    )
    .to_ascii_uppercase();
    if ["MC_", "MONTE", "BOLLENE", "ALPS", "ALPINE"]
        .iter()
        .any(|tok| hint.contains(tok))
    {
        return DmBiome::Alpine;
    }
    match input.foliage_region {
        FoliageRegion::NordicSnow => DmBiome::NordicSnow,
        FoliageRegion::Alpine => DmBiome::Alpine,
        FoliageRegion::Mediterranean | FoliageRegion::Portugal | FoliageRegion::AridDesert => {
            DmBiome::MediterraneanDry
        }
        FoliageRegion::Savanna => DmBiome::TropicalSavanna,
        FoliageRegion::Wales
        | FoliageRegion::CentralEurope
        | FoliageRegion::EastAsia
        | FoliageRegion::TemperateRainforest => {
            if input
                .atmosphere
                .sky
                .weather_region
                .eq_ignore_ascii_case("Greece")
            {
                DmBiome::MediterraneanDry
            } else {
                DmBiome::Temperate
            }
        }
    }
}

fn build_stage_atmosphere_patch_spec(
    input: &WorldPartitionComposeInput<'_>,
) -> StageAtmospherePatchSpec {
    let sky = &input.atmosphere.sky;
    let dm_biome = infer_dm_biome_for_atmosphere(input);
    let is_arid = matches!(
        input.foliage_region,
        FoliageRegion::AridDesert | FoliageRegion::Savanna
    );
    let uds = uds_driving_inputs_for_biome(dm_biome, is_arid);
    let stage_min_z_cm = input
        .route
        .iter()
        .map(|p| (p.pos.z - f64::from(input.shift_m[2])) * 100.0)
        .fold(f64::INFINITY, f64::min);
    let stage_min_z_cm = if stage_min_z_cm.is_finite() {
        stage_min_z_cm
    } else {
        0.0
    };
    let crowd_region_str = match input.crowd_plan.manager_region {
        CrowdRegion::Alsace => "Alsace",
        CrowdRegion::Autumn => "Autumn",
        CrowdRegion::Greece => "Greece",
        CrowdRegion::Sweden => "Sweden",
        CrowdRegion::Wales => "Wales",
        CrowdRegion::Winter => "Winter",
    };
    let wetness_hint = format!("{} {}", sky.weather_region, input.stage_name).to_ascii_uppercase();
    let explicitly_wet = ["RAIN", "WET", "STORM"]
        .iter()
        .any(|token| wetness_hint.contains(token));
    StageAtmospherePatchSpec {
        latitude: sky.latitude,
        longitude: sky.longitude,
        month: sky.month as i32,
        day: sky.day as i32,
        time_zone_hours: f64::from(sky.utc_offset_hours),
        time_of_day: (dm_biome == DmBiome::Temperate).then_some(1_315.0),
        cloud_coverage: uds.cloud_coverage,
        fog_amount: uds.fog_amount,
        auto_exposure_bias: CALIBRATED_AUTO_EXPOSURE_BIAS,
        stage_min_z_cm,
        track_dust_type: if input.is_gravel_surface { 1.0 } else { 0.0 },
        crowd_manager_region: Some(crowd_region_str.to_string()),
        // Dry stages must not inherit Wales donor `0.10` wetness; keep `Wet_*` shader params
        // live so dynamic rain in-game still drives gloss natively.
        global_wetness: if explicitly_wet { 0.10 } else { 0.0 },
        mie_scattering_scale: Some(uds.mie_scattering_scale),
        mie_anisotropy: Some(uds.mie_anisotropy),
        height_fog_contribution: Some(uds.height_fog_contribution),
        weather_fog_range: Some(uds.weather_fog_range),
        weather_cloudy_range: Some(uds.weather_cloudy_range),
        rayleigh_scattering_scale: Some(uds.rayleigh_scattering_scale),
        overall_intensity: Some(uds.overall_intensity),
        overall_intensity_internal: Some(uds.overall_intensity_internal),
        sky_light_color_multiplier: uds.sky_light_color_multiplier,
        lower_hemisphere_tint: Some(uds.lower_hemisphere_tint),
        exposure_brightness_range: Some(uds.exposure_brightness_range),
        global_gloominess: Some(uds.global_gloominess),
        global_fogginess: Some(uds.global_fogginess),
    }
}

fn emit_acr07_crowds_and_audio(
    persistent: &mut UmapBuilder,
    input: &WorldPartitionComposeInput<'_>,
) -> Result<usize> {
    let route_ue_cm: Vec<[f64; 3]> = input
        .route
        .iter()
        .map(|p| {
            [
                (p.pos.x - f64::from(input.shift_m[0])) * 100.0,
                -(p.pos.y - f64::from(input.shift_m[1])) * 100.0,
                (p.pos.z - f64::from(input.shift_m[2])) * 100.0,
            ]
        })
        .collect();
    let has_native_high_res = input
        .crowd_plan
        .spawners
        .iter()
        .any(|s| s.setup_tag == "HighResCrowdSetup");
    let mut promoted_high_res_spawners = 0usize;
    let mut promoted_high_res_people = 0usize;

    let mut crowds_emitted = 0usize;
    for spawner in &input.crowd_plan.spawners {
        if spawner.spectators.is_empty() {
            continue;
        }
        let promote_high_res = !has_native_high_res
            && promoted_high_res_spawners < 2
            && promoted_high_res_people + spawner.spectators.len() <= 20
            && is_eligible_high_res_front_row_spawner(spawner, &route_ue_cm);
        let is_high_res = spawner.setup_tag == "HighResCrowdSetup" || promote_high_res;
        if promote_high_res {
            promoted_high_res_spawners += 1;
            promoted_high_res_people += spawner.spectators.len();
        }
        let mut elements = build_crowd_spawner_elements(spawner, is_high_res, promote_high_res);
        let mut anchor_cm = spawner.anchor_cm;
        if is_high_res && let Some(sampler) = input.surface_sampler {
            anchor_cm[2] = snap_ue_xy_to_terrain_z_cm(
                sampler,
                anchor_cm[0],
                anchor_cm[1],
                anchor_cm[2],
                input.shift_m,
            );
            for (elem, src) in elements.iter_mut().zip(spawner.spectators.iter()) {
                let z = snap_ue_xy_to_terrain_z_cm(
                    sampler,
                    src.position_cm[0],
                    src.position_cm[1],
                    src.position_cm[2],
                    input.shift_m,
                );
                elem.location_cm[2] = z - anchor_cm[2];
            }
        }
        let max_look_at_travel_cm = if is_high_res {
            2000.0
        } else if spawner
            .spectators
            .iter()
            .any(|s| s.prop_type == CrowdPropType::Chair)
        {
            300.0
        } else {
            200.0
        };
        let spec = CrowdSpawnerSpec {
            actor_name: spawner.actor_name.clone(),
            location_cm: anchor_cm,
            yaw_deg: 0.0,
            setup_tag: if is_high_res {
                "HighResCrowdSetup".to_string()
            } else {
                spawner.setup_tag.clone()
            },
            max_look_at_travel_cm: Some(max_look_at_travel_cm),
            elements,
        };
        persistent.add_crowd_spawner(&spec, input.usmap)?;
        crowds_emitted += 1;
    }

    // Emit official `BC_CrowdManagedAmbientSound_C` OBBs so crowds cheer audibly via FMOD.
    for obb in &input.crowd_plan.audio_obbs {
        persistent.add_crowd_ambient_sound(
            &CrowdAmbientSoundSpec {
                actor_name: obb.actor_name.clone(),
                center_cm: obb.center_cm,
                yaw_deg: obb.yaw_deg,
                half_extent_cm: obb.extent_cm,
                group_size: obb.group_size.max(1) as i32,
            },
            input.usmap,
        )?;
    }
    Ok(crowds_emitted)
}

fn is_eligible_high_res_front_row_spawner(
    spawner: &CrowdSpawnerActorSpec,
    route_ue_cm: &[[f64; 3]],
) -> bool {
    if spawner.spectators.is_empty() || spawner.spectators.len() > 10 {
        return false;
    }
    // Keep every promoted `HighResCrowdSetup` spectator compact (`< 8.5 m` local offset) and
    // safely off the road edge (`>= 6.0 m` from route centerline).
    if spawner
        .spectators
        .iter()
        .any(|s| s.prop_type != CrowdPropType::None)
    {
        return false;
    }
    for s in &spawner.spectators {
        let local = s.local_position_cm(spawner.anchor_cm);
        if local[0].hypot(local[1]) > 850.0 {
            return false;
        }
        if !route_ue_cm.is_empty() {
            let min_d = route_ue_cm
                .iter()
                .map(|r| (s.position_cm[0] - r[0]).hypot(s.position_cm[1] - r[1]))
                .fold(f64::INFINITY, f64::min);
            if min_d < 600.0 {
                return false;
            }
        }
    }
    true
}

fn build_crowd_spawner_elements(
    spawner: &CrowdSpawnerActorSpec,
    is_high_res: bool,
    promote_from_mass: bool,
) -> Vec<CrowdElementSpec> {
    spawner
        .spectators
        .iter()
        .enumerate()
        .map(|(idx, s)| {
            let (representation_id, body_id, acc_id) = if promote_from_mass {
                let head = ACR07_CROWD_HEAD_IDS[idx % ACR07_CROWD_HEAD_IDS.len()].to_string();
                let body = ACR07_CROWD_BODY_IDS[idx % ACR07_CROWD_BODY_IDS.len()].to_string();
                let acc = (idx % 4 == 0).then(|| {
                    ACR07_CROWD_ACCESSORY_IDS[(idx / 4) % ACR07_CROWD_ACCESSORY_IDS.len()]
                        .to_string()
                });
                (head, body, acc)
            } else {
                (
                    s.representation_id.clone(),
                    s.body_mesh_id.clone(),
                    s.accessory_mesh_id.clone(),
                )
            };
            let mut additional_meshes = Vec::new();
            if is_high_res {
                if !body_id.is_empty() {
                    additional_meshes.push(CrowdAdditionalMeshSpec {
                        representation_id: body_id,
                        customizations: vec![("Clothes".to_string(), s.clothes_id.abs() % 4)],
                    });
                }
                if let Some(acc) = acc_id {
                    additional_meshes.push(CrowdAdditionalMeshSpec {
                        representation_id: acc,
                        customizations: Vec::new(),
                    });
                }
            }
            if let Some(prop_rep) = s.prop_type.add_mesh_representation_id() {
                additional_meshes.push(CrowdAdditionalMeshSpec {
                    representation_id: prop_rep.to_string(),
                    customizations: Vec::new(),
                });
            }
            let element_customizations = if is_high_res {
                Vec::new()
            } else {
                vec![
                    ("Skin".to_string(), s.skin_id),
                    ("Clothes".to_string(), s.clothes_id),
                ]
            };
            CrowdElementSpec {
                location_cm: s.local_position_cm(spawner.anchor_cm),
                yaw_deg: s.yaw_deg,
                scale: 1.0,
                representation_id,
                element_customizations,
                additional_meshes,
                animation_bucket_id: 0,
                slope_degrees: is_high_res.then_some(s.slope_degrees),
                look_at_track: s.look_at_track,
                prop_type: s.prop_type,
            }
        })
        .collect()
}

fn snap_ue_xy_to_terrain_z_cm(
    sampler: &TerrainSurfaceSampler,
    ue_x_cm: f64,
    ue_y_cm: f64,
    fallback_z_cm: f64,
    shift_m: [f32; 3],
) -> f64 {
    let wx = (ue_x_cm / 100.0) as f32 + shift_m[0];
    let wy = (-ue_y_cm / 100.0) as f32 + shift_m[1];
    sampler.sample_z(wx, wy).map_or(fallback_z_cm, |z_m| {
        (f64::from(z_m) - f64::from(shift_m[2])) * 100.0
    })
}

fn emit_acr07_night_lights(
    persistent: &mut UmapBuilder,
    input: &WorldPartitionComposeInput<'_>,
) -> Result<usize> {
    let hero_lights = select_hero_night_lights(
        &input.atmosphere.night_lamps,
        input.plm_lights,
        input.route,
        input.shift_m,
        MAX_HERO_NIGHT_LIGHTS,
    );
    for spec in &hero_lights {
        persistent.add_night_light(spec, input.usmap)?;
    }
    Ok(hero_lights.len())
}

fn is_tunnel_light_name(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    ["TUNNEL", "GALLERY", "UNDERPASS", "LAMP_TUNNEL"]
        .iter()
        .any(|tok| up.contains(tok))
}

/// Select up to `max_lights` hero night lamps (`PointLight` / `SpotLight`), prioritizing lamps
/// closest to the start/finish/service-park corridor, calibrated to `12.0` Candelas with
/// `cast_shadows = false`.
pub(crate) fn select_hero_night_lights(
    atmosphere_lamps: &[NightLampSpec],
    plm_lights: &[PlacedLightInstance],
    route: &[RoutePoint],
    shift_m: [f32; 3],
    max_lights: usize,
) -> Vec<NightLightSpec> {
    if max_lights == 0 {
        return Vec::new();
    }
    let to_ue = |p: glam::DVec3| -> [f64; 3] {
        [
            (p.x - f64::from(shift_m[0])) * 100.0,
            -(p.y - f64::from(shift_m[1])) * 100.0,
            (p.z - f64::from(shift_m[2])) * 100.0,
        ]
    };
    let start_cm = route.first().map(|p| to_ue(p.pos));
    let finish_cm = route.last().map(|p| to_ue(p.pos));

    let mut candidates: Vec<(f64, NightLightSpec)> =
        Vec::with_capacity(atmosphere_lamps.len() + plm_lights.len());

    for lamp in atmosphere_lamps {
        let spec = NightLightSpec {
            actor_name: lamp.name.clone(),
            kind: NightLightKind::Spot {
                inner_cone_deg: (lamp.outer_cone_angle_deg * 0.45).clamp(15.0, 50.0),
                outer_cone_deg: lamp.outer_cone_angle_deg.clamp(25.0, 85.0),
            },
            location_cm: lamp.position_cm,
            rotation_deg: [-75.0, lamp.yaw_deg, 0.0],
            intensity: HERO_NIGHT_LIGHT_INTENSITY_CANDELAS,
            attenuation_radius_cm: lamp.attenuation_radius_cm,
            color_bgra: [180, 220, 255, 255],
            temperature_k: Some(3_200.0),
            max_draw_distance_cm: 35_000.0,
            cast_shadows: false,
        };
        let score = endpoint_corridor_distance_cm(spec.location_cm, start_cm, finish_cm);
        candidates.push((score, spec));
    }

    for (idx, light) in plm_lights.iter().enumerate() {
        // WRCG `.PLM` outdoor `OmniLight`s are night-only street/camp lights; leaving them on in
        // broad daylight washes adjacent foliage (e.g. `ar_10` cyan bush light). Keep genuine
        // tunnel interior lights at full calibrated strength.
        if !light.is_spot && !is_tunnel_light_name(&light.name) {
            continue;
        }
        let trs = wrcg_transform_to_ue_trs(light.world_transform, shift_m);
        let r = (light.color_rgba[0].clamp(0.0, 1.0) * 255.0).round() as u8;
        let g = (light.color_rgba[1].clamp(0.0, 1.0) * 255.0).round() as u8;
        let b = (light.color_rgba[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        let kind = if light.is_spot {
            NightLightKind::Spot {
                inner_cone_deg: light.inner_cone_deg.clamp(5.0, 75.0),
                outer_cone_deg: light.outer_cone_deg.clamp(15.0, 85.0),
            }
        } else {
            NightLightKind::Point
        };
        let clean = sanitize_ue_asset_token(&light.name);
        let actor_name = format!("WrcgLight_{idx:03}_{}", &clean[..clean.len().min(28)]);
        let spec = NightLightSpec {
            actor_name,
            kind,
            location_cm: trs.location_cm,
            rotation_deg: trs.rotation_deg,
            intensity: HERO_NIGHT_LIGHT_INTENSITY_CANDELAS,
            attenuation_radius_cm: (light.radius_m * 100.0).clamp(400.0, 5_000.0),
            color_bgra: [b, g, r, 255],
            temperature_k: light.use_temperature.then_some(light.temperature_k),
            max_draw_distance_cm: 35_000.0,
            cast_shadows: false,
        };
        // Give explicit `.PLM` service-park / stage lights a slight bonus near start/finish.
        let score = endpoint_corridor_distance_cm(spec.location_cm, start_cm, finish_cm) * 0.95;
        candidates.push((score, spec));
    }

    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    if max_lights <= 24 || route.len() < 2 || candidates.len() <= max_lights {
        candidates.truncate(max_lights);
        return candidates.into_iter().map(|(_, spec)| spec).collect();
    }

    // Reserve the first 24 lights for start/finish/service-park, then distribute the remaining
    // budget across spatial route buckets so mid-stage villages and junctions stay illuminated.
    let endpoint_budget = 24usize.min(max_lights);
    let mut selected: Vec<NightLightSpec> = candidates
        .drain(..endpoint_budget)
        .map(|(_, spec)| spec)
        .collect();
    let route_ue: Vec<(f64, [f64; 3])> = route.iter().map(|p| (p.s_m, to_ue(p.pos))).collect();
    distribute_midstage_night_lights(
        candidates,
        &route_ue,
        max_lights - selected.len(),
        &mut selected,
    );
    selected
}

fn distribute_midstage_night_lights(
    candidates: Vec<(f64, NightLightSpec)>,
    route_ue: &[(f64, [f64; 3])],
    remaining_budget: usize,
    selected: &mut Vec<NightLightSpec>,
) {
    let s_min = route_ue.first().map_or(0.0, |r| r.0);
    let s_span = (route_ue.last().map_or(1.0, |r| r.0) - s_min).max(1.0);
    let num_buckets = 16usize;
    let mut buckets: Vec<Vec<(f64, NightLightSpec)>> = vec![Vec::new(); num_buckets];
    for (_, mut spec) in candidates {
        let mut best_d = f64::INFINITY;
        let mut best_s = s_min;
        for &(s_m, r_cm) in route_ue {
            let d = (spec.location_cm[0] - r_cm[0]).hypot(spec.location_cm[1] - r_cm[1]);
            if d < best_d {
                best_d = d;
                best_s = s_m;
            }
        }
        // Scale mid-stage village/streetlamp candelas gently with attenuation radius (`12..28`).
        spec.intensity = (HERO_NIGHT_LIGHT_INTENSITY_CANDELAS
            + (spec.attenuation_radius_cm / 5_000.0) * 16.0)
            .clamp(HERO_NIGHT_LIGHT_INTENSITY_CANDELAS, 28.0);
        let frac = ((best_s - s_min) / s_span).clamp(0.0, 0.999_999);
        let b_idx = (frac * num_buckets as f64) as usize;
        buckets[b_idx].push((best_d, spec));
    }
    for b in &mut buckets {
        b.sort_by(|a, b| a.0.total_cmp(&b.0));
        b.reverse();
    }
    let mut added = 0usize;
    while added < remaining_budget {
        let mut any = false;
        for b in &mut buckets {
            if added >= remaining_budget {
                break;
            }
            if let Some((_, spec)) = b.pop() {
                selected.push(spec);
                added += 1;
                any = true;
            }
        }
        if !any {
            break;
        }
    }
}

fn endpoint_corridor_distance_cm(
    loc_cm: [f64; 3],
    start_cm: Option<[f64; 3]>,
    finish_cm: Option<[f64; 3]>,
) -> f64 {
    let dist_xy = |a: [f64; 3], b: [f64; 3]| (a[0] - b[0]).hypot(a[1] - b[1]);
    match (start_cm, finish_cm) {
        (Some(s), Some(f)) => dist_xy(loc_cm, s).min(dist_xy(loc_cm, f)),
        (Some(s), None) => dist_xy(loc_cm, s),
        (None, Some(f)) => dist_xy(loc_cm, f),
        (None, None) => loc_cm[0].hypot(loc_cm[1]),
    }
}

const PRM_NO_DECAL_TOKENS: &[&str] = &[
    "WALL",
    "STONEWALL",
    "SIDEWALK",
    "BORDER",
    "KERB",
    "TUNNEL",
    "GUARDRAIL",
    "BARRIER",
    "FENCE",
    "CABLE",
    "POWERLINE",
    "LINES",
];

fn prm_actor_receives_decals(actor_name: &str, mesh_name: &str) -> bool {
    let upper_actor = actor_name.to_ascii_uppercase();
    let upper_mesh = mesh_name.to_ascii_uppercase();
    let is_spline_skinned = upper_actor.contains("PRM_S_") || upper_mesh.contains("PRM_S_");
    if !is_spline_skinned {
        return true;
    }
    !PRM_NO_DECAL_TOKENS
        .iter()
        .any(|tok| upper_actor.contains(tok) || upper_mesh.contains(tok))
}

fn add_wp_static_meshes(wp: &mut WorldPartitionBuilder, input: &WorldPartitionComposeInput<'_>) {
    let rvt_assets = regional_rvt_assets(input.foliage_region);
    for (actor_name, mesh_pkg, mesh_name, location) in input.terrain_actors {
        let mut spec = StaticMeshActorSpec::new(actor_name, mesh_pkg, mesh_name);
        spec.location = *location;
        spec.no_collision = true;
        if let ActorMaterialMode::OverrideSingle(pkg, obj) = &input.terrain_material_mode {
            spec.override_materials.push((pkg.clone(), obj.clone()));
        }
        wp.add_static_mesh(spec);
        if !rvt_assets.is_empty() {
            let suffix = actor_name
                .strip_prefix("WrcgTerrain_")
                .unwrap_or(actor_name.as_str());
            let mut writer = StaticMeshActorSpec::new(
                format!("{RVT_WRITER_ACTOR_PREFIX}{suffix}"),
                mesh_pkg,
                mesh_name,
            );
            writer.location = *location;
            writer.no_collision = true;
            writer.cast_shadow = false;
            writer.override_materials.push((
                RVT_WRITER_MATERIAL.0.to_string(),
                RVT_WRITER_MATERIAL.1.to_string(),
            ));
            writer.runtime_virtual_textures = rvt_assets
                .iter()
                .map(|(pkg, obj)| ((*pkg).to_string(), (*obj).to_string()))
                .collect();
            writer.rvt_render_pass_type = Some("Never");
            wp.add_static_mesh(writer);
        }
    }
    for (actor_name, mesh_pkg, mesh_name, location) in input.prm_actors {
        let mut spec = StaticMeshActorSpec::new(actor_name, mesh_pkg, mesh_name);
        spec.location = *location;
        spec.no_collision = true;
        // Disable shadow casting on `.PRM` road slabs so elevated road edges and overlapping
        // junctions never cast floating cardboard shadows or sharp 90° L-shadows onto terrain
        // (roads still receive full shadows from trees, barriers, signs, and the car).
        spec.cast_shadow = false;
        // Stop ground/leaf decals from smearing vertically onto retaining walls, sidewalks,
        // guardrails, fences, tunnels, cables, and road-line ribbons while keeping road slabs on.
        spec.receives_decals = prm_actor_receives_decals(actor_name, mesh_name);
        if let ActorMaterialMode::OverrideSingle(pkg, obj) = &input.road_material_mode {
            spec.override_materials.push((pkg.clone(), obj.clone()));
        }
        wp.add_static_mesh(spec);
    }
    for prop in input.prop_actors {
        let mut p = prop.clone();
        // Prevent road decals from projecting vertically onto barriers, guardrails, signs, and fences.
        p.receives_decals = false;
        wp.add_static_mesh(p);
    }
}

struct HismVisualSpec {
    mesh_pkg: String,
    mesh_obj: String,
    override_materials: Vec<(String, String)>,
    origin: [f64; 3],
    extent: [f64; 3],
    radius: f64,
}

struct HismActorRouting {
    start_cull: i32,
    end_cull: i32,
    actor_prefix: &'static str,
    render_flags: HismRenderFlags,
}

fn is_native_flower_key(species: &str, lower: &str) -> bool {
    is_native_flora_species(species)
        && (lower.contains("flower") || lower.contains("dandelion") || lower.contains("poppy"))
}

fn resolve_hism_actor_routing(
    species: &str,
    foliage_region: FoliageRegion,
    lower: &str,
    native_flora_meshes: &HashMap<String, CookedNativeFloraMesh>,
) -> HismActorRouting {
    let is_native_flower = is_native_flower_key(species, lower);
    if is_native_flora_species(species)
        && let Some(cooked) = native_flora_meshes.get(species)
    {
        let (start_cull, end_cull) = if !cooked.is_large_tree && is_native_flower {
            (HERBACEOUS_START_CULL_CM, HERBACEOUS_END_CULL_CM)
        } else {
            let (s, e) = native_flora_cull_and_flags(cooked.is_large_tree);
            (s as i32, e as i32)
        };
        return HismActorRouting {
            start_cull,
            end_cull,
            actor_prefix: "WrcgVeg",
            render_flags: (if cooked.is_large_tree {
                HismRenderFlags::tree()
            } else {
                HismRenderFlags::grass_or_shrub()
            })
            .without_wpo(),
        };
    }
    let is_far_horizon = lower.starts_with("far_horizon_");
    let is_far = lower.starts_with("far_");
    let is_grass = is_grass_groundcover_species(lower);
    let extra_def = is_groundcover_extra_species(lower)
        .then(|| regional_groundcover_def(foliage_region, species))
        .flatten();
    let is_tuft = lower.contains("tuft");
    let is_shrub = lower.contains("shrub") || lower.contains("bush") || lower.contains("scrub");
    if is_far_horizon {
        HismActorRouting {
            start_cull: FAR_HORIZON_START_CULL_CM,
            end_cull: FAR_HORIZON_END_CULL_CM,
            actor_prefix: "WrcgFarVeg",
            render_flags: HismRenderFlags::tree(),
        }
    } else if is_far {
        HismActorRouting {
            start_cull: 0,
            end_cull: 0,
            actor_prefix: "WrcgFarVeg",
            render_flags: HismRenderFlags::tree(),
        }
    } else if let Some(def) = extra_def {
        HismActorRouting {
            start_cull: def.cull_start_cm,
            end_cull: def.cull_end_cm,
            actor_prefix: "WrcgVeg",
            render_flags: HismRenderFlags::grass_or_shrub(),
        }
    } else if is_grass {
        let (start_cull, end_cull) = grass_cull_distances_cm(lower);
        HismActorRouting {
            start_cull,
            end_cull,
            actor_prefix: "PCGGrass",
            render_flags: HismRenderFlags::grass_or_shrub(),
        }
    } else if is_tuft || is_native_flower {
        HismActorRouting {
            start_cull: HERBACEOUS_START_CULL_CM,
            end_cull: HERBACEOUS_END_CULL_CM,
            actor_prefix: "WrcgVeg",
            render_flags: HismRenderFlags::grass_or_shrub(),
        }
    } else if is_shrub {
        HismActorRouting {
            start_cull: SHRUB_START_CULL_CM,
            end_cull: SHRUB_END_CULL_CM,
            actor_prefix: "WrcgVeg",
            render_flags: HismRenderFlags::grass_or_shrub(),
        }
    } else {
        HismActorRouting {
            start_cull: 0,
            end_cull: 0,
            actor_prefix: "WrcgVeg",
            render_flags: HismRenderFlags::tree(),
        }
    }
}

/// True for stock ACR silver-birch meshes whose dark brown `Bark_Mat` (slot 0) and
/// `Bark_Mat_Transition` (slot 2) can be overridden with papery white `BirchBareSweden` bark
/// while leaving summer leaf slots (`1`, `3..6`) untouched.
pub(crate) fn is_silver_birch_mesh(mesh_obj: &str) -> bool {
    matches!(
        mesh_obj,
        "SM_Silverbirch03"
            | "SM_Silverbirch06"
            | "SM_Silverbirch12"
            | "SM_Silverbirch14"
            | "SM_SilverbirchWales07"
            | "SM_SilverbirchWales08"
    )
}

fn resolve_hism_visual(
    group: &CookedHismGroup,
    foliage_region: FoliageRegion,
    lower: &str,
    native_flora_meshes: &HashMap<String, CookedNativeFloraMesh>,
    birch_white_bark_mat: Option<&(String, String)>,
) -> HismVisualSpec {
    if is_native_flora_species(&group.species)
        && let Some(cooked) = native_flora_meshes.get(&group.species)
    {
        return HismVisualSpec {
            mesh_pkg: cooked.package_path.clone(),
            mesh_obj: cooked.asset_name.clone(),
            override_materials: cooked.override_materials.clone(),
            origin: [
                f64::from(cooked.bounds.origin.x),
                f64::from(cooked.bounds.origin.y),
                f64::from(cooked.bounds.origin.z),
            ],
            extent: [
                f64::from(cooked.bounds.box_extent.x),
                f64::from(cooked.bounds.box_extent.y),
                f64::from(cooked.bounds.box_extent.z),
            ],
            radius: f64::from(cooked.bounds.sphere_radius),
        };
    }
    let variant_hash = group.mesh_index.unsigned_abs() as usize;
    let gc_def = regional_groundcover_def(foliage_region, &group.species).or_else(|| {
        is_grass_groundcover_species(lower)
            .then(|| regional_groundcover_by_hash(foliage_region, variant_hash))
    });
    if let Some(def) = gc_def {
        let variant = def.resolve_variant(variant_hash);
        return HismVisualSpec {
            mesh_pkg: variant.mesh_package.to_string(),
            mesh_obj: variant.mesh_object.to_string(),
            override_materials: def
                .override_materials
                .iter()
                .map(|(p, o)| ((*p).to_string(), (*o).to_string()))
                .collect(),
            origin: variant.origin_cm,
            extent: variant.extent_cm,
            radius: variant.radius_cm,
        };
    }
    let (mesh_pkg, mesh_obj) = regional_tree_mesh(foliage_region, &group.species, variant_hash);
    let (origin, extent, radius) = stock_foliage_mesh_bounds_cm(mesh_obj);
    let override_materials = if is_silver_birch_mesh(mesh_obj)
        && let Some(white_bark) = birch_white_bark_mat
    {
        // Verified slot layout across all 6 SM_Silverbirch* meshes:
        // [0] = Bark_Mat, [1] = Leaf_Mat (null keeps green crown), [2] = Bark_Mat_Transition.
        vec![
            white_bark.clone(),
            (String::new(), String::new()),
            white_bark.clone(),
        ]
    } else {
        Vec::new()
    };
    HismVisualSpec {
        mesh_pkg: mesh_pkg.to_string(),
        mesh_obj: mesh_obj.to_string(),
        override_materials,
        origin,
        extent,
        radius,
    }
}

fn uses_stock_tree_bounds(
    group: &CookedHismGroup,
    foliage_region: FoliageRegion,
    lower: &str,
    native_flora_meshes: &HashMap<String, CookedNativeFloraMesh>,
) -> bool {
    if is_native_flora_species(&group.species) && native_flora_meshes.contains_key(&group.species) {
        return false;
    }
    let variant_hash = group.mesh_index.unsigned_abs() as usize;
    regional_groundcover_def(foliage_region, &group.species)
        .or_else(|| {
            is_grass_groundcover_species(lower)
                .then(|| regional_groundcover_by_hash(foliage_region, variant_hash))
        })
        .is_none()
}

fn hism_coord_token(coord: i32) -> String {
    if coord < 0 {
        format!("m{}", coord.unsigned_abs())
    } else {
        coord.to_string()
    }
}

fn make_hism_actor_spec(
    chunk_key: &str,
    visual: &HismVisualSpec,
    routing: &HismActorRouting,
    built: &crate::hism::HismBuiltData,
    extras_bytes: Vec<u8>,
) -> HismActorSpec {
    HismActorSpec {
        actor_name: format!("{}_{chunk_key}", routing.actor_prefix),
        component_name: format!("HISM_{chunk_key}"),
        mesh_package_path: visual.mesh_pkg.clone(),
        mesh_asset_name: visual.mesh_obj.clone(),
        override_materials: visual.override_materials.clone(),
        sorted_instances: built.sorted_instances.clone(),
        instance_reorder_table: built.instance_reorder_table.clone(),
        num_built_instances: built.sorted_matrices.len() as i32,
        instance_count_to_render: built.sorted_matrices.len() as i32,
        occlusion_layer_num_nodes: built.occlusion_layer_num_nodes as i32,
        built_instance_bounds_min: built.built_instance_bounds_min,
        built_instance_bounds_max: built.built_instance_bounds_max,
        mesh_bounds_origin: visual.origin,
        mesh_bounds_extent: visual.extent,
        mesh_bounds_radius: visual.radius,
        start_cull_distance: routing.start_cull,
        end_cull_distance: routing.end_cull,
        hism_extras: extras_bytes,
        render_flags: routing.render_flags,
    }
}

fn sort_matrices_along_major_xy_axis(mats: &mut [[f64; 16]]) {
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for m in mats.iter() {
        min_x = min_x.min(m[12]);
        max_x = max_x.max(m[12]);
        min_y = min_y.min(m[13]);
        max_y = max_y.max(m[13]);
    }
    let axis = if max_x - min_x >= max_y - min_y {
        12
    } else {
        13
    };
    mats.sort_by(|a, b| a[axis].total_cmp(&b[axis]));
}

fn append_split_hism_specs(
    clean_key: &str,
    active_mats: &[[f64; 16]],
    visual: &HismVisualSpec,
    routing: &HismActorRouting,
    specs: &mut Vec<HismActorSpec>,
) {
    let mut cells: std::collections::BTreeMap<(i32, i32), Vec<[f64; 16]>> =
        std::collections::BTreeMap::new();
    for &m in active_mats {
        let cx = (m[12] / HISM_SPATIAL_CELL_SIZE_CM).floor() as i32;
        let cy = (m[13] / HISM_SPATIAL_CELL_SIZE_CM).floor() as i32;
        cells.entry((cx, cy)).or_default().push(m);
    }
    for ((cx, cy), mut cell_mats) in cells {
        let cell_key = format!(
            "{clean_key}_c{}_{}",
            hism_coord_token(cx),
            hism_coord_token(cy)
        );
        if cell_mats.len() <= HISM_MAX_INSTANCES_PER_COMPONENT {
            let (built, extras_bytes) = rebuild_hism_with_bounds_from_matrices(
                &cell_mats,
                visual.origin,
                visual.extent,
                visual.radius,
            );
            specs.push(make_hism_actor_spec(
                &cell_key,
                visual,
                routing,
                &built,
                extras_bytes,
            ));
        } else {
            sort_matrices_along_major_xy_axis(&mut cell_mats);
            for (part, chunk) in cell_mats
                .chunks(HISM_MAX_INSTANCES_PER_COMPONENT)
                .enumerate()
            {
                let chunk_key = format!("{cell_key}_p{part}");
                let (built, extras_bytes) = rebuild_hism_with_bounds_from_matrices(
                    chunk,
                    visual.origin,
                    visual.extent,
                    visual.radius,
                );
                specs.push(make_hism_actor_spec(
                    &chunk_key,
                    visual,
                    routing,
                    &built,
                    extras_bytes,
                ));
            }
        }
    }
}

fn build_hism_actor_specs(
    hism_groups: &[CookedHismGroup],
    foliage_region: FoliageRegion,
    native_flora_meshes: &HashMap<String, CookedNativeFloraMesh>,
    birch_white_bark_mat: Option<&(String, String)>,
) -> Vec<HismActorSpec> {
    let mut specs = Vec::new();
    for group in hism_groups {
        if group.built.sorted_matrices.is_empty() {
            continue;
        }
        let lower = group.species.to_ascii_lowercase();
        let visual = resolve_hism_visual(
            group,
            foliage_region,
            &lower,
            native_flora_meshes,
            birch_white_bark_mat,
        );
        let routing =
            resolve_hism_actor_routing(&group.species, foliage_region, &lower, native_flora_meshes);
        let clean_key: String = group
            .key
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();

        let mut jittered_mats = is_silhouette_jitter_species(&group.species)
            .then(|| group.built.sorted_matrices.clone());
        let jittered = jittered_mats
            .as_mut()
            .is_some_and(|mats| apply_silhouette_jitter_to_matrices(&group.species, mats));
        let active_mats = if jittered {
            jittered_mats
                .as_deref()
                .unwrap_or(&group.built.sorted_matrices)
        } else {
            &group.built.sorted_matrices
        };

        let should_split = routing.actor_prefix != "PCGGrass"
            && active_mats.len() > HISM_MAX_INSTANCES_PER_COMPONENT;
        if should_split {
            append_split_hism_specs(&clean_key, active_mats, &visual, &routing, &mut specs);
        } else {
            let rebuilt_opt = (jittered
                || uses_stock_tree_bounds(group, foliage_region, &lower, native_flora_meshes))
            .then(|| {
                rebuild_hism_with_bounds_from_matrices(
                    active_mats,
                    visual.origin,
                    visual.extent,
                    visual.radius,
                )
            });
            let (built, extras_bytes) = match rebuilt_opt {
                Some((ref b, ref e)) => (b, e.clone()),
                None => (&group.built, group.extras_bytes.clone()),
            };
            specs.push(make_hism_actor_spec(
                &clean_key,
                &visual,
                &routing,
                built,
                extras_bytes,
            ));
        }
    }
    specs
}

fn add_wp_hisms(wp: &mut WorldPartitionBuilder, input: &WorldPartitionComposeInput<'_>) {
    for spec in build_hism_actor_specs(
        input.hism_groups,
        input.foliage_region,
        input.native_flora_meshes,
        input.birch_white_bark_mat,
    ) {
        wp.add_hism(spec);
    }
}

fn add_wp_atmosphere_and_svt(
    wp: &mut WorldPartitionBuilder,
    input: &WorldPartitionComposeInput<'_>,
) {
    let sky = &input.atmosphere.sky;
    let bp_stem = sky
        .blueprint_class
        .strip_suffix("_C")
        .unwrap_or(&sky.blueprint_class);
    wp.set_sky(SkySpec {
        actor_name: format!("BC_DMSky_{}", input.stage_name),
        blueprint_package: format!("/Game/Data/Environments/Common/{bp_stem}"),
        blueprint_class: sky.blueprint_class.clone(),
        latitude_deg: sky.latitude,
        longitude_deg: sky.longitude,
        year: 2025,
        month: sky.month as i32,
        day: sky.day as i32,
        enable_volumetric_fog: sky.enable_volumetric_fog,
        volumetric_fog_distance_cm: sky.volumetric_fog_distance_cm,
        fog_density: sky.fog_density,
        fog_height_falloff: sky.fog_height_falloff,
    });

    for occ in &input.atmosphere.weather_occlusion_volumes {
        wp.add_weather_occlusion(WeatherOcclusionSpec {
            actor_name: occ.name.clone(),
            location: occ.center_cm,
            rotation: [0.0, occ.yaw_deg, 0.0],
            extent_cm: occ.half_extent_cm,
        });
    }

    if let Some(svt) = input.svt {
        wp.set_svt_rvt(SvtRvtSpec::from_metadata(&svt.metadata));
    } else if let Ok(bounds) = SvtBounds::new(-204_800.0, -204_800.0, 204_800.0, 204_800.0) {
        wp.set_svt_rvt(SvtRvtSpec::new(
            input.stage_name,
            &format!("{}/VirtualTexture", input.env_ue_base),
            bounds,
        ));
    }
}

const UNIFORM_SPLINE_STEP_CM: f64 = 800.0;

fn resample_centerline_uniform_cm(points_cm: &[[f64; 3]], step_cm: f64) -> Vec<[f64; 3]> {
    if points_cm.len() <= 2 || !step_cm.is_finite() || step_cm <= 0.0 {
        return points_cm.to_vec();
    }
    let mut cum = Vec::with_capacity(points_cm.len());
    cum.push(0.0f64);
    for w in points_cm.windows(2) {
        let dx = w[1][0] - w[0][0];
        let dy = w[1][1] - w[0][1];
        let dz = w[1][2] - w[0][2];
        let prev = cum[cum.len() - 1];
        cum.push(prev + (dx * dx + dy * dy + dz * dz).sqrt());
    }
    let total = cum[cum.len() - 1];
    if total <= step_cm {
        return vec![points_cm[0], points_cm[points_cm.len() - 1]];
    }
    let segments = (total / step_cm).round().max(1.0) as usize;
    let ds = total / (segments as f64);
    let mut out = Vec::with_capacity(segments + 1);
    let mut seg = 0usize;
    for i in 0..=segments {
        let target = if i == segments {
            total
        } else {
            (i as f64) * ds
        };
        while seg + 2 < cum.len() && cum[seg + 1] < target {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let t = if s1 > s0 + 1e-6 {
            ((target - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let a = points_cm[seg];
        let b = points_cm[seg + 1];
        out.push([
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]);
    }
    out
}

/// Compute exact start/end poses matching `build_gameplay_stage_data` so `BakedData` spawn-target
/// resolution aligns to the millimeter with emitted `BC_StartSequenceTrigger_C` / `End` triggers.
pub(crate) fn compute_stage_endpoints_cm(
    route: &[RoutePoint],
    shift_m: [f32; 3],
) -> Option<StageEndpoints> {
    if route.len() < 2 {
        return None;
    }
    let raw_points_cm: Vec<[f64; 3]> = route
        .iter()
        .map(|p| {
            [
                (p.pos.x - f64::from(shift_m[0])) * 100.0,
                -(p.pos.y - f64::from(shift_m[1])) * 100.0,
                (p.pos.z - f64::from(shift_m[2])) * 100.0,
            ]
        })
        .collect();
    let points_cm = resample_centerline_uniform_cm(&raw_points_cm, UNIFORM_SPLINE_STEP_CM);
    let data = GameplayStageData::from_centerline_cm("Stage", &points_cm, 3, 8_500.0).ok()?;
    Some(StageEndpoints {
        start_location_cm: data.start_trigger.location_cm,
        start_yaw_deg: data.start_trigger.heading_deg,
        end_location_cm: data.end_trigger.location_cm,
        end_yaw_deg: data.end_trigger.heading_deg,
    })
}

fn build_gameplay_stage_data(
    stage_name: &str,
    route: &[RoutePoint],
    route_side_widths_cm: &[[f64; 2]],
    shift_m: [f32; 3],
    replay_cameras: &[ReplayCamera],
) -> Result<GameplayStageData> {
    let raw_points_cm: Vec<[f64; 3]> = route
        .iter()
        .map(|p| {
            [
                (p.pos.x - f64::from(shift_m[0])) * 100.0,
                -(p.pos.y - f64::from(shift_m[1])) * 100.0,
                (p.pos.z - f64::from(shift_m[2])) * 100.0,
            ]
        })
        .collect();
    // Uniform 800 cm spacing (~374 pts on Panzerplatte, matching legacy).
    let points_cm = resample_centerline_uniform_cm(&raw_points_cm, UNIFORM_SPLINE_STEP_CM);
    let total_len_m = route
        .last()
        .zip(route.first())
        .map_or(0.0, |(b, a)| (b.s_m - a.s_m).max(0.0));
    let sector_count = ((total_len_m / 2_000.0).round() as usize).clamp(3, 8);
    let mut data =
        GameplayStageData::from_centerline_cm(stage_name, &points_cm, sector_count, 8_500.0)?;
    // Independent per-side road + contiguous gravel/concrete apron widths (`[250, 800] cm`).
    let lookup_sides = |pos_cm: [f64; 3]| -> (f64, f64) {
        if route_side_widths_cm.len() == raw_points_cm.len() && !raw_points_cm.is_empty() {
            let best_idx = raw_points_cm
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (a[0] - pos_cm[0]).powi(2) + (a[1] - pos_cm[1]).powi(2);
                    let db = (b[0] - pos_cm[0]).powi(2) + (b[1] - pos_cm[1]).powi(2);
                    da.total_cmp(&db)
                })
                .map_or(0, |(i, _)| i);
            let [l, r] = route_side_widths_cm[best_idx];
            (l.clamp(250.0, 800.0), r.clamp(250.0, 800.0))
        } else {
            (290.0, 290.0)
        }
    };
    for pt in &mut data.center_spline {
        let (left_cm, right_cm) = lookup_sides(pt.position_cm);
        pt.set_asymmetric_widths_cm(left_cm, right_cm);
    }
    for pt in &mut data.ideal_spline {
        let (left_cm, right_cm) = lookup_sides(pt.position_cm);
        pt.set_asymmetric_widths_cm(left_cm, right_cm);
    }
    if !replay_cameras.is_empty() {
        data.replay_cameras = replay_cameras
            .iter()
            .map(|cam| replay_camera_to_spec(cam, route, shift_m))
            .collect();
    }
    Ok(data)
}

fn replay_camera_to_spec(
    cam: &ReplayCamera,
    route: &[RoutePoint],
    shift_m: [f32; 3],
) -> ReplayCameraSpec {
    let loc_cm = [
        (cam.pos_m[0] - f64::from(shift_m[0])) * 100.0,
        -(cam.pos_m[1] - f64::from(shift_m[1])) * 100.0,
        (cam.pos_m[2] - f64::from(shift_m[2])) * 100.0,
    ];
    let target_at = |s_m: f64| -> [f64; 3] {
        let p = route
            .iter()
            .min_by(|a, b| (a.s_m - s_m).abs().total_cmp(&(b.s_m - s_m).abs()))
            .map_or(glam::DVec3::ZERO, |rp| rp.pos);
        [
            (p.x - f64::from(shift_m[0])) * 100.0,
            -(p.y - f64::from(shift_m[1])) * 100.0,
            (p.z - f64::from(shift_m[2])) * 100.0 + 120.0,
        ]
    };
    let start_target = target_at(cam.start_s_m);
    let end_target = target_at(cam.end_s_m);
    let dist_m = |a: [f64; 3], b: [f64; 3]| -> f32 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() as f32
            / 100.0
    };
    // Distance-modulated focal length: wider when car is close, tighter when car is far.
    let start_fl = (26.0 + dist_m(loc_cm, start_target) * 0.95).clamp(28.0, 120.0);
    let end_fl = (26.0 + dist_m(loc_cm, end_target) * 0.95).clamp(28.0, 120.0);
    let start_rot = look_at_deg(loc_cm, start_target);
    let end_rot = look_at_deg(loc_cm, end_target);
    ReplayCameraSpec {
        name: format!("TvCamera_{:03}", cam.index),
        location_cm: loc_cm,
        start_s_cm: cam.start_s_m * 100.0,
        end_s_cm: cam.end_s_m * 100.0,
        focal_length_mm: start_fl,
        end_focal_length_mm: end_fl,
        start_rotation_deg: start_rot,
        end_rotation_deg: end_rot,
    }
}

fn look_at_deg(from: [f64; 3], to: [f64; 3]) -> [f64; 3] {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    let horiz = dx.hypot(dy).max(1e-3);
    let pitch = dz.atan2(horiz).to_degrees();
    let yaw = dy.atan2(dx).to_degrees();
    [pitch, yaw, 0.0]
}

fn build_gameplay_spec(
    route: &[RoutePoint],
    shift_m: [f32; 3],
    replay_cameras: &[ReplayCamera],
) -> GameplaySublevelSpec {
    let to_ue = |p: glam::DVec3| -> [f64; 3] {
        [
            (p.x - f64::from(shift_m[0])) * 100.0,
            -(p.y - f64::from(shift_m[1])) * 100.0,
            (p.z - f64::from(shift_m[2])) * 100.0,
        ]
    };
    let start_loc = route.first().map_or([0.0, 0.0, 0.0], |p| to_ue(p.pos));
    let end_loc = route.last().map_or([10_000.0, 0.0, 0.0], |p| to_ue(p.pos));
    let replay_camera_locations = replay_cameras
        .iter()
        .map(|cam| {
            [
                (cam.pos_m[0] - f64::from(shift_m[0])) * 100.0,
                -(cam.pos_m[1] - f64::from(shift_m[1])) * 100.0,
                (cam.pos_m[2] - f64::from(shift_m[2])) * 100.0,
            ]
        })
        .collect();

    GameplaySublevelSpec {
        start_trigger_location: start_loc,
        end_trigger_location: end_loc,
        replay_camera_locations,
        ..Default::default()
    }
}

/// Emit a linear (`srgb = false`) BC1 (`PF_DXT1`) ORM `Texture2DAsset` to disk.
pub(crate) fn write_orm_texture_asset(
    package_path: String,
    object_name: &str,
    width: u32,
    height: u32,
    mips: Vec<Texture2DMip>,
    tex_out_dir: &Path,
) -> Result<()> {
    let tex = Texture2DAsset::new(
        package_path,
        object_name.to_string(),
        PixelFormat::Dxt1,
        width as i32,
        height as i32,
        false,
        mips,
    );
    let out_path = tex_out_dir.join(format!("{object_name}.uasset"));
    tex.write_to_files(&out_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atmosphere::EnvLitEntityType;
    use glam::DVec3;
    use ue_asset::texture2d::MipStorage;

    #[test]
    fn transcode_ior_ptx_to_orm_mips_caps_at_1024_and_encodes_inline_bc1() {
        let w = 2048u32;
        let h = 2048u32;
        let rgba = vec![180u8; (w * h * 4) as usize];
        let (out_w, out_h, mips) =
            transcode_ior_ptx_to_orm_mips(&rgba, w, h, "ROAD_ASPHALT_IOR").unwrap();
        assert_eq!((out_w, out_h), (1024, 1024));
        assert_eq!(mips.len(), 11, "1024x1024 BC1 mip chain must have 11 mips");
        assert_eq!(mips[0].size_x, 1024);
        assert_eq!(mips[0].size_y, 1024);
        assert_eq!(
            mips[0].data.len(),
            (1024 / 4) * (1024 / 4) * 8,
            "mip0 must be BC1-compressed (8 bytes per 4x4 block)"
        );
        assert!(mips.iter().all(|m| m.storage == MipStorage::Inline));
        assert_eq!(mips.last().map(|m| (m.size_x, m.size_y)), Some((1, 1)));
    }

    #[test]
    fn select_hero_night_lights_caps_at_24_and_prioritizes_start_finish_corridor() {
        let route: Vec<RoutePoint> = (0..=100)
            .map(|i| RoutePoint {
                s_m: f64::from(i) * 10.0,
                pos: DVec3::new(f64::from(i) * 10.0, 0.0, 0.0),
            })
            .collect();
        let lamps: Vec<NightLampSpec> = (0..60)
            .map(|i| NightLampSpec {
                name: format!("Lamp_{i:03}"),
                position_cm: [f64::from(i) * 1_600.0, 500.0, 600.0],
                yaw_deg: 0.0,
                entity_type: EnvLitEntityType::PublicProperties,
                attenuation_radius_cm: 2_500.0,
                intensity_candela: 18_000.0,
                outer_cone_angle_deg: 60.0,
                random_offset_max: 0.0,
            })
            .collect();

        let selected = select_hero_night_lights(&lamps, &[], &route, [0.0, 0.0, 0.0], 24);
        assert_eq!(selected.len(), 24);
        assert!(
            selected
                .iter()
                .all(|l| (l.intensity - HERO_NIGHT_LIGHT_INTENSITY_CANDELAS).abs() < 1e-4)
        );
        assert!(selected.iter().all(|l| !l.cast_shadows));
        // Closest lamp at start (`Lamp_000`) and finish (`Lamp_059`) must both be included,
        // while mid-stage lamps far from start & finish (`Lamp_030`) are excluded.
        assert!(selected.iter().any(|l| l.actor_name == "Lamp_000"));
        assert!(selected.iter().any(|l| l.actor_name == "Lamp_059"));
        assert!(!selected.iter().any(|l| l.actor_name == "Lamp_030"));
    }

    #[test]
    fn select_hero_night_lights_distributes_midstage_lights_when_budget_exceeds_24() {
        let route: Vec<RoutePoint> = (0..=100)
            .map(|i| RoutePoint {
                s_m: f64::from(i) * 10.0,
                pos: DVec3::new(f64::from(i) * 10.0, 0.0, 0.0),
            })
            .collect();
        let lamps: Vec<NightLampSpec> = (0..90)
            .map(|i| NightLampSpec {
                name: format!("Lamp_{i:03}"),
                position_cm: [f64::from(i) * 1_100.0, 500.0, 600.0],
                yaw_deg: 0.0,
                entity_type: EnvLitEntityType::PublicProperties,
                attenuation_radius_cm: 2_500.0,
                intensity_candela: 18_000.0,
                outer_cone_angle_deg: 60.0,
                random_offset_max: 0.0,
            })
            .collect();
        let selected = select_hero_night_lights(&lamps, &[], &route, [0.0, 0.0, 0.0], 72);
        assert_eq!(selected.len(), 72);
        assert!(selected.iter().any(|l| l.actor_name == "Lamp_000"));
        assert!(selected.iter().any(|l| l.actor_name == "Lamp_089"));
        // Mid-stage spatial buckets (`400..600 m` = `40_000..60_000 cm`) must be well-represented.
        let mid_count = selected
            .iter()
            .filter(|l| (40_000.0..=60_000.0).contains(&l.location_cm[0]))
            .count();
        assert!(
            mid_count >= 6,
            "expected >= 6 mid-stage lamps distributed across 400..600 m, got {mid_count}"
        );
    }

    #[test]
    fn select_hero_night_lights_drops_outdoor_daytime_omnilights_and_keeps_tunnel_lights() {
        let mk_light = |name: &str, is_spot: bool, x_m: f32| PlacedLightInstance {
            name: name.to_string(),
            is_spot,
            world_transform: glam::Mat4::from_translation(glam::Vec3::new(x_m, 0.0, 4.0)),
            color_rgba: [0.0, 1.0, 1.0, 1.0],
            intensity: 2_000.0,
            radius_m: 90.0,
            temperature_k: 6_500.0,
            use_temperature: false,
            cast_shadows: false,
            inner_cone_deg: 30.0,
            outer_cone_deg: 60.0,
        };
        let lights = vec![
            mk_light("OMNILIGHT", false, 10.0),
            mk_light("CampLamp_Omni_02", false, 15.0),
            mk_light("TUNNEL_LIGHT_01", false, 20.0),
            mk_light("GALLERY_OMNILIGHT", false, 25.0),
            mk_light("UNDERPASS_02", false, 30.0),
            mk_light("LAMP_TUNNEL_01", false, 35.0),
        ];
        let route = vec![RoutePoint {
            s_m: 0.0,
            pos: DVec3::ZERO,
        }];
        let selected = select_hero_night_lights(&[], &lights, &route, [0.0; 3], 24);
        let names: Vec<&str> = selected.iter().map(|l| l.actor_name.as_str()).collect();
        assert_eq!(selected.len(), 4, "kept={names:?}");
        assert!(
            names
                .iter()
                .all(|n| !n.contains("CampLamp") && !n.contains("WrcgLight_000_")),
            "outdoor daytime omnilights must be dropped, got {names:?}"
        );
        for expected in [
            "TUNNEL_LIGHT_01",
            "GALLERY_OMNILIGHT",
            "UNDERPASS_02",
            "LAMP_TUNNEL_01",
        ] {
            assert!(
                names.iter().any(|n| n.contains(expected)),
                "expected tunnel light {expected} in {names:?}"
            );
        }
        assert!(
            selected
                .iter()
                .all(|l| (l.intensity - HERO_NIGHT_LIGHT_INTENSITY_CANDELAS).abs() < 1e-4)
        );
    }

    fn test_atmosphere_plan(region: &str) -> StageAtmospherePlan {
        StageAtmospherePlan {
            sky: crate::atmosphere::DmSkyConfig {
                blueprint_class: "BC_DMSky_Candidate_C".into(),
                weather_region: region.into(),
                latitude: 49.0,
                longitude: 7.0,
                utc_offset_hours: 1,
                month: 8,
                day: 20,
                enable_volumetric_fog: true,
                volumetric_fog_distance_cm: 15_000.0,
                fog_density: 0.002_16,
                fog_height_falloff: 0.007_4,
                fog_colors_from_sky_atmosphere: true,
            },
            reflection_captures: Vec::new(),
            weather_occlusion_volumes: Vec::new(),
            night_lamps: Vec::new(),
        }
    }

    #[test]
    fn runtime_actors_omit_bare_marshals_and_apply_arid_mie_glare_fix() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let usmap_path = repo_root.join("bin/acr_stage.usmap");
        let donor_path = repo_root.join(
            "work/acr/native-compat/3522ae7b55456b98c3e858fcce36f9bb85b3c1517c6842c848b28afd9ca56bbc/templates/acr/Content/Levels/WalesS4HafrenSouth.umap",
        );
        if !usmap_path.is_file() || !donor_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).expect("open usmap");
        let mut persistent = UmapBuilder::open_donor(&donor_path).expect("open donor umap");
        persistent.set_target_package("/Game/Levels/WrcgIter6Check", "WrcgIter6Check");
        let _ = persistent
            .prepare_acr07_stage_spine(
                "/Game/Environments/WrcgIter6Check/DataAssets/DA_WrcgIter6CheckBakedData",
                "DA_WrcgIter6CheckBakedData",
            )
            .expect("prepare spine");
        let route: Vec<RoutePoint> = (0..=10)
            .map(|i| RoutePoint {
                s_m: f64::from(i) * 20.0,
                pos: DVec3::new(f64::from(i) * 20.0, 0.0, 0.0),
            })
            .collect();
        let atmo = test_atmosphere_plan("Greece");
        let crowd = StageCrowdPlan {
            manager_region: CrowdRegion::Greece,
            manager_class: String::new(),
            temp_threshold_c: 0.0,
            spawners: Vec::new(),
            audio_obbs: Vec::new(),
        };
        let empty_native = HashMap::new();
        let input = WorldPartitionComposeInput {
            donor_umap_path: Path::new("."),
            usmap: &usmap,
            legacy_root: Path::new("."),
            stage_name: "MX_MediaLuna",
            env_ue_base: "/Game/Environments/Test",
            terrain_actors: &[],
            prm_actors: &[],
            prop_actors: &[],
            physics_actors: &[],
            physics_support_actor: None,
            decal_actors: &[],
            terrain_material_mode: ActorMaterialMode::UseMeshStaticMaterials,
            road_material_mode: ActorMaterialMode::UseMeshStaticMaterials,
            hism_groups: &[],
            native_flora_meshes: &empty_native,
            birch_white_bark_mat: None,
            atmosphere: &atmo,
            plm_lights: &[],
            crowd_plan: &crowd,
            svt: None,
            pacenote_table_pkg: None,
            foliage_region: FoliageRegion::AridDesert,
            is_gravel_surface: true,
            surface_sampler: None,
            route: &route,
            route_side_widths_cm: &[],
            shift_m: [0.0; 3],
            replay_cameras: &[],
            resolved_anchors: None,
            baked_dm_lighting: None,
        };
        let _ = emit_acr07_runtime_actors(&mut persistent, &input).expect("emit runtime actors");
        for actor_ref in persistent.level_actors().expect("level actors") {
            if actor_ref <= 0 {
                continue;
            }
            let exp = &persistent.header.exports[(actor_ref - 1) as usize];
            let name = persistent.header.name_at(exp.object_name.0).unwrap_or("");
            let cls = if exp.class_index < 0 {
                persistent
                    .header
                    .imports
                    .get((-exp.class_index - 1) as usize)
                    .and_then(|imp| persistent.header.name_at(imp.object_name.0))
                    .unwrap_or("")
            } else {
                ""
            };
            assert!(
                cls != "BC_Marshal_C" && !name.contains("StopMarshal"),
                "bare head-only marshal emitted into PersistentLevel::Actors: name={name} class={cls}"
            );
        }
        assert_arid_sky_props(&persistent, &usmap);
    }

    fn assert_arid_sky_props(persistent: &UmapBuilder, usmap: &Usmap) {
        use ue_asset::properties::{PropertyValue, read_unversioned_properties};
        for (idx, exp) in persistent.header.exports.iter().enumerate() {
            let cls = if exp.class_index < 0 {
                persistent
                    .header
                    .imports
                    .get((-exp.class_index - 1) as usize)
                    .and_then(|imp| persistent.header.name_at(imp.object_name.0))
                    .unwrap_or("")
            } else {
                ""
            };
            let mut pos = 0usize;
            if cls == "SkyAtmosphereComponent" {
                let p = read_unversioned_properties(
                    &persistent.exports_data[idx],
                    &mut pos,
                    usmap,
                    cls,
                )
                .expect("parse SkyAtmosphereComponent");
                assert!(matches!(
                    p.get("MieScatteringScale"),
                    Some(PropertyValue::Float(v)) if (*v - 0.0028).abs() < 1e-6
                ));
                assert!(matches!(
                    p.get("MieAnisotropy"),
                    Some(PropertyValue::Float(v)) if (*v - 0.50).abs() < 1e-5
                ));
                assert!(matches!(
                    p.get("HeightFogContribution"),
                    Some(PropertyValue::Float(v)) if (*v - 1.0).abs() < 1e-5
                ));
            } else if cls == "BC_DMSky_Candidate_C" {
                let p = read_unversioned_properties(
                    &persistent.exports_data[idx],
                    &mut pos,
                    usmap,
                    cls,
                )
                .expect("parse BC_DMSky_Candidate_C");
                assert_eq!(p.get("Cloud Coverage"), Some(&PropertyValue::Double(0.18)));
                assert_eq!(p.get("Fog"), Some(&PropertyValue::Double(0.25)));
                assert_eq!(
                    p.get("Overall Intensity Internal"),
                    Some(&PropertyValue::Double(1.5))
                );
                assert_eq!(
                    p.get("Weather Fog  Range"),
                    Some(&PropertyValue::Vector2([0.0, 1.0]))
                );
                assert_eq!(
                    p.get("Weather Cloudy Range"),
                    Some(&PropertyValue::Vector2([0.15, 0.85]))
                );
            }
        }
    }

    #[test]
    fn hism_routing_separates_groundcover_extras_from_pcg_grass() {
        let cases = [
            (
                FoliageRegion::CentralEurope,
                "gc_willow",
                0,
                "WrcgVeg",
                48_000,
                "SM_Willow_01",
            ),
            (
                FoliageRegion::CentralEurope,
                "gc_broom",
                2,
                "WrcgVeg",
                40_000,
                "SM_BroomCreeper03",
            ),
            (
                FoliageRegion::CentralEurope,
                "gc_stone",
                4,
                "WrcgVeg",
                15_000,
                "SM_GreElaSmallLimestoneF",
            ),
            (
                FoliageRegion::CentralEurope,
                "gc_rock",
                2,
                "WrcgVeg",
                38_000,
                "SM_GreElaSmallLimestoneD",
            ),
            (
                FoliageRegion::CentralEurope,
                "gc_ext_green",
                0,
                "PCGGrass",
                crate::foliage_07::TALL_GRASS_END_CULL_CM,
                "SM_Greengrass_Extended_long_01",
            ),
            (
                FoliageRegion::CentralEurope,
                "short_greengrass03",
                0,
                "PCGGrass",
                crate::foliage_07::GRASS_END_CULL_CM,
                "SM_Greengrass03",
            ),
            (
                FoliageRegion::AridDesert,
                "short_drygrass05",
                0,
                "PCGGrass",
                crate::foliage_07::TALL_GRASS_END_CULL_CM,
                "SM_Drygrass05",
            ),
        ];
        let empty_native = HashMap::new();
        for (region, species, mesh_index, exp_prefix, exp_cull_end, exp_mesh) in cases {
            let routing = resolve_hism_actor_routing(species, region, species, &empty_native);
            assert_eq!(routing.actor_prefix, exp_prefix, "{species} prefix");
            assert_eq!(routing.end_cull, exp_cull_end, "{species} cull_end");
            assert_eq!(routing.render_flags, HismRenderFlags::grass_or_shrub());

            let group = CookedHismGroup {
                key: format!("{species}_{mesh_index}"),
                species: species.to_string(),
                mesh_index,
                built: crate::hism::HismBuiltData {
                    sorted_matrices: Vec::new(),
                    sorted_instances: Vec::new(),
                    instance_reorder_table: Vec::new(),
                    sorted_to_original: Vec::new(),
                    original_to_sorted: Vec::new(),
                    nodes: Vec::new(),
                    built_instance_bounds_min: [0.0; 3],
                    built_instance_bounds_max: [0.0; 3],
                    occlusion_layer_num_nodes: 0,
                    layer_node_counts: Vec::new(),
                },
                extras_bytes: Vec::new(),
            };
            let visual = resolve_hism_visual(&group, region, species, &empty_native, None);
            assert_eq!(visual.mesh_obj, exp_mesh, "{species} variant {mesh_index}");
        }
    }

    fn mk_test_native_flora_map() -> HashMap<String, CookedNativeFloraMesh> {
        let mk = |species: &str, pkg: &str, name: &str, bounds, mats, is_large_tree| {
            (
                species.to_string(),
                CookedNativeFloraMesh {
                    species_key: species.to_string(),
                    package_path: pkg.into(),
                    asset_name: name.into(),
                    bounds,
                    override_materials: mats,
                    is_large_tree,
                },
            )
        };
        HashMap::from([
            mk(
                "native_flora:BAOBAB",
                "/Game/Environments/Kenya/Foliage/SM_KenyaFlora_BAOBAB",
                "SM_KenyaFlora_BAOBAB",
                crate::hism::MeshBounds::new([0.0, 0.0, 600.0], [350.0, 350.0, 600.0], 778.0),
                vec![
                    (
                        "/Game/Environments/Kenya/Materials/Foliage/MI_Bark".into(),
                        "MI_Bark".into(),
                    ),
                    (
                        "/Game/Environments/Kenya/Materials/Foliage/MI_Leaves".into(),
                        "MI_Leaves".into(),
                    ),
                ],
                true,
            ),
            mk(
                "native_flora:ALOEVERRA",
                "/Game/Environments/Mexico/Foliage/SM_MexicoFlora_ALOEVERRA",
                "SM_MexicoFlora_ALOEVERRA",
                crate::hism::MeshBounds::new([0.0, 0.0, 50.0], [45.0, 45.0, 50.0], 81.0),
                vec![(
                    "/Game/Environments/Mexico/Materials/Foliage/MI_Aloe".into(),
                    "MI_Aloe".into(),
                )],
                false,
            ),
        ])
    }

    fn mk_empty_hism_group(species: &str) -> CookedHismGroup {
        CookedHismGroup {
            key: format!("{species}_0"),
            species: species.to_string(),
            mesh_index: 0,
            built: crate::hism::HismBuiltData {
                sorted_matrices: Vec::new(),
                sorted_instances: Vec::new(),
                instance_reorder_table: Vec::new(),
                sorted_to_original: Vec::new(),
                original_to_sorted: Vec::new(),
                nodes: Vec::new(),
                built_instance_bounds_min: [0.0; 3],
                built_instance_bounds_max: [0.0; 3],
                occlusion_layer_num_nodes: 0,
                layer_node_counts: Vec::new(),
            },
            extras_bytes: Vec::new(),
        }
    }

    #[test]
    fn hism_binding_uses_cooked_native_flora_mesh_and_falls_back_when_missing() {
        let native_meshes = mk_test_native_flora_map();
        let tree_key = "native_flora:BAOBAB";
        let aloe_key = "native_flora:ALOEVERRA";
        let tree_visual = resolve_hism_visual(
            &mk_empty_hism_group(tree_key),
            FoliageRegion::Savanna,
            "native_flora:baobab",
            &native_meshes,
            None,
        );
        let tree_routing = resolve_hism_actor_routing(
            tree_key,
            FoliageRegion::Savanna,
            "native_flora:baobab",
            &native_meshes,
        );
        assert_eq!(tree_visual.mesh_obj, "SM_KenyaFlora_BAOBAB");
        assert_eq!(tree_visual.override_materials.len(), 2);
        assert_eq!(tree_visual.origin, [0.0, 0.0, 600.0]);
        assert_eq!((tree_routing.start_cull, tree_routing.end_cull), (0, 0));
        assert_eq!(tree_routing.actor_prefix, "WrcgVeg");
        assert_eq!(
            tree_routing.render_flags,
            HismRenderFlags::tree().without_wpo()
        );

        let aloe_visual = resolve_hism_visual(
            &mk_empty_hism_group(aloe_key),
            FoliageRegion::AridDesert,
            "native_flora:aloeverra",
            &native_meshes,
            None,
        );
        let aloe_routing = resolve_hism_actor_routing(
            aloe_key,
            FoliageRegion::AridDesert,
            "native_flora:aloeverra",
            &native_meshes,
        );
        assert_eq!(aloe_visual.mesh_obj, "SM_MexicoFlora_ALOEVERRA");
        assert_eq!(aloe_visual.override_materials.len(), 1);
        assert_eq!(
            (aloe_routing.start_cull, aloe_routing.end_cull),
            (32_000, 48_000)
        );
        assert_eq!(
            aloe_routing.render_flags,
            HismRenderFlags::grass_or_shrub().without_wpo()
        );

        let fallback = resolve_hism_visual(
            &mk_empty_hism_group("native_flora:MISSING_CACTUS"),
            FoliageRegion::AridDesert,
            "native_flora:missing_cactus",
            &native_meshes,
            None,
        );
        assert!(
            fallback.mesh_pkg.contains("Olivetree") || fallback.mesh_pkg.contains("Smoketree"),
            "unexpected arid fallback mesh: {}",
            fallback.mesh_pkg
        );
    }

    #[test]
    fn uniform_800cm_resampler_matches_legacy_density_and_preserves_endpoint() {
        let raw: Vec<[f64; 3]> = (0..=2984)
            .map(|i| [f64::from(i) * 100.0, 0.0, 0.0])
            .collect();
        let pts = resample_centerline_uniform_cm(&raw, UNIFORM_SPLINE_STEP_CM);
        assert_eq!(pts.len(), 374, "2984 m at 800 cm spacing yields 374 pts");
        assert_eq!(pts[0], raw[0]);
        assert_eq!(pts[pts.len() - 1], raw[raw.len() - 1]);
        for w in pts.windows(2) {
            let step = (w[1][0] - w[0][0]).abs();
            assert!(
                (step - 800.0).abs() < 1.0,
                "expected ~800 cm spacing, got {step}"
            );
        }
    }

    #[test]
    fn stock_tree_shrub_cull_distances_bounds_and_cluster_rebuild_match_acr() {
        let empty_native = HashMap::new();
        let tree_routing =
            resolve_hism_actor_routing("pine", FoliageRegion::CentralEurope, "pine", &empty_native);
        assert_eq!((tree_routing.start_cull, tree_routing.end_cull), (0, 0));
        assert_eq!(tree_routing.actor_prefix, "WrcgVeg");

        let shrub_routing = resolve_hism_actor_routing(
            "shrub",
            FoliageRegion::CentralEurope,
            "shrub",
            &empty_native,
        );
        assert_eq!(
            (shrub_routing.start_cull, shrub_routing.end_cull),
            (50_000, 80_000)
        );

        let (_, _, maple_r) = stock_foliage_mesh_bounds_cm("SM_Blackmaple06");
        let (_, _, pine_r) = stock_foliage_mesh_bounds_cm("SM_Blackpine10");
        let (_, _, olive_r) = stock_foliage_mesh_bounds_cm("SM_Olivetree02");
        let (_, _, thorn_r) = stock_foliage_mesh_bounds_cm("SM_Boxthorn03");
        let (fb_t_orig, fb_t_ext, fb_t_r) = stock_foliage_mesh_bounds_cm("SM_Spruce01");
        let (_, _, fb_s_r) = stock_foliage_mesh_bounds_cm("SM_UnknownBush");
        assert!((maple_r - 1_242.607).abs() < 1e-3);
        assert!((pine_r - 1_138.786).abs() < 1e-3);
        assert!((olive_r - 971.837).abs() < 1e-3);
        assert!((thorn_r - 442.608).abs() < 1e-3);
        assert_eq!(
            (fb_t_orig, fb_t_ext, fb_t_r),
            ([0.0, 0.0, 500.0], [450.0, 450.0, 600.0], 800.0)
        );
        assert!((fb_s_r - 400.0).abs() < 1e-3);

        let identity = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let tiny_built = crate::hism::HismClusterBuilder::default().build(
            &[identity],
            crate::hism::MeshBounds::new([0.0, 0.0, 150.0], [120.0, 120.0, 180.0], 250.0),
        );
        let (orig, ext, rad) = stock_foliage_mesh_bounds_cm("SM_Blackmaple06");
        let (rebuilt, extras) =
            rebuild_hism_with_bounds_from_matrices(&tiny_built.sorted_matrices, orig, ext, rad);
        assert_ne!(extras, [] as [u8; 0]);
        assert!(rebuilt.built_instance_bounds_max[2] > 2_100.0);
        assert!(rebuilt.nodes[0].bound_max[2] > 2_100.0);

        for (mesh, expected_r) in [
            ("SM_SpruceSweden01", 1_194.785),
            ("SM_SpruceSweden04", 231.115),
            ("SM_SpruceSweden10", 16.352),
            ("SM_BlackpineSweden05", 1_078.194),
            ("SM_BirchBareSweden02", 971.211),
            ("SM_BeechBareSweden01", 845.270),
            ("SM_BaretreeWhiteSweden14", 1_296.097),
            ("SM_SpruceMonteCarlo01", 1_128.351),
            ("SM_DryStrawGrass_01", 37.645),
        ] {
            let (_, _, r) = stock_foliage_mesh_bounds_cm(mesh);
            assert!(
                (r - expected_r).abs() < 1e-3,
                "{mesh} radius {r} != {expected_r}"
            );
        }

        let scrub_r = resolve_hism_actor_routing(
            "low_scrub",
            FoliageRegion::AridDesert,
            "low_scrub",
            &empty_native,
        );
        assert_eq!((scrub_r.start_cull, scrub_r.end_cull), (50_000, 80_000));
        assert_eq!(scrub_r.render_flags, HismRenderFlags::grass_or_shrub());

        let tuft_r = resolve_hism_actor_routing(
            "arid_tuft",
            FoliageRegion::Savanna,
            "arid_tuft",
            &empty_native,
        );
        assert_eq!((tuft_r.start_cull, tuft_r.end_cull), (26_000, 40_000));
        assert_eq!(tuft_r.render_flags, HismRenderFlags::grass_or_shrub());

        let winter_r = resolve_hism_actor_routing(
            "winter_scrub",
            FoliageRegion::NordicSnow,
            "winter_scrub",
            &empty_native,
        );
        assert_eq!((winter_r.start_cull, winter_r.end_cull), (50_000, 80_000));
        assert_eq!(winter_r.render_flags, HismRenderFlags::grass_or_shrub());

        for far_species in ["far_maple", "far_spruce"] {
            let far_r = resolve_hism_actor_routing(
                far_species,
                FoliageRegion::EastAsia,
                far_species,
                &empty_native,
            );
            assert_eq!(far_r.actor_prefix, "WrcgFarVeg");
            assert_eq!((far_r.start_cull, far_r.end_cull), (0, 0));
            assert_eq!(far_r.render_flags, HismRenderFlags::tree());
        }
    }

    #[test]
    fn far_horizon_hism_routing_covers_distant_summits() {
        let empty_native = HashMap::new();
        for far_h_species in ["far_horizon_maple", "far_horizon_spruce"] {
            let far_h = resolve_hism_actor_routing(
                far_h_species,
                FoliageRegion::Mediterranean,
                far_h_species,
                &empty_native,
            );
            assert_eq!(far_h.actor_prefix, "WrcgFarVeg");
            assert_eq!((far_h.start_cull, far_h.end_cull), (420_000, 480_000));
            assert_eq!(far_h.render_flags, HismRenderFlags::tree());
        }
    }

    #[test]
    fn silver_birch_hism_applies_white_bark_override_to_slots_0_and_2_only() {
        let birch_mat = (
            "/Game/Environments/Finland/Materials/MI_WrcgFinlandBirchWhiteBark".to_string(),
            "MI_WrcgFinlandBirchWhiteBark".to_string(),
        );
        let visual = resolve_hism_visual(
            &mk_empty_hism_group("birch"),
            FoliageRegion::CentralEurope,
            "birch",
            &HashMap::new(),
            Some(&birch_mat),
        );
        assert!(is_silver_birch_mesh(&visual.mesh_obj));
        assert_eq!(
            visual.override_materials,
            vec![birch_mat.clone(), (String::new(), String::new()), birch_mat,]
        );
        let pine_visual = resolve_hism_visual(
            &mk_empty_hism_group("pine"),
            FoliageRegion::CentralEurope,
            "pine",
            &HashMap::new(),
            Some(&(
                "/Game/Environments/Finland/Materials/MI_WrcgFinlandBirchWhiteBark".into(),
                "MI_WrcgFinlandBirchWhiteBark".into(),
            )),
        );
        assert_eq!(
            pine_visual.override_materials,
            Vec::<(String, String)>::new()
        );
    }

    #[test]
    fn native_flower_hism_routing_uses_herbaceous_cull_and_flags() {
        let mut flower_native = HashMap::new();
        flower_native.insert(
            "native_flora:FLOWER".to_string(),
            CookedNativeFloraMesh {
                species_key: "native_flora:FLOWER".to_string(),
                package_path: "/Game/Environments/Germany/Foliage/SM_GermanyFlora_FLOWER".into(),
                asset_name: "SM_GermanyFlora_FLOWER".into(),
                bounds: crate::hism::MeshBounds::new([0.0, 0.0, 20.0], [25.0, 25.0, 20.0], 40.0),
                override_materials: Vec::new(),
                is_large_tree: false,
            },
        );
        for (sp, expect_no_wpo) in [
            ("native_flora:FLOWER", true),
            ("native_flora:DANDELION", false),
        ] {
            let lower = sp.to_ascii_lowercase();
            let r = resolve_hism_actor_routing(
                sp,
                FoliageRegion::CentralEurope,
                &lower,
                &flower_native,
            );
            assert_eq!(r.actor_prefix, "WrcgVeg");
            assert_eq!((r.start_cull, r.end_cull), (26_000, 40_000));
            let expected = if expect_no_wpo {
                HismRenderFlags::grass_or_shrub().without_wpo()
            } else {
                HismRenderFlags::grass_or_shrub()
            };
            assert_eq!(r.render_flags, expected);
        }
    }

    #[test]
    fn large_tree_hism_splits_into_256m_spatial_components_under_2500_instances() {
        let mut mats = Vec::with_capacity(10_000);
        // 100 x 100 grid over 1,024 m x 1,024 m (4 x 4 = 16 cells of 256 m; ~625 trees/cell).
        for gy in 0..100 {
            for gx in 0..100 {
                let x_cm = (f64::from(gx) + 0.5) * (102_400.0 / 100.0) - 51_200.0;
                let y_cm = (f64::from(gy) + 0.5) * (102_400.0 / 100.0) - 51_200.0;
                mats.push([
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x_cm, y_cm, 0.0,
                    1.0,
                ]);
            }
        }
        let bounds = crate::hism::MeshBounds::new([0.0, 0.0, 500.0], [450.0, 450.0, 600.0], 800.0);
        let built = crate::hism::HismClusterBuilder::default().build(&mats, bounds);
        let group = CookedHismGroup {
            key: "oak_13".to_string(),
            species: "oak".to_string(),
            mesh_index: 13,
            extras_bytes: built.to_extras(Vec::new()).to_bytes(),
            built,
        };
        let specs =
            build_hism_actor_specs(&[group], FoliageRegion::NordicSnow, &HashMap::new(), None);
        assert_eq!(
            specs.len(),
            16,
            "1,024 m patch must split into 16 256 m components"
        );
        let total: i32 = specs.iter().map(|s| s.num_built_instances).sum();
        assert_eq!(total, 10_000);
        let mut names = std::collections::HashSet::new();
        for spec in &specs {
            assert!(
                names.insert(spec.component_name.clone()),
                "duplicate {}",
                spec.component_name
            );
            assert!(spec.component_name.starts_with("HISM_oak_13_c"));
            assert!(
                !spec.component_name.contains('-'),
                "negative coords must be sanitized"
            );
            assert_eq!(spec.render_flags, HismRenderFlags::tree());
            assert!(
                spec.num_built_instances <= HISM_MAX_INSTANCES_PER_COMPONENT as i32,
                "{} exceeded cap: {}",
                spec.component_name,
                spec.num_built_instances
            );
        }

        // Dense 4,000-tree single 256 m cell must sub-split into compact <= 2,500 chunks.
        let dense: Vec<[f64; 16]> = (0..4_000)
            .map(|i| {
                let x_cm = f64::from(i % 100) * 200.0;
                let y_cm = f64::from(i / 100) * 200.0;
                [
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x_cm, y_cm, 0.0,
                    1.0,
                ]
            })
            .collect();
        let dense_built = crate::hism::HismClusterBuilder::default().build(&dense, bounds);
        let dense_group = CookedHismGroup {
            key: "pine_01".to_string(),
            species: "pine".to_string(),
            mesh_index: 1,
            extras_bytes: dense_built.to_extras(Vec::new()).to_bytes(),
            built: dense_built,
        };
        let dense_specs = build_hism_actor_specs(
            &[dense_group],
            FoliageRegion::NordicSnow,
            &HashMap::new(),
            None,
        );
        let dense_counts: Vec<i32> = dense_specs.iter().map(|s| s.num_built_instances).collect();
        assert_eq!(dense_counts, vec![2_500, 1_500]);
    }

    #[test]
    fn build_hism_actor_specs_jitters_identical_cacti_and_preserves_oaks() {
        let mats: Vec<[f64; 16]> = (0..6)
            .map(|i| {
                [
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    f64::from(i) * 400.0,
                    0.0,
                    0.0,
                    1.0,
                ]
            })
            .collect();
        let bounds = crate::hism::MeshBounds::new([0.0, 0.0, 200.0], [80.0, 80.0, 200.0], 230.0);
        let built = crate::hism::HismClusterBuilder::default().build(&mats, bounds);
        let cactus_species = "native_flora:CACTUS_MX_01_01".to_string();
        let mut native_map = HashMap::new();
        native_map.insert(
            cactus_species.clone(),
            CookedNativeFloraMesh {
                species_key: cactus_species.clone(),
                package_path: "/Game/Test/SM_Cactus".to_string(),
                asset_name: "SM_Cactus".to_string(),
                override_materials: Vec::new(),
                bounds,
                is_large_tree: true,
            },
        );
        let group = CookedHismGroup {
            key: "cactus_0".to_string(),
            species: cactus_species,
            mesh_index: 0,
            extras_bytes: built.to_extras(Vec::new()).to_bytes(),
            built,
        };
        let specs = build_hism_actor_specs(&[group], FoliageRegion::AridDesert, &native_map, None);
        assert_eq!(specs.len(), 1);
        let parsed = crate::hism::HismExtras::parse(&specs[0].hism_extras)
            .expect("jittered HISM extras must remain valid binary");
        assert_eq!(parsed.matrices.len(), 6);
        assert!(
            parsed.matrices.iter().all(|m| m[8].hypot(m[9]) > 0.0),
            "every upright cactus instance must gain organic tilt"
        );
    }

    #[test]
    fn prm_decal_reception_disables_vertical_spline_skinned_furniture_only() {
        for (actor, mesh) in [
            ("WrcgPrm_S_012_JP_WALL_02", "SM_WrcgPrm_S_012_JP_WALL_02"),
            ("WrcgPrm_S_049_JP_SIDEWALK_01", "SM_Sidewalk_01"),
            ("WrcgPrm_S_005_GUARDRAIL_01", "SM_Guardrail"),
            ("WrcgPrm_S_020_ELECTRIC_LINES", "SM_Lines"),
            ("WrcgPrm_S_008_TUNNEL_01", "SM_Tunnel"),
            ("WrcgPrm_S_009_STONEWALL_01", "SM_Stonewall"),
            ("WrcgPrm_S_010_BORDER_ROAD", "SM_Border"),
            ("WrcgPrm_S_011_KERB_01", "SM_Kerb"),
            ("WrcgPrm_S_012_BARRIER_01", "SM_Barrier"),
            ("WrcgPrm_S_013_FENCE_01", "SM_Fence"),
            ("WrcgPrm_S_014_CABLE_01", "SM_Cable"),
            ("WrcgPrm_S_015_POWERLINE_01", "SM_Powerline"),
        ] {
            assert!(
                !prm_actor_receives_decals(actor, mesh),
                "{actor} must not receive vertically smeared decals"
            );
        }
        for (actor, mesh) in [
            ("WrcgPrm_R_001_SS1_ROAD", "SM_WrcgPrm_R_001_SS1_ROAD"),
            ("WrcgPrm_I_003_JUNCTION", "SM_WrcgPrm_I_003_JUNCTION"),
            ("WrcgPrm_S_001_SS1_ROAD", "SM_WrcgPrm_S_001_SS1_ROAD"),
        ] {
            assert!(
                prm_actor_receives_decals(actor, mesh),
                "{actor} road slab must keep receives_decals = true"
            );
        }
    }

    #[test]
    fn atmosphere_patch_spec_calibrates_dry_snow_and_uk_lighting() {
        let usmap_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../bin/acr_stage.usmap");
        let Ok(usmap) = Usmap::open(&usmap_path) else {
            return;
        };
        let empty_native = HashMap::new();
        let cases = [
            (
                "MX_Mexico",
                "CentralEurope",
                CrowdRegion::Alsace,
                FoliageRegion::AridDesert,
                (0.18, 0.25, Some(0.0028), Some(0.50), Some(1.0)),
            ),
            (
                "PT_Arganil",
                "Greece",
                CrowdRegion::Greece,
                FoliageRegion::Mediterranean,
                (0.22, 0.32, Some(0.0032), Some(0.55), Some(1.2)),
            ),
            (
                "SE_Sweden",
                "Sweden",
                CrowdRegion::Sweden,
                FoliageRegion::NordicSnow,
                (0.45, 0.45, Some(0.0045), Some(0.62), Some(1.8)),
            ),
            (
                "GB_Wales",
                "Wales",
                CrowdRegion::Wales,
                FoliageRegion::Wales,
                (1.05, 1.40, Some(0.011), Some(0.62), Some(3.2)),
            ),
        ];
        for (stage_name, region, mgr, foliage_region, expected) in cases {
            let atmo = test_atmosphere_plan(region);
            let crowd = StageCrowdPlan {
                manager_region: mgr,
                manager_class: String::new(),
                temp_threshold_c: 0.0,
                spawners: Vec::new(),
                audio_obbs: Vec::new(),
            };
            let input = WorldPartitionComposeInput {
                donor_umap_path: Path::new("."),
                usmap: &usmap,
                legacy_root: Path::new("."),
                stage_name,
                env_ue_base: "/Game/Environments/Test",
                terrain_actors: &[],
                prm_actors: &[],
                prop_actors: &[],
                physics_actors: &[],
                physics_support_actor: None,
                decal_actors: &[],
                terrain_material_mode: ActorMaterialMode::UseMeshStaticMaterials,
                road_material_mode: ActorMaterialMode::UseMeshStaticMaterials,
                hism_groups: &[],
                native_flora_meshes: &empty_native,
                birch_white_bark_mat: None,
                atmosphere: &atmo,
                plm_lights: &[],
                crowd_plan: &crowd,
                svt: None,
                pacenote_table_pkg: None,
                foliage_region,
                is_gravel_surface: false,
                surface_sampler: None,
                route: &[],
                route_side_widths_cm: &[],
                shift_m: [0.0; 3],
                replay_cameras: &[],
                resolved_anchors: None,
                baked_dm_lighting: None,
            };
            let spec = build_stage_atmosphere_patch_spec(&input);
            let got = (
                spec.cloud_coverage,
                spec.fog_amount,
                spec.mie_scattering_scale,
                spec.mie_anisotropy,
                spec.height_fog_contribution,
            );
            assert_eq!(got, expected);
            assert!((spec.auto_exposure_bias - 0.35).abs() < 1e-5);
        }
    }

    fn build_uds_test_spec(
        weather_region: &str,
        mgr: CrowdRegion,
        stage_name: &str,
        foliage_region: FoliageRegion,
    ) -> StageAtmospherePatchSpec {
        let usmap = Usmap::empty();
        let empty_native = HashMap::new();
        let atmo = StageAtmospherePlan {
            sky: crate::atmosphere::DmSkyConfig {
                blueprint_class: "BC_DMSky_Candidate_C".into(),
                weather_region: weather_region.into(),
                latitude: 38.5,
                longitude: 22.4,
                utc_offset_hours: 2,
                month: 9,
                day: 7,
                enable_volumetric_fog: true,
                volumetric_fog_distance_cm: 15_000.0,
                fog_density: 0.002_16,
                fog_height_falloff: 0.007_4,
                fog_colors_from_sky_atmosphere: true,
            },
            reflection_captures: Vec::new(),
            weather_occlusion_volumes: Vec::new(),
            night_lamps: Vec::new(),
        };
        let crowd = StageCrowdPlan {
            manager_region: mgr,
            manager_class: String::new(),
            temp_threshold_c: 0.0,
            spawners: Vec::new(),
            audio_obbs: Vec::new(),
        };
        let input = WorldPartitionComposeInput {
            donor_umap_path: Path::new("."),
            usmap: &usmap,
            legacy_root: Path::new("."),
            stage_name,
            env_ue_base: "/Game/Environments/Test",
            terrain_actors: &[],
            prm_actors: &[],
            prop_actors: &[],
            physics_actors: &[],
            physics_support_actor: None,
            decal_actors: &[],
            terrain_material_mode: ActorMaterialMode::UseMeshStaticMaterials,
            road_material_mode: ActorMaterialMode::UseMeshStaticMaterials,
            hism_groups: &[],
            native_flora_meshes: &empty_native,
            birch_white_bark_mat: None,
            atmosphere: &atmo,
            plm_lights: &[],
            crowd_plan: &crowd,
            svt: None,
            pacenote_table_pkg: None,
            foliage_region,
            is_gravel_surface: false,
            surface_sampler: None,
            route: &[],
            route_side_widths_cm: &[],
            shift_m: [0.0; 3],
            replay_cameras: &[],
            resolved_anchors: None,
            baked_dm_lighting: None,
        };
        build_stage_atmosphere_patch_spec(&input)
    }

    #[test]
    fn uds_driving_inputs_differentiate_arid_mediterranean_temperate_and_winter() {
        let mx = build_uds_test_spec(
            "Greece",
            CrowdRegion::Greece,
            "MX_MediaLuna",
            FoliageRegion::AridDesert,
        );
        let ke = build_uds_test_spec(
            "Greece",
            CrowdRegion::Greece,
            "KE_Naivasha",
            FoliageRegion::Savanna,
        );
        let fr = build_uds_test_spec(
            "Greece",
            CrowdRegion::Alsace,
            "FR_Pietrosella",
            FoliageRegion::CentralEurope,
        );
        let pt = build_uds_test_spec(
            "Greece",
            CrowdRegion::Greece,
            "PT_Arganil",
            FoliageRegion::Mediterranean,
        );
        let jp = build_uds_test_spec(
            "Alsace",
            CrowdRegion::Autumn,
            "JP_Okazaki",
            FoliageRegion::EastAsia,
        );
        let se = build_uds_test_spec(
            "Sweden",
            CrowdRegion::Sweden,
            "SE_Vargasen",
            FoliageRegion::NordicSnow,
        );

        // Arid (MX/KE): tightest fog/cloudy ranges, zero gloominess/fogginess, warm bounce.
        for arid in [&mx, &ke] {
            assert_eq!(arid.weather_fog_range, Some([0.0, 1.0]));
            assert_eq!(arid.weather_cloudy_range, Some([0.15, 0.85]));
            assert_eq!(arid.global_gloominess, Some(0.0));
            assert_eq!(arid.global_fogginess, Some(0.0));
            assert_eq!(arid.exposure_brightness_range, Some([-8.0, 3.8]));
            assert_eq!(arid.rayleigh_scattering_scale.map(|r| r.day), Some(0.06));
            assert_eq!(arid.overall_intensity.map(|o| o.day), Some(1.5));
            assert_eq!(arid.overall_intensity_internal, Some(1.5));
            assert_eq!(arid.overall_intensity.map(|o| o.foggy_additive), Some(-0.3));
            assert_eq!(
                arid.overall_intensity.map(|o| o.cloudy_additive),
                Some(-0.3)
            );
            assert_eq!(arid.mie_anisotropy, Some(0.50));
            assert_eq!(arid.lower_hemisphere_tint, Some([0.62, 0.50, 0.36, 1.0]));
            assert_eq!(
                arid.sky_light_color_multiplier.map(|m| m.day),
                Some([1.06, 0.99, 0.88, 1.0])
            );
        }
        // Mediterranean (PT + FR via weather_region == "Greece"): dry clear skies & lifted bounce.
        for med in [&fr, &pt] {
            assert_eq!(med.weather_fog_range, Some([0.0, 1.4]));
            assert_eq!(med.weather_cloudy_range, Some([0.20, 1.05]));
            assert_eq!(med.global_gloominess, Some(0.0));
            assert_eq!(med.global_fogginess, Some(0.0));
            assert_eq!(med.overall_intensity_internal, Some(1.5));
            assert_eq!(med.mie_anisotropy, Some(0.55));
            assert_eq!(med.lower_hemisphere_tint, Some([0.58, 0.49, 0.38, 1.0]));
            assert_eq!(
                med.sky_light_color_multiplier.map(|m| m.day),
                Some([1.04, 0.99, 0.90, 1.0])
            );
            assert_eq!(med.rayleigh_scattering_scale.map(|r| r.day), Some(0.06));
            assert_eq!(med.time_of_day, None);
        }
        // Temperate (JP/EE/DE/GB/NZ): soft overcast sky & lifted midday lighting matching Wales/Panzer.
        assert_eq!(jp.time_of_day, Some(1_315.0));
        assert_eq!(jp.weather_fog_range, Some([0.0, 3.0]));
        assert_eq!(jp.cloud_coverage, 1.05);
        assert_eq!(jp.fog_amount, 1.40);
        assert_eq!(jp.overall_intensity.map(|o| o.day), Some(2.0));
        assert_eq!(jp.overall_intensity_internal, Some(2.0));
        assert_eq!(jp.global_gloominess, Some(0.52));
        assert_eq!(jp.global_fogginess, Some(0.22));
        assert_eq!(jp.mie_scattering_scale, Some(0.011));
        assert_eq!(jp.mie_anisotropy, Some(0.62));
        assert_eq!(jp.height_fog_contribution, Some(3.2));
        assert_eq!(jp.lower_hemisphere_tint, Some([0.68, 0.65, 0.58, 1.0]));
        assert!(jp.sky_light_color_multiplier.is_none());
        // Winter (SE): crisp cool-tinted snow bounce, distinct from warm arid bounce.
        assert_eq!(se.time_of_day, None);
        assert_eq!(se.weather_fog_range, Some([0.0, 2.5]));
        assert_eq!(se.global_gloominess, Some(0.05));
        assert_eq!(se.global_fogginess, Some(0.05));
        assert_eq!(se.mie_anisotropy, Some(0.62));
        assert_eq!(se.fog_amount, 0.45);
        assert!(se.sky_light_color_multiplier.is_none());
        let se_tint = se.lower_hemisphere_tint.unwrap();
        assert_eq!(se_tint, [0.46, 0.48, 0.52, 1.0]);
        assert!(
            se_tint[2] > se_tint[0],
            "Sweden tint must stay cool Nordic blue-white, got {se_tint:?}"
        );
        assert_ne!(se.lower_hemisphere_tint, mx.lower_hemisphere_tint);
    }

    fn assert_emitted_dm_gi_packages(pkg_dir: &Path, baked: &crate::dm_gi_bake::BakedDmGiOutput) {
        use ue_asset::volume_texture::VolumeTextureAsset;

        let ind = Texture2DAsset::read_from_files(&pkg_dir.join("T_IndirectionTexture_M.uasset"))
            .expect("indirection Texture2D round-trip");
        assert_eq!(
            (ind.size_x, ind.size_y),
            (
                baked.indirection_dims[0] as i32,
                baked.indirection_dims[1] as i32
            )
        );
        assert_eq!(ind.pixel_format, PixelFormat::B8G8R8A8);
        let h_tex =
            Texture2DAsset::read_from_files(&pkg_dir.join("T_ProbeColumnsHeightAtlas_M.uasset"))
                .expect("height atlas Texture2D round-trip");
        assert_eq!(
            (h_tex.size_x, h_tex.size_y),
            (baked.atlas_dims[0] as i32, baked.atlas_dims[1] as i32)
        );
        assert_eq!(h_tex.pixel_format, PixelFormat::G16);

        let expected_dims = (
            baked.atlas_dims[0],
            baked.atlas_dims[1],
            baked.atlas_dims[2],
        );
        let sh0 = VolumeTextureAsset::read_from_files(&pkg_dir.join("T_ProbesSHCoeff_0.uasset"))
            .expect("SH0 VolumeTexture round-trip");
        assert_eq!(sh0.pixel_format, PixelFormat::FloatRgba);
        assert_eq!((sh0.size_x, sh0.size_y, sh0.size_z), expected_dims);
        for name in [
            "T_ProbesSHCoeff_1",
            "T_ProbesSHCoeff_2",
            "T_ProbesSHCoeff_3",
            "T_ProbesSHCoeff_4",
            "T_ProbesSHCoeff_5",
            "T_BakedShadow_0",
            "T_BakedShadow_1",
            "T_BakedShadow_2",
            "T_BakedShadow_3",
        ] {
            let vol = VolumeTextureAsset::read_from_files(&pkg_dir.join(format!("{name}.uasset")))
                .expect("BGRA8 VolumeTexture round-trip");
            assert_eq!(vol.pixel_format, PixelFormat::B8G8R8A8);
            assert_eq!((vol.size_x, vol.size_y, vol.size_z), expected_dims);
        }
    }

    fn assert_export_has_no_donor_baked_deps(
        reloaded: &UmapBuilder,
        export_idx: usize,
        label: &str,
    ) {
        let exp = &reloaded.header.exports[export_idx];
        let start = exp.first_export_dependency.max(0) as usize;
        let end = start + (exp.ser_before_ser_deps + exp.create_before_ser_deps).max(0) as usize;
        for &dep in reloaded
            .header
            .preload_dependencies
            .get(start..end)
            .unwrap_or(&[])
        {
            if dep >= 0 {
                continue;
            }
            let Some(imp) = reloaded.header.imports.get((-dep - 1) as usize) else {
                continue;
            };
            let Some(pkg_imp) = reloaded.header.imports.get((-imp.outer_index - 1) as usize) else {
                continue;
            };
            if let Some(pkg) = reloaded.header.name_at(pkg_imp.object_name.0) {
                assert!(
                    !pkg.contains("WalesS4HafrenSouthBakedOcclusionTextures"),
                    "{label} leaked donor baked dep {pkg}"
                );
            }
        }
    }

    fn assert_umap_dm_gi_roundtrip(
        tmp: &Path,
        content_root: &Path,
        stage_name: &str,
        spec: &BakedDmLightingSpec,
    ) {
        use ue_asset::package::verify_package_identity;

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let usmap_path = repo_root.join("bin/acr_stage.usmap");
        let donor_path = repo_root.join(
            "work/acr/native-compat/3522ae7b55456b98c3e858fcce36f9bb85b3c1517c6842c848b28afd9ca56bbc/templates/acr/Content/Levels/WalesS4HafrenSouth.umap",
        );
        if !usmap_path.is_file() || !donor_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).expect("open usmap");
        let mut umap = UmapBuilder::open_donor(&donor_path).expect("open donor umap");
        let target_pkg = format!("/Game/Levels/{stage_name}");
        umap.set_target_package(&target_pkg, stage_name);
        let _ = umap.prepare_acr07_stage_spine(
            &format!("/Game/Environments/{stage_name}/DataAssets/DA_{stage_name}BakedData"),
            &format!("DA_{stage_name}BakedData"),
        );
        let atmo_patch = StageAtmospherePatchSpec {
            latitude: 52.45,
            longitude: -3.65,
            month: 11,
            day: 1,
            time_zone_hours: 0.0,
            cloud_coverage: 0.75,
            fog_amount: 1.20,
            auto_exposure_bias: CALIBRATED_AUTO_EXPOSURE_BIAS,
            stage_min_z_cm: 0.0,
            track_dust_type: 1.0,
            crowd_manager_region: Some("Wales".to_string()),
            global_wetness: 0.0,
            mie_scattering_scale: Some(0.0090),
            height_fog_contribution: Some(3.4),
            ..Default::default()
        };
        let _ = umap
            .patch_stage_atmosphere(&atmo_patch, &usmap)
            .expect("patch_stage_atmosphere");
        let report = umap
            .apply_baked_dm_lighting(&usmap, spec)
            .expect("apply_baked_dm_lighting");
        assert!(report.cubemap_skylight_neutralized);
        assert!(report.post_process_patched);

        let umap_dst = content_root
            .join("Levels")
            .join(format!("{stage_name}.umap"));
        umap.write_to_files(&umap_dst).expect("write umap");
        verify_package_identity(tmp, &umap_dst).expect("verify umap identity");

        let reloaded = UmapBuilder::open_donor(&umap_dst).expect("reopen umap");
        let prefix = format!("/Game/Levels/{stage_name}BakedOcclusionTextures/");
        let found_imports = reloaded
            .header
            .imports
            .iter()
            .filter(|imp| {
                reloaded
                    .header
                    .name_at(imp.object_name.0)
                    .is_some_and(|n| n.starts_with(&prefix))
            })
            .count();
        assert_eq!(found_imports, 12);
        assert_dm_gi_export_props(&reloaded, &usmap, spec.auto_exposure_bias);
    }

    fn assert_dm_gi_export_props(
        reloaded: &UmapBuilder,
        usmap: &Usmap,
        expected_auto_exposure_bias: f32,
    ) {
        use ue_asset::properties::{PropertyValue, read_unversioned_properties};

        let (mut saw_sun, mut saw_captured, mut saw_cubemap, mut saw_pp) =
            (false, false, false, false);
        for (idx, exp) in reloaded.header.exports.iter().enumerate() {
            let Some(name) = reloaded.header.name_at(exp.object_name.0) else {
                continue;
            };
            let mut pos = 0usize;
            match name {
                "Sun" => {
                    assert_export_has_no_donor_baked_deps(reloaded, idx, "Sun");
                    let props = read_unversioned_properties(
                        &reloaded.exports_data[idx],
                        &mut pos,
                        usmap,
                        "DirectionalLightComponent",
                    )
                    .expect("read Sun props");
                    assert_eq!(
                        props.get("bUsePrecomputedShadows"),
                        Some(&PropertyValue::Bool(true))
                    );
                    assert_eq!(
                        props.get("PrecomputedShadowsGlobal"),
                        Some(&PropertyValue::Float(1.0))
                    );
                    saw_sun = true;
                }
                "Captured Scene Sky Light" => {
                    assert_export_has_no_donor_baked_deps(
                        reloaded,
                        idx,
                        "Captured Scene Sky Light",
                    );
                    let props = read_unversioned_properties(
                        &reloaded.exports_data[idx],
                        &mut pos,
                        usmap,
                        "SkyLightComponent",
                    )
                    .expect("read Captured Scene Sky Light props");
                    assert_eq!(props.get("DMNumBrickLODs"), Some(&PropertyValue::Int32(3)));
                    saw_captured = true;
                }
                "Cubemap Sky Light" => {
                    assert_export_has_no_donor_baked_deps(reloaded, idx, "Cubemap Sky Light");
                    let props = read_unversioned_properties(
                        &reloaded.exports_data[idx],
                        &mut pos,
                        usmap,
                        "SkyLightComponent",
                    )
                    .expect("read Cubemap Sky Light props");
                    assert_eq!(props.get("DMNumBrickLODs"), Some(&PropertyValue::Int32(0)));
                    saw_cubemap = true;
                }
                "PostProcess" => {
                    let props = read_unversioned_properties(
                        &reloaded.exports_data[idx],
                        &mut pos,
                        usmap,
                        "PostProcessComponent",
                    )
                    .expect("read PostProcess props");
                    if let Some(PropertyValue::Struct {
                        fields: settings, ..
                    }) = props.get("Settings")
                    {
                        assert_eq!(
                            settings.get("AutoExposureBias"),
                            Some(&PropertyValue::Float(expected_auto_exposure_bias))
                        );
                        saw_pp = true;
                    }
                }
                _ => {}
            }
        }
        assert!(saw_sun && saw_captured && saw_cubemap && saw_pp);
    }

    #[test]
    fn dm_gi_end_to_end_bakes_emits_12_packages_and_wires_donor_umap() {
        use crate::dm_gi_bake::{
            DmBiome, DmBiomeLightingPreset, DmCanopyPrimitive, DmGiBakeConfig, DmGiBakeInput,
            DmHeightfieldView, bake_dm_gi,
        };
        use crate::pipeline_pkg::{DmGiEmitInput, emit_baked_dm_gi_packages};

        let (nx, ny, cell_m) = (101usize, 101usize, 10.0_f32);
        let (origin_x_m, origin_y_m) = (-500.0_f32, -500.0_f32);
        let mut heights_m = Vec::with_capacity(nx * ny);
        let mut albedo_rgb = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            let y = origin_y_m + iy as f32 * cell_m;
            for ix in 0..nx {
                let x = origin_x_m + ix as f32 * cell_m;
                let ridge = if x > 80.0 { (x - 80.0) * 0.22 } else { 0.0 };
                heights_m.push(ridge + (y * 0.015).sin() * 2.5);
                albedo_rgb.push(if y.abs() < 12.0 {
                    [0.14, 0.12, 0.09]
                } else {
                    [0.08, 0.12, 0.04]
                });
            }
        }
        let route_pts: Vec<[f32; 3]> = (-10..=10)
            .map(|i| [0.0, i as f32 * 8.0, (i as f32 * 0.12).sin() * 2.5])
            .collect();
        let canopy = [
            DmCanopyPrimitive {
                center_ue_m: [0.0, -10.0, 9.0],
                radius_m: 6.0,
                half_height_m: 5.5,
                opacity: 0.8,
                albedo_rgb: [0.045, 0.085, 0.025],
            },
            DmCanopyPrimitive {
                center_ue_m: [14.0, 20.0, 10.0],
                radius_m: 7.0,
                half_height_m: 6.0,
                opacity: 0.78,
                albedo_rgb: [0.045, 0.085, 0.025],
            },
        ];
        let preset = DmBiomeLightingPreset::for_biome(DmBiome::Temperate);
        assert!((preset.auto_exposure_bias - 1.05).abs() < 1e-5);
        let baked = bake_dm_gi(&DmGiBakeInput {
            heightfield: DmHeightfieldView {
                nx,
                ny,
                origin_x_m,
                origin_y_m,
                cell_size_m: cell_m,
                heights_m: &heights_m,
                albedo_rgb: Some(&albedo_rgb),
            },
            canopy: &canopy,
            route_points_ue_m: &route_pts,
            preset,
            config: DmGiBakeConfig {
                hemisphere_rays: 16,
                ground_rays: 4,
                lod0_radius_m: 28.0,
                lod1_radius_m: 140.0,
                max_total_bricks: 2_000,
                ..DmGiBakeConfig::default()
            },
        })
        .expect("bake_dm_gi should succeed");
        assert_eq!(baked.dm_num_brick_lods, 3);

        let stage_name = "WrcgDmGiE2eTest";
        let tmp = std::env::temp_dir().join("acr_builder_dmgi_e2e_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let content_root = tmp.join("acr/Content");
        let spec = emit_baked_dm_gi_packages(&DmGiEmitInput {
            content_root: &content_root,
            stage_name,
            baked: &baked,
            preset: &preset,
        })
        .expect("emit_baked_dm_gi_packages should write all 12 packages");
        let pkg_dir = content_root
            .join("Levels")
            .join(format!("{stage_name}BakedOcclusionTextures"));
        assert_emitted_dm_gi_packages(&pkg_dir, &baked);
        assert_umap_dm_gi_roundtrip(&tmp, &content_root, stage_name, &spec);
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }
}
