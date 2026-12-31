pub mod atmosphere;
pub mod bakeddata;
pub mod cameras;
pub mod clearance;
pub mod crowd_07;
pub mod datatable;
pub mod deploy;
pub mod dm_gi_bake;
pub mod donors;
pub mod foliage_07;
pub mod hism;
pub mod maintenance;
pub mod pacenotes;
pub mod pipeline;
mod pipeline_07;
mod pipeline_pkg;
pub mod progress;
pub mod prop_cook;
pub mod road_bake;
pub mod spawn_anchors;
pub mod terrain;
pub mod visibility;

pub use atmosphere::{
    DEFAULT_BOX_TRANSITION_DISTANCE_CM, DEFAULT_BOX_TRANSITION_MULT_X, DEFAULT_FOG_DENSITY,
    DEFAULT_FOG_HEIGHT_FALLOFF, DEFAULT_REFLECTION_BOX_EXTENT_CM, DEFAULT_REFLECTION_SPACING_M,
    DEFAULT_VOLUMETRIC_FOG_DISTANCE_CM, DmSkyConfig, EnvLitEntityType, NightLampSpec,
    RoadReflectionCapture, StageAtmospherePlan, TunnelSegment, WeatherOcclusionVolumeSpec,
    build_dm_sky_config, build_stage_atmosphere_plan, generate_night_lamps,
    generate_road_reflection_captures, generate_weather_occlusion_volumes,
};
pub use bakeddata::{
    ACR07_CATALOG_LEN, ACR07_REGIONAL_MATERIALS, AcrRegion, AiSplineData, AiSplinePayloadData,
    BakedCollisionBuilder, BakedDataPackageHeader, BakedDataUexp, CollidersStride,
    DataLayerSplineIndicesEntry, DataLayerStridesEntry, GridData, GridElementData,
    GridElementHeightData, InterpolatingSplineData, MeshColliderData, MeshColliderTransform,
    PHYSICS_ORDER, RouteColorSample, SimpleBoxCollider, SimpleCapsuleCollider,
    SimpleColliderAggregatedData, SimpleSphereCollider, SplineBuildSpec, SplinePointData,
    VertexColorMaskConfig, acr07_phys_material_index, build_route_color_samples,
    catalog_package_path, classify_wall_material, compress_index_strides,
    compute_mesh_vertex_colors, dm_y_up_to_ue_z_up, inspect_baked_uasset, phys_material_index,
    phys_material_package_path, ue_z_up_to_dm_y_up, wrcg_surface_to_physmat,
    wrcg_surface_to_regional_physmat,
};
pub use cameras::{ReplayCamera, plan_replay_cameras};
pub use clearance::{ClearanceCandidate, ClearanceReport, evaluate_route_clearance};
pub use crowd_07::{
    ACR07_CROWD_SETUP_IDS, CrowdAmbientAudioObb, CrowdRegion, CrowdSpawnerActorSpec,
    CrowdSpectatorPlacement, CrowdTerrainGrid, CrowdTier, DEFAULT_CROWD_TEMP_THRESHOLD_C,
    MIN_CROWD_ROAD_CLEARANCE_M, StageCrowdPlan, plan_stage_crowds, plan_stage_crowds_with_fences,
};
pub use datatable::{
    BinaryMenuTables, BinaryStageMenuEntry, MENU_TABLE_STEMS, MenuTables, OwnershipLedger,
    TrackOwnership, merge_menu_tables, read_binary_menu_tables, register_stage_in_binary_menu,
    write_binary_menu_tables,
};
pub use deploy::{
    DeployBackupEntry, DeployJournal, DeployOptions, DeployReport, DeployStageSpec,
    MENU_PACKAGE_PREFIX, compute_next_deploy_priority, deploy_stage_and_menu,
    merge_binary_menu_tables,
};
pub use foliage_07::{
    FOLIAGE_CELL_SIZE_CM, FoliageInstance, GRASS_END_CULL_CM, GRASS_START_CULL_CM,
    GrassRenderFlags, InstancedFoliageCell, PcgGrassContainer, REPLACEABLE_MAX_SCALE,
    REPLACEABLE_ROADSIDE_DIST_CM, ReplaceableFoliageGroup, StageFoliagePlan,
    extract_tree_trunk_capsules, foliage_cell_coords, partition_stage_foliage,
};
pub use hism::{
    CLUSTER_NODE_BYTES, ClusterNode, HismBuildConfig, HismBuiltData, HismClusterBuilder,
    HismExtras, INSTANCE_MATRIX_BYTES, MeshBounds,
};
pub use maintenance::{
    MaintenanceReport, RepairJournal, check_installed, repair_installed, rollback_repair,
};
pub use pipeline::{
    CookedHismGroup, ExportOptions, ExportSummary, StageTimings, run_stage_export,
    run_stage_export_with_progress,
};
pub use progress::{ExportPhase, ExportProgressEvent};
pub use spawn_anchors::{
    LIMBO_PLANE_HALF_EXTENT_M, ResolvedStageAnchors, SERVICE_PARK_Z_CLEARANCE_M,
    START_END_Z_CLEARANCE_M, StageEndpoints, add_limbo_plane_collision, resolve_stage_anchors,
};
pub use terrain::{
    PrmJunctionConformer, RoadShoulderConformer, TerrainTile, bake_terrain_tiles,
    conform_terrain_to_roads, tone_snow_rgb,
};
pub use visibility::{PropVisibilityInput, compute_draw_distance_cm};
