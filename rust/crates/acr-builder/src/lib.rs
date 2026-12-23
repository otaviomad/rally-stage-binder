pub mod bakeddata;
pub mod cameras;
pub mod clearance;
pub mod datatable;
pub mod hism;
pub mod maintenance;
pub mod pipeline;
pub mod terrain;
pub mod visibility;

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
pub use datatable::{
    BinaryMenuTables, MENU_TABLE_STEMS, MenuTables, OwnershipLedger, TrackOwnership,
    merge_menu_tables, read_binary_menu_tables, write_binary_menu_tables,
};
pub use hism::{
    CLUSTER_NODE_BYTES, ClusterNode, HismBuildConfig, HismBuiltData, HismClusterBuilder,
    HismExtras, INSTANCE_MATRIX_BYTES, MeshBounds,
};
pub use maintenance::{
    MaintenanceReport, RepairJournal, check_installed, repair_installed, rollback_repair,
};
pub use pipeline::{CookedHismGroup, ExportOptions, ExportSummary, StageTimings, run_stage_export};
pub use terrain::{TerrainTile, bake_terrain_tiles, tone_road_rgb, tone_snow_rgb};
pub use visibility::{PropVisibilityInput, compute_draw_distance_cm};
