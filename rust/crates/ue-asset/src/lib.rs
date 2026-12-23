pub mod compat;
pub mod crowd_spatial;
pub mod datatable_asset;
pub mod material;
pub mod material_patch;
pub mod package;
pub mod pbr;
pub mod properties;
pub mod static_mesh;
pub mod svt;
pub mod texture2d;
pub mod umap;
pub mod usmap;

pub use compat::{CompatDatabase, SchemaChange};
pub use crowd_spatial::{CrowdCandidate, CrowdPerson, assign_crowd_spatial};
pub use datatable_asset::{DataTableAsset, DataTableRow};
pub use material::{MaterialCloneSpec, MaterialInstanceCloner, MaterialParamValue};
pub use material_patch::{MaterialPatchResult, patch_material_uexp};
pub use package::{
    DataResourceEntry, ExportEntry, FullExportEntry, FullImportEntry, ImportEntry,
    PackageFileSummary, UAssetHeader, UAssetPackage, ue_name_hashes, verify_package_identity,
};
pub use pbr::{
    AcrMasterMaterial, IorChannelLayout, MasterTextureParams, MaterialDomainHint,
    PbrMaterialBuilder, SurfaceCalibration, SurfaceClass, TextureAssetRef, WrcgMaterialHints,
    classify_wrcg_material, normalize_tangent_normal_buffer_rgba, normalize_tangent_normal_rg,
    transcode_ior_to_orm_rgba, transcode_ior_to_orm_rgba_with_layout,
};
pub use properties::{
    PropertyValue, TextHistory, UnversionedHeader, read_unversioned_properties,
    write_unversioned_properties,
};
pub use static_mesh::{
    BodySetupAggGeom, KBoxElem, KSphylElem, StaticMeshAsset, StaticMeshBounds, StaticMeshLod,
    StaticMeshLodBuilder, StaticMeshMaterialRef, StaticMeshSection, StaticMeshSectionFlags,
};
pub use svt::{
    BakedSvt, DEFAULT_RVT_TILE_COUNT, DEFAULT_SVT_STREAM_LOW_MIPS, RvtSvtMetadata, SvtBakeConfig,
    SvtBounds, TerrainTileAlbedo, bake_svt_albedo, build_bgra_mip_chain, composite_terrain_albedo,
    downsample_rgba_mip_2x, rgba_to_bgra,
};
pub use texture2d::{MipStorage, PixelFormat, Texture2DAsset, Texture2DBinary, Texture2DMip};
pub use umap::{HismActorSpec, StaticMeshActorSpec, UmapBuilder};
pub use usmap::{Usmap, UsmapEnum, UsmapPropType, UsmapProperty, UsmapSchema};
