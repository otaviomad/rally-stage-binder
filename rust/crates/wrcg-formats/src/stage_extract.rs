//! Direct-from-PKG / `WrcgFs` stage extractor producing a pure-Rust [`StageSourceIr`]
//! with zero Python and zero intermediate `.npy`/`.npz` disk staging.

use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use glam::{DVec3, Mat4, Vec3};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use crate::gamefs::WrcgFs;
use crate::material::{WrcgMaterialClass, WrcgPbrMetadata};
use crate::p3d::{
    P3dLocalBox, P3dPhysShapeKind, P3dRenderSection, PmaMaterial, convex_vertices_aabb,
    extract_intact_local_boxes, is_broken_debris_name, read_p3d, read_pma, read_psi,
};
use crate::pkg::PkgCollection;
use crate::plm::{
    PlmNode, PlmScene, PlmSpline, PlmTerrainLayer, PlmVegetationType, STAGE_SELECTIVE_LOAD_BITS,
    read_plm, selective_load_mask_matches,
};
pub use crate::plm::{PlmWaterPlane, PlmWaterPlaneKind};
use crate::prm::{PrmFile, PrmMaterial, read_prm};
use crate::route::{RoutePoint, catmull_rom_resample, classify_lane_marker};
use crate::values::{is_unset_str, parse_semicolon_vec4, resolve_data_uri};
use regex::Regex;

/// Category of `.PRM` source directory inside `COMMON/LEVELS/<LEVEL>/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrmSourceKind {
    Road,
    Intersection,
    SplineSkinned,
}

/// Normal map encoding convention carried by a `.PMA` / `.PRM` material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum PmaNormalSpace {
    /// Standard tangent-space DirectX normal map.
    #[default]
    Tangent,
    /// Houdini full-sphere Voronoi billboard normal map (`Use BBNRM = 1`).
    BillboardSphere,
}

/// Owned semantic PBR material metadata extracted from a `.PMA` or `.PRM` asset.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedPbrMaterial {
    pub source_path: String,
    pub shader: String,
    pub class: WrcgMaterialClass,
    pub diffuse_map: Option<String>,
    pub normal_map: Option<String>,
    pub ior_map: Option<String>,
    pub emissive_map: Option<String>,
    /// Optional separate alpha cutout mask (`AlphaMap`, e.g. `*_LEAVES_ALPHA.PTX` on Houdini trees).
    pub alpha_map: Option<String>,
    pub tint_rgba: [f32; 4],
    pub uv_tiling: [f32; 4],
    pub alpha_tested: bool,
    pub two_sided: bool,
    /// True when `.PMA` enables alpha/custom hardware blending (`has_blend != 0`).
    pub has_blend: bool,
    /// Raw `.PMA` 5-byte blend state when `has_blend == true` (empty for `.PRM` / opaque `.PMA`).
    pub blend_bytes: Vec<u8>,
    /// Normal map convention (`BillboardSphere` when `.PMA` sets `Use BBNRM = 1`).
    pub normal_space: PmaNormalSpace,
}

impl ExtractedPbrMaterial {
    /// Returns `true` when this material uses Houdini full-sphere billboard normals (`Use BBNRM`).
    #[must_use]
    pub const fn use_bbnrm(&self) -> bool {
        matches!(self.normal_space, PmaNormalSpace::BillboardSphere)
    }

    fn from_meta(
        source_path: String,
        shader: String,
        meta: &WrcgPbrMetadata<'_>,
        alpha_map: Option<&str>,
    ) -> Self {
        Self {
            source_path,
            shader,
            class: meta.class,
            diffuse_map: meta.diffuse_map.map(str::to_string),
            normal_map: meta.normal_map.map(str::to_string),
            ior_map: meta.ior_map.map(str::to_string),
            emissive_map: meta.emissive_map.map(str::to_string),
            alpha_map: alpha_map.map(str::to_string),
            tint_rgba: meta.tint_rgba,
            uv_tiling: meta.uv_tiling,
            alpha_tested: meta.alpha_tested,
            two_sided: meta.two_sided,
            has_blend: false,
            blend_bytes: Vec::new(),
            normal_space: PmaNormalSpace::Tangent,
        }
    }

    /// Build owned PBR metadata from a parsed `.PMA` material.
    #[must_use]
    pub fn from_pma(source_path: String, pma: &PmaMaterial) -> Self {
        let meta = pma.pbr_metadata();
        let mut out = Self::from_meta(source_path, pma.effect.clone(), &meta, pma.alpha_map());
        out.has_blend = pma.has_blend;
        out.blend_bytes = if pma.has_blend {
            pma.blend_bytes.to_vec()
        } else {
            Vec::new()
        };
        out.normal_space = if pma.use_bbnrm() {
            PmaNormalSpace::BillboardSphere
        } else {
            PmaNormalSpace::Tangent
        };
        out
    }

    /// Build owned PBR metadata from a parsed `.PRM` `RMat` material.
    #[must_use]
    pub fn from_prm(source_path: String, prm_mat: &PrmMaterial) -> Self {
        let meta = prm_mat.pbr_metadata();
        Self::from_meta(source_path, prm_mat.shader.clone(), &meta, None)
    }
}

/// Extracted `.PRM` road, intersection, or spline-skinned mesh asset with render & `PhysX` payloads.
#[derive(Debug, Clone)]
pub struct ExtractedPrmAsset {
    pub virtual_path: String,
    pub kind: PrmSourceKind,
    /// Trailing `.<node_id>.PRM` node identifier when present in the filename.
    pub node_id: Option<u32>,
    pub materials: Vec<ExtractedPbrMaterial>,
    pub prm: PrmFile,
    /// Total `PhysX` triangle count across `prm.phys_meshes`.
    pub phys_triangle_count: usize,
    /// Deduplicated sorted uppercase `.PMC` surface tokens across `prm.phys_meshes`.
    pub surface_tokens: Vec<String>,
}

/// World-space primitive collider ready for ACR 0.7's `BakedSimpleCollisionData`
/// (tree trunks, poles, signs, and barriers).
#[derive(Debug, Clone)]
pub enum PropSimpleCollider {
    Box {
        world_transform: Mat4,
        half_extents: [f32; 3],
    },
    Capsule {
        world_transform: Mat4,
        half_height: f32,
        radius: f32,
    },
}

/// World-space exact triangle-mesh collision hull extracted from a prop's `PhAc` `PhysX` shapes.
#[derive(Debug, Clone)]
pub struct PropTriangleCollider {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// Deduplicated parsed prop asset (`.PSI` -> `.P3D` + per-node/per-slot `.PMA` PBR metadata).
#[derive(Debug, Clone)]
pub struct ExtractedPropAsset {
    pub psi_path: String,
    pub p3d_path: String,
    /// Slot-0 `.PSI` `node_name -> .PMA` bindings.
    pub psi_bindings: BTreeMap<String, String>,
    /// Ordered per-slot `.PSI` `node_name -> [slot0.PMA, slot1.PMA, ...]` bindings for multi-material
    /// props (such as national flags `FLAG_01_METAL_BE.PSI`).
    pub psi_bindings_by_slot: BTreeMap<String, Vec<String>>,
    pub materials_by_node: BTreeMap<String, ExtractedPbrMaterial>,
    /// All parsed `.PMA` materials keyed by normalized uppercase `.PMA` virtual path (covers every
    /// submesh material slot, not only slot 0).
    pub materials_by_pma: BTreeMap<String, ExtractedPbrMaterial>,
    pub mesh_bbox_min: Vec3,
    pub mesh_bbox_max: Vec3,
    pub mesh_count: usize,
    pub phys_shapes: Vec<crate::p3d::P3dPhysShape>,
}

impl ExtractedPropAsset {
    /// Extract intact non-`BREAK` model-local box primitives from this prop's `.P3D` `PhAc`
    /// shapes (`Box`, `Convex` AABB, `Capsule` bounding box), ready for UE 5.6 `FKBoxElem`s.
    #[must_use]
    pub fn intact_local_boxes(&self) -> Vec<P3dLocalBox> {
        extract_intact_local_boxes(&self.phys_shapes)
    }
}

/// Reflected `.PLM` rigid-body component family attached to a placed prop instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WrcgRigidBodyKind {
    /// `PlayAll::GameServices::RigidBody`.
    Standard,
    /// `WrcRigidBody` (rally dynamic/breakable props: haystacks, barriers, signs, balises).
    Wrc,
    /// `PlayAll::GameServices::BreakableRigidBody`.
    Breakable,
    /// `WrcBreakableRigidBody` (roadside sponsor banners).
    WrcBreakable,
}

impl WrcgRigidBodyKind {
    fn from_class_name(class_name: &str) -> Option<Self> {
        let leaf = class_name.rsplit("::").next().unwrap_or(class_name);
        match leaf {
            "RigidBody" => Some(Self::Standard),
            "WrcRigidBody" => Some(Self::Wrc),
            "BreakableRigidBody" => Some(Self::Breakable),
            "WrcBreakableRigidBody" => Some(Self::WrcBreakable),
            _ => None,
        }
    }

    fn priority(self) -> u8 {
        match self {
            Self::Standard => 0,
            Self::Wrc => 1,
            Self::Breakable => 2,
            Self::WrcBreakable => 3,
        }
    }
}

/// Physics metadata extracted from `.PLM` rigid-body components (`RigidBody`, `WrcRigidBody`,
/// `BreakableRigidBody`, `WrcBreakableRigidBody`) for a placed prop instance.
#[derive(Debug, Clone, PartialEq)]
pub struct PropPhysicsMeta {
    pub kind: WrcgRigidBodyKind,
    /// True when the prop moves or breaks in WRCG (`Type == "Dynamic"`, breakable rigid-body
    /// class, or `WrcRigidBody` with `Can Be Broken == "1"`).
    pub is_dynamic: bool,
    /// Raw authored `Type` string when present (e.g. `"Static"`, `"Dynamic"`, `"Kinematic"`).
    pub body_type: Option<String>,
    /// Authored mass in kilograms parsed from `"Mass"` when finite and positive.
    pub mass_kg: Option<f32>,
    /// True for breakable rigid-body classes or `WrcRigidBody` with `Can Be Broken == "1"`.
    pub is_breakable: bool,
    /// Normalized uppercase `.PMC` physics material path when authored.
    pub physics_material: Option<String>,
}

/// A single placed prop instance from the `.PLM` scene graph (either a dynamic node `Mesh` or
/// a baked `SoA` static `Mesh`) with world transform, PBR metadata, visibility distance, and colliders.
#[derive(Debug, Clone)]
pub struct PlacedPropInstance {
    pub node_id: u32,
    pub node_name: String,
    pub psi_path: String,
    pub p3d_path: Option<String>,
    pub world_transform: Mat4,
    pub materials: Vec<ExtractedPbrMaterial>,
    pub simple_colliders: Vec<PropSimpleCollider>,
    pub has_triangle_mesh_collider: bool,
    /// Optional `.PLM` `MaxVisibleDistance` in WRCG meters.
    pub max_visible_distance: Option<f32>,
    /// True when extracted from the trailing `.PLM` `SoA` baked static-instance section.
    pub is_static_baked: bool,
    /// Optional per-instance RGBA tint from `.PLM` `"Custom Vector4"` (e.g. orange/blue/yellow
    /// hospitality tents, red plastic barriers, green toilets, colored fence banners).
    pub custom_color: Option<[f32; 4]>,
    /// True when any material bound to this prop uses a WRCG water shader (`WrcgMaterialClass::Water`).
    pub is_water: bool,
}

/// Artist-placed light from `.PLM` (`OmniLight` or `SpotLight`) for ACR 0.7 night/dusk lighting.
#[derive(Debug, Clone)]
pub struct PlacedLightInstance {
    pub name: String,
    pub is_spot: bool,
    pub world_transform: Mat4,
    pub color_rgba: [f32; 4],
    pub intensity: f32,
    pub radius_m: f32,
    pub temperature_k: f32,
    pub use_temperature: bool,
    pub cast_shadows: bool,
    pub inner_cone_deg: f32,
    pub outer_cone_deg: f32,
}

/// Authoritative WRCG pacenote extracted from `.PLM` `WrcPaceNote` and projected onto `route_centerline`.
#[derive(Debug, Clone)]
pub struct WrcgPacenote {
    pub name: String,
    /// Arc-length distance along `route_centerline` in meters.
    pub s_m: f64,
    /// Lateral distance from `route_centerline` in meters.
    pub off_route_m: f64,
    pub world_pos: [f32; 3],
    pub rot_deg: [f32; 3],
    /// Parsed pacenote tokens (e.g. `["m30", "SQUARE_LEFT", "dont_cut", "_into", "SQUARE_LEFT"]`).
    pub tokens: Vec<String>,
    pub additional: Vec<String>,
    pub additional_dist_m: Vec<f32>,
    pub switch_dist_m: Vec<f32>,
    pub layer_index: i32,
    pub show_distances: bool,
}

/// Occluder / weather-blocking volume from `.PLM` (`OccluderComponent` / tunnel/bridge boxes).
#[derive(Debug, Clone)]
pub struct PlacedOccluderBox {
    pub name: String,
    pub world_transform: Mat4,
    pub half_extents_m: [f32; 3],
}

/// Extracted `.PLM` safety-net / spectator-tape cloth ribbon (`PlayAll::GameServices::Cloth` +
/// `PlayAll::GameServices::ClothTemplate`: `NetCloth`, `LargeNetCloth`, `TapeCloth`).
#[derive(Debug, Clone)]
pub struct ClothFenceIr {
    /// Parent spawner/group name (e.g. `"Spline_Spawner.4004512298"`).
    pub name: String,
    /// Cloth template kind from `ClothTemplate` (e.g. `"NetCloth"`, `"LargeNetCloth"`, `"TapeCloth"`).
    pub kind: String,
    /// Normalized uppercase `.PMA` virtual path (e.g. `"WIN32/GRAPH/RAILCLONE/NET_TAPE/PMA/DE_FENCE.PMA"`).
    pub material_pma: String,
    /// Parsed `.PMA` PBR metadata (including `diffuse_map`, `normal_map`, `uv_tiling` for atlas strips
    /// like `TAPE_STRIPED.PMA`, `tint_rgba`, `alpha_tested`, and `two_sided`).
    pub material: Option<ExtractedPbrMaterial>,
    /// Ordered bottom-edge anchor polyline vertices in WRCG world meters (Z-up, right-handed, `len >= 2`).
    /// Each vertical cloth panel rises from `p[2]` to `p[2] + height_m`.
    pub points_wrcg_m: Vec<[f32; 3]>,
    /// Vertical cloth ribbon height in meters (from `ClothTemplate` `"Size Y"`, e.g. `1.2` m for
    /// `NetCloth` / `LargeNetCloth`, `0.1` m for `TapeCloth`).
    pub height_m: f32,
    /// Single-panel span width in meters (from `ClothTemplate` `"Size X"`, e.g. `3.0` m or `5.5` m).
    pub panel_width_m: f32,
    /// Number of `.PLM` `Cloth` panels merged into this continuous ribbon polyline.
    pub panel_count: usize,
}

/// A WRCG `.PLM` spectator placement (artist-placed `Public*` / `Spectator*` node) or WRCG
/// table chair (`START_ZONE/CHAISE_*.PSI`) seat that ACR fills with its `Chair` add mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct WrcgSpectatorSpot {
    /// World-space WRCG position in meters (Z-up).
    pub position_m: Vec3,
    /// Original node yaw in degrees around +Z when the row carries a rotation.
    pub original_yaw_deg: Option<f32>,
    /// `true` for WRCG table chairs (`START_ZONE/CHAISE_*`), `false` for standing spectators.
    pub seated: bool,
    /// Parent group folder name (e.g. `Public_Man`, `Public_Woman`, `Static`, `CHAISE`).
    pub group: String,
    /// Source `.PLM` node name (e.g. `PublicVA_01`, `Spectator_3`, `Chair_01`).
    pub node_name: String,
}

/// A placed road or trackside decal from `.PLM` (`DecalComponent` in `SoA` or node table, or `WrcDecalPuddle`).
#[derive(Debug, Clone)]
pub struct PlacedDecalInstance {
    pub name: String,
    pub world_transform: Mat4,
    pub material: ExtractedPbrMaterial,
    pub opacity: f32,
    pub sort_priority: i32,
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
    pub tint_rgba: [f32; 4],
    pub max_visible_distance: Option<f32>,
    pub is_puddle: bool,
}

/// Semantic texture role for a referenced `.PTX` asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TextureRole {
    Diffuse,
    Normal,
    StructureIor,
    Emissive,
}

/// Start / end timing window metadata derived from the selected `.PLM` route spline.
#[derive(Debug, Clone)]
pub struct RouteWindowInfo {
    pub spline_name: String,
    pub closed: bool,
    pub control_point_count: usize,
    pub start_s_m: f64,
    pub end_s_m: f64,
    pub total_length_m: f64,
    pub start_marker: Option<String>,
    pub end_marker: Option<String>,
}

/// Complete, pure-Rust intermediate representation of a WRC Generations stage extracted
/// directly from `WrcgFs` / `.PKG` archives (zero Python, zero `.npy`/`.npz` staging).
#[derive(Debug, Clone)]
pub struct StageSourceIr {
    pub level: String,
    pub plm_path: String,
    pub plm_version: u32,
    pub plm_node_count: usize,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub route_info: RouteWindowInfo,
    pub route_centerline: Vec<RoutePoint>,
    pub prm_assets: Vec<ExtractedPrmAsset>,
    pub prop_catalog: BTreeMap<String, ExtractedPropAsset>,
    pub prop_instances: Vec<PlacedPropInstance>,
    /// Placed road/shoulder decals (`DecalComponent` from both `SoA` baked & node tables, plus `WrcDecalPuddle`).
    pub decals: Vec<PlacedDecalInstance>,
    /// `.PLM` `TerrainLayerComponent` descriptors mapping `.PWS` splat layer indices to `.PTX` maps.
    pub terrain_layers: Vec<PlmTerrainLayer>,
    /// `.PLM` `HeightmapComponent` `"Terrain tilling"` scalar (defaults to `6.0`).
    pub terrain_tiling: f32,
    /// `.PLM` `GenericInstanceComponent` species table mapping `.PWS` vegetation `type_index` -> species.
    pub vegetation_types: Vec<PlmVegetationType>,
    /// Map from `.PWS` vegetation `type_index` (`GenericInstanceComponent::Index`) to the
    /// normalized uppercase `.PSI`/`.P3D` virtual path carried by the sibling `Mesh` component.
    pub vegetation_asset_uris: BTreeMap<u8, String>,
    /// Artist-placed `.PLM` `OmniLight` and `SpotLight` instances.
    pub lights: Vec<PlacedLightInstance>,
    /// Authoritative `.PLM` `WrcPaceNote` entries projected onto `route_centerline` and sorted by `s_m`.
    pub pacenotes: Vec<WrcgPacenote>,
    /// `.PLM` `OccluderComponent` volumes (tunnels, covered structures, weather occlusion).
    pub occluders: Vec<PlacedOccluderBox>,
    /// `.PLM` `Cloth` / `ClothTemplate` spectator safety-net and striped-tape ribbons.
    pub cloth_fences: Vec<ClothFenceIr>,
    /// `.PLM` WRCG spectator graph nodes (`Public*` / `PublicVA*` / `PublicMA*` / `Spectator*`) and
    /// WRCG table chairs (`START_ZONE/CHAISE_*`) as world-space spectator spots.
    pub wrcg_spectators: Vec<WrcgSpectatorSpot>,
    /// Per-instance `.PLM` rigid-body metadata keyed by `(is_static_baked, node_id)`.
    pub prop_physics: BTreeMap<(bool, u32), PropPhysicsMeta>,
    /// Visible `.PLM` `OceanComponent` and `LakeComponent` planar water bodies.
    pub water_planes: Vec<PlmWaterPlane>,
    /// Deduplicated sorted `.PTX` virtual paths grouped by semantic role.
    pub textures_by_role: BTreeMap<TextureRole, Vec<String>>,
}

impl StageSourceIr {
    /// Look up the normalized uppercase `.PSI`/`.P3D` virtual path for a `.PWS` vegetation
    /// `type_index`, when authored on its `.PLM` `GenericInstanceComponent` node.
    #[must_use]
    pub fn vegetation_asset_uri_for(&self, type_index: u8) -> Option<&str> {
        self.vegetation_asset_uris
            .get(&type_index)
            .map(String::as_str)
    }

    /// Look up `.PLM` rigid-body metadata for a placed prop instance.
    #[must_use]
    pub fn prop_physics_for(&self, prop: &PlacedPropInstance) -> Option<&PropPhysicsMeta> {
        self.prop_physics.get(&(prop.is_static_baked, prop.node_id))
    }

    /// Return `true` when WRCG marks this placed prop instance as dynamic or breakable.
    #[must_use]
    pub fn is_prop_dynamic(&self, prop: &PlacedPropInstance) -> bool {
        self.prop_physics_for(prop).is_some_and(|m| m.is_dynamic)
    }

    /// Return the authored WRCG rigid-body mass in kilograms for `prop`, when present.
    #[must_use]
    pub fn prop_mass_kg(&self, prop: &PlacedPropInstance) -> Option<f32> {
        self.prop_physics_for(prop).and_then(|m| m.mass_kg)
    }

    /// Return intact non-`BREAK` model-local box primitives for `prop`'s `.P3D` `PhAc` shapes.
    #[must_use]
    pub fn intact_local_boxes_for(&self, prop: &PlacedPropInstance) -> Vec<P3dLocalBox> {
        self.prop_catalog
            .get(&prop.psi_path)
            .map_or_else(Vec::new, ExtractedPropAsset::intact_local_boxes)
    }
    /// Total `PhysX` collision triangles across all extracted `.PRM` road/intersection/skinned assets.
    #[must_use]
    pub fn total_phys_triangles(&self) -> usize {
        self.prm_assets.iter().map(|a| a.phys_triangle_count).sum()
    }

    /// Total world-space primitive colliders (boxes & capsules) across all placed prop instances.
    #[must_use]
    pub fn total_simple_colliders(&self) -> usize {
        self.prop_instances
            .iter()
            .map(|p| p.simple_colliders.len())
            .sum()
    }

    /// Resampled route centerline length in meters.
    #[must_use]
    pub fn route_length_m(&self) -> f64 {
        self.route_centerline.last().map_or(0.0, |p| p.s_m)
    }

    /// Count of extracted WRCG standing spectators (`Public*` / `Spectator*` `.PLM` nodes).
    #[must_use]
    pub fn standing_spectator_count(&self) -> usize {
        self.wrcg_spectators.iter().filter(|s| !s.seated).count()
    }

    /// Count of unique `.PTX` paths across all semantic roles.
    #[must_use]
    pub fn total_unique_textures(&self) -> usize {
        let mut uniq = BTreeSet::new();
        for paths in self.textures_by_role.values() {
            for p in paths {
                uniq.insert(p.as_str());
            }
        }
        uniq.len()
    }
}

/// Normalize any WRCG `.PTX` URI or virtual path (`DATA:/GRAPH/.../FOO.PTX`) into the canonical
/// uppercase virtual path (`WIN32/GRAPH/.../FOO.PTX`).
#[must_use]
pub fn normalize_ptx_virtual_path(raw: &str) -> String {
    resolve_data_uri(raw).to_ascii_uppercase()
}

/// Convert any WRCG `.PTX` URI or virtual path into the canonical cooked UE 5.6 `Texture2D`
/// object name (`T_<CLEAN_STEM>` for Diffuse/Normal/Emissive, or `T_<CLEAN_STEM>_L` for
/// `TextureRole::StructureIor` transcoded Linear ORM).
#[must_use]
pub fn cooked_texture_object_name(ptx_uri_or_path: &str, role: TextureRole) -> String {
    let norm = normalize_ptx_virtual_path(ptx_uri_or_path);
    let stem_raw = Path::new(&norm)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Texture");
    let clean_stem: String = stem_raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if role == TextureRole::StructureIor {
        format!("T_{clean_stem}_L")
    } else {
        format!("T_{clean_stem}")
    }
}

/// Resolve and load a `.PSI` or direct `.P3D` flora asset (plus bound `.PMA` PBR metadata,
/// bounding box, mesh count, and `PhAc` physics shapes) from `WrcgFs` / `.PKG`.
pub fn load_flora_p3d_asset(fs: &WrcgFs, uri: &str) -> Result<ExtractedPropAsset> {
    let pkgs = fs.open_pkg_collection().ok();
    load_flora_p3d_asset_with_pkg(fs, pkgs.as_ref(), uri)
}

/// Like [`load_flora_p3d_asset`], reusing an already-opened [`PkgCollection`].
pub fn load_flora_p3d_asset_with_pkg(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    uri: &str,
) -> Result<ExtractedPropAsset> {
    let norm = resolve_data_uri(uri.trim()).to_ascii_uppercase();
    if norm.is_empty() {
        bail!("Flora asset URI must not be empty");
    }
    let asset = load_prop_asset(fs, pkgs, &norm)
        .ok_or_else(|| anyhow::anyhow!("Failed to load flora asset '{norm}'"))?;
    if asset.mesh_count == 0 {
        bail!(
            "Flora asset '{norm}' resolved to '{}' with 0 readable P3D meshes",
            asset.p3d_path
        );
    }
    Ok(asset)
}

/// Load a prop asset's visible LOD0 `.P3D` render sections with node transforms baked into
/// model-local WRCG space and per-slot `.PMA` material paths bound from `.PSI`.
pub fn load_prop_lod0_render_sections(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    asset: &ExtractedPropAsset,
) -> Result<Vec<P3dRenderSection>> {
    load_prop_lod_render_sections(fs, pkgs, asset, 0)
}

/// Load a prop asset's visible `.P3D` render sections for a specific LOD level (`0` = full detail,
/// `1..=4` = `_LOD1.._LOD4`) with node transforms baked into model-local WRCG space and per-slot
/// `.PMA` material paths bound from `.PSI`.
pub fn load_prop_lod_render_sections(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    asset: &ExtractedPropAsset,
    lod_level: u8,
) -> Result<Vec<P3dRenderSection>> {
    let raw_p3d = fs
        .read_bytes_with_pkg(&asset.p3d_path, pkgs)
        .with_context(|| format!("Failed to read prop P3D '{}'", asset.p3d_path))?;
    let model = read_p3d(&raw_p3d)
        .with_context(|| format!("Failed to parse prop P3D '{}'", asset.p3d_path))?;
    Ok(model.extract_lod_render_sections(lod_level, &asset.psi_bindings_by_slot))
}

/// Extract world-space `PhysX` triangle-mesh collision hulls (`P3dPhysShapeKind::TriangleMesh`)
/// from an [`ExtractedPropAsset`] placed at `world_transform` (in WRCG meters).
#[must_use]
pub fn extract_prop_world_collision_meshes(
    asset: &ExtractedPropAsset,
    world_transform: Mat4,
) -> Vec<PropTriangleCollider> {
    let mut out = Vec::new();
    for shape in &asset.phys_shapes {
        if let P3dPhysShapeKind::TriangleMesh {
            positions,
            triangles,
            ..
        } = &shape.kind
        {
            if positions.is_empty() || triangles.is_empty() {
                continue;
            }
            let xf = world_transform * shape.local_matrix;
            let flip = xf.determinant() < 0.0;
            let world_positions: Vec<[f32; 3]> = positions
                .iter()
                .map(|&p| xf.transform_point3(Vec3::from_array(p)).to_array())
                .collect();
            let world_tris: Vec<[u32; 3]> = if flip {
                triangles.iter().map(|&[a, b, c]| [a, c, b]).collect()
            } else {
                triangles.clone()
            };
            out.push(PropTriangleCollider {
                positions: world_positions,
                triangles: world_tris,
            });
        }
    }
    out
}

/// Extract a complete [`StageSourceIr`] directly from `WrcgFs` (local `work/wrcg_fs/` cache
/// and/or WRC Generations `WIN32/PKG/CHUNK_*` archives).
///
/// Automatically filters node-based `.PLM` components and stage-specific `.PRM` assets using the
/// selected `*TrackSpline` node's `unk16` selective-load bitmask (`-1` / `0x0800_0000` flag-only
/// nodes stay included).
pub fn extract_stage_from_wrcg(
    fs: &WrcgFs,
    level: &str,
    spline_hint: Option<&str>,
) -> Result<StageSourceIr> {
    extract_stage_from_wrcg_with_stage_mask(fs, level, spline_hint, None)
}

/// Like [`extract_stage_from_wrcg`], with an optional explicit selective-load `stage_mask`
/// (`1 << SelectiveLoadId` from `RALLIES.CFG`).
///
/// - `None`: derives the active mask from the selected `*TrackSpline` node's `unk16`.
/// - `Some(u32::MAX)`: disables selective-load filtering and keeps all stage nodes.
/// - `Some(mask)`: filters node-based `.PLM` components and `.PRM` assets against `mask & 0x00FF_FFFF`.
pub fn extract_stage_from_wrcg_with_stage_mask(
    fs: &WrcgFs,
    level: &str,
    spline_hint: Option<&str>,
    stage_mask: Option<u32>,
) -> Result<StageSourceIr> {
    let level_upper = level.trim().to_ascii_uppercase();
    if level_upper.is_empty() {
        bail!("WRCG level name must not be empty");
    }

    let pkgs = fs.open_pkg_collection().ok();
    let plm_rel = format!("WIN32/LEVELS/{level_upper}/{level_upper}.PLM");
    let raw_plm = fs
        .read_bytes_with_pkg(&plm_rel, pkgs.as_ref())
        .with_context(|| format!("Failed to load PLM for level '{level_upper}'"))?;
    let scene = read_plm(&raw_plm).with_context(|| format!("Failed to parse PLM '{plm_rel}'"))?;

    let (route_info, route_centerline, spline_mask) =
        extract_route_centerline(&scene, spline_hint, stage_mask)?;
    let effective_mask = resolve_effective_stage_mask(stage_mask, spline_mask);
    let prm_assets = extract_level_prms(fs, pkgs.as_ref(), &level_upper, &scene, effective_mask)?;
    let (prop_catalog, prop_instances) = extract_placed_props_for_stage(
        fs,
        pkgs.as_ref(),
        &scene,
        effective_mask,
        Some(&route_info.spline_name),
    );
    let prop_physics = extract_prop_physics(&scene, effective_mask);
    let wrcg_spectators =
        extract_wrcg_spectators(&scene, &prop_instances, &level_upper, effective_mask);
    let decals = extract_placed_decals(fs, pkgs.as_ref(), &scene, effective_mask);
    let terrain_layers = scene.terrain_layers();
    let terrain_tiling = scene.terrain_tiling();
    let vegetation_types = scene.vegetation_types();
    let vegetation_asset_uris = scene.vegetation_asset_uris();
    let lights = extract_placed_lights(&scene, effective_mask);
    let pacenotes = extract_plm_pacenotes(&scene, &route_centerline, effective_mask);
    let occluders = extract_placed_occluders(&scene, effective_mask);
    let cloth_fences = extract_cloth_fences(fs, pkgs.as_ref(), &scene, effective_mask);
    let water_planes = scene.water_planes(effective_mask);
    let textures_by_role = collect_textures_by_role(&TextureCollectInput {
        raw_plm: &raw_plm,
        fs,
        pkgs: pkgs.as_ref(),
        prm_assets: &prm_assets,
        prop_catalog: &prop_catalog,
        decals: &decals,
        cloth_fences: &cloth_fences,
        terrain_layers: &terrain_layers,
    });

    Ok(StageSourceIr {
        level: level_upper,
        plm_path: plm_rel,
        plm_version: scene.version,
        plm_node_count: scene.nodes.len(),
        bounds_min: scene.bounds_min,
        bounds_max: scene.bounds_max,
        route_info,
        route_centerline,
        prm_assets,
        prop_catalog,
        prop_instances,
        decals,
        terrain_layers,
        terrain_tiling,
        vegetation_types,
        vegetation_asset_uris,
        lights,
        pacenotes,
        occluders,
        cloth_fences,
        wrcg_spectators,
        prop_physics,
        water_planes,
        textures_by_role,
    })
}

fn resolve_effective_stage_mask(explicit: Option<u32>, spline_mask: Option<u32>) -> Option<u32> {
    match explicit {
        Some(u32::MAX) => None,
        Some(mask) => {
            let bits = mask & STAGE_SELECTIVE_LOAD_BITS;
            (bits != 0).then_some(bits).or(spline_mask)
        }
        None => spline_mask,
    }
}

fn extract_route_centerline(
    scene: &PlmScene,
    spline_hint: Option<&str>,
    stage_mask: Option<u32>,
) -> Result<(RouteWindowInfo, Vec<RoutePoint>, Option<u32>)> {
    let candidates = collect_route_spline_candidates(scene);
    if candidates.is_empty() {
        bail!("No route spline found in .PLM scene");
    }

    let explicit_mask = stage_mask
        .filter(|&m| m != u32::MAX)
        .map(|m| m & STAGE_SELECTIVE_LOAD_BITS)
        .filter(|&m| m != 0);
    let selected = select_route_spline(scene, &candidates, spline_hint, explicit_mask)?;
    let spline_mask = scene.stage_mask_for_node(selected.node_id);
    let control: Vec<DVec3> = selected
        .control_points
        .iter()
        .map(|p| DVec3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z)))
        .collect();
    let knots = catmull_rom_knot_arc_lengths(&control, selected.closed);
    let total_s = knots.last().copied().unwrap_or(0.0);

    let (start_s_m, end_s_m, start_marker, end_marker) =
        resolve_timing_window(scene, selected, &knots, total_s);
    let centerline = catmull_rom_resample(&control, selected.closed, start_s_m, end_s_m, 1.0);
    let total_length_m = centerline.last().map_or(0.0, |p| p.s_m);

    let info = RouteWindowInfo {
        spline_name: selected.name.clone(),
        closed: selected.closed,
        control_point_count: selected.control_points.len(),
        start_s_m,
        end_s_m,
        total_length_m,
        start_marker,
        end_marker,
    };
    Ok((info, centerline, spline_mask))
}

fn collect_route_spline_candidates(scene: &PlmScene) -> Vec<PlmSpline> {
    let mut track_splines = Vec::new();
    for (idx, node) in scene.nodes.iter().enumerate() {
        let is_track = scene
            .components_for_node(node.node_id)
            .iter()
            .any(|c| c.class_name.contains("TrackSpline"))
            || node.name.to_ascii_uppercase().contains("TRACKSPLINE");
        if is_track
            && let Some(sp) = scene.extract_spline(idx)
            && sp.control_points.len() >= 2
        {
            track_splines.push(sp);
        }
    }
    if !track_splines.is_empty() {
        return track_splines;
    }
    scene
        .splines()
        .into_iter()
        .filter(|s| s.control_points.len() >= 2)
        .collect()
}

fn is_forward_stage_token(tok_up: &str) -> bool {
    (tok_up.starts_with("SS") || tok_up.starts_with("ES"))
        && tok_up.len() > 2
        && tok_up[2..].bytes().all(|b| b.is_ascii_digit())
}

fn match_spline_by_hint<'a>(pool: &[&'a PlmSpline], hint: &str) -> Option<&'a PlmSpline> {
    if let Some(&exact) = pool.iter().find(|s| s.name.eq_ignore_ascii_case(hint)) {
        return Some(exact);
    }
    let hint_up = hint.to_ascii_uppercase();
    // Prefer an exact `_`-delimited stage token match so `"SS1"` selects `SS1_TrackSpline`
    // rather than `SS1R_TrackSpline` when both exist in the same `.PLM`.
    if let Some(&tok) = pool
        .iter()
        .filter(|s| s.name.to_ascii_uppercase().split('_').any(|t| t == hint_up))
        .max_by(|a, b| spline_polyline_len(a).total_cmp(&spline_polyline_len(b)))
    {
        return Some(tok);
    }
    let forward = is_forward_stage_token(&hint_up);
    let rev_tok = format!("{hint_up}R");
    if let Some(&sub) = pool
        .iter()
        .filter(|s| {
            let name_up = s.name.to_ascii_uppercase();
            name_up.contains(&hint_up) && (!forward || !name_up.split('_').any(|t| t == rev_tok))
        })
        .max_by(|a, b| spline_polyline_len(a).total_cmp(&spline_polyline_len(b)))
    {
        return Some(sub);
    }
    // On `GB_WALESGB`, `DE_DEUTSCHLAND`, and `IT_ITALIASARDEGNA`, forward `ES1` uses the bare
    // `ES_TrackSpline` name while reverse uses `ES1R_TrackSpline`.
    if hint_up == "ES1"
        && let Some(&bare) = pool
            .iter()
            .filter(|s| s.name.to_ascii_uppercase().split('_').any(|t| t == "ES"))
            .max_by(|a, b| spline_polyline_len(a).total_cmp(&spline_polyline_len(b)))
    {
        return Some(bare);
    }
    // On Super Special Stages (`SSS_*`), inventory discovery supplies `"SSS"` / `"SSSR"` while
    // the `.PLM` names its spline `SS1_TrackSpline` / `ES1_TrackSpline` (or reverse `*R`), or
    // contains a single `TrackSpline`.
    if matches!(hint_up.as_str(), "SSS" | "SSSR") {
        let aliases: &[&str] = if hint_up == "SSSR" {
            &["SS1R", "ES1R"]
        } else {
            &["SS1", "ES1"]
        };
        for alias in aliases {
            if let Some(&sp) = pool
                .iter()
                .filter(|s| s.name.to_ascii_uppercase().split('_').any(|t| t == *alias))
                .max_by(|a, b| spline_polyline_len(a).total_cmp(&spline_polyline_len(b)))
            {
                return Some(sp);
            }
        }
        if pool.len() == 1 {
            return Some(pool[0]);
        }
    }
    None
}

fn select_route_spline<'a>(
    scene: &PlmScene,
    candidates: &'a [PlmSpline],
    spline_hint: Option<&str>,
    explicit_mask: Option<u32>,
) -> Result<&'a PlmSpline> {
    let mask_pool: Vec<&'a PlmSpline> = if let Some(mask) = explicit_mask {
        let matched: Vec<&'a PlmSpline> = candidates
            .iter()
            .filter(|s| {
                scene
                    .stage_mask_for_node(s.node_id)
                    .is_some_and(|bits| (bits & mask) != 0)
            })
            .collect();
        if matched.is_empty() {
            candidates.iter().collect()
        } else {
            matched
        }
    } else {
        candidates.iter().collect()
    };

    if let Some(hint) = spline_hint.map(str::trim).filter(|s| !s.is_empty()) {
        let exact_mask_narrowed = explicit_mask.is_some() && mask_pool.len() < candidates.len();
        if let Some(sp) = match_spline_by_hint(&mask_pool, hint) {
            return Ok(sp);
        }
        if exact_mask_narrowed
            && let Some(sp) = mask_pool
                .iter()
                .copied()
                .max_by(|a, b| spline_polyline_len(a).total_cmp(&spline_polyline_len(b)))
        {
            return Ok(sp);
        }
        if mask_pool.len() < candidates.len() {
            let all: Vec<&'a PlmSpline> = candidates.iter().collect();
            if let Some(sp) = match_spline_by_hint(&all, hint) {
                return Ok(sp);
            }
        }
        bail!("Spline hint '{hint}' did not match any .PLM TrackSpline");
    }

    mask_pool
        .into_iter()
        .max_by(|a, b| spline_polyline_len(a).total_cmp(&spline_polyline_len(b)))
        .ok_or_else(|| anyhow::anyhow!("No valid route spline candidate"))
}

fn spline_polyline_len(spline: &PlmSpline) -> f64 {
    spline
        .control_points
        .windows(2)
        .map(|w| f64::from(w[0].distance(w[1])))
        .sum()
}

fn catmull_rom_knot_arc_lengths(control: &[DVec3], closed: bool) -> Vec<f64> {
    const SUB: usize = 16;
    if control.is_empty() {
        return Vec::new();
    }
    if control.len() == 1 {
        return vec![0.0];
    }
    let seg_count = if closed {
        control.len()
    } else {
        control.len() - 1
    };
    let get = |i: isize| -> DVec3 {
        let n = control.len() as isize;
        if closed {
            control[i.rem_euclid(n) as usize]
        } else {
            control[i.clamp(0, n - 1) as usize]
        }
    };

    let mut knots = Vec::with_capacity(control.len() + usize::from(closed));
    let mut cum_s = 0.0f64;
    let mut prev = control[0];
    knots.push(0.0);

    for seg in 0..seg_count {
        let p0 = get(seg as isize - 1);
        let p1 = get(seg as isize);
        let p2 = get(seg as isize + 1);
        let p3 = get(seg as isize + 2);
        for k in 1..=SUB {
            let t = k as f64 / SUB as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            let pos = 0.5
                * ((2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
            cum_s += pos.distance(prev);
            prev = pos;
        }
        knots.push(cum_s);
    }
    knots
}

fn resolve_timing_window(
    scene: &PlmScene,
    spline: &PlmSpline,
    knots: &[f64],
    total_s: f64,
) -> (f64, f64, Option<String>, Option<String>) {
    if spline.closed {
        return (0.0, total_s, None, None);
    }
    let children = scene.children_of(spline.node_index);
    if children.len() != spline.control_points.len() {
        return (0.0, total_s, None, None);
    }

    let mut first_start: Option<(usize, String)> = None;
    let mut last_end: Option<(usize, String)> = None;
    for (idx, child) in children.iter().enumerate() {
        if let Some((_, is_start)) = classify_lane_marker(&child.name) {
            if is_start && first_start.is_none() {
                first_start = Some((idx, child.name.clone()));
            } else if !is_start {
                last_end = Some((idx, child.name.clone()));
            }
        }
    }

    if let (Some((si, s_name)), Some((ei, e_name))) = (first_start, last_end)
        && si < ei
        && ei < knots.len()
    {
        return (knots[si], knots[ei], Some(s_name), Some(e_name));
    }
    (0.0, total_s, None, None)
}

fn extract_level_prms(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    level_upper: &str,
    scene: &PlmScene,
    stage_mask: Option<u32>,
) -> Result<Vec<ExtractedPrmAsset>> {
    const STEP_DIRS: [(&str, PrmSourceKind); 3] = [
        ("ROADBUILDSTEP", PrmSourceKind::Road),
        ("INTERSECTIONBUILDSTEP", PrmSourceKind::Intersection),
        ("SPLINEMESHSKINNERBUILDSTEP", PrmSourceKind::SplineSkinned),
    ];

    let mut targets: Vec<(String, PrmSourceKind)> = Vec::new();
    let mut seen = BTreeSet::new();

    for (subdir, kind) in STEP_DIRS {
        let prefix = format!("COMMON/LEVELS/{level_upper}/{subdir}/");
        for path in list_virtual_files(fs, pkgs, &prefix, "prm") {
            if let Some(node_id) = parse_trailing_node_id(&path)
                && let Some(node) = scene.node_by_id(node_id)
                && !selective_load_mask_matches(node.unk16, stage_mask)
            {
                continue;
            }
            let key = path.to_ascii_uppercase();
            if seen.insert(key) {
                targets.push((path, kind));
            }
        }
    }
    targets.sort_by(|a, b| a.0.cmp(&b.0));

    let parsed: Vec<Result<ExtractedPrmAsset>> = targets
        .par_iter()
        .map(|(vpath, kind)| load_single_prm(fs, pkgs, vpath, *kind))
        .collect();

    let mut out = Vec::with_capacity(parsed.len());
    for item in parsed {
        out.push(item?);
    }
    // Place each PRM in world space using its owning PLM node's world matrix (the PRM's
    // section transforms and PhysX mesh vertices are node-local). Most road nodes sit at the
    // origin, but translated nodes (e.g. Panzerplatte `Road_10`) must be composed into BOTH
    // visual `sections` and `phys_meshes` so rendered meshes, baked collision, terrain conform,
    // and vegetation road-clearance masks all agree with game data.
    for asset in &mut out {
        let Some(node_id) = asset.node_id else {
            continue;
        };
        let Some(node) = scene.node_by_id(node_id) else {
            continue;
        };
        let world = scene.node_world_matrix(node.index);
        apply_world_transform_to_prm(asset, world);
    }
    Ok(out)
}

fn apply_world_transform_to_prm(asset: &mut ExtractedPrmAsset, world: Mat4) {
    if world == Mat4::IDENTITY {
        return;
    }
    for sec in &mut asset.prm.sections {
        sec.transform = world * sec.transform;
    }
    let flip_winding = world.determinant() < 0.0;
    for pm in &mut asset.prm.phys_meshes {
        for pos in &mut pm.positions {
            *pos = world.transform_point3(Vec3::from_array(*pos)).to_array();
        }
        if flip_winding {
            for tri in &mut pm.triangles {
                tri.swap(1, 2);
            }
        }
    }
}

fn load_single_prm(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    vpath: &str,
    kind: PrmSourceKind,
) -> Result<ExtractedPrmAsset> {
    let raw = fs
        .read_bytes_with_pkg(vpath, pkgs)
        .with_context(|| format!("Failed to read PRM '{vpath}'"))?;
    let prm = read_prm(&raw).with_context(|| format!("Failed to parse PRM '{vpath}'"))?;
    let materials = prm
        .materials
        .iter()
        .map(|m| resolve_prm_material(fs, pkgs, vpath, m))
        .collect();
    let phys_triangle_count: usize = prm.phys_meshes.iter().map(|pm| pm.triangles.len()).sum();
    let surface_tokens: Vec<String> = prm
        .phys_meshes
        .iter()
        .flat_map(crate::prm::PrmPhysMesh::surface_tokens)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    Ok(ExtractedPrmAsset {
        virtual_path: vpath.to_string(),
        kind,
        node_id: parse_trailing_node_id(vpath),
        materials,
        prm,
        phys_triangle_count,
        surface_tokens,
    })
}

/// Resolve a `.PRM` `RMat` entry; `SPLINEMESHSKINNERBUILDSTEP` materials store `n_props = 0`
/// and place an external `.PMA` URI inside `shader`, which must be read and parsed directly.
fn resolve_prm_material(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    prm_vpath: &str,
    mat: &PrmMaterial,
) -> ExtractedPbrMaterial {
    if mat.properties.is_empty() && !mat.shader.trim().is_empty() {
        let resolved = resolve_data_uri(&mat.shader).to_ascii_uppercase();
        if Path::new(&resolved)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("pma"))
            && let Ok(pma_raw) = fs.read_bytes_with_pkg(&resolved, pkgs)
            && let Ok(pma) = read_pma(&pma_raw)
        {
            return ExtractedPbrMaterial::from_pma(resolved, &pma);
        }
    }
    ExtractedPbrMaterial::from_prm(prm_vpath.to_string(), mat)
}

fn list_virtual_files(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    prefix: &str,
    ext: &str,
) -> Vec<String> {
    let mut out = BTreeSet::new();
    let rel_dir = prefix.trim_end_matches('/');

    for root in [&fs.cache_root, &fs.install_root] {
        let dir = root.join(rel_dir);
        collect_local_dir_files(&dir, rel_dir, ext, &mut out);
    }

    if let Some(collection) = pkgs {
        for entry_path in collection.paths_with_prefix(prefix) {
            if entry_path
                .rsplit('.')
                .next()
                .is_some_and(|e| e.eq_ignore_ascii_case(ext))
            {
                out.insert(entry_path);
            }
        }
    }

    out.into_iter().collect()
}

fn collect_local_dir_files(dir: &Path, rel_prefix: &str, ext: &str, out: &mut BTreeSet<String>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(ext))
            && let Some(fname) = path.file_name().and_then(|n| n.to_str())
        {
            out.insert(format!("{rel_prefix}/{fname}").to_ascii_uppercase());
        }
    }
}

fn parse_trailing_node_id(path: &str) -> Option<u32> {
    let file = path.rsplit(['/', '\\']).next()?;
    let stem = file
        .strip_suffix(".PRM")
        .or_else(|| file.strip_suffix(".prm"))?;
    let (_, digits) = stem.rsplit_once('.')?;
    digits.parse::<u32>().ok()
}

struct RawPropPlacement {
    node_id: u32,
    node_name: String,
    psi_path: String,
    world_transform: Mat4,
    max_visible_distance: Option<f32>,
    is_static_baked: bool,
    custom_color: Option<[f32; 4]>,
}

/// High flag bit marking night-lighting-only `.PLM` scene nodes (no lower stage bits).
const NIGHT_LIGHTING_ONLY_MASK: u32 = 0x0800_0000;

/// True when a daytime `.PLM` `Mesh` node belongs to night-only lighting (`unk16 == 0x0800_0000`
/// either referencing a portable `CONSTRUCTION_LIGHT` fixture or nested under a `NightLighting`
/// ancestor group). Combined stage-bit masks like `0x0800_00c3` and non-night shared nodes stay.
fn is_night_only_mesh_node(scene: &PlmScene, node: &PlmNode, norm_uri: &str) -> bool {
    if (node.unk16 as u32) != NIGHT_LIGHTING_ONLY_MASK {
        return false;
    }
    if norm_uri.contains("CONSTRUCTION_LIGHT") {
        return true;
    }
    let mut cur = node.parent_index;
    let mut steps = 0usize;
    while let Some(pi) = cur {
        let Some(parent) = scene.nodes.get(pi) else {
            break;
        };
        let lower = parent.name.to_ascii_lowercase();
        if lower.contains("nightlighting")
            || lower.contains("night_lighting")
            || lower.contains("light_night")
        {
            return true;
        }
        cur = parent.parent_index;
        steps += 1;
        if steps > 64 {
            break;
        }
    }
    false
}

/// True when a `Mesh` node references a world-origin-anchored horizon backdrop
/// (`FAR_MESH` / `FAR_MOUNTAIN`, e.g. `FI2_FINLAND_FAR_MESH.PSI`, `HR_CROATIA_FAR_MESH.PSI`)
/// placed at `(0, 0, 0)` by design rather than being an unplaced template pool.
fn is_world_origin_far_backdrop(node_name: &str, norm_uri: &str) -> bool {
    if norm_uri.contains("FAR_MESH") || norm_uri.contains("FAR_MOUNTAIN") {
        return true;
    }
    let name_upper = node_name.to_ascii_uppercase();
    name_upper.contains("FAR_MESH") || name_upper.contains("FAR_MOUNTAIN")
}

fn is_stage_prefix_token(tok_up: &str) -> bool {
    let base = tok_up.strip_suffix('R').unwrap_or(tok_up);
    if matches!(base, "ES" | "SSS") {
        return true;
    }
    (base.starts_with("SS") || base.starts_with("ES"))
        && base.len() > 2
        && base[2..].bytes().all(|b| b.is_ascii_digit())
}

fn normalize_stage_prefix_token(tok: &str) -> String {
    let up = tok.trim().to_ascii_uppercase();
    if up == "ES" {
        "ES1".to_string()
    } else if up == "ESR" {
        "ES1R".to_string()
    } else {
        up
    }
}

fn extract_active_stage_token(spline_name: &str) -> Option<String> {
    spline_name
        .split('_')
        .map(normalize_stage_prefix_token)
        .find(|tok| is_stage_prefix_token(tok))
}

/// True when a stage-prefixed marketing arch node (e.g. `ES1_Arch_Marketing_Wolf`,
/// `SS1R_Arch_Marketing_Wolf`, `SS2R_Arch_Marketing_Wolf`) belongs to a sibling stage variant
/// rather than the active route spline (e.g. `SS2_TrackSpline`).
fn is_inactive_stage_prefixed_marketing_arch(
    node_name: &str,
    norm_uri: &str,
    active_stage_token: Option<&str>,
) -> bool {
    let Some(active) = active_stage_token else {
        return false;
    };
    let name_up = node_name.to_ascii_uppercase();
    let Some(prefix) = name_up.split('_').next() else {
        return false;
    };
    let norm_prefix = normalize_stage_prefix_token(prefix);
    if !is_stage_prefix_token(&norm_prefix) || norm_prefix == active {
        return false;
    }
    name_up.contains("ARCH") || norm_uri.contains("ARCH_MARKETING")
}

fn collect_scene_mesh_placements(
    scene: &PlmScene,
    stage_mask: Option<u32>,
    active_stage_token: Option<&str>,
    placements: &mut Vec<RawPropPlacement>,
) {
    // 1a. Scene-node `Mesh` components (dynamic/breakable props, signs, flags, arches).
    for comp in &scene.components {
        if !comp.class_name.ends_with("::Mesh") && comp.class_name != "Mesh" {
            continue;
        }
        if comp.fields.get("Visible").is_some_and(|v| v.trim() == "0") {
            continue;
        }
        let Some(raw_uri) = mesh_resource_uri(&comp.fields) else {
            continue;
        };
        let Some(node) = scene.node_by_id(comp.node_id) else {
            continue;
        };
        if !selective_load_mask_matches(node.unk16, stage_mask) {
            continue;
        }
        let norm_uri = resolve_data_uri(raw_uri).to_ascii_uppercase();
        if is_night_only_mesh_node(scene, node, &norm_uri)
            || is_inactive_stage_prefixed_marketing_arch(&node.name, &norm_uri, active_stage_token)
        {
            continue;
        }
        let world_transform = scene.node_world_matrix(node.index);
        if world_transform.w_axis.truncate().length() < 1e-2
            && !is_world_origin_far_backdrop(&node.name, &norm_uri)
        {
            continue;
        }
        placements.push(RawPropPlacement {
            node_id: comp.node_id,
            node_name: node.name.clone(),
            psi_path: norm_uri,
            world_transform,
            max_visible_distance: parse_opt_positive_f32(comp.fields.get("MaxVisibleDistance")),
            is_static_baked: false,
            custom_color: parse_custom_vector4_tint(comp.fields.get("Custom Vector4")),
        });
    }
}

#[cfg(test)]
fn extract_placed_props(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    scene: &PlmScene,
    stage_mask: Option<u32>,
) -> (
    BTreeMap<String, ExtractedPropAsset>,
    Vec<PlacedPropInstance>,
) {
    extract_placed_props_for_stage(fs, pkgs, scene, stage_mask, None)
}

fn extract_placed_props_for_stage(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    scene: &PlmScene,
    stage_mask: Option<u32>,
    spline_name: Option<&str>,
) -> (
    BTreeMap<String, ExtractedPropAsset>,
    Vec<PlacedPropInstance>,
) {
    let active_stage_token = spline_name.and_then(extract_active_stage_token);
    let mut placements: Vec<RawPropPlacement> = Vec::new();
    collect_scene_mesh_placements(
        scene,
        stage_mask,
        active_stage_token.as_deref(),
        &mut placements,
    );

    // 1b. Trailing SoA baked static `Mesh` components (arches, tents, stone walls, boulders, fences).
    for comp in &scene.static_components {
        if !comp.class_name.ends_with("::Mesh") && comp.class_name != "Mesh" {
            continue;
        }
        if comp.fields.get("Visible").is_some_and(|v| v.trim() == "0") {
            continue;
        }
        let Some(raw_uri) = mesh_resource_uri(&comp.fields) else {
            continue;
        };
        let Some(inst) = scene.static_instances.get(comp.instance_index) else {
            continue;
        };
        if !selective_load_mask_matches(inst.selective_load_mask, stage_mask) {
            continue;
        }
        let norm_uri = resolve_data_uri(raw_uri).to_ascii_uppercase();
        if is_inactive_stage_prefixed_marketing_arch(
            &inst.name,
            &norm_uri,
            active_stage_token.as_deref(),
        ) {
            continue;
        }
        placements.push(RawPropPlacement {
            node_id: 0x8000_0000 | (inst.index as u32),
            node_name: inst.name.clone(),
            psi_path: norm_uri,
            world_transform: inst.world_transform,
            max_visible_distance: parse_opt_positive_f32(comp.fields.get("MaxVisibleDistance")),
            is_static_baked: true,
            custom_color: parse_custom_vector4_tint(comp.fields.get("Custom Vector4")),
        });
    }

    deduplicate_utility_poles(&mut placements);

    // 1c. Parked vehicles placed as `PublicComponent` nodes referencing a `MeshType == "0"`
    // car `PublicGraphicBankComponent` (e.g. `"Car 18"`).
    extract_public_parked_vehicles(fs, pkgs, scene, stage_mask, &mut placements);

    let unique_uris: BTreeSet<String> = placements.iter().map(|p| p.psi_path.clone()).collect();

    // 2. Parse each unique prop asset (.PSI -> .P3D + .PMA) once in parallel.
    let uri_list: Vec<String> = unique_uris.into_iter().collect();
    let loaded: Vec<(String, ExtractedPropAsset)> = uri_list
        .par_iter()
        .filter_map(|uri| load_prop_asset(fs, pkgs, uri).map(|a| (uri.clone(), a)))
        .collect();
    let catalog: BTreeMap<String, ExtractedPropAsset> = loaded.into_iter().collect();

    // 3. Build placed prop instances with world transforms, PBR metadata, and world-space colliders.
    let mut instances = Vec::with_capacity(placements.len());
    for p in placements {
        let (p3d_path, materials, simple_colliders, has_triangle_mesh_collider, is_water) =
            if let Some(asset) = catalog.get(&p.psi_path) {
                let (simples, has_tri) = build_instance_colliders(asset, p.world_transform);
                let mats: Vec<ExtractedPbrMaterial> =
                    asset.materials_by_pma.values().cloned().collect();
                let water = mats.iter().any(|m| m.class == WrcgMaterialClass::Water);
                (Some(asset.p3d_path.clone()), mats, simples, has_tri, water)
            } else {
                (None, Vec::new(), Vec::new(), false, false)
            };

        instances.push(PlacedPropInstance {
            node_id: p.node_id,
            node_name: p.node_name,
            psi_path: p.psi_path,
            p3d_path,
            world_transform: p.world_transform,
            materials,
            simple_colliders,
            has_triangle_mesh_collider,
            max_visible_distance: p.max_visible_distance,
            is_static_baked: p.is_static_baked,
            custom_color: p.custom_color,
            is_water,
        });
    }

    (catalog, instances)
}

/// Grounded passenger-car `.PSI` assets (`z_min` in `[-0.01, +0.06] m`, length along local `+Y`,
/// width along local `+X`) selected for `PublicComponent` `"Car 18"` parked vehicles.
/// Excludes `CRUISER.PSI` (`z_min = -0.90`), `PRIUS_01.PSI` (`z_min = +0.20`), `CAR_02.PSI`
/// (`2.91 m` miniature, `z_min = +0.16`), trucks, buses, pickups, and aircraft.
const SUMMER_PARKED_CAR_PSIS: &[&str] = &[
    "WIN32/GRAPH/PROPS/VEHICLES/CAR/CAR_01.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/CAR/CAR_03.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/CAR/CAR_04.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/CAR/CADILLAC.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/CMN_CAR_01.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/CMN_CAR_01_BLUE.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/CMN_CAR_02.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/CMN_CAR_02_DARK.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/CMN_CAR_03.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/CMN_CAR_03_GREY.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/CMN_CAR_04.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/MONOSPACE_01.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/MONOSPACE_01_BLACK.PSI",
];

const SNOW_PARKED_CAR_PSIS: &[&str] = &[
    "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/CAR_01_SNOW.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/CAR_02_SNOW.PSI",
    "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/CAR_03_SNOW.PSI",
];

fn car_public_graphic_bank_ids(scene: &PlmScene) -> BTreeSet<u32> {
    scene
        .components
        .iter()
        .filter(|comp| comp.class_name.ends_with("::PublicGraphicBankComponent"))
        .filter(|comp| {
            if comp.fields.get("MeshType").is_none_or(|v| v.trim() != "0") {
                return false;
            }
            scene.node_by_id(comp.node_id).is_some_and(|node| {
                let up = node.name.to_ascii_uppercase();
                !is_wrcg_official_name(&node.name)
                    && !up.contains("MAN_")
                    && !up.contains("WOMAN_")
                    && (up.contains("CAR") || up.contains("VEHICULE") || up.contains("VEHICLE"))
            })
        })
        .map(|comp| comp.node_id)
        .collect()
}

fn is_snow_stage_scene(scene: &PlmScene) -> bool {
    scene.terrain_layers().iter().any(|layer| {
        layer.name.to_ascii_uppercase().contains("SNOW")
            || layer
                .diffuse_map
                .as_deref()
                .is_some_and(|m| m.to_ascii_uppercase().contains("SNOW"))
    }) || scene.components.iter().any(|comp| {
        comp.class_name.ends_with("::PublicGraphicBankComponent")
            && scene
                .node_by_id(comp.node_id)
                .is_some_and(|n| n.name.to_ascii_uppercase().contains("WINTER"))
    })
}

fn available_parked_car_psis(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    snow_stage: bool,
) -> Vec<&'static str> {
    let mut present = BTreeSet::new();
    for prefix in [
        "WIN32/GRAPH/PROPS/VEHICLES/CAR/",
        "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/",
    ] {
        for path in list_virtual_files(fs, pkgs, prefix, "psi") {
            present.insert(path);
        }
    }
    if snow_stage {
        let snow: Vec<&'static str> = SNOW_PARKED_CAR_PSIS
            .iter()
            .copied()
            .filter(|p| present.contains(*p))
            .collect();
        if !snow.is_empty() {
            return snow;
        }
    }
    SUMMER_PARKED_CAR_PSIS
        .iter()
        .copied()
        .filter(|p| present.contains(*p))
        .collect()
}

fn node_has_sound_ancestor(scene: &PlmScene, node: &PlmNode) -> bool {
    let mut ancestors = Vec::new();
    let mut cursor = node.parent_index;
    while let Some(parent_idx) = cursor {
        let parent = &scene.nodes[parent_idx];
        ancestors.push(parent.name.as_str());
        cursor = parent.parent_index;
    }
    has_sound_ancestor(&ancestors)
}

fn fnv1a_hash64(node_id: u32, node_name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in node_id.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for b in node_name.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Emit `PublicComponent` nodes referencing `MeshType == "0"` car graphic banks (e.g. `"Car 18"`)
/// into `placements`, deterministically selecting grounded passenger-car `.PSI` assets so they
/// flow through normal prop cooking, collision, and route clearance.
///
/// Verified against WRCG `.PLM` car rows (`FR_05`, `PT_04`, `EE`, `MC`) and `.P3D` `MRsc` boxes:
/// both use local `+Y` as car length, local `+X` as width, and `z_min ~= 0.0` at wheel contact,
/// so `scene.node_world_matrix(node.index)` is preserved verbatim with no yaw or Z offset.
fn extract_public_parked_vehicles(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    scene: &PlmScene,
    stage_mask: Option<u32>,
    placements: &mut Vec<RawPropPlacement>,
) {
    let car_gbank_ids = car_public_graphic_bank_ids(scene);
    if car_gbank_ids.is_empty() {
        return;
    }
    let car_pool = available_parked_car_psis(fs, pkgs, is_snow_stage_scene(scene));
    if car_pool.is_empty() {
        return;
    }
    let existing_node_ids: BTreeSet<u32> = placements
        .iter()
        .filter(|p| !p.is_static_baked)
        .map(|p| p.node_id)
        .collect();

    for comp in &scene.components {
        if !comp.class_name.ends_with("::PublicComponent") {
            continue;
        }
        if comp.fields.get("Visible").is_some_and(|v| v.trim() == "0") {
            continue;
        }
        let Some(gbank_id) = comp
            .fields
            .get("GraphicBank")
            .and_then(|s| s.trim().parse::<u32>().ok())
        else {
            continue;
        };
        if !car_gbank_ids.contains(&gbank_id) || existing_node_ids.contains(&comp.node_id) {
            continue;
        }
        let Some(node) = scene.node_by_id(comp.node_id) else {
            continue;
        };
        if !selective_load_mask_matches(node.unk16, stage_mask)
            || node_has_sound_ancestor(scene, node)
        {
            continue;
        }
        let world_transform = scene.node_world_matrix(node.index);
        if world_transform.w_axis.truncate().length() < 1e-2 {
            continue;
        }
        let slot = fnv1a_hash64(comp.node_id, &node.name) % (car_pool.len() as u64);
        let psi_path = car_pool[usize::try_from(slot).unwrap_or(0)].to_string();
        placements.push(RawPropPlacement {
            node_id: comp.node_id,
            node_name: node.name.clone(),
            psi_path,
            world_transform,
            max_visible_distance: None,
            is_static_baked: false,
            custom_color: None,
        });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UtilityPoleKind {
    Primary,
    SecondaryLamp,
}

fn classify_utility_pole(psi_path: &str) -> Option<UtilityPoleKind> {
    let up = psi_path.to_ascii_uppercase();
    if up.contains("TOP_LAMP")
        || up.contains("TOPLAMP")
        || up.contains("HIGHVOLTAGE")
        || up.contains("_WIRE")
        || up.contains("_CABLE")
    {
        return None;
    }
    if up.contains("ELECTRIC_LINES")
        || up.contains("ELECTRICPOST")
        || up.contains("ELECTRICSPOT")
        || up.contains("PYLON")
    {
        return Some(UtilityPoleKind::Primary);
    }
    if up.contains("STREET_LAMP")
        || up.contains("STREETLAMP")
        || up.contains("LAMPPOST")
        || up.contains("LAMP_POST")
        || up.contains("LAMPADAIRE")
    {
        return Some(UtilityPoleKind::SecondaryLamp);
    }
    None
}

/// Normalize a primary pole `.PSI` stem by stripping trailing `_<digits>` variant suffixes so
/// overlapping `JP_ELECTRIC_LINES_MIDDLE_01` and `JP_ELECTRIC_LINES_MIDDLE_03` spline poles
/// match as the same pole type while preserving distinct `_END` / `_CORNER` poles.
fn primary_pole_subtype(psi_path: &str) -> String {
    let file = psi_path.rsplit(['/', '\\']).next().unwrap_or(psi_path);
    let stem = file
        .strip_suffix(".PSI")
        .or_else(|| file.strip_suffix(".psi"))
        .unwrap_or(file)
        .to_ascii_uppercase();
    let trimmed = stem.trim_end_matches(|c: char| c.is_ascii_digit());
    trimmed.trim_end_matches('_').to_string()
}

/// Remove overlapping duplicate utility poles using a 2 m spatial grid:
/// - Drops duplicate primary `ELECTRIC_LINES` / `ELECTRICPOST` / `PYLON` poles of the same
///   subtype within `< 1.5 m` XY and `< 2.0 m` Z.
/// - Drops secondary `STREET_LAMP` / lamppost bases within `< 0.75 m` XY and `< 2.0 m` Z of a
///   kept primary pole (preserving `TOP_LAMP` mastheads at `dz > 3 m` and `180°`-opposed median
///   streetlamp pairs).
fn deduplicate_utility_poles(placements: &mut Vec<RawPropPlacement>) {
    const CELL_M: f32 = 2.0;
    const PRIMARY_DUP_XY_SQ: f32 = 1.5 * 1.5;
    const SECONDARY_DUP_XY_SQ: f32 = 0.75 * 0.75;
    const DUP_Z_M: f32 = 2.0;

    let cell_of = |pos: Vec3| -> (i32, i32) {
        (
            (pos.x / CELL_M).floor() as i32,
            (pos.y / CELL_M).floor() as i32,
        )
    };

    let kinds: Vec<Option<UtilityPoleKind>> = placements
        .iter()
        .map(|p| classify_utility_pole(&p.psi_path))
        .collect();
    let mut drop_mask = vec![false; placements.len()];
    let mut primary_grid: BTreeMap<(i32, i32), Vec<(Vec3, String)>> = BTreeMap::new();

    // Pass 1: keep primary poles while pruning same-subtype spline overlaps (< 1.5 m XY, < 2 m Z).
    for (idx, p) in placements.iter().enumerate() {
        if kinds[idx] != Some(UtilityPoleKind::Primary) {
            continue;
        }
        let pos = p.world_transform.w_axis.truncate();
        let subtype = primary_pole_subtype(&p.psi_path);
        let (cx, cy) = cell_of(pos);
        let mut duplicate = false;
        'search: for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(bucket) = primary_grid.get(&(cx + dx, cy + dy)) {
                    for (other_pos, other_subtype) in bucket {
                        let dxy_sq = (pos.x - other_pos.x).powi(2) + (pos.y - other_pos.y).powi(2);
                        if dxy_sq < PRIMARY_DUP_XY_SQ
                            && (pos.z - other_pos.z).abs() < DUP_Z_M
                            && *other_subtype == subtype
                        {
                            duplicate = true;
                            break 'search;
                        }
                    }
                }
            }
        }
        if duplicate {
            drop_mask[idx] = true;
        } else {
            primary_grid
                .entry((cx, cy))
                .or_default()
                .push((pos, subtype));
        }
    }

    // Pass 2: drop secondary street lamps sitting inside a kept primary pole (< 0.75 m XY, < 2 m Z).
    for (idx, p) in placements.iter().enumerate() {
        if kinds[idx] != Some(UtilityPoleKind::SecondaryLamp) {
            continue;
        }
        let pos = p.world_transform.w_axis.truncate();
        let (cx, cy) = cell_of(pos);
        'search: for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(bucket) = primary_grid.get(&(cx + dx, cy + dy)) {
                    for (other_pos, _) in bucket {
                        let dxy_sq = (pos.x - other_pos.x).powi(2) + (pos.y - other_pos.y).powi(2);
                        if dxy_sq < SECONDARY_DUP_XY_SQ && (pos.z - other_pos.z).abs() < DUP_Z_M {
                            drop_mask[idx] = true;
                            break 'search;
                        }
                    }
                }
            }
        }
    }

    let mut idx = 0usize;
    placements.retain(|_| {
        let keep = !drop_mask[idx];
        idx += 1;
        keep
    });
}

/// Parse `.PLM` `"Custom Vector4"` into an RGBA tint only when it differs meaningfully from
/// neutral white `[1, 1, 1, 1]` and unset zero `[0, 0, 0, 0]`.
fn parse_custom_vector4_tint(raw: Option<&String>) -> Option<[f32; 4]> {
    let v = parse_semicolon_vec4(raw?.trim()).ok()?;
    let rgba = [v.x as f32, v.y as f32, v.z as f32, v.w as f32];
    if !rgba.iter().all(|c| c.is_finite()) {
        return None;
    }
    let is_unit_white = (rgba[0] - 1.0).abs() < 1e-3
        && (rgba[1] - 1.0).abs() < 1e-3
        && (rgba[2] - 1.0).abs() < 1e-3;
    let is_all_zero = rgba[0].abs() < 1e-4 && rgba[1].abs() < 1e-4 && rgba[2].abs() < 1e-4;
    if is_unit_white || is_all_zero {
        None
    } else {
        Some([
            rgba[0].clamp(0.0, 2.0),
            rgba[1].clamp(0.0, 2.0),
            rgba[2].clamp(0.0, 2.0),
            if rgba[3] <= 0.0 {
                1.0
            } else {
                rgba[3].clamp(0.0, 1.0)
            },
        ])
    }
}

fn mesh_resource_uri(fields: &BTreeMap<String, String>) -> Option<&str> {
    let raw = fields
        .get("ResourceID")
        .or_else(|| fields.get("Mesh"))
        .or_else(|| fields.get("FileName"))
        .map(String::as_str)?;
    (!is_unset_str(raw, true)).then_some(raw)
}

fn extract_prop_physics(
    scene: &PlmScene,
    stage_mask: Option<u32>,
) -> BTreeMap<(bool, u32), PropPhysicsMeta> {
    let mut out: BTreeMap<(bool, u32), PropPhysicsMeta> = BTreeMap::new();

    for comp in &scene.components {
        if scene
            .node_by_id(comp.node_id)
            .is_some_and(|n| !selective_load_mask_matches(n.unk16, stage_mask))
        {
            continue;
        }
        if let Some(meta) = parse_rigid_body_meta(&comp.class_name, &comp.fields) {
            insert_preferred_physics(&mut out, (false, comp.node_id), meta);
        }
    }

    for comp in &scene.static_components {
        if scene
            .static_instances
            .get(comp.instance_index)
            .is_some_and(|inst| !selective_load_mask_matches(inst.selective_load_mask, stage_mask))
        {
            continue;
        }
        if let Some(meta) = parse_rigid_body_meta(&comp.class_name, &comp.fields) {
            let synth_id = 0x8000_0000 | (comp.instance_index as u32);
            insert_preferred_physics(&mut out, (true, synth_id), meta);
        }
    }

    out
}

fn insert_preferred_physics(
    map: &mut BTreeMap<(bool, u32), PropPhysicsMeta>,
    key: (bool, u32),
    meta: PropPhysicsMeta,
) {
    let replace = map.get(&key).is_none_or(|prev| {
        (meta.is_dynamic, meta.kind.priority()) > (prev.is_dynamic, prev.kind.priority())
    });
    if replace {
        map.insert(key, meta);
    }
}

fn parse_rigid_body_meta(
    class_name: &str,
    fields: &BTreeMap<String, String>,
) -> Option<PropPhysicsMeta> {
    let kind = WrcgRigidBodyKind::from_class_name(class_name)?;
    let body_type = fields
        .get("Type")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let can_be_broken = fields
        .get("Can Be Broken")
        .is_some_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"));
    let is_breakable = matches!(
        kind,
        WrcgRigidBodyKind::Breakable | WrcgRigidBodyKind::WrcBreakable
    ) || can_be_broken;
    let is_dynamic = body_type
        .as_deref()
        .is_some_and(|t| t.eq_ignore_ascii_case("Dynamic"))
        || is_breakable;
    let mass_kg = parse_opt_positive_f32(fields.get("Mass"));
    let physics_material = fields
        .get("Physics Material")
        .map(|s| s.trim())
        .filter(|s| !is_unset_str(s, true))
        .map(|s| resolve_data_uri(s).to_ascii_uppercase());

    Some(PropPhysicsMeta {
        kind,
        is_dynamic,
        body_type,
        mass_kg,
        is_breakable,
        physics_material,
    })
}

fn parse_opt_positive_f32(raw: Option<&String>) -> Option<f32> {
    raw.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
}

struct RawDecalPlacement {
    name: String,
    world_transform: Mat4,
    pma_path: String,
    opacity: f32,
    sort_priority: i32,
    uv_min: [f32; 2],
    uv_max: [f32; 2],
    tint_rgba: [f32; 4],
    max_visible_distance: Option<f32>,
    is_puddle: bool,
}

fn extract_placed_decals(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    scene: &PlmScene,
    stage_mask: Option<u32>,
) -> Vec<PlacedDecalInstance> {
    let mut raw_decals = Vec::new();
    let mut unique_pmas = BTreeSet::new();

    // 1. Baked SoA static `DecalComponent`s (road patches, tire tracks, gravel/sand transitions).
    for comp in &scene.static_components {
        if !comp.class_name.ends_with("::DecalComponent") {
            continue;
        }
        let Some(inst) = scene.static_instances.get(comp.instance_index) else {
            continue;
        };
        if !selective_load_mask_matches(inst.selective_load_mask, stage_mask) {
            continue;
        }
        if let Some(d) = build_raw_decal(&inst.name, inst.world_transform, &comp.fields, false) {
            unique_pmas.insert(d.pma_path.clone());
            raw_decals.push(d);
        }
    }

    // 2. Scene-node `DecalComponent` and `WrcDecalPuddle` instances.
    for comp in &scene.components {
        let is_decal = comp.class_name.ends_with("::DecalComponent");
        let is_puddle = comp.class_name == "WrcDecalPuddle";
        if !is_decal && !is_puddle {
            continue;
        }
        let Some(node) = scene.node_by_id(comp.node_id) else {
            continue;
        };
        if !selective_load_mask_matches(node.unk16, stage_mask) {
            continue;
        }
        let world = scene.node_world_matrix(node.index);
        if let Some(d) = build_raw_decal(&node.name, world, &comp.fields, is_puddle) {
            unique_pmas.insert(d.pma_path.clone());
            raw_decals.push(d);
        }
    }

    // 3. Parse each unique decal `.PMA` once in parallel.
    let pma_list: Vec<String> = unique_pmas.into_iter().collect();
    let pma_map: BTreeMap<String, ExtractedPbrMaterial> = pma_list
        .par_iter()
        .filter_map(|pma_path| {
            let raw = fs.read_bytes_with_pkg(pma_path, pkgs).ok()?;
            let pma = read_pma(&raw).ok()?;
            Some((
                pma_path.clone(),
                ExtractedPbrMaterial::from_pma(pma_path.clone(), &pma),
            ))
        })
        .collect();

    raw_decals
        .into_iter()
        .filter_map(|d| {
            let material = pma_map.get(&d.pma_path)?.clone();
            Some(PlacedDecalInstance {
                name: d.name,
                world_transform: d.world_transform,
                material,
                opacity: d.opacity,
                sort_priority: d.sort_priority,
                uv_min: d.uv_min,
                uv_max: d.uv_max,
                tint_rgba: d.tint_rgba,
                max_visible_distance: d.max_visible_distance,
                is_puddle: d.is_puddle,
            })
        })
        .collect()
}

fn build_raw_decal(
    name: &str,
    world_transform: Mat4,
    fields: &BTreeMap<String, String>,
    is_puddle: bool,
) -> Option<RawDecalPlacement> {
    let raw_mat = fields.get("Material").map(|s| s.trim())?;
    if is_unset_str(raw_mat, true) {
        return None;
    }
    let pma_path = resolve_data_uri(raw_mat).to_ascii_uppercase();
    let opacity = fields
        .get("Opacity")
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);
    let sort_priority = fields
        .get("Sort Priority")
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(0);
    let uv_min = parse_semicolon_vec2(fields.get("UV min")).unwrap_or([0.0, 0.0]);
    let uv_max = parse_semicolon_vec2(fields.get("UV max")).unwrap_or([1.0, 1.0]);
    let tint_rgba = parse_decal_tint_rgba(fields.get("Tint Color"));
    let max_visible_distance = parse_opt_positive_f32(fields.get("MaxVisibleDistance"));

    Some(RawDecalPlacement {
        name: name.to_string(),
        world_transform,
        pma_path,
        opacity,
        sort_priority,
        uv_min,
        uv_max,
        tint_rgba,
        max_visible_distance,
        is_puddle,
    })
}

fn parse_semicolon_vec2(raw: Option<&String>) -> Option<[f32; 2]> {
    let text = raw?.trim();
    let (a, b) = text.split_once(';')?;
    Some([a.trim().parse().ok()?, b.trim().parse().ok()?])
}

fn parse_decal_tint_rgba(raw: Option<&String>) -> [f32; 4] {
    let Some(s) = raw else {
        return [1.0, 1.0, 1.0, 1.0];
    };
    let Ok(v) = parse_semicolon_vec4(s) else {
        return [1.0, 1.0, 1.0, 1.0];
    };
    let (mut r, mut g, mut b, mut a) = (v.x as f32, v.y as f32, v.z as f32, v.w as f32);
    // `.PLM` decals sometimes store 0..255 byte tints (`128;128;128;0` = neutral 0.5 mid-gray)
    // and sometimes normalized 0..1 float tints (`0.296875;0.296875;0.296875;1`).
    if r > 1.0 || g > 1.0 || b > 1.0 {
        r = (r / 255.0).clamp(0.0, 1.0);
        g = (g / 255.0).clamp(0.0, 1.0);
        b = (b / 255.0).clamp(0.0, 1.0);
        a = if a <= 0.0 {
            1.0
        } else {
            (a / 255.0).clamp(0.0, 1.0)
        };
    } else if a <= 0.0 {
        a = 1.0;
    }
    [r, g, b, a]
}

fn load_prop_asset(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    asset_uri: &str,
) -> Option<ExtractedPropAsset> {
    let (p3d_path, pma_bindings, pma_bindings_by_slot) = if Path::new(asset_uri)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("psi"))
    {
        let raw_psi = fs.read_bytes_with_pkg(asset_uri, pkgs).ok()?;
        let psi = read_psi(&raw_psi).ok()?;
        (
            resolve_data_uri(&psi.p3d_path).to_ascii_uppercase(),
            psi.material_bindings,
            psi.material_bindings_by_slot,
        )
    } else if Path::new(asset_uri)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("p3d"))
    {
        (asset_uri.to_string(), BTreeMap::new(), BTreeMap::new())
    } else {
        return None;
    };

    let mut materials_by_pma = BTreeMap::new();
    for slots in pma_bindings_by_slot.values() {
        for pma_uri in slots {
            if pma_uri.is_empty() {
                continue;
            }
            let pma_norm = resolve_data_uri(pma_uri).to_ascii_uppercase();
            if !materials_by_pma.contains_key(&pma_norm)
                && let Ok(raw_pma) = fs.read_bytes_with_pkg(&pma_norm, pkgs)
                && let Ok(pma) = read_pma(&raw_pma)
            {
                materials_by_pma.insert(
                    pma_norm.clone(),
                    ExtractedPbrMaterial::from_pma(pma_norm, &pma),
                );
            }
        }
    }

    let mut materials_by_node = BTreeMap::new();
    for (node_name, pma_uri) in &pma_bindings {
        let pma_norm = resolve_data_uri(pma_uri).to_ascii_uppercase();
        if let Some(mat) = materials_by_pma.get(&pma_norm) {
            materials_by_node.insert(node_name.clone(), mat.clone());
        } else if let Ok(raw_pma) = fs.read_bytes_with_pkg(&pma_norm, pkgs)
            && let Ok(pma) = read_pma(&raw_pma)
        {
            let extracted = ExtractedPbrMaterial::from_pma(pma_norm.clone(), &pma);
            materials_by_pma.insert(pma_norm, extracted.clone());
            materials_by_node.insert(node_name.clone(), extracted);
        }
    }

    let (mesh_bbox_min, mesh_bbox_max, mesh_count, phys_shapes) = if let Ok(raw_p3d) =
        fs.read_bytes_with_pkg(&p3d_path, pkgs)
        && let Ok(model) = read_p3d(&raw_p3d)
    {
        let (bmin, bmax) = compute_model_bbox(&model.meshes);
        let shapes = model.intact_phys_shapes();
        (bmin, bmax, model.meshes.len(), shapes)
    } else {
        (Vec3::ZERO, Vec3::ZERO, 0, Vec::new())
    };

    Some(ExtractedPropAsset {
        psi_path: asset_uri.to_string(),
        p3d_path,
        psi_bindings: pma_bindings,
        psi_bindings_by_slot: pma_bindings_by_slot,
        materials_by_node,
        materials_by_pma,
        mesh_bbox_min,
        mesh_bbox_max,
        mesh_count,
        phys_shapes,
    })
}

fn extract_placed_lights(scene: &PlmScene, stage_mask: Option<u32>) -> Vec<PlacedLightInstance> {
    let mut out = Vec::new();
    for comp in &scene.components {
        let is_omni = comp.class_name.ends_with("::OmniLight");
        let is_spot = comp.class_name.ends_with("::SpotLight");
        if !is_omni && !is_spot {
            continue;
        }
        let Some(node) = scene.node_by_id(comp.node_id) else {
            continue;
        };
        if !selective_load_mask_matches(node.unk16, stage_mask) {
            continue;
        }
        let color_rgba = comp
            .fields
            .get("Color")
            .and_then(|s| parse_semicolon_vec4(s).ok())
            .map_or([1.0, 0.9, 0.8, 1.0], |v| {
                [v.x as f32, v.y as f32, v.z as f32, v.w as f32]
            });
        let intensity = parse_opt_positive_f32(comp.fields.get("Intensity")).unwrap_or(1.0);
        let radius_m = parse_opt_positive_f32(comp.fields.get("Radius")).unwrap_or(20.0);
        let temperature_k =
            parse_opt_positive_f32(comp.fields.get("Temperature")).unwrap_or(5000.0);
        let use_temperature = comp
            .fields
            .get("Use Temperature")
            .is_some_and(|v| v.trim() == "1");
        let cast_shadows = comp
            .fields
            .get("CastShadows")
            .is_some_and(|v| v.trim() == "1");
        let inner_cone_deg = parse_opt_positive_f32(comp.fields.get("InnerCone")).unwrap_or(30.0);
        let outer_cone_deg = parse_opt_positive_f32(comp.fields.get("OuterCone")).unwrap_or(60.0);

        out.push(PlacedLightInstance {
            name: node.name.clone(),
            is_spot,
            world_transform: scene.node_world_matrix(node.index),
            color_rgba,
            intensity,
            radius_m,
            temperature_k,
            use_temperature,
            cast_shadows,
            inner_cone_deg,
            outer_cone_deg,
        });
    }
    out
}

fn extract_plm_pacenotes(
    scene: &PlmScene,
    centerline: &[RoutePoint],
    stage_mask: Option<u32>,
) -> Vec<WrcgPacenote> {
    let mut candidates: Vec<(Option<u32>, WrcgPacenote)> = Vec::new();
    for comp in &scene.components {
        if comp.class_name != "WrcPaceNote" {
            continue;
        }
        let Some(node) = scene.node_by_id(comp.node_id) else {
            continue;
        };
        // Resolve owning `WrcSplineTrackPart` first: 29/139 WRCG stages leave `WrcPaceNote.unk16`
        // as `-1` while `"Spline Track Part"` carries the exact per-stage selective-load mask.
        let stp_id = comp
            .fields
            .get("Spline Track Part")
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&id| id != 0);
        let owner_matches = if let Some(stp_node) = stp_id.and_then(|id| scene.node_by_id(id)) {
            if stp_node.unk16 == -1 && node.unk16 != -1 {
                selective_load_mask_matches(node.unk16, stage_mask)
            } else {
                selective_load_mask_matches(stp_node.unk16, stage_mask)
            }
        } else {
            selective_load_mask_matches(node.unk16, stage_mask)
        };
        if !owner_matches {
            continue;
        }
        let world = scene.node_world_matrix(node.index);
        let pos = world.w_axis.truncate();
        let (s_m, off_route_m) = project_point_onto_route(pos, centerline);

        let tokens = parse_braced_token_list(comp.fields.get("Pace Notes"));
        if tokens.is_empty() {
            continue;
        }
        let additional = parse_braced_token_list(comp.fields.get("Additional Information"));
        let additional_dist_m =
            parse_csv_f32_list(comp.fields.get("Additional Information Distance"));
        let switch_dist_m = parse_csv_f32_list(comp.fields.get("Switch Info Distances"));
        let layer_index = comp
            .fields
            .get("Layer Index")
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(0);
        let show_distances = comp
            .fields
            .get("Show Distances")
            .is_none_or(|s| s.trim() != "0");

        candidates.push((
            stp_id,
            WrcgPacenote {
                name: node.name.clone(),
                s_m,
                off_route_m,
                world_pos: pos.to_array(),
                rot_deg: node.rot_deg.to_array(),
                tokens,
                additional,
                additional_dist_m,
                switch_dist_m,
                layer_index,
                show_distances,
            },
        ));
    }
    let mut out = select_best_pacenote_track_part(candidates, centerline);
    out.sort_by(|a, b| a.s_m.total_cmp(&b.s_m));
    out
}

fn select_best_pacenote_track_part(
    candidates: Vec<(Option<u32>, WrcgPacenote)>,
    centerline: &[RoutePoint],
) -> Vec<WrcgPacenote> {
    if centerline.is_empty() {
        return candidates.into_iter().map(|(_, pn)| pn).collect();
    }
    let mut groups: BTreeMap<u32, Vec<WrcgPacenote>> = BTreeMap::new();
    let mut unowned: Vec<WrcgPacenote> = Vec::new();
    for (stp_id, pn) in candidates {
        if let Some(id) = stp_id {
            groups.entry(id).or_default().push(pn);
        } else {
            unowned.push(pn);
        }
    }
    if groups.len() <= 1 {
        let mut out: Vec<WrcgPacenote> = groups.into_values().flatten().collect();
        out.extend(unowned);
        return out;
    }

    // Check whether distinct `WrcSplineTrackPart` groups overlap in `s_m` or carry competing
    // `FINISH` notes (dual-lane SSS / shared selective-load bit). Keep all disjoint segments.
    let ranges: Vec<(f64, f64, bool)> = groups
        .values()
        .map(|g| {
            let lo = g.iter().map(|n| n.s_m).fold(f64::INFINITY, f64::min);
            let hi = g.iter().map(|n| n.s_m).fold(f64::NEG_INFINITY, f64::max);
            let has_fin = g
                .iter()
                .any(|n| n.tokens.iter().any(|t| t.eq_ignore_ascii_case("FINISH")));
            (lo, hi, has_fin)
        })
        .collect();
    let competing_finish = ranges.iter().filter(|r| r.2).count() > 1;
    let has_overlap = ranges.iter().enumerate().any(|(i, a)| {
        ranges[i + 1..]
            .iter()
            .any(|b| a.1.min(b.1) - a.0.max(b.0) > 100.0)
    });
    if !competing_finish && !has_overlap {
        let mut out: Vec<WrcgPacenote> = groups.into_values().flatten().collect();
        out.extend(unowned);
        return out;
    }

    let route_len_m = centerline.last().map_or(0.0, |p| p.s_m);
    let best_id = groups
        .iter()
        .max_by(|(_, a), (_, b)| {
            score_track_part_group(a, route_len_m)
                .partial_cmp(&score_track_part_group(b, route_len_m))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(&id, _)| id);
    let mut out = best_id
        .and_then(|id| groups.remove(&id))
        .unwrap_or_default();
    out.extend(unowned);
    out
}

fn score_track_part_group(notes: &[WrcgPacenote], route_len_m: f64) -> (u8, usize, i64, i64) {
    let finish_s = notes
        .iter()
        .filter(|n| n.tokens.iter().any(|t| t.eq_ignore_ascii_case("FINISH")))
        .map(|n| n.s_m)
        .fold(None::<f64>, |acc, s| {
            Some(acc.map_or(s, |prev| {
                if (s - route_len_m).abs() < (prev - route_len_m).abs() {
                    s
                } else {
                    prev
                }
            }))
        });
    let fin_near_end = u8::from(finish_s.is_some_and(|s| (s - route_len_m).abs() <= 250.0));
    let on_route_count = notes.iter().filter(|n| n.off_route_m <= 25.0).count();
    let fin_err_neg = finish_s.map_or(-1_000_000, |s| -((s - route_len_m).abs() * 10.0) as i64);
    let mut offs: Vec<f64> = notes.iter().map(|n| n.off_route_m).collect();
    offs.sort_by(f64::total_cmp);
    let med_off_neg = offs
        .get(offs.len() / 2)
        .map_or(-1_000_000, |&d| -(d * 100.0) as i64);
    (fin_near_end, on_route_count, fin_err_neg, med_off_neg)
}

fn project_point_onto_route(pos: Vec3, centerline: &[RoutePoint]) -> (f64, f64) {
    let target = DVec3::new(f64::from(pos.x), f64::from(pos.y), f64::from(pos.z));
    let mut best_s = 0.0f64;
    let mut best_d2 = f64::INFINITY;
    for pt in centerline {
        let d2 = pt.pos.distance_squared(target);
        if d2 < best_d2 {
            best_d2 = d2;
            best_s = pt.s_m;
        }
    }
    (best_s, best_d2.sqrt())
}

fn parse_braced_token_list(raw: Option<&String>) -> Vec<String> {
    let Some(s) = raw else {
        return Vec::new();
    };
    s.split(',')
        .map(|part| part.trim().trim_matches(|c| c == '{' || c == '}').trim())
        .filter(|tok| !tok.is_empty())
        .map(str::to_string)
        .collect()
}

fn parse_csv_f32_list(raw: Option<&String>) -> Vec<f32> {
    let Some(s) = raw else {
        return Vec::new();
    };
    s.split([',', ';'])
        .filter_map(|part| part.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .collect()
}

/// Legacy WRCG `Public*` / `PublicVA*` / `PublicMA*` node name matcher (case-insensitive).
static WRCG_PUBLIC_SPECTATOR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^public(va|ma)?(_man|_woman)?(_[a-z])?_\d+$")
        .expect("valid WRCG public spectator regex")
});

/// Legacy WRCG shared-graph `Spectator*` node name matcher (case-insensitive).
static WRCG_SPECTATOR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^spectator(?:_\d+)?$").expect("valid WRCG spectator regex"));

/// True when a PLM ancestor name is a WRCG stage graph node: either a legacy two-segment
/// `<tag>/<word>_<tag>_GRAPH(S)` path or a bare local graph container such as `DE_SSS_GRAPH`.
fn is_wrcg_stage_graph_name(name: &str) -> bool {
    if let Some((tag, rest)) = name.split_once('/') {
        let tag_up = tag.to_ascii_uppercase();
        let rest_up = rest.to_ascii_uppercase();
        let suffix = format!("_{tag_up}_GRAPH");
        if let Some(base) = rest_up
            .strip_suffix('S')
            .unwrap_or(&rest_up)
            .strip_suffix(&suffix)
            && base.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return true;
        }
        return false;
    }
    let up = name.to_ascii_uppercase();
    up.strip_suffix("_GRAPHS")
        .or_else(|| up.strip_suffix("_GRAPH"))
        .is_some_and(|prefix| {
            !prefix.is_empty()
                && prefix
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
}

fn has_sound_ancestor(ancestors: &[&str]) -> bool {
    ancestors.iter().any(|name| {
        name.split('/')
            .any(|segment| segment.eq_ignore_ascii_case("sound"))
    })
}

/// True when a `.PLM` node name identifies an event official (`Marshal*`, `Marshall*`, `Medic*`,
/// `Safety*`, `Press*` — case-insensitive, bounded by end-of-string, separator, or digit).
#[must_use]
pub fn is_wrcg_official_name(name: &str) -> bool {
    const PREFIXES: &[&str] = &["MARSHALL", "MARSHAL", "MEDIC", "SAFETY", "PRESS"];
    let up = name.trim().to_ascii_uppercase();
    PREFIXES.iter().any(|prefix| {
        up.strip_prefix(prefix).is_some_and(|rest| {
            rest.is_empty()
                || rest.starts_with(|c: char| {
                    matches!(c, '_' | '-' | ' ' | '\t') || c.is_ascii_digit()
                })
        })
    })
}

/// Collect `PublicComponent` node IDs referencing a valid non-zero `PublicGraphicBankComponent`.
fn valid_public_official_nodes(scene: &PlmScene) -> BTreeSet<u32> {
    let gbank_ids: BTreeSet<u32> = scene
        .components
        .iter()
        .filter(|comp| comp.class_name.ends_with("::PublicGraphicBankComponent"))
        .map(|comp| comp.node_id)
        .collect();
    if gbank_ids.is_empty() {
        return BTreeSet::new();
    }
    scene
        .components
        .iter()
        .filter(|comp| comp.class_name.ends_with("::PublicComponent"))
        .filter_map(|comp| {
            let gbank_id = comp
                .fields
                .get("GraphicBank")
                .and_then(|s| s.trim().parse::<u32>().ok())?;
            (gbank_id != 0 && gbank_ids.contains(&gbank_id)).then_some(comp.node_id)
        })
        .collect()
}

/// Mirrors `wr_crowd.wrcg_spectators` eligibility for one chain of ancestor names (nearest parent
/// first): excludes `Sound` groups and requires either a stage graph ancestor or, for shared
/// `SSS_*` levels, the shared `Public_Newgen` ancestor.
fn wrcg_spectator_ancestors_allow(ancestors: &[&str], ordinary: bool, shared: bool) -> bool {
    if has_sound_ancestor(ancestors) {
        return false;
    }
    let in_shared = shared
        && ancestors
            .iter()
            .any(|name| name.eq_ignore_ascii_case("public_newgen"));
    let in_stage_graph = ancestors.iter().any(|name| is_wrcg_stage_graph_name(name));
    (ordinary && in_stage_graph) || (in_shared && (ordinary || shared))
}

/// Extract every artist-placed WRCG spectator node under the stage graph, non-`Public_*` event
/// officials (`Marshal*`, `Marshall*`, `Medic*`, `Safety*`, `Press*`) backed by a non-zero
/// `PublicGraphicBankComponent`, and WRCG table chairs (`START_ZONE/CHAISE_*.PSI`) as world-space
/// [`WrcgSpectatorSpot`]s.
fn extract_wrcg_spectators(
    scene: &PlmScene,
    prop_instances: &[PlacedPropInstance],
    level: &str,
    stage_mask: Option<u32>,
) -> Vec<WrcgSpectatorSpot> {
    let shared = level.to_ascii_uppercase().starts_with("SSS_");
    let official_nodes = valid_public_official_nodes(scene);
    let mut out = Vec::new();
    for (idx, node) in scene.nodes.iter().enumerate() {
        if !selective_load_mask_matches(node.unk16, stage_mask) {
            continue;
        }
        let ordinary = WRCG_PUBLIC_SPECTATOR_RE.is_match(&node.name);
        let shared_spectator = shared && WRCG_SPECTATOR_RE.is_match(&node.name);
        let official = !ordinary
            && !shared_spectator
            && official_nodes.contains(&node.node_id)
            && is_wrcg_official_name(&node.name);
        if !ordinary && !shared_spectator && !official {
            continue;
        }
        let mut ancestors = Vec::new();
        let mut cursor = node.parent_index;
        while let Some(parent_idx) = cursor {
            let parent = &scene.nodes[parent_idx];
            ancestors.push(parent.name.as_str());
            cursor = parent.parent_index;
        }
        let allowed = if official {
            !has_sound_ancestor(&ancestors)
        } else {
            wrcg_spectator_ancestors_allow(&ancestors, ordinary, shared)
        };
        if !allowed {
            continue;
        }
        let world = scene.node_world_matrix(idx);
        let pos = world.w_axis.truncate();
        if official && pos.length() < 1e-2 {
            continue;
        }
        let forward = world.transform_vector3(Vec3::Y);
        let yaw = forward.y.atan2(forward.x).to_degrees();
        let group = ancestors
            .first()
            .map_or_else(String::new, |s| (*s).to_string());
        out.push(WrcgSpectatorSpot {
            position_m: pos,
            original_yaw_deg: yaw.is_finite().then_some(yaw),
            seated: false,
            group,
            node_name: node.name.clone(),
        });
    }
    for prop in prop_instances {
        if !prop
            .psi_path
            .to_ascii_uppercase()
            .contains("START_ZONE/CHAISE")
        {
            continue;
        }
        let pos = prop.world_transform.w_axis.truncate();
        out.push(WrcgSpectatorSpot {
            position_m: pos,
            original_yaw_deg: None,
            seated: true,
            group: "CHAISE".to_string(),
            node_name: prop.node_name.clone(),
        });
    }
    out
}

fn extract_placed_occluders(scene: &PlmScene, stage_mask: Option<u32>) -> Vec<PlacedOccluderBox> {
    let mut out = Vec::new();
    for comp in &scene.components {
        if !comp.class_name.ends_with("::OccluderComponent") {
            continue;
        }
        let Some(node) = scene.node_by_id(comp.node_id) else {
            continue;
        };
        if !selective_load_mask_matches(node.unk16, stage_mask) {
            continue;
        }
        let world = scene.node_world_matrix(node.index);
        let half_extents_m = [
            (node.scale.x.abs() * 0.5).max(0.5),
            (node.scale.y.abs() * 0.5).max(0.5),
            (node.scale.z.abs() * 0.5).max(0.5),
        ];
        out.push(PlacedOccluderBox {
            name: node.name.clone(),
            world_transform: world,
            half_extents_m,
        });
    }
    out
}

#[derive(Debug, Clone)]
struct ClothTemplateSpec {
    kind: String,
    width_m: f32,
    height_m: f32,
}

#[derive(Debug, Clone)]
struct RawClothPanel {
    node_index: usize,
    pos: Vec3,
    tangent_dir: Vec3,
}

fn extract_cloth_fences(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
    scene: &PlmScene,
    stage_mask: Option<u32>,
) -> Vec<ClothFenceIr> {
    let templates = collect_cloth_templates(scene);
    let mut grouped: BTreeMap<(u32, u32, String), Vec<RawClothPanel>> = BTreeMap::new();
    let mut unique_pmas = BTreeSet::new();

    for comp in &scene.components {
        let is_cloth = comp.class_name.ends_with("::Cloth") || comp.class_name == "Cloth";
        if !is_cloth || comp.fields.get("Visible").is_some_and(|v| v.trim() == "0") {
            continue;
        }
        let Some(raw_mat) = comp.fields.get("Material").map(String::as_str) else {
            continue;
        };
        if is_unset_str(raw_mat, true) {
            continue;
        }
        let Some(node) = scene.node_by_id(comp.node_id) else {
            continue;
        };
        if !selective_load_mask_matches(node.unk16, stage_mask) {
            continue;
        }
        let world = scene.node_world_matrix(node.index);
        let pos = world.w_axis.truncate();
        if !pos.is_finite() {
            continue;
        }
        // Empirically verified on WRCG `.PLM` Cloth nodes: local +Y aligns with the ribbon span
        // (|dot(Y, step)| = 0.995 across 502 Panzerplatte panel pairs), while local X is the normal.
        let tangent_dir = world.y_axis.truncate().normalize_or(Vec3::Y);
        let pma_path = resolve_data_uri(raw_mat).to_ascii_uppercase();
        let template_id = comp
            .fields
            .get("Template")
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        unique_pmas.insert(pma_path.clone());
        grouped
            .entry((node.parent_id, template_id, pma_path))
            .or_default()
            .push(RawClothPanel {
                node_index: node.index,
                pos,
                tangent_dir,
            });
    }

    if grouped.is_empty() {
        return Vec::new();
    }

    let pma_list: Vec<String> = unique_pmas.into_iter().collect();
    let pma_map: BTreeMap<String, ExtractedPbrMaterial> = pma_list
        .par_iter()
        .filter_map(|pma_path| {
            let raw = fs.read_bytes_with_pkg(pma_path, pkgs).ok()?;
            let pma = read_pma(&raw).ok()?;
            let mut mat = ExtractedPbrMaterial::from_pma(pma_path.clone(), &pma);
            // `.PLM` Cloth ribbons (safety nets & striped warning tape) are always rendered
            // two-sided cutout so thin mesh/tape panels remain visible from both sides.
            mat.class = WrcgMaterialClass::PropMaskedTwoSided;
            mat.alpha_tested = true;
            mat.two_sided = true;
            Some((pma_path.clone(), mat))
        })
        .collect();

    build_cloth_fence_ribbons(scene, &templates, &pma_map, grouped)
}

fn collect_cloth_templates(scene: &PlmScene) -> BTreeMap<u32, ClothTemplateSpec> {
    let mut templates = BTreeMap::new();
    for comp in &scene.components {
        if !comp.class_name.ends_with("::ClothTemplate") && comp.class_name != "ClothTemplate" {
            continue;
        }
        let kind = scene
            .node_by_id(comp.node_id)
            .map_or_else(|| "NetCloth".to_string(), |n| n.name.clone());
        let width_m = parse_opt_positive_f32(comp.fields.get("Size X")).unwrap_or(3.0);
        let height_m = parse_opt_positive_f32(comp.fields.get("Size Y")).unwrap_or(1.2);
        templates.insert(
            comp.node_id,
            ClothTemplateSpec {
                kind,
                width_m,
                height_m,
            },
        );
    }
    templates
}

fn build_cloth_fence_ribbons(
    scene: &PlmScene,
    templates: &BTreeMap<u32, ClothTemplateSpec>,
    pma_map: &BTreeMap<String, ExtractedPbrMaterial>,
    grouped: BTreeMap<(u32, u32, String), Vec<RawClothPanel>>,
) -> Vec<ClothFenceIr> {
    let mut out = Vec::new();
    for ((parent_id, template_id, material_pma), mut panels) in grouped {
        panels.sort_by_key(|p| p.node_index);
        let spec = templates.get(&template_id);
        let kind = spec.map_or_else(|| "NetCloth".to_string(), |s| s.kind.clone());
        let panel_width_m = spec.map_or(3.0, |s| s.width_m);
        let height_m = spec.map_or(1.2, |s| s.height_m);
        let material = pma_map.get(&material_pma).cloned();
        let base_name = scene
            .node_by_id(parent_id)
            .map_or_else(|| format!("Cloth_{parent_id}"), |n| n.name.clone());

        let max_step = (panel_width_m * 2.5).max(8.0);
        let runs = split_cloth_panel_runs(&panels, max_step);
        let multi_run = runs.len() > 1;
        for (run_idx, run) in runs.into_iter().enumerate() {
            let points_wrcg_m = cloth_run_to_polyline(run, panel_width_m);
            let name = if multi_run {
                format!("{base_name}_{run_idx}")
            } else {
                base_name.clone()
            };
            out.push(ClothFenceIr {
                name,
                kind: kind.clone(),
                material_pma: material_pma.clone(),
                material: material.clone(),
                points_wrcg_m,
                height_m,
                panel_width_m,
                panel_count: run.len(),
            });
        }
    }
    out
}

fn split_cloth_panel_runs(panels: &[RawClothPanel], max_step_m: f32) -> Vec<&[RawClothPanel]> {
    if panels.is_empty() {
        return Vec::new();
    }
    let mut runs = Vec::new();
    let mut start = 0usize;
    for i in 1..panels.len() {
        if panels[i].pos.distance(panels[i - 1].pos) > max_step_m {
            runs.push(&panels[start..i]);
            start = i;
        }
    }
    runs.push(&panels[start..]);
    runs
}

fn cloth_run_to_polyline(run: &[RawClothPanel], panel_width_m: f32) -> Vec<[f32; 3]> {
    let half_w = panel_width_m * 0.5;
    if run.len() == 1 {
        let p = &run[0];
        let dir = p.tangent_dir.normalize_or(Vec3::X);
        return vec![
            (p.pos - dir * half_w).to_array(),
            (p.pos + dir * half_w).to_array(),
        ];
    }

    let mut pts = Vec::with_capacity(run.len() + 1);
    let start_dir = (run[1].pos - run[0].pos).normalize_or(run[0].tangent_dir);
    pts.push((run[0].pos - start_dir * half_w).to_array());
    for pair in run.windows(2) {
        pts.push(((pair[0].pos + pair[1].pos) * 0.5).to_array());
    }
    let last = run.len() - 1;
    let end_dir = (run[last].pos - run[last - 1].pos).normalize_or(run[last].tangent_dir);
    pts.push((run[last].pos + end_dir * half_w).to_array());
    pts
}

fn compute_model_bbox(meshes: &[crate::p3d::P3dMesh]) -> (Vec3, Vec3) {
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for m in meshes {
        if m.bbox_min.is_finite() && m.bbox_max.is_finite() {
            bmin = bmin.min(m.bbox_min);
            bmax = bmax.max(m.bbox_max);
        }
    }
    if bmin.is_finite() && bmax.is_finite() {
        (bmin, bmax)
    } else {
        (Vec3::ZERO, Vec3::ZERO)
    }
}

fn build_instance_colliders(
    asset: &ExtractedPropAsset,
    world_transform: Mat4,
) -> (Vec<PropSimpleCollider>, bool) {
    let mut simples = Vec::new();
    let mut has_tri = false;

    for shape in &asset.phys_shapes {
        if is_broken_debris_phys_shape(&shape.name) {
            continue;
        }
        match &shape.kind {
            P3dPhysShapeKind::Box { half_extents } => {
                simples.push(PropSimpleCollider::Box {
                    world_transform: world_transform * shape.local_matrix,
                    half_extents: *half_extents,
                });
            }
            P3dPhysShapeKind::Capsule {
                half_height,
                radius,
            } => {
                simples.push(PropSimpleCollider::Capsule {
                    world_transform: world_transform * shape.local_matrix,
                    half_height: *half_height,
                    radius: *radius,
                });
            }
            P3dPhysShapeKind::Convex { vertices } => {
                if let Some(collider) = convex_shape_to_box_collider(
                    vertices,
                    shape.local_matrix,
                    asset,
                    world_transform,
                ) {
                    simples.push(collider);
                }
            }
            P3dPhysShapeKind::TriangleMesh { .. } => has_tri = true,
            P3dPhysShapeKind::Unknown { .. } => {}
        }
    }

    // Synthesize primitive trunk/pole capsule or barrier box from mesh bbox when PhAc lacks one.
    if simples.is_empty()
        && !has_tri
        && let Some(synth) = synthesize_bbox_collider(asset, world_transform)
    {
        simples.push(synth);
    }

    (simples, has_tri)
}

fn is_broken_debris_phys_shape(shape_name: &str) -> bool {
    is_broken_debris_name(shape_name)
}

/// Convert a `PhAc` `PhysX` convex hull (`NXS\x01CVXM`) into a tight oriented
/// [`PropSimpleCollider::Box`] in world space, honoring `shape_local_matrix` and
/// falling back to the prop's mesh AABB only when the convex vertex cloud is empty.
fn convex_shape_to_box_collider(
    vertices: &[[f32; 3]],
    shape_local_matrix: Mat4,
    asset: &ExtractedPropAsset,
    world_transform: Mat4,
) -> Option<PropSimpleCollider> {
    let (vmin, vmax) = convex_vertices_aabb(vertices).or_else(|| {
        let bmin = asset.mesh_bbox_min;
        let bmax = asset.mesh_bbox_max;
        (bmin.is_finite() && bmax.is_finite() && (bmax - bmin).length_squared() > 1e-4)
            .then_some((bmin, bmax))
    })?;

    let half = (vmax - vmin) * 0.5;
    if !half.is_finite() {
        return None;
    }
    let max_ext = half.x.max(half.y).max(half.z);
    if !(0.04..=150.0).contains(&max_ext) {
        return None;
    }

    let local_center = (vmin + vmax) * 0.5;
    Some(PropSimpleCollider::Box {
        world_transform: world_transform
            * shape_local_matrix
            * Mat4::from_translation(local_center),
        half_extents: [half.x.max(0.03), half.y.max(0.03), half.z.max(0.03)],
    })
}

fn synthesize_bbox_collider(
    asset: &ExtractedPropAsset,
    world_transform: Mat4,
) -> Option<PropSimpleCollider> {
    let ext = (asset.mesh_bbox_max - asset.mesh_bbox_min) * 0.5;
    if ext.x <= 0.01 && ext.y <= 0.01 && ext.z <= 0.01 {
        return None;
    }
    let center = (asset.mesh_bbox_min + asset.mesh_bbox_max) * 0.5;
    let centered = world_transform * Mat4::from_translation(center);
    let upper = asset.p3d_path.to_ascii_uppercase();

    let is_tree_or_pole = [
        "TREE", "PINE", "BIRCH", "OAK", "SPRUCE", "POLE", "POST", "LAMP", "SIGN", "POTEAU",
        "ARBRE", "PYLON", "TRUNK",
    ]
    .iter()
    .any(|tok| upper.contains(tok));

    if is_tree_or_pole && ext.z >= 0.5 {
        let min_horiz = ext.x.min(ext.y).max(0.08);
        let radius = if upper.contains("TREE")
            || upper.contains("PINE")
            || upper.contains("BIRCH")
            || upper.contains("OAK")
            || upper.contains("SPRUCE")
            || upper.contains("ARBRE")
        {
            (min_horiz * 0.18).clamp(0.12, 0.45)
        } else {
            min_horiz.clamp(0.08, 0.35)
        };
        return Some(PropSimpleCollider::Capsule {
            world_transform: centered,
            half_height: (ext.z - radius).max(0.25),
            radius,
        });
    }

    let is_barrier = ["BARRIER", "FENCE", "WALL", "GUARDRAIL", "BLOCK"]
        .iter()
        .any(|tok| upper.contains(tok));
    if is_barrier {
        return Some(PropSimpleCollider::Box {
            world_transform: centered,
            half_extents: [ext.x.max(0.05), ext.y.max(0.05), ext.z.max(0.05)],
        });
    }

    None
}

struct TextureCollectInput<'a> {
    raw_plm: &'a [u8],
    fs: &'a WrcgFs,
    pkgs: Option<&'a PkgCollection>,
    prm_assets: &'a [ExtractedPrmAsset],
    prop_catalog: &'a BTreeMap<String, ExtractedPropAsset>,
    decals: &'a [PlacedDecalInstance],
    cloth_fences: &'a [ClothFenceIr],
    terrain_layers: &'a [PlmTerrainLayer],
}

fn collect_textures_by_role(input: &TextureCollectInput<'_>) -> BTreeMap<TextureRole, Vec<String>> {
    let mut sets: BTreeMap<TextureRole, BTreeSet<String>> = BTreeMap::new();
    let mut insert = |role: TextureRole, raw: &str| {
        if !raw.trim().is_empty() {
            sets.entry(role)
                .or_default()
                .insert(normalize_ptx_virtual_path(raw));
        }
    };

    for asset in input.prm_assets {
        for mat in &asset.materials {
            record_extracted_material_textures(mat, &mut insert);
        }
        // Also capture secondary procedural-road maps (`MaterialMap1`/`MaterialMap2`/`MaterialTireMap`).
        for rmat in &asset.prm.materials {
            for key in ["MaterialMap1", "MaterialMap2", "MaterialTireMap"] {
                if let Some(p) = rmat.str_prop(key) {
                    insert(TextureRole::Diffuse, p);
                }
            }
            for key in ["NormalMap1", "NormalMap2", "NormalTireMap"] {
                if let Some(p) = rmat.str_prop(key) {
                    insert(TextureRole::Normal, p);
                }
            }
            for key in ["MaterialIORMap1", "MaterialIORMap2", "MaterialIORTireMap"] {
                if let Some(p) = rmat.str_prop(key) {
                    insert(TextureRole::StructureIor, p);
                }
            }
        }
    }
    for prop in input.prop_catalog.values() {
        for mat in prop.materials_by_pma.values() {
            record_extracted_material_textures(mat, &mut insert);
        }
    }
    for decal in input.decals {
        record_extracted_material_textures(&decal.material, &mut insert);
    }
    for fence in input.cloth_fences {
        if let Some(mat) = &fence.material {
            record_extracted_material_textures(mat, &mut insert);
        }
    }
    for layer in input.terrain_layers {
        if let Some(p) = &layer.diffuse_map {
            insert(TextureRole::Diffuse, p);
        }
        if let Some(p) = &layer.normal_map {
            insert(TextureRole::Normal, p);
        }
    }
    for (role, path) in extract_plm_terrain_textures(input.raw_plm, input.fs, input.pkgs) {
        sets.entry(role).or_default().insert(path);
    }

    sets.into_iter()
        .map(|(role, set)| {
            let mut list: Vec<String> = set.into_iter().collect();
            list.sort_by(|a, b| {
                texture_sort_priority(a)
                    .cmp(&texture_sort_priority(b))
                    .then_with(|| a.cmp(b))
            });
            (role, list)
        })
        .collect()
}

fn record_extracted_material_textures(
    mat: &ExtractedPbrMaterial,
    insert: &mut impl FnMut(TextureRole, &str),
) {
    if let Some(p) = &mat.diffuse_map {
        insert(TextureRole::Diffuse, p);
    }
    if let Some(p) = &mat.normal_map {
        insert(TextureRole::Normal, p);
    }
    if let Some(p) = &mat.ior_map {
        insert(TextureRole::StructureIor, p);
    }
    if let Some(p) = &mat.emissive_map {
        insert(TextureRole::Emissive, p);
    }
}

/// Scan the `.PLM` string table for `TEXTURES/TERRAIN/.../*.PTX` entries and classify each into
/// its [`TextureRole`] (`Diffuse` / `Normal` / `StructureIor` / `Emissive`).
fn extract_plm_terrain_textures(
    raw_plm: &[u8],
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
) -> Vec<(TextureRole, String)> {
    const PLM_HDR_LEN: usize = 0x80;
    if raw_plm.len() < PLM_HDR_LEN || &raw_plm[0..4] != b"PLMB" {
        return Vec::new();
    }
    let str_size = LittleEndian::read_u32(&raw_plm[48..52]) as usize;
    let str_end = (PLM_HDR_LEN + str_size).min(raw_plm.len());
    let str_table = &raw_plm[PLM_HDR_LEN..str_end];

    let mut out = Vec::new();
    for raw_entry in str_table.split(|&b| b == 0) {
        let Ok(text) = std::str::from_utf8(raw_entry) else {
            continue;
        };
        let trimmed = text.trim();
        if trimmed.len() < 12 {
            continue;
        }
        let norm_slashes = trimmed.replace('\\', "/");
        let upper = norm_slashes.to_ascii_uppercase();
        if !upper.contains("TEXTURES/TERRAIN/")
            || !Path::new(&upper)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("ptx"))
        {
            continue;
        }

        let resolved = resolve_terrain_ptx_path(&norm_slashes, fs, pkgs);
        let role = classify_ptx_role(&resolved);
        out.push((role, resolved));
    }
    out
}

fn resolve_terrain_ptx_path(raw: &str, fs: &WrcgFs, pkgs: Option<&PkgCollection>) -> String {
    let direct = resolve_data_uri(raw).to_ascii_uppercase();
    let candidates = if direct.starts_with("WIN32/GRAPH/") {
        vec![direct]
    } else if let Some(rest) = direct.strip_prefix("WIN32/") {
        vec![direct.clone(), format!("WIN32/GRAPH/{rest}")]
    } else {
        vec![
            format!("WIN32/GRAPH/{direct}"),
            format!("WIN32/{direct}"),
            direct,
        ]
    };

    for cand in &candidates {
        if fs.resolve(cand).is_some() || pkgs.is_some_and(|p| p.find_entry(cand).is_some()) {
            return cand.clone();
        }
    }
    candidates.into_iter().next().unwrap_or_default()
}

fn classify_ptx_role(upper_path: &str) -> TextureRole {
    let stem = Path::new(upper_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(upper_path);
    if stem.ends_with("_NRM") || stem.ends_with("_NORMAL") {
        TextureRole::Normal
    } else if stem.ends_with("_IOR") || stem.ends_with("_ORM") {
        TextureRole::StructureIor
    } else if stem.ends_with("_EMI") || stem.ends_with("_EMISSIVE") {
        TextureRole::Emissive
    } else {
        TextureRole::Diffuse
    }
}

/// Priority ordering for `textures_by_role`:
/// 0 = road textures, 1 = terrain textures, 2 = general props/decals, 3 = crowd/character textures.
fn texture_sort_priority(upper_path: &str) -> u8 {
    if [
        "CHARACTERS/",
        "PUBLIC",
        "HAIR",
        "CLOTHES",
        "MARSHAL",
        "MEDIC",
    ]
    .iter()
    .any(|tok| upper_path.contains(tok))
    {
        return 3;
    }
    if ["ROADS_PROCEDURAL", "/ROADS/", "ASPHALT", "TARMAC"]
        .iter()
        .any(|tok| upper_path.contains(tok))
    {
        return 0;
    }
    if ["TEXTURES/TERRAIN", "TERRAIN", "GRASS", "GRAVEL"]
        .iter()
        .any(|tok| upper_path.contains(tok))
    {
        return 1;
    }
    2
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const DEFAULT_WRCG_INSTALL: &str =
        r"D:\SteamLibrary\steamapps\common\WRC Generations - The FIA WRC Official Game";

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
    }

    #[test]
    fn extract_stage_panzerplatte_direct_ir() {
        let root = workspace_root();
        let cache_root = root.join("work").join("wrcg_fs");
        let install_root = PathBuf::from(DEFAULT_WRCG_INSTALL);
        if !cache_root
            .join("WIN32/LEVELS/SSS_DE_PANZERPLATTE/SSS_DE_PANZERPLATTE.PLM")
            .is_file()
            && !install_root.join("WIN32/PKG").is_dir()
        {
            eprintln!("Skipping Panzerplatte stage extraction test (missing cache & install)");
            return;
        }

        let fs = WrcgFs::new(install_root, cache_root);
        let ir = extract_stage_from_wrcg(&fs, "SSS_DE_PANZERPLATTE", Some("SS1_TrackSpline"))
            .expect("extract SSS_DE_PANZERPLATTE");

        assert_eq!(ir.level, "SSS_DE_PANZERPLATTE");
        assert_eq!(ir.plm_version, 16);
        assert_eq!(ir.plm_node_count, 7232);
        assert_eq!(ir.route_info.spline_name, "SS1_TrackSpline");
        assert!(
            ir.route_length_m() > 1500.0,
            "Expected Panzerplatte route > 1500 m, got {:.1} m",
            ir.route_length_m()
        );
        assert_eq!(
            ir.route_centerline.len(),
            ir.route_length_m().round() as usize + 1
        );

        let road_prms = ir
            .prm_assets
            .iter()
            .filter(|a| a.kind == PrmSourceKind::Road)
            .count();
        assert_eq!(road_prms, 48, "Expected 48 ROADBUILDSTEP PRMs");
        assert_eq!(
            ir.total_phys_triangles(),
            143_488,
            "Expected exact 143,488 ROADBUILDSTEP PhysX tris on Panzerplatte"
        );
        // Regression: PRM section transforms are node-local; PLM node `Road_10` sits at
        // (-9.3355, -13.4016) so extraction must compose its world matrix or road meshes,
        // collision, and grass road-clearance masks drift ~13 m from legacy/game truth.
        let road10 = ir
            .prm_assets
            .iter()
            .find(|a| a.node_id == Some(3_510_040_261))
            .expect("ROAD_10.3510040261 PRM asset");
        let w = road10.prm.sections[0].transform.w_axis;
        assert!(
            (w.x + 9.3355).abs() < 1e-3 && (w.y + 13.4016).abs() < 1e-3,
            "ROAD_10 PRM must compose PLM node world translation, got w_axis={w:?}"
        );
        let officials = ir
            .wrcg_spectators
            .iter()
            .filter(|s| !s.seated && is_wrcg_official_name(&s.node_name))
            .count();
        assert_eq!(
            ir.standing_spectator_count() - officials,
            4745,
            "Expected 3,192 Public* + 1,553 Spectator* Panzerplatte PLM nodes"
        );
        assert_eq!(
            officials, 46,
            "Expected 46 non-Public_* Panzerplatte event officials"
        );
        assert_eq!(ir.standing_spectator_count(), 4791);
        let seated = ir.wrcg_spectators.iter().filter(|s| s.seated).count();
        assert_eq!(
            seated, 14,
            "Expected 14 WRCG START_ZONE/CHAISE table chairs"
        );
        assert!(
            !ir.wrcg_spectators.iter().any(|s| {
                s.group.eq_ignore_ascii_case("sound") || s.node_name.eq_ignore_ascii_case("sound")
            }),
            "WRCG crowd sound emitters must never be extracted as spectators"
        );
        verify_panzerplatte_props_decals_and_textures(&fs, &ir);
    }

    #[test]
    fn wrcg_spectator_ancestor_filter_matches_stage_graph_and_excludes_sound() {
        // Standalone stage graph with a nested `Sound` group is skipped.
        assert!(wrcg_spectator_ancestors_allow(
            &["Public_Man", "SS4/ES2_SS4_GRAPH"],
            true,
            false
        ));
        assert!(!wrcg_spectator_ancestors_allow(
            &["Public_Man", "Sound", "SS4/ES2_SS4_GRAPH"],
            true,
            false
        ));
        // Shared `SSS_*` stages accept `Public_Newgen` without a `<tag>/..._GRAPH` ancestor.
        assert!(wrcg_spectator_ancestors_allow(
            &["Public_Man", "Public_Newgen", "DE_SSS_GRAPH"],
            true,
            true
        ));
        assert!(wrcg_spectator_ancestors_allow(
            &["Static", "Public_Newgen", "DE_SSS_GRAPH"],
            false,
            true
        ));
        assert!(!wrcg_spectator_ancestors_allow(
            &["Public_Man", "Other_Stage"],
            true,
            false
        ));
        // `Sound` ancestors also exclude shared-graph spectators.
        assert!(!wrcg_spectator_ancestors_allow(
            &["Static", "Sound", "Public_Newgen", "DE_SSS_GRAPH"],
            false,
            true
        ));
    }

    fn assert_panzerplatte_prop_counts(props: &[PlacedPropInstance]) {
        // 363 visible dynamic node props - 45 unplaced `(0,0,0)` RailClone/vegetation template
        // prototypes - 17 night-only `Light_night` `CONSTRUCTION_LIGHT` nodes (`unk16 ==
        // 0x0800_0000`) + 1,060 baked SoA static props + 27 parked `Car 18` `PublicComponent`
        // vehicles = 1,388 (512 hidden `Visible == 0` spectator pool templates are also skipped).
        assert_eq!(
            props.len(),
            1388,
            "Expected 1,388 visible daytime prop instances"
        );
        assert!(
            !props
                .iter()
                .any(|p| p.psi_path.contains("CONSTRUCTION_LIGHT")),
            "Night-only CONSTRUCTION_LIGHT props should be excluded from daytime extracts"
        );
        assert!(
            props
                .iter()
                .all(|p| p.is_static_baked || p.world_transform.w_axis.truncate().length() >= 1e-2),
            "Unplaced (0,0,0) template Mesh nodes should be excluded from prop_instances"
        );
        assert!(
            !props.iter().any(|p| p.psi_path.contains("PUBLIC_WRC10")),
            "Hidden Visible=0 spectator pool templates should be excluded from prop_instances"
        );
        assert!(
            props
                .iter()
                .any(|p| p.psi_path.ends_with("ARK_YELLOW.PSI") && p.is_static_baked),
            "Expected baked SoA start arch ARK_YELLOW.PSI in prop_instances"
        );
    }

    fn verify_panzerplatte_props_decals_and_textures(fs: &WrcgFs, ir: &StageSourceIr) {
        assert_panzerplatte_prop_counts(&ir.prop_instances);
        assert!(
            ir.decals.len() >= 600,
            "Expected >= 600 placed decals (SoA + node + puddle), got {}",
            ir.decals.len()
        );
        assert_eq!(ir.terrain_layers.len(), 11);
        assert!((ir.terrain_tiling - 6.0).abs() < 1e-4);

        let pkgs = fs.open_pkg_collection().ok();
        let arch_asset = ir
            .prop_catalog
            .values()
            .find(|a| a.psi_path.ends_with("ARK_YELLOW.PSI"))
            .expect("ARK_YELLOW.PSI in prop_catalog");
        let arch_sections = load_prop_lod0_render_sections(fs, pkgs.as_ref(), arch_asset).unwrap();
        assert_eq!(arch_sections.len(), 1);
        assert_eq!(arch_sections[0].indices.len() / 3, 2644);
        assert_eq!(
            cooked_texture_object_name(
                "DATA:/GRAPH/TEXTURES/TERRAIN/GRASS/GRASS_01_DIFF.PTX",
                TextureRole::Diffuse
            ),
            "T_GRASS_01_DIFF"
        );
        assert_eq!(
            cooked_texture_object_name(
                "DATA:/GRAPH/ROADS_PROCEDURAL/TARMAC/TEXTURES/WS_TARMAC_CLEAN_IOR.PTX",
                TextureRole::StructureIor
            ),
            "T_WS_TARMAC_CLEAN_IOR_L"
        );
        assert!(!ir.prop_catalog.is_empty());
        assert!(ir.total_simple_colliders() > 0);
        let diffuses = &ir.textures_by_role[&TextureRole::Diffuse];
        let normals = &ir.textures_by_role[&TextureRole::Normal];
        let iors = &ir.textures_by_role[&TextureRole::StructureIor];
        assert!(!diffuses.is_empty() && !normals.is_empty() && !iors.is_empty());
        assert!(
            diffuses
                .iter()
                .any(|p| p.contains("ASPHALT") || p.contains("TARMAC")),
            "Expected ASPHALT/TARMAC road diffuse textures in textures_by_role"
        );
        assert!(
            diffuses
                .iter()
                .any(|p| p.contains("TEXTURES/TERRAIN/") && p.contains("GRASS")),
            "Expected TERRAIN/GRASS diffuse textures from .PLM in textures_by_role"
        );
        assert!(
            normals
                .iter()
                .any(|p| p.contains("TEXTURES/TERRAIN/") && p.ends_with("_NRM.PTX")),
            "Expected TERRAIN normal textures from .PLM in textures_by_role"
        );
        assert!(
            texture_sort_priority(&diffuses[0]) <= 1,
            "First diffuse texture should be road/terrain, got '{}'",
            diffuses[0]
        );
        eprintln!(
            "SSS_DE_PANZERPLATTE IR stats: props={} ({} unique, static={}, colored={}), decals={}, terrain_layers={}, veg_types={}, lights={}, pacenotes={}, simple_colliders={}, unique_ptx={} (diff={}, nrm={}, ior={})",
            ir.prop_instances.len(),
            ir.prop_catalog.len(),
            ir.prop_instances
                .iter()
                .filter(|p| p.is_static_baked)
                .count(),
            ir.prop_instances
                .iter()
                .filter(|p| p.custom_color.is_some())
                .count(),
            ir.decals.len(),
            ir.terrain_layers.len(),
            ir.vegetation_types.len(),
            ir.lights.len(),
            ir.pacenotes.len(),
            ir.total_simple_colliders(),
            ir.total_unique_textures(),
            diffuses.len(),
            normals.len(),
            iors.len(),
        );
        verify_panzerplatte_checkpoint_b_features(fs, ir);
    }

    fn verify_panzerplatte_checkpoint_b_features(fs: &WrcgFs, ir: &StageSourceIr) {
        // 1. Per-instance custom colors on hospitality tents (vivid blue & orange-yellow)
        let colored_tents = ir
            .prop_instances
            .iter()
            .filter(|p| p.psi_path.ends_with("TENT_01_03.PSI") && p.custom_color.is_some())
            .count();
        assert!(
            colored_tents >= 15,
            "Expected >= 15 colored TENT_01_03.PSI instances, got {colored_tents}"
        );

        // 2. Multi-slot national flag materials (BE/UK flags keep slot 0 country PMA + slot 1 pole)
        let pkgs = fs.open_pkg_collection().ok();
        let flag_be = ir
            .prop_catalog
            .values()
            .find(|a| a.psi_path.ends_with("FLAG_01_METAL_BE.PSI"))
            .expect("FLAG_01_METAL_BE.PSI in prop_catalog");
        let flag_secs = load_prop_lod0_render_sections(fs, pkgs.as_ref(), flag_be).unwrap();
        assert_eq!(flag_secs.len(), 2);
        assert!(
            flag_secs[0]
                .pma_path
                .as_deref()
                .is_some_and(|p| p.ends_with("FLAG_01_BE.PMA"))
        );

        // 3. PLM artist-placed lights (62 Omni + 34 Spot = 96), authoritative pacenotes (22), & veg types (23)
        assert_eq!(ir.lights.len(), 96);
        assert_eq!(ir.pacenotes.len(), 22);
        assert_eq!(ir.pacenotes[0].name, "DE_SSS_PN00");
        assert!((ir.pacenotes[0].s_m - 7.5).abs() < 2.0);
        assert!(ir.pacenotes[0].tokens.iter().any(|t| t == "SQUARE_LEFT"));
        assert_eq!(ir.vegetation_types.len(), 23);
        assert!(
            ir.vegetation_types
                .iter()
                .any(|v| v.index == 7 && v.name == "spreadmaple")
        );

        // 4. Cloth spectator safety-net & striped-tape ribbons (DE_FENCE + TAPE_STRIPED)
        verify_panzerplatte_cloth_fences(ir);

        // 5. RigidBody / WrcRigidBody / BreakableRigidBody metadata & intact non-BREAK PhAc boxes
        verify_panzerplatte_prop_physics_and_intact_boxes(fs, ir);
    }

    fn verify_panzerplatte_prop_physics_and_intact_boxes(fs: &WrcgFs, ir: &StageSourceIr) {
        let dyn_counts = |needle: &str| {
            ir.prop_instances
                .iter()
                .filter(|p| p.psi_path.contains(needle) && ir.is_prop_dynamic(p))
                .count()
        };
        assert_eq!(
            dyn_counts("STICK02.PSI"),
            565,
            "Expected 565 placed SoA dynamic STICK02.PSI instances (6 origin template nodes skipped)"
        );
        assert_eq!(
            dyn_counts("BARRIER_CROWD.PSI"),
            40,
            "Expected 40 placed dynamic BARRIER_CROWD.PSI instances (3 origin template nodes skipped)"
        );
        assert_eq!(dyn_counts("HAYSTACK.PSI"), 25);
        assert_eq!(dyn_counts("CMN_HAYSTACK_ADAC.PSI"), 17);
        assert_eq!(dyn_counts("CMN_WHITE_PLASTIC_HAYBALL.PSI"), 1);
        assert_eq!(dyn_counts("CMN_BALISE_RW_01.PSI"), 2);
        assert_eq!(dyn_counts("FR_PANEL_T02.PSI"), 1);
        assert_eq!(dyn_counts("SIGN_PANELY_"), 16);
        assert_eq!(dyn_counts("FLAG_01_METAL_"), 34);
        assert_eq!(dyn_counts("SIGN_REDWHITE_ARROW_BRK.PSI"), 46);

        // Static props must stay non-dynamic with authored mass.
        let wall = ir
            .prop_instances
            .iter()
            .find(|p| p.psi_path.ends_with("SMALL_WALL_STONE_02.PSI"))
            .expect("SMALL_WALL_STONE_02.PSI");
        assert!(!ir.is_prop_dynamic(wall));
        assert_eq!(ir.prop_mass_kg(wall), Some(1000.0));

        // Kinematic haystack with Can Be Broken = 1 is flagged dynamic + breakable with 1500 kg.
        let hay = ir
            .prop_instances
            .iter()
            .find(|p| p.psi_path.ends_with("HAYSTACK.PSI"))
            .expect("HAYSTACK.PSI");
        let hay_meta = ir.prop_physics_for(hay).expect("HAYSTACK physics meta");
        assert!(hay_meta.is_dynamic && hay_meta.is_breakable);
        assert_eq!(hay_meta.kind, WrcgRigidBodyKind::Wrc);
        assert_eq!(hay_meta.body_type.as_deref(), Some("Kinematic"));
        assert_eq!(hay_meta.mass_kg, Some(1500.0));

        // Dynamic sign uses WrcRigidBody 12 kg + intact non-BREAK local box.
        let sign = ir
            .prop_instances
            .iter()
            .find(|p| p.psi_path.ends_with("SIGN_PANELY_RED_LEFT.PSI"))
            .expect("SIGN_PANELY_RED_LEFT.PSI");
        assert!(ir.is_prop_dynamic(sign));
        assert_eq!(ir.prop_mass_kg(sign), Some(12.0));
        assert_eq!(ir.intact_local_boxes_for(sign).len(), 1);

        // Intact non-BREAK PhAc filtering on real ROADSIDE BANNER & SIGN_REDWHITE_ARROW_BRK:
        // must drop fractured `_01_Break_RB`/`_02_Break_RB`/`_03_Break_RB` shapes and keep `_OK_RB`.
        let banner_inst = ir
            .prop_instances
            .iter()
            .find(|p| p.psi_path.ends_with("CMN_BANNER_PIRELLI.PSI"))
            .expect("CMN_BANNER_PIRELLI.PSI");
        assert!(ir.is_prop_dynamic(banner_inst));
        assert_eq!(ir.prop_mass_kg(banner_inst), Some(5.0));
        let banner_meta = ir.prop_physics_for(banner_inst).unwrap();
        assert_eq!(banner_meta.kind, WrcgRigidBodyKind::WrcBreakable);
        let banner_asset = ir
            .prop_catalog
            .get(&banner_inst.psi_path)
            .expect("CMN_BANNER_PIRELLI asset");
        assert_eq!(banner_asset.phys_shapes.len(), 1);
        assert!(!is_broken_debris_name(&banner_asset.phys_shapes[0].name));
        let banner_boxes = banner_asset.intact_local_boxes();
        assert_eq!(banner_boxes.len(), 1);
        assert!((banner_boxes[0].half_extents[0] - 1.543).abs() < 0.05);
        assert!((banner_boxes[0].half_extents[2] - 0.7005).abs() < 0.05);

        let arrow_asset = ir
            .prop_catalog
            .values()
            .find(|a| a.psi_path.ends_with("SIGN_REDWHITE_ARROW_BRK.PSI"))
            .expect("SIGN_REDWHITE_ARROW_BRK asset");
        assert_eq!(arrow_asset.phys_shapes.len(), 1);
        assert_eq!(arrow_asset.intact_local_boxes().len(), 1);

        // Verify raw P3D retains all 4 PhAc shapes while intact_phys_shapes/intact_local_boxes keeps 1.
        let pkgs = fs.open_pkg_collection().ok();
        let raw_banner = fs
            .read_bytes_with_pkg(&banner_asset.p3d_path, pkgs.as_ref())
            .expect("read ROADSIDE BANNER.P3D");
        let model = read_p3d(&raw_banner).expect("parse ROADSIDE BANNER.P3D");
        let raw_shape_count: usize = model.nodes.iter().map(|n| n.phys_shapes.len()).sum();
        assert_eq!(raw_shape_count, 4);
        assert_eq!(model.intact_phys_shapes().len(), 1);
        assert_eq!(model.intact_local_boxes().len(), 1);
    }

    fn verify_panzerplatte_cloth_fences(ir: &StageSourceIr) {
        assert!(
            !ir.cloth_fences.is_empty(),
            "Expected cloth fences on SSS_DE_PANZERPLATTE"
        );
        let total_panels: usize = ir.cloth_fences.iter().map(|f| f.panel_count).sum();
        assert_eq!(
            total_panels, 554,
            "Expected all 554 .PLM Cloth panels on SSS_DE_PANZERPLATTE"
        );

        let mut net_panels = 0usize;
        let mut tape_panels = 0usize;
        for f in &ir.cloth_fences {
            assert!(
                f.points_wrcg_m.len() >= 2,
                "ClothFenceIr '{}' must have >= 2 polyline vertices",
                f.name
            );
            assert_eq!(f.points_wrcg_m.len(), f.panel_count + 1);
            assert!(f.height_m.is_finite() && f.height_m > 0.0);
            assert!(f.panel_width_m.is_finite() && f.panel_width_m > 0.0);
            for pt in &f.points_wrcg_m {
                assert!(
                    pt.iter().all(|v| v.is_finite()),
                    "Non-finite vertex in cloth fence '{}'",
                    f.name
                );
            }
            for seg in f.points_wrcg_m.windows(2) {
                let d = Vec3::from_array(seg[0]).distance(Vec3::from_array(seg[1]));
                assert!(
                    d > 0.25 && d < f.panel_width_m * 3.0,
                    "Unexpected cloth fence segment length {d:.2} m in '{}' (panel_width={})",
                    f.name,
                    f.panel_width_m
                );
            }
            let mat = f
                .material
                .as_ref()
                .unwrap_or_else(|| panic!("Missing parsed .PMA material for '{}'", f.material_pma));
            assert_eq!(mat.class, WrcgMaterialClass::PropMaskedTwoSided);
            assert!(mat.alpha_tested && mat.two_sided);
            assert!(
                mat.diffuse_map.is_some(),
                "Expected diffuse map on cloth fence '{}'",
                f.material_pma
            );

            if f.material_pma.ends_with("DE_FENCE.PMA") {
                assert_eq!(f.kind, "NetCloth");
                assert!((f.height_m - 1.2).abs() < 1e-4);
                assert!((f.panel_width_m - 3.0).abs() < 1e-4);
                net_panels += f.panel_count;
            } else if f.material_pma.ends_with("TAPE_STRIPED.PMA") {
                assert_eq!(f.kind, "TapeCloth");
                assert!((f.height_m - 0.1).abs() < 1e-4);
                assert!((f.panel_width_m - 3.0).abs() < 1e-4);
                tape_panels += f.panel_count;
            }
        }
        assert_eq!(net_panels, 486, "Expected 486 DE_FENCE NetCloth panels");
        assert_eq!(tape_panels, 68, "Expected 68 TAPE_STRIPED TapeCloth panels");

        let diffuses = &ir.textures_by_role[&TextureRole::Diffuse];
        for f in &ir.cloth_fences {
            let mat = f.material.as_ref().unwrap();
            let diff = normalize_ptx_virtual_path(mat.diffuse_map.as_deref().unwrap());
            assert!(
                diffuses.contains(&diff),
                "Expected cloth fence diffuse '{diff}' (from '{}') in ir.textures_by_role",
                f.material_pma
            );
        }
        let mut unique_cloth_mats = BTreeMap::new();
        for f in &ir.cloth_fences {
            if let Some(m) = &f.material {
                unique_cloth_mats.entry(f.material_pma.clone()).or_insert(m);
            }
        }
        for (pma, m) in &unique_cloth_mats {
            eprintln!(
                "  cloth mat {pma}: class={:?} alpha={} two_sided={} diff={:?} nrm={:?} ior={:?} uv={:?}",
                m.class,
                m.alpha_tested,
                m.two_sided,
                m.diffuse_map,
                m.normal_map,
                m.ior_map,
                m.uv_tiling,
            );
        }
        eprintln!(
            "SSS_DE_PANZERPLATTE cloth fences: ribbons={} (panels={}, net={}, tape={})",
            ir.cloth_fences.len(),
            total_panels,
            net_panels,
            tape_panels,
        );
    }

    #[test]
    fn cloth_fence_local_axis_and_single_panel_geometry() {
        // Verify synthetic single-panel and multi-panel polyline conversion invariants.
        let single = [RawClothPanel {
            node_index: 0,
            pos: Vec3::new(10.0, 20.0, 5.0),
            tangent_dir: Vec3::Y,
        }];
        let pts_single = cloth_run_to_polyline(&single, 3.0);
        assert_eq!(pts_single.len(), 2);
        assert!((Vec3::from_array(pts_single[0]) - Vec3::new(10.0, 18.5, 5.0)).length() < 1e-5);
        assert!((Vec3::from_array(pts_single[1]) - Vec3::new(10.0, 21.5, 5.0)).length() < 1e-5);

        let multi = [
            RawClothPanel {
                node_index: 0,
                pos: Vec3::new(1.5, 0.0, 2.0),
                tangent_dir: Vec3::X,
            },
            RawClothPanel {
                node_index: 1,
                pos: Vec3::new(4.5, 0.0, 2.0),
                tangent_dir: Vec3::X,
            },
            RawClothPanel {
                node_index: 2,
                pos: Vec3::new(7.5, 0.0, 2.0),
                tangent_dir: Vec3::X,
            },
        ];
        let pts_multi = cloth_run_to_polyline(&multi, 3.0);
        assert_eq!(pts_multi.len(), 4);
        assert!((pts_multi[0][0] - 0.0).abs() < 1e-5);
        assert!((pts_multi[1][0] - 3.0).abs() < 1e-5);
        assert!((pts_multi[2][0] - 6.0).abs() < 1e-5);
        assert!((pts_multi[3][0] - 9.0).abs() < 1e-5);

        // Empirically verify which local axis of Panzerplatte's .PLM Cloth nodes aligns with
        // consecutive sibling panel steps (`c_{i+1} - c_i`).
        let plm_path = workspace_root()
            .join("work/wrcg_fs/WIN32/LEVELS/SSS_DE_PANZERPLATTE/SSS_DE_PANZERPLATTE.PLM");
        if !plm_path.is_file() {
            return;
        }
        let scene = read_plm(&fs::read(plm_path).unwrap()).unwrap();
        let mut by_parent: BTreeMap<u32, Vec<(usize, Mat4)>> = BTreeMap::new();
        for comp in &scene.components {
            if (comp.class_name.ends_with("::Cloth") || comp.class_name == "Cloth")
                && let Some(node) = scene.node_by_id(comp.node_id)
            {
                by_parent
                    .entry(node.parent_id)
                    .or_default()
                    .push((node.index, scene.node_world_matrix(node.index)));
            }
        }
        let mut sum_dot_x = 0.0f32;
        let mut sum_dot_y = 0.0f32;
        let mut pairs = 0usize;
        for (_, mut group) in by_parent {
            group.sort_by_key(|(idx, _)| *idx);
            for w in group.windows(2) {
                let p0 = w[0].1.w_axis.truncate();
                let p1 = w[1].1.w_axis.truncate();
                let d = p1 - p0;
                let len = d.length();
                if len > 0.5 && len < 6.0 {
                    let step = d / len;
                    let x = w[0].1.x_axis.truncate().normalize_or_zero();
                    let y = w[0].1.y_axis.truncate().normalize_or_zero();
                    sum_dot_x += x.dot(step).abs();
                    sum_dot_y += y.dot(step).abs();
                    pairs += 1;
                }
            }
        }
        assert!(pairs > 100);
        let mean_x = sum_dot_x / pairs as f32;
        let mean_y = sum_dot_y / pairs as f32;
        assert!(
            mean_y > 0.95 && mean_x < 0.1,
            "Expected Cloth local +Y axis along fence span (got mean_x={mean_x:.4}, mean_y={mean_y:.4})"
        );
    }

    #[test]
    fn convex_phac_shapes_emit_oriented_box_colliders() {
        // 1. Synthetic convex hull with off-origin vertices + rotated shape local_matrix +
        //    translated world_transform: verify exact oriented center and half-extents (never 2x).
        let verts = vec![
            [1.0, 2.0, 0.0],
            [3.0, 2.0, 0.0],
            [1.0, 6.0, 0.0],
            [3.0, 6.0, 0.0],
            [1.0, 2.0, 1.5],
            [3.0, 6.0, 1.5],
        ];
        // Local AABB is [1..3, 2..6, 0..1.5] -> center = (2, 4, 0.75), half_extents = (1, 2, 0.75).
        let shape_local = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let world_xf = Mat4::from_translation(Vec3::new(100.0, 50.0, 10.0));
        let asset = ExtractedPropAsset {
            psi_path: "TEST_ROCK.PSI".to_string(),
            p3d_path: "TEST_ROCK.P3D".to_string(),
            psi_bindings: BTreeMap::new(),
            psi_bindings_by_slot: BTreeMap::new(),
            materials_by_node: BTreeMap::new(),
            materials_by_pma: BTreeMap::new(),
            mesh_bbox_min: Vec3::ZERO,
            mesh_bbox_max: Vec3::ZERO,
            mesh_count: 1,
            phys_shapes: vec![crate::p3d::P3dPhysShape {
                name: "Convex_$PHYS_$CBLO_Rock".to_string(),
                local_matrix: shape_local,
                skin_width: 0.02,
                kind: P3dPhysShapeKind::Convex { vertices: verts },
            }],
        };

        let (simples, has_tri) = build_instance_colliders(&asset, world_xf);
        assert!(!has_tri);
        assert_eq!(simples.len(), 1);
        match &simples[0] {
            PropSimpleCollider::Box {
                world_transform,
                half_extents,
            } => {
                assert!((half_extents[0] - 1.0).abs() < 1e-5);
                assert!((half_extents[1] - 2.0).abs() < 1e-5);
                assert!((half_extents[2] - 0.75).abs() < 1e-5);
                // Rotated +90 deg around Z: (2, 4, 0.75) -> (-4, 2, 0.75), then + (100, 50, 10)
                let center = world_transform.w_axis.truncate();
                assert!((center - Vec3::new(96.0, 52.0, 10.75)).length() < 1e-4);
            }
            other @ PropSimpleCollider::Capsule { .. } => {
                panic!("Expected PropSimpleCollider::Box, got {other:?}")
            }
        }

        // 2. Empty convex vertex list falls back to mesh_bbox (still honoring shape.local_matrix).
        let mut fallback_asset = asset.clone();
        fallback_asset.mesh_bbox_min = Vec3::new(-0.5, -1.0, 0.0);
        fallback_asset.mesh_bbox_max = Vec3::new(0.5, 1.0, 1.2);
        fallback_asset.phys_shapes[0].kind = P3dPhysShapeKind::Convex {
            vertices: Vec::new(),
        };
        let (fb_simples, _) = build_instance_colliders(&fallback_asset, Mat4::IDENTITY);
        assert_eq!(fb_simples.len(), 1);
        match &fb_simples[0] {
            PropSimpleCollider::Box { half_extents, .. } => {
                assert!((half_extents[0] - 0.5).abs() < 1e-5);
                assert!((half_extents[1] - 1.0).abs() < 1e-5);
                assert!((half_extents[2] - 0.6).abs() < 1e-5);
            }
            other @ PropSimpleCollider::Capsule { .. } => {
                panic!("Expected fallback Box, got {other:?}")
            }
        }

        verify_cached_convex_prop_colliders();
    }

    fn verify_cached_convex_prop_colliders() {
        // Real cached oracle: Panzerplatte rocks, haystacks, and crowd/plastic barriers all
        // use PhAc Convex (CVXM) and must emit non-empty oriented Box colliders matching mesh scale.
        let win32_graph = workspace_root().join("work/wrcg_fs/WIN32/GRAPH");
        if !win32_graph.is_dir() {
            return;
        }
        let targets = [
            "ROCK_MOSSY_SIFOC.P3D",
            "MOUNTAIN_ROCK_04.P3D",
            "HAYSTACK.P3D",
            "CMN_HAYSTACK_ADAC.P3D",
            "CMN_WHITE_PLASTIC_HAYBALL.P3D",
            "BARRIER_CROWD.P3D",
            "PLASTICBLOCKER.P3D",
        ];
        let mut found = 0usize;
        let mut stack = vec![win32_graph];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(dir).unwrap() {
                let p = entry.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                    continue;
                }
                let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if !targets.iter().any(|t| t.eq_ignore_ascii_case(fname)) {
                    continue;
                }
                let model = read_p3d(&fs::read(&p).unwrap()).unwrap();
                let (bmin, bmax) = compute_model_bbox(&model.meshes);
                let shapes = model.intact_phys_shapes();
                let prop = ExtractedPropAsset {
                    psi_path: fname.to_string(),
                    p3d_path: fname.to_string(),
                    psi_bindings: BTreeMap::new(),
                    psi_bindings_by_slot: BTreeMap::new(),
                    materials_by_node: BTreeMap::new(),
                    materials_by_pma: BTreeMap::new(),
                    mesh_bbox_min: bmin,
                    mesh_bbox_max: bmax,
                    mesh_count: model.meshes.len(),
                    phys_shapes: shapes,
                };
                let (simples, _) = build_instance_colliders(&prop, Mat4::IDENTITY);
                assert!(
                    !simples.is_empty(),
                    "{fname}: expected PhAc Convex to produce >= 1 PropSimpleCollider::Box"
                );
                let mesh_max = ((bmax - bmin) * 0.5).max_element();
                for sc in &simples {
                    if let PropSimpleCollider::Box { half_extents, .. } = sc {
                        let box_max = half_extents[0].max(half_extents[1]).max(half_extents[2]);
                        assert!(
                            box_max <= mesh_max * 1.5 + 0.5,
                            "{fname}: convex half_extents={half_extents:?} exceeds mesh half_max={mesh_max:.2}"
                        );
                    }
                }
                eprintln!(
                    "  convex collider oracle {fname}: shapes={} -> simples={} (mesh_half={:?})",
                    prop.phys_shapes.len(),
                    simples.len(),
                    ((bmax - bmin) * 0.5).to_array()
                );
                found += 1;
            }
        }
        assert_eq!(
            found,
            targets.len(),
            "Expected all {} target convex P3Ds",
            targets.len()
        );
    }

    #[test]
    fn extract_stage_gb_walesgb_hafren_direct_from_pkg() {
        let install_root = PathBuf::from(DEFAULT_WRCG_INSTALL);
        if !install_root.join("WIN32").join("PKG").is_dir() {
            eprintln!("Skipping GB_WALESGB direct-from-PKG test (WRCG install not found)");
            return;
        }

        // Use an empty non-existent cache path to prove 100% direct-from-PKG extraction!
        let fs = WrcgFs::new(
            install_root,
            PathBuf::from("__nonexistent_cache_for_pkg_only_test__"),
        );
        let ir = extract_stage_from_wrcg(&fs, "GB_WALESGB", None)
            .expect("extract GB_WALESGB directly from PKG");

        assert_eq!(ir.level, "GB_WALESGB");
        assert!(ir.plm_node_count > 1000);
        assert!(
            ir.route_length_m() > 1000.0,
            "Expected GB_WALESGB route > 1000 m, got {:.1} m",
            ir.route_length_m()
        );

        let road_prms = ir
            .prm_assets
            .iter()
            .filter(|a| a.kind == PrmSourceKind::Road)
            .count();
        let skinned_prms = ir
            .prm_assets
            .iter()
            .filter(|a| a.kind == PrmSourceKind::SplineSkinned)
            .count();
        assert_eq!(road_prms, 60, "Expected 60 GB_WALESGB ROADBUILDSTEP PRMs");
        assert_eq!(
            skinned_prms, 11,
            "Expected 11 GB_WALESGB SPLINEMESHSKINNERBUILDSTEP PRMs"
        );
        assert!(
            ir.total_phys_triangles() > 100_000,
            "Expected > 100k PhysX tris on GB_WALESGB, got {}",
            ir.total_phys_triangles()
        );
        assert!(
            !ir.prop_instances.is_empty() && !ir.prop_catalog.is_empty(),
            "Expected GB_WALESGB props resolved directly from PKG"
        );
        assert!(
            ir.total_simple_colliders() > 0,
            "Expected GB_WALESGB simple colliders"
        );
        assert!(
            ir.textures_by_role.contains_key(&TextureRole::Diffuse)
                && ir.textures_by_role.contains_key(&TextureRole::Normal)
                && ir.textures_by_role.contains_key(&TextureRole::StructureIor),
            "Expected Diffuse, Normal, and StructureIor textures from GB_WALESGB"
        );

        // Verify semantic road classification detects Wales gravel/dirt roads as well as asphalt!
        let has_gravel = ir
            .prm_assets
            .iter()
            .flat_map(|a| &a.materials)
            .any(|m| m.class == WrcgMaterialClass::RoadGravel);
        assert!(
            has_gravel,
            "Expected Wales (Hafren) road PRMs to classify as RoadGravel"
        );

        eprintln!(
            "GB_WALESGB direct-from-PKG stats: spline={} ({:.1} m, {} pts), PRMs={} (road={}, skinned={}), phys_tris={}, props={} ({} unique, static={}, colored={}), decals={}, cloth_ribbons={} (panels={}), terrain_layers={}, veg_types={}, lights={}, pacenotes={}, simple_colliders={}, unique_ptx={}",
            ir.route_info.spline_name,
            ir.route_length_m(),
            ir.route_centerline.len(),
            ir.prm_assets.len(),
            road_prms,
            skinned_prms,
            ir.total_phys_triangles(),
            ir.prop_instances.len(),
            ir.prop_catalog.len(),
            ir.prop_instances
                .iter()
                .filter(|p| p.is_static_baked)
                .count(),
            ir.prop_instances
                .iter()
                .filter(|p| p.custom_color.is_some())
                .count(),
            ir.decals.len(),
            ir.cloth_fences.len(),
            ir.cloth_fences.iter().map(|f| f.panel_count).sum::<usize>(),
            ir.terrain_layers.len(),
            ir.vegetation_types.len(),
            ir.lights.len(),
            ir.pacenotes.len(),
            ir.total_simple_colliders(),
            ir.total_unique_textures(),
        );
    }

    #[test]
    fn apply_world_transform_to_prm_moves_sections_and_phys_meshes_consistently() {
        use crate::prm::{PrmFile, PrmLod, PrmPhysMesh, PrmSection, PrmSubmesh};

        let local_pts = vec![[0.0f32, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 2.0, 0.5]];
        let local_sec_xf = Mat4::from_translation(Vec3::new(1.0, -2.0, 0.25));
        let mut asset = ExtractedPrmAsset {
            virtual_path: "COMMON/LEVELS/TEST/ROADBUILDSTEP/ROAD_10.3510040261.PRM".to_string(),
            kind: PrmSourceKind::Road,
            node_id: Some(3_510_040_261),
            materials: Vec::new(),
            prm: PrmFile {
                materials: Vec::new(),
                sections: vec![PrmSection {
                    transform: local_sec_xf,
                    lods: vec![PrmLod {
                        lod_index: 0,
                        submeshes: vec![PrmSubmesh {
                            geom_index: 0,
                            material_index: 0,
                            positions: local_pts.clone(),
                            normals: Vec::new(),
                            uv_raw: Vec::new(),
                            tangents_raw: Vec::new(),
                            colors_raw: Vec::new(),
                            wet_raw: Vec::new(),
                            indices: vec![0, 1, 2],
                        }],
                    }],
                }],
                phys_meshes: vec![PrmPhysMesh {
                    positions: local_pts
                        .iter()
                        .map(|&p| {
                            local_sec_xf
                                .transform_point3(Vec3::from_array(p))
                                .to_array()
                        })
                        .collect(),
                    triangles: vec![[0, 1, 2]],
                    tri_materials: vec![0],
                    pmc_paths: vec!["CCAMCBLOCKTARMAC.PMC".to_string()],
                    slot_flags: 0,
                }],
            },
            phys_triangle_count: 1,
            surface_tokens: vec!["CCAMCBLOCKTARMAC".to_string()],
        };

        let world = Mat4::from_rotation_translation(
            glam::Quat::from_rotation_z(0.65),
            Vec3::new(9.335, 13.402, -1.25),
        );
        apply_world_transform_to_prm(&mut asset, world);

        let sec_xf = asset.prm.sections[0].transform;
        for (i, &local_p) in local_pts.iter().enumerate() {
            let vis_wp = sec_xf.transform_point3(Vec3::from_array(local_p));
            let phys_wp = Vec3::from_array(asset.prm.phys_meshes[0].positions[i]);
            assert!(
                vis_wp.distance(phys_wp) < 1e-5,
                "vertex {i}: visual {vis_wp:?} != phys {phys_wp:?}"
            );
        }
        assert_eq!(asset.prm.phys_meshes[0].triangles, vec![[0, 1, 2]]);

        // Negative-determinant reflection flips PhysX triangle winding to preserve outward normal.
        let mirror = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        apply_world_transform_to_prm(&mut asset, mirror);
        assert_eq!(asset.prm.phys_meshes[0].triangles, vec![[0, 2, 1]]);
    }

    #[test]
    fn parse_rigid_body_meta_and_intact_local_boxes_synthetic() {
        let std_dyn = BTreeMap::from([
            ("Type".to_string(), "Dynamic".to_string()),
            ("Mass".to_string(), "5".to_string()),
            (
                "Physics Material".to_string(),
                "DATA:/PHYSICALMATERIAL/CCAMCBLOCKPLASTIC.PMC".to_string(),
            ),
        ]);
        let m1 = parse_rigid_body_meta("PlayAll::GameServices::RigidBody", &std_dyn).unwrap();
        assert_eq!(m1.kind, WrcgRigidBodyKind::Standard);
        assert!(m1.is_dynamic);
        assert!(!m1.is_breakable);
        assert_eq!(m1.mass_kg, Some(5.0));
        assert_eq!(
            m1.physics_material.as_deref(),
            Some("WIN32/PHYSICALMATERIAL/CCAMCBLOCKPLASTIC.PMC")
        );

        let std_static = BTreeMap::from([
            ("Type".to_string(), "Static".to_string()),
            ("Mass".to_string(), "1000".to_string()),
        ]);
        let m2 = parse_rigid_body_meta("PlayAll::GameServices::RigidBody", &std_static).unwrap();
        assert!(!m2.is_dynamic);
        assert!(!m2.is_breakable);
        assert_eq!(m2.mass_kg, Some(1000.0));

        let wrc_kin_brk = BTreeMap::from([
            ("Type".to_string(), "Kinematic".to_string()),
            ("Can Be Broken".to_string(), "1".to_string()),
            ("Mass".to_string(), "1500".to_string()),
        ]);
        let m3 = parse_rigid_body_meta("WrcRigidBody", &wrc_kin_brk).unwrap();
        assert!(m3.is_dynamic && m3.is_breakable);
        assert_eq!(m3.kind, WrcgRigidBodyKind::Wrc);
        assert_eq!(m3.mass_kg, Some(1500.0));

        let brk = BTreeMap::from([("Mass".to_string(), "30".to_string())]);
        let m4 = parse_rigid_body_meta("PlayAll::GameServices::BreakableRigidBody", &brk).unwrap();
        assert!(m4.is_dynamic && m4.is_breakable);
        assert_eq!(m4.mass_kg, Some(30.0));
        assert_eq!(
            parse_rigid_body_meta("PlayAll::GameServices::Mesh", &brk),
            None
        );

        // Intact local box extraction excludes `_Break` / `_Broken` / `DEBRIS` shapes and TriangleMesh.
        let shapes = vec![
            crate::p3d::P3dPhysShape {
                name: "Box_$PHYS_OK_RB".to_string(),
                local_matrix: Mat4::from_translation(Vec3::new(0.0, 0.0, 0.7)),
                skin_width: 0.02,
                kind: P3dPhysShapeKind::Box {
                    half_extents: [1.5, 0.1, 0.7],
                },
            },
            crate::p3d::P3dPhysShape {
                name: "Box_$PHYS_01_Break_RB".to_string(),
                local_matrix: Mat4::IDENTITY,
                skin_width: 0.02,
                kind: P3dPhysShapeKind::Box {
                    half_extents: [0.5, 0.1, 0.7],
                },
            },
            crate::p3d::P3dPhysShape {
                name: "Convex_$PHYS_02_Broken".to_string(),
                local_matrix: Mat4::IDENTITY,
                skin_width: 0.02,
                kind: P3dPhysShapeKind::Convex {
                    vertices: vec![
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ],
                },
            },
            crate::p3d::P3dPhysShape {
                name: "TriMesh_Static".to_string(),
                local_matrix: Mat4::IDENTITY,
                skin_width: 0.02,
                kind: P3dPhysShapeKind::TriangleMesh {
                    positions: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    triangles: vec![[0, 1, 2]],
                    tri_materials: vec![0],
                },
            },
        ];
        let boxes = extract_intact_local_boxes(&shapes);
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].half_extents, [1.5, 0.1, 0.7]);
        assert!((boxes[0].local_transform.w_axis.z - 0.7).abs() < 1e-6);
    }

    #[test]
    fn load_flora_p3d_asset_resolves_mexico_and_kenya_exotic_species_from_pkg() {
        let install_root = PathBuf::from(DEFAULT_WRCG_INSTALL);
        if !install_root.join("WIN32").join("PKG").is_dir() {
            eprintln!("Skipping MX/KE exotic flora test (WRCG install not found)");
            return;
        }
        let fs = WrcgFs::new(
            install_root,
            PathBuf::from("__nonexistent_cache_for_flora_stage_test__"),
        );
        let pkgs = fs.open_pkg_collection().expect("open PKG collection");

        // TK_TURKEY regression guard (previously failed read_plm due to KTUCameraFixed bank 0).
        let tk_raw = fs
            .read_bytes_with_pkg("WIN32/LEVELS/TK_TURKEY/TK_TURKEY.PLM", Some(&pkgs))
            .expect("read TK_TURKEY.PLM");
        assert!(read_plm(&tk_raw).expect("parse TK_TURKEY.PLM").nodes.len() > 1000);

        for (level, required_tokens) in [
            ("MX_MEXICO", &["CACTUS", "MESQUITE"][..]),
            ("KE_KENYA", &["ACACIA", "BAOBAB"][..]),
        ] {
            let plm_path = format!("WIN32/LEVELS/{level}/{level}.PLM");
            let scene = read_plm(&fs.read_bytes_with_pkg(&plm_path, Some(&pkgs)).unwrap())
                .unwrap_or_else(|e| panic!("read_plm({level}): {e}"));
            let veg_types = scene.vegetation_types();
            let veg_uris = scene.vegetation_asset_uris();
            assert!(!veg_types.is_empty(), "{level}: expected vegetation_types");
            assert_eq!(
                veg_uris.len(),
                veg_types.len(),
                "{level}: every GenericInstanceComponent should resolve a sibling Mesh URI"
            );

            for token in required_tokens {
                let (idx, uri) = veg_uris
                    .iter()
                    .find(|(_, u)| u.to_ascii_uppercase().contains(token))
                    .unwrap_or_else(|| panic!("{level}: missing flora URI matching '{token}'"));
                let asset = load_flora_p3d_asset_with_pkg(&fs, Some(&pkgs), uri)
                    .unwrap_or_else(|e| panic!("{level} idx={idx} '{uri}': {e}"));
                assert!(asset.mesh_count > 0, "{uri}: mesh_count == 0");
                assert!(
                    !asset.materials_by_pma.is_empty(),
                    "{uri}: expected parsed PMA materials"
                );
                let lod0 = load_prop_lod0_render_sections(&fs, Some(&pkgs), &asset)
                    .unwrap_or_else(|e| panic!("{uri} LOD0: {e}"));
                assert!(!lod0.is_empty(), "{uri}: empty LOD0 render sections");
                assert!(
                    lod0.iter().all(|s| s.pma_path.is_some()),
                    "{uri}: expected bound PMA on every LOD0 section"
                );
                let total_tris: usize = lod0.iter().map(|s| s.indices.len() / 3).sum();
                assert!(
                    total_tris > 100,
                    "{uri}: expected >100 LOD0 tris, got {total_tris}"
                );
                eprintln!(
                    "  {level} idx={idx} '{token}': uri={uri} p3d={} lod0_secs={} lod0_tris={total_tris} pmas={}",
                    asset.p3d_path,
                    lod0.len(),
                    asset.materials_by_pma.len()
                );
            }
        }

        // Verify direct .P3D URI loading works too via the standalone convenience helper.
        let direct = load_flora_p3d_asset(
            &fs,
            "DATA:/GRAPH/VEGETATIONS/PLANTS/CACTUS/MESH/CACTUS_MX_01_01.P3D",
        )
        .expect("direct .P3D load");
        assert!(direct.mesh_count >= 4);
        assert!(direct.p3d_path.ends_with("CACTUS_MX_01_01.P3D"));
        assert!(load_flora_p3d_asset(&fs, "").is_err());
    }

    #[test]
    fn selective_load_filtering_synthetic_multistage_plm() {
        let scene = build_synthetic_multistage_scene();
        let fs = WrcgFs::new(
            PathBuf::from("__nonexistent_wrcg_install__"),
            PathBuf::from("__nonexistent_wrcg_cache__"),
        );
        let mask = Some(0x10);
        let (_, props) = extract_placed_props(&fs, None, &scene, mask);
        let prop_ids: BTreeSet<u32> = props.iter().map(|p| p.node_id).collect();
        assert_eq!(prop_ids, BTreeSet::from([2, 4, 5]));

        let physics = extract_prop_physics(&scene, mask);
        let phys_ids: BTreeSet<u32> = physics.keys().map(|&(_, id)| id).collect();
        assert_eq!(phys_ids, BTreeSet::from([2]));

        let notes = extract_plm_pacenotes(&scene, &[], mask);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].name, "SS1_Note");

        let lights = extract_placed_lights(&scene, mask);
        assert_eq!(lights.len(), 1);
        assert_eq!(lights[0].name, "SS1_Light");

        let occ = extract_placed_occluders(&scene, mask);
        assert_eq!(occ.len(), 1);
        assert_eq!(occ[0].name, "SS1_Occ");
    }

    #[test]
    fn pacenote_ownership_uses_spline_track_part_and_forward_es1_avoids_es1r() {
        use crate::plm::{PlmComponent, PlmNode, PlmSpline};

        let mk_node = |index: usize, node_id: u32, name: &str, unk16: i32| PlmNode {
            index,
            node_id,
            parent_id: 0,
            parent_index: None,
            name: name.into(),
            pos: Vec3::new(index as f32 * 10.0, 0.0, 0.0),
            rot_deg: Vec3::ZERO,
            scale: Vec3::ONE,
            unk16,
            child_count: 0,
            comp_count: 1,
            depth: 0,
            flags: 0,
        };
        let mk_comp = |class_name: &str, node_id: u32, fields: &[(&str, &str)]| PlmComponent {
            class_name: class_name.into(),
            bank_mask: 0xFFFF_FFFF,
            node_id,
            fields: fields.iter().map(|&(k, v)| (k.into(), v.into())).collect(),
            sub_records: Vec::new(),
        };
        let nodes = vec![
            mk_node(0, 100, "ES_TrackSpline", 0x01),
            mk_node(1, 200, "ES1R_TrackSpline", 0x02),
            mk_node(2, 300, "SS3_MainPart", 0x10),
            mk_node(3, 400, "SS3R_MainPart", 0x20),
            // Both notes carry `unk16 = -1` (exact pattern on 29/139 WRCG stages).
            mk_node(4, 500, "SS3_PN_01", -1),
            mk_node(5, 600, "SS3R_PN_01", -1),
        ];
        let comps = vec![
            mk_comp("WrcSplineTrackPart", 300, &[]),
            mk_comp("WrcSplineTrackPart", 400, &[]),
            mk_comp(
                "WrcPaceNote",
                500,
                &[("Pace Notes", "{LEFT_3}"), ("Spline Track Part", "300")],
            ),
            mk_comp(
                "WrcPaceNote",
                600,
                &[("Pace Notes", "{RIGHT_3}"), ("Spline Track Part", "400")],
            ),
        ];
        let scene = PlmScene::from_parts_for_test(nodes, comps);
        let ss3_notes = extract_plm_pacenotes(&scene, &[], Some(0x10));
        assert_eq!(ss3_notes.len(), 1);
        assert_eq!(ss3_notes[0].name, "SS3_PN_01");

        let ss3r_notes = extract_plm_pacenotes(&scene, &[], Some(0x20));
        assert_eq!(ss3r_notes.len(), 1);
        assert_eq!(ss3r_notes[0].name, "SS3R_PN_01");

        let splines = vec![
            PlmSpline {
                node_index: 1,
                node_id: 200,
                name: "ES1R_TrackSpline".into(),
                closed: false,
                control_points: vec![Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0)],
            },
            PlmSpline {
                node_index: 0,
                node_id: 100,
                name: "ES_TrackSpline".into(),
                closed: false,
                control_points: vec![Vec3::ZERO, Vec3::new(90.0, 0.0, 0.0)],
            },
        ];
        let with_mask = select_route_spline(&scene, &splines, Some("ES1"), Some(0x01)).unwrap();
        assert_eq!(with_mask.name, "ES_TrackSpline");
        let without_mask = select_route_spline(&scene, &splines, Some("ES1"), None).unwrap();
        assert_eq!(without_mask.name, "ES_TrackSpline");
    }

    #[test]
    fn sss_hint_resolves_ss1_es1_or_sole_spline_without_affecting_standard_hints() {
        use crate::plm::PlmSpline;

        let mk_spline = |node_index: usize, node_id: u32, name: &str, len: f32| PlmSpline {
            node_index,
            node_id,
            name: name.into(),
            closed: false,
            control_points: vec![Vec3::ZERO, Vec3::new(len, 0.0, 0.0)],
        };
        let scene = PlmScene::from_parts_for_test(Vec::new(), Vec::new());

        // Forward + reverse SS1 pair: SSS -> SS1_TrackSpline, SSSR -> SS1R_TrackSpline.
        let pair = vec![
            mk_spline(0, 1, "SS1R_TrackSpline", 120.0),
            mk_spline(1, 2, "SS1_TrackSpline", 100.0),
        ];
        assert_eq!(
            select_route_spline(&scene, &pair, Some("SSS"), None)
                .unwrap()
                .name,
            "SS1_TrackSpline"
        );
        assert_eq!(
            select_route_spline(&scene, &pair, Some("SSSR"), None)
                .unwrap()
                .name,
            "SS1R_TrackSpline"
        );
        // Normal hints remain exact and reject missing tokens.
        assert_eq!(
            select_route_spline(&scene, &pair, Some("SS1"), None)
                .unwrap()
                .name,
            "SS1_TrackSpline"
        );
        assert!(select_route_spline(&scene, &pair, Some("SS2"), None).is_err());

        // ES1 fallback and sole-spline fallback for SSS.
        let es1 = vec![mk_spline(0, 1, "ES1_TrackSpline", 80.0)];
        assert_eq!(
            select_route_spline(&scene, &es1, Some("SSS"), None)
                .unwrap()
                .name,
            "ES1_TrackSpline"
        );
        let sole = vec![mk_spline(0, 1, "ArenaLoop_TrackSpline", 60.0)];
        assert_eq!(
            select_route_spline(&scene, &sole, Some("SSS"), None)
                .unwrap()
                .name,
            "ArenaLoop_TrackSpline"
        );
        assert!(select_route_spline(&scene, &sole, Some("SS1"), None).is_err());
    }

    #[test]
    fn selective_load_filtering_drops_wrong_stage_soa_blockers() {
        use crate::plm::{PlmStaticComponent, PlmStaticInstance};

        let mut scene = PlmScene::from_parts_for_test(Vec::new(), Vec::new());
        let inst = |index: usize, name: &str, mask: i32| PlmStaticInstance {
            index,
            name: name.into(),
            parent_name: None,
            flags: 0,
            selective_load_mask: mask,
            world_transform: Mat4::from_translation(Vec3::new(index as f32, 0.0, 0.0)),
        };
        scene.static_instances = vec![
            inst(0, "Global_Rock", 0x00),
            inst(1, "Stick_SS1", 0x10),
            inst(2, "BarrierCrowd_01", 0x20),
            inst(3, "Stick", 0x20),
            inst(4, "SmallHighway_Mid", 0x3f),
        ];
        let mesh = "PlayAll::GameServices::Mesh";
        let decal = "PlayAll::GameServices::DecalComponent";
        let mk_comp =
            |class_name: &str, instance_index: usize, fields: &[(&str, &str)]| PlmStaticComponent {
                class_name: class_name.into(),
                instance_index,
                fields: fields.iter().map(|&(k, v)| (k.into(), v.into())).collect(),
            };
        scene.static_components = vec![
            mk_comp(mesh, 0, &[("ResourceID", "DATA:/ROCK.PSI")]),
            mk_comp(mesh, 1, &[("ResourceID", "DATA:/STICK.PSI")]),
            mk_comp(mesh, 2, &[("ResourceID", "DATA:/BARRIER_CROWD.PSI")]),
            mk_comp(mesh, 3, &[("ResourceID", "DATA:/STICK.PSI")]),
            mk_comp(mesh, 4, &[("ResourceID", "DATA:/SMALLHIGHWAY.PSI")]),
            mk_comp("WrcBreakableRigidBody", 1, &[("Mass", "10")]),
            mk_comp("WrcBreakableRigidBody", 2, &[("Mass", "25")]),
            mk_comp("WrcBreakableRigidBody", 3, &[("Mass", "10")]),
            mk_comp(decal, 2, &[("Material", "DATA:/SS1R_DECAL.PMA")]),
            mk_comp(decal, 4, &[("Material", "DATA:/SHARED_DECAL.PMA")]),
        ];

        let fs = WrcgFs::new(
            PathBuf::from("__nonexistent_wrcg_install__"),
            PathBuf::from("__nonexistent_wrcg_cache__"),
        );
        let jp_ss1 = Some(0x10);
        let (_, props) = extract_placed_props(&fs, None, &scene, jp_ss1);
        let prop_names: BTreeSet<&str> = props.iter().map(|p| p.node_name.as_str()).collect();
        assert_eq!(
            prop_names,
            BTreeSet::from(["Global_Rock", "Stick_SS1", "SmallHighway_Mid"])
        );

        let physics = extract_prop_physics(&scene, jp_ss1);
        let phys_ids: BTreeSet<u32> = physics.keys().map(|&(_, id)| id).collect();
        assert_eq!(phys_ids, BTreeSet::from([0x8000_0001]));

        // Verify DecalComponent SoA instances respect selective_load_mask end-to-end.
        let decal_root = std::env::temp_dir().join(format!(
            "wrcg_soa_decal_test_{}",
            stage_core::fs_ops::random_hex(6)
        ));
        let win32_dir = decal_root.join("WIN32");
        fs::create_dir_all(&win32_dir).unwrap();
        let mut pma_bytes = Vec::new();
        pma_bytes.extend_from_slice(b"UNDEFINDENDI");
        pma_bytes.extend_from_slice(&[0u8; 18]);
        pma_bytes.extend_from_slice(&7u16.to_le_bytes()); // version
        pma_bytes.extend_from_slice(&1u32.to_le_bytes()); // name len
        pma_bytes.push(b'D');
        pma_bytes.push(0); // has_blend = false
        pma_bytes.extend_from_slice(&0u32.to_le_bytes()); // extra_flags
        pma_bytes.extend_from_slice(&0u32.to_le_bytes()); // effect len
        pma_bytes.extend_from_slice(&0u32.to_le_bytes()); // n_switches
        pma_bytes.extend_from_slice(&0u32.to_le_bytes()); // n_params
        fs::write(win32_dir.join("SS1R_DECAL.PMA"), &pma_bytes).unwrap();
        fs::write(win32_dir.join("SHARED_DECAL.PMA"), &pma_bytes).unwrap();

        let decal_fs = WrcgFs::new(
            decal_root.clone(),
            PathBuf::from("__nonexistent_wrcg_cache__"),
        );
        let decals = extract_placed_decals(&decal_fs, None, &scene, jp_ss1);
        let _ = stage_core::fs_ops::remove_dir_retry(&decal_root);
        let kept_decals: BTreeSet<&str> = decals.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(kept_decals, BTreeSet::from(["SmallHighway_Mid"]));
    }

    #[test]
    fn jp_japan_ss1_filters_ss1r_soa_blockers() {
        let install_root = PathBuf::from(DEFAULT_WRCG_INSTALL);
        if !install_root.join("WIN32").join("PKG").is_dir() {
            eprintln!("Skipping JP_JAPAN SoA blocker test (WRCG install not found)");
            return;
        }
        let real_fs = WrcgFs::new(
            install_root,
            PathBuf::from("__nonexistent_cache_for_jp_soa_test__"),
        );
        let pkgs = real_fs.open_pkg_collection().expect("open PKG");
        let jp_scene = read_plm(
            &real_fs
                .read_bytes_with_pkg("WIN32/LEVELS/JP_JAPAN/JP_JAPAN.PLM", Some(&pkgs))
                .expect("read JP_JAPAN.PLM"),
        )
        .expect("parse JP_JAPAN.PLM");
        let jp_phys = extract_prop_physics(&jp_scene, Some(0x10));
        for blocker_parent in ["BarrierCrowd_01.4186636087", "Stick.3200375249"] {
            let matching: Vec<_> = jp_scene
                .static_instances
                .iter()
                .filter(|i| i.parent_name.as_deref() == Some(blocker_parent))
                .collect();
            assert!(
                !matching.is_empty(),
                "expected {blocker_parent} children in JP_JAPAN.PLM"
            );
            for inst in matching {
                assert_eq!(inst.selective_load_mask, 0x20);
                assert!(
                    !jp_phys.contains_key(&(true, 0x8000_0000 | (inst.index as u32))),
                    "SS1R blocker {blocker_parent}/{} (idx={}) leaked into JP_SS1 physics",
                    inst.name,
                    inst.index
                );
            }
        }
        // Global (0x00) and shared (0x3f) static instances stay visible to JP_SS1 (0x10).
        let jp_non_zero_filtered = jp_scene
            .static_instances
            .iter()
            .filter(|i| {
                i.selective_load_mask != 0
                    && !selective_load_mask_matches(i.selective_load_mask, Some(0x10))
            })
            .count();
        assert!(
            jp_non_zero_filtered > 1000,
            "expected >1000 wrong-stage SoA instances filtered on JP_SS1, got {jp_non_zero_filtered}"
        );
        let jp_shared_kept = jp_scene.static_instances.iter().any(|i| {
            i.selective_load_mask == 0x3f
                && selective_load_mask_matches(i.selective_load_mask, Some(0x10))
        });
        assert!(
            jp_shared_kept,
            "expected 0x3f shared SoA instances retained on JP_SS1"
        );
    }

    fn build_synthetic_multistage_scene() -> PlmScene {
        use crate::plm::{PlmComponent, PlmNode};

        let node = |index: usize, node_id: u32, name: &str, unk16: i32| PlmNode {
            index,
            node_id,
            parent_id: 0,
            parent_index: None,
            name: name.into(),
            pos: Vec3::new(index as f32, 0.0, 0.0),
            rot_deg: Vec3::ZERO,
            scale: Vec3::ONE,
            unk16,
            child_count: 0,
            comp_count: 1,
            depth: 0,
            flags: 0,
        };
        let comp = |class_name: &str, node_id: u32, fields: &[(&str, &str)]| PlmComponent {
            class_name: class_name.into(),
            bank_mask: 0xFFFF_FFFF,
            node_id,
            fields: fields.iter().map(|&(k, v)| (k.into(), v.into())).collect(),
            sub_records: Vec::new(),
        };
        let mesh = "PlayAll::GameServices::Mesh";
        let rb_fields = [("Type", "Kinematic"), ("Mass", "1500")];
        let nodes = vec![
            node(0, 1, "ES1_Bale", 0x01),
            node(1, 2, "SS1_Bale", 0x10),
            node(2, 3, "SS1R_Bale", 0x20),
            node(3, 4, "Shared_Sign", -1),
            node(4, 5, "Night_Lamp", 0x0800_0000),
            node(5, 6, "SS2_Graph_Flag", 0x0800_00c3_u32 as i32),
            node(6, 7, "SS1_Note", 0x10),
            node(7, 8, "ES1_Note", 0x01),
            node(8, 9, "SS1_Light", 0x10),
            node(9, 10, "ES1_Light", 0x01),
            node(10, 11, "SS1_Occ", 0x10),
            node(11, 12, "ES1_Occ", 0x01),
        ];
        let components = vec![
            comp(mesh, 1, &[("ResourceID", "DATA:/ES1.PSI")]),
            comp(mesh, 2, &[("ResourceID", "DATA:/SS1.PSI")]),
            comp(mesh, 3, &[("ResourceID", "DATA:/SS1R.PSI")]),
            comp(mesh, 4, &[("ResourceID", "DATA:/SHARED.PSI")]),
            comp(mesh, 5, &[("ResourceID", "DATA:/NIGHT.PSI")]),
            comp(mesh, 6, &[("ResourceID", "DATA:/SS2_FLAG.PSI")]),
            comp("WrcRigidBody", 1, &rb_fields),
            comp("WrcRigidBody", 2, &rb_fields),
            comp("WrcRigidBody", 3, &rb_fields),
            comp("WrcPaceNote", 7, &[("Pace Notes", "{LEFT_4}")]),
            comp("WrcPaceNote", 8, &[("Pace Notes", "{RIGHT_2}")]),
            comp("PlayAll::GameServices::OmniLight", 9, &[("Intensity", "2")]),
            comp(
                "PlayAll::GameServices::OmniLight",
                10,
                &[("Intensity", "2")],
            ),
            comp("PlayAll::GameServices::OccluderComponent", 11, &[]),
            comp("PlayAll::GameServices::OccluderComponent", 12, &[]),
        ];
        PlmScene::from_parts_for_test(nodes, components)
    }

    #[test]
    fn extract_stage_mx_mexico_ss1_filters_sibling_stage_props_and_pacenotes() {
        let install_root = PathBuf::from(DEFAULT_WRCG_INSTALL);
        if !install_root.join("WIN32").join("PKG").is_dir() {
            eprintln!("Skipping MX_MEXICO SS1 selective-load test (WRCG install not found)");
            return;
        }
        let fs = WrcgFs::new(
            install_root,
            PathBuf::from("__nonexistent_cache_for_mx_filter_test__"),
        );
        let pkgs = fs.open_pkg_collection().expect("open PKG");
        let scene = read_plm(
            &fs.read_bytes_with_pkg("WIN32/LEVELS/MX_MEXICO/MX_MEXICO.PLM", Some(&pkgs))
                .expect("read MX_MEXICO.PLM"),
        )
        .expect("parse MX_MEXICO.PLM");

        // Passing "SS1" must resolve SS1_TrackSpline (0x10), never SS1R_TrackSpline (0x20).
        let ir =
            extract_stage_from_wrcg(&fs, "MX_MEXICO", Some("SS1")).expect("extract MX_MEXICO SS1");
        assert_eq!(ir.route_info.spline_name, "SS1_TrackSpline");
        assert_eq!(ir.pacenotes.len(), 36, "Expected exact 36 SS1 pacenotes");

        let node_prop_ids: BTreeSet<u32> = ir
            .prop_instances
            .iter()
            .filter(|p| !p.is_static_baked)
            .map(|p| p.node_id)
            .collect();
        // 3 ES1 red/white chevron bales (unk16 = 0x01) must be dropped.
        for es1_bale in [616_202_702u32, 2_312_430_698, 879_664_347] {
            assert!(
                !node_prop_ids.contains(&es1_bale),
                "ES1 chevron bale nid={es1_bale} leaked into SS1"
            );
            assert!(!ir.prop_physics.contains_key(&(false, es1_bale)));
        }
        // 3 duplicate SS1R white hayballs (unk16 = 0x20) must be dropped.
        for ss1r_hay in [6_643_190u32, 423_496_865, 3_073_899_068] {
            assert!(
                !node_prop_ids.contains(&ss1r_hay),
                "SS1R white hayball nid={ss1r_hay} leaked into SS1"
            );
            assert!(!ir.prop_physics.contains_key(&(false, ss1r_hay)));
        }
        // 3 real SS1 white hayballs (unk16 = 0x10) must be kept.
        for ss1_hay in [2_195_478_990u32, 2_258_943_049, 3_385_989_401] {
            assert!(
                node_prop_ids.contains(&ss1_hay),
                "Real SS1 white hayball nid={ss1_hay} missing from SS1"
            );
            assert!(ir.prop_physics.contains_key(&(false, ss1_hay)));
        }
        // Every retained node-backed prop must match SS1 mask 0x10 (or -1 / flag-only 0x0800_0000).
        for nid in &node_prop_ids {
            let node = scene.node_by_id(*nid).expect("node exists in PLM");
            assert!(
                selective_load_mask_matches(node.unk16, Some(0x10)),
                "Prop node '{}' (nid={nid}, unk16={:#x}) leaked into SS1",
                node.name,
                node.unk16
            );
        }
        // Only the 22 SS1-compatible ROADBUILDSTEP PRMs (mask 0x33) remain.
        let road_prms = ir
            .prm_assets
            .iter()
            .filter(|a| a.kind == PrmSourceKind::Road)
            .count();
        assert_eq!(road_prms, 22, "Expected 22 SS1 road PRMs (mask 0x33)");
        eprintln!(
            "MX_MEXICO SS1 filtered IR: spline={} road_prms={road_prms} props={} (node={}) pacenotes={} lights={} cloth={}",
            ir.route_info.spline_name,
            ir.prop_instances.len(),
            node_prop_ids.len(),
            ir.pacenotes.len(),
            ir.lights.len(),
            ir.cloth_fences.len(),
        );
    }

    #[test]
    fn pma_alpha_map_populates_extracted_pbr_material_synthetic_and_mesquite() {
        use crate::p3d::PmaParam;

        let mut params = BTreeMap::new();
        params.insert(
            "DiffuseMap".to_string(),
            PmaParam::Texture("DATA:/GRAPH/VEG/LEAF_DIFF.PTX".to_string()),
        );
        params.insert(
            "AlphaMap".to_string(),
            PmaParam::Texture("DATA:/GRAPH/VEG/LEAF_ALPHA.PTX".to_string()),
        );
        let pma = PmaMaterial {
            version: 7,
            name: "TEST_LEAVES".to_string(),
            effect: "DATA:/ENGINE/EFFECTS/SURFACES/PBR/TREENODOUBLESIDENRM.PFX".to_string(),
            has_blend: false,
            blend_bytes: [0; 5],
            switches: BTreeMap::from([("Use AlphaTest".to_string(), 1)]),
            params,
        };
        assert_eq!(pma.alpha_map(), Some("DATA:/GRAPH/VEG/LEAF_ALPHA.PTX"));
        let extracted = ExtractedPbrMaterial::from_pma("WIN32/TEST_LEAVES.PMA".into(), &pma);
        assert_eq!(
            extracted.alpha_map.as_deref(),
            Some("DATA:/GRAPH/VEG/LEAF_ALPHA.PTX")
        );

        let install_root = PathBuf::from(DEFAULT_WRCG_INSTALL);
        if !install_root.join("WIN32").join("PKG").is_dir() {
            eprintln!("Skipping MESQUITE_01_LEAVES.PMA test (WRCG install not found)");
            return;
        }
        let fs = WrcgFs::new(
            install_root,
            PathBuf::from("__nonexistent_cache_for_alpha_map_test__"),
        );
        let pkgs = fs.open_pkg_collection().expect("open PKG");
        let pma_path = "WIN32/GRAPH/VEGETATIONS_HOUDINI/TREE/MESQUITE/PMA/MESQUITE_01_LEAVES.PMA";
        let raw = fs
            .read_bytes_with_pkg(pma_path, Some(&pkgs))
            .expect("read MESQUITE_01_LEAVES.PMA");
        let mesquite = read_pma(&raw).expect("parse MESQUITE_01_LEAVES.PMA");
        let expected =
            "DATA:/GRAPH/VEGETATIONS_HOUDINI/TREE/MESQUITE/TEXTURES/MESQUITE_01_LEAVES_ALPHA.PTX";
        assert_eq!(mesquite.alpha_map(), Some(expected));
        let mesquite_ext = ExtractedPbrMaterial::from_pma(pma_path.to_string(), &mesquite);
        assert_eq!(mesquite_ext.alpha_map.as_deref(), Some(expected));
        assert!(mesquite_ext.alpha_tested);
        assert!(mesquite_ext.use_bbnrm());
        assert!(!mesquite_ext.has_blend);
        assert_eq!(mesquite_ext.blend_bytes, [] as [u8; 0]);
    }

    #[test]
    fn spline_skinned_prm_loads_external_pma_when_rmat_has_no_props() {
        let root = std::env::temp_dir().join(format!(
            "wrcg_spline_pma_test_{}",
            stage_core::fs_ops::random_hex(6)
        ));
        let pma_rel = "WIN32/GRAPH/ROADS/TARMAC_LINES/PMA/SOLID.PMA";
        let pma_disk = root.join(pma_rel);
        fs::create_dir_all(pma_disk.parent().unwrap()).unwrap();

        let mut pma = Vec::new();
        pma.extend_from_slice(b"UNDEFINDENDI");
        pma.extend_from_slice(&[0u8; 18]);
        pma.extend_from_slice(&7u16.to_le_bytes()); // version
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        push_str(&mut pma, "SOLID");
        pma.push(1); // has_blend = true
        pma.extend_from_slice(&[4, 1, 5, 0, 0]);
        pma.extend_from_slice(&0u32.to_le_bytes()); // extra_flags
        push_str(&mut pma, "DATA:/ENGINE/EFFECTS/SURFACES/PBR/GENERIC.PFX");
        // 1 switch: Use AlphaTest = 1
        pma.extend_from_slice(&1u32.to_le_bytes());
        push_str(&mut pma, "Use AlphaTest");
        pma.extend_from_slice(&0u32.to_le_bytes());
        pma.extend_from_slice(&1u32.to_le_bytes());
        pma.extend_from_slice(&0u32.to_le_bytes());
        // 2 params: DiffuseMap (type 2 = texture), TileUV (type 8 = float4)
        pma.extend_from_slice(&2u32.to_le_bytes());
        push_str(&mut pma, "DiffuseMap");
        pma.extend_from_slice(&2u32.to_le_bytes());
        push_str(
            &mut pma,
            "DATA:/GRAPH/ROADS/TARMAC_LINES/TEXTURES/LINES_GENERIC_CLEAN_DIFF.PTX",
        );
        push_str(&mut pma, "TileUV");
        pma.extend_from_slice(&8u32.to_le_bytes());
        for v in [0.25f32, 1.0, 0.75, 0.0] {
            pma.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(&pma_disk, &pma).unwrap();

        let test_fs = WrcgFs::new(root.clone(), PathBuf::from("__nonexistent_cache__"));
        let empty_rmat = PrmMaterial {
            shader: "DATA:/GRAPH/ROADS/TARMAC_LINES/PMA/SOLID.PMA".into(),
            flags: 1,
            properties: BTreeMap::new(),
        };
        let resolved = resolve_prm_material(
            &test_fs,
            None,
            "COMMON/LEVELS/JP_JAPAN/SPLINEMESHSKINNERBUILDSTEP/SS1_ROAD02_LINES.1.PRM",
            &empty_rmat,
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&root);

        assert_eq!(resolved.source_path, pma_rel);
        assert_eq!(
            resolved.diffuse_map.as_deref(),
            Some("DATA:/GRAPH/ROADS/TARMAC_LINES/TEXTURES/LINES_GENERIC_CLEAN_DIFF.PTX")
        );
        assert_eq!(resolved.uv_tiling, [0.25, 1.0, 0.75, 0.0]);
        assert!(resolved.alpha_tested);
        assert!(resolved.has_blend);
        assert_eq!(resolved.blend_bytes, vec![4, 1, 5, 0, 0]);
        assert!(!resolved.use_bbnrm());
    }

    fn test_plm_node(
        index: usize,
        node_id: u32,
        parent: Option<(usize, u32)>,
        name: &str,
        pos: Vec3,
        rot_deg: Vec3,
        unk16: i32,
    ) -> PlmNode {
        PlmNode {
            index,
            node_id,
            parent_id: parent.map_or(0, |(_, pid)| pid),
            parent_index: parent.map(|(pi, _)| pi),
            name: name.into(),
            pos,
            rot_deg,
            scale: Vec3::ONE,
            unk16,
            child_count: 0,
            comp_count: 1,
            depth: u16::from(parent.is_some()),
            flags: 0,
        }
    }

    fn test_plm_comp(
        class_name: &str,
        node_id: u32,
        fields: &[(&str, &str)],
    ) -> crate::plm::PlmComponent {
        crate::plm::PlmComponent {
            class_name: class_name.into(),
            bank_mask: 0xFFFF_FFFF,
            node_id,
            fields: fields.iter().map(|&(k, v)| (k.into(), v.into())).collect(),
            sub_records: Vec::new(),
        }
    }

    #[test]
    fn extract_wrcg_spectators_captures_officials_and_skips_gbank_zero() {
        let ps5 = Some((0, 10));
        let pool = Some((1, 11));
        let sound = Some((2, 12));
        let raw_nodes = [
            (10, None, "CHARACTERS_PS5", [100.0, 200.0, 50.0], 0x10),
            (11, None, "CHARACTERS", [0.0; 3], -1),
            (12, None, "Sound", [0.0; 3], -1),
            (86_114_797, None, "MARSHAL_SUMMER", [0.0; 3], -1),
            (2_584_716_716, None, "MEDIC_SUMMER", [0.0; 3], -1),
            (101, ps5, "Marshal_5", [1.0, 2.0, 0.0], 0x10),
            (102, ps5, "Medic_4", [3.0, 4.0, 0.0], 0x3f),
            (103, ps5, "Marshal_SS1R", [5.0, 0.0, 0.0], 0x20),
            (104, pool, "MEDIC_3", [1.8, 5.8, 0.0], -1),
            (105, pool, "Marshal_Origin", [0.0; 3], 0x10),
            (106, sound, "Safety_1", [10.0, 10.0, 0.0], 0x10),
            (107, ps5, "SafetyBarrier", [2.0, 2.0, 0.0], 0x10),
        ];
        let nodes = raw_nodes
            .into_iter()
            .enumerate()
            .map(|(idx, (id, par, name, p, mask))| {
                test_plm_node(idx, id, par, name, Vec3::from_array(p), Vec3::ZERO, mask)
            })
            .collect();
        let pub_cls = "PlayAll::GameServices::PublicComponent";
        let gb_cls = "PlayAll::GameServices::PublicGraphicBankComponent";
        let components = vec![
            test_plm_comp(gb_cls, 86_114_797, &[]),
            test_plm_comp(gb_cls, 2_584_716_716, &[]),
            test_plm_comp(pub_cls, 101, &[("GraphicBank", "86114797")]),
            test_plm_comp(pub_cls, 102, &[("GraphicBank", "2584716716")]),
            test_plm_comp(pub_cls, 103, &[("GraphicBank", "86114797")]),
            test_plm_comp(pub_cls, 104, &[("GraphicBank", "0")]),
            test_plm_comp(pub_cls, 105, &[("GraphicBank", "86114797")]),
            test_plm_comp(pub_cls, 106, &[("GraphicBank", "86114797")]),
            test_plm_comp(pub_cls, 107, &[("GraphicBank", "86114797")]),
        ];
        let scene = PlmScene::from_parts_for_test(nodes, components);
        let spots = extract_wrcg_spectators(&scene, &[], "JP_JAPAN", Some(0x10));
        let names: BTreeSet<&str> = spots.iter().map(|s| s.node_name.as_str()).collect();
        assert_eq!(names, BTreeSet::from(["Marshal_5", "Medic_4"]));
        assert!(
            spots
                .iter()
                .all(|s| !s.seated && s.group == "CHARACTERS_PS5")
        );
        let marshal = spots.iter().find(|s| s.node_name == "Marshal_5").unwrap();
        assert_eq!(marshal.position_m, Vec3::new(101.0, 202.0, 50.0));
    }

    #[test]
    fn extract_placed_props_skips_origin_templates_and_deduplicates_utility_poles() {
        use crate::plm::{PlmStaticComponent, PlmStaticInstance};

        let mesh = "PlayAll::GameServices::Mesh";
        let rot180 = Vec3::new(0.0, 0.0, 180.0);
        let mut scene = PlmScene::from_parts_for_test(
            vec![
                test_plm_node(0, 1, None, "Template_TopLamp", Vec3::ZERO, Vec3::ZERO, -1),
                test_plm_node(
                    1,
                    2,
                    None,
                    "Overlap_StreetLamp",
                    Vec3::new(10.3, 20.1, 5.15),
                    Vec3::ZERO,
                    0x10,
                ),
                test_plm_node(
                    2,
                    3,
                    None,
                    "TopLamp_Masthead",
                    Vec3::new(10.0, 20.0, 12.0),
                    Vec3::ZERO,
                    0x10,
                ),
                test_plm_node(
                    3,
                    4,
                    None,
                    "MedianLamp_A",
                    Vec3::new(50.0, 60.0, 5.0),
                    Vec3::ZERO,
                    0x10,
                ),
                test_plm_node(
                    4,
                    5,
                    None,
                    "MedianLamp_B",
                    Vec3::new(50.76, 60.0, 5.0),
                    rot180,
                    0x10,
                ),
            ],
            vec![
                test_plm_comp(mesh, 1, &[("ResourceID", "DATA:/TOP_LAMP_01_01.PSI")]),
                test_plm_comp(mesh, 2, &[("ResourceID", "DATA:/HK_STREET_LAMP_02_01.PSI")]),
                test_plm_comp(mesh, 3, &[("ResourceID", "DATA:/TOP_LAMP_01_01.PSI")]),
                test_plm_comp(mesh, 4, &[("ResourceID", "DATA:/HK_STREET_LAMP_02_01.PSI")]),
                test_plm_comp(mesh, 5, &[("ResourceID", "DATA:/HK_STREET_LAMP_02_01.PSI")]),
            ],
        );
        let mk_inst = |index: usize, name: &str, pos: Vec3| PlmStaticInstance {
            index,
            name: name.into(),
            parent_name: None,
            flags: 0,
            selective_load_mask: 0x3f,
            world_transform: Mat4::from_translation(pos),
        };
        let mk_mesh = |instance_index: usize, uri: &str| PlmStaticComponent {
            class_name: mesh.into(),
            instance_index,
            fields: [("ResourceID".into(), uri.into())].into(),
        };
        scene.static_instances = vec![
            mk_inst(0, "ElectricPost_Primary", Vec3::new(10.0, 20.0, 5.0)),
            mk_inst(1, "ElectricPost_Dup", Vec3::new(10.9, 20.9, 5.5)),
            mk_inst(2, "ElectricPost_Parallel", Vec3::new(12.5, 20.0, 5.0)),
            mk_inst(3, "ElectricPost_End", Vec3::new(10.8, 20.0, 5.0)),
        ];
        scene.static_components = vec![
            mk_mesh(0, "DATA:/JP_ELECTRIC_LINES_MIDDLE_03.PSI"),
            mk_mesh(1, "DATA:/JP_ELECTRIC_LINES_MIDDLE_01.PSI"),
            mk_mesh(2, "DATA:/JP_ELECTRIC_LINES_MIDDLE_01.PSI"),
            mk_mesh(3, "DATA:/JP_ELECTRIC_LINES_END_01.PSI"),
        ];
        let fs = WrcgFs::new(PathBuf::from("__no_inst__"), PathBuf::from("__no_cache__"));
        let (_, props) = extract_placed_props(&fs, None, &scene, Some(0x10));
        let names: BTreeSet<&str> = props.iter().map(|p| p.node_name.as_str()).collect();
        assert_eq!(
            names,
            BTreeSet::from([
                "TopLamp_Masthead",
                "MedianLamp_A",
                "MedianLamp_B",
                "ElectricPost_Primary",
                "ElectricPost_Parallel",
                "ElectricPost_End",
            ])
        );
    }

    #[test]
    fn jp_japan_ss1_extracts_all_officials_and_removes_overlapping_lamps() {
        let install_root = PathBuf::from(DEFAULT_WRCG_INSTALL);
        if !install_root.join("WIN32").join("PKG").is_dir() {
            return;
        }
        let fs = WrcgFs::new(install_root, PathBuf::from("__nonexistent_jp_check__"));
        let pkgs = fs.open_pkg_collection().expect("open PKG");
        let scene = read_plm(
            &fs.read_bytes_with_pkg("WIN32/LEVELS/JP_JAPAN/JP_JAPAN.PLM", Some(&pkgs))
                .expect("read JP_JAPAN.PLM"),
        )
        .expect("parse JP_JAPAN.PLM");

        let spots = extract_wrcg_spectators(&scene, &[], "JP_JAPAN", Some(0x10));
        let officials = spots
            .iter()
            .filter(|s| is_wrcg_official_name(&s.node_name))
            .count();
        assert_eq!(
            officials, 56,
            "expected 56 placed JP_JAPAN SS1 officials (68 raw minus 12 gbank=0 CHARACTERS templates), got {officials}"
        );
        assert!(
            !spots
                .iter()
                .any(|s| s.group.eq_ignore_ascii_case("CHARACTERS")),
            "gbank=0 template pool under CHARACTERS must be skipped"
        );

        let (_, props) = extract_placed_props(&fs, Some(&pkgs), &scene, Some(0x10));
        assert!(
            !props
                .iter()
                .any(|p| !p.is_static_baked && p.world_transform.w_axis.truncate().length() < 1e-2),
            "unplaced (0,0,0) template Mesh nodes must be skipped"
        );
        let primaries: Vec<Vec3> = props
            .iter()
            .filter(|p| classify_utility_pole(&p.psi_path) == Some(UtilityPoleKind::Primary))
            .map(|p| p.world_transform.w_axis.truncate())
            .collect();
        let overlapping_lamps = props
            .iter()
            .filter(|p| classify_utility_pole(&p.psi_path) == Some(UtilityPoleKind::SecondaryLamp))
            .filter(|p| {
                let pos = p.world_transform.w_axis.truncate();
                primaries.iter().any(|pp| {
                    (pos.x - pp.x).powi(2) + (pos.y - pp.y).powi(2) < 0.75 * 0.75
                        && (pos.z - pp.z).abs() < 2.0
                })
            })
            .count();
        assert_eq!(
            overlapping_lamps, 0,
            "no overlapping STREET_LAMP may remain"
        );
        let top_lamps = props
            .iter()
            .filter(|p| p.psi_path.to_ascii_uppercase().contains("TOP_LAMP"))
            .count();
        assert!(
            top_lamps >= 280,
            "TOP_LAMP mastheads must be preserved, got {top_lamps}"
        );
    }

    fn build_parked_car_test_scene() -> PlmScene {
        let pub_cls = "PlayAll::GameServices::PublicComponent";
        let gb_cls = "PlayAll::GameServices::PublicGraphicBankComponent";
        let p = |x, y, z| Vec3::new(x, y, z);
        let nodes = vec![
            test_plm_node(0, 10, None, "Car 18", Vec3::ZERO, Vec3::ZERO, -1),
            test_plm_node(1, 11, None, "MAN_SUMMER_STAND", Vec3::ZERO, Vec3::ZERO, -1),
            test_plm_node(2, 12, None, "Cow_Sit 24", Vec3::ZERO, Vec3::ZERO, -1),
            test_plm_node(3, 13, None, "Sound", Vec3::ZERO, Vec3::ZERO, -1),
            test_plm_node(
                4,
                101,
                None,
                "Car_06",
                p(100.0, 200.0, 50.0),
                p(0.0, 0.0, -20.6),
                0x10,
            ),
            test_plm_node(
                5,
                102,
                None,
                "Vehicule_6",
                p(105.0, 200.0, 50.0),
                p(0.0, 0.0, -45.6),
                0x3f,
            ),
            test_plm_node(
                6,
                103,
                None,
                "Car_WrongStage",
                p(110.0, 200.0, 50.0),
                Vec3::ZERO,
                0x20,
            ),
            test_plm_node(
                7,
                104,
                None,
                "Spectator_1",
                p(115.0, 200.0, 50.0),
                Vec3::ZERO,
                0x10,
            ),
            test_plm_node(
                8,
                105,
                None,
                "Cow_1",
                p(120.0, 200.0, 50.0),
                Vec3::ZERO,
                0x10,
            ),
            test_plm_node(
                9,
                106,
                Some((3, 13)),
                "Car_InSound",
                p(125.0, 200.0, 50.0),
                Vec3::ZERO,
                0x10,
            ),
            test_plm_node(10, 107, None, "Car_Origin", Vec3::ZERO, Vec3::ZERO, 0x10),
        ];
        let components = vec![
            test_plm_comp(gb_cls, 10, &[("MeshType", "0")]),
            test_plm_comp(gb_cls, 11, &[("MeshType", "2")]),
            test_plm_comp(gb_cls, 12, &[("MeshType", "0")]),
            test_plm_comp(pub_cls, 101, &[("GraphicBank", "10")]),
            test_plm_comp(pub_cls, 102, &[("GraphicBank", "10")]),
            test_plm_comp(pub_cls, 103, &[("GraphicBank", "10")]),
            test_plm_comp(pub_cls, 104, &[("GraphicBank", "11")]),
            test_plm_comp(pub_cls, 105, &[("GraphicBank", "12")]),
            test_plm_comp(pub_cls, 106, &[("GraphicBank", "10")]),
            test_plm_comp(pub_cls, 107, &[("GraphicBank", "10")]),
        ];
        PlmScene::from_parts_for_test(nodes, components)
    }

    #[test]
    fn extract_placed_props_extracts_public_component_parked_cars() {
        let root = std::env::temp_dir().join(format!(
            "wrcg_parked_cars_test_{}",
            stage_core::fs_ops::random_hex(6)
        ));
        let car_dir = root.join("WIN32/GRAPH/PROPS/VEHICLES/CAR");
        let snow_dir = root.join("WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS");
        fs::create_dir_all(&car_dir).unwrap();
        fs::create_dir_all(&snow_dir).unwrap();
        fs::write(car_dir.join("CAR_01.PSI"), []).unwrap();
        fs::write(car_dir.join("CAR_03.PSI"), []).unwrap();
        fs::write(snow_dir.join("CAR_01_SNOW.PSI"), []).unwrap();

        let scene = build_parked_car_test_scene();
        let test_fs = WrcgFs::new(root.clone(), PathBuf::from("__no_cache__"));
        let (_, props) = extract_placed_props(&test_fs, None, &scene, Some(0x10));
        let names: BTreeSet<&str> = props.iter().map(|p| p.node_name.as_str()).collect();
        assert_eq!(names, BTreeSet::from(["Car_06", "Vehicule_6"]));
        assert!(
            props
                .iter()
                .all(|p| p.psi_path.contains("/VEHICLES/CAR/") && !p.is_static_baked)
        );
        let car6 = props.iter().find(|p| p.node_name == "Car_06").unwrap();
        assert!(
            (car6.world_transform.w_axis.truncate() - Vec3::new(100.0, 200.0, 50.0)).length()
                < 1e-4
        );

        // Snow stage (`WINTER` graphic bank) prefers `*_SNOW.PSI`.
        let mut snow_nodes = scene.nodes.clone();
        snow_nodes[1].name = "MAN_WINTER_STAND".to_string();
        let snow_scene = PlmScene::from_parts_for_test(snow_nodes, scene.components.clone());
        let (_, snow_props) = extract_placed_props(&test_fs, None, &snow_scene, Some(0x10));
        let _ = stage_core::fs_ops::remove_dir_retry(&root);
        assert_eq!(snow_props.len(), 2);
        assert!(
            snow_props
                .iter()
                .all(|p| p.psi_path == "WIN32/GRAPH/PROPS/VEHICLES/COMMON_CARS/CAR_01_SNOW.PSI")
        );
    }

    #[test]
    fn extract_placed_props_excludes_night_only_construction_lights_and_night_group() {
        use crate::plm::PlmNode;

        let mk_node =
            |index: usize, node_id: u32, parent: Option<(usize, u32)>, name: &str, unk16: i32| {
                PlmNode {
                    index,
                    node_id,
                    parent_id: parent.map_or(0, |(_, pid)| pid),
                    parent_index: parent.map(|(pi, _)| pi),
                    name: name.into(),
                    pos: Vec3::new(10.0 + index as f32, 20.0, 5.0),
                    rot_deg: Vec3::ZERO,
                    scale: Vec3::ONE,
                    unk16,
                    child_count: 0,
                    comp_count: 1,
                    depth: u16::from(parent.is_some()),
                    flags: 0,
                }
            };
        let mesh = "PlayAll::GameServices::Mesh";
        let night_flag = NIGHT_LIGHTING_ONLY_MASK as i32;
        let nodes = vec![
            mk_node(0, 100, None, "NightLighting", 0),
            mk_node(1, 101, None, "DL_CONSTRUCTION_LIGHT_SPOT_9", night_flag),
            mk_node(2, 102, Some((0, 100)), "Night_TopLamp", night_flag),
            mk_node(3, 103, Some((0, 100)), "Night_StreetLamp", night_flag),
            mk_node(4, 104, None, "Day_RoadSign", 0),
            mk_node(5, 105, None, "Stage_StreetLamp", 0x10),
            mk_node(6, 106, None, "Shared_Combined_Mask", 0x0800_0010_u32 as i32),
            mk_node(7, 107, None, "Global_Barrier", -1),
        ];
        let components = vec![
            test_plm_comp(
                mesh,
                101,
                &[("ResourceID", "DATA:/CONSTRUCTION_LIGHT_01_02.PSI")],
            ),
            test_plm_comp(mesh, 102, &[("ResourceID", "DATA:/TOP_LAMP_01_01.PSI")]),
            test_plm_comp(
                mesh,
                103,
                &[("ResourceID", "DATA:/EU_STREET_LAMP_01_01.PSI")],
            ),
            test_plm_comp(mesh, 104, &[("ResourceID", "DATA:/ROAD_SIGN.PSI")]),
            test_plm_comp(
                mesh,
                105,
                &[("ResourceID", "DATA:/EU_STREET_LAMP_01_01.PSI")],
            ),
            test_plm_comp(
                mesh,
                106,
                &[("ResourceID", "DATA:/CONSTRUCTION_LIGHT_02_01.PSI")],
            ),
            test_plm_comp(mesh, 107, &[("ResourceID", "DATA:/BARRIER.PSI")]),
        ];
        let scene = PlmScene::from_parts_for_test(nodes, components);
        let fs = WrcgFs::new(PathBuf::from("__no_inst__"), PathBuf::from("__no_cache__"));
        let (_, props) = extract_placed_props(&fs, None, &scene, Some(0x10));
        let kept: BTreeSet<&str> = props.iter().map(|p| p.node_name.as_str()).collect();
        assert_eq!(
            kept,
            BTreeSet::from([
                "Day_RoadSign",
                "Stage_StreetLamp",
                "Shared_Combined_Mask",
                "Global_Barrier",
            ])
        );
    }

    #[test]
    fn extract_placed_props_keeps_world_origin_far_backdrop_meshes() {
        use crate::plm::PlmNode;

        let mk_node = |index: usize, node_id: u32, name: &str, pos: Vec3| PlmNode {
            index,
            node_id,
            parent_id: 0,
            parent_index: None,
            name: name.into(),
            pos,
            rot_deg: Vec3::ZERO,
            scale: Vec3::ONE,
            unk16: 0,
            child_count: 0,
            comp_count: 1,
            depth: 0,
            flags: 0,
        };
        let mesh = "PlayAll::GameServices::Mesh";
        let nodes = vec![
            mk_node(0, 200, "FinlandBackdrop", Vec3::ZERO),
            mk_node(1, 201, "CroatiaBackdrop", Vec3::ZERO),
            mk_node(2, 202, "MountainBackdrop", Vec3::ZERO),
            mk_node(3, 203, "origin_far_mesh_node", Vec3::ZERO),
            mk_node(4, 204, "UnplacedTemplateProp", Vec3::ZERO),
            mk_node(5, 205, "PlacedRegularProp", Vec3::new(10.0, 0.0, 0.0)),
        ];
        let components = vec![
            test_plm_comp(
                mesh,
                200,
                &[("ResourceID", "DATA:/FI2_FINLAND_FAR_MESH.PSI")],
            ),
            test_plm_comp(
                mesh,
                201,
                &[("ResourceID", "DATA:/HR_CROATIA_FAR_MESH.PSI")],
            ),
            test_plm_comp(mesh, 202, &[("ResourceID", "DATA:/FR_FAR_MOUNTAIN_02.PSI")]),
            test_plm_comp(mesh, 203, &[("ResourceID", "DATA:/BACKDROP.PSI")]),
            test_plm_comp(mesh, 204, &[("ResourceID", "DATA:/REGULAR_BARREL.PSI")]),
            test_plm_comp(mesh, 205, &[("ResourceID", "DATA:/REGULAR_SIGN.PSI")]),
        ];
        let scene = PlmScene::from_parts_for_test(nodes, components);
        let fs = WrcgFs::new(PathBuf::from("__no_inst__"), PathBuf::from("__no_cache__"));
        let (_, props) = extract_placed_props(&fs, None, &scene, Some(0x10));
        let kept: BTreeSet<&str> = props.iter().map(|p| p.node_name.as_str()).collect();
        assert_eq!(
            kept,
            BTreeSet::from([
                "FinlandBackdrop",
                "CroatiaBackdrop",
                "MountainBackdrop",
                "origin_far_mesh_node",
                "PlacedRegularProp",
            ])
        );
    }

    #[test]
    fn inactive_stage_prefixed_marketing_arches_are_filtered_for_active_spline() {
        let mk_node = |index: usize, node_id: u32, name: &str| PlmNode {
            index,
            node_id,
            parent_index: None,
            parent_id: 0,
            name: name.to_string(),
            pos: Vec3::new(10.0 + index as f32, 0.0, 0.0),
            rot_deg: Vec3::ZERO,
            scale: Vec3::ONE,
            unk16: -1,
            child_count: 0,
            comp_count: 1,
            depth: 0,
            flags: 0,
        };
        let mesh = "Scene::Mesh";
        let nodes = vec![
            mk_node(0, 1, "ES1_Arch_Marketing_Wolf"),
            mk_node(1, 2, "SS1R_Arch_Marketing_Wolf"),
            mk_node(2, 3, "SS2_Arch_Marketing_Wolf"),
            mk_node(3, 4, "SS2R_Arch_Marketing_Wolf"),
            mk_node(4, 5, "Arch_Marketing_Generic"),
            mk_node(5, 6, "ES1_Roadside_House"),
        ];
        let components = (1u32..=6)
            .map(|id| {
                test_plm_comp(
                    mesh,
                    id,
                    &[("ResourceID", "DATA:/GRAPH/MARKETING/ARCH_WOLF.PSI")],
                )
            })
            .collect();
        let scene = PlmScene::from_parts_for_test(nodes, components);
        let fs = WrcgFs::new(PathBuf::from("__no_inst__"), PathBuf::from("__no_cache__"));
        let (_, props) =
            extract_placed_props_for_stage(&fs, None, &scene, Some(0x10), Some("SS2_TrackSpline"));
        let kept: BTreeSet<&str> = props.iter().map(|p| p.node_name.as_str()).collect();
        assert_eq!(
            kept,
            BTreeSet::from([
                "SS2_Arch_Marketing_Wolf",
                "Arch_Marketing_Generic",
                "ES1_Roadside_House",
            ])
        );
    }
}
