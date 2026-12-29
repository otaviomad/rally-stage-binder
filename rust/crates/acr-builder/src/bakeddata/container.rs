//! Core UE 5.6 6-slot `BakedDataContainer` `.uexp`/`.uasset` serializer, parser, and builder.
//!
//! Supports all 6 USMAP slots of ACR 0.7's `BakedDataContainer`:
//! - Slot 0: `BakedMeshCollisionData` (`Array<MeshColliderData>`)
//! - Slot 1: `BakedSimpleCollisionData` (`Array<SimpleColliderAggregatedData>`)
//! - Slot 2: `DataLayerToMeshCollisionDataIndices` (`Map<FName, CollidersStrides>`)
//! - Slot 3: `DataLayerToSimpleCollisionDataIndices` (`Map<FName, CollidersStrides>`)
//! - Slot 4: `BakedSplinesData` (`Array<AISplineData>`)
//! - Slot 5: `DataLayerToSplineDataIndices` (`Map<FName, SplineDataIndicesSet>`)

use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use ue_asset::package::{FullExportEntry, FullImportEntry, PACKAGE_TAG, UAssetHeader};
use ue_asset::properties::UnversionedHeader;
use wrcg_formats::route::RoutePoint;

use super::io::{
    read_f32_vec, read_f64, read_fname, read_fstring, read_futf8string, read_i32, read_u8,
    read_u16, read_u32, read_u32_vec, write_fname, write_futf8string,
};
use super::materials::{
    ACR07_CATALOG_LEN, AcrRegion, acr07_phys_material_index, catalog_package_path,
    classify_wall_material,
};
use super::simple::{
    SimpleBoxCollider, SimpleCapsuleCollider, SimpleColliderAggregatedData, SimpleSphereCollider,
};
use super::splines::{AiSplineData, DataLayerSplineIndicesEntry, SplineBuildSpec};
use super::ue_z_up_to_dm_y_up;
use super::vertex_colors::{
    RouteColorSample, VertexColorMaskConfig, build_route_color_samples, compute_mesh_vertex_colors,
};

/// `FTransform` serialized inside `MeshColliderData` via UE5 unversioned struct header.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshColliderTransform {
    /// Raw 2-byte unversioned fragment (`0x0780` when `Translation` is zero-masked, `0x0700` when all 3 present).
    pub unversioned_frag: u16,
    /// Optional 1-byte zero mask (present iff `(unversioned_frag & 0x0080) != 0`).
    pub zero_mask: Option<u8>,
    pub rotation_xyzw: Option<[f64; 4]>,
    pub translation_xyz: Option<[f64; 3]>,
    pub scale_xyz: Option<[f64; 3]>,
}

impl Default for MeshColliderTransform {
    fn default() -> Self {
        // Matches cooked ACR BakedData: Rotation=(0,0,0,1), Translation=zero-masked, Scale3D=(1,1,1).
        Self {
            unversioned_frag: 0x0780,
            zero_mask: Some(0x02),
            rotation_xyzw: Some([0.0, 0.0, 0.0, 1.0]),
            translation_xyz: None,
            scale_xyz: Some([1.0, 1.0, 1.0]),
        }
    }
}

/// Single Kunos DM `MeshColliderData` entry in `BakedDataContainer.BakedMeshCollisionData`.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshColliderData {
    pub transform: MeshColliderTransform,
    /// Flat vertex positions `[x0, y0, z0, ...]` in Kunos DM Y-up frame `(x, z, -y)`.
    pub positions: Vec<f32>,
    /// Flat RGBA color array (`4 * vertex_count` for `MeshVertexDataMapping` masks, or 4-float constant).
    pub colors: Vec<f32>,
    /// Flat triangle vertex indices `[i0, i1, i2, ...]`.
    pub indices: Vec<u32>,
    /// `FPackageIndex` negative import index referencing a `DMPhysicalMaterial`.
    pub phys_material_import: i32,
    /// `Owner` `FSoftObjectPath`: `PackageName` (`FName` index + number).
    pub owner_package_name: (i32, i32),
    /// `Owner` `FSoftObjectPath`: `AssetName` (`FName` index + number).
    pub owner_asset_name: (i32, i32),
    /// `Owner` `FSoftObjectPath`: `SubPathString` (e.g. `"PersistentLevel.WrcgDePanzerplatteRoad000"`).
    pub owner_sub_path: String,
}

impl MeshColliderData {
    pub fn vertex_count(&self) -> usize {
        self.positions.len() / 3
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Single `CollidersStride` entry in `DataLayerToMeshCollisionDataIndices` or
/// `DataLayerToSimpleCollisionDataIndices`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollidersStride {
    pub index: u32,
    pub colliders_num: u32,
}

/// Single map entry `(DataLayer FName -> TSet<CollidersStride>)` in `BakedDataContainer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataLayerStridesEntry {
    pub layer_name: (i32, i32),
    pub strides: Vec<CollidersStride>,
}

/// Complete binary `BakedDataContainer` `.uexp` payload covering all 6 ACR 0.7 USMAP slots.
#[derive(Debug, Clone, PartialEq)]
pub struct BakedDataUexp {
    /// Raw top-level `FUnversionedHeader` bytes (`00 02 01 03` for 2-slot legacy, `00 09` for 4-slot, `00 0D` for 6-slot).
    pub header_bytes: Vec<u8>,
    /// Slot 0: `BakedMeshCollisionData`.
    pub meshes: Vec<MeshColliderData>,
    /// Slot 1: `BakedSimpleCollisionData` (tree trunks, poles, barriers).
    pub simple_colliders: Vec<SimpleColliderAggregatedData>,
    /// Primary/default `DataLayer` mesh strides (kept in sync with `mesh_data_layer_strides` for API compatibility).
    pub strides: Vec<CollidersStride>,
    /// Slot 2: `DataLayerToMeshCollisionDataIndices` (supports Forward/Reverse/None `DataLayers`).
    pub mesh_data_layer_strides: Vec<DataLayerStridesEntry>,
    /// Slot 3: `DataLayerToSimpleCollisionDataIndices` (supports Forward/Reverse/None `DataLayers`).
    pub simple_data_layer_strides: Vec<DataLayerStridesEntry>,
    /// Slot 4: `BakedSplinesData` (`AISplineData` entries).
    pub splines: Vec<AiSplineData>,
    /// Slot 5: `DataLayerToSplineDataIndices` (`Map<FName, SplineDataIndicesSet>`).
    pub spline_data_layer_indices: Vec<DataLayerSplineIndicesEntry>,
    /// Optional human-readable names for custom `FName` keys (e.g. `"DL_Forward"`, `"DL_Reverse"`, `"CenterSpline"`).
    pub extra_name_entries: Vec<String>,
    /// 4-byte object trailer (`00 00 00 00`) before `PACKAGE_TAG`.
    pub object_trailer: [u8; 4],
}

impl BakedDataUexp {
    /// Parse a cooked UE 5.6 `DA_*BakedData.uexp` byte buffer (supports 2-slot legacy,
    /// 4-slot ACR 0.7 simple+mesh, and full 6-slot ACR 0.7 mesh+simple+splines layouts).
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < 12 {
            bail!("BakedData .uexp too short ({} bytes)", data.len());
        }
        let tail = data
            .get(data.len() - 4..)
            .ok_or_else(|| anyhow::anyhow!("BakedData .uexp missing trailing PACKAGE_TAG"))?;
        let magic = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
        if magic != PACKAGE_TAG {
            bail!("Missing UE PACKAGE_TAG at end of BakedData .uexp (got 0x{magic:08X})");
        }

        let mut pos = 0usize;
        let top_hdr = UnversionedHeader::read(data, &mut pos)?;
        let header_bytes = data[..pos].to_vec();

        let mut meshes = Vec::new();
        let mut simple_colliders = Vec::new();
        let mut mesh_data_layer_strides = Vec::new();
        let mut simple_data_layer_strides = Vec::new();
        let mut splines = Vec::new();
        let mut spline_data_layer_indices = Vec::new();

        for (slot, is_zero) in top_hdr.slots() {
            if is_zero {
                continue;
            }
            match slot {
                0 => meshes = parse_mesh_collider_array(data, &mut pos)?,
                1 => simple_colliders = parse_simple_collider_array(data, &mut pos)?,
                2 => mesh_data_layer_strides = parse_strides_map(data, &mut pos)?,
                3 => simple_data_layer_strides = parse_strides_map(data, &mut pos)?,
                4 => splines = parse_splines_array(data, &mut pos)?,
                5 => {
                    spline_data_layer_indices =
                        DataLayerSplineIndicesEntry::parse_map(data, &mut pos)?;
                }
                other => bail!("Unexpected BakedDataContainer slot {other} at offset {pos}"),
            }
        }

        if pos + 8 != data.len() {
            bail!(
                "Trailing bytes mismatch in BakedData .uexp: parsed to {pos}, expected {}",
                data.len() - 8
            );
        }
        let tr = data
            .get(pos..pos + 4)
            .ok_or_else(|| anyhow::anyhow!("Missing 4-byte object trailer at offset {pos}"))?;
        let object_trailer = [tr[0], tr[1], tr[2], tr[3]];
        let strides = mesh_data_layer_strides
            .first()
            .map(|e| e.strides.clone())
            .unwrap_or_default();

        Ok(Self {
            header_bytes,
            meshes,
            simple_colliders,
            strides,
            mesh_data_layer_strides,
            simple_data_layer_strides,
            splines,
            spline_data_layer_indices,
            extra_name_entries: Vec::new(),
            object_trailer,
        })
    }

    /// Serialize back to exact UE 5.6 `DA_*BakedData.uexp` binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let default_mesh_map;
        let mesh_map: &[DataLayerStridesEntry] = if !self.mesh_data_layer_strides.is_empty() {
            &self.mesh_data_layer_strides
        } else if !self.strides.is_empty() {
            default_mesh_map = [DataLayerStridesEntry {
                layer_name: (2, 0),
                strides: self.strides.clone(),
            }];
            &default_mesh_map
        } else {
            &[]
        };

        let mut active_slots = Vec::new();
        if !self.meshes.is_empty() || !mesh_map.is_empty() {
            active_slots.push((0, false));
        }
        if !self.simple_colliders.is_empty() || !self.simple_data_layer_strides.is_empty() {
            active_slots.push((1, false));
        }
        if !mesh_map.is_empty() {
            active_slots.push((2, false));
        }
        if !self.simple_data_layer_strides.is_empty() {
            active_slots.push((3, false));
        }
        if !self.splines.is_empty() || !self.spline_data_layer_indices.is_empty() {
            active_slots.push((4, false));
        }
        if !self.spline_data_layer_indices.is_empty() {
            active_slots.push((5, false));
        }

        let mut out =
            Vec::with_capacity(1024 + self.meshes.len() * 256 + self.simple_colliders.len() * 128);
        UnversionedHeader::from_slots(&active_slots).write(&mut out);

        for &(slot, _) in &active_slots {
            match slot {
                0 => write_mesh_collider_array(&self.meshes, &mut out),
                1 => write_simple_collider_array(&self.simple_colliders, &mut out),
                2 => write_strides_map(mesh_map, &mut out),
                3 => write_strides_map(&self.simple_data_layer_strides, &mut out),
                4 => write_splines_array(&self.splines, &mut out),
                5 => DataLayerSplineIndicesEntry::write_map(
                    &self.spline_data_layer_indices,
                    &mut out,
                ),
                _ => {}
            }
        }

        out.extend_from_slice(&self.object_trailer);
        out.extend_from_slice(&PACKAGE_TAG.to_le_bytes());
        out
    }

    pub fn total_vertices(&self) -> usize {
        self.meshes.iter().map(MeshColliderData::vertex_count).sum()
    }

    pub fn total_triangles(&self) -> usize {
        self.meshes
            .iter()
            .map(MeshColliderData::triangle_count)
            .sum()
    }

    pub fn total_simple_primitives(&self) -> usize {
        self.simple_colliders
            .iter()
            .map(SimpleColliderAggregatedData::primitive_count)
            .sum()
    }

    /// Omit any `AISplineData` entries whose spatial acceleration grid (`grid_elements_data`)
    /// is empty and drop orphaned `DataLayerToSplineDataIndices` mappings so emitted
    /// `DA_*BakedData` packages contain Slots 0..3 only (matching `DA_MainMenuWalesBakedData`)
    /// whenever no populated spatial spline grid exists.
    pub fn strip_empty_grid_splines(&mut self) {
        let mut old_to_new: Vec<Option<i32>> = Vec::with_capacity(self.splines.len());
        let mut kept_splines = Vec::with_capacity(self.splines.len());
        for spline in self.splines.drain(..) {
            if spline.base_spline_data.grid_elements_data.is_empty() {
                old_to_new.push(None);
            } else {
                old_to_new.push(Some(kept_splines.len() as i32));
                kept_splines.push(spline);
            }
        }
        self.splines = kept_splines;
        if self.splines.is_empty() {
            self.spline_data_layer_indices.clear();
        } else {
            self.spline_data_layer_indices.retain_mut(|entry| {
                entry.spline_indices = entry
                    .spline_indices
                    .iter()
                    .filter_map(|&idx| {
                        usize::try_from(idx)
                            .ok()
                            .and_then(|u| old_to_new.get(u).copied().flatten())
                    })
                    .collect();
                !entry.spline_indices.is_empty()
            });
        }
        let serialized = self.to_bytes();
        let mut hdr_pos = 0usize;
        if UnversionedHeader::read(&serialized, &mut hdr_pos).is_ok() {
            self.header_bytes = serialized[..hdr_pos].to_vec();
        }
    }

    /// Serialize this `BakedDataUexp` together with a valid cooked UE 5.6 `DA_*BakedData.uasset`
    /// header containing `BakedDataContainer` + all referenced `DMPhysicalMaterial` imports
    /// (covering both legacy `PHYSICS_ORDER` and ACR 0.7 regional/winter materials).
    pub fn to_package_bytes(
        &self,
        package_path: &str,
        object_name: &str,
        level_package_path: &str,
        level_name: &str,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let mut names: Vec<String> = vec![
            level_package_path.to_string(),            // 0: Owner PackageName
            level_name.to_string(),                    // 1: Owner AssetName
            "None".to_string(),                        // 2: Default DataLayer FName
            object_name.to_string(),                   // 3
            package_path.to_string(),                  // 4
            "/Script/CoreUObject".to_string(),         // 5
            "Package".to_string(),                     // 6
            "/Script/dmphysics".to_string(),           // 7
            "BakedDataContainer".to_string(),          // 8
            "Default__BakedDataContainer".to_string(), // 9
            "Class".to_string(),                       // 10
            "DMPhysicalMaterial".to_string(),          // 11
        ];
        // Append any custom DataLayer/Spline FNames starting at index 12.
        for extra in &self.extra_name_entries {
            names.push(extra.clone());
        }

        let mut imports: Vec<FullImportEntry> = vec![
            FullImportEntry::new(7, 8, -3, 9),
            FullImportEntry::new(5, 10, -3, 8),
            FullImportEntry::new(5, 6, 0, 7),
        ];

        // Collect all unique catalog indices referenced by meshes AND simple colliders.
        let mut pm_import_map: BTreeMap<usize, i32> = BTreeMap::new();
        let mut preload_deps: Vec<i32> = Vec::new();
        let mut register_pm = |raw_import: i32| {
            let phys_idx = (-(raw_import + 3)).clamp(0, (ACR07_CATALOG_LEN - 1) as i32) as usize;
            if let std::collections::btree_map::Entry::Vacant(e) = pm_import_map.entry(phys_idx) {
                let pm_pkg = catalog_package_path(phys_idx)
                    .unwrap_or("/Game/Data/Gameplay/PhysicalMaterials/PM_SurfaceGravelFine");
                let pm_short = pm_pkg.rsplit('/').next().unwrap_or(pm_pkg);
                let pkg_name_idx = names.len() as i32;
                names.push(pm_pkg.to_string());
                let obj_name_idx = names.len() as i32;
                names.push(pm_short.to_string());

                let pkg_imp = -(imports.len() as i32 + 1);
                imports.push(FullImportEntry::new(5, 6, 0, pkg_name_idx));
                let obj_imp = -(imports.len() as i32 + 1);
                imports.push(FullImportEntry::new(7, 11, pkg_imp, obj_name_idx));
                preload_deps.push(obj_imp);
                e.insert(obj_imp);
            }
        };

        for mesh in &self.meshes {
            register_pm(mesh.phys_material_import);
        }
        for simple in &self.simple_colliders {
            register_pm(simple.phys_material_import);
        }

        let create_before_ser_deps = preload_deps.len() as i32;
        preload_deps.push(-2);
        preload_deps.push(-1);

        let mut remapped = self.clone();
        for mesh in &mut remapped.meshes {
            let phys_idx = (-(mesh.phys_material_import + 3))
                .clamp(0, (ACR07_CATALOG_LEN - 1) as i32) as usize;
            mesh.phys_material_import = pm_import_map[&phys_idx];
            mesh.owner_package_name = (0, 0);
            mesh.owner_asset_name = (1, 0);
        }
        for simple in &mut remapped.simple_colliders {
            let phys_idx = (-(simple.phys_material_import + 3))
                .clamp(0, (ACR07_CATALOG_LEN - 1) as i32) as usize;
            simple.phys_material_import = pm_import_map[&phys_idx];
            simple.owner_package_name = (0, 0);
            simple.owner_asset_name = (1, 0);
        }

        let uexp = remapped.to_bytes();
        let serial_size = uexp.len().saturating_sub(4) as i64;
        let exports = vec![build_baked_data_export(serial_size, create_before_ser_deps)];

        let name_cnt = names.len() as i32;
        let header = UAssetHeader {
            folder_name: package_path.to_string(),
            package_flags: ue_asset::package::DEFAULT_COOKED_PACKAGE_FLAGS,
            names,
            names_referenced_from_export_data_count: name_cnt,
            imports,
            exports,
            preload_dependencies: preload_deps,
            data_resources: Vec::new(),
            trailing_null_bytes: 0,
        };
        let uasset = header.serialize(uexp.len());
        Ok((uasset, uexp))
    }

    /// Write both `.uasset` and `.uexp` to disk.
    pub fn write_package(
        &self,
        uasset_path: &Path,
        package_path: &str,
        object_name: &str,
        level_package_path: &str,
        level_name: &str,
    ) -> Result<()> {
        let (uasset, uexp) =
            self.to_package_bytes(package_path, object_name, level_package_path, level_name)?;
        if let Some(parent) = uasset_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(uasset_path, &uasset)?;
        fs::write(uasset_path.with_extension("uexp"), &uexp)?;
        Ok(())
    }
}

/// High-level summary of a cooked UE 5.6 `DA_*BakedData.uasset` header.
#[derive(Debug, Clone)]
pub struct BakedDataPackageHeader {
    pub legacy_file_version: i32,
    pub total_header_size: i32,
    pub folder_name: String,
    pub name_map: Vec<String>,
    pub export_count: i32,
    pub export_offset: i32,
    pub import_count: i32,
    pub import_offset: i32,
}

/// Inspect a cooked UE 5.6 `.uasset` header (`LegacyFileVersion = -9`), reading
/// `FolderName`, `NameMap`, `ExportCount`/`ExportOffset`, and `ImportCount`/`ImportOffset`.
pub fn inspect_baked_uasset(uasset_path: &Path) -> Result<BakedDataPackageHeader> {
    let data = fs::read(uasset_path)
        .with_context(|| format!("Failed to read {}", uasset_path.display()))?;
    if data.len() < 64 {
        bail!("uasset too short ({} bytes)", data.len());
    }
    let mut header_pos = 0usize;
    let tag = read_u32(&data, &mut header_pos)?;
    if tag != PACKAGE_TAG {
        bail!("Invalid UE package tag 0x{tag:08X}");
    }
    let legacy_file_version = read_i32(&data, &mut header_pos)?;
    if legacy_file_version != -9 {
        bail!("Expected UE 5.6 LegacyFileVersion -9, got {legacy_file_version}");
    }
    let mut fixed_pos = 44usize;
    let total_header_size = read_i32(&data, &mut fixed_pos)?;
    let cv_count = read_i32(&data, &mut fixed_pos)?;
    let mut pos = 52usize + (cv_count.max(0) as usize) * 20;

    let folder_name = read_fstring(&data, &mut pos)?;
    let _package_flags = read_u32(&data, &mut pos)?;
    let name_count = read_i32(&data, &mut pos)?;
    let name_offset = read_i32(&data, &mut pos)?;
    pos += 8; // SoftObjectPathsCount + SoftObjectPathsOffset
    let _localization_id = read_fstring(&data, &mut pos)?;
    pos += 4;
    let export_count = read_i32(&data, &mut pos)?;
    let export_offset = read_i32(&data, &mut pos)?;
    let import_count = read_i32(&data, &mut pos)?;
    let import_offset = read_i32(&data, &mut pos)?;

    let mut name_map = Vec::with_capacity(name_count.max(0) as usize);
    let mut np = name_offset as usize;
    for _ in 0..name_count {
        name_map.push(read_fstring(&data, &mut np)?);
        np += 4;
    }

    Ok(BakedDataPackageHeader {
        legacy_file_version,
        total_header_size,
        folder_name,
        name_map,
        export_count,
        export_offset,
        import_count,
        import_offset,
    })
}

/// High-level builder for creating full ACR 0.7 6-slot Kunos DM `BakedDataUexp` packages.
#[derive(Debug, Default)]
pub struct BakedCollisionBuilder {
    region: AcrRegion,
    meshes: Vec<MeshColliderData>,
    simple_colliders: Vec<SimpleColliderAggregatedData>,
    splines: Vec<AiSplineData>,
    extra_name_entries: Vec<String>,
    mesh_layer_indices: BTreeMap<String, Vec<u32>>,
    simple_layer_indices: BTreeMap<String, Vec<u32>>,
    spline_layer_indices: BTreeMap<String, Vec<i32>>,
    route_samples: Vec<RouteColorSample>,
    color_config: VertexColorMaskConfig,
}

impl BakedCollisionBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a builder configured for a specific ACR 0.7 biome/region.
    pub fn with_region(region: AcrRegion) -> Self {
        Self {
            region,
            ..Self::default()
        }
    }

    /// Attach a route centerline so added triangle meshes automatically receive per-vertex
    /// ACR 0.7 `MeshVertexDataMapping` `[R, G, B, A]` masks (ideal-line trajectory grip,
    /// dual-track wear, wetness/puddle pooling, and road-to-verge transition).
    pub fn set_route_vertex_colors(&mut self, route: &[RoutePoint], cfg: VertexColorMaskConfig) {
        self.route_samples = build_route_color_samples(route, cfg.shift_m);
        self.color_config = cfg;
    }

    pub fn region(&self) -> AcrRegion {
        self.region
    }

    /// Add a UE Z-up triangle mesh under the default `"None"` `DataLayer`, converting vertices
    /// to Kunos DM Y-up `(x, z, -y)`, applying wall-material reclassification if requested,
    /// synthesizing per-vertex `MeshVertexDataMapping` colors when route samples are attached,
    /// and resolving the physical material against the unified ACR 0.7 catalog.
    pub fn add_ue_mesh(
        &mut self,
        owner_sub_path: impl Into<String>,
        ue_vertices: &[[f32; 3]],
        indices: Vec<u32>,
        phys_material: &str,
        reclassify_walls: bool,
    ) -> Result<usize> {
        self.add_ue_mesh_for_layer(
            "None",
            owner_sub_path,
            ue_vertices,
            indices,
            phys_material,
            reclassify_walls,
        )
    }

    /// Add a UE Z-up triangle mesh assigned to a specific `DataLayer` (`"None"`, `"DL_Forward"`, `"DL_Reverse"`).
    pub fn add_ue_mesh_for_layer(
        &mut self,
        data_layer: &str,
        owner_sub_path: impl Into<String>,
        ue_vertices: &[[f32; 3]],
        indices: Vec<u32>,
        phys_material: &str,
        reclassify_walls: bool,
    ) -> Result<usize> {
        let mut positions = Vec::with_capacity(ue_vertices.len() * 3);
        for &v in ue_vertices {
            let dm = ue_z_up_to_dm_y_up(v);
            positions.extend_from_slice(&dm);
        }
        let effective_mat = if reclassify_walls {
            classify_wall_material(phys_material, &positions, &indices)
        } else {
            phys_material
        };
        let phys_idx = acr07_phys_material_index(effective_mat).ok_or_else(|| {
            anyhow::anyhow!("Unknown DMPhysicalMaterial '{effective_mat}' not in ACR 0.7 catalog")
        })?;
        let colors =
            compute_mesh_vertex_colors(ue_vertices, &self.route_samples, self.color_config);

        let mesh_index = self.meshes.len() as u32;
        self.meshes.push(MeshColliderData {
            transform: MeshColliderTransform::default(),
            positions,
            colors,
            indices,
            phys_material_import: -((phys_idx as i32) + 3),
            owner_package_name: (0, 0),
            owner_asset_name: (1, 0),
            owner_sub_path: owner_sub_path.into(),
        });
        self.mesh_layer_indices
            .entry(data_layer.to_string())
            .or_default()
            .push(mesh_index);
        Ok(phys_idx)
    }

    /// Add an aggregated primitive simple collider entry (`Boxes`, `Spheres`, `Capsules`)
    /// for tree trunks, poles, or barriers under a specified `DataLayer` (`"None"`, `"DL_Forward"`, `"DL_Reverse"`).
    pub fn add_simple_collider(
        &mut self,
        data_layer: &str,
        owner_sub_path: impl Into<String>,
        phys_material: &str,
        boxes: Vec<SimpleBoxCollider>,
        spheres: Vec<SimpleSphereCollider>,
        capsules: Vec<SimpleCapsuleCollider>,
    ) -> Result<usize> {
        let phys_idx = acr07_phys_material_index(phys_material).ok_or_else(|| {
            anyhow::anyhow!("Unknown DMPhysicalMaterial '{phys_material}' not in ACR 0.7 catalog")
        })?;
        let idx = self.simple_colliders.len() as u32;
        self.simple_colliders.push(SimpleColliderAggregatedData {
            boxes,
            spheres,
            capsules,
            phys_material_import: -((phys_idx as i32) + 3),
            owner_package_name: (0, 0),
            owner_asset_name: (1, 0),
            owner_sub_path: owner_sub_path.into(),
        });
        self.simple_layer_indices
            .entry(data_layer.to_string())
            .or_default()
            .push(idx);
        Ok(phys_idx)
    }

    /// Convenience helper: add a vertical tree-trunk or roadside pole capsule collider.
    pub fn add_capsule_collider(
        &mut self,
        data_layer: &str,
        owner_sub_path: impl Into<String>,
        phys_material: &str,
        capsule: SimpleCapsuleCollider,
    ) -> Result<usize> {
        self.add_simple_collider(
            data_layer,
            owner_sub_path,
            phys_material,
            Vec::new(),
            Vec::new(),
            vec![capsule],
        )
    }

    /// Convenience helper: add a barrier/wall primitive box collider.
    pub fn add_box_collider(
        &mut self,
        data_layer: &str,
        owner_sub_path: impl Into<String>,
        phys_material: &str,
        box_collider: SimpleBoxCollider,
    ) -> Result<usize> {
        self.add_simple_collider(
            data_layer,
            owner_sub_path,
            phys_material,
            vec![box_collider],
            Vec::new(),
            Vec::new(),
        )
    }

    /// Add an `AiSplineData` synthesized from a WRCG route polyline and bind it to `data_layer`
    /// (e.g. `"DL_Forward"` or `"DL_Reverse"`).
    pub fn add_route_spline(
        &mut self,
        data_layer: &str,
        spline_id_name: &str,
        route: &[RoutePoint],
        shift_m: [f32; 3],
        spec: SplineBuildSpec,
    ) -> usize {
        let id_fname = self.intern_name(spline_id_name);
        let spline = AiSplineData::from_route(id_fname, route, shift_m, spec);
        self.add_spline_for_layer(data_layer, spline)
    }

    /// Add a prebuilt `AiSplineData` bound to `data_layer`.
    pub fn add_spline_for_layer(&mut self, data_layer: &str, spline: AiSplineData) -> usize {
        let idx = self.splines.len();
        self.splines.push(spline);
        self.spline_layer_indices
            .entry(data_layer.to_string())
            .or_default()
            .push(idx as i32);
        idx
    }

    fn intern_name(&mut self, name: &str) -> (i32, i32) {
        if name == "None" {
            return (2, 0);
        }
        if let Some(pos) = self.extra_name_entries.iter().position(|n| n == name) {
            return (12 + pos as i32, 0);
        }
        let idx = 12 + self.extra_name_entries.len() as i32;
        self.extra_name_entries.push(name.to_string());
        (idx, 0)
    }

    /// Finalize into a complete 6-slot ACR 0.7 `BakedDataUexp` with compressed contiguous
    /// `DataLayer` stride maps for meshes, simple colliders, and splines.
    pub fn build(mut self) -> BakedDataUexp {
        let mesh_map = std::mem::take(&mut self.mesh_layer_indices);
        let simple_map = std::mem::take(&mut self.simple_layer_indices);
        let spline_map = std::mem::take(&mut self.spline_layer_indices);
        let mesh_entries = build_layer_strides_entries(&mut self, &mesh_map);
        let simple_entries = build_layer_strides_entries(&mut self, &simple_map);
        let spline_entries = build_layer_spline_entries(&mut self, &spline_map);

        let primary_strides = mesh_entries
            .first()
            .map(|e| e.strides.clone())
            .unwrap_or_default();

        let mut out = BakedDataUexp {
            header_bytes: Vec::new(),
            meshes: self.meshes,
            simple_colliders: self.simple_colliders,
            strides: primary_strides,
            mesh_data_layer_strides: mesh_entries,
            simple_data_layer_strides: simple_entries,
            splines: self.splines,
            spline_data_layer_indices: spline_entries,
            extra_name_entries: self.extra_name_entries,
            object_trailer: [0, 0, 0, 0],
        };

        // Populate `header_bytes` to match the serialized unversioned header.
        let serialized = out.to_bytes();
        let mut hdr_pos = 0usize;
        if UnversionedHeader::read(&serialized, &mut hdr_pos).is_ok() {
            out.header_bytes = serialized[..hdr_pos].to_vec();
        }
        out
    }
}

fn build_baked_data_export(serial_size: i64, create_before_ser_deps: i32) -> FullExportEntry {
    FullExportEntry {
        class_index: -2,
        super_index: 0,
        template_index: -1,
        outer_index: 0,
        object_name: (3, 0),
        object_flags: 0x0000_000B,
        serial_size,
        serial_offset: 0,
        b_forced_export: 0,
        b_not_for_client: 0,
        b_not_for_server: 0,
        b_is_inherited_instance: 0,
        package_flags: 0,
        b_not_always_loaded_for_editor_game: 0,
        b_is_asset: 1,
        b_generate_public_hash: 0,
        first_export_dependency: 0,
        ser_before_ser_deps: 0,
        create_before_ser_deps,
        ser_before_create_deps: 2,
        create_before_create_deps: 0,
    }
}

fn build_layer_strides_entries(
    builder: &mut BakedCollisionBuilder,
    map: &BTreeMap<String, Vec<u32>>,
) -> Vec<DataLayerStridesEntry> {
    let mut entries = Vec::with_capacity(map.len());
    for (layer, indices) in map {
        let layer_name = builder.intern_name(layer);
        // Coalesce contiguous index runs into compact `(index, colliders_num)` strides for all
        // layers including single-layer `"None"` (matches stock ACR 0.7 `DA_MainMenuWalesBakedData`
        // and `DA_SwedenS1VargasenBakedData` coalesced stride layouts).
        let strides = compress_index_strides(indices);
        entries.push(DataLayerStridesEntry {
            layer_name,
            strides,
        });
    }
    entries
}

fn build_layer_spline_entries(
    builder: &mut BakedCollisionBuilder,
    map: &BTreeMap<String, Vec<i32>>,
) -> Vec<DataLayerSplineIndicesEntry> {
    let mut entries = Vec::with_capacity(map.len());
    for (layer, indices) in map {
        let layer_name = builder.intern_name(layer);
        entries.push(DataLayerSplineIndicesEntry {
            layer_name,
            spline_indices: indices.clone(),
        });
    }
    entries
}

/// Compress sorted collider indices into contiguous `(index, colliders_num)` strides.
pub fn compress_index_strides(indices: &[u32]) -> Vec<CollidersStride> {
    if indices.is_empty() {
        return Vec::new();
    }
    let mut sorted = indices.to_vec();
    sorted.sort_unstable();
    sorted.dedup();

    let mut out = Vec::new();
    let mut start = sorted[0];
    let mut count = 1u32;
    for &idx in &sorted[1..] {
        if idx == start + count {
            count += 1;
        } else {
            out.push(CollidersStride {
                index: start,
                colliders_num: count,
            });
            start = idx;
            count = 1;
        }
    }
    out.push(CollidersStride {
        index: start,
        colliders_num: count,
    });
    out
}

fn parse_mesh_collider_array(data: &[u8], pos: &mut usize) -> Result<Vec<MeshColliderData>> {
    let mesh_count = read_u32(data, pos)? as usize;
    let mut meshes = Vec::with_capacity(mesh_count);
    for m in 0..mesh_count {
        let mesh_hdr = read_u16(data, pos)?;
        if mesh_hdr != 0x0D00 {
            bail!(
                "Unexpected MeshColliderData[{m}] unversioned header 0x{mesh_hdr:04X} at offset {}",
                *pos - 2
            );
        }
        let transform = read_transform(data, pos)?;
        let pos_count = read_u32(data, pos)? as usize;
        let positions = read_f32_vec(data, pos, pos_count)?;
        let col_count = read_u32(data, pos)? as usize;
        let colors = read_f32_vec(data, pos, col_count)?;
        let idx_count = read_u32(data, pos)? as usize;
        let indices = read_u32_vec(data, pos, idx_count)?;
        let phys_material_import = read_i32(data, pos)?;
        let owner_package_name = read_fname(data, pos)?;
        let owner_asset_name = read_fname(data, pos)?;
        let owner_sub_path = read_futf8string(data, pos)?;

        meshes.push(MeshColliderData {
            transform,
            positions,
            colors,
            indices,
            phys_material_import,
            owner_package_name,
            owner_asset_name,
            owner_sub_path,
        });
    }
    Ok(meshes)
}

fn write_mesh_collider_array(meshes: &[MeshColliderData], out: &mut Vec<u8>) {
    out.extend_from_slice(&(meshes.len() as u32).to_le_bytes());
    for mesh in meshes {
        out.extend_from_slice(&0x0D00u16.to_le_bytes());
        write_transform(&mesh.transform, out);
        out.extend_from_slice(&(mesh.positions.len() as u32).to_le_bytes());
        for &v in &mesh.positions {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&(mesh.colors.len() as u32).to_le_bytes());
        for &v in &mesh.colors {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&(mesh.indices.len() as u32).to_le_bytes());
        for &v in &mesh.indices {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&mesh.phys_material_import.to_le_bytes());
        write_fname(mesh.owner_package_name, out);
        write_fname(mesh.owner_asset_name, out);
        write_futf8string(&mesh.owner_sub_path, out);
    }
}

fn parse_simple_collider_array(
    data: &[u8],
    pos: &mut usize,
) -> Result<Vec<SimpleColliderAggregatedData>> {
    let count = read_u32(data, pos)? as usize;
    let mut simples = Vec::with_capacity(count);
    for _ in 0..count {
        simples.push(SimpleColliderAggregatedData::parse(data, pos)?);
    }
    Ok(simples)
}

fn write_simple_collider_array(simples: &[SimpleColliderAggregatedData], out: &mut Vec<u8>) {
    out.extend_from_slice(&(simples.len() as u32).to_le_bytes());
    for s in simples {
        s.write_to(out);
    }
}

fn parse_splines_array(data: &[u8], pos: &mut usize) -> Result<Vec<AiSplineData>> {
    let count = read_u32(data, pos)? as usize;
    let mut splines = Vec::with_capacity(count);
    for _ in 0..count {
        splines.push(AiSplineData::parse(data, pos)?);
    }
    Ok(splines)
}

fn write_splines_array(splines: &[AiSplineData], out: &mut Vec<u8>) {
    out.extend_from_slice(&(splines.len() as u32).to_le_bytes());
    for sp in splines {
        sp.write_to(out);
    }
}

fn parse_strides_map(data: &[u8], pos: &mut usize) -> Result<Vec<DataLayerStridesEntry>> {
    let _num_keys_to_remove = read_i32(data, pos)?;
    let map_count = read_i32(data, pos)?;
    if map_count < 0 {
        bail!("Negative CollidersStrides map count: {map_count}");
    }
    let mut entries = Vec::with_capacity(map_count as usize);
    for _ in 0..map_count {
        let layer_name = read_fname(data, pos)?;
        let set_hdr = UnversionedHeader::read(data, pos)?;
        let mut strides = Vec::new();
        for (slot, is_zero) in set_hdr.slots() {
            if is_zero {
                continue;
            }
            if slot != 0 {
                bail!("Unexpected CollidersStrides slot {slot}");
            }
            let _num_remove = read_i32(data, pos)?;
            let stride_count = read_u32(data, pos)? as usize;
            strides = Vec::with_capacity(stride_count);
            for _ in 0..stride_count {
                let frag = read_u16(data, pos)?;
                let mask = if (frag & 0x0080) != 0 {
                    read_u8(data, pos)?
                } else {
                    0
                };
                let index = if (mask & 0x01) != 0 {
                    0
                } else {
                    read_u32(data, pos)?
                };
                let colliders_num = if (mask & 0x02) != 0 {
                    0
                } else {
                    read_u32(data, pos)?
                };
                strides.push(CollidersStride {
                    index,
                    colliders_num,
                });
            }
        }
        entries.push(DataLayerStridesEntry {
            layer_name,
            strides,
        });
    }
    Ok(entries)
}

fn write_strides_map(entries: &[DataLayerStridesEntry], out: &mut Vec<u8>) {
    out.extend_from_slice(&0i32.to_le_bytes()); // NumKeysToRemove = 0
    out.extend_from_slice(&(entries.len() as i32).to_le_bytes());
    for entry in entries {
        write_fname(entry.layer_name, out);
        UnversionedHeader::from_slots(&[(0, false)]).write(out);
        out.extend_from_slice(&0i32.to_le_bytes()); // TSet NumElementsToRemove = 0
        out.extend_from_slice(&(entry.strides.len() as u32).to_le_bytes());
        for stride in &entry.strides {
            let mut mask = 0u8;
            if stride.index == 0 {
                mask |= 0x01;
            }
            if stride.colliders_num == 0 {
                mask |= 0x02;
            }
            if mask != 0 {
                out.extend_from_slice(&0x0580u16.to_le_bytes());
                out.push(mask);
            } else {
                out.extend_from_slice(&0x0500u16.to_le_bytes());
            }
            if (mask & 0x01) == 0 {
                out.extend_from_slice(&stride.index.to_le_bytes());
            }
            if (mask & 0x02) == 0 {
                out.extend_from_slice(&stride.colliders_num.to_le_bytes());
            }
        }
    }
}

fn read_transform(data: &[u8], pos: &mut usize) -> Result<MeshColliderTransform> {
    let unversioned_frag = read_u16(data, pos)?;
    let zero_mask = if (unversioned_frag & 0x0080) != 0 {
        Some(read_u8(data, pos)?)
    } else {
        None
    };
    let mask = zero_mask.unwrap_or(0);
    let rotation_xyzw = if (mask & 0x01) == 0 {
        Some([
            read_f64(data, pos)?,
            read_f64(data, pos)?,
            read_f64(data, pos)?,
            read_f64(data, pos)?,
        ])
    } else {
        None
    };
    let translation_xyz = if (mask & 0x02) == 0 {
        Some([
            read_f64(data, pos)?,
            read_f64(data, pos)?,
            read_f64(data, pos)?,
        ])
    } else {
        None
    };
    let scale_xyz = if (mask & 0x04) == 0 {
        Some([
            read_f64(data, pos)?,
            read_f64(data, pos)?,
            read_f64(data, pos)?,
        ])
    } else {
        None
    };
    Ok(MeshColliderTransform {
        unversioned_frag,
        zero_mask,
        rotation_xyzw,
        translation_xyz,
        scale_xyz,
    })
}

fn write_transform(t: &MeshColliderTransform, out: &mut Vec<u8>) {
    out.extend_from_slice(&t.unversioned_frag.to_le_bytes());
    if let Some(m) = t.zero_mask {
        out.push(m);
    }
    if let Some(q) = t.rotation_xyzw {
        for v in q {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    if let Some(tr) = t.translation_xyz {
        for v in tr {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    if let Some(sc) = t.scale_xyz {
        for v in sc {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}
