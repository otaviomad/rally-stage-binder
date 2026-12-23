use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::package::{FullExportEntry, FullImportEntry, PACKAGE_TAG, UAssetHeader};
use crate::properties::{PropertyValue, write_unversioned_properties};
use crate::usmap::Usmap;

/// Specification for adding a `StaticMeshActor` + `StaticMeshComponent` pair to a `.umap`.
#[derive(Debug, Clone)]
pub struct StaticMeshActorSpec {
    pub actor_name: String,
    pub component_name: String,
    pub mesh_package_path: String,
    pub mesh_asset_name: String,
    /// World location in UE cm `[x, y, z]`.
    pub location: [f64; 3],
    /// World rotation in degrees `[pitch, yaw, roll]`.
    pub rotation: [f64; 3],
    /// World scale `[sx, sy, sz]`.
    pub scale: [f64; 3],
    /// Optional draw distance (`LDMaxDrawDistance` & `CachedMaxDrawDistance`, in cm). `0.0` = unbounded.
    pub max_draw_distance: f32,
    /// Optional `OverrideMaterials`: list of `(material_package_path, material_asset_name)`.
    pub override_materials: Vec<(String, String)>,
    /// Optional `bCastDynamicShadow` / `CastShadow` override.
    pub cast_shadow: Option<bool>,
}

impl StaticMeshActorSpec {
    pub fn new(
        actor_name: impl Into<String>,
        mesh_package_path: impl Into<String>,
        mesh_asset_name: impl Into<String>,
    ) -> Self {
        Self {
            actor_name: actor_name.into(),
            component_name: "StaticMeshComponent0".to_string(),
            mesh_package_path: mesh_package_path.into(),
            mesh_asset_name: mesh_asset_name.into(),
            location: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            max_draw_distance: 0.0,
            override_materials: Vec::new(),
            cast_shadow: None,
        }
    }
}

/// Specification for adding an `Actor` + `HierarchicalInstancedStaticMeshComponent` (HISM) pair
/// to a `.umap`, accepting raw binary HISM `Extras` bytes from `acr-builder::hism`.
#[derive(Debug, Clone)]
pub struct HismActorSpec {
    pub actor_name: String,
    pub component_name: String,
    pub mesh_package_path: String,
    pub mesh_asset_name: String,
    pub override_materials: Vec<(String, String)>,
    pub sorted_instances: Vec<i32>,
    pub instance_reorder_table: Vec<i32>,
    pub num_built_instances: i32,
    pub instance_count_to_render: i32,
    pub occlusion_layer_num_nodes: i32,
    pub built_instance_bounds_min: [f64; 3],
    pub built_instance_bounds_max: [f64; 3],
    pub mesh_bounds_origin: [f64; 3],
    pub mesh_bounds_extent: [f64; 3],
    pub mesh_bounds_radius: f64,
    pub start_cull_distance: i32,
    pub end_cull_distance: i32,
    /// Raw trailing binary HISM `Extras` payload (`PerInstanceSMData`, `PerInstanceSMCustomData`,
    /// `ClusterTree`) serialized by `acr_builder::hism::HismExtras::to_bytes()`.
    pub hism_extras: Vec<u8>,
}

/// Pure-Rust binary UE 5.6 `.umap`/`.uexp` level composer.
/// Loads a donor `.umap`/`.uexp`, preserves all untargeted exports byte-for-byte,
/// enforces the UE 5.6 `NameMap` prefix invariant (`NamesReferencedFromExportDataCount`),
/// and appends `StaticMeshActor` / `HISM` exports while updating `PersistentLevel::Actors`.
#[derive(Debug, Clone)]
pub struct UmapBuilder {
    pub header: UAssetHeader,
    /// Per-export raw binary payloads (1:1 with `header.exports`).
    /// Untargeted donor exports remain completely untouched and byte-identical.
    pub exports_data: Vec<Vec<u8>>,
    pub persistent_level_export_idx: usize,
    pub world_export_idx: Option<usize>,
}

impl UmapBuilder {
    /// Open a cooked UE 5.6 donor `.umap` + sibling `.uexp`.
    pub fn open_donor(umap_path: &Path) -> Result<Self> {
        let umap = fs::read(umap_path)
            .with_context(|| format!("Failed to read donor {}", umap_path.display()))?;
        let uexp_path = umap_path.with_extension("uexp");
        let uexp = fs::read(&uexp_path)
            .with_context(|| format!("Failed to read donor {}", uexp_path.display()))?;
        Self::from_donor_bytes(&umap, &uexp)
    }

    /// Parse a cooked UE 5.6 donor `.umap` + `.uexp` from memory.
    pub fn from_donor_bytes(umap: &[u8], uexp: &[u8]) -> Result<Self> {
        let header = UAssetHeader::parse(umap)?;
        if header.exports.is_empty() {
            bail!("Donor .umap has no exports");
        }

        let total_hdr = umap.len() as i64;
        let mut exports_data = Vec::with_capacity(header.exports.len());
        let mut persistent_level_export_idx = None;
        let mut world_export_idx = None;

        for (i, exp) in header.exports.iter().enumerate() {
            let start = (exp.serial_offset - total_hdr).max(0) as usize;
            let len = exp.serial_size.max(0) as usize;
            if start + len > uexp.len() {
                bail!(
                    "Export[{i}] range {start}..{} exceeds .uexp len {}",
                    start + len,
                    uexp.len()
                );
            }
            exports_data.push(uexp[start..start + len].to_vec());

            let cls_name = resolve_import_name(&header, exp.class_index);
            let obj_name = header.name_at(exp.object_name.0);
            if cls_name == Some("Level") || obj_name == Some("PersistentLevel") {
                persistent_level_export_idx = Some(i);
            } else if cls_name == Some("World") {
                world_export_idx = Some(i);
            }
        }

        let persistent_level_export_idx =
            persistent_level_export_idx.context("Donor .umap missing PersistentLevel export")?;

        Ok(Self {
            header,
            exports_data,
            persistent_level_export_idx,
            world_export_idx,
        })
    }

    /// Retarget the cloned `.umap` to a new UE package path (e.g. `"/Game/Levels/WrcgMyStage"`)
    /// and world object name (e.g. `"WrcgMyStage"`).
    pub fn set_target_package(&mut self, target_package_path: &str, target_world_name: &str) {
        self.header.folder_name = target_package_path.to_string();
        let pkg_idx = self.ensure_name(target_package_path);
        let _ = pkg_idx;
        let world_name_idx = self.ensure_name(target_world_name);
        if let Some(wi) = self.world_export_idx {
            self.header.exports[wi].object_name = (world_name_idx, 0);
        }
    }

    /// Ensure `name` exists in `NameMap` and satisfies the UE 5.6 prefix invariant
    /// (`index < NamesReferencedFromExportDataCount`). Appends without shifting any existing indices!
    pub fn ensure_name(&mut self, name: &str) -> i32 {
        let idx = self.header.add_header_name(name);
        if self.header.names_referenced_from_export_data_count <= idx {
            self.header.names_referenced_from_export_data_count = self.header.names.len() as i32;
        }
        idx
    }

    /// Find or append an import in `ImportMap`, returning its negative `FPackageIndex`.
    pub fn ensure_import(
        &mut self,
        class_package: &str,
        class_name: &str,
        outer_index: i32,
        object_name: &str,
    ) -> i32 {
        for (i, imp) in self.header.imports.iter().enumerate() {
            if imp.outer_index == outer_index
                && self.header.name_at(imp.class_package.0) == Some(class_package)
                && self.header.name_at(imp.class_name.0) == Some(class_name)
                && self.header.name_at(imp.object_name.0) == Some(object_name)
            {
                return -(i as i32 + 1);
            }
        }
        let cp = self.ensure_name(class_package);
        let cn = self.ensure_name(class_name);
        let on = self.ensure_name(object_name);
        self.header
            .imports
            .push(FullImportEntry::new(cp, cn, outer_index, on));
        -(self.header.imports.len() as i32)
    }

    /// Find or append a `(Package, Asset)` import pair and return the asset's negative `FPackageIndex`.
    pub fn ensure_asset_import(
        &mut self,
        class_package: &str,
        class_name: &str,
        asset_package_path: &str,
        asset_object_name: &str,
    ) -> i32 {
        let pkg_imp = self.ensure_import("/Script/CoreUObject", "Package", 0, asset_package_path);
        self.ensure_import(class_package, class_name, pkg_imp, asset_object_name)
    }

    /// Read the current `PersistentLevel::Actors` export references (`FPackageIndex` values).
    pub fn level_actors(&self) -> Result<Vec<i32>> {
        let level_bytes = &self.exports_data[self.persistent_level_export_idx];
        let (arr_off, count) = locate_level_actors_array(level_bytes)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let p = arr_off + 4 + i * 4;
            out.push(LittleEndian::read_i32(&level_bytes[p..p + 4]));
        }
        Ok(out)
    }

    /// Append a 1-based actor export reference into `PersistentLevel::Actors`.
    fn register_level_actor(&mut self, actor_export_ref: i32) -> Result<()> {
        let level_bytes = &mut self.exports_data[self.persistent_level_export_idx];
        let (arr_off, count) = locate_level_actors_array(level_bytes)?;
        let new_count = (count + 1) as i32;
        LittleEndian::write_i32(&mut level_bytes[arr_off..arr_off + 4], new_count);
        let insert_pos = arr_off + 4 + count * 4;
        level_bytes.splice(insert_pos..insert_pos, actor_export_ref.to_le_bytes());
        Ok(())
    }

    /// Add a raw export entry and payload, optionally registering it in `PersistentLevel::Actors`.
    /// Returns the 1-based `FPackageIndex` of the newly added export.
    pub fn add_raw_export(
        &mut self,
        mut entry: FullExportEntry,
        payload: Vec<u8>,
        register_as_level_actor: bool,
    ) -> Result<i32> {
        entry.serial_size = payload.len() as i64;
        self.header.exports.push(entry);
        self.exports_data.push(payload);
        let export_ref = self.header.exports.len() as i32;
        if register_as_level_actor {
            self.register_level_actor(export_ref)?;
        }
        Ok(export_ref)
    }

    /// Add a `StaticMeshActor` + `StaticMeshComponent` pair (terrain tile or prop) with transform,
    /// draw distance, and optional `OverrideMaterials`, and register it in `PersistentLevel::Actors`.
    /// Returns `(actor_export_ref, component_export_ref)` (1-based `FPackageIndex`).
    pub fn add_static_mesh_actor(
        &mut self,
        spec: &StaticMeshActorSpec,
        usmap: &Usmap,
    ) -> Result<(i32, i32)> {
        let engine_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/Engine");
        let sma_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            engine_pkg,
            "StaticMeshActor",
        );
        let sma_tmpl = self.ensure_import(
            "/Script/Engine",
            "StaticMeshActor",
            engine_pkg,
            "Default__StaticMeshActor",
        );
        let smc_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            engine_pkg,
            "StaticMeshComponent",
        );
        let smc_tmpl = self.ensure_import(
            "/Script/Engine",
            "StaticMeshComponent",
            sma_tmpl,
            "StaticMeshComponent0",
        );

        let mesh_imp = self.ensure_asset_import(
            "/Script/Engine",
            "StaticMesh",
            &spec.mesh_package_path,
            &spec.mesh_asset_name,
        );
        let override_mat_imps = self.ensure_material_imports(&spec.override_materials);

        let actor_name_idx = self.ensure_name(&spec.actor_name);
        let comp_name_idx = self.ensure_name(&spec.component_name);
        let level_ref = (self.persistent_level_export_idx + 1) as i32;
        let actor_ref = (self.header.exports.len() + 1) as i32;
        let comp_ref = (self.header.exports.len() + 2) as i32;

        let mut actor_props = BTreeMap::new();
        actor_props.insert(
            "StaticMeshComponent".to_string(),
            PropertyValue::Object(comp_ref),
        );
        actor_props.insert("RootComponent".to_string(), PropertyValue::Object(comp_ref));
        let mut actor_payload = Vec::new();
        write_unversioned_properties(&mut actor_payload, usmap, "StaticMeshActor", &actor_props)?;
        actor_payload.extend_from_slice(&0i32.to_le_bytes());

        let comp_payload =
            build_static_mesh_component_payload(spec, mesh_imp, &override_mat_imps, usmap)?;

        let actor_first_dep = self.push_actor_deps(comp_ref, sma_cls, sma_tmpl, level_ref);
        let (comp_first_dep, comp_create_before_ser) =
            self.push_component_deps(mesh_imp, &override_mat_imps, smc_cls, smc_tmpl, actor_ref);

        let actor_entry = build_export_entry(ExportEntryParams {
            class_index: sma_cls,
            template_index: sma_tmpl,
            outer_index: level_ref,
            object_name_idx: actor_name_idx,
            object_flags: 0x0000_0008,
            serial_size: actor_payload.len(),
            first_dep: actor_first_dep,
            create_before_ser_deps: 1,
        });
        let comp_entry = build_export_entry(ExportEntryParams {
            class_index: smc_cls,
            template_index: smc_tmpl,
            outer_index: actor_ref,
            object_name_idx: comp_name_idx,
            object_flags: 0x0004_0008,
            serial_size: comp_payload.len(),
            first_dep: comp_first_dep,
            create_before_ser_deps: comp_create_before_ser,
        });

        let actual_actor_ref = self.add_raw_export(actor_entry, actor_payload, true)?;
        let actual_comp_ref = self.add_raw_export(comp_entry, comp_payload, false)?;
        debug_assert_eq!(actual_actor_ref, actor_ref);
        debug_assert_eq!(actual_comp_ref, comp_ref);
        Ok((actual_actor_ref, actual_comp_ref))
    }

    /// Add an `Actor` + `HierarchicalInstancedStaticMeshComponent` (HISM) pair using raw HISM
    /// binary `Extras` bytes from `acr-builder::hism`, and register the actor in `PersistentLevel`.
    /// Returns `(actor_export_ref, hism_component_export_ref)` (1-based `FPackageIndex`).
    pub fn add_hism_actor(&mut self, spec: &HismActorSpec, usmap: &Usmap) -> Result<(i32, i32)> {
        let engine_pkg = self.ensure_import("/Script/CoreUObject", "Package", 0, "/Script/Engine");
        let actor_cls = self.ensure_import("/Script/CoreUObject", "Class", engine_pkg, "Actor");
        let actor_tmpl =
            self.ensure_import("/Script/Engine", "Actor", engine_pkg, "Default__Actor");
        let hism_cls = self.ensure_import(
            "/Script/CoreUObject",
            "Class",
            engine_pkg,
            "HierarchicalInstancedStaticMeshComponent",
        );
        let hism_tmpl = self.ensure_import(
            "/Script/Engine",
            "HierarchicalInstancedStaticMeshComponent",
            engine_pkg,
            "Default__HierarchicalInstancedStaticMeshComponent",
        );

        let mesh_imp = self.ensure_asset_import(
            "/Script/Engine",
            "StaticMesh",
            &spec.mesh_package_path,
            &spec.mesh_asset_name,
        );
        let override_mat_imps = self.ensure_material_imports(&spec.override_materials);

        let actor_name_idx = self.ensure_name(&spec.actor_name);
        let comp_name_idx = self.ensure_name(&spec.component_name);
        let level_ref = (self.persistent_level_export_idx + 1) as i32;
        let actor_ref = (self.header.exports.len() + 1) as i32;
        let comp_ref = (self.header.exports.len() + 2) as i32;

        let mut actor_props = BTreeMap::new();
        actor_props.insert("RootComponent".to_string(), PropertyValue::Object(comp_ref));
        actor_props.insert(
            "InstanceComponents".to_string(),
            PropertyValue::Array(vec![PropertyValue::Object(comp_ref)]),
        );
        let mut actor_payload = Vec::new();
        write_unversioned_properties(&mut actor_payload, usmap, "Actor", &actor_props)?;
        actor_payload.extend_from_slice(&0i32.to_le_bytes());

        let hism_payload = build_hism_component_payload(spec, mesh_imp, &override_mat_imps, usmap)?;

        let actor_first_dep = self.push_actor_deps(comp_ref, actor_cls, actor_tmpl, level_ref);
        let (comp_first_dep, comp_create_before_ser) =
            self.push_component_deps(mesh_imp, &override_mat_imps, hism_cls, hism_tmpl, actor_ref);

        let actor_entry = build_export_entry(ExportEntryParams {
            class_index: actor_cls,
            template_index: actor_tmpl,
            outer_index: level_ref,
            object_name_idx: actor_name_idx,
            object_flags: 0x0000_0008,
            serial_size: actor_payload.len(),
            first_dep: actor_first_dep,
            create_before_ser_deps: 1,
        });
        let comp_entry = build_export_entry(ExportEntryParams {
            class_index: hism_cls,
            template_index: hism_tmpl,
            outer_index: actor_ref,
            object_name_idx: comp_name_idx,
            object_flags: 0x0000_0008,
            serial_size: hism_payload.len(),
            first_dep: comp_first_dep,
            create_before_ser_deps: comp_create_before_ser,
        });

        let actual_actor_ref = self.add_raw_export(actor_entry, actor_payload, true)?;
        let actual_comp_ref = self.add_raw_export(comp_entry, hism_payload, false)?;
        debug_assert_eq!(actual_actor_ref, actor_ref);
        debug_assert_eq!(actual_comp_ref, comp_ref);
        Ok((actual_actor_ref, actual_comp_ref))
    }

    fn ensure_material_imports(&mut self, materials: &[(String, String)]) -> Vec<PropertyValue> {
        let mut out = Vec::with_capacity(materials.len());
        for (mpkg, mobj) in materials {
            let mimp =
                self.ensure_asset_import("/Script/Engine", "MaterialInstanceConstant", mpkg, mobj);
            out.push(PropertyValue::Object(mimp));
        }
        out
    }

    fn push_actor_deps(
        &mut self,
        comp_ref: i32,
        actor_cls: i32,
        actor_tmpl: i32,
        level_ref: i32,
    ) -> i32 {
        let first_dep = self.header.preload_dependencies.len() as i32;
        self.header.preload_dependencies.push(comp_ref);
        self.header.preload_dependencies.push(actor_cls);
        self.header.preload_dependencies.push(actor_tmpl);
        self.header.preload_dependencies.push(level_ref);
        first_dep
    }

    fn push_component_deps(
        &mut self,
        mesh_imp: i32,
        override_mat_imps: &[PropertyValue],
        comp_cls: i32,
        comp_tmpl: i32,
        actor_ref: i32,
    ) -> (i32, i32) {
        let first_dep = self.header.preload_dependencies.len() as i32;
        self.header.preload_dependencies.push(mesh_imp);
        let mut create_before_ser = 1i32;
        for m in override_mat_imps {
            if let PropertyValue::Object(mimp) = m {
                self.header.preload_dependencies.push(*mimp);
                create_before_ser += 1;
            }
        }
        self.header.preload_dependencies.push(comp_cls);
        self.header.preload_dependencies.push(comp_tmpl);
        self.header.preload_dependencies.push(actor_ref);
        (first_dep, create_before_ser)
    }

    /// Serialize the composed level into valid UE 5.6 `.umap` + `.uexp` binaries.
    pub fn to_bytes(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        if self.header.exports.len() != self.exports_data.len() {
            bail!(
                "Export table ({}) and payload vec ({}) length mismatch",
                self.header.exports.len(),
                self.exports_data.len()
            );
        }
        let mut header = self.header.clone();
        let total_uexp_payload: usize = self.exports_data.iter().map(Vec::len).sum();
        let mut uexp = Vec::with_capacity(total_uexp_payload + 4);
        for (exp, payload) in header.exports.iter_mut().zip(self.exports_data.iter()) {
            exp.serial_size = payload.len() as i64;
            uexp.extend_from_slice(payload);
        }
        uexp.extend_from_slice(&PACKAGE_TAG.to_le_bytes());

        let umap = header.serialize(uexp.len());
        Ok((umap, uexp))
    }

    /// Write `.umap` and sibling `.uexp` to disk.
    pub fn write_to_files(&self, out_umap: &Path) -> Result<()> {
        let (umap, uexp) = self.to_bytes()?;
        if let Some(parent) = out_umap.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_umap, &umap)?;
        fs::write(out_umap.with_extension("uexp"), &uexp)?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ExportEntryParams {
    class_index: i32,
    template_index: i32,
    outer_index: i32,
    object_name_idx: i32,
    object_flags: u32,
    serial_size: usize,
    first_dep: i32,
    create_before_ser_deps: i32,
}

fn build_export_entry(params: ExportEntryParams) -> FullExportEntry {
    FullExportEntry {
        class_index: params.class_index,
        super_index: 0,
        template_index: params.template_index,
        outer_index: params.outer_index,
        object_name: (params.object_name_idx, 0),
        object_flags: params.object_flags,
        serial_size: params.serial_size as i64,
        serial_offset: 0,
        b_forced_export: 0,
        b_not_for_client: 0,
        b_not_for_server: 0,
        b_is_inherited_instance: 0,
        package_flags: 0,
        b_not_always_loaded_for_editor_game: 0,
        b_is_asset: 0,
        b_generate_public_hash: 0,
        first_export_dependency: params.first_dep,
        ser_before_ser_deps: 0,
        create_before_ser_deps: params.create_before_ser_deps,
        ser_before_create_deps: 2,
        create_before_create_deps: 1,
    }
}

fn vec3_ne(a: [f64; 3], b: [f64; 3]) -> bool {
    a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-9)
}

fn build_static_mesh_component_payload(
    spec: &StaticMeshActorSpec,
    mesh_imp: i32,
    override_mat_imps: &[PropertyValue],
    usmap: &Usmap,
) -> Result<Vec<u8>> {
    let mut comp_props = BTreeMap::new();
    comp_props.insert("StaticMesh".to_string(), PropertyValue::Object(mesh_imp));
    if !override_mat_imps.is_empty() {
        comp_props.insert(
            "OverrideMaterials".to_string(),
            PropertyValue::Array(override_mat_imps.to_vec()),
        );
    }
    if spec.max_draw_distance > 0.0 {
        comp_props.insert(
            "LDMaxDrawDistance".to_string(),
            PropertyValue::Float(spec.max_draw_distance),
        );
        comp_props.insert(
            "CachedMaxDrawDistance".to_string(),
            PropertyValue::Float(spec.max_draw_distance),
        );
    }
    if let Some(cs) = spec.cast_shadow {
        comp_props.insert("CastShadow".to_string(), PropertyValue::Bool(cs));
    }
    if vec3_ne(spec.location, [0.0, 0.0, 0.0]) {
        comp_props.insert(
            "RelativeLocation".to_string(),
            PropertyValue::Vector3(spec.location),
        );
    }
    if vec3_ne(spec.rotation, [0.0, 0.0, 0.0]) {
        comp_props.insert(
            "RelativeRotation".to_string(),
            PropertyValue::Rotator(spec.rotation),
        );
    }
    if vec3_ne(spec.scale, [1.0, 1.0, 1.0]) {
        comp_props.insert(
            "RelativeScale3D".to_string(),
            PropertyValue::Vector3(spec.scale),
        );
    }

    let mut comp_payload = Vec::new();
    write_unversioned_properties(&mut comp_payload, usmap, "StaticMeshComponent", &comp_props)?;
    comp_payload.extend_from_slice(&0i32.to_le_bytes());
    comp_payload.extend_from_slice(&0i32.to_le_bytes());
    Ok(comp_payload)
}

fn build_hism_component_payload(
    spec: &HismActorSpec,
    mesh_imp: i32,
    override_mat_imps: &[PropertyValue],
    usmap: &Usmap,
) -> Result<Vec<u8>> {
    let mut hism_props = BTreeMap::new();
    hism_props.insert(
        "SortedInstances".to_string(),
        PropertyValue::Array(
            spec.sorted_instances
                .iter()
                .copied()
                .map(PropertyValue::Int32)
                .collect(),
        ),
    );
    hism_props.insert(
        "NumBuiltInstances".to_string(),
        PropertyValue::Int32(spec.num_built_instances),
    );
    hism_props.insert(
        "BuiltInstanceBounds".to_string(),
        PropertyValue::Box {
            min: spec.built_instance_bounds_min,
            max: spec.built_instance_bounds_max,
            is_valid: 1,
        },
    );
    hism_props.insert(
        "InstanceCountToRender".to_string(),
        PropertyValue::Int32(spec.instance_count_to_render),
    );
    hism_props.insert(
        "OcclusionLayerNumNodes".to_string(),
        PropertyValue::Int32(spec.occlusion_layer_num_nodes),
    );
    let mut mesh_bounds_fields = BTreeMap::new();
    mesh_bounds_fields.insert(
        "Origin".to_string(),
        PropertyValue::Vector3(spec.mesh_bounds_origin),
    );
    mesh_bounds_fields.insert(
        "BoxExtent".to_string(),
        PropertyValue::Vector3(spec.mesh_bounds_extent),
    );
    mesh_bounds_fields.insert(
        "SphereRadius".to_string(),
        PropertyValue::Double(spec.mesh_bounds_radius),
    );
    hism_props.insert(
        "CacheMeshExtendedBounds".to_string(),
        PropertyValue::Struct {
            struct_type: "BoxSphereBounds".to_string(),
            fields: mesh_bounds_fields,
        },
    );
    hism_props.insert(
        "InstanceReorderTable".to_string(),
        PropertyValue::Array(
            spec.instance_reorder_table
                .iter()
                .copied()
                .map(PropertyValue::Int32)
                .collect(),
        ),
    );
    if spec.start_cull_distance > 0 {
        hism_props.insert(
            "InstanceStartCullDistance".to_string(),
            PropertyValue::Int32(spec.start_cull_distance),
        );
    }
    if spec.end_cull_distance > 0 {
        hism_props.insert(
            "InstanceEndCullDistance".to_string(),
            PropertyValue::Int32(spec.end_cull_distance),
        );
    }
    hism_props.insert("StaticMesh".to_string(), PropertyValue::Object(mesh_imp));
    if !override_mat_imps.is_empty() {
        hism_props.insert(
            "OverrideMaterials".to_string(),
            PropertyValue::Array(override_mat_imps.to_vec()),
        );
    }

    let mut hism_payload = Vec::new();
    write_unversioned_properties(
        &mut hism_payload,
        usmap,
        "HierarchicalInstancedStaticMeshComponent",
        &hism_props,
    )?;
    hism_payload.extend_from_slice(&0i32.to_le_bytes());
    hism_payload.extend_from_slice(&spec.hism_extras);
    Ok(hism_payload)
}

fn resolve_import_name(header: &UAssetHeader, index: i32) -> Option<&str> {
    if index < 0 {
        let imp = header.imports.get((-index - 1) as usize)?;
        header.name_at(imp.object_name.0)
    } else {
        None
    }
}

/// Locate the `ULevel::Actors` (`TArray<AActor*>`) count offset inside `PersistentLevel` export bytes.
/// Anchors on the `URL.Protocol` (`07 00 00 00 "unreal\0"`) that immediately follows `Actors` in `ULevel::Serialize`.
fn locate_level_actors_array(level_bytes: &[u8]) -> Result<(usize, usize)> {
    const UNREAL_URL_PROTO: &[u8] = b"\x07\x00\x00\x00unreal\x00";
    let proto_pos = level_bytes
        .windows(UNREAL_URL_PROTO.len())
        .position(|w| w == UNREAL_URL_PROTO)
        .context("Failed to locate ULevel URL.Protocol ('unreal') in PersistentLevel export")?;

    // Walk backwards from proto_pos to find `count: i32` such that `arr_off + 4 + count * 4 == proto_pos`
    // and every element is a plausible FPackageIndex (>= 0, <= 1_000_000).
    // Preceded by UObject::Serialize `bHasGuid == 0` (4 zero bytes) right before `arr_off`.
    let mut best: Option<(usize, usize)> = None;
    for count in 0..=200_000usize {
        let needed = 4 + count * 4;
        if needed > proto_pos {
            break;
        }
        let arr_off = proto_pos - needed;
        let stored_cnt = LittleEndian::read_i32(&level_bytes[arr_off..arr_off + 4]);
        if stored_cnt as usize != count {
            continue;
        }
        // Validate every actor entry is non-negative and plausible
        let mut all_valid = true;
        for i in 0..count {
            let v = LittleEndian::read_i32(&level_bytes[arr_off + 4 + i * 4..arr_off + 8 + i * 4]);
            if !(0..=1_000_000).contains(&v) {
                all_valid = false;
                break;
            }
        }
        if !all_valid {
            continue;
        }
        // Prefer match preceded by bHasGuid = 0
        if arr_off >= 4 && LittleEndian::read_i32(&level_bytes[arr_off - 4..arr_off]) == 0 {
            return Ok((arr_off, count));
        }
        best = Some((arr_off, count));
    }

    best.context("Failed to locate ULevel::Actors array in PersistentLevel export")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::package::verify_package_identity;
    use std::path::PathBuf;

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn find_limbo_donor(root: &Path) -> Option<PathBuf> {
        let nc = root.join("work/acr/native-compat");
        if let Ok(entries) = fs::read_dir(&nc) {
            for e in entries.flatten() {
                let cand = e.path().join("legacy/acr/Content/Levels/LimboLevel.umap");
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
        None
    }

    #[test]
    fn oracle_umap_roundtrip_and_compose_static_mesh_and_hism() {
        let root = workspace_root();
        let usmap_path = root.join("bin/acr_stage.usmap");
        let Some(donor_path) = find_limbo_donor(&root) else {
            return;
        };
        if !usmap_path.is_file() {
            return;
        }
        let usmap = Usmap::open(&usmap_path).unwrap();

        let orig_umap = fs::read(&donor_path).unwrap();
        let orig_uexp = fs::read(donor_path.with_extension("uexp")).unwrap();

        // 1. Exact untargeted round-trip on real donor LimboLevel.umap
        let mut builder = UmapBuilder::from_donor_bytes(&orig_umap, &orig_uexp).unwrap();
        let orig_export_count = builder.header.exports.len();
        let orig_actors = builder.level_actors().unwrap();
        assert_eq!(orig_actors.len(), 6);

        let (rt_umap, rt_uexp) = builder.to_bytes().unwrap();
        assert_eq!(
            rt_uexp, orig_uexp,
            "donor .uexp must round-trip byte-for-byte"
        );
        assert_eq!(
            rt_umap.len(),
            orig_umap.len(),
            "donor .umap header size must match"
        );

        // 2. Retarget + add StaticMeshActor + add HISM actor
        builder.set_target_package("/Game/Levels/WrcgRustTestStage", "WrcgRustTestStage");

        let mut sm_spec = StaticMeshActorSpec::new(
            "TerrainTile_0_0",
            "/Game/Environments/WrcgDePanzerplatte/Meshes/SM_WrcgDePanzerplatteTerrain_0_0",
            "SM_WrcgDePanzerplatteTerrain_0_0",
        );
        sm_spec.location = [12800.0, -6400.0, 250.0];
        sm_spec.max_draw_distance = 150_000.0;
        sm_spec.override_materials.push((
            "/Game/Environments/WrcgDePanzerplatte/Materials/Terrain/MI_Terrain_0y0".to_string(),
            "MI_Terrain_0y0".to_string(),
        ));
        let (sm_actor_ref, sm_comp_ref) = builder.add_static_mesh_actor(&sm_spec, &usmap).unwrap();
        assert_eq!(sm_actor_ref as usize, orig_export_count + 1);
        assert_eq!(sm_comp_ref as usize, orig_export_count + 2);

        let hism_spec = HismActorSpec {
            actor_name: "WrcgVeg_TestPine".to_string(),
            component_name: "HISM_SM_TestPine".to_string(),
            mesh_package_path: "/Game/Environments/Test/SM_TestPine".to_string(),
            mesh_asset_name: "SM_TestPine".to_string(),
            override_materials: Vec::new(),
            sorted_instances: vec![0, 1],
            instance_reorder_table: vec![0, 1],
            num_built_instances: 2,
            instance_count_to_render: 2,
            occlusion_layer_num_nodes: 1,
            built_instance_bounds_min: [-100.0, -100.0, 0.0],
            built_instance_bounds_max: [100.0, 100.0, 500.0],
            mesh_bounds_origin: [0.0, 0.0, 250.0],
            mesh_bounds_extent: [50.0, 50.0, 250.0],
            mesh_bounds_radius: 260.0,
            start_cull_distance: 25_000,
            end_cull_distance: 50_000,
            hism_extras: vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x00, 0x00, 0x00],
        };
        let (hism_actor_ref, hism_comp_ref) = builder.add_hism_actor(&hism_spec, &usmap).unwrap();
        assert_eq!(hism_actor_ref as usize, orig_export_count + 3);
        assert_eq!(hism_comp_ref as usize, orig_export_count + 4);

        // Write to temp dir & verify package identity
        let tmp = std::env::temp_dir().join("ue_asset_umap_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let dst = tmp.join("acr/Content/Levels/WrcgRustTestStage.umap");
        builder.write_to_files(&dst).unwrap();
        verify_package_identity(&tmp, &dst).unwrap();

        // Reload and verify untargeted exports are still 100% byte-identical and new actors registered
        let reloaded = UmapBuilder::open_donor(&dst).unwrap();
        assert_eq!(
            reloaded.header.folder_name,
            "/Game/Levels/WrcgRustTestStage"
        );
        assert_eq!(
            reloaded.header.names_referenced_from_export_data_count as usize,
            reloaded.header.names.len()
        );
        assert_eq!(reloaded.header.exports.len(), orig_export_count + 4);

        let new_actors = reloaded.level_actors().unwrap();
        assert_eq!(new_actors.len(), orig_actors.len() + 2);
        assert_eq!(new_actors[orig_actors.len()], sm_actor_ref);
        assert_eq!(new_actors[orig_actors.len() + 1], hism_actor_ref);

        // Every untargeted donor export (all except PersistentLevel) must be byte-for-byte identical
        for i in 0..orig_export_count {
            if i != reloaded.persistent_level_export_idx {
                assert_eq!(
                    reloaded.exports_data[i], builder.exports_data[i],
                    "untargeted export {i} mutated"
                );
            }
        }
        // Verify raw HISM extras tail survived intact
        assert!(
            reloaded.exports_data[(hism_comp_ref - 1) as usize].ends_with(&hism_spec.hism_extras)
        );
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
    }

    #[test]
    fn oracle_parse_full_cooked_panzerplatte_umap_header_and_actors() {
        let root = workspace_root();
        let path = root.join(
            "work/acr/mods/selected_stages/legacy/acr/Content/Levels/WrcgDePanzerplatte.umap",
        );
        if !path.is_file() {
            return;
        }
        let umap = UmapBuilder::open_donor(&path).unwrap();
        assert_eq!(umap.header.folder_name, "/Game/Levels/WrcgDePanzerplatte");
        let actors = umap.level_actors().unwrap();
        assert!(
            actors.len() > 1000,
            "expected >1000 actors, got {}",
            actors.len()
        );
    }
}
