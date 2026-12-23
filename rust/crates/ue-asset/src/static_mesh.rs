use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use std::fs;
use std::path::Path;

use crate::package::{
    DEFAULT_COOKED_PACKAGE_FLAGS, DataResourceEntry, FullExportEntry, FullImportEntry, PACKAGE_TAG,
    UAssetHeader,
};
use crate::properties::UnversionedHeader;

/// IEEE 754 binary16 (half-precision float) -> f32 conversion (pure Rust, zero crates).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// f32 -> IEEE 754 binary16 (half-precision float) conversion (pure Rust, zero crates).
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x007F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (1 - exp + 13);
        return sign | (m as u16);
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
}

/// Pack a unit vector `(x, y, z)` and sign `w` into UE5 `FPackedNormal` (`[i8; 4]`).
pub fn pack_normal(v: [f32; 3], w: f32) -> [i8; 4] {
    let clamp = |x: f32| (x.clamp(-1.0, 1.0) * 127.0).round() as i8;
    [clamp(v[0]), clamp(v[1]), clamp(v[2]), clamp(w)]
}

/// Unpack UE5 `FPackedNormal` (`[i8; 4]`) to `([f32; 3], f32)`.
pub fn unpack_normal(p: [i8; 4]) -> ([f32; 3], f32) {
    (
        [
            f32::from(p[0]) / 127.0,
            f32::from(p[1]) / 127.0,
            f32::from(p[2]) / 127.0,
        ],
        f32::from(p[3]) / 127.0,
    )
}

#[derive(Debug, Clone, PartialEq)]
pub struct StaticMeshBounds {
    pub origin: [f64; 3],
    pub box_extent: [f64; 3],
    pub sphere_radius: f64,
}

impl Default for StaticMeshBounds {
    fn default() -> Self {
        Self {
            origin: [0.0; 3],
            box_extent: [0.0; 3],
            sphere_radius: 0.0,
        }
    }
}

impl StaticMeshBounds {
    pub fn from_positions(positions: &[[f32; 3]]) -> Self {
        if positions.is_empty() {
            return Self::default();
        }
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for p in positions {
            for k in 0..3 {
                let v = f64::from(p[k]);
                if v < min[k] {
                    min[k] = v;
                }
                if v > max[k] {
                    max[k] = v;
                }
            }
        }
        let origin = [
            f64::midpoint(min[0], max[0]),
            f64::midpoint(min[1], max[1]),
            f64::midpoint(min[2], max[2]),
        ];
        let box_extent = [
            0.5 * (max[0] - min[0]),
            0.5 * (max[1] - min[1]),
            0.5 * (max[2] - min[2]),
        ];
        let mut max_r2 = 0.0f64;
        for p in positions {
            let dx = f64::from(p[0]) - origin[0];
            let dy = f64::from(p[1]) - origin[1];
            let dz = f64::from(p[2]) - origin[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 > max_r2 {
                max_r2 = r2;
            }
        }
        Self {
            origin,
            box_extent,
            sphere_radius: max_r2.sqrt(),
        }
    }

    pub fn read(buf: &[u8], pos: &mut usize) -> Result<Self> {
        if *pos + 56 > buf.len() {
            bail!("Unexpected EOF reading FBoxSphereBounds at {}", *pos);
        }
        let d = &buf[*pos..*pos + 56];
        *pos += 56;
        Ok(Self {
            origin: [
                f64::from_bits(LittleEndian::read_u64(&d[0..8])),
                f64::from_bits(LittleEndian::read_u64(&d[8..16])),
                f64::from_bits(LittleEndian::read_u64(&d[16..24])),
            ],
            box_extent: [
                f64::from_bits(LittleEndian::read_u64(&d[24..32])),
                f64::from_bits(LittleEndian::read_u64(&d[32..40])),
                f64::from_bits(LittleEndian::read_u64(&d[40..48])),
            ],
            sphere_radius: f64::from_bits(LittleEndian::read_u64(&d[48..56])),
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        for v in self.origin {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.box_extent {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.sphere_radius.to_le_bytes());
    }
}

/// Bitflags for `FStaticMeshSection` rendering and collision options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StaticMeshSectionFlags(u8);

impl StaticMeshSectionFlags {
    pub const ENABLE_COLLISION: u8 = 1 << 0;
    pub const CAST_SHADOW: u8 = 1 << 1;
    pub const FORCE_OPAQUE: u8 = 1 << 2;
    pub const VISIBLE_IN_RAY_TRACING: u8 = 1 << 3;
    pub const AFFECT_DISTANCE_FIELD_LIGHTING: u8 = 1 << 4;

    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn contains(self, flag: u8) -> bool {
        (self.0 & flag) != 0
    }

    pub const fn enable_collision(self) -> bool {
        self.contains(Self::ENABLE_COLLISION)
    }

    pub const fn cast_shadow(self) -> bool {
        self.contains(Self::CAST_SHADOW)
    }

    pub const fn force_opaque(self) -> bool {
        self.contains(Self::FORCE_OPAQUE)
    }

    pub const fn visible_in_ray_tracing(self) -> bool {
        self.contains(Self::VISIBLE_IN_RAY_TRACING)
    }

    pub const fn affect_distance_field_lighting(self) -> bool {
        self.contains(Self::AFFECT_DISTANCE_FIELD_LIGHTING)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticMeshSection {
    pub material_index: i32,
    pub first_index: u32,
    pub num_triangles: u32,
    pub min_vertex_index: u32,
    pub max_vertex_index: u32,
    pub flags: StaticMeshSectionFlags,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StaticMeshLod {
    pub sections: Vec<StaticMeshSection>,
    pub max_deviation: f32,
    pub bounds: StaticMeshBounds,
    pub positions: Vec<[f32; 3]>,
    pub tangents_x: Vec<[i8; 4]>,
    pub tangents_z: Vec<[i8; 4]>,
    pub num_tex_coords: u32,
    pub use_full_precision_uvs: bool,
    pub uvs: Vec<Vec<[f32; 2]>>,
    pub indices: Vec<u32>,
    pub depth_only_indices: Vec<u32>,
    pub use_32bit_indices: bool,
}

/// Ergonomic builder for constructing a UE 5.6 `StaticMeshLod` from geometry data.
#[derive(Debug, Clone)]
pub struct StaticMeshLodBuilder {
    positions: Vec<[f32; 3]>,
    tangents_x: Vec<[i8; 4]>,
    tangents_z: Vec<[i8; 4]>,
    num_tex_coords: u32,
    use_full_precision_uvs: bool,
    uvs: Vec<Vec<[f32; 2]>>,
    indices: Vec<u32>,
    sections: Vec<StaticMeshSection>,
    max_deviation: f32,
}

impl StaticMeshLodBuilder {
    pub fn new(num_tex_coords: u32) -> Self {
        Self {
            positions: Vec::new(),
            tangents_x: Vec::new(),
            tangents_z: Vec::new(),
            num_tex_coords: num_tex_coords.max(1),
            use_full_precision_uvs: false,
            uvs: Vec::new(),
            indices: Vec::new(),
            sections: Vec::new(),
            max_deviation: 0.0,
        }
    }

    #[must_use]
    pub fn with_full_precision_uvs(mut self, full: bool) -> Self {
        self.use_full_precision_uvs = full;
        self
    }

    pub fn add_vertex(
        &mut self,
        position: [f32; 3],
        normal: [f32; 3],
        tangent: [f32; 3],
        uv0: [f32; 2],
    ) -> u32 {
        let idx = self.positions.len() as u32;
        self.positions.push(position);
        self.tangents_x.push(pack_normal(tangent, 1.0));
        self.tangents_z.push(pack_normal(normal, 1.0));
        let mut ch = vec![[0.0, 0.0]; self.num_tex_coords as usize];
        ch[0] = uv0;
        self.uvs.push(ch);
        idx
    }

    pub fn add_vertex_multi_uv(
        &mut self,
        position: [f32; 3],
        normal: [f32; 3],
        tangent: [f32; 3],
        binormal_sign: f32,
        uvs: Vec<[f32; 2]>,
    ) -> u32 {
        let idx = self.positions.len() as u32;
        self.positions.push(position);
        self.tangents_x.push(pack_normal(tangent, 1.0));
        self.tangents_z.push(pack_normal(normal, binormal_sign));
        let mut ch = uvs;
        ch.resize(self.num_tex_coords as usize, [0.0, 0.0]);
        self.uvs.push(ch);
        idx
    }

    pub fn add_triangle(&mut self, i0: u32, i1: u32, i2: u32) {
        self.indices.push(i0);
        self.indices.push(i1);
        self.indices.push(i2);
    }

    pub fn add_section(
        &mut self,
        material_index: i32,
        first_index: u32,
        num_triangles: u32,
        enable_collision: bool,
        cast_shadow: bool,
    ) {
        let end = (first_index as usize + num_triangles as usize * 3).min(self.indices.len());
        let slice = &self.indices[first_index as usize..end];
        let min_v = slice.iter().copied().min().unwrap_or(0);
        let max_v = slice.iter().copied().max().unwrap_or(0);
        let mut flag_bits = StaticMeshSectionFlags::VISIBLE_IN_RAY_TRACING
            | StaticMeshSectionFlags::AFFECT_DISTANCE_FIELD_LIGHTING;
        if enable_collision {
            flag_bits |= StaticMeshSectionFlags::ENABLE_COLLISION;
        }
        if cast_shadow {
            flag_bits |= StaticMeshSectionFlags::CAST_SHADOW;
        }
        self.sections.push(StaticMeshSection {
            material_index,
            first_index,
            num_triangles,
            min_vertex_index: min_v,
            max_vertex_index: max_v,
            flags: StaticMeshSectionFlags::from_bits(flag_bits),
        });
    }

    pub fn build(mut self) -> StaticMeshLod {
        if self.sections.is_empty() && !self.indices.is_empty() {
            let num_tris = (self.indices.len() / 3) as u32;
            self.add_section(0, 0, num_tris, true, true);
        }
        let max_idx = self.indices.iter().copied().max().unwrap_or(0);
        let use_32bit = max_idx > u32::from(u16::MAX);
        let bounds = StaticMeshBounds::from_positions(&self.positions);
        let depth_only_indices = self.indices.clone();
        StaticMeshLod {
            sections: self.sections,
            max_deviation: self.max_deviation,
            bounds,
            positions: self.positions,
            tangents_x: self.tangents_x,
            tangents_z: self.tangents_z,
            num_tex_coords: self.num_tex_coords,
            use_full_precision_uvs: self.use_full_precision_uvs,
            uvs: self.uvs,
            indices: self.indices,
            depth_only_indices,
            use_32bit_indices: use_32bit,
        }
    }
}

/// `FKBoxElem` collision primitive in `UBodySetup::AggGeom`.
#[derive(Debug, Clone, PartialEq)]
pub struct KBoxElem {
    pub center: [f64; 3],
    pub rotation: [f64; 3],
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// `FKSphylElem` (capsule) collision primitive in `UBodySetup::AggGeom`.
#[derive(Debug, Clone, PartialEq)]
pub struct KSphylElem {
    pub center: [f64; 3],
    pub rotation: [f64; 3],
    pub radius: f32,
    pub length: f32,
}

/// `UBodySetup` collision configuration (`AggGeom` + `DefaultInstance`).
#[derive(Debug, Clone, PartialEq)]
pub struct BodySetupAggGeom {
    pub box_elems: Vec<KBoxElem>,
    pub sphyl_elems: Vec<KSphylElem>,
    pub collision_profile: String,
    pub body_setup_guid: [u8; 16],
}

impl Default for BodySetupAggGeom {
    fn default() -> Self {
        Self {
            box_elems: Vec::new(),
            sphyl_elems: Vec::new(),
            collision_profile: "BlockAll".to_string(),
            body_setup_guid: [0x22; 16],
        }
    }
}

/// External material reference in `StaticMesh::StaticMaterials`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticMeshMaterialRef {
    pub package_path: String,
    pub asset_name: String,
    pub slot_name: String,
}

/// Pure-Rust binary UE 5.6 cooked `StaticMesh` asset reader & writer.
#[derive(Debug, Clone)]
pub struct StaticMeshAsset {
    pub package_path: String,
    pub object_name: String,
    pub material_imports: Vec<StaticMeshMaterialRef>,
    pub lods: Vec<StaticMeshLod>,
    pub lod_screen_sizes: [f32; 8],
    pub bounds: StaticMeshBounds,
    pub lighting_guid: [u8; 16],
    pub body_setup: BodySetupAggGeom,
}

impl StaticMeshAsset {
    pub fn new(
        package_path: impl Into<String>,
        object_name: impl Into<String>,
        material_imports: Vec<StaticMeshMaterialRef>,
        lods: Vec<StaticMeshLod>,
        body_setup: BodySetupAggGeom,
    ) -> Self {
        let bounds = lods.first().map(|l| l.bounds.clone()).unwrap_or_default();
        let mut lod_screen_sizes = [0.0f32; 8];
        lod_screen_sizes[0] = 2.0;
        Self {
            package_path: package_path.into(),
            object_name: object_name.into(),
            material_imports,
            lods,
            lod_screen_sizes,
            bounds,
            lighting_guid: [0x33; 16],
            body_setup,
        }
    }

    pub fn read_from_files(uasset_path: &Path) -> Result<Self> {
        let uasset = fs::read(uasset_path)
            .with_context(|| format!("Failed to read {}", uasset_path.display()))?;
        let uexp_path = uasset_path.with_extension("uexp");
        let uexp = fs::read(&uexp_path)
            .with_context(|| format!("Failed to read {}", uexp_path.display()))?;
        Self::from_bytes(&uasset, &uexp)
    }

    pub fn from_bytes(uasset: &[u8], uexp: &[u8]) -> Result<Self> {
        let header = UAssetHeader::parse(uasset)?;
        if header.exports.is_empty() {
            bail!("StaticMesh package has no exports");
        }

        // Identify StaticMesh export and optional BodySetup export
        let mut sm_export_idx = None;
        let mut bs_export_idx = None;
        for (i, exp) in header.exports.iter().enumerate() {
            let class_name = resolve_class_name(&header, exp.class_index);
            if class_name == Some("StaticMesh") {
                sm_export_idx = Some(i);
            } else if class_name == Some("BodySetup") {
                bs_export_idx = Some(i);
            }
        }
        let sm_idx = sm_export_idx.context("No StaticMesh export found in package")?;
        let sm_exp = &header.exports[sm_idx];
        let object_name = header
            .name_at(sm_exp.object_name.0)
            .unwrap_or("StaticMesh")
            .to_string();

        // Collect material imports from ImportMap
        let mut material_imports = Vec::new();
        for imp in &header.imports {
            let cls = header.name_at(imp.class_name.0).unwrap_or("");
            if cls == "MaterialInstanceConstant" || cls == "Material" || cls == "MaterialInterface"
            {
                let asset_name = header.name_at(imp.object_name.0).unwrap_or("").to_string();
                let pkg_path = if imp.outer_index < 0 {
                    header
                        .imports
                        .get((-imp.outer_index - 1) as usize)
                        .and_then(|o| header.name_at(o.object_name.0))
                        .unwrap_or("")
                        .to_string()
                } else {
                    String::new()
                };
                material_imports.push(StaticMeshMaterialRef {
                    package_path: pkg_path,
                    asset_name: asset_name.clone(),
                    slot_name: asset_name,
                });
            }
        }

        // Parse BodySetup export if present
        let total_hdr = uasset.len() as i64;
        let body_setup = if let Some(bi) = bs_export_idx {
            let be = &header.exports[bi];
            let start = (be.serial_offset - total_hdr).max(0) as usize;
            let end = (start + be.serial_size.max(0) as usize).min(uexp.len());
            parse_body_setup_export(&uexp[start..end], &header).unwrap_or_default()
        } else {
            BodySetupAggGeom::default()
        };

        // Slice StaticMesh export bytes
        let sm_start = (sm_exp.serial_offset - total_hdr).max(0) as usize;
        let sm_end = (sm_start + sm_exp.serial_size.max(0) as usize).min(uexp.len());
        let sm_data = &uexp[sm_start..sm_end];

        // Locate UStaticMesh::Serialize start (05 00 | bCooked=1 | BodySetupRef | NavCollisionRef | LightingGuid | Sockets | LODCount)
        let ser_start = find_static_mesh_serialize_start(sm_data, bs_export_idx)?;
        let mut pos = ser_start;
        pos += 2; // FStripDataFlags (05 00)
        pos += 4; // bCooked = 1
        pos += 4; // BodySetup ref
        pos += 4; // NavCollision ref
        let mut lighting_guid = [0u8; 16];
        lighting_guid.copy_from_slice(&sm_data[pos..pos + 16]);
        pos += 16;

        let num_sockets = LittleEndian::read_i32(&sm_data[pos..pos + 4]);
        pos += 4;
        if !(0..=1024).contains(&num_sockets) {
            bail!("Implausible StaticMesh Sockets count {num_sockets}");
        }
        pos += (num_sockets as usize) * 4;

        let num_lods = LittleEndian::read_i32(&sm_data[pos..pos + 4]);
        pos += 4;
        if num_lods <= 0 || num_lods > 8 {
            bail!("Implausible StaticMesh LOD count {num_lods}");
        }

        let mut lods = Vec::with_capacity(num_lods as usize);
        for lod_idx in 0..num_lods as usize {
            let lod = parse_lod_resources(sm_data, &mut pos, lod_idx)?;
            lods.push(lod);
        }

        // Read RenderData Bounds & ScreenSize[8] near the tail of sm_data
        let (bounds, lod_screen_sizes) = parse_render_data_tail(sm_data, pos, &lods);

        Ok(Self {
            package_path: header.folder_name,
            object_name,
            material_imports,
            lods,
            lod_screen_sizes,
            bounds,
            lighting_guid,
            body_setup,
        })
    }

    /// Serialize this `StaticMeshAsset` into UE 5.6 cooked `.uasset` + `.uexp` binaries.
    pub fn to_bytes(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        if self.lods.is_empty() {
            bail!(
                "Cannot serialize StaticMesh '{}' with 0 LODs",
                self.object_name
            );
        }

        let tables = build_static_mesh_tables(self);

        let mut bs_uexp = Vec::new();
        write_body_setup_export(&mut bs_uexp, &self.body_setup, tables.n_block_all);
        let bs_serial_size = bs_uexp.len() as i64;

        let sm_uexp = build_static_mesh_export_body(
            self,
            &tables.mat_import_indices,
            &tables.mat_slot_name_indices,
        );
        let sm_serial_size = sm_uexp.len() as i64;

        let mut uexp = Vec::with_capacity(bs_uexp.len() + sm_uexp.len() + 4);
        uexp.extend_from_slice(&bs_uexp);
        uexp.extend_from_slice(&sm_uexp);
        uexp.extend_from_slice(&PACKAGE_TAG.to_le_bytes());

        let header = build_static_mesh_header(
            &self.package_path,
            tables,
            bs_serial_size,
            sm_serial_size,
            uexp.len(),
        );

        let uasset = header.serialize(uexp.len());
        Ok((uasset, uexp))
    }

    pub fn write_to_files(&self, uasset_path: &Path) -> Result<()> {
        let (uasset, uexp) = self.to_bytes()?;
        if let Some(parent) = uasset_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(uasset_path, &uasset)?;
        fs::write(uasset_path.with_extension("uexp"), &uexp)?;
        Ok(())
    }
}

struct StaticMeshTables {
    names: Vec<String>,
    names_referenced_from_export_data_count: i32,
    imports: Vec<FullImportEntry>,
    n_block_all: i32,
    n_body_setup_0: i32,
    n_sm_obj: i32,
    mat_slot_name_indices: Vec<i32>,
    mat_import_indices: Vec<i32>,
}

fn push_unique_name(names: &mut Vec<String>, s: &str) -> i32 {
    if let Some(i) = names.iter().position(|n| n == s) {
        i as i32
    } else {
        let idx = names.len() as i32;
        names.push(s.to_string());
        idx
    }
}

fn build_static_mesh_tables(asset: &StaticMeshAsset) -> StaticMeshTables {
    let mut names: Vec<String> = Vec::new();
    let n_block_all = push_unique_name(&mut names, &asset.body_setup.collision_profile);
    let mut mat_slot_name_indices = Vec::new();
    for m in &asset.material_imports {
        mat_slot_name_indices.push(push_unique_name(&mut names, &m.slot_name));
    }
    let n_body_setup_0 = push_unique_name(&mut names, "BodySetup_0");
    let n_sm_obj = push_unique_name(&mut names, &asset.object_name);
    let _ = push_unique_name(&mut names, &asset.package_path);
    let names_referenced_from_export_data_count = names.len() as i32;

    let n_core = push_unique_name(&mut names, "/Script/CoreUObject");
    let n_pkg = push_unique_name(&mut names, "Package");
    let n_engine = push_unique_name(&mut names, "/Script/Engine");
    let n_class = push_unique_name(&mut names, "Class");
    let n_bs = push_unique_name(&mut names, "BodySetup");
    let n_def_bs = push_unique_name(&mut names, "Default__BodySetup");
    let n_sm = push_unique_name(&mut names, "StaticMesh");
    let n_def_sm = push_unique_name(&mut names, "Default__StaticMesh");
    let n_mic = push_unique_name(&mut names, "MaterialInstanceConstant");

    let mut imports = vec![
        FullImportEntry::new(n_engine, n_bs, -4, n_def_bs),
        FullImportEntry::new(n_core, n_class, -4, n_bs),
        FullImportEntry::new(n_core, n_class, -4, n_sm),
        FullImportEntry::new(n_core, n_pkg, 0, n_engine),
        FullImportEntry::new(n_engine, n_sm, -4, n_def_sm),
    ];

    let mut mat_import_indices = Vec::new();
    for m in &asset.material_imports {
        let n_mpkg = push_unique_name(&mut names, &m.package_path);
        let n_mobj = push_unique_name(&mut names, &m.asset_name);
        let pkg_imp_idx = -(imports.len() as i32 + 1);
        imports.push(FullImportEntry::new(n_core, n_pkg, 0, n_mpkg));
        let obj_imp_idx = -(imports.len() as i32 + 1);
        imports.push(FullImportEntry::new(n_engine, n_mic, pkg_imp_idx, n_mobj));
        mat_import_indices.push(obj_imp_idx);
    }

    StaticMeshTables {
        names,
        names_referenced_from_export_data_count,
        imports,
        n_block_all,
        n_body_setup_0,
        n_sm_obj,
        mat_slot_name_indices,
        mat_import_indices,
    }
}

fn build_static_mesh_export_body(
    asset: &StaticMeshAsset,
    mat_import_indices: &[i32],
    mat_slot_name_indices: &[i32],
) -> Vec<u8> {
    let mut sm_uexp = Vec::new();
    write_static_mesh_properties(
        &mut sm_uexp,
        mat_import_indices,
        mat_slot_name_indices,
        &asset.bounds,
    );
    sm_uexp.extend_from_slice(&[0x05, 0x00]);
    sm_uexp.extend_from_slice(&1i32.to_le_bytes());
    sm_uexp.extend_from_slice(&1i32.to_le_bytes());
    sm_uexp.extend_from_slice(&0i32.to_le_bytes());
    sm_uexp.extend_from_slice(&asset.lighting_guid);
    sm_uexp.extend_from_slice(&0i32.to_le_bytes());

    sm_uexp.extend_from_slice(&(asset.lods.len() as i32).to_le_bytes());
    for lod in &asset.lods {
        write_lod_resources(&mut sm_uexp, lod);
    }

    asset.bounds.write(&mut sm_uexp);
    sm_uexp.push(1u8);
    for &sz in &asset.lod_screen_sizes {
        sm_uexp.extend_from_slice(&1i32.to_le_bytes());
        sm_uexp.extend_from_slice(&sz.to_le_bytes());
    }
    sm_uexp.extend_from_slice(&[0x05, 0x00]);
    sm_uexp.extend_from_slice(&0i32.to_le_bytes());
    sm_uexp.extend_from_slice(&(mat_import_indices.len() as i32).to_le_bytes());
    for (&imp_idx, &slot_idx) in mat_import_indices.iter().zip(mat_slot_name_indices.iter()) {
        sm_uexp.extend_from_slice(&imp_idx.to_le_bytes());
        sm_uexp.extend_from_slice(&slot_idx.to_le_bytes());
        sm_uexp.extend_from_slice(&0i32.to_le_bytes());
        sm_uexp.extend_from_slice(&1i32.to_le_bytes());
        sm_uexp.extend_from_slice(&0i32.to_le_bytes());
        sm_uexp.extend_from_slice(&100.0f32.to_le_bytes());
        sm_uexp.extend_from_slice(&0.0f32.to_le_bytes());
        sm_uexp.extend_from_slice(&0.0f32.to_le_bytes());
        sm_uexp.extend_from_slice(&0.0f32.to_le_bytes());
    }
    sm_uexp
}

fn build_static_mesh_header(
    package_path: &str,
    tables: StaticMeshTables,
    bs_serial_size: i64,
    sm_serial_size: i64,
    uexp_len: usize,
) -> UAssetHeader {
    let mut preload_deps = vec![-2, -1, 2];
    let sm_first_dep = preload_deps.len() as i32;
    preload_deps.extend_from_slice(&tables.mat_import_indices);
    preload_deps.push(1);
    let sm_create_before_ser = (tables.mat_import_indices.len() + 1) as i32;
    preload_deps.push(-3);
    preload_deps.push(-5);

    let exports = vec![
        FullExportEntry {
            class_index: -2,
            super_index: 0,
            template_index: -1,
            outer_index: 2,
            object_name: (tables.n_body_setup_0, 0),
            object_flags: 0x0000_0008,
            serial_size: bs_serial_size,
            serial_offset: 0,
            b_forced_export: 0,
            b_not_for_client: 0,
            b_not_for_server: 0,
            b_is_inherited_instance: 0,
            package_flags: 0,
            b_not_always_loaded_for_editor_game: 0,
            b_is_asset: 0,
            b_generate_public_hash: 0,
            first_export_dependency: 0,
            ser_before_ser_deps: 0,
            create_before_ser_deps: 0,
            ser_before_create_deps: 2,
            create_before_create_deps: 1,
        },
        FullExportEntry {
            class_index: -3,
            super_index: 0,
            template_index: -5,
            outer_index: 0,
            object_name: (tables.n_sm_obj, 0),
            object_flags: 0x0000_000B,
            serial_size: sm_serial_size,
            serial_offset: 0,
            b_forced_export: 0,
            b_not_for_client: 0,
            b_not_for_server: 0,
            b_is_inherited_instance: 0,
            package_flags: 0,
            b_not_always_loaded_for_editor_game: 0,
            b_is_asset: 1,
            b_generate_public_hash: 0,
            first_export_dependency: sm_first_dep,
            ser_before_ser_deps: 0,
            create_before_ser_deps: sm_create_before_ser,
            ser_before_create_deps: 2,
            create_before_create_deps: 0,
        },
    ];

    UAssetHeader {
        folder_name: package_path.to_string(),
        package_flags: DEFAULT_COOKED_PACKAGE_FLAGS,
        names: tables.names,
        names_referenced_from_export_data_count: tables.names_referenced_from_export_data_count,
        imports: tables.imports,
        exports,
        preload_dependencies: preload_deps,
        data_resources: vec![DataResourceEntry {
            flags: 0,
            serial_offset: uexp_len as i64 - 4,
            duplicate_serial_offset: -1,
            serial_size: 0,
            raw_size: 0,
            outer_index: 0,
            legacy_bulk_data_flags: 0,
        }],
        trailing_null_bytes: 1,
    }
}

fn resolve_class_name(header: &UAssetHeader, class_index: i32) -> Option<&str> {
    if class_index < 0 {
        let imp = header.imports.get((-class_index - 1) as usize)?;
        header.name_at(imp.object_name.0)
    } else {
        None
    }
}

fn find_static_mesh_serialize_start(sm_data: &[u8], bs_export_idx: Option<usize>) -> Result<usize> {
    let expected_bs_ref = bs_export_idx.map(|i| (i + 1) as i32);
    let max_scan = sm_data.len().saturating_sub(44).min(8192);
    for pos in 4..=max_scan {
        // 05 00 (FStripDataFlags) | bCooked == 1 | BodySetupRef | NavCollisionRef == 0
        if sm_data[pos] == 0x05
            && sm_data[pos + 1] == 0x00
            && LittleEndian::read_i32(&sm_data[pos + 2..pos + 6]) == 1
        {
            let bs_ref = LittleEndian::read_i32(&sm_data[pos + 6..pos + 10]);
            let nav_ref = LittleEndian::read_i32(&sm_data[pos + 10..pos + 14]);
            let bs_ok = match expected_bs_ref {
                Some(exp_ref) => bs_ref == exp_ref || bs_ref == 0,
                None => (0..=16).contains(&bs_ref),
            };
            if bs_ok && nav_ref == 0 {
                // Check Sockets count + LOD count + LOD[0] FStripDataFlags (05 08 or 05 00)
                let sockets = LittleEndian::read_i32(&sm_data[pos + 30..pos + 34]);
                if (0..=256).contains(&sockets) {
                    let lod_cnt_pos = pos + 34 + (sockets as usize) * 4;
                    if lod_cnt_pos + 10 <= sm_data.len() {
                        let lod_cnt =
                            LittleEndian::read_i32(&sm_data[lod_cnt_pos..lod_cnt_pos + 4]);
                        let sf0 = sm_data[lod_cnt_pos + 4];
                        let sec_cnt =
                            LittleEndian::read_i32(&sm_data[lod_cnt_pos + 6..lod_cnt_pos + 10]);
                        if (1..=8).contains(&lod_cnt) && sf0 == 0x05 && (1..=256).contains(&sec_cnt)
                        {
                            return Ok(pos);
                        }
                    }
                }
            }
        }
    }
    bail!("Failed to locate UStaticMesh::Serialize in .uexp")
}

fn parse_lod_resources(buf: &[u8], pos: &mut usize, lod_idx: usize) -> Result<StaticMeshLod> {
    if *pos + 6 > buf.len() {
        bail!("Truncated LOD {lod_idx} header");
    }
    *pos += 2; // FStripDataFlags

    let sections = parse_lod_sections(buf, pos, lod_idx)?;

    let mut bounds = StaticMeshBounds::default();
    let mut max_deviation = 0.0f32;
    if *pos + 73 <= buf.len() {
        let mut bp = *pos + 1;
        if let Ok(b) = StaticMeshBounds::read(buf, &mut bp) {
            bounds = b;
            max_deviation = f32::from_bits(LittleEndian::read_u32(&buf[bp..bp + 4]));
        }
    }

    let buf_start = find_position_buffer_start(buf, *pos, lod_idx)?;
    *pos = buf_start + 2; // Buffers FStripDataFlags
    let positions = parse_lod_positions(buf, pos, lod_idx)?;

    if *pos + 26 > buf.len() {
        bail!("Truncated FStaticMeshVertexBuffer header in LOD {lod_idx}");
    }
    *pos += 2;
    let num_tex_coords = LittleEndian::read_u32(&buf[*pos..*pos + 4]);
    let smvb_num_verts = LittleEndian::read_u32(&buf[*pos + 4..*pos + 8]);
    let use_full_precision_uvs = LittleEndian::read_i32(&buf[*pos + 8..*pos + 12]) != 0;
    let use_high_prec_tangents = LittleEndian::read_i32(&buf[*pos + 12..*pos + 16]) != 0;
    *pos += 16;

    let (tangents_x, tangents_z) = parse_lod_tangents(buf, pos, lod_idx, use_high_prec_tangents)?;
    let uvs = parse_lod_uvs(
        buf,
        pos,
        lod_idx,
        num_tex_coords,
        smvb_num_verts,
        use_full_precision_uvs,
    )?;

    if *pos + 10 > buf.len() {
        bail!("Truncated FColorVertexBuffer in LOD {lod_idx}");
    }
    *pos += 2;
    let _color_stride = LittleEndian::read_i32(&buf[*pos..*pos + 4]) as usize;
    let color_num_verts = LittleEndian::read_i32(&buf[*pos + 4..*pos + 8]) as usize;
    *pos += 8;
    if color_num_verts > 0 {
        let c_es = LittleEndian::read_i32(&buf[*pos..*pos + 4]) as usize;
        let c_ec = LittleEndian::read_i32(&buf[*pos + 4..*pos + 8]) as usize;
        *pos += 8 + c_es * c_ec;
    }

    let (indices, use_32bit_indices) = read_raw_index_buffer(buf, pos, lod_idx)?;
    let _ = read_raw_index_buffer(buf, pos, lod_idx)?;
    let (depth_only_indices, _) = read_raw_index_buffer(buf, pos, lod_idx)?;

    Ok(StaticMeshLod {
        sections,
        max_deviation,
        bounds,
        positions,
        tangents_x,
        tangents_z,
        num_tex_coords,
        use_full_precision_uvs,
        uvs,
        indices,
        depth_only_indices,
        use_32bit_indices,
    })
}

fn parse_lod_sections(
    buf: &[u8],
    pos: &mut usize,
    lod_idx: usize,
) -> Result<Vec<StaticMeshSection>> {
    let num_sections = LittleEndian::read_i32(&buf[*pos..*pos + 4]);
    *pos += 4;
    if !(0..=1024).contains(&num_sections) {
        bail!("Implausible LOD {lod_idx} section count {num_sections}");
    }

    let mut sections = Vec::with_capacity(num_sections as usize);
    for _ in 0..num_sections {
        if *pos + 40 > buf.len() {
            bail!("Truncated FStaticMeshSection in LOD {lod_idx}");
        }
        let d = &buf[*pos..*pos + 40];
        *pos += 40;
        let mut flag_bits = 0u8;
        if LittleEndian::read_i32(&d[20..24]) != 0 {
            flag_bits |= StaticMeshSectionFlags::ENABLE_COLLISION;
        }
        if LittleEndian::read_i32(&d[24..28]) != 0 {
            flag_bits |= StaticMeshSectionFlags::CAST_SHADOW;
        }
        if LittleEndian::read_i32(&d[28..32]) != 0 {
            flag_bits |= StaticMeshSectionFlags::FORCE_OPAQUE;
        }
        if LittleEndian::read_i32(&d[32..36]) != 0 {
            flag_bits |= StaticMeshSectionFlags::VISIBLE_IN_RAY_TRACING;
        }
        if LittleEndian::read_i32(&d[36..40]) != 0 {
            flag_bits |= StaticMeshSectionFlags::AFFECT_DISTANCE_FIELD_LIGHTING;
        }
        sections.push(StaticMeshSection {
            material_index: LittleEndian::read_i32(&d[0..4]),
            first_index: LittleEndian::read_u32(&d[4..8]),
            num_triangles: LittleEndian::read_u32(&d[8..12]),
            min_vertex_index: LittleEndian::read_u32(&d[12..16]),
            max_vertex_index: LittleEndian::read_u32(&d[16..20]),
            flags: StaticMeshSectionFlags::from_bits(flag_bits),
        });
    }
    Ok(sections)
}

fn parse_lod_positions(buf: &[u8], pos: &mut usize, lod_idx: usize) -> Result<Vec<[f32; 3]>> {
    let pos_stride = LittleEndian::read_i32(&buf[*pos..*pos + 4]);
    let num_verts = LittleEndian::read_i32(&buf[*pos + 4..*pos + 8]);
    let pos_elem_size = LittleEndian::read_i32(&buf[*pos + 8..*pos + 12]);
    let pos_elem_cnt = LittleEndian::read_i32(&buf[*pos + 12..*pos + 16]);
    *pos += 16;
    if pos_stride != 12 || pos_elem_size != 12 || pos_elem_cnt != num_verts || num_verts < 0 {
        bail!("Invalid PositionVertexBuffer in LOD {lod_idx}");
    }
    let nv = num_verts as usize;
    if *pos + nv * 12 > buf.len() {
        bail!("Truncated PositionVertexBuffer data in LOD {lod_idx}");
    }
    let mut positions = Vec::with_capacity(nv);
    for _ in 0..nv {
        let x = f32::from_bits(LittleEndian::read_u32(&buf[*pos..*pos + 4]));
        let y = f32::from_bits(LittleEndian::read_u32(&buf[*pos + 4..*pos + 8]));
        let z = f32::from_bits(LittleEndian::read_u32(&buf[*pos + 8..*pos + 12]));
        *pos += 12;
        positions.push([x, y, z]);
    }
    Ok(positions)
}

type TangentBuffers = (Vec<[i8; 4]>, Vec<[i8; 4]>);

fn parse_lod_tangents(
    buf: &[u8],
    pos: &mut usize,
    lod_idx: usize,
    use_high_prec_tangents: bool,
) -> Result<TangentBuffers> {
    let tan_elem_size = LittleEndian::read_i32(&buf[*pos..*pos + 4]) as usize;
    let tan_elem_cnt = LittleEndian::read_i32(&buf[*pos + 4..*pos + 8]) as usize;
    *pos += 8;
    if *pos + tan_elem_size * tan_elem_cnt > buf.len() {
        bail!("Truncated Tangents buffer in LOD {lod_idx}");
    }
    let mut tangents_x = Vec::with_capacity(tan_elem_cnt);
    let mut tangents_z = Vec::with_capacity(tan_elem_cnt);
    for _ in 0..tan_elem_cnt {
        if !use_high_prec_tangents && tan_elem_size == 8 {
            tangents_x.push([
                buf[*pos] as i8,
                buf[*pos + 1] as i8,
                buf[*pos + 2] as i8,
                buf[*pos + 3] as i8,
            ]);
            tangents_z.push([
                buf[*pos + 4] as i8,
                buf[*pos + 5] as i8,
                buf[*pos + 6] as i8,
                buf[*pos + 7] as i8,
            ]);
        } else if tan_elem_size >= 16 {
            let tx0 = (LittleEndian::read_i16(&buf[*pos..*pos + 2]) >> 8) as i8;
            let tx1 = (LittleEndian::read_i16(&buf[*pos + 2..*pos + 4]) >> 8) as i8;
            let tx2 = (LittleEndian::read_i16(&buf[*pos + 4..*pos + 6]) >> 8) as i8;
            let tx3 = (LittleEndian::read_i16(&buf[*pos + 6..*pos + 8]) >> 8) as i8;
            let tz0 = (LittleEndian::read_i16(&buf[*pos + 8..*pos + 10]) >> 8) as i8;
            let tz1 = (LittleEndian::read_i16(&buf[*pos + 10..*pos + 12]) >> 8) as i8;
            let tz2 = (LittleEndian::read_i16(&buf[*pos + 12..*pos + 14]) >> 8) as i8;
            let tz3 = (LittleEndian::read_i16(&buf[*pos + 14..*pos + 16]) >> 8) as i8;
            tangents_x.push([tx0, tx1, tx2, tx3]);
            tangents_z.push([tz0, tz1, tz2, tz3]);
        }
        *pos += tan_elem_size;
    }
    Ok((tangents_x, tangents_z))
}

fn parse_lod_uvs(
    buf: &[u8],
    pos: &mut usize,
    lod_idx: usize,
    num_tex_coords: u32,
    smvb_num_verts: u32,
    use_full_precision_uvs: bool,
) -> Result<Vec<Vec<[f32; 2]>>> {
    let uv_elem_size = LittleEndian::read_i32(&buf[*pos..*pos + 4]) as usize;
    let uv_elem_cnt = LittleEndian::read_i32(&buf[*pos + 4..*pos + 8]) as usize;
    *pos += 8;
    if *pos + uv_elem_size * uv_elem_cnt > buf.len() {
        bail!("Truncated UVs buffer in LOD {lod_idx}");
    }
    let mut uvs = Vec::with_capacity(smvb_num_verts as usize);
    let ntc = num_tex_coords.max(1) as usize;
    if uv_elem_cnt == smvb_num_verts as usize {
        for _ in 0..uv_elem_cnt {
            let mut chs = Vec::with_capacity(ntc);
            let mut p = *pos;
            for _ in 0..ntc {
                if use_full_precision_uvs && p + 8 <= *pos + uv_elem_size {
                    let u = f32::from_bits(LittleEndian::read_u32(&buf[p..p + 4]));
                    let v = f32::from_bits(LittleEndian::read_u32(&buf[p + 4..p + 8]));
                    chs.push([u, v]);
                    p += 8;
                } else if p + 4 <= *pos + uv_elem_size {
                    let u = f16_to_f32(LittleEndian::read_u16(&buf[p..p + 2]));
                    let v = f16_to_f32(LittleEndian::read_u16(&buf[p + 2..p + 4]));
                    chs.push([u, v]);
                    p += 4;
                }
            }
            uvs.push(chs);
            *pos += uv_elem_size;
        }
    } else {
        let mut flat = Vec::with_capacity(uv_elem_cnt);
        for _ in 0..uv_elem_cnt {
            if use_full_precision_uvs && uv_elem_size >= 8 {
                let u = f32::from_bits(LittleEndian::read_u32(&buf[*pos..*pos + 4]));
                let v = f32::from_bits(LittleEndian::read_u32(&buf[*pos + 4..*pos + 8]));
                flat.push([u, v]);
            } else if uv_elem_size >= 4 {
                let u = f16_to_f32(LittleEndian::read_u16(&buf[*pos..*pos + 2]));
                let v = f16_to_f32(LittleEndian::read_u16(&buf[*pos + 2..*pos + 4]));
                flat.push([u, v]);
            }
            *pos += uv_elem_size;
        }
        for chunk in flat.chunks(ntc) {
            uvs.push(chunk.to_vec());
        }
    }
    Ok(uvs)
}

fn find_position_buffer_start(buf: &[u8], start: usize, lod_idx: usize) -> Result<usize> {
    let max_scan = buf.len().saturating_sub(18).min(start + 256);
    for p in start..=max_scan {
        if buf[p] == 0x05 {
            let stride = LittleEndian::read_i32(&buf[p + 2..p + 6]);
            let nv = LittleEndian::read_i32(&buf[p + 6..p + 10]);
            let es = LittleEndian::read_i32(&buf[p + 10..p + 14]);
            let ec = LittleEndian::read_i32(&buf[p + 14..p + 18]);
            if stride == 12
                && es == 12
                && nv > 0
                && ec == nv
                && p + 18 + (nv as usize) * 12 <= buf.len()
            {
                return Ok(p);
            }
        }
    }
    bail!("Failed to locate PositionVertexBuffer in LOD {lod_idx}")
}

fn read_raw_index_buffer(buf: &[u8], pos: &mut usize, lod_idx: usize) -> Result<(Vec<u32>, bool)> {
    if *pos + 12 > buf.len() {
        bail!("Truncated FRawStaticIndexBuffer in LOD {lod_idx}");
    }
    let is_32bit = LittleEndian::read_i32(&buf[*pos..*pos + 4]) != 0;
    let elem_size = LittleEndian::read_i32(&buf[*pos + 4..*pos + 8]);
    let byte_len = LittleEndian::read_i32(&buf[*pos + 8..*pos + 12]);
    *pos += 12;
    if elem_size != 1 || byte_len < 0 || *pos + byte_len as usize > buf.len() {
        bail!(
            "Invalid FRawStaticIndexBuffer (elem_size={elem_size}, byte_len={byte_len}) in LOD {lod_idx}"
        );
    }
    let nbytes = byte_len as usize;
    let mut out = Vec::new();
    if is_32bit {
        out.reserve(nbytes / 4);
        for chunk in buf[*pos..*pos + nbytes].as_chunks::<4>().0 {
            out.push(LittleEndian::read_u32(chunk));
        }
    } else {
        out.reserve(nbytes / 2);
        for chunk in buf[*pos..*pos + nbytes].as_chunks::<2>().0 {
            out.push(u32::from(LittleEndian::read_u16(chunk)));
        }
    }
    *pos += nbytes;
    // UE 5.6: trailing bShouldExpandTo32Bit (i32)
    if *pos + 4 <= buf.len() {
        *pos += 4;
    }
    Ok((out, is_32bit))
}

fn write_raw_index_buffer(out: &mut Vec<u8>, indices: &[u32], use_32bit: bool) {
    out.extend_from_slice(&i32::from(use_32bit).to_le_bytes());
    out.extend_from_slice(&1i32.to_le_bytes()); // TBulkDataArray<uint8> ElementSize = 1
    if use_32bit {
        out.extend_from_slice(&((indices.len() * 4) as i32).to_le_bytes());
        for &idx in indices {
            out.extend_from_slice(&idx.to_le_bytes());
        }
    } else {
        out.extend_from_slice(&((indices.len() * 2) as i32).to_le_bytes());
        for &idx in indices {
            out.extend_from_slice(&(idx as u16).to_le_bytes());
        }
    }
    out.extend_from_slice(&0i32.to_le_bytes()); // bShouldExpandTo32Bit = 0
}

fn write_lod_resources(out: &mut Vec<u8>, lod: &StaticMeshLod) {
    // LOD FStripDataFlags
    out.extend_from_slice(&[0x05, 0x08]);
    // Sections
    out.extend_from_slice(&(lod.sections.len() as i32).to_le_bytes());
    for s in &lod.sections {
        out.extend_from_slice(&s.material_index.to_le_bytes());
        out.extend_from_slice(&s.first_index.to_le_bytes());
        out.extend_from_slice(&s.num_triangles.to_le_bytes());
        out.extend_from_slice(&s.min_vertex_index.to_le_bytes());
        out.extend_from_slice(&s.max_vertex_index.to_le_bytes());
        out.extend_from_slice(&i32::from(s.flags.enable_collision()).to_le_bytes());
        out.extend_from_slice(&i32::from(s.flags.cast_shadow()).to_le_bytes());
        out.extend_from_slice(&i32::from(s.flags.force_opaque()).to_le_bytes());
        out.extend_from_slice(&i32::from(s.flags.visible_in_ray_tracing()).to_le_bytes());
        out.extend_from_slice(&i32::from(s.flags.affect_distance_field_lighting()).to_le_bytes());
    }
    // bIsLODCookedOut (1B) + Bounds (56B) + MaxDeviation (4B) + streaming flags (12B: 0, 1, 0)
    out.push(0u8);
    lod.bounds.write(out);
    out.extend_from_slice(&lod.max_deviation.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());
    out.extend_from_slice(&1i32.to_le_bytes()); // bInlined = 1
    out.extend_from_slice(&0i32.to_le_bytes());

    // Buffers FStripDataFlags
    out.extend_from_slice(&[0x05, 0x08]);

    // PositionVertexBuffer
    let nv = lod.positions.len() as i32;
    out.extend_from_slice(&12i32.to_le_bytes());
    out.extend_from_slice(&nv.to_le_bytes());
    out.extend_from_slice(&12i32.to_le_bytes());
    out.extend_from_slice(&nv.to_le_bytes());
    for p in &lod.positions {
        out.extend_from_slice(&p[0].to_le_bytes());
        out.extend_from_slice(&p[1].to_le_bytes());
        out.extend_from_slice(&p[2].to_le_bytes());
    }

    // FStaticMeshVertexBuffer
    out.extend_from_slice(&[0x05, 0x00]);
    let ntc = lod.num_tex_coords.max(1);
    out.extend_from_slice(&ntc.to_le_bytes());
    out.extend_from_slice(&(lod.positions.len() as u32).to_le_bytes());
    out.extend_from_slice(&i32::from(lod.use_full_precision_uvs).to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes()); // bUseHighPrecisionTangentBasis = false

    // Tangents TBulkDataArray (8B per vertex: TangentX[4] + TangentZ[4])
    out.extend_from_slice(&8i32.to_le_bytes());
    out.extend_from_slice(&nv.to_le_bytes());
    for i in 0..lod.positions.len() {
        let tx = lod.tangents_x.get(i).copied().unwrap_or([127, 0, 0, 127]);
        let tz = lod.tangents_z.get(i).copied().unwrap_or([0, 0, 127, 127]);
        for b in tx {
            out.push(b as u8);
        }
        for b in tz {
            out.push(b as u8);
        }
    }

    // UVs TBulkDataArray
    let uv_stride = if lod.use_full_precision_uvs {
        8 * ntc as i32
    } else {
        4 * ntc as i32
    };
    out.extend_from_slice(&uv_stride.to_le_bytes());
    out.extend_from_slice(&nv.to_le_bytes());
    for i in 0..lod.positions.len() {
        let chs = lod.uvs.get(i);
        for c in 0..ntc as usize {
            let uv = chs.and_then(|v| v.get(c)).copied().unwrap_or([0.0, 0.0]);
            if lod.use_full_precision_uvs {
                out.extend_from_slice(&uv[0].to_le_bytes());
                out.extend_from_slice(&uv[1].to_le_bytes());
            } else {
                out.extend_from_slice(&f32_to_f16(uv[0]).to_le_bytes());
                out.extend_from_slice(&f32_to_f16(uv[1]).to_le_bytes());
            }
        }
    }

    // FColorVertexBuffer (empty)
    out.extend_from_slice(&[0x05, 0x00]);
    out.extend_from_slice(&0i32.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());

    // IndexBuffer, ReversedIndexBuffer (empty), DepthOnlyIndexBuffer, ReversedDepthOnly (empty), Wireframe (empty)
    write_raw_index_buffer(out, &lod.indices, lod.use_32bit_indices);
    write_raw_index_buffer(out, &[], false);
    write_raw_index_buffer(out, &lod.depth_only_indices, lod.use_32bit_indices);
    write_raw_index_buffer(out, &[], false);
    write_raw_index_buffer(out, &[], false);
    // Additional buffers / CardRepresentationData = 0
    out.extend_from_slice(&[0u8; 16]);
}

fn parse_render_data_tail(
    sm_data: &[u8],
    after_lods: usize,
    lods: &[StaticMeshLod],
) -> (StaticMeshBounds, [f32; 8]) {
    let mut screen_sizes = [0.0f32; 8];
    screen_sizes[0] = 2.0;
    let fallback_bounds = lods.first().map(|l| l.bounds.clone()).unwrap_or_default();

    // Look for ScreenSize[8] pattern: 8 consecutive (bCooked=1: i32, f32) = 64 bytes
    // preceded by 1B bLODsShareStaticLighting and 56B FBoxSphereBounds
    let search_start = after_lods.min(sm_data.len());
    if sm_data.len() >= search_start + 121 {
        for p in search_start..=sm_data.len() - 64 {
            let mut ok = true;
            for k in 0..8 {
                if LittleEndian::read_i32(&sm_data[p + k * 8..p + k * 8 + 4]) != 1 {
                    ok = false;
                    break;
                }
            }
            if ok && p >= 57 {
                for k in 0..8 {
                    screen_sizes[k] = f32::from_bits(LittleEndian::read_u32(
                        &sm_data[p + k * 8 + 4..p + k * 8 + 8],
                    ));
                }
                let mut bp = p - 57;
                if let Ok(b) = StaticMeshBounds::read(sm_data, &mut bp) {
                    return (b, screen_sizes);
                }
            }
        }
    }
    (fallback_bounds, screen_sizes)
}

fn write_static_mesh_properties(
    out: &mut Vec<u8>,
    mat_import_indices: &[i32],
    mat_slot_name_indices: &[i32],
    bounds: &StaticMeshBounds,
) {
    // Minimal unversioned UStaticMesh properties:
    // Slot 3: StaticMaterials, Slot 9: LightmapUVDensity, Slot 10: LightMapResolution, Slot 30: ExtendedBounds
    let mut slots = Vec::new();
    if !mat_import_indices.is_empty() {
        slots.push((3usize, false));
    }
    slots.push((30usize, false));
    let hdr = UnversionedHeader::from_slots(&slots);
    hdr.write(out);

    if !mat_import_indices.is_empty() {
        out.extend_from_slice(&(mat_import_indices.len() as i32).to_le_bytes());
        for (&imp_idx, &slot_idx) in mat_import_indices.iter().zip(mat_slot_name_indices.iter()) {
            // FStaticMaterial unversioned: MaterialInterface(0), MaterialSlotName(1)
            let sh = UnversionedHeader::from_slots(&[(0, false), (1, false)]);
            sh.write(out);
            out.extend_from_slice(&imp_idx.to_le_bytes());
            out.extend_from_slice(&slot_idx.to_le_bytes());
            out.extend_from_slice(&0i32.to_le_bytes());
        }
    }

    // ExtendedBounds (FBoxSphereBounds unversioned: Origin(0), BoxExtent(1), SphereRadius(2))
    let bh = UnversionedHeader::from_slots(&[(0, false), (1, false), (2, false)]);
    bh.write(out);
    bounds.write(out);

    // bHasGuid = 0
    out.extend_from_slice(&0i32.to_le_bytes());
}

fn write_body_setup_export(out: &mut Vec<u8>, bs: &BodySetupAggGeom, profile_name_idx: i32) {
    let has_agg = !bs.box_elems.is_empty() || !bs.sphyl_elems.is_empty();
    let mut slots = Vec::new();
    if has_agg {
        slots.push((0usize, false)); // AggGeom
    }
    slots.push((12usize, false)); // DefaultInstance
    UnversionedHeader::from_slots(&slots).write(out);

    if has_agg {
        let mut agg_slots = Vec::new();
        if !bs.box_elems.is_empty() {
            agg_slots.push((1usize, false)); // BoxElems
        }
        if !bs.sphyl_elems.is_empty() {
            agg_slots.push((2usize, false)); // SphylElems
        }
        UnversionedHeader::from_slots(&agg_slots).write(out);

        if !bs.box_elems.is_empty() {
            out.extend_from_slice(&(bs.box_elems.len() as i32).to_le_bytes());
            for b in &bs.box_elems {
                // FKBoxElem: Center(0), Rotation(1), X(2), Y(3), Z(4)
                UnversionedHeader::from_slots(&[
                    (0, false),
                    (1, false),
                    (2, false),
                    (3, false),
                    (4, false),
                ])
                .write(out);
                for v in b.center {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for v in b.rotation {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out.extend_from_slice(&b.x.to_le_bytes());
                out.extend_from_slice(&b.y.to_le_bytes());
                out.extend_from_slice(&b.z.to_le_bytes());
            }
        }
        if !bs.sphyl_elems.is_empty() {
            out.extend_from_slice(&(bs.sphyl_elems.len() as i32).to_le_bytes());
            for s in &bs.sphyl_elems {
                // FKSphylElem: Center(0), Rotation(1), Radius(2), Length(3)
                UnversionedHeader::from_slots(&[(0, false), (1, false), (2, false), (3, false)])
                    .write(out);
                for v in s.center {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for v in s.rotation {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out.extend_from_slice(&s.radius.to_le_bytes());
                out.extend_from_slice(&s.length.to_le_bytes());
            }
        }
    }

    // DefaultInstance (FBodyInstance): ObjectType(3, zero=ECC_WorldStatic), CollisionProfileName(28)
    UnversionedHeader::from_slots(&[(3, true), (28, false)]).write(out);
    out.extend_from_slice(&profile_name_idx.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());

    // bHasGuid = 0
    out.extend_from_slice(&0i32.to_le_bytes());
    // BodySetupGuid (16B) + bCooked=1 (4B) + CookedFormatData=0 (4B) + UVInfo=0 (4B)
    out.extend_from_slice(&bs.body_setup_guid);
    out.extend_from_slice(&1i32.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());
}

fn parse_body_setup_export(data: &[u8], header: &UAssetHeader) -> Result<BodySetupAggGeom> {
    let mut bs = BodySetupAggGeom::default();
    if data.len() < 28 {
        return Ok(bs);
    }
    let guid_off = data.len() - 28;
    bs.body_setup_guid
        .copy_from_slice(&data[guid_off..guid_off + 16]);

    let mut pos = 0usize;
    let hdr = UnversionedHeader::read(data, &mut pos)?;
    for (slot, is_zero) in hdr.slots() {
        if is_zero {
            continue;
        }
        match slot {
            0 => parse_agg_geom_elems(data, &mut pos, &mut bs)?,
            12 => parse_default_body_instance(data, &mut pos, header, &mut bs)?,
            _ => break,
        }
    }
    Ok(bs)
}

fn parse_agg_geom_elems(data: &[u8], pos: &mut usize, bs: &mut BodySetupAggGeom) -> Result<()> {
    let agg_hdr = UnversionedHeader::read(data, pos)?;
    for (aslot, azero) in agg_hdr.slots() {
        if azero {
            continue;
        }
        match aslot {
            1 => parse_box_elems(data, pos, &mut bs.box_elems)?,
            2 => parse_sphyl_elems(data, pos, &mut bs.sphyl_elems)?,
            _ => break,
        }
    }
    Ok(())
}

fn parse_box_elems(data: &[u8], pos: &mut usize, out: &mut Vec<KBoxElem>) -> Result<()> {
    let cnt = LittleEndian::read_i32(&data[*pos..*pos + 4]);
    *pos += 4;
    for _ in 0..cnt.max(0) {
        let bh = UnversionedHeader::read(data, pos)?;
        let mut elem = KBoxElem {
            center: [0.0; 3],
            rotation: [0.0; 3],
            x: 0.0,
            y: 0.0,
            z: 0.0,
        };
        for (bslot, bzero) in bh.slots() {
            if bzero {
                continue;
            }
            match bslot {
                0 => elem.center = read_f64_vec3(data, pos),
                1 => elem.rotation = read_f64_vec3(data, pos),
                2 => elem.x = read_f32_le(data, pos),
                3 => elem.y = read_f32_le(data, pos),
                4 => elem.z = read_f32_le(data, pos),
                _ => break,
            }
        }
        out.push(elem);
    }
    Ok(())
}

fn parse_sphyl_elems(data: &[u8], pos: &mut usize, out: &mut Vec<KSphylElem>) -> Result<()> {
    let cnt = LittleEndian::read_i32(&data[*pos..*pos + 4]);
    *pos += 4;
    for _ in 0..cnt.max(0) {
        let sh = UnversionedHeader::read(data, pos)?;
        let mut elem = KSphylElem {
            center: [0.0; 3],
            rotation: [0.0; 3],
            radius: 0.0,
            length: 0.0,
        };
        for (sslot, szero) in sh.slots() {
            if szero {
                continue;
            }
            match sslot {
                0 => elem.center = read_f64_vec3(data, pos),
                1 => elem.rotation = read_f64_vec3(data, pos),
                2 => elem.radius = read_f32_le(data, pos),
                3 => elem.length = read_f32_le(data, pos),
                _ => break,
            }
        }
        out.push(elem);
    }
    Ok(())
}

fn parse_default_body_instance(
    data: &[u8],
    pos: &mut usize,
    header: &UAssetHeader,
    bs: &mut BodySetupAggGeom,
) -> Result<()> {
    let bi_hdr = UnversionedHeader::read(data, pos)?;
    for (bslot, bzero) in bi_hdr.slots() {
        if bzero {
            continue;
        }
        if bslot == 28 && *pos + 8 <= data.len() {
            let name_idx = LittleEndian::read_i32(&data[*pos..*pos + 4]);
            if let Some(n) = header.name_at(name_idx) {
                bs.collision_profile = n.to_string();
            }
            *pos += 8;
        } else {
            break;
        }
    }
    Ok(())
}

fn read_f64_vec3(data: &[u8], pos: &mut usize) -> [f64; 3] {
    let mut out = [0.0; 3];
    for v in &mut out {
        *v = f64::from_bits(LittleEndian::read_u64(&data[*pos..*pos + 8]));
        *pos += 8;
    }
    out
}

fn read_f32_le(data: &[u8], pos: &mut usize) -> f32 {
    let v = f32::from_bits(LittleEndian::read_u32(&data[*pos..*pos + 4]));
    *pos += 4;
    v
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

    #[test]
    fn oracle_parse_real_cooked_static_meshes() {
        let root = workspace_root();
        let env_dir = root.join(
            "work/acr/mods/selected_stages/legacy/acr/Content/Environments/WrcgDePanzerplatte",
        );
        if !env_dir.is_dir() {
            return;
        }

        // 1. Small fence cloth mesh (8 verts, 4 tris, 1 section)
        let fence_path = env_dir.join("Meshes/SM_WrcgDePanzerplatteCloth_DE_FENCE_5y8.uasset");
        if fence_path.is_file() {
            let sm = StaticMeshAsset::read_from_files(&fence_path).unwrap();
            assert_eq!(sm.object_name, "SM_WrcgDePanzerplatteCloth_DE_FENCE_5y8");
            assert_eq!(sm.lods.len(), 1);
            assert_eq!(sm.lods[0].positions.len(), 8);
            assert_eq!(sm.lods[0].indices.len(), 12);
            assert_eq!(sm.lods[0].sections.len(), 1);
            assert_eq!(sm.lods[0].sections[0].num_triangles, 4);
            assert_eq!(sm.lods[0].uvs.len(), 8);
            assert!((sm.lod_screen_sizes[0] - 2.0).abs() < 1e-4);
            assert!(sm.bounds.sphere_radius > 100.0);
        }

        // 2. Real prop StaticMesh with higher geometry complexity
        let antenna_path = env_dir.join("Props/SM_ANTENNA_TV.uasset");
        if antenna_path.is_file() {
            let sm = StaticMeshAsset::read_from_files(&antenna_path).unwrap();
            assert_eq!(sm.object_name, "SM_ANTENNA_TV");
            assert_ne!(sm.lods.len(), 0);
            assert!(sm.lods[0].positions.len() > 100);
            assert!(sm.lods[0].indices.len() >= 300);
            assert_ne!(sm.lods[0].sections.len(), 0);
        }

        // 3. Real prop StaticMesh with UBodySetup AggGeom FKBoxElem
        let balise_path = env_dir.join("Props/SM_CMN_BALISE_RW_01.uasset");
        if balise_path.is_file() {
            let sm = StaticMeshAsset::read_from_files(&balise_path).unwrap();
            assert_eq!(sm.object_name, "SM_CMN_BALISE_RW_01");
            assert_ne!(sm.lods.len(), 0);
            assert_ne!(sm.lods[0].positions.len(), 0);
            assert_eq!(sm.body_setup.box_elems.len(), 1);
            assert!((sm.body_setup.box_elems[0].x - 58.5).abs() < 1.0);
        }
    }

    #[test]
    fn builder_and_roundtrip_16bit_and_32bit_with_agggeom() {
        let mut builder = StaticMeshLodBuilder::new(2);
        let v0 = builder.add_vertex(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0],
        );
        let v1 = builder.add_vertex(
            [100.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0],
        );
        let v2 = builder.add_vertex(
            [100.0, 100.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0],
        );
        let v3 = builder.add_vertex(
            [0.0, 100.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0],
        );
        builder.add_triangle(v0, v1, v2);
        builder.add_triangle(v0, v2, v3);
        builder.add_section(0, 0, 2, true, true);
        let lod = builder.build();
        assert!(!lod.use_32bit_indices);

        let body = BodySetupAggGeom {
            box_elems: vec![KBoxElem {
                center: [50.0, 50.0, 0.0],
                rotation: [0.0, 0.0, 0.0],
                x: 100.0,
                y: 100.0,
                z: 10.0,
            }],
            sphyl_elems: vec![KSphylElem {
                center: [0.0, 0.0, 50.0],
                rotation: [0.0, 0.0, 0.0],
                radius: 15.0,
                length: 80.0,
            }],
            collision_profile: "BlockAll".to_string(),
            body_setup_guid: [0x5A; 16],
        };

        let sm = StaticMeshAsset::new(
            "/Game/Test/SM_Quad",
            "SM_Quad",
            vec![StaticMeshMaterialRef {
                package_path: "/Game/Test/MI_Quad".to_string(),
                asset_name: "MI_Quad".to_string(),
                slot_name: "MI_Quad".to_string(),
            }],
            vec![lod],
            body,
        );

        let (uasset, uexp) = sm.to_bytes().unwrap();
        let decoded = StaticMeshAsset::from_bytes(&uasset, &uexp).unwrap();
        assert_eq!(decoded.object_name, "SM_Quad");
        assert_eq!(decoded.package_path, "/Game/Test/SM_Quad");
        assert_eq!(decoded.lods.len(), 1);
        assert_eq!(decoded.lods[0].positions, sm.lods[0].positions);
        assert_eq!(decoded.lods[0].indices, sm.lods[0].indices);
        assert_eq!(decoded.lods[0].sections, sm.lods[0].sections);
        assert_eq!(decoded.body_setup.box_elems.len(), 1);
        assert_eq!(decoded.body_setup.sphyl_elems.len(), 1);
        assert!((decoded.body_setup.sphyl_elems[0].radius - 15.0).abs() < 1e-4);

        let tmp = std::env::temp_dir().join("ue_asset_sm_test");
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);
        let out_uasset = tmp.join("acr/Content/Test/SM_Quad.uasset");
        sm.write_to_files(&out_uasset).unwrap();
        verify_package_identity(&tmp, &out_uasset).unwrap();
        let _ = stage_core::fs_ops::remove_dir_retry(&tmp);

        // Also test explicit 32-bit index buffer + full-precision UV round-trip
        let mut lod32 = sm.lods[0].clone();
        lod32.use_32bit_indices = true;
        lod32.use_full_precision_uvs = true;
        let sm32 = StaticMeshAsset::new(
            "/Game/Test/SM_Quad32",
            "SM_Quad32",
            sm.material_imports.clone(),
            vec![lod32],
            BodySetupAggGeom::default(),
        );
        let (u32_hdr, u32_exp) = sm32.to_bytes().unwrap();
        let dec32 = StaticMeshAsset::from_bytes(&u32_hdr, &u32_exp).unwrap();
        assert!(dec32.lods[0].use_32bit_indices);
        assert!(dec32.lods[0].use_full_precision_uvs);
        assert_eq!(dec32.lods[0].indices, sm32.lods[0].indices);
    }
}
